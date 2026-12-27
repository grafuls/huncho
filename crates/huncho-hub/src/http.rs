//! Plain-HTTP Hub downloads for xet-backed artifacts.
//!
//! `hf-hub` fetches large weights through the Xet CAS (a content-addressed
//! store). For some artifacts the Xet session stalls silently after the CAS
//! token handshake, so a first-time `serve --model owner/repo` shows no
//! progress and appears hung.
//!
//! This module bypasses Xet entirely: it downloads the raw bytes over plain
//! HTTPS from the Hub's `/resolve/<revision>/<filename>` endpoint (following
//! the CDN redirect), writing the file directly into the HF snapshot directory
//! (`<cache>/<type>s--<owner>--<name>/snapshots/<commit>/<filename>`) as a
//! regular file. That is exactly where `huncho-model.json` and its artifacts
//! are read from, so the rest of the resolver and the engine loader work
//! unchanged.
//!
//! Downloads are pinned to the resolved commit (from the `x-repo-commit`
//! header) so a moving branch cannot scatter a package across snapshots, and
//! the snapshot path is reused as the cache: if it already exists for the
//! resolved commit the transfer is skipped on subsequent runs.

use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use reqwest::blocking::{Client, Response};
use reqwest::header::{CONTENT_RANGE, LOCATION, RANGE};
use reqwest::redirect::Policy;
use reqwest::StatusCode;

use crate::error::{HubError, Result};
use crate::progress::FileDownloadProgress;
use crate::resolver::ResolveOptions;

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
const DEFAULT_REVISION: &str = "main";
const HEADER_X_REPO_COMMIT: &str = "x-repo-commit";
const HEADER_X_LINKED_SIZE: &str = "x-linked-size";
const CHUNK: usize = 64 * 1024;

/// Download a single repo file over plain HTTP into the HF snapshot directory.
///
/// Returns the absolute path of the file in the snapshot dir (a regular file).
/// A `404` produces [`HubError::NotFound`] so callers can distinguish "this
/// repo has no such file" from a transient failure.
///
/// `reqwest::blocking` owns a Tokio runtime, and creating or dropping that
/// runtime inside an async `#[tokio::main]` context (as `serve` uses) is
/// forbidden by Tokio. The transfer therefore runs on a dedicated OS thread so
/// the runtime lives and dies there, not in the async context.
pub fn download_file(
    repo: &str,
    filename: &str,
    revision: Option<String>,
    opts: &ResolveOptions,
) -> Result<PathBuf> {
    relative_artifact(filename)?;
    let cache = cache_dir(opts);
    let rev = revision.unwrap_or_else(|| DEFAULT_REVISION.to_string());

    if opts.local_files_only {
        return local_cached_file(&cache, repo, &rev, filename);
    }

    let repo = repo.to_string();
    let filename = filename.to_string();
    let opts = opts.clone();
    let what = format!("download of `{filename}` from `{repo}` panicked");
    let handle =
        std::thread::spawn(move || blocking_download(&repo, &filename, &rev, &opts, &cache));
    handle.join().map_err(|_| HubError::Package(what))?
}

/// The blocking reqwest transfer. Runs on a dedicated OS thread (see
/// [`download_file`]) so its Tokio runtime is never created or dropped inside
/// the caller's async context.
fn blocking_download(
    repo: &str,
    filename: &str,
    rev: &str,
    opts: &ResolveOptions,
    cache: &Path,
) -> Result<PathBuf> {
    let client = Client::builder()
        // We read the commit / redirect from the resolve response ourselves, so
        // do not let reqwest follow redirects for us.
        .redirect(Policy::none())
        .build()
        .map_err(|e| HubError::Hf(format!("building the HTTP client: {e}")))?;
    let token = opts
        .token
        .clone()
        .or_else(|| std::env::var("HF_TOKEN").ok());
    let url = resolve_url(repo, filename, rev);
    let resp0 = send_get(&client, &url, token.as_deref())?;
    let status = resp0.status();

    if status == StatusCode::NOT_FOUND {
        return Err(HubError::NotFound {
            repo: repo.to_string(),
            filename: filename.to_string(),
        });
    }
    if !status.is_success() && !status.is_redirection() {
        return Err(HubError::Hf(format!(
            "fetching `{filename}` from `{repo}`: HTTP {status}"
        )));
    }

    let headers = resp0.headers().clone();
    let commit = commit(&headers, Some(rev)).ok_or_else(|| {
        HubError::Hf(format!(
            "could not resolve a commit for `{filename}` in `{repo}`"
        ))
    })?;
    let linked_size = headers
        .get(HEADER_X_LINKED_SIZE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());

    let snapshot = snapshot_dir(cache, repo, &commit);
    let dest = snapshot.join(relative_artifact(filename)?);
    // Reuse the snapshot path as the cache: if the resolved commit already has
    // this file, there is nothing to download.
    if dest.exists() {
        ensure_within_snapshot(&snapshot, &dest)?;
        return Ok(dest);
    }

    let tmp = temp_path(&dest);
    // Resume support: a big base checkpoint can take tens of minutes. If a
    // previous attempt left a partial `.incomplete` temp file, request the
    // remaining bytes via a `Range` header instead of re-downloading from zero.
    let existing = tmp
        .metadata()
        .ok()
        .map(|m| m.len())
        .filter(|&n| n > 0)
        .unwrap_or(0);

    // Follow the Hub redirect (absolute CDN for xet-backed 302, or a relative
    // `/api/resolve-cache/...` for ordinary 307) to the final content URL.
    let content_url = if status.is_redirection() {
        let loc = headers
            .get(LOCATION)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| {
                HubError::Hf(format!(
                    "redirect without a Location for `{filename}` in `{repo}`"
                ))
            })?;
        resolve_redirect(&url, loc)?
    } else {
        url.clone()
    };

    let mut req = client.get(&content_url);
    if let Some(t) = token.as_deref() {
        req = req.bearer_auth(t);
    }
    if existing > 0 {
        req = req.header(RANGE, format!("bytes={existing}-"));
    }
    let content_resp = req
        .send()
        .map_err(|e| HubError::Hf(format!("requesting `{content_url}`: {e}")))?;

    let (mut resp, total, start_from) = match content_resp.status() {
        StatusCode::PARTIAL_CONTENT => {
            // 206: the server honored the `Range`. The full size is in the
            // `Content-Range: bytes start-end/total` header.
            let total = content_resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total)
                .or_else(|| content_resp.content_length())
                .unwrap_or(0);
            (content_resp, total, existing)
        }
        StatusCode::OK => {
            // 200: the server rejected the `Range`; re-download from scratch.
            let total = content_resp.content_length().or(linked_size).unwrap_or(0);
            (content_resp, total, 0)
        }
        s => {
            return Err(HubError::Hf(format!(
                "fetching `{filename}` from `{repo}`: HTTP {s}"
            )))
        }
    };

    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    ensure_within_snapshot(&snapshot, parent)?;

    let progress = opts
        .show_progress
        .then(|| FileDownloadProgress::new(repo.to_string(), filename.to_string()));
    if let Some(p) = &progress {
        p.begin(total);
    }

    let start = Instant::now();
    let mut bytes = start_from;
    {
        let mut file = if start_from > 0 {
            std::fs::OpenOptions::new().append(true).open(&tmp)?
        } else {
            std::fs::File::create(&tmp)?
        };
        let mut buffer = vec![0u8; CHUNK];
        loop {
            let n = resp.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            file.write_all(&buffer[..n])?;
            bytes += n as u64;
            if let Some(p) = &progress {
                let rate = (bytes as f64) / start.elapsed().as_secs_f64().max(0.001);
                p.report(bytes, total, Some(rate));
            }
        }
        file.flush()?;
    }

    std::fs::rename(&tmp, &dest)?;

    if let Some(p) = &progress {
        p.finish(bytes, total);
    }
    Ok(dest)
}

/// Return the path of a cached snapshot file when `local_files_only` is set,
/// without touching the network. Resolves the commit from the revision itself
/// (a SHA) or from the repo's `refs/<revision>` pointer.
fn local_cached_file(cache: &Path, repo: &str, rev: &str, filename: &str) -> Result<PathBuf> {
    let commit = resolve_commit_local(cache, repo, rev).ok_or_else(|| {
        HubError::Package(format!(
            "`{repo}` is not cached locally (local_files_only), cannot resolve `{filename}`"
        ))
    })?;
    let snapshot = snapshot_dir(cache, repo, &commit);
    let dest = snapshot.join(relative_artifact(filename)?);
    if dest.exists() {
        ensure_within_snapshot(&snapshot, &dest)?;
        Ok(dest)
    } else {
        Err(HubError::Package(format!(
            "`{filename}` is not cached locally for `{repo}` at `{commit}` (local_files_only)"
        )))
    }
}

fn resolve_commit_local(cache: &Path, repo: &str, rev: &str) -> Option<String> {
    if is_commit_hash(rev) {
        return Some(rev.to_string());
    }
    let ref_path = cache.join(repo_folder(repo)).join("refs").join(rev);
    std::fs::read_to_string(&ref_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| is_commit_hash(s))
}

/// Extract the resolved commit from the resolve response headers, falling back
/// to the requested revision when it is already a full commit SHA.
fn commit(headers: &reqwest::header::HeaderMap, revision: Option<&str>) -> Option<String> {
    headers
        .get(HEADER_X_REPO_COMMIT)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| is_commit_hash(s))
        .or_else(|| revision.filter(|s| is_commit_hash(s)).map(String::from))
}

/// Parse the total from a `Content-Range: bytes <start>-<end>/<total>` header.
fn parse_content_range_total(value: &str) -> Option<u64> {
    value.rsplit('/').next()?.trim().parse::<u64>().ok()
}

fn send_get(client: &Client, url: &str, token: Option<&str>) -> Result<Response> {
    let mut req = client.get(url);
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    req.send()
        .map_err(|e| HubError::Hf(format!("requesting `{url}`: {e}")))
}

/// Resolve a redirect `Location` against the original resolve URL.
///
/// The Hub uses an *absolute* CDN URL for xet-backed files (302) but a
/// *relative* `/api/resolve-cache/...` path for ordinary files (307). Joining
/// against the base handles both forms.
fn resolve_redirect(base: &str, loc: &str) -> Result<String> {
    reqwest::Url::parse(base)
        .and_then(|u| u.join(loc))
        .map(|u| u.to_string())
        .map_err(|e| HubError::Hf(format!("invalid redirect `{loc}` (from `{base}`): {e}")))
}

fn resolve_url(repo: &str, filename: &str, revision: &str) -> String {
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| DEFAULT_ENDPOINT.to_string());
    format!("{endpoint}/{repo}/resolve/{revision}/{filename}")
}

fn cache_dir(opts: &ResolveOptions) -> PathBuf {
    if let Some(c) = &opts.cache_dir {
        c.clone()
    } else {
        hf_hub::resolve_cache_dir()
    }
}

fn repo_folder(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

fn snapshot_dir(cache: &Path, repo: &str, commit: &str) -> PathBuf {
    cache.join(repo_folder(repo)).join("snapshots").join(commit)
}

/// Validate a manifest- or index-declared artifact filename as a relative path
/// that can only stay inside the snapshot directory. Rejects empty paths,
/// backslashes (Windows separators), and any component that is not a plain
/// `Normal` component (so `.`, `..`, absolute paths and Windows prefixes are
/// refused). Mirrors `crates/huncho-backend/src/vllm.rs` `relative_file` and
/// the backslash rejection in `crate::clef::shard_names`.
fn relative_artifact(filename: &str) -> Result<PathBuf> {
    let path = Path::new(filename);
    let has_dot_segment = filename.split('/').any(|segment| segment == ".");
    if path.as_os_str().is_empty()
        || filename.contains('\\')
        || has_dot_segment
        || path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(HubError::Package(format!(
            "artifact path `{filename}` must stay inside its snapshot directory"
        )));
    }
    Ok(path.to_path_buf())
}

/// Canonicalize `target` and require it to resolve inside `snapshot`, defeating
/// symlinked subdirectories that redirect a write outside the snapshot tree.
fn ensure_within_snapshot(snapshot: &Path, target: &Path) -> Result<()> {
    let root = snapshot.canonicalize()?;
    let resolved = target.canonicalize()?;
    if !resolved.starts_with(&root) {
        return Err(HubError::Package(format!(
            "artifact path `{}` escapes its snapshot directory",
            target.display()
        )));
    }
    Ok(())
}

fn temp_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    dest.parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{name}.incomplete"))
}

fn is_commit_hash(s: &str) -> bool {
    s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_full_commit_from_headers() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            HEADER_X_REPO_COMMIT,
            reqwest::header::HeaderValue::from_static("55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"),
        );
        assert_eq!(
            commit(&headers, Some("main")).as_deref(),
            Some("55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851")
        );
    }

    #[test]
    fn falls_back_to_revision_when_it_is_a_sha() {
        let headers = reqwest::header::HeaderMap::new();
        let sha = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851";
        assert_eq!(commit(&headers, Some(sha)).as_deref(), Some(sha));
    }

    #[test]
    fn snapshot_dir_matches_hf_layout() {
        let dir = Path::new("/cache");
        let p = snapshot_dir(dir, "convaiinnovations/laya", "deadbeef");
        assert_eq!(
            p,
            Path::new("/cache/models--convaiinnovations--laya/snapshots/deadbeef")
        );
    }

    #[test]
    fn repo_folder_replaces_slash() {
        assert_eq!(repo_folder("org/repo"), "models--org--repo");
    }

    #[test]
    fn content_range_total_is_parsed() {
        assert_eq!(
            parse_content_range_total("bytes 0-49999999/19306216416"),
            Some(19306216416)
        );
        assert_eq!(parse_content_range_total("bytes 0-9/10"), Some(10));
        assert_eq!(parse_content_range_total("bytes 0-9/*"), None);
        assert_eq!(parse_content_range_total("not-a-range"), None);
    }

    #[test]
    fn resolve_url_builds_endpoint_and_revision() {
        let url = resolve_url("org/repo", "model.safetensors", "main");
        assert_eq!(
            url,
            "https://huggingface.co/org/repo/resolve/main/model.safetensors"
        );
    }

    #[test]
    fn temp_path_sits_next_to_dest() {
        let dest = Path::new("/cache/models--o--r/snapshots/abc/model.safetensors");
        assert_eq!(
            temp_path(dest),
            Path::new("/cache/models--o--r/snapshots/abc/model.safetensors.incomplete")
        );
    }

    #[test]
    fn resolve_redirect_joins_relative_location() {
        let base = "https://huggingface.co/org/repo/resolve/main/encoder/config.json";
        let loc = "/api/resolve-cache/models/org/repo/55cf4c4/encoder%2Fconfig.json?etag=%22x%22";
        assert_eq!(
            resolve_redirect(base, loc).unwrap(),
            "https://huggingface.co/api/resolve-cache/models/org/repo/55cf4c4/encoder%2Fconfig.json?etag=%22x%22"
        );
    }

    #[test]
    fn resolve_redirect_keeps_absolute_location() {
        let base = "https://huggingface.co/org/repo/resolve/main/model.safetensors";
        let loc = "https://us.aws.cdn.hf.co/xet-bridge-us/abc/sig";
        assert_eq!(resolve_redirect(base, loc).unwrap(), loc);
    }

    #[test]
    fn commit_hash_check() {
        assert!(is_commit_hash("55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"));
        assert!(!is_commit_hash("main"));
        assert!(!is_commit_hash("deadbeef"));
    }

    fn local_only_opts(cache: &Path, commit: &str) -> ResolveOptions {
        ResolveOptions {
            revision: Some(commit.to_string()),
            cache_dir: Some(cache.to_path_buf()),
            local_files_only: true,
            show_progress: false,
            ..Default::default()
        }
    }

    #[test]
    fn rejects_unsafe_artifact_filenames() {
        for name in [
            "",
            ".",
            "..",
            "../escape.bin",
            "../../escape.bin",
            "a/../../escape.bin",
            "a/./b",
            "/etc/passwd",
            "a\\..\\b",
        ] {
            let err = relative_artifact(name).unwrap_err();
            assert!(
                matches!(err, HubError::Package(_)),
                "`{name}` must produce a Package error, got {err:?}"
            );
        }
    }

    #[test]
    fn accepts_nested_relative_artifact_filenames() {
        let snapshot = Path::new("/cache/models--o--r/snapshots/abc");
        for name in ["model.onnx", "encoder/config.json", "sub/dir/file.bin"] {
            assert_eq!(
                snapshot.join(relative_artifact(name).unwrap()),
                snapshot.join(name)
            );
        }
    }

    #[test]
    fn local_cached_file_rejects_traversal_as_package_error() {
        let cache = tempfile::tempdir().unwrap();
        let commit = "6666666666666666666666666666666666666666";
        let repo_dir = cache.path().join("models--fixture--pkg");
        let snapshot = repo_dir.join("snapshots").join(commit);
        std::fs::create_dir_all(&snapshot).unwrap();
        // A file that `join("../../escape.bin")` resolves to, outside the snapshot.
        let outside = repo_dir.join("escape.bin");
        std::fs::write(&outside, b"planted").unwrap();
        let opts = local_only_opts(cache.path(), commit);
        let err = download_file(
            "fixture/pkg",
            "../../escape.bin",
            Some(commit.into()),
            &opts,
        )
        .unwrap_err();
        assert!(matches!(err, HubError::Package(_)), "got {err:?}");
        assert!(err.to_string().contains("escape.bin"), "got {err}");
        assert!(!cache.path().join("escape.bin").exists());
        assert!(!cache.path().join("escape.bin.incomplete").exists());
        assert!(!snapshot.join("escape.bin").exists());
        assert!(!repo_dir.join("escape.bin.incomplete").exists());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_canonical_escape_via_symlinked_subdir() {
        use std::os::unix::fs::symlink;
        let cache = tempfile::tempdir().unwrap();
        let commit = "7777777777777777777777777777777777777777";
        let snapshot = cache
            .path()
            .join("models--fixture--pkg/snapshots")
            .join(commit);
        std::fs::create_dir_all(&snapshot).unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("tokenizer.json"), b"{}").unwrap();
        symlink(outside.path(), snapshot.join("sub")).unwrap();
        let opts = local_only_opts(cache.path(), commit);
        let err = download_file(
            "fixture/pkg",
            "sub/tokenizer.json",
            Some(commit.into()),
            &opts,
        )
        .unwrap_err();
        assert!(matches!(err, HubError::Package(_)), "got {err:?}");
    }

    #[test]
    fn local_cached_file_accepts_nested_relative_path() {
        let cache = tempfile::tempdir().unwrap();
        let commit = "8888888888888888888888888888888888888888";
        let snapshot = cache
            .path()
            .join("models--fixture--pkg/snapshots")
            .join(commit);
        let nested = snapshot.join("encoder/model.onnx");
        std::fs::create_dir_all(nested.parent().unwrap()).unwrap();
        std::fs::write(&nested, b"weights").unwrap();
        let opts = local_only_opts(cache.path(), commit);
        let got = download_file(
            "fixture/pkg",
            "encoder/model.onnx",
            Some(commit.into()),
            &opts,
        )
        .unwrap();
        assert_eq!(got, nested);
    }
}
