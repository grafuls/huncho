//! HTTP routes for the `huncho` API.

use std::error::Error as _;
use std::io::Read;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::body::{to_bytes, Body, HttpBody};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use http_body_util::LengthLimitError;
use serde::Serialize;
use serde_json::Value;
use serde_path_to_error::Segment;

use huncho_core::contract::SystemOneRequest;
use huncho_core::engine::{EvalOptions, EvalStats, PreparedEvaluation, QualificationStatus};
use huncho_core::error::{Error, LocationSegment, ValidationIssue};

use crate::auth::{check_auth, wants_extensions};
use crate::coalesce::{self, JobResult, Join};
use crate::config::ServerConfig;
use crate::error::{detail_object, map_error, overloaded_status, validation_error};
use crate::metrics::{GaugeGuard, Metrics};
use crate::state::{AppState, ModelHandle};

/// Build the API router for `state`, with bearer auth enforced on every route.
///
/// The API is served as the returned router's fallback so auth runs before
/// routing. Adding routes or a fallback to it would bypass auth or replace the
/// API: register routes here, and `nest` or `merge` the result elsewhere.
pub fn router(state: Arc<AppState>) -> Router {
    let config = state.config.clone();
    let routes = Router::new()
        .route("/v1/systemone", post(systemone))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .with_state(state);
    // Auth wraps the routed service as a whole rather than each route, so it
    // runs before routing and body extraction: rejections are identical for
    // every path and method (no `Allow` header reveals which routes exist).
    Router::new()
        .fallback_service(routes)
        .layer(middleware::from_fn_with_state(config, require_auth))
}

/// Reject requests that fail the configured bearer-token check (API-03).
async fn require_auth(
    State(config): State<Arc<ServerConfig>>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(status) = check_auth(request.headers(), &config) {
        let mut response = detail_object(
            status,
            "unauthorized",
            "invalid or missing Authorization header",
        );
        let headers = response.headers_mut();
        headers.insert(
            http::header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer"),
        );
        // The body is never read, so keep-alive clients must not reuse the
        // connection hyper closes after this response.
        if !request.body().is_end_stream() {
            headers.insert(http::header::CONNECTION, HeaderValue::from_static("close"));
        }
        return response;
    }
    next.run(request).await
}

// ---------------------------------------------------------------------------
// Fallbacks
// ---------------------------------------------------------------------------

async fn not_found() -> Response {
    detail_object(StatusCode::NOT_FOUND, "not_found", "route not found")
}

async fn method_not_allowed() -> Response {
    detail_object(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        "method not allowed",
    )
}

// ---------------------------------------------------------------------------
// POST /v1/systemone
// ---------------------------------------------------------------------------

async fn systemone(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|info| info.0);
    if let Err(retry_after) = state.check_rate_limit(&parts.headers, peer) {
        let mut response = detail_object(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limited",
            "rate limit exceeded",
        );
        let value = HeaderValue::from_str(&retry_after.to_string())
            .unwrap_or_else(|_| HeaderValue::from_static("1"));
        response.headers_mut().insert(header::RETRY_AFTER, value);
        return response;
    }
    if !is_json_content_type(&parts.headers) {
        return detail_object(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "Content-Type must be application/json",
        );
    }
    let encoding = match parse_content_encoding(&parts.headers) {
        Ok(encoding) => encoding,
        Err(response) => return *response,
    };
    let bytes = match read_body(body, encoding, content_length(&parts.headers)).await {
        Ok(bytes) => bytes,
        Err(response) => return *response,
    };
    let value: Value = match parse_json_body(&bytes) {
        Ok(value) => value,
        Err(response) => return *response,
    };
    if let Some(response) = check_nesting_depth(&value) {
        return *response;
    }
    let req = match deserialize_request(&value) {
        Ok(req) => req,
        Err(response) => return *response,
    };
    let issues = req.validate_issues();
    if !issues.is_empty() {
        return validation_error(issues);
    }
    if has_media(&value) {
        return detail_object(
            StatusCode::BAD_REQUEST,
            "unsupported_media",
            "Huncho currently accepts text/JSON state only; images and videos are not supported",
        );
    }

    let model = req.model.clone();
    let start = Instant::now();
    // Clone a model handle, then release the registry before waiting or running
    // inference. Health, metadata and model management remain responsive.
    let engine = match state.resolve_model(&model).await {
        Ok(engine) => engine,
        Err(error) => {
            return detail_object(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_unavailable",
                &error.to_string(),
            )
        }
    };
    let Some(engine) = engine else {
        return validation_error(vec![ValidationIssue::model_not_found(&model)]);
    };
    if state.config.cooperative_prefill
        && (!state.config.prefix_cache
            || !engine.supports_resumable_prefill()
            || engine.replica_engines().len() != 1
            || state.config.max_queued_per_model > 62
            || engine.batch.is_some())
    {
        return map_error(&Error::Unsupported("cooperative prefill requires CPU Kev, prefix reuse, configured chunks, one context, no cross-request collation and at most 62 queued requests".into()));
    }
    if state.config.prefix_cache
        && state.config.max_batch_tokens.is_some()
        && (!engine.supports_fork_batch()
            || (state.config.max_batch_padding_percent > 0 && !engine.supports_padded_fork_batch())
            || engine.batch.is_some())
    {
        return map_error(&Error::Unsupported(
            "cached-branch batching requires CPU Kev, supported suffix padding and no cross-request collation"
                .into(),
        ));
    }
    let opts = engine.serving_options(
        &state.config,
        wants_extensions(&parts.headers) || state.config.default_extensions,
    );
    let qualification_tokens = match engine.serving_qualification_tokens(&state.config) {
        Ok(tokens) => tokens,
        Err(error) => {
            return detail_object(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_unqualified",
                &error.to_string(),
            )
        }
    };
    let admission = match engine.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return detail_object(
                overloaded_status(),
                "queue_full",
                "model inference queue is full",
            )
        }
    };
    let admitted = GaugeGuard::new(&state.metrics.queue_depth);
    let qualification = engine.clone();
    let flight = if engine.flights.enabled() {
        match serde_json::to_vec(&(&req, &opts)) {
            Ok(key) => engine.flights.join(key),
            Err(error) => return map_error(&Error::Json(error)),
        }
    } else {
        None
    };
    let result = match flight {
        Some(Join::Follower(receiver)) => {
            // Followers remain authenticated, independently admitted callers.
            // Their cancellation releases capacity without affecting the job.
            let (_admission, _admitted) = (admission, admitted);
            let _waiting = GaugeGuard::new(&state.metrics.coalesced_waiting);
            state.metrics.requests_coalesced.inc();
            coalesce::wait(receiver).await
        }
        Some(Join::Leader(owner, receiver)) => {
            let metrics = state.metrics.clone();
            tokio::spawn(async move {
                let result = tokio::select! {
                    // If all callers cancel before execution, abandon the
                    // queued job. A running blocking job still owns permits.
                    biased;
                    _ = owner.sender.closed() => return,
                    result = evaluate(engine, req, opts, metrics, admission, admitted) => result,
                };
                owner.complete(result);
            });
            coalesce::wait(receiver).await
        }
        None => {
            evaluate(
                engine,
                req,
                opts,
                state.metrics.clone(),
                admission,
                admitted,
            )
            .await
        }
    };

    // Qualification can be revoked while work/coalesced callers are waiting.
    // Never publish a response under a changed context/profile/environment.
    if let Err(error) =
        qualification.validate_serving_qualification_tokens(&state.config, &qualification_tokens)
    {
        return detail_object(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unqualified",
            &error.to_string(),
        );
    }
    state
        .metrics
        .request_latency
        .with_label_values(&[&model])
        .observe(start.elapsed().as_secs_f64());
    match result.as_ref() {
        JobResult::Finished(Ok(resp)) => {
            state
                .metrics
                .requests_total
                .with_label_values(&[&model])
                .inc();
            (StatusCode::OK, Json(resp)).into_response()
        }
        JobResult::Finished(Err(error)) => map_error(error),
        JobResult::Unavailable => detail_object(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "model inference worker is unavailable",
        ),
        JobResult::WorkerFailed => detail_object(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference_worker_failed",
            "model inference worker failed",
        ),
    }
}

async fn evaluate(
    engine: ModelHandle,
    req: SystemOneRequest,
    opts: EvalOptions,
    metrics: Arc<Metrics>,
    admission: tokio::sync::OwnedSemaphorePermit,
    admitted: GaugeGuard,
) -> Arc<JobResult> {
    let model = req.model.clone();
    let cooperative = opts.cooperative_prefill;
    let (input, preparation_slot, admission, admitted) = if let Some(slots) = &engine.preparation {
        let start = Instant::now();
        let slot = match slots.clone().acquire_owned().await {
            Ok(slot) => slot,
            Err(_) => return Arc::new(JobResult::Unavailable),
        };
        metrics
            .preparation_wait
            .with_label_values(&[&model])
            .observe(start.elapsed().as_secs_f64());
        let backend = engine.engine.clone();
        let preparation_metrics = metrics.clone();
        let preparation_model = model.clone();
        let prepared = tokio::task::spawn_blocking(move || {
            // This job owns admission and preparation capacity through HTTP
            // cancellation. A canceled preparation cannot submit model work.
            let _preparing = GaugeGuard::new(&preparation_metrics.requests_preparing);
            let start = Instant::now();
            let mut stats = EvalStats::default();
            let result = backend.prepare_eval_with_stats(req, opts, &mut stats);
            record_preparation(&preparation_metrics, &stats);
            preparation_metrics
                .preparation_latency
                .with_label_values(&[&preparation_model])
                .observe(start.elapsed().as_secs_f64());
            (result, slot, admission, admitted)
        })
        .await;
        match prepared {
            Ok((Ok(prepared), slot, admission, admitted)) => (
                EvaluationInput::Prepared(prepared),
                Some(slot),
                admission,
                admitted,
            ),
            Ok((Err(error), _, _, _)) => return Arc::new(JobResult::Finished(Err(error))),
            Err(_) => return Arc::new(JobResult::WorkerFailed),
        }
    } else {
        (EvaluationInput::Raw(req, opts), None, admission, admitted)
    };
    let prepared_waiting = preparation_slot
        .as_ref()
        .map(|_| GaugeGuard::new(&metrics.prepared_waiting));
    if cooperative {
        return evaluate_resumable(
            engine,
            input,
            model,
            metrics,
            admission,
            admitted,
            preparation_slot,
            prepared_waiting,
        )
        .await;
    }
    let waiting = GaugeGuard::new(&metrics.requests_waiting);
    let queue_start = Instant::now();
    if let Some(queue) = &engine.batch {
        let EvaluationInput::Prepared(prepared) = input else {
            return Arc::new(JobResult::WorkerFailed);
        };
        return queue
            .submit(
                crate::batch::BatchJob {
                    prepared,
                    model,
                    admission,
                    admitted,
                    waiting,
                    prepared_waiting,
                    preparation_slot,
                    queued: queue_start,
                },
                engine.pool.clone(),
                metrics,
            )
            .await;
    }
    let execution = match engine.pool.acquire().await {
        Ok(permit) => permit,
        Err(_) => {
            return Arc::new(JobResult::Unavailable);
        }
    };
    metrics
        .queue_wait
        .with_label_values(&[&model])
        .observe(queue_start.elapsed().as_secs_f64());
    drop(waiting);
    drop(prepared_waiting);
    let job_model = model.clone();
    let result = tokio::task::spawn_blocking(move || {
        // Permits belong to the job, not the HTTP future. Cancellation cannot
        // admit another evaluation while this one is still using the backend.
        let (_admission, _admitted) = (admission, admitted);
        // Free preparation capacity when execution begins, so the next bounded
        // CPU preparation can overlap this request's unchanged device work.
        drop(preparation_slot);
        let start = Instant::now();
        let mut stats = EvalStats::default();
        let result = match input {
            EvaluationInput::Raw(req, opts) => {
                let result = execution.eval_with_stats(&req, &opts, &mut stats);
                record_preparation(&metrics, &stats);
                result
            }
            EvaluationInput::Prepared(prepared) => {
                execution.eval_prepared_with_stats(prepared, &mut stats)
            }
        };
        record_execution(&metrics, &job_model, &stats);
        metrics
            .evaluation_latency
            .with_label_values(&[&job_model])
            .observe(start.elapsed().as_secs_f64());
        result
    })
    .await;

    Arc::new(match result {
        Ok(result) => JobResult::Finished(result),
        Err(_) => JobResult::WorkerFailed,
    })
}

#[allow(clippy::too_many_arguments)]
async fn evaluate_resumable(
    engine: ModelHandle,
    input: EvaluationInput,
    model: String,
    metrics: Arc<Metrics>,
    mut admission: tokio::sync::OwnedSemaphorePermit,
    mut admitted: GaugeGuard,
    mut preparation_slot: Option<tokio::sync::OwnedSemaphorePermit>,
    mut prepared_waiting: Option<GaugeGuard>,
) -> Arc<JobResult> {
    if engine.replica_engines().len() != 1 || engine.batch.is_some() {
        return Arc::new(JobResult::Finished(Err(Error::Unsupported(
            "cooperative prefill requires one execution context without collation".into(),
        ))));
    }
    let EvaluationInput::Prepared(prepared) = input else {
        return Arc::new(JobResult::Finished(Err(Error::Unsupported(
            "cooperative prefill requires upfront preparation".into(),
        ))));
    };
    let mut cursor = match engine.begin_resumable_evaluation(prepared) {
        Ok(cursor) => cursor,
        Err(error) => return Arc::new(JobResult::Finished(Err(error))),
    };
    let identity = Arc::new(());
    loop {
        let waiting = GaugeGuard::new(&metrics.requests_waiting);
        let queued = Instant::now();
        let execution = match engine.pool.acquire().await {
            Ok(execution) => execution,
            Err(_) => return Arc::new(JobResult::Unavailable),
        };
        metrics
            .queue_wait
            .with_label_values(&[&model])
            .observe(queued.elapsed().as_secs_f64());
        drop(waiting);
        drop(preparation_slot.take());
        drop(prepared_waiting.take());
        let job_metrics = metrics.clone();
        let job_model = model.clone();
        let last_prefill = engine.last_prefill.clone();
        let job_identity = identity.clone();
        // A canceled HTTP future abandons the returned cursor. The current
        // native call still owns every permit; its cursor is dropped only
        // after the kernel completes, releasing partial cache state safely.
        let step = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            let mut stats = EvalStats::default();
            let result = execution.advance_resumable_evaluation(&mut cursor, &mut stats);
            if stats.prefill_calls > 0 {
                if let Ok(mut last) = last_prefill.lock() {
                    if last.as_ref().is_some_and(|(previous, pending)| {
                        *pending
                            && previous
                                .upgrade()
                                .is_some_and(|previous| !Arc::ptr_eq(&previous, &job_identity))
                    }) {
                        stats.prefill_interleaves += 1;
                    }
                    *last = Some((Arc::downgrade(&job_identity), stats.prefill_yields > 0));
                }
            }
            record_execution(&job_metrics, &job_model, &stats);
            job_metrics
                .evaluation_latency
                .with_label_values(&[&job_model])
                .observe(started.elapsed().as_secs_f64());
            // Explicitly release this step's execution lease before returning.
            // FIFO semaphore waiters can run before this request's next chunk.
            drop(execution);
            (cursor, result, admission, admitted)
        })
        .await;
        match step {
            Ok((next, Ok(None), permit, gauge)) => {
                cursor = next;
                admission = permit;
                admitted = gauge;
            }
            Ok((_, result, _, _)) => {
                return Arc::new(JobResult::Finished(
                    result.map(|response| response.unwrap()),
                ))
            }
            Err(_) => return Arc::new(JobResult::WorkerFailed),
        }
    }
}

pub(crate) fn record_execution(metrics: &Metrics, model: &str, stats: &EvalStats) {
    metrics.tokens_prefilled.inc_by(stats.processed_tokens);
    metrics.prefill_calls.inc_by(stats.prefill_calls);
    metrics.chunked_prefills.inc_by(stats.chunked_prefills);
    metrics.prefill_yields.inc_by(stats.prefill_yields);
    metrics
        .prefill_interleaves
        .inc_by(stats.prefill_interleaves);
    metrics
        .model_tokens
        .with_label_values(&[model])
        .inc_by(stats.processed_tokens);
    metrics.fork_count.inc_by(stats.cache_forks);
    metrics
        .persistent_prefix_hits
        .inc_by(stats.persistent_prefix_hits);
    metrics.batch_count.inc_by(stats.batch_calls);
    metrics
        .cross_request_batch_count
        .inc_by(stats.cross_request_batches);
    metrics.padded_batch_count.inc_by(stats.padded_batch_calls);
    metrics.fork_batch_count.inc_by(stats.fork_batch_calls);
    metrics
        .fork_padded_batch_count
        .inc_by(stats.fork_padded_batch_calls);
    metrics.padded_tokens.inc_by(stats.padded_tokens);
    metrics
        .reused_prefix_tokens
        .inc_by(stats.reused_prefix_tokens);
}

// Jobs consume their inputs once. Keeping the owned packet inline avoids a
// transport-only allocation; admitted/preparing job counts bound retention.
#[allow(clippy::large_enum_variant)]
enum EvaluationInput {
    Raw(SystemOneRequest, EvalOptions),
    Prepared(PreparedEvaluation),
}

fn record_preparation(metrics: &Metrics, stats: &EvalStats) {
    metrics.result_cache_hits.inc_by(stats.result_cache_hits);
    metrics.prompt_cache_hits.inc_by(stats.prompt_cache_hits);
    metrics.questions_prepared.inc_by(stats.prepared_questions);
}

// ---------------------------------------------------------------------------
// GET /health
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    uptime_secs: u64,
    models: usize,
    /// Serving mode: `true` when every model must hold fresh labeled
    /// qualification (strict), `false` in the default trial mode.
    strict_qualification: bool,
    /// Per-tier model counts for the currently loaded (eager) registry.
    qualification: QualificationCounts,
}

#[derive(Serialize, Default)]
struct QualificationCounts {
    qualified: usize,
    numerical: usize,
    unqualified: usize,
    unfitted: usize,
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let registry = state.registry.read().await;
    let mut counts = QualificationCounts::default();
    for model in registry.models().values() {
        match model.qualification_status(&state.config) {
            QualificationStatus::Qualified => counts.qualified += 1,
            QualificationStatus::Numerical => counts.numerical += 1,
            QualificationStatus::Unqualified => counts.unqualified += 1,
            QualificationStatus::Unfitted => counts.unfitted += 1,
        }
    }
    let body = HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        uptime_secs: state.started.elapsed().as_secs(),
        models: registry.len(),
        strict_qualification: state.config.require_qualified,
        qualification: counts,
    };
    (StatusCode::OK, Json(body)).into_response()
}

// ---------------------------------------------------------------------------
// GET /v1/models
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ModelsResponse {
    models: Vec<ModelInfo>,
}

#[derive(Serialize)]
struct ModelInfo {
    name: String,
    family: String,
    backend: String,
    dtype: String,
    max_context: usize,
    replicas: usize,
    residency: String,
    /// Serving qualification tier for this model's exact execution profile:
    /// `qualified`, `numerical`, `unqualified` or `unknown` for lazy models
    /// that have not been loaded yet.
    qualification: String,
}

async fn list_models(State(state): State<Arc<AppState>>) -> Response {
    let registry = state.registry.read().await;
    let mut models = Vec::new();
    for (name, model) in registry.models() {
        models.push(ModelInfo {
            name: name.clone(),
            family: model.family().to_string(),
            backend: model.backend_id().to_string(),
            dtype: model.dtype().to_string(),
            max_context: model.manifest().backbone.max_context,
            replicas: model.replica_engines().len(),
            residency: "eager".into(),
            qualification: model.qualification_status(&state.config).as_str().into(),
        });
    }
    models.extend(
        registry
            .lazy_descriptions()
            .into_iter()
            .map(|model| ModelInfo {
                name: model.name,
                family: model.family.to_string(),
                backend: model.backend.to_string(),
                dtype: model.dtype,
                max_context: model.max_context,
                replicas: model.replicas,
                residency: model.residency,
                qualification: "unknown".into(),
            }),
    );
    models.sort_by(|a, b| a.name.cmp(&b.name));
    (StatusCode::OK, Json(ModelsResponse { models })).into_response()
}

// ---------------------------------------------------------------------------
// GET /metrics
// ---------------------------------------------------------------------------

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = state.metrics.render();
    (
        StatusCode::OK,
        [(http::header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        body,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Request body helpers
// ---------------------------------------------------------------------------

/// TypeSafe's documented maximum body size: 32 MiB, applied to both the
/// compressed and decompressed request body.
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum object/array nesting in `state`, `instructions`, and `criteria`.
const MAX_NESTING_DEPTH: usize = 64;
/// 2^23 bytes = 8 MiB maximum zstd back-reference window.
const MAX_ZSTD_WINDOW_LOG: u32 = 23;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyEncoding {
    Identity,
    Gzip,
    Zstd,
}

fn is_json_content_type(headers: &HeaderMap) -> bool {
    let Some(value) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let media_type = value.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

fn parse_content_encoding(headers: &HeaderMap) -> Result<BodyEncoding, Box<Response>> {
    let mut tokens = Vec::new();
    for value in headers.get_all(header::CONTENT_ENCODING) {
        let Ok(value) = value.to_str() else {
            return Err(unsupported_content_encoding());
        };
        for token in value.split(',') {
            let token = token.trim();
            if token.is_empty() {
                return Err(unsupported_content_encoding());
            }
            tokens.push(token.to_ascii_lowercase());
        }
    }
    match tokens.as_slice() {
        [] => Ok(BodyEncoding::Identity),
        [token] => match token.as_str() {
            "gzip" | "x-gzip" => Ok(BodyEncoding::Gzip),
            "zstd" => Ok(BodyEncoding::Zstd),
            _ => Err(unsupported_content_encoding()),
        },
        _ => Err(unsupported_content_encoding()),
    }
}

fn unsupported_content_encoding() -> Box<Response> {
    Box::new(detail_object(
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "unsupported_content_encoding",
        "Content-Encoding must be absent or a single gzip, x-gzip, or zstd layer",
    ))
}

fn content_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn payload_too_large() -> Box<Response> {
    Box::new(detail_object(
        StatusCode::PAYLOAD_TOO_LARGE,
        "payload_too_large",
        "request body exceeds the 32 MiB limit",
    ))
}

fn invalid_request(message: &str) -> Box<Response> {
    Box::new(detail_object(
        StatusCode::BAD_REQUEST,
        "invalid_request",
        message,
    ))
}

async fn read_body(
    body: Body,
    encoding: BodyEncoding,
    content_length: Option<u64>,
) -> Result<Bytes, Box<Response>> {
    if content_length.is_some_and(|length| length > MAX_BODY_BYTES as u64) {
        return Err(payload_too_large());
    }
    let compressed = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => {
            if error
                .source()
                .is_some_and(|source| source.is::<LengthLimitError>())
            {
                return Err(payload_too_large());
            }
            return Err(invalid_request("failed to read request body"));
        }
    };
    match encoding {
        BodyEncoding::Identity => Ok(compressed),
        BodyEncoding::Gzip => decompress_gzip(&compressed),
        BodyEncoding::Zstd => decompress_zstd(&compressed),
    }
}

fn decompress_gzip(bytes: &[u8]) -> Result<Bytes, Box<Response>> {
    let decoder = flate2::read::GzDecoder::new(bytes);
    let mut output = Vec::new();
    decoder
        .take((MAX_BODY_BYTES as u64) + 1)
        .read_to_end(&mut output)
        .map_err(|_| invalid_request("malformed gzip request body"))?;
    if output.len() > MAX_BODY_BYTES {
        return Err(payload_too_large());
    }
    Ok(Bytes::from(output))
}

fn decompress_zstd(bytes: &[u8]) -> Result<Bytes, Box<Response>> {
    let mut decoder = zstd::stream::read::Decoder::new(bytes)
        .map_err(|_| invalid_request("malformed zstd request body"))?;
    decoder
        .window_log_max(MAX_ZSTD_WINDOW_LOG)
        .map_err(|_| invalid_request("malformed zstd request body"))?;
    let mut output = Vec::new();
    decoder
        .take((MAX_BODY_BYTES as u64) + 1)
        .read_to_end(&mut output)
        .map_err(|_| invalid_request("malformed zstd request body"))?;
    if output.len() > MAX_BODY_BYTES {
        return Err(payload_too_large());
    }
    Ok(Bytes::from(output))
}

fn parse_json_body(bytes: &Bytes) -> Result<Value, Box<Response>> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(invalid_request(
            "request body must not start with a UTF-8 BOM",
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| invalid_request("request body must be valid UTF-8"))?;
    serde_json::from_str(text)
        .map_err(|error| invalid_request(&format!("invalid JSON body: {error}")))
}

fn nesting_depth(value: &Value) -> usize {
    match value {
        Value::Array(items) => 1 + items.iter().map(nesting_depth).max().unwrap_or_default(),
        Value::Object(map) => 1 + map.values().map(nesting_depth).max().unwrap_or_default(),
        _ => 0,
    }
}

fn check_nesting_depth(value: &Value) -> Option<Box<Response>> {
    if let Some(state) = value.get("state") {
        if nesting_depth(state) > MAX_NESTING_DEPTH {
            return Some(invalid_request(&format!(
                "`state` exceeds the maximum nesting depth of {MAX_NESTING_DEPTH}"
            )));
        }
    }
    if let Some(questions) = value.get("questions").and_then(Value::as_object) {
        for (id, question) in questions {
            if let Some(instructions) = question.get("instructions") {
                if nesting_depth(instructions) > MAX_NESTING_DEPTH {
                    return Some(invalid_request(&format!(
                        "question `{id}` instructions exceed the maximum nesting depth of {MAX_NESTING_DEPTH}"
                    )));
                }
            }
            if let Some(criteria) = question.get("criteria") {
                if nesting_depth(criteria) > MAX_NESTING_DEPTH {
                    return Some(invalid_request(&format!(
                        "question `{id}` criteria exceed the maximum nesting depth of {MAX_NESTING_DEPTH}"
                    )));
                }
            }
        }
    }
    None
}

fn missing_issue(loc: Vec<LocationSegment>) -> ValidationIssue {
    ValidationIssue::new(loc, "Field required", "missing", "invalid_request")
}

fn with_key(loc: &[LocationSegment], key: &str) -> Vec<LocationSegment> {
    let mut loc = loc.to_vec();
    loc.push(LocationSegment::key(key));
    loc
}

fn shape_issues(value: &Value) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    let Some(root) = value.as_object() else {
        issues.push(ValidationIssue::type_error(
            vec!["body".into()],
            "request body must be a JSON object",
        ));
        return issues;
    };
    let root_base = vec![LocationSegment::key("body")];
    if !root.contains_key("state") {
        issues.push(missing_issue(with_key(&root_base, "state")));
    }
    match root.get("model") {
        None => issues.push(missing_issue(with_key(&root_base, "model"))),
        Some(Value::String(_)) => {}
        Some(_) => issues.push(ValidationIssue::type_error(
            with_key(&root_base, "model"),
            "`model` must be a string",
        )),
    }
    match root.get("questions") {
        None => issues.push(missing_issue(with_key(&root_base, "questions"))),
        Some(Value::Object(questions)) => {
            for (id, question) in questions {
                check_question_shape(id, question, &mut issues);
            }
        }
        Some(_) => issues.push(ValidationIssue::type_error(
            with_key(&root_base, "questions"),
            "`questions` must be an object",
        )),
    }
    issues
}

fn check_question_shape(id: &str, question: &Value, issues: &mut Vec<ValidationIssue>) {
    let base = vec![
        LocationSegment::key("body"),
        LocationSegment::key("questions"),
        LocationSegment::key(id),
    ];
    let Some(question) = question.as_object() else {
        issues.push(ValidationIssue::type_error(
            base,
            "question must be an object",
        ));
        return;
    };
    let kind = match question.get("type") {
        None => {
            issues.push(missing_issue(with_key(&base, "type")));
            return;
        }
        Some(Value::String(kind)) => kind.as_str(),
        Some(_) => {
            issues.push(ValidationIssue::type_error(
                with_key(&base, "type"),
                "`type` must be a string",
            ));
            return;
        }
    };
    match kind {
        "choice" | "score" | "noul" => {}
        _ => {
            issues.push(ValidationIssue::value_error(
                with_key(&base, "type"),
                format!("unknown question type `{kind}`"),
            ));
            return;
        }
    }
    if !question.contains_key("instructions") {
        issues.push(missing_issue(with_key(&base, "instructions")));
    }
    let criteria = with_key(&base, "criteria");
    match kind {
        "choice" => {
            if let Some(criteria_value) = question.get("criteria") {
                if !criteria_value.is_object() {
                    issues.push(ValidationIssue::type_error(
                        criteria,
                        "`criteria` must be an object",
                    ));
                }
            }
        }
        "score" => match question.get("criteria") {
            None => issues.push(missing_issue(criteria)),
            Some(Value::Array(_)) => {}
            Some(_) => issues.push(ValidationIssue::type_error(
                criteria,
                "`criteria` must be an array",
            )),
        },
        "noul" => {
            if let Some(criteria_value) = question.get("criteria") {
                if !criteria_value.is_null() && !criteria_value.is_object() {
                    issues.push(ValidationIssue::type_error(
                        criteria,
                        "`criteria` must be an object",
                    ));
                }
            }
        }
        _ => {}
    }
}

fn deserialize_request(value: &Value) -> Result<SystemOneRequest, Box<Response>> {
    let issues = shape_issues(value);
    if !issues.is_empty() {
        return Err(Box::new(validation_error(issues)));
    }
    serde_path_to_error::deserialize::<_, SystemOneRequest>(value).map_err(|error| {
        let mut loc = vec![LocationSegment::key("body")];
        for segment in error.path().iter() {
            match segment {
                Segment::Seq { index } => loc.push(LocationSegment::index(*index)),
                Segment::Map { key } => loc.push(LocationSegment::key(key.clone())),
                Segment::Enum { variant } => loc.push(LocationSegment::key(variant.clone())),
                Segment::Unknown => {}
            }
        }
        Box::new(validation_error(vec![ValidationIssue::new(
            loc,
            error.to_string(),
            "value_error",
            "invalid_request",
        )]))
    })
}

fn has_media(value: &Value) -> bool {
    ["images", "videos"]
        .iter()
        .any(|key| value.get(*key).is_some_and(|media| !media.is_null()))
}
