//! HTTP integration tests for the Jev `/v1/systemone` API (API-01/02/03/05).
//!
//! These drive the [`router()`] directly with `tower::ServiceExt::oneshot` (no
//! real socket) and assert the wire contract: typed answers, keys, health,
//! model listing, 422 on unknown model, 401 on missing/wrong auth, and opt-in
//! engine extensions.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use huncho_api::{AppState, Metrics, ModelRegistry, ServerConfig};
use huncho_backend::MockBackend;
use huncho_core::backend::Backend;
use huncho_core::engine::Engine;
use huncho_core::head::HeadParams;
use huncho_core::manifest::{
    self, Backbone, BackboneSource, BackendId, CalibrationConfig, CalibrationEntry,
    CalibrationStatus, ConfidenceDef, Family, HeadConfig, HeadKind, ModelManifest, PromptContract,
};
use huncho_core::tokenizer::{SimpleTokenizer, Tokenizer};
use serde_json::{json, Value};
use tower::ServiceExt;

fn mock_engine(name: &str) -> Engine {
    engine_with_backend(
        name,
        Box::new(
            MockBackend::with_vocab(4096)
                .with_backend(BackendId::Onnx)
                .with_dtype("fp32"),
        ),
    )
}

fn engine_with_backend(name: &str, backend: Box<dyn Backend>) -> Engine {
    engine_with_parts(name, backend, Box::new(SimpleTokenizer::new(32768)))
}

fn engine_with_parts(
    name: &str,
    backend: Box<dyn Backend>,
    tokenizer: Box<dyn Tokenizer>,
) -> Engine {
    let manifest = ModelManifest {
        schema_version: manifest::MANIFEST_SCHEMA_VERSION.into(),
        name: name.into(),
        family: Family::F1,
        backbone: Backbone {
            source: BackboneSource::Hf {
                repo: "mock/placeholder".into(),
                revision: "main".into(),
            },
            artifacts: Default::default(),
            hidden_size: 64,
            max_context: 512,
            tokenizer: None,
        },
        adapter: None,
        f3: None,
        head: HeadConfig {
            kind: HeadKind::OptionMarker,
            weights: "head.safetensors".into(),
            width: 1,
            pointer_offset: None,
        },
        prompt_contract: PromptContract {
            template: "f1-v1".into(),
            option_marker_tokens: vec!["<option:0>".into()],
            state_budget: 256,
            head_budget: 256,
            max_options: 255,
            contract_hash: "test-hash".into(),
            max_len: 512,
            head_max_len: 192,
        },
        calibration: CalibrationConfig {
            default: CalibrationEntry {
                temperature: 1.0,
                per_type_temperatures: None,
                temperature_by_options: None,
                confidence: ConfidenceDef::Peak,
                status: CalibrationStatus::Fit,
            },
            entries: Default::default(),
            eval_set_hash: None,
        },
        reference: None,
        capabilities: Default::default(),
    };
    manifest.validate().unwrap();

    Engine::new(
        manifest,
        backend,
        tokenizer,
        HeadParams::default(),
        BackendId::Onnx,
        "fp32",
    )
    .unwrap()
}

fn state(auth_token: Option<&str>) -> Arc<AppState> {
    let mut registry = ModelRegistry::new();
    registry.insert("mock-laya", mock_engine("mock-laya"));
    let config = ServerConfig {
        bind: "127.0.0.1:0".into(),
        auth_token: auth_token.map(|s| s.to_string()),
        metrics: true,
        default_extensions: false,
        max_queued_per_model: 32,
        max_prepared_per_model: 0,
        coalesce_bytes: 0,
        prefix_cache: false,
        cooperative_prefill: false,
        persistent_prefix_bytes: 0,
        max_batch_tokens: None,
        max_batch_padding_percent: 0,
        batch_max_requests: None,
        batch_wait_ms: 2,
        candidate_readout: false,
        require_qualified: false,
        rate_limit_per_minute: 0,
    };
    Arc::new(AppState::new(config, registry, Metrics::new()))
}

fn lazy_description(name: &str) -> huncho_api::ModelDescription {
    huncho_api::ModelDescription {
        name: name.into(),
        family: Family::F1,
        backend: BackendId::Onnx,
        dtype: "fp32".into(),
        max_context: 512,
        replicas: 1,
        residency: "cold".into(),
    }
}

#[tokio::test]
async fn lazy_http_auth_validation_and_idle_batch_workers_preserve_residency_limits() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    struct Batched(MockBackend);
    impl Backend for Batched {
        fn id(&self) -> BackendId {
            self.0.id()
        }
        fn capabilities(&self) -> huncho_core::backend::Capabilities {
            self.0.capabilities()
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn forward(
            &mut self,
            input: huncho_core::backend::ForwardInput,
        ) -> huncho_core::Result<huncho_core::backend::ForwardOutput> {
            self.0.forward(input)
        }
        fn forward_batch(
            &mut self,
            inputs: Vec<huncho_core::backend::ForwardInput>,
        ) -> huncho_core::Result<Vec<huncho_core::backend::ForwardOutput>> {
            inputs
                .into_iter()
                .map(|input| self.0.forward(input))
                .collect()
        }
        fn fork(
            &mut self,
            handle: huncho_core::backend::CacheHandle,
        ) -> huncho_core::Result<huncho_core::backend::CacheHandle> {
            self.0.fork(handle)
        }
    }
    let loads = Arc::new(AtomicUsize::new(0));
    let count = loads.clone();
    let mut registry = ModelRegistry::new();
    registry.enable_lazy(1, Duration::from_millis(2)).unwrap();
    registry
        .register_lazy(lazy_description("mock-laya"), move || {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(vec![Arc::new(engine_with_backend(
                "mock-laya",
                Box::new(Batched(MockBackend::with_vocab(4096))),
            ))])
        })
        .unwrap();
    let config = ServerConfig {
        auth_token: Some("fixture-secret".into()),
        batch_max_requests: Some(2),
        max_batch_tokens: Some(4096),
        ..Default::default()
    };
    let state = Arc::new(AppState::new(config, registry, Metrics::new()));
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let mut invalid = choice_request();
    invalid["questions"] = json!({});
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(invalid),
        Some("fixture-secret"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    let (first, second) = tokio::join!(
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            Some("fixture-secret"),
            false
        ),
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            Some("fixture-secret"),
            false
        ),
    );
    assert_eq!(first.0, StatusCode::OK);
    assert_eq!(second, first);
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(state.metrics.cross_request_batch_count.get() > 0);
    tokio::time::sleep(Duration::from_millis(8)).await;
    assert_eq!(
        state.evict_idle_models().await,
        1,
        "an idle collation worker must not retain weights"
    );
}

#[tokio::test]
async fn lazy_residency_bounds_slots_and_never_unloads_external_contexts() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    let loads = Arc::new(AtomicUsize::new(0));
    let mut registry = ModelRegistry::new();
    registry.enable_lazy(1, Duration::from_millis(2)).unwrap();
    for name in ["cold-a", "cold-b"] {
        let loads = loads.clone();
        registry
            .register_lazy(lazy_description(name), move || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(vec![Arc::new(mock_engine(name))])
            })
            .unwrap();
    }
    assert_eq!(registry.names(), ["cold-a", "cold-b"]);
    assert_eq!(registry.len(), 2);
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    let state = AppState::new(ServerConfig::default(), registry, Metrics::new());
    assert!(state.resolve_model("absent").await.unwrap().is_none());
    let a = state.resolve_model("cold-a").await.unwrap().unwrap();
    let retained = a.replica_engines()[0].clone();
    assert!(state.resolve_model("cold-b").await.is_err());
    drop(a);
    // No ModelHandle survives, but an external engine still owns all weights.
    assert!(state.resolve_model("cold-b").await.is_err());
    tokio::time::sleep(Duration::from_millis(4)).await;
    assert_eq!(state.evict_idle_models().await, 0);
    drop(retained);
    let b = state.resolve_model("cold-b").await.unwrap().unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 2);
    assert_eq!(
        state.registry.read().await.lazy_descriptions()[0].residency,
        "cold"
    );
    drop(b);
    tokio::time::sleep(Duration::from_millis(4)).await;
    assert_eq!(state.evict_idle_models().await, 1);
    let reloaded = state.resolve_model("cold-a").await.unwrap().unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 3);
    assert_eq!(reloaded.dtype(), "fp32");
}

#[tokio::test]
async fn canceled_cold_load_keeps_its_reservation_and_one_shared_factory() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    let loads = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(std::sync::Barrier::new(2));
    let mut registry = ModelRegistry::new();
    registry.enable_lazy(1, Duration::from_secs(300)).unwrap();
    let started = loads.clone();
    let finish = release.clone();
    registry
        .register_lazy(lazy_description("cold-a"), move || {
            started.fetch_add(1, Ordering::SeqCst);
            finish.wait();
            Ok(vec![Arc::new(mock_engine("cold-a"))])
        })
        .unwrap();
    registry
        .register_lazy(lazy_description("cold-b"), || {
            Ok(vec![Arc::new(mock_engine("cold-b"))])
        })
        .unwrap();
    let state = Arc::new(AppState::new(
        ServerConfig::default(),
        registry,
        Metrics::new(),
    ));
    let owner = state.clone();
    let canceled = tokio::spawn(async move { owner.resolve_model("cold-a").await });
    tokio::time::timeout(Duration::from_secs(2), async {
        while loads.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    canceled.abort();
    assert!(canceled.await.err().unwrap().is_cancelled());
    assert!(state.resolve_model("cold-b").await.is_err());
    let owner = state.clone();
    let follower = tokio::spawn(async move { owner.resolve_model("cold-a").await });
    tokio::task::yield_now().await;
    tokio::task::spawn_blocking(move || release.wait())
        .await
        .unwrap();
    let loaded = tokio::time::timeout(Duration::from_secs(2), follower)
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert_eq!(loaded.manifest().name, "cold-a");
    assert_eq!(
        state.registry.read().await.lazy_descriptions()[0].residency,
        "resident"
    );
}

#[tokio::test]
async fn cold_waiters_are_bounded_and_failed_or_substituted_factories_are_not_retried() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    let mut registry = ModelRegistry::new();
    registry.enable_lazy(1, Duration::from_secs(300)).unwrap();
    let loads = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(std::sync::Barrier::new(2));
    let count = loads.clone();
    let finish = release.clone();
    registry
        .register_lazy(lazy_description("cold-a"), move || {
            count.fetch_add(1, Ordering::SeqCst);
            finish.wait();
            // An otherwise valid CPU engine cannot silently replace the model.
            Ok(vec![Arc::new(mock_engine("substitute"))])
        })
        .unwrap();
    registry
        .register_lazy(lazy_description("panic"), || {
            panic!("factory fixture failure")
        })
        .unwrap();
    let config = ServerConfig {
        max_queued_per_model: 0,
        ..Default::default()
    };
    let state = Arc::new(AppState::new(config, registry, Metrics::new()));
    let owner = state.clone();
    let first = tokio::spawn(async move { owner.resolve_model("cold-a").await });
    tokio::time::timeout(Duration::from_secs(2), async {
        while loads.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let error = state
        .resolve_model("cold-a")
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("waiting queue is full"));
    tokio::task::spawn_blocking(move || release.wait())
        .await
        .unwrap();
    assert!(first.await.unwrap().is_err());
    assert!(state.resolve_model("cold-a").await.is_err());
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(state.resolve_model("panic").await.is_err());
    assert!(state.resolve_model("panic").await.is_err());
    assert!(state
        .registry
        .read()
        .await
        .lazy_descriptions()
        .iter()
        .all(|description| description.residency == "failed"));
}

async fn send(
    state: Arc<AppState>,
    method: Method,
    uri: &str,
    body: Option<Value>,
    auth: Option<&str>,
    ext: bool,
) -> (StatusCode, Value) {
    let app = router_with_state(state);
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = auth {
        builder = builder.header("authorization", format!("Bearer {tok}"));
    }
    if ext {
        builder = builder.header("x-huncho-extensions", "1");
    }
    let req = match body {
        Some(b) => builder
            .header("content-type", "application/json")
            .body(Body::from(b.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, v)
}

fn router_with_state(state: Arc<AppState>) -> axum::Router {
    huncho_api::router(state)
}

async fn send_raw(
    state: Arc<AppState>,
    method: Method,
    uri: &str,
    auth: Option<&str>,
) -> (StatusCode, String) {
    let app = router_with_state(state);
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = auth {
        builder = builder.header("authorization", format!("Bearer {tok}"));
    }
    let req = builder.body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn send_parts(
    state: Arc<AppState>,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Body,
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let app = router_with_state(state);
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(body).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, headers, bytes.to_vec())
}

fn choice_request() -> Value {
    json!({
        "state": "The customer wants a refund because the shoes are too small.",
        "model": "mock-laya",
        "questions": {
            "department": {
                "type": "choice",
                "instructions": "Which team handles this?",
                "criteria": { "returns": "The customer wants money back", "billing": "Charge problem" }
            }
        }
    })
}

#[tokio::test]
async fn rejects_media_instead_of_silently_discarding_it() {
    for field in ["images", "videos"] {
        let mut request = choice_request();
        request[field] = json!(["media"]);
        let (status, body) = send(
            state(None),
            Method::POST,
            "/v1/systemone",
            Some(request),
            None,
            false,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["detail"]["code"], "unsupported_media");
    }
}

#[tokio::test]
async fn metrics_exposes_prometheus_registry() {
    // Issue a request first so the metrics counters are non-empty.
    let s = state(None);
    let (_, _) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    let (status, text) = send_raw(s, Method::GET, "/metrics", None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(text.contains("huncho_requests_total"));
    assert!(text.contains("huncho_request_latency_seconds"));
    assert!(text.contains("# TYPE huncho_requests_total counter"));
}

#[tokio::test]
async fn exact_result_cache_preserves_extensions_auth_and_physical_metrics() {
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        mock_engine("mock-laya").with_result_cache(1024 * 1024),
    );
    let s = Arc::new(AppState::new(
        ServerConfig {
            auth_token: Some("secret".into()),
            ..Default::default()
        },
        registry,
        Metrics::new(),
    ));
    let (status, first) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let physical_tokens = s.metrics.tokens_prefilled.get();
    assert!(physical_tokens > 0);
    let (status, second) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(first, second);
    assert_eq!(s.metrics.tokens_prefilled.get(), physical_tokens);
    assert_eq!(s.metrics.result_cache_hits.get(), 1);
    let (status, _) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(s.metrics.result_cache_hits.get(), 1);
    let (_, extended) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        true,
    )
    .await;
    assert!(extended["extensions"]["raw_logits"].is_object());
    assert_eq!(s.metrics.result_cache_hits.get(), 1);
    let (_, repeated) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        true,
    )
    .await;
    assert_eq!(extended, repeated);
    assert_eq!(s.metrics.result_cache_hits.get(), 2);
    assert_eq!(s.metrics.tokens_prefilled.get(), 2 * physical_tokens);
}

#[tokio::test]
async fn health_reports_ok_model_count_and_qualification_readout() {
    let (status, body) = send(state(None), Method::GET, "/health", None, None, false).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["models"], 1);
    // Default serving mode is trial; the mock engine needs no outcome
    // qualification, so it reports fully qualified.
    assert_eq!(body["strict_qualification"], false);
    assert_eq!(body["qualification"]["qualified"], 1);
    assert_eq!(body["qualification"]["unqualified"], 0);
}

#[tokio::test]
async fn prepared_prompt_hits_keep_physical_metrics_and_authentication() {
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        mock_engine("mock-laya").with_prompt_cache(1024 * 1024),
    );
    let state = Arc::new(AppState::new(
        ServerConfig {
            auth_token: Some("secret".into()),
            ..Default::default()
        },
        registry,
        Metrics::new(),
    ));
    let mut first = None;
    let mut tokens = 0;
    for iteration in 0..2 {
        let (status, response) = send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            Some("secret"),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        if let Some(first) = &first {
            assert_eq!(&response, first);
        } else {
            first = Some(response);
            tokens = state.metrics.tokens_prefilled.get();
        }
        assert!(tokens > 0);
        assert_eq!(
            state.metrics.tokens_prefilled.get(),
            tokens * (iteration + 1)
        );
        assert_eq!(state.metrics.prompt_cache_hits.get(), iteration);
        assert_eq!(state.metrics.result_cache_hits.get(), 0);
    }
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(state.metrics.tokens_prefilled.get(), 2 * tokens);
    assert_eq!(state.metrics.prompt_cache_hits.get(), 1);
    let (status, response) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(response["extensions"]["raw_logits"].is_object());
    assert_eq!(state.metrics.tokens_prefilled.get(), 3 * tokens);
    assert_eq!(state.metrics.prompt_cache_hits.get(), 2);
    assert!(state
        .metrics
        .render()
        .contains("huncho_prompt_cache_hits 2"));
}

#[tokio::test]
async fn list_models_reports_registered_model() {
    let (status, body) = send(state(None), Method::GET, "/v1/models", None, None, false).await;
    assert_eq!(status, StatusCode::OK);
    let models = body["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["name"], "mock-laya");
    assert_eq!(models[0]["family"], "F1");
    assert_eq!(models[0]["backend"], "onnx");
    assert_eq!(models[0]["dtype"], "fp32");
    assert_eq!(models[0]["qualification"], "qualified");
}

#[tokio::test]
async fn choice_returns_summing_distribution() {
    let (status, body) = send(
        state(None),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let probs = &body["answers"]["department"]["probabilities"];
    let p_billing = probs["billing"].as_f64().unwrap();
    let p_returns = probs["returns"].as_f64().unwrap();
    assert!((p_billing + p_returns - 1.0).abs() < 1e-5);
    let choice = body["answers"]["department"]["choice"].as_str().unwrap();
    assert!(choice == "billing" || choice == "returns");
    assert!(
        body["answers"]["department"]["confidence"]
            .as_f64()
            .unwrap()
            >= 0.0
    );
    assert!(
        body["answers"]["department"]["confidence"]
            .as_f64()
            .unwrap()
            <= 1.0
    );
    assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(body["usage"]["output_tokens"].as_u64().unwrap(), 0);
}

#[tokio::test]
async fn noul_and_score_questions_serve() {
    let req = json!({
        "state": "A user asks whether their account was charged twice.",
        "model": "mock-laya",
        "questions": {
            "is_refund": {
                "type": "noul",
                "instructions": "Is the customer requesting a refund?",
                "criteria": { "true": "Asks for money back", "false": "Does not ask" }
            },
            "severity": {
                "type": "score",
                "instructions": "Rate severity",
                "criteria": ["Low", "Moderate", "High"]
            }
        }
    });
    let (status, body) = send(
        state(None),
        Method::POST,
        "/v1/systemone",
        Some(req),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let noul = body["answers"]["is_refund"]["noul"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&noul));
    assert_eq!(body["answers"]["is_refund"]["type"], "noul");
    let sev = &body["answers"]["severity"];
    assert_eq!(sev["type"], "score");
    let score = sev["score"].as_f64().unwrap();
    assert!((0.0..=2.0).contains(&score));
    assert!(sev["legend"].is_object());
}

#[tokio::test]
async fn unknown_model_returns_422() {
    let mut req = choice_request();
    req["model"] = json!("does-not-exist");
    let (status, body) = send(
        state(None),
        Method::POST,
        "/v1/systemone",
        Some(req),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let detail = body["detail"].as_array().expect("validation detail array");
    assert_eq!(detail[0]["loc"], json!(["body", "model"]));
    assert_eq!(detail[0]["type"], "model_not_found");
    assert_eq!(detail[0]["ctx"]["code"], "model_not_found");
}

#[tokio::test]
async fn missing_auth_token_returns_401() {
    let s = state(Some("secret"));
    // no Authorization header
    let (status, _) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // wrong token
    let (status, _) = send(
        s.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("wrong"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // correct token
    let (status, body) = send(
        s,
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["answers"].is_object());
}

fn bare_request(method: Method, uri: &str, auth: Option<&str>, body: &str) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(value) = auth {
        builder = builder.header("authorization", value);
    }
    if !body.is_empty() {
        builder = builder.header("content-type", "application/json");
    }
    builder.body(Body::from(body.to_owned())).unwrap()
}

#[tokio::test]
async fn every_route_requires_the_configured_token() {
    let s = state(Some("secret"));
    let choice = choice_request().to_string();
    // Inference last: no denied request may run the model.
    let routes = [
        (Method::GET, "/health", ""),
        (Method::GET, "/v1/models", ""),
        (Method::GET, "/metrics", ""),
        (Method::POST, "/v1/systemone", choice.as_str()),
    ];
    for (method, uri, body) in routes {
        for auth in [
            None,
            Some("Bearer wrong"),
            Some("Basic c2VjcmV0"),
            Some("secret"),
        ] {
            let response = router_with_state(s.clone())
                .oneshot(bare_request(method.clone(), uri, auth, body))
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {uri} {auth:?}"
            );
            assert_eq!(response.headers()["www-authenticate"], "Bearer");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let error: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(error["detail"]["code"], "unauthorized");
        }
        assert_eq!(s.metrics.tokens_prefilled.get(), 0);
        let response = router_with_state(s.clone())
            .oneshot(bare_request(
                method.clone(),
                uri,
                Some("Bearer secret"),
                body,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{method} {uri}");
    }
}

#[tokio::test]
async fn authentication_precedes_routing_and_body_parsing() {
    let s = state(Some("secret"));
    let mut unknown_model = choice_request();
    unknown_model["model"] = json!("does-not-exist");
    let unknown_model = unknown_model.to_string();
    let cases = [
        (
            Method::POST,
            "/v1/systemone",
            "{not json",
            StatusCode::BAD_REQUEST,
        ),
        (
            Method::POST,
            "/v1/systemone",
            unknown_model.as_str(),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            Method::GET,
            "/v1/systemone",
            "",
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            Method::DELETE,
            "/health",
            "",
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (Method::HEAD, "/health", "", StatusCode::OK),
        (Method::GET, "/health/", "", StatusCode::NOT_FOUND),
        (Method::GET, "/v1/unknown", "", StatusCode::NOT_FOUND),
    ];
    // A rejection must not reveal whether the path or method exists; only an
    // unread request body adds `Connection: close`.
    let unknown = router_with_state(s.clone())
        .oneshot(bare_request(Method::GET, "/v1/unknown", None, ""))
        .await
        .unwrap();
    assert!(unknown.headers().get("allow").is_none());
    assert!(unknown.headers().get("connection").is_none());
    for (method, uri, body, authorized) in cases {
        let denied = router_with_state(s.clone())
            .oneshot(bare_request(method.clone(), uri, None, body))
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED, "{method} {uri}");
        let mut headers = denied.headers().clone();
        let close = headers.remove("connection");
        assert_eq!(close.is_some(), !body.is_empty(), "{method} {uri}");
        assert!(close.is_none_or(|value| value == "close"));
        assert_eq!(&headers, unknown.headers(), "{method} {uri}");
        let allowed = router_with_state(s.clone())
            .oneshot(bare_request(
                method.clone(),
                uri,
                Some("Bearer secret"),
                body,
            ))
            .await
            .unwrap();
        assert_eq!(allowed.status(), authorized, "{method} {uri}");
        if authorized == StatusCode::METHOD_NOT_ALLOWED {
            assert!(allowed.headers().contains_key("allow"), "{method} {uri}");
        }
    }
}

#[tokio::test]
async fn routes_stay_open_when_no_token_is_configured() {
    let s = state(None);
    for uri in ["/health", "/v1/models", "/metrics"] {
        for auth in [None, Some("Bearer anything")] {
            let response = router_with_state(s.clone())
                .oneshot(bare_request(Method::GET, uri, auth, ""))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{uri} {auth:?}");
            assert!(response.headers().get("www-authenticate").is_none());
        }
    }
}

#[tokio::test]
async fn extensions_returned_only_when_requested() {
    // Default: no extensions.
    let (_, body) = send(
        state(None),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert!(body.get("extensions").is_none());

    // Opt in via header.
    let (_, body) = send(
        state(None),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        true,
    )
    .await;
    let ext = body["extensions"].as_object().unwrap();
    assert_eq!(ext["backend"], "onnx");
    assert_eq!(ext["dtype"], "fp32");
    assert_eq!(ext["calibration_status"], "fit");
    assert!(ext["prompt_contract_hash"]
        .as_str()
        .unwrap()
        .contains("test-hash"));
    let raw = ext["raw_logits"].as_object().unwrap();
    assert!(raw["department"].as_array().unwrap().len() >= 2);
}

type SlowGate = Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>;

struct ReleaseSlowJob(SlowGate);
impl Drop for ReleaseSlowJob {
    fn drop(&mut self) {
        *self.0 .0.lock().unwrap() = true;
        self.0 .1.notify_all();
    }
}

fn slow_state(
    max_queued: u16,
) -> (
    Arc<AppState>,
    tokio::sync::oneshot::Receiver<()>,
    ReleaseSlowJob,
) {
    slow_state_with_config(ServerConfig {
        max_queued_per_model: max_queued,
        ..Default::default()
    })
}

fn slow_state_with_config(
    config: ServerConfig,
) -> (
    Arc<AppState>,
    tokio::sync::oneshot::Receiver<()>,
    ReleaseSlowJob,
) {
    struct SlowBackend {
        inner: MockBackend,
        gate: SlowGate,
        started: Option<tokio::sync::oneshot::Sender<()>>,
    }
    impl Backend for SlowBackend {
        fn id(&self) -> BackendId {
            self.inner.id()
        }
        fn capabilities(&self) -> huncho_core::backend::Capabilities {
            self.inner.capabilities()
        }
        fn fork(
            &mut self,
            handle: huncho_core::backend::CacheHandle,
        ) -> huncho_core::error::Result<huncho_core::backend::CacheHandle> {
            self.inner.fork(handle)
        }
        fn forward(
            &mut self,
            input: huncho_core::backend::ForwardInput,
        ) -> huncho_core::error::Result<huncho_core::backend::ForwardOutput> {
            if let Some(started) = self.started.take() {
                let _ = started.send(());
                let mut released = self.gate.0.lock().unwrap();
                while !*released {
                    let (guard, deadline) = self
                        .gate
                        .1
                        .wait_timeout(released, std::time::Duration::from_secs(2))
                        .unwrap();
                    released = guard;
                    if deadline.timed_out() {
                        break;
                    }
                }
            }
            self.inner.forward(input)
        }
    }
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let (started, receiver) = tokio::sync::oneshot::channel();
    let backend = SlowBackend {
        inner: MockBackend::with_vocab(4096),
        gate: gate.clone(),
        started: Some(started),
    };
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        engine_with_backend("mock-laya", Box::new(backend)),
    );
    (
        Arc::new(AppState::new(config, registry, Metrics::new())),
        receiver,
        ReleaseSlowJob(gate),
    )
}

#[allow(clippy::type_complexity)]
fn batch_state(
    config: ServerConfig,
    slow: bool,
) -> (
    Arc<AppState>,
    tokio::sync::oneshot::Receiver<()>,
    ReleaseSlowJob,
    Arc<std::sync::Mutex<Vec<usize>>>,
) {
    struct Batched {
        inner: MockBackend,
        rows: Arc<std::sync::Mutex<Vec<usize>>>,
        gate: SlowGate,
        started: Option<tokio::sync::oneshot::Sender<()>>,
    }
    impl Backend for Batched {
        fn id(&self) -> BackendId {
            self.inner.id()
        }
        fn capabilities(&self) -> huncho_core::backend::Capabilities {
            self.inner.capabilities()
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn supports_padded_batch(&self) -> bool {
            true
        }
        fn forward_padded_batch(
            &mut self,
            inputs: Vec<huncho_core::backend::ForwardInput>,
        ) -> huncho_core::Result<Vec<huncho_core::backend::ForwardOutput>> {
            // Transport/scheduler fixture only: native padded arithmetic is
            // verified with actual Qwen tensors in backend/padded_batch.rs.
            self.forward_batch(inputs)
        }
        fn fork(
            &mut self,
            h: huncho_core::backend::CacheHandle,
        ) -> huncho_core::Result<huncho_core::backend::CacheHandle> {
            self.inner.fork(h)
        }
        fn forward(
            &mut self,
            input: huncho_core::backend::ForwardInput,
        ) -> huncho_core::Result<huncho_core::backend::ForwardOutput> {
            self.forward_batch(vec![input])
                .map(|mut outputs| outputs.remove(0))
        }
        fn forward_batch(
            &mut self,
            inputs: Vec<huncho_core::backend::ForwardInput>,
        ) -> huncho_core::Result<Vec<huncho_core::backend::ForwardOutput>> {
            self.rows.lock().unwrap().push(inputs.len());
            if let Some(started) = self.started.take() {
                let _ = started.send(());
                let released = self.gate.0.lock().unwrap();
                let _ = self
                    .gate
                    .1
                    .wait_timeout_while(released, std::time::Duration::from_secs(2), |released| {
                        !*released
                    })
                    .unwrap();
            }
            inputs
                .into_iter()
                .map(|input| self.inner.forward(input))
                .collect()
        }
    }
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let rows = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (started, receiver) = tokio::sync::oneshot::channel();
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        engine_with_backend(
            "mock-laya",
            Box::new(Batched {
                inner: MockBackend::with_vocab(4096),
                rows: rows.clone(),
                gate: gate.clone(),
                started: slow.then_some(started),
            }),
        ),
    );
    (
        Arc::new(AppState::new(config, registry, Metrics::new())),
        receiver,
        ReleaseSlowJob(gate),
        rows,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn cross_request_batches_preserve_distinct_answers_extensions_and_auth() {
    let (batched, _, _, rows) = batch_state(
        ServerConfig {
            auth_token: Some("secret".into()),
            max_batch_tokens: Some(4096),
            batch_max_requests: Some(4),
            batch_wait_ms: 100,
            ..Default::default()
        },
        false,
    );
    let independent = state(Some("secret"));
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for index in 0..4 {
        let mut request = choice_request();
        request["state"] = json!(format!("distinct state {index}"));
        let response = send(
            independent.clone(),
            Method::POST,
            "/v1/systemone",
            Some(request.clone()),
            Some("secret"),
            index % 2 == 0,
        )
        .await;
        expected.push(response);
        requests.push(request);
    }
    let mut clients = Vec::new();
    for (index, request) in requests.into_iter().enumerate() {
        let state = batched.clone();
        clients.push(tokio::spawn(async move {
            send(
                state,
                Method::POST,
                "/v1/systemone",
                Some(request),
                Some("secret"),
                index % 2 == 0,
            )
            .await
        }));
    }
    for (client, expected) in clients.into_iter().zip(expected) {
        assert_eq!(client.await.unwrap(), expected);
    }
    assert_eq!(*rows.lock().unwrap(), vec![4]);
    assert_eq!(batched.metrics.cross_request_batch_count.get(), 1);
    assert_eq!(batched.metrics.batch_count.get(), 1);
    assert_eq!(
        batched.metrics.tokens_prefilled.get(),
        independent.metrics.tokens_prefilled.get()
    );
    assert_eq!(batched.metrics.queue_depth.get(), 0);
    assert_eq!(batched.metrics.prepared_waiting.get(), 0);
    assert_eq!(
        send(
            batched.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    // A singleton eventually executes, without falsely reporting a mixed batch.
    assert_eq!(
        send(
            batched.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            Some("secret"),
            false
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(batched.metrics.cross_request_batch_count.get(), 1);
    assert_eq!(*rows.lock().unwrap(), vec![4, 1]);
}

#[tokio::test(flavor = "current_thread")]
async fn mixed_length_http_collation_keeps_wire_usage_and_counts_padding() {
    let (batched, _, _, rows) = batch_state(
        ServerConfig {
            auth_token: Some("secret".into()),
            max_batch_tokens: Some(4096),
            max_batch_padding_percent: 100,
            batch_max_requests: Some(4),
            batch_wait_ms: 100,
            ..Default::default()
        },
        false,
    );
    let independent = state(Some("secret"));
    let mut clients = Vec::new();
    let mut expected = Vec::new();
    for index in 0..4 {
        let mut request = choice_request();
        request["state"] = json!("distinct state ".repeat(1 + 7 * index));
        expected.push(
            send(
                independent.clone(),
                Method::POST,
                "/v1/systemone",
                Some(request.clone()),
                Some("secret"),
                index % 2 == 0,
            )
            .await,
        );
        let state = batched.clone();
        clients.push(tokio::spawn(async move {
            send(
                state,
                Method::POST,
                "/v1/systemone",
                Some(request),
                Some("secret"),
                index % 2 == 0,
            )
            .await
        }));
    }
    for (client, expected) in clients.into_iter().zip(expected) {
        assert_eq!(client.await.unwrap(), expected);
    }
    assert_eq!(*rows.lock().unwrap(), vec![4]);
    assert_eq!(batched.metrics.padded_batch_count.get(), 1);
    assert_eq!(batched.metrics.cross_request_batch_count.get(), 1);
    assert!(batched.metrics.padded_tokens.get() > 0);
    assert_eq!(
        batched.metrics.tokens_prefilled.get(),
        independent.metrics.tokens_prefilled.get() + batched.metrics.padded_tokens.get()
    );
    let (_, metrics) = send_raw(batched.clone(), Method::GET, "/metrics", Some("secret")).await;
    assert!(metrics.contains("huncho_padded_batch_count 1"));
    assert!(metrics.contains("huncho_padded_tokens"));
    assert_eq!(
        send(
            batched.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(batched.metrics.padded_batch_count.get(), 1);
    assert_eq!(batched.metrics.queue_depth.get(), 0);
    assert_eq!(batched.metrics.prepared_waiting.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn cross_request_cancellation_retains_running_capacity_and_discards_queued_work() {
    let (state, started, release, rows) = batch_state(
        ServerConfig {
            max_queued_per_model: 2,
            max_batch_tokens: Some(4096),
            batch_max_requests: Some(2),
            batch_wait_ms: 100,
            ..Default::default()
        },
        true,
    );
    let submit = |state: Arc<AppState>| {
        tokio::spawn(async move {
            send(
                state,
                Method::POST,
                "/v1/systemone",
                Some(choice_request()),
                None,
                false,
            )
            .await
        })
    };
    let first = submit(state.clone());
    let second = submit(state.clone());
    tokio::time::timeout(std::time::Duration::from_secs(1), started)
        .await
        .unwrap()
        .unwrap();
    first.abort();
    let _ = first.await;
    let third = submit(state.clone());
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while state.metrics.prepared_waiting.get() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(state.metrics.queue_depth.get(), 3);
    assert_eq!(
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false
        )
        .await
        .0,
        StatusCode::from_u16(529).unwrap()
    );
    assert_eq!(
        send(state.clone(), Method::GET, "/health", None, None, false)
            .await
            .0,
        StatusCode::OK
    );
    third.abort();
    let _ = third.await;
    drop(release);
    assert_eq!(second.await.unwrap().0, StatusCode::OK);
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while state.metrics.queue_depth.get() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(*rows.lock().unwrap(), vec![2]);
    assert_eq!(state.metrics.cross_request_batch_count.get(), 1);
    assert_eq!(state.metrics.requests_waiting.get(), 0);
    assert_eq!(state.metrics.prepared_waiting.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn preparation_overlaps_execution_and_bounds_ready_requests() {
    let (state, started, release) = slow_state_with_config(ServerConfig {
        max_queued_per_model: 2,
        max_prepared_per_model: 1,
        ..Default::default()
    });
    let submit = || {
        tokio::spawn(send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false,
        ))
    };
    let active = submit();
    started.await.unwrap();
    let ready = submit();
    wait_for(|| state.metrics.prepared_waiting.get() == 1).await;
    assert_eq!(state.metrics.questions_prepared.get(), 2);
    assert_eq!(state.metrics.tokens_prefilled.get(), 0);
    let pending = submit();
    wait_for(|| state.metrics.queue_depth.get() == 3).await;
    // The ready packet owns the sole preparation slot until execution or
    // cancellation. Another admitted request cannot retain prepared prompts.
    assert_eq!(state.metrics.questions_prepared.get(), 2);
    let (status, _) = tokio::time::timeout(
        std::time::Duration::from_millis(100),
        send(state.clone(), Method::GET, "/health", None, None, false),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::from_u16(529).unwrap());
    ready.abort();
    assert!(ready.await.unwrap_err().is_cancelled());
    wait_for(|| {
        state.metrics.questions_prepared.get() == 3 && state.metrics.prepared_waiting.get() == 1
    })
    .await;
    assert_eq!(state.metrics.prepared_waiting.get(), 1);
    assert_eq!(state.metrics.queue_depth.get(), 2);
    drop(release);
    let (status, original) = active.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let (status, response) = pending.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(response, original);
    assert_eq!(
        state.metrics.tokens_prefilled.get(),
        original["usage"]["input_tokens"].as_u64().unwrap() * 2
    );
    assert_eq!(state.metrics.queue_depth.get(), 0);
    assert_eq!(state.metrics.prepared_waiting.get(), 0);
    assert_eq!(state.metrics.requests_preparing.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn canceled_blocking_preparation_retains_admission_and_submits_no_forward() {
    struct SlowTokenizer {
        inner: SimpleTokenizer,
        gate: SlowGate,
        started: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    }
    impl Tokenizer for SlowTokenizer {
        fn encode(&self, text: &str, special: bool) -> huncho_core::Result<Vec<u32>> {
            if let Some(started) = self.started.lock().unwrap().take() {
                let _ = started.send(());
                let released = self.gate.0.lock().unwrap();
                let _ = self
                    .gate
                    .1
                    .wait_timeout_while(released, std::time::Duration::from_secs(2), |released| {
                        !*released
                    })
                    .unwrap();
            }
            self.inner.encode(text, special)
        }
        fn decode(&self, ids: &[u32]) -> huncho_core::Result<String> {
            self.inner.decode(ids)
        }
        fn id_for(&self, token: &str) -> Option<u32> {
            self.inner.id_for(token)
        }
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn mask_token_id(&self) -> Option<u32> {
            self.inner.mask_token_id()
        }
        fn cls_token_id(&self) -> Option<u32> {
            self.inner.cls_token_id()
        }
        fn sep_token_id(&self) -> Option<u32> {
            self.inner.sep_token_id()
        }
    }
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let release = ReleaseSlowJob(gate.clone());
    let (started, receiver) = tokio::sync::oneshot::channel();
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        engine_with_parts(
            "mock-laya",
            Box::new(MockBackend::with_vocab(4096)),
            Box::new(SlowTokenizer {
                inner: SimpleTokenizer::new(32768),
                gate,
                started: std::sync::Mutex::new(Some(started)),
            }),
        ),
    );
    let state = Arc::new(AppState::new(
        ServerConfig {
            max_queued_per_model: 0,
            max_prepared_per_model: 1,
            ..Default::default()
        },
        registry,
        Metrics::new(),
    ));
    let active = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    receiver.await.unwrap();
    active.abort();
    assert!(active.await.unwrap_err().is_cancelled());
    assert_eq!(state.metrics.queue_depth.get(), 1);
    assert_eq!(state.metrics.requests_preparing.get(), 1);
    let (status, _) = send(state.clone(), Method::GET, "/health", None, None, false).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::from_u16(529).unwrap());
    drop(release);
    wait_for(|| state.metrics.queue_depth.get() == 0).await;
    assert_eq!(state.metrics.questions_prepared.get(), 1);
    assert_eq!(state.metrics.tokens_prefilled.get(), 0);
    assert_eq!(state.metrics.prepared_waiting.get(), 0);
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(state.metrics.tokens_prefilled.get() > 0);
    assert_eq!(state.metrics.requests_preparing.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn slow_inference_keeps_health_registry_and_overload_responsive_after_cancellation() {
    let (state, started, release) = slow_state(0);
    let active = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    tokio::time::timeout(std::time::Duration::from_secs(2), started)
        .await
        .unwrap()
        .unwrap();
    assert!(
        state.registry.try_write().is_ok(),
        "inference must release the model registry"
    );
    let (status, _) = tokio::time::timeout(
        std::time::Duration::from_millis(100),
        send(state.clone(), Method::GET, "/health", None, None, false),
    )
    .await
    .unwrap();
    assert_eq!(status, StatusCode::OK);
    let (status, body) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::from_u16(529).unwrap());
    assert_eq!(body["detail"]["code"], "queue_full");
    active.abort();
    assert!(active.await.unwrap_err().is_cancelled());
    // The running blocking job owns its permits even after the HTTP future dies.
    assert_eq!(state.metrics.queue_depth.get(), 1);
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::from_u16(529).unwrap());
    drop(release);
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while state.metrics.queue_depth.get() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(state.metrics.queue_depth.get(), 0);
    assert_eq!(state.metrics.requests_waiting.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn queued_request_cancellation_releases_admission_without_running_inference() {
    let (state, started, release) = slow_state(1);
    let active = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    tokio::time::timeout(std::time::Duration::from_secs(2), started)
        .await
        .unwrap()
        .unwrap();
    let waiting = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while state.metrics.requests_waiting.get() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::from_u16(529).unwrap());
    waiting.abort();
    assert!(waiting.await.unwrap_err().is_cancelled());
    assert_eq!(state.metrics.requests_waiting.get(), 0);
    assert_eq!(state.metrics.queue_depth.get(), 1);
    let replacement = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    drop(release);
    assert_eq!(active.await.unwrap().0, StatusCode::OK);
    assert_eq!(replacement.await.unwrap().0, StatusCode::OK);
    assert_eq!(state.metrics.queue_depth.get(), 0);
    assert_eq!(
        state
            .metrics
            .queue_wait
            .with_label_values(&["mock-laya"])
            .get_sample_count(),
        2
    );
    assert_eq!(
        state
            .metrics
            .evaluation_latency
            .with_label_values(&["mock-laya"])
            .get_sample_count(),
        2
    );
}

async fn wait_for(condition: impl Fn() -> bool) {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !condition() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn inflight_sharing_preserves_auth_extensions_admission_and_exact_answers() {
    let (state, started, release) = slow_state_with_config(ServerConfig {
        max_queued_per_model: 2,
        max_prepared_per_model: 1,
        coalesce_bytes: 1024 * 1024,
        auth_token: Some("secret".into()),
        ..Default::default()
    });
    let first = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    ));
    started.await.unwrap();
    let follower = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    ));
    wait_for(|| state.metrics.requests_coalesced.get() == 1).await;
    let extended = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        true,
    ));
    wait_for(|| state.metrics.requests_waiting.get() == 1).await;
    assert_eq!(state.metrics.queue_depth.get(), 3);
    assert_eq!(state.metrics.coalesced_waiting.get(), 1);
    let (status, _) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, body) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::from_u16(529).unwrap());
    assert_eq!(body["detail"]["code"], "queue_full");
    drop(release);
    let (status, original) = first.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let (status, shared) = follower.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(original, shared);
    assert!(shared.get("extensions").is_none());
    let (status, extended) = extended.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert!(extended["extensions"]["raw_logits"].is_object());
    let tokens = original["usage"]["input_tokens"].as_u64().unwrap();
    assert_eq!(state.metrics.tokens_prefilled.get(), tokens * 2);
    assert_eq!(state.metrics.questions_prepared.get(), 2);
    assert_eq!(state.metrics.requests_coalesced.get(), 1);
    assert_eq!(state.metrics.result_cache_hits.get(), 0);
    // Coalescing alone retains no completed answers.
    let (status, repeated) = send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        Some("secret"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(original, repeated);
    assert_eq!(state.metrics.tokens_prefilled.get(), tokens * 3);
    assert_eq!(state.metrics.queue_depth.get(), 0);
    assert_eq!(state.metrics.coalesced_waiting.get(), 0);
    assert_eq!(state.metrics.questions_prepared.get(), 3);
    assert_eq!(state.metrics.prepared_waiting.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn canceling_the_original_caller_does_not_cancel_a_shared_result() {
    let (state, started, release) = slow_state_with_config(ServerConfig {
        max_queued_per_model: 1,
        coalesce_bytes: 1024 * 1024,
        ..Default::default()
    });
    let first = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    started.await.unwrap();
    let follower = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    wait_for(|| state.metrics.requests_coalesced.get() == 1).await;
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    assert_eq!(state.metrics.queue_depth.get(), 2);
    drop(release);
    let (status, shared) = follower.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        state.metrics.tokens_prefilled.get(),
        shared["usage"]["input_tokens"].as_u64().unwrap()
    );
    assert_eq!(state.metrics.queue_depth.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn abandoning_all_shared_queued_callers_releases_capacity_without_inference() {
    let (state, started, release) = slow_state_with_config(ServerConfig {
        max_queued_per_model: 2,
        coalesce_bytes: 1024 * 1024,
        ..Default::default()
    });
    let active = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    started.await.unwrap();
    let mut different = choice_request();
    different["state"] = json!("a different exact request");
    let queued = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(different.clone()),
        None,
        false,
    ));
    wait_for(|| state.metrics.requests_waiting.get() == 1).await;
    let follower = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(different),
        None,
        false,
    ));
    wait_for(|| state.metrics.requests_coalesced.get() == 1).await;
    queued.abort();
    assert!(queued.await.unwrap_err().is_cancelled());
    assert_eq!(state.metrics.queue_depth.get(), 3);
    follower.abort();
    assert!(follower.await.unwrap_err().is_cancelled());
    wait_for(|| state.metrics.queue_depth.get() == 1 && state.metrics.requests_waiting.get() == 0)
        .await;
    drop(release);
    let (status, response) = active.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        state.metrics.tokens_prefilled.get(),
        response["usage"]["input_tokens"].as_u64().unwrap()
    );
    assert_eq!(state.metrics.queue_depth.get(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn coalesced_failures_keep_the_error_contract_and_are_retried() {
    struct FailingBackend {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        gate: SlowGate,
        started: Option<tokio::sync::oneshot::Sender<()>>,
    }
    impl Backend for FailingBackend {
        fn id(&self) -> BackendId {
            BackendId::Onnx
        }
        fn capabilities(&self) -> huncho_core::backend::Capabilities {
            MockBackend::with_vocab(512).capabilities()
        }
        fn fork(
            &mut self,
            _: huncho_core::backend::CacheHandle,
        ) -> huncho_core::error::Result<huncho_core::backend::CacheHandle> {
            Err(huncho_core::error::Error::Unsupported("no cache".into()))
        }
        fn forward(
            &mut self,
            _: huncho_core::backend::ForwardInput,
        ) -> huncho_core::error::Result<huncho_core::backend::ForwardOutput> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(started) = self.started.take() {
                let _ = started.send(());
                let released = self.gate.0.lock().unwrap();
                let _ = self
                    .gate
                    .1
                    .wait_timeout_while(released, std::time::Duration::from_secs(2), |released| {
                        !*released
                    })
                    .unwrap();
            }
            Err(huncho_core::error::Error::Backend(
                "observed failure".into(),
            ))
        }
    }
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let release = ReleaseSlowJob(gate.clone());
    let (started, receiver) = tokio::sync::oneshot::channel();
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        engine_with_backend(
            "mock-laya",
            Box::new(FailingBackend {
                calls: calls.clone(),
                gate,
                started: Some(started),
            }),
        ),
    );
    let state = Arc::new(AppState::new(
        ServerConfig {
            coalesce_bytes: 1024 * 1024,
            ..Default::default()
        },
        registry,
        Metrics::new(),
    ));
    let first = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    receiver.await.unwrap();
    let follower = tokio::spawn(send(
        state.clone(),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        false,
    ));
    wait_for(|| state.metrics.requests_coalesced.get() == 1).await;
    drop(release);
    let original = first.await.unwrap();
    assert_eq!(original.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(original.1["detail"]["code"], "backend_error");
    assert_eq!(original, follower.await.unwrap());
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(
        original,
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false
        )
        .await
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_eq!(state.metrics.queue_depth.get(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn replica_jobs_overlap_without_releasing_running_capacity_on_http_cancellation() {
    use huncho_core::backend::{CacheHandle, Capabilities, ForwardInput, ForwardOutput};
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct ReplicaBackend {
        inner: MockBackend,
        gate: SlowGate,
        started: tokio::sync::mpsc::UnboundedSender<usize>,
        next: Arc<AtomicUsize>,
        index: usize,
    }
    impl Backend for ReplicaBackend {
        fn id(&self) -> BackendId {
            self.inner.id()
        }
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn replica(&self) -> huncho_core::Result<Box<dyn Backend>> {
            Ok(Box::new(Self {
                inner: MockBackend::with_vocab(4096),
                gate: self.gate.clone(),
                started: self.started.clone(),
                next: self.next.clone(),
                index: self.next.fetch_add(1, Ordering::SeqCst),
            }))
        }
        fn forward(&mut self, input: ForwardInput) -> huncho_core::Result<ForwardOutput> {
            let _ = self.started.send(self.index);
            let released = self.gate.0.lock().unwrap();
            let (released, timeout) = self
                .gate
                .1
                .wait_timeout_while(released, std::time::Duration::from_secs(3), |released| {
                    !*released
                })
                .unwrap();
            assert!(
                !timeout.timed_out(),
                "replica did not execute concurrently or test did not release it"
            );
            drop(released);
            self.inner.forward(input)
        }
        fn fork(&mut self, handle: CacheHandle) -> huncho_core::Result<CacheHandle> {
            self.inner.fork(handle)
        }
    }
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let release = ReleaseSlowJob(gate.clone());
    let (started, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut registry = ModelRegistry::new();
    registry.insert(
        "mock-laya",
        engine_with_backend(
            "mock-laya",
            Box::new(ReplicaBackend {
                inner: MockBackend::with_vocab(4096),
                gate,
                started,
                index: 0,
                next: Arc::new(AtomicUsize::new(1)),
            }),
        ),
    );
    registry.set_replicas(2).unwrap();
    assert!(registry.set_replicas(0).is_err());
    assert!(registry.set_replicas(9).is_err());
    assert_eq!(
        registry.get("mock-laya").unwrap().replica_engines().len(),
        2
    );
    let config = ServerConfig {
        max_queued_per_model: 1,
        max_prepared_per_model: 2,
        ..Default::default()
    };
    let state = Arc::new(AppState::new(config, registry, Metrics::new()));
    let (status, listing) = send(state.clone(), Method::GET, "/v1/models", None, None, false).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listing["models"][0]["replicas"], 2);
    let request = |state: Arc<AppState>| {
        tokio::spawn(send(
            state,
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            true,
        ))
    };
    let first = request(state.clone());
    let second = request(state.clone());
    let a = tokio::time::timeout(std::time::Duration::from_secs(1), started_rx.recv())
        .await
        .unwrap()
        .unwrap();
    let b = tokio::time::timeout(std::time::Duration::from_secs(1), started_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_ne!(a, b);
    let queued = request(state.clone());
    for _ in 0..100 {
        if state.metrics.requests_waiting.get() == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    assert_eq!(state.metrics.requests_waiting.get(), 1);
    assert_eq!(
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false
        )
        .await
        .0,
        StatusCode::from_u16(529).unwrap()
    );
    queued.abort();
    let _ = queued.await;
    first.abort();
    let _ = first.await;
    assert_eq!(state.metrics.queue_depth.get(), 2);
    // Both running native jobs still occupy their contexts after one HTTP abort.
    let waiting = request(state.clone());
    for _ in 0..100 {
        if state.metrics.requests_waiting.get() == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    assert_eq!(state.metrics.requests_waiting.get(), 1);
    assert_eq!(
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            false
        )
        .await
        .0,
        StatusCode::from_u16(529).unwrap()
    );
    drop(release);
    let (status, result) = second.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(waiting.await.unwrap().0, StatusCode::OK);
    let (_, expected) = send(
        crate::state(None),
        Method::POST,
        "/v1/systemone",
        Some(choice_request()),
        None,
        true,
    )
    .await;
    assert_eq!(result["answers"], expected["answers"]);
    assert_eq!(result["extensions"], expected["extensions"]);
    assert_eq!(
        result["usage"]["input_tokens"],
        expected["usage"]["input_tokens"]
    );
    for _ in 0..100 {
        if state.metrics.queue_depth.get() == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    assert_eq!(state.metrics.queue_depth.get(), 0);
    assert_eq!(state.metrics.requests_waiting.get(), 0);
    assert_eq!(
        send(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            Some(choice_request()),
            None,
            true
        )
        .await
        .0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn error_responses_use_typesafe_detail_json_and_fallbacks() {
    let s = state(Some("secret"));
    let (status, headers, bytes) =
        send_parts(s.clone(), Method::GET, "/v1/models", &[], Body::empty()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers.get("www-authenticate").unwrap(), "Bearer");
    assert_eq!(headers.get("content-type").unwrap(), "application/json");
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], "unauthorized");
    assert!(body["detail"]["message"].is_string());

    let (status, headers, bytes) = send_parts(
        s.clone(),
        Method::GET,
        "/v1/unknown",
        &[("authorization", "Bearer secret")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(headers.get("content-type").unwrap(), "application/json");
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], "not_found");

    let (status, headers, bytes) = send_parts(
        s,
        Method::POST,
        "/health",
        &[("authorization", "Bearer secret")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(headers.get("content-type").unwrap(), "application/json");
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], "method_not_allowed");
}

#[tokio::test]
async fn validation_errors_report_typesafe_locations() {
    let cases = [
        (
            json!({"state": "x", "questions": {}}),
            vec!["body", "model"],
            "missing",
        ),
        (
            json!({"state": 7, "model": "mock-laya", "questions": {
                "department": {"type": "choice", "instructions": "Which team?", "criteria": {"returns": "refund"}}
            }}),
            vec!["body", "state"],
            "type_error",
        ),
        (
            json!({"state": "x", "model": "mock-laya", "questions": []}),
            vec!["body", "questions"],
            "type_error",
        ),
        (
            json!({"state": "x", "model": "mock-laya", "questions": {
                "urgency": {"type": "bogus", "instructions": "pick"}
            }}),
            vec!["body", "questions", "urgency", "type"],
            "value_error",
        ),
        (
            json!({"state": "x", "model": "mock-laya", "questions": {
                "flag": {"type": "noul", "instructions": 3}
            }}),
            vec!["body", "questions", "flag", "instructions"],
            "type_error",
        ),
        (
            json!({"state": "x", "model": "mock-laya", "questions": {
                "severity": {"type": "score", "instructions": "rate", "criteria": ["only"]}
            }}),
            vec!["body", "questions", "severity", "criteria"],
            "value_error",
        ),
    ];
    for (request, expected_loc, expected_type) in cases {
        let (status, headers, bytes) = send_parts(
            state(None),
            Method::POST,
            "/v1/systemone",
            &[("content-type", "application/json")],
            Body::from(request.to_string()),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "request: {request}"
        );
        assert_eq!(headers.get("content-type").unwrap(), "application/json");
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let detail = body["detail"].as_array().expect("validation detail array");
        assert!(!detail.is_empty());
        assert_eq!(detail[0]["loc"], json!(expected_loc), "request: {request}");
        assert_eq!(detail[0]["type"], expected_type, "request: {request}");
        assert!(detail[0]["msg"].is_string());
        assert_eq!(detail[0]["ctx"]["code"], "invalid_request");
    }
}

#[tokio::test]
async fn request_rule_violations_return_400_detail_objects() {
    let valid = choice_request().to_string();
    let mut deep_state = Value::String("leaf".into());
    for _ in 0..65 {
        deep_state = json!({"n": deep_state});
    }
    let deep_request = json!({
        "state": deep_state,
        "model": "mock-laya",
        "questions": {
            "department": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"returns": "refund"}
            }
        }
    })
    .to_string();
    let mut bom = vec![0xEF, 0xBB, 0xBF];
    bom.extend_from_slice(valid.as_bytes());

    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "malformed JSON",
            valid.as_bytes()[..valid.len() - 1].to_vec(),
        ),
        ("UTF-8 BOM", bom),
        ("invalid UTF-8", vec![0xFF, 0xFE, 0xFD]),
        ("nesting depth", deep_request.into_bytes()),
        (
            "non-finite number",
            valid
                .replace("\"state\":\"", "\"state\":1e400,\"x\":\"")
                .into_bytes(),
        ),
        ("malformed gzip", b"not gzip".to_vec()),
        ("malformed zstd", b"not zstd".to_vec()),
    ];
    for (label, bytes) in cases {
        let encoding = match label {
            "malformed gzip" => Some(("content-encoding", "gzip")),
            "malformed zstd" => Some(("content-encoding", "zstd")),
            _ => None,
        };
        let mut headers = vec![("content-type", "application/json")];
        if let Some(encoding) = encoding {
            headers.push(encoding);
        }
        let (status, response_headers, out) = send_parts(
            state(None),
            Method::POST,
            "/v1/systemone",
            &headers,
            Body::from(bytes),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}");
        assert_eq!(
            response_headers.get("content-type").unwrap(),
            "application/json",
            "{label}"
        );
        let body: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(body["detail"]["code"], "invalid_request", "{label}");
    }
}

#[tokio::test]
async fn content_type_encoding_and_size_limits_return_413_and_415() {
    let valid = choice_request().to_string();
    let cases = [
        ("missing content type", None, None, "unsupported_media_type"),
        (
            "wrong content type",
            Some("text/plain"),
            None,
            "unsupported_media_type",
        ),
        (
            "unsupported encoding",
            Some("application/json"),
            Some("br"),
            "unsupported_content_encoding",
        ),
        (
            "multiple encodings",
            Some("application/json"),
            Some("gzip, zstd"),
            "unsupported_content_encoding",
        ),
        (
            "repeated encodings",
            Some("application/json"),
            Some("gzip, gzip"),
            "unsupported_content_encoding",
        ),
    ];
    for (label, content_type, encoding, code) in cases {
        let mut headers = Vec::new();
        if let Some(content_type) = content_type {
            headers.push(("content-type", content_type));
        }
        if let Some(encoding) = encoding {
            headers.push(("content-encoding", encoding));
        }
        let (status, _, bytes) = send_parts(
            state(None),
            Method::POST,
            "/v1/systemone",
            &headers,
            Body::from(valid.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{label}");
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["detail"]["code"], code, "{label}");
    }

    let oversized = (32 * 1024 * 1024 + 1).to_string();
    let (status, _, bytes) = send_parts(
        state(None),
        Method::POST,
        "/v1/systemone",
        &[
            ("content-type", "application/json"),
            ("content-length", &oversized),
        ],
        Body::from(valid.clone()),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], "payload_too_large");

    // A small compressed body that expands past 32 MiB is rejected on the
    // decompressed size as well.
    use std::io::Write as _;
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder
        .write_all(&vec![b' '; 32 * 1024 * 1024 + 64])
        .unwrap();
    let bomb = encoder.finish().unwrap();
    let (status, _, bytes) = send_parts(
        state(None),
        Method::POST,
        "/v1/systemone",
        &[
            ("content-type", "application/json"),
            ("content-encoding", "gzip"),
        ],
        Body::from(bomb),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], "payload_too_large");
}

#[tokio::test]
async fn gzip_x_gzip_and_zstd_bodies_decode() {
    use std::io::Write as _;
    let body = choice_request().to_string();
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gzip.write_all(body.as_bytes()).unwrap();
    let gzip = gzip.finish().unwrap();
    let zstd = zstd::stream::encode_all(body.as_bytes(), 3).unwrap();
    let cases = [("gzip", gzip.clone()), ("x-gzip", gzip), ("zstd", zstd)];
    for (encoding, payload) in cases {
        let (status, _, bytes) = send_parts(
            state(None),
            Method::POST,
            "/v1/systemone",
            &[
                ("content-type", "application/json; charset=utf-8"),
                ("content-encoding", encoding),
            ],
            Body::from(payload),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{encoding}");
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(body["answers"]["department"].is_object(), "{encoding}");
    }
}

#[tokio::test]
async fn rate_limit_returns_429_with_retry_after() {
    let mut registry = ModelRegistry::new();
    registry.insert("mock-laya", mock_engine("mock-laya"));
    let config = ServerConfig {
        auth_token: Some("secret".into()),
        rate_limit_per_minute: 2,
        ..Default::default()
    };
    let state = Arc::new(AppState::new(config, registry, Metrics::new()));
    let body = choice_request().to_string();
    for _ in 0..2 {
        let (status, _, _) = send_parts(
            state.clone(),
            Method::POST,
            "/v1/systemone",
            &[
                ("content-type", "application/json"),
                ("authorization", "Bearer secret"),
            ],
            Body::from(body.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, headers, bytes) = send_parts(
        state,
        Method::POST,
        "/v1/systemone",
        &[
            ("content-type", "application/json"),
            ("authorization", "Bearer secret"),
        ],
        Body::from(body),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let retry_after: u64 = headers
        .get("retry-after")
        .expect("Retry-After header")
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!((1..=60).contains(&retry_after));
    assert_eq!(headers.get("content-type").unwrap(), "application/json");
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["detail"]["code"], "rate_limited");
}

#[test]
fn unsupported_replica_construction_does_not_replace_any_registered_model() {
    let mut registry = ModelRegistry::new();
    registry.insert("mock-laya", mock_engine("mock-laya"));
    registry.insert(
        "unsupported",
        engine_with_backend("unsupported", Box::new(huncho_backend::NullBackend::new())),
    );
    assert!(registry.set_replicas(2).is_err());
    assert!(registry
        .models()
        .values()
        .all(|model| model.replica_engines().len() == 1));
}
