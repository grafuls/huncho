# API

`huncho` exposes the Jev `/v1/systemone` wire contract plus operations endpoints.
It is byte-compatible with the public TypeSafe / Jev HTTP contract, so an
unmodified TypeSafe Python SDK works against `huncho` with only a base-URL change.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/systemone` | Evaluate a state against typed questions. |
| `GET`  | `/health` | Liveness, version, and per-model qualification counts. |
| `GET`  | `/v1/models` | List registered models, their capabilities, and qualification tier. |
| `GET`  | `/metrics` | Prometheus metrics. |

All responses are JSON.

## `POST /v1/systemone`

### Request

```json
{
  "state": "string | object | array",
  "model": "mock",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team handles this?",
      "criteria": { "returns": "Refund request", "billing": "Charging issue" }
    },
    "is_refund": {
      "type": "noul",
      "instructions": "Is the customer requesting a refund?",
      "criteria": { "true": "Requests money back", "false": "Not a refund" }
    },
    "severity": {
      "type": "score",
      "instructions": "Rate severity",
      "criteria": ["low", "mid", "high"]
    }
  }
}
```

- `state`: a string, object, or array (the Jev contract forbids null, booleans,
  and numbers here).
- `model`: the registered model name.
- `questions`: a map of `question-id -> question`. Answers come back under the
  same ids. Each question has a `type` of `choice`, `score`, or `noul` and an
  `instructions` field.

Question types:

- **choice**: `criteria` is a map of `label -> description`. Returns the chosen
  label, the full probability distribution, and a confidence.
- **score**: `criteria` is an ordered array of levels. Returns per-level
  probabilities, a probability-weighted position (can fall between levels), a
  legend mapping level index to description, and a confidence.
- **noul**: yes/no. Returns the probability that the answer is yes.

### Response

The response shape is strictly Jev-shaped by default:

```json
{
  "model": "mock",
  "answers": {
    "department": {
      "type": "choice",
      "choice": "returns",
      "probabilities": { "billing": 0.4965, "returns": 0.5034 },
      "confidence": 0.0068
    },
    "is_refund": { "type": "noul", "noul": 0.4965 },
    "severity": {
      "type": "score",
      "probabilities": { "0": 0.3303, "1": 0.3348, "2": 0.3347 },
      "score": 1.0044,
      "legend": { "0": "low", "1": "mid", "2": "high" },
      "confidence": 0.0023
    }
  },
  "usage": { "input_tokens": 70, "output_tokens": 0 }
}
```

`huncho` is prefill-only, so `output_tokens` is always `0`.

### Request encoding and limits

- The request body must be JSON (`Content-Type: application/json`; media-type
  parameters are allowed). Any other content type returns `415`.
- `Content-Encoding` may be absent, or a single `gzip`, `x-gzip`, or `zstd`
  layer. Any other or layered encoding returns `415`.
- The body is limited to 32 MiB, both compressed and decompressed. Exceeding
  either limit returns `413`.
- Bodies must be valid UTF-8 without a byte-order mark and valid JSON. Malformed
  compression, invalid UTF-8, a BOM, malformed JSON, non-finite numbers, and
  nesting deeper than 64 levels in `state`, `instructions`, or `criteria` return
  `400`.

### Errors

Every non-2xx response that reaches the API carries a top-level `detail` field
and `Content-Type: application/json`. The envelope follows the TypeSafe/Pydantic
error contract.

| Status | Meaning |
|---|---|
| `400` | Request-rule violation: malformed JSON/compression, invalid UTF-8 or BOM, nesting too deep, non-finite numbers, unsupported `images`/`videos`, or an unsupported server/model configuration. |
| `401` | Missing or invalid bearer token (when auth is configured). |
| `413` | Request body exceeds the 32 MiB limit (compressed or decompressed). |
| `415` | Unsupported `Content-Encoding` or `Content-Type`. |
| `422` | Validation failure or unknown model. `detail` is an array of field issues. |
| `429` | Per-client rate limit exceeded (when `--rate-limit-per-minute` is set). |
| `500` | Internal backend, calibration, conformance, or I/O failure. |
| `503` | Model unavailable, unqualified, or a loading failure. |
| `529` | Model inference queue is full (overloaded). |

Non-validation errors use an object `detail` with a stable machine-readable
code and a human message:

```json
{ "detail": { "code": "queue_full", "message": "model inference queue is full" } }
```

Validation failures return `422` with `detail` as an array of issue objects:

```json
{
  "detail": [
    {
      "loc": ["body", "model"],
      "msg": "unknown model `nope`",
      "type": "model_not_found",
      "ctx": { "code": "model_not_found" }
    }
  ]
}
```

Each item has `loc` (the offending field path; string map keys and integer array
indices), `msg`, `type` (`missing`, `type_error`, `value_error`, or
`model_not_found`), and optional `ctx` carrying `ctx.code` with huncho's stable
code (`invalid_request`, `model_not_found`, `invalid_package`). Unknown models
are reported as a validation issue on `["body", "model"]` to preserve the Jev
422 contract.

All other non-2xx responses, including `404` and `405` fallbacks, also use the
`detail` object envelope. `429` responses include a `Retry-After` header in
seconds. Clients should retry `429` and `529` with exponential backoff; other
`5xx` responses are also retryable.

The stock TypeSafe Python SDK maps these responses to its exception classes:
`400` → `TypeSafeBadRequestError`, `401` → `TypeSafeAuthenticationError`,
`422` → `TypeSafeUnprocessableEntityError`, `429` → `TypeSafeRateLimitError`,
and `500`/`529` → `TypeSafeInternalServerError` (with `5xx` retries per
`RetryPolicy`).

> Note: the hosted TypeSafe API currently answers an unauthenticated request
> with `403`; huncho keeps `401` (see Auth below) per its own API requirement.

## Engine extensions (API-05)

Engine-specific extras are **off by default**, so default responses stay strictly
Jev-shaped. Request them with the `x-huncho-extensions` header, or set
`default_extensions` in the server config:

```http
x-huncho-extensions: true
```

When enabled, the response gains an `extensions` object:

```json
"extensions": {
  "backend": "onnx",
  "dtype": "fp32",
  "calibration_status": "fit",
  "confidence_definition": "peak",
  "prompt_contract_hash": "mock-hash",
  "qualification": "numerical",
  "raw_logits": { "department": [0.6279, 0.6416] }
}
```

`raw_logits` are the per-candidate, pre-softmax (pre-temperature) logits.
`confidence_definition` reports which confidence formula was applied (peak,
entropy, or a custom definition). `qualification` reports the serving
tier installed for this model's exact execution profile — `qualified`
(fresh complete labeled qualification), `numerical` (probability/argmax gates
passed, observed outcomes not yet collected), or `unqualified` (no fresh
qualification; the server is running in trial mode). See `huncho qualify`
and [serving modes](../README.md#serving-modes-trial-default-and-strict).

## `/health` and `/v1/models`

`/health` reports liveness plus a qualification readout of the loaded models:

```json
{
  "status": "ok",
  "version": "0.1.0",
  "uptime_secs": 3,
  "models": 1,
  "strict_qualification": false,
  "qualification": { "qualified": 0, "numerical": 1, "unqualified": 0, "unfitted": 0 }
}
```

`strict_qualification` is `true` when the server runs with
`--require-qualified`. The status stays `"ok"` in trial mode; unqualified
models are a signal, not an outage.

`/v1/models` adds a per-model `qualification` field with the same tier
strings. Models with lazy residency that have not been loaded yet report
`"unknown"`.

## Auth (API-03)

Configure a bearer token with the `--auth-token` serve flag
(see [operations.md](operations.md)). If set, every request must carry
`Authorization: Bearer <token>`; otherwise it returns `401`. This covers every
route, including `/health`, `/v1/models` and `/metrics`, so health probes and
Prometheus scrapers must send the token too. The token is checked before
routing or reading the request body, so a rejected request learns nothing
about paths, models or request validation. A `401` carries
`WWW-Authenticate: Bearer` and the error code `unauthorized`. `OPTIONS`
requests, including CORS preflights, are answered by the CORS layer without a
token, with the same empty `200` for every path.
Token comparison is constant-time. Without a configured token, every route is
open.

A `401` response uses the `detail` envelope with `detail.code ==
"unauthorized"`. When `--rate-limit-per-minute` is configured, authentication
runs first, then the per-client fixed-window limiter returns `429` with
`detail.code == "rate_limited"` and `Retry-After` before the body is read.
Clients are keyed by peer address, else bearer-token hash, else `anonymous`.

## Metrics (API-04, P1)

`GET /metrics` exposes Prometheus text metrics: request latency (p50/p95/p99),
counts and token usage per model, queue depth, and fork counts.
