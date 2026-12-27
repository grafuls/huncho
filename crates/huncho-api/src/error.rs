//! TypeSafe-compatible HTTP error responses.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;

use huncho_core::error::{Error, ValidationIssue};

#[derive(Serialize)]
struct DetailObject<'a> {
    code: &'a str,
    message: &'a str,
}

#[derive(Serialize)]
struct Envelope<T> {
    detail: T,
}

/// An error response with a top-level object `detail` carrying a stable
/// machine-readable `code` and a human-readable `message`.
pub fn detail_object(status: StatusCode, code: &str, message: &str) -> Response {
    let body = Envelope {
        detail: DetailObject { code, message },
    };
    (status, Json(body)).into_response()
}

/// A `422` validation-error response with a top-level array `detail`.
pub fn validation_error(issues: Vec<ValidationIssue>) -> Response {
    let body = Envelope { detail: issues };
    (StatusCode::UNPROCESSABLE_ENTITY, Json(body)).into_response()
}

/// The TypeSafe `529 Overloaded` status code.
pub fn overloaded_status() -> StatusCode {
    StatusCode::from_u16(529).expect("529 is a valid HTTP status code")
}

/// Map an engine/core error onto the HTTP error contract.
pub fn map_error(error: &Error) -> Response {
    match error {
        Error::Request(message) => {
            detail_object(StatusCode::BAD_REQUEST, "invalid_request", message)
        }
        Error::Unsupported(message) => {
            detail_object(StatusCode::BAD_REQUEST, "unsupported", message)
        }
        Error::Json(error) => {
            detail_object(StatusCode::BAD_REQUEST, "json_error", &error.to_string())
        }
        Error::ModelNotFound(_) => validation_error(vec![ValidationIssue::new(
            vec!["body".into(), "model".into()],
            error.to_string(),
            "model_not_found",
            "model_not_found",
        )]),
        Error::Package(_) => validation_error(vec![ValidationIssue::new(
            vec!["body".into()],
            error.to_string(),
            "value_error",
            "invalid_package",
        )]),
        Error::Backend(message) => {
            detail_object(StatusCode::INTERNAL_SERVER_ERROR, "backend_error", message)
        }
        Error::Calibration(message) => detail_object(
            StatusCode::INTERNAL_SERVER_ERROR,
            "calibration_error",
            message,
        ),
        Error::Conformance(message) => detail_object(
            StatusCode::INTERNAL_SERVER_ERROR,
            "conformance_error",
            message,
        ),
        Error::Io(error) => detail_object(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io_error",
            &error.to_string(),
        ),
    }
}
