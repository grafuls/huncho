//! Core error types for the `huncho` engine.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The root error type for the `huncho` core.
///
/// Errors are intentionally flat and carry a human-readable message plus an
/// optional machine-readable `code`. The API layer maps these onto HTTP status
/// codes (see `huncho-api`).
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid model package: {0}")]
    Package(String),

    #[error("invalid request: {0}")]
    Request(String),

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("unsupported operation: {0}")]
    Unsupported(String),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("calibration error: {0}")]
    Calibration(String),

    #[error("conformance error: {0}")]
    Conformance(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl Error {
    /// A short machine-readable code for this error category.
    pub fn code(&self) -> &'static str {
        match self {
            Error::Package(_) => "invalid_package",
            Error::Request(_) => "invalid_request",
            Error::ModelNotFound(_) => "model_not_found",
            Error::Unsupported(_) => "unsupported",
            Error::Backend(_) => "backend_error",
            Error::Calibration(_) => "calibration_error",
            Error::Conformance(_) => "conformance_error",
            Error::Io(_) => "io_error",
            Error::Json(_) => "json_error",
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One segment of a validation error location.
///
/// Object keys serialize as JSON strings and array indices as JSON numbers, so
/// locations point into the request body the way TypeSafe/Jev reports them
/// (for example `["body", "questions", "q1", "criteria"]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LocationSegment {
    Key(String),
    Index(usize),
}

impl LocationSegment {
    pub fn key(key: impl Into<String>) -> Self {
        LocationSegment::Key(key.into())
    }

    pub fn index(index: usize) -> Self {
        LocationSegment::Index(index)
    }
}

impl From<&str> for LocationSegment {
    fn from(value: &str) -> Self {
        LocationSegment::Key(value.to_string())
    }
}

impl From<String> for LocationSegment {
    fn from(value: String) -> Self {
        LocationSegment::Key(value)
    }
}

impl From<usize> for LocationSegment {
    fn from(value: usize) -> Self {
        LocationSegment::Index(value)
    }
}

/// One validation failure in a TypeSafe-style `422` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationIssue {
    /// Path into the request body, starting with `"body"`.
    pub loc: Vec<LocationSegment>,
    /// Human-readable explanation.
    pub msg: String,
    /// Validation error kind (for example `value_error` or `missing`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Optional machine-readable context. Carries huncho's stable `code`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx: Option<serde_json::Map<String, serde_json::Value>>,
}

impl ValidationIssue {
    pub fn new(
        loc: Vec<LocationSegment>,
        msg: impl Into<String>,
        kind: impl Into<String>,
        code: &str,
    ) -> Self {
        let mut ctx = serde_json::Map::new();
        ctx.insert("code".into(), serde_json::Value::String(code.to_string()));
        ValidationIssue {
            loc,
            msg: msg.into(),
            kind: kind.into(),
            ctx: Some(ctx),
        }
    }

    /// A contract constraint violation.
    pub fn value_error(loc: Vec<LocationSegment>, msg: impl Into<String>) -> Self {
        Self::new(loc, msg, "value_error", "invalid_request")
    }

    /// A field whose JSON type is not accepted.
    pub fn type_error(loc: Vec<LocationSegment>, msg: impl Into<String>) -> Self {
        Self::new(loc, msg, "type_error", "invalid_request")
    }

    /// An unknown model name.
    pub fn model_not_found(model: &str) -> Self {
        Self::new(
            vec!["body".into(), "model".into()],
            format!("unknown model `{model}`"),
            "model_not_found",
            "model_not_found",
        )
    }
}

/// A convenience helper that creates a [`fmt`]-style request error.
pub fn request_err(msg: impl fmt::Display) -> Error {
    Error::Request(msg.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_and_issue_shape() {
        let e = Error::Request("bad".into());
        assert_eq!(e.code(), "invalid_request");
        let issue = ValidationIssue::value_error(vec!["body".into(), "model".into()], "bad");
        let value = serde_json::to_value(&issue).unwrap();
        assert_eq!(value["loc"], serde_json::json!(["body", "model"]));
        assert_eq!(value["type"], "value_error");
        assert_eq!(value["ctx"]["code"], "invalid_request");
    }

    #[test]
    fn location_segments_serialize_by_kind() {
        let loc = vec![
            LocationSegment::key("body"),
            LocationSegment::key("questions"),
            LocationSegment::index(3),
        ];
        assert_eq!(
            serde_json::to_value(&loc).unwrap(),
            serde_json::json!(["body", "questions", 3])
        );
    }
}
