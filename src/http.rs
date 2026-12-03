use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post, put},
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::meta::{CasCondition, MetaError};
use crate::node::{AllocRequest, CommitRequest, Node};

#[derive(Deserialize)]
struct ListQuery {
    #[serde(default)]
    prefix: String,
}

/// HTTP rendering of a metadata error. `node::decode_leader` maps it back.
fn error_response(err: MetaError) -> Response {
    let (status, message) = match err {
        MetaError::CasConflict(msg) => (StatusCode::PRECONDITION_FAILED, msg),
        MetaError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
        MetaError::InvalidAlloc(msg) => (StatusCode::BAD_REQUEST, msg),
        MetaError::NoSpace(msg) => (StatusCode::INSUFFICIENT_STORAGE, msg),
        // Retryable: wait for a leader or a fresh read.
        MetaError::Unavailable(msg) => (StatusCode::SERVICE_UNAVAILABLE, msg),
        MetaError::ChecksumMismatch(msg) => (StatusCode::SERVICE_UNAVAILABLE, msg),
        MetaError::Internal(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    };
    let mut response = (status, message).into_response();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    }
    response
}

/// Answer from a node that is not the leader. `421 Misdirected Request` tells a forwarding
/// follower that its idea of the leader is out of date, as distinct from a leader that is
/// temporarily unable to serve.
fn not_the_leader() -> Response {
    (StatusCode::MISDIRECTED_REQUEST, "not the leader").into_response()
}

/// Render the outcome of an operation that only the leader can perform.
fn leader_result<T: Serialize>(result: Option<Result<T, MetaError>>) -> Response {
    match result {
        Some(Ok(value)) => (StatusCode::OK, Json(value)).into_response(),
        Some(Err(e)) => error_response(e),
        None => not_the_leader(),
    }
}

fn parse_cas_headers(headers: &HeaderMap) -> CasCondition {
    if let Some(value) = headers.get(header::IF_NONE_MATCH)
        && value.to_str().is_ok_and(|raw| raw.trim() == "*")
    {
        return CasCondition::IfNoneMatchAny;
    }
    if let Some(value) = headers.get(header::IF_MATCH)
        && let Ok(raw) = value.to_str()
    {
        let etag = raw.trim().trim_matches('"');
        if !etag.is_empty() {
            return CasCondition::IfMatch(etag.to_string());
        }
    }
    CasCondition::None
}

fn with_etag(mut response: Response, etag: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(&format!("\"{etag}\"")) {
        response.headers_mut().insert(header::ETAG, value);
    }
    response
}

pub fn build_router(node: Arc<Node>) -> Router {
    Router::new()
        .route("/healthz", get(handle_health))
        .route("/stats", get(handle_stats))
        // S3-like object API
        .route("/objects", get(handle_list))
        .route(
            "/objects/{*key}",
            put(handle_put)
                .get(handle_get)
                .head(handle_head)
                .delete(handle_delete),
        )
        // Control-plane calls that followers forward to the leader
        .route("/_internal/alloc", post(internal_alloc))
        .route("/_internal/commit", post(internal_commit))
        .route(
            "/_internal/meta/{*key}",
            get(internal_get_meta).delete(internal_delete_meta),
        )
        .route("/_internal/list", get(internal_list))
        .route("/_internal/stats", get(internal_stats))
        .layer(DefaultBodyLimit::max(node.cfg.max_body_bytes))
        .with_state(node)
}

async fn handle_health(State(node): State<Arc<Node>>) -> impl IntoResponse {
    Json(node.health().await)
}

async fn handle_stats(State(node): State<Arc<Node>>) -> Response {
    match node.rpc_stats().await {
        Ok(stats) => (StatusCode::OK, Json(stats)).into_response(),
        Err(e) => error_response(e),
    }
}

async fn handle_put(
    State(node): State<Arc<Node>>,
    Path(key): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let cas = parse_cas_headers(&headers);
    match node.put_object(key, body, cas).await {
        Ok(meta) => with_etag((StatusCode::OK, Json(&meta)).into_response(), &meta.etag),
        Err(e) => error_response(e),
    }
}

async fn handle_get(State(node): State<Arc<Node>>, Path(key): Path<String>) -> Response {
    match node.get_object(&key).await {
        Ok((meta, bytes)) => {
            let mut response = with_etag(
                (
                    StatusCode::OK,
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/octet-stream"),
                    )],
                    bytes,
                )
                    .into_response(),
                &meta.etag,
            );
            if let Ok(value) = HeaderValue::from_str(&meta.size.to_string()) {
                response.headers_mut().insert(header::CONTENT_LENGTH, value);
            }
            response
        }
        Err(e) => error_response(e),
    }
}

async fn handle_head(State(node): State<Arc<Node>>, Path(key): Path<String>) -> Response {
    match node.rpc_get_meta(&key).await {
        Ok(meta) => {
            let mut response = with_etag(StatusCode::OK.into_response(), &meta.etag);
            if let Ok(value) = HeaderValue::from_str(&meta.size.to_string()) {
                response.headers_mut().insert(header::CONTENT_LENGTH, value);
            }
            response
        }
        Err(e) => error_response(e),
    }
}

async fn handle_delete(State(node): State<Arc<Node>>, Path(key): Path<String>) -> Response {
    match node.rpc_delete(&key).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => error_response(e),
    }
}

async fn handle_list(State(node): State<Arc<Node>>, Query(query): Query<ListQuery>) -> Response {
    match node.rpc_list(&query.prefix).await {
        Ok(objects) => (StatusCode::OK, Json(objects)).into_response(),
        Err(e) => error_response(e),
    }
}

// ---- Leader-only endpoints, called by followers ----

async fn internal_alloc(State(node): State<Arc<Node>>, Json(req): Json<AllocRequest>) -> Response {
    leader_result(node.leader_op(move |store| store.alloc(req.size)).await)
}

async fn internal_commit(
    State(node): State<Arc<Node>>,
    Json(req): Json<CommitRequest>,
) -> Response {
    let result = node
        .leader_write(crate::meta::WriteOp::Commit {
            key: req.key,
            alloc_id: req.alloc_id,
            size: req.size,
            etag: req.etag,
            cas: req.cas,
        })
        .await
        .map(|o| match o {
            crate::meta::WriteOutcome::Committed(r) => r,
            crate::meta::WriteOutcome::Deleted(_) => unreachable!(),
        });
    leader_result(result)
}

async fn internal_get_meta(State(node): State<Arc<Node>>, Path(key): Path<String>) -> Response {
    leader_result(node.leader_reader().await.map(|r| r.get(&key)))
}

async fn internal_delete_meta(State(node): State<Arc<Node>>, Path(key): Path<String>) -> Response {
    match node
        .leader_write(crate::meta::WriteOp::Delete { key })
        .await
    {
        Some(crate::meta::WriteOutcome::Deleted(Ok(()))) => StatusCode::NO_CONTENT.into_response(),
        Some(crate::meta::WriteOutcome::Deleted(Err(e))) => error_response(e),
        Some(crate::meta::WriteOutcome::Committed(_)) => unreachable!(),
        None => not_the_leader(),
    }
}

async fn internal_list(State(node): State<Arc<Node>>, Query(query): Query<ListQuery>) -> Response {
    leader_result(
        node.leader_reader()
            .await
            .map(|r| Ok(r.list(&query.prefix))),
    )
}

async fn internal_stats(State(node): State<Arc<Node>>) -> Response {
    leader_result(node.leader_op(|store| Ok(store.stats())).await)
}
