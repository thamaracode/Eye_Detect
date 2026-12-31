use axum::body::Body;
use axum::http::{Request, StatusCode};
use gaze3d_server::config::AppConfig;
use gaze3d_server::routes::build_router;
use gaze3d_server::state::AppState;
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

fn test_app() -> axum::Router {
    let config = AppConfig::from_env();
    let state = AppState::new(config);
    build_router(state)
}

#[tokio::test]
async fn health_returns_ok_json() {
    let app = test_app();
    let res = app
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["status"], "ok");
    assert_eq!(val["engine"], "rust-axum");
}

#[tokio::test]
async fn unknown_job_returns_404_with_detail() {
    let app = test_app();
    let res = app
        .oneshot(
            Request::builder()
                .uri("/api/jobs/nonexistent123")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["detail"], "Job not found");
}

#[tokio::test]
async fn invalid_youtube_url_returns_400() {
    let app = test_app();
    let res = app
        .oneshot(
            Request::builder()
                .uri("/api/youtube/info?url=https://evil.example/video.mp4")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn serves_bundled_models_and_frontend_index() {
    let app = test_app();
    let res = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let model_res = app
        .oneshot(
            Request::builder()
                .uri("/api/model/face_landmarker.task")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(model_res.status(), StatusCode::OK);
}
