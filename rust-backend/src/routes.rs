use crate::error::{AppError, AppResult};
use crate::models::{
    AnalyzeCreatedResponse, GazeConfigDto, JobRecord, JobStatus, YoutubeAnalyzeForm,
    YoutubeInfoQuery, YoutubeLiveQuery,
};
use crate::state::AppState;
use crate::worker::{spawn_local_video_job, spawn_youtube_video_job, YoutubeJobSpec};
use crate::youtube::{fetch_youtube_info, is_youtube_url, stream_youtube_live};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Form, Json, Router};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tokio_util::io::ReaderStream;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

const ALLOWED_EXTENSIONS: &[&str] = &[".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"];

pub fn build_router(state: AppState) -> Router {
    let max_body = state.config.max_upload_bytes;
    let frontend_dir = state.config.frontend_dir.clone();

    let api = Router::new()
        .route("/api/health", get(health))
        .route("/api/analyze", post(analyze_video))
        .route("/api/jobs/{job_id}", get(get_job_status))
        .route("/api/jobs/{job_id}/video", get(stream_output_video))
        .route("/api/jobs/{job_id}/download", get(download_output_video))
        .route("/api/jobs/{job_id}/export/json", get(export_job_json))
        .route("/api/jobs/{job_id}/export/csv", get(export_job_csv))
        .route("/api/youtube/info", get(youtube_info))
        .route("/api/youtube/live", get(youtube_live))
        .route("/api/youtube/analyze", post(analyze_youtube))
        .route("/api/model/face_landmarker.task", get(serve_face_model))
        .route(
            "/api/model/efficientdet_lite0.tflite",
            get(serve_object_model),
        )
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state);

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    api.fallback_service(ServeDir::new(frontend_dir).append_index_html_on_directories(true))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "engine": "rust-axum" }))
}

fn sanitize_stem(filename: &str) -> String {
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let clean: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if clean.is_empty() {
        "video".to_string()
    } else {
        clean
    }
}

fn parse_bool(val: &str, default: bool) -> bool {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => true,
        "false" | "0" | "no" | "off" => false,
        _ => default,
    }
}

async fn analyze_video(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> AppResult<Json<AnalyzeCreatedResponse>> {
    tokio::fs::create_dir_all(&state.config.upload_dir).await?;
    tokio::fs::create_dir_all(&state.config.output_dir).await?;

    let mut cfg = GazeConfigDto::default();
    let mut uploaded_path: Option<PathBuf> = None;
    let mut original_filename = String::from("upload.mp4");
    let job_id = Uuid::new_v4().simple().to_string()[..12].to_string();

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("Multipart error: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            let fname = field.file_name().unwrap_or("upload.mp4").to_string();
            let ext = Path::new(&fname)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{}", e.to_ascii_lowercase()))
                .unwrap_or_default();

            if !ALLOWED_EXTENSIONS.contains(&ext.as_str()) {
                return Err(AppError::BadRequest(format!(
                    "Unsupported video format '{ext}'. Supported: {}",
                    ALLOWED_EXTENSIONS.join(", ")
                )));
            }

            let safe_stem = sanitize_stem(&fname);
            let dst = state
                .config
                .upload_dir
                .join(format!("{job_id}_{safe_stem}{ext}"));
            let mut file = File::create(&dst).await?;
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|e| AppError::BadRequest(format!("Failed reading upload chunk: {e}")))?
            {
                file.write_all(&chunk).await?;
            }
            file.flush().await?;
            original_filename = fname;
            uploaded_path = Some(dst);
        } else {
            let val = field.text().await.unwrap_or_default();
            match name.as_str() {
                "max_faces" => {
                    if let Ok(v) = val.parse() {
                        cfg.max_faces = v;
                    }
                }
                "smoothing" => {
                    if let Ok(v) = val.parse() {
                        cfg.smoothing = v;
                    }
                }
                "eye_sensitivity" => {
                    if let Ok(v) = val.parse() {
                        cfg.eye_sensitivity = v;
                    }
                }
                "glow_intensity" => {
                    if let Ok(v) = val.parse() {
                        cfg.glow_intensity = v;
                    }
                }
                "max_dimension" => {
                    if let Ok(v) = val.parse() {
                        cfg.max_dimension = v;
                    }
                }
                "beam_style" => cfg.beam_style = val,
                "show_all_faces" => cfg.show_all_faces = parse_bool(&val, true),
                "show_eye_inset" => cfg.show_eye_inset = parse_bool(&val, true),
                "show_hud" => cfg.show_hud = parse_bool(&val, true),
                "show_depth_rings" => cfg.show_depth_rings = parse_bool(&val, true),
                "show_reticle" => cfg.show_reticle = parse_bool(&val, true),
                "enable_objects" => cfg.enable_objects = parse_bool(&val, true),
                "show_heatmap" => cfg.show_heatmap = parse_bool(&val, false),
                _ => {}
            }
        }
    }

    let input_path = uploaded_path
        .ok_or_else(|| AppError::BadRequest("Missing video 'file' field in upload.".into()))?;
    cfg.sanitize();

    let safe_stem = sanitize_stem(&original_filename);
    let output_path = state
        .config
        .output_dir
        .join(format!("{job_id}_{safe_stem}_gaze3d.mp4"));

    let record = JobRecord {
        job_id: job_id.clone(),
        filename: original_filename,
        status: JobStatus::Processing,
        stage: "queued".to_string(),
        progress: 0.0,
        frame: 0,
        total_frames: 0,
        stats: None,
        error: None,
        video_url: None,
        download_url: None,
        json_url: None,
        csv_url: None,
        input_path: input_path.to_string_lossy().into_owned(),
        output_path: output_path.to_string_lossy().into_owned(),
        json_path: None,
        csv_path: None,
    };

    state.jobs.write().await.insert(job_id.clone(), record);
    spawn_local_video_job(
        state,
        job_id.clone(),
        input_path.to_string_lossy().into_owned(),
        output_path.to_string_lossy().into_owned(),
        cfg,
    );

    Ok(Json(AnalyzeCreatedResponse {
        job_id,
        status: "processing",
    }))
}

async fn get_job_status(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Json<JobRecord>> {
    let jobs = state.jobs.read().await;
    let job = jobs
        .get(&job_id)
        .cloned()
        .ok_or_else(|| AppError::NotFound("Job not found".into()))?;
    Ok(Json(job))
}

async fn serve_file_stream(
    path: &Path,
    content_type: &str,
    attachment: bool,
) -> AppResult<Response> {
    if !path.is_file() {
        return Err(AppError::NotFound("Requested file not ready".into()));
    }
    let file = File::open(path).await?;
    let meta = file.metadata().await?;
    let stream = ReaderStream::new(file);

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CONTENT_LENGTH, meta.len());

    if attachment {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output.bin");
        builder = builder.header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{name}\""),
        );
    }

    builder
        .body(Body::from_stream(stream))
        .map_err(|e| AppError::Internal(e.to_string()))
}

async fn stream_output_video(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Response> {
    let path = {
        let jobs = state.jobs.read().await;
        let job = jobs
            .get(&job_id)
            .filter(|j| j.status == JobStatus::Completed)
            .ok_or_else(|| AppError::NotFound("Processed video not ready".into()))?;
        PathBuf::from(&job.output_path)
    };
    serve_file_stream(&path, "video/mp4", false).await
}

async fn download_output_video(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Response> {
    let path = {
        let jobs = state.jobs.read().await;
        let job = jobs
            .get(&job_id)
            .filter(|j| j.status == JobStatus::Completed)
            .ok_or_else(|| AppError::NotFound("Processed video not ready".into()))?;
        PathBuf::from(&job.output_path)
    };
    serve_file_stream(&path, "video/mp4", true).await
}

async fn export_job_json(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Response> {
    let path = {
        let jobs = state.jobs.read().await;
        let job = jobs
            .get(&job_id)
            .ok_or_else(|| AppError::NotFound("JSON report not ready".into()))?;
        PathBuf::from(
            job.json_path
                .as_deref()
                .ok_or_else(|| AppError::NotFound("JSON report not ready".into()))?,
        )
    };
    serve_file_stream(&path, "application/json", true).await
}

async fn export_job_csv(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> AppResult<Response> {
    let path = {
        let jobs = state.jobs.read().await;
        let job = jobs
            .get(&job_id)
            .ok_or_else(|| AppError::NotFound("CSV report not ready".into()))?;
        PathBuf::from(
            job.csv_path
                .as_deref()
                .ok_or_else(|| AppError::NotFound("CSV report not ready".into()))?,
        )
    };
    serve_file_stream(&path, "text/csv", true).await
}

async fn youtube_info(
    State(state): State<AppState>,
    Query(q): Query<YoutubeInfoQuery>,
) -> AppResult<Json<Value>> {
    let info = fetch_youtube_info(&state.config, &q.url).await?;
    Ok(Json(info))
}

async fn youtube_live(
    State(state): State<AppState>,
    Query(q): Query<YoutubeLiveQuery>,
) -> AppResult<Response> {
    let mut cfg = GazeConfigDto {
        max_faces: q.max_faces,
        smoothing: q.smoothing,
        eye_sensitivity: q.eye_sensitivity,
        glow_intensity: q.glow_intensity,
        beam_style: q.beam_style,
        show_all_faces: q.show_all_faces,
        show_eye_inset: q.show_eye_inset,
        show_hud: q.show_hud,
        show_depth_rings: q.show_depth_rings,
        show_reticle: q.show_reticle,
        ..GazeConfigDto::default()
    };
    cfg.sanitize();
    stream_youtube_live(&state.config, &q.url, q.start_sec, &cfg).await
}

async fn analyze_youtube(
    State(state): State<AppState>,
    Form(form): Form<YoutubeAnalyzeForm>,
) -> AppResult<Json<AnalyzeCreatedResponse>> {
    if !is_youtube_url(&form.url) {
        return Err(AppError::BadRequest(
            "Please enter a valid YouTube URL (youtube.com/watch, youtu.be, or youtube.com/shorts).".into(),
        ));
    }
    tokio::fs::create_dir_all(&state.config.upload_dir).await?;
    tokio::fs::create_dir_all(&state.config.output_dir).await?;

    let mut cfg = GazeConfigDto {
        max_faces: form.max_faces,
        smoothing: form.smoothing,
        eye_sensitivity: form.eye_sensitivity,
        glow_intensity: form.glow_intensity,
        max_dimension: form.max_dimension,
        beam_style: form.beam_style,
        show_all_faces: form.show_all_faces,
        show_eye_inset: form.show_eye_inset,
        show_hud: form.show_hud,
        show_depth_rings: form.show_depth_rings,
        show_reticle: form.show_reticle,
        enable_objects: form.enable_objects,
        show_heatmap: form.show_heatmap,
    };
    cfg.sanitize();

    let job_id = Uuid::new_v4().simple().to_string()[..12].to_string();
    let dl_path = state
        .config
        .upload_dir
        .join(format!("{job_id}_youtube.mp4"));
    let output_path = state
        .config
        .output_dir
        .join(format!("{job_id}_youtube_gaze3d.mp4"));

    let record = JobRecord {
        job_id: job_id.clone(),
        filename: "youtube_video.mp4".to_string(),
        status: JobStatus::Processing,
        stage: "downloading".to_string(),
        progress: 1.0,
        frame: 0,
        total_frames: 0,
        stats: None,
        error: None,
        video_url: None,
        download_url: None,
        json_url: None,
        csv_url: None,
        input_path: String::new(),
        output_path: output_path.to_string_lossy().into_owned(),
        json_path: None,
        csv_path: None,
    };

    state.jobs.write().await.insert(job_id.clone(), record);
    spawn_youtube_video_job(
        state,
        YoutubeJobSpec {
            job_id: job_id.clone(),
            url: form.url.trim().to_string(),
            start_sec: form.start_sec,
            duration_sec: form.duration_sec,
            download_path: dl_path.to_string_lossy().into_owned(),
            output_path: output_path.to_string_lossy().into_owned(),
            cfg,
        },
    );

    Ok(Json(AnalyzeCreatedResponse {
        job_id,
        status: "processing",
    }))
}

async fn serve_face_model(State(state): State<AppState>) -> AppResult<Response> {
    let path = state.config.models_dir.join("face_landmarker.task");
    serve_file_stream(&path, "application/octet-stream", false).await
}

async fn serve_object_model(State(state): State<AppState>) -> AppResult<Response> {
    let path = state.config.models_dir.join("efficientdet_lite0.tflite");
    serve_file_stream(&path, "application/octet-stream", false).await
}
