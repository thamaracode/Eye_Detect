use crate::config::AppConfig;
use crate::error::{AppError, AppResult};
use crate::models::GazeConfigDto;
use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::Response;
use serde_json::Value;
use std::process::Stdio;
use tokio::process::Command;
use tokio_util::io::ReaderStream;

/// Validate that a URL points to a standard YouTube host & path.
pub fn is_youtube_url(url: &str) -> bool {
    let s = url.trim().to_ascii_lowercase();
    let without_scheme = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"))
        .unwrap_or(&s);
    let host_stripped = without_scheme
        .strip_prefix("www.")
        .or_else(|| without_scheme.strip_prefix("m."))
        .or_else(|| without_scheme.strip_prefix("music."))
        .unwrap_or(without_scheme);

    (host_stripped.starts_with("youtube.com/watch?v=")
        || host_stripped.starts_with("youtube.com/shorts/")
        || host_stripped.starts_with("youtube.com/live/")
        || host_stripped.starts_with("youtube.com/embed/")
        || host_stripped.starts_with("youtu.be/"))
        && host_stripped.len() > 12
}

/// Fetch YouTube metadata via async Tokio subprocess calling `backend/cli_worker.py youtube-info`.
pub async fn fetch_youtube_info(config: &AppConfig, url: &str) -> AppResult<Value> {
    if !is_youtube_url(url) {
        return Err(AppError::BadRequest(
            "Please enter a valid YouTube URL (youtube.com/watch, youtu.be, or youtube.com/shorts).".into(),
        ));
    }

    let worker = config.project_root.join("backend").join("cli_worker.py");
    let output = Command::new(&config.python_exe)
        .arg(&worker)
        .arg("youtube-info")
        .arg("--url")
        .arg(url.trim())
        .current_dir(&config.project_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| AppError::BadGateway(format!("Failed to launch worker: {e}")))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let last_line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'));
    if let Some(line) = last_line {
        let parsed: Value = serde_json::from_str(line)
            .map_err(|e| AppError::BadGateway(format!("Invalid metadata response: {e}")))?;
        if parsed.get("ok").and_then(Value::as_bool) == Some(true) {
            if let Some(info) = parsed.get("info") {
                return Ok(info.clone());
            }
        }
        if let Some(err) = parsed.get("error").and_then(Value::as_str) {
            return Err(AppError::BadGateway(err.to_string()));
        }
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(AppError::BadGateway(format!(
        "Could not load YouTube video: {}",
        stderr.lines().last().unwrap_or("unknown error")
    )))
}

/// Stream live 3D gaze-tracked MJPEG frames directly from a YouTube URL.
pub async fn stream_youtube_live(
    config: &AppConfig,
    url: &str,
    start_sec: f64,
    gaze_cfg: &GazeConfigDto,
) -> AppResult<Response> {
    if !is_youtube_url(url) {
        return Err(AppError::BadRequest("Invalid YouTube URL.".into()));
    }

    let worker = config.project_root.join("backend").join("cli_worker.py");
    let cfg_json = serde_json::to_string(gaze_cfg)
        .map_err(|e| AppError::Internal(format!("Config serialization failed: {e}")))?;

    let mut child = Command::new(&config.python_exe)
        .arg(&worker)
        .arg("youtube-live")
        .arg("--url")
        .arg(url.trim())
        .arg("--start-sec")
        .arg(format!("{:.2}", start_sec.max(0.0)))
        .arg("--config-json")
        .arg(&cfg_json)
        .current_dir(&config.project_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| AppError::BadGateway(format!("Failed to start live stream worker: {e}")))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| AppError::Internal("Live stream stdout pipe unavailable".into()))?;

    let stream = ReaderStream::new(stdout);
    // Keep child alive inside stream drop guard by spawning monitor
    tokio::spawn(async move {
        let _ = child.wait().await;
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            "multipart/x-mixed-replace; boundary=frame",
        )
        .header(header::CACHE_CONTROL, "no-cache, no-store, must-revalidate")
        .body(Body::from_stream(stream))
        .map_err(|e| AppError::Internal(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_youtube_urls() {
        assert!(is_youtube_url(
            "https://www.youtube.com/watch?v=jNQXAC9IVRw"
        ));
        assert!(is_youtube_url("https://youtu.be/jNQXAC9IVRw"));
        assert!(is_youtube_url("https://youtube.com/shorts/abc123456"));
        assert!(!is_youtube_url("https://example.com/video.mp4"));
        assert!(!is_youtube_url("javascript:alert(1)"));
    }
}
