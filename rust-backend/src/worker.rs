use crate::models::{GazeConfigDto, JobStatus};
use crate::state::AppState;
use serde_json::Value;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tracing::{error, info, warn};

/// Run a local uploaded video analysis job asynchronously under the Semaphore worker pool.
pub fn spawn_local_video_job(
    state: AppState,
    job_id: String,
    input_path: String,
    output_path: String,
    cfg: GazeConfigDto,
) {
    tokio::spawn(async move {
        let _permit = match state.worker_permits.acquire().await {
            Ok(p) => p,
            Err(_) => {
                mark_failed(&state, &job_id, "Server shutting down").await;
                return;
            }
        };

        let worker = state
            .config
            .project_root
            .join("backend")
            .join("cli_worker.py");
        let cfg_json = match serde_json::to_string(&cfg) {
            Ok(s) => s,
            Err(e) => {
                mark_failed(&state, &job_id, &format!("Invalid config: {e}")).await;
                return;
            }
        };

        let mut cmd = Command::new(&state.config.python_exe);
        cmd.arg(&worker)
            .arg("analyze")
            .arg("--input")
            .arg(&input_path)
            .arg("--output")
            .arg(&output_path)
            .arg("--config-json")
            .arg(&cfg_json)
            .current_dir(&state.config.project_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        run_worker_command(&state, job_id, cmd).await;
    });
}

pub struct YoutubeJobSpec {
    pub job_id: String,
    pub url: String,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub download_path: String,
    pub output_path: String,
    pub cfg: GazeConfigDto,
}

/// Run a YouTube clip download + 3D gaze analysis job asynchronously under the Semaphore pool.
pub fn spawn_youtube_video_job(state: AppState, spec: YoutubeJobSpec) {
    tokio::spawn(async move {
        let _permit = match state.worker_permits.acquire().await {
            Ok(p) => p,
            Err(_) => {
                mark_failed(&state, &spec.job_id, "Server shutting down").await;
                return;
            }
        };

        let worker = state
            .config
            .project_root
            .join("backend")
            .join("cli_worker.py");
        let cfg_json = match serde_json::to_string(&spec.cfg) {
            Ok(s) => s,
            Err(e) => {
                mark_failed(&state, &spec.job_id, &format!("Invalid config: {e}")).await;
                return;
            }
        };

        let mut cmd = Command::new(&state.config.python_exe);
        cmd.arg(&worker)
            .arg("youtube-analyze")
            .arg("--url")
            .arg(&spec.url)
            .arg("--start-sec")
            .arg(format!("{:.2}", spec.start_sec.max(0.0)))
            .arg("--duration-sec")
            .arg(format!("{:.2}", spec.duration_sec.max(0.0)))
            .arg("--download-path")
            .arg(&spec.download_path)
            .arg("--output")
            .arg(&spec.output_path)
            .arg("--config-json")
            .arg(&cfg_json)
            .current_dir(&state.config.project_root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        run_worker_command(&state, spec.job_id, cmd).await;
    });
}

async fn run_worker_command(state: &AppState, job_id: String, mut cmd: Command) {
    info!(job_id = %job_id, "Starting video analysis worker");
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            mark_failed(state, &job_id, &format!("Failed to spawn worker: {e}")).await;
            return;
        }
    };

    let Some(stdout) = child.stdout.take() else {
        mark_failed(state, &job_id, "Worker stdout unavailable").await;
        return;
    };

    let mut lines = BufReader::new(stdout).lines();
    let mut completed_ok = false;

    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        match val.get("type").and_then(Value::as_str) {
            Some("progress") => {
                let mut jobs = state.jobs.write().await;
                if let Some(job) = jobs.get_mut(&job_id) {
                    if let Some(f) = val.get("frame").and_then(Value::as_u64) {
                        job.frame = f;
                    }
                    if let Some(tf) = val.get("total_frames").and_then(Value::as_u64) {
                        job.total_frames = tf;
                    }
                    if let Some(st) = val.get("stage").and_then(Value::as_str) {
                        job.stage = st.to_string();
                    }
                    if let Some(p) = val.get("progress").and_then(Value::as_f64) {
                        job.progress = p;
                    }
                }
            }
            Some("meta") => {
                let mut jobs = state.jobs.write().await;
                if let Some(job) = jobs.get_mut(&job_id) {
                    if let Some(name) = val.get("filename").and_then(Value::as_str) {
                        job.filename = name.to_string();
                    }
                    if let Some(ip) = val.get("input_path").and_then(Value::as_str) {
                        job.input_path = ip.to_string();
                    }
                }
            }
            Some("done") => {
                completed_ok = true;
                let stats = val.get("stats").cloned();
                let json_path = stats
                    .as_ref()
                    .and_then(|s| s.get("json_path"))
                    .and_then(Value::as_str)
                    .map(String::from);
                let csv_path = stats
                    .as_ref()
                    .and_then(|s| s.get("csv_path"))
                    .and_then(Value::as_str)
                    .map(String::from);

                let mut jobs = state.jobs.write().await;
                if let Some(job) = jobs.get_mut(&job_id) {
                    job.status = JobStatus::Completed;
                    job.stage = "done".to_string();
                    job.progress = 100.0;
                    job.stats = stats;
                    job.json_path = json_path;
                    job.csv_path = csv_path;
                    job.video_url = Some(format!("/api/jobs/{job_id}/video"));
                    job.download_url = Some(format!("/api/jobs/{job_id}/download"));
                    job.json_url = Some(format!("/api/jobs/{job_id}/export/json"));
                    job.csv_url = Some(format!("/api/jobs/{job_id}/export/csv"));
                }
                info!(job_id = %job_id, "Video analysis completed");
            }
            Some("error") => {
                let msg = val
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("Unknown worker error");
                mark_failed(state, &job_id, msg).await;
                return;
            }
            _ => {}
        }
    }

    let status = child.wait().await;
    if !completed_ok {
        warn!(job_id = %job_id, ?status, "Worker exited without completion payload");
        mark_failed(state, &job_id, "Video processing terminated unexpectedly").await;
    }
}

async fn mark_failed(state: &AppState, job_id: &str, msg: &str) {
    error!(job_id = %job_id, error = %msg, "Job failed");
    let mut jobs = state.jobs.write().await;
    if let Some(job) = jobs.get_mut(job_id) {
        job.status = JobStatus::Failed;
        job.error = Some(msg.to_string());
    }
}
