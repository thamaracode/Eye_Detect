use std::env;
use std::path::PathBuf;

/// Runtime configuration loaded from environment variables with safe defaults.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub project_root: PathBuf,
    pub frontend_dir: PathBuf,
    pub upload_dir: PathBuf,
    pub output_dir: PathBuf,
    pub models_dir: PathBuf,
    pub python_exe: PathBuf,
    pub max_concurrent_jobs: usize,
    pub max_upload_bytes: usize,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let project_root = env::var("GAZE3D_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                // Default to parent of rust-backend/ when launched from rust-backend/, else cwd
                let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                if cwd.join("frontend").is_dir() {
                    cwd
                } else if let Some(parent) = cwd.parent() {
                    if parent.join("frontend").is_dir() {
                        parent.to_path_buf()
                    } else {
                        cwd
                    }
                } else {
                    cwd
                }
            });

        let port = env::var("PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(8085);

        let host = env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());

        let max_concurrent_jobs = env::var("MAX_CONCURRENT_JOBS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 8);

        let max_upload_bytes = env::var("MAX_UPLOAD_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512)
            * 1024
            * 1024;

        let default_py = if cfg!(windows) {
            project_root
                .join(".venv")
                .join("Scripts")
                .join("python.exe")
        } else {
            project_root.join(".venv").join("bin").join("python")
        };
        let python_exe = env::var("GAZE3D_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                if default_py.is_file() {
                    default_py
                } else {
                    PathBuf::from("python")
                }
            });

        let data_dir = project_root.join("data");
        Self {
            host,
            port,
            frontend_dir: project_root.join("frontend"),
            upload_dir: data_dir.join("uploads"),
            output_dir: data_dir.join("outputs"),
            models_dir: project_root.join("models"),
            python_exe,
            project_root,
            max_concurrent_jobs,
            max_upload_bytes,
        }
    }
}
