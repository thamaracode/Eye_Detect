use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Gaze analysis configuration matching the existing frontend/app.js contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GazeConfigDto {
    pub max_faces: usize,
    pub smoothing: f64,
    pub eye_sensitivity: f64,
    pub glow_intensity: f64,
    pub max_dimension: u32,
    pub beam_style: String,
    pub show_all_faces: bool,
    pub show_eye_inset: bool,
    pub show_hud: bool,
    pub show_depth_rings: bool,
    pub show_reticle: bool,
    pub enable_objects: bool,
    pub show_heatmap: bool,
}

impl Default for GazeConfigDto {
    fn default() -> Self {
        Self {
            max_faces: 10,
            smoothing: 0.55,
            eye_sensitivity: 1.15,
            glow_intensity: 0.9,
            max_dimension: 1280,
            beam_style: "astra".to_string(),
            show_all_faces: true,
            show_eye_inset: true,
            show_hud: true,
            show_depth_rings: true,
            show_reticle: true,
            enable_objects: true,
            show_heatmap: false,
        }
    }
}

impl GazeConfigDto {
    pub fn sanitize(&mut self) {
        self.max_faces = self.max_faces.clamp(1, 12);
        self.smoothing = self.smoothing.clamp(0.0, 0.90);
        self.eye_sensitivity = self.eye_sensitivity.clamp(0.3, 2.0);
        self.glow_intensity = self.glow_intensity.clamp(0.2, 2.0);
        self.max_dimension = self.max_dimension.clamp(480, 1920);
        if !matches!(self.beam_style.as_str(), "astra" | "straight" | "cone") {
            self.beam_style = "astra".to_string();
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Processing,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub filename: String,
    pub status: JobStatus,
    pub stage: String,
    pub progress: f64,
    pub frame: u64,
    pub total_frames: u64,
    pub stats: Option<Value>,
    pub error: Option<String>,
    pub video_url: Option<String>,
    pub download_url: Option<String>,
    pub json_url: Option<String>,
    pub csv_url: Option<String>,
    #[serde(skip)]
    pub input_path: String,
    #[serde(skip)]
    pub output_path: String,
    #[serde(skip)]
    pub json_path: Option<String>,
    #[serde(skip)]
    pub csv_path: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct AnalyzeCreatedResponse {
    pub job_id: String,
    pub status: &'static str,
}

#[derive(Debug, Deserialize)]
pub struct YoutubeInfoQuery {
    pub url: String,
}

#[derive(Debug, Deserialize)]
pub struct YoutubeLiveQuery {
    pub url: String,
    #[serde(default)]
    pub start_sec: f64,
    #[serde(default = "default_max_faces")]
    pub max_faces: usize,
    #[serde(default = "default_smoothing")]
    pub smoothing: f64,
    #[serde(default = "default_sens")]
    pub eye_sensitivity: f64,
    #[serde(default = "default_glow")]
    pub glow_intensity: f64,
    #[serde(default = "default_beam")]
    pub beam_style: String,
    #[serde(default = "default_true")]
    pub show_all_faces: bool,
    #[serde(default = "default_true")]
    pub show_eye_inset: bool,
    #[serde(default = "default_true")]
    pub show_hud: bool,
    #[serde(default = "default_true")]
    pub show_depth_rings: bool,
    #[serde(default = "default_true")]
    pub show_reticle: bool,
}

#[derive(Debug, Deserialize)]
pub struct YoutubeAnalyzeForm {
    pub url: String,
    #[serde(default)]
    pub start_sec: f64,
    #[serde(default = "default_duration")]
    pub duration_sec: f64,
    #[serde(default = "default_max_faces")]
    pub max_faces: usize,
    #[serde(default = "default_smoothing")]
    pub smoothing: f64,
    #[serde(default = "default_sens")]
    pub eye_sensitivity: f64,
    #[serde(default = "default_glow")]
    pub glow_intensity: f64,
    #[serde(default = "default_yt_dim")]
    pub max_dimension: u32,
    #[serde(default = "default_beam")]
    pub beam_style: String,
    #[serde(default = "default_true")]
    pub show_all_faces: bool,
    #[serde(default = "default_true")]
    pub show_eye_inset: bool,
    #[serde(default = "default_true")]
    pub show_hud: bool,
    #[serde(default = "default_true")]
    pub show_depth_rings: bool,
    #[serde(default = "default_true")]
    pub show_reticle: bool,
    #[serde(default = "default_true")]
    pub enable_objects: bool,
    #[serde(default)]
    pub show_heatmap: bool,
}

fn default_max_faces() -> usize {
    10
}
fn default_smoothing() -> f64 {
    0.55
}
fn default_sens() -> f64 {
    1.15
}
fn default_glow() -> f64 {
    0.9
}
fn default_beam() -> String {
    "astra".to_string()
}
fn default_true() -> bool {
    true
}
fn default_duration() -> f64 {
    30.0
}
fn default_yt_dim() -> u32 {
    720
}
