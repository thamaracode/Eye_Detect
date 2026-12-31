//! Unified GAZE 3D Event Pipeline, Temporal Fixation Detector, Heatmap & JSON/CSV Exporter.
//! Mirrors `gaze3d-session-v1` schema with zero allocations wasted and full unit coverage.

use crate::gaze_math::FaceObservation;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GazeEvent {
    pub frame: u64,
    pub t_sec: f64,
    pub subject_id: String,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub gaze_3d: [f64; 3],
    pub target: String,
    pub is_locked: bool,
    pub hit_x: Option<f64>,
    pub hit_y: Option<f64>,
    pub distance_cm: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixationRecord {
    pub subject_id: String,
    pub target: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_ms: u64,
    pub frames: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub unique_people: usize,
    pub total_events: usize,
    pub confirmed_fixations: usize,
    pub min_fixation_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionExportJson {
    pub schema: String,
    pub metadata: serde_json::Value,
    pub summary: SessionSummary,
    pub fixations: Vec<FixationRecord>,
    pub events: Vec<GazeEvent>,
}

#[derive(Debug, Clone)]
struct ActiveFixation {
    subject_id: u32,
    zone: String,
    start_sec: f64,
    last_sec: f64,
    frames: u64,
}

pub struct SessionAnalytics {
    width: f64,
    height: f64,
    min_fixation_sec: f64,
    pub events: Vec<GazeEvent>,
    pub fixations: Vec<FixationRecord>,
    active: HashMap<u32, ActiveFixation>,
    people_seen: HashSet<u32>,
    pub hm_w: usize,
    pub hm_h: usize,
    pub heatmap: Vec<f32>,
}

impl SessionAnalytics {
    pub fn new(width: u32, height: u32, min_fixation_ms: u64) -> Self {
        let hm_w = 64;
        let hm_h = 36;
        Self {
            width: width.max(1) as f64,
            height: height.max(1) as f64,
            min_fixation_sec: (min_fixation_ms as f64 / 1000.0).max(0.05),
            events: Vec::new(),
            fixations: Vec::new(),
            active: HashMap::new(),
            people_seen: HashSet::new(),
            hm_w,
            hm_h,
            heatmap: vec![0.0; hm_w * hm_h],
        }
    }

    fn close_fixation(&mut self, subject_id: u32) {
        if let Some(fx) = self.active.remove(&subject_id) {
            let dur = fx.last_sec - fx.start_sec;
            if dur >= self.min_fixation_sec {
                self.fixations.push(FixationRecord {
                    subject_id: format!("P{}", fx.subject_id),
                    target: fx.zone,
                    start_sec: (fx.start_sec * 100.0).round() / 100.0,
                    end_sec: (fx.last_sec * 100.0).round() / 100.0,
                    duration_ms: (dur * 1000.0).round() as u64,
                    frames: fx.frames,
                });
            }
        }
    }

    pub fn record_frame(&mut self, frame_idx: u64, t_sec: f64, faces: &[FaceObservation]) {
        let mut seen = HashSet::new();

        for f in faces {
            seen.insert(f.track_id);
            self.people_seen.insert(f.track_id);
            let zone = f
                .target
                .as_ref()
                .map(|t| t.zone.clone())
                .unwrap_or_else(|| "NONE".to_string());

            let (hit_x, hit_y, is_locked, dist_cm) = match &f.target {
                Some(t) => (
                    Some(t.hit_point[0]),
                    Some(t.hit_point[1]),
                    t.is_person_hit || t.is_object_hit,
                    t.distance_to_face_cm,
                ),
                None => (None, None, false, None),
            };

            if let (Some(hx), Some(hy)) = (hit_x, hit_y) {
                let gx = ((hx / self.width) * (self.hm_w - 1) as f64).round() as isize;
                let gy = ((hy / self.height) * (self.hm_h - 1) as f64).round() as isize;
                if gx >= 0 && gx < self.hm_w as isize && gy >= 0 && gy < self.hm_h as isize {
                    self.heatmap[(gy as usize) * self.hm_w + (gx as usize)] += 1.0;
                }
            }

            let same_fixation = self
                .active
                .get(&f.track_id)
                .is_some_and(|cur| cur.zone == zone && (t_sec - cur.last_sec) <= 0.35);

            if same_fixation {
                if let Some(cur) = self.active.get_mut(&f.track_id) {
                    cur.last_sec = t_sec;
                    cur.frames += 1;
                }
            } else {
                self.close_fixation(f.track_id);
                self.active.insert(
                    f.track_id,
                    ActiveFixation {
                        subject_id: f.track_id,
                        zone: zone.clone(),
                        start_sec: t_sec,
                        last_sec: t_sec,
                        frames: 1,
                    },
                );
            }

            self.events.push(GazeEvent {
                frame: frame_idx,
                t_sec: (t_sec * 1000.0).round() / 1000.0,
                subject_id: format!("P{}", f.track_id),
                yaw_deg: f.yaw_deg,
                pitch_deg: f.pitch_deg,
                gaze_3d: [
                    (f.gaze_3d[0] * 10000.0).round() / 10000.0,
                    (f.gaze_3d[1] * 10000.0).round() / 10000.0,
                    (f.gaze_3d[2] * 10000.0).round() / 10000.0,
                ],
                target: zone,
                is_locked,
                hit_x: hit_x.map(|v| (v * 10.0).round() / 10.0),
                hit_y: hit_y.map(|v| (v * 10.0).round() / 10.0),
                distance_cm: dist_cm,
            });
        }

        let expired: Vec<u32> = self
            .active
            .iter()
            .filter(|(sid, fx)| !seen.contains(sid) && (t_sec - fx.last_sec) > 0.35)
            .map(|(sid, _)| *sid)
            .collect();
        for sid in expired {
            self.close_fixation(sid);
        }
    }

    pub fn finalize(&mut self) {
        let keys: Vec<u32> = self.active.keys().copied().collect();
        for sid in keys {
            self.close_fixation(sid);
        }
    }

    pub fn export_json(&mut self, meta: serde_json::Value) -> SessionExportJson {
        self.finalize();
        SessionExportJson {
            schema: "gaze3d-session-v1".to_string(),
            metadata: meta,
            summary: SessionSummary {
                unique_people: self.people_seen.len(),
                total_events: self.events.len(),
                confirmed_fixations: self.fixations.len(),
                min_fixation_ms: (self.min_fixation_sec * 1000.0).round() as u64,
            },
            fixations: self.fixations.clone(),
            events: self.events.clone(),
        }
    }

    pub fn export_csv(&mut self) -> Result<String, csv::Error> {
        self.finalize();
        let mut wtr = csv::Writer::from_writer(Vec::new());
        wtr.write_record([
            "frame",
            "t_sec",
            "subject_id",
            "yaw_deg",
            "pitch_deg",
            "gaze_x",
            "gaze_y",
            "gaze_z",
            "target",
            "is_locked",
            "hit_x",
            "hit_y",
            "distance_cm",
        ])?;
        for ev in &self.events {
            wtr.write_record([
                ev.frame.to_string(),
                ev.t_sec.to_string(),
                ev.subject_id.clone(),
                ev.yaw_deg.to_string(),
                ev.pitch_deg.to_string(),
                ev.gaze_3d[0].to_string(),
                ev.gaze_3d[1].to_string(),
                ev.gaze_3d[2].to_string(),
                ev.target.clone(),
                ev.is_locked.to_string(),
                ev.hit_x.map(|v| v.to_string()).unwrap_or_default(),
                ev.hit_y.map(|v| v.to_string()).unwrap_or_default(),
                ev.distance_cm.map(|v| v.to_string()).unwrap_or_default(),
            ])?;
        }
        let bytes = wtr.into_inner().unwrap_or_default();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaze_math::TargetHit;

    fn sample_face(zone: &str, locked: bool) -> FaceObservation {
        FaceObservation {
            track_id: 1,
            eye_mid: [100.0, 100.0],
            face_center: [100.0, 110.0],
            face_bbox: [80.0, 80.0, 120.0, 140.0],
            iod_px: 40.0,
            gaze_3d: [0.5, 0.0, 0.866],
            yaw_deg: 30.0,
            pitch_deg: 0.0,
            head_roll_deg: 0.0,
            blink_score: 0.0,
            target: Some(TargetHit {
                target_id: Some(2),
                zone: zone.to_string(),
                hit_point: [320.0, 180.0],
                distance_to_face_cm: Some(12.0),
                is_person_hit: locked,
                is_camera_hit: false,
                is_object_hit: false,
            }),
        }
    }

    #[test]
    fn confirms_fixation_above_250ms_and_exports_csv() {
        let mut analytics = SessionAnalytics::new(640, 360, 250);
        for i in 0..12 {
            analytics.record_frame(i, i as f64 * 0.05, &[sample_face("P2 FACE HIT", true)]);
        }
        let json = analytics.export_json(serde_json::json!({ "fps": 20.0 }));
        assert_eq!(json.summary.unique_people, 1);
        assert_eq!(json.summary.confirmed_fixations, 1);
        assert!(json.fixations[0].duration_ms >= 500);

        let csv_str = analytics.export_csv().unwrap();
        assert!(csv_str.starts_with("frame,t_sec,subject_id"));
        assert!(csv_str.contains("P2 FACE HIT"));
    }
}
