//! Pure-Rust 3D gaze math: One-Euro adaptive filtering, 3D head-pose × eyeball
//! composition, and 2D/3D ray-to-person / ray-to-object AABB intersection.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const AVG_IOD_CM: f64 = 6.3;

/// Adaptive One-Euro low-pass filter for N-dimensional vectors.
/// Smooth during fixations, zero-lag during rapid saccades.
#[derive(Debug, Clone)]
pub struct OneEuroFilter<const N: usize> {
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    x_prev: Option<[f64; N]>,
    dx_prev: [f64; N],
    t_prev: Option<f64>,
}

impl<const N: usize> OneEuroFilter<N> {
    pub fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: [0.0; N],
            t_prev: None,
        }
    }

    fn alpha(cutoff: f64, dt: f64) -> f64 {
        let tau = 1.0 / (2.0 * PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    pub fn filter(&mut self, x: [f64; N], t_sec: f64) -> [f64; N] {
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = [0.0; N];
            self.t_prev = Some(t_sec);
            return x;
        };

        let dt = (t_sec - self.t_prev.unwrap_or(t_sec)).clamp(1e-3, 0.5);
        let a_d = Self::alpha(self.d_cutoff, dt);
        let mut speed_sq = 0.0;
        let mut dx_hat = [0.0; N];
        for i in 0..N {
            let dx = (x[i] - prev[i]) / dt;
            let dh = a_d * dx + (1.0 - a_d) * self.dx_prev[i];
            dx_hat[i] = dh;
            speed_sq += dh * dh;
        }
        let cutoff = self.min_cutoff + self.beta * speed_sq.sqrt();
        let a = Self::alpha(cutoff, dt);
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = a * x[i] + (1.0 - a) * prev[i];
        }
        self.x_prev = Some(out);
        self.dx_prev = dx_hat;
        self.t_prev = Some(t_sec);
        out
    }
}

/// Compose a 3x3 row-major head rotation matrix with eyeball (yaw, pitch) angles in radians.
pub fn compose_gaze_3d(r_head: [[f64; 3]; 3], eye_yaw_rad: f64, eye_pitch_rad: f64) -> [f64; 3] {
    let eye_local = [
        eye_yaw_rad.sin() * eye_pitch_rad.cos(),
        eye_pitch_rad.sin(),
        eye_yaw_rad.cos() * eye_pitch_rad.cos(),
    ];
    let gx =
        r_head[0][0] * eye_local[0] + r_head[0][1] * eye_local[1] + r_head[0][2] * eye_local[2];
    let gy =
        r_head[1][0] * eye_local[0] + r_head[1][1] * eye_local[1] + r_head[1][2] * eye_local[2];
    let gz =
        r_head[2][0] * eye_local[0] + r_head[2][1] * eye_local[1] + r_head[2][2] * eye_local[2];
    let norm = (gx * gx + gy * gy + gz * gz).sqrt();
    if norm > 1e-6 {
        [gx / norm, gy / norm, gz / norm]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetHit {
    pub target_id: Option<u32>,
    pub zone: String,
    pub hit_point: [f64; 2],
    pub distance_to_face_cm: Option<f64>,
    pub is_person_hit: bool,
    pub is_camera_hit: bool,
    pub is_object_hit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceObservation {
    pub track_id: u32,
    pub eye_mid: [f64; 2],
    pub face_center: [f64; 2],
    pub face_bbox: [f64; 4],
    pub iod_px: f64,
    pub gaze_3d: [f64; 3],
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub head_roll_deg: f64,
    pub blink_score: f64,
    pub target: Option<TargetHit>,
}

/// 2D ray vs axis-aligned bounding box intersection (slab method).
pub fn ray_aabb_intersect(
    ox: f64,
    oy: f64,
    ux: f64,
    uy: f64,
    box_xyxy: [f64; 4],
    min_t: f64,
) -> Option<(f64, [f64; 2])> {
    let [x1, y1, x2, y2] = box_xyxy;
    let mut tmin = min_t;
    let mut tmax = 1e9_f64;

    if ux.abs() < 1e-6 {
        if ox < x1 || ox > x2 {
            return None;
        }
    } else {
        let tx1 = (x1 - ox) / ux;
        let tx2 = (x2 - ox) / ux;
        tmin = tmin.max(tx1.min(tx2));
        tmax = tmax.min(tx1.max(tx2));
    }

    if uy.abs() < 1e-6 {
        if oy < y1 || oy > y2 {
            return None;
        }
    } else {
        let ty1 = (y1 - oy) / uy;
        let ty2 = (y2 - oy) / uy;
        tmin = tmin.max(ty1.min(ty2));
        tmax = tmax.min(ty1.max(ty2));
    }

    if tmax < tmin || tmin < min_t {
        return None;
    }

    let t_hit = 0.5 * (tmin + tmax.min(tmin + 120.0));
    Some((t_hit, [ox + ux * t_hit, oy + uy * t_hit]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_euro_converges_on_step_input() {
        let mut f = OneEuroFilter::<3>::new(2.0, 0.1, 1.0);
        let init = f.filter([0.0, 0.0, 1.0], 0.0);
        assert_eq!(init, [0.0, 0.0, 1.0]);
        let mut cur = init;
        for i in 1..=20 {
            cur = f.filter([1.0, 0.0, 0.0], i as f64 * 0.033);
        }
        assert!(
            cur[0] > 0.9,
            "expected filter to converge toward 1.0, got {}",
            cur[0]
        );
    }

    #[test]
    fn compose_gaze_returns_unit_vector() {
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let g = compose_gaze_3d(eye, 0.4, -0.2);
        let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-6);
        assert!(g[0] > 0.3 && g[1] < -0.15);
    }

    #[test]
    fn ray_aabb_hits_box_in_front() {
        let hit = ray_aabb_intersect(0.0, 50.0, 1.0, 0.0, [100.0, 20.0, 180.0, 80.0], 10.0);
        assert!(hit.is_some());
        let (t, pt) = hit.unwrap();
        assert!((100.0..=180.0).contains(&t));
        assert!((pt[1] - 50.0).abs() < 1e-6);
    }

    #[test]
    fn ray_aabb_misses_box_behind_origin() {
        let hit = ray_aabb_intersect(200.0, 50.0, 1.0, 0.0, [100.0, 20.0, 180.0, 80.0], 10.0);
        assert!(hit.is_none());
    }
}
