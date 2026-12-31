//! Pure-Rust Multi-Modal Body Language & Behavioral Cue Analyzer.
//! Fuses eyes/gaze, 52 facial expression blendshapes, head kinematics, and
//! upper-body/hand posture into transparent, evidence-backed probabilistic states.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PostureCues {
    pub hand_to_face: f64,
    pub arms_crossed: f64,
    pub gesture_energy: f64,
    pub open_posture: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralFrameInput {
    pub track_id: u32,
    pub t_sec: f64,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub head_roll_deg: f64,
    pub blink_score: f64,
    pub social_lock: bool,
    pub blendshapes: HashMap<String, f64>,
    pub posture: PostureCues,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralReading {
    pub state: String,
    pub confidence: u8,
    pub secondary_state: String,
    pub cues: Vec<String>,
    pub interpretation: String,
    pub blink_bpm: f64,
    pub channels: ChannelScores,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChannelScores {
    pub eyes: f64,
    pub face: f64,
    pub head: f64,
    pub posture: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyMoment {
    pub t: f64,
    pub state: String,
    pub confidence: u8,
    pub cues: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectSummary {
    pub subject_id: String,
    pub frames_analyzed: usize,
    pub dominant_state: String,
    pub dominant_percent: f64,
    pub interpretation: String,
    pub top_cues: Vec<String>,
    pub channels: ChannelScores,
    pub key_moments: Vec<KeyMoment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyLanguageSummary {
    pub disclaimer: String,
    pub subjects: Vec<SubjectSummary>,
}

fn state_description(state: &str) -> &'static str {
    match state {
        "Engaged & Receptive" => "Steady visual attention and open posture suggest active listening and receptiveness.",
        "Warm / Genuine Positive" => "Eye-crinkle (Duchenne) smile cues and relaxed facial muscles suggest genuine warmth or amusement.",
        "Deep Thinking / Recall" => "Gaze aversion with brow concentration or hand-to-face touch suggests internal recall or careful thinking.",
        "Evaluating / Skeptical" => "Asymmetric facial tension, brow furrow, or compressed lips suggest critical evaluation or hesitation.",
        "Guarded / Tense" => "Closed/crossed posture, lip tension, or elevated blink/gaze shifts suggest guardedness or stress.",
        "Expressive / Explaining" => "Active hand gestures paired with speech motion suggest high expressive energy while communicating.",
        "Surprised / Alert" => "Widened eyes and raised brows suggest heightened alertness or sudden reaction.",
        _ => "Observable behavioral cues within neutral baseline.",
    }
}

#[derive(Default)]
struct PersonHistory {
    yaw_hist: VecDeque<f64>,
    pitch_hist: VecDeque<f64>,
    blink_times: VecDeque<f64>,
    in_blink: bool,
    state_counts: HashMap<String, usize>,
    cue_counts: HashMap<String, usize>,
    ch_sums: ChannelScores,
    frames: usize,
    last_state: String,
    key_moments: Vec<KeyMoment>,
}

fn std_dev(vals: &VecDeque<f64>) -> f64 {
    if vals.len() < 4 {
        return 0.0;
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    var.sqrt()
}

#[derive(Default)]
pub struct BodyLanguageAnalyzer {
    history: HashMap<u32, PersonHistory>,
}

impl BodyLanguageAnalyzer {
    pub fn new() -> Self {
        Self {
            history: HashMap::new(),
        }
    }

    pub fn analyze(&mut self, input: &BehavioralFrameInput) -> BehavioralReading {
        let hist = self.history.entry(input.track_id).or_default();
        hist.frames += 1;

        let bs = |k: &str| input.blendshapes.get(k).copied().unwrap_or(0.0);
        let smile_l = bs("mouthSmileLeft");
        let smile_r = bs("mouthSmileRight");
        let smile = 0.5 * (smile_l + smile_r);
        let cheek = 0.5 * (bs("cheekSquintLeft") + bs("cheekSquintRight"));
        let duchenne = if smile > 0.18 {
            (smile * 0.65 + cheek * 0.65).min(1.0)
        } else {
            0.0
        };

        let brow_down = 0.5 * (bs("browDownLeft") + bs("browDownRight"));
        let brow_inner_up = bs("browInnerUp");
        let brow_outer_up = 0.5 * (bs("browOuterUpLeft") + bs("browOuterUpRight"));
        let eye_wide = 0.5 * (bs("eyeWideLeft") + bs("eyeWideRight"));
        let lip_press = 0.5 * (bs("mouthPressLeft") + bs("mouthPressRight"));
        let frown = 0.5 * (bs("mouthFrownLeft") + bs("mouthFrownRight"));
        let sneer = 0.5 * (bs("noseSneerLeft") + bs("noseSneerRight"));
        let jaw_open = bs("jawOpen");
        let asym_smile = (smile_l - smile_r).abs();

        let surprise = (eye_wide * 0.55 + brow_outer_up * 0.45 + jaw_open * 0.35).min(1.0);
        let tension_face = (lip_press * 0.7 + frown * 0.45 + brow_down * 0.35).min(1.0);
        let skeptic_face = (asym_smile * 1.1 + sneer * 0.75 + brow_down * 0.45).min(1.0);

        // Blink rate tracking
        if input.blink_score > 0.52 {
            if !hist.in_blink {
                hist.in_blink = true;
                hist.blink_times.push_back(input.t_sec);
            }
        } else {
            hist.in_blink = false;
        }
        while let Some(&front) = hist.blink_times.front() {
            if input.t_sec - front > 20.0 {
                hist.blink_times.pop_front();
            } else {
                break;
            }
        }
        let blink_bpm = hist.blink_times.len() as f64 * 3.0;

        if hist.yaw_hist.len() >= 30 {
            hist.yaw_hist.pop_front();
        }
        if hist.pitch_hist.len() >= 30 {
            hist.pitch_hist.pop_front();
        }
        hist.yaw_hist.push_back(input.yaw_deg);
        hist.pitch_hist.push_back(input.pitch_deg);

        let yaw_std = std_dev(&hist.yaw_hist);
        let pitch_std = std_dev(&hist.pitch_hist);
        let gaze_steady = (1.0 - (yaw_std + pitch_std) / 22.0).clamp(0.0, 1.0);

        let social_lock = if input.social_lock { 1.0 } else { 0.0 };
        let cognitive_gaze =
            if !input.social_lock && (input.yaw_deg.abs() > 16.0 || input.pitch_deg > 10.0) {
                1.0
            } else {
                0.0
            };

        let head_tilt = input.head_roll_deg.abs();
        let listening_tilt = if (6.5..=24.0).contains(&head_tilt) {
            1.0
        } else {
            0.0
        };
        let nod_cue = if pitch_std > 3.2 && pitch_std > yaw_std * 1.3 {
            1.0
        } else {
            0.0
        };
        let shake_cue = if yaw_std > 4.5 && yaw_std > pitch_std * 1.4 {
            1.0
        } else {
            0.0
        };

        let p = &input.posture;
        let open_posture = if p.open_posture > 0.0 {
            p.open_posture
        } else {
            0.45
        };

        let mut scores = [
            (
                "Engaged & Receptive",
                0.38 * social_lock
                    + 0.25 * gaze_steady
                    + 0.18 * open_posture
                    + 0.12 * listening_tilt
                    + 0.12 * nod_cue,
            ),
            (
                "Warm / Genuine Positive",
                0.62 * duchenne + 0.22 * smile + 0.12 * social_lock + 0.08 * open_posture,
            ),
            (
                "Deep Thinking / Recall",
                0.34 * cognitive_gaze
                    + 0.30 * p.hand_to_face
                    + 0.24 * brow_down
                    + 0.14 * if blink_bpm > 22.0 { 1.0 } else { 0.0 },
            ),
            (
                "Evaluating / Skeptical",
                0.36 * skeptic_face
                    + 0.24 * brow_down
                    + 0.22 * lip_press
                    + 0.18 * p.hand_to_face
                    + 0.14 * shake_cue,
            ),
            (
                "Guarded / Tense",
                0.38 * p.arms_crossed
                    + 0.30 * tension_face
                    + 0.20 * if blink_bpm > 26.0 { 1.0 } else { 0.0 }
                    + 0.14 * (1.0 - gaze_steady),
            ),
            (
                "Expressive / Explaining",
                0.46 * p.gesture_energy + 0.34 * (jaw_open * 2.4).min(1.0) + 0.20 * open_posture,
            ),
            (
                "Surprised / Alert",
                0.68 * surprise + 0.22 * brow_inner_up + 0.12 * eye_wide,
            ),
        ];
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (top_state, top_raw) = scores[0];
        let sec_state = scores[1].0;
        let confidence = (34.0 + top_raw * 64.0).clamp(38.0, 92.0).round() as u8;

        let mut cues = Vec::new();
        if social_lock > 0.5 {
            cues.push("Steady eye contact / target lock".to_string());
        } else if cognitive_gaze > 0.5 {
            cues.push("Gaze shift away (thinking / recall)".to_string());
        }
        if duchenne > 0.32 {
            cues.push("Duchenne smile (eyes + cheeks raised)".to_string());
        } else if smile > 0.28 {
            cues.push("Polite / social smile".to_string());
        }
        if brow_down > 0.28 {
            cues.push("Brow furrow (focus / evaluation)".to_string());
        }
        if surprise > 0.35 {
            cues.push("Widened eyes / raised brows".to_string());
        }
        if lip_press > 0.28 || frown > 0.28 {
            cues.push("Lip compression / subtle tension".to_string());
        }
        if p.hand_to_face > 0.35 {
            cues.push("Hand near face / chin (evaluating)".to_string());
        }
        if p.arms_crossed > 0.35 {
            cues.push("Closed / crossed-arm posture".to_string());
        }
        if p.gesture_energy > 0.32 {
            cues.push("Expressive hand gesturing".to_string());
        }
        if listening_tilt > 0.5 {
            cues.push(format!(
                "Head tilt ({:+.0}°, listening)",
                input.head_roll_deg
            ));
        }
        if cues.is_empty() {
            cues.push("Neutral relaxed baseline".to_string());
        }
        cues.truncate(4);

        let channels = ChannelScores {
            eyes: (((0.55 * social_lock + 0.45 * gaze_steady) * 100.0).min(100.0) * 10.0).round()
                / 10.0,
            face: ((duchenne
                .max(brow_down)
                .max(surprise)
                .max(tension_face)
                .max(jaw_open * 1.8)
                * 100.0)
                .min(100.0)
                * 10.0)
                .round()
                / 10.0,
            head: (((0.5 * listening_tilt + 0.5 * nod_cue.max(shake_cue).max(gaze_steady * 0.6))
                * 100.0)
                .min(100.0)
                * 10.0)
                .round()
                / 10.0,
            posture: ((open_posture
                .max(p.hand_to_face)
                .max(p.gesture_energy)
                .max(p.arms_crossed)
                * 100.0)
                .min(100.0)
                * 10.0)
                .round()
                / 10.0,
        };

        *hist.state_counts.entry(top_state.to_string()).or_insert(0) += 1;
        for c in cues.iter().take(3) {
            *hist.cue_counts.entry(c.clone()).or_insert(0) += 1;
        }
        hist.ch_sums.eyes += channels.eyes;
        hist.ch_sums.face += channels.face;
        hist.ch_sums.head += channels.head;
        hist.ch_sums.posture += channels.posture;

        let should_log = top_state != hist.last_state
            && hist
                .key_moments
                .last()
                .is_none_or(|m| input.t_sec - m.t >= 1.5);
        if should_log {
            hist.key_moments.push(KeyMoment {
                t: (input.t_sec * 100.0).round() / 100.0,
                state: top_state.to_string(),
                confidence,
                cues: cues.iter().take(3).cloned().collect(),
            });
            hist.last_state = top_state.to_string();
        }

        BehavioralReading {
            state: top_state.to_string(),
            confidence,
            secondary_state: sec_state.to_string(),
            cues,
            interpretation: state_description(top_state).to_string(),
            blink_bpm,
            channels,
        }
    }

    pub fn summarize(&self) -> BodyLanguageSummary {
        let mut ids: Vec<u32> = self.history.keys().copied().collect();
        ids.sort_unstable();

        let mut subjects = Vec::new();
        for tid in ids {
            let h = &self.history[&tid];
            if h.frames == 0 {
                continue;
            }
            let total: usize = h.state_counts.values().sum::<usize>().max(1);
            let mut states: Vec<(&String, &usize)> = h.state_counts.iter().collect();
            states.sort_by(|a, b| b.1.cmp(a.1));
            let (dom_state, dom_cnt) = states[0];

            let mut cues: Vec<(&String, &usize)> = h.cue_counts.iter().collect();
            cues.sort_by(|a, b| b.1.cmp(a.1));

            subjects.push(SubjectSummary {
                subject_id: format!("P{tid}"),
                frames_analyzed: h.frames,
                dominant_state: dom_state.clone(),
                dominant_percent: ((*dom_cnt as f64 / total as f64) * 1000.0).round() / 10.0,
                interpretation: state_description(dom_state).to_string(),
                top_cues: cues.into_iter().take(5).map(|(c, _)| c.clone()).collect(),
                channels: ChannelScores {
                    eyes: (h.ch_sums.eyes / h.frames as f64 * 10.0).round() / 10.0,
                    face: (h.ch_sums.face / h.frames as f64 * 10.0).round() / 10.0,
                    head: (h.ch_sums.head / h.frames as f64 * 10.0).round() / 10.0,
                    posture: (h.ch_sums.posture / h.frames as f64 * 10.0).round() / 10.0,
                },
                key_moments: h.key_moments.iter().take(12).cloned().collect(),
            });
        }

        BodyLanguageSummary {
            disclaimer: "Probabilistic behavioral estimates derived from observable eye, facial, head, and body cues — not mind reading or lie detection.".to_string(),
            subjects,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_genuine_duchenne_smile() {
        let mut analyzer = BodyLanguageAnalyzer::new();
        let mut bs = HashMap::new();
        bs.insert("mouthSmileLeft".to_string(), 0.8);
        bs.insert("mouthSmileRight".to_string(), 0.82);
        bs.insert("cheekSquintLeft".to_string(), 0.7);
        bs.insert("cheekSquintRight".to_string(), 0.72);

        let r = analyzer.analyze(&BehavioralFrameInput {
            track_id: 1,
            t_sec: 1.0,
            yaw_deg: 2.0,
            pitch_deg: 0.0,
            head_roll_deg: 0.0,
            blink_score: 0.0,
            social_lock: true,
            blendshapes: bs,
            posture: PostureCues {
                open_posture: 0.8,
                ..Default::default()
            },
        });
        assert_eq!(r.state, "Warm / Genuine Positive");
        assert!(r.confidence >= 70);
        assert!(r.cues.iter().any(|c| c.contains("Duchenne")));
    }

    #[test]
    fn detects_deep_thinking_with_hand_to_face() {
        let mut analyzer = BodyLanguageAnalyzer::new();
        let mut bs = HashMap::new();
        bs.insert("browDownLeft".to_string(), 0.65);
        bs.insert("browDownRight".to_string(), 0.65);

        let r = analyzer.analyze(&BehavioralFrameInput {
            track_id: 2,
            t_sec: 2.0,
            yaw_deg: 25.0,
            pitch_deg: 14.0,
            head_roll_deg: -10.0,
            blink_score: 0.0,
            social_lock: false,
            blendshapes: bs,
            posture: PostureCues {
                hand_to_face: 0.85,
                ..Default::default()
            },
        });
        assert_eq!(r.state, "Deep Thinking / Recall");
        assert!(r.cues.iter().any(|c| c.contains("Hand near face")));
    }
}
