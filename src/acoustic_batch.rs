use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    audio::{Audio, SPEECH_RATE, round},
    speech::{
        Models, Span, UTMOS_MODEL, estimate_summary, gpu_free, lease_gpu, normalized,
        waveform_slice,
    },
    turns::acoustic_windows,
};

pub const MAX_MANIFEST_BYTES: usize = 256 * 1024;
const MAX_WINDOWS: usize = 512;
const MEAN_WEIGHT: f64 = 0.65;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub agent_channel: usize,
    turns: Vec<Turn>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    turn_id: TurnId,
    speech_spans: Vec<SpeechSpan>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TurnId {
    Text(String),
    Integer(i64),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeechSpan {
    start_s: f64,
    end_s: f64,
}

pub type WindowsByTurn = BTreeMap<String, Vec<Span>>;

impl Manifest {
    pub fn into_windows(self, audio: &Audio) -> Result<WindowsByTurn> {
        ensure!(
            self.agent_channel < audio.channels.len(),
            "agent_channel is outside the recording."
        );
        ensure!(!self.turns.is_empty(), "Provide at least one turn.");
        let mut windows = BTreeMap::new();
        let mut window_count = 0;
        let duration = audio.duration();
        for turn in self.turns {
            let id = match turn.turn_id {
                TurnId::Text(id) => id,
                TurnId::Integer(id) => id.to_string(),
            };
            ensure!(
                !id.trim().is_empty() && id.len() <= 128 && !id.chars().any(char::is_control),
                "Turn IDs must be non-blank, at most 128 UTF-8 bytes, and contain no control characters."
            );
            ensure!(!windows.contains_key(&id), "Duplicate turn_id {id:?}.");
            let mut spans = turn.speech_spans;
            for span in &spans {
                ensure!(
                    span.start_s.is_finite()
                        && span.end_s.is_finite()
                        && 0. <= span.start_s
                        && span.start_s < span.end_s
                        && span.end_s <= duration,
                    "Speech spans for turn {id:?} must satisfy 0 <= start_s < end_s <= the recording duration."
                );
            }
            spans.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
            let mut merged: Vec<Span> = Vec::new();
            for span in spans {
                if let Some(last) = merged.last_mut()
                    && span.start_s <= last.1
                {
                    last.1 = last.1.max(span.end_s);
                } else {
                    merged.push((span.start_s, span.end_s));
                }
            }
            let mut turn_windows = Vec::new();
            for (start, end) in merged {
                for (start, end) in acoustic_windows(start, end) {
                    if (start * SPEECH_RATE as f64).round() == (end * SPEECH_RATE as f64).round() {
                        continue;
                    }
                    window_count += 1;
                    ensure!(
                        window_count <= MAX_WINDOWS,
                        "A batch can score up to {MAX_WINDOWS} acoustic windows."
                    );
                    turn_windows.push((start, end));
                }
            }
            windows.insert(id, turn_windows);
        }
        Ok(windows)
    }
}

#[derive(Serialize)]
pub struct BatchReport {
    schema_version: &'static str,
    model: &'static str,
    device: Option<&'static str>,
    duration_s: f64,
    agent_channel: usize,
    turns: BTreeMap<String, TurnScore>,
}

#[derive(Serialize)]
struct TurnScore {
    status: &'static str,
    utmos: Option<f64>,
    mean: Option<f64>,
    p10: Option<f64>,
    naturalness_score: Option<f64>,
    window_count: usize,
}

impl TurnScore {
    fn from_estimates(mut estimates: Vec<f64>) -> Self {
        if estimates.is_empty() {
            return Self {
                status: "no_speech",
                utmos: None,
                mean: None,
                p10: None,
                naturalness_score: None,
                window_count: 0,
            };
        }
        let summary = estimate_summary(&mut estimates);
        let score = MEAN_WEIGHT * summary.mean + (1. - MEAN_WEIGHT) * summary.p10;
        Self {
            status: "ok",
            utmos: Some(round(score, 4)),
            mean: Some(summary.mean),
            p10: Some(summary.p10),
            naturalness_score: Some(round(
                MEAN_WEIGHT * normalized(summary.mean, 1., 5.)
                    + (1. - MEAN_WEIGHT) * normalized(summary.p10, 1., 5.),
                2,
            )),
            window_count: estimates.len(),
        }
    }
}

pub fn score(audio: Audio, agent_channel: usize, windows: WindowsByTurn) -> Result<BatchReport> {
    let mut report = BatchReport {
        schema_version: "1.0",
        model: UTMOS_MODEL,
        device: None,
        duration_s: audio.duration(),
        agent_channel,
        turns: BTreeMap::new(),
    };
    if windows.values().all(Vec::is_empty) {
        report.turns = windows
            .into_keys()
            .map(|id| (id, TurnScore::from_estimates(Vec::new())))
            .collect();
        return Ok(report);
    }
    let waveform = audio.speech_stream(Some(agent_channel))?;
    drop(audio);
    let lease = lease_gpu();
    let gpu = lease.is_ok() && gpu_free().is_some_and(|mib| mib >= 5 * 1024);
    let mut models = Models::new(gpu);
    for (id, mut turn_windows) in windows {
        turn_windows.retain(|&(start, end)| !waveform_slice(&waveform, start, end).is_empty());
        let estimates = if turn_windows.is_empty() {
            Vec::new()
        } else {
            report.device = Some(if models.utmos_gpu { "cuda" } else { "cpu" });
            models.utmos(&waveform, &turn_windows)?
        };
        report
            .turns
            .insert(id, TurnScore::from_estimates(estimates));
    }
    Ok(report)
}
