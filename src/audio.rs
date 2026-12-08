use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
    thread,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use regex::Regex;
use rustfft::{FftPlanner, num_complex::Complex};
use serde::Serialize;
use serde_json::{Value, json};

pub const SPEECH_RATE: usize = 16_000;
pub const MAX_UPLOAD: usize = 256 * 1024 * 1024;
const MAX_SECONDS: usize = 300;

#[derive(Debug)]
pub struct TooLong;

impl std::fmt::Display for TooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Audio duration exceeds 300 seconds.")
    }
}

impl std::error::Error for TooLong {}

pub struct Audio {
    pub channels: Vec<Vec<f32>>,
    pub rate: usize,
}

pub fn decode(path: &Path) -> Result<Audio> {
    let probe = Command::new("timeout")
        .args([
            "15s",
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "json",
        ])
        .arg(path)
        .output()?;
    ensure!(
        probe.status.success(),
        "The upload could not be decoded as audio."
    );
    let probe: Value = serde_json::from_slice(&probe.stdout)?;
    let rate: usize = probe["streams"][0]["sample_rate"]
        .as_str()
        .unwrap_or_default()
        .parse()
        .context("The upload has no readable audio stream.")?;
    let channels = probe["streams"][0]["channels"].as_u64().unwrap_or(0) as usize;
    ensure!(
        (1..=96_000).contains(&rate) && (1..=2).contains(&channels),
        "Use mono or stereo audio at up to 96 kHz."
    );
    let max_frames = MAX_SECONDS * rate;
    let output = Command::new("timeout")
        .args([
            "45s",
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            "0:a:0",
            "-af",
            &format!("atrim=end_sample={}", max_frames + 1),
            "-f",
            "f32le",
            "-c:a",
            "pcm_f32le",
            "pipe:1",
        ])
        .output()?;
    ensure!(
        output.status.success(),
        "The upload could not be decoded as audio."
    );
    let frames = output.stdout.len() / (4 * channels);
    if frames > max_frames {
        return Err(TooLong.into());
    }
    ensure!(
        frames > 0 && output.stdout.len() == frames * channels * 4,
        "The upload must contain finite audio samples."
    );
    let mut decoded = (0..channels)
        .map(|_| Vec::with_capacity(frames))
        .collect::<Vec<_>>();
    for (i, bytes) in output.stdout.chunks_exact(4).enumerate() {
        let sample = f32::from_le_bytes(bytes.try_into()?);
        ensure!(
            sample.is_finite(),
            "The upload must contain finite audio samples."
        );
        decoded[i % channels].push(sample);
    }
    Ok(Audio {
        channels: decoded,
        rate,
    })
}

impl Audio {
    pub fn duration(&self) -> f64 {
        self.channels[0].len() as f64 / self.rate as f64
    }

    pub fn speech_stream(&self, channel: Option<usize>) -> Result<Vec<f32>> {
        let mixed;
        let selected = match (channel, self.channels.as_slice()) {
            (Some(index), channels) => channels[index].as_slice(),
            (None, [single]) => single.as_slice(),
            (None, [a, b]) => {
                mixed = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a + b) * 0.5)
                    .collect::<Vec<_>>();
                let stride = (self.rate / 1000).max(1);
                let power = |x: &[f32]| {
                    x.iter()
                        .step_by(stride)
                        .map(|v| (*v as f64).powi(2))
                        .sum::<f64>()
                };
                let (pa, pb) = (power(a), power(b));
                if power(&mixed) < 0.1 * pa.max(pb) {
                    if pb > pa { b.as_slice() } else { a.as_slice() }
                } else {
                    mixed.as_slice()
                }
            }
            _ => unreachable!("audio is mono or stereo"),
        };
        if self.rate == SPEECH_RATE {
            return Ok(selected.to_vec());
        }
        let bytes = selected
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>();
        let mut child = Command::new("timeout")
            .args([
                "45s",
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                &self.rate.to_string(),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().context("FFmpeg stdin")?;
        let writer = thread::spawn(move || stdin.write_all(&bytes));
        let output = child.wait_with_output()?;
        writer
            .join()
            .map_err(|_| anyhow!("Resampling input writer failed"))??;
        ensure!(output.status.success(), "Unable to resample speech audio");
        output
            .stdout
            .chunks_exact(4)
            .map(|bytes| Ok(f32::from_le_bytes(bytes.try_into()?)))
            .collect()
    }
}

#[derive(Clone, Serialize)]
pub struct Finding {
    pub layer: &'static str,
    pub code: &'static str,
    pub severity: &'static str,
    pub start_s: f64,
    pub end_s: f64,
    pub explanation: String,
    pub evidence: Value,
}

pub fn round(x: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (x * scale).round() / scale
}

pub fn finding(
    layer: &'static str,
    code: &'static str,
    severity: &'static str,
    start: f64,
    end: f64,
    explanation: &str,
    evidence: Value,
) -> Finding {
    Finding {
        layer,
        code,
        severity,
        start_s: round(start, 6),
        end_s: round(end, 6),
        explanation: explanation.into(),
        evidence,
    }
}

pub fn integrity_score(events: impl IntoIterator<Item = impl std::borrow::Borrow<Finding>>) -> f64 {
    (100.0
        - events
            .into_iter()
            .map(|event| {
                if event.borrow().severity == "fail" {
                    40.0
                } else {
                    7.0
                }
            })
            .sum::<f64>())
    .max(0.)
}

fn runs(signal: &[f32], matches: impl Fn(f32) -> bool) -> impl Iterator<Item = (usize, usize)> {
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < signal.len() && !matches(signal[i]) {
            i += 1;
        }
        if i == signal.len() {
            return None;
        }
        let start = i;
        while i < signal.len() && matches(signal[i]) {
            i += 1;
        }
        Some((start, i))
    })
}

fn bandwidth(signal: &[f32], rate: usize) -> Option<f64> {
    let n = signal.len().min(4096);
    if n < 32 {
        return None;
    }
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let window = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
        .collect::<Vec<_>>();
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut bins = vec![Complex::default(); n];
    let mut power = vec![0.; n / 2 + 1];
    for from in (0..=signal.len() - n).step_by(n - n / 2) {
        let area = &signal[from..from + n];
        let mean = area.iter().map(|x| *x as f64).sum::<f64>() / n as f64;
        for ((bin, x), weight) in bins.iter_mut().zip(area).zip(&window) {
            *bin = Complex::new((*x as f64 - mean) * weight, 0.);
        }
        fft.process_with_scratch(&mut bins, &mut scratch);
        for (i, value) in power.iter_mut().enumerate() {
            *value += bins[i].norm_sqr() * if i == 0 || 2 * i == n { 1. } else { 2. };
        }
    }
    let total = power.iter().sum::<f64>();
    if total == 0. {
        return None;
    }
    let mut cumulative = 0.;
    let index = power.iter().position(|p| {
        cumulative += p;
        cumulative >= 0.999 * total
    })?;
    Some(index as f64 * rate as f64 / n as f64)
}

pub fn measure_integrity(
    audio: &Audio,
    path: &Path,
    minimum_bandwidth: f64,
    target_channels: &[usize],
) -> Result<(Value, Vec<Finding>)> {
    let rate = audio.rate;
    let seconds = |i: usize| i as f64 / rate as f64;
    let mut events: Vec<Finding> = Vec::new();
    let mut channels = Vec::new();
    for &channel in target_channels {
        let signal = &audio.channels[channel];
        let mut peaks = runs(signal, |v| v >= 0.999)
            .chain(runs(signal, |v| v <= -0.999))
            .filter(|(a, b)| b - a >= 3)
            .collect::<Vec<_>>();
        peaks.sort_unstable();
        let clipped_fraction =
            signal.iter().filter(|v| v.abs() >= 0.999).count() as f64 / signal.len() as f64;
        let severity = if clipped_fraction >= 0.005 {
            "fail"
        } else {
            "review"
        };
        let first_event = events.len();
        for &(start, end) in &peaks {
            if events.len() > first_event && seconds(start) - events.last().unwrap().end_s <= 0.05 {
                let last = events.last_mut().unwrap();
                last.end_s = round(seconds(end), 6);
                last.evidence["sustained_samples"] = json!(
                    last.evidence["sustained_samples"].as_u64().unwrap() + (end - start) as u64
                );
            } else {
                events.push(finding(
                    "integrity",
                    "clipping",
                    severity,
                    seconds(start),
                    seconds(end),
                    "A sustained peak stays near full scale.",
                    json!({"channel":channel,"sustained_samples":end-start}),
                ));
            }
        }
        if peaks.is_empty() && severity == "fail" {
            let start = signal.iter().position(|v| v.abs() >= 0.999).unwrap();
            let end = signal.iter().rposition(|v| v.abs() >= 0.999).unwrap() + 1;
            events.push(finding(
                "integrity",
                "full_scale_peaks",
                "review",
                seconds(start),
                seconds(end),
                "Frequent full-scale samples span the indicated interval.",
                json!({"channel":channel,"full_scale_fraction":clipped_fraction}),
            ));
        }
        let edge = (rate * 12 / 1000).max(1);
        let rms = |x: &[f32]| {
            (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
        };
        for (start, end) in runs(signal, |v| v.abs() <= 1e-5) {
            let gap_ms = seconds(end - start) * 1000.;
            if !(18. ..=150.).contains(&gap_ms) || start < edge || end + edge > signal.len() {
                continue;
            }
            if rms(&signal[start - edge..start]).min(rms(&signal[end..end + edge])) < 0.012 {
                continue;
            }
            let abrupt = signal[start - 1].abs().min(signal[end].abs()) >= 0.009;
            let exact = signal[start..end].iter().all(|x| *x == 0.);
            let severity = if exact && abrupt && gap_ms >= 55. {
                "fail"
            } else {
                "review"
            };
            events.push(finding("integrity", "digital_dropout", severity, seconds(start), seconds(end),
                "A short near-silent gap is bracketed by appreciably louder audio.",
                json!({"channel":channel,"gap_ms":round(gap_ms,2),"exact_zero":exact,"abrupt":abrupt})));
        }
        let occupied = bandwidth(signal, rate);
        if let Some(hz) = occupied.filter(|hz| *hz < minimum_bandwidth) {
            events.push(finding(
                "integrity",
                "limited_bandwidth",
                "review",
                0.,
                audio.duration(),
                "Estimated occupied bandwidth falls below the selected speech profile.",
                json!({"channel":channel,"occupied_bandwidth_hz":hz}),
            ));
        }
        channels.push(
            json!({"channel":channel,"full_scale_fraction":clipped_fraction,
            "occupied_bandwidth_hz":occupied,"sustained_peak_runs":peaks.len()}),
        );
    }
    let filter = match target_channels {
        [channel] if audio.channels.len() > 1 => {
            format!("pan=mono|c0=c{channel},ebur128=peak=true:framelog=verbose")
        }
        _ => "ebur128=peak=true:framelog=verbose".into(),
    };
    let output = Command::new("timeout")
        .args([
            "45s",
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "info",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path)
        .args(["-map", "0:a:0", "-af", &filter, "-f", "null", "-"])
        .output()?;
    if !output.status.success() {
        bail!("Unable to measure loudness");
    }
    let log = String::from_utf8_lossy(&output.stderr);
    let summary = log.rsplit("Summary:").next().unwrap_or("");
    let metric = |pattern: &str| -> Option<f64> {
        Regex::new(pattern)
            .ok()?
            .captures(summary)?
            .get(1)?
            .as_str()
            .parse()
            .ok()
    };
    let lufs = if audio.duration() >= 0.4 {
        metric(r"I:\s+([-\d.]+) LUFS")
    } else {
        None
    };
    let peak = metric(r"Peak:\s+([-\d.]+) dBFS");
    if let Some(level) = lufs.filter(|v| *v > -70. && !(-32. ..=-14.).contains(v)) {
        events.push(finding(
            "integrity",
            "loudness_out_of_range",
            "review",
            0.,
            audio.duration(),
            "Integrated loudness falls outside the selected profile.",
            json!({"integrated_lufs":level}),
        ));
    }
    events.sort_by(|a, b| {
        (a.severity != "fail")
            .cmp(&(b.severity != "fail"))
            .then(a.start_s.total_cmp(&b.start_s))
    });
    let result = json!({"status":"ok","score":integrity_score(&events),"measurements":{
        "integrated_lufs":lufs,"true_peak_dbtp":peak,"channels":channels,"finding_count":events.len()}});
    Ok((result, events))
}
