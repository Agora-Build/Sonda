use std::{
    env,
    fs::{File, OpenOptions},
    path::PathBuf,
    process::Command,
};

use fs2::FileExt;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use tch::{CModule, Device, IValue, Tensor};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::audio::{Finding, SPEECH_RATE, finding, round};

pub fn gpu_free() -> Option<u64> {
    let query = |key: &str| -> Option<String> {
        let cmd = Command::new("timeout")
            .args([
                "3s",
                "nvidia-smi",
                "-i",
                "0",
                key,
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        cmd.status
            .success()
            .then(|| String::from_utf8_lossy(&cmd.stdout).into_owned())
    };
    let free = query("--query-gpu=memory.free")?.trim().parse().ok()?;
    let processes = query("--query-compute-apps=pid")?;
    for pid in processes.lines().filter(|s| !s.trim().is_empty()) {
        if pid.trim().parse::<u32>().ok()? != std::process::id() {
            return None;
        }
    }
    Some(free)
}

pub fn lease_gpu() -> std::result::Result<File, &'static str> {
    let lock = env::var_os("SONDA_GPU_LOCK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| ".sonda".into()))
                .join("sonda-gpu.lock")
        });
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(lock)
        .map_err(|_| "gpu_lock_unavailable")?;
    FileExt::try_lock_exclusive(&file).map_err(|_| "gpu_busy")?;
    Ok(file)
}

pub type Span = (f64, f64);
pub const UTMOS_MODEL: &str = "UTMOS22 Strong";

#[derive(Serialize)]
pub struct EstimateSummary {
    pub mean: f64,
    pub p10: f64,
}

pub fn estimate_summary(samples: &mut [f64]) -> EstimateSummary {
    samples.sort_by(f64::total_cmp);
    let index = 0.1 * (samples.len() - 1) as f64;
    let low = samples[index.floor() as usize];
    let high = samples[index.ceil() as usize];
    EstimateSummary {
        mean: round(samples.iter().sum::<f64>() / samples.len() as f64, 4),
        p10: round(low + index.fract() * (high - low), 4),
    }
}

fn acoustic_input(cut: &[f32]) -> Tensor {
    // Very short speech can be shorter than the feature extractor.
    if cut.len() < 2048 {
        let mut padded = vec![0.; 2048];
        padded[..cut.len()].copy_from_slice(cut);
        Tensor::from_slice(&padded).unsqueeze(0)
    } else {
        Tensor::from_slice(cut).unsqueeze(0)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Word {
    pub text: String,
    pub start_s: f64,
    pub end_s: f64,
    pub probability: f64,
}

pub struct Models {
    folder: PathBuf,
    threads: i32,
    pub whisper_gpu: bool,
    pub utmos_gpu: bool,
    vad: Option<CModule>,
    squim: Option<CModule>,
    utmos: Option<CModule>,
    whisper: Option<WhisperContext>,
}

impl Models {
    pub fn new(gpu_available: bool) -> Self {
        let threads = env::var("SONDA_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|threads| *threads > 0)
            .unwrap_or(6);
        let enabled = |key| match env::var(key).as_deref() {
            Ok("cuda") | Ok("auto") => gpu_available,
            _ => false,
        };
        tch::set_num_threads(threads);
        Self {
            folder: env::var_os("SONDA_MODELS")
                .map(PathBuf::from)
                .unwrap_or_else(|| ".cache/rust-models".into()),
            whisper_gpu: cfg!(feature = "cuda") && enabled("SONDA_WHISPER_DEVICE"),
            utmos_gpu: enabled("SONDA_UTMOS_DEVICE") && tch::Cuda::is_available(),
            threads,
            vad: None,
            squim: None,
            utmos: None,
            whisper: None,
        }
    }

    pub fn activity(&mut self, waveform: &[f32], duration: f64) -> Result<Vec<Span>> {
        if self.vad.is_none() {
            self.vad = Some(CModule::load_on_device(
                self.folder.join("silero_vad.jit"),
                Device::Cpu,
            )?);
        }
        let vad = self.vad.as_ref().unwrap();
        let _guard = tch::no_grad_guard();
        vad.method_is::<IValue>("reset_states", &[])?;
        let mut spans = Vec::new();
        let (mut start, mut silence) = (None, None);
        for (index, chunk) in waveform.chunks(512).enumerate() {
            let mut window = [0.; 512];
            window[..chunk.len()].copy_from_slice(chunk);
            let value = vad.forward_is(&[
                IValue::Tensor(Tensor::from_slice(&window)),
                IValue::Int(16_000),
            ])?;
            let IValue::Tensor(value) = value else {
                bail!("Unexpected Silero output");
            };
            let prob = value.reshape([]).double_value(&[]);
            let at = index * 512;
            if prob >= 0.5 {
                silence = None;
                start.get_or_insert(at);
            } else if prob < 0.35
                && let Some(first) = start
            {
                let last = *silence.get_or_insert(at);
                if at - last >= 2240 {
                    if last - first > 2400 {
                        spans.push((first, last));
                    }
                    start = None;
                    silence = None;
                }
            }
        }
        if let Some(first) = start.filter(|&first| waveform.len() - first > 2400) {
            spans.push((first, waveform.len()));
        }
        // Silero's default 30 ms padding is split across short inter-speech gaps.
        for i in 0..spans.len() {
            if i == 0 {
                spans[i].0 = spans[i].0.saturating_sub(480);
            }
            if i + 1 == spans.len() {
                spans[i].1 = (spans[i].1 + 480).min(waveform.len());
            } else {
                let pad = ((spans[i + 1].0 - spans[i].1) / 2).min(480);
                spans[i].1 += pad;
                spans[i + 1].0 -= pad;
            }
        }
        Ok(spans
            .into_iter()
            .map(|(a, b)| {
                (
                    a as f64 / SPEECH_RATE as f64,
                    (b as f64 / SPEECH_RATE as f64).min(duration),
                )
            })
            .collect())
    }

    pub fn transcription(
        &mut self,
        waveform: &[f32],
        (start, end): Span,
        duration: f64,
        language: Option<&str>,
    ) -> Result<(Vec<Word>, Option<String>)> {
        if self.whisper.is_none() {
            let path = env::var_os("SONDA_WHISPER_WEIGHTS")
                .map(PathBuf::from)
                .unwrap_or_else(|| self.folder.join("whisper-large-v3-turbo-q5_0.bin"));
            let mut configuration = WhisperContextParameters::default();
            configuration.use_gpu(self.whisper_gpu);
            self.whisper = Some(WhisperContext::new_with_params(
                path.to_str().context("Whisper path is not UTF-8")?,
                configuration,
            )?);
        }
        let whisper = self.whisper.as_ref().unwrap();
        let mut state = whisper.create_state()?;
        let mut options = FullParams::new(SamplingStrategy::BeamSearch {
            beam_size: 3,
            patience: -1.,
        });
        options.set_n_threads(self.threads);
        options.set_language(language);
        options.set_no_context(true);
        options.set_token_timestamps(true);
        options.set_print_special(false);
        options.set_print_realtime(false);
        options.set_print_progress(false);
        options.set_print_timestamps(false);
        let offset = (start - 0.12).max(0.);
        let limit = (end + 0.12).min(duration);
        let clip = waveform_slice(waveform, offset, limit);
        let mut input = clip.to_vec();
        input.resize(input.len().max(19_200), 0.);
        if input.len() < 24 * SPEECH_RATE {
            options.set_audio_ctx((input.len().div_ceil(320) + 64) as i32);
        }
        state.full(options, &input)?;
        let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_owned);
        let mut words = Vec::new();
        for segment in state.as_iter() {
            let mut text = Vec::new();
            let (mut start, mut end, mut probability, mut count) = (0., 0., 0., 0u32);
            let mut flush =
                |text: &mut Vec<u8>, start: f64, end: f64, probability: f64, count: u32| {
                    let word = String::from_utf8_lossy(text).trim().to_owned();
                    text.clear();
                    if !word.is_empty() && count != 0 {
                        words.push(Word {
                            text: format!(" {word}"),
                            start_s: round(start, 3),
                            end_s: round(end, 3),
                            probability: round(probability / count as f64, 4),
                        });
                    }
                };
            for index in 0..segment.n_tokens() {
                let token = segment.get_token(index).context("Whisper token")?;
                if token.token_id() >= whisper.token_eot() {
                    continue;
                }
                let bytes = token.to_bytes()?;
                if bytes.is_empty() {
                    continue;
                }
                let timing = token.token_data();
                let t0 = (offset + timing.t0.max(segment.start_timestamp()) as f64 / 100.)
                    .clamp(start, end);
                let t1 = (offset
                    + timing.t1.max(timing.t0).max(segment.start_timestamp()) as f64 / 100.)
                    .clamp(t0, end);
                if bytes.first().is_some_and(u8::is_ascii_whitespace) && !text.is_empty() {
                    flush(&mut text, start, end, probability, count);
                    count = 0;
                    probability = 0.;
                }
                if count == 0 {
                    start = t0;
                }
                end = t1.max(start);
                text.extend(bytes);
                probability += token.token_probability() as f64;
                count += 1;
            }
            flush(&mut text, start, end, probability, count);
        }
        if let Some(first) = words.first_mut() {
            first.text = first.text.trim_start().to_owned();
        }
        Ok((words, detected))
    }

    fn utmos_device(&self) -> Device {
        if self.utmos_gpu {
            Device::Cuda(0)
        } else {
            Device::Cpu
        }
    }

    fn load_utmos(&mut self) -> Result<()> {
        if self.utmos.is_none() {
            self.utmos = Some(CModule::load_on_device(
                self.folder.join("utmos.pt"),
                self.utmos_device(),
            )?);
        }
        Ok(())
    }

    pub fn utmos(&mut self, waveform: &[f32], windows: &[Span]) -> Result<Vec<f64>> {
        self.load_utmos()?;
        let model = self.utmos.as_ref().unwrap();
        let device = self.utmos_device();
        let _guard = tch::no_grad_guard();
        windows
            .iter()
            .map(|&(start, end)| {
                let input = acoustic_input(waveform_slice(waveform, start, end));
                estimate_utmos(model, device, &input)
            })
            .collect()
    }

    pub fn acoustics(
        &mut self,
        waveform: &[f32],
        windows: &[Span],
        mean_weight: f64,
    ) -> Result<(Value, Vec<Finding>)> {
        if self.squim.is_none() {
            self.squim = Some(CModule::load_on_device(
                self.folder.join("squim.pt"),
                Device::Cpu,
            )?);
        }
        self.load_utmos()?;
        let utmos_model = self.utmos.as_ref().unwrap();
        let device = self.utmos_device();
        let squim_model = self.squim.as_ref().unwrap();
        let _guard = tch::no_grad_guard();
        let mut rows = Vec::new();
        for &(start, end) in windows {
            let clip = acoustic_input(waveform_slice(waveform, start, end));
            let estimates = squim_model.forward_is(&[IValue::Tensor(clip.shallow_clone())])?;
            let estimates = match estimates {
                IValue::TensorList(tensors) => tensors,
                IValue::GenericList(values) | IValue::Tuple(values) => values
                    .into_iter()
                    .map(Tensor::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?,
                _ => bail!("Unexpected SQUIM output"),
            };
            ensure!(estimates.len() == 3, "Unexpected number of SQUIM estimates");
            let stoi = estimates[0].reshape([]).double_value(&[]);
            let pesq = estimates[1].reshape([]).double_value(&[]);
            let sdr = estimates[2].reshape([]).double_value(&[]);
            let utmos = estimate_utmos(utmos_model, device, &clip)?;
            ensure!(
                [stoi, pesq, sdr].into_iter().all(f64::is_finite),
                "Non-finite acoustic estimate"
            );
            let squim = (normalized(stoi, 0.45, 0.98)
                + normalized(pesq, 1., 4.5)
                + normalized(sdr, -5., 25.))
                / 3.;
            let score = round(0.5 * squim + 0.5 * normalized(utmos, 1., 5.), 2);
            rows.push(json!({"start_s":start,"end_s":end,"estimated_stoi":stoi,
                "estimated_pesq":pesq,"estimated_si_sdr_db":sdr,"utmos":utmos,"score":score}));
        }
        let summary = [
            "estimated_stoi",
            "estimated_pesq",
            "estimated_si_sdr_db",
            "utmos",
            "score",
        ]
        .into_iter()
        .map(|key| {
            let mut x = rows
                .iter()
                .map(|row| row[key].as_f64().unwrap())
                .collect::<Vec<_>>();
            (key, json!(estimate_summary(&mut x)))
        })
        .collect::<Value>();
        let mut worst = rows
            .iter()
            .filter(|row| row["score"].as_f64().unwrap() < 40.)
            .collect::<Vec<_>>();
        worst.sort_by(|a, b| {
            a["score"]
                .as_f64()
                .unwrap()
                .total_cmp(&b["score"].as_f64().unwrap())
        });
        let findings = worst.into_iter().take(5).map(|row| finding("acoustics","low_acoustic_score","review",
            row["start_s"].as_f64().unwrap(), row["end_s"].as_f64().unwrap(),
            "The no-reference models rate this speech window below the profile threshold.",
            json!({"score":row["score"],"utmos":row["utmos"],"estimated_stoi":row["estimated_stoi"]}))).collect();
        let score = round(
            mean_weight * summary["score"]["mean"].as_f64().unwrap()
                + (1. - mean_weight) * summary["score"]["p10"].as_f64().unwrap(),
            2,
        );
        Ok((
            json!({"status":"ok","score":score,"measurements":{"window_count":rows.len(),
            "summary":summary,"windows":rows,"models":["torchaudio SQUIM_OBJECTIVE",UTMOS_MODEL]}}),
            findings,
        ))
    }
}

fn estimate_utmos(model: &CModule, device: Device, input: &Tensor) -> Result<f64> {
    let score = model
        .forward_ts(&[input.to_device(device)])?
        .reshape([])
        .double_value(&[]);
    ensure!(score.is_finite(), "Non-finite UTMOS estimate");
    Ok(score)
}

pub fn waveform_slice(waveform: &[f32], start: f64, end: f64) -> &[f32] {
    let at = |s: f64| ((s * SPEECH_RATE as f64).round() as usize).min(waveform.len());
    &waveform[at(start)..at(end)]
}

pub fn normalized(score: f64, low: f64, high: f64) -> f64 {
    (100. * (score - low) / (high - low)).clamp(0., 100.)
}

pub fn overlap(start: f64, end: f64, regions: &[Span]) -> f64 {
    regions
        .iter()
        .map(|&(a, b)| (end.min(b) - start.max(a)).max(0.))
        .sum()
}

pub fn fluency(
    words: &[Word],
    language: Option<&str>,
    activity: &[Span],
    start: f64,
    end: f64,
) -> (Value, Vec<Finding>) {
    let transcript = words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<String>()
        .trim()
        .to_owned();
    let intervals = activity
        .iter()
        .map(|&(a, b)| json!({"start_s":a,"end_s":b}))
        .collect::<Vec<_>>();
    let mut measures =
        json!({"language":language,"transcript":transcript,"speech_intervals":intervals});
    if words.is_empty() {
        return (
            json!({"status":"insufficient_speech","score":null,"measurements":measures}),
            Vec::new(),
        );
    }
    let mut findings = Vec::new();
    let (mut low, mut repeats, mut pauses, mut pause_seconds) = (0, 0, 0, 0.);
    for word in words.iter().filter(|word| word.probability < 0.4) {
        low += 1;
        findings.push(finding(
            "fluency",
            "low_asr_confidence",
            "review",
            word.start_s,
            word.end_s,
            "The recognizer had low confidence for this word.",
            json!({"word":word.text.trim(),"probability":word.probability}),
        ));
    }
    let clean = |word: &Word| {
        word.text
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    for pair in words.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let left = clean(a);
        if !left.is_empty() && left == clean(b) && b.start_s - a.end_s < 0.5 {
            repeats += 1;
            findings.push(finding(
                "fluency",
                "possible_repetition",
                "review",
                a.start_s,
                b.end_s,
                "The recognizer returned the same word twice in succession.",
                json!({"word":left}),
            ));
        }
    }
    for pair in activity.windows(2) {
        let (a, b) = (pair[0].1, pair[1].0);
        let gap = round(b - a, 6);
        if gap > 0.6 {
            pauses += 1;
            pause_seconds += gap;
            findings.push(finding(
                "fluency",
                "internal_pause",
                "review",
                a,
                b,
                "The speaker paused within the turn.",
                json!({"duration_s":gap}),
            ));
        }
    }
    let duration = end - start;
    let voiced = overlap(start, end, activity);
    let pace = (voiced > 0.).then(|| 60. * words.len() as f64 / voiced);
    let deviation = pace
        .filter(|_| words.len() >= 3)
        .map(|pace| ((90. - pace) / 90.).max((pace - 250.) / 250.).max(0.));
    if let Some(pace) = pace.filter(|_| deviation.unwrap_or(0.) > 0.) {
        findings.push(finding(
            "fluency",
            "pace_out_of_range",
            "review",
            start,
            end,
            "The estimated speaking rate falls outside the provisional profile range.",
            json!({"asr_words_per_voiced_min":round(pace,1),"profile_range":[90,250]}),
        ));
    }
    let penalty = 50. * low as f64 / words.len() as f64 + 100. * pause_seconds / duration;
    measures.as_object_mut().unwrap().extend(json!({
        "speech_seconds":round(voiced,3),"asr_word_count":words.len(),
        "asr_words_per_turn_min":round(60.*words.len() as f64/duration,1),
        "asr_words_per_voiced_min":pace.map(|pace|round(pace,1)),"low_confidence_word_count":low,
        "possible_repetition_count":repeats,"internal_pause_count":pauses,"internal_pause_sec":round(pause_seconds,6),
        "fluency_without_speed_score":round((100.-penalty).max(0.),2),
        "speed_score":deviation.map(|v|round((100.*(1.-v)).max(0.),2))
    }).as_object().unwrap().clone());
    let score = round(
        (100. - penalty - (45. * deviation.unwrap_or(0.)).min(35.)).max(0.),
        2,
    );
    findings.truncate(100);
    (
        json!({"status":"ok","score":score,"measurements":measures}),
        findings,
    )
}
