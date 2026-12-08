use std::{collections::BTreeSet, path::Path, time::Instant};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    audio::{Audio, Finding, integrity_score, measure_integrity, round},
    judge::Judge,
    profile::{ChannelMode, DEFAULT_ID, LoadedProfile, Override, Profile, SegmentationMode},
    relevance,
    speech::{Models, Span, fluency, gpu_free, lease_gpu, normalized},
    turns::{self, Utterance},
};

#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Options {
    pub profile_id: Option<String>,
    #[serde(alias = "profile_name")]
    pub bandwidth_preset: Option<String>,
    pub channel_mode: Option<ChannelMode>,
    pub language: Option<String>,
    pub context: String,
}

impl Options {
    pub fn selected_profile(&self) -> &str {
        self.profile_id.as_deref().unwrap_or(DEFAULT_ID)
    }
}

struct Stream {
    speaker: &'static str,
    evaluated: bool,
    channel: Option<usize>,
    waveform: Vec<f32>,
    activity: Vec<Span>,
    language: Option<String>,
    vad_unavailable: bool,
    asr_unavailable: bool,
}

pub fn evaluate(
    audio: Audio,
    path: &Path,
    options: Options,
    profile: &LoadedProfile,
    judge: &Judge,
) -> Result<Value> {
    let started = Instant::now();
    let rules = &profile.config;
    let mode = options.channel_mode.unwrap_or(rules.channels.mode);
    let separate_stereo = audio.channels.len() == 2 && matches!(mode, ChannelMode::Separate);
    let channels = if separate_stereo {
        vec![Some(0), Some(1)]
    } else {
        vec![None]
    };
    let target_channels = if separate_stereo {
        (0..audio.channels.len())
            .filter(|&channel| rules.channels.evaluates(Some(channel)))
            .collect()
    } else {
        (0..audio.channels.len()).collect::<Vec<_>>()
    };
    let minimum_bandwidth = match options.bandwidth_preset.as_deref() {
        Some("wideband") => 3400.,
        Some("telephone") => 2350.,
        _ => rules.signal.minimum_bandwidth_hz,
    };
    let (integrity, dsp_events) = if rules.layers.integrity {
        measure_integrity(&audio, path, minimum_bandwidth, &target_channels)?
    } else {
        (skipped_layer(), Vec::new())
    };
    let dsp_time = started.elapsed().as_secs_f64();
    let defects = dsp_events
        .iter()
        .filter(|e| matches!(e.code, "clipping" | "digital_dropout"))
        .collect::<Vec<_>>();
    let cap = (!defects.is_empty()).then_some(rules.scoring.defect_cap);
    let mut findings = dsp_events.iter().take(100).cloned().collect::<Vec<_>>();

    let judge_enabled = judge.skip_reason(rules.layers.judge).is_none();
    let transcribe = rules.layers.fluency
        || judge_enabled
        || (separate_stereo && rules.segmentation.mode == SegmentationMode::QuestionAnswer);
    let lease = lease_gpu();
    let gpu = lease.is_ok() && gpu_free().is_some_and(|mib| mib >= 5 * 1024);
    let mut models = Models::new(gpu);
    let duration = audio.duration();
    let mut streams = Vec::new();
    for channel in channels {
        let waveform = audio.speech_stream(channel)?;
        let activity = models.activity(&waveform, duration);
        if let Err(error) = &activity {
            eprintln!("Speech activity: {error:#}");
        }
        let vad_unavailable = activity.is_err();
        streams.push(Stream {
            speaker: rules.channels.speaker(channel),
            evaluated: rules.channels.evaluates(channel),
            channel,
            waveform,
            activity: activity.unwrap_or_default(),
            language: options.language.clone(),
            vad_unavailable,
            asr_unavailable: false,
        });
    }
    let segments = streams
        .iter()
        .map(|s| (s.channel, s.activity.as_slice()))
        .collect::<Vec<_>>();
    let mut utterances = turns::segment(&segments, rules.segmentation.merge_gap_sec);
    let detect = started.elapsed().as_secs_f64() - dsp_time;
    for (index, stream) in streams.iter_mut().enumerate() {
        let mut succeeded = false;
        let mut failed = false;
        for utterance in utterances.iter_mut().filter(|u| u.stream == index) {
            utterance.speaker = stream.speaker;
            utterance.evaluated = stream.evaluated;
            if !transcribe {
                if rules.segmentation.backchannel_acknowledgments.is_empty() {
                    utterance.is_backchannel =
                        turns::is_backchannel(utterance.duration_sec, "", &rules.segmentation);
                }
                continue;
            }
            match models.transcription(
                &stream.waveform,
                (utterance.start, utterance.end),
                duration,
                stream.language.as_deref(),
            ) {
                Ok((words, language)) => {
                    if !words.is_empty() && stream.language.is_none() {
                        stream.language = language;
                    }
                    utterance.words = words;
                    let text = utterance
                        .words
                        .iter()
                        .map(|word| word.text.as_str())
                        .collect::<String>();
                    utterance.text = text.trim().into();
                    utterance.is_backchannel = turns::is_backchannel(
                        utterance.duration_sec,
                        &utterance.text,
                        &rules.segmentation,
                    );
                    succeeded = true;
                }
                Err(e) => {
                    eprintln!(
                        "Transcription for utterance {}: {e:#}",
                        utterance.utterance_id
                    );
                    failed = true;
                }
            }
        }
        stream.asr_unavailable = failed && !succeeded;
    }
    let question_channel =
        if separate_stereo && rules.segmentation.mode == SegmentationMode::QuestionAnswer {
            rules.channels.question_channel()
        } else {
            None
        };
    let mut turns = turns::pair(&mut utterances, question_channel);
    for item in &mut utterances {
        score_utterance(
            item,
            &streams[item.stream],
            &defects,
            &mut models,
            &mut findings,
            rules,
        );
    }
    for turn in &mut turns {
        turns::score_turn(turn, &utterances, false, rules.scoring.mean_weight);
    }
    let speech_time = started.elapsed().as_secs_f64() - detect - dsp_time;
    let devices = json!({"whisper":if models.whisper_gpu {"cuda"} else {"cpu"},
        "utmos":if models.utmos_gpu {"cuda"} else {"cpu"}});
    drop(models);
    drop(lease);
    let waves = streams
        .iter()
        .map(|s| s.waveform.as_slice())
        .collect::<Vec<_>>();
    let (prosody, prosody_findings) = judge.assess(
        &mut turns,
        &mut utterances,
        &waves,
        &options.context,
        profile,
    );
    let prosody_time = started.elapsed().as_secs_f64() - detect - dsp_time - speech_time;
    for turn in &mut turns {
        turns::score_turn(turn, &utterances, true, rules.scoring.mean_weight);
    }
    findings.extend(prosody_findings);
    let unanswered = utterances
        .iter()
        .filter(|u| u.skip_reason == Some("unanswered_question"))
        .collect::<Vec<_>>();
    if rules.verdict.unanswered_question != Override::Ignore {
        findings.extend(unanswered.iter().map(|u| {
            crate::audio::finding(
                "conversation",
                "unanswered_question",
                if rules.verdict.unanswered_question == Override::Fail {
                    "fail"
                } else {
                    "review"
                },
                u.start,
                u.end,
                "The question has no paired answer.",
                json!({"utterance_id":u.utterance_id,"speaker":u.speaker,"channel":u.channel}),
            )
        }));
    }
    findings.sort_by(|a, b| a.start_s.total_cmp(&b.start_s).then(a.layer.cmp(b.layer)));

    let paired = utterances
        .iter()
        .filter(|u| u.turn_id.is_some() && u.evaluated)
        .collect::<Vec<_>>();
    let mut overall = turns::summarize(
        turns
            .iter()
            .map(|t| (t.is_backchannel, t.turn_score, t.scored_duration_sec)),
        cap,
        rules.scoring.mean_weight,
    );
    overall["perspectives"] = turns::perspectives(&paired, rules.scoring.mean_weight);
    overall["cap_reasons"] = json!(defects.iter().map(|e| e.code).collect::<BTreeSet<_>>());
    overall["speakers"] = json!(
        streams
            .iter()
            .map(|stream| {
                let own = paired
                    .iter()
                    .copied()
                    .filter(|u| u.channel == stream.channel)
                    .collect::<Vec<_>>();
                let channel_cap = defects
                    .iter()
                    .any(|event| {
                        stream.channel.is_none()
                            || event.evidence["channel"].as_u64().map(|v| v as usize)
                                == stream.channel
                    })
                    .then_some(rules.scoring.defect_cap);
                let mut result = turns::summarize_utterances(
                    &own,
                    |row| row.turn_score,
                    channel_cap,
                    rules.scoring.mean_weight,
                );
                result["speaker"] = json!(stream.speaker);
                result["channel"] = json!(stream.channel);
                result["evaluated"] = json!(stream.evaluated);
                result["perspectives"] = turns::perspectives(&own, rules.scoring.mean_weight);
                result
            })
            .collect::<Vec<_>>()
    );
    let layer4_status = prosody["status"].clone();
    let layers = json!({
        "integrity":integrity,
        "prosody":prosody,
        "acoustics":if rules.layers.acoustics { layer_summary(&paired,&streams,false,rules.scoring.mean_weight) } else { skipped_layer() },
        "fluency":if rules.layers.fluency { layer_summary(&paired,&streams,true,rules.scoring.mean_weight) } else { skipped_layer() }
    });
    let qa_relevance = relevance::summary(if rules.layers.judge && rules.judge.qa_relevance {
        &turns
    } else {
        &[]
    });
    let layers_complete = layers
        .as_object()
        .unwrap()
        .values()
        .all(|v| v["status"] == "ok" || v["status"] == "skipped")
        && (!judge_enabled || qa_relevance["assessed_turns"] == qa_relevance["eligible_turns"]);
    let overrides = [
        (
            dsp_events.iter().any(|e| e.severity == "fail"),
            rules.verdict.signal_defect,
        ),
        (!unanswered.is_empty(), rules.verdict.unanswered_question),
        (
            turns.iter().any(|t| t.qa_relevance_flagged),
            rules.verdict.comprehension_issue,
        ),
    ];
    let advisory = findings.iter().any(|event| match event.code {
        "qa_relevance_review"
            if event.evidence["misheard_or_misunderstood"] == true
                || event.evidence["answers_question"] == "no" =>
        {
            rules.verdict.comprehension_issue != Override::Ignore
        }
        _ if event.severity == "fail" && event.layer == "integrity" => {
            rules.verdict.signal_defect != Override::Ignore
        }
        _ => true,
    });
    let decision = recording_decision(
        rules,
        overrides,
        overall["score"].as_f64(),
        layers_complete,
        advisory,
    );
    overall["qa_relevance_score"] = qa_relevance["score"].clone();
    overall["qa_relevance"] = qa_relevance;
    let skipped = unanswered
        .iter()
        .map(|u| {
            json!({
                "utterance_id":u.utterance_id,"speaker":u.speaker,"start":u.start,"end":u.end,
                "text":u.text,"reason":"unanswered_question"
            })
        })
        .collect::<Vec<_>>();

    Ok(
        json!({"schema_version":"4.0","profile_id":rules.id,"profile_version":rules.version,
        "thresholds_provisional":rules.thresholds_provisional,"decision":decision,"layer4_status":layer4_status,
        "audio":{"duration_s":duration,"sample_rate":audio.rate,"channels":audio.channels.len(),
            "channel_mode":mode.as_str(),"bandwidth_min_hz":minimum_bandwidth,"evaluated_channels":target_channels},
        "speech_devices":devices,"turns":turns,"utterances":utterances,"skipped_turns":skipped,
        "overall":overall,"layers":layers,"findings":findings,
        "latency_s":{"decode_and_turn_detection":round(detect,3),"integrity":round(dsp_time,3),
            "acoustics_and_fluency":round(speech_time,3),"prosody":round(prosody_time,3)}}),
    )
}

fn skipped_layer() -> Value {
    json!({"status":"skipped","reason":"profile_disabled"})
}

fn recording_decision(
    profile: &Profile,
    overrides: [(bool, Override); 3],
    score: Option<f64>,
    complete: bool,
    has_findings: bool,
) -> &'static str {
    if overrides.contains(&(true, Override::Fail))
        || score.is_some_and(|score| score < profile.verdict.review_min)
    {
        "fail"
    } else if overrides.contains(&(true, Override::Review)) {
        "review"
    } else if !complete || score.is_none() {
        "incomplete"
    } else if score.is_some_and(|score| score < profile.verdict.pass_min)
        || (profile.verdict.review_on_findings && has_findings)
    {
        "review"
    } else {
        "pass"
    }
}

fn score_utterance(
    u: &mut Utterance,
    stream: &Stream,
    defects: &[&Finding],
    models: &mut Models,
    findings: &mut Vec<Finding>,
    rules: &Profile,
) {
    if !u.evaluated {
        return;
    }
    if rules.layers.integrity {
        u.dsp_score = Some(integrity_score(defects.iter().copied().filter(|d| {
            u.start < d.end_s
                && u.end > d.start_s
                && (u.channel.is_none()
                    || d.evidence["channel"].as_u64().map(|v| v as usize) == u.channel)
        })));
    }
    if u.turn_id.is_none() || u.is_backchannel {
        return;
    }
    let (acoustic, mut events) = if rules.layers.acoustics {
        models
            .acoustics(
                &stream.waveform,
                &turns::acoustic_windows(u.start, u.end),
                rules.scoring.mean_weight,
            )
            .unwrap_or_else(|error| {
                eprintln!("Acoustics for utterance {}: {error:#}", u.utterance_id);
                (json!({"status":"unavailable","score":null}), Vec::new())
            })
    } else {
        (skipped_layer(), Vec::new())
    };
    let (speech, speech_events) = if !rules.layers.fluency {
        (skipped_layer(), Vec::new())
    } else if stream.asr_unavailable {
        (json!({"status":"unavailable","score":null}), Vec::new())
    } else {
        fluency(
            &u.words,
            stream.language.as_deref(),
            &u.activity,
            u.start,
            u.end,
        )
    };
    u.acoustic_score = acoustic["score"].as_f64();
    u.fluency_score = speech["score"].as_f64();
    u.turn_score = weighted_score([
        (
            rules.layers.integrity,
            rules.scoring.integrity_weight,
            u.dsp_score,
        ),
        (
            rules.layers.acoustics,
            rules.scoring.acoustics_weight,
            u.acoustic_score,
        ),
        (
            rules.layers.fluency,
            rules.scoring.fluency_weight,
            u.fluency_score,
        ),
    ]);
    let utmos = &acoustic["measurements"]["summary"]["utmos"];
    if let Some((mean, p10)) = utmos["mean"].as_f64().zip(utmos["p10"].as_f64()) {
        u.perspectives["naturalness"] = json!(round(
            rules.scoring.mean_weight * normalized(mean, 1., 5.)
                + (1. - rules.scoring.mean_weight) * normalized(p10, 1., 5.),
            2
        ));
    }
    u.perspectives["fluency"] = speech["measurements"]["fluency_without_speed_score"].clone();
    u.perspectives["speed"] = speech["measurements"]["speed_score"].clone();
    u.acoustics = acoustic;
    u.fluency = speech;
    events.extend(speech_events);
    for event in &mut events {
        event.evidence["speaker"] = json!(u.speaker);
        event.evidence["channel"] = json!(u.channel);
        event.evidence["turn_id"] = json!(u.turn_id);
        event.evidence["utterance_id"] = json!(u.utterance_id);
    }
    findings.extend(events);
}

fn weighted_score(components: [(bool, f64, Option<f64>); 3]) -> Option<f64> {
    let (mut total, mut weight_sum) = (0., 0.);
    for (enabled, weight, score) in components {
        if enabled && weight > 0. {
            total += weight * score?;
            weight_sum += weight;
        }
    }
    (weight_sum > 0.).then(|| round(total / weight_sum, 2))
}

fn layer_summary(
    utterances: &[&Utterance],
    streams: &[Stream],
    fluent: bool,
    mean_weight: f64,
) -> Value {
    let score = |u: &Utterance| {
        if fluent {
            u.fluency_score
        } else {
            u.acoustic_score
        }
    };
    let total = turns::summarize_utterances(utterances, score, None, mean_weight);
    let mut speakers = Vec::new();
    for stream in streams.iter().filter(|s| s.evaluated) {
        let rows = utterances
            .iter()
            .copied()
            .filter(|u| u.channel == stream.channel)
            .collect::<Vec<_>>();
        let mut metrics = turns::summarize_utterances(&rows, score, None, mean_weight);
        if fluent {
            metrics["language"] = json!(stream.language);
            metrics["transcript"] = json!(
                rows.iter()
                    .filter(|u| !u.text.is_empty())
                    .map(|u| u.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            metrics["words"] = json!(rows.iter().flat_map(|u| &u.words).collect::<Vec<_>>());
            metrics["speech_intervals"] = json!(
                stream
                    .activity
                    .iter()
                    .map(|&(a, b)| json!({"start_s":a,"end_s":b}))
                    .collect::<Vec<_>>()
            );
        }
        let status = if stream.vad_unavailable || (fluent && stream.asr_unavailable) {
            "unavailable"
        } else if metrics["scored_turns"] == 0 {
            if rows.iter().any(|row| {
                (if fluent { &row.fluency } else { &row.acoustics })["status"] == "unavailable"
            }) {
                "unavailable"
            } else {
                "insufficient_speech"
            }
        } else if metrics["scored_turns"] == metrics["eligible_turns"] {
            "ok"
        } else {
            "partial"
        };
        speakers.push(json!({"speaker":stream.speaker,"channel":stream.channel,
            "status":status,"score":metrics["score"],"measurements":metrics}));
    }
    if speakers.len() == 1 && streams.len() == 1 {
        return speakers.pop().unwrap();
    }
    let status = if total["scored_turns"] == 0 {
        if speakers.iter().any(|s| s["status"] == "unavailable") {
            "unavailable"
        } else {
            "insufficient_speech"
        }
    } else if speakers
        .iter()
        .all(|s| s["status"] == "ok" || s["status"] == "insufficient_speech")
        && total["scored_turns"] == total["eligible_turns"]
    {
        "ok"
    } else {
        "partial"
    };
    json!({"status":status,"score":total["score"],"measurements":total,"speakers":speakers})
}
