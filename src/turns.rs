use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    audio::round,
    profile::Segmentation,
    relevance::Relevance,
    speech::{Span, Word, overlap},
};

pub const PERSPECTIVES: [&str; 5] = [
    "fluency",
    "naturalness",
    "emotion",
    "speed",
    "voice_content_fit",
];

#[derive(Serialize)]
pub struct Utterance {
    pub utterance_id: usize,
    pub turn_id: Option<usize>,
    pub speaker: &'static str,
    pub evaluated: bool,
    pub channel: Option<usize>,
    pub start: f64,
    pub end: f64,
    pub duration_sec: f64,
    pub response_gap_sec: Option<f64>,
    pub overlap_sec: f64,
    pub is_backchannel: bool,
    pub skip_reason: Option<&'static str>,
    pub words: Vec<Word>,
    pub text: String,
    pub dsp_score: Option<f64>,
    pub acoustic_score: Option<f64>,
    pub fluency_score: Option<f64>,
    pub turn_score: Option<f64>,
    pub acoustics: Value,
    pub fluency: Value,
    pub prosody: Value,
    pub perspectives: Value,
    #[serde(skip)]
    pub activity: Vec<Span>,
    #[serde(skip)]
    pub stream: usize,
}

#[derive(Serialize)]
pub struct Turn {
    pub turn_id: usize,
    pub start: f64,
    pub end: f64,
    pub duration_sec: f64,
    pub utterance_ids: Vec<usize>,
    pub prompt_utterance_ids: Vec<usize>,
    pub response_utterance_ids: Vec<usize>,
    pub response_gap_sec: Option<f64>,
    pub overlap_sec: f64,
    pub is_backchannel: bool,
    pub prompt_text: String,
    pub response_text: String,
    pub scored_duration_sec: f64,
    pub turn_score: Option<f64>,
    pub prosody: Value,
    pub qa_relevance_score: Option<u8>,
    pub qa_relevance_flagged: bool,
    pub qa_relevance: Option<Relevance>,
    pub question: Value,
    pub answer: Value,
}

impl Turn {
    pub fn has_qa_transcript(&self) -> bool {
        !self.prompt_text.is_empty() && !self.response_text.is_empty()
    }
}

fn utterance(stream: usize, channel: Option<usize>, start: f64, end: f64) -> Utterance {
    Utterance {
        utterance_id: 0,
        turn_id: None,
        channel,
        stream,
        start,
        end,
        duration_sec: 0.,
        speaker: "",
        evaluated: false,
        response_gap_sec: None,
        overlap_sec: 0.,
        is_backchannel: false,
        skip_reason: None,
        words: Vec::new(),
        text: String::new(),
        dsp_score: None,
        acoustic_score: None,
        fluency_score: None,
        turn_score: None,
        acoustics: Value::Null,
        fluency: Value::Null,
        prosody: Value::Null,
        perspectives: PERSPECTIVES
            .into_iter()
            .map(|key| (key, Value::Null))
            .collect(),
        activity: Vec::new(),
    }
}

pub fn segment(streams: &[(Option<usize>, &[Span])], merge_gap_sec: f64) -> Vec<Utterance> {
    let mut merged: Vec<Utterance> = Vec::new();
    for (stream, &(channel, segments)) in streams.iter().enumerate() {
        for &(start, end) in segments.iter().filter(|(a, b)| b > a) {
            if merged.last().is_none_or(|last| {
                last.stream != stream || round(start - last.end, 6) >= merge_gap_sec
            }) {
                merged.push(utterance(stream, channel, start, end));
            }
            let target = merged.last_mut().unwrap();
            target.end = target.end.max(end);
            target.activity.push((start, end));
        }
    }
    merged.sort_by(|a, b| a.start.total_cmp(&b.start));
    let opposite = [0, 1].map(|channel| {
        merged
            .iter()
            .filter(|u| u.channel == Some(channel))
            .map(|u| (u.start, u.end))
            .collect::<Vec<_>>()
    });
    let mut prior: [Option<f64>; 2] = [None, None];
    for (index, u) in merged.iter_mut().enumerate() {
        u.utterance_id = index + 1;
        u.duration_sec = round(u.end - u.start, 6);
        if let Some(ch) = u.channel {
            u.response_gap_sec = prior[1 - ch].map(|end| round(u.start - end, 6));
            u.overlap_sec = round(overlap(u.start, u.end, &opposite[1 - ch]), 6);
            prior[ch] = Some(u.end);
        }
    }
    merged
}

pub fn pair(utterances: &mut [Utterance], question_channel: Option<usize>) -> Vec<Turn> {
    let paired = question_channel.is_some();
    let mut groups = Vec::new();
    let mut active = Vec::new();
    for (index, u) in utterances.iter_mut().enumerate() {
        if u.is_backchannel {
            u.skip_reason = Some("backchannel");
        } else if !paired {
            groups.push(vec![index]);
        } else if u.channel == question_channel {
            if active.len() > 1 {
                groups.push(std::mem::take(&mut active));
            }
            // An unanswered prompt is superseded by the next prompt.
            u.skip_reason = Some("unanswered_question");
            active.clear();
            active.push(index);
        } else if active.is_empty() {
            u.skip_reason = Some("unmatched_reply");
        } else {
            active.push(index);
        }
    }
    if active.len() > 1 {
        groups.push(active);
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(i, group)| {
            let id = i + 1;
            let start = utterances[group[0]].start;
            let end = group
                .iter()
                .map(|&u| utterances[u].end)
                .fold(start, f64::max);
            let gap =
                paired.then(|| round(utterances[group[1]].start - utterances[group[0]].end, 6));
            let responses = if paired { &group[1..] } else { &group };
            let reply_ids = responses.iter().map(|i| i + 1).collect();
            let sections = responses
                .iter()
                .map(|&i| (utterances[i].start, utterances[i].end))
                .collect::<Vec<_>>();
            let overlap_sec = if paired {
                round(overlap(start, utterances[group[0]].end, &sections), 6)
            } else {
                0.
            };
            for &index in &group {
                utterances[index].turn_id = Some(id);
                utterances[index].skip_reason = None;
            }
            Turn {
                turn_id: id,
                start,
                end,
                duration_sec: round(end - start, 6),
                prompt_utterance_ids: if paired {
                    vec![group[0] + 1]
                } else {
                    Vec::new()
                },
                utterance_ids: group.iter().map(|i| i + 1).collect(),
                response_utterance_ids: reply_ids,
                response_gap_sec: gap,
                overlap_sec,
                is_backchannel: false,
                prompt_text: String::new(),
                response_text: String::new(),
                scored_duration_sec: 0.,
                turn_score: None,
                prosody: Value::Null,
                qa_relevance_score: None,
                qa_relevance_flagged: false,
                qa_relevance: None,
                question: Value::Null,
                answer: Value::Null,
            }
        })
        .collect()
}

pub fn is_backchannel(duration: f64, text: &str, rules: &Segmentation) -> bool {
    if duration >= rules.backchannel_max_sec {
        return false;
    }
    if rules.backchannel_acknowledgments.is_empty() {
        return true;
    }
    let cleaned = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ");
    rules.backchannel_acknowledgments.contains(&cleaned)
}

pub fn acoustic_windows(start: f64, end: f64) -> Vec<Span> {
    let duration = round(end - start, 6);
    if duration <= 15. {
        return vec![(start, end)];
    }
    let count = (duration / 8.).ceil() as usize;
    let stride = (end - start - 8.) / (count - 1) as f64;
    (0..count)
        .map(|i| {
            let from = start + i as f64 * stride;
            (from, (from + 8.).min(end))
        })
        .collect()
}

pub fn summarize(
    rows: impl IntoIterator<Item = (bool, Option<f64>, f64)>,
    cap: Option<f64>,
    mean_weight: f64,
) -> Value {
    let mut scores = Vec::new();
    let mut eligible = 0;
    for (backchannel, score, weight) in rows {
        if backchannel {
            continue;
        }
        eligible += 1;
        if let Some(score) = score.filter(|_| weight > 0.) {
            scores.push((score, weight));
        }
    }
    scores.sort_by(|a, b| a.0.total_cmp(&b.0));
    let duration = scores.iter().map(|s| s.1).sum::<f64>();
    let mean = (duration > 0.).then(|| scores.iter().map(|s| s.0 * s.1).sum::<f64>() / duration);
    let mut sum = 0.;
    let p10 = scores.iter().find_map(|&(s, w)| {
        sum += w;
        (sum >= 0.1 * duration).then_some(s)
    });
    let score = mean.zip(p10).map(|(mean, p10)| {
        round(
            (mean_weight * mean + (1. - mean_weight) * p10).min(cap.unwrap_or(100.)),
            2,
        )
    });
    json!({"score":score,"weighted_mean":mean.map(|v|round(v,2)),"weighted_p10":p10.map(|v|round(v,2)),
        "cap":cap,"scored_turns":scores.len(),"eligible_turns":eligible,"scored_duration_sec":round(duration,6)})
}

pub fn summarize_utterances(
    rows: &[&Utterance],
    score: impl Fn(&Utterance) -> Option<f64>,
    cap: Option<f64>,
    mean_weight: f64,
) -> Value {
    summarize(
        rows.iter()
            .map(|u| (u.is_backchannel, score(u), u.duration_sec)),
        cap,
        mean_weight,
    )
}

pub fn perspectives(rows: &[&Utterance], mean_weight: f64) -> Value {
    PERSPECTIVES
        .into_iter()
        .map(|key| {
            (
                key,
                summarize_utterances(rows, |u| u.perspectives[key].as_f64(), None, mean_weight),
            )
        })
        .collect()
}

fn role(rows: &[&Utterance], mean_weight: f64) -> Value {
    if rows.is_empty() {
        return Value::Null;
    }
    let voiced: f64 = rows
        .iter()
        .filter_map(|u| u.fluency["measurements"]["speech_seconds"].as_f64())
        .sum();
    let words: u64 = rows
        .iter()
        .filter_map(|u| u.fluency["measurements"]["asr_word_count"].as_u64())
        .sum();
    let measures = perspectives(rows, mean_weight);
    json!({"score":summarize_utterances(rows,|u|u.turn_score,None,mean_weight)["weighted_mean"],
        "perspectives":PERSPECTIVES.into_iter().map(|key|(key,measures[key]["weighted_mean"].clone())).collect::<Value>(),
        "voiced_wpm":(voiced>0.).then(||round(60.*words as f64/voiced,1))})
}

pub fn score_turn(
    turn: &mut Turn,
    utterances: &[Utterance],
    perspectives_ready: bool,
    mean_weight: f64,
) {
    let get = |ids: &[usize]| ids.iter().map(|id| &utterances[id - 1]).collect::<Vec<_>>();
    if perspectives_ready {
        turn.question = role(&get(&turn.prompt_utterance_ids), mean_weight);
        turn.answer = role(&get(&turn.response_utterance_ids), mean_weight);
        return;
    }
    let text = |ids: &[usize]| {
        get(ids)
            .iter()
            .filter(|u| !u.text.is_empty())
            .map(|u| u.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    turn.prompt_text = text(&turn.prompt_utterance_ids);
    turn.response_text = text(&turn.response_utterance_ids);
    let members = get(&turn.utterance_ids);
    turn.is_backchannel = members.iter().all(|u| u.is_backchannel);
    let summary = summarize_utterances(&members, |u| u.turn_score, None, mean_weight);
    turn.scored_duration_sec = summary["scored_duration_sec"].as_f64().unwrap_or_default();
    turn.turn_score = summary["weighted_mean"].as_f64();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_unanswered_questions_and_keeps_later_exchanges() {
        let a = [(3.0, 4.0), (8.0, 9.0), (11.0, 12.0), (20.0, 21.0)];
        let b = [(0.0, 1.5), (5.0, 7.0), (13.0, 16.0)];
        let mut utterances = segment(&[(Some(0), &a), (Some(1), &b)], 0.8);
        let turns = pair(&mut utterances, Some(0));
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].utterance_ids, [2, 3]);
        assert_eq!(turns[1].utterance_ids, [5, 6]);
        assert_eq!(utterances[0].skip_reason, Some("unmatched_reply"));
        assert_eq!(utterances[3].skip_reason, Some("unanswered_question"));
        assert_eq!(utterances[6].skip_reason, Some("unanswered_question"));
        assert!(utterances[3].turn_id.is_none());
    }

    #[test]
    fn keeps_a_barge_in_and_skips_only_short_acknowledgments() {
        let mut utterances = segment(
            &[
                (Some(0), &[(0.1, 1.1), (1.5, 2.0)]),
                (Some(1), &[(1.8, 3.0)]),
            ],
            0.8,
        );
        let turns = pair(&mut utterances, Some(0));
        assert_eq!(utterances.len(), 2);
        assert_eq!(turns[0].response_gap_sec, Some(-0.2));
        assert_eq!(turns[0].overlap_sec, 0.2);
        let rules = Segmentation {
            mode: crate::profile::SegmentationMode::QuestionAnswer,
            merge_gap_sec: 0.8,
            backchannel_max_sec: 1.5,
            backchannel_acknowledgments: vec!["mm hmm".into()],
        };
        assert!(!is_backchannel(1.4, "What is one plus one?", &rules));
        assert!(is_backchannel(0.6, "Mm-hmm.", &rules));
    }

    #[test]
    fn aggregates_valid_scores_and_applies_the_dsp_cap() {
        let rows = [
            (false, Some(80.0), 2.0),
            (false, Some(100.0), 8.0),
            (false, None, 3.0),
            (true, Some(10.0), 100.0),
        ];
        let result = summarize(rows, None, 0.65);
        assert_eq!(result["scored_turns"], 2);
        assert_eq!(result["scored_duration_sec"], 10.);
        assert_eq!(result["weighted_p10"], 80.);
        assert_eq!(result["score"], 90.4);
        assert_eq!(summarize(rows, Some(60.0), 0.65)["score"], 60.);
    }
}
