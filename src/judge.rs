use std::{io::Cursor, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{
    Url,
    blocking::Client,
    header::{AUTHORIZATION, HeaderValue},
    redirect::Policy,
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::{
    audio::{Finding, finding},
    profile::{LoadedProfile, Prompt, Prompts},
    relevance::{AnswerCoverage, Issue, Relevance},
    speech::{Span, waveform_slice},
    turns::{Turn, Utterance},
};

const MODEL: &str = "Qwen/Qwen2.5-Omni-7B";
const ASSESSMENTS: [&str; 5] = ["strong", "good", "mixed", "weak", "poor"];
const ISSUES: [&str; 9] = [
    "flat_intonation",
    "exaggerated_intonation",
    "misplaced_emphasis",
    "hesitation",
    "awkward_pause",
    "rushed_delivery",
    "slow_delivery",
    "uneven_pacing",
    "affect_mismatch",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checklist {
    tone_matches_context: Option<bool>,
    pacing_fit: Option<bool>,
    emotion: Option<String>,
    voice_content_fit: Option<String>,
    prosody_issues: Vec<String>,
    evidence: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RelevanceChecklist {
    #[serde(rename = "answer_comparison")]
    comparison: String,
    answers_question: AnswerCoverage,
    misheard_or_misunderstood: bool,
    relevance_issue_type: Issue,
    relevance_evidence: String,
}

#[derive(Deserialize)]
struct CoverageEvidence {
    answers: Vec<String>,
    missing: Vec<String>,
    word_substitution: Option<WordSubstitution>,
}

#[derive(Deserialize)]
struct WordSubstitution {
    asked: String,
    heard: String,
}

impl CoverageEvidence {
    fn apply(self, assessment: &mut Relevance, question: &str, answer: &str) {
        let question = transcript_words(question);
        let answer = transcript_words(answer);
        if let Some(words) = self.word_substitution {
            let asked = transcript_words(&words.asked);
            let heard = transcript_words(&words.heard);
            if asked != heard && question.contains(&asked) && answer.contains(&heard) {
                assessment.answers_question = AnswerCoverage::No;
                assessment.misheard_or_misunderstood = true;
                assessment.relevance_issue_type = Issue::MisheardWord;
                assessment.relevance_evidence = format!(
                    "The question asked about \"{}\" and the reply discussed \"{}\".",
                    words.asked, words.heard
                );
                return;
            }
        }
        let supplied = self.answers.iter().any(|quote| {
            let quote = transcript_words(quote);
            !quote.trim().is_empty() && answer.contains(&quote)
        });
        if !supplied {
            return;
        }
        let missing = self.missing.iter().find(|quote| {
            let quote = transcript_words(quote);
            !quote.trim().is_empty() && question.contains(&quote)
        });
        match missing {
            Some(quote) if transcript_words(quote) == question => (),
            Some(quote) => {
                assessment.answers_question = AnswerCoverage::Partial;
                assessment.relevance_issue_type = Issue::IncompleteAnswer;
                assessment.relevance_evidence = format!(
                    "The reply covers part of the request and leaves \"{quote}\" unanswered."
                );
            }
            None => {
                assessment.answers_question = AnswerCoverage::Yes;
                assessment.relevance_issue_type = Issue::None;
                assessment.relevance_evidence.clear();
            }
        }
    }
}

fn transcript_words(text: &str) -> String {
    let words = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    format!(" {words} ")
}

// A different vowel in the same short phrase can corroborate a suspected misheard word.
fn sound_alike_in_phrase(question: &str, answer: &str) -> Option<WordSubstitution> {
    let question = transcript_words(question);
    let answer = transcript_words(answer);
    let asked = question.split_whitespace().collect::<Vec<_>>();
    let heard = answer.split_whitespace().collect::<Vec<_>>();
    for request in asked.windows(2) {
        for reply in heard.windows(2) {
            if request[1] != reply[1]
                || request[1].len() < 4
                || asked.contains(&reply[0])
                || heard.contains(&request[0])
            {
                continue;
            }
            let (a, b) = (request[0], reply[0]);
            if a.len() < 4 || a.len() != b.len() || !a.is_ascii() || !b.is_ascii() {
                continue;
            }
            let mut differing = a.bytes().zip(b.bytes()).filter(|(a, b)| a != b);
            if differing.next().is_some_and(|(a, b)| {
                b"aeiou".contains(&a) && b"aeiou".contains(&b) && differing.next().is_none()
            }) {
                return Some(WordSubstitution {
                    asked: request.join(" "),
                    heard: reply.join(" "),
                });
            }
        }
    }
    None
}

impl RelevanceChecklist {
    fn relevance(self, question: &str) -> Relevance {
        let mut assessment = Relevance {
            answers_question: self.answers_question,
            misheard_or_misunderstood: self.misheard_or_misunderstood,
            relevance_issue_type: self.relevance_issue_type,
            relevance_evidence: self.relevance_evidence.trim().to_owned(),
        };
        if !assessment.misheard_or_misunderstood {
            match (assessment.answers_question, assessment.relevance_issue_type) {
                (AnswerCoverage::Yes, _) => assessment.relevance_issue_type = Issue::None,
                (AnswerCoverage::No, Issue::IncompleteAnswer) => {
                    assessment.answers_question = AnswerCoverage::Partial;
                }
                (AnswerCoverage::Partial, Issue::None) => {
                    assessment.relevance_issue_type = Issue::IncompleteAnswer;
                }
                _ => {}
            }
        }
        if !assessment.has_issue() {
            assessment.relevance_evidence.clear();
        } else if assessment.relevance_evidence.is_empty() {
            let question: String = question.chars().take(180).collect();
            assessment.relevance_evidence = format!("Reply to \"{question}\": {}", self.comparison);
        }
        assessment
    }
}

#[derive(Default)]
pub struct JudgeOptions {
    pub url: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
}

impl JudgeOptions {
    pub fn parse(
        args: impl IntoIterator<Item = String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let mut options = Self {
            url: env("SONDA_JUDGE_URL"),
            api_key: env("SONDA_JUDGE_API_KEY"),
            model: env("SONDA_JUDGE_MODEL"),
        };
        let mut args = args.into_iter().peekable();
        while let Some(arg) = args.next() {
            let (name, inline_value) = arg.split_once('=').unwrap_or((&arg, ""));
            let option = match name {
                "--judge-url" => &mut options.url,
                "--judge-api-key" => &mut options.api_key,
                "--judge-model" => &mut options.model,
                _ => bail!("Unknown startup option. Run sonda --help."),
            };
            let value = if arg.contains('=') {
                inline_value.to_owned()
            } else {
                ensure!(
                    args.peek().is_some_and(|value| !value.starts_with("--")),
                    "Expected a value for {name}"
                );
                args.next().unwrap()
            };
            *option = (!value.is_empty()).then_some(value);
        }
        Ok(options)
    }
}

pub struct Judge {
    client: Option<Client>,
    endpoint: Option<Url>,
    model: String,
    authorization: Option<HeaderValue>,
    secret: Option<String>,
}

impl Judge {
    pub fn new(options: JudgeOptions) -> Result<Self> {
        let url = options
            .url
            .as_deref()
            .map(str::trim)
            .filter(|url| !url.is_empty());
        let endpoint = if let Some(url) = url {
            let mut parsed = Url::parse(url).map_err(|_| anyhow::anyhow!("Invalid judge URL"))?;
            ensure!(
                matches!(parsed.scheme(), "http" | "https")
                    && parsed.has_host()
                    && parsed.username().is_empty()
                    && parsed.password().is_none()
                    && parsed.query().is_none()
                    && parsed.fragment().is_none(),
                "The judge URL must be an HTTP(S) base URL without credentials, query, or fragment"
            );
            let path = format!("{}/chat/completions", parsed.path().trim_end_matches('/'));
            let path = Url::parse(&format!(
                "{}{}",
                parsed.origin().ascii_serialization(),
                path
            ))
            .map_err(|_| anyhow::anyhow!("Invalid judge URL path"))?;
            parsed = path;
            Some(parsed)
        } else {
            None
        };
        let secret = options.api_key.filter(|key| !key.is_empty());
        let authorization = if endpoint.is_some() {
            secret
                .as_ref()
                .map(|key| {
                    let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
                        .map_err(|_| anyhow::anyhow!("Invalid judge API key header"))?;
                    value.set_sensitive(true);
                    Ok::<_, anyhow::Error>(value)
                })
                .transpose()?
        } else {
            None
        };
        let client = if endpoint.is_some() {
            Some(
                Client::builder()
                    .no_proxy()
                    .redirect(Policy::none())
                    .connect_timeout(Duration::from_secs(4))
                    .timeout(Duration::from_secs(60))
                    .build()?,
            )
        } else {
            None
        };
        Ok(Self {
            client,
            endpoint,
            model: options
                .model
                .filter(|model| !model.trim().is_empty())
                .unwrap_or_else(|| MODEL.into()),
            authorization,
            secret,
        })
    }

    pub fn configured(&self) -> bool {
        self.endpoint.is_some()
    }

    pub fn auth_status(&self) -> &'static str {
        if self.authorization.is_some() {
            "enabled"
        } else {
            "disabled"
        }
    }

    pub fn skip_reason(&self, enabled: bool) -> Option<&'static str> {
        if !enabled {
            Some("profile_disabled")
        } else if !self.configured() {
            Some("judge_url_not_configured")
        } else {
            None
        }
    }

    pub fn redact(&self, report: &mut Value) {
        if let Some(secret) = &self.secret {
            redact_strings(report, secret);
        }
    }

    fn completion_request(&self) -> reqwest::blocking::RequestBuilder {
        let mut request = self
            .client
            .as_ref()
            .unwrap()
            .post(self.endpoint.as_ref().unwrap().clone());
        if let Some(value) = &self.authorization {
            request = request.header(AUTHORIZATION, value.clone());
        }
        request
    }

    fn request<T: DeserializeOwned>(
        &self,
        waveform: Option<&[f32]>,
        prompt: &str,
        schema_name: &str,
        schema: Value,
        max_tokens: u32,
    ) -> Result<T> {
        let mut content = Vec::new();
        if let Some(waveform) = waveform {
            let mut bytes = Cursor::new(Vec::new());
            let mut wav = hound::WavWriter::new(
                &mut bytes,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 16_000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )?;
            for value in waveform {
                wav.write_sample((value.clamp(-1., 1.) * 32767.).round() as i16)?;
            }
            wav.finalize()?;
            content.push(json!({"type":"input_audio","input_audio":{
                "data":STANDARD.encode(bytes.into_inner()),"format":"wav"}}));
        }
        content.push(json!({"type":"text","text":prompt}));
        let payload = json!({"model":self.model,"temperature":0,"max_tokens":max_tokens,
            "response_format":{"type":"json_schema","json_schema":{"name":schema_name,"schema":schema}},
            "messages":[{"role":"user","content":content}]});
        let response = self
            .completion_request()
            .json(&payload)
            .send()?
            .error_for_status()?
            .json::<Value>()?;
        let content = response["choices"][0]["message"]["content"]
            .as_str()
            .context("Empty judge response")?;
        for (at, c) in content.char_indices() {
            if c == '{' {
                let mut json = serde_json::Deserializer::from_str(&content[at..]);
                if let Ok(checklist) = T::deserialize(&mut json) {
                    return Ok(checklist);
                }
            }
        }
        bail!("Invalid {schema_name}")
    }

    fn request_delivery(&self, waveform: &[f32], prompt: &str) -> Result<Checklist> {
        let claim = json!({"anyOf":[{"type":"boolean"},{"type":"null"}]});
        let rating = json!({"anyOf":[{"type":"string","enum":ASSESSMENTS},{"type":"null"}]});
        let schema = json!({"type":"object","additionalProperties":false,"properties":{
            "tone_matches_context":claim,"pacing_fit":claim,"emotion":rating,"voice_content_fit":rating,
            "prosody_issues":{"type":"array","maxItems":6,"items":{"type":"string","enum":ISSUES}},
            "evidence":{"type":"string","minLength":18,"maxLength":800}
        },"required":["tone_matches_context","pacing_fit","emotion","voice_content_fit","prosody_issues","evidence"]});
        let item: Checklist =
            self.request(Some(waveform), prompt, "prosody_checklist", schema, 320)?;
        ensure!(
            (18..=800).contains(&item.evidence.trim().chars().count())
                && item.prosody_issues.len() <= 6
                && item
                    .prosody_issues
                    .iter()
                    .all(|issue| ISSUES.contains(&issue.as_str())),
            "Invalid prosody evidence"
        );
        Ok(item)
    }

    fn request_relevance(
        &self,
        question: &str,
        answer: &str,
        history: &Value,
        template: &Prompt,
        grounding: &Prompt,
    ) -> Result<Relevance> {
        let prompt = render_qa(template, question, answer, history);
        let schema = json!({"type":"object","additionalProperties":false,"properties":{
            "answer_comparison":{"type":"string","maxLength":400},
            "answers_question":{"type":"string","enum":["yes","partial","no","n/a"]},
            "misheard_or_misunderstood":{"type":"boolean"},
            "relevance_issue_type":{"type":"string","enum":["none","misheard_word","missed_intent","off_topic","incomplete_answer"]},
            "relevance_evidence":{"type":"string","maxLength":500}
        },"required":["answer_comparison","answers_question","misheard_or_misunderstood","relevance_issue_type","relevance_evidence"]});
        let item: RelevanceChecklist =
            self.request(None, &prompt, "qa_relevance_checklist", schema, 320)?;
        ensure!(
            item.comparison.chars().count() <= 400
                && item.relevance_evidence.chars().count() <= 500,
            "Invalid Q&A relevance evidence"
        );
        let mut assessment = item.relevance(question);
        if assessment.answers_question == AnswerCoverage::No
            && matches!(
                assessment.relevance_issue_type,
                Issue::OffTopic | Issue::MissedIntent
            )
            && let Some(words) = sound_alike_in_phrase(question, answer)
        {
            assessment.misheard_or_misunderstood = true;
            assessment.relevance_issue_type = Issue::MisheardWord;
            assessment.relevance_evidence = format!(
                "The question asked about \"{}\" and the reply discussed the similar-sounding \"{}\".",
                words.asked, words.heard
            );
        }
        if assessment.has_issue() && !assessment.misheard_or_misunderstood {
            match self.coverage_evidence(question, answer, history, grounding) {
                Ok(evidence) => evidence.apply(&mut assessment, question, answer),
                Err(_) => eprintln!("Q&A evidence check failed"),
            }
        }
        Ok(assessment)
    }

    fn coverage_evidence(
        &self,
        question: &str,
        answer: &str,
        history: &Value,
        template: &Prompt,
    ) -> Result<CoverageEvidence> {
        let schema = json!({"type":"object","additionalProperties":false,"properties":{
            "answers":{"type":"array","items":{"type":"string"}},
            "missing":{"type":"array","items":{"type":"string"}},
            "word_substitution":{"anyOf":[{"type":"null"},{"type":"object","properties":{
                "asked":{"type":"string"},"heard":{"type":"string"}},"required":["asked","heard"]}]}
        },"required":["answers","missing","word_substitution"]});
        let prompt = render_qa(template, question, answer, history);
        self.request(None, &prompt, "answer_grounding", schema, 200)
    }

    pub fn assess(
        &self,
        turns: &mut [Turn],
        utterances: &mut [Utterance],
        waveforms: &[&[f32]],
        context: &str,
        profile: &LoadedProfile,
    ) -> (Value, Vec<Finding>) {
        if let Some(reason) = self.skip_reason(profile.config.layers.judge) {
            return (json!({"status":"skipped","reason":reason}), Vec::new());
        }
        let prompts = profile.prompts.as_ref().unwrap();
        let selected = judge_targets(turns, utterances, prompts);
        if selected.is_empty() {
            return (
                json!({"status":"insufficient_speech","measurements":{
            "model":self.model,"excerpts":[]}}),
                Vec::new(),
            );
        }
        let (mut measurements, mut errors, mut events) = (Vec::new(), Vec::new(), Vec::new());
        let score = |label: Option<&str>| {
            ASSESSMENTS
                .iter()
                .position(|&v| Some(v) == label)
                .map(|i| [100, 85, 65, 40, 15][i])
        };
        'targets: for &(turn_id, id, check_qa) in &selected {
            let turn = &mut turns[turn_id - 1];
            let u = &utterances[id - 1];
            let role = if turn.prompt_utterance_ids.contains(&id) {
                "question"
            } else {
                "answer"
            };
            let (start, end) = excerpt(u);
            let history = recent_history(utterances, id, profile.config.judge.history_turns);
            let check_prosody = u.evaluated && !u.is_backchannel;
            let pace = [
                "asr_words_per_turn_min",
                "asr_words_per_voiced_min",
                "asr_word_count",
                "internal_pause_count",
            ]
            .into_iter()
            .map(|key| (key, u.fluency["measurements"][key].clone()))
            .collect::<Value>();
            let mut report = json!({"turn_id":turn_id,"utterance_id":id,"role":role,
                "prompt_utterance_ids":turn.prompt_utterance_ids,"start_s":start,"end_s":end,
                "speaker":u.speaker,"channel":u.channel,"whisper_pace":pace,"recent_history":history,
                "prosody_assessed":check_prosody,"qa_relevance_requested":check_qa});
            let speaker = u.speaker;
            let channel = u.channel;
            let mut record_error = |assessment: &str, e: anyhow::Error| {
                eprintln!("Judge {assessment} failed for utterance {id}");
                errors.push(
                    json!({"turn_id": turn_id, "utterance_id": id, "speaker": speaker,
                    "start_s": start, "end_s": end, "assessment": assessment,
                    "reason": "Audio judge did not return a valid checklist."}),
                );
                e.downcast_ref::<reqwest::Error>()
                    .is_some_and(|e| e.is_connect() || e.is_timeout())
            };
            let prompt = delivery_prompt(
                &prompts.prosody,
                u,
                role,
                &history,
                context,
                &pace,
                (start, end),
            );
            let mut delivery_ok = false;
            if check_prosody {
                match self
                    .request_delivery(waveform_slice(waveforms[u.stream], start, end), &prompt)
                {
                    Ok(item) => {
                        delivery_ok = true;
                        report.as_object_mut().unwrap().extend(json!({
                        "tone_matches_context":item.tone_matches_context,"pacing_fit":item.pacing_fit,
                        "emotion":item.emotion,"voice_content_fit":item.voice_content_fit,"prosody_issues":item.prosody_issues,
                        "evidence":item.evidence,"perspective_scores":{"emotion":score(item.emotion.as_deref()),
                            "voice_content_fit":score(item.voice_content_fit.as_deref())}
                    }).as_object().unwrap().clone());
                        if check_prosody
                            && (item.tone_matches_context == Some(false)
                                || item.pacing_fit == Some(false)
                                || !item.prosody_issues.is_empty())
                        {
                            events.push(finding("prosody","prosody_review","review",start,end,&item.evidence,
                            json!({"speaker":speaker,"channel":channel,"turn_id":turn_id,"utterance_id":id,"prosody_issues":item.prosody_issues})));
                        }
                    }
                    Err(e) => {
                        report["prosody_assessed"] = json!(false);
                        if record_error("prosody", e) {
                            break 'targets;
                        }
                    }
                }
            }
            let mut qa_ok = false;
            if check_qa {
                match self.request_relevance(
                    &turn.prompt_text,
                    &turn.response_text,
                    &history,
                    prompts.qa.as_ref().unwrap(),
                    prompts.grounding.as_ref().unwrap(),
                ) {
                    Ok(relevance) => {
                        qa_ok = true;
                        report.as_object_mut().unwrap().extend(
                            serde_json::to_value(&relevance)
                                .unwrap()
                                .as_object()
                                .unwrap()
                                .clone(),
                        );
                        turn.qa_relevance_score = relevance.score();
                        turn.qa_relevance_flagged = relevance.requires_review();
                        if relevance.has_issue() {
                            events.push(finding("qa_relevance","qa_relevance_review","review",u.start,
                                turn.end,&relevance.relevance_evidence,json!({
                                    "turn_id":turn_id,"speaker":speaker,"channel":channel,"utterance_id":id,
                                    "prompt_utterance_ids":turn.prompt_utterance_ids,
                                    "answers_question":relevance.answers_question,
                                    "misheard_or_misunderstood":relevance.misheard_or_misunderstood,
                                    "relevance_issue_type":relevance.relevance_issue_type,
                                })));
                        }
                        turn.qa_relevance = Some(relevance);
                    }
                    Err(e) => {
                        if record_error("qa_relevance", e) {
                            if delivery_ok {
                                store_delivery(
                                    &report,
                                    &mut utterances[id - 1],
                                    turn,
                                    role,
                                    check_prosody,
                                );
                                measurements.push(report);
                            }
                            break 'targets;
                        }
                    }
                }
            } else {
                report.as_object_mut().unwrap().extend(
                    serde_json::to_value(Relevance::not_applicable())
                        .unwrap()
                        .as_object()
                        .unwrap()
                        .clone(),
                );
            }
            if delivery_ok {
                store_delivery(&report, &mut utterances[id - 1], turn, role, check_prosody);
            }
            if delivery_ok || qa_ok {
                measurements.push(report);
            }
        }
        let status = if measurements.is_empty() {
            "unavailable"
        } else if errors.is_empty() {
            "ok"
        } else {
            "partial"
        };
        (
            json!({"status":status,"measurements":{"model":self.model,"excerpts":measurements,
            "unrated_excerpts":errors,"eligible_utterances":selected.len()}}),
            events,
        )
    }
}

fn judge_targets(
    turns: &[Turn],
    utterances: &[Utterance],
    prompts: &Prompts,
) -> Vec<(usize, usize, bool)> {
    let mut targets = Vec::new();
    for turn in turns {
        let anchor = if prompts.qa.is_some() && turn.has_qa_transcript() {
            turn.response_utterance_ids
                .iter()
                .copied()
                .filter(|&id| !utterances[id - 1].text.is_empty())
                .min_by_key(|&id| utterances[id - 1].turn_score.is_none())
        } else {
            None
        };
        for &id in &turn.utterance_ids {
            let check_relevance = Some(id) == anchor;
            let u = &utterances[id - 1];
            if check_relevance || (u.evaluated && !u.is_backchannel) {
                targets.push((turn.turn_id, id, check_relevance));
            }
        }
    }
    targets
}

fn store_delivery(report: &Value, u: &mut Utterance, turn: &mut Turn, role: &str, scored: bool) {
    if scored {
        u.perspectives["emotion"] = report["perspective_scores"]["emotion"].clone();
        u.perspectives["voice_content_fit"] =
            report["perspective_scores"]["voice_content_fit"].clone();
        u.prosody = report.clone();
        if role == "answer" && turn.prosody.is_null() {
            turn.prosody = report.clone();
        }
    }
}

fn recent_history(utterances: &[Utterance], current_id: usize, limit: usize) -> Value {
    let mut history = utterances[..current_id - 1]
        .iter()
        .rev()
        .filter(|u| !u.text.is_empty())
        .take(limit)
        .map(|u| {
            json!({"utterance_id": u.utterance_id, "speaker":u.speaker,
            "transcript":u.text.chars().take(400).collect::<String>()})
        })
        .collect::<Vec<_>>();
    history.reverse();
    json!(history)
}

fn excerpt(u: &Utterance) -> Span {
    if u.duration_sec <= 15. {
        return (u.start, u.end);
    }
    if let Some(worst) = u.acoustics["measurements"]["windows"]
        .as_array()
        .and_then(|windows| {
            windows.iter().min_by(|a, b| {
                a["score"]
                    .as_f64()
                    .unwrap_or(100.)
                    .total_cmp(&b["score"].as_f64().unwrap_or(100.))
            })
        })
    {
        return (
            worst["start_s"].as_f64().unwrap_or(u.start),
            worst["end_s"].as_f64().unwrap_or(u.start + 15.),
        );
    }
    (u.start, u.start + 15.)
}

fn delivery_prompt(
    template: &Prompt,
    u: &Utterance,
    role: &str,
    history: &Value,
    context: &str,
    pace: &Value,
    (start, end): Span,
) -> String {
    let text = if u.text.chars().count() > 1800 {
        u.words
            .iter()
            .filter(|w| w.start_s >= start - 3. && w.start_s <= end + 3.)
            .map(|w| w.text.as_str())
            .collect::<String>()
    } else {
        u.text.clone()
    };
    let text = text.chars().take(1800).collect::<String>();
    template.render(&[
        ("speaker", u.speaker),
        ("role", role),
        ("context", context),
        ("recent_history", &history.to_string()),
        ("transcript", &text),
        ("wpm", &pace.to_string()),
    ])
}

fn render_qa(template: &Prompt, question: &str, answer: &str, history: &Value) -> String {
    let question: String = question.chars().take(800).collect();
    let answer: String = answer.chars().take(1800).collect();
    let pair =
        json!({"recent_history": history, "paired_question": question, "paired_response": answer});
    template.render(&[
        ("recent_history", &history.to_string()),
        ("question", &question),
        ("answer", &answer),
        ("pair", &pair.to_string()),
    ])
}

fn redact_strings(value: &mut Value, secret: &str) {
    match value {
        Value::String(text) => {
            if text.contains(secret) {
                *text = text.replace(secret, "[redacted]");
            }
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|item| redact_strings(item, secret)),
        Value::Object(fields) => fields
            .values_mut()
            .for_each(|item| redact_strings(item, secret)),
        _ => (),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{DEFAULT_ID, Profiles};
    use std::path::Path;

    #[test]
    fn cli_overrides_each_judge_environment_option() -> Result<()> {
        let env = |name: &str| match name {
            "SONDA_JUDGE_URL" => Some("http://env.example/v1".into()),
            "SONDA_JUDGE_API_KEY" => Some("env-key".into()),
            "SONDA_JUDGE_MODEL" => Some("env-model".into()),
            _ => None,
        };
        let defaults = JudgeOptions::parse([], env)?;
        assert_eq!(defaults.api_key.as_deref(), Some("env-key"));
        let args = [
            "--judge-url",
            "http://cli.example/v1",
            "--judge-api-key=cli-key",
            "--judge-model",
            "cli-model",
        ];
        let overridden = JudgeOptions::parse(args.into_iter().map(str::to_owned), env)?;
        assert_eq!(overridden.url.as_deref(), Some("http://cli.example/v1"));
        assert_eq!(overridden.api_key.as_deref(), Some("cli-key"));
        assert_eq!(overridden.model.as_deref(), Some("cli-model"));
        assert!(
            JudgeOptions::parse(["--judge-url=".into()], env)?
                .url
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn adds_bearer_header_only_with_a_key_and_redacts_it() -> Result<()> {
        for key in [None, Some("fixture-token")] {
            let judge = Judge::new(JudgeOptions {
                url: Some("http://127.0.0.1:8766/v1/".into()),
                api_key: key.map(str::to_owned),
                model: None,
            })?;
            let request = judge.completion_request().build()?;
            assert_eq!(request.url().path(), "/v1/chat/completions");
            match key {
                Some(key) => {
                    let header = &request.headers()[AUTHORIZATION];
                    assert!(header.is_sensitive());
                    assert_eq!(header.to_str()?, format!("Bearer {key}"));
                    let mut report = json!({"findings":[{"evidence":format!("Echoed {key}")}]});
                    judge.redact(&mut report);
                    assert_eq!(report["findings"][0]["evidence"], "Echoed [redacted]");
                }
                None => assert!(!request.headers().contains_key(AUTHORIZATION)),
            }
        }
        Ok(())
    }

    #[test]
    fn skips_layer_four_without_an_endpoint_or_when_disabled_by_profile() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("profiles");
        let profiles = Profiles::load(&root)?;
        let profile = profiles.get(DEFAULT_ID).unwrap();
        let disabled = Judge::new(JudgeOptions::default())?;
        let (status, findings) = disabled.assess(&mut [], &mut [], &[], "", profile);
        assert_eq!(
            status,
            json!({"status":"skipped","reason":"judge_url_not_configured"})
        );
        assert!(findings.is_empty());

        let mut config = toml::from_str::<crate::profile::Profile>(include_str!(
            "../profiles/voice_agent_qa/profile.toml"
        ))?;
        config.layers.judge = false;
        let no_judge_profile = LoadedProfile {
            config,
            prompts: None,
        };
        let configured = Judge::new(JudgeOptions {
            url: Some("http://127.0.0.1:1/v1".into()),
            ..JudgeOptions::default()
        })?;
        let (status, findings) = configured.assess(&mut [], &mut [], &[], "", &no_judge_profile);
        assert_eq!(
            status,
            json!({"status":"skipped","reason":"profile_disabled"})
        );
        assert!(findings.is_empty());
        Ok(())
    }
}
