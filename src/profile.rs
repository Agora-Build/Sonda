use std::{collections::BTreeMap, fs, path::Path, sync::LazyLock};

use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};

pub const DEFAULT_ID: &str = "voice_agent_qa";
const PROSODY_FIELDS: &[&str] = &[
    "speaker",
    "role",
    "context",
    "recent_history",
    "transcript",
    "wpm",
];
const QA_FIELDS: &[&str] = &["recent_history", "question", "answer", "pair"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub id: String,
    pub version: String,
    pub description: String,
    pub thresholds_provisional: bool,
    pub channels: Channels,
    pub segmentation: Segmentation,
    pub layers: Layers,
    pub scoring: Scoring,
    pub signal: Signal,
    pub judge: JudgeRules,
    pub verdict: Verdict,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelMode {
    Separate,
    Mix,
}

impl ChannelMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Mix => "mix",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Question,
    Answer,
    Speaker,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Target {
    All,
    Answer,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channels {
    pub mode: ChannelMode,
    left: Role,
    right: Role,
    target: Target,
}

impl Channels {
    pub fn role(&self, channel: Option<usize>) -> Role {
        match channel {
            Some(0) => self.left,
            Some(1) => self.right,
            _ => Role::Speaker,
        }
    }

    pub fn question_channel(&self) -> Option<usize> {
        [self.left, self.right]
            .iter()
            .position(|role| *role == Role::Question)
    }

    pub fn speaker(&self, channel: Option<usize>) -> &'static str {
        match (self.role(channel), channel) {
            (Role::Question, _) => "Question",
            (Role::Answer, _) => "Answer",
            (_, Some(0)) => "Left",
            (_, Some(_)) => "Right",
            (_, None) => "Mixed audio",
        }
    }

    pub fn evaluates(&self, channel: Option<usize>) -> bool {
        channel.is_none()
            || matches!(self.target, Target::All)
            || self.role(channel) == Role::Answer
    }
}

#[derive(PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentationMode {
    QuestionAnswer,
    Utterance,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segmentation {
    pub mode: SegmentationMode,
    pub merge_gap_sec: f64,
    pub backchannel_max_sec: f64,
    pub backchannel_acknowledgments: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layers {
    pub integrity: bool,
    pub acoustics: bool,
    pub fluency: bool,
    pub judge: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scoring {
    pub integrity_weight: f64,
    pub acoustics_weight: f64,
    pub fluency_weight: f64,
    pub mean_weight: f64,
    pub defect_cap: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signal {
    pub minimum_bandwidth_hz: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgeRules {
    pub qa_relevance: bool,
    pub history_turns: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Override {
    Ignore,
    Review,
    Fail,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Verdict {
    pub pass_min: f64,
    pub review_min: f64,
    pub signal_defect: Override,
    pub unanswered_question: Override,
    pub comprehension_issue: Override,
    pub review_on_findings: bool,
}

pub struct Prompts {
    pub prosody: Prompt,
    pub qa: Option<Prompt>,
    pub grounding: Option<Prompt>,
}

pub struct LoadedProfile {
    pub config: Profile,
    pub prompts: Option<Prompts>,
}

pub struct Profiles(BTreeMap<String, LoadedProfile>);

#[derive(Serialize)]
pub struct ProfileInfo<'a> {
    id: &'a str,
    version: &'a str,
    description: &'a str,
}

impl Profiles {
    pub fn load(root: &Path) -> Result<Self> {
        let mut profiles = BTreeMap::new();
        for entry in fs::read_dir(root).context("Unable to open the profiles directory")? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let folder = entry.path();
            let config = fs::read_to_string(folder.join("profile.toml"))
                .with_context(|| format!("Unable to read {}/profile.toml", folder.display()))?;
            // Avoid printing the TOML source, which can include mistakenly supplied credentials.
            let config: Profile = toml::from_str(&config)
                .map_err(|_| anyhow::anyhow!("Invalid profile.toml in {}", folder.display()))?;
            config
                .validate(&entry.file_name().to_string_lossy())
                .with_context(|| format!("Invalid profile in {}", folder.display()))?;
            let prompts = if config.layers.judge {
                let prosody = Prompt::load(&folder.join("prosody_prompt.txt"), PROSODY_FIELDS)?;
                let (qa, grounding) = if config.judge.qa_relevance {
                    (
                        Some(Prompt::load(&folder.join("qa_prompt.txt"), QA_FIELDS)?),
                        Some(Prompt::load(
                            &folder.join("qa_grounding_prompt.txt"),
                            QA_FIELDS,
                        )?),
                    )
                } else {
                    (None, None)
                };
                Some(Prompts {
                    prosody,
                    qa,
                    grounding,
                })
            } else {
                None
            };
            profiles.insert(config.id.clone(), LoadedProfile { config, prompts });
        }
        ensure!(
            profiles.contains_key(DEFAULT_ID),
            "Missing the voice_agent_qa profile"
        );
        Ok(Self(profiles))
    }

    pub fn get(&self, id: &str) -> Option<&LoadedProfile> {
        self.0.get(id)
    }

    pub fn list(&self) -> impl Iterator<Item = ProfileInfo<'_>> {
        self.0.values().map(|p| ProfileInfo {
            id: &p.config.id,
            version: &p.config.version,
            description: &p.config.description,
        })
    }
}

impl Profile {
    fn validate(&self, directory: &str) -> Result<()> {
        ensure!(
            self.id == directory
                && !self.id.is_empty()
                && self.id.len() <= 64
                && self
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "Profile ID must match its directory and use lowercase letters, digits, or underscores"
        );
        ensure!(
            !self.version.trim().is_empty() && !self.description.trim().is_empty(),
            "Profile version and description are required"
        );
        if self.segmentation.mode == SegmentationMode::QuestionAnswer {
            ensure!(
                matches!(
                    (self.channels.left, self.channels.right),
                    (Role::Question, Role::Answer) | (Role::Answer, Role::Question)
                ),
                "Question-answer segmentation needs one channel of each role"
            );
        }
        ensure!(
            matches!(self.channels.target, Target::All)
                || [self.channels.left, self.channels.right].contains(&Role::Answer),
            "An answer target needs an answer channel"
        );
        ensure!(
            (0.0..=300.0).contains(&self.segmentation.merge_gap_sec)
                && (0.0..=300.0).contains(&self.segmentation.backchannel_max_sec),
            "Invalid segmentation durations"
        );
        for weight in [
            self.scoring.integrity_weight,
            self.scoring.acoustics_weight,
            self.scoring.fluency_weight,
            self.scoring.mean_weight,
        ] {
            ensure!(
                (0.0..=1.0).contains(&weight),
                "Scoring weights must be between 0 and 1"
            );
        }
        ensure!(
            self.layers.integrity
                || self.layers.acoustics
                || self.layers.fluency
                || self.layers.judge,
            "At least one layer must be enabled"
        );
        ensure!(
            (0.0..=100.0).contains(&self.scoring.defect_cap)
                && (0.0..=100.0).contains(&self.verdict.pass_min)
                && (0.0..=self.verdict.pass_min).contains(&self.verdict.review_min),
            "Invalid score cap or verdict thresholds"
        );
        ensure!(
            (0.0..=48_000.0).contains(&self.signal.minimum_bandwidth_hz),
            "Invalid minimum bandwidth"
        );
        ensure!(
            self.judge.history_turns <= 10,
            "History is limited to ten utterances"
        );
        Ok(())
    }
}

static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{\{([^{}]*)\}\}").unwrap());

pub struct Prompt(String);

impl Prompt {
    fn load(path: &Path, allowed: &[&str]) -> Result<Self> {
        let source = fs::read_to_string(path)
            .with_context(|| format!("Unable to read {}", path.display()))?;
        Self::parse(source, allowed).with_context(|| format!("Invalid prompt {}", path.display()))
    }

    fn parse(source: String, allowed: &[&str]) -> Result<Self> {
        ensure!(!source.trim().is_empty(), "Empty prompt");
        ensure!(
            PLACEHOLDER
                .captures_iter(&source)
                .all(|m| allowed.contains(&m[1].trim())),
            "Unknown prompt placeholder"
        );
        let remaining = PLACEHOLDER.replace_all(&source, "");
        ensure!(
            !remaining.contains("{{") && !remaining.contains("}}"),
            "Malformed prompt placeholder"
        );
        Ok(Self(source))
    }

    pub fn render(&self, values: &[(&str, &str)]) -> String {
        PLACEHOLDER
            .replace_all(&self.0, |m: &regex::Captures<'_>| {
                values
                    .iter()
                    .find(|(name, _)| *name == m[1].trim())
                    .map(|(_, value)| *value)
                    .expect("All profile placeholders have a runtime value")
            })
            .into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_profile_and_its_templates() -> Result<()> {
        let profiles = Profiles::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("profiles"))?;
        let profile = profiles.get(DEFAULT_ID).unwrap();
        assert_eq!(profile.config.version, "1.0.0");
        assert_eq!(profile.config.channels.question_channel(), Some(0));
        assert!(profile.config.channels.evaluates(Some(1)));
        assert!(profile.prompts.as_ref().unwrap().qa.is_some());
        assert_eq!(profiles.list().next().unwrap().id, DEFAULT_ID);
        Ok(())
    }

    #[test]
    fn rejects_profile_with_startup_fields() {
        let bundled = include_str!("../profiles/voice_agent_qa/profile.toml");
        let invalid = format!("judge_url = \"http://host\"\n{bundled}");
        assert!(toml::from_str::<Profile>(&invalid).is_err());
    }

    #[test]
    fn renders_placeholders_without_reinterpreting_transcript() -> Result<()> {
        let prompt = Prompt::parse("{{ transcript }} {{wpm}}".into(), PROSODY_FIELDS)?;
        assert_eq!(
            prompt.render(&[("transcript", "{{wpm}}"), ("wpm", "150")]),
            "{{wpm}} 150"
        );
        assert!(Prompt::parse("{{not_a_field}}".into(), PROSODY_FIELDS).is_err());
        assert!(Prompt::parse("{{transcript".into(), PROSODY_FIELDS).is_err());
        Ok(())
    }
}
