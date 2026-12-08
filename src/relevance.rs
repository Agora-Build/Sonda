use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{audio::round, turns::Turn};

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AnswerCoverage {
    Yes,
    Partial,
    No,
    #[serde(rename = "n/a")]
    NotApplicable,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Issue {
    None,
    MisheardWord,
    MissedIntent,
    OffTopic,
    IncompleteAnswer,
}

#[derive(Serialize)]
pub struct Relevance {
    pub answers_question: AnswerCoverage,
    pub misheard_or_misunderstood: bool,
    pub relevance_issue_type: Issue,
    pub relevance_evidence: String,
}

impl Relevance {
    pub fn not_applicable() -> Self {
        Self {
            answers_question: AnswerCoverage::NotApplicable,
            misheard_or_misunderstood: false,
            relevance_issue_type: Issue::None,
            relevance_evidence: String::new(),
        }
    }

    pub fn requires_review(&self) -> bool {
        self.misheard_or_misunderstood || self.answers_question == AnswerCoverage::No
    }

    pub fn has_issue(&self) -> bool {
        self.requires_review()
            || self.answers_question == AnswerCoverage::Partial
            || self.relevance_issue_type != Issue::None
    }

    pub fn score(&self) -> Option<u8> {
        match self.answers_question {
            AnswerCoverage::Yes if self.misheard_or_misunderstood => Some(50),
            AnswerCoverage::Yes => Some(100),
            AnswerCoverage::Partial => Some(50),
            AnswerCoverage::No => Some(0),
            AnswerCoverage::NotApplicable => None,
        }
    }
}

pub fn summary(turns: &[Turn]) -> Value {
    let scored = turns.iter().filter_map(|t| t.qa_relevance_score);
    let (total, count) = scored.fold((0u64, 0usize), |(total, count), score| {
        (total + u64::from(score), count + 1)
    });
    json!({
        "score": (count > 0).then(|| round(total as f64 / count as f64, 2)),
        "eligible_turns": turns.iter().filter(|t| t.has_qa_transcript()).count(),
        "assessed_turns": turns.iter().filter(|t| t.qa_relevance.is_some()).count(),
        "scored_turns": count,
        "flagged_turns": turns.iter().filter(|t| t.qa_relevance_flagged).count(),
    })
}
