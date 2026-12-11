# Calling the Sonda API

The local API listens on `http://127.0.0.1:8765` by default. It accepts mono or stereo audio that FFmpeg can decode, up to and including 300 seconds, at sample rates up to 96 kHz. The upload limit is 256 MiB. Use `GET /health` to check the service. Interactive API documentation is at `http://127.0.0.1:8765/docs`.

## Discover profiles

`GET /v1/profiles` returns a `profiles` array. Each entry contains `id`, `version`, and `description`. Use the ID as the upload query parameter. The completed report records the profile version loaded by the worker when it evaluates the job.

## Upload and retrieve a report

Send `POST /v1/evaluations?profile=voice_agent_qa` as `multipart/form-data`. The query parameter defaults to `voice_agent_qa`. Discover IDs and versions with `GET /v1/profiles`. An unknown profile returns HTTP 422. The required form field is `file`. The service returns HTTP 202 and a job ID. Poll the returned `result_url`, which is relative to the API base URL.

| Optional form field | Default | Values |
| --- | --- | --- |
| `channel_mode` | The selected profile's channel mode | `separate` applies the profile's stereo roles. `mix` combines stereo into one speech stream. |
| `profile` | The selected profile's bandwidth threshold | Legacy bandwidth override, either `wideband` (3400 Hz) or `telephone` (2350 Hz). Select the scenario with the query parameter. |
| `language` | Automatic detection | Whisper language code such as `en` |
| `context` | Empty | Up to 1,500 characters of context for the audio judge |

### curl

Run these commands from the workspace root. Set `SONDA_AUDIO` to your local recording. The default filename refers to the separately supplied benchmark recording. The examples use `jq` to read the returned JSON.

```bash
base_url="${SONDA_URL:-http://127.0.0.1:8765}"
audio_file="${SONDA_AUDIO:-recording_1_20261208_035057_888807.wav}"

curl -fsS "$base_url/health"
curl -fsS "$base_url/v1/profiles"
job=$(curl -fsS -F "file=@${audio_file}" \
  "$base_url/v1/evaluations?profile=voice_agent_qa")
result_url="$base_url$(printf '%s' "$job" | jq -er '.result_url')"
printf '%s\n' "$job"
```

Fetch the current status with the `result_url` from that shell. Repeat while `status` is `queued` or `running`.

```bash
curl -fsS "$result_url" | jq '{id, status, decision: .report.decision, error}'
```

Once the job reaches `completed`, this query shows the recording score and the question and answer scores for each turn.

```bash
curl -fsS "$result_url" | jq '.report | {
  schema_version, profile_id, profile_version, layer4_status,
  decision,
  overall: .overall.score,
  qa_relevance_score: .overall.qa_relevance_score,
  turns: [.turns[] | {
    turn_id, prompt_text, response_text,
    question_score: .question.score,
    answer_score: .answer.score,
    qa_relevance_score,
    qa_relevance
  }]
}'
```

### Python polling example

Run this client example in a Python environment with `httpx`. The Rust service runs independently of this client. Set `SONDA_URL` or `SONDA_AUDIO` to override the local URL or sample file.

```python
import json
import os
import time
from pathlib import Path

import httpx

base_url = os.getenv("SONDA_URL", "http://127.0.0.1:8765")
audio = Path(os.getenv("SONDA_AUDIO", "recording_1_20261208_035057_888807.wav"))

with httpx.Client(base_url=base_url, timeout=30) as client:
    with audio.open("rb") as source:
        upload = client.post(
            "/v1/evaluations",
            files={"file": (audio.name, source)},
            params={"profile": "voice_agent_qa"},
        )
    upload.raise_for_status()
    result_url = upload.json()["result_url"]

    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        response = client.get(result_url)
        response.raise_for_status()
        job = response.json()
        if job["status"] == "completed":
            print(json.dumps(job["report"], indent=2))
            break
        if job["status"] in {"rejected", "failed"}:
            raise RuntimeError(f"{job['error']['code']}: {job['error']['message']}")
        time.sleep(2)
    else:
        raise TimeoutError(f"Job is still available at {base_url}{result_url}")
```

## Read the result

`GET /v1/evaluations/{id}` returns HTTP 200 for a known job. A `completed` job contains `report`. A `rejected` or `failed` job contains an `error` with a `code` and `message`. An upload longer than 300 seconds is accepted for processing and later returns `rejected` with code `duration_exceeded`. A queued job can return `failed` with code `profile_unavailable` if its selected profile no longer loads after a restart. An oversized upload returns HTTP 413 at submission. An unknown job ID returns HTTP 404.

The report's `decision` describes evaluation quality and coverage. A completed job can have a decision of `pass`, `review`, `fail`, or `incomplete`.

| Report field | Use |
| --- | --- |
| `schema_version` | Response schema version |
| `profile_id`, `profile_version` | Scenario and version used for this evaluation |
| `layer4_status` | Judge status, including `skipped` when no URL is configured or the profile disables the judge |
| `audio.evaluated_channels` | Zero-based source channel indices covered by the evaluation |
| `overall.score` | Recording-wide score out of 100 |
| `overall.qa_relevance_score`, `overall.qa_relevance` | Mean Q&A relevance and assessed, scored, eligible, and flagged exchange counts |
| `overall.speakers` | Per-speaker scores and perspective summaries |
| `overall.perspectives` | Recording-wide scores and coverage for fluency, naturalness, emotion, speed, and voice-content fit |
| `turns[].question`, `turns[].answer` | Side-specific `score`, `perspectives`, and `voiced_wpm` |
| `turns[].qa_relevance_score`, `turns[].qa_relevance_flagged`, `turns[].qa_relevance` | Paired-answer score, review flag, and checklist evidence |
| `skipped_turns` | Unanswered questions with transcripts, timestamps, and skip reasons |
| `utterances`, `findings` | Source timestamps, transcripts, and diagnostic evidence |
| `layers.prosody` | Audio judge status and checklist evidence |

These fields describe report schema `4.0`. The default profile uses the left channel as Question context and evaluates the right Answer channel, so `audio.evaluated_channels` is `[1]` and Question scores are `null`. Mono and mixed audio have a null `question` entry and one evaluated stream.

An unanswered question appears in `skipped_turns` and produces a review finding under `voice_agent_qa`. The remaining exchanges continue through scoring.

### Layer 4 status

`layer4_status` mirrors `layers.prosody.status`.

| Status | Meaning |
| --- | --- |
| `ok` | The requested judge assessments completed. Individual ratings can still be `null`. |
| `skipped` | An intentional skip. `layers.prosody.reason` is `profile_disabled` or `judge_url_not_configured`. |
| `insufficient_speech` | The judge was configured and the profile selected no eligible utterances. |
| `partial` | Some judge assessments completed and others failed. |
| `unavailable` | No requested judge assessment completed. |

An intentional skip leaves judge-dependent scores `null` while Layers 1-3 can still produce a verdict. For failed assessments, inspect `layers.prosody.measurements.unrated_excerpts` when present.

### Q&A relevance

The per-turn Q&A checklist uses a separate Qwen request to compare paired transcripts. `answers_question` is `yes`, `partial`, `no`, or `n/a`. `relevance_issue_type` is `none`, `misheard_word`, `missed_intent`, `off_topic`, or `incomplete_answer`. `relevance_evidence` explains the issue when present and is empty for an answer with no issue. Up to three preceding transcripts with speaker labels inform both judge requests and appear in `layers.prosody.measurements.excerpts[].recent_history`.

The relevance scores for `yes`, `partial`, and `no` are 100, 50, and 0. `misheard_or_misunderstood: true` caps the relevance score at 50. `n/a` and unavailable evaluations yield `null`. The overall relevance score averages the scored exchanges. Inspect findings with `layer == "qa_relevance"` for timestamped comprehension issues. A turn flagged for misunderstanding or a `no` answer raises the recording verdict to at least `review`.

## Batch UTMOS for Vox

`POST /v1/acoustics/utmos/batch` returns a result in the HTTP response. Send one recording in the multipart `file` field and a JSON object in the `manifest` field. Vox can keep its own queue and retry policy.

```sh
curl -fsS http://127.0.0.1:8765/v1/acoustics/utmos/batch \
  -F 'file=@recording_1_20261208_035057_888807.wav' \
  -F 'manifest={"agent_channel":1,"turns":[{"turn_id":"turn-1","speech_spans":[{"start_s":21.026,"end_s":25.758}]}]}'
```

`agent_channel` is the zero-based channel index in the original recording. Provide each aeval turn ID as a JSON string or signed 64-bit integer. Response keys are strings. Spans are seconds from the start of the recording, with an inclusive start and exclusive end. Sonda scores the supplied spans on the agent channel and merges touching or overlapping spans within each turn. Use an empty `speech_spans` array when a turn has no agent speech.

The response includes `schema_version`, `model`, `device`, `duration_s`, and `agent_channel`. The `turns` object maps each ID to `status`, raw `utmos`, `mean`, `p10`, `naturalness_score` on a 0–100 scale, and `window_count`. The UTMOS aggregate combines 65% mean and 35% P10 across that turn's windows. Turns with status `no_speech` have null scores. The endpoint runs UTMOS only, using the supplied spans in place of turn detection, ASR, and the full evaluation pipeline.

The recording uses the same 300-second and 256 MiB limits as full evaluations. The manifest is limited to 256 KiB and 512 acoustic windows. Invalid inputs return HTTP 422, oversized inputs return 413, and a busy batch slot returns 503 for the caller to retry.

## Judge Startup

Judge configuration applies to the whole API process. Supply a URL at startup when an external Qwen-Omni endpoint is ready.

```sh
# Layers 1-3 only
./scripts/local-dev-run.sh --judge-url=

# Without authentication
./scripts/local-dev-run.sh --judge-url http://127.0.0.1:8766/v1 --judge-api-key=

# With authentication, inject SONDA_JUDGE_API_KEY in the service environment
SONDA_JUDGE_URL=https://judge.example/v1 ./scripts/local-dev-run.sh
```

Set `--judge-model` or `SONDA_JUDGE_MODEL` to override the served name. CLI flags take precedence over their `SONDA_JUDGE_*` environment variables. Sonda attaches the Bearer token only to configured judge requests. Profiles and upload requests supply evaluation rules and context.
