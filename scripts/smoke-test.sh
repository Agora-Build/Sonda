#!/usr/bin/env bash
set -euo pipefail

base=${SONDA_URL:-http://127.0.0.1:8765}
wait_seconds=${SONDA_TEST_TIMEOUT:-180}
scratch=$(mktemp -d)
cleanup() {
  local file
  for file in "$scratch"/*.wav; do
    if [[ -e "$file" ]]; then unlink "$file"; fi
  done
  rmdir "$scratch"
}
trap cleanup EXIT

evaluate() {
  local file=$1
  local result status job id deadline
  job=$(curl -fsS -F "file=@$file" "$base/v1/evaluations?profile=voice_agent_qa")
  id=$(jq -er '.result_url' <<<"$job")
  deadline=$((SECONDS + wait_seconds))
  while (( SECONDS < deadline )); do
    result=$(curl -fsS "$base$id")
    status=$(jq -er '.status' <<<"$result")
    case "$status" in
      completed|rejected|failed) printf '%s\n' "$result"; return ;;
      queued|running) sleep 1 ;;
      *) printf 'Unknown job status %s\n' "$status" >&2; return 1 ;;
    esac
  done
  printf 'Timed out waiting for %s\n' "$base$id" >&2
  return 1
}

curl -fsS "$base/health" | jq -e '.status == "ok" and .service == "sonda"' >/dev/null
curl -fsS "$base/openapi.json" | jq -e '.paths["/v1/evaluations"].post' >/dev/null
curl -fsS "$base/v1/profiles" | jq -e '.profiles[] | select(.id == "voice_agent_qa" and .version != "")' >/dev/null
[[ $(curl -sS -o /dev/null -w '%{http_code}' "$base/v1/evaluations/does-not-exist") == 404 ]]

printf 'Invalid audio fixture\n' >"$scratch/invalid.wav"
evaluate "$scratch/invalid.wav" | jq -e '.status == "rejected" and .error.code == "invalid_audio"' >/dev/null

for frames in 4800000 4800001; do
  ffmpeg -nostdin -v error -f lavfi -i 'anullsrc=r=16000:cl=mono' \
    -af "atrim=end_sample=$frames" -c:a pcm_s16le "$scratch/$frames.wav"
done
evaluate "$scratch/4800000.wav" |
  jq -e '.status == "completed" and .report.audio.duration_s == 300' >/dev/null
evaluate "$scratch/4800001.wav" |
  jq -e '.status == "rejected" and .error.code == "duration_exceeded"' >/dev/null
printf 'API and 300-second boundary checks passed.\n'

if [[ ${1:-} == --conversation ]]; then
  # Two exchanges surround a question with no answer, on dedicated tracks.
  ffmpeg -nostdin -v error \
    -f lavfi -i 'flite=text=What color is the sky:voice=slt' \
    -f lavfi -i 'flite=text=The sky is usually blue:voice=kal' \
    -f lavfi -i 'flite=text=What day is it today:voice=slt' \
    -f lavfi -i 'flite=text=What is three plus three:voice=slt' \
    -f lavfi -i 'flite=text=The answer is six:voice=kal' \
    -filter_complex '[0:a]adelay=400[a1];[2:a]adelay=6500[a2];[3:a]adelay=10000[a3];[1:a]adelay=3200[b1];[4:a]adelay=13200[b2];[a1][a2][a3]amix=inputs=3:normalize=0,apad=whole_dur=17[a];[b1][b2]amix=inputs=2:normalize=0,apad=whole_dur=17[b];[a][b]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR[out]' \
    -map '[out]' -ar 16000 -c:a pcm_s16le "$scratch/conversation.wav"
  result=$(evaluate "$scratch/conversation.wav")
  if ! jq -e '
    .status == "completed" and (.report.turns | length) == 2 and
    (.report.skipped_turns | length) == 1 and
    .report.skipped_turns[0].reason == "unanswered_question" and
    (.report.skipped_turns[0].text | test("day"; "i")) and
    .report.decision == "review" and .report.profile_id == "voice_agent_qa" and
    ([.report.turns[].question.score] | all(. == null)) and
    ([.report.turns[].answer.score] | all(type == "number"))
  ' <<<"$result" >/dev/null; then
    jq '{status, error, skipped_turns: .report.skipped_turns,
      turns: [.report.turns[]? | {turn_id, prompt_text, response_text, question, answer}]}' <<<"$result" >&2
    exit 1
  fi
  printf 'Unanswered-question conversation check passed.\n'
elif [[ $# -gt 0 ]]; then
  evaluate "$1" | jq -e '
    select(.status == "completed") | .report |
    {profile_id, profile_version, decision, layer4_status, score: .overall.score, turns: (.turns | length), skipped_turns, speech_devices,
      layer_status: (.layers | map_values(.status))}
  '
fi
