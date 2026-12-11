# Sonda

Sonda is a Rust service that evaluates speech locally and returns a versioned JSON report. The API, job queue, DSP, turn pairing, and speech inference run in a native process. Layer 4 can use an external OpenAI-compatible Qwen-Omni judge. The API accepts decodable mono or stereo clips up to and including 300 seconds, up to 96 kHz and 256 MiB. The duration check counts decoded samples. The worker keeps the original sample rate and channels for DSP and uses 16 kHz streams for speech models.

## Install

Build with stable Rust, a C++ compiler, CMake, libclang, SQLite development headers, and LibTorch 2.9.0 with the C++11 ABI. The runtime uses FFmpeg, FFprobe, and the native LibTorch libraries. The CUDA build also requires the CUDA toolkit and a compatible driver. The installed RTX 3090 build targets compute capability 8.6.

```sh
mkdir -p .cache
curl -fL -o .cache/libtorch.zip \
  'https://download.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.9.0%2Bcu128.zip'
unzip -q .cache/libtorch.zip -d .cache
```

The provisioned model directory is `.cache/rust-models`. Set `SONDA_MODELS` to a directory with the same files.

| File | Native model |
| --- | --- |
| `silero_vad.jit` | Silero VAD 6.2.0 |
| `squim.pt` | TorchScript export of TorchAudio SQUIM Objective |
| `utmos.pt` | TorchScript export of UTMOS22 Strong |
| `whisper-large-v3-turbo-q5_0.bin` | Quantized Whisper large-v3-turbo for whisper.cpp |

Use the provisioned model bundle for additional instances. The acoustic artifacts were exported once from the previous PyTorch checkpoints. At runtime Rust loads them directly through LibTorch. `SONDA_WHISPER_WEIGHTS` selects a compatible whisper.cpp model file.

## Launch

Start the service in local Layers 1-3 mode. The empty URL also clears an inherited judge URL.

```sh
./scripts/local-dev-run.sh --judge-url=
```

For CUDA inference on this workstation, set `SONDA_CUDA=1`. Automatic speech devices can fall back to CPU while another service owns the GPU. VAD, DSP, and SQUIM run on CPU.

### External Judge

Start and manage Qwen-Omni with your coordinator or inference server. Point Sonda at its OpenAI-compatible base URL, including `/v1` where required. The endpoint must accept `input_audio`, text, and structured JSON responses on `POST /chat/completions`. The default model name is `Qwen/Qwen2.5-Omni-7B`.

Without authentication:

```sh
./scripts/local-dev-run.sh --judge-url http://127.0.0.1:8766/v1 \
  --judge-api-key= \
  --judge-model Qwen/Qwen2.5-Omni-7B
```

With authentication, inject `SONDA_JUDGE_API_KEY` into the launcher environment and start the service:

```sh
SONDA_JUDGE_URL=https://judge.example/v1 ./scripts/local-dev-run.sh
```

| Startup flag | Environment fallback |
| --- | --- |
| `--judge-url` | `SONDA_JUDGE_URL` |
| `--judge-api-key` | `SONDA_JUDGE_API_KEY` |
| `--judge-model` | `SONDA_JUDGE_MODEL` |

Each CLI flag takes precedence over its environment variable. Use `--judge-url=` to select Layers 1-3 when the environment contains a URL, or `--judge-api-key=` to clear an inherited token. Sonda attaches the Bearer header when a key is configured and logs only its authentication status. The coordinator owns the endpoint lifecycle. It can also hold the shared `SONDA_GPU_LOCK` (default `$XDG_RUNTIME_DIR/sonda-gpu.lock`) to reserve the GPU.

The launcher binds to `127.0.0.1:8765` and stores jobs under `.sonda`. Set `SONDA_BIND` and `SONDA_DATA` for an isolated instance.

### Docker Images

GitHub Actions publishes Linux amd64 images to `ghcr.io/agora-build/sonda`. Pushes to `main` update `latest` (CPU) and `latest-cuda` (CUDA 12.8, RTX 3090). Pushing a version tag such as `v3.1.0` publishes `v3.1.0` and `v3.1.0-cuda`. Both builds also publish tags keyed by the full commit SHA. Authenticate Docker to GHCR with a GitHub account that can read the package.

Mount the model bundle read-only at `/models`. For the UTMOS batch route, the bundle only needs `utmos.pt`. Use a volume at `/data` for the job database.

```sh
docker run --rm -p 127.0.0.1:8765:8765 \
  --mount type=bind,source="$PWD/.cache/rust-models",target=/models,readonly \
  --mount type=volume,source=sonda-data,target=/data \
  ghcr.io/agora-build/sonda:latest
```

On the GPU host, install NVIDIA Container Toolkit, use `latest-cuda`, and add `--gpus all --pid=host`. The host PID namespace lets Sonda compare its own PID to the process IDs returned by `nvidia-smi` before taking the GPU. To share the coordinator's lock, mount its lock file and point `SONDA_GPU_LOCK` at that path in the container. For an external judge, pass the `SONDA_JUDGE_*` environment variables to Docker.

### Upgrade From Schema 3.2

Replace `SONDA_OMNI_URL`, `SONDA_OMNI_API_KEY`, and `SONDA_OMNI_MODEL` with `SONDA_JUDGE_URL`, `SONDA_JUDGE_API_KEY`, and `SONDA_JUDGE_MODEL`, respectively. Remove `SONDA_OMNI_START_MODE` and manage vLLM through your coordinator or a separate service. Supply a judge URL explicitly to enable Layer 4 for profiles that request it.

Select the scenario with the upload query parameter `?profile=voice_agent_qa`. Existing multipart `profile=wideband` and `profile=telephone` fields still set the bandwidth threshold. Read `schema_version` when consuming stored reports. Schema `4.0` identifies the scenario with `profile_id` and `profile_version`. Its default stereo profile exposes the Question transcript with null Question scores.

## Profiles

Sonda loads `profiles/<profile_id>/` at startup. Set `SONDA_PROFILES_DIR` to use another directory containing the default `voice_agent_qa` profile and any additional profiles. Restart after editing profiles and update the version when evaluation rules or prompts change. `GET /v1/profiles` lists the loaded IDs, versions, and descriptions.

For a separate Layers 1-3 scenario, copy `profiles/voice_agent_qa/` to `profiles/voice_agent_qa_local/`. In the copy's `profile.toml`, set `id = "voice_agent_qa_local"`, update the description, and set `judge = false` in `[layers]`. Restart Sonda and submit with `?profile=voice_agent_qa_local`. This profile skips Layer 4 even when the service has a judge URL. Directory names and IDs use lowercase letters, digits, and underscores.

| Section | Settings |
| --- | --- |
| `channels` | `mode` is `separate` or `mix`. `left` and `right` are `question`, `answer`, or `speaker`. `target` is `answer` or `all`. Mono and mixed input use one evaluated stream. |
| `segmentation` | `mode` is `question_answer` or `utterance`. Set `merge_gap_sec`, `backchannel_max_sec`, and `backchannel_acknowledgments`. An empty acknowledgment list filters by duration alone. Use a zero maximum duration to disable filtering. |
| `layers` | Enable `integrity`, `acoustics`, `fluency`, and `judge` independently. Segmentation still uses VAD. |
| `scoring`, `signal` | Set component weights, the mean weight for mean/P10 rollups, the defect cap, and the minimum occupied bandwidth. Enabled positive component weights are normalized. |
| `judge` | `qa_relevance` enables the paired transcript checklist. `history_turns` sets the history length. |
| `verdict` | Set `pass_min`, `review_min`, and `review_on_findings`. `signal_defect`, `unanswered_question`, and `comprehension_issue` accept `ignore`, `review`, or `fail`. |

An enabled judge needs `prosody_prompt.txt`, with `{{speaker}}`, `{{role}}`, `{{context}}`, `{{recent_history}}`, `{{transcript}}`, and `{{wpm}}` available. With Q&A relevance enabled, also provide `qa_prompt.txt` and `qa_grounding_prompt.txt`. Those can use `{{recent_history}}`, `{{question}}`, `{{answer}}`, and `{{pair}}` (the combined question, answer, and history JSON). Endpoints, API keys, and model overrides belong in service startup configuration.

## Evaluate

See [Calling the Sonda API](API.md) for uploads, polling, and report fields.

Use a local WAV recording for the examples. The benchmark recording named here is supplied separately.

```sh
curl -fsS http://127.0.0.1:8765/v1/profiles

curl -fsS -F 'file=@recording_1_20261208_035057_888807.wav' \
  'http://127.0.0.1:8765/v1/evaluations?profile=voice_agent_qa'

curl -fsS http://127.0.0.1:8765/v1/evaluations/JOB_ID
```

The upload returns HTTP 202 and a job ID. An upload over 300 seconds returns a terminal `rejected` job with code `duration_exceeded`. All timestamps use the source clock.

Vox can submit one recording with aeval's agent channel, speech spans, and turn IDs to the [batch UTMOS endpoint](API.md#batch-utmos-for-vox). Sonda returns scores keyed by turn ID in the upload response.

### Turn scores

Schema `4.0` reports include `profile_id` and `profile_version`. With the default profile and separated stereo, the left Question channel supplies transcripts and context. The right Answer channel drives the scores and diagnostics. Silero VAD merges same-speaker spans when the gap is under 0.8 seconds. A new question supersedes an unanswered question, which stays in `utterances` and `skipped_turns` and triggers review. Unmatched Answer speech stays in `utterances` with a null turn ID. Mono and mixed audio use one utterance per scoring unit. A paired turn's response gap measures from the question end to the first reply and can be negative. Overlap measures the intersection of the prompt and reply intervals.

An utterance shorter than 1.5 seconds is a backchannel if its transcript is empty or matches a short acknowledgment such as "uh-huh" or "okay". Backchannels stay in the raw utterances with their transcript when available. Backchannels do not start or complete an exchange. Short questions and answers with recognized content can receive scores. A scored utterance combines acoustics (50%), fluency (30%), and clipping and dropout measurements (20%). SQUIM estimates STOI, PESQ, and SI-SDR. UTMOS estimates speech naturalness. Utterances over 15 seconds use full 8-second acoustic windows spread across the utterance. The acoustic score combines their mean (65%) and 10th percentile (35%). The fluency component of the composite accounts for pauses longer than 0.6 seconds, low-confidence words, and Whisper word rate.

Each exchange score is the duration-weighted mean of its scored utterances. The overall score combines the duration-weighted mean (65%) and weighted P10 (35%) across exchanges. Weights include scored utterance duration only. Per-speaker scores apply the same rollup to that speaker's paired utterances. Weighted P10 is the lowest score whose cumulative duration reaches 10% of scored duration. Sustained clipping or a dropout finding caps the affected speaker and the whole recording at 60.

Each paired turn includes separate `question` and `answer` entries. The default profile gives the Question channel null scores. The Answer entry has a composite score, voiced WPM, and five scores out of 100. Fluency reflects internal pauses and ASR confidence. Naturalness normalizes the UTMOS mean and P10. Speed measures fit to the provisional range of 90 to 250 words per voiced minute and requires at least three recognized words. Emotion assesses how natural and consistent the vocal affect sounds. Voice-content fit assesses how pitch, emphasis, and intonation support the spoken meaning.

Qwen-Omni receives the current utterance's audio, transcript, Whisper WPM, and up to three preceding speaker contributions in `recent_history`. The structured checklist includes evidence and categorical assessments for emotion and voice-content fit. Strong, good, mixed, weak, and poor map to 100, 85, 65, 40, and 15. Those assessments are advisory. An unavailable or skipped judge or an unclear assessment leaves the corresponding score null. Role scores use duration-weighted means and overall perspective scores use the 65% mean and 35% P10 rollup over rated utterances. The report includes coverage for each perspective.

For paired Q&A, a separate Qwen checklist compares the response transcript with its question and recent history. For a coverage issue, the judge can recheck which words in the reply answer the question and which requested details are missing. A complete answer followed by a topic change counts as `yes`. `qa_relevance_score` is 100 for `yes`, 50 for `partial`, and 0 for `no`. A detected misunderstanding caps the turn's relevance score at 50. `n/a` and unavailable evaluations leave the score null. The recording-wide relevance score is the arithmetic mean over scored exchanges. Q&A findings use the `qa_relevance` layer and the acoustic composite keeps its existing scoring formula.

The default thresholds are provisional. A composite below 60 or a hard Answer-channel DSP defect yields `fail`. An unanswered question, a detected misunderstanding, or a `no` answer yields at least `review`. A complete score from 60 to below 85 or an advisory finding also yields `review`. Missing required evidence can yield `incomplete`. A judge disabled by the profile or by an unset URL reports `layer4_status: "skipped"` and leaves Layers 1-3 eligible to produce a complete verdict.

Run one API process per data directory. It stores jobs and reports under `.sonda` by default. Set `SONDA_DATA` to use another directory. Uploaded audio is removed after the result is committed. The retained report contains transcript text.

## Test

Run the Rust tests with LibTorch on the native library path.

```sh
export LIBTORCH="$PWD/.cache/libtorch"
export LD_LIBRARY_PATH="$LIBTORCH/lib:/usr/local/cuda/lib64"
cargo test --locked --release
```

Use `--features cuda` with the CUDA compiler configured to test the GPU build. The smoke tests use `curl`, `jq`, and FFmpeg. The default checks cover health, invalid audio, and the exact 300-second limit. `--conversation` uses FFmpeg's `flite` filter to generate two complete exchanges with an unanswered question in between. It checks that both complete exchanges have usable Answer scores and the skipped question retains its transcript and triggers review.

```sh
./scripts/smoke-test.sh
./scripts/smoke-test.sh --conversation
./scripts/smoke-test.sh recording_1_20261208_035057_888807.wav
```

Use `SONDA_URL` to target another instance. The file argument submits that recording through the API and prints the score, turn count, and layer statuses.

## Benchmark

Run `benchmark.py` in a Python environment with `httpx` and `psutil`. Set `api_pid` to the PID of the running Sonda process. Use `--url` if the API is bound to a different address.

```sh
python benchmark.py recording_1_20261208_035057_888807.wav \
  --profile voice_agent_qa --api-pid "$api_pid" --output .sonda/benchmarks
```

For an external judge on the same machine, add `--judge-pid "$judge_pid"` to sample its process memory. Add `--require-all-layers` when testing the external-judge configuration. The command exits unsuccessfully if any layer reports a status other than `ok`, including `skipped`.

The 80.72-second stereo recording produced five scored exchanges with `voice_agent_qa` v`1.0.0`. Both runs returned `review`.

| Mode | Layer 4 | Overall | Q&A relevance | Wall time | Sampled peak service RSS | Sampled peak GPU memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Layers 1-3 | `skipped` | 94.02 | `null` | 7.06 s | 1,481.8 MiB | 1,426 MiB |
| External Qwen2.5-Omni-7B | `ok` | 93.88 | 100.00 | 88.67 s | 5,468.5 MiB | 17,526 MiB |

Whisper and UTMOS ran on CUDA in the first run and on CPU in the external-judge run. The external judge was ready before timing began. Its RSS is included in the service total, and GPU memory measures total device usage. Both JSON reports are under `.sonda/profile-benchmarks/`.
