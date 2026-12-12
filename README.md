# Sonda

Sonda is a Rust service for speech and conversation evaluation. It runs signal integrity, acoustic, and fluency checks locally and can use an external Qwen-Omni judge for prosody and comprehension. It also scores supplied speech spans with UTMOS in a single batch request. See the [API guide](API.md) for supported audio, requests, and reports.

## Install

For a source build, install stable Rust, a C++ compiler, CMake, libclang, SQLite development headers, FFmpeg, and LibTorch 2.9.0 with the C++11 ABI. Download the CPU build of LibTorch for a CPU service.

```sh
mkdir -p .cache
curl -fL -o .cache/libtorch.zip \
  'https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.9.0%2Bcpu.zip'
unzip -q .cache/libtorch.zip -d .cache
```

For CUDA, use [LibTorch cu128](https://download.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.9.0%2Bcu128.zip), the CUDA toolkit, and a compatible NVIDIA driver. The default CUDA build targets compute capability 8.6.

Place the model bundle in `.cache/rust-models` or set `SONDA_MODELS` to its directory. The UTMOS batch endpoint uses only `utmos.pt`.

| File | Native model |
| --- | --- |
| `silero_vad.jit` | Silero VAD 6.2.0 |
| `squim.pt` | TorchScript export of TorchAudio SQUIM Objective |
| `utmos.pt` | TorchScript export of UTMOS22 Strong |
| `whisper-large-v3-turbo-q5_0.bin` | Quantized Whisper large-v3-turbo for whisper.cpp |

`SONDA_WHISPER_WEIGHTS` selects a compatible whisper.cpp model file.

## Launch

Start the service in local Layers 1-3 mode. The empty URL also clears an inherited judge URL.

```sh
./scripts/local-dev-run.sh --judge-url=
```

For CUDA inference, set `SONDA_CUDA=1`. Automatic speech devices can fall back to CPU while another service owns the GPU. VAD, DSP, and SQUIM run on CPU.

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

The launcher binds to `127.0.0.1:8765` and stores jobs and reports in `.sonda`. Use a separate `SONDA_DATA` directory for each instance and set `SONDA_BIND` to a free address. Sonda removes uploaded audio after it saves the result. Stored reports can contain transcripts.

### Docker Images

GitHub Actions publishes Linux amd64 images to `ghcr.io/agora-build/sonda`. Pushes to `main` update `latest` (CPU) and `latest-cuda` (CUDA 12.8, RTX 3090). Pushing a version tag such as `v3.1.0` publishes `v3.1.0` and `v3.1.0-cuda`. Both builds also publish tags keyed by the full commit SHA. Authenticate Docker to GHCR with a GitHub account that can read the package.

Mount the model bundle read-only at `/models`. Use a volume at `/data` for the job database.

```sh
docker run --rm -p 127.0.0.1:8765:8765 \
  --mount type=bind,source="$PWD/.cache/rust-models",target=/models,readonly \
  --mount type=volume,source=sonda-data,target=/data \
  ghcr.io/agora-build/sonda:latest
```

On the GPU host, install NVIDIA Container Toolkit, use `latest-cuda`, and add `--gpus all --pid=host`. The host PID namespace lets Sonda compare its own PID to the process IDs returned by `nvidia-smi` before taking the GPU. To share the coordinator's lock, mount its lock file and point `SONDA_GPU_LOCK` at that path in the container. For an external judge, pass the `SONDA_JUDGE_*` environment variables to Docker.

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

## Turn Scores

With the default profile and separated stereo, the left Question channel supplies transcripts and context. The right Answer channel drives the scores and diagnostics. Silero VAD merges same-speaker spans when the gap is under 0.8 seconds. Unmatched Answer speech stays in `utterances` with a null turn ID. Mono and mixed audio use one utterance per scoring unit. A paired turn's response gap measures from the question end to the first reply and can be negative. Overlap measures the intersection of the prompt and reply intervals.

An utterance shorter than 1.5 seconds is a backchannel if its transcript is empty or matches a short acknowledgment such as "uh-huh" or "okay". Backchannels are retained in `utterances` and excluded from pairing. A scored utterance combines acoustics (50%), fluency (30%), and clipping and dropout measurements (20%). SQUIM estimates STOI, PESQ, and SI-SDR. UTMOS estimates speech naturalness. Utterances over 15 seconds use 8-second acoustic windows and combine the mean (65%) and 10th percentile (35%).

Each exchange score is the duration-weighted mean of its scored utterances. The overall score combines the duration-weighted mean (65%) and weighted P10 (35%) across exchanges. Weights include scored utterance duration only. Per-speaker scores apply the same rollup to that speaker's paired utterances. Weighted P10 is the lowest score whose cumulative duration reaches 10% of scored duration. Sustained clipping or a dropout finding caps the affected speaker and the whole recording at 60.

Fluency reflects internal pauses and ASR confidence. Naturalness normalizes the UTMOS mean and P10. Speed measures fit to the provisional range of 90 to 250 words per voiced minute and requires at least three recognized words. The judge rates emotion and voice-content fit from an audio excerpt, its transcript, pace metrics, and recent history. Strong, good, mixed, weak, and poor map to 100, 85, 65, 40, and 15.

The default thresholds are provisional. A composite below 60 or a hard Answer-channel DSP defect yields `fail`. An unanswered question, a detected misunderstanding, or a `no` answer yields at least `review`. A complete score from 60 to below 85 or an advisory finding also yields `review`. Missing required evidence can yield `incomplete`.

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
./scripts/smoke-test.sh /path/to/recording.wav
```

Use `SONDA_URL` to target another instance. The file argument submits that recording through the API and prints the score, turn count, and layer statuses.

## Benchmark

Run `benchmark.py` in a Python environment with `httpx` and `psutil`. Set `api_pid` to the PID of the running Sonda process. Use `--url` if the API is bound to a different address.

```sh
python benchmark.py /path/to/recording.wav \
  --profile voice_agent_qa --api-pid "$api_pid" --output .sonda/benchmarks
```

For an external judge on the same machine, add `--judge-pid "$judge_pid"` to sample its process memory. Add `--require-all-layers` when testing the external-judge configuration. The command exits unsuccessfully if any layer reports a status other than `ok`, including `skipped`.

## License

MIT — see [LICENSE](LICENSE).
