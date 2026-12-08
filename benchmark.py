"""Upload local audio and measure latency and sampled service memory."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import httpx
import psutil


MIB = 1024 ** 2


def memory(api_pid, judge_pid):
    rss = 0
    families = {}
    for pid in {value for value in (api_pid, judge_pid) if value}:
        families[pid] = {pid}
        try:
            process = psutil.Process(pid)
            children = [process, *process.children(recursive=True)]
            families[pid].update(child.pid for child in children)
            for child in children:
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    gpu, judge, api = None, None, None
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=2,
        )
        gpu = int(query.stdout.splitlines()[0].strip())
        if families:
            query = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=2,
            )
            by_pid = {}
            for line in query.stdout.splitlines():
                pid, used = line.split(",", 1)
                by_pid[int(pid)] = by_pid.get(int(pid), 0) + int(used)
            judge = sum(by_pid.get(pid, 0) for pid in families[judge_pid]) if judge_pid else None
            api = sum(by_pid.get(pid, 0) for pid in families[api_pid]) if api_pid else None
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        pass
    return rss / MIB, gpu, judge, api


def run(client, path, args, output):
    baseline = memory(args.api_pid, args.judge_pid)
    peak = list(baseline)
    started = time.monotonic()
    with path.open("rb") as source:
        response = client.post("/v1/evaluations", params={"profile": args.profile}, files={"file": (path.name, source, "audio/wav")},
                               data={"context": args.context, **({"channel_mode": args.channels} if args.channels else {})})
    response.raise_for_status()
    job = response.json()
    print(f"{path.name}: {job['id']}", flush=True)
    while time.monotonic() - started < args.timeout:
        response = client.get(job["result_url"])
        response.raise_for_status()
        result = response.json()
        for index, value in enumerate(memory(args.api_pid, args.judge_pid)):
            if value is not None:
                peak[index] = max(value, peak[index]) if peak[index] is not None else value
        if result["status"] not in ("queued", "running"):
            break
        time.sleep(.4)
    else:
        raise TimeoutError(f"Evaluation {job['id']} exceeded the benchmark timeout.")

    result["benchmark"] = {
        "wall_seconds": round(time.monotonic() - started, 2),
        "baseline_service_rss_mib": round(baseline[0], 1),
        "sampled_peak_service_rss_mib": round(peak[0], 1),
        "baseline_total_gpu_mib": baseline[1], "sampled_peak_total_gpu_mib": peak[1],
        "baseline_judge_gpu_mib": baseline[2], "sampled_peak_judge_gpu_mib": peak[2],
        "baseline_api_gpu_mib": baseline[3], "sampled_peak_api_gpu_mib": peak[3],
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n")
    report = result.get("report", {})
    print(json.dumps({
        "report_file": str(output), "job_status": result["status"],
        "profile_id": report.get("profile_id"), "profile_version": report.get("profile_version"),
        "layer4_status": report.get("layer4_status"),
        "audio": report.get("audio"), "decision": report.get("decision"),
        "layers": {layer: data["status"] for layer, data in report.get("layers", {}).items()},
        **result["benchmark"],
    }), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--profile", default="voice_agent_qa")
    parser.add_argument("--channels", choices=("mix", "separate"))
    parser.add_argument("--context", default="")
    parser.add_argument("--api-pid", type=int, required=True)
    parser.add_argument("--judge-pid", type=int)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, default=Path(".sonda/benchmarks"))
    parser.add_argument("--five-minute", action="store_true")
    parser.add_argument("--require-all-layers", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [(args.audio, args.output / (args.audio.stem + ".json"))]
    if args.five_minute:
        long_audio = args.output / "five-minute.wav"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-stream_loop", "-1",
             "-i", str(args.audio), "-t", "300", "-map", "0:a:0", "-c:a", "pcm_f32le", str(long_audio)],
            check=True,
        )
        paths.append((long_audio, args.output / "five-minute.json"))
    with httpx.Client(base_url=args.url, timeout=60, trust_env=False) as client:
        for path, output in paths:
            result = run(client, path, args, output)
            if result["status"] != "completed":
                raise SystemExit(f"Evaluation did not complete: {output}")
            if args.require_all_layers and any(
                layer["status"] != "ok" for layer in result["report"]["layers"].values()
            ):
                raise SystemExit(f"At least one evaluation layer is unavailable: {output}")


if __name__ == "__main__":
    main()
