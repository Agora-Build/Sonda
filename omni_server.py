"""Serve Qwen2.5-Omni audio input and text output on a local OpenAI-style endpoint."""

from __future__ import annotations

import base64
import binascii
import io
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
RATE = 16000
MAX_SECONDS = 15


class Omni:
    def __init__(self):
        import torch
        from transformers import (
            BitsAndBytesConfig, Qwen2_5OmniConfig, Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        path = os.environ.get("SONDA_OMNI_WEIGHTS", ".cache/qwen-omni-3b")
        self.torch = torch
        self.lock = threading.Lock()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(path, local_files_only=True)
        config = Qwen2_5OmniConfig.from_pretrained(path, local_files_only=True)
        self.model, loading = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            path, config=config.thinker_config, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", output_loading_info=True,
            device_map={"visual": "cpu", "model": 0, "lm_head": 0, "audio_tower": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_enable_fp32_cpu_offload=True,
            ),
        )
        missing = [key for key in loading["missing_keys"] if not key.startswith("visual.")]
        if missing or loading["mismatched_keys"]:
            raise RuntimeError(f"Incomplete Qwen-Omni checkpoint: {missing[:8]} {loading['mismatched_keys'][:8]}")
        self.model.eval()

    def generate(self, waveform, prompt: str, max_tokens: int) -> str:
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": "You are an audio evaluation assistant."}]},
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]},
        ]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        with self.lock, self.torch.inference_mode():
            inputs = self.processor(
                text=text, audio=[waveform], sampling_rate=RATE, return_tensors="pt", padding=True
            ).to("cuda:0", dtype=self.torch.bfloat16)
            if "input_features" not in inputs:
                raise RuntimeError("Qwen-Omni processor did not produce audio features.")
            sequence = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            return self.processor.batch_decode(
                sequence[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
            )[0]


class Completion(BaseModel):
    model: str
    messages: list[dict]
    max_tokens: int = 220


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.omni = Omni()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def complete(body: Completion):
    import numpy as np
    import soundfile as sf

    if body.model != MODEL_ID:
        raise HTTPException(404, "Model unavailable.")
    if len(body.messages) != 1 or not isinstance(body.messages[0].get("content"), list):
        raise HTTPException(422, "Send one message containing text and input_audio.")
    parts = [part for part in body.messages[0]["content"] if isinstance(part, dict)]
    prompt = "\n".join(str(part.get("text", "")) for part in parts if part.get("type") == "text")
    audio = [part.get("input_audio") for part in parts if part.get("type") == "input_audio"]
    if not (0 < len(prompt) <= 6000 and len(audio) == 1 and isinstance(audio[0], dict)):
        raise HTTPException(422, "Send one audio excerpt and a prompt of up to 6000 characters.")
    data = audio[0].get("data")
    if not isinstance(data, str) or len(data) > RATE * MAX_SECONDS * 3:
        raise HTTPException(422, "Send up to 15 seconds of mono 16-bit WAV at 16 kHz.")
    try:
        with sf.SoundFile(io.BytesIO(base64.b64decode(data, validate=True))) as source:
            if source.samplerate != RATE or source.channels != 1 or not (0 < len(source) <= RATE * MAX_SECONDS):
                raise ValueError("Unsupported audio shape.")
            waveform = source.read(dtype="float32")
            if not np.isfinite(waveform).all():
                raise ValueError("Non-finite audio.")
    except (ValueError, RuntimeError, binascii.Error) as exc:
        raise HTTPException(422, "Send up to 15 seconds of mono WAV at 16 kHz.") from exc
    output = app.state.omni.generate(waveform, prompt, min(max(body.max_tokens, 1), 320))
    return {
        "object": "chat.completion", "model": MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": output}}],
    }
