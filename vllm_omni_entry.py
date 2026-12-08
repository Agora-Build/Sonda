"""Serve audio-only Omni with the installed vLLM runtime."""

from importlib.metadata import version


if version("vllm") == "0.11.0":
    from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerProcessingInfo

    original = Qwen2_5OmniThinkerProcessingInfo.get_mm_max_tokens_per_item

    def max_tokens_with_audio(self, seq_len, mm_counts):
        # vLLM 0.11.0 inherits a vision-only token estimate. Use its processor
        # profiling path so the scheduler reserves encoder cache for audio.
        if mm_counts.get("audio") and not (mm_counts.get("image") or mm_counts.get("video")):
            return None
        return original(self, seq_len, mm_counts)

    Qwen2_5OmniThinkerProcessingInfo.get_mm_max_tokens_per_item = max_tokens_with_audio


if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    main()
