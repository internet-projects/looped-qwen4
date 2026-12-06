"""Looped (recurrent-depth) inference for Qwen4-35B-A3B: MLX builds in Python, GGUF builds via patched llama.cpp."""
__version__ = "0.2.1"

try:  # MLX is optional: the GGUF tools need only numpy + gguf
    from .loop import LoopSidecar, enable_loop, loop_settings, set_loopcd_active  # noqa: F401
except ImportError:  # pragma: no cover
    pass
