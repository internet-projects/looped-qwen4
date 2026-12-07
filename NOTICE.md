# Third-party work

- **Loop method and loop weights**: Jason Titus, https://github.com/jasontitus/loopedqwen and
  https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B (revision bdabe89e, v2.2), MIT. This tool downloads
  his loop files at run time; `looped-qwen4-loop.gguf` is the same weights converted to GGUF, values unchanged.
  The MLX loop follows his `MlxLoopedQwen4Adapter` (`looped_qwen_next/mlx_sidecar.py`, MIT);
  `tests/ref/his_mlx_sidecar.py` is a copy used only as a test reference.
- **llama.cpp**: https://github.com/ggml-org/llama.cpp, MIT. `llama.cpp/qwen4exp-loop.patch` changes it; the
  release zips contain llama.cpp builds with that patch and llama.cpp's LICENSE.
- **mlx-vlm** (MIT) and **oMLX**: the MLX engine loads models through their Qwen4 code.
- **Qwen4-35B-A3B**: Qwen team; check each model's own licence.
