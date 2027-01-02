# Looped Qwen4-35B-A3B on GGUF (llama.cpp)

> **Status (7 Dec 2026): experimental.** After independent re-tests of v1.0, Jason Titus retrained the loop adapter
> as v2.2, which the loop file now carries (revision `bdabe89e`). In his controlled re-test, 3 passes tie plain Qwen4 overall
> (82.6% vs 82.0%). On planning and bug fixing they use about half the thinking tokens; on open-ended math and
> competition coding they save almost nothing and take about 1.8x the time. He suggests 3 passes for agent, tool and
> bug-fix work and plain Qwen4 (`--passes 1`) for olympiad math and competition code. Details: his
> [v2.2 scorecard](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B).
> Default: 3 passes, LoopCD off, as in Jason's v2.2 re-test.

Run any Qwen4-35B-A3B GGUF (ours or any other publisher's) with 2 or 3 passes through its core layers.
No Python needed. The loop is Jason Titus's work (MIT,
[sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)); the loop file is his weights converted to GGUF,
also at [netprojects/Looped-Qwen4](https://huggingface.co/netprojects/Looped-Qwen4).

## What you need

- **Our patched llama.cpp.** Stock llama.cpp cannot run the loop. Download the zip for your machine from the
  [latest release](https://github.com/internet-projects/looped-qwen4/releases/latest). These links always give the newest one:
  - **Windows:** [NVIDIA](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-win-x64-cuda12.zip) · [AMD or Intel](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-win-x64-vulkan.zip) · [no graphics card](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-win-x64-cpu.zip)
  - **Mac (Apple Silicon):** [download](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-macos-arm64-metal.zip)
  - **Linux:** [NVIDIA](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-linux-x64-cuda12.zip) · [AMD or Intel](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-linux-x64-vulkan.zip) · [no graphics card](https://github.com/internet-projects/looped-qwen4/releases/latest/download/looped-qwen4-llama-linux-x64-cpu.zip)
- **The loop file** `looped-qwen4-loop.gguf` (94 MB). It is inside every zip, and at [netprojects/Looped-Qwen4](https://huggingface.co/netprojects/Looped-Qwen4).
- **A Qwen4-35B-A3B GGUF.** We suggest ours, [`netprojects/Qwen4-35B-A3B-GGUF`](https://huggingface.co/netprojects/Qwen4-35B-A3B-GGUF)
  (`Q4_K_XL` by default; `IQ2_M`, `Q2_K_XL`, `IQ3_XXS`, `Q3_K_XL`, `Q4_K_M`, `Q5_K_XL`, `Q6_K_XL`, `Q8_0` too;
  `Q2_K_XL` and `Q3_K_XL` load the `LayerFit-` files, or the earlier ones if you already have them).
  Any other publisher's Qwen4-35B-A3B GGUF works as well, unchanged; it keeps working in LM Studio, Ollama
  and stock llama.cpp.

## Run

```bash
# downloads our Q4_K_XL on first run
llama-server -hf netprojects/Qwen4-35B-A3B-GGUF:Q4_K_XL --loop-file looped-qwen4-loop.gguf --loop 3 --jinja

# or a GGUF you already have
llama-server -m Qwen4-35B-A3B-Q4_K_XL.gguf --loop-file looped-qwen4-loop.gguf --loop 3 --jinja
```

| Flag | Meaning |
| --- | --- |
| `--loop 1` | plain model (same output as without the loop file) |
| `--loop 2` | lighter loop |
| `--loop 3` | deepest loop (default when `--loop-file` is given) |
| `--loop-cd W` | LoopCD strength (default 0 = off, as in the v2.2 re-test) |
| `--loop-file F` | the loop file (same as `--shard F`) |

Everything else is normal `llama-server` (OpenAI-compatible API, `--parallel`, prompt cache, chat apps).
The log shows `qwen4exp loop: N passes over layers [12, 28) ...` when the loop is on.

## Notes

- The pass count is set when the server starts. Run two servers to offer 2 and 3 passes side by side.
- MTP drafting does not work together with 2 or 3 passes (GGUFs with the MTP block still load). It works with `--loop 1`.
- LoopCD applies to every token here (on MLX only while thinking).
- Speed: each extra pass re-runs 16 of the 40 layers. Expect roughly 70% of plain decode speed at 2 passes
  and 55% at 3. Measured on an M5 Max (Metal, our Q4_K_XL): 88 / 64 / 50 tok/s decode at 1 / 2 / 3 passes.
- Build it yourself: `git apply qwen4exp-loop.patch` on llama.cpp `4066b9d`, then build as usual
  (Metal, CUDA, Vulkan or CPU).

## Troubleshooting

- **The server stops while loading when you run it without `--loop-file`:** builds before `llama-4066b9d-loop6` did this with
  GGUFs that carry the MTP block (most Qwen4-35B-A3B files). Fixed in release `llama-4066b9d-loop6`. On an older build, add
  `--loop-file looped-qwen4-loop.gguf --loop 1` for the plain model.
- **"HTTPS is not supported" with `-hf`:** builds before `llama-4066b9d-loop6` could not download models. Update, or download
  the GGUF yourself and use `-m`.
- **Out of graphics memory:** leave out `-ngl`; llama-server then puts on the card what fits and keeps the rest in RAM.
- **A repeated token (`!!!!`) with `--loop 2` or `--loop 3`:** builds before `llama-4066b9d-loop4` did this when the
  experts sit in system memory (`--fit`, `--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib`) and the prompt is 32 tokens or longer.
  Fixed in release `llama-4066b9d-loop4`. On an older build, add `--no-op-offload` (slower prompt processing).
  The tool from 0.2.2 on updates itself; on an older version, update it once:
  `pip install -U "looped-qwen4-mlx[gguf] @ git+https://github.com/internet-projects/looped-qwen4"`.

## Credits

Loop method and loop weights: Jason Titus (`jasontitus/loopedqwen`, `sliderforthewin/Looped-Qwen4-35B-A3B`
@ `bdabe89e` (v2.2), MIT). The loop file is his 2- and 3-pass weights converted to GGUF, values unchanged
(rebuild it with `looped-qwen4 gguf-make-loop`). llama.cpp: MIT.
