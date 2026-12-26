# looped-qwen4

> **Status (7 Dec 2026): experimental.** After independent re-tests of v1.0, Jason Titus retrained the loop adapter
> as v2.2, which this tool now uses (revision `bdabe89e`). In his controlled re-test, 3 passes tie plain Qwen4 overall
> (82.6% vs 82.0%). On planning and bug fixing they use about half the thinking tokens; on open-ended math and
> competition coding they save almost nothing and take about 1.8x the time. He suggests 3 passes for agent, tool and
> bug-fix work and plain Qwen4 (`--passes 1`) for olympiad math and competition code. Details: his
> [v2.2 scorecard](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B).
> Default: 3 passes, LoopCD off, as in Jason's v2.2 re-test.
>
> Installed before 7 Dec? Update once: `pip install -U "looped-qwen4-mlx[gguf] @ git+https://github.com/internet-projects/looped-qwen4"`
> (add `mlx` to the brackets on a Mac). From 0.2.2 on the tool updates itself.

> **The loop is Jason Titus's work.** He designed and trained the looped (recurrent-depth) adapter for
> Qwen4-35B-A3B and released it under MIT ([sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B),
> [write-up](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth), [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)).
> This project runs his loop weights on MLX and GGUF / llama.cpp; we train nothing.
> Loop files mirrored at [netprojects/Looped-Qwen4](https://huggingface.co/netprojects/Looped-Qwen4).

**Two ways in:** Mac with MLX builds -> this page (`looped-qwen4` Python tool). Any machine with GGUF builds ->
[README-gguf.md](README-gguf.md) (patched llama.cpp, no Python: `llama-server -m model.gguf --loop-file looped-qwen4-loop.gguf --loop 3`).

Run any MLX or GGUF build of Qwen4-35B-A3B with **2 or 3 passes** through its middle ("core") layers.
The base weights stay as they are; a small set of loop files (24 MB for MLX, 94 MB as one F32 GGUF file) (Jason Titus's v2.2 release,
MIT, `sliderforthewin/Looped-Qwen4-35B-A3B`, pinned revision `bdabe89e`) adds the small mixing
layers between passes. `--passes 1` is the plain model, bit for bit.

One front, two engines. The tool picks the engine from the model you give it:

- an MLX folder or Hugging Face repo runs on **MLX** (mlx-vlm or oMLX), on a Mac;
- a `.gguf` file runs on **llama.cpp**, patched with `llama.cpp/qwen4exp-loop.patch` (Mac, Linux, Windows; Metal, CUDA, Vulkan, CPU).

Ways to use it:

- **Command line**: `looped-qwen4 generate` / `looped-qwen4 chat`
- **OpenAI-compatible server**: `looped-qwen4 serve` (MLX: one request at a time; GGUF: several at once with `--parallel N`)

## Install

```bash
pip install -e ".[mlx]"   # MLX engine (Mac): mlx, mlx-vlm 0.8.3+, transformers
pip install -e ".[gguf]"  # GGUF engine: numpy + gguf (to add the loop files); llama.cpp is built separately
```

Not on PyPI. The MLX engine can also use oMLX's Python (see below).

## Command line

```bash
# one prompt, 3 passes (the default), with our build for this machine
looped-qwen4 generate --prompt "Prove that sqrt(2) is irrational."

# interactive chat; type /passes 1|2|3 to switch on the fly, /reset, /quit
looped-qwen4 chat --passes 1
```

### Which build

With no `--model`, the tool uses our builds:

| Machine | Default build |
| --- | --- |
| Mac (Apple Silicon), under 40 GB memory | [`netprojects/Qwen4-35B-A3B-LayerFit-MLX-3bit`](https://huggingface.co/netprojects/Qwen4-35B-A3B-LayerFit-MLX-3bit) |
| Mac, 40-59 GB | [`netprojects/Qwen4-35B-A3B-LayerFit-MLX-4bit`](https://huggingface.co/netprojects/Qwen4-35B-A3B-LayerFit-MLX-4bit) |
| Mac, 60 GB or more | [`netprojects/Qwen4-35B-A3B-LayerFit-MLX-5bit`](https://huggingface.co/netprojects/Qwen4-35B-A3B-LayerFit-MLX-5bit) |
| Windows, Linux (or `--gguf` on a Mac) | [`netprojects/Qwen4-35B-A3B-GGUF`](https://huggingface.co/netprojects/Qwen4-35B-A3B-GGUF) `Q4_K_XL` |

Short names pick another of our builds: `--model 3bit|4bit|5bit` (LayerFit MLX) or
`--model IQ2_M|Q2_K_XL|IQ3_XXS|Q3_K_XL|Q4_K_M|Q4_K_XL|Q5_K_XL|Q6_K_XL|Q8_0` (GGUF). Any other Qwen4-35B-A3B
build works too: `--model ~/models/Qwen4-35B-A3B-MLX-4bit`, `--model some-org/some-repo`,
`--model file.gguf` or `--model repo:file.gguf`.

`Q2_K_XL` and `Q3_K_XL` load the newer `LayerFit-Q2_K_XL` and `LayerFit-Q3_K_XL` files (same size, closer to the original).
If you already have an earlier file, the tool keeps using it from disk; `--model LayerFit-Q3_K_XL` gets the new one. To download an
earlier file, name it in full: `--model netprojects/Qwen4-35B-A3B-GGUF:Qwen4-35B-A3B-Q3_K_XL.gguf`.

Useful flags: `--passes 1|2|3`, `--loopcd-omega` (default 0 = off; on MLX applied only
while the model is thinking), `--no-think`, `--hide-thinking`, `--max-tokens`, `--temperature/--top-p/--top-k`,
`--loop-dir` (use local loop files), `--offline`, `--backend auto|omlx|mlx-vlm`, `--memory-limit-gb`.

Measured on an M5 Max (LayerFit MLX 4-bit, ~21 GB peak): 90 / 68 / 54 tok/s at 1 / 2 / 3 passes.

## Server

```bash
looped-qwen4 serve --passes 3 --port 8090        # or --model 4bit, --model Q4_K_XL, ...
```

- `POST /v1/chat/completions` (streaming or not). Thinking comes back as `reasoning_content`,
  the answer as `content`. `GET /v1/models`, `GET /health`.
- Extra request fields: `loop_passes` (1-3, per request), `loopcd_omega`, `top_k`,
  `chat_template_kwargs: {"enable_thinking": false}`.
- Works with any OpenAI client: the `openai` Python/JS SDKs, Open WebUI, LibreChat, Continue,
  Cline, Zed, etc. Point the base URL at `http://localhost:8090/v1`.

```python
from openai import OpenAI
c = OpenAI(base_url="http://localhost:8090/v1", api_key="none")
r = c.chat.completions.create(model="looped-qwen4", messages=[{"role": "user", "content": "Hi"}],
                              extra_body={"loop_passes": 3})
```

## Which engines can use it

| Engine | Works? | How |
| --- | --- | --- |
| **mlx-vlm** (Python) | Yes | This tool loads the model through mlx-vlm and swaps in the looped forward pass. Use `--backend mlx-vlm`. Needs mlx-vlm 0.8.3+ and a build in stock mlx-vlm layout. You can also call `looped_qwen4_mlx.enable_loop(model, sidecar, passes=2)` on a model you loaded with `mlx_vlm.load`. |
| **oMLX** (Python environment) | Yes | Run the tool with oMLX's own Python (Homebrew: `/opt/homebrew/opt/omlx/libexec/bin/python -m looped_qwen4_mlx.cli ...`). It uses oMLX's Qwen4 code, which some builds need. `--backend auto` picks it when present. This is library use; the loop does not run inside `omlx serve` itself. |
| **Any OpenAI-compatible client** | Yes | Through `looped-qwen4 serve`. |
| **Sushi** (1.9.2+) | Yes, natively | Its own loop implementation, with its own packs only. Not this tool. |
| mlx-lm | No | No hook for extra passes; this tool uses mlx-vlm's Qwen4 code instead. |
| LM Studio, Ollama | Not inside them | They run the stock forward pass (MLX or GGUF) with no hook for extra passes. Use `looped-qwen4 serve` and point any OpenAI-compatible app (Open WebUI, Continue, agents) at it. Native support would need our patch in upstream llama.cpp / mlx-vlm. |
| **llama.cpp / GGUF** | Yes, with our patch | Any Qwen4 GGUF as it is, plus the small loop file (`--shard`). Build llama.cpp with `llama.cpp/qwen4exp-loop.patch` (Mac, Linux, Windows; Metal, CUDA, Vulkan, CPU), then run it with this tool or with `llama-server` directly. See "GGUF" below. |
| mlx-serve, Splash, TensorFold, Rapid-MLX | No | No Qwen4 loop support. |

## GGUF (llama.cpp)

Stock llama.cpp cannot run the loop, and it refuses a GGUF that has extra tensors inside. So the loop
lives in its own small file (`looped-qwen4-loop.gguf`, 94 MB) that the patched llama.cpp loads next to
the model with `--shard`. **Any Qwen4-35B-A3B GGUF works as it is** (ours, or any other publisher's);
nothing is copied or changed. Without the loop file, or with 1 pass, the model runs exactly as before.

The patch is `llama.cpp/qwen4exp-loop.patch` (4 files, ~400 lines, against upstream llama.cpp
`4066b9d`). It only touches the Qwen4 model code, so it works on every llama.cpp backend: Metal (Mac),
CUDA, Vulkan and CPU.

**Easiest:** nothing to build. The first time you run a `.gguf`, the tool downloads the prebuilt patched
`llama-server` for your machine from this repo's GitHub release (macOS Metal; Linux and Windows with CUDA,
Vulkan or CPU, picked automatically; sha256 checked), plus the loop file, and caches both in
`~/.cache/looped-qwen4`:

```bash
pip install "looped-qwen4-mlx[gguf] @ git+https://github.com/internet-projects/looped-qwen4"
looped-qwen4 serve --model Qwen4-35B-A3B-Q4_K_XL.gguf --passes 3 --port 8000 --parallel 4
```

The tool keeps itself current: once a day it checks GitHub and, when we publish a new version, upgrades itself
(pip) and picks up the newest patched build; the loop files always come from the newest
[netprojects/Looped-Qwen4](https://huggingface.co/netprojects/Looped-Qwen4). Offline it keeps what it has. Pin one with `LOOPED_QWEN4_LLAMA_TAG=llama-4066b9d-loop4`, or
turn the check off with `LOOPED_QWEN4_NO_UPDATE=1`.

Force a build with `LOOPED_QWEN4_LLAMA_VARIANT=win-x64-vulkan` (etc.). A stock llama.cpp cannot run
the loop: the tool detects that and stops with a clear message.

**Your own llama.cpp build** (other GPUs, or you prefer to compile): apply the patch, then pass `--llama-dir`.

```bash
# 1. build the patched llama.cpp (Mac: Metal is on by default; add -DGGML_CUDA=ON or -DGGML_VULKAN=ON elsewhere)
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 4066b9d406ec1dd4f82809cd735f515adca607ce
git apply /path/to/qwen4exp-loop.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target llama-server llama-cli

# 2a. this tool with your build (or set LOOPED_QWEN4_LLAMA_DIR)
export LOOPED_QWEN4_LLAMA_DIR=/path/to/llama.cpp/build/bin
looped-qwen4 chat  --model Qwen4-35B-A3B-Q4_K_XL.gguf --passes 3
looped-qwen4 serve --model Qwen4-35B-A3B-Q4_K_XL.gguf --passes 3 --port 8000 --parallel 4

# 2b. or llama-server directly with the loop file
looped-qwen4 gguf-make-loop looped-qwen4-loop.gguf          # once, 94 MB
llama-server -m Qwen4-35B-A3B-Q4_K_XL.gguf --shard looped-qwen4-loop.gguf --jinja --reasoning-format deepseek
#   2 passes: add --override-kv qwen4exp.loop.count=int:2
#   plain:    --override-kv qwen4exp.loop.count=int:1 (or leave out --shard)
```

The loop file defaults to 3 passes, LoopCD off. The server log shows `qwen4exp loop: N passes over layers [12, 28) ...`
when the loop is on; the tool checks for that line and stops with a clear error if the llama.cpp build is
not patched. (`looped-qwen4 gguf-add-loop in.gguf out.gguf` still makes a single file with the loop
inside, if you prefer one file; that file then only loads in the patched llama.cpp.)

Differences from the MLX engine:

- The pass count is fixed per server process; a request's `loop_passes` field cannot change it. Run two
  servers to offer 2 and 3 passes side by side.
- LoopCD (`loop.cd_omega`) applies to every token, not only while thinking. Default 0 (off), as in the
  publisher's v2.2 re-test.
- Several requests at once (`--parallel N`) and llama.cpp's prompt cache work. Each extra pass adds its own
  cache for the 16 core layers.
- MTP is off while looping (a GGUF that contains the MTP block still loads; the block is ignored).
- Checked on a tiny Qwen4 model (CPU): llama.cpp logits match the MLX loop at 1, 2 and 3 passes (max diff
  1.6e-4 / 2.4e-3 / 3.0e-3; MLX keeps the loop's small layers in bf16); model + loop file gives the same
  tokens as one file with the loop inside; the patched build without the loop equals stock llama.cpp;
  cached, recomputed and chunked prefill agree. On the real model (our Q4_K_XL, Metal, M5 Max): 1 pass gives the
  same tokens and top-5 as stock llama.cpp; 4/4 probes right at 1, 2 and 3 passes; two users at once fine.

## What to expect (measured on an M5 Max)

| Passes | MLX LayerFit 4-bit: decode / peak | GGUF Q4_K_XL (Metal): decode / peak |
| --- | --- | --- |
| 1 (plain) | 90 tok/s / 20.8 GB | 88 tok/s / 23.9 GB |
| 2 | 68 tok/s / 20.9 GB | 64 tok/s / 24.4 GB |
| 3 | 54 tok/s / 21.0 GB | 50 tok/s / 24.9 GB |

The loop costs speed and almost no memory. For quality, see the status note at the top and Jason Titus's v2.2 scorecard.

## Limits

- MLX engine: one request at a time, batch size 1, no prompt cache between turns (each request re-reads the prompt).
- Multi-token prediction (MTP) and speculative decoding are off while looping.
- Text only. Tool definitions are passed to the chat template, but tool calls come back as raw text.
- Loop files exist for 2 and 3 passes only (the publisher trained those two).
- A build can ship its own loop files in a `loop/` folder (`loop/default_t2`, `loop/default_t3`); the tool uses them before downloading.

## Credits

Loop method and loop files: Jason Titus, `jasontitus/loopedqwen`, `sliderforthewin/Looped-Qwen4-35B-A3B` (MIT).
The loop math follows his `MlxLoopedQwen4Adapter` (`looped_qwen_next/mlx_sidecar.py`, MIT).
llama.cpp (MIT); the patch follows its `inkling2_loop` model for the per-pass cache slots.
