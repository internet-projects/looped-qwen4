Run Qwen4-35B-A3B with 1, 2 or 3 passes through its core layers, in llama.cpp. No Python needed.

## New in loop6

- **Fixed: the server crashed at start without the loop file** (thanks @DonMaEn, #2). With a Qwen4 GGUF that carries the
  MTP block, which most do, it stopped while loading. Without `--loop-file`, or with `--loop 1`, you now get the plain model.
- **Fixed: `--loop 1` with the loop file and MTP drafting** (`--spec-type draft-mtp`) stopped at start.
- **Fixed: `-hf` downloads work.** Earlier builds had no HTTPS support, so you had to download the GGUF yourself.
- Output with 2 and 3 passes is unchanged. Same loop file as loop5 (Jason Titus's v2.2).

Staying on loop5? Add `--loop-file looped-qwen4-loop.gguf --loop 1` to run the plain model, and download the GGUF by hand.

## 1. Pick your download

| Your machine | File |
| --- | --- |
| Windows, NVIDIA card | `looped-qwen4-llama-win-x64-cuda12.zip` |
| Windows, AMD or Intel graphics | `looped-qwen4-llama-win-x64-vulkan.zip` |
| Windows, no graphics card | `looped-qwen4-llama-win-x64-cpu.zip` |
| Mac with Apple Silicon (M1 or later) | `looped-qwen4-llama-macos-arm64-metal.zip` |
| Linux, NVIDIA card | `looped-qwen4-llama-linux-x64-cuda12.zip` |
| Linux, AMD or Intel graphics | `looped-qwen4-llama-linux-x64-vulkan.zip` |
| Linux, no graphics card | `looped-qwen4-llama-linux-x64-cpu.zip` |

You need only this one file: the loop file (`looped-qwen4-loop.gguf`) is inside every zip.

## 2. Unpack it and run

Open a terminal in the unpacked folder. The first run downloads the model from
[netprojects/Qwen4-35B-A3B-GGUF](https://huggingface.co/netprojects/Qwen4-35B-A3B-GGUF).

Windows:
```
.\llama-server.exe -hf netprojects/Qwen4-35B-A3B-GGUF:Q4_K_XL --loop-file looped-qwen4-loop.gguf --loop 3 --jinja
```

Mac and Linux:
```
./llama-server -hf netprojects/Qwen4-35B-A3B-GGUF:Q4_K_XL --loop-file looped-qwen4-loop.gguf --loop 3 --jinja
```

Then open http://127.0.0.1:8080 in your browser to chat.

- **Which size?** `Q4_K_XL` is 38.8 GB. Smaller: `LayerFit-Q3_K_XL` (30.9 GB) or `LayerFit-Q2_K_XL` (28.0 GB). Your
  graphics memory and RAM together must hold the file plus a few GB; what does not fit on the card goes to RAM and runs slower.
- **Already have a Qwen4-35B-A3B GGUF?** Use `-m your-file.gguf` instead of `-hf ...`. Any publisher's file works, unchanged.
- **Plain model:** `--loop 1`. **Lighter loop:** `--loop 2`.
- **Mac says the file can't be opened?** Run `xattr -dr com.apple.quarantine .` in the folder once.

## What to expect

The loop is experimental. In Jason Titus's controlled re-test, 3 passes score about the same as plain Qwen4 (82.6% vs 82.0%, a tie).
On planning and bug fixing they use about half the thinking tokens. On olympiad math and competition code they take about
1.8x the time for no gain, so use `--loop 1` there.

More: [GGUF guide](https://github.com/internet-projects/looped-qwen4/blob/main/README-gguf.md) ·
[Jason's write-up](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/)

Loop method and weights: Jason Titus, [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT),
converted to GGUF, values unchanged. Built on llama.cpp `4066b9d` with `llama.cpp/qwen4exp-loop.patch`.
