# Evidence: expert cache without RAM copies and in-engine GPU vision

Environment: one NVIDIA GeForce RTX 2080 Ti 22 GB (22,528 MiB), power limit 250 W, driver 595.112.07,
Ubuntu 24.04.4 LTS, 24 CPU cores, 125 GiB RAM, CUDA 12.8 toolkit (nvcc V12.8.93), builds configured with
`-DBASALT_CUDA_MIN_OVERRIDE=12.8`. Both engines are single-card (`BASALT_TP2_NCARD=1`):
Qwen4-35B-A3B IQ3_S (`BASALT_TP2_Q4LITE=1`, `FNX_EXPERT_RAM_GIB=0`, `spec 3`, `FNX_MTP_EXPERTS=q4_0`,
`FNX_PFX_GDN_TC=1 FNX_PFX_ATTN_I8=1 FNX_PF_F16ACC=1`) and Qwen3.8-Flash-Next IQ3_S (`BASALT_TP2_Q4LITE=0`,
`FNX_EXPERT_RAM_GIB=30`, `spec 8`, `FNX_MTP_EXPERTS=q2_0`, `FNX_KV_STREAM=1`, `FNX_PF_STAGE_MIB=1300`,
`FNX_PF_FAST_ROWS=256`, `FNX_EXPERT_PROFILE=routes-fnext.bin`). Both served through `tools/tp2_engine.py` with
`max-context 262144`, `conversation-cache-mib 16384`, `conversation-cache-slots 16`, greedy decoding, thinking off,
and model entry `"vision": "dynamic"`.

## Expert cache without RAM copies

Loader log lines (`engine.log`):
- Qwen4: `released 14.84 GiB of resident experts' host copies (0 moved, 0 kept in RAM)`, process RSS 38.5 -> 23.3 GB.
- Flash-Next: `released 18.82 GiB of resident experts' host copies (4137 moved to RAM buffers, 15100 kept in RAM)`,
  process RSS 97 -> 89 GB (net about 10.6 GiB).

Decode (8K context, short prompts, engine-reported tok/s, 2 runs each):
- Qwen4 zh / en: baseline 136.5 / 176.3; after 135.3-139.4 / 175.6-176.0 (no regression).
- Flash-Next zh / en: baseline 58.5 / 59.2; after 53.3-54.8 / 53.9-54.8 (the PCIe write-back of the evicted
  expert on GPU misses; `FNX_CPU_FRAC` 70% kept, 85% measured 49.8-53.2 tok/s, 100% 36 tok/s, and a profile-hot
  admission policy 51-54 tok/s was reverted).

Swap copy microbenchmark (`/tmp/swapbench`, 1.58 MiB slot, mapped pinned host buffers):
- host-to-device only 140 us, in-place swap 160 us (about 10.6 GB/s in each direction, full duplex).
- Flash-Next 1.88 MiB slots: about 190 us per swap.

Long context / KV lending (Qwen4):
- 20K/81K-token prompts: prefill staging lent 108/216 slots, returned and refilled correctly; replies matched.
- Flash-Next streaming 255K prompt works with `FNX_KV_STREAM=1` and the staged passes.

## In-engine GPU vision (`"vision": "dynamic"`)

Startup:
- Qwen4: `vision encoder staged: 864.4 MiB weights in RAM, arena 1576.4 MiB at max 4096 tokens`.
- Flash-Next: `vision encoder staged: 868.9 MiB weights in RAM, arena 1588.9 MiB at max 4096 tokens`.

ENC timings (engine log `sfnx: ENC ... in ... ms (... borrowed, ... slots)`):
- Qwen4 448x448 (196 tokens): 588 ms first image, 268 ms warm; borrowed 572 slots / 929 MiB.
- Qwen4 1600x1600 (2500 tokens): 1080 ms; borrowed 808 slots / 1313 MiB.
- Qwen4 448x448 after a 216-slot KV lend: 268 ms, colors correct.
- Flash-Next 448x448 (196 tokens): 582 ms; borrowed 497 slots / 934 MiB.
- CPU sidecar before this change: about 3.1 s for a 448x448 image.

Image accuracy checks (OpenAI-compatible API, `_t_vis.py` / `_t_vis3.py`):
- 448x448 left red / right blue: answered red/blue.
- 512x512 top green / bottom yellow: answered green/yellow.
- 640x384 red/white/blue vertical bars: answered red/white/blue.
- 1600x1600 left yellow / right purple: answered yellow/purple.
- Text requests before and after image requests were unchanged; RSS returned to baseline plus the standby slab.

## Checks

- `bash tools/check_stderr_logging.sh` -> ok
- `bash tools/check_platform_boundary.sh` -> ok
- `bash tools/check_cu_includes.sh` -> ok
- `bash tools/check_model_layering.sh` -> ok
- `python tools/check_file_lines.py` -> ok
- `python -m py_compile tools/tp2_engine.py serve/engine/process_control.py` -> ok
- `ninja -C build-1 basalt-tp2` and `ninja -C build-fnext basalt-tp2` (Release, sm_75, CUDA 12.8) -> built and
  linked; both presets restarted and served text and image requests.

## Console expert map (Qwen4)

Qwen4-35B-A3B 8K decode, greedy, 3 runs each, zh / en:
- `FNX_ROUTE_COUNT=1` (real XMAP counts): 135.5-136.2 / 173.1-174.9 tok/s (11.82-11.88 / 13.81-13.82 ms a round).
- `FNX_ROUTE_COUNT=0`: 137.2-140.6 / 176.3-178.5 tok/s (11.67-11.69 / 13.63-13.68 ms a round).
- Flicker XMAP, no route counting (final): 137.2-137.8 / 176.3-178.5 tok/s.
- `/metrics` `experts_map` after requests: `tier` all 0 (100% VRAM), `recent` changed in 521 of 576 cells between
  two requests; image and long-context requests still correct.
