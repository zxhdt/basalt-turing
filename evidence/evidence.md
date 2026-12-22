# Evidence for single-card Qwen3.8-Flash-Next on sm_75

Environment: one NVIDIA GeForce RTX 2080 Ti, 22,528 MiB, power limit 250 W (default), Linux, CUDA 12.8 toolkit.
Model: Qwen3.8-Flash-Next GSQ-RCO IQ3_S native GGUF set (54.8 GB + 28.8 GB PLE shard, 24576 routed experts, 512/layer, top-10, 48 layers).
Greedy decoding, thinking off, expert placement from the route profile `routes-fnext.bin`.

## Quality gate (final build)

Command: `python3 _d1_quality.py http://127.0.0.1:8110 qwen38-fnext-tp1 /tmp/q_final.json`
Result: 10/10 (raw JSON in `quality_final_pfopt.json` in this gist):
- zh_explain: correct MoE explanation
- en_code: Fibonacci function
- math: `7006652`
- logic: correct chicken/rabbit solution (35 heads, 94 feet)
- zh_prose: fluent Chinese prose
- instruct: `The weather is nice today. Let's go for a walk in the park.`
- json: valid JSON with Guangdong (粤) and Sichuan (川)
- needle_3k: `7391`
- needle_6k: `7391`
- think_cmp: `9.9` larger, with version-number caveat
Additional: 47,264-token needle prompt HIT (`7391`), 34.8 s read (1,358 tok/s), prefill pass 0 MiB in place.

## Decode, 8K context, MTP spec 8, short prompts (zh / en, 2 runs)

Baseline = upstream `417ca5a` plus the single-card geometry adaptation (D0), before the optimization work:
- baseline: zh 40.4 / 40.5 tok/s, en 28.9 / 29.0 tok/s
- + CPU share, borrow staging, MTP cost model: zh 46.4, en 50.4 tok/s
- + basic-round kernels (k_cpu_merge rewrite, IQ2_S gate|up, k_moe_down_640_sm): zh 54.3-55.6, en 57.2-58.1 tok/s
- final (also IQ3_S/IQ3_XXS fast paths, q4_0 8-lane and 640 down kernels, k_q8s R=1 __ldcs): zh 56.7 / 53.0, en 56.6 / 57.9 tok/s
  (engine line format: `slot 0: prompt N tokens = R reused + P read in X ms, G generated in Y ms (Z tok/s), drafts D of K, W rounds (L with lookup drafts, M ms a round)`)

## Prefill, 256K configuration, FNX_KV_STREAM=1, FNX_PF_STAGE_MIB=1300, block cache 2048

Slots 2351 x 1.88 MiB, pool 1367 pages (262,464 positions), two 964 MiB stages borrowing slots 0..1026.
- 28,536-token prompt: read 21,512 ms = 1,326 tok/s (baseline before staging: 40.4 s = 706 tok/s)
- 254,636-token prompt: read 193,528 ms = 1,316 tok/s (before: 396.1 s = 645 tok/s, 2.05x)
  every pass: 41,043-41,353 MiB experts copied in, 0 MiB read in place; 8192-row pass 6.16 s -> 6.46 s as context grows
- 47,264-token needle: 34.8 s wall (1,358 tok/s), answer 7391

## Decode at 256K, streaming

- after full prefill (cold): 13 tokens in 368 ms (35.4 tok/s), 6 rounds, 61.27 ms/round
- same prompt again: 254,632 tokens reused + 4 read in 769 ms, 13 tokens in 272 ms (47.8 tok/s), 6 rounds, 45.36 ms/round
- block cache 4096 (221 MiB, slots 2326): cold 67.34 ms/round, warm 48.46 ms/round (worse; default stays 2048)

## Rejected A/B items

- FNX_PF_ROWS=4096 FNX_PF_PASS=4: 255K prefill 393.1 s vs 396.1 s, slots 2268 -> not kept
- FNX_KV_CACHE_BLOCKS=4096: worse at 255K (above) -> default 2048
- FNX_Q8S_R2MIN=2048 + FNX_HC1=8: zh 56.8/53.2, en 56.6/57.8 tok/s vs baseline 56.7/53.0, 56.6/57.9 -> no gain
- FNX_PF_JOB=128: standalone IQ3_S MoE 2.86 ms vs 1.84 ms -> slower
- IQ dequant half2 rewrite: IQ3_S -6%, IQ3_XXS +11%, changed numerics -> reverted
- restoring the 1026 lent slots after prefill: ~2 GB copy ~170 ms, not worth the cold-decode gain

## Repository checks

- tools/check_stderr_logging.sh: ok
- tools/check_platform_boundary.sh: ok
- tools/check_cu_includes.sh: ok
- tools/check_file_lines.py: ok
- python -m py_compile tools/tp2_engine.py: ok
- Build: `ninja basalt-tp2` in the CUDA 12.8 build directory, Release, sm_75: success (session.cpp rebuild + link after the q4lite-conditional planner defaults).
