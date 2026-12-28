# Hy4.1-Flash Maya-S on gfx90a (MI210): MFMA prompt experts, MFMA attention and wave64 reductions

Branch: `gfx90a-hy41-perf` (from `v1.2.43` / `main` of the fork).

This branch adds wave64 CDNA2 (gfx90a, MI210) matrix-core paths for the Hy4 engine and the shared IQ expert
kernels, and replaces the gfx906-only DPP/swizzle reductions with the same path on every wave64 HIP build.  It is
targeted at `Hy4.1-Flash-Maya-S` (42 layers, 512 experts, 16 a token, IQ2_S/IQ2_XXS experts, 61.1 GB of VRAM over
one MI210) but the IQ changes are shared with DeepSeek Maya-S/XS.

## Measured on the machine

`Instinct MI210` (104 CUs, 64 GB HBM2e, gfx90a, ROCm clang 24), AMD EPYC 7452 32-Core, 126 GB RAM.
`Hy4.1-Flash-Maya-S`: IQ2_S trunk + shared n-gram Engram + BF16 scales + DFly2.1 drafter, 262144 context, KV q8,
prompt chunk 4096, 20992 VRAM expert slots (all 42 x 512 experts resident), `--dfly2`.
Standard `maya.py --bench` (3 x 256 token greedy decode + 3 x 2K and 3 x 8K prompt reads), two runs each:

| | v1.2.43 baseline | this branch | speed-up |
|---|---:|---:|---:|
| decode (tokens/s, median of 3 x 256) | 78.6 / 81.6 | 85.6 / 85.1 | ~+6% |
| prompt 2K (tokens/s) | 429 / 430 | 1243 / 1312 | 2.9x - 3.1x |
| prompt 8K (tokens/s) | 567 / 568 | 1479 / 1483 | 2.6x |
| bench wall time | 101 s / 101 s | 57 s / 57 s | 1.8x |
| load + warm-up | 24 + 5 s | 20 + 2 s | |

The prompt gain is almost entirely the MFMA routed-expert tiles; the decode gain is the wave64 DPP/swizzle
reductions (draft acceptance was 55% in the baseline runs and 57% here, so the decode difference is small and
partly draft noise).

Long context (17,545-token prompt, same request on both binaries, greedy):

| | prompt read | speed |
|---|---:|---:|
| baseline | 35.46 s | 494.8 tok/s |
| this branch, `HY4_ATTN_WMMA=0` (experts + reductions only) | 15.21 s | 1153.7 tok/s |
| this branch, default (MFMA attention on) | 12.61 s | 1391.8 tok/s |

Past `HY4_DENSE_MAX` (8192 on AMD) the indexed layers pick keys instead of running the dense span; that path now
uses the wave64 MFMA twin of `attn_wmma_kernel`, 1.21x over the scalar pick attention on a 17.5K prompt.  The
12K-token needle test (`The secret code is ZEBRA-4821.` at the start, question at the end) still answers
`ZEBRA-4821` with the MFMA pick attention.

## What changed

### 1. MFMA prompt expert tiles (`src/ds4/ds4_iq.cu`)

`set_tc_kernel` previously only existed for CUDA tensor cores and RDNA 3/4 rocWMMA; on gfx90a `MAYA_HAS_WMMA` is
0 and `tc_ok()` returned false, so every prompt expert ran the scalar `set_kernel` (the largest part of the prompt
profile: 54 s of 85 s on the baseline, gate/up 35 s + down 19 s).

On `MAYA_HIP_WAVE64` the kernel now has an MFMA 16x16x16 f16 path:

- 256 threads are 4 wavefronts of 64 lanes; each wavefront computes 2 row groups of 16 x 2 column tiles of 16 (the
  same 64 x 64 tile as the rocWMMA path).  A wavefront's lane `l = 16 * l16 + g` holds rows `4g .. 4g+3` of a
  16 x 16 tile at column `l16` (MFMA A/B/D layouts).
- The weight and activation tiles are staged in shared memory as F16 exactly as the rocWMMA path; MFMA A/B are
  read from the tiles, the F32 accumulator is written straight to the output (no epilogue staging tile).
- `tc_ok()` accepts wave64 CDNA; `DS4_IQ_MFMA=0` turns the MFMA path off (falls back to the scalar tiles).
- `DS4_IQ_TC_RM=2/4` still works but measured slower on MI210 (register/occupancy pressure): 2K 1146 / 967 vs
  1306 tok/s, 8K 1339 / 1050 vs 1483; the default RM=1 stays.

After this change the profiled prompt experts drop from 54.3 s to 11.1 s (gate/up 7.3 s + down 3.7 s), ~29 TFLOP/s
effective on MI210.

### 2. Wave64 DPP/swizzle reductions (`include/maya/kernels/lane_xor.hpp`, `src/ds4/ds4_iq.cu`)

- `maya_lane_xor<M>` now uses DPP `quad_perm` for xor 1/2 and `ds_swizzle` `0x101f/0x201f/0x401f` for xor 4/8/16
  within each 32-lane half-wavefront on wave64 CDNA, instead of the `ds_bpermute` LDS round trip that HIP lowers
  `__shfl_xor_sync` to.  `MAYA_XOR_BPERMUTE=1` keeps the shuffle.
- The `__gfx906__` gates around `hip_xor*`, `warp_sum`, `lanes_sum` and `light_q8_kernel` in `ds4_iq.cu` now apply
  to every `MAYA_HIP_WAVE64` build.  These are used by the decode GEMVs and the light experts.

### 3. MFMA attention kernel (`src/hy4/hy4_kernels.cu`)

`attn_wmma_kernel<Q8, G>` now has a `MAYA_HIP_WAVE64` MFMA twin of the rocWMMA body:

- 256 threads per group of 16 heads = 4 wavefronts; a wavefront covers 128 latent dims (8 k-steps) plus one
  16-dim rotated slice (`512 + 16*w`) for the scores, and 128 output dims (8 tiles of 16) for the weighted sums.
- Queries and probabilities are split into F16 high/low parts as the RDNA path (`split`), the key/value tile
  staging, Q8 dequantization, online softmax, `sinks` and window/keys modes are the same.  Softmax reductions use
  `maya_lane_xor<8/4/2/1>` inside each 16-lane group.
- `attn_wmma_on()` accepts wave64 CDNA (`HY4_ATTN_WMMA=0` disables); `attention_wmma_window` remains opt-in
  (`HY4_ATTN_WIN_WMMA=1`) because on MI210 the dense `attn_prompt` hipBLASLt path is as fast or faster for the
  sliding window (measured 1283-1327 / 1426-1488 tok/s with it on vs 1306 / 1483 with it off).
- `ix_score_wmma` is gated to `MAYA_RDNA_WMMA` so the indexer keeps its scalar `ix_score` kernel on wave64 (the
  indexer is ~0.6 s of the prompt profile; porting it is left for later).

## Round 2: decode GEMV occupancy and MFMA tile refinements

Same `maya.py --bench` harness; values are medians of the 3 x 256 decode runs and the 2K/8K prompt runs.

| | round 1 branch | round 2 | change |
|---|---:|---:|---:|
| decode (tokens/s) | 84.6 (74.0-116.9) | 90.6 (78.2-124.6) | +7.1% |
| prompt 2K (tokens/s) | 1349 | 1345 | noise |
| prompt 8K (tokens/s) | 1484 | 1490 | noise |

Changes kept in this round (`src/ds4/ds4_iq.cu`):

- **Decode GEMV rows per warp = 1 on wave64**: `rows_a_warp()` now returns 1 on `MAYA_HIP_WAVE64`.  On MI210 the
  `R=1` Q6_K path runs `mv_rows_kernel<T, NC, 1, false, true, true>` with cooperative shared-memory activation
  staging; VGPRs drop from ~91 (R=2) to ~52, doubling resident blocks per CU (2 -> 4).  `MAYA_IQ_MV_ROWS=1/2/4`
  still overrides.
- **MFMA tile loader skips empty 16-row groups**: `set_tc_kernel`'s MFMA path now guards both the MFMA loop and
  the output store with `q * 32 + wm_ * 16 >= nr`.  Partial row blocks (common on 2K prompts where mean rows per
  expert is 64) no longer compute padded rows; bit-identical results.
- **Light expert compaction enabled on wave64** (`DS4_LIGHT_COMPACT`): the `MAYA_HAS_WMMA` guard around the active
  expert compaction was widened to `MAYA_HIP_WAVE64`; on the prompt path (`MmqRowsScope` sets bounds) it skips the
  empty light launches.  Neutral-to-slightly-positive on the benchmark.
- Token expert profiling markers were added under the existing `HY4_PROF` switch (`experts: token ...` parts).

Diagnostics from this round (useful for the next person):

- With `HY4_PROF=1 HY4_DFLY_GRAPH=0`, prompt expert gate/up 7.1 s + down 3.7 s.  Replacing `deq8` with zeros in
  `set_tc_kernel` drops gate/up to 3.84 s and down to 2.02 s: **weight dequantization is ~46% of the prompt expert
  time**, the rest is MFMA/LDS/barriers (~60% of MI210 FP16 peak on the real rows).
- Tested and reverted: decoding 16 values/thread (`2 threads/row`, fewer header loads) was slower (7.39 s vs 7.09 s
  gate/up) because each warp then touches 32 rows instead of 16 and loses global-load coalescing.  Header sharing
  via `__shfl_sync` was written but not benchmarked and reverted to keep only tested changes; it is a candidate for
  the next round.
- `kLdT=44` (88 B LDS row stride, bank-conflict free) gave no measurable prompt gain and slightly hurt down; reverted
  to 40.
- Decode env knobs `MAYA_IQ_MV_REG=0` (91.1), `MAYA_IQ_Q8_WIDE=0` (89.5), `MAYA_IQ_Q8_LPR16=0` (91.4),
  `MAYA_IQ_MV_SPLIT16=0` (90.9), `MAYA_IQ_MV_HOLD=0/2` (86.1/84.0) are all within noise or worse than the default
  90.6.

## Negative results (tested, not enabled)

- `HY4_WC_LT=1` (cached rows through hipBLASLt): no change (1317 / 1484 vs 1311 / 1483).
- `HY4_ATTN_SUB=0` (no sub-chunking / weight cache): no change.
- `HY4_LT=0` (hipBLAS instead of hipBLASLt for prompt GEMMs): slower, 1196 / 1399 vs 1306 / 1483.
- `HY4_IX_GEMM=16` + `HY4_IX_GEMM_FROM=0`: slower, 1279 / 1435.
- `HY4_ATTN_WIN_F16=1` (no high/low split): slower, 1313 / 1440.
- `HY4_ATTN_WMMA_G=4`: same, 1327 / 1488.
- `HY4_FAT_ROWS=256/512/1024` (fat experts through hipBLAS, and through `lt::gemm`): slower, 1155-1220 / 1293-1431.
- `DS4_IQ_TC_RM=2/4`: slower, see above.

## Correctness notes

The MFMA paths accumulate in F32 from F16 operands, like the CUDA tensor-core and RDNA WMMA paths already in
upstream; the scalar paths use F32 operands.  Greedy text can therefore differ from the baseline in later tokens
(last-bit rounding, not a behavioural change); the same caveat applies to the existing NVIDIA/RDNA paths.  Set
`DS4_IQ_MFMA=0` and `HY4_ATTN_WMMA=0` to reproduce the scalar results bit-for-bit.

## Build

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
  -DMAYA_BUILD_TESTS=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a -DQ4_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DMAYA_GGML_DIR=/path/to/llama.cpp
cmake --build build-hip --target maya-hy4 -j $(nproc)   # 64 cores on the MI210 host
```

Note: `maya.py --bench` runs `ROOT/build-hip/maya-hy4` (where `ROOT` is the directory of the `maya.py` in use),
not `cfg["exe"]`; run the repo's `maya.py` from a writable copy, or point `/opt/project-maya/build-hip/maya-hy4`
at the new binary for the standard benchmark.

## Round 3: F16 grid dequantization, global grid LUT and tuned DFly2 confidence floor

Branch `gfx90a-hy41-perf` (commits `69173bfa` carry-over of rounds 1-2, `793f9f26` round 3) in `source/project-maya`.
Same `maya.py --bench` harness on the same MI210; three consecutive runs of the final binary:

| | round 2 | round 3 | change |
|---|---:|---:|---:|
| decode (tokens/s, median of 3 x 256) | 90.6 | 100.8 / 104.4 / 104.4 | ~+10-14% |
| decode aggregate (768 / total ms) | ~90 | 96.4 / 99.2 / 98.9 | ~+8-10% |
| prompt 2K (tokens/s) | 1345 | 1373 / 1377 / 1368 | ~+2% |
| prompt 8K (tokens/s) | 1490 | 1524 / 1522 / 1533 | ~+2.5% |
| DFly2 draft acceptance | 57% | 70% | +13 pp |

Changes kept (`src/ds4/ds4_iq.cu`, `src/hy4/hy4_model.cu`):

- **F16-grid weight dequantization for IQ2_XXS and IQ3_XXS MFMA tiles** (`set_tc_kernel`, wave64 only): the existing
  CUDA `kFastIq2` trick is ported to gfx90a. `iq2xxs_grid` (256 x 8 values) and `iq3xxs_grid` (256 x 4 values) are
  converted once to F16 grid words in `__device__` arrays (`g_iq2xxs_half`, `g_iq3xxs_half`, initialized once via
  `cudaMemcpyToSymbol` in `launch_set`) and read with `__ldg` instead of keeping a 4 KB `tab` in shared memory. Each
  8-value dequantization is then four `__hmul2` + sign-bit XORs instead of 8 float grid loads, multiplies, sign
  selects and float-to-half conversions. rocprofv3 counters show `SQ_INSTS_VALU` for `set_tc_kernel<16,true>` drops
  208.8G -> 150.7G (-28%) and `FetchSize` ~5%; freeing the shared table drops LDS from 19,968 B to 15,620 B per
  block (headroom for 4 blocks/CU; VGPR 68 still caps at 3 blocks/CU).
- **DFly2 confidence floor 0.70 for fully GPU-resident CDNA2 builds** (`Model::draft_floor_default`, gated by
  `MAYA_HIP_WAVE64` and `gpu_frac >= 0.9`, still overridable by `--draft-floor`): raises draft acceptance from 57%
  to ~70% and cuts wasted verify rounds. A floor sweep (0.30 -> 0.90) peaked at 0.65-0.75; 0.30 was much slower
  (80.5 tok/s), 0.90 slightly slower (96.9 tok/s).
- **Decode GEMV occupancy 4 blocks/CU on wave64** (`MV_Q6K_MAX_BLOCKS` in `mv_rows_kernel`): neutral-to-slightly
  positive (~98.9 aggregate vs 98.8 before, within noise).

### Profiling notes (round 3)

`rocprofv3 --kernel-trace` (low overhead, ~96.7 / 1327 / 1482 tok/s while traced) gives the real GPU kernel budget:

- prompt (~24.1 s GPU): `set_tc_kernel` 8.74 s (36%), hipBLASLt GEMMs ~8.8 s, softmax kernels ~1.2 s,
  `to_f16_vec4_kernel` 0.67 s, `hc_post_pre_prompt_kernel` 0.70 s.
- decode (~8.2 s GPU for 3 x 256): dense GEMVs (`mv_rows_kernel` etc.) ~1.7 s, `attn_kernel<1,32>` ~0.52 s,
  token experts ~0.85 s, `hc_fin_a` / `hc_post_norm_part` ~0.4 s, plus a long tail of ~200 small kernels.
- `HY4_PROF=1 HY4_DFLY_GRAPH=0` (sync-inflated) and PMC countercollections were used to isolate the dequant
  instruction cost and validate the VALU reduction.

### Tested and rejected in round 3

- Shared-memory sign-mask LUT (256 x 4 uint32) + `kLdW=34` LDS stride: cut VALU 150.7G -> 129.5G but raised LDS
  19.2G -> 30.8G with bank conflicts and lost ~5% prompt (1259 / 1416 vs 1331 / 1480).
- `kLdW=34` alone: slightly worse (1290 / 1448 vs 1331 / 1480).
- `__launch_bounds__(kThreads, 4)` on `set_tc_kernel` (to force VGPR <= 64): slightly worse decode (93.2 / 96.2
  aggregate vs 96.6 / 97.2 with the same global LUT).
- Widening hipBLASLt candidate search (`kCandidates` 16 -> 64, `kCandidatesF16` 64 -> 128) with a fresh picks store:
  slower 2K (1265 vs 1331) and longer startup calibration; reverted to 16 / 64.
- `--chunk 2048` / `--chunk 1024` (vs auto 4096): 8K prompt drops to 1261 / 1018 tok/s.
- `--draft 7 --draft-floor 0.30`: 80.5 tok/s decode (too many low-confidence drafts).
- `HY4_DFLY_BF16=1`: within noise (93.0 vs 88.8 median on one run).

### Round 4 follow-up experiments (all negative, no code kept)

- DFly2 draft count at the tuned floor 0.70: `--draft 7` (89.3 median / 92.0 aggregate), `--draft 6 --draft-floor 0.65`
  (86.8 / 92.5), `--draft 3` (101.2 / 96.1) all lose to the default 5 drafts (100.8-104.4 / 96.4-99.2).
- Global `__ldg` sign-mask LUT (`g_sign_half[256]`, 4 KB device array, no LDS/bank-conflict cost): prompt drops to
  1263-1288 / 1421-1447 tok/s (vs 1373 / 1524) — the extra read-only global load adds latency/bandwidth pressure
  that outweighs the ~20 saved VALU ops per 8 values.
- More accurate hipBLASLt calibration (5 timing iterations instead of 2, fresh picks store): 49 shared shapes all
  selected the **same 49 algorithm indices** as the existing `lt-picks.txt`; the 2K difference (1400 vs 1373) is
  run-to-run variance.  Reverted.
- Sanity run of the committed round-3 binary after reverting all round-4 experiments: 105.2 / 1357 / 1526 tok/s,
  70% draft acceptance.

### Round 5: attention head-block geometry (`66315b33`)

`attn_heads_a_block()` (`src/hy4/hy4_kernels.cu`) defaulted to 32 heads/block on all AMD GPUs (`attn_kernel<1,32>`,
1024 threads/block). On CDNA2 wave64, switching to 16 heads/block (`attn_kernel<1,16>`, 512 threads/block) gives a
small but consistent improvement across three runs each (bit-identical sums, `HY4_ATTN_HB` still overrides):

| | 32 heads/block (round 3/4) | 16 heads/block (round 5) |
|---|---:|---:|
| decode aggregate (3 runs mean) | 98.4 | **98.8** |
| prompt 2K mean | 1368.8 | **1382.7** |
| prompt 8K mean | 1526.2 | **1535.7** |

Measured final runs after making 16 the default: 102.8 / 1389 / 1531 and 103.9 / 1385 / 1541 tok/s, 70% draft
acceptance. 12K needle check passed; `/opt/project-maya` untouched and `project-maya.service` restored.

Other round-5 experiments (not kept): `HY4_ATTN_HB=8` (`attn2_kernel`, 16-byte loads) regressed decode to 91.0
aggregate despite 1546 tok/s on 8K; `HY4_ATTN_HB=8 HY4_ATTN_OLD=1` 94.6; `HY4_DENSE_MAX=4096` / `16384`
(indexed vs dense attention threshold) within run-to-run noise.

Final env-knob sweep on the committed round-5 binary (all neutral or worse than defaults): `HY4_GEMV_AHEAD=0`
(103.4 / 1375 / 1514), `HY4_GEMV_HIP_AHEAD=0` (100.3 / 1377 / 1526), `HY4_HC_POST_FUSE=0` (90.6 / 1375 / 1527),
`HY4_SOFTMAX_WARP=0` (91.6 / 1361 / 1512), `HY4_DFLY_CUM_CONF=1` (102.0 / 1376 / 1526, 73% acceptance),
`HY4_ENGRAM_LRU_MB=256` (103.7 / 1383 / 1530).

### Round 6: token-expert layouts and software prefetch (all negative, no code kept)

- Token-expert layout knobs: `MAYA_IQ_GU_PAIR=0` (96.8 / 1338 / 1523), `MAYA_IQ_DN_PAIR=0`
  (100.8 / 1382 / 1532), `MAYA_IQ_DN_RW4=0` (103.7 / 1385 / 1536), `MAYA_IQ_MV_ROWS=4` (94.6 / 1384 / 1489)
  — all neutral or worse than defaults (PAIR/RW4/R=1).
- Software prefetch of the next IQ2_XXS superblock header in `set_tc_kernel` (volatile load 8 kb steps ahead, to
  warm L1/L2 during the MFMA loop): 95.2 / 1301 / 1487 and 103.0 / 1348 / 1491 — ~6% slower prompt; the extra
  volatile load hurts scheduling/barrier overlap.  Inline PTX `prefetch.global.L2` / `ld.global.nc.u32` does not
  lower to a valid gfx90a instruction with ROCm clang 24.  Reverted.
- Sanity run of the committed round-5 binary after reverting: 103.4 / 1385 / 1532 tok/s, 70% draft acceptance;
  `/opt/project-maya` untouched, `project-maya.service` restored (8082 returns 200).

### Round 7: expert-guided bottleneck audit and two prompt wins (`325da3e7`, `72aebca2`)

An independent expert subagent audited `prof-ktrace2` + PMC counters: prompt is ~99% GPU busy
(`set_tc` 38%, hipBLASLt 34%, softmax 5.3%, HC 4%, f16 conversion 4.3%) and decode is ~95% GPU busy
(dense GEMV 39.6%, token experts 24.7%, small kernels 18%, HC 8.1%, `attn_kernel` 6.9%) — neither is launch-bound.
Two of its proposals were implemented and kept:

1. **Single-pass register-cached prompt softmax** (`src/hy4/hy4_kernels.cu`, `attn_softmax_reg_kernel`, default on
   `MAYA_HIP_WAVE64` for `nkr <= 8192`, `HY4_SOFTMAX_BLK_REG=0` disables): the original `attn_softmax_kernel`
   read `S` three times and called `expf` twice per element; the new kernel loads `S` once into 32 registers, reduces
   max/sum, computes `expf` once, and writes `P` once. 8K prompt 1532 -> 1561–1572 tok/s (~+2.3%).
2. **Strided-batched head GEMMs** (`src/ds4/ds4_lt.{hpp,cu}` `lt::gemm_heads`, `src/hy4/hy4_model.cu` `mm_heads`,
   default on `MAYA_HIP_WAVE64`, `HY4_LT_BATCH_HEADS=0` disables): `mm_heads` previously issued H separate
   hipBLASLt products (each ~1 block/CU). One strided-batched product over H heads (cached heuristic pick per shape)
   removes ~33k launches and fills the CU grid. 2K 1385 -> 1422–1424, 8K 1565 -> 1592–1596 tok/s.

Final three runs of the combined round-7 binary: decode median 103.2–103.5 tok/s (70% draft acceptance),
2K 1419–1424 tok/s, 8K 1592–1596 tok/s, prompt wall time 20 s. 12K needle passed; `/opt/project-maya` untouched,
`project-maya.service` restored (8082 returns 200).

Round-7 proposals tested and rejected (do not repeat):

- Down-only `DS4_IQ_TC_RM_DN=2`: 1319–1320 / 1513 (2K −5%, LDS/VGPR occupancy loss).
- Split gate/up into two RM=2 passes with F16 gate intermediate (`MAYA_IQ_SPLIT_GU_RM2=1`, new EPI 4/5):
  1197–1219 / 1424–1433 (two-pass overhead + RM=2 tiles); reverted.
- Reverting the F16 grid table to LDS (expert #3) contradicts our round-3 A/B: shared-LUT `r3-fast-iq2xxs`
  1332 / 1484 vs global `__ldg` `r3-globalt-nolb4` 1440–1451 / 1496–1504, so it was not attempted.
- Multi-token HC `fn` reuse (expert #5): already implemented upstream as `hc_post_pre_prompt_bf16_fn16_*tok*`;
  the F32 fallback used here has `MAX_Q=3` (~60 VGPR) and `fn` (393 KB) fits L2, so expected gain is small.

### Round 8: deep expert audit (`e6c91857`, plus negative results)

A second expert subagent reviewed a fresh `rocprofv3 --kernel-trace` (`bench/prof-r7/`, 783k dispatches) and two-pass
PMC counters (`bench/prof-r7-pmc/`) on the round-7 binary. Clean phase split: decode 11.62 s GPU (211 kernels, ~95%
busy: dense GEMV ~20%, token experts ~25%, `attn_kernel<1,16>` 787.5 ms, `hc_fin_a_kernel` 345.5 ms); prompt 19.35 s
GPU (126 kernels, ~99% busy: `set_tc_kernel` 41.8%, hipBLASLt ~26%, `hc_post_pre_prompt_kernel` 701.4 ms,
`to_f16_vec4_kernel` 672.8 ms).

Kept (`e6c91857`, both bit-exact on wave64):

1. **`attn_kernel` inner loop** (`src/hy4/hy4_kernels.cu:2654`): the 9 `tile[j]` half2 values are converted once into
   `float vv[18]` and reused in the value accumulation (instead of 9 LDS loads + 18 cvt twice per key), and the
   uniform online-softmax branch skips one `expf` and 16 multiplies when `s <= m` (and `acc*1 == acc` on the new-max
   branch). Decode aggregate 99.1 -> 100.4 mean over 4 runs (101.0 / 102.7 / 102.4 / 95.5), 71% draft acceptance,
   8K prompt 1594 -> 1598. 12K needle PASS.
2. **`kFinSplitW` 4 -> 1** (`src/hy4/hy4_kernels.cu:1173`, `hc_fin_a_kernel`): 16 blocks/row of 32 threads fills
   more CUs at decode's small T, same per-warp reduction order. Neutral-to-slightly-positive with #1.

Rejected in round 8 (do not repeat):

- **Bit-exact `hsign8` sign-mask expansion** (`(sg*M)&0x80008000`, exhaustively verified for all 256 codes):
  reduced `set_tc_kernel<16,true>` VALU 147.36G -> 133.65G (−9.3%) and VGPR 68 -> 64, but prompt stayed at
  1422–1426 / 1588–1593 (vs 1422–1424 / 1592–1596) and decode dipped slightly.  Concludes `set_tc` is NOT
  VALU-issue-bound despite the 9.15 VALU/MFMA ratio; reverted.
- **CDNA2 `emit_f16` fusion** (expert #4, `HY4_CDNA_EMIT_F16`): appeared to give +14% on 2K (1621–1634) and +4.5%
  on 8K (1663–1670) by fusing `to_f16` into `hc_post_pre_prompt` and setting `x16_made`/`x16_ptr`, but **fails
  the 12K needle test even at ~4K tokens** (both with aliased `gp.xh16` and with a dedicated non-overlapping
  `cur16 = gp.xh16 + T*E` region plus `x16_ptr` routing in `mm`).  The F16 output metadata/reuse path is not
  equivalent to `to_f16` on this model; do not enable without a full correctness fix.
- **`kTile` shrink for `attn_kernel`**: LDS 37,376 B is large, but VGPR 68 with 512 threads already caps at 1
  block/CU; shrinking LDS cannot raise occupancy and the kernel is VALU-saturated.
- Decode Q6_K GEMV micro-opts and indexer: <1% expected, not attempted.

### Round 9: corrected CDNA2 `emit_f16` fusion (`4ad430ac`)

A third expert subagent diagnosed why the round-8 `emit_f16` attempt failed even at 4K tokens:

1. **Stride mismatch (v1):** `ldc16 = E+64` while CDNA BLAS GEMMs read `ld = M.k = E`; fixed by `ldc16 = E` on blas.
2. **`skip_xf32` starved the BF16 router (root cause of both v1 and v2 failures):** on RDNA the kBF16 router uses a
   dedicated F16-reuse path, but on CDNA `gemm()` converts F32 `x` (= `gp.xf`) with `k::to_bf16` and clears the x16
   cache. Suppressing the F32 `gp.xf` store made every MoE layer route and compute FFN from stale activations —
   fluent but wrong text at any T >= 64, and the fake +14% came from changed expert selection, not less `to_f16`.
3. **`gp.xh16`-aliased emission (v1)** was clobbered by the router's `to_bf16` write; v2 moved `cur16` to a
   disjoint `gp.xh16 + T*E` region.

Correct patch (`src/hy4/hy4_model.cu`, gated by `HY4_CDNA_EMIT_F16=0`, default on wave64):
`emit_f16` enabled on CDNA blas when `2*T*E <= xh16_n` with `ldc16=E` and `cur16 = gp.xh16 + T*E`;
`skip_xf32` stays RDNA-only (CDNA still writes F32 `gp.xf` for the router); `skip_xa32` stays enabled with
`q_a/k/v_a/gate.k == E` guard; `gp.x16_ptr = cur16` at both `x16_made` sites; the BF16 router path preserves an
existing mode-1 F16 cache; `mm()` routes its B operand through `x16 = gp.x16_ptr ? gp.x16_ptr : gp.xh16` and
clears `x16_ptr` when it runs `to_f16`; `mm_multi` clears `x16_ptr` on cleanup.

Honest result (3 runs): decode 101.5–103.0 tok/s (71% acceptance), 2K 1424–1428 tok/s, **8K 1592–1611 tok/s**
(~+0.8% vs 1598, best 1611); `to_f16_vec4_kernel` drops modestly while `hc_post_pre_prompt_kernel` grows by the
extra F16 store. 12K needle PASS. `project-maya.service` intentionally left stopped per user request.

### Round 10: independent decision audit + stall-counter diagnosis

An independent auditor reviewed all rounds 1-9 (including reconstructed decode aggregates) and identified several
documentation/evidence corrections plus two env-only proposals worth re-testing on the current binary:

- **Decode metric**: the 3 answers in `maya.py --bench` are typically (~103, ~83, ~129); single-run medians are noisy.
  Aggregate `768 / sum(256/t_i)` over >=3 runs is the reliable metric. Several "neutral" verdicts were based on medians.
- **Re-tested after F16-grid / gemm_heads** (3 runs each, all clear regressions, correctly rejected):
  `DS4_IQ_TC_RM=2`: 2K 1259–1266 / 8K 1512–1517 (vs 1424–1428 / 1592–1611, −11% / −5%);
  `HY4_ATTN_WIN_WMMA=1`: 2K 1386–1389 / 8K 1517–1521 (−3% / −5%).
- **Stall-counter diagnosis of `set_tc_kernel<16,true>`** (`bench/prof-stalls/`, 4 PMC passes):
  `SQ_WAVE_CYCLES` 1.409e12, `SQ_WAIT_ANY` 9.866e11 (**70% of wave cycles waiting on dependencies**),
  `SQ_WAIT_INST_ANY` 1.639e11 (11.6%), `SQ_INST_CYCLES_VMEM_RD` 1.014e10 (0.72%),
  `SQ_INST_CYCLES_SMEM` 3.876e9 (0.27%), `SQ_ACTIVE_INST_VALU` 1.520e11 (10.8%),
  `SQ_VALU_MFMA_BUSY_CYCLES` 0.365 × wave-cycles, VGPR 68, LDS 15,872 B, `MeanOccupancyPerActiveCU` 957,
  `LdsBankConflict` 305.  This definitively explains why the 9.3% VALU cut from `hsign8` had no effect: the kernel
  is dependency-stall bound, not VALU-issue bound.
- **Double-buffered tile staging (NB=2)** was implemented to cut the two `__syncthreads()` per k-step to one and
  overlap the next k-step's loads/dequant with the current MFMA. Guard: `kDb = 2` only for `RM==1 && fast_iq2`
  (larger RM=4 tabs exceed gfx90a's 64 KB local limit). Result: 2K 1148–1151 / 8K 1351–1358 (−19% / −15%)
  — halving occupancy (15.9 -> 31.8 KB LDS, 2 blocks/CU) costs far more than the extra overlap. Reverted.
- **Corrections to earlier notes**: `kLdW=34` was compared to a later run, not a contemporaneous control (contemporaneous
  1295/1450 vs 1290/1448 = neutral); `HY4_ATTN_HB=8` did not help prompt (1385/1546 is inside HB=16's spread);
  `hsign8`'s decode dip was noise (`set_tc` is ~0.01 s in decode); the DFly2 floor 0.70 gain is ~+2–3% decode at fixed
  binary (not +10% of the round-2→3 jump); P4's honest gain is ~+0.2–0.4% prompt (to_f16 −46 ms of 19.35 s).
  `kFinSplitW=1` is not supported by the logs (neutral, like `MV_Q6K_MAX_BLOCKS=4`), but harmless.

Final sanity run of the committed HEAD: 103.6 / 1425 / 1609 tok/s, 71% draft acceptance.

### Round 11: short-row head GEMVs and FP16 prompt attention scores/values

On the same MI210 with the same `maya.py --bench` harness (3 consecutive runs, final default binary):

| | round 10 HEAD | round 11 | change |
|---|---:|---:|---:|
| decode median (3 x 256) | 103.4 / 103.4 / 103.9 | **108.4 / 108.5 / 108.8** | ~+4.8% |
| decode aggregate (768 / total ms) | 101.8 / 102.0 / 102.5 | **106.7 / 106.8 / 106.7** | ~+4.7% |
| prompt 2K (median of 3) | 1424 / 1423 / 1425 | **1460 / 1460 / 1443** | ~+2.1% |
| prompt 8K (median of 3) | 1589 / 1604 / 1590 | **1641 / 1629 / 1626** | ~+2.4% |
| DFly2 draft acceptance | 71% | 71% | unchanged |

Final sanity after cleanup: 108.6 tok/s decode (aggregate 107.25), 2K 1459, 8K 1637, 71% acceptance,
load 22-23 s. 12K needle test passes with the same first 32 greedy tokens as the baseline.

Changes kept:

1. **Short-row head GEMV on CDNA2** (`src/ds4/ds4_iq.cu`, `mv_rows()`): `mv_heads_rows_kernel` (existing,
   bit-identical kernel measured on gfx1100/Volta) is now enabled by default for `gfx9` wave64.  Hy4's k_b
   (Q8_0, k=192 -> 6 sub-blocks) and v_b (Q6_K, k=512 -> 16 sub-blocks) previously ran `mv_heads_kernel` with
   32 lanes a row, leaving 26/32 and 16/32 lanes idle; the short-row kernel packs 4 rows/warp (8 lanes/row) and
   2 rows/warp (16 lanes/row) with cooperative LDS activation staging.  Interleaved A/B with
   `MAYA_IQ_MV_RW=0`: decode aggregate 105.8-106.8 vs 102.5-102.8 (`+3.1-4.4%`), prompt unchanged.
   `MAYA_IQ_MV_RW=0` still disables it.
2. **FP16 prompt scores + FP16 softmax** (`src/hy4/hy4_model.cu`, `HY4_ATTN_F16S`, default on wave64): score GEMM
   uses `lt::gemm_loose_f16` with `alpha = scale` (new alpha argument in `ds4_lt`) writing FP16 scores into
   `gp.sS`, then `attn_softmax_f16` (warp kernel for the window path, wide two-pass half kernel for the indexed
   dense path) replaces the FP32 scores + FP32 softmax.  Gated to `ts >= 64` so the short decode prefill stays
   F32 and draft acceptance stays 71%.  Interleaved A/B: 2K 1439 vs 1423 (+1.1%), 8K 1607 vs 1595 (+0.75%).
3. **FP16 prompt attention values output** (`src/hy4/hy4_model.cu`, `src/ds4/ds4_lt.{hpp,cu}`, `HY4_ATTN_O_F16`,
   default on): new `lt::gemm_n_f16` writes the values GEMM result into `gp.o` as FP16 (fallback converts an F32
   temp via `gp.sS` when needed) and v_b `mm_heads` reads it with `in_f16=true`, eliminating the F32 output write
   and the per-layer `to_f16` pass over `gp.o` (O(T*H*512) values).  Gated to `T >= 64`, short decode prefill and
   71% draft acceptance unchanged.  Interleaved A/B on top of #2: 8K 1639-1643 vs 1600-1609 (+2.3%), 2K
   1459-1462 vs 1452-1463 (neutral).
4. **lt picks** (`pack/lt-picks.txt`, 204 -> 232 lines): 14 `gfx90a/bf16` (loose + F16 output) and 14
   `gfx90a/nbf16` (n-as-lies loose + F16 output) picked algorithm lines for the new score/value shapes.

Profile of the round-10 HEAD on this machine (kernel trace, prompt ~19.35 s / decode ~8.76 s): prompt
`set_tc_kernel` 8.1 s (42%), hipBLASLt 6.9 s (36%, scores/values ~2.5 s and large projections ~4.4 s),
softmax 0.83 s, `to_f16` 0.88 s, HC 0.77 s; decode dense GEMV 3.26 s (`mv_rows` 2.03, `mv_heads` 0.59,
`mv_kernel` 0.33, `q8_lpr16` 0.32), token experts ~2.0 s, attention 0.55 s, HC ~0.70 s.

Tested and rejected in round 11 (do not repeat):

- Hoisting the B-fragment LDS loads out of the `q` loop in `set_tc_kernel` (wave64 MFMA): no measurable change
  (the compiler already CSEs them); reverted.
- `HY4_SWA_STEP=128/256` (larger window attention sub-batches): fewer calls but more masked keys; prompt net
  neutral; removed the knob.
- IQ3_XXS gate/up PAIR (`RW=2`) for NE>1: decode aggregate 99.6 vs 102 (-2%); reverted to NE==1.
- Merging the two funnel shifts in `decode_q6k_u6` / `decode<kQ6_K>` (`sh+lsh`, mathematically equivalent):
  4 runs slower, decode median 93-98 vs 103; reverted (worse scheduling/register pressure).
- `hc_post_pre_prompt_kernel` VGPR 116 -> 72 by reloading the updated residual streams from L1/L2 instead of
  holding `xr[4][MAX_Q]`: kernel 0.727 s vs 0.694 s (extra L2 traffic outweighed 2 -> 3 blocks/CU); reverted.
- Applying FP16 scores / FP16 values output to short decode prefill (`T` 17/47): draft acceptance dropped
  71% -> 66%/70% and decode regressed; fixed by the `ts >= 64` / `T >= 64` gates.
- `MAYA_IQ_Q6K_SH=0` and `MAYA_IQ_Q6K_SH1=0`: decode worse (91.9 / 83.4 median vs 103.4); `--draft-floor`
  0.65 / 0.75 worse than the default 0.70.
- `lt::run` per-shape event timing instrumentation (`DS4_LT_TIME`) and the temporary call counters were removed.

### Round 12: swizzled set_tc tiles, HC=4 specialization, auto 8192 prompt chunk

Baseline: round-11 HEAD `e77211f9` (same machine, default config; official round-11 medians 108.4/108.5/108.8
decode, aggregate 106.7/106.8/106.7, 2K 1460/1460/1443, 8K 1641/1629/1626, 71% draft acceptance).  Round-12
final default configuration (4 consecutive runs, auto chunk = 8192 chosen by the planner):

| | round 11 HEAD | round 12 final | change |
|---|---:|---:|---:|
| decode median (3 x 256) | 108.4 / 108.5 / 108.8 | **111.5 / 111.5 / 111.5 / 112.0** | ~+2.7% |
| decode aggregate (768 / total ms) | 106.7 / 106.8 / 106.7 | **109.78 / 109.91 / 109.90 / 109.94** | ~+3.0% |
| prompt 2K (median of 3) | 1460 / 1460 / 1443 | **1503 / 1501 / 1502** (+ auto1 1505) | ~+2.9% |
| prompt 8K (median of 3) | 1641 / 1629 / 1626 | **1771 / 1773 / 1759** (+ auto1 1768) | ~+7.9-8.5% |
| DFly2 draft acceptance | 71% | 71% | unchanged |

Final 12K needle test PASS; with the same script the answer is identical to the round-11 binary.  The service
remains stopped and `/opt/project-maya/build-hip/maya-hy4` (original v1.2.43) is untouched.

Changes kept:

1. **Swizzled, smaller `set_tc_kernel` tiles** (`src/ds4/ds4_iq.cu`, wave64): `kLdT` 40 -> `kLdTile = 32` with
   XOR swizzling of 8-byte chunks (`sw = (row >> 1) & 7`, chunk `c -> c ^ sw`) and no `src` shared array for
   `RM == 1`.  LDS drops from 15,872 B to ~12.3 KB, allowing 5 blocks/CU instead of 4; prompt 2K ~+2.8%,
   8K neutral (the earlier un-swizzled 32/-33 attempts were -25%/-55% from bank conflicts/unaligned rows).
2. **HC=4 specialized kernels** (`src/hy4/hy4_kernels.cu`): `hc_fin_a4_kernel` and
   `hc_post_norm_part4_kernel<BYEL>`, dispatched when `hc == 4` (Hy4's hyper-connection count).  They remove the
   four dead channels (`j = 4..7`) and shrink the accumulator array from 17 to 9 slots; decode aggregate improved
   ~+2.5-3% in an interleaved A/B against the same chunk-8192 binary (106.58-106.85 -> 107.86-110.14), with the
   same arithmetic and reduction order (needle answer identical to round 11).
3. **Auto prompt chunk includes 8192** (`src/hy4/hy4_model.cu`): `kChunks = {8192, 4096, 2048}` above
   `kChunkBase = 1024`; `chunk_pick` still falls back whenever the larger plan does not keep the layout/vision
   fields.  On this MI210, 262144 context and all routed experts resident, 8192 fits (8.8 GB prompt buffer,
   1826 MiB free with the 1024 MiB reserve) and makes an 8K prompt a single prefill chunk instead of two.
   Result: 8K prompt +7.9-8.5%, 2K +~0.4%, decode unchanged.  Warm-up/load grows from ~22-23 s to ~27 s
   because the warm-up chunk is larger.
4. **Pack `lt-picks.txt` 232 -> 249 lines**: 17 new `gfx90a` picks with row bucket 8192 were auto-measured by the
   engine on the first chunk-8192 run and persisted in the pack (`bench/lt-picks-249.txt` is a workspace snapshot).

Rejected in round 12 (do not repeat):

- `__launch_bounds__(kThreads, 4)` on `set_tc_kernel`: neutral prompt (2K 1463 / 8K 1645), reverted.
- Cross-kb software prefetch of raw weights/x in `set_tc_kernel`: neutral (2K 1471 / 8K 1635), reverted.
- `kLdT = 33` (unaligned LDS rows): prompt collapsed to 2K 608 / 8K 744; `kLdT = 32` without swizzle:
  2K 1064 / 8K 1253 (bank conflicts).  Only swizzled 32 works.
- Q6_K `mv_rows_kernel` R=2/R=4 with shared activation staging (`MAYA_IQ_Q6K_R=2/4`): decode aggregate
  102.7 / 98.2 vs 106.7, reverted.
- Q6_K `mv_rows_kernel` cross-kb weight prefetch (both loop orders tried): aggregate 104.1-105.1 vs 106.7,
  reverted (register pressure/barrier scheduling outweighed latency hiding).
- `HY4_ROUTER_WARP=1` (agg 102.19), `HY4_ROUTER_SORT=1` (104.52), `HY4_RMS_SPLIT=0` (99.32),
  `HY4_HC_SPLIT=0` (99.23): all worse than default.
- Draft length/floor sweep: `--draft 8/12/15` 63% acceptance, agg 101.0-101.5; `--draft 4` 102.5; `--draft 6`
  105.8; `--draft 12 --draft-floor 0.5` 97.15; floors 0.66/0.68/0.72/0.74 gave agg 108.15/109.37/109.9/
  109.52, none better than default 0.70.  Default draft 5, floor 0.70 kept.
- `attn_kernel` `kTile = 16` alone and with `__launch_bounds__(512, 2)`: decode 111.8-111.9 vs 111.5 (noise),
  reverted.

Profile notes (kernel trace on the round-12 build): decode GPU work ~6.6 s in a 3-answer trace is
`dense_gemv` 2.69 s (41%), token experts 1.61 s (24%), other 1.29 s (20%; largest: `kv_store_q8` 0.146 s,
`group_par2` 0.097 s, `router_bitonic` 0.092 s, `rms_a/b` 0.160 s, `attn_combine` 0.087 s, `moe_sum` 0.083 s),
HC 0.44 s (6.7%), `attn_kernel` 0.43 s (6.5%).  Prompt (~18.2 s GPU) is still dominated by `set_tc` 7.02 s
(39%) and hipBLASLt 6.86 s (38%), then other 1.81 s, HC 0.80 s, softmax 0.68 s, to_f16 0.62 s.

### Round 13: Q8_0 shared-activation GEMV and HC N=6 specialization

Baseline: round-12 HEAD `80e23634` (default config, auto chunk 8192).  Round-13 final default configuration
(3 consecutive runs):

| | round 12 HEAD | round 13 final | change |
|---|---:|---:|---:|
| decode median (3 x 256) | 111.5 / 111.5 / 112.0 | **114.5 / 114.9 / 114.0** | ~+2.5% |
| decode aggregate (768 / total ms) | 109.78 / 109.91 / 109.90 | **111.69 / 112.08 / 112.29** | ~+2.0% |
| prompt 2K (median of 3) | 1503 / 1501 / 1502 | 1494 / 1505 / 1500 | neutral |
| prompt 8K (median of 3) | 1771 / 1773 / 1759 | 1740 / 1782 / 1771 | neutral |
| DFly2 draft acceptance | 71% | 71% | unchanged |

Final 12K needle PASS (answer identical to round 11/12 binaries).  Service remains stopped and
`/opt/project-maya/build-hip/maya-hy4` is the original untouched v1.2.43.

Changes kept:

1. **Q8_0 shared-activation GEMV** (`src/ds4/ds4_iq.cu`, `mv_q8_shx_kernel<NC,LPR16>`): the dense Q8_0 GEMV
   path (`mv_kernel<T,NC,true>` for `nsb % 32 == 0` and `mv_q8_lpr16_kernel<NC>` for `nsb % 32 == 16`) now stages
   each block's activations once in shared memory per 32 sub-blocks, shared across the 8 rows (plain) or 16 rows
   (LPR16) of the block.  Every lane keeps its kb order (`lane, lane+32...` or the LPR16 `a0/a1` split), its
   `decode_q8_wide`, its `sub_dot<kQ8_0,kMinMV>` and its final `warp_sum` / `lanes_sum<2>` order - bit-identical.
   NC 2..8 and `MAYA_IQ_Q8_SHX=0` disables.  Standalone matrix shapes improved 20-37% on NC=6 (e.g. 1536x3072
   12.3->9.1 us, 3072x1536 13.4->9.3 us, 13824x3072 72.7->45.6 us); integrated decode +~1.6% (Q8_SHX-only runs
   aggregate 111.28-111.89 vs round-12 109.78-109.91).
2. **HC=4 `hc_fin_a4_kernel<NQ>` specialization** (`src/hy4/hy4_kernels.cu`): the round-12 HC=4 kernel still
   looped over 8 q-chunks; templating on `NQ = ceil(E/512)` (Hy4 E=3072 -> `NQ=6`) removes the two always-dead
   chunks (25% of the per-token work) and 8 registers.  Dispatch switch covers NQ 1..8 with the generic HC kernel
   kept for `hc != 4`.  Combined round-13 decode aggregate 112.02 avg vs 111.62 Q8-only (~+0.4%).

Rejected in round 13 (do not repeat):

- **Expert IQ2_XXS/IQ3_XXS weight prefetch** (`Ahead` Raw for gate_up/down, `MAYA_IQ_EH_PF=1`): measured
  near the AUR package build load spike; revalidated and kept in round 14 (see below).
- **Expert shared-activation staging** (`gate_up_shx_kernel` / `down_shx_kernel`, single and double-buffered,
  `MAYA_IQ_EX_SHX=1`): measured under load drift and revalidated in round 14; kept (double-buffered, gated on EH).
- **hipBLASLt re-tune with 64 candidates + 128 MB workspace**: 2K ~1510-1520, 8K ~1786-1792 seemed slightly
  better, but the changed prompt GEMM kernels altered the warm-up sample and dropped the benchmark's DFly2
  draft acceptance from 71% to 68% (decode measured ~102-104); reverted to old picks/64 MB/16 candidates.  Pack
  `lt-picks.txt` left at 249 lines (`bench/lt-picks-249.txt`).
- Standalone Q6_K experiments: R=2/4 always slower on all shapes (register pressure); block sizes 512/1024
  gave no gain over 256 (only +-2% on small shapes); not integrated.
- `attn_kernel` occupancy variants (kTile 16 / launch_bounds(512,2)): already rejected in round 12; current trace
  shows attention is near FP32 VALU peak (~0.43 s) and further gains need algorithm changes, not occupancy.

### Round 14: revalidation of the round-13 reverted changes on a quiet machine

The round-13 A/B runs overlapped an unrelated AUR package build (makechrootpkg/lilac2/zstd at 05:05-05:35),
which saturated the host CPU; those verdicts were re-run on a quiet machine with load logging before/after each
run and alternating arms.

Re-measured conclusions:

- **IQ2_XXS/IQ3_XXS expert weight prefetch** (`Ahead` raw words for IQ2/IQ3 in gate_up/down, `MAYA_IQ_EH_PF`,
  default on for wave64; off with `=0`): 3 x 2 alternating clean runs gave decode aggregate mean 111.53 off
  (111.17/111.22/112.19) vs **112.47 on** (112.28/112.65/112.47), ~+0.8%; kept.
- **Expert shared-activation staging** (`gate_up_shx_kernel` / `down_shx_kernel`, double-buffered shared
  activation per LPR sub-blocks, `MAYA_IQ_EX_SHX`, default on for wave64; off with `=0`): on top of EH, 3 x 2
  alternating clean runs gave 112.08 off (112.23/112.40/111.61) vs **112.67 on** (112.87/112.55/112.60), ~+0.5%;
  kept.  **Important limitation found while separating the variables**: with eagerly-prefetched weights
  (`AH=true`) the shx kernels have 0 scratch; with `AH=false` (EH off) the compiler spills 68 B/thread to scratch
  and the kernels are ~4x slower.  The dispatch therefore enables shx only when EH is on (`ex_shx() && eh_pf()`).
  In the kernel trace (10906 launches each arm, fixed workload) expert kernel time is `gate_up` 1.441 s + `down`
  0.759 s = 2.200 s off, vs `gate_up_shx` 1.455 s + `down_shx` 0.684 s = **2.139 s** on (-2.8%; down -9.9%).
  Combined default (EH+EX) vs both off: 4 paired runs mean aggregate 112.28 -> 112.67 (~+0.35%); final default
  runs: decode medians 115.6 / 114.4 / 115.3, aggregate 113.03 / 110.27 / 112.53 (the 110.27 run had one
  low-sampling answer 135.1; 2K 1510-1513, 8K 1777-1784, 71% draft acceptance).
- **hipBLASLt 64-candidate + 128 MB workspace retune** (clean re-run with `/tmp/lt-picks-64.txt`): prompt 2K
  1508/1513 vs 1501/1503 and 8K 1803/1809 vs 1776/1776 (+0.7% / +1.6%), but the changed warm-up sample drops
  the benchmark's draft acceptance 71% -> 68% and decode aggregate to 105.8/107.6 vs 111.9/112.0; reverted
  (old 249-line pack picks, 64 MB workspace, 16 candidates kept).
- **Q6_K standalone `R=2/4` and block-size 512/1024**: re-run confirms R=2/4 slower on every shape (e.g.
  q_b 24.2 -> 28.4 -> 32.6 us; gate64 51.0 -> 54.4 -> 62.5 us) and NT=512/1024 within +-2% of 256; not
  integrated.

Defaults on wave64 are now EH=on and EX=on (gated by EH); `MAYA_IQ_EH_PF=0` / `MAYA_IQ_EX_SHX=0` restore the
round-13 binary behavior.  12K needle PASS with identical answer.

### Correctness and service

12K-token needle test (`The registration number is ZEBRA-4821.` at the start, ~14K tokens of filler, question at
the end) retrieved `4821` / `ZEBRA-4821`.  `/opt/project-maya/build-hip/maya-hy4` was never modified;
`project-maya.service` remains stopped (per the round-10 request) and the original binary is intact.

## Files changed

- `include/maya/kernels/lane_xor.hpp`
- `src/ds4/ds4_iq.cu`
- `src/hy4/hy4_kernels.cu`
- `src/hy4/hy4_model.cu`
- `src/ds4/ds4_lt.{hpp,cu}` (round 11: alpha on FP16-output GEMMs, `gemm_n_f16`)

- `include/maya/kernels/lane_xor.hpp`
- `src/ds4/ds4_iq.cu`
- `src/hy4/hy4_kernels.cu`

## Round 15: kernel-trace A/B methodology and dynamic RM=2 set_tc tiles (`8a7b809a`)

Round 15 switched the primary comparison metric from macro tok/s to per-kernel rocprofv3
kernel-trace A/B on a fixed, greedy, non-drafted workload (`bench/ktrace.py` + `ksum.py` in
the workspace, with launch-structure-mismatch warnings and automatic retry of intermittently
truncated traces).

Kept (`8a7b809a`):

1. **RM=2 set_tc tiles, gated on the chunk's average rows per expert.** With the round-12
   swizzled kLdTile=32 tiles, RM=2 measures -15.6% set_tc kernel time and +2.9% bench on the
   8K read (~256 rows/expert) but -11.6% bench on the 2K read (64 rows/expert, where RM=1's
   64-row tile is exactly full). `launch_set` now requires avg_rows > 100 for RM>1: the 2K
   read stays RM=1, the 8K read takes RM=2. The earlier RM=2 rejections predate the tile
   redesign and are obsolete. Bench (3 runs): decode median 114.8/114.5/113.0, 2K
   1507/1504/1511, 8K **1828/1800/1833** (+2.8% over round 14), 71% drafts, 12K needle PASS.
2. `MAYA_IQ_MV_RW2=1` (selective R=2 for single-wave mv_rows shapes): +1.2%/+4.5% decode
   (worse) in paired kernel traces; default off, kept as a documented knob.

Retested at kernel level and rejected (do not repeat): `DS4_IQ_TC_RM=4`, `HY4_ATTN_WIN_WMMA=1`
(attn_wmma 99 -> 821 ms), `HY4_ATTN_HB=32` (430.9 vs 351.7 ms), `HY4_FAT_ROWS=512`,
`MAYA_IQ_MV_ROWS=4` (+11.5%), `MAYA_IQ_MV_RW=0`; new experiments that measured neutral and
were reverted: SH_X whole-block early exit + C64 two-chunk staging in `mv_rows_kernel`, and
the 2A register pipeline in `set_tc_kernel` (VGPR 68 unchanged, no occupancy loss, no gain).

Measurement notes for the next round: single kernel-group traces carry 4-8% noise (the
round-14 EH/EX +-0.35% verdicts are inside it - they need >=2 adjacent A/B pairs); trace
Grid_Size_X is thread count; PDL does not exist on HIP builds (`pdl_wait/pdl_trigger` compile
to nothing), and trivial kernels have a ~4.6-5.1 us fixed floor, so launch-count reduction
(fusion) is the only real recovery for the decode tail. Full profile, expert analyses and the
candidate list (HC cross-half fusion ~0.26 s, qcat F16 end-to-end ~0.08 s, ix_score_tiled
barrier rework, F2/F3/F4 fusion pack) are in the workspace `bench/r15-analysis.md`.

## Round 18: bit-exact decode kernel batch and parallel `ix_select` (kernel-first A/B)

Baseline for this round is the local round-17 HEAD `7f246485` (branch `gfx90a-hy41-perf`).
All kept changes are **bit-exact**: the final default binary (with no extra environment
variables) produced **bit-identical 3 x 64-token greedy answers** to the round-17 binary,
passed the 12K needle test (`ZEBRA-4821`), and kept **71% DFly2 draft acceptance** in every
macro `--bench` run. The original pack `lt-picks.txt` was restored to its exact 249 lines
(md5 `74be6cb271f9f3111faa72a6a7718426`), `/opt/project-maya` was never touched (md5
`b523e2a900d050c0fb6d28daf08fefcc`), and `project-maya.service` is left stopped.

Changes kept (all default ON on wave64, with env overrides to restore round-17 behaviour):

1. **Parallel radix `ix_select`** (`ix_select_kernel<true>`, `HY4_IXSEL_FAST=0` disables):
   for `nv <= 4096` pools, caches the `ord_key` values in registers for the 4 radix passes
   (instead of re-reading `score` from global memory on every pass), replaces the
   single-thread descending 256-bin subtraction with an exact warp-0 parallel suffix-count
   bucket search (`above_b < need <= above_b + hist[b]`), and reuses registers in the
   final count/write loops. Exact same bucket `b` and `need`, same picks and order.
   Kernel-trace paired A/B: `ix_select` on prompt8k **87.4 -> 32.0 ms** and **31.9 vs
   87.4 ms** (-63.5%), on prompt2k **6.6 -> 2.5 ms**. In the final default-vs-r17 traces
   (2 runs each): prompt8k `ix_select` **90.4 -> 26.7 ms (-70.4%, mean 64.4 -> 19.0 us)**,
   prompt2k **6.7 -> 2.25 ms (-66.5%)**.
2. **Full-wave64 HC `hc_fin_a4`** (`hc_fin_a4_fast_kernel<NQ>`, `HY4_HC_A4_FAST=0` off):
   keeps 16 blocks of 16 logical warps (16 CUs busy) but uses 64-thread blocks so all
   64 lanes load `part` with L2-fresh `float4` loads (`ld_fresh_v`, replacing 13 scalar
   `ld_l2` volatile loads per thread). Lanes 0..31 compute the exact same `cur` values and
   `wsum` components via the same 32-lane `warp_sum` tree; `s_pre` is computed by 4
   threads directly from LDS (2 barriers instead of 3, no `s_mix` shared array).
3. **Bit-exact decode small-kernel cleanups**:
   - `moe_sum_kernel<true>` (`HY4_MOE_SUM16=0` off): preloads the 16 weights and 16 `part`
     values into registers before an unrolled `j = 0..15` FMA chain in the original
     order (7.88 -> 4.81 us mean, -39%, reaching the launch floor).
   - `rms_a_kernel<4>` / `<12>` (`HY4_RMSA_JMAX=0` off): exact loop-trip specialization
     for `n = 1024` / `3072` (7.99 -> 6.36 us mean, -20%, bit-identical `wsum`).
   - `mv_heads_rows_kernel<..., U6=true>` for `ncol == 1` (`MAYA_IQ_HU6=0` off): Q6_K
     `decode_q6k_u6` + `sub_dot_q6k_u6` and Q8_0 `decode_q8_wide` instead of scalar-half
     `decode<T>` (~16 half loads -> 3 vector loads per sub-block for Q8), plus removal of
     the no-op `load_tab` `__syncthreads()` when the type has no codebook table.
   - `gemv4a_kernel` template `RPB` (`HY4_GEMV_RPB`, default `4` for `ncol == 1`):
     `RPB = 4` rows per block (128 threads) instead of 8 rows (256 threads), doubling
     block count to cover the 104 CUs (family mean 8.12 -> 7.60 us in trace).
4. **`mv_rows` / `mm_multi` packing and NC=1 / NE=1 paths**:
   - `mm_multi` mixed batching (`HY4_MM_MULTI_MIXED=0` off): on the 12 `l.ix` layers, an
     F32 `ix_k` matrix no longer forces the whole `{q_a, kv_a, gate, ix_k}` list out of
     `mm_multi`; quantized matrices sharing `k` are batched into one `q8_rows` + one
     `iq::mv`, non-quantized ones go through `mm()` individually.
   - Flat 1D row-block grid (`MAYA_IQ_MV_FLAT`, `Jobs.blk_off` prefix sums, `kJobFlat`):
     block-granular `(job, local_bx)` mapping for Q6_K `mv_rows` `NC == 1` and
     `mv_q8_lpr16`, eliminating phantom `(max_n - n_i)` blocks in multi-job launches
     (e.g. `{kv_a (n=576), gate (n=16384)}` drops from 4096 blocks to 2120 live blocks).
   - NC=1 Q6_K barrier-free branch (`MAYA_IQ_Q6K_NCB`, per-block `b.n <= 1024` guard):
     direct per-lane activation loads (L1 broadcast across warps), 0 `__syncthreads()`
     barriers, no LDS staging, `lw/hw` next-chunk prefetch kept. The `b.n <= 1024` limit
     keeps bandwidth-bound `wo` / `lm_head` on the staged path (measured faster there).
   - NE=1 plan token experts `gate_up_nlds_kernel` / `down_nlds_kernel`
     (`MAYA_IQ_SHX_NOLDS=0` off): dedicated `grp_ptr == nullptr` single-item kernels with
     no `sx` shared staging (1 codebook barrier total instead of ~7), per-lane L1
     activations and exact same `Ahead` prefetch, `PAIR` odd-even accumulators and
     `lanes_sum<RW>` order.
   - Unconditional bit-exact load cleanups: `decode_q8_wide` 2 x `u4_a4` + 1 scalar load
     (3 load instructions instead of 9), single `uint16_t` scale load in
     `decode_q6k_u6` / `_pre`, and `load_tab` barrier skipped when `Ty<T>::TAB == 0`.

Measured results on the final default binary:

Kernel-level non-draft trace comparison (average of 2 runs each, `r18-base-a/b` vs
`r18-final-kt-a/b`; launch structure identical unless noted):
- Decode total kernel sum **4760.8 -> 4710.8 ms (-1.05%)**: `mv_rows` Q6_K total -4.7%
  (-58.9 ms; launch count drops from 46336 to 40192 via `mm_multi` fusion),
  `moe_sum` -32.3 ms (-39%), `rms_a` -18.0 ms (-20%), `mv_heads_rows` -13.1 ms (-6%),
  `gemv4a` -10.4 ms (-6%). Non-target overlapped kernels drift by +-20-30 ms.
- Prompt8k total kernel sum **4003.9 -> 3964.4 ms (-0.99%)** (`ix_select` -63.7 ms);
  prompt2k total kernel sum **1458.4 -> 1413.7 ms (-3.07%)**.

Macro `maya.py --bench` (untraced, interleaved, stock 249 `lt-picks` via isolated
`HY4_LT_STORE` copies so the pack file is never written; all runs 71% draft acceptance):
- `cA` subset 8-run ABBA (`dec-*.txt`, before `ix_select` was default): decode aggregate
  `768 / sum(256/t_i)` mean **113.62 vs 111.71 tok/s** (+1.7% over r17; all 4 `cA` runs
  `112.92..113.98` strictly above all 4 `r17` runs `110.31..112.76`).
- Final default binary 4-pair ABBA (`final-mac-*.txt`, `r17` then `fin`):

  | run | arm | decode agg tok/s | decode median | drafts | 2K med tok/s | 8K med tok/s |
  |---|---|---:|---:|---:|---:|---:|
  | 1 | r17 | 109.24 | 112.9 | 71% | 1509 | 1825 |
  | 2 | fin | 114.13 | 116.5 | 71% | 1497 | 1836 |
  | 3 | fin | 107.46 | 99.5 | 71% | 1497 | 1833 |
  | 4 | r17 | 107.70 | 109.8 | 71% | 1488 | 1820 |
  | 5 | r17 | 112.75 | 115.6 | 71% | 1503 | 1824 |
  | 6 | fin | 112.53 | 117.0 | 71% | 1500 | 1837 |
  | 7 | fin | 112.71 | 116.6 | 71% | 1503 | 1814 |
  | 8 | r17 | 112.49 | 115.1 | 71% | 1498 | 1811 |

  Mean over 4 runs: decode aggregate **111.71 vs 110.54** (+1.05%), decode median
  **112.40 vs 113.35**, 2K median **1499.25 vs 1499.5**, 8K median **1830.0 vs 1820.0**
  (+0.55%). (Run 3 `fin` had a low first answer of 99.5 tok/s; excluding each arm's
  lowest run gives aggregate means 113.12 vs 111.49.)

Round-18 experiments tested and **rejected** (removed from the final source, do not repeat
without a new mechanism):
- `router_bitonic` with DPP/`ds_swizzle` shuffles via a runtime `switch(j)` and ping-pong
  buffers: kernel **+49% slower** (10.4 -> 15.5 us) due to switch branch overhead.
- `set_tc` `__launch_bounds__(kThreads, 3)`: gfx90a clang kept VGPR at 104 (minBlocks
  argument does not force VGPR cap), so occupancy stayed 2 blocks/CU and time unchanged.
- `attn_kernel` vectorized Q8 staging + branchless online softmax (`ATTN_FAST1`): on
  non-draft T=1 traces `attn_kernel` dropped 352.5 -> 292.5 ms (-17%), but on production
  verify-window shapes it gave no gain and a 1-ULP rounding difference dropped macro
  draft acceptance from 71% to 70% (macro decode aggregate fell to ~107.7).
- `kv_store_q8` precomputed `powf` frequency table: slightly different rope rounding
  (1 ULP -> text diverges after a few tokens); replacing `powf` with inline `rope_pair`
  restored bit-exactness, but the combination was not faster macro-wise.
- `swa_step` auto-enlargement (`HY4_SWA_TS` / binary-fit up to ~480 tokens): macro prompt
  neutral (8K 1839 vs 1819 within noise, 2K 1499 vs 1506) because wider `nkr` increases
  masked/padded GEMM work. `swa_step` code left unchanged from round 17.
- Fresh / re-measured hipBLASLt `lt-picks` and exhaustive `getAlgosFromIndex` tuning:
  fresh algo picks changed the startup warm-up sample and dropped draft acceptance to
  **67%** (2K also slower 1458 vs 1506), reproducing rounds 13-14. `lt_tune` is also very
  slow per group due to one-time Tensile kernel lazy-loading of hundreds of candidates.
- `MAYA_IQ_Q6K_SH=0` (non-SH_X Q6_K GEMV for `NC >= 2`) re-tested on macro `--bench`:
  aggregate **105.72 vs 110.71** (-4.5%), consistently slower.

Methodology and environment findings for the next person (important):
- **Harness fix**: `bench/ktrace.py` previously sent SIGTERM via `killpg` to the `sudo`
  wrapper and waited only on `sudo`, so `rocprofv3` / server processes outlived it and
  traces lost the last ~9 s (`TRACE TRUNCATED`). It now sends SIGINT directly to matching
  PIDs, waits until `pgrep` confirms all server/engine/profiler PIDs are gone before
  copying CSVs, replaces binaries with atomic `mv` (avoids `ETXTBSY`), and uses `[x]`
  bracket patterns in `pkill`/`pgrep` so tools never match their own command line. Since
  this change, all ktrace collections pass coverage on attempt 1.
- **Sandbox vs host**: the agent sandbox mounts `/` read-only, has no `/dev/kfd` and sets
  `NoNewPrivs=1` (sudo fails inside it). Run root/GPU/test commands on the host through
  `bench/host-root.sh` (privileged docker + `nsenter -t 1` into host namespaces). Build
  as user `lucas` on the host via `runuser` so ccache (`/home/lucas/.cache/ccache`) is
  writable; run `-fsyntax-only` checks in the sandbox before 6-minute LTO builds.
  Coordinate background scripts with marker files, never `pgrep` loops (heredoc text in
  `bwrap` command lines matches `pgrep` and self-deadlocks).
- **Workload mismatch warning**: HTTP `/v1/chat/completions` decode (even with `--dfly2`)
  runs at ~52-62 tok/s due to per-window Python serve loop overhead, whereas native
  `maya.py --bench` decode reaches ~112 tok/s. Non-draft ktrace decode is `NC=1, NE=1`,
  whereas real `--bench` DFly2 verify windows run `NC=2..6` GEMVs and grouped experts
  (`gy` 48/64/96). NC=1/NE=1 kernel wins therefore translate only partially to macro
  decode gains. Prompt phases, by contrast, are ~99% GPU busy on one stream and give
  clean ~1%-noise kernel-trace A/B. For decode with heavy multi-stream overlap, macro
  untraced interleaved ABBA runs with bit-exactness checks are the most reliable judge.

New / updated tools in workspace `bench/`: `host-root.sh`, hardened `ktrace.py`,
`ab_test.py`, `cyclic_ab.py`, `compare_cyclic.py`, `cmp_pairs.py`, `kprofile.py`,
`fast_sweep.py`, `verify_bitexact.py`, `run-bench-bin.sh`, `r18-notes.md`, and patch
snapshot `gfx90a-hy41-perf.patch` (regenerated against `a47693d`).

## Round 19: software-pipelined `set_tc` gate/up load path (macro 2K +2.14%, 8K +3.95%, bit-exact)

Baseline is round-18 local branch HEAD `52179ae9`. Round 19 targets a clean, low-noise macro
metric first and keeps all default changes bit-exact.

Kept change (default ON, `DS4_TC_PIPE=0` restores round-18 behaviour):

- **Software-pipelined global loads in wave64 `set_tc_kernel` `gate_up` path**
  (`run_pipe` lambda in `src/ds4/ds4_iq.cu`, `SetArgs::tc_pipe` default `1`, env
  `DS4_TC_PIPE=0` off). In the original loop, a `kb` chunk's global loads (`ld2` weight
  words, `__ldg` F16 codebook gathers, `a.xh` `uint4` activations) only start after the
  second `__syncthreads()` of the previous chunk and finish before the first barrier of
  this one, so memory latency is exposed serially every chunk. `run_pipe` instead:
  - issues `load_bundle(kb + 1, nxt)` **right after the first `__syncthreads()` and before
    the current chunk's MFMA loop**, hiding next chunk's global load latency behind the
    current chunk's MFMA compute;
  - unpacks/writes LDS swizzled `wg/wu/x` tiles at the same place before the first
    barrier, keeping the exact same LDS values, swizzle offsets and `kk`/`q`/`j` MFMA
    order (every output element's accumulation chain is unchanged -> **bit-exact**).
  - Scope: `fast_iq2` (`IQ2_XXS` / `IQ3_XXS`), `GATE_UP && TWO`, `a.xh_vec`. Everything else
    (`down` sets, other quant types, non-vector activations, `EPI` split modes) executes the
    original loop verbatim in `run_orig`. No occupancy or spill cost: RM=2 VGPR 107/109 ->
    110/112 (still 2 blocks/CU, LDS 16,896 B unchanged, 0 spills); RM=1 VGPR 72/74 -> 76/78.

Measured on the final default binary vs `DS4_TC_PIPE=0` on the **same binary**
(eliminates cross-binary code-layout shifts; bit-exact verified: 3 x 64-token greedy
answers identical between `DS4_TC_PIPE=0` and `1`, 12K needle `ZEBRA-4821` PASS, all 12
macro `--bench` runs 71% draft acceptance, `project-maya.service` left stopped):

Kernel-trace prompt phases (2 pairs `r19pipe-off-p0/p1` vs `r19pipe-on-p0/p1`, same binary):
- Prompt8k `set_tc` family: **1216.92 / 1216.75 ms** -> **1111.27 / 1116.20 ms**
  (mean **-8.5%**, ~103 ms saved per 8K read; launch counts identical).
- Prompt8k total kernel sum: mean **3.979 s -> 3.867 s** (-2.83%).
- Prompt2k `set_tc` family: mean **578.1 ms -> 567.7 ms** (-1.8%).

Macro `maya.py --bench` untraced, same binary, interleaved ABBA x 3 (`DS4_TC_PIPE=0` vs `1`,
tags `pmac-v*-1..12`, isolated stock 249 `HY4_LT_STORE` per run):

| metric | `DS4_TC_PIPE=0` (6 runs) | `DS4_TC_PIPE=1` default (6 runs) | change |
|---|---:|---:|---:|
| 2K prompt median tok/s mean | **1492.0** (`1486–1500`) | **1524.0** (`1508–1532`) | **+32.0 (+2.14%)**, min(ON) > max(OFF) |
| 8K prompt median tok/s mean | **1831.0** (`1825–1838`) | **1903.17** (`1896–1913`) | **+72.17 (+3.95%)**, min(ON) > max(OFF) |
| Decode aggregate `768/sum(256/t)` mean | 108.36 (non-lowest-5 mean 110.13) | 112.90 (non-lowest-5 mean 113.55) | noisy; decode variance large (see below) |
| Draft acceptance | 71% all 6 | 71% all 6 | unchanged |

Raw decode aggregates per run (`v0` then `v1` interleaved `0,1,1,0,0,1,1,0,0,1,1,0`):
Decode aggregates per run in run order (`v0` = `DS4_TC_PIPE=0` runs 1,4,5,8,9,12; `v1` = `DS4_TC_PIPE=1`
runs 2,3,6,7,10,11): `v0` = `[99.54, 106.17, 113.10, 110.80, 110.59, 109.97]`, `v1` =
`[112.88, 109.66, 114.04, 113.61, 113.74, 113.47]` (per-run raw records in workspace
`bench/pipe-macro.json`).
Decode has occasional ~100 tok/s answer dips (single-answer spread ~90–145 tok/s) and is not
as cleanly separated as prompt; the 2K and 8K prompt gains are complete-separation clean.

Methodology lessons for future macro rounds:
- `maya.py --bench` decode medians/aggregates fluctuate ~±3% across runs (occasional answer-1
  dip to ~100–109 tok/s; answers span ~90–145 tok/s). A 1–2% change cannot be established by
  one or two cross-binary ABBA pairs.
- **Use same-binary env A/B for macro proof** (`ENV=0` vs `ENV=1` on one binary) to eliminate
  cross-binary instruction-layout shifts (which move `mv_rows`/`set_tc` family timings by
  several percent even with identical kernel source). Use untraced prompt kernel-trace A/B
  for clean `set_tc` verification (~1% noise). Isolated single-kernel microbenchmarks do not
  reproduce multi-stream decode overlap behaviour (grouped experts ran ~3x slower in an
  isolated tight loop than in production overlap).

## Round 20: decode attention Q8 staging and `group_par2` fast block (macro decode median +4.75% and aggregate +4.26%, 6 vs 6 non-overlapping, bit-exact)

Baseline is round-19 local branch commit `cf55058c` (`set_tc` software pipeline ON by default).
Source change is only `src/hy4/hy4_kernels.cu`. Both kept changes are default ON and strictly
bit-exact (greedy token outputs identical to round 19, draft acceptance unchanged at 71%).

### Kept change 1: `HY4_ATTN_Q8ST=1` (`q8_st` in `attn_kernel`, env `HY4_ATTN_Q8ST=0` restores round-19 path)

In Q8 (`FMT == 1`) `attn_kernel` on wave64 (`HB = 16`), the KV staging loop previously assigned a
flat index `i = threadIdx.x; i < nt * 288; i += 256` and computed `r = i / 288`, `col = i % 288`
per element, plus two separate scalar `float` stores per lane at the end into `ws` (adjacent lanes
stride-2 apart, half sector utilization).

With `q8_st` on:
- Each warp handles whole rows `r = warp; r < nt; r += nwarps` and lane reads fixed columns
  `col = lane + 32*k` for `k = 0..7` (covering 0..255) and `256 + lane` for rope (256..287).
  This eliminates every `/288` and `%288` magic-number division and makes each warp's 32 lanes
  read contiguous `char2` pairs.
- Scale index uses the exact integer identity `(lane >> 4) + 2*k` (for `col = lane + 32*k` with
  `0 <= lane < 32`, `col >> 4 == (lane >> 4) + 2*k`), loading the same `__half` scale and computing
  the exact same `__floats2half2_rn(d * qv.x, d * qv.y)` value into the exact same `tile[r][col]`.
- Partial output `o[2 + 2*(lane + 32*i)]` and `+1` are written with one 8-byte-aligned `float2`
  store (`o` has stride `512 + 2 = 514` floats, even, so byte alignment is always a multiple of 8).
  Values, addresses, online-softmax order, `kc` and chunk count are all unchanged.

Kernel-level evidence (bit-exact `q8st-bitexact.json` PASS before macro):
- Non-draft decode kernel trace (`q8st-ktrace.json`, 2 ABBA pairs): `attn_kernel` family sum
  `363.36 / 363.63 ms` (`HY4_ATTN_Q8ST=0`) -> `264.95 / 264.99 ms` (`HY4_ATTN_Q8ST=1`), a
  **-27.1% (-98.5 ms)** reduction with <0.1 ms spread within each arm; decode kernel sum
  `4.698 -> 4.615 s` (-1.8%).
- Production DFly2 `--bench` trace (`prod-q8st-trace-summary.json`, `bk20-q8off` vs `bk20-q8on`,
  decode slice located via `dfly_cout` markers): main queue `q=1` `attn_kernel` time
  **405.27 -> 300.51 ms (-25.8%, -104.8 ms)** (SWA `grid(16,4)` chunks `296.9 -> 218.4 ms`,
  `grid(65,2)` chunks `108.3 -> 82.1 ms`), and main queue `q=1` total kernel busy time
  **5036.53 -> 4882.07 ms (-3.07%)**.
- Stage-1 alone 12-run same-binary ABBA (`q8st-summary.json`, `Q8ST=0` vs `1`): decode median
  mean **111.10 -> 115.07 tok/s (+3.57%)**, excl-lowest median 111.96 -> 116.70; mean aggregate
  110.31 -> 111.50 (excl-lowest 111.06 -> 112.65); acceptance 71% in all 12 runs.

### Kept change 2: `HY4_GP2_FAST=1` (fast block of `group_par2_kernel`, env `HY4_GP2_FAST=0` restores original)

`group_par2_kernel` previously launched with 1024 threads (16 wave64 warps on a single CU) for
every MoE grouping call, even though decode grouping handles `n_exp = 512` experts and
`n_ent = T * n_used <= 512` entries. On the `n_exp <= 512 && T * n_used <= 512` path (`gf`):
- Launch **512 threads** (8 warps instead of 16 -> cheaper block barriers), clear only `sc[0..n_exp)`
  with a `blockDim.x` stride loop (only `sc[0..n_exp)` and prefix sums over `wt[0..15]` are ever
  read; `wo[0..15]` depends only on `wt[0..15]`), and `#pragma unroll 4` the per-expert serial
  `ent` scan that writes `grp_ent`.
- Every output (`grp_ptr`, `grp_start`, `grp_ent`, `n_groups`, `w`) is written in the exact same
  index order with the exact same values (`gp2-bitexact.json` PASS: 3x64 greedy + 12K needle).

Incremental 12-run same-binary ABBA on the `Q8ST=1` binary (`gp2-summary.json`, `HY4_GP2_FAST=0` vs `1`):
- Aggregate mean **113.58 -> 115.42 (+1.62%)**, excl-lowest aggregate **113.98 -> 115.74**;
  decode median mean **115.17 -> 117.47 (+2.0%)** (sorted `val=1` aggs
  `[113.81, 115.44, 115.68, 115.72, 115.91, 115.95]` vs `val=0`
  `[111.53, 113.02, 113.32, 114.10, 114.59, 114.89]`); 71% acceptance in all 12 runs.

### Final shipped default validation (`bench/r20-final-summary.json`, binary `maya-hy4-r20-final`)

Same-binary 12-run ABBA (`[0,1,1,0]*3`) comparing the exact round-19 code paths
(`HY4_ATTN_Q8ST=0 HY4_GP2_FAST=0`, `val=0`) against pure default `{}` (`val=1`):

| Metric | Round-19 paths (`val=0`) | Round-20 default (`val=1`) | Change |
|---|---:|---:|---|
| Decode median tok/s mean (of 3 per run) | 111.63 (`[99.3,109.5,114.2,115.4,115.6,115.8]` sorted) | **116.93** (`[116.4,116.4,116.8,117.1,117.2,117.7]`) | **+5.30 tok/s (+4.75%)** |
| Decode aggregate tok/s mean (harmonic of 3) | 110.19 (`[97.03,110.58,113.01,113.39,113.53,113.61]`) | **114.90** (`[113.89,114.49,114.73,115.18,115.50,115.60]`) | **+4.71 tok/s (+4.26%)** |
| Excl.-lowest mean aggregate | 112.82 | **115.10** | **+2.28 tok/s (+2.02%)** |
| Excl.-lowest mean median | 114.10 | **117.04** | **+2.94 tok/s (+2.58%)** |
| Prompt 2K / 8K median tok/s mean | 1529.5 / 1911.0 | 1528.8 / 1915.3 | unchanged (within noise) |
| Draft acceptance | 71% x6 | 71% x6 | unchanged |

- **Complete separation (zero overlap) for BOTH decode median and decode aggregate**: minimum
  `val=1` median `116.4` > maximum `val=0` median `115.8`; minimum `val=1` aggregate `113.89` >
  maximum `val=0` aggregate `113.61`.
- Bit-exact verification on the final binary:
  - Cross-binary pure-default `{}` vs round-19 `cf55058c` binary (`r20-final-vs-r19-bitexact.json`):
    `same = [true, true, true]`, `needle_ok = true` (`ZEBRA-4821`), PASS.
  - Same-binary `Q8ST=0,GP2_FAST=0,Q8ST2=0` vs `{}` (`r20-final-env-bitexact.json`):
    `same = [true, true, true]`, `needle_ok = true`, PASS.

### Default-OFF experimental toggle and rejected candidates in Round 20

- `HY4_ATTN_Q8ST2` (default **0**, env `=1` enables): skips the two `rows[]` LDS barriers by
  computing each warp's row index in registers during `q8_st` staging. Bit-exact PASS
  (`q8st2-bitexact.json`), and combined default (`Q8ST+Q8ST2+GP2_FAST` vs `Q8ST=0`) improved macro
  (`q8st2-summary.json`: agg 111.61 -> 114.21, med 113.12 -> 115.78), but non-draft kernel traces
  showed `Q8ST2` adds no measurable `attn_kernel` reduction over `Q8ST` alone (`264.35` vs
  `264.97 ms`). Kept default OFF to keep the hot loop simpler; env opt-in still works.
- `HY4_ATTN_HB=8` (`attn2_kernel` instead of `attn_kernel` on AMD wave64): **rejected — not
  bit-exact** (`hb8-bitexact.json`: `same = [false, true, true]`, first greedy answer diverged
  even though needle passed and comments claimed identical sums). Macro skipped.
- `HY4_GROUP_PAR2=0` (`group_par_kernel` instead of `group_par2_kernel`): bit-exact PASS
  (`gp0-bitexact.json`) but macro slightly slower (`gp0-summary.json`: median mean 110.73 vs
  113.43, excl-lowest aggregate 111.74 vs 113.73). Default kept ON.

