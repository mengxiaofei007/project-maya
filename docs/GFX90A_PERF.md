# gfx90a (AMD Instinct MI210 / CDNA2) performance work

This branch (`gfx90a-perf`) targets DeepSeek-V4.1-Flash on wave64 CDNA2 GPUs.
gfx90a has MFMA matrix cores (`v_mfma_*`) and `v_dot4c_i32_i8`, but no RDNA WMMA
and no rocWMMA. Upstream's HIP matrix-core paths are gated to gfx11/gfx12, and
its wave64 `ds_swizzle`/DPP fast paths were gated to gfx906 only, so gfx90a ran
all of those on scalar/shuffle fallbacks.

## Code changes

- **wave64 DPP / `ds_swizzle` reductions** (`include/maya/kernels/lane_xor.hpp`,
  `src/ds4/ds4_kernels.cu`, `src/ds4/ds4_iq.cu`, `src/ds4/ds4_gguf.cu`):
  extend the gfx906 register-level 32-lane-half butterfly to every
  `MAYA_HIP_WAVE64` build. Each `warp_sum` / `warp_max` / `lanes_sum` /
  `q8_quant` reduction now uses `ds_swizzle` + `update_dpp` instead of five
  dependent `ds_bpermute` LDS round trips, with the same operation order.
- **Native `sdot4` indexer** (`src/ds4/ds4_kernels.cu`): the portable
  `index_score_sdot4_kernel` inner loop used `__builtin_amdgcn_sdot4` only on
  gfx906; gfx90a now takes the same one-instruction dot4 path, and the
  `DS4_INDEX_SDOT4` gate defaults on for wave64 CDNA (use `DS4_INDEX_SDOT4=0`
  to fall back to the FP32 indexer). A wave64 MFMA int8 indexer was also
  implemented and verified bit-exact against the baseline, but was slower at
  2K/8K (CTA count and staging overhead), so it was not kept.
- **MFMA prompt experts for IQ quants** (`src/ds4/ds4_iq.cu`): add a wave64
  `set_tc_kernel` using `__builtin_amdgcn_mfma_f32_16x16x16f16` (256 threads =
  4 wavefronts = 2 row groups x 2 column groups of 16x16 per K step, same FP16
  inputs and K order). `tc_ok()` now enables this on wave64 builds; set
  `DS4_IQ_MFMA=0` or `MAYA_DS4_NO_TC=1` to fall back to the FP32 tiled kernel.
  Accumulation grouping differs from the FP32 path, so last-bit / greedy-token
  differences are possible (the same tradeoff as other matrix-core paths).
  Measured parity against the unmodified binary with drafting off: a 14-token
  prompt produced the exact same 24 greedy tokens; a 263-token prompt (which
  exercises `set_tc_kernel`) matched the first 13 tokens and then diverged.
  `DS4_IQ_MFMA=0` restores the exact FP32 prompt experts at the cost of prompt
  speed.
- **HIP graph / fusion groundwork** (`include/maya/hip_compat/cuda_runtime.h`,
  `src/ds4/ds4_model.cu`): add the missing `hipGraph*` shims, enable
  `MAYA_DS4_GRAPHS=1` / `DS4_MTP_GRAPH=1` opt-in on HIP, and allow
  `DS4_DECODE_TRIM=15` and `DS4_ROUTE_FUSE=1` on wave64 (both pass their
  startup parity checks). `DS4_HC_FUSE` stays disabled on wave64 because
  `hc_fuse_check` fails there. Graph capture on HIP currently disarms on
  recap (journal argument mismatch), so it is left opt-in and off by default.

## Recommended settings on MI210 (Maya-XS 1214, 64 GB HBM2e, 1x GPU)

```json
"env": {
  "MAYA_DS4_ARENA_THP": "1",
  "MAYA_DS4_DRAFT_COST": "1",
  "DS4_DECODE_TRIM": "15",
  "DS4_ROUTE_FUSE": "1"
}
```

`MAYA_DS4_ARENA_THP=1` uses transparent huge pages for the ~58 GB pinned RAM
expert copy arena; `DS4_FLOW_COPY_DMA=1` is already auto-enabled with
`--mmap-experts auto`'s part copy. Do **not** force `DS4_STREAM_ZC` on this
layout: the CPU lane measures ~0.14-0.19 ms/expert versus ~0.8-1.4 ms for
PCIe streaming, so the engine correctly keeps streaming rare.

## Measured results (1x MI210, DeepSeek-V4.1-Flash-1214 Maya-XS, 256K, DSpark)

| Build | decode (median tok/s) | prompt 2K (tok/s) | prompt 8K (tok/s) |
| --- | ---: | ---: | ---: |
| v1.2.41 baseline (unmodified) | 34.3 (3.0-46.0) | 173 | 321 |
| This branch, kernel changes only | 47.1 (38.4-49.5) | 287 | 665 |
| This branch + THP / ROUTE_FUSE / DECODE_TRIM / DRAFT_COST | 49.0 (42.3-53.7) | 296 | 674 |
| Plus default-on wave64 `sdot4` indexer | 42.9-45.5 (noisy CPU) | 306 | 686 |

Other knobs tested without a consistent gain here: `MAYA_DS4_GRAPHS=1`
(disarms on recap), `DS4_MTP_GRAPH=1`, `MAYA_DS4_HC_MIX_SPLIT=1`,
`MAYA_DS4_RAM_SKIP_W=0.06`, `MAYA_DS4_EXPERT_MMQ=1`,
`MAYA_DS4_CPU_LANE=smt`, `--cpu-threads 24/48`. `DS4_HC_FUSE=1` fails parity
on wave64. A native wave64 MFMA int8 indexer (`v_mfma_i32_16x16x16i8`) was
implemented, verified bit-exact against the baseline, but turned out slower
than `sdot4` at 2K/8K (CTA / staging overhead), so it was not kept.

## Where the decode time goes (`DS4_PROF`, 6.5 rows/window, 263-token prompt)

- attention 7.97 ms / window (11.6%): hc entry 2.60, input GEMVs 10.26,
  core (kv + indexer + sparse) 7.78, out projections 7.97 (measured as
  overlapping stage segments)
- routing + shared expert 9.17 ms (13.3%)
- experts gate/up 0.67 ms (1.0%)
- waiting for the CPU lane 2.48 ms (3.6%)
- **down + post 48.28 ms (70.2%)** — includes `moe_down` and `wait_seq_add`
  (the GPU waiting for the CPU lane's down-part results)

Thus the remaining decode headroom is mostly on the CPU-lane / host-expert
side rather than in GPU matrix kernels; the GPU-side MFMA work above mainly
moves prefill.

## Remaining opportunities

- Wave64 MFMA twins for `index_score_tc_kernel` (int8 MFMA),
  `sparse_attn_wmma_kernel` (BF16 MFMA), `mx_set_wmma_kernel` (MXFP4 packs),
  and `maya::prefill::rdna4` fused int8 experts.
- Fix the HIP graph journal recap mismatch so `MAYA_DS4_GRAPHS=1` stays armed.
- Extend the gfx906-only DPP paths in `glm_batch.cu`, `glm_fast.cu`,
  `glm_dflash.cu`, `prefill/kernels.cu`, `mm3/*.cu` for the other engines.
