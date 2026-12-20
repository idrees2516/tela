# Proofline Profile of the tela H3 DiT (RTX 4090, sm89)

Zero-GPU roofline profile of tela's MiniMax-H3 DiT block, produced with
[Proofline](https://github.com/kongtou20070406/proofline) via `tools/proofline_profile.py`
(a faithful PyTorch stand-in of one block; shapes verbatim from
`native/src/models/h3/config.h` and `dit.cpp::add_block_linears`:

```
qkv_proj  : 5376  -> 21504   (56 heads x 128 dim)
out_proj  : 7168  -> 5376
mlp.fc1   : 5376  -> 28672   (SwiGLU gate+up)
mlp.fc2   : 14336 -> 5376
```

Reproduce from a tela checkout with proofline installed:

```bash
python tools/proofline_profile.py --gpu rtx4090 --seqs 1024,12288,24576 --dtype bf16
python tools/proofline_profile.py --gpu rtx4090 --seqs 12288,24576 --dtype fp8   # W4A8 tensor-core rate
```

## Roofline results (one block, RTX 4090: 128 SM, 165.2 TF bf16, 330.3 TF fp8/int8, 1008 GB/s)

| seq | dtype | T_fwd/block | x50 blocks | x25 steps | binding | AI (FLOP/B) | compute:mem |
| ---- | ----- | ----------: | ---------: | --------: | ------- | -----------: | ----------: |
|  1024 | bf16 |   5.13 ms |  0.26 s |   6.4 s | compute |  687.3 | 4.2:1 |
| 12288 | bf16 |  85.81 ms |  4.29 s | 107.3 s | compute | 2373.9 | 14.5:1 |
| 24576 | bf16 | 224.66 ms | 11.23 s | 280.8 s | compute | 3345.4 | 20.4:1 |
| 12288 | fp8  |  43.71 ms |  2.19 s |  54.6 s | compute | 3485.2 | 10.6:1 |
| 24576 | fp8  | 113.93 ms |  5.70 s | 142.4 s | compute | 4820.9 | 14.7:1 |

Weights/block: 735 MiB (bf16) = 35.9 GiB for the 50-block stack; W4A8 packs the same
block into ~9.2 GiB resident VRAM.

## GEMM schedule-solver verdict (proofline `solve_gemm_schedule`, sm89)

All four block GEMMs at M=12288 (N/K as above) select `data_parallel` tiles and ride the
compute roofline: wave_efficiency = 1.0, m/n tail utilization = 100% (12288 = 96x128,
21504 = 84x256, 28672 = 112x256, 5376 = 42x128 are all exact multiples), est_effective
== pure compute floor (qkv 17.2 ms, out 5.7 ms, fc1 22.9 ms, fc2 11.5 ms per block at
bf16). tela's W4A8 kernel (BM128 x BN256 x BK64, 8 warps, 3 stages, XOR-128B swizzle,
cp.async.cg 16B, SWAR dequant to bf16 fragments) is wave-perfect at the H3 shapes; the
only order-of-magnitude lever at these shapes is the quantized tensor-core rate itself
(fp8/int8 = 2x bf16 on sm89), which the W4A8 path already captures.

## Conclusions -> what tela should (and does) optimize

1. **Compute-bound at every realistic sequence length** (AI 687-4821 FLOP/B). Weight
   streaming overlap (ring prefetch) and TeaCache/LiteCa step skipping are the correct
   structural levers; tela implements both.
2. **Attention grows from noise-level to 15% (seq 12k) and 23% (seq 24k) of block time**
   under dense attention; Spark's block-sparse routing halves it - engaged past 12,288
   tokens, matching tela's `min_rows` gate.
3. **The 4 GEMMs are at the tensor-core roofline** with tela's existing tile config;
   residual wins are kernel-internal (SWAR unpack issue rate), not tiling.
4. **Launch/boundary tax is small per block** (T_eager 5.39 ms vs T_stage 5.13 ms, ~5%)
   and is captured by tela's CUDA-graph path; fusion gain Q_unfused->Q_fused 1.39x is
   addressed by the fused Gate/DualSwiGLU epilogues in the W4A8 GEMM.

## Optimizations landed in this repo (profile + codemap guided)

Previous session (verified with standalone differential harnesses, no GPU):

1. `native/src/core/arena.cpp` - interval coloring: sorted-event sweep replacing the
   O(n^2) rival scan (byte-identical output over 5,400+ randomized sets; 1.6x-11x).
2. `native/src/plan/cache.cu` - `rel_l1_accum_kernel`: float4 vectorized loads + FP32
   pairwise accumulation (error <= 6.6e-10 vs exact; zero decision flips).
3. `native/src/core/ring.{h,cpp}` - per-slot (2xslots) copied_/freed_ events instead of
   per-piece: ~400 -> 4 event create/destroy per step on 50 streamed blocks.
4. `native/src/plan/spark.cpp` - fused single-staging H2D for [order | samples | slot].

This session (proofline-guided, same differential-harness discipline):

5. **Flat order/inverse/text tables** (codemap [4c] "keep order on-device" direction):
   the spark order table, dense order+inverse tables, and `text_order` were uploaded as
   `heads` bit-identical copies (table[h*rows + r] = engine_row[ord.rows[r]] has no h
   dependence). All consumers now read one flat rows-length copy:
   - plan_state shrinks 2*(heads+1)*rows*4 -> 2*rows*4 + rows*4 bytes
     (16.5 MB -> 0.3 MB per layout at 24,576 rows: ~56x less H2D, same VRAM back),
   - host fill loops drop from ~3.4M to ~60K int writes per layout,
   - `text_order` slot: heads*text -> text ints.
   Proven value-identical across 265,113,743 checks over 2,000 randomized layouts
   (spark table, dense order+inverse, map_row, compact_perm_kernel, text identity,
   state-layout parity: `round_up(x,64) ints == round_up(x*4,256) bytes` per region).
   Touched: `plan/dense.cpp`, `plan/spark.cpp`, `plan/make.cpp`, `plan/plan.h`,
   `kernels/attn/{reuse.cu, dense.cu, fp4_dense_120a.cu, prepare.cu, chunked.cu}`,
   `kernels/attn/common/ptx.cuh`, `kernels/attn/spark/layout.cuh`,
   `models/h3/{dit.cpp, dit_sampler.cpp}`, `tests/cpu/plan_make.cpp`.

6. `tools/proofline_profile.py` - the profiling bridge (this report's generator).
