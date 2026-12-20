#!/usr/bin/env python3
"""Profile tela's MiniMax-H3 DiT compute through Proofline (zero-GPU roofline).

Faithful PyTorch stand-in for one tela H3 DiT block, shapes taken verbatim from
native/src/models/h3/config.h and dit.cpp::add_block_linears:

    qkv_proj  : hidden(5376)  -> 3*k_inner(3*7168 = 21504)   [56 heads x 128 dim]
    out_proj  : k_inner(7168) -> hidden(5376)
    mlp.fc1   : hidden(5376)  -> 2*ffn(28672)                [SwiGLU gate+up]
    mlp.fc2   : ffn(14336)    -> hidden(5376)
    adaln     : 6*3*hidden    -> curve_dim(8)                 [adaLN modulation]

Norms are RMSNorm (kernels/norm/norm.cu::rms_norm), attention is 56-head,
head_dim 128, as in kernels/attn (SageAttention/Spark in the real engine).

Usage (from a tela checkout, proofline installed):

    python tools/proofline_profile.py --gpu rtx4090 --seqs 1024,12288,24576
    python tools/proofline_profile.py --gpu rtx4090 --seqs 12288 --optimize --depth warp

The dense-attention replica models tela's SageAttention dense path; tela's Spark
block-sparse path cuts the attention KV reads roughly in half on long video, so the
dense numbers here are the upper bound that Spark is measured against.
"""

from __future__ import annotations

import argparse
import math
import sys


def _tela_h3_block():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    hidden = 5376
    heads = 56
    head_dim = 128
    k_inner = heads * head_dim
    ffn = 14336
    eps = 1e-5

    class RMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = x.to(torch.float32)
            v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
            return v.to(x.dtype) * self.weight

    class TelaH3DitBlock(nn.Module):
        """One MiniMax-H3 DiT block as executed by native/src/models/h3/dit.cpp."""

        def __init__(self):
            super().__init__()
            self.norm1 = RMSNorm(hidden)
            self.qkv_proj = nn.Linear(hidden, 3 * k_inner, bias=False)
            self.out_proj = nn.Linear(k_inner, hidden, bias=False)
            self.norm2 = RMSNorm(hidden)
            self.fc1 = nn.Linear(hidden, 2 * ffn, bias=False)  # SwiGLU gate+up
            self.fc2 = nn.Linear(ffn, hidden, bias=False)
            self.heads = heads

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, n, _ = x.shape
            h = self.norm1(x)
            qkv = self.qkv_proj(h)
            qkv = qkv.view(b, n, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
            attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=False)
            attn = attn.transpose(1, 2).contiguous().view(b, n, k_inner)
            x = x + self.out_proj(attn)
            h2 = self.norm2(x)
            gate, up = self.fc1(h2).chunk(2, dim=-1)
            return x + self.fc2(F.silu(gate) * up)

    return TelaH3DitBlock


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="rtx4090", help="Proofline GPU preset (default rtx4090 = sm89, tela's target)")
    ap.add_argument("--seqs", default="1024,12288,24576",
                    help="comma-separated sequence lengths (1024 still, 12288 Spark gate, 24576 long video)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "w4a16", "fp8"],
                    help="activation/weight dtype lens (fp8 = tela W4A8 tensor-core rate on sm89: F_fp8==F_int8; "
                         "w4a16 = weight-only quant, FP16 trace; int8 module traces are rejected by proofline "
                         "because norm/softmax ops need float)")
    ap.add_argument("--optimize", action="store_true", help="also run the low-level optimize planner")
    ap.add_argument("--depth", default="warp", help="optimizer depth (warp|tile|isa|auto)")
    ap.add_argument("--json", action="store_true", help="print raw JSON report")
    args = ap.parse_args()

    try:
        from proofline import GPU_PRESETS, analyze
    except ImportError:
        print("proofline is not installed: pip install -e /path/to/proofline", file=sys.stderr)
        return 2

    gpu = GPU_PRESETS.get(args.gpu)
    if gpu is None:
        print(f"unknown GPU preset {args.gpu!r}; available: {sorted(GPU_PRESETS)}", file=sys.stderr)
        return 2

    torch = __import__("torch")
    TelaH3DitBlock = _tela_h3_block()

    print(f"tela H3 DiT block on {gpu.name} ({gpu.arch}, {gpu.sm_count} SMs), dtype={args.dtype}")
    print(f"weights/block: qkv 5376->21504 | out 7168->5376 | fc1 5376->28672 | fc2 14336->5376")
    wbytes = (5376 * 21504 + 7168 * 5376 + 5376 * 28672 + 14336 * 5376) * (0.5 if args.dtype == "w4a16" else 2)
    print(f"weights/block: {wbytes / 2**20:.1f} MiB, x50 blocks = {50 * wbytes / 2**30:.2f} GiB")
    print()

    for seq in [int(s) for s in args.seqs.split(",") if s.strip()]:
        model = TelaH3DitBlock()
        rep = analyze(model, (1, seq, 5376), gpu, dtype=args.dtype, quiet=True)
        stage_fwd = rep.get("T_stage_fwd_us") or 0.0
        t_compute = rep.get("T_compute_us") or 0.0
        t_memory = rep.get("T_memory_us") or 0.0
        binding = rep.get("binding") or "?"
        ai = rep.get("arithmetic_intensity") or 0
        w_gf = rep.get("W_GFLOP") or 0
        q_mb = rep.get("Q_MB") or 0
        print(f"seq={seq:6d}: T_fwd={stage_fwd:>10.1f} us | binding={binding:<8} | AI={ai:>7.1f} FLOP/B "
              f"| W={w_gf:>7.1f} GF | Q={q_mb:>7.1f} MB | compute={t_compute:>9.1f} us | mem={t_memory:>8.1f} us")
        print(f"          x50 blocks = {50 * stage_fwd / 1e6:.2f} ms/step, x25 steps = {50 * stage_fwd / 1e6 * 25:.1f} s/render")
        for op in (rep.get("top_ops") or [])[:0]:
            pass
        # per-op breakdown for the biggest contributors
        top = rep.get("top_kernels") or rep.get("ops") or []
        for entry in top[:8]:
            if isinstance(entry, dict):
                name = entry.get("op") or entry.get("name") or "?"
                gf = entry.get("gflop") or entry.get("W_GFLOP") or 0
                print(f"    {name:<44} {gf:>9.1f} GF")
        if args.json:
            import json as _json
            print(_json.dumps({k: v for k, v in rep.items() if isinstance(v, (int, float, str, bool))},
                               indent=2, default=str))
        if args.optimize:
            from proofline import optimize_module
            opt = optimize_module(model, (1, seq, 5376), gpu, dtype=args.dtype, depth=args.depth, top_k=3)
            recs = opt.get("recommendations") or opt.get("plans") or []
            for i, rec in enumerate(recs[:6]):
                if isinstance(rec, dict):
                    title = rec.get("title") or rec.get("name") or rec.get("kind") or f"plan-{i}"
                    detail = {k: v for k, v in rec.items() if k in ("tile", "num_warps", "num_stages",
                                                                   "schedule_kind", "est_us", "speedup_est")}
                    print(f"    plan: {title} {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
