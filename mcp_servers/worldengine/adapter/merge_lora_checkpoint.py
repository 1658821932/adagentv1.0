"""Merge LoRA weights into base linear layers for clean continual-learning relay (Merge-before-Relay).

After merging:
  - `forward_origin()` (used by LwF teacher `orig_da` / `orig_imi`) executes the exact previous-round model
    instead of reverting to the frozen initial Base model!
  - All LoRA `B.weight` are reset to zeros (and `A.weight` re-initialized with N(0, 1/r)) so Round k+1
    starts at the exact previous-round function with zero jump and fresh LoRA capacity.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch


def _map_lora_to_base(prefix: str) -> tuple[str, tuple[int, int] | None]:
    """Map a LoRA module prefix (without .A.weight / .B.weight) to (base_weight_key, row_slice_or_None)."""
    if ".self_attn.lora_to_" in prefix:
        return prefix.replace(".lora_to_", ".to_") + ".weight", None
    if ".encoder.lora_linear" in prefix:
        return prefix.replace(".lora_linear", ".linear") + ".weight", None
    if ".pos_embed_lora.lora_" in prefix:
        return prefix.replace(".pos_embed_lora.lora_", ".pos_embed.") + ".weight", None
    if ".status_embed_lora.lora_" in prefix:
        return prefix.replace(".status_embed_lora.lora_", ".status_embed.") + ".weight", None
    if ".heads_lora.lora_" in prefix:
        # e.g. planning_head.heads_lora.lora_da.lora_0 -> planning_head.heads.da.0.weight
        s = prefix.replace(".heads_lora.lora_", ".heads.").replace(".lora_", ".")
        return s + ".weight", None
    if ".output_proj_lora.lora_" in prefix:
        return prefix.replace(".output_proj_lora.lora_", ".output_proj.") + ".weight", None
    if ".ffns.0.lora_layers.lora_0.lora_0" in prefix:
        return prefix.replace(".lora_layers.lora_0.lora_0", ".layers.0.0") + ".weight", None
    if ".ffns.0.lora_layers.lora_1" in prefix:
        return prefix.replace(".lora_layers.lora_1", ".layers.1") + ".weight", None
    if prefix.endswith("_lora"):
        return prefix[:-5] + ".weight", None
    raise KeyError(f"Unmapped LoRA prefix: {prefix}")


def merge_lora_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    alpha: float = 1.0,
    reset_lora: bool = True,
    seed: int = 0,
) -> tuple[dict[str, torch.Tensor], int]:
    """Return a new state_dict with all LoRA (A, B) pairs merged into their base Linear weights."""
    out = {k: v.clone() for k, v in state_dict.items()}
    a_keys = sorted(k for k in out if k.endswith(".A.weight"))
    gen = torch.Generator().manual_seed(seed)
    merged_count = 0

    for a_key in a_keys:
        prefix = a_key[:-9]
        b_key = prefix + ".B.weight"
        assert b_key in out, f"Missing matching B.weight for {a_key}"
        A = out[a_key].float()  # (r, in_features)
        B = out[b_key].float()  # (out_features, r)
        r = A.shape[0]
        scaling = float(alpha) / float(r)
        delta = scaling * (B @ A)  # (out_features, in_features)

        base_key, row_slice = _map_lora_to_base(prefix)
        assert base_key in out, f"Base weight {base_key} not found in state_dict (from {prefix})"
        orig_dtype = out[base_key].dtype
        if row_slice is not None:
            r0, r1 = row_slice
            assert out[base_key][r0:r1].shape == delta.shape, f"Shape mismatch {base_key}[{r0}:{r1}] vs {delta.shape}"
            out[base_key][r0:r1] = (out[base_key][r0:r1].float() + delta).to(orig_dtype)
        else:
            assert out[base_key].shape == delta.shape, f"Shape mismatch {base_key} {out[base_key].shape} vs {delta.shape}"
            out[base_key] = (out[base_key].float() + delta).to(orig_dtype)

        if reset_lora:
            out[b_key] = torch.zeros_like(out[b_key])
            out[a_key] = torch.empty_like(out[a_key]).normal_(mean=0.0, std=1.0 / r, generator=gen)
        merged_count += 1

    return out, merged_count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source LoRA checkpoint (.pth)")
    ap.add_argument("--dst", required=True, help="Output merged checkpoint (.pth)")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location="cpu")
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    merged_sd, n = merge_lora_state_dict(sd, alpha=args.alpha, reset_lora=True, seed=args.seed)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt["state_dict"] = merged_sd
        meta = dict(ckpt.get("meta") or {})
        meta["lora_merged_from"] = str(args.src)
        meta["lora_merged_pairs"] = n
        ckpt["meta"] = meta
        torch.save(ckpt, args.dst)
    else:
        torch.save(merged_sd, args.dst)
    print(f"Merged {n} LoRA pairs ({n*2} tensors) from {args.src} -> {args.dst}")


if __name__ == "__main__":
    main()
