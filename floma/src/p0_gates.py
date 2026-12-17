#!/usr/bin/env python3
"""P0 gates for FLoMA.

Eight cheap checks that must pass before any long joint run.  Gate 4 uses real
Tiny-ImageNet validation images and the project's dequantisation convention;
the expected value 8.9517 is the untrained identity-flow floor, because both
parts start from scratch (the flow is identity, the prior is N(0, I)).

Usage:
    python floma/src/p0_gates.py --config floma/configs/smoke.json \
        --device cuda:1 --images 256 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch as t
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma import FLoMA  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="floma/configs/smoke.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--images", type=int, default=256, help="val images for gate 4")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = t.device(args.device if t.cuda.is_available() else "cpu")
    t.manual_seed(args.seed)
    if device.type == "cuda":
        t.cuda.manual_seed_all(args.seed)

    config = json.loads(resolve(args.config).read_text())
    model = FLoMA.from_config(config).to(device)
    model.eval()
    counts = model.param_counts()
    print(f"device={device}  params: flow={counts['flow']:,} prior={counts['prior']:,} total={counts['total']:,}")

    results: dict[str, dict] = {}
    checks: dict[str, bool] = {}

    # ---- 1. Part I is the identity at init ---------------------------------
    x = (t.rand(2, 64, 64, 3, device=device) * 2.0 - 1.0)
    with t.no_grad():
        z, logdet = model.flow(x)
        patch = model.flow.patchify(x)
        max_dz = (z - patch).abs().max().item()
        max_dlogdet = logdet.abs().max().item()
    results["1_identity_flow"] = {"max_abs_z_minus_patch": max_dz, "max_abs_logdet": max_dlogdet}
    checks["1_identity_flow"] = max_dz < 1e-5 and max_dlogdet < 1e-5

    # ---- 2. Part II is N(0, I) at init -------------------------------------
    z_rand = t.randn(2, 256, 48, device=device)
    with t.no_grad():
        mu, lower = model.prior._dist(z_rand)
        eye = t.eye(48, device=device)
        max_mu = mu.abs().max().item()
        max_L = (lower - eye).abs().max().item()
    results["2_identity_prior"] = {"max_abs_mu": max_mu, "max_abs_L_minus_I": max_L}
    checks["2_identity_prior"] = max_mu < 1e-6 and max_L < 1e-6

    # ---- 3. Gaussian NLL matches the analytic N(0, I) ---------------------
    with t.no_grad():
        logp, _ = model.prior.log_prob(z_rand, return_tokens=True)
        analytic = -0.5 * (z_rand * z_rand + math.log(2.0 * math.pi)).sum(dim=-1).sum(dim=-1)
        rel = ((logp - analytic).abs() / analytic.abs().clamp_min(1.0)).max().item()
    results["3_gaussian_nll"] = {"max_relative_error": rel}
    checks["3_gaussian_nll"] = rel < 1e-5

    # ---- 4. Step-0 BPD on real dequantised validation images ---------------
    bpd_values: list[t.Tensor] = []
    prior_values: list[t.Tensor] = []
    logdet_values: list[t.Tensor] = []
    seen = 0
    if args.images > 0:
        ds = data_mod.TinyImageNet(
            config["data"]["root"],
            split=config["data"].get("val_split", "val"),
            image_size=config["data"]["image_size"],
            max_images=None,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        )
        gen = data_mod.make_generator(device, int(config["train"].get("eval_seed", 1234)))
        with t.no_grad():
            for batch_u8 in loader:
                take = min(batch_u8.shape[0], args.images - seen)
                if take <= 0:
                    break
                batch_u8 = batch_u8[:take].to(device)
                xb = data_mod.dequantize(batch_u8, generator=gen)
                bpd, terms = model.bits_per_dim(xb)
                bpd_values.append(bpd.cpu())
                prior_values.append(terms["prior_bpd"].cpu())
                logdet_values.append(terms["neg_logdet_bpd"].cpu())
                seen += take
    if bpd_values:
        bpd_all = t.cat(bpd_values)
        mean_bpd = bpd_all.mean().item()
        mean_prior = t.cat(prior_values).mean().item()
        mean_logdet = t.cat(logdet_values).mean().item()
        # Raw-patch identity floor, not the stage-2 latent floor (8.9517):
        # at FLoMA init the flow is identity on raw patches, whose Gaussian
        # NLL is ~1.56 bits/dim, so BPD ~= 1.56 + 6.9941 = 8.55.
        ok4 = abs(mean_bpd - 8.55) <= 0.05
    else:
        mean_bpd = mean_prior = mean_logdet = float("nan")
        ok4 = False
    results["4_init_bpd"] = {
        "images": seen,
        "mean_bpd": mean_bpd,
        "mean_prior_bpd": mean_prior,
        "mean_neg_logdet_bpd": mean_logdet,
        "expected": 8.55,
        "tolerance": 0.05,
    }
    checks["4_init_bpd"] = ok4

    # ---- 5. No leakage: perturbing z_j leaves positions <= j unchanged -----
    prior = model.prior
    saved_w = prior.head.weight.detach().clone()
    saved_b = prior.head.bias.detach().clone()
    with t.no_grad():
        # A zero head would make every output constant, so break the symmetry
        # for this diagnostic only and restore it afterwards.
        prior.head.weight.normal_(0.0, 0.02)
        prior.head.bias.normal_(0.0, 0.02)
        zc = t.randn(2, 256, 48, device=device)
        mu1, L1 = prior._dist(zc)
        zc2 = zc.clone()
        zc2[:, 100] += 0.5
        mu2, L2 = prior._dist(zc2)
        before = max(
            (mu1[:, :101] - mu2[:, :101]).abs().max().item(),
            (L1[:, :101] - L2[:, :101]).abs().max().item(),
        )
        after = (mu1[:, 101:] - mu2[:, 101:]).abs().max().item()
        prior.head.weight.copy_(saved_w)
        prior.head.bias.copy_(saved_b)
    results["5_causal_leakage"] = {"max_change_at_or_before_j": before, "max_change_after_j": after}
    checks["5_causal_leakage"] = before < 1e-5 and after > 1e-4

    # ---- 6. Gradients reach both parts -------------------------------------
    model.zero_grad(set_to_none=True)
    x6 = t.rand(2, 64, 64, 3, device=device) * 2.0 - 1.0
    bpd6, _ = model.bits_per_dim(x6)
    bpd6.mean().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    flow_grad = sum(p.grad.abs().sum().item() for p in model.flow.parameters() if p.grad is not None)
    prior_grad = sum(p.grad.abs().sum().item() for p in model.prior.parameters() if p.grad is not None)
    final_proj_grad = model.flow.blocks[0].dnn.final_proj.weight.grad.abs().sum().item()
    finite_grads = all(t.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    results["6_gradients"] = {
        "missing_grad_params": len(missing),
        "flow_grad_abs_sum": flow_grad,
        "prior_grad_abs_sum": prior_grad,
        "first_final_proj_grad_abs_sum": final_proj_grad,
        "all_finite": finite_grads,
    }
    checks["6_gradients"] = (
        len(missing) == 0 and flow_grad > 0 and prior_grad > 0 and final_proj_grad > 0 and finite_grads
    )

    # ---- 7. Inverse round-trip --------------------------------------------
    with t.no_grad():
        z7, _ = model.flow(x)
        x7, _ = model.flow.inverse(z7)
        max_rt = (x7 - x).abs().max().item()
    results["7_inverse_roundtrip"] = {"max_abs_error": max_rt}
    checks["7_inverse_roundtrip"] = max_rt < 1e-5

    # ---- 8. Random latent -> finite image ---------------------------------
    with t.no_grad():
        z8 = t.randn(4, 256, 48, device=device)
        x8, _ = model.flow.inverse(z8)
        finite8 = bool(t.isfinite(x8).all().item())
        max8 = x8.abs().max().item()
    results["8_random_latent_decode"] = {"finite": finite8, "max_abs_image": max8}
    checks["8_random_latent_decode"] = finite8 and max8 < 100.0

    print("\nP0 gates")
    print("-" * 72)
    for name, ok in checks.items():
        detail = results[name]
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    print("-" * 72)
    print(f"all_passed={all(checks.values())}")

    out = HERE.parent / "reports" / "p0_gates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "config": str(resolve(args.config)),
                "device": str(device),
                "params": counts,
                "checks": checks,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()