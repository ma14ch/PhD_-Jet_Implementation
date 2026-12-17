#!/usr/bin/env python3
"""P0 gates for FLoMA-v2 (group-wise non-AR prior).

Checks the exact group factorisation, the no-leakage structure, the warm flow
round-trip, the gradients, and the four-step sampler.  The BPD init gate here
is analytic against the flow + N(0,I) prior, because Part I is warm-started
(the raw-patch 8.55 floor belongs to the from-scratch AR run).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch as t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from floma import FLoMA  # noqa: E402
from prior import set_scan_backend  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="floma/configs/floma_group.json")
    parser.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = t.device(args.device)
    t.manual_seed(args.seed)
    if device.type == "cuda":
        t.cuda.manual_seed_all(args.seed)
    print(f"scan={set_scan_backend('auto')}")

    config = json.loads(resolve(args.config).read_text())
    model = FLoMA.from_config(config).to(device)

    init_flow = config["train"].get("init_flow")
    if init_flow:
        ckpt = t.load(resolve(init_flow), map_location=device, weights_only=False)
        state = ckpt.get("model", ckpt)
        flow_state = {k[len("flow."):]: v for k, v in state.items() if k.startswith("flow.")}
        model.flow.load_state_dict(flow_state, strict=True)
        print(f"init flow from {init_flow} ({len(flow_state)} tensors)")
    model.eval()

    counts = model.param_counts()
    prior = model.prior
    print(f"device={device} params: flow={counts['flow']:,} prior={counts['prior']:,} total={counts['total']:,}")
    print(f"groups={prior.num_groups} masks={tuple(prior.group_masks.shape)}")

    results: dict[str, dict] = {}
    checks: dict[str, bool] = {}

    # ---- 1. group masks partition the 256 tokens --------------------------
    masks = prior.group_masks
    overlap = (masks.sum(dim=0) != 1).sum().item()
    results["1_group_partition"] = {"overlap_or_missing": overlap, "counts": masks.sum(dim=1).tolist()}
    checks["1_group_partition"] = overlap == 0

    # ---- 2. prior is N(0, init_std^2 I) at init --------------------------
    sigma = float(prior.init_std)
    z_rand = t.randn(2, 256, 48, device=device)
    with t.no_grad():
        mu, lower = prior._encode(t.zeros_like(z_rand))
        eye = t.eye(48, device=device)
        max_mu = mu.abs().max().item()
        max_L = (lower - sigma * eye).abs().max().item()
    results["2_identity_prior"] = {"init_std": sigma, "max_abs_mu": max_mu, "max_abs_L_minus_target": max_L}
    checks["2_identity_prior"] = max_mu < 1e-6 and max_L < 1e-6

    # ---- 3. group logp equals the analytic N(0, sigma^2 I) ---------------
    with t.no_grad():
        logp, tokens = prior.log_prob(z_rand, return_tokens=True)
        analytic_tok = -0.5 * (
            (z_rand * z_rand / (sigma * sigma)).sum(dim=-1)
            + 48.0 * math.log(2.0 * math.pi * sigma * sigma)
        )
        analytic = analytic_tok.sum(dim=-1)
        rel = ((logp - analytic).abs() / analytic.abs().clamp_min(1.0)).max().item()
        group_sum = (tokens.sum(dim=-1) - logp).abs().max().item()
    results["3_group_logp"] = {"max_relative_error": rel, "max_token_sum_error": group_sum}
    checks["3_group_logp"] = rel < 1e-5 and group_sum < 0.05

    # ---- 4. no leakage: the target cannot change the group's parameters ---
    before = 0.0
    after = 0.0
    saved_w = prior.head.weight.detach().clone()
    saved_b = prior.head.bias.detach().clone()
    with t.no_grad():
        # Break the zero-head symmetry so the conditioner's dependence is visible.
        prior.head.weight.normal_(0.0, 0.02)
        prior.head.bias.normal_(0.0, 0.02)
        for g in range(prior.num_groups):
            mask = prior.group_masks[g]
            observed = t.zeros_like(z_rand)
            for h in range(g):
                hmask = prior.group_masks[h]
                observed[:, hmask] = z_rand[:, hmask]
            mu1, L1 = prior._encode(observed)
            if g > 0:
                observed2 = observed.clone()
                pmask = prior.group_masks[g - 1]
                observed2[:, pmask] = observed2[:, pmask] + 1.0
                mu2, L2 = prior._encode(observed2)
                after = max(after, (mu1[:, mask] - mu2[:, mask]).abs().max().item())
            z2 = z_rand.clone()
            z2[:, mask] = z2[:, mask] + 1.0
            mu3, L3 = prior._encode(observed)
            before = max(
                before,
                (mu1[:, mask] - mu3[:, mask]).abs().max().item(),
                (L1[:, mask] - L3[:, mask]).abs().max().item(),
            )
        prior.head.weight.copy_(saved_w)
        prior.head.bias.copy_(saved_b)
    results["4_no_leakage"] = {"max_change_from_target": before, "max_change_from_observed": after}
    checks["4_no_leakage"] = before < 1e-6 and after > 1e-4

    # ---- 5. analytic BPD with the warm flow + N(0, sigma^2 I) prior -----
    x = t.rand(2, 64, 64, 3, device=device) * 2.0 - 1.0
    with t.no_grad():
        z, logdet = model.flow(x)
        logp_z = prior.log_prob(z)
        analytic_z = -0.5 * (
            (z * z / (sigma * sigma)).sum(dim=-1)
            + 48.0 * math.log(2.0 * math.pi * sigma * sigma)
        ).sum(dim=-1)
        rel_bpd = ((logp_z - analytic_z).abs() / analytic_z.abs().clamp_min(1.0)).max().item()
        bpd, terms = model.bits_per_dim(x)
        dims = z.shape[-1] * z.shape[-2]
        analytic_bpd = ((-analytic_z - logdet.reshape(-1) + dims * math.log(127.5)) / (dims * math.log(2.0)))
        bpd_err = (bpd - analytic_bpd).abs().max().item()
    results["5_analytic_bpd"] = {
        "max_logp_relative_error": rel_bpd,
        "max_bpd_error": bpd_err,
        "bpd_mean": bpd.mean().item(),
        "prior_bpd": terms["prior_bpd"].mean().item(),
        "neg_logdet_bpd": terms["neg_logdet_bpd"].mean().item(),
    }
    checks["5_analytic_bpd"] = rel_bpd < 1e-5 and bpd_err < 1e-4

    # ---- 6. gradients reach both parts -----------------------------------
    model.zero_grad(set_to_none=True)
    bpd6, _ = model.bits_per_dim(x)
    bpd6.mean().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    flow_grad = sum(p.grad.abs().sum().item() for p in model.flow.parameters() if p.grad is not None)
    prior_grad = sum(p.grad.abs().sum().item() for p in model.prior.parameters() if p.grad is not None)
    head_grad = model.prior.head.weight.grad.abs().sum().item()
    finite = all(t.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    results["6_gradients"] = {
        "missing": len(missing),
        "flow_grad": flow_grad,
        "prior_grad": prior_grad,
        "head_grad": head_grad,
        "finite": finite,
    }
    checks["6_gradients"] = len(missing) == 0 and flow_grad > 0 and prior_grad > 0 and head_grad > 0 and finite

    # ---- 7. warm flow round-trip -----------------------------------------
    with t.no_grad():
        z7, _ = model.flow(x)
        x7, _ = model.flow.inverse(z7)
        rt = (x7 - x).abs().max().item()
    results["7_flow_roundtrip"] = {"max_abs_error": rt}
    checks["7_flow_roundtrip"] = rt < 2e-3

    # ---- 8. four-step sampler -> finite images ---------------------------
    with t.no_grad():
        gen = t.Generator(device=device).manual_seed(args.seed)
        z8 = prior.sample(4, device, generator=gen, temperature=1.0)
        x8, _ = model.flow.inverse(z8)
        finite8 = bool(t.isfinite(x8).all().item())
        max8 = x8.abs().max().item()
    results["8_group_sampler"] = {"finite": finite8, "max_abs_image": max8, "z_std": z8.std().item()}
    checks["8_group_sampler"] = finite8 and max8 < 100.0

    print("\nFLoMA-v2 P0 gates")
    print("-" * 72)
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {results[name]}")
    print("-" * 72)
    print(f"all_passed={all(checks.values())}")

    out = HERE.parent / "reports" / "p0_gates_group.json"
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