#!/usr/bin/env python3
"""P0 gates for FLoMA-v3 (local flow inside every prior group).

Checks, in order:
  1  the four groups partition the 256 tokens
  2  the local flow is exactly the identity at initialisation
  3  the base head is N(0, init_std^2 I) at initialisation
  4  group logp equals the analytic Gaussian at initialisation
  5  no leakage: later groups cannot change an earlier group's density
  6  the local flow's logdet is wired into the group logp exactly
  7  the local flow is invertible once its heads are non-zero
  8  t = 0 reproduces the unconditioned model at initialisation
  9  gradients reach the flow, the prior backbone and the local flow
 10  four-group sampling + exact BPD bookkeeping are finite/consistent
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

from floma_v3 import FLoMAv3  # noqa: E402
from prior import set_scan_backend  # noqa: E402


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (HERE.parents[1] / p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="floma_v3/configs/floma_v3.json")
    parser.add_argument("--device", default="cuda:0" if t.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()

    device = t.device(args.device)
    t.manual_seed(args.seed)
    if device.type == "cuda":
        t.cuda.manual_seed_all(args.seed)
    print(f"scan={set_scan_backend('auto')}")

    config = json.loads(resolve(args.config).read_text())
    model = FLoMAv3.from_config(config).to(device)
    model.eval()

    counts = model.param_counts()
    prior = model.prior
    local = prior.local
    print(
        f"device={device} params: flow={counts['flow']:,} prior={counts['prior']:,} "
        f"backbone={counts['prior_backbone']:,} local={counts['local_flow']:,} "
        f"total={counts['total']:,}"
    )

    results: dict[str, dict] = {}
    checks: dict[str, bool] = {}
    n = int(args.batch)

    # ---- 1. groups partition the tokens ---------------------------------
    masks = prior.group_masks
    overlap = (masks.sum(dim=0) != 1).sum().item()
    results["1_group_partition"] = {"overlap_or_missing": overlap, "counts": masks.sum(dim=1).tolist()}
    checks["1_group_partition"] = overlap == 0

    z = t.randn(n, 256, 48, device=device)

    # ---- 2. local flow is the identity at init ---------------------------
    observed = t.zeros_like(z)
    with t.no_grad():
        max_identity = 0.0
        max_logdet = 0.0
        for g in range(prior.num_groups):
            mask = prior.group_masks[g]
            idx = prior.group_indices[g]
            u, ld = local(z[:, mask], observed, idx, None, g)
            max_identity = max(max_identity, (u - z[:, mask]).abs().max().item())
            max_logdet = max(max_logdet, ld.abs().max().item())
            observed = observed.clone()
            observed[:, mask] = z[:, mask]
    results["2_local_identity"] = {"max_abs_delta": max_identity, "max_abs_logdet": max_logdet}
    checks["2_local_identity"] = max_identity < 1e-6 and max_logdet < 1e-6

    # ---- 3. base head is N(0, sigma^2 I) at init -------------------------
    sigma = float(prior.init_std)
    with t.no_grad():
        mu, lower = prior._encode(t.zeros_like(z))
        eye = t.eye(48, device=device)
        max_mu = mu.abs().max().item()
        max_L = (lower - sigma * eye).abs().max().item()
    results["3_base_prior"] = {"init_std": sigma, "max_abs_mu": max_mu, "max_abs_L_minus_target": max_L}
    checks["3_base_prior"] = max_mu < 1e-6 and max_L < 1e-6

    # ---- 4. group logp equals the analytic Gaussian at init --------------
    with t.no_grad():
        logp, tokens = prior.log_prob(z, return_tokens=True)
        analytic_tok = -0.5 * (
            (z * z / (sigma * sigma)).sum(dim=-1)
            + 48.0 * math.log(2.0 * math.pi * sigma * sigma)
        )
        analytic = analytic_tok.sum(dim=-1)
        rel = ((logp - analytic).abs() / analytic.abs().clamp_min(1.0)).max().item()
        token_sum = (tokens.sum(dim=-1) - logp).abs().max().item()
        base_rel = ((prior.base_log_prob(z) - logp).abs() / logp.abs().clamp_min(1.0)).max().item()
    results["4_group_logp"] = {
        "max_relative_error": rel,
        "max_token_sum_error": token_sum,
        "local_vs_base_at_init": base_rel,
    }
    checks["4_group_logp"] = rel < 1e-5 and token_sum < 0.05 and base_rel < 1e-6

    # ---- 5. no leakage ---------------------------------------------------
    saved_head_w = prior.head.weight.detach().clone()
    saved_head_b = prior.head.bias.detach().clone()
    saved_head_local = [c.head.weight.detach().clone() for c in local.couplings]
    with t.no_grad():
        prior.head.weight.normal_(0.0, 0.02)
        prior.head.bias.normal_(0.0, 0.02)
        for c in local.couplings:
            c.head.weight.normal_(0.0, 0.02)

        _, tokens_ref = prior.log_prob(z, return_tokens=True)
        future_effect = 0.0
        target_sensitivity = 0.0
        base_observed_effect = 0.0
        for g in range(prior.num_groups):
            mask = prior.group_masks[g]
            perturbed = z.clone()
            perturbed[:, mask] = perturbed[:, mask] + 1.0
            _, tokens_p = prior.log_prob(perturbed, return_tokens=True)

            # later groups must not change an earlier group's density
            earlier = t.zeros(256, dtype=t.bool, device=device)
            for h in range(g):
                earlier |= prior.group_masks[h]
            if earlier.any():
                future_effect = max(
                    future_effect,
                    (tokens_ref[:, earlier] - tokens_p[:, earlier]).abs().max().item(),
                )
            # ... while the group's own density must react to its own tokens
            target_sensitivity = max(
                target_sensitivity,
                (tokens_ref[:, mask] - tokens_p[:, mask]).abs().max().item(),
            )

            # the base parameters of g must depend on an earlier group
            if g > 0:
                observed_g = t.zeros_like(z)
                for h in range(g):
                    observed_g[:, prior.group_masks[h]] = z[:, prior.group_masks[h]]
                observed_h = observed_g.clone()
                pmask = prior.group_masks[g - 1]
                observed_h[:, pmask] = observed_h[:, pmask] + 1.0
                mu1, L1 = prior._encode(observed_g)
                mu3, L3 = prior._encode(observed_h)
                base_observed_effect = max(
                    base_observed_effect,
                    (mu1[:, mask] - mu3[:, mask]).abs().max().item(),
                    (L1[:, mask] - L3[:, mask]).abs().max().item(),
                )
        prior.head.weight.copy_(saved_head_w)
        prior.head.bias.copy_(saved_head_b)
        for c, w in zip(local.couplings, saved_head_local):
            c.head.weight.copy_(w)
    results["5_no_leakage"] = {
        "earlier_groups_from_later_target": future_effect,
        "own_group_sensitivity": target_sensitivity,
        "base_from_earlier_group": base_observed_effect,
    }
    checks["5_no_leakage"] = (
        future_effect < 1e-6 and target_sensitivity > 1e-4 and base_observed_effect > 1e-4
    )

    # ---- 6. local logdet is wired into the group logp exactly ------------
    with t.no_grad():
        # Non-zero heads again so the flow is not the identity.
        for c in local.couplings:
            c.head.weight.normal_(0.0, 0.02)
        logp6, tokens6 = prior.log_prob(z, return_tokens=True)
        observed_g = t.zeros_like(z)
        max_wiring = 0.0
        for g in range(prior.num_groups):
            mask = prior.group_masks[g]
            idx = prior.group_indices[g]
            u_ref, ld_ref = local(z[:, mask], observed_g, idx, None, g)
            mu_ref, L_ref = prior._encode(observed_g)
            ref = prior._token_logp(u_ref, mu_ref[:, mask], L_ref[:, mask]).sum(-1) + ld_ref
            max_wiring = max(max_wiring, (tokens6[:, mask].sum(-1) - ref).abs().max().item())
            observed_g = observed_g.clone()
            observed_g[:, mask] = z[:, mask]
        for c, w in zip(local.couplings, saved_head_local):
            c.head.weight.copy_(w)
    results["6_logdet_wiring"] = {"max_abs_error": max_wiring}
    checks["6_logdet_wiring"] = max_wiring < 1e-3

    # ---- 7. local flow round-trip with non-zero heads --------------------
    with t.no_grad():
        for c in local.couplings:
            c.head.weight.normal_(0.0, 0.02)
        observed_g = t.zeros_like(z)
        max_rt = 0.0
        for g in range(prior.num_groups):
            mask = prior.group_masks[g]
            idx = prior.group_indices[g]
            u, _ = local(z[:, mask], observed_g, idx, None, g)
            z_back = local.inverse(u, observed_g, idx, None, g)
            max_rt = max(max_rt, (z_back - z[:, mask]).abs().max().item())
            observed_g = observed_g.clone()
            observed_g[:, mask] = z[:, mask]
        for c, w in zip(local.couplings, saved_head_local):
            c.head.weight.copy_(w)
    results["7_local_roundtrip"] = {"max_abs_error": max_rt}
    checks["7_local_roundtrip"] = max_rt < 1e-3

    # ---- 8. t = 0 reproduces the unconditioned model at init -------------
    x = t.rand(n, 64, 64, 3, device=device) * 2.0 - 1.0
    zeros = t.zeros(n, device=device)
    half = t.full((n,), 0.5, device=device)
    with t.no_grad():
        z_plain, ld_plain = model.flow(x)
        z_t0, ld_t0 = model.flow(x, zeros)
        flow_gap = max(
            (z_plain - z_t0).abs().max().item(), (ld_plain - ld_t0).abs().max().item()
        )
        prior_gap = (prior.log_prob(z_plain) - prior.log_prob(z_plain, t_level=zeros)).abs().max().item()

        # At init every coupling output projection is zero, so the flow is the
        # identity for *every* input and a t-sensitivity test would be vacuous.
        # Open the *last* coupling (the one that defines the output) and the
        # prior head, then ask whether t moves the output.  All edits are
        # restored afterwards.
        proj = model.flow.blocks[-1].dnn.final_proj
        saved_pw = proj.weight.detach().clone()
        saved_pb = proj.bias.detach().clone()
        saved_fw = model.flow.time_mlp[2].weight.detach().clone()
        saved_fb = model.flow.time_mlp[2].bias.detach().clone()
        proj.weight.normal_(0.0, 0.02)
        proj.bias.zero_()
        model.flow.time_mlp[2].weight.normal_(0.0, 0.05)
        model.flow.time_mlp[2].bias.normal_(0.0, 0.05)
        z_a, _ = model.flow(x, zeros)
        z_b, _ = model.flow(x, half)
        t_effect = (z_a - z_b).abs().max().item()
        proj.weight.copy_(saved_pw)
        proj.bias.copy_(saved_pb)
        model.flow.time_mlp[2].weight.copy_(saved_fw)
        model.flow.time_mlp[2].bias.copy_(saved_fb)

        saved_hw = prior.head.weight.detach().clone()
        saved_hb = prior.head.bias.detach().clone()
        saved_tw = prior.time_embed.mlp[2].weight.detach().clone()
        saved_tb = prior.time_embed.mlp[2].bias.detach().clone()
        prior.head.weight.normal_(0.0, 0.02)
        prior.time_embed.mlp[2].weight.normal_(0.0, 0.05)
        prior.time_embed.mlp[2].bias.normal_(0.0, 0.05)
        prior_t_effect = (
            prior.log_prob(z_plain, t_level=zeros) - prior.log_prob(z_plain, t_level=half)
        ).abs().max().item()
        prior.head.weight.copy_(saved_hw)
        prior.head.bias.copy_(saved_hb)
        prior.time_embed.mlp[2].weight.copy_(saved_tw)
        prior.time_embed.mlp[2].bias.copy_(saved_tb)
    results["8_time_conditioning"] = {
        "flow_gap_at_t0": flow_gap,
        "prior_gap_at_t0": prior_gap,
        "flow_change_at_t05": t_effect,
        "prior_change_at_t05": prior_t_effect,
    }
    checks["8_time_conditioning"] = (
        flow_gap < 1e-6 and prior_gap < 1e-6 and t_effect > 1e-6 and prior_t_effect > 1e-6
    )

    # ---- 9. gradients reach all three modules ----------------------------
    # The Python scan keeps all 256 recurrent steps alive in the graph, so this
    # backward is the peak-memory gate: free the earlier graphs and chunk the
    # prior to one sample.
    if device.type == "cuda":
        t.cuda.empty_cache()
    model.zero_grad(set_to_none=True)
    bpd9, _ = model.bits_per_dim(x, prior_chunk=1, t_level=half)
    bpd9.mean().backward()
    missing = [n_ for n_, p in model.named_parameters() if p.grad is None]
    flow_grad = sum(p.grad.abs().sum().item() for p in model.flow.parameters() if p.grad is not None)
    prior_grad = sum(p.grad.abs().sum().item() for p in model.prior.parameters() if p.grad is not None)
    local_grad = sum(p.grad.abs().sum().item() for p in prior.local.parameters() if p.grad is not None)
    finite = all(t.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    results["9_gradients"] = {
        "missing": len(missing),
        "flow_grad": flow_grad,
        "prior_grad": prior_grad,
        "local_flow_grad": local_grad,
        "finite": finite,
    }
    checks["9_gradients"] = (
        len(missing) == 0 and flow_grad > 0 and prior_grad > 0 and local_grad > 0 and finite
    )

    # ---- 10. sampler + exact BPD bookkeeping -----------------------------
    if device.type == "cuda":
        t.cuda.empty_cache()
    with t.no_grad():
        gen = t.Generator(device=device).manual_seed(args.seed)
        z10 = prior.sample(4, device, generator=gen, temperature=1.0)
        x10, _ = model.flow.inverse(z10)
        finite10 = bool(t.isfinite(x10).all().item())
        bpd10, terms10 = model.bits_per_dim(x, prior_chunk=None, t_level=None)
        z10f, ld10f = model.flow(x)
        dims = 256 * 48
        manual = (
            -prior.log_prob(z10f) - ld10f.reshape(-1) + dims * math.log(127.5)
        ) / (dims * math.log(2.0))
        bpd_err = (bpd10 - manual).abs().max().item()
    results["10_sampler_bpd"] = {
        "sampler_finite": finite10,
        "sample_max_abs": x10.abs().max().item(),
        "sample_z_std": z10.std().item(),
        "bpd_mean": bpd10.mean().item(),
        "max_bpd_bookkeeping_error": bpd_err,
        "prior_bpd": terms10["prior_bpd"].mean().item(),
        "neg_logdet_bpd": terms10["neg_logdet_bpd"].mean().item(),
    }
    checks["10_sampler_bpd"] = finite10 and bpd_err < 1e-4

    # ---- 11. log-det floors ----------------------------------------------
    # Two paths make the likelihood unbounded below: the Cholesky diagonal
    # (square_plus) and the coupling scale (2 * sigmoid).  Both equal 1.0 at
    # init because the heads are zero-initialised, so an enabled floor must be
    # a no-op there and must still bind once a head collapses.  The floors are
    # plain floats, so set them, check, and restore.
    floor = float(prior.diag_floor) or 0.05
    with t.no_grad():
        lp_plain = prior.log_prob(z).clone()
        diag_idx = prior.tri_diag.nonzero(as_tuple=False).squeeze(-1) + prior.token_dim
        bias_backup = prior.head.bias[diag_idx].clone()
        scale_backup = [c.head.bias.clone() for c in local.couplings]

        prior.diag_floor = floor
        prior.scale_floor = floor
        local.scale_floor = floor
        init_gap = (lp_plain - prior.log_prob(z)).abs().max().item()

        prior.head.bias[diag_idx] = -50.0  # square_plus(-50) ~ 0.02, i.e. collapsed
        prior.diag_floor = 0.0
        _, low_c = prior._encode(t.zeros_like(z))
        diag_plain = t.diagonal(low_c, dim1=-2, dim2=-1).min().item()
        prior.diag_floor = floor
        _, low_f = prior._encode(t.zeros_like(z))
        diag_floored = t.diagonal(low_f, dim1=-2, dim2=-1).min().item()
        lp_collapsed = prior.log_prob(z)

        for c in local.couplings:
            c.head.bias.fill_(-30.0)  # 2 * sigmoid(-30) ~ 1.9e-13
        observed11 = t.zeros_like(z)
        rt11 = 0.0
        scale_min_plain = scale_min_floored = None
        for g in range(prior.num_groups):
            mask, idx = prior.group_masks[g], prior.group_indices[g]
            u, _ = local(z[:, mask], observed11, idx, None, g)
            rt11 = max(rt11, (local.inverse(u, observed11, idx, None, g) - z[:, mask]).abs().max().item())
            observed11 = observed11.clone()
            observed11[:, mask] = z[:, mask]
        probe = t.full((1, 4, prior.token_dim), -30.0, device=device)
        scale_min_floored = local._scale(probe).min().item()
        local.scale_floor = 0.0
        scale_min_plain = local._scale(probe).min().item()

        prior.diag_floor = 0.0
        prior.scale_floor = 0.0
        local.scale_floor = 0.0
        prior.head.bias[diag_idx] = bias_backup
        for c, b in zip(local.couplings, scale_backup):
            c.head.bias.copy_(b)
        restored_gap = (lp_plain - prior.log_prob(z)).abs().max().item()

    bound = floor / math.sqrt(1.0 + floor * floor)
    results["11_logdet_floors"] = {
        "floor": floor,
        "asymptotic_bound": bound,
        "init_logprob_gap": init_gap,
        "collapsed_diag_without_floor": diag_plain,
        "collapsed_diag_with_floor": diag_floored,
        "collapsed_scale_without_floor": scale_min_plain,
        "collapsed_scale_with_floor": scale_min_floored,
        "floored_roundtrip_error": rt11,
        "collapsed_logprob_finite": bool(t.isfinite(lp_collapsed).all().item()),
        "restored_logprob_gap": restored_gap,
    }
    checks["11_logdet_floors"] = (
        init_gap < 1e-6
        and diag_plain < bound
        and diag_floored >= bound * 0.999
        and scale_min_plain < bound
        and scale_min_floored >= bound * 0.999
        and rt11 < 1e-3
        and bool(t.isfinite(lp_collapsed).all().item())
        and restored_gap < 1e-6
    )

    print("\nFLoMA-v3 P0 gates")
    print("-" * 76)
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {results[name]}")
    print("-" * 76)
    print(f"all_passed={all(checks.values())}")

    out = HERE.parent / "reports" / "p0_gates_v3.json"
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