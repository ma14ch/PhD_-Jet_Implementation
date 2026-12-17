"""Per-image clean-BPD tail diagnostic for FLoMA-v3 (read-only).

Answers whether a val-BPD spike is a global problem or a few pathological
images.  Loads a checkpoint, runs forward passes at batch 32, prints the
distribution of per-image BPD and the prior term, and the per-image std(z).
Nothing is written and no checkpoint is touched, so it is safe to run
alongside a live training job.

    ssh jet5090 "cd ~/jet_run && venv/bin/python - floma_v3/checkpoints/floma_v3_50ep/last.pt 2048" < floma_v3/scripts/tail_diag_v3.py > floma_v3/reports/tail_last_ep40.log
"""
import sys
from pathlib import Path

import torch as t

HERE = Path("floma_v3/src").resolve()
sys.path.insert(0, str(HERE))

import data as data_mod  # noqa: E402
from floma_v3 import FLoMAv3  # noqa: E402
from prior import set_scan_backend  # noqa: E402

print("scan=", set_scan_backend("auto"), flush=True)
dev = t.device("cuda:0")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
ck = t.load(sys.argv[1], map_location=dev, weights_only=False)
model = FLoMAv3.from_config(ck["config"]).to(dev)
model.load_state_dict(ck["model"])
model.eval()
print("epoch", ck.get("epoch"), "best", ck.get("best_val_bpd"), flush=True)

ds = data_mod.TinyImageNet(Path("datasets/tiny-imagenet-200"), split="val", image_size=64, max_images=n)
dl = t.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=False)
gen = data_mod.make_generator(dev, 1234)
DEQ = math.log(127.5) / math.log(2.0)
print(f"dequant_bpd={DEQ:.6f}", flush=True)

bpds, priors, logdets, zstd = [], [], [], []
with t.no_grad():
    for b in dl:
        x = data_mod.dequantize(b.to(dev), generator=gen)
        z, logdet = model.flow(x)
        lp, tok = model.prior.log_prob(z, return_tokens=True, t_level=None)
        D = z.shape[-1] * z.shape[-2]
        nl2 = D * float(t.log(t.tensor(2.0)))
        bpds.append((-lp / nl2 - logdet.reshape(-1).float() / nl2 + DEQ).cpu())
        priors.append((-lp / nl2).cpu())
        logdets.append((-logdet.reshape(-1).float() / nl2).cpu())
        zstd.append(z.std(dim=(1, 2)).cpu())

bp = t.cat(bpds)
pr = t.cat(priors)
q = lambda v, p: float(t.quantile(v.float(), p))
print(f"n={bp.numel()}")
print(f"bpd   mean={bp.mean():.4f} median={q(bp,.5):.4f} p90={q(bp,.9):.4f} p99={q(bp,.99):.4f} max={bp.max():.4f}")
print(f"prior mean={pr.mean():.4f} median={q(pr,.5):.4f} p90={q(pr,.9):.4f} p99={q(pr,.99):.4f} max={pr.max():.4f}")
for th in (0.0, 1.0, 2.0, 5.0, 20.0, 100.0):
    c = int((pr > th).sum())
    print(f"  images with prior_bpd > {th:6.1f} : {c:5d}  ({100.0*c/bp.numel():.3f}%)")
print("worst 5 idx:", t.topk(bp, 5).indices.tolist(), "values:", [round(float(v), 3) for v in t.topk(bp, 5).values])
zs = t.cat(zstd)
print(f"per-image std(z): mean={zs.mean():.3f} median={q(zs,.5):.3f} p99={q(zs,.99):.3f} max={zs.max():.3f}")
