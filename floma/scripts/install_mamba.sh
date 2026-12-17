#!/usr/bin/env bash
# Build only the fused selective-scan kernel (mamba-ssm 2.2.6.post3) inside the
# remote jet_run venv.  No PyPI access; sources come from ~/jet_run/floma_wheels.
set -uo pipefail
cd "$HOME/jet_run"
export PATH="$HOME/jet_run/venv/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=8
export MAMBA_FORCE_BUILD=TRUE

LOG="$HOME/jet_run/floma_install.log"
WHEELS="$HOME/jet_run/floma_wheels"
PY="$HOME/jet_run/venv/bin/python"
PIP="$HOME/jet_run/venv/bin/pip"

{
  echo "=== start $(date -Is) ==="
  "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cap', torch.cuda.get_device_capability(0))"
  "$PIP" install --no-index --find-links="$WHEELS" ninja setuptools wheel
  echo "=== mamba-ssm 2.2.6.post3 (source, C++20) ==="
  SRC="$HOME/jet_run/mamba_src/mamba_ssm-2.2.6.post3"
  rm -rf "$HOME/jet_run/mamba_src"
  mkdir -p "$HOME/jet_run/mamba_src"
  tar -xzf "$WHEELS/mamba_ssm-2.2.6.post3.tar.gz" -C "$HOME/jet_run/mamba_src"
  sed -i 's/-std=c++17/-std=c++20/g' "$SRC/setup.py"
  "$PIP" install --no-index --find-links="$WHEELS" --no-deps --no-build-isolation "$SRC"
  echo "mamba_ssm_status=$?"

  echo "=== minimal import patch ==="
  "$PY" - <<'PY'
import pathlib, sysconfig
sp = pathlib.Path(sysconfig.get_paths()["purelib"])
pkg = sp / "mamba_ssm"
(pkg / "__init__.py").write_text(
    '__version__ = "2.2.6.post3"\n'
    'from mamba_ssm.ops.selective_scan_interface import selective_scan_fn\n'
)
q = pkg / "ops" / "selective_scan_interface.py"
s = q.read_text()
old = "from mamba_ssm.ops.triton.layer_norm import _layer_norm_fwd"
new = (
    "try:\n"
    "    from mamba_ssm.ops.triton.layer_norm import _layer_norm_fwd\n"
    "except Exception:\n"
    "    _layer_norm_fwd = None"
)
if old in s:
    q.write_text(s.replace(old, new, 1))
print("patched", pkg)
PY

  echo "=== kernel smoke test ==="
  "$PY" - <<'PY'
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
B, D, L, N = 2, 16, 32, 8
u = torch.randn(B, D, L, device="cuda")
delta = torch.rand(B, D, L, device="cuda") + 0.1
A = -torch.rand(D, N, device="cuda")
Bm = torch.randn(B, N, L, device="cuda")
Cm = torch.randn(B, N, L, device="cuda")
Dv = torch.randn(D, device="cuda")
y = selective_scan_fn(u, delta, A, Bm, Cm, Dv, delta_softplus=False)
print("scan", tuple(y.shape), "finite", bool(torch.isfinite(y).all()))
y.sum().backward()
print("grads", u.grad is not None, delta.grad is not None, A.grad is not None)
PY
  echo "=== done $(date -Is) ==="
} > "$LOG" 2>&1