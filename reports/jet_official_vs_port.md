# Official JET (big_vision) vs. the PyTorch implementation in this repo

Scope: `jet_pytorch_tinynet/big_vision/` (the official release, read-only clone) compared against
the code this repo actually trains with (`jet_pytorch/`). Every claim below is tied to a file:line
that was read in this session, and the one claim that changes reported numbers is backed by a
measurement in §8.

**Lineage note:** the PyTorch code in this repo is not an independent port of big_vision — it derives
from [`btrude/jet-pytorch`](https://github.com/btrude/jet-pytorch) v0.0.2 (Apache-2.0), which is
itself a PyTorch port of `big_vision/models/proj/jet/jet.py`. §5 quantifies that relationship, and it
changes how §4.1 and §4.3 should be read: the missing conditioning path is inherited, while the BPD
convention is ours to fix.

---

## 1. What was actually cloned

`jet_pytorch_tinynet/big_vision` is `google-research/big_vision` at `0127fb6`
("Update big_visio main README with JetFormer code"), remote
`https://github.com/google-research/big_vision`. It is **JAX/Flax**, not PyTorch.

| Piece | Path | Role |
|---|---|---|
| JET flow | `big_vision/models/proj/jet/jet.py` | invertible coupling flow (`Model.forward` / `Model.inverse`) |
| JET trainer | `big_vision/trainers/proj/jet/train.py` | unconditional/class-conditional MLE loop |
| JET config | `big_vision/configs/proj/jet/imagenet64.py` | the only JET recipe shipped |
| JetFormer | `big_vision/models/proj/jetformer/jetformer.py` | Gemma decoder that models the **flow latent** |
| JetFormer trainer | `big_vision/trainers/proj/jetformer/{train.py,predict_fns.py}` | joint image/text AR training + sampling |
| Patch embedder | `big_vision/models/proj/jetformer/patch_pca.py` | used with `skip_pca=True` → patchify + dequant noise only |

Two things worth stating explicitly, because they bear on how this clone may be cited:

- **There is no "tinynet" anywhere in it.** `grep -ri 'tinynet|tiny_imagenet'` over the whole clone
  returns nothing; the only JET dataset is `downsampled_imagenet/64x64`
  (`configs/proj/jet/imagenet64.py:35`). The directory name is ours, not the release's.
- **JET appears twice, with different hyperparameters.** Standalone JET uses `ps=4` and mixed
  channel/spatial couplings; inside JetFormer the flow is an "adaptor" with `ps=1` and
  `kinds=('channels',)` only (`configs/proj/jetformer/jetformer_imagenet2012.py:151-157`). So the
  official release does not define one JET configuration; a port must say which consumer it mirrors.

---

## 2. Side-by-side

| | Official (`configs/proj/jet/imagenet64.py`) | This repo (`configs/*.json`, `jet_pytorch/models/jet.py`) |
|---|---|---|
| Framework | JAX + Flax Linen + optax + distrax + TFDS | PyTorch + `torch.compile` + AdamW + custom readers |
| Dataset | `downsampled_imagenet/64x64` | MNIST 28², MNIST-M, Tiny-ImageNet 64² (PNG folders) |
| Couplings `depth` | 32 (or 64) | 8 / 16 / 32 |
| `block_depth` | 2 (or 5) | 1 / 2 |
| `emb_dim`/`block_width` | 512 | 128 |
| `num_heads` | 8 | 4 |
| `ps`, `patch_dim` | 4, 48 | 2, 4 (MNIST) / 12 (MNIST-M) / 48 (TIN) |
| `kinds` | `('channels'×4,'spatial')` | same tuple (`jet.py:96-99`) |
| spatial projs | checkerboard±, vstripes±, hstripes± | same (`jet.py:100-106`) |
| `scale_factor` | 2.0 | 2.0 |
| Batch | 1024 | 32–128 + `accumulate_steps` |
| LR schedule | 10% warmup → cosine **to 0** (`utils.py:1119`) | 10% warmup → cosine **floor `min_lr_scale=0.01`** (`utils.py:29-40`) |
| Adam | `scale_by_adam(b2=0.95, mu_dtype=bfloat16)`, wd 1e-5, clip 1.0 | AdamW(0.9, 0.95), wd 1e-5, clip 1.0 |
| Conditioning | label → cross-attention, `condition_drop_prob` → CFG | **absent** |
| Prior over *z* | JetFormer (AR mixture-of-Gaussians) | **isotropic Gaussian draw** |
| Memory strategy | `nn.remat(nothing_saveable)` + `nn.scan` + FSDP | plain `nn.ModuleList`, no activation checkpointing |
| Reported result | 3.72 bpd (32/2), 3.66 bpd (64/5) @200 epochs | not comparable — see §4.3 |

---

## 3. What the port gets right (verified, not assumed)

These are the invariants that make it legitimate to call the port "JET-shaped":

1. **Identity initialization is exact.** `final_proj` is zero-initialised in both
   (`jet.py` official: `kernel_init=nn.initializers.zeros`; ours: `init.zeros_` at `models/jet.py:348`),
   so `raw_scale=0 ⇒ scale=sigmoid(0)·2=1`, `bias=0`, `logdet=log σ(0)+log 2=0`.
   Measured on an untrained port model: `max|z − patchify(x)| = 0.0`, `max|logdet| = 0.0` (§7).
2. **The affine parameterisation and its ceiling are identical**: `σ(raw)·scale_factor`,
   `logdet = log σ(raw) + log(scale_factor)`, summed over all non-batch axes
   (`jet.py` official:126-131; ours: `models/jet.py:284-289`). Per-dimension the scale is bounded by
   `2`, so the coupling-scale ceiling our diagnostics complain about is a property of *JET itself*,
   not a porting artifact.
3. **The shape-preserving split trick is faithfully reproduced.** Both branches must land on
   `(n_tokens, patch_dim/2)`: channel coupling mixes features (`ntk,km→ntm`, split last dim),
   spatial coupling mixes tokens (`ntk,tm→nmk`, split token dim, then `... n (s c) → ... (n s) c`
   with `s=2`). For 64²·3 with `ps=4` both give `(256, 24)`. That is why the official code can use one
   scanned module and `jax.lax.cond`; ours reproduces the einsums and the `cut`/`uncut` rearranges
   verbatim (`models/jet.py:232-273`).
4. **Coupling masks are constructed the same way**, including the `-inv` swap and the row/col parity
   for checkerboard (`get_spatial_coupling` vs `get_spatial_coupling_init`). For even token-grid width
   `nw` the two partitions are provably identical, because official parity is
   `(i·(nw+1)+j) mod 2` and ours is `(i+j) mod 2`; with `nw` even, `nw+1` is odd ⇒ same.
   (Aside: for **odd** `nw` the official formula degenerates to vertical stripes; ours cannot, and
   ours additionally raises on odd `n` rather than silently truncating with `size=n//2`.)
5. **Transformer-block inits match where it matters**: `Encoder1DBlock` uses
   `kernel_init=xavier_uniform` for attention (`models/vit.py:94`) and `MlpBlock` uses xavier kernels
   with `bias_init=normal(stddev=1e-6)` (`models/vit.py:66-69`); ours sets exactly those
   (`models/jet.py:395-397`, `424-427`). Positional embedding is a learned parameter with
   `std = 1/√width` in both. MLP inner dim `4·width` in both.
6. **Exact arithmetic on the permutations.** Official: `precision="highest"` on the einsums. Ours:
   `@autocast(enabled=False)` + `precision("highest")` context. Same reason in both — a bf16 matmul
   against a permutation matrix is the one place where a rounding difference destroys invertibility.

Only init difference found: official `init_proj` is a Flax `Dense` (lecun_normal kernel), ours is
`nn.Linear` (kaiming_uniform, a=√5). Second-order.

---

## 4. Differences that change what this repo may claim

### 4.1 The conditioning path is missing entirely (largest functional gap)

Official `DNN` takes `context` and adds a cross-attention residual whose output kernel is
zero-initialised, so conditioning starts as a no-op and the model remains exactly identity-at-init
(`models/proj/jet/jet.py:50-56`). `Coupling.forward/inverse` and `Model.forward/inverse` all thread
`context`, and the trainer feeds it from the label with a drop probability:

- `trainers/proj/jet/train.py:306-317` — `context = batch["label"][:, None] * (~drop)`,
  `condition_drop_prob = 0.1`.
- JetFormer adds `drop_labels_probability=0.1` plus a real CFG sampler
  (`predict_fns.py:83-100`, `CFGDensity`).

Our port has no `context` argument anywhere: `DNN.forward(self, x)` (`models/jet.py:353`),
`Coupling._setup` calls `self.dnn(x1)`, `Jet.forward(x)` takes no second input. Consequences:

- We are **unconditional-only**, and there is no guidance knob. Any paper number that involves
  class-conditional FID/IS is structurally unreachable, and any comparison must be restricted to the
  unconditional bound.
- This gap is **inherited, not introduced**: `btrude/jet-pytorch/jet_pytorch/jet.py` has the same
  `DNN.forward(self, x)` signature with no `context`, and its `train()` never builds one. Its README
  states the loader "does not load/support labels". So the entire PyTorch lineage of JET is
  unconditional, and the `200M` ImageNet-64 checkpoint on the HF hub is an *unconditional* model —
  which is exactly the regime where §4.2's latent-isotropy problem bites hardest.
- The label-as-scalar-feature trick (`label[:, None]` fed straight into MHDA, dimension 1) is also
  absent, so there is nothing to port incrementally; the cross-attention must be added to `DNN`,
  threaded through `Coupling` and `Jet`, plus a `condition_drop_prob` in the trainer.

### 4.2 In the official stack, sampling from the latent Gaussian is *engineered*, not hoped for

This is the most useful thing the clone tells us about our own failure mode. Official JetFormer does
three things our port does not:

1. **A learned prior over the flow latent.** `models/proj/jetformer/jetformer.py` is a Gemma
   decoder over soft tokens with a mixture-of-Gaussians head (`num_mixtures=1024`,
   `_square_plus` scale parameterisation, `scale_tol`), sampled autoregressively with a temperature
   (`SAMPLING_PARAMS`: `(3, 0.94)` for the 350M model). Images are generated by AR-sampling `z` and
   then `adaptor.inverse(z)`.
2. **A reserved noise slice of the latent.** `latent_noise_dim = 16·16·3 − 128 = 640` of the 768
   dims per token are (a) *removed before the transformer sees them*
   (`trainers/proj/jetformer/train.py:229-233`), (b) given an **exact** `N(0,I)` NLL term during
   training (`:380-387`, `noise_nll`), and (c) filled with fresh standard normals at sample time
   (`:643-648`) before decoding. Prior matching for those dims is therefore not a penalty and not an
   optimisation target — it is true by construction, and only the remaining 128 dims/token carry
   structure.
3. **Noise on the input, so the inverse map is defined off the manifold.** A pixel-space curriculum
   (`noise_scale = 64.0`) that rounds to `[0,255]`, adds Gaussian noise, rounds again, and rescales
   (`:359-370`) — which thickens the data measure in image space — plus `input_noise_std = 0.3`
   teacher-forcing noise on the AR latent inputs, "to make autoregressive sampling more robust"
   (`:389-401`, comment verbatim).

Read against our two known failure axes (latent radius `std(z)≈0.49`, and latent effective rank 67
despite fixed radius), the official answer is structural: it never asks an isotropic draw in
12288 dims to land on the data manifold. Our `randn(n_patches, patch_dim) → inverse`
(`sampling.py:59`, `training.py:92`) does exactly that, and our λ-penalty is an approximate
substitute for a mechanism the reference implementation implements by construction.

### 4.3 The BPD convention differs by ≈7 bits/dim, and the port's version is the invalid one

Official (`trainers/proj/jet/train.py:274-277`):

```python
nll = -normal.log_prob(logits)
nll = jnp.sum(nll + np.log(127.5), axis=range(1, nll.ndim))   # per-element ⇒ D·log(127.5)
bits = nll - logdet
normalizer = np.log(2) * dim_count
```

Ours (`jet_pytorch/utils.py:94-98`):

```python
gaussian_nll = t.sum(gaussian_nll, dim=...)          # summed FIRST
dequantization_nll = t.full_like(gaussian_nll, t.log(t.tensor(128.0)))  # then ONE constant
nll = gaussian_nll + dequantization_nll
```

The correction is added *after* the reduction, so it contributes `log(128)/(ln2·D)` ≈ 5.7e-4 bpd
instead of `log(128)/ln2` ≈ 7.0 bpd. Measured (§7): on an untrained model the port reports
**1.5727 bpd** where the official formula gives **8.5582 bpd** — delta 6.9854. An 8-bit dataset has a
uniform-density floor of 8 bpd, so a freshly-initialised identity flow *must* score above 8; scoring
1.57 is the fingerprint of the missing `D·` factor, not a modelling choice.

Three follow-ups:

- **This is a regression this repo introduced, and upstream was right.** The first commit
  (`2e875de`, 2026-07-24) copied btrude's `bits_per_dim` verbatim, which sums the correction
  *per element*:
  `t.sum(nll + t.log(t.tensor(127.5)), dim=range(1, nll.dim()))` (`btrude/jet_pytorch/util.py:90-99`).
  Our commit `1aecc86` (2026-08-13, "add reliable 50-epoch latent Gaussianity study") replaced it
  with `likelihood_terms`, whose message says *"use exact uniform dequantization with matching
  log(128) correction"* — the intent was right, but the constant was moved **after** the reduction,
  which silently deleted the factor of `D`. `scripts/create_experiment_notebooks.py:108` still uses
  the correct `dimensions * math.log(127.5)` form, so notebook-derived numbers and
  `metrics.json` numbers are currently on **different scales** and must not be mixed in one table.
  So any btrude-reported BPD (including the HF `200M` model's own numbers) is directly comparable to
  the *official* convention, not to ours.
- Second-order convention difference: our `preprocess` maps 256 levels onto `[-1,1)` with bin width
  `1/128`; official maps `0…255 → [-1,1]` (endpoints inclusive) with bin width `1/127.5`. Worth
  0.004 bpd — negligible, but it means exact reproduction of 3.72 bpd is impossible anyway.
- Official also dequantises **at eval time** (`train.py:399`), which ours does too
  (`preprocess` is used in the validation loop). That part is consistent.

### 4.4 Frozen masks: buffers vs `FREEZE_ME` parameters ⇒ no weight portability

Official stores the projections as *parameters* whose names carry a marker —
`channel_coupling_masks-FREEZE_ME`, `spatial_coupling_masks-FREEZE_ME` (`jet.py:192,198`) — and
freezes them declaratively via the optimizer schedule `('.*FREEZE_ME.*', None)`
(`imagenet64.py:74`), which routes them to `optax.masked(optax.set_to_zero(), frozen_mask)`
(`optax.py:83-97`), plus `('.*FREEZE_ME.*','replicate')` in the sharding strategy. Ours registers
them as buffers (`models/jet.py:144-145`), so they never enter `model.parameters()`.

The effect is the same; the *consequences* differ per checkpoint family:

- **JAX/big_vision checkpoints: not loadable.** The key trees are structurally different
  (`couplings/...` + `channel_coupling_masks-FREEZE_ME` vs `blocks.{i}.dnn.*` +
  `channel_projections`), and the scanned parameter layout has no counterpart in a `ModuleList`.
- **btrude PyTorch checkpoints: loadable, and equivalent.** This repo's `Coupling`/`DNN`/`Encoder`/
  `MLP` and the two buffer names are byte-identical to upstream, so the key sets match exactly.
  Verified in §8: 97 keys on both sides, no symmetric difference, and copying upstream weights into
  this class reproduces `forward` to `0.0` (bit-exact) in fp32. The caveat is only that
  `utils.get_pretrained()` is **dead code** — no caller wires it into `sample.py`/`training.py` — so
  the HF `jet_imagenet64x64_200m` weights are reachable only by calling that helper by hand with the
  paper-default config.
- The official marker documents intent inside the checkpoint itself; ours relies on a reader knowing
  buffers are frozen.

### 4.5 Latent layout: token-shaped vs image-shaped

Official `Model.forward` ends with an `einops.rearrange` back to `b (h hp) (w wp) c`
(`jet.py:240-245`), so `z` has *image* shape and `Model.inverse` consumes image shape. Ours returns
patchified `z` from `forward` and expects patchified `z` in `inverse`
(`models/jet.py:172-207`). The density is identical (same `D`, isotropic prior is reshape-invariant),
but latent tensors are **not interchangeable without a reshape** — which matters for the saved
`outputs/*/sample_latents_epoch_*.pt` files and for any notebook that compares our `z` against a
reference `z`.

### 4.6 Scale machinery: why the port is 2M parameters instead of 200M

Official wraps the coupling in `nn.remat(..., policy=nothing_saveable, methods=("forward","inverse"))`
and runs all `depth` layers through `nn.scan` with `variable_axes={"params": 0}`, `split_rngs`
(`jet.py:201-228`), on top of FSDP/`mesh` sharding, async global checkpointing, and a TFDS prefetch
pipeline. Ours builds `coupling_layers` independent `nn.Module` instances in a `ModuleList` and keeps
every activation; batch 1024 becomes 32–128 with gradient accumulation.

This is the honest explanation for the reduced configuration: it is a **memory constraint**, not a
documented equivalence. Related: the official `imagenet64.py:69` comment says `# rsqrt schedule.` two
lines above a config that actually requests `decay_type='cosine'` — the comment is wrong, so do not
port "rsqrt" from it.

### 4.7 Permutation seeding is a constant in the port

Official draws each channel permutation from the model-init RNG:
`jax.random.permutation(jax.random.fold_in(k, i), c)` (`jet.py:262`). Ours hard-codes a generator
seed inside the builder: `generator.manual_seed(0)` (`models/jet.py:14-18`). So across all our A/B/C
capacity runs the permutation *family* is identical and is not a randomised nuisance variable. That
makes those comparisons cleaner, but it also means we have never measured sensitivity to permutation
choice, and the port is not re-seedable without editing the builder.

### 4.8 What this repo has that the official release does not

Genuine deltas in our favour, worth keeping in the thesis narrative:

- **Latent-Gaussianity instrumentation.** Official JET logs `bits`, `nll`, `logdet`, grad/param/update
  norms and nothing about the latent distribution. Ours computes per-epoch per-dimension moments
  (mean, var, skew, excess kurtosis) and derived `std(z)`, `E[z²]`, `gaussianity_score`
  (`training.py:100-146`), plots them against the `N(0,I)` reference, and selects a *second* best
  checkpoint by gaussianity (`training.py:300-306`). No such diagnostic exists in the reference code.
- **Reproducibility of the sampling story**: fixed-noise sample grids across epochs plus persisted
  pre-image latents (`training.py:66-99`), checkpoint-carried model/dataset/train config
  (`training.py:307-319`).
- **`minitrain_bits` counterpart**: official evaluates on `train[:4096]` as an overfit gauge
  (`imagenet64.py:80-86`); ours reports full-train BPD per epoch. Same intent, different cost.

---

## 5. Provenance: this repo vs. `btrude/jet-pytorch`

Method: shallow read-only clone into `/tmp/jet-quarantine` (`--depth 1`, nothing executed), then
`diff -u` against the repo, then a weight-level equivalence test (§8).

Upstream layout: `jet_pytorch/{jet.py, util.py, train.py, sample.py, __init__.py}`, `setup.py`
(version `0.0.2`, Apache-2.0, `fire` CLI), one PNG in `output/`. Its README describes it as "a PyTorch
port of the code from Jet… originally written in Jax and included as part of big_vision", and ships a
`downsampled imagenet 64x64` checkpoint on the HF hub.

### 5.1 The architecture file *is* upstream's, plus 24 lines

`diff jet_pytorch/jet.py → jet_pytorch/models/jet.py`: **3 hunks, +21 / −3 lines.** `Coupling`,
`DNN`, `Encoder`, `Encoder1DBlock`, `MLP` and `Jet.patchify/unpatchify/forward/inverse` are
byte-identical (verified by an empty region diff). So every property of the flow itself — coupling
parameterisation, mask construction, identity init, transformer inits, exact-precision einsums — is
inherited unchanged, and any deviation from JET attributed to *this* repo must come from the
training/evaluation wrapper or the config, never from the model code.

The 24 lines are all guardrails plus one geometry fix:

| Change at `models/jet.py` | Upstream behaviour | When it bites |
|---|---|---|
| `get_spatial_coupling(layers, patch_size, width, height, …)` → `(…, height, width, …)` (`:25`) | The helper's own call site passes `(self.img_height, self.img_width)` into `(width, height)`, so `nh`/`nw` are **transposed** | Square grids: identical (verified: spatial masks equal). Non-square: upstream still builds a valid permutation matrix, but the checkerboard/hstripe/vstripe partition is computed on the transposed grid — demonstrated in §8 for 32×16/`ps=4`, where upstream's conditioning-token set mixes both checkerboard colours and ours is a single colour class |
| `if n % 2: raise ValueError` (`:31-32`) | `t.arange(n//2)` truncates, producing a mask that is **not** a permutation (n=3 → column sums `[2,1,1]`, row sums `[1,2,1]`) silently | Any grid with an odd token count; with a non-permutation mask the split einsum adds two tokens into one slot, i.e. the coupling stops being a bijection |
| `else: raise ValueError(unknown spatial coupling projection)` (`:50-51`) | `UnboundLocalError: idx1` | Any typo in `spatial_coupling_projs` |
| 6 constructor validations (`:95-109`): `patch_size>0`, `patch_dim` even, `block_width % num_heads`, `img_dims % patch_size`, `n_patches == (H/ps)(W/ps)`, `coupling_types ⊆ {channels, spatial}` | Accepted; fails later inside einops/einsum with an opaque shape error | Directly relevant to us: the capacity sweep (`A_8x1`, `B_16x2`, `C_32x2`) varies exactly these fields |

### 5.2 Things upstream also does not have — so this repo did not "drop" them

- **No conditioning path** (see §4.1), no latent-noise dims, no prior over `z`, no JetFormer.
- **Sampling is the same recipe.** Upstream hard-codes
  `Normal(0, 1).sample((16, 256, 48)) → model.inverse(...)` (`jet_pytorch/sample.py:61`), i.e. the
  isotropic-latent draw our `sampling.py:59` generalises over `model_config`. The practice predates
  this repo; so does its risk. Upstream ships no evidence that the recipe holds at
  `D = 12288` beyond the pretrained model's own picture grid.
- **Reduced capacity is upstream's own design choice**, not our compromise: "The training code favors
  gradient accumulation over alternatives like gradient checkpointing, allowing this script to run on
  GPUs with less than 8GB of VRAM." Our port inherits the absence of `checkpoint()`/remat, which is
  §4.6's constraint.
- The `200M` HF checkpoint is an **unconditional** ImageNet-64 model. If we ever compare against it
  (§4.4), we are comparing unconditional-to-unconditional, which is the right comparison — but not
  the paper's headline.

### 5.3 Wrapper-level divergence (the substantive part of the diff)

| | upstream `jet_pytorch/{util,train,sample}.py` | this repo |
|---|---|---|
| Entry point | `fire.Fire(train)` / `fire.Fire(sample)`, keyword defaults incl. hard-coded `/mnt/wsl/l/imagenet_downsampled` | `argparse --config`, five JSON experiment configs, `config.load_config` validates sections |
| Datasets | one `ImageDataset` (`torchvision.io.read_image` over `rglob("*.png")`), no labels | `data/image_folder.py` (PIL, L/RGB), `data/mnist.py` (IDX gzip + keras MNIST-M pickle); still no labels |
| Dequantization | `x*2-1 + U(0, 1/127.5)` (`util.py:80-83`) | `2(255x + U(0,1))/256 - 1`, bin width `1/128` (`utils.py:66-74`) |
| Likelihood | `bits_per_dim` with the correction **per element** ⇒ correct `D·log(127.5)` | `likelihood_terms` with one `log(128)` per sample ⇒ §4.3 bug |
| Metric numerics | `bits_per_dim` called **inside** `t.autocast("cuda", bfloat16)` ⇒ reported BPD and its gradient are bf16-rounded | `likelihood_terms(latent.float(), logdet.float(), …)` outside the autocast region; `mixed_precision` and `matmul_precision` are config knobs (upstream pins `"medium"` and always autocasts) |
| Metric surface | `(bpd, nll, logdet)` tuple | dict adding `gaussian_nll_per_dim`, `neg_logdet_per_dim`, `total_nll_per_dim` — the split that exposes compress-and-compensate |
| Accumulation | steps only when `steps % accumulate_steps == 0`; a partial window's grads survive the epoch boundary (`zero_grad` only inside that branch); `drop_last=True` | explicit remainder flush with `accumulation / window_size` grad rescaling; `zero_grad(set_to_none=True)` at epoch start; `drop_last=False` |
| Validation loader | `shuffle=True` | `shuffle=False` |
| Checkpoint | `{model, opt, epoch}` | adds scheduler, `model_config`/`dataset_config`/`train_config`, validation dict, full history; `sampling.py` rebuilds the architecture from it, whereas upstream's `sample()` needs `jet_config` passed in and assumes the 256×48 latent shape |
| Diagnostics | stdout `print` of val bpd/nll/logdet, tqdm postfix | per-epoch `metrics.json`/`metrics.png`, per-dimension latent moments (`std(z)`, `E[z²]`, skew, kurtosis), reconstruction+sample grids with a fixed noise seed, persisted sample latents, dual best checkpoints (val BPD / gaussianity) |
| Pretrained weights | default path in `sample()` via `get_pretrained()` | helper retained at `utils.py:14-24`, never called (§4.4) |
| Packaging | `setup.py`, pip-installable, Apache-2.0 `LICENSE` | research repo, no `LICENSE`, no attribution |

### 5.4 Attribution, stated as a fact about the tree

The first commit (`2e875de`, "first_implementation") added 803 lines across `jet.py`, `train.py`,
`sample.py`, `util.py`, `__init__.py` — upstream's four files. `models/jet.py` is still upstream text
with 24 added lines, and `utils.py` still carries upstream's `get_pretrained()` pointing at
`btrude/jet_imagenet64x64_200m`. Upstream is Apache-2.0, which permits derivative use but asks that
the license and copyright/notice statements be retained in distributions; this repo currently has no
`LICENSE`, no `NOTICE`, and no provenance line in `README.md`. Before the repo is published with the
thesis, add: (i) the Apache-2.0 text or a pointer, (ii) one paragraph naming
`btrude/jet-pytorch` as the code base and big_vision + the JET paper as the algorithm, and (iii) the
list of what this repo changed (§5.1–§5.3 is already a suitable summary). This is a compliance and
positioning matter for the thesis artifact, not a correctness issue in the experiments.

---

## 6. Missing file reference

The message referenced `scripts/check_generator_health.py`. **It is not in the working tree.**
`scripts/` contains only `create_experiment_notebooks.py`, `prepare_mnist_datasets.py`,
`run_mnist_capacity_50.sh`, `run_remaining_mnist_capacity_50.sh`; a `**/check_generator_health.py`
glob and a repo-wide grep for the name return nothing. `verify_likelihood_and_prior_terms.py` is
likewise absent, while `outputs/smoke_reg_l3/`, `outputs/smoke_reg_l30/` and their checkpoints exist.
So the λ=3 / λ=30 runs were produced by tooling that is no longer in the repo, and the five-gate
health check referenced in my notes cannot be re-run as written. Anything downstream of those two
scripts should be treated as unreproduced until the scripts are restored.

---

## 7. What follows from this

1. **Fix the metric before comparing anything.** Make `likelihood_terms` add the dequantization term
   per element (i.e. `D·log(128)` under our own bin width, or switch to the official
   `1/127.5`+`value_range(-1,1)` convention wholesale). Historical curves can be recomputed from the
   stored `logdet`/latent in `metrics*.json`-and-checkpoint data rather than retrained. Until then,
   no number in `reports/*.md` or `metrics.json` is comparable to 3.72 bpd.
2. **Rename what we have.** This is "an unconditional, reduced-capacity, JET-shaped coupling flow on
   MNIST/TIN", not a JET reproduction. The two missing pieces for the latter are the conditioning
   path (§4.1) and a prior over `z` (§4.2).
3. **Two ports that attack our failure axes directly, in cost order:**
   - *Reserved noise dims* (§4.2.2): split the latent into an informative slice and a noise slice,
     give the noise slice an exact `N(0,I)` NLL, and refill it with normals at sampling. Cheap
     (loss-term + reshape), and it fixes radius **by construction** instead of via λ.
   - *Pixel-space input noise* (§4.2.3): round-to-int + Gaussian + round again, with a curriculum.
     Moderate cost (one more augmentation + likely more epochs); makes `inverse` well-defined on the
     neighbourhood an isotropic draw actually lands in.
   Both are closer to the reference than a stronger coupling penalty. The open 100-epoch λ=30 run is
   still worth doing — it measures whether the penalty *alone* closes the decorrelation gap — but if
   it does not, the official code says the next move is structural, not λ=100.
4. **The `btrude` 200M checkpoint *is* usable here** — same key tree, verified weight-copy-equivalent
   (§4.4, §8). Wiring `get_pretrained()` into `sample.py` gives a reference-point unconditional
   ImageNet-64 sample grid on the *correct* bpd scale; the JAX/big_vision checkpoint remains
   unusable without a name-mapping shim.
5. **Add the provenance/attribution note (§5.4)** to `README.md` and a `LICENSE` before publishing
   the thesis repo. The model file is Apache-2.0 upstream text; the experiments and diagnostics are
   genuinely ours.

---

## 8. Verification

### 8.1 BPD convention (port vs big_vision)

Environment: `/home/ma14ch/miniconda3/envs/main/bin/python`, `CUDA_VISIBLE_DEVICES=""` (CPU).

```bash
python scripts/compare_bpd_convention_with_official.py
```

Output:

```text
dequantized bin width      : 0.00781250
identity-at-init |z-x| max : 0.0
identity-at-init |logdet|  : 0.0
port     BPD               : 1.5727
official BPD               : 8.5582
delta                      : 6.9854
MISMATCH: the port's BPD sits below the 8 bpd uniform-data floor, which means
likelihood_terms adds log(128) once per sample instead of once per dimension.
```

Setup: 8 synthetic 28×28×1 images through `preprocess()`, a 2-coupling / block_depth 1 / width 32
port model at initialisation, `D = 784`. "official BPD" recomputes `_bits_per_dim` from
`trainers/proj/jet/train.py:274-283` on the same `z`/`logdet`. The two zero gaps also confirm §3.1
(identity init is exact) and §4.5 (our `forward` returns token layout, hence the `patchify` before
comparison).

### 8.2 Weight-level equivalence vs `btrude/jet-pytorch`

Requires the read-only clone at `/tmp/jet-quarantine/jet-pytorch`
(`git clone --depth 1 https://github.com/btrude/jet-pytorch.git`); the script exits with `SKIPPED`
otherwise and loads upstream's `jet.py` as a standalone module — no upstream code path is executed
beyond constructing and running the model.

```bash
python scripts/compare_with_btrude_upstream.py
```

Output:

```text
=== 1. state-dict key sets (64x64 config) ===
  |keys| ours=97 upstream=97
  only ours: {}
  only upstream: {}
=== 2. same weights => same flow ===
  max|z_ours - z_upstream|   = 0.000e+00
  max|logdet difference|     = 0.000e+00
  inverse round-trip max err = 0.000e+00
=== 3. coupling masks on the square grid ===
  channel masks identical: True
  spatial masks identical: True
=== 4. non-square grid 32x16, ps=4 (true nh=8, nw=4, n=32) ===
  spatial masks identical: False
  ours     conditioning tokens: [0, 2, 5, 7, 8, 10, 13, 15, 16, 18, 21, 23, 24, 26, 29, 31]
  ours     (i+j) parities on the true grid: [0] - one value is a clean checkerboard, two means the partition is mixed
  ours     valid permutation matrix: True
  upstream conditioning tokens: [0, 2, 4, 6, 9, 11, 13, 15, 16, 18, 20, 22, 25, 27, 29, 31]
  upstream (i+j) parities on the true grid: [0, 1] - one value is a clean checkerboard, two means the partition is mixed
  upstream valid permutation matrix: True
=== 5. odd token count n=3 (img 12x4, ps=4) ===
  ours: ValueError -> spatial coupling requires an even number of patches
  upstream: built silently; column sums = [2.0, 1.0, 1.0], row sums = [1.0, 2.0, 1.0]
```

Reading: items 1–3 are the evidence that the model code is a faithful superset of upstream and that
upstream checkpoints load and compute identically here (bit-exact, not approximately). Item 4 is the
geometry fix in §5.1 — same permutation validity, different (correct vs transposed) colour class on a
non-square grid. Item 5 shows upstream's silent non-permutation mask at odd `n`, which this repo
refuses to build.

