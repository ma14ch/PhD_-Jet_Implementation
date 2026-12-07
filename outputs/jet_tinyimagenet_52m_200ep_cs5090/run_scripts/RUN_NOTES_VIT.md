# ViT 52M — continuation of the 28-epoch run to 200 epochs on cs-5090

The ViT `jet_tinyimagenet_52m` run was already scheduled as a 200-epoch cosine
and simply stopped at epoch 28 (the 3.9955 BPD number in the reports). This run
continues it from that checkpoint on the remote RTX 5090 instead of retraining.

## Where

    ~/jet_run/jet_tinyimagenet_52m            code (copied from the workstation)
    ~/jet_run/checkpoints/jet_tinyimagenet_52m_200ep_cs5090/last.pt
                                              596 MB, epoch 28 / step 2716
    ~/jet_run/outputs/jet_tinyimagenet_52m_200ep_cs5090    logs, metrics.csv
    ~/jet_run/logs/stdout_vit200.log, logs/watchdog_vit.log
    ~/jet_run/run_vit200.sh, status_vit.sh, watchdog_vit.sh

Config: `jet_tinyimagenet_52m/configs/tinyimagenet_52m_200ep_cs5090.json`

## What is different from the original 28-epoch run

* `batch_size` 32 -> **64**, `grad_accum` 32 -> **16** (effective batch unchanged
  at 1024). Measured on this box at 64x16: 737-741 img/s, 92% GPU utilisation,
  486 W, 10.7 GiB. Reference points: 32x32 = 575 img/s, 128x8 = 718 img/s,
  256 and 512 OOM (activations scale linearly with the micro-batch; 30.4 GiB
  was already allocated at 256).
* The ViT has **no BatchNorm**, only LayerNorm, so a bigger micro-batch does not
  change any batch-dependent statistics. This is why the batch change is safe
  here and was not safe for the MambaVision port.
* `steps_per_epoch` stays 97 (`1552 // 16`) and `total_steps` stays 19400, which
  is what let `train.py`'s resume guard accept the checkpoint and what keeps the
  lr schedule bit-identical: at step 2770 the log reads `lr=2.98e-04`, the same
  value the original run had at epoch 28.
* `ckpt_every_steps` 500 -> 250; output/checkpoint dirs are new.

## Restart / resume

    ssh jet5090
    bash ~/jet_run/status_vit.sh     # progress, GPU, checkpoints
    bash ~/jet_run/run_vit200.sh     # idempotent: no-op if alive, resumes if dead

`watchdog_vit.sh` runs from the user crontab every 10 minutes and restarts the
run only if the process is gone while `results.json` still says `"status":
"running"`. The run itself lives in a detached `screen` session `jetvit200`.

## Expected

~6.5 h (ETA 6h27m at step 2777), 172 remaining epochs. Targets to compare:
3.9955 at epoch 28 on the 3070 original run, and 3.9908 best for the
MambaVision faithful port over its full 200 epochs.