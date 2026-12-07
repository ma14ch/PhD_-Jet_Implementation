# JET-MambaVision faithful port — 200-epoch run on cs-5090

Purpose: extend the `jet_mambavision_52m_original` variant to the full
Tiny-ImageNet schedule used by the ViT baseline (200 epochs, lr 3e-4, 10%
warmup, effective batch 1024), from scratch, on the remote RTX 5090 host.

## Where things live (user `cs` @ 172.25.230.64, host `cs-5090`)

    ~/jet_run/venv                      python 3.12.13 venv, site-packages
                                        copied from the local conda `main`
                                        (torch 2.15.0+cu134, sm_120 capable)
    ~/jet_run/jet_mambavision_52m_original      code, byte-identical to local
    ~/jet_run/datasets/tiny-imagenet-200        100k train / 10k val JPEGs
    ~/jet_run/outputs/jet_mambavision_52m_original_200ep     logs + metrics
    ~/jet_run/checkpoints/jet_mambavision_52m_original_200ep best.pt / last.pt
    ~/jet_run/logs/stdout_200ep.log, logs/watchdog.log
    ~/jet_run/run_200ep.sh, status.sh, watchdog.sh

Config: `jet_mambavision_52m_original/configs/tinyimagenet_mambavision_52m_original_200ep.json`

## Deviations from the 28-epoch reference run

* `epochs` 28 -> 200 (fresh run, not a continuation: the 28-epoch checkpoint
  ended a 28-epoch cosine at lr 0, and `train.py` refuses a step-count change).
* **`batch_size` 64 -> 512, `grad_accum` 16 -> 2** (effective batch 1024
  unchanged). Measured on this box: 187 img/s at 64x16, 1424 img/s at 512x2,
  because the Python selective-scan loop makes every micro-batch
  launch-bound, so per-micro-batch wall time is ~constant. Cost of the change:
  BatchNorm statistics are computed over 512 samples instead of 64, so this run
  is NOT numerically comparable to the 64x16 28-epoch run.
* `ckpt_every_steps` 500 -> 250 (a checkpoint every ~3 minutes).

## Restart / resume after a disconnect or reboot

    ssh jet5090
    bash ~/jet_run/status.sh      # progress, GPU, checkpoints
    bash ~/jet_run/run_200ep.sh   # idempotent: no-op if alive, resumes if dead

A user crontab entry runs `watchdog.sh` every 10 minutes at host level, so a
crash or reboot is recovered automatically within 10 minutes (resume loses at
most the steps since the last checkpoint, ~3 min). The run itself lives in a
detached `screen` session named `jet200`, so an SSH drop does not affect it.

## Gotcha found here

`train.py` only refuses to resume when `total_steps` differs. Changing
`batch_size` and `grad_accum` in opposite directions leaves `total_steps`
unchanged, so a run with a different micro-batch silently resumes someone
else's checkpoint. Always clear `checkpoints/<run>` when the batch changes.