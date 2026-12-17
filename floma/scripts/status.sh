#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -f floma/outputs/floma_l_joint_200ep/metrics.csv ]; then
  tail -n 5 floma/outputs/floma_l_joint_200ep/metrics.csv
else
  echo "no metrics yet: floma/outputs/floma_l_joint_200ep/metrics.csv"
fi