#!/bin/bash
# Download the Kinetics-400 validation set. CPU-only — do not burn GPU
# allocation on a file transfer.
#
# Requires outbound internet from compute nodes. Verify first with:
#   srun --partition=shared --time=00:05:00 --ntasks=1 \
#     curl -sSI https://s3.amazonaws.com/kinetics/400/val/part_0.tar.gz | head -1
# If that fails, the cluster firewalls compute nodes — run the script on a
# login or data-transfer node under tmux instead (see comment at bottom).

#SBATCH --job-name=k400_dl
#SBATCH --output=logs/k400_dl_%j.out
#SBATCH --error=logs/k400_dl_%j.err
#SBATCH --partition=a100
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --account=lisik3_gpu

mkdir -p logs
cd "$SLURM_SUBMIT_DIR"

# ---- Configure your target directory ----
# Use scratch/group storage, NOT home — this needs ~65GB peak.
K400_DIR=/home/kgarci18/data/sim-judg/finetuning/k400/data

bash ../evaluation/download_k400_val.sh "$K400_DIR" 8

# The script is resumable. If this job hits the walltime, just resubmit —
# completed shards are skipped and partial ones continue where they stopped.
#
# Login-node fallback (if compute nodes have no internet):
#   tmux new -s k400
#   bash scripts/download_k400_val.sh /scratch4/YOUR_PI/k400 4
#   # Ctrl-b d to detach, `tmux attach -t k400` to check on it.
#   Keep parallelism low (4) on a shared login node.

