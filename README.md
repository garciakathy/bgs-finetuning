# Behavioral Geometric Supervision (BGS) aligns video foundation models with human social perception

This repository contains the code accompanying Behavioral geometric supervision aligns video foundation models with human social perception.

## Overview

We fine-tune video encoders (TimeSformer, V-JEPA 2/2.1) on human similarity judgments using three complementary objectives — triplet loss, RSA against the human similarity matrix, and a hybrid of both — and evaluate the resulting representations on held-out behavior, fMRI neural encoding, and out-of-distribution social-reasoning probes (PHASE).

## Citation

```bibtex
@inproceedings{garcia2026bgs,
  title     = {Behavioral Geometric Supervision Aligns Video Foundation Models with Human Social Perception},
  author    = {Garcia, Kathy and Isik, Leyla},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {Oral},
  url       = {https://arxiv.org/abs/2510.01502}
}
```

## Requirements

Install dependencies using:
```bash
pip install -r requirements.txt
```

Note: This codebase utilizes and was created in collaboration with an unreleased package - **DeepJuice** (Model zoology, feature extraction, GPU-accelerated brain + behavioral readout for CogNeuroAI research). Please contact the authors to request access to DeepJuice.

**DeepJuice Reference:**
```bibtex
@article{conwell2023pressures,
 title={What can 1.8 billion regressions tell us about the pressures shaping high-level visual representation in brains and machines},
 author={Conwell, Colin and Prince, Jacob S and Kay, Kendrick N and Alvarez, George A and Konkle, Talia},
 journal={bioRxiv},
 year={2023}
}
```

## Data Structure

The project expects data organized in the following structure:

```
data/
├── raw/
│   ├── videos/           # Video files (contact authors for access - under license)
│   └── utils/
│       ├── captions.csv
│       ├── test.csv
│       └── test_stimulus_data.csv
├── interim/
│   ├── similarity/
│   │   ├── train_triplets.csv      # Training triplet comparisons
│   │   ├── test_triplets.csv       # Test triplet comparisons
│   │   ├── all_triplets.csv        # Combined triplet data
│   │   ├── sim_judg_train_rsm.csv  # Training similarity matrix
│   │   ├── sim_judg_test_rsm.csv   # Test similarity matrix
│   │   ├── count_df_train.csv      # Training count data
│   │   └── test_df_counts.csv      # Test count data
│   ├── VideoSimilarityFinetuning/
│   │   └── model-<encoder>_<readout>_<probe_init>_<regime>/
│   │       └── best_model.pt    # written by finetuning/* runners
│   ├── PHASE/
│   │   └── phase_manifest.csv   # written by ood/prepare_phase_manifest.py
│   └── VideoNeuralEncoding/     # ridge-encoded features per V-JEPA variant
└── results/                     # CSVs + figures (rsa/, ooo/, ood_phase/, sample_efficiency/, ...)
```

### Data Access

**Important:** Video files are under license and not included in this repository. Please contact the authors to request access to the video dataset.

## Repository Layout

Scripts are split by purpose into top-level folders:

- `finetuning/` — model training (TimeSformer + V-JEPA triplet/RSA/hybrid finetunes, frozen-projector baselines, sample-efficiency runner, MPNet language-distillation)
- `evaluation/` — held-out behavioral evaluation (RSA on the 50-video test set, OOO accuracy sweeps, UCF101 action probe, VLM RSA, bootstrap CIs)
- `encoding/` — feature extraction and fMRI neural encoding (per-stim feature dump, ridge-encoder sweep over V-JEPA layers, voxel eRSA)
- `ood/` — PHASE out-of-distribution probe (manifest prep, linear probe, stats)
- `plotting/` — figure scripts (sample-efficiency curves, PHASE result plots, attention-rollout heatmaps and grids)
- `slurm/` — SLURM submission wrappers for the runners above

### Key scripts

**Training**
- `finetuning/finetune_timesformer_similarity.py` — TimeSformer triplet / RSA / hybrid finetune
- `finetuning/finetune_vjepa_similarity.py` — V-JEPA 2.1 ViT-B + LoRA finetune (triplet + RSA)
- `finetuning/finetune_vjepa_mpnet.py` — V-JEPA finetune against MPNet caption RSM
- `finetuning/frozen_projector_baselines.py` — frozen-encoder + trainable projector baselines

**Encoding & Feature Extraction**
- `encoding/encode_behavior_video.py` — encode video stimuli using trained models
- `encoding/encode_behavior_language.py` — encode language/text stimuli
- `encoding/neural_encoding_vjepa.py` — fMRI ridge sweep over V-JEPA layers

**Evaluation**
- `evaluation/test_rsa_timesformer.py` — TimeSformer RSA against the human test RSM
- `evaluation/test_rsa_vjepa.py` — V-JEPA per-layer RSA + neural encoding
- `evaluation/eval_ooo_video.py` / `evaluation/eval_ooo_language.py` — OOD OOO accuracy
- `evaluation/eval_ooo_sweep.py` — multi-checkpoint OOO sweep

## Reproducing the paper

The commands below produce the headline numbers and figures. All assume `data/` is populated as described in **Data Structure** above; SLURM wrappers under `slurm/` exist for every command shown here and are the recommended way to run them at scale.

### 1. Fine-tune V-JEPA on human similarity (headline result)

```bash
python finetuning/finetune_vjepa_similarity.py \
    --model vjepa2.1-vitb-dist \
    --readout linear_dense \
    --probe_init scratch \
    --data_dir data \
    --raw_dir data/raw \
    --interim_dir data/interim
# → data/interim/VideoSimilarityFinetuning/model-<tag>/best_model.pt
```

Other encoders / readouts / probe initializations are listed under **Model Variants** below. The TimeSformer counterpart is `finetuning/finetune_timesformer_similarity.py --variant hybrid`.

### 2. Behavioral RSA on the held-out 50-video test set

```bash
python evaluation/test_rsa_vjepa.py \
    --data_dir data \
    --model_name vjepa2.1-vitb-dist-384 \
    --extras hier_concat \
    --protocol per_layer
# → data/results/rsa/test_jepa_rsa_model-<uid>.csv  (one row per layer)
```

### 3. Odd-one-out (OOO) accuracy sweep

```bash
python evaluation/eval_ooo_sweep.py \
    --data_dir data \
    --triplets_csv data/interim/similarity/all_triplets.csv \
    --vitb_checkpoint data/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt \
    --vitb_readout linear_dense \
    --out_csv data/results/ooo/ooo_sweep.csv
```

### 4. fMRI neural encoding

```bash
# Pretrained baseline (per-layer ridge sweep across all V-JEPA variants)
python encoding/neural_encoding_vjepa.py --model_name vjepa2.1-vitb-dist-384

# Same sweep on a finetuned checkpoint
python encoding/neural_encoding_vjepa_finetuned.py \
    --checkpoint data/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt
```

### 5. PHASE out-of-distribution probe

```bash
# One-time: build the PHASE manifest (requires SocialGNN clone + PHASE MP4s)
python ood/prepare_phase_manifest.py --out_csv data/interim/PHASE/phase_manifest.csv

# Per-checkpoint genset classification
python ood/phase_ood_probe.py \
    --manifest_csv data/interim/PHASE/phase_manifest.csv \
    --checkpoint data/interim/VideoSimilarityFinetuning/model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt \
    --model_name vjepa2.1-vitb-dist \
    --readout linear_dense --probe_init scratch \
    --run_tag vjepa-hybrid \
    --out_dir data/results/ood_phase

python ood/phase_ood_stats.py --results_dir data/results/ood_phase
```

### 6. Sample-efficiency curve

```bash
# One sbatch job per (N, seed) pair; aggregate with the plot script.
python finetuning/sample_efficiency_hybrid.py --n_triplets 1000 --seed 0 --data_dir data
python plotting/plot_sample_efficiency.py --results_dir data/results/sample_efficiency
```

### 7. Figures

```bash
python plotting/plot_phase_results.py            --results_dir data/results/ood_phase
python plotting/plot_sample_efficiency_summary.py --csv data/results/sample_efficiency/summary.csv
python plotting/make_attention_grid_vjepa.py     # paired baseline-vs-finetuned heatmaps
```

## Running on a SLURM cluster

The `slurm/` directory contains an `sbatch` wrapper for each runner above (e.g. `submit_finetune_jepa.sh`, `submit_rsa_jepa.sh`, `submit_phase_ood_probe.sh`, `submit_sample_efficiency.sh`). Before submitting, edit the wrapper to set:

- `#SBATCH --account=YOUR_ACCOUNT` — your cluster account.
- `DATA_DIR=/path/to/your/data` — replaces the `data/` symlink at runtime.

## Model Variants

The fine-tune runners support a configurable encoder × readout × probe-init sweep. Outputs are tagged `model-<encoder>_<readout>_<probe_init>_<regime>/best_model.pt`.

**Encoders (`--model`)**
- `vjepa1-vitl-k400` — V-JEPA 1 ViT-L/16 (Kinetics-400)
- `vjepa2-vitl-k710` — V-JEPA 2 ViT-L/16 (Kinetics-710)
- `vjepa2-ac-vitg` — V-JEPA 2 action-conditioned ViT-g (1B params)
- `vjepa2.1-vitb-dist` — V-JEPA 2.1 ViT-B distilled @ 384 (headline encoder)
- `vjepa2.1-vitl-dist` — V-JEPA 2.1 ViT-L distilled @ 384

**Readouts (`--readout`)**
- `attn_probe` — Meta-canonical attentive probe (depth 1 for V-JEPA 1, depth 4 for V-JEPA 2/2.1)
- `linear_dense` — per-token linear projection + mean-pool (matches Meta's "dense linear" eval)
- `hier_concat` — concat of the four V-JEPA 2.1 distillation heads (V-JEPA 2.1 only)

**Probe initializations (`--probe_init`)**
- `k400` / `ssv2` / `diving48` / `ek100` — pretrained Meta probes
- `scratch` — random init (default for `linear_dense`/`hier_concat` and any unsupported pair)

**Loss regimes** are selected by `finetune_timesformer_similarity.py --variant`:
`triplet-only`, `rsa-only`, `hybrid` (triplet + RSA, the headline objective), `budget-matched` (compute-controlled hybrid).

**Auxiliary trainers**
- `finetuning/finetune_vjepa_mpnet.py` — language-distillation ablation against an MPNet caption RSM.
- `finetuning/frozen_projector_baselines.py` — frozen TimeSformer / VideoMAE / CLIP backbones with a trainable 128-d projector head.

## Contact

For questions about the code or to request access to the video dataset and DeepJuice package, please contact the authors.
