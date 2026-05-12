#!/usr/bin/env python
"""Frozen-encoder + trainable-projector finetuning for non-V-JEPA baselines.

Cross-architecture analogue of `finetune_vjepa_similarity.py --freeze_backbone`.
The encoder (TimeSformer / VideoMAE / CLIP) is loaded from HuggingFace and
held entirely frozen (`requires_grad=False`); only a small head trains:

    Linear(D -> 128) -> LayerNorm -> ReLU -> Dropout(0.3) -> L2-norm

Used to test whether each pretrained backbone *already* encodes social
similarity structure linearly, vs. requiring backbone reorganization
(LoRA/full FT) to surface it. Directly comparable to the V-JEPA
`--freeze_backbone --readout linear_dense` runs since:
  * Same 80/20 video split (random_state=42)
  * Same TripletDataset / VideoIdDataset / RSM construction
  * Same hybrid α=0.7, β-ramp 0.3->0.7 loss with K=24 / M=6 RSA
  * Same constraint-cap CLI flags (TRIPLET_CAP, RSA_STEPS)
  * Same 128-d projection head shape

Per-arch native preprocessing:
  * TimeSformer: 8 frames @ 224x224, ImageNet-norm
  * VideoMAE:    16 frames @ 224x224, ImageNet-norm  (8 frames breaks the
                 16-frame positional encoding; we keep its native count)
  * CLIP:        8 frames passed independently through CLIPVisionModel,
                 224x224 + CLIP-norm, then mean-pool over frames

HF checkpoints (override via --hf_repo):
  * timesformer: facebook/timesformer-base-finetuned-k400  (768-d)
  * videomae:    MCG-NJU/videomae-base                     (768-d)
  * clip:        openai/clip-vit-large-patch14             (1024-d)

Usage:
    python finetuning/frozen_projector_baselines.py \
        --arch timesformer \
        --data_dir /home/$USER/code/similarity-judgments-finetuning/data
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Reuse all the data + training helpers from the V-JEPA runner.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_vjepa_similarity import (  # noqa: E402
    AMP_DTYPE,
    TripletDataset, VideoIdDataset,
    build_rsm_and_counts, build_video_cache,
    train, init_distributed, is_main, rprint,
)
from sklearn.model_selection import train_test_split  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402
from torch.utils.data.distributed import DistributedSampler  # noqa: E402

# DeepJuice loader — same backend used for V-JEPA and the new VLMs. We bypass
# `get_deepjuice_model`'s external-source auto-dispatch (which tries timm and
# openclip first and crashes if open_clip isn't installed in the env) and call
# the HF loader directly, since all three baselines are HF repos.
from deepjuice.model_zoo.repository.huggingface import get_huggingface_model  # noqa: E402


# ---------------------------------------------------------------------------
# Per-arch defaults (HF repo, hidden dim, native frame count)
# ---------------------------------------------------------------------------
ARCH_REGISTRY = {
    'timesformer': {
        'hf_repo':       'facebook/timesformer-base-finetuned-k400',
        'embed_dim':     768,
        'num_frames':    8,
        'mean':          (0.485, 0.456, 0.406),
        'std':           (0.229, 0.224, 0.225),
        'default_batch': 8,
    },
    'videomae': {
        'hf_repo':       'MCG-NJU/videomae-base',
        'embed_dim':     768,
        'num_frames':    16,    # required by its 16-frame positional encoding
        'mean':          (0.485, 0.456, 0.406),
        'std':           (0.229, 0.224, 0.225),
        'default_batch': 4,
    },
    'clip': {
        'hf_repo':       'openai/clip-vit-large-patch14',
        'embed_dim':     1024,
        'num_frames':    8,
        'mean':          (0.48145466, 0.4578275, 0.40821073),
        'std':           (0.26862954, 0.26130258, 0.27577711),
        'default_batch': 8,
    },
}


# ---------------------------------------------------------------------------
# FrozenProjectorTriplet: frozen encoder + trainable Linear(D->128) head
# ---------------------------------------------------------------------------
class FrozenProjectorTriplet(nn.Module):
    """Wraps a HF backbone, freezes it, exposes a trainable 128-d head.

    Forward signature matches `JEPATripletModel.forward(x)` so the
    inherited `train()` loop in finetune_vjepa_similarity.py works
    unchanged: input `x` is (B, 3, T, H, W) from `_VIDEO_CACHE`,
    output is (B, 128) L2-normalized.
    """

    # Sentinels train() inspects to choose optimizer groups.
    probe = None        # no MetaAttentivePooler in the frozen-projector setup
    probe_frozen = True # forces single-group optimizer in train()

    def __init__(self, arch, hf_repo, embed_dim, num_frames, mean, std):
        super().__init__()
        self.arch = arch
        self.num_frames = num_frames
        self.embed_dim = embed_dim

        # ------ Load via deepjuice's HF backend ------
        # `get_huggingface_model` calls AutoModel.from_pretrained internally
        # and returns (model, preprocess). We don't use the preprocess output
        # because videos already live in _VIDEO_CACHE as (3, T, H, W) [0,1]
        # tensors — we apply per-arch normalization in _normalize().
        backbone, _preprocess = get_huggingface_model(hf_repo)
        # CLIP loads as CLIPModel (text + vision); we only want the vision tower.
        if arch == 'clip' and hasattr(backbone, 'vision_model'):
            backbone = backbone.vision_model
        self.backbone = backbone

        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # ------ Trainable projector head ------
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # ------ Per-arch normalization buffers (channel-first, broadcastable) ------
        m = torch.tensor(mean).view(1, 3, 1, 1, 1)
        s = torch.tensor(std).view(1, 3, 1, 1, 1)
        self.register_buffer('_mean', m, persistent=False)
        self.register_buffer('_std',  s, persistent=False)

        # ------ Param-count log ------
        n_total     = sum(p.numel() for p in self.parameters())
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'  [{arch}] hf_repo={hf_repo}')
        print(f'  Total: {n_total:,} | Trainable (head only): {n_trainable:,}')

    # ---- forward ------------------------------------------------------------

    def _normalize(self, x):
        # x: (B, 3, T, H, W) in [0, 1] from the video cache.
        return (x - self._mean) / self._std

    def _encode_video_or_clip(self, x):
        """x: (B, 3, T, H, W). Returns (B, D) pooled feature."""
        x = self._normalize(x)

        # HF video models expect (B, T, C, H, W).
        x_btchw = x.permute(0, 2, 1, 3, 4).contiguous()

        if self.arch == 'timesformer':
            outputs = self.backbone(pixel_values=x_btchw)
            # last_hidden_state: (B, 1 + T*N_patches, D). Mean over all tokens.
            return outputs.last_hidden_state.mean(dim=1)

        if self.arch == 'videomae':
            # VideoMAE expects exactly num_frames=16; we feed 16.
            outputs = self.backbone(pixel_values=x_btchw)
            return outputs.last_hidden_state.mean(dim=1)

        if self.arch == 'clip':
            # CLIP is image-only: forward each frame, mean-pool [CLS] across T.
            B, T = x_btchw.shape[0], x_btchw.shape[1]
            flat = x_btchw.reshape(B * T, *x_btchw.shape[2:])  # (B*T, C, H, W)
            outputs = self.backbone(pixel_values=flat)
            cls = outputs.pooler_output                         # (B*T, D)
            return cls.view(B, T, -1).mean(dim=1)               # (B, D)

        raise ValueError(self.arch)

    def forward(self, x):
        # Encoder is frozen -> no_grad path saves activation memory.
        with torch.no_grad():
            feat = self._encode_video_or_clip(x)
        z = self.head(feat.float())
        return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', required=True, choices=sorted(ARCH_REGISTRY))
    parser.add_argument('--hf_repo', default=None,
                        help='Override HF repo. Defaults to ARCH_REGISTRY[arch].hf_repo.')
    parser.add_argument('--num_frames', type=int, default=None,
                        help='Override frames per video. Defaults to per-arch native count.')
    parser.add_argument('--user', type=str, default=os.environ.get('USER', 'kgarci18'))
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Defaults to /home/$USER/code/similarity-judgments-finetuning/data')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Defaults to $data_dir/interim/VideoSimilarityFinetuning.')

    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Per-arch default if unset.')
    parser.add_argument('--alpha', type=float, default=0.7)
    parser.add_argument('--beta0', type=float, default=0.3)
    parser.add_argument('--beta_max', type=float, default=0.7)
    parser.add_argument('--k_rsa', type=int, default=24)
    parser.add_argument('--m_rsa', type=int, default=6)
    parser.add_argument('--loss_mode', choices=['hybrid', 'triplet_only', 'rsa_only'],
                        default='hybrid')
    parser.add_argument('--triplet_constraints_per_epoch', type=int, default=-1)
    parser.add_argument('--rsa_steps_per_epoch', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    cfg = ARCH_REGISTRY[args.arch].copy()
    if args.hf_repo:    cfg['hf_repo']    = args.hf_repo
    if args.num_frames: cfg['num_frames'] = args.num_frames
    if args.batch_size is None:
        args.batch_size = cfg['default_batch']
    if args.data_dir is None:
        args.data_dir = f'/home/{args.user}/code/similarity-judgments-finetuning/data'
    if args.output_dir is None:
        args.output_dir = f'{args.data_dir}/interim/VideoSimilarityFinetuning'

    run_tag = f'frozen_{args.arch}'
    if args.loss_mode != 'hybrid':
        run_tag += f'_{args.loss_mode}'
    if args.triplet_constraints_per_epoch > 0:
        run_tag += f'_tcap{args.triplet_constraints_per_epoch}'
    if args.rsa_steps_per_epoch > 0:
        run_tag += f'_rstep{args.rsa_steps_per_epoch}'
    out_path = f'{args.output_dir}/model-{run_tag}/best_model.pt'
    rprint(f'\n🚀 Run tag: {run_tag}')
    rprint(f'📂 Output:  {out_path}')

    # --- Distributed init (no-op outside torchrun) ---
    rank, world_size, local_rank = init_distributed()
    device = f'cuda:{local_rank}' if world_size > 1 else (
        'cuda' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # --- Data paths ---
    mapping_path = f'{args.data_dir}/raw/utils/video_mapping.csv'
    video_dir    = f'{args.data_dir}/raw/videos'
    triplet_csv  = f'{args.data_dir}/interim/similarity/train_triplets.csv'

    triplet_df = pd.read_csv(triplet_csv)
    trip_cols = ['stim1_name', 'stim2_name', 'stim3_name', 'choice']
    for c in trip_cols:
        triplet_df[c] = pd.to_numeric(triplet_df[c], errors='coerce')
    triplet_df = triplet_df.dropna(subset=trip_cols).copy()
    triplet_df[trip_cols] = triplet_df[trip_cols].astype(int)
    trip_ids = sorted(set(pd.unique(triplet_df[trip_cols].values.ravel())))
    rprint(f'[triplets] unique IDs: {len(trip_ids)}')

    # Per-arch frame count -> matches what the model expects.
    build_video_cache(trip_ids, video_dir, mapping_path,
                      n_frames=cfg['num_frames'], size=(224, 224))

    train_ids, val_ids = train_test_split(trip_ids, test_size=0.20,
                                          random_state=args.seed)
    train_id_set, val_id_set = set(train_ids), set(val_ids)
    human_rsm_train, counts_train_df = build_rsm_and_counts(triplet_df, train_ids)
    human_rsm_val,   counts_val_df   = build_rsm_and_counts(triplet_df, val_ids)
    pos_train = {v: i for i, v in enumerate(list(human_rsm_train.index))}
    pos_val   = {v: i for i, v in enumerate(list(human_rsm_val.index))}
    rprint(f'[RSM] train={human_rsm_train.shape}, val={human_rsm_val.shape}')

    train_set = TripletDataset(triplet_df[
        triplet_df['stim1_name'].isin(train_id_set) &
        triplet_df['stim2_name'].isin(train_id_set) &
        triplet_df['stim3_name'].isin(train_id_set) &
        triplet_df['choice'].isin(train_id_set)
    ].copy())
    val_set = TripletDataset(triplet_df[
        triplet_df['stim1_name'].isin(val_id_set) &
        triplet_df['stim2_name'].isin(val_id_set) &
        triplet_df['stim3_name'].isin(val_id_set) &
        triplet_df['choice'].isin(val_id_set)
    ].copy())

    if world_size > 1:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size,
                                           rank=rank, shuffle=True, seed=args.seed)
        train_loader = DataLoader(train_set, batch_size=args.batch_size,
                                  sampler=train_sampler, pin_memory=True, num_workers=0)
    else:
        train_sampler = None
        train_loader = DataLoader(train_set, batch_size=args.batch_size,
                                  shuffle=True, pin_memory=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            pin_memory=True, num_workers=0)
    rsm_val_full_loader = DataLoader(VideoIdDataset(val_ids), batch_size=args.batch_size,
                                     shuffle=False, pin_memory=True, num_workers=0)

    model = FrozenProjectorTriplet(
        arch=args.arch, hf_repo=cfg['hf_repo'], embed_dim=cfg['embed_dim'],
        num_frames=cfg['num_frames'], mean=cfg['mean'], std=cfg['std'],
    ).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True, static_graph=False)

    best = train(args, model, device,
                 train_loader, val_loader, rsm_val_full_loader,
                 train_ids, pos_train, human_rsm_train, counts_train_df,
                 val_ids, pos_val, human_rsm_val, counts_val_df,
                 out_path,
                 train_sampler=train_sampler, rank=rank, world_size=world_size)

    if dist.is_initialized():
        dist.destroy_process_group()
    rprint(f'\n🏁 best val RSA = {best:.4f} | run_tag = {run_tag}')


if __name__ == '__main__':
    main()
