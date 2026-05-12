#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Finetune V-JEPA models on human similarity triplets with LoRA + hybrid
triplet+RSA loss. Runnable on Rockfish. Ports the notebook FINETUNING cells
(TimeSformer / V-JEPA 2.1 ViT-B / V-JEPA 2 ViT-L) into a single
configuration-driven script that covers the full model × readout × probe-init
sweep.

Target deploy path on Rockfish:
    ~/code/similarity-judgments-finetuning/finetuning/finetune_vjepa_similarity.py

Supported encoders (--model):
  * vjepa1-vitl-k400       V-JEPA 1 ViT-L/16 on Kinetics-400
  * vjepa2-vitl-k710       V-JEPA 2 ViT-L/16 on Kinetics-710
  * vjepa2-ac-vitg         V-JEPA 2 action-conditioned ViT-g (1B)
  * vjepa2.1-vitb-dist     V-JEPA 2.1 ViT-B distilled from ViT-g @ 384
  * vjepa2.1-vitl-dist     V-JEPA 2.1 ViT-L distilled from ViT-g @ 384

Readouts (--readout):
  * attn_probe   Meta-canonical attentive probe (paper-faithful for V-JEPA 2/1).
                 Depth-1 for V-JEPA 1 (K400 probe), depth-4 for V-JEPA 2.
                 Use --probe_init to load pretrained weights.
  * linear_dense Per-token Linear(D -> 128) + mean-pool. Closest to Meta's
                 "dense linear projection on frozen final-layer features"
                 evaluation for depth/segmentation.
  * hier_concat  V-JEPA 2.1 only. Per-token concat of the 4 norms_block heads
                 + per-token head + mean-pool. Uses Meta's distillation-head
                 pretrained signal directly (no probe needed).

Pretrained probe weights (--probe_init):
  * k400      V-JEPA 1 ViT-L/16 K400 probe (depth=1)
  * ssv2      V-JEPA 2 ViT-L SSv2 probe (depth=4)
  * diving48  V-JEPA 2 ViT-L Diving48 probe (depth=4)
  * ek100     V-JEPA 2 ViT-L EPIC-KITCHENS probe (depth=4)
  * scratch   Random init (use when no pretrained probe is available)

When the probe is pretrained, --probe_frozen defaults to true (regime A in
the design discussion). This preserves Meta's pretrained pooling knowledge
and lets the LoRA encoder adapt to match what the probe expects.

Output:
    {output_dir}/model-{model}_{readout}_{probe_init}_{regime}/best_model.pt
"""

import os
import sys
import time
import argparse
import gc
import math
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from decord import VideoReader, cpu
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from peft import get_peft_model, LoraConfig

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# Project + DeepJuice imports
from deepjuice.model_zoo.options import get_deepjuice_model


# ---------------------------------------------------------------------------
# Global torch tunings (H100-friendly)
# ---------------------------------------------------------------------------
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)


def _amp_dtype():
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    except Exception:
        return torch.float16


AMP_DTYPE = _amp_dtype()


# ---------------------------------------------------------------------------
# Distributed helpers (torchrun-launched DDP; single-GPU is a no-op)
# ---------------------------------------------------------------------------
def init_distributed():
    """If launched via torchrun (RANK/WORLD_SIZE/LOCAL_RANK set), init the
    process group and return (rank, world_size, local_rank).  Else (0, 1, 0).
    """
    if 'RANK' in os.environ and int(os.environ.get('WORLD_SIZE', 1)) > 1:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def rprint(*a, **kw):
    if is_main():
        print(*a, **kw)


# ---------------------------------------------------------------------------
# Registries: encoders + pretrained probes
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    'vjepa1-vitl-k400': {
        'deepjuice_uid': 'jepa_vjepa1_vitl16_k400',
        'family': 'v1', 'embed_dim': 1024, 'depth': 24, 'num_heads': 16,
        'default_batch': 8, 'supports_hier': False,
    },
    'vjepa2-vitl-k710': {
        'deepjuice_uid': 'jepa_vjepa2_vitl16_k710_256',
        'family': 'v2', 'embed_dim': 1024, 'depth': 24, 'num_heads': 16,
        'default_batch': 8, 'supports_hier': False,
    },
    'vjepa2-ac-vitg': {
        'deepjuice_uid': 'jepa_vjepa2_ac_vitg_256',
        'family': 'v2', 'embed_dim': 1408, 'depth': 40, 'num_heads': 22,
        'default_batch': 2, 'supports_hier': False,
    },
    'vjepa2.1-vitb-dist': {
        'deepjuice_uid': 'jepa_vjepa2_1_vitb_dist_384',
        'family': 'v2_1', 'embed_dim': 768, 'depth': 12, 'num_heads': 12,
        'default_batch': 16, 'supports_hier': True,
    },
    'vjepa2.1-vitl-dist': {
        'deepjuice_uid': 'jepa_vjepa2_1_vitl_dist_384',
        'family': 'v2_1', 'embed_dim': 1024, 'depth': 24, 'num_heads': 16,
        'default_batch': 8, 'supports_hier': True,
    },
}

# Probe URL, architecture depth, the encoder it was natively trained for
PROBE_REGISTRY = {
    'k400':     ('https://dl.fbaipublicfiles.com/jepa/vitl16/k400-probe.pth.tar',
                 1, 'vjepa1-vitl-k400', 1024),
    'ssv2':     ('https://dl.fbaipublicfiles.com/vjepa2/evals/ssv2-vitl-16x2x3.pt',
                 4, 'vjepa2-vitl-k710', 1024),
    'diving48': ('https://dl.fbaipublicfiles.com/vjepa2/evals/diving48-vitl-256.pt',
                 4, 'vjepa2-vitl-k710', 1024),
    'ek100':    ('https://dl.fbaipublicfiles.com/vjepa2/evals/ek100-vitl-256.pt',
                 4, 'vjepa2-vitl-k710', 1024),
}


# ---------------------------------------------------------------------------
# Meta attentive-probe module (matches facebookresearch/vjepa2
# src/models/attentive_pooler.py so pretrained weights load without surgery)
# ---------------------------------------------------------------------------

class _MLP(nn.Module):
    def __init__(self, in_f, hidden_f, act=nn.GELU, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_f, hidden_f)
        self.act = act()
        self.fc2 = nn.Linear(hidden_f, in_f)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class _Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class _Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = _Attention(dim, num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = _MLP(dim, int(dim * mlp_ratio))

    def forward(self, x, mask=None, attn_mask=None, **kw):
        x = x + self.attn(self.norm1(x), mask=mask, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class _CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

    def forward(self, q_in, x):
        B, n, C = q_in.shape
        q = self.q(q_in).reshape(B, n, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(x).reshape(B, x.shape[1], 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q = F.scaled_dot_product_attention(q, k, v)
        return q.transpose(1, 2).reshape(B, n, C)


class _CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = _CrossAttention(dim, num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = _MLP(dim, int(dim * mlp_ratio))

    def forward(self, q, x):
        q = q + self.xattn(q, self.norm1(x))
        q = q + self.mlp(self.norm2(q))
        return q


class MetaAttentivePooler(nn.Module):
    """Paper-canonical V-JEPA attentive probe.
    depth=1 -> V-JEPA 1 K400 (single cross-attn).
    depth=4 -> V-JEPA 2 (3 self-attn + 1 cross-attn).
    State-dict compatible with Meta's released probes.
    """
    def __init__(self, num_queries=1, embed_dim=1024, num_heads=16,
                 mlp_ratio=4.0, depth=4, qkv_bias=True, init_std=0.02):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        self.cross_attention_block = _CrossAttentionBlock(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
        )
        self.blocks = None
        if depth > 1:
            self.blocks = nn.ModuleList([
                _Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias)
                for _ in range(depth - 1)
            ])
        self.init_std = init_std
        nn.init.trunc_normal_(self.query_tokens, std=init_std)
        self.apply(self._init_weights)
        self._rescale_blocks()

    def _rescale_blocks(self):
        def rescale(p, i): p.div_(math.sqrt(2.0 * i))
        layer_id = 0
        if self.blocks is not None:
            for layer_id, blk in enumerate(self.blocks):
                rescale(blk.attn.proj.weight.data, layer_id + 1)
                rescale(blk.mlp.fc2.weight.data,   layer_id + 1)
        rescale(self.cross_attention_block.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        if self.blocks is not None:
            for blk in self.blocks: x = blk(x)
        q = self.query_tokens.repeat(len(x), 1, 1)
        q = self.cross_attention_block(q, x)
        return q


def _peek_probe_num_queries(url, device='cpu'):
    """Inspect a Meta probe checkpoint to find the number of learnable query
    tokens (EK100 uses 3 for verb/noun/action; SSv2/Diving48/K400 use 1).
    Returns 1 if no `query_tokens` key is found.
    """
    cache = os.path.expanduser('~/.cache/torch/hub/checkpoints/' + url.rsplit('/', 1)[-1])
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        torch.hub.download_url_to_file(url, cache)
    ckpt = torch.load(cache, map_location=device, weights_only=False)

    def _iter(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, torch.Tensor):
                    yield k, v
                else:
                    yield from _iter(v)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                yield from _iter(x)

    for k, v in _iter(ckpt):
        if k.endswith('query_tokens') and v.ndim == 3:
            return int(v.shape[1])
    return 1


def _load_probe_weights(probe, url, probe_name, device='cpu'):
    """Download + load a Meta probe checkpoint into `probe`.

    Handles both V-JEPA 2 format ({'classifiers': [state_dict]}) and V-JEPA 1
    K400 format (flat state_dict / {'classifier': ...}). Skips the final
    classifier linear head.
    """
    cache = os.path.expanduser('~/.cache/torch/hub/checkpoints/' + url.rsplit('/', 1)[-1])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if not os.path.exists(cache):
        print(f'  Downloading probe weights ({probe_name}): {url}')
        torch.hub.download_url_to_file(url, cache)
    ckpt = torch.load(cache, map_location=device, weights_only=False)

    sd = None
    if isinstance(ckpt, dict):
        if 'classifiers' in ckpt and isinstance(ckpt['classifiers'], list) and ckpt['classifiers']:
            sd = ckpt['classifiers'][0]
        else:
            for k in ('state_dict', 'model', 'classifier', 'module'):
                if k in ckpt and isinstance(ckpt[k], dict):
                    sd = ckpt[k]; break
            if sd is None:
                sd = ckpt
    else:
        sd = ckpt

    cleaned = {}
    for k, v in sd.items():
        key = k
        if key.startswith('module.'): key = key[len('module.'):]
        if key.startswith('classifier.'): key = key[len('classifier.'):]
        if key.startswith('linear.'):      continue     # skip task-head classifier
        if key.startswith('pooler.'):     key = key[len('pooler.'):]
        cleaned[key] = v

    result = probe.load_state_dict(cleaned, strict=False)
    loaded = len(cleaned) - len(result.unexpected_keys)
    print(f'  Probe init ({probe_name}): {loaded} matched, '
          f'{len(result.missing_keys)} missing, {len(result.unexpected_keys)} unexpected')
    return result


# ---------------------------------------------------------------------------
# V-JEPA 2.1 hier-concat readout (dense, per-token)
# ---------------------------------------------------------------------------

class VJEPA21DenseHierConcat(nn.Module):
    """Multi-scale readout for V-JEPA 2.1 that keeps per-token output.
    Returns (B, N, num_hier_layers * embed_dim). V-JEPA 2.1 only.
    """
    def __init__(self, jepa_backbone):
        super().__init__()
        self.jepa = jepa_backbone
        enc = jepa_backbone.encoder
        assert hasattr(enc, 'norms_block') and hasattr(enc, 'video_mod_embed'), \
            'Requires V-JEPA 2.1 encoder (VisionTransformerEncoderV21).'
        self.hier_layers = list(enc.hierarchical_layers)
        self.hier_set = set(self.hier_layers)
        self.hier_index = {h: i for i, h in enumerate(self.hier_layers)}

    def _get_encoder(self):
        bb = self.jepa
        if hasattr(bb, 'base_model') and hasattr(bb.base_model, 'model'):
            return bb.base_model.model.encoder
        return bb.encoder

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        enc = self._get_encoder()
        _, _, T, H, W = x.shape
        T_p = T // enc.tubelet_size
        H_p = H // enc.patch_size
        W_p = W // enc.patch_size
        x = enc.patch_embed(x)
        x = x + enc.video_mod_embed
        outs = []
        for i, blk in enumerate(enc.blocks):
            x = blk(x, T=T_p, H_patches=H_p, W_patches=W_p)
            if i in self.hier_set:
                normed = enc.norms_block[self.hier_index[i]](x)
                outs.append(normed)  # (B, N, D) per-token preserved
        return torch.cat(outs, dim=-1)  # (B, N, num_hier * D)


# ---------------------------------------------------------------------------
# Unified triplet model: encoder + LoRA + (probe | linear_dense | hier_concat) + head
# ---------------------------------------------------------------------------

class JEPATripletModel(nn.Module):
    """Configurable V-JEPA triplet model.

    readout:
      * attn_probe:   MetaAttentivePooler (depth 1 or 4 based on probe_init)
      * linear_dense: per-token Linear(D -> 128) + mean-pool
      * hier_concat:  dense per-token hier-concat + per-token head + mean-pool (2.1 only)
    """

    def __init__(self, model_name: str, readout: str,
                 probe_init: str = 'scratch', probe_frozen: bool = True,
                 lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1,
                 freeze_backbone: bool = False):
        super().__init__()
        self.model_name = model_name
        self.readout = readout
        self.probe_init = probe_init
        self.probe_frozen = probe_frozen
        self.freeze_backbone = freeze_backbone

        cfg = MODEL_REGISTRY[model_name]
        self.cfg = cfg
        self.embed_dim = cfg['embed_dim']
        self.num_heads = cfg['num_heads']
        self.family = cfg['family']

        # --- Load encoder ---
        self.backbone, _ = get_deepjuice_model(cfg['deepjuice_uid'])
        if hasattr(self.backbone, 'predictor'):
            del self.backbone.predictor

        # --- Build readout module ---
        self._build_readout()

        # --- Head: embedding_dim -> 128 for triplet loss ---
        head_in = self._head_input_dim()
        self.embedding_layer = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # --- LoRA-wrap encoder (skipped when backbone is frozen) ---
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            print('  Backbone: FROZEN (no LoRA, all encoder params requires_grad=False)')
        else:
            self._wrap_with_lora(lora_r, lora_alpha, lora_dropout)

        # For hier_concat, the readout holds the (possibly LoRA-wrapped) backbone
        if self.readout == 'hier_concat':
            self.readout_mod = VJEPA21DenseHierConcat(self.backbone)

        # --- Optionally freeze the probe ---
        if self.readout == 'attn_probe' and self.probe_frozen:
            for p in self.probe.parameters():
                p.requires_grad = False
            print('  Probe: FROZEN (pretrained weights preserved)')
        elif self.readout == 'attn_probe':
            print('  Probe: JOINT finetune (probe params trainable)')

        # --- ImageNet normalization ---
        self.register_buffer('_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer('_std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1), persistent=False)

        object.__setattr__(self, '_shape_printed', False)
        self._log_param_counts()

    # --- construction helpers ---

    def _head_input_dim(self):
        if self.readout == 'attn_probe':
            return self.embed_dim
        if self.readout == 'linear_dense':
            return self.embed_dim
        if self.readout == 'hier_concat':
            # 2.1 distilled: norms_block count * embed_dim
            enc = self.backbone.encoder
            return len(list(enc.hierarchical_layers)) * self.embed_dim
        raise ValueError(f'Unknown readout: {self.readout}')

    def _build_readout(self):
        if self.readout != 'attn_probe':
            self.probe = None
            return
        if self.probe_init == 'scratch':
            depth = 4 if self.family in ('v2', 'v2_1') else 1
            probe_name = f'scratch-depth{depth}'
            url = None
            num_queries = 1
        else:
            if self.probe_init not in PROBE_REGISTRY:
                raise ValueError(f'Unknown probe_init: {self.probe_init}')
            url, depth, native_encoder, probe_dim = PROBE_REGISTRY[self.probe_init]
            if probe_dim != self.embed_dim:
                raise ValueError(
                    f'Probe {self.probe_init!r} has embed_dim={probe_dim}, '
                    f'encoder {self.model_name} has embed_dim={self.embed_dim}. Not compatible.'
                )
            if native_encoder != self.model_name:
                print(f'  ⚠️  CROSS-MODEL probe transfer: {self.probe_init!r} was trained '
                      f'on {native_encoder}, applying to {self.model_name}. '
                      f'Same embed_dim but different feature distribution -- results may differ.')
            probe_name = self.probe_init
            # EK100 uses num_queries=3 (verb/noun/action); others use 1. Detect
            # it from the checkpoint so state_dict loads cleanly.
            num_queries = _peek_probe_num_queries(url)

        self.probe = MetaAttentivePooler(
            num_queries=num_queries, embed_dim=self.embed_dim,
            num_heads=self.num_heads, depth=depth,
        )
        print(f'  Attentive probe: depth={depth}, heads={self.num_heads}, '
              f'embed_dim={self.embed_dim}, num_queries={num_queries}')
        if url is not None:
            _load_probe_weights(self.probe, url, probe_name)

    def _wrap_with_lora(self, r, alpha, dropout):
        target_modules = []
        for name, module in self.backbone.named_modules():
            if not isinstance(module, nn.Linear): continue
            if 'encoder.blocks.' not in name: continue
            short = name.rsplit('.', 1)[-1]
            if short in ('qkv', 'proj', 'fc1', 'fc2'):
                target_modules.append(name)
        expected = self.cfg['depth'] * 4
        print(f'  LoRA targets: {len(target_modules)} modules (expected {expected})')
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias='none',
                            target_modules=target_modules)
        self.backbone = get_peft_model(self.backbone, config)

    def _log_param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        probe_trainable = 0
        if self.probe is not None:
            probe_trainable = sum(p.numel() for p in self.probe.parameters() if p.requires_grad)
        head_trainable = sum(p.numel() for p in self.embedding_layer.parameters() if p.requires_grad)
        lora_trainable = trainable - probe_trainable - head_trainable
        backbone_label = 'backbone(frozen)' if self.freeze_backbone else 'LoRA'
        print(f'  Total: {total:,} | Trainable: {trainable:,} '
              f'({backbone_label}: {lora_trainable:,}, probe: {probe_trainable:,}, head: {head_trainable:,})')

    # --- forward ---

    def forward(self, x):
        x = (x - self._mean) / (self._std + 1e-8)
        if self.training:
            x = x.detach().requires_grad_(True)

        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            if self.readout == 'hier_concat':
                z_dense = self.readout_mod(x)                # (B, N, num_hier*D)
                z = self.embedding_layer(z_dense)            # per-token head
                z_pooled = z.mean(dim=1)                     # (B, 128)
                debug_shape = z_dense.shape
            elif self.readout == 'attn_probe':
                z = self.backbone(x)
                if hasattr(z, 'last_hidden_state'): z = z.last_hidden_state
                # Mean over queries: (B, num_queries, D) -> (B, D). Handles
                # EK100's num_queries=3 as well as the single-query probes.
                z_pooled_feat = self.probe(z).mean(dim=1)    # (B, D)
                z_pooled = self.embedding_layer(z_pooled_feat)
                debug_shape = z.shape
            elif self.readout == 'linear_dense':
                z = self.backbone(x)
                if hasattr(z, 'last_hidden_state'): z = z.last_hidden_state
                z = self.embedding_layer(z)                  # (B, N, 128) per-token
                z_pooled = z.mean(dim=1)                     # (B, 128)
                debug_shape = z.shape
            else:
                raise ValueError(self.readout)

            if not self._shape_printed:
                print(f'\n[DEBUG] First forward ({self.readout}): '
                      f'x={tuple(x.shape)}, intermediate={tuple(debug_shape)}, '
                      f'pooled={tuple(z_pooled.shape)}')
                object.__setattr__(self, '_shape_printed', True)

        return F.normalize(z_pooled, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Datasets — video tensors come from a pre-decoded in-RAM cache (set globally)
# ---------------------------------------------------------------------------

class VideoIdDataset(Dataset):
    def __init__(self, video_ids):
        self.ids = list(video_ids)

    def __getitem__(self, idx):
        return _VIDEO_CACHE[self.ids[idx]]

    def __len__(self):
        return len(self.ids)


class TripletDataset(Dataset):
    def __init__(self, triplets_df):
        self.triplets = triplets_df[['stim1_name', 'stim2_name', 'stim3_name', 'choice']].values

    def __getitem__(self, idx):
        s1, s2, s3, c = [int(x) for x in self.triplets[idx]]
        anchor, positive = list({s1, s2, s3} - {c})
        return (_VIDEO_CACHE[anchor], _VIDEO_CACHE[positive], _VIDEO_CACHE[c])

    def __len__(self):
        return len(self.triplets)


# ---------------------------------------------------------------------------
# RSM helpers (same math as the notebook cells)
# ---------------------------------------------------------------------------

def build_rsm_and_counts(trip_df, ids):
    id_set = set(ids)
    df = trip_df[
        trip_df['stim1_name'].isin(id_set) &
        trip_df['stim2_name'].isin(id_set) &
        trip_df['stim3_name'].isin(id_set) &
        trip_df['choice'].isin(id_set)
    ].copy()

    idx = sorted(ids)
    pos = {v: i for i, v in enumerate(idx)}
    n = len(idx)
    sim_counts  = np.zeros((n, n), dtype=np.float32)
    pair_counts = np.zeros((n, n), dtype=np.float32)

    for _, row in df.iterrows():
        s1, s2, s3, c = int(row['stim1_name']), int(row['stim2_name']), int(row['stim3_name']), int(row['choice'])
        for a, b in ((s1, s2), (s1, s3), (s2, s3)):
            ia, ib = pos[a], pos[b]
            pair_counts[ia, ib] += 1; pair_counts[ib, ia] += 1
        a, b = list(set((s1, s2, s3)) - {c})
        ia, ib = pos[a], pos[b]
        sim_counts[ia, ib] += 1; sim_counts[ib, ia] += 1

    p = np.divide(sim_counts, pair_counts,
                  out=np.zeros_like(sim_counts, dtype=np.float32),
                  where=pair_counts > 0)
    np.fill_diagonal(p, 1.0)
    d = 1.0 - p
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=idx, columns=idx), pd.DataFrame(pair_counts, index=idx, columns=idx)


def corr_loss(x, y, eps=1e-8):
    x = (x - x.mean()) / (x.std() + eps)
    y = (y - y.mean()) / (y.std() + eps)
    return -(x * y).mean()


def compute_rsm(model, loader, device):
    model.eval()
    embs = []
    with torch.no_grad():
        for batch in loader:
            x = batch if isinstance(batch, torch.Tensor) else batch[0]
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                embs.append(model(x))
    Z = torch.cat(embs, dim=0)
    return 1.0 - (Z @ Z.T)


def embed_id_list(model, ids, device, grad=False, batch_size=4):
    ds = VideoIdDataset(ids)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    embs = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    model.train() if grad else model.eval()
    with ctx:
        for x in dl:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                embs.append(model(x))
    return torch.cat(embs, dim=0)


# ---------------------------------------------------------------------------
# Video cache (module-global so datasets can see it post-init)
# ---------------------------------------------------------------------------

_VIDEO_CACHE = {}


def build_video_cache(ids, video_dir, mapping_path,
                      n_frames=16, size=(256, 256), target_fps=4.0):
    # V-JEPA 2.1 pretrain: 16 frames @ 256² @ 4 fps. Cooldown: 64 @ 256² @ 4 fps.
    # We sample at a fixed target_fps stride (matching pretrain temporal density)
    # rather than spreading n_frames across the whole clip, which would give
    # arbitrary effective fps depending on source video length.
    tfm = transforms.Compose([transforms.Resize(size), transforms.ToTensor()])
    mapping = pd.read_csv(mapping_path, index_col=0)
    print(f'💾 Pre-caching {len(ids)} videos to RAM '
          f'({n_frames}f @ {size[0]}² @ {target_fps}fps)...')
    for stim in tqdm(ids, desc='Pre-caching'):
        vid_name = mapping.loc[stim, 'video_name'][:-4]
        vr = VideoReader(f'{video_dir}/{vid_name}.mp4', ctx=cpu(0))
        src_fps = float(vr.get_avg_fps())
        stride = max(1, int(round(src_fps / target_fps)))
        clip_len = n_frames * stride
        total = len(vr)
        if total >= clip_len:
            start = (total - clip_len) // 2
            idxs = np.arange(start, start + clip_len, stride)[:n_frames]
        else:
            idxs = np.arange(0, total, stride)
            if len(idxs) < n_frames:
                idxs = np.concatenate([idxs, np.full(n_frames - len(idxs), idxs[-1])])
            idxs = idxs[:n_frames]
        frames = []
        for i in idxs:
            f = vr[int(i)]
            if hasattr(f, 'asnumpy'): f = f.asnumpy()
            elif isinstance(f, torch.Tensor): f = f.cpu().numpy()
            frames.append(tfm(Image.fromarray(f)))
        _VIDEO_CACHE[stim] = torch.stack(frames).permute(1, 0, 2, 3).contiguous()
    gb = sum(v.numel() * v.element_size() for v in _VIDEO_CACHE.values()) / 1e9
    print(f'💾 Cached {len(_VIDEO_CACHE)} videos ({gb:.2f} GB)')


# ---------------------------------------------------------------------------
# Training loop (ported from notebook cells with minor cleanup)
# ---------------------------------------------------------------------------

def train(args, model, device, train_loader, val_loader, rsm_val_full_loader,
          train_ids, pos_train, human_rsm_train, counts_train_df,
          val_ids, pos_val, human_rsm_val, counts_val_df, out_path,
          train_sampler=None, rank=0, world_size=1):

    # Unwrap DDP for attribute access (probe, probe_frozen).
    raw_model = model.module if isinstance(model, DDP) else model

    # Parameter groups: lower LR on probe if it's trainable
    if raw_model.probe is not None and not raw_model.probe_frozen:
        probe_params = [p for p in raw_model.probe.parameters() if p.requires_grad]
        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in set(id(pp) for pp in probe_params)]
        param_groups = [
            {'params': other_params, 'lr': args.lr},
            {'params': probe_params, 'lr': args.lr * 0.1},
        ]
        rprint(f'  Optimizer groups: main LR={args.lr}, probe LR={args.lr * 0.1} (joint-ft)')
    else:
        param_groups = [p for p in model.parameters() if p.requires_grad]
        rprint(f'  Optimizer: single group LR={args.lr}')

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, fused=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
    scaler = torch.amp.GradScaler('cuda')

    triplet_loss_fn = nn.TripletMarginWithDistanceLoss(
        distance_function=lambda x, y: 1 - F.cosine_similarity(x, y),
        margin=0.2,
    )

    # ---- Loss-mode ablation overrides --------------------------------------
    # hybrid (default): existing α=0.7, β ramps 0.3→0.7
    # triplet_only:    α=1, β=0; RSA branch skipped entirely
    # rsa_only:        α=0, β=1; triplet forward skipped (saves 3 model forwards/batch)
    if args.loss_mode == 'triplet_only':
        alpha, beta0, beta_max = 1.0, 0.0, 0.0
        do_triplet, do_rsa = True, False
    elif args.loss_mode == 'rsa_only':
        alpha, beta0, beta_max = 0.0, 1.0, 1.0
        do_triplet, do_rsa = False, True
    else:
        alpha, beta0, beta_max = args.alpha, args.beta0, args.beta_max
        do_triplet, do_rsa = True, True
    K, M = args.k_rsa, args.m_rsa
    rsa_every = max(1, len(train_loader) // 6)
    if args.rsa_steps_per_epoch > 0:
        rsa_every = max(1, len(train_loader) // args.rsa_steps_per_epoch)
    # Triplet constraint cap -> max step index per epoch.
    max_triplet_steps = (
        max(1, args.triplet_constraints_per_epoch // train_loader.batch_size)
        if args.triplet_constraints_per_epoch > 0 else None
    )
    rprint(f'  loss_mode={args.loss_mode}  α={alpha}  β-range=[{beta0},{beta_max}]  '
           f'rsa_every={rsa_every}  max_triplet_steps={max_triplet_steps}')

    best_val = -float('inf')
    early_stop = 0
    history = []

    for epoch in range(args.num_epochs):
        rprint(f'\n📆 Epoch {epoch} (beta={min(beta_max, beta0 + 0.1 * epoch):.2f})')
        model.train()
        total_loss = 0.0
        beta = min(beta_max, beta0 + 0.1 * epoch)

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        iterator = train_loader if not is_main() else tqdm(train_loader, desc=f'Epoch {epoch}')
        for step, (a, p, n) in enumerate(iterator):
            # Triplet constraint cap (hybrid + triplet_only modes).
            if max_triplet_steps is not None and step >= max_triplet_steps and do_triplet:
                break

            optimizer.zero_grad(set_to_none=True)

            if do_triplet:
                a = a.to(device, non_blocking=True)
                p = p.to(device, non_blocking=True)
                n = n.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                    ea, ep, en = model(a), model(p), model(n)
                    triplet = triplet_loss_fn(ea, ep, en)
            else:
                triplet = torch.tensor(0.0, device=device)

            if do_rsa and (step % rsa_every) == 0:
                # Seed identically so every rank embeds the same RSA subset.
                np.random.seed(args.seed * 1_000_003 + epoch * 10_000 + step)
                K_eff = min(K, len(train_ids))
                subset = np.random.choice(train_ids, size=K_eff, replace=False)
                m_eff = min(M, K_eff)
                grad_ids = subset[:m_eff].tolist()
                const_ids = subset[m_eff:].tolist()

                E_grad = embed_id_list(model, grad_ids, device, grad=True, batch_size=4)
                if const_ids:
                    E_const = embed_id_list(model, const_ids, device, grad=False, batch_size=4)
                    E_all = torch.cat([E_grad.detach(), E_const], dim=0)
                else:
                    E_all = E_grad.detach()

                with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                    if m_eff >= 2:
                        sim_tt = E_grad @ E_grad.T
                        i_u, j_u = torch.triu_indices(m_eff, m_eff, offset=1, device=sim_tt.device)
                        d_tt = 1.0 - sim_tt[i_u, j_u]
                        pairs_tt = [(grad_ids[i.item()], grad_ids[j.item()]) for i, j in zip(i_u, j_u)]
                    else:
                        d_tt = torch.empty(0, device=device); pairs_tt = []
                    sim_tA = E_grad @ E_all.T
                    d_tA = 1.0 - sim_tA

                pairs_tA = []
                grad_set = set(grad_ids)
                for ii in range(m_eff):
                    for jj in range(K_eff):
                        id_j = subset[jj]
                        if id_j in grad_set: continue
                        pairs_tA.append((grad_ids[ii], id_j))

                def gather(pairs, pos_map, human_df, counts_df):
                    if not pairs: return torch.empty(0, device=device), torch.empty(0, device=device, dtype=torch.bool)
                    ps = np.asarray(pairs, dtype=int)
                    rows = np.fromiter((pos_map[i] for i in ps[:, 0]), dtype=int, count=len(ps))
                    cols = np.fromiter((pos_map[j] for j in ps[:, 1]), dtype=int, count=len(ps))
                    h = torch.tensor(human_df.values[rows, cols], dtype=torch.float32, device=device)
                    mask = torch.tensor(counts_df.values[rows, cols] > 0, dtype=torch.bool, device=device)
                    return h, mask

                h_tt, m_tt = gather(pairs_tt, pos_train, human_rsm_train, counts_train_df)
                h_tA, m_tA = gather(pairs_tA, pos_train, human_rsm_train, counts_train_df)

                out = []
                if len(pairs_tt): out.append(d_tt)
                if len(pairs_tA):
                    idx_grad = {gid: i for i, gid in enumerate(grad_ids)}
                    vecs = []
                    for gi, aj in pairs_tA:
                        i = idx_grad[gi]
                        j = int(np.where(subset == aj)[0][0])
                        if j < m_eff: continue
                        vecs.append(d_tA[i, j])
                    if vecs: out.append(torch.stack(vecs, dim=0))
                mvec = torch.cat(out, dim=0) if out else torch.empty(0, device=device)

                hvec = torch.cat([h_tt, h_tA], dim=0) if (h_tt.numel() or h_tA.numel()) else torch.empty(0, device=device)
                mask = torch.cat([m_tt, m_tA], dim=0) if (m_tt.numel() or m_tA.numel()) else torch.empty(0, device=device, dtype=torch.bool)

                loss_rsa = corr_loss(mvec[mask], hvec[mask]) if (mvec.numel() > 0 and mask.any()) else torch.tensor(0.0, device=device)
            else:
                loss_rsa = torch.tensor(0.0, device=device)

            # rsa_only mode: skip backward on steps where neither term has gradient.
            if not do_triplet and not loss_rsa.requires_grad:
                continue

            loss = alpha * triplet + beta * loss_rsa
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        rprint(f'  Epoch loss (sum): {total_loss:.4f}')

        # Validation
        with torch.no_grad():
            val_rsm = compute_rsm(model, rsm_val_full_loader, device)
            Nv = len(val_ids)
            human_val = torch.tensor(human_rsm_val.loc[val_ids, val_ids].values,
                                     device=device, dtype=torch.float32)
            counts_val = torch.tensor(counts_val_df.loc[val_ids, val_ids].values, device=device)
            val_tri = torch.triu_indices(Nv, Nv, offset=1, device=device)
            mask_val = counts_val[val_tri[0], val_tri[1]] > 0
            if mask_val.any():
                v_m = val_rsm[val_tri[0], val_tri[1]][mask_val].detach().cpu().numpy()
                v_h = human_val[val_tri[0], val_tri[1]][mask_val].detach().cpu().numpy()
            else:
                v_m = val_rsm[val_tri[0], val_tri[1]].detach().cpu().numpy()
                v_h = human_val[val_tri[0], val_tri[1]].detach().cpu().numpy()
            val_corr, _ = spearmanr(v_h, v_m)
        rprint(f'  Val RSA (masked Spearman): {val_corr:.4f}')

        # Broadcast val_corr from rank 0 so every rank's scheduler agrees.
        if dist.is_initialized():
            val_corr_t = torch.tensor([float(val_corr)], device=device)
            dist.broadcast(val_corr_t, src=0)
            val_corr = float(val_corr_t.item())
        scheduler.step(val_corr)
        history.append({'epoch': epoch, 'loss': float(total_loss), 'val_rsa': float(val_corr)})

        if val_corr > best_val:
            best_val = val_corr
            early_stop = 0
            if is_main():
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                # Save the un-wrapped state_dict so checkpoints reload cleanly
                # in single-GPU / no-DDP code paths.
                save_sd = (model.module if isinstance(model, DDP) else model).state_dict()
                torch.save(save_sd, out_path)
                rprint(f'  💾 New best → {out_path}')
        else:
            early_stop += 1
            if early_stop >= 5:
                rprint('  ⛔️ Early stopping')
                break
        # Sync the early-stop decision across ranks so they all break together.
        if dist.is_initialized():
            stop_t = torch.tensor([1 if early_stop >= 5 else 0], device=device)
            dist.broadcast(stop_t, src=0)
            if stop_t.item() == 1:
                break

    # Persist history (rank 0 only)
    if is_main():
        hist_path = Path(out_path).with_suffix('.history.json')
        with open(hist_path, 'w') as f:
            json.dump({'best_val': float(best_val), 'history': history,
                       'config': vars(args)}, f, indent=2)
        rprint(f'\n✅ Done. Best val RSA: {best_val:.4f} | history → {hist_path}')
    return best_val


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=sorted(MODEL_REGISTRY),
                        help='Encoder to finetune.')
    parser.add_argument('--readout', required=True, choices=['attn_probe', 'linear_dense', 'hier_concat'])
    parser.add_argument('--probe_init', default='scratch',
                        choices=['scratch', 'k400', 'ssv2', 'diving48', 'ek100'],
                        help='Pretrained probe weights to load (attn_probe only). '
                             'Default: scratch.')
    parser.add_argument('--probe_frozen', type=lambda v: v.lower() in ('1', 'true', 'yes'),
                        default=None,
                        help="Freeze the probe (attn_probe only). Default: "
                             "True if probe_init != 'scratch', else False.")

    parser.add_argument('--user', type=str, default=os.environ.get('USER', 'kgarci18'))
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Root data dir. Defaults to '
                             '/home/$USER/scratch4-lisik3/$USER/similarity-judgments-finetuning/data')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Defaults to $data_dir/interim/VideoSimilarityFinetuning.')

    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Per-model default if unset (see MODEL_REGISTRY).')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--alpha', type=float, default=0.7, help='Triplet loss weight.')
    parser.add_argument('--beta0', type=float, default=0.3, help='RSA loss weight at epoch 0.')
    parser.add_argument('--beta_max', type=float, default=0.7, help='Maximum RSA loss weight.')
    parser.add_argument('--k_rsa', type=int, default=24, help='RSA subset size K.')
    parser.add_argument('--m_rsa', type=int, default=6, help='RSA gradient-bearing subset M.')

    # ---- Ablation: triplet-only / rsa-only with constraint caps -----------
    parser.add_argument('--loss_mode',
                        choices=['hybrid', 'triplet_only', 'rsa_only'],
                        default='hybrid',
                        help="Loss ablation. hybrid (default) = α·triplet + β·rsa "
                             "with the existing β-ramp; triplet_only forces α=1, β=0 "
                             "and skips the RSA branch entirely; rsa_only forces "
                             "α=0, β=1 and skips the triplet forward (much faster "
                             "per epoch since 3 model forwards per batch are dropped).")
    parser.add_argument('--triplet_constraints_per_epoch', type=int, default=-1,
                        help="Cap on the number of triplet 'constraints' (= individual "
                             "(a,p,n) examples) seen per epoch. -1 = no cap (full "
                             "DataLoader pass). Internally translates to a max step "
                             "count = N // batch_size. Applies in 'hybrid' and "
                             "'triplet_only' modes; ignored in 'rsa_only'.")
    parser.add_argument('--rsa_steps_per_epoch', type=int, default=-1,
                        help="Number of RSA gradient steps per epoch. -1 = use the "
                             "default `len(train_loader) // 6` schedule (~6/epoch). "
                             "Each RSA step contributes ~K(K-1)/2 + (K-M)·M pairwise "
                             "constraints. Applies in 'hybrid' and 'rsa_only' modes.")
    parser.add_argument('--freeze_backbone', action='store_true',
                        help="Freeze the V-JEPA encoder entirely. No LoRA is "
                             "applied; all backbone params have requires_grad="
                             "False. Only the readout (probe / linear_dense / "
                             "hier_concat) and the 128-d projection head are "
                             "trainable. Used to disambiguate 'backbone "
                             "reorganization' from 'linear-readable structure '"
                             "already present in pretrained features'.")
    parser.add_argument('--seed', type=int, default=42)

    # ---- MPNet language-distillation supervision --------------------------
    # Swaps the supervisory target for either the triplet branch, the RSA branch,
    # or both — used by the language-distillation control to be matched against
    # the behavioral hybrid run. Defaults preserve existing (human) behavior.
    parser.add_argument('--rsa_target', choices=['human', 'mpnet'], default='human',
                        help="Source for the RSA target RSM. 'human' (default) "
                             "uses the odd-one-out-derived RSM from "
                             "build_rsm_and_counts. 'mpnet' replaces it with a "
                             "cosine-distance RSM over MPNet caption embeddings.")
    parser.add_argument('--triplet_source', choices=['human', 'mpnet'], default='human',
                        help="Source for the triplet supervision. 'human' "
                             "(default) loads train_triplets.csv. 'mpnet' "
                             "synthesizes triplets by sampling random triples "
                             "and labeling the odd-one-out as the video with "
                             "lowest summed MPNet cosine similarity to the "
                             "other two — mirrors the human odd-one-out task.")
    parser.add_argument('--mpnet_model_name', type=str,
                        default='sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
                        help="SBERT model used for caption encoding when "
                             "--rsa_target=mpnet or --triplet_source=mpnet.")
    parser.add_argument('--mpnet_caption_agg', choices=['concat', 'first'], default='concat',
                        help="How to collapse multiple captions per video into "
                             "one MPNet input. Must match the eval pipeline.")
    parser.add_argument('--mpnet_max_seq_length', type=int, default=128,
                        help="SBERT max token length. Pin to model card default "
                             "(mpnet-base-v2 = 128) for train/eval consistency.")
    parser.add_argument('--mpnet_captions_csv', type=str, default=None,
                        help="Path to captions.csv. Defaults to "
                             "{data_dir}/raw/utils/captions.csv.")
    parser.add_argument('--mpnet_n_triplets', type=int, default=12976,
                        help="Number of synthetic MPNet triplets to generate "
                             "when --triplet_source=mpnet. Default 12976 "
                             "matches the behavioral run's tcap.")
    parser.add_argument('--mpnet_seed', type=int, default=42,
                        help="Seed for synthetic triplet sampling.")

    # ---- Video preprocessing (match V-JEPA 2.1 pretrain by default) -------
    # Pretrain config: 16 frames @ 256x256 @ 4 fps. Cooldown: 64 @ 256² @ 4fps.
    parser.add_argument('--n_frames', type=int, default=16,
                        help='Frames per clip. V-JEPA 2.1 pretrain=16, cooldown=64.')
    parser.add_argument('--crop_size', type=int, default=256,
                        help='Spatial crop. V-JEPA 2.1 pretrain & cooldown both use 256.')
    parser.add_argument('--target_fps', type=float, default=4.0,
                        help='Sampling rate. V-JEPA 2.1 pretrain & cooldown both use 4.')
    args = parser.parse_args()

    # Resolve defaults
    if args.data_dir is None:
        args.data_dir = f'/home/{args.user}/code/similarity-judgments-finetuning/data'
    if args.output_dir is None:
        args.output_dir = f'{args.data_dir}/interim/VideoSimilarityFinetuning'
    if args.batch_size is None:
        args.batch_size = MODEL_REGISTRY[args.model]['default_batch']

    # Probe_frozen default:
    #   - freeze_backbone: False (otherwise nothing meaningful is trainable
    #     except the 128-d projection head)
    #   - else: True if pretrained probe, False if scratch
    if args.probe_frozen is None:
        if args.freeze_backbone:
            args.probe_frozen = False
        else:
            args.probe_frozen = (args.probe_init != 'scratch')

    # Readout-specific validity
    cfg = MODEL_REGISTRY[args.model]
    if args.readout == 'hier_concat' and not cfg['supports_hier']:
        print(f'ERROR: hier_concat readout requires a V-JEPA 2.1 encoder; {args.model} is not.')
        sys.exit(1)
    if args.readout != 'attn_probe' and args.probe_init != 'scratch':
        print(f'⚠️  probe_init={args.probe_init!r} is ignored when readout={args.readout!r}')

    # Regime tag for output directory
    if args.readout == 'attn_probe':
        regime = 'frozen' if args.probe_frozen else 'joint'
    elif args.readout in ('linear_dense', 'hier_concat'):
        regime = 'joint'
    else:
        regime = 'na'
    run_tag = f'{args.model}_{args.readout}_{args.probe_init}_{regime}'
    if args.freeze_backbone:
        run_tag += '_frozenbb'
    if args.loss_mode != 'hybrid':
        run_tag += f'_{args.loss_mode}'
    if args.triplet_constraints_per_epoch > 0:
        run_tag += f'_tcap{args.triplet_constraints_per_epoch}'
    if args.rsa_steps_per_epoch > 0:
        run_tag += f'_rstep{args.rsa_steps_per_epoch}'
    if args.rsa_target == 'mpnet' or args.triplet_source == 'mpnet':
        sup = []
        if args.triplet_source == 'mpnet': sup.append('triplet')
        if args.rsa_target == 'mpnet':     sup.append('rsa')
        run_tag += f'_mpnet{"+".join(sup)}'
    out_path = f'{args.output_dir}/model-{run_tag}/best_model.pt'
    rprint(f'\n🚀 Run tag: {run_tag}')
    rprint(f'📂 Output: {out_path}')

    # --- Distributed init (no-op if not launched via torchrun) ---
    rank, world_size, local_rank = init_distributed()
    if world_size > 1:
        rprint(f'🔗 DDP enabled: world_size={world_size}, this rank={rank}, local_rank={local_rank}')
        device = f'cuda:{local_rank}'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Seed: identical across ranks so probe init / RSA subsets agree
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    mapping_path = f'{args.data_dir}/raw/utils/video_mapping.csv'
    video_dir    = f'{args.data_dir}/raw/videos'
    triplet_csv  = f'{args.data_dir}/interim/similarity/train_triplets.csv'

    # --- Load triplets ---
    # Always load the human triplet CSV first — used to (a) define the universe
    # of training video IDs (`trip_ids`) when --triplet_source=human, and (b)
    # provide the human RSM whenever --rsa_target=human. When --triplet_source=
    # mpnet, the triplet df is rebuilt later from synthesized MPNet triplets
    # over the same id universe.
    triplet_df = pd.read_csv(triplet_csv)
    trip_cols = ['stim1_name', 'stim2_name', 'stim3_name', 'choice']
    for c in trip_cols:
        triplet_df[c] = pd.to_numeric(triplet_df[c], errors='coerce')
    triplet_df = triplet_df.dropna(subset=trip_cols).copy()
    triplet_df[trip_cols] = triplet_df[trip_cols].astype(int)
    trip_ids = sorted(set(pd.unique(triplet_df[trip_cols].values.ravel())))
    rprint(f'[triplets] unique IDs: {len(trip_ids)}')

    # --- MPNet supervision: encode captions once over the full id universe -
    # If either branch needs MPNet (RSA target or triplet source), encode all
    # captions for trip_ids up front. Embeddings are L2-normalized so cosine =
    # dot product. mpnet_pos maps int id -> row index in mpnet_embs.
    # Triplet synthesis (if --triplet_source=mpnet) is done AFTER the train/val
    # split, restricted to within each split, so we don't waste samples on
    # cross-split triples that would be dropped by the downstream filter.
    mpnet_embs = None
    mpnet_pos = None
    if args.rsa_target == 'mpnet' or args.triplet_source == 'mpnet':
        from lang_supervision import (
            encode_captions_mpnet,
            build_mpnet_rsm_and_counts,
            synthesize_mpnet_triplets,
        )
        mapping_df = pd.read_csv(mapping_path)
        if 'index' not in mapping_df.columns or 'video_name' not in mapping_df.columns:
            raise RuntimeError(f"video_mapping.csv missing 'index'/'video_name' "
                               f"columns; got {list(mapping_df.columns)}")
        id_to_name = dict(zip(mapping_df['index'].astype(int),
                              mapping_df['video_name']))
        ordered_names = [id_to_name[i] for i in trip_ids]

        captions_csv = (args.mpnet_captions_csv
                        or f'{args.data_dir}/raw/utils/captions.csv')
        captions = pd.read_csv(captions_csv)
        rprint(f'[mpnet] encoding {len(ordered_names)} captions with '
               f'{args.mpnet_model_name} '
               f'(agg={args.mpnet_caption_agg}, max_len={args.mpnet_max_seq_length})')
        mpnet_embs = encode_captions_mpnet(
            captions, ordered_names,
            model_name=args.mpnet_model_name,
            caption_agg=args.mpnet_caption_agg,
            max_seq_length=args.mpnet_max_seq_length,
            device=device,
        )
        mpnet_pos = {vid: i for i, vid in enumerate(trip_ids)}

    # --- Pre-cache videos ---
    build_video_cache(trip_ids, video_dir, mapping_path,
                      n_frames=args.n_frames,
                      size=(args.crop_size, args.crop_size),
                      target_fps=args.target_fps)

    # --- Train/val split + RSMs ---
    train_ids, val_ids = train_test_split(trip_ids, test_size=0.20, random_state=args.seed)
    train_id_set, val_id_set = set(train_ids), set(val_ids)
    if args.rsa_target == 'mpnet':
        # MPNet RSM per split: cosine-distance over the SBERT embeddings for
        # videos in that split. Counts = 1 off-diagonal (every pair observed
        # under MPNet supervision; no missing-data masking).
        train_rows = [mpnet_pos[v] for v in train_ids]
        val_rows   = [mpnet_pos[v] for v in val_ids]
        human_rsm_train, counts_train_df = build_mpnet_rsm_and_counts(mpnet_embs[train_rows], train_ids)
        human_rsm_val,   counts_val_df   = build_mpnet_rsm_and_counts(mpnet_embs[val_rows],   val_ids)
        rprint(f'[RSM] (MPNet) train={human_rsm_train.shape}, val={human_rsm_val.shape}')
    else:
        # Human odd-one-out RSM, regardless of triplet source.
        human_rsm_train, counts_train_df = build_rsm_and_counts(triplet_df, train_ids)
        human_rsm_val,   counts_val_df   = build_rsm_and_counts(triplet_df, val_ids)
        rprint(f'[RSM] (human) train={human_rsm_train.shape}, val={human_rsm_val.shape}')
    pos_train = {v: i for i, v in enumerate(list(human_rsm_train.index))}
    pos_val   = {v: i for i, v in enumerate(list(human_rsm_val.index))}

    # --- If MPNet triplets requested, synthesize them WITHIN each split ----
    # Each split's triplets are generated from MPNet embeddings restricted to
    # that split's IDs, so every synthesized triplet survives the downstream
    # filter and the train/val supervision counts are predictable. The val
    # synthesis count scales down to ~1/5th of train (matches the 80/20 split).
    if args.triplet_source == 'mpnet':
        train_rows = [mpnet_pos[v] for v in train_ids]
        val_rows   = [mpnet_pos[v] for v in val_ids]
        n_train_trip = args.mpnet_n_triplets
        n_val_trip   = max(args.mpnet_n_triplets // 5, 200)
        rprint(f'[mpnet] synthesizing odd-one-out triplets per split: '
               f'train={n_train_trip}, val={n_val_trip} (seed={args.mpnet_seed})')
        train_trip_df = synthesize_mpnet_triplets(
            mpnet_embs[train_rows], train_ids,
            n_triplets=n_train_trip, seed=args.mpnet_seed,
        )
        val_trip_df = synthesize_mpnet_triplets(
            mpnet_embs[val_rows], val_ids,
            n_triplets=n_val_trip, seed=args.mpnet_seed + 1,
        )
        # Combine into a single df so the downstream filter logic is unchanged.
        triplet_df = pd.concat([train_trip_df, val_trip_df], ignore_index=True)
        rprint(f'[mpnet] synthesized triplet df: {triplet_df.shape}')

    # --- Datasets ---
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
        train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank,
                                           shuffle=True, seed=args.seed)
        train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler,
                                  pin_memory=True, num_workers=0)
    else:
        train_sampler = None
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  pin_memory=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            pin_memory=True, num_workers=0)
    rsm_val_full_loader = DataLoader(VideoIdDataset(val_ids), batch_size=args.batch_size,
                                     shuffle=False, pin_memory=True, num_workers=0)

    # --- Model ---
    model = JEPATripletModel(
        model_name=args.model, readout=args.readout,
        probe_init=args.probe_init, probe_frozen=args.probe_frozen,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    # --- DDP wrap (only when multi-GPU launched via torchrun) ---
    # find_unused_parameters=True -- needed because some PEFT / probe-frozen
    # configurations have params that don't receive gradients every step.
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True, static_graph=False)
        rprint(f'  Model wrapped in DDP (device_ids=[{local_rank}])')

    # --- Train ---
    best = train(args, model, device,
                 train_loader, val_loader, rsm_val_full_loader,
                 train_ids, pos_train, human_rsm_train, counts_train_df,
                 val_ids, pos_val, human_rsm_val, counts_val_df,
                 out_path,
                 train_sampler=train_sampler,
                 rank=rank, world_size=world_size)

    if dist.is_initialized():
        dist.destroy_process_group()

    rprint(f'\n🏁 best val RSA = {best:.4f} | run_tag = {run_tag}')


if __name__ == '__main__':
    main()
