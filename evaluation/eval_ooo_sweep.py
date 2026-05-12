#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Odd-one-out (OOO) accuracy sweep on the test triplets.

Implements the same metric as the Colab notebook:
    For each (anchor, positive, negative) triplet (negative = human "choice"
    = odd one), the model predicts correctly iff
        cos(anchor, positive) > cos(anchor, negative).
    Accuracy = #correct / #triplets.

Sweep:
    * vjepa2.1-vitb-dist (pretrained baseline)
    * vjepa2.1-vitb-dist (finetuned -- pass --vitb_checkpoint)
    * vjepa2-vitl-k710   (pretrained baseline)
    * vjepa1-vitl-k400   (pretrained baseline)
    * vlm_lfm2_5_vl_450m (LiquidAI LFM2.5-VL via DeepJuice VLM zoo)

Resolution / fps configs (auto-applied per model):
    * V-JEPA 2.1 ViT-B + V-JEPA 2 ViT-L : 16f @ 256x256 @ 4 fps  (V-JEPA 2.1 pretrain)
    * V-JEPA 1 ViT-L (K400)              : 16f @ 224x224 @ 4 fps  (K400 native crop)
    * LFM2.5-VL                          : 8 frames @ 512x512 (single-image SigLIP2;
                                           per-frame embeds mean-pooled into one video vector)

Usage on Rockfish:
    python evaluation/eval_ooo_sweep.py \\
        --data_dir $DATA_DIR \\
        --triplets_csv $DATA_DIR/interim/similarity/all_triplets.csv \\
        --vitb_checkpoint $DATA_DIR/interim/VideoSimilarityFinetuning/\\
model-vjepa2.1-vitb-dist_linear_dense_scratch_joint_tcap12976_rstep106/best_model.pt \\
        --vitb_readout linear_dense \\
        --out_csv $DATA_DIR/results/ooo/ooo_sweep.csv

The finetuned ViT-B is optional. Skip --vitb_checkpoint to evaluate only the
4 pretrained baselines.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from decord import VideoReader, cpu
from tqdm import tqdm

# Project + DeepJuice imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))
from finetune_vjepa_similarity import (  # noqa: E402
    JEPATripletModel, build_video_cache, _VIDEO_CACHE,
    VJEPA21DenseHierConcat,   # paper-canonical hier-concat readout (V-JEPA 2.1)
)
from deepjuice.model_zoo.options import get_deepjuice_model, get_vlm_model

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def _amp_dtype():
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    except Exception:
        return torch.float16


AMP_DTYPE = _amp_dtype()


# ---------------------------------------------------------------------------
# Triplet loading: filter all_triplets.csv to pure-test
# ---------------------------------------------------------------------------

def _load_test_triplets(triplets_csv, test_ids):
    df = pd.read_csv(triplets_csv)
    cols = ['stim1_name', 'stim2_name', 'stim3_name', 'choice']
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=cols)
    for c in cols:
        df[c] = df[c].astype(int)
    test_id_set = set(test_ids)
    pure = df[
        df['stim1_name'].isin(test_id_set) &
        df['stim2_name'].isin(test_id_set) &
        df['stim3_name'].isin(test_id_set) &
        df['choice'].isin(test_id_set)
    ].copy()

    def _valid(row):
        s = {int(row['stim1_name']), int(row['stim2_name']), int(row['stim3_name'])}
        return len(s) == 3 and int(row['choice']) in s
    pure = pure[pure.apply(_valid, axis=1)].reset_index(drop=True)
    print(f"[triplets] loaded {len(df)} total; {len(pure)} pure-test valid triplets")
    return pure


# ---------------------------------------------------------------------------
# V-JEPA: build_video_cache produces (3, 16, 256, 256) per video at 4 fps
# (defaults already set in finetune_vjepa_similarity.py:build_video_cache)
# ---------------------------------------------------------------------------

def _tta_views(x, mode='none'):
    """Generate test-time augmented views of a (B, 3, T, H, W) tensor.

    Returns a list of tensors, each (B, 3, T, H', W'). Caller forwards each
    independently and averages the L2-normalized embeddings.

    Modes:
      'none'   : 1 view (the original) — no TTA
      'flip'   : 2 views (original + horizontal flip)
      '3crop'  : 3 views — left, center, right 224x224 crops of the 256x256
                 cache. Note: this changes input H/W from training (256→224),
                 which V-JEPA's RoPE positional embeddings handle via
                 interpolation but is technically off-distribution.
      'flip3crop': 6 views (3 crops × {orig, flip})
    """
    if mode == 'none':
        return [x]
    if mode == 'flip':
        return [x, torch.flip(x, dims=[-1])]
    if mode == '3crop':
        H = x.shape[-1]
        crop = max(1, int(round(H * 7 / 8)))   # 256 → 224
        offsets = [0, (H - crop) // 2, H - crop]
        return [x[..., :, off:off + crop] for off in offsets]   # crop W axis only
    if mode == 'flip3crop':
        return _tta_views(x, '3crop') + _tta_views(torch.flip(x, dims=[-1]), '3crop')
    raise ValueError(f"Unknown tta_mode: {mode}")


def _embed_jepa_pretrained(model_name, test_ids, _video_dir, _mapping_path,
                           batch_size=4, baseline_readout='meanpool',
                           tta_mode='none'):
    """Pretrained V-JEPA encoder embeddings.

    baseline_readout:
      'meanpool'    : (default) backbone last_hidden_state → mean-pool tokens
                      → (B, embed_dim).  768-d for ViT-B / 1024-d for ViT-L.
      'hier_concat' : V-JEPA 2.1 ONLY. Concatenates the model's distillation
                      `norms_block` heads (4 layers Meta supervised during
                      cooldown), mean-pools tokens. Output: (B, num_hier×D)
                      = 4×768 = 3072 for ViT-B. NO learned weights —
                      just the model's intended feature interface.
                      Falls back to 'meanpool' for non-2.1 models.

    tta_mode: see _tta_views(). Averages embeddings across views.
    """
    model_uid_map = {
        'vjepa2.1-vitb-dist': 'jepa_vjepa2_1_vitb_dist_384',
        'vjepa2-vitl-k710':   'jepa_vjepa2_vitl16_k710_256',
        'vjepa1-vitl-k400':   'jepa_vjepa1_vitl16_k400',
    }
    uid = model_uid_map[model_name]
    print(f"  loading pretrained: {uid}  readout={baseline_readout}  tta={tta_mode}")
    backbone, _ = get_deepjuice_model(uid)
    backbone.to(device).eval()

    # Hier-concat is V-JEPA 2.1 specific (norms_block heads only exist there).
    use_hier = (baseline_readout == 'hier_concat'
                and hasattr(backbone, 'encoder')
                and hasattr(backbone.encoder, 'norms_block'))
    if baseline_readout == 'hier_concat' and not use_hier:
        print(f"  [warn] hier_concat requested but {model_name} has no norms_block; "
              f"falling back to meanpool.")
    hier_module = (VJEPA21DenseHierConcat(backbone).to(device).eval()
                   if use_hier else None)

    # ImageNet normalization (V-JEPA pretrain stats, same as JEPATripletModel)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)

    def _forward_one(x):
        """Run forward through the chosen readout. x: (B, 3, T, H, W) in [0,1]
        from build_video_cache. ImageNet-normalize ONCE here, then dispatch
        to the chosen readout (both backbone() and hier_module() take
        already-normalized inputs)."""
        x = (x - mean) / (std + 1e-8)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            if use_hier:
                # VJEPA21DenseHierConcat re-runs patch_embed on the input.
                # patch_embed expects ImageNet-normalized values (same as the
                # raw backbone). Pass the already-normalized x directly —
                # do NOT un-normalize.
                z = hier_module(x)
                # (B, N_tokens, num_hier * D); mean-pool over tokens.
                emb = z.mean(dim=1)
            else:
                out = backbone(x)
                if hasattr(out, 'last_hidden_state'):
                    out = out.last_hidden_state
                emb = out.mean(dim=1) if out.dim() == 3 else out
        return F.normalize(emb.float(), p=2, dim=-1)

    embs = {}
    desc = f'embed {model_name} ({baseline_readout}{",tta=" + tta_mode if tta_mode != "none" else ""})'
    pbar = tqdm(range(0, len(test_ids), batch_size), desc=desc)
    for i in pbar:
        chunk = test_ids[i:i + batch_size]
        x = torch.stack([_VIDEO_CACHE[s] for s in chunk]).to(device)  # (B, 3, T, H, W)
        # Average L2-normalized embeddings across TTA views, then re-normalize
        view_embs = [_forward_one(v) for v in _tta_views(x, mode=tta_mode)]
        emb = F.normalize(torch.stack(view_embs, dim=0).mean(dim=0), p=2, dim=-1)
        for s, e in zip(chunk, emb):
            embs[s] = e.cpu()

    del backbone
    if hier_module is not None:
        del hier_module
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs


def _embed_jepa_finetuned(model_name, checkpoint_path, readout, probe_init,
                          test_ids, batch_size=4, ft_strip='none',
                          tta_mode='none'):
    """Finetuned V-JEPA: rebuild JEPATripletModel, load ckpt, forward.

    Three eval modes (controlled by `ft_strip`):
      'none' (default): full forward through JEPATripletModel — backbone →
          readout (linear_dense / hier_concat / attn_probe) → 128-d
          embedding_layer → L2-norm. Output: 128-d (the trained head).

      'encoder': bypass readout + 128-d embedding_layer. Forward through the
          LoRA-adapted backbone, mean-pool tokens, L2-norm. Output: 768-d
          for ViT-B. **Dim-matched with baseline meanpool readout.**

      'encoder_hier': bypass embedding_layer but USE the hier_concat readout
          (V-JEPA 2.1's distilled norms_block heads — no learned weights).
          Forward through LoRA-adapted backbone + VJEPA21DenseHierConcat,
          mean-pool tokens, L2-norm. Output: 4×768=3072-d for ViT-B.
          **Dim-matched with baseline hier_concat.**

    Apples-to-apples comparison pairs:
      * baseline meanpool (768)    vs.  ft encoder (768)        — same readout, LoRA on/off
      * baseline hier_concat (3072) vs.  ft encoder_hier (3072)  — same readout, LoRA on/off

    tta_mode: see _tta_views(). Averages L2-normalized embeddings across
        views, then re-normalizes.
    """
    if ft_strip not in ('none', 'encoder', 'encoder_hier'):
        raise ValueError(f"ft_strip must be none|encoder|encoder_hier (got {ft_strip})")
    label_map = {
        'none':         'head, 128-d',
        'encoder':      'encoder-only meanpool, 768-d',
        'encoder_hier': 'encoder-only hier_concat, 3072-d',
    }
    print(f"  loading finetuned checkpoint: {checkpoint_path}  [{label_map[ft_strip]}]"
          + (f"  tta={tta_mode}" if tta_mode != 'none' else ""))
    model = JEPATripletModel(
        model_name=model_name, readout=readout,
        probe_init=probe_init, probe_frozen=True,
    ).to(device).eval()

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k[len('module.'):] if k.startswith('module.') else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"    loaded: missing={len(missing)} unexpected={len(unexpected)}")

    # For encoder_hier mode, build a hier_concat wrapper around the LoRA-
    # adapted backbone. VJEPA21DenseHierConcat.__init__ requires `enc.norms_block`
    # — V-JEPA 2.1 only.
    hier_module = None
    if ft_strip == 'encoder_hier':
        # The LoRA-wrapped backbone's underlying encoder needs to expose
        # norms_block. VJEPA21DenseHierConcat handles both raw and PEFT-wrapped
        # backbones via its `_get_encoder()` helper.
        try:
            hier_module = VJEPA21DenseHierConcat(model.backbone).to(device).eval()
        except AssertionError as e:
            raise RuntimeError(
                f"encoder_hier mode requires V-JEPA 2.1 (norms_block); "
                f"{model_name} doesn't have it: {e}"
            )

    def _forward_one(x):
        """Forward one TTA view. x: (B, 3, T, H, W) in [0,1]."""
        with torch.no_grad():
            if ft_strip == 'none':
                return model(x)   # already L2-normalized 128-d
            # Both encoder and encoder_hier use ImageNet norm + LoRA backbone.
            # ImageNet norm matches what JEPATripletModel.forward applies
            # internally — so we replicate that here, ONCE.
            x_norm = (x - model._mean) / (model._std + 1e-8)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                if ft_strip == 'encoder':
                    z = model.backbone(x_norm)
                    if hasattr(z, 'last_hidden_state'):
                        z = z.last_hidden_state
                    emb = z.mean(dim=1) if z.dim() == 3 else z
                else:   # encoder_hier
                    # hier_module re-runs patch_embed on x_norm (which is what
                    # the raw backbone also expects). No double-norm.
                    z = hier_module(x_norm)   # (B, N_tokens, num_hier*D)
                    emb = z.mean(dim=1)
            return F.normalize(emb.float(), p=2, dim=-1)

    desc_tag = {'none': 'ft-head', 'encoder': 'ft-encoder',
                'encoder_hier': 'ft-encoder-hier'}[ft_strip]
    if tta_mode != 'none':
        desc_tag += f',tta={tta_mode}'
    embs = {}
    for i in tqdm(range(0, len(test_ids), batch_size),
                  desc=f'embed {model_name} ({desc_tag})'):
        chunk = test_ids[i:i + batch_size]
        x = torch.stack([_VIDEO_CACHE[s] for s in chunk]).to(device)
        view_embs = [_forward_one(v) for v in _tta_views(x, mode=tta_mode)]
        emb = F.normalize(torch.stack(view_embs, dim=0).mean(dim=0), p=2, dim=-1)
        for s, e in zip(chunk, emb):
            embs[s] = e.cpu()

    del model
    if hier_module is not None:
        del hier_module
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs


# ---------------------------------------------------------------------------
# VLM (LFM2.5-VL): single-image SigLIP2, mean-pool over per-frame embeddings
# ---------------------------------------------------------------------------

def _decode_frames_for_vlm(video_path, n_frames=8, target_fps=4.0):
    vr = VideoReader(video_path, ctx=cpu(0))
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
        frames.append(Image.fromarray(f))
    return frames


def _embed_vlm(model_name, test_ids, video_dir, mapping_path,
               n_frames=8, target_fps=4.0):
    """LFM2.5-VL: per-frame vision-tower → mean-pool tokens → mean-pool frames."""
    print(f"  loading VLM: {model_name}")
    adapter, vlm_preprocess = get_vlm_model(model_name)
    adapter.to(device).eval()

    mapping = pd.read_csv(mapping_path, index_col=0)
    embs = {}
    for stim in tqdm(test_ids, desc=f'embed {model_name}'):
        vid_name = mapping.loc[stim, 'video_name'][:-4]
        path = f'{video_dir}/{vid_name}.mp4'
        pil_frames = _decode_frames_for_vlm(path, n_frames=n_frames,
                                            target_fps=target_fps)
        # Preprocess each frame separately (LFM2-VL is single-image).
        # vlm_preprocess returns either (n_patches, patch_dim) or (C, H, W).
        pvs = [vlm_preprocess(f) for f in pil_frames]
        pv_batch = torch.stack(pvs).to(device)   # (T, ...)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            out = adapter(pv_batch)   # (T, n_patches, D) or (T, D)
            if out.dim() == 3:
                frame_embs = out.mean(dim=1)   # (T, D)
            elif out.dim() == 2:
                frame_embs = out
            else:
                raise ValueError(f"Unexpected VLM output shape: {tuple(out.shape)}")
            video_emb = frame_embs.mean(dim=0, keepdim=True)   # (1, D)
        emb = F.normalize(video_emb.float(), p=2, dim=-1).squeeze(0)
        embs[stim] = emb.cpu()

    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs


# ---------------------------------------------------------------------------
# OOO scoring (matches Colab: cos(a,p) > cos(a,n))
# ---------------------------------------------------------------------------

def _score_ooo(embs, triplet_df, return_predictions=False):
    """Score odd-one-out triplet accuracy with cos(a,p) > cos(a,n) rule.

    return_predictions=True additionally returns a per-triplet predictions
    DataFrame with columns:
        stim1, stim2, stim3, choice, anchor, positive, sim_ap, sim_an,
        margin (= sim_ap - sim_an), correct
    """
    n_correct, n_total = 0, 0
    pred_rows = []
    for _, row in triplet_df.iterrows():
        s1, s2, s3 = int(row['stim1_name']), int(row['stim2_name']), int(row['stim3_name'])
        choice     = int(row['choice'])           # human-labeled odd one
        others = list({s1, s2, s3} - {choice})
        if len(others) != 2 or any(s not in embs for s in (s1, s2, s3)):
            continue
        anchor, positive = others
        a, p, n = embs[anchor], embs[positive], embs[choice]
        sim_ap = F.cosine_similarity(a.unsqueeze(0), p.unsqueeze(0)).item()
        sim_an = F.cosine_similarity(a.unsqueeze(0), n.unsqueeze(0)).item()
        is_correct = sim_ap > sim_an
        if is_correct:
            n_correct += 1
        n_total += 1
        if return_predictions:
            pred_rows.append({
                'stim1':    s1,
                'stim2':    s2,
                'stim3':    s3,
                'choice':   choice,    # human-labeled odd one
                'anchor':   anchor,
                'positive': positive,
                'sim_ap':   sim_ap,
                'sim_an':   sim_an,
                'margin':   sim_ap - sim_an,
                'correct':  bool(is_correct),
            })
    acc = n_correct / n_total if n_total > 0 else float('nan')
    if return_predictions:
        return acc, n_total, pd.DataFrame(pred_rows)
    return acc, n_total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--triplets_csv', required=True,
                    help='all_triplets.csv (will be filtered to pure-test)')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--vitb_checkpoint', nargs='*', default=None,
                    help="One or more best_model.pt paths for vjepa2.1-vitb-dist "
                         "finetuned variants. Each checkpoint produces 1-2 "
                         "rows (head/encoder, controlled by --vitb_eval_mode) "
                         "in the output CSV. Pair with --ablation_tag (one tag "
                         "per checkpoint, in the same order).")
    ap.add_argument('--vitb_readout', default='linear_dense',
                    choices=['attn_probe', 'linear_dense', 'hier_concat'],
                    help="Readout used at finetune time. Same for all checkpoints "
                         "(if you have mixed readouts, run the wrapper once "
                         "per readout family).")
    ap.add_argument('--vitb_probe_init', default='scratch')
    ap.add_argument('--ablation_tag', nargs='*', default=None,
                    help='Tag(s) stored in the output CSV for the finetuned '
                         'row(s). One tag per --vitb_checkpoint (paired in '
                         'order). If shorter than --vitb_checkpoint, missing '
                         "tags fall back to 'ablation<i>'.")
    ap.add_argument('--vitb_eval_mode',
                    choices=['head', 'encoder', 'encoder_hier',
                             'head+encoder', 'head+encoder_hier',
                             'encoder+encoder_hier', 'all'],
                    default='head',
                    help="Which FT output(s) to evaluate. "
                         "'head' (default) = trained 128-d projection (linear_dense readout); "
                         "'encoder' = LoRA backbone mean-pooled, 768-d (head stripped); "
                         "'encoder_hier' = LoRA backbone + hier_concat, 3072-d "
                         "(head stripped, V-JEPA 2.1 only); "
                         "combinations like 'head+encoder' or 'all' add multiple rows. "
                         "'all' = head + encoder + encoder_hier (3 rows per checkpoint).")
    ap.add_argument('--batch_size', type=int, default=4)

    # ---- V-JEPA preprocessing (defaults match V-JEPA 2.1 ViT-B pretrain) ----
    ap.add_argument('--n_frames', type=int, default=16,
                    help="Frames per clip. V-JEPA 2.1 pretrain=16, cooldown=64. "
                         "Applies to all V-JEPA models.")
    ap.add_argument('--crop_size', type=int, default=256,
                    help="Spatial crop. V-JEPA 2.1 pretrain & cooldown both use 256.")
    ap.add_argument('--target_fps', type=float, default=4.0,
                    help="Sampling rate. V-JEPA 2.1 pretrain & cooldown both use 4.")

    # ---- Pretrained baseline readout choice ----
    ap.add_argument('--baseline_readout', choices=['meanpool', 'hier_concat'],
                    default='meanpool',
                    help="Pretrained-baseline readout. 'meanpool' (default): "
                         "mean-pool of last_hidden_state, 768-d output. "
                         "'hier_concat': V-JEPA 2.1's distilled norms_block "
                         "heads concatenated (model-native interface, NO "
                         "learned weights), 4×768=3072-d output. Falls back "
                         "to meanpool for non-2.1 models.")

    # ---- Test-time augmentation ----
    ap.add_argument('--tta_mode', choices=['none', 'flip', '3crop', 'flip3crop'],
                    default='none',
                    help="Test-time augmentation. 'none' (default): single "
                         "forward. 'flip': average original + horizontal flip "
                         "(2 forwards). '3crop': 3 horizontal 224x224 crops of "
                         "the 256x256 cache (3 forwards; off-distribution since "
                         "model trained at 256). 'flip3crop': 6 forwards. "
                         "Applies to BOTH pretrained baseline and finetuned "
                         "variants for a fair comparison.")

    # ---- VLM ----
    ap.add_argument('--vlm_n_frames', type=int, default=8)
    ap.add_argument('--vlm_target_fps', type=float, default=4.0)
    args = ap.parse_args()

    # --- Test ID list + triplets ------------------------------------------
    test_ids_csv = os.path.join(args.data_dir, 'raw/utils/test.csv')
    test_ids = sorted(pd.read_csv(test_ids_csv)['index'].astype(int).tolist())
    print(f"[test set] {len(test_ids)} videos from {test_ids_csv}")

    triplets = _load_test_triplets(args.triplets_csv, test_ids)

    # --- Pre-cache videos at the configured V-JEPA spec --------------------
    # Defaults: 16f @ 256² @ 4 fps (V-JEPA 2.1 pretrain). All V-JEPA 2/2.1
    # models share this cache. V-JEPA 1 re-builds at 224² later (its native).
    mapping_path = os.path.join(args.data_dir, 'raw/utils/video_mapping.csv')
    video_dir    = os.path.join(args.data_dir, 'raw/videos')
    build_video_cache(test_ids, video_dir, mapping_path,
                      n_frames=args.n_frames,
                      size=(args.crop_size, args.crop_size),
                      target_fps=args.target_fps)

    # --- Run the sweep -----------------------------------------------------
    rows = []
    # Per-triplet predictions saved only for V-JEPA 2.1 ViT-B (baseline +
    # finetuned variants). Useful for downstream analyses (which triplets did
    # finetuning help/hurt, item-level error patterns, etc.).
    pred_dir = Path(os.path.dirname(args.out_csv)) / 'preds'
    pred_dir.mkdir(parents=True, exist_ok=True)

    def _save_preds(preds_df, variant_tag):
        out = pred_dir / f"ooo_preds_vjepa2.1-vitb-dist_{variant_tag}.csv"
        preds_df.to_csv(out, index=False)
        print(f"  📋 per-triplet preds → {out}  "
              f"({int(preds_df['correct'].sum())}/{len(preds_df)} correct, "
              f"mean margin = {preds_df['margin'].mean():.4f})")

    # 1. vjepa2.1-vitb-dist baseline
    print(f"\n=== vjepa2.1-vitb-dist (baseline) ===")
    embs = _embed_jepa_pretrained('vjepa2.1-vitb-dist', test_ids,
                                  video_dir, mapping_path,
                                  batch_size=args.batch_size,
                                  baseline_readout=args.baseline_readout,
                                  tta_mode=args.tta_mode)
    acc, n, preds = _score_ooo(embs, triplets, return_predictions=True)
    print(f"  OOO acc: {acc:.4f}  ({n} triplets)")
    baseline_pred_tag = f"baseline_{args.baseline_readout}"
    if args.tta_mode != 'none':
        baseline_pred_tag = f"{baseline_pred_tag}_tta-{args.tta_mode}"
    _save_preds(preds, baseline_pred_tag)
    rows.append({'model_uid': 'vjepa2.1-vitb-dist',
                 'variant': f"baseline_{args.baseline_readout}",
                 'ooo_accuracy': acc, 'n_triplets': n,
                 'n_frames': args.n_frames, 'crop': args.crop_size,
                 'fps': args.target_fps,
                 'baseline_readout': args.baseline_readout,
                 'tta_mode': args.tta_mode,
                 'checkpoint': '', 'ablation_tag': ''})

    # 2. vjepa2.1-vitb-dist finetuned (optional, multi-checkpoint)
    # Pair each checkpoint with its ablation_tag (or auto-fill with 'ablation<i>').
    ckpts = list(args.vitb_checkpoint or [])
    tags  = list(args.ablation_tag or [])
    if len(tags) < len(ckpts):
        tags += [f"ablation{i+1}" for i in range(len(tags), len(ckpts))]
    elif len(tags) > len(ckpts):
        print(f"[warn] {len(tags)} ablation_tags but {len(ckpts)} checkpoints; "
              f"extra tags ignored: {tags[len(ckpts):]}")
        tags = tags[:len(ckpts)]

    for ckpt_idx, (ckpt_path, ckpt_tag) in enumerate(zip(ckpts, tags)):
        if not os.path.exists(ckpt_path):
            print(f"[skip] checkpoint {ckpt_idx+1}/{len(ckpts)} not found: {ckpt_path}")
            continue

        # Decode VITB_EVAL_MODE → list of (variant_name, ft_strip, label) tuples.
        # Modes can be combined via '+' (e.g. 'head+encoder') or 'all'.
        _all_modes = {
            'head':         ('finetuned',              'none',         'head, 128d'),
            'encoder':      ('finetuned_encoder',      'encoder',      'encoder, 768d'),
            'encoder_hier': ('finetuned_encoder_hier', 'encoder_hier', 'encoder+hier, 3072d'),
        }
        if args.vitb_eval_mode == 'all':
            wanted = ['head', 'encoder', 'encoder_hier']
        else:
            wanted = args.vitb_eval_mode.split('+')
        run_modes = [_all_modes[w] for w in wanted]

        for variant, ft_strip, label in run_modes:
            print(f"\n=== vjepa2.1-vitb-dist (finetuned, {label}) "
                  f"[{ckpt_idx+1}/{len(ckpts)}] tag={ckpt_tag} ===")
            embs = _embed_jepa_finetuned(
                'vjepa2.1-vitb-dist', ckpt_path,
                args.vitb_readout, args.vitb_probe_init,
                test_ids, batch_size=args.batch_size,
                ft_strip=ft_strip,
                tta_mode=args.tta_mode,
            )
            acc, n, preds = _score_ooo(embs, triplets, return_predictions=True)
            print(f"  OOO acc: {acc:.4f}  ({n} triplets)")
            preds_tag = f"{variant}_{ckpt_tag}" if ckpt_tag else variant
            if args.tta_mode != 'none':
                preds_tag = f"{preds_tag}_tta-{args.tta_mode}"
            _save_preds(preds, preds_tag)
            # Variant column tagged with ablation so multiple checkpoints
            # don't collide on (model_uid, variant). E.g. 'finetuned_hybrid_t12976_r106'
            variant_col = f"{variant}_{ckpt_tag}" if ckpt_tag else variant
            rows.append({'model_uid': 'vjepa2.1-vitb-dist', 'variant': variant_col,
                         'ooo_accuracy': acc, 'n_triplets': n,
                         'n_frames': args.n_frames, 'crop': args.crop_size,
                         'fps': args.target_fps,
                         'baseline_readout': '',  # n/a for FT
                         'tta_mode': args.tta_mode,
                         'checkpoint': ckpt_path,
                         'ablation_tag': ckpt_tag})

    # 3. vjepa2-vitl-k710 baseline (uses 256² cache from above)
    print(f"\n=== vjepa2-vitl-k710 (baseline) ===")
    # ViT-L V-JEPA 2 has no norms_block (not 2.1) → hier_concat falls back to
    # meanpool internally with a warning. Pass the user's choice anyway.
    embs = _embed_jepa_pretrained('vjepa2-vitl-k710', test_ids,
                                  video_dir, mapping_path,
                                  batch_size=max(2, args.batch_size // 2),
                                  baseline_readout=args.baseline_readout,
                                  tta_mode=args.tta_mode)
    acc, n = _score_ooo(embs, triplets)
    print(f"  OOO acc: {acc:.4f}  ({n} triplets)")
    rows.append({'model_uid': 'vjepa2-vitl-k710', 'variant': 'baseline',
                 'ooo_accuracy': acc, 'n_triplets': n,
                 'n_frames': args.n_frames, 'crop': args.crop_size,
                 'fps': args.target_fps,
                 'baseline_readout': args.baseline_readout,
                 'tta_mode': args.tta_mode,
                 'checkpoint': '', 'ablation_tag': ''})

    # 4. vlm_lfm2_5_vl_450m (independent of 256² cache; decodes its own frames at 512)
    print(f"\n=== vlm_lfm2_5_vl_450m ===")
    embs = _embed_vlm('vlm_lfm2_5_vl_450m', test_ids, video_dir, mapping_path,
                      n_frames=args.vlm_n_frames, target_fps=args.vlm_target_fps)
    acc, n = _score_ooo(embs, triplets)
    print(f"  OOO acc: {acc:.4f}  ({n} triplets)")
    rows.append({'model_uid': 'vlm_lfm2_5_vl_450m', 'variant': 'baseline',
                 'ooo_accuracy': acc, 'n_triplets': n,
                 'n_frames': args.vlm_n_frames, 'crop': 512,
                 'fps': args.vlm_target_fps,
                 'checkpoint': '', 'ablation_tag': ''})

    # 5. vjepa1-vitl-k400 baseline (LAST: native crop is 224, not 256)
    # Re-decode the cache at 224² so V-JEPA 1's pretraining shape is matched.
    # This OVERWRITES the V-JEPA 2/2.1 cache, so this stage must come last.
    # V-JEPA 1 has no hier_concat option (norms_block is 2.1-specific).
    print(f"\n=== vjepa1-vitl-k400 (baseline) === [re-caching at 224² for native input]")
    build_video_cache(test_ids, video_dir, mapping_path,
                      n_frames=args.n_frames, size=(224, 224),
                      target_fps=args.target_fps)
    embs = _embed_jepa_pretrained('vjepa1-vitl-k400', test_ids,
                                  video_dir, mapping_path,
                                  batch_size=max(2, args.batch_size // 2),
                                  baseline_readout='meanpool',  # forced (no hier)
                                  tta_mode=args.tta_mode)
    acc, n = _score_ooo(embs, triplets)
    print(f"  OOO acc: {acc:.4f}  ({n} triplets)")
    rows.append({'model_uid': 'vjepa1-vitl-k400', 'variant': 'baseline',
                 'ooo_accuracy': acc, 'n_triplets': n,
                 'n_frames': args.n_frames, 'crop': 224,
                 'fps': args.target_fps,
                 'baseline_readout': 'meanpool',
                 'tta_mode': args.tta_mode,
                 'checkpoint': '', 'ablation_tag': ''})

    # --- Save --------------------------------------------------------------
    df = pd.DataFrame(rows)
    df['date_executed'] = datetime.now().strftime("%Y%m%d-%H%M%S")
    Path(os.path.dirname(args.out_csv)).mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print(f"\n=== Sweep summary ===")
    print(df[['model_uid', 'variant', 'ooo_accuracy', 'n_triplets']].to_string(index=False))
    print(f"\n[OK] Saved → {args.out_csv}")


if __name__ == '__main__':
    main()
