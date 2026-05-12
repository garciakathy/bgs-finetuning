#!/usr/bin/env python
"""Behavioral RSA for vision-language models on the 50-video test set.

Matches `test_rsa_vjepa.py --protocol per_layer` byte-for-byte in protocol:
  * 8 uniformly-sampled frames per video (matches V-JEPA's CLIP_DURATION=8)
  * Per-layer extraction via forward hooks on every vision_tower.encoder.layer
    plus the projector output
  * Features mean-pooled over patch tokens AND over frames -> one (D,) per
    video per layer
  * Distance = correlation (matches the released test_rsa_timesformer.py default)
  * Spearman ρ per layer, vs masked human test RSM
  * Same files as V-JEPA's test_rsa: sim_judg_test_rsm.csv +
    test_df_counts.csv. No train CSV needed.

Output (under $DATA_DIR/results/rsa/):
    test_vlm_rsa_model-{uid}.csv             one row per layer
    test_vlm_rsa_model-{uid}_model_sim.csv   50x50 RSM at the best layer

Usage:
    python evaluation/test_rsa_vlm.py \
        --model_name vlm_lfm2_5_vl_450m \
        --data_dir   $DATA_DIR \
        --interim_dir $DATA_DIR/similarity-judgements/interim
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from decord import VideoReader, cpu as decord_cpu
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

from deepjuice.model_zoo.options import get_deepjuice_model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", required=True,
                   help="VLM deepjuice_uid, e.g. vlm_lfm2_5_vl_450m")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--interim_dir", default=None,
                   help="Defaults to {data_dir}/similarity-judgements/interim")
    p.add_argument("--num_frames", type=int, default=7,
                   help="Frames per video. Default 7 matches the baseline "
                        "test (uniform sample + group-average features across "
                        "the 7 frames into one (D,) per layer per video).")
    p.add_argument("--captions_path", default=None,
                   help="Path to captions CSV with a 'caption' column. Used "
                        "as the text content in the chat-template input so "
                        "the LLM sees image+caption jointly. Defaults to the "
                        "Rockfish path under raw/utils/captions.csv.")
    p.add_argument("--pool", choices=["mean", "cls"], default="mean")
    p.add_argument("--distance", choices=["correlation", "cosine"],
                   default="correlation",
                   help="Distance for the model RSM. 'correlation' matches "
                        "the released test_rsa_timesformer.py byte-for-byte.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--test_rsm_path", default=None)
    p.add_argument("--test_counts_path", default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------

def _frame_to_pil(frame):
    arr = frame.asnumpy() if hasattr(frame, "asnumpy") else np.asarray(frame)
    return Image.fromarray(arr).convert("RGB")


def decode_frames(video_path, num_frames):
    """Return list[PIL.Image] of length num_frames, uniformly spaced."""
    vr = VideoReader(video_path, ctx=decord_cpu(0))
    n = len(vr)
    idxs = np.linspace(0, n - 1, num_frames).astype(int)
    return [_frame_to_pil(vr[i]) for i in idxs]


# ---------------------------------------------------------------------------
# Human RSM loader (same as test_rsa_vjepa._load_test_human)
# ---------------------------------------------------------------------------

def load_human_test(rsm_path, counts_path):
    df = pd.read_csv(rsm_path)
    test_ids = [int(c) for c in df.columns]
    human_sim = df.values.astype(np.float32)
    assert human_sim.shape == (50, 50), human_sim.shape

    counts_raw = pd.read_csv(counts_path).values
    if counts_raw.shape == (250, 250):
        counts = counts_raw[np.ix_(test_ids, test_ids)]
    else:
        counts = counts_raw
    assert counts.shape == (50, 50), counts.shape
    return test_ids, human_sim, counts


# ---------------------------------------------------------------------------
# Per-layer feature extraction via forward hooks on the VLMVisionAdapter
# ---------------------------------------------------------------------------

def _enumerate_hookable_layers(vlm):
    """Return [(layer_uid, module)] for EVERY named submodule of the VLM.

    No curation: every Linear, LayerNorm, RMSNorm, Embedding, attention
    sub-projection, MLP fc1/fc2, conv -- they all get a forward hook. The
    hook function downstream skips outputs that aren't tensor-like, and
    the per-video aggregation drops any layer whose hook never produced a
    pooled feature. So the resulting CSV has one row per submodule that
    *did* produce a usable activation.

    Skipped: only the root VLM itself (its forward output is the union of
    all child activations -- redundant) and ModuleList containers (their
    "output" isn't a real forward pass).
    """
    layers = []
    for name, mod in vlm.named_modules():
        if name == "":                        # root model
            continue
        if isinstance(mod, nn.ModuleList):    # container, no own forward
            continue
        layers.append((name, mod))
    if not layers:
        raise RuntimeError("vlm.named_modules() yielded nothing besides root.")
    return layers


def _pool_tokens(t, mode):
    """Reduce an arbitrary-shape tensor to (B, D).

    Strategy: keep dim 0 as batch, treat the LAST dim as feature, mean-pool
    (or take index 0 for 'cls') over everything in between. Handles 1D, 2D,
    3D, 4D, 5D+ outputs uniformly so this works for every leaf-module hook.
    """
    if not torch.is_tensor(t):
        return None
    if t.dim() == 0:                     # scalar -- not useful for RSA
        return None
    if t.dim() == 1:                     # (D,) -> (1, D)
        return t.unsqueeze(0)
    if t.dim() == 2:                     # (B, D)
        return t
    # Reshape to (B, N_middle, D) where D = last dim, N_middle = product of
    # all middle dims. Catches (B, N, D), (B, H, W, C), (B, T, H, W, C), ...
    B = t.shape[0]
    D = t.shape[-1]
    middle = 1
    for s in t.shape[1:-1]:
        middle *= s
    t = t.reshape(B, middle, D)
    if mode == "mean":
        return t.mean(dim=1)
    if mode == "cls":
        return t[:, 0]
    raise ValueError(f"unknown pool {mode!r}")


def load_captions(captions_path, mapping_df, video_ids):
    """Return dict {video_id (int): caption (str)}.

    The captions CSV must have a `caption` column. The join column is
    auto-detected: tries integer-id columns (vid_id / video_id / index / id)
    first, then video-name columns (video_name / video / filename / name)
    matched against `mapping_df.video_name`.

    Errors clearly if the CSV lacks `caption` or none of the join columns
    can be resolved.
    """
    df = pd.read_csv(captions_path)
    if 'caption' not in df.columns:
        raise ValueError(
            f"{captions_path}: missing 'caption' column. Got: {list(df.columns)}"
        )

    # Try integer-id join.
    for col in ['vid_id', 'video_id', 'index', 'id', 'stim_id', 'stimulus_id']:
        if col in df.columns:
            cap = dict(zip(df[col].astype(int), df['caption'].astype(str)))
            missing = [v for v in video_ids if int(v) not in cap]
            if missing:
                raise KeyError(
                    f"captions.csv missing entries for video_ids: {missing[:5]}..."
                )
            return {int(v): cap[int(v)] for v in video_ids}

    # Fall back to name-based join.
    for col in ['video_name', 'video', 'filename', 'name', 'stim_name']:
        if col in df.columns:
            name_to_cap = dict(zip(df[col].astype(str), df['caption'].astype(str)))
            out = {}
            for vid in video_ids:
                vname = str(mapping_df.loc[vid, 'video_name'])
                if vname in name_to_cap:
                    out[vid] = name_to_cap[vname]
                elif vname.replace('.mp4', '') in name_to_cap:
                    out[vid] = name_to_cap[vname.replace('.mp4', '')]
                else:
                    raise KeyError(
                        f"No caption for video '{vname}' (id={vid}) in {captions_path}"
                    )
            return out

    raise ValueError(
        f"{captions_path}: no recognizable join column. "
        f"Columns: {list(df.columns)}"
    )


_INTERNVL_TRANSFORM = None


def _internvl_image_transform(pil):
    """InternVL3 standard preprocessing (matches the released `load_image`
    helper with max_num=1): resize to 448x448 + ImageNet-normalize."""
    global _INTERNVL_TRANSFORM
    if _INTERNVL_TRANSFORM is None:
        from torchvision import transforms as T
        _INTERNVL_TRANSFORM = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((448, 448), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    return _INTERNVL_TRANSFORM(pil)


def _build_chat_inputs(processor, pil_image, caption_text, device, family):
    """Build the joint (image + caption text) inputs the full VLM expects.

    Branches by VLM family because the three architectures have very
    different conventions for combining image + text into a single forward:

      lfm2_vl   -- AutoProcessor with apply_chat_template; passes
                   `do_image_splitting=False` to keep one fixed-shape image.
      qwen3_5   -- AutoProcessor with apply_chat_template; standard HF
                   image+text join (no LFM-specific kwargs).
      internvl  -- ships an AutoTokenizer + custom image preprocessing.
                   We build pixel_values with the canonical InternVL
                   448x448 + ImageNet-normalize transform and tokenize the
                   prompt with the `<image>\\n{caption}` convention.
    """
    if family == 'internvl':
        # processor is actually an AutoTokenizer here.
        tokenizer = processor
        prompt = f"<image>\n{caption_text}" if caption_text else "<image>"
        tokens = tokenizer(prompt, return_tensors="pt")
        pixel_values = _internvl_image_transform(pil_image).unsqueeze(0)
        out = {
            'pixel_values': pixel_values,
            'input_ids':    tokens['input_ids'],
            'attention_mask': tokens.get('attention_mask'),
        }
        return {k: v.to(device) if hasattr(v, 'to') else v
                for k, v in out.items() if v is not None}

    # lfm2_vl + qwen3_5: both use AutoProcessor with chat templates.
    content = [{"type": "image"}]
    if caption_text:
        content.append({"type": "text", "text": caption_text})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    proc_kwargs = {
        'images': pil_image,
        'text':   text,
        'return_tensors': 'pt',
    }
    if family == 'lfm2_vl':
        proc_kwargs['do_image_splitting'] = False
    inputs = processor(**proc_kwargs)
    return {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}


def extract_per_layer_features(vlm, processor, video_ids, video_dir,
                               mapping_df, num_frames, pool, device,
                               captions=None, family='lfm2_vl'):
    """Return dict {layer_uid: (N_videos, D_layer) np.ndarray}.

    Forwards through the FULL VLM (vision_tower -> projector -> LLM) so that
    hooks fire on every encoder block AND every language-model block. Uses
    the model's chat template with image+caption content so the LLM sees
    real text alongside the image. Per-video features are produced by
    sampling `num_frames` frames uniformly, forwarding each, and averaging
    the per-layer pooled features across frames (group averaging).

    captions: optional {video_id: caption_str}. If absent the chat input is
              image-only (image-token-scaffolding text only).
    """
    hookable = _enumerate_hookable_layers(vlm)
    captures = {uid: None for uid, _ in hookable}

    def _make_hook(uid):
        def _hook(_mod, _inp, out):
            # Unwrap HF ModelOutput-style returns.
            if hasattr(out, 'last_hidden_state'):
                out = out.last_hidden_state
            elif hasattr(out, 'hidden_states') and out.hidden_states is not None:
                out = out.hidden_states[-1]
            # Pull a tensor out of tuples/lists if possible.
            if isinstance(out, (tuple, list)):
                out = next((x for x in out if torch.is_tensor(x)), None)
            # Anything non-tensor is dropped -- some modules return None
            # (e.g. dropouts in eval), dicts, or other custom containers.
            captures[uid] = out if torch.is_tensor(out) else None
        return _hook

    handles = [m.register_forward_hook(_make_hook(uid)) for uid, m in hookable]

    per_layer = {uid: [] for uid, _ in hookable}
    vlm.eval()
    try:
        with torch.no_grad():
            for vid in tqdm(video_ids, desc="VLM forward (all layers)"):
                fname = mapping_df.loc[vid, "video_name"]
                if fname.endswith(".mp4"): fname = fname[:-4]
                path = f"{video_dir}/{fname}.mp4"
                frames = decode_frames(path, num_frames=num_frames)

                cap_text = captions.get(int(vid), "") if captions else ""
                frame_pooled = {uid: [] for uid, _ in hookable}
                for fr in frames:
                    inputs = _build_chat_inputs(processor, fr, cap_text, device, family)
                    _ = vlm(**inputs)            # populates captures
                    for uid in captures:
                        cap = captures[uid]
                        if cap is None:
                            continue
                        pooled = _pool_tokens(cap, pool).detach().cpu().float()
                        frame_pooled[uid].append(pooled)
                        captures[uid] = None     # clear so empty hooks stay None next pass
                for uid in frame_pooled:
                    if not frame_pooled[uid]:
                        continue
                    stacked = torch.cat(frame_pooled[uid], dim=0)
                    per_layer[uid].append(stacked.mean(dim=0).numpy())
    finally:
        for h in handles:
            h.remove()

    out = {}
    dropped_shape = 0
    for uid, vecs in per_layer.items():
        if len(vecs) != len(video_ids):
            continue
        shapes = {v.shape for v in vecs}
        if len(shapes) != 1:
            dropped_shape += 1
            continue
        out[uid] = np.stack(vecs, axis=0)
    if dropped_shape:
        print(f"[extract] dropped {dropped_shape} layers with variable feature shape across videos")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()
    DATA_DIR = args.data_dir.rstrip("/")

    test_rsm_path    = args.test_rsm_path    or "/home/kgarci18/code/similarity-judgments-finetuning/data/interim/similarity/sim_judg_test_rsm.csv"
    test_counts_path = args.test_counts_path or "/home/kgarci18/code/similarity-judgments-finetuning/data/interim/similarity/test_df_counts.csv"
    captions_path    = args.captions_path    or "/home/kgarci18/code/similarity-judgments-finetuning/data/raw/utils/captions.csv"
    mapping_path = f"{DATA_DIR}/raw/utils/video_mapping.csv"
    video_dir    = f"{DATA_DIR}/raw/videos"

    print(f"=== VLM behavioral RSA: {args.model_name} ===")
    print(f"  device     : {args.device}")
    print(f"  num_frames : {args.num_frames}")
    print(f"  pool       : {args.pool}")
    print(f"  distance   : {args.distance}")

    print("\n[1/4] Loading VLM via deepjuice...")
    adapter, _preprocess = get_deepjuice_model(args.model_name)
    adapter = adapter.to(args.device).eval()
    for p in adapter.parameters(): p.requires_grad_(False)

    # We need the full processor (chat template + tokenizer) for the LLM
    # forward path, not just the image-side preprocess. Pull it from the
    # registry's hf_repo so we don't depend on the adapter exposing it.
    from deepjuice.model_zoo.model_code.vlm_models.loaders import VLM_REGISTRY
    from transformers import AutoProcessor
    hf_repo = VLM_REGISTRY[args.model_name]['hf_repo']
    processor = AutoProcessor.from_pretrained(hf_repo)

    vlm = adapter.vlm                # the full HF model: vision + projector + LLM
    vlm = vlm.to(args.device).eval()
    print(f"  family       : {adapter.family}")
    print(f"  vision_tower : {type(adapter.vision_tower).__name__}")
    print(f"  projector    : {type(adapter.projector).__name__ if adapter.projector else 'None (fused)'}")
    inner = vlm.model if hasattr(vlm, 'model') else vlm
    lm = getattr(inner, 'language_model', None) or getattr(vlm, 'language_model', None)
    if lm is not None:
        n_lm_layers = len(getattr(lm, 'layers', []))
        print(f"  language_model: {type(lm).__name__}  ({n_lm_layers} layers)")

    print("\n[2/4] Loading human test RSM + captions...")
    test_ids, human_sim, counts = load_human_test(test_rsm_path, test_counts_path)
    mapping_df = pd.read_csv(mapping_path, index_col=0)
    captions = load_captions(captions_path, mapping_df, test_ids)
    print(f"  test videos : {len(test_ids)}")
    print(f"  pairs obs   : {int((counts[~np.eye(50, dtype=bool)] > 0).sum())} / 2450")
    print(f"  captions    : {len(captions)} loaded from {captions_path}")
    sample_id = test_ids[0]
    print(f"  example     : id={sample_id} \"{captions[sample_id][:80]}...\"")

    print(f"\n[3/4] Extracting per-layer features on 50 test videos "
          f"(num_frames={args.num_frames}, group-avg over frames) "
          f"-- vision_tower + projector + LLM...")
    feats = extract_per_layer_features(
        vlm, processor, test_ids, video_dir, mapping_df,
        num_frames=args.num_frames, pool=args.pool, device=args.device,
        captions=captions, family=adapter.family,
    )
    print(f"  layers captured: {len(feats)}")

    print(f"\n[4/4] Scoring each layer vs human RSM (distance={args.distance})...")
    tri = np.triu_indices(50, k=1)
    mask = counts[tri] > 0
    h_flat = human_sim[tri][mask]

    rows = []
    best_uid, best_rho, best_rsm = None, -np.inf, None
    for uid, fmap in tqdm(feats.items(), desc="Scoring layers"):
        rsm = 1.0 - pairwise_distances(fmap, metric=args.distance)
        m_flat = rsm[tri][mask]
        rho, p = spearmanr(h_flat, m_flat)
        rows.append({
            "layer_uid":     uid,
            "model_uid":     args.model_name,
            "test_spearman": float(rho),
            "test_R2":       float(rho) ** 2,
            "test_pvalue":   float(p),
            "n_obs_pairs":   int(mask.sum()),
            "embed_dim":     int(fmap.shape[1]),
            "num_frames":    args.num_frames,
            "pool":          args.pool,
            "distance":      args.distance,
            "ft_set":        "pretrained",
            "ft_approach":   "none",
            "date_executed": datetime.now().strftime("%Y%m%d-%H%M%S"),
        })
        if not np.isnan(rho) and rho > best_rho:
            best_rho, best_uid, best_rsm = rho, uid, rsm

    # With ~500-2000 layers, dumping every line is unreadable. Show the
    # best 10 + best per top-level family so you can see the curve at a
    # glance. The full per-layer table goes to the CSV.
    df_show = pd.DataFrame(rows).set_index('layer_uid')
    print("\n  --- top-10 layers by test_R² ---")
    top10 = df_show.sort_values('test_R2', ascending=False).head(10)
    for uid, row in top10.iterrows():
        print(f"    {uid[:60]:60s}  ρ={row['test_spearman']: .4f}  "
              f"R²={row['test_R2']:.4f}  p={row['test_pvalue']:.2e}")
    print(f"\n  total layers scored: {len(df_show)}")

    out_dir = Path(f"{DATA_DIR}/results/rsa")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"test_vlm_rsa_model-{args.model_name}.csv"
    pd.DataFrame(rows).set_index('layer_uid').to_csv(out_csv)
    print(f"\n💾 Saved per-layer → {out_csv}")

    if best_rsm is not None:
        rsm_csv = out_dir / f"test_vlm_rsa_model-{args.model_name}_model_sim.csv"
        pd.DataFrame(best_rsm, index=test_ids, columns=test_ids).to_csv(rsm_csv)
        print(f"💾 Saved best-layer RSM ({best_uid}, ρ={best_rho:.4f}) → {rsm_csv}")

    print("\n✅ done")


if __name__ == "__main__":
    main()
