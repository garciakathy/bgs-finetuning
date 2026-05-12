#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Save the (N, D) feature matrix at a single FeatureExtractor layer.

Sibling of `test_rsa_vjepa.py`: identical model-loading + dataloader + extractor,
but instead of computing RSA, it scans each batch of feature maps for a target
layer UID, saves that layer's full (N_videos, D) numpy array, and exits.

Usage examples
--------------
# 1) Best base (pretrained) layer for vjepa2.1-vitb-dist-384 with the
#    linear_dense extra readout — uid as it appears in the per-layer CSV:
python encoding/save_best_layer_features.py \\
    --data_dir $DATA_DIR \\
    --raw_dir  $DATA_DIR/similarity-judgements/raw \\
    --interim_dir $DATA_DIR/similarity-judgements/interim \\
    --mode pretrained \\
    --model_name vjepa2.1-vitb-dist-384 \\
    --extra linear_dense \\
    --target_layer LayerNorm-5-35

# 2) Best finetuned layer (linear_dense / scratch checkpoint):
python encoding/save_best_layer_features.py \\
    --data_dir $DATA_DIR \\
    --raw_dir  $DATA_DIR/similarity-judgements/raw \\
    --interim_dir $DATA_DIR/similarity-judgements/interim \\
    --mode finetuned \\
    --model_name vjepa2.1-vitb-dist \\
    --checkpoint $DATA_DIR/interim/VideoSimilarityFinetuning/\\
model-vjepa2.1-vitb-dist_linear_dense_scratch_joint/best_model.pt \\
    --readout linear_dense --probe_init scratch \\
    --target_layer LayerNorm-2-3

Output (default --output_dir = {data_dir}/results/features/best_layer/):
  features_{tag}_{target_layer}.npy    — (N_videos, D) feature array
  features_{tag}_{target_layer}.meta.csv — video_id order matching axis 0

`tag` mirrors test_rsa_vjepa.py's filename conventions:
  pretrained:  {model_name}                 e.g. vjepa2.1-vitb-dist-384
  pretrained+extra: {model_name}-{extra}    e.g. vjepa2.1-vitb-dist-384-linear_dense
  finetuned:   ft_{model_name}_{readout}_{probe_init}[_{ablation_tag}]
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from deepjuice.extraction import FeatureExtractor
from deepjuice.reduction import get_feature_map_srps

# Reuse test_rsa_vjepa.py helpers (model registry, loaders, wrappers, etc.)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'evaluation'))
from test_rsa_vjepa import (  # noqa: E402
    MODEL_REGISTRY, CLIP_DURATION, H_RES, W_RES,
    _bootstrap_dirs,
    VJEPA21HierConcatPooled, VJEPAWithProbe, VJEPAWithMetaAttnProbe,
    VJEPAWithLinearDense,
    _build_k400_probe, _build_meta_attn_probe,
    _load_finetuned_model, _load_test_human,
)
from deepjuice.model_zoo.options import get_deepjuice_model

load_dotenv()

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Save (N, D) features at one FeatureExtractor layer."
    )

    p.add_argument('--data_dir', type=str, required=True)
    p.add_argument('--raw_dir', type=str, required=True)
    p.add_argument('--interim_dir', type=str, required=True)
    p.add_argument('--checkpoints_dir', type=str, default=None)

    p.add_argument('--mode', choices=['pretrained', 'finetuned'], required=True,
                   help="'pretrained' loads via DeepJuice registry; "
                        "'finetuned' rebuilds JEPATripletModel + loads checkpoint.")

    p.add_argument('--model_name', type=str, required=True,
                   help="Model tag (must be in test_rsa_vjepa.py's MODEL_REGISTRY "
                        "for pretrained, or finetune_vjepa_similarity.py's "
                        "registry for finetuned).")

    p.add_argument('--target_layer', type=str, default=None,
                   help="FeatureExtractor layer UID to save (e.g. 'LayerNorm-5-35'). "
                        "Required unless --list_layers is set.")
    p.add_argument('--list_layers', action='store_true',
                   help="Skip saving features. Run the extractor over the full "
                        "dataloader, write a CSV of every (uid, shape) pair to "
                        "{output_dir}/{tag}_layers.csv, and exit. Use this to "
                        "disambiguate UIDs that repeat across submodules.")

    # Pretrained-only: optional readout wrapper (one extra at a time)
    p.add_argument('--extra', type=str, default=None,
                   choices=['hier_concat', 'k400_probe',
                            'attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100',
                            'linear_dense'],
                   help="Pretrained-only: wrap encoder with this extra readout "
                        "before extraction (mirrors test_rsa_vjepa.py --extras).")

    # Finetuned-only
    p.add_argument('--checkpoint', type=str, default=None)
    p.add_argument('--readout', type=str, default=None,
                   choices=['attn_probe', 'linear_dense', 'hier_concat'])
    p.add_argument('--probe_init', type=str, default='scratch')
    p.add_argument('--ablation_tag', type=str, default=None)

    p.add_argument('--split', choices=['test', 'train'], default='test',
                   help="Which video split to extract over (default: 50-video test).")

    p.add_argument('--output_dir', type=str, default=None,
                   help="Default: {data_dir}/results/features/best_layer/")
    p.add_argument('--memory_limit', type=str, default='25GB')

    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Build the model exactly as test_rsa_vjepa.py would for this configuration
# ---------------------------------------------------------------------------

def _build_pretrained(model_name, extra):
    if model_name not in MODEL_REGISTRY:
        raise SystemExit(
            f"Unknown pretrained model '{model_name}'. "
            f"Available: {sorted(MODEL_REGISTRY)}"
        )
    cfg = MODEL_REGISTRY[model_name]
    print(f"Loading V-JEPA via DeepJuice: {cfg['deepjuice_uid']}")
    jepa, _ = get_deepjuice_model(cfg['deepjuice_uid'])
    jepa.to(device).eval(); jepa.requires_grad_(False)

    if extra is None:
        return jepa, cfg, model_name

    if extra not in cfg['supports_extras']:
        raise SystemExit(
            f"Extra '{extra}' not supported by {model_name}. "
            f"Supports: {cfg['supports_extras']}"
        )

    if extra == 'hier_concat':
        wrapper = VJEPA21HierConcatPooled(jepa).to(device).eval()
    elif extra == 'k400_probe':
        probe = _build_k400_probe(device)
        wrapper = VJEPAWithProbe(jepa, probe).to(device).eval()
    elif extra in ('attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100'):
        probe_init = extra.split('_', 1)[1]
        probe = _build_meta_attn_probe(probe_init, cfg['embed_dim'], device)
        wrapper = VJEPAWithMetaAttnProbe(jepa, probe).to(device).eval()
    elif extra == 'linear_dense':
        wrapper = VJEPAWithLinearDense(jepa, cfg['embed_dim'], out_dim=128).to(device).eval()
    else:
        raise ValueError(f"Unknown extra {extra!r}")

    return wrapper, cfg, f"{model_name}-{extra}"


# ---------------------------------------------------------------------------
# Run extractor; bail on first match
# ---------------------------------------------------------------------------

def _list_layers(model, dataloader, out_csv, memory_limit, input_shape):
    """Iterate the full extractor and dump (uid, shape, n_dup) for every layer.

    Writes a CSV sorted by extractor iteration order. Use this to confirm
    which submodule a given UID actually points to, and to spot duplicate
    UID names across the encoder vs. readout head.
    """
    extractor = FeatureExtractor(
        model, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=input_shape, device=device,
    )

    rows = []
    print("Listing extractor layers (full pass, dropping tensors as we go)...")
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        for fmap_uid in list(feature_maps.keys()):
            fmap = feature_maps.pop(fmap_uid)  # drop ref so it can be freed
            shape = tuple(fmap.shape)
            rows.append({'order': len(rows), 'uid': fmap_uid,
                         'rows': shape[0],
                         'flat_dim': int(np.prod(shape[1:])) if len(shape) > 1 else 0,
                         'shape': str(shape)})
            del fmap
        del feature_maps
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df['n_with_same_uid'] = df.groupby('uid')['uid'].transform('size')
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)

    dup = df[df['n_with_same_uid'] > 1]
    print(f"\n[OK] Wrote {len(df)} layers → {out_csv}")
    if len(dup):
        print(f"[!]  {dup['uid'].nunique()} UID strings repeat across submodules:")
        for u, sub in dup.groupby('uid'):
            shapes = sub['shape'].unique().tolist()
            print(f"     {u!r}: {len(sub)}× {shapes}")
    else:
        print("[OK] All UIDs are unique.")
    return df


def _save_target_layer(model, dataloader, video_ids, target_layer,
                       out_npy, out_meta, memory_limit, input_shape):
    extractor = FeatureExtractor(
        model, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=input_shape, device=device,
    )

    print(f"Scanning extractor layers for target_layer = {target_layer!r}")
    seen = []
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        for fmap_uid, fmap in feature_maps.items():
            seen.append(fmap_uid)
            if fmap_uid == target_layer:
                fmap_np  = fmap.cpu().numpy()
                fmap_srp = get_feature_map_srps(fmap, device=device).cpu().numpy()
                os.makedirs(os.path.dirname(out_npy), exist_ok=True)
                np.save(out_npy, fmap_np)
                srp_npy = out_npy.replace('.npy', '_srp.npy')
                np.save(srp_npy, fmap_srp)
                pd.DataFrame({
                    'row_index': np.arange(len(video_ids)),
                    'video_id':  video_ids,
                }).to_csv(out_meta, index=False)
                print(f"\n[OK] Saved raw features → {out_npy}")
                print(f"      shape = {fmap_np.shape}  dtype = {fmap_np.dtype}")
                print(f"[OK] Saved SRP features → {srp_npy}")
                print(f"      shape = {fmap_srp.shape}  dtype = {fmap_srp.dtype}")
                print(f"[OK] Saved video order  → {out_meta}")
                return fmap_np

    # Not found: dump what we did see so the user can pick a valid uid.
    print(f"\n[ERROR] target_layer {target_layer!r} not found in extractor.")
    print("Layers seen (first 30):")
    for u in seen[:30]:
        print(f"  {u}")
    if len(seen) > 30:
        print(f"  ... ({len(seen) - 30} more)")
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = _parse_args()
    _bootstrap_dirs(args)

    print(f"[device] torch.cuda.is_available() = {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[device] using GPU: {torch.cuda.get_device_name(0)} "
              f"(count={torch.cuda.device_count()})")
    else:
        print("[device] CUDA not visible — falling back to CPU.")
    print(f"[device] resolved device = {device}")

    out_dir = args.output_dir or os.path.join(args.data_dir, 'results/features/best_layer')

    # Both modes use the cv2-decoded build_video_cache loader (avoids the pyav
    # "Failed initializing scaling graph" decode failures seen with the
    # pytorchvideo pipeline). Pretrained matches test_rsa_vjepa.py's 8-frame
    # input by passing n_frames=CLIP_DURATION; finetuned uses 16 to match
    # training-time preprocessing.
    from finetune_vjepa_similarity import (  # noqa: E402
        VideoIdDataset, build_video_cache,
    )
    from torch.utils.data import DataLoader

    # ---------------------------------------------------------------- ids
    if args.split == 'test':
        test_rsm_path    = os.path.join(args.data_dir, 'interim/similarity/sim_judg_test_rsm.csv')
        test_counts_path = os.path.join(args.data_dir, 'interim/similarity/test_df_counts.csv')
        video_ids, _, _ = _load_test_human(test_rsm_path, test_counts_path)
    else:
        train_csv = os.path.join(args.data_dir, 'raw/utils/train.csv')
        video_ids = sorted(pd.read_csv(train_csv)['index'].astype(int).tolist())

    # ---------------------------------------------------------------- model
    if args.mode == 'pretrained':
        if args.checkpoint or args.readout:
            print("[warn] --checkpoint / --readout ignored in pretrained mode.")
        model, cfg, uid_for_filename = _build_pretrained(args.model_name, args.extra)
        n_frames    = CLIP_DURATION       # 8 — matches test_rsa_vjepa.py layer UIDs
        batch_size  = cfg['batch_size']
        # Pretrained models expect ImageNet-normalized inputs; build_video_cache
        # outputs unnormalized [0, 1]. Normalize in-place after caching.
        normalize_cache = True
        input_shape = (n_frames, 3, H_RES, W_RES)
        tag = uid_for_filename

    else:  # finetuned
        if not args.checkpoint or not args.readout:
            raise SystemExit("--checkpoint and --readout are required for --mode finetuned.")
        model = _load_finetuned_model(
            args.model_name, args.checkpoint, args.readout, args.probe_init,
        )
        # Use build_video_cache's default (currently 8 frames) to stay in lockstep
        # with run_jepa_finetuned_per_layer / master_ft sweep. Overriding here
        # produces different activations (1568 vs 784 tokens) -> different scores.
        from inspect import signature
        n_frames    = signature(build_video_cache).parameters['n_frames'].default
        batch_size  = 4
        # JEPATripletModel.forward() handles normalization internally.
        normalize_cache = False
        input_shape = (n_frames, 3, H_RES, W_RES)
        tag = f"ft_{args.model_name}_{args.readout}_{args.probe_init}"
        if args.ablation_tag:
            tag = f"{tag}_{args.ablation_tag}"

    # ---------------------------------------------------------- dataloader
    mapping_path = os.path.join(args.data_dir, 'raw/utils/video_mapping.csv')
    video_dir    = os.path.join(args.data_dir, 'raw/videos')
    build_video_cache(video_ids, video_dir, mapping_path, n_frames=n_frames)

    if normalize_cache:
        from finetune_vjepa_similarity import _VIDEO_CACHE  # noqa: E402
        # mean/std broadcast over (C, T, H, W) — shape (3, 1, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        for k in list(_VIDEO_CACHE.keys()):
            _VIDEO_CACHE[k] = ((_VIDEO_CACHE[k] - mean) / std).contiguous()
        print('💾 Cache normalized to ImageNet stats (pretrained mode).')

    dl = DataLoader(VideoIdDataset(video_ids), batch_size=batch_size,
                    shuffle=False, num_workers=0)

    # ---------------------------------------------------------- extraction
    if args.list_layers:
        out_csv = os.path.join(out_dir, f"{tag}_layers.csv")
        _list_layers(model, dl, out_csv, args.memory_limit, input_shape)
    else:
        if not args.target_layer:
            raise SystemExit("--target_layer is required (or pass --list_layers).")
        safe_layer = args.target_layer.replace('/', '_').replace(' ', '_')
        out_npy  = os.path.join(out_dir, f"features_{tag}_{safe_layer}.npy")
        out_meta = os.path.join(out_dir, f"features_{tag}_{safe_layer}.meta.csv")
        _save_target_layer(
            model, dl, video_ids, args.target_layer,
            out_npy, out_meta, args.memory_limit, input_shape,
        )

    print(f"\nDone. {datetime.now().strftime('%Y%m%d-%H%M%S')}")
