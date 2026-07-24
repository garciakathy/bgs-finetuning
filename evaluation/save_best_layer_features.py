#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Save the (N, D) feature matrix at a single FeatureExtractor layer.

Sibling of `test_rsa_jepa.py`: identical model-loading + dataloader + extractor,
but instead of computing RSA, it scans each batch of feature maps for a target
layer UID, saves that layer's full (N_videos, D) numpy array, and exits.

Usage examples
--------------
# 1) Best base (pretrained) layer for vjepa2.1-vitb-dist-384 with the
#    linear_dense extra readout — uid as it appears in the per-layer CSV:
python scripts/save_best_layer_features.py \\
    --data_dir $DATA_DIR \\
    --raw_dir  $DATA_DIR/similarity-judgements/raw \\
    --interim_dir $DATA_DIR/similarity-judgements/interim \\
    --mode pretrained \\
    --model_name vjepa2.1-vitb-dist-384 \\
    --extra linear_dense \\
    --target_layer LayerNorm-5-35

# 2) Best finetuned layer (linear_dense / scratch checkpoint):
python scripts/save_best_layer_features.py \\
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

`tag` mirrors test_rsa_jepa.py's filename conventions:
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
from sklearn.metrics import pairwise_distances
from scipy.stats import spearmanr

from deepjuice.extraction import FeatureExtractor
from deepjuice.reduction import get_feature_map_srps

# test_rsa_vjepa lives beside this file; finetune_vjepa_similarity lives in the
# sibling finetuning/ directory. Put both on sys.path so either import resolves
# regardless of the working directory the script is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, os.pardir, 'finetuning'))
from test_rsa_vjepa import (  # noqa: E402
    MODEL_REGISTRY, CLIP_DURATION, H_RES, W_RES,
    _bootstrap_dirs,
    _flatten_mask,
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
                   help="Model tag (must be in test_rsa_jepa.py's MODEL_REGISTRY "
                        "for pretrained, or finetune_jepa_similarity.py's "
                        "registry for finetuned).")

    p.add_argument('--target_layer', type=str, default=None,
                   help="FeatureExtractor layer UID to save (e.g. 'LayerNorm-5-35'). "
                        "Mutually exclusive with --auto_best.")
    p.add_argument('--auto_best', action='store_true',
                   help="Score every layer against the human RSM (Spearman ρ "
                        "with SRP, mirroring test_rsa_jepa.py per-layer logic) "
                        "and save the argmax layer's features. Wall-clock ~the "
                        "same as --target_layer since the forward pass dominates.")
    p.add_argument('--distance', choices=['correlation', 'cosine'], default='correlation',
                   help="Distance metric for per-layer RSMs in --auto_best mode "
                        "(default: correlation, matches test_rsa_jepa.py default).")

    # Pretrained-only: optional readout wrapper (one extra at a time)
    p.add_argument('--extra', type=str, default=None,
                   choices=['hier_concat', 'k400_probe',
                            'attn_k400', 'attn_ssv2', 'attn_diving48', 'attn_ek100',
                            'linear_dense'],
                   help="Pretrained-only: wrap encoder with this extra readout "
                        "before extraction (mirrors test_rsa_jepa.py --extras).")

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
# Build the model exactly as test_rsa_jepa.py would for this configuration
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


def _save_auto_best(model, dataloader, video_ids,
                    human_flat_masked, tri, mask_obs,
                    out_npy, out_meta, out_scores_csv,
                    memory_limit, input_shape, distance='correlation'):
    """Run extractor over all layers, score each via Spearman ρ (with SRP) vs.
    the human RSM, then save the argmax layer's raw (no-SRP) features.
    Mirrors test_rsa_jepa.py's `_extract_and_score` selection logic.
    """
    extractor = FeatureExtractor(
        model, dataloader, memory_limit=memory_limit, initial_report=True,
        flatten=True, progress=True, exclude_oversize=True,
        input_shape=input_shape, device=device,
    )

    cached     = {}  # fmap_uid -> raw fmap_np (kept so we can save the winner)
    cached_srp = {}  # fmap_uid -> SRP'd fmap_np (also saved)
    scores     = {}  # fmap_uid -> (rho_srp, p_srp, rho_no, p_no)

    print(f"Auto-best: scoring every layer (distance={distance})...")
    for feature_maps in tqdm(extractor, desc='Extractor Batch'):
        for fmap_uid, fmap in tqdm(feature_maps.items(),
                                   desc='Model Layer', leave=False):
            fmap_np  = fmap.cpu().numpy()
            fmap_srp = get_feature_map_srps(fmap, device=device).cpu().numpy()

            no_rsm  = 1 - pairwise_distances(fmap_np,  metric=distance)
            srp_rsm = 1 - pairwise_distances(fmap_srp, metric=distance)
            no_flat  = no_rsm[tri][mask_obs]
            srp_flat = srp_rsm[tri][mask_obs]

            r_srp, p_srp = spearmanr(human_flat_masked, srp_flat)
            r_no,  p_no  = spearmanr(human_flat_masked, no_flat)
            scores[fmap_uid]  = (float(r_srp), float(p_srp),
                                 float(r_no),  float(p_no))
            cached[fmap_uid]     = fmap_np
            cached_srp[fmap_uid] = fmap_srp

    if not scores:
        raise SystemExit("[ERROR] auto_best: no layers were scored.")

    # Argmax over Spearman-with-SRP (matches test_rsa_jepa.py paper protocol).
    def _key(uid):
        r = scores[uid][0]
        return r if not np.isnan(r) else -np.inf
    best_uid = max(scores, key=_key)
    r_srp, p_srp, r_no, p_no = scores[best_uid]
    print(f"\n[auto_best] best layer: {best_uid}")
    print(f"            ρ (SRP)    = {r_srp:.4f}   R² = {r_srp**2:.4f}   p = {p_srp:.2e}")
    print(f"            ρ (no SRP) = {r_no:.4f}   R² = {r_no**2:.4f}   p = {p_no:.2e}")

    # Save winner's RAW (no-SRP) features and SRP'd features (the latter is
    # what test_rsa_jepa.py's "Spearman Correlation" column actually used to
    # rank the layer).
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    fmap_np  = cached[best_uid]
    fmap_srp = cached_srp[best_uid]
    np.save(out_npy, fmap_np)
    srp_npy = out_npy.replace('.npy', '_srp.npy')
    np.save(srp_npy, fmap_srp)
    pd.DataFrame({
        'row_index': np.arange(len(video_ids)),
        'video_id':  video_ids,
    }).to_csv(out_meta, index=False)

    # Persist per-layer scoring for transparency.
    df = pd.DataFrame.from_dict(
        {u: {'spearman_srp': s[0], 'pvalue_srp': s[1],
             'spearman_no_srp': s[2], 'pvalue_no_srp': s[3],
             'R2_srp': s[0] ** 2, 'R2_no_srp': s[2] ** 2}
         for u, s in scores.items()},
        orient='index',
    )
    df.index.name = 'layer_uid'
    df.sort_values('spearman_srp', ascending=False, inplace=True)
    df.to_csv(out_scores_csv)

    print(f"[OK] Saved raw features   → {out_npy}")
    print(f"      shape = {fmap_np.shape}  dtype = {fmap_np.dtype}")
    print(f"[OK] Saved SRP features   → {srp_npy}")
    print(f"      shape = {fmap_srp.shape}  dtype = {fmap_srp.dtype}")
    print(f"[OK] Saved video order    → {out_meta}")
    print(f"[OK] Saved layer scores   → {out_scores_csv}")
    return best_uid, fmap_np


def _resolve_human_rsm(args, video_ids, split):
    """Aligned (h_flat, tri, mask) for an arbitrary `video_ids` ordering. Used
    by both pretrained and finetuned modes since both now share the cv2-based
    cache loader and provide explicit `video_ids`."""
    if split == 'test':
        rsm_path    = os.path.join(args.data_dir, 'interim/similarity/sim_judg_test_rsm.csv')
        counts_path = os.path.join(args.data_dir, 'interim/similarity/test_df_counts.csv')
        ids_in_rsm, h_sim, h_cnt = _load_test_human(rsm_path, counts_path)
    else:
        sim_dir = os.path.join(args.data_dir, 'interim/similarity')
        rsm_path = os.path.join(sim_dir, 'sim_judg_train_rsm.csv')
        # The train counts file is named 'count_df_train.csv' in the data tree
        # (the test side uses 'test_df_counts.csv' -- inconsistent), so accept
        # either spelling rather than assume one.
        counts_path = next(
            (p for p in (os.path.join(sim_dir, 'count_df_train.csv'),
                         os.path.join(sim_dir, 'train_df_counts.csv'))
             if os.path.isfile(p)), None)
        if counts_path is None:
            raise SystemExit(
                f"No train counts CSV found in {sim_dir} "
                f"(looked for count_df_train.csv, train_df_counts.csv).")
        h_sim = pd.read_csv(rsm_path).values.astype(np.float32)
        h_cnt = pd.read_csv(counts_path).values
        if h_cnt.shape[0] != h_sim.shape[0]:
            # Counts saved as full 250x250; slice using video_ids.
            h_cnt = h_cnt[np.ix_(video_ids, video_ids)]
        ids_in_rsm = video_ids

    # Reorder to match dataloader (video_ids) order.
    pos = {vid: i for i, vid in enumerate(ids_in_rsm)}
    perm = [pos[v] for v in video_ids]
    h_sim = h_sim[np.ix_(perm, perm)]
    h_cnt = h_cnt[np.ix_(perm, perm)]
    return _flatten_mask(h_sim, h_cnt)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _read_split_video_ids(split_csv, data_dir):
    """Video ids for a split. train.csv / test.csv may carry an 'index' column
    (ids directly) or a 'video_name' column (mapped through video_mapping.csv).
    Mirrors finetune_vjepa_mpnet._load_vid_ids so both agree on the same split.
    """
    df = pd.read_csv(split_csv)
    if 'index' in df.columns:
        return sorted(df['index'].astype(int).tolist())
    if 'video_name' in df.columns:
        for mp in (os.path.join(data_dir, 'raw/utils/video_mapping.csv'),
                   os.path.join(data_dir, 'raw/utils/video_mapping.csv')):
            if not os.path.isfile(mp):
                continue
            m = pd.read_csv(mp)
            if {'index', 'video_name'} <= set(m.columns):
                name_to_id = dict(zip(m['video_name'], m['index'].astype(int)))
            else:  # id sits in the unnamed first column
                m = pd.read_csv(mp, index_col=0)
                name_to_id = {v: int(i) for i, v in m['video_name'].items()}
            return sorted(int(name_to_id[n]) for n in df['video_name'])
        raise SystemExit(f"No video_mapping.csv under {data_dir} to map "
                         f"video_name -> id for {split_csv}.")
    raise SystemExit(f"{split_csv} has neither an 'index' nor a 'video_name' "
                     f"column; found columns = {list(df.columns)}")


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

    if bool(args.target_layer) == bool(args.auto_best):
        raise SystemExit("Pass exactly one of --target_layer <UID> or --auto_best.")

    out_dir = args.output_dir or os.path.join(args.data_dir, 'results/features/best_layer')

    # Both modes use the cv2-decoded build_video_cache loader (avoids the pyav
    # "Failed initializing scaling graph" decode failures seen with the
    # pytorchvideo pipeline). Pretrained matches test_rsa_jepa.py's 8-frame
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
        video_ids = _read_split_video_ids(train_csv, args.data_dir)

    # ---------------------------------------------------------------- model
    if args.mode == 'pretrained':
        if args.checkpoint or args.readout:
            print("[warn] --checkpoint / --readout ignored in pretrained mode.")
        model, cfg, uid_for_filename = _build_pretrained(args.model_name, args.extra)
        n_frames    = CLIP_DURATION       # 8 — matches test_rsa_jepa.py layer UIDs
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
        n_frames    = 16                  # matches training preprocessing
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
    if args.target_layer:
        safe_layer = args.target_layer.replace('/', '_').replace(' ', '_')
        out_npy  = os.path.join(out_dir, f"features_{tag}_{safe_layer}.npy")
        out_meta = os.path.join(out_dir, f"features_{tag}_{safe_layer}.meta.csv")
        _save_target_layer(
            model, dl, video_ids, args.target_layer,
            out_npy, out_meta, args.memory_limit, input_shape,
        )
    else:
        h_flat, tri, mask = _resolve_human_rsm(args, video_ids, args.split)
        out_npy        = os.path.join(out_dir, f"features_{tag}_autoBest.npy")
        out_meta       = os.path.join(out_dir, f"features_{tag}_autoBest.meta.csv")
        out_scores_csv = os.path.join(out_dir, f"features_{tag}_autoBest.layer_scores.csv")
        _save_auto_best(
            model, dl, video_ids, h_flat, tri, mask,
            out_npy, out_meta, out_scores_csv,
            args.memory_limit, input_shape, distance=args.distance,
        )

    print(f"\nDone. {datetime.now().strftime('%Y%m%d-%H%M%S')}")
