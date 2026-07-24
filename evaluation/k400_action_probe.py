#!/usr/bin/env python3
"""Kinetics-400 linear-probe retention eval for V-JEPA 2.1 ViT-B.

Answers: does behavior-guided finetuning (aligning to human similarity
judgments) destroy general action recognition?

WHY THIS IS NOT eval_k400.py
----------------------------
The TimeSformer K400 eval was training-free: that backbone ships with a trained
K400 classification head, so we merged LoRA into the encoder and read off
accuracy. V-JEPA 2 is self-supervised and has NO K400 head, and our checkpoints
carry a 128-d *similarity* readout, not a classifier. K400 accuracy for V-JEPA
is therefore always measured with a probe trained on K400.

So this is the UCF101 linear-probe protocol (evaluation/ucf101_action_probe.py)
run on K400. Uncertainty comes from probe-training seeds, not test-set sampling,
so we report mean +/- std over 3 seeds -- NOT the Wilson/McNemar path in
k400_stats.py, which was specific to the deterministic head-reuse case.

PROTOCOL (mirrors ucf101_action_probe.py so the number is comparable to Table 1)
  * frozen backbone, ImageNet norm, mean-pool of last_hidden_state -> 768-d
  * 16 frames @ 256x256 @ 4 fps, deterministic centre clip
  * nn.Linear(768 -> 400), AdamW lr=1e-3 wd=1e-2, bs=1024, 30 epochs, CE

The ONLY difference between the base and hybrid runs is the backbone: identical
probe architecture, identical K400 train subset, identical seeds, and -- because
the probe step intersects the successfully-decoded clips across variants -- an
identical clip set.

USAGE
  # 1. manifests (login node; needs the video dirs to exist)
  python evaluation/k400_action_probe.py --build_manifest \
      --k400_dir /home/kgarci18/data/data/sim-judg/finetuning/k400/data \
      --out_dir  $DATA_DIR/interim/K400

  # 2. features, one GPU job per variant
  python evaluation/k400_action_probe.py --extract --variant base   ...
  python evaluation/k400_action_probe.py --extract --variant hybrid --checkpoint .../best_model.pt

  # 3. probes over seeds, both variants at once (cheap, cached features)
  python evaluation/k400_action_probe.py --probe --seeds 0 1 2 ...
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from decord import VideoReader, cpu
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'finetuning'))

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# DeepJuice registry uid per model tag (matches ucf101_action_probe.py:522).
MODEL_UID_MAP = {
    'vjepa2.1-vitb-dist': 'jepa_vjepa2_1_vitb_dist_384',
    'vjepa2.1-vitl-dist': 'jepa_vjepa2_1_vitl_dist_384',
    'vjepa2-vitl-k710':   'jepa_vjepa2_vitl16_k710_256',
    'vjepa1-vitl-k400':   'jepa_vjepa1_vitl16_k400',
}


def _amp_dtype():
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    except Exception:
        return torch.float16


AMP_DTYPE = _amp_dtype()


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------

def _clip_id(youtube_id, t0, t1):
    """CVDF on-disk naming: {youtube_id}_{start:06d}_{end:06d}."""
    return f"{youtube_id}_{int(t0):06d}_{int(t1):06d}"


def build_manifest(k400_dir, out_dir):
    """Join annotations to the clips that actually landed on disk.

    The CVDF mirror always has some attrition (dead YouTube links at scrape
    time), so annotations are the superset -- we keep only rows with a file.
    The label index is built from the *annotation* label set, not from what
    survived, so it is stable at 400 classes regardless of which shards of the
    train split were downloaded.
    """
    k400_dir = Path(k400_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ann_dir = k400_dir / 'annotations'
    splits = {'train': k400_dir / 'train', 'val': k400_dir / 'val'}

    val_ann = pd.read_csv(ann_dir / 'val.csv')
    all_labels = sorted(val_ann['label'].unique())
    if len(all_labels) != 400:
        print(f"[build] [warn] val.csv has {len(all_labels)} labels, expected 400")
    label2idx = {lbl: i for i, lbl in enumerate(all_labels)}

    written = {}
    for split, vid_dir in splits.items():
        ann_csv = ann_dir / f'{split}.csv'
        if not ann_csv.is_file():
            print(f"[build] [skip] no annotations for {split}: {ann_csv}")
            continue
        if not vid_dir.is_dir():
            print(f"[build] [skip] no video dir for {split}: {vid_dir}")
            continue

        on_disk = {p.stem: str(p) for p in vid_dir.glob('*.mp4')}
        ann = pd.read_csv(ann_csv)
        ann['clip_id'] = [_clip_id(y, a, b) for y, a, b
                          in zip(ann['youtube_id'], ann['time_start'], ann['time_end'])]
        ann['filepath'] = ann['clip_id'].map(on_disk)

        n_ann = len(ann)
        df = ann.dropna(subset=['filepath']).copy()
        # Unknown labels would silently become NaN -> a corrupt label_idx column.
        unknown = set(df['label']) - set(label2idx)
        if unknown:
            raise SystemExit(f"[build] {split}: {len(unknown)} labels absent from the "
                             f"val label index, e.g. {sorted(unknown)[:5]}")
        df['label_idx'] = df['label'].map(label2idx).astype(int)
        df = df[['clip_id', 'filepath', 'label', 'label_idx']].sort_values('clip_id')

        out_csv = out_dir / f'k400_{split}_manifest.csv'
        df.to_csv(out_csv, index=False)
        written[split] = (out_csv, len(df))

        per_class = df.groupby('label_idx').size()
        print(f"[build] {split}: {len(df)}/{n_ann} annotated clips found on disk "
              f"({len(on_disk)} mp4s in dir)")
        print(f"[build]   classes covered {per_class.size}/400, "
              f"clips/class min={per_class.min()} max={per_class.max()} "
              f"mean={per_class.mean():.1f}")
        print(f"[build]   -> {out_csv}")

    label_json = out_dir / 'k400_label_index.json'
    with open(label_json, 'w') as f:
        json.dump(label2idx, f, indent=2)
    print(f"[build] label index ({len(label2idx)} classes) -> {label_json}")

    if 'train' not in written:
        print("[build] [warn] no train manifest -- the probe needs one. Run "
              "evaluation/download_k400_train_subset.sh first.")


# ---------------------------------------------------------------------------
# Decoding -- byte-identical to ucf101_action_probe._decode_video
# ---------------------------------------------------------------------------

def _decode_video(path, n_frames=16, size=(256, 256), target_fps=4.0):
    """Deterministic centre clip at target_fps. No RNG anywhere in this path,
    so base and hybrid provably see the same frames for a given clip."""
    tfm = transforms.Compose([transforms.Resize(size), transforms.ToTensor()])
    vr = VideoReader(str(path), ctx=cpu(0))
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
        f = f.asnumpy() if hasattr(f, 'asnumpy') else f.cpu().numpy()
        frames.append(tfm(Image.fromarray(f)))
    return torch.stack(frames).permute(1, 0, 2, 3).contiguous()   # (C, T, H, W)


class _K400Dataset(Dataset):
    """Yields (clip, label, index, ok). `ok=False` marks an undecodable file so
    the caller can drop it from BOTH variants rather than scoring a zero clip."""

    def __init__(self, manifest_csv, n_frames=16, size=(256, 256), target_fps=4.0):
        self.df = pd.read_csv(manifest_csv).reset_index(drop=True)
        self.n_frames = n_frames
        self.size = size
        self.target_fps = target_fps

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            x = _decode_video(row['filepath'], n_frames=self.n_frames,
                              size=self.size, target_fps=self.target_fps)
            ok = True
        except Exception:
            x = torch.zeros(3, self.n_frames, *self.size)
            ok = False
        return x, int(row['label_idx']), idx, ok


# ---------------------------------------------------------------------------
# Backbones -- both emit mean-pooled last_hidden_state (768-d)
# ---------------------------------------------------------------------------

class _PretrainedEncoderMeanPool(nn.Module):
    """Raw V-JEPA encoder, ImageNet norm, mean-pool tokens. (B, embed_dim)."""

    def __init__(self, deepjuice_uid):
        super().__init__()
        from deepjuice.model_zoo.options import get_deepjuice_model
        backbone, _ = get_deepjuice_model(deepjuice_uid)
        if hasattr(backbone, 'predictor'):
            del backbone.predictor
        self.backbone = backbone
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / (self.std + 1e-8)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            z = self.backbone(x)
            if hasattr(z, 'last_hidden_state'):
                z = z.last_hidden_state
            return z.mean(dim=1) if z.dim() == 3 else z


class _FinetunedEncoderOnly(nn.Module):
    """LoRA-adapted backbone with the 128-d similarity head stripped, so the
    output is the same 768-d mean-pool as the baseline. Comparing the baseline
    against the 128-d head instead would measure architecture, not retention."""

    def __init__(self, jtm):
        super().__init__()
        self.jtm = jtm

    def forward(self, x):
        x = (x - self.jtm._mean) / (self.jtm._std + 1e-8)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            z = self.jtm.backbone(x)
            if hasattr(z, 'last_hidden_state'):
                z = z.last_hidden_state
            return z.mean(dim=1) if z.dim() == 3 else z


def _load_finetuned(model_name, checkpoint_path, readout, probe_init):
    from finetune_vjepa_similarity import JEPATripletModel
    model = JEPATripletModel(model_name=model_name, readout=readout,
                             probe_init=probe_init, probe_frozen=True).to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k[len('module.'):] if k.startswith('module.') else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # A LoRA checkpoint legitimately omits frozen base weights, but if the LoRA
    # tensors themselves failed to land we would silently evaluate the baseline
    # twice and report a fake 100% retention.
    n_lora = sum(1 for k in state if 'lora_' in k)
    if n_lora == 0:
        raise SystemExit(f"[load] {checkpoint_path} contains no lora_* tensors -- "
                         f"this is not a LoRA finetune checkpoint.")
    lora_missing = [k for k in missing if 'lora_' in k]
    if lora_missing:
        raise SystemExit(f"[load] {len(lora_missing)} lora_* keys missing after load, "
                         f"e.g. {lora_missing[:3]}")
    print(f"  loaded: {n_lora} lora tensors | missing={len(missing)} "
          f"unexpected={len(unexpected)}")
    return model


def _build_model(variant, args):
    if variant == 'base':
        print(f"=== {args.model_name} BASE (raw pretrained) ===")
        return _PretrainedEncoderMeanPool(MODEL_UID_MAP[args.model_name]).to(device).eval()
    if not args.checkpoint:
        raise SystemExit(f"--checkpoint required for variant={variant}")
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    print(f"=== {args.model_name} {variant.upper()} ===\n  checkpoint: {args.checkpoint}")
    base = _load_finetuned(args.model_name, args.checkpoint,
                           args.readout, args.probe_init)
    return _FinetunedEncoderOnly(base).to(device).eval()


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract(model, manifest_csv, args, tag):
    ds = _K400Dataset(manifest_csv, n_frames=args.n_frames,
                      size=(args.crop_size, args.crop_size),
                      target_fps=args.target_fps)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    feats, labels, oks = [], [], []
    for x, y, _, ok in tqdm(loader, desc=f'extract [{tag}]'):
        z = model(x.to(device, non_blocking=True))
        feats.append(z.float().cpu().numpy())
        labels.append(y.numpy())
        oks.append(ok.numpy())
    X = np.concatenate(feats).astype(np.float32)
    Y = np.concatenate(labels).astype(np.int64)
    OK = np.concatenate(oks).astype(bool)
    n_bad = int((~OK).sum())
    if n_bad:
        print(f"  [warn] {n_bad}/{len(OK)} clips failed to decode in {tag}")
    return X, Y, OK, ds.df['clip_id'].to_numpy()


def run_extract(args):
    model = _build_model(args.variant, args)
    feat_dir = Path(args.feature_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)

    for split, manifest in (('train', args.train_manifest), ('val', args.val_manifest)):
        out_npz = feat_dir / f'{args.variant}_{split}.npz'
        if out_npz.exists() and not args.overwrite:
            print(f"[skip] {out_npz} exists (use --overwrite to redo)")
            continue
        X, Y, OK, ids = _extract(model, manifest, args, f'{args.variant}-{split}')
        np.savez(out_npz, X=X, Y=Y, OK=OK, clip_id=ids)
        print(f"[ok] {split}: X={X.shape} -> {out_npz}")


# ---------------------------------------------------------------------------
# Linear probe -- same optimiser/schedule as ucf101_action_probe
# ---------------------------------------------------------------------------

def _probe_once(Xtr, ytr, Xte, yte, n_classes, epochs, lr, wd, bs, seed):
    """Returns (metrics, best-epoch predictions).

    Records BOTH the best-epoch and final-epoch accuracy. Best-epoch is what
    ucf101_action_probe reports, so it is what keeps this comparable to Table 1
    -- but it selects on the test set, so final-epoch is logged alongside it as
    the leak-free number.

    The returned per-clip predictions are snapshotted at the BEST epoch, so that
    recomputing accuracy from the per-clip files (which is what
    k400_probe_stats.py does) reproduces the headline top1_best exactly. Saving
    final-epoch predictions next to a best-epoch headline would make the summary
    and the per-clip logs disagree by a few tenths with no way to tell which was
    authoritative.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)

    head = nn.Linear(Xtr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)

    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr)
    Xte_t = torch.tensor(Xte); yte_t = torch.tensor(yte)

    def _eval():
        head.eval()
        top1s, top5s, preds = [], [], []
        with torch.no_grad():
            for i in range(0, len(Xte_t), 1024):
                logits = head(Xte_t[i:i + 1024].to(device))
                yb = yte_t[i:i + 1024].to(device)
                t5 = logits.topk(5, dim=1).indices
                preds.append(t5[:, 0].cpu())
                top1s.append((t5[:, 0] == yb).cpu())
                top5s.append((t5 == yb[:, None]).any(dim=1).cpu())
        return (torch.cat(preds).numpy(),
                torch.cat(top1s).numpy(),
                torch.cat(top5s).numpy())

    best_top1, best_top5, best_ep, best_pred = -1.0, -1.0, -1, None
    for ep in range(epochs):
        head.train()
        idx = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(Xtr_t), bs):
            j = idx[i:i + bs]
            loss = F.cross_entropy(head(Xtr_t[j].to(device)), ytr_t[j].to(device))
            opt.zero_grad(); loss.backward(); opt.step()

        pred, c1, c5 = _eval()
        a1, a5 = c1.mean() * 100.0, c5.mean() * 100.0
        if a1 > best_top1:
            best_top1, best_top5, best_ep = a1, a5, ep
            best_pred = (pred, c1, c5)

    metrics = {'top1_best': best_top1, 'top5_best': best_top5,
               'best_epoch': best_ep + 1,
               'top1_final': a1, 'top5_final': a5, 'epochs': epochs}
    print(f"    seed {seed}: top1 best {best_top1:.2f}% (ep {best_ep+1}) | "
          f"final {a1:.2f}%  top5 final {a5:.2f}%")
    return metrics, best_pred


def _load_feats(feat_dir, variant, split):
    p = Path(feat_dir) / f'{variant}_{split}.npz'
    if not p.exists():
        raise SystemExit(f"missing features: {p}\nRun --extract --variant {variant} first.")
    d = np.load(p, allow_pickle=True)
    return d['X'], d['Y'], d['OK'], d['clip_id']


def run_probe(args):
    variants = args.variants
    per_clip_dir = Path(args.per_clip_dir)
    per_clip_dir.mkdir(parents=True, exist_ok=True)

    with open(args.label_index) as f:
        label2idx = json.load(f)
    idx2label = {v: k for k, v in label2idx.items()}
    n_classes = len(label2idx)

    # Intersect the decodable clips across variants so every variant is scored
    # on exactly the same clip set -- otherwise a decode failure on one backbone
    # alone would shift its denominator.
    keep = {}
    for split in ('train', 'val'):
        ids_ref, ok_all = None, None
        for v in variants:
            _, _, OK, ids = _load_feats(args.feature_dir, v, split)
            if ids_ref is None:
                ids_ref, ok_all = ids, OK.copy()
            else:
                if not np.array_equal(ids, ids_ref):
                    raise SystemExit(f"clip_id order differs between variants for {split} "
                                     f"-- features were built from different manifests.")
                ok_all &= OK
        keep[split] = ok_all
        print(f"[probe] {split}: {ok_all.sum()}/{len(ok_all)} clips usable across "
              f"{len(variants)} variant(s)")

    rows = []
    for v in variants:
        Xtr, ytr, _, _ = _load_feats(args.feature_dir, v, 'train')
        Xte, yte, _, te_ids = _load_feats(args.feature_dir, v, 'val')
        Xtr, ytr = Xtr[keep['train']], ytr[keep['train']]
        Xte, yte, te_ids = Xte[keep['val']], yte[keep['val']], te_ids[keep['val']]
        print(f"\n[probe] variant={v}  train={Xtr.shape}  val={Xte.shape}")

        for seed in args.seeds:
            m, (pred, c1, c5) = _probe_once(
                Xtr, ytr, Xte, yte, n_classes,
                epochs=args.probe_epochs, lr=args.probe_lr, wd=args.probe_wd,
                bs=args.probe_bs, seed=seed)

            pc = pd.DataFrame({
                'clip_id': te_ids,
                'true_idx': yte,
                'true_label': [idx2label[int(i)] for i in yte],
                'pred_idx': pred,
                'pred_label': [idx2label[int(i)] for i in pred],
                'correct_top1': c1.astype(int),
                'correct_top5': c5.astype(int),
            })
            pc_path = per_clip_dir / f'{v}_seed{seed}.csv'
            pc.to_csv(pc_path, index=False)

            rows.append({'model_uid': args.model_name, 'variant': v, 'seed': seed,
                         'n_train': len(ytr), 'n_val': len(yte), 'n_classes': n_classes,
                         'feat_dim': int(Xtr.shape[1]),
                         'checkpoint': args.checkpoint_map.get(v, ''),
                         'per_clip': str(pc_path),
                         'n_frames': args.n_frames, 'crop': args.crop_size,
                         'fps': args.target_fps, **m})

    df = pd.DataFrame(rows)
    df['date_executed'] = datetime.now().strftime('%Y%m%d-%H%M%S')
    Path(os.path.dirname(args.out_csv)).mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\n[OK] per-seed summary -> {args.out_csv}")
    print(df[['variant', 'seed', 'top1_best', 'top5_best',
              'top1_final', 'top5_final']].to_string(index=False))


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_argument_group('mode')
    mode.add_argument('--build_manifest', action='store_true')
    mode.add_argument('--extract', action='store_true')
    mode.add_argument('--probe', action='store_true')

    ap.add_argument('--k400_dir', type=str, default=None)
    ap.add_argument('--out_dir', type=str, default=None)
    ap.add_argument('--train_manifest', type=str, default=None)
    ap.add_argument('--val_manifest', type=str, default=None)
    ap.add_argument('--label_index', type=str, default=None)

    ap.add_argument('--feature_dir', type=str, default=None)
    ap.add_argument('--per_clip_dir', type=str, default=None,
                    help='Shared by --probe and k400_probe_stats.py. Keep it one '
                         'value: eval writing results/per_clip while stats read '
                         'results/k400/per_clip has bitten this project before.')
    ap.add_argument('--out_csv', type=str, default=None)

    ap.add_argument('--variant', type=str, default='base',
                    help='Which backbone to extract (--extract).')
    ap.add_argument('--variants', type=str, nargs='+', default=['base', 'hybrid'],
                    help='Which backbones to probe (--probe).')
    ap.add_argument('--checkpoint', type=str, default=None)
    ap.add_argument('--hybrid_checkpoint', type=str, default='',
                    help='Recorded in the summary CSV for provenance.')
    ap.add_argument('--model_name', type=str, default='vjepa2.1-vitb-dist',
                    choices=list(MODEL_UID_MAP))
    ap.add_argument('--readout', type=str, default='linear_dense',
                    choices=['attn_probe', 'linear_dense', 'hier_concat'])
    ap.add_argument('--probe_init', type=str, default='scratch')

    ap.add_argument('--n_frames', type=int, default=16)
    ap.add_argument('--crop_size', type=int, default=256)
    ap.add_argument('--target_fps', type=float, default=4.0)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--overwrite', action='store_true')

    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--probe_epochs', type=int, default=30)
    ap.add_argument('--probe_lr', type=float, default=1e-3)
    ap.add_argument('--probe_wd', type=float, default=1e-2)
    ap.add_argument('--probe_bs', type=int, default=1024)

    args = ap.parse_args()

    if args.build_manifest:
        if not args.k400_dir or not args.out_dir:
            raise SystemExit('--k400_dir and --out_dir required with --build_manifest')
        build_manifest(args.k400_dir, args.out_dir)
        return

    if args.extract:
        for req in ('train_manifest', 'val_manifest', 'feature_dir'):
            if not getattr(args, req):
                raise SystemExit(f'--{req} required with --extract')
        print(f"[device] cuda={torch.cuda.is_available()} resolved={device}")
        print(f"[preproc] {args.n_frames}f @ {args.crop_size}^2 @ {args.target_fps}fps")
        run_extract(args)
        return

    if args.probe:
        for req in ('feature_dir', 'per_clip_dir', 'out_csv', 'label_index'):
            if not getattr(args, req):
                raise SystemExit(f'--{req} required with --probe')
        args.checkpoint_map = {'hybrid': args.hybrid_checkpoint, 'base': ''}
        run_probe(args)
        return

    raise SystemExit('pick a mode: --build_manifest | --extract | --probe')


if __name__ == '__main__':
    main()
