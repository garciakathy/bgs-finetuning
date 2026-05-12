#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""UCF101 action-recognition linear-probe sanity check for V-JEPA 2.1 ViT-B.

Tests whether a V-JEPA encoder (pretrained baseline OR finetuned on social
similarity triplets) retains its action-recognition ability after finetuning.
Mirrors the Colab cell that did the same thing for TimeSformer:

    1. Build a manifest CSV per split (filepath, label, label_idx).
    2. Forward all videos through the (frozen) V-JEPA encoder → 1 vector/video.
    3. Train a linear head on train features, evaluate top-1 on test features.

What's compared:
  * V-JEPA 2.1 ViT-B PRETRAINED  — raw encoder, mean-pool of last_hidden_state
  * V-JEPA 2.1 ViT-B FINETUNED   — your best_model.pt
       - 'head' mode: trained 128-d projection head (what triplet loss optimized)
       - 'encoder' mode: LoRA-adapted backbone, mean-pool, head stripped
       - 'both' mode: both rows in the output CSV

Preprocessing matches V-JEPA 2.1 ViT-B pretrain config:
  * 16 frames @ 256x256 @ 4 fps (Meta pretrain_2_1.yaml)
  * ImageNet normalization (mean/std applied internally for FT, here for baseline)

Pre-flight (on login node, ONCE — fiftyone needs internet):
    conda activate sifmri
    python evaluation/ucf101_action_probe.py --build_manifest \\
        --ucf_root $DATA_DIR/raw/UCF101 \\
        --out_dir  $DATA_DIR/interim/UCF101

That writes:
    $DATA_DIR/interim/UCF101/ucf101_train_manifest.csv
    $DATA_DIR/interim/UCF101/ucf101_test_manifest.csv
    $DATA_DIR/interim/UCF101/ucf101_label_index.json

Compute-node usage (after manifest exists):
    python evaluation/ucf101_action_probe.py \\
        --train_manifest $DATA_DIR/interim/UCF101/ucf101_train_manifest.csv \\
        --test_manifest  $DATA_DIR/interim/UCF101/ucf101_test_manifest.csv \\
        --vitb_checkpoint $DATA_DIR/interim/VideoSimilarityFinetuning/.../best_model.pt \\
        --vitb_eval_mode both \\
        --out_csv $DATA_DIR/results/ucf101/ucf101_top1.csv

Output:
    {out_csv} — one row per (model_uid, variant) with top-1 accuracy
        columns: model_uid, variant, top1_acc, n_train, n_test, n_classes,
                 checkpoint, ablation_tag, n_frames, crop, fps, date_executed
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
from finetune_vjepa_similarity import JEPATripletModel  # noqa: E402
from deepjuice.model_zoo.options import get_deepjuice_model  # noqa: E402

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def _amp_dtype():
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    except Exception:
        return torch.float16


AMP_DTYPE = _amp_dtype()


# ---------------------------------------------------------------------------
# Manifest building (login-node only — needs internet for fiftyone)
# ---------------------------------------------------------------------------

def build_manifest(ucf_root, out_dir):
    """Use fiftyone to download UCF101 and write per-split manifests.

    fiftyone caches into ~/.fiftyone/zoo/ucf101 by default. Pass --ucf_root to
    redirect (sets FIFTYONE_DATASET_ZOO_DIR). Compute-node runs of this script
    do NOT call this function — they consume the manifests written here.

    NOTE: fiftyone's UCF101 downloader is unreliable (corrupted RAR archive
    served via the upstream mirror). If this fails with a `BadRarFile` error,
    use --build_manifest_from_dir instead, after downloading UCF101 manually:

        wget https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
        unrar x UCF101.rar
        wget https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip
        unzip UCF101TrainTestSplits-RecognitionTask.zip
        python evaluation/ucf101_action_probe.py --build_manifest_from_dir \\
            --ucf_videos_dir /path/to/UCF-101 \\
            --ucf_splits_dir /path/to/ucfTrainTestlist \\
            --out_dir $DATA_DIR/interim/UCF101
    """
    if ucf_root:
        os.environ['FIFTYONE_DATASET_ZOO_DIR'] = ucf_root
    import fiftyone.zoo as foz

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build] downloading UCF101 splits via fiftyone (cache: "
          f"{ucf_root or '~/.fiftyone'})...")
    ds_train = foz.load_zoo_dataset("ucf101", split="train")
    ds_test  = foz.load_zoo_dataset("ucf101", split="test")

    def _to_df(ds):
        rows = [{'filepath': s.filepath, 'label': s.ground_truth.label}
                for s in ds]
        return pd.DataFrame(rows).dropna()

    train_df = _to_df(ds_train)
    test_df  = _to_df(ds_test)

    all_labels = sorted(set(train_df['label']) | set(test_df['label']))
    label2idx = {lbl: i for i, lbl in enumerate(all_labels)}
    train_df['label_idx'] = train_df['label'].map(label2idx)
    test_df['label_idx']  = test_df['label'].map(label2idx)

    train_csv = out_dir / 'ucf101_train_manifest.csv'
    test_csv  = out_dir / 'ucf101_test_manifest.csv'
    label_json = out_dir / 'ucf101_label_index.json'
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    with open(label_json, 'w') as f:
        json.dump(label2idx, f, indent=2)

    print(f"[build] {len(train_df)} train, {len(test_df)} test, "
          f"{len(all_labels)} classes")
    print(f"[build]   train manifest → {train_csv}")
    print(f"[build]   test manifest  → {test_csv}")
    print(f"[build]   label index    → {label_json}")


def build_manifest_from_dir(videos_dir, splits_dir, out_dir):
    """Build manifests from a manually-downloaded UCF101 directory tree.

    Expects:
      videos_dir/<ClassName>/v_<ClassName>_g<group>_c<clip>.avi
      splits_dir/trainlist01.txt   ← lines like "ApplyEyeMakeup/v_ApplyEyeMakeup_g08_c01.avi 1"
      splits_dir/testlist01.txt    ← lines like "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi"
      splits_dir/classInd.txt      ← lines like "1 ApplyEyeMakeup"

    Use this when fiftyone's downloader is broken (the official RAR mirror is
    flaky). After unrar / unzip on the login node:

        wget https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
        unrar x UCF101.rar
        wget https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip
        unzip UCF101TrainTestSplits-RecognitionTask.zip

    then point this function at the resulting UCF-101/ and ucfTrainTestlist/ dirs.
    """
    videos_dir = Path(videos_dir).resolve()
    splits_dir = Path(splits_dir).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not videos_dir.is_dir():
        raise SystemExit(f"--ucf_videos_dir not found: {videos_dir}")
    if not splits_dir.is_dir():
        raise SystemExit(f"--ucf_splits_dir not found: {splits_dir}")

    train_list = splits_dir / 'trainlist01.txt'
    test_list  = splits_dir / 'testlist01.txt'
    class_ind  = splits_dir / 'classInd.txt'
    for f in (train_list, test_list, class_ind):
        if not f.is_file():
            raise SystemExit(f"required split file missing: {f}")

    # classInd.txt: "<idx> <label>" per line, idx is 1-based
    label2idx = {}
    with open(class_ind) as fp:
        for line in fp:
            line = line.strip()
            if not line: continue
            idx_str, lbl = line.split(maxsplit=1)
            label2idx[lbl] = int(idx_str) - 1   # 0-based for sklearn/torch
    n_classes = len(label2idx)
    print(f"[build] {n_classes} classes from {class_ind}")

    def _parse_split(list_file, has_idx):
        rows = []
        missing = 0
        with open(list_file) as fp:
            for line in fp:
                line = line.strip()
                if not line: continue
                # train: "ApplyEyeMakeup/v_ApplyEyeMakeup_g08_c01.avi 1"
                # test:  "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi"
                parts = line.split()
                rel = parts[0]
                label = rel.split('/')[0]
                fp_full = videos_dir / rel
                if not fp_full.is_file():
                    missing += 1
                    continue
                rows.append({
                    'filepath':  str(fp_full),
                    'label':     label,
                    'label_idx': label2idx[label],
                })
        if missing:
            print(f"[build] [warn] {missing} videos in {list_file.name} "
                  f"missing on disk under {videos_dir}")
        return pd.DataFrame(rows)

    train_df = _parse_split(train_list, has_idx=True)
    test_df  = _parse_split(test_list,  has_idx=False)
    print(f"[build] resolved {len(train_df)} train + {len(test_df)} test videos")

    train_csv = out_dir / 'ucf101_train_manifest.csv'
    test_csv  = out_dir / 'ucf101_test_manifest.csv'
    label_json = out_dir / 'ucf101_label_index.json'
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    with open(label_json, 'w') as fp:
        json.dump(label2idx, fp, indent=2)

    print(f"[build]   train manifest → {train_csv}")
    print(f"[build]   test manifest  → {test_csv}")
    print(f"[build]   label index    → {label_json}")


# ---------------------------------------------------------------------------
# Video decoding at V-JEPA 2.1 pretrain spec (16f @ 256² @ 4 fps)
# Same logic as finetune_vjepa_similarity.build_video_cache.
# ---------------------------------------------------------------------------

def _decode_video(path, n_frames=64, size=(256, 256), target_fps=4.0):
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
    # (C, T, H, W) — orientation matches build_video_cache + JEPATripletModel.forward
    return torch.stack(frames).permute(1, 0, 2, 3).contiguous()


class _UCFDataset(Dataset):
    def __init__(self, manifest_csv, n_frames=16, size=(256, 256), target_fps=4.0):
        self.df = pd.read_csv(manifest_csv).reset_index(drop=True)
        self.n_frames = n_frames
        self.size = size
        self.target_fps = target_fps

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = _decode_video(row['filepath'],
                          n_frames=self.n_frames,
                          size=self.size,
                          target_fps=self.target_fps)
        y = int(row['label_idx'])
        return x, y


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------

class _PretrainedEncoderMeanPool(nn.Module):
    """Raw V-JEPA encoder + ImageNet norm + mean-pool tokens.
    Output: (B, embed_dim)."""
    def __init__(self, deepjuice_uid):
        super().__init__()
        backbone, _ = get_deepjuice_model(deepjuice_uid)
        self.backbone = backbone
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1))

    def forward(self, x):
        # x: (B, C, T, H, W) in [0, 1]
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        x = (x - self.mean) / (self.std + 1e-8)
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
            z = self.backbone(x)
            if hasattr(z, 'last_hidden_state'):
                z = z.last_hidden_state
            return z.mean(dim=1) if z.dim() == 3 else z


class _FinetunedEncoderOnly(nn.Module):
    """Wraps a finetuned JEPATripletModel to expose the LoRA-adapted backbone
    only (head stripped). Same operation as _PretrainedEncoderMeanPool but on
    LoRA-adapted weights. Output: (B, embed_dim)."""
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
    model = JEPATripletModel(
        model_name=model_name, readout=readout,
        probe_init=probe_init, probe_frozen=True,
    ).to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k[len('module.'):] if k.startswith('module.') else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  loaded: missing={len(missing)} unexpected={len(unexpected)}")
    return model


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract(model, loader, label_tag):
    feats, labels = [], []
    for x, y in tqdm(loader, desc=f'extract [{label_tag}]'):
        x = x.to(device, non_blocking=True)
        z = model(x)
        feats.append(z.float().cpu().numpy())
        labels.append(y.numpy())
    X = np.concatenate(feats, axis=0)
    Y = np.concatenate(labels, axis=0)
    return X, Y


# ---------------------------------------------------------------------------
# Linear probe (matches the Colab style: AdamW + CE on frozen features)
# ---------------------------------------------------------------------------

def _train_linear_probe(Xtr, ytr, Xte, yte, n_classes,
                        epochs=30, lr=1e-3, wd=1e-2, bs=1024, seed=42):
    torch.manual_seed(seed)
    D = Xtr.shape[1]
    head = nn.Linear(D, n_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.long)

    best_acc, best_ep = 0.0, -1
    for ep in range(epochs):
        head.train()
        idx = torch.randperm(len(Xtr_t))
        for i in range(0, len(Xtr_t), bs):
            j = idx[i:i + bs]
            xb = Xtr_t[j].to(device)
            yb = ytr_t[j].to(device)
            logits = head(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()

        head.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xte_t), 1024):
                logits = head(Xte_t[i:i + 1024].to(device))
                preds.append(logits.argmax(1).cpu())
            pred = torch.cat(preds, dim=0)
            acc = (pred == yte_t).float().mean().item() * 100.0
        if acc > best_acc:
            best_acc, best_ep = acc, ep

    print(f"  linear probe best top-1: {best_acc:.2f}% @ epoch {best_ep+1}/{epochs}")
    return best_acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    # Manifest builder modes (run on login node, write CSVs the compute job consumes)
    ap.add_argument('--build_manifest', action='store_true',
                    help="Download UCF101 via fiftyone and write per-split "
                         "manifests. Run ONCE on login node. NOTE: fiftyone's "
                         "UCF101 mirror is unreliable; if you hit BadRarFile, "
                         "use --build_manifest_from_dir instead.")
    ap.add_argument('--ucf_root', type=str, default=None,
                    help='UCF101 cache dir for fiftyone (FIFTYONE_DATASET_ZOO_DIR). '
                         'Default: ~/.fiftyone/zoo')

    ap.add_argument('--build_manifest_from_dir', action='store_true',
                    help="Build manifests from a manually-downloaded UCF101 tree. "
                         "Use with --ucf_videos_dir + --ucf_splits_dir.")
    ap.add_argument('--ucf_videos_dir', type=str, default=None,
                    help="Path to the unrar'd UCF-101/ directory containing "
                         "<ClassName>/v_<ClassName>_g<group>_c<clip>.avi files.")
    ap.add_argument('--ucf_splits_dir', type=str, default=None,
                    help="Path to the unzip'd ucfTrainTestlist/ directory "
                         "containing trainlist01.txt, testlist01.txt, classInd.txt.")

    ap.add_argument('--out_dir', type=str, default=None,
                    help='Where to write the manifest CSVs (manifest-builder modes).')

    # Compute-node args
    ap.add_argument('--train_manifest', type=str, default=None)
    ap.add_argument('--test_manifest',  type=str, default=None)
    ap.add_argument('--out_csv', type=str, default=None,
                    help='Where to write the summary CSV.')

    ap.add_argument('--model_name', type=str, default='vjepa2.1-vitb-dist',
                    choices=['vjepa2.1-vitb-dist', 'vjepa2.1-vitl-dist',
                             'vjepa2-vitl-k710', 'vjepa1-vitl-k400'],
                    help='V-JEPA model tag (matches finetune_vjepa_similarity.py).')

    # Finetuned-checkpoint mode
    ap.add_argument('--vitb_checkpoint', type=str, default=None,
                    help='Optional best_model.pt for the finetuned variant.')
    ap.add_argument('--vitb_readout', type=str, default='linear_dense',
                    choices=['attn_probe', 'linear_dense', 'hier_concat'])
    ap.add_argument('--vitb_probe_init', type=str, default='scratch')
    ap.add_argument('--vitb_eval_mode', choices=['head', 'encoder', 'both'],
                    default='head',
                    help="Which output to evaluate on the FT checkpoint. "
                         "'head' = trained 128-d projection; "
                         "'encoder' = LoRA-adapted backbone mean-pooled (head stripped); "
                         "'both' = adds two rows.")
    ap.add_argument('--ablation_tag', type=str, default='',
                    help='Tag stored in the FT row (and in the output CSV name).')

    # Preprocessing
    ap.add_argument('--n_frames', type=int, default=16)
    ap.add_argument('--crop_size', type=int, default=256)
    ap.add_argument('--target_fps', type=float, default=4.0)

    # Probe / loaders
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--num_workers', type=int, default=2)
    ap.add_argument('--probe_epochs', type=int, default=30)
    ap.add_argument('--probe_lr', type=float, default=1e-3)
    ap.add_argument('--probe_wd', type=float, default=1e-2)
    ap.add_argument('--probe_bs', type=int, default=1024)
    ap.add_argument('--probe_seed', type=int, default=42)

    # Run baseline / FT independently (skip pretrained if you only want FT, etc.)
    ap.add_argument('--skip_baseline', action='store_true',
                    help="Don't run the pretrained baseline (FT only).")

    args = ap.parse_args()

    # --- Manifest builder branch ------------------------------------------
    if args.build_manifest:
        if not args.out_dir:
            raise SystemExit("--out_dir required with --build_manifest")
        build_manifest(args.ucf_root, args.out_dir)
        return

    if args.build_manifest_from_dir:
        if not args.ucf_videos_dir or not args.ucf_splits_dir or not args.out_dir:
            raise SystemExit("--ucf_videos_dir, --ucf_splits_dir, --out_dir all "
                             "required with --build_manifest_from_dir")
        build_manifest_from_dir(args.ucf_videos_dir, args.ucf_splits_dir, args.out_dir)
        return

    # --- Compute branch ----------------------------------------------------
    if not args.train_manifest or not args.test_manifest or not args.out_csv:
        raise SystemExit("--train_manifest, --test_manifest, --out_csv all required "
                         "(or use --build_manifest mode).")

    print(f"[device] cuda={torch.cuda.is_available()}  resolved={device}")
    if torch.cuda.is_available():
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[preproc] {args.n_frames}f @ {args.crop_size}² @ {args.target_fps}fps")

    # Build dataloaders
    train_ds = _UCFDataset(args.train_manifest,
                           n_frames=args.n_frames,
                           size=(args.crop_size, args.crop_size),
                           target_fps=args.target_fps)
    test_ds  = _UCFDataset(args.test_manifest,
                           n_frames=args.n_frames,
                           size=(args.crop_size, args.crop_size),
                           target_fps=args.target_fps)
    n_classes = int(max(train_ds.df['label_idx'].max(),
                        test_ds.df['label_idx'].max()) + 1)
    print(f"[data] train={len(train_ds)}  test={len(test_ds)}  classes={n_classes}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # Model UID lookup (DeepJuice registry)
    model_uid_map = {
        'vjepa2.1-vitb-dist': 'jepa_vjepa2_1_vitb_dist_384',
        'vjepa2.1-vitl-dist': 'jepa_vjepa2_1_vitl_dist_384',
        'vjepa2-vitl-k710':   'jepa_vjepa2_vitl16_k710_256',
        'vjepa1-vitl-k400':   'jepa_vjepa1_vitl16_k400',
    }

    rows = []

    # --- 1. Pretrained baseline -------------------------------------------
    if not args.skip_baseline:
        print(f"\n=== {args.model_name} (pretrained baseline) ===")
        pre_model = _PretrainedEncoderMeanPool(model_uid_map[args.model_name]).to(device).eval()
        Xtr, ytr = _extract(pre_model, train_loader, 'pretrain-train')
        Xte, yte = _extract(pre_model, test_loader,  'pretrain-test')
        print(f"  shapes: Xtr={Xtr.shape}, Xte={Xte.shape}")
        acc = _train_linear_probe(Xtr, ytr, Xte, yte, n_classes,
                                  epochs=args.probe_epochs, lr=args.probe_lr,
                                  wd=args.probe_wd, bs=args.probe_bs,
                                  seed=args.probe_seed)
        rows.append({'model_uid': args.model_name, 'variant': 'baseline',
                     'top1_acc': acc, 'n_train': len(ytr), 'n_test': len(yte),
                     'n_classes': n_classes,
                     'feat_dim': int(Xtr.shape[1]),
                     'checkpoint': '', 'ablation_tag': '',
                     'n_frames': args.n_frames, 'crop': args.crop_size,
                     'fps': args.target_fps})
        del pre_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- 2. Finetuned variants --------------------------------------------
    if args.vitb_checkpoint and os.path.exists(args.vitb_checkpoint):
        run_modes = []
        if args.vitb_eval_mode in ('head', 'both'):
            run_modes.append(('finetuned',         False, 'head'))
        if args.vitb_eval_mode in ('encoder', 'both'):
            run_modes.append(('finetuned_encoder', True,  'encoder'))

        for variant, strip_head, label in run_modes:
            print(f"\n=== {args.model_name} (finetuned, {label}) ===")
            print(f"  checkpoint: {args.vitb_checkpoint}")
            base = _load_finetuned(args.model_name, args.vitb_checkpoint,
                                   args.vitb_readout, args.vitb_probe_init)
            if strip_head:
                ft_model = _FinetunedEncoderOnly(base).to(device).eval()
            else:
                ft_model = base
            Xtr, ytr = _extract(ft_model, train_loader, f'ft-{label}-train')
            Xte, yte = _extract(ft_model, test_loader,  f'ft-{label}-test')
            print(f"  shapes: Xtr={Xtr.shape}, Xte={Xte.shape}")
            acc = _train_linear_probe(Xtr, ytr, Xte, yte, n_classes,
                                      epochs=args.probe_epochs, lr=args.probe_lr,
                                      wd=args.probe_wd, bs=args.probe_bs,
                                      seed=args.probe_seed)
            variant_col = f"{variant}_{args.ablation_tag}" if args.ablation_tag else variant
            rows.append({'model_uid': args.model_name, 'variant': variant_col,
                         'top1_acc': acc, 'n_train': len(ytr), 'n_test': len(yte),
                         'n_classes': n_classes,
                         'feat_dim': int(Xtr.shape[1]),
                         'checkpoint': args.vitb_checkpoint,
                         'ablation_tag': args.ablation_tag,
                         'n_frames': args.n_frames, 'crop': args.crop_size,
                         'fps': args.target_fps})
            del base, ft_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    elif args.vitb_checkpoint:
        print(f"[skip] checkpoint not found: {args.vitb_checkpoint}")

    # --- Save --------------------------------------------------------------
    df = pd.DataFrame(rows)
    df['date_executed'] = datetime.now().strftime("%Y%m%d-%H%M%S")
    Path(os.path.dirname(args.out_csv)).mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print(f"\n=== UCF101 top-1 summary ===")
    print(df[['model_uid', 'variant', 'top1_acc', 'n_train', 'n_test']].to_string(index=False))
    print(f"\n[OK] saved → {args.out_csv}")


if __name__ == '__main__':
    main()
