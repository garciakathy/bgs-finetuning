#!/usr/bin/env python3
"""Kinetics-400 action recognition evaluation for base and fine-tuned TimeSFormer.

Measures how much general action-recognition ability is retained after
behavior-guided fine-tuning. The backbone is already K400-finetuned, so the
original classification head is reused verbatim: we merge the LoRA weights from
a training checkpoint into the backbone and read off top-1/top-5 accuracy.
No new training, no linear probe.

Expects the K400 validation set laid out as produced by the CVDF mirror
(see scripts/download_k400_val.sh):

    <k400_dir>/
    ├── val/                 # {youtube_id}_{start:06d}_{end:06d}.mp4
    └── annotations/val.csv  # label,youtube_id,time_start,time_end,split
"""

import argparse
import glob
import os
import random
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from decord import VideoReader, cpu
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import TimesformerModel, TimesformerForVideoClassification

# Normalization used throughout training (train_timesformer.py forward pass),
# and identical to the HF preprocessor for the K400 checkpoint.
PIXEL_MEAN = [0.45, 0.45, 0.45]
PIXEL_STD = [0.225, 0.225, 0.225]

VARIANT_UIDS = {
    "base": "timesformer_base_k400",
    "hybrid": "lora_timesformer",
    "rsa-only": "lora_timesformer_RSA_only",
    "triplet-only": "lora_timesformer_triplet_only",
    "budget-matched": "lora_timesformer_budget_matched",
}


def parse_args():
    """Parse command line arguments for Kinetics-400 evaluation.

    Returns:
        argparse.Namespace: Parsed arguments containing data paths and eval config.
    """
    p = argparse.ArgumentParser(description="Kinetics-400 retention evaluation")

    p.add_argument("--k400_dir", type=str, required=True,
                   help="Path to Kinetics-400 root (containing val/ and annotations/)")
    p.add_argument("--val_dir", type=str, default=None,
                   help="Override path to validation videos (default: <k400_dir>/val)")
    p.add_argument("--annotations", type=str, default=None,
                   help="Override path to val.csv (default: <k400_dir>/annotations/val.csv)")

    p.add_argument("--variant", type=str, default="base",
                   choices=list(VARIANT_UIDS.keys()),
                   help="Model variant to evaluate")
    p.add_argument("--checkpoint_path", type=str, default=None,
                   help="Path to model checkpoint (required if variant != base)")
    p.add_argument("--hf_backbone", type=str, default="facebook/timesformer-base-finetuned-k400",
                   help="Hugging Face TimeSFormer backbone model")

    p.add_argument("--preprocess", type=str, default="center_crop",
                   choices=["center_crop", "squash"],
                   help="center_crop: standard K400 protocol. squash: matches fine-tuning preprocessing.")
    p.add_argument("--num_frames", type=int, default=8,
                   help="Frames per clip (must match the classification head's expected input)")
    p.add_argument("--batch_size", type=int, default=8,
                   help="Batch size for evaluation")
    p.add_argument("--num_workers", type=int, default=4,
                   help="Number of worker processes for data loading")
    p.add_argument("--limit", type=int, default=None,
                   help="Evaluate only the first N clips (smoke test)")

    p.add_argument("--out_csv", type=str, default=None,
                   help="Path to save/append evaluation summary results")
    p.add_argument("--per_clip_out", type=str, default=None,
                   help="Path to save one row per clip (clip_id, correctness) for "
                        "confidence intervals and the paired McNemar test in k400_stats.py")

    return p.parse_args()


# ---------------------------
# 🏷️ Label handling
# ---------------------------

def normalize_label(label):
    """Normalize a Kinetics class name for matching across sources.

    Annotation CSVs and model configs disagree on quoting, casing, and
    underscore-vs-space, so both sides are reduced to a common form.

    Args:
        label (str): Raw class name.

    Returns:
        str: Normalized class name.
    """
    label = str(label).strip().strip('"').strip("'").lower()
    label = re.sub(r"[_\-]+", " ", label)
    return re.sub(r"\s+", " ", label).strip()


def build_label_map(id2label):
    """Build a normalized-name → class-index map from the model config.

    Args:
        id2label (dict): Mapping of class index to class name from the model config.

    Returns:
        dict: Mapping of normalized class name to class index.
    """
    return {normalize_label(name): int(idx) for idx, name in id2label.items()}


# ---------------------------
# 🎥 Dataset
# ---------------------------

class Kinetics400ValDataset(Dataset):
    """Kinetics-400 validation clips paired with their class indices.

    Samples frames uniformly across each clip and applies the same
    preprocessing the models were fine-tuned under.
    """

    def __init__(self, records, num_frames=8, preprocess="center_crop", image_size=224):
        """Initialize the validation dataset.

        Args:
            records (list): List of (video_path, label_index) tuples.
            num_frames (int): Number of frames to sample from each video.
            preprocess (str): Either "center_crop" or "squash".
            image_size (int): Target spatial resolution.
        """
        self.records = records
        self.num_frames = num_frames
        if preprocess == "center_crop":
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        """Return number of clips in the dataset."""
        return len(self.records)

    def __getitem__(self, i):
        """Get frames and label for the clip at index i.

        Returns None for unreadable clips so the collate function can drop them
        rather than failing a multi-hour job on a single corrupt file.

        Args:
            i (int): Index of clip to retrieve.

        Returns:
            tuple or None: (frames tensor of shape (T, C, H, W), label index, clip_id).
        """
        path, label = self.records[i]
        clip_id = os.path.splitext(os.path.basename(path))[0]
        try:
            vr = VideoReader(path, ctx=cpu(0))
            total = len(vr)
            if total < 1:
                return None
            idxs = np.linspace(0, total - 1, self.num_frames).astype(int)
            frames = [self.transform(Image.fromarray(vr[j].asnumpy())) for j in idxs]
            return torch.stack(frames), label, clip_id
        except Exception:
            return None


def collate_clips(batch):
    """Collate clips, dropping any that failed to decode.

    Args:
        batch (list): List of (frames, label, clip_id) tuples or None entries.

    Returns:
        tuple: (stacked frames, label tensor, clip_id list, number of dropped clips).
    """
    kept = [b for b in batch if b is not None]
    dropped = len(batch) - len(kept)
    if not kept:
        return None, None, None, dropped
    frames, labels, clip_ids = zip(*kept)
    return (torch.stack(frames),
            torch.tensor(labels, dtype=torch.long),
            list(clip_ids),
            dropped)


# ---------------------------
# 🧠 Model construction
# ---------------------------

class _LoRABackbone(nn.Module):
    """Structural mirror of the training-time backbone, for checkpoint loading.

    Reproduces the exact PEFT wrapping applied in train_timesformer.py so that
    the ``backbone.*`` keys of a saved checkpoint load cleanly and the LoRA
    deltas can be merged into the base weights.
    """

    def __init__(self, model_name, lora_r=8, lora_alpha=16, lora_dropout=0.1):
        """Wrap a TimeSFormer backbone with the training-time LoRA configuration.

        Args:
            model_name (str): Hugging Face TimeSFormer identifier.
            lora_r (int): LoRA rank parameter.
            lora_alpha (int): LoRA alpha scaling parameter.
            lora_dropout (float): Dropout rate for LoRA layers.
        """
        super().__init__()
        self.backbone = TimesformerModel.from_pretrained(model_name)
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         bias="none", target_modules=[])
        tmods = [
            name for name, mod in self.backbone.named_modules()
            if isinstance(mod, nn.Linear) and any(k in name for k in [
                "attention.attention.qkv", "output.dense",
                "intermediate.dense", "temporal_dense",
            ])
        ]
        cfg.target_modules = tmods
        self.backbone = get_peft_model(self.backbone, cfg)


def build_classifier(hf_backbone, variant, checkpoint_path, device):
    """Build a K400 classifier, optionally with fine-tuned LoRA weights merged in.

    The classification head is always the original pre-trained K400 head; only
    the backbone differs between variants. This isolates the effect of
    fine-tuning on the representation rather than confounding it with a
    newly-trained readout.

    Args:
        hf_backbone (str): Hugging Face TimeSFormer identifier.
        variant (str): Model variant name.
        checkpoint_path (str): Path to a training checkpoint (ignored for "base").
        device (str): Device to place the model on.

    Returns:
        TimesformerForVideoClassification: Model in eval mode on the target device.

    Raises:
        FileNotFoundError: If a non-base variant is requested without a valid checkpoint.
        RuntimeError: If checkpoint LoRA weights are missing or fail to merge.
    """
    clf = TimesformerForVideoClassification.from_pretrained(hf_backbone)

    if variant == "base":
        print("[INFO] Using pre-trained K400 backbone (no fine-tuning applied)")
        return clf.to(device).eval()

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Variant '{variant}' requires --checkpoint_path, not found: {checkpoint_path}"
        )

    print(f"[INFO] Loading checkpoint from {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu")
    backbone_state = {k: v for k, v in state.items() if k.startswith("backbone.")}
    if not backbone_state:
        raise RuntimeError(f"No 'backbone.*' keys found in checkpoint: {checkpoint_path}")

    wrapper = _LoRABackbone(model_name=hf_backbone)
    missing, unexpected = wrapper.load_state_dict(backbone_state, strict=False)

    # A silently-unloaded LoRA weight would make a fine-tuned variant score
    # identically to base, which is exactly the failure this check exists to catch.
    missing_lora = [k for k in missing if "lora_" in k]
    unexpected_lora = [k for k in unexpected if "lora_" in k]
    if missing_lora or unexpected_lora:
        raise RuntimeError(
            f"LoRA weights did not load cleanly for variant '{variant}'.\n"
            f"  missing:    {len(missing_lora)} (e.g. {missing_lora[:3]})\n"
            f"  unexpected: {len(unexpected_lora)} (e.g. {unexpected_lora[:3]})"
        )
    n_lora = sum(1 for k in backbone_state if "lora_" in k)
    print(f"[INFO] Loaded {n_lora} LoRA tensors; {len(missing)} missing / "
          f"{len(unexpected)} unexpected non-LoRA keys")

    merged = wrapper.backbone.merge_and_unload()
    clf.timesformer.load_state_dict(merged.state_dict(), strict=True)
    print(f"[INFO] Merged LoRA into backbone for variant '{variant}'")

    return clf.to(device).eval()


# ---------------------------
# 🔎 Clip discovery
# ---------------------------

def build_records(val_dir, annotations_path, label_map):
    """Pair validation videos on disk with their class indices.

    Args:
        val_dir (str): Directory containing validation .mp4 files.
        annotations_path (str): Path to the Kinetics val.csv annotation file.
        label_map (dict): Mapping of normalized class name to class index.

    Returns:
        list: List of (video_path, label_index) tuples.

    Raises:
        FileNotFoundError: If the annotations file or video directory is missing.
        RuntimeError: If no videos could be matched to annotations.
    """
    if not os.path.exists(annotations_path):
        raise FileNotFoundError(f"Annotations not found: {annotations_path}")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Validation video directory not found: {val_dir}")

    ann = pd.read_csv(annotations_path)
    print(f"[INFO] Loaded {len(ann)} annotation rows from {annotations_path}")

    paths = glob.glob(os.path.join(val_dir, "**", "*.mp4"), recursive=True)
    print(f"[INFO] Found {len(paths)} .mp4 files under {val_dir}")

    by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
    by_ytid = {}
    for stem, p in by_stem.items():
        by_ytid.setdefault(stem[:11], p)

    records = []
    unmatched_label, unmatched_file = 0, 0
    for row in ann.itertuples(index=False):
        norm = normalize_label(row.label)
        if norm not in label_map:
            unmatched_label += 1
            continue
        stem = f"{row.youtube_id}_{int(row.time_start):06d}_{int(row.time_end):06d}"
        path = by_stem.get(stem) or by_ytid.get(row.youtube_id)
        if path is None:
            unmatched_file += 1
            continue
        records.append((path, label_map[norm]))

    print(f"[INFO] Matched {len(records)} clips "
          f"({unmatched_file} missing files, {unmatched_label} unmapped labels)")
    if unmatched_label:
        print(f"[WARN] {unmatched_label} annotation rows had labels absent from the "
              f"model's id2label — check for a Kinetics version mismatch")
    if not records:
        raise RuntimeError("No validation clips could be matched to annotations")
    return records


# ---------------------------
# 🔬 Evaluation
# ---------------------------

@torch.no_grad()
def evaluate(model, loader, device):
    """Compute top-1 and top-5 accuracy over the validation set.

    Args:
        model (nn.Module): K400 classification model.
        loader (DataLoader): DataLoader yielding (frames, labels, clip_ids, dropped).
        device (str): Device to run evaluation on.

    Returns:
        dict: Accuracy metrics, clip counts, and a per-clip correctness table
            (list of dicts with clip_id, true_label, pred_top1, correct_top1,
            correct_top5) suitable for confidence intervals and paired testing.
    """
    mean = torch.tensor(PIXEL_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(PIXEL_STD, device=device).view(1, 1, 3, 1, 1)

    top1 = top5 = total = failed = 0
    per_clip = []
    for step, (frames, labels, clip_ids, dropped) in enumerate(loader):
        failed += dropped
        if frames is None:
            continue
        frames = frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Dataset yields (B, T, C, H, W), which is what the backbone expects.
        pixel_values = (frames - mean) / (std + 1e-8)
        logits = model(pixel_values=pixel_values).logits

        preds = logits.topk(5, dim=1).indices
        correct = preds.eq(labels.unsqueeze(1))
        c1 = correct[:, 0]
        c5 = correct.any(dim=1)
        top1 += c1.sum().item()
        top5 += c5.sum().item()
        total += labels.size(0)

        # Per-clip rows: keep the paired base-vs-variant test honest by keying
        # on clip_id, which is identical across variant runs.
        top1_pred = preds[:, 0].cpu().tolist()
        labels_cpu = labels.cpu().tolist()
        c1_cpu = c1.cpu().tolist()
        c5_cpu = c5.cpu().tolist()
        for cid, lbl, pred, ok1, ok5 in zip(clip_ids, labels_cpu, top1_pred, c1_cpu, c5_cpu):
            per_clip.append({
                "clip_id": cid,
                "true_label": int(lbl),
                "pred_top1": int(pred),
                "correct_top1": int(ok1),
                "correct_top5": int(ok5),
            })

        if step % 50 == 0 and total:
            print(f"  [{total} clips] top-1 {top1/total:.4f} | top-5 {top5/total:.4f}",
                  flush=True)

    return {
        "top1": (top1 / total) if total else 0.0,
        "top5": (top5 / total) if total else 0.0,
        "per_clip": per_clip,
        "n_clips": total,
        "n_failed": failed,
    }


# ---------------------------
# 🚀 Main
# ---------------------------

def main():
    """Evaluate a model variant on Kinetics-400 validation and report accuracy."""
    args = parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    val_dir = args.val_dir or os.path.join(args.k400_dir, "val")
    annotations = args.annotations or os.path.join(args.k400_dir, "annotations", "val.csv")

    model = build_classifier(args.hf_backbone, args.variant, args.checkpoint_path, device)

    expected_frames = getattr(model.config, "num_frames", args.num_frames)
    if expected_frames != args.num_frames:
        raise ValueError(
            f"--num_frames={args.num_frames} but the classification head expects "
            f"{expected_frames}; the positional embeddings will not line up."
        )

    label_map = build_label_map(model.config.id2label)
    print(f"[INFO] Model exposes {len(label_map)} K400 classes")

    records = build_records(val_dir, annotations, label_map)
    if args.limit:
        # val.csv is sorted by class, so a head-slice would sample only the
        # alphabetically-first classes. Shuffle (fixed seed) for a spot-check
        # that reflects the whole class distribution.
        rng = random.Random(0)
        records = rng.sample(records, min(args.limit, len(records)))
        print(f"[INFO] Limiting evaluation to {len(records)} randomly-sampled clips")

    ds = Kinetics400ValDataset(records, num_frames=args.num_frames,
                               preprocess=args.preprocess)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_clips, num_workers=args.num_workers,
                        pin_memory=True)

    print(f"[INFO] Evaluating variant '{args.variant}' "
          f"({args.preprocess} preprocessing) on {len(records)} clips")
    metrics = evaluate(model, loader, device)

    print(f"\nK400 top-1: {metrics['top1']:.4f}")
    print(f"K400 top-5: {metrics['top5']:.4f}")
    print(f"Clips evaluated: {metrics['n_clips']} ({metrics['n_failed']} undecodable)")

    if args.per_clip_out:
        pc = pd.DataFrame(metrics["per_clip"])
        pc.insert(0, "variant", args.variant)
        pc.insert(1, "preprocess", args.preprocess)
        pc_dir = os.path.dirname(args.per_clip_out)
        if pc_dir:
            os.makedirs(pc_dir, exist_ok=True)
        pc.to_csv(args.per_clip_out, index=False)
        print(f"[OK] Wrote {len(pc)} per-clip rows → {args.per_clip_out}")

    if args.out_csv:
        row = {
            "model_uid": VARIANT_UIDS[args.variant],
            "variant": args.variant,
            "preprocess": args.preprocess,
            "k400_top1": float(metrics["top1"]),
            "k400_top5": float(metrics["top5"]),
            "n_clips": metrics["n_clips"],
            "n_failed": metrics["n_failed"],
        }
        out_dir = os.path.dirname(args.out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        # Append so a sweep across variants accumulates into one table.
        header = not os.path.exists(args.out_csv)
        pd.DataFrame([row]).to_csv(args.out_csv, mode="a", header=header, index=False)
        print(f"[OK] Appended → {args.out_csv}")


if __name__ == "__main__":
    main()

