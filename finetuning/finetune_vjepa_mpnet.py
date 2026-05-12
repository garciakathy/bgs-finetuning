#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""V-JEPA 2.1 ViT-B Dist + LoRA — MPNet similarity ablation.

Replaces the human-triplet RSA target with an MPNet RSM derived from
per-video captions. Trains V-JEPA 2.1 ViT-B Dist + LoRA on the 200 training
videos to match MPNet pairwise cosine distances, then evaluates on the
50-video test set against BOTH:
  * the MPNet test RSM   (sanity: did training transfer?)
  * the human test RSM   (paper-relevant: does language supervision
    substitute for human triplets?)

Saves:
    {data_dir}/interim/VideoSimilarityFinetuning/model-{run_tag}/best_model_mpnet.pt
    {data_dir}/results/ablation_mpnet_test_rsa.csv

Usage:
    python finetuning/finetune_vjepa_mpnet.py \\
        --data_dir    $DATA_DIR \\
        --interim_dir $DATA_DIR/similarity-judgements/interim \\
        --captions_csv $DATA_DIR/interim/CaptionData/captions.csv

    # Smaller batch / fewer epochs for smoke test:
    python finetuning/finetune_vjepa_mpnet.py ... --num_epochs 3 --K 16 --rsa_batch 2
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from decord import VideoReader, cpu
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_vjepa_similarity import JEPATripletModel  # noqa: E402
from lang_supervision import encode_captions_mpnet, build_mpnet_rsm_and_counts  # noqa: E402

load_dotenv()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def _amp_dtype():
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    except Exception:
        return torch.float16
AMP_DTYPE = _amp_dtype()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="V-JEPA 2.1 ViT-B Dist + LoRA finetuning vs. MPNet caption RSM."
    )
    p.add_argument('--data_dir', type=str, required=True,
                   help="Project data dir (e.g. /home/kgarci18/code/similarity-"
                        "judgments-finetuning/data). Holds raw/utils/, raw/videos/, "
                        "interim/similarity/.")
    p.add_argument('--interim_dir', type=str, default=None,
                   help="Optional override for fallback file searches. Defaults "
                        "to {data_dir}/interim.")
    p.add_argument('--captions_csv', type=str, default=None,
                   help="Defaults to {data_dir}/raw/utils/captions.csv")
    p.add_argument('--mapping_path', type=str, default=None,
                   help="Defaults to {data_dir}/raw/utils/video_mapping.csv")
    p.add_argument('--video_dir', type=str, default=None,
                   help="Defaults to {data_dir}/raw/videos")

    p.add_argument('--model_name', type=str, default='vjepa2.1-vitb-dist',
                   help="Key in finetune_vjepa_similarity.MODEL_REGISTRY "
                        "(e.g. vjepa2.1-vitb-dist, vjepa2.1-vitl-dist, "
                        "vjepa2-vitl-k710, vjepa1-vitl-k400).")
    p.add_argument('--readout', type=str, default='linear_dense',
                   choices=['linear_dense', 'attn_probe', 'hier_concat'])
    p.add_argument('--probe_init', type=str, default='scratch',
                   help="For attn_probe readout: scratch|ssv2|diving48|ek100|k400.")
    # ---- Video preprocessing (V-JEPA 2.1 ViT-B pretrain default) -----
    # Pretrain: 16f @ 256² @ 4 fps. Cooldown: 64f @ 256² @ 4 fps.
    p.add_argument('--n_frames', type=int, default=16,
                   help="Frames per clip. V-JEPA 2.1 pretrain=16, cooldown=64.")
    p.add_argument('--crop_size', type=int, default=256,
                   help="Spatial crop. V-JEPA 2.1 pretrain & cooldown both use 256.")
    p.add_argument('--target_fps', type=float, default=4.0,
                   help="Sampling rate. V-JEPA 2.1 pretrain & cooldown both use 4.")

    p.add_argument('--lang_model', type=str,
                   default='sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
    p.add_argument('--mpnet_batch_size', type=int, default=32)
    p.add_argument('--mpnet_max_seq_length', type=int, default=128,
                   help="SBERT max token length. Pin to model card default "
                        "(mpnet-base-v2 = 128) for train/eval consistency.")

    p.add_argument('--lora_r',       type=int,   default=8)
    p.add_argument('--lora_alpha',   type=int,   default=16)
    p.add_argument('--lora_dropout', type=float, default=0.1)

    p.add_argument('--num_epochs',  type=int,   default=30)
    p.add_argument('--lr',          type=float, default=1e-4)
    p.add_argument('--K',           type=int,   default=24,
                   help="Videos per RSA step (gradient flows through all K).")
    p.add_argument('--rsa_batch',   type=int,   default=4,
                   help="Per-forward batch within the K-video step.")
    p.add_argument('--eval_batch',  type=int,   default=8,
                   help="Per-forward batch for no-grad val/test forwards.")
    p.add_argument('--early_stop_patience', type=int, default=5)
    p.add_argument('--scheduler_patience',  type=int, default=3)
    p.add_argument('--seed', type=int, default=42)

    p.add_argument('--run_tag', type=str, default='lora_vjepa2.1-vitb-dist_mpnet',
                   help="Suffix for the checkpoint dir: model-{run_tag}/")
    p.add_argument('--caption_agg', choices=['concat', 'first'], default='concat',
                   help="How to collapse multiple captions per video into one MPNet input.")
    p.add_argument('--train_csv', type=str, default=None,
                   help="Defaults to {data_dir}/raw/utils/train.csv")
    p.add_argument('--test_csv', type=str, default=None,
                   help="Defaults to {data_dir}/raw/utils/test.csv")
    p.add_argument('--human_test_rsm', type=str, default=None,
                   help="Defaults to {data_dir}/interim/similarity/sim_judg_test_rsm.csv")
    p.add_argument('--human_test_counts', type=str, default=None,
                   help="Defaults to {data_dir}/interim/similarity/test_df_counts.csv")
    p.add_argument('--out_csv_name', type=str, default='ablation_mpnet_test_rsa_vjepa.csv',
                   help="Filename under {data_dir}/results/. Default keeps the "
                        "_jepa suffix to avoid clobbering the TimeSformer cell's output.")
    p.add_argument('--model_label', type=str, default='lora_jepa_vitb',
                   help="Value written to the 'model' column of the summary CSV.")

    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Video cache + cached dataset
# ---------------------------------------------------------------------------

_VIDEO_CACHE = {}

def build_video_cache(ids, mapping_path, video_dir,
                      num_frames=16, image_size=(256, 256), target_fps=4.0):
    """Sample num_frames at fixed target_fps from a center-cropped temporal
    window, matching V-JEPA 2.1 ViT-B pretrain spec (16f @ 256² @ 4 fps).

    Identical math to finetune_vjepa_similarity.build_video_cache so the MPNet
    ablation runs on the exact same input distribution as the human-triplet
    finetune (no temporal-density drift between the two ablations).

    For source clips shorter than (num_frames / target_fps) seconds, falls back
    to all-available-frames-at-stride + tail-pad with the last frame.
    """
    tfm = transforms.Compose([transforms.Resize(image_size), transforms.ToTensor()])
    mapping = pd.read_csv(mapping_path, index_col=0)
    todo = [i for i in ids if i not in _VIDEO_CACHE]
    print(f"💾 Caching {len(todo)} videos to RAM "
          f"({num_frames}f @ {image_size[0]}² @ {target_fps}fps)")
    for stim in tqdm(todo, desc='video-cache'):
        fname = mapping.loc[stim, 'video_name'][:-4]
        vr = VideoReader(f"{video_dir}/{fname}.mp4", ctx=cpu(0))
        src_fps = float(vr.get_avg_fps())
        stride = max(1, int(round(src_fps / target_fps)))
        clip_len = num_frames * stride
        total = len(vr)
        if total >= clip_len:
            start = (total - clip_len) // 2
            idxs = np.arange(start, start + clip_len, stride)[:num_frames]
        else:
            idxs = np.arange(0, total, stride)
            if len(idxs) < num_frames:
                idxs = np.concatenate([idxs, np.full(num_frames - len(idxs), idxs[-1])])
            idxs = idxs[:num_frames]
        frames = []
        for i in idxs:
            frame = vr[int(i)]
            frame = frame.asnumpy() if hasattr(frame, "asnumpy") else frame.cpu().numpy()
            frames.append(tfm(Image.fromarray(frame)))
        _VIDEO_CACHE[stim] = torch.stack(frames).permute(1, 0, 2, 3).half().contiguous()
    tot_bytes = sum(t.element_size() * t.numel() for t in _VIDEO_CACHE.values())
    print(f"   cached: {len(_VIDEO_CACHE)} videos ({tot_bytes / 1024**3:.2f} GB)")


class CachedVideoDataset(Dataset):
    def __init__(self, ids):
        self.ids = list(ids)
    def __getitem__(self, idx):
        return _VIDEO_CACHE[self.ids[idx]].float()
    def __len__(self):
        return len(self.ids)


def corr_loss(x, y, eps=1e-8):
    x = (x - x.mean()) / (x.std() + eps)
    y = (y - y.mean()) / (y.std() + eps)
    return -(x * y).mean()


def embed_id_list(model, ids, grad=False, batch_size=4):
    ds = CachedVideoDataset(ids)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=0, pin_memory=True)
    model.train() if grad else model.eval()
    embs = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for x in dl:
            x = x.to(device, non_blocking=True)
            embs.append(model(x))
    return torch.cat(embs, dim=0)


# ---------------------------------------------------------------------------
# ID + caption resolution
# ---------------------------------------------------------------------------

def _load_vid_ids(split_csv, name_to_id):
    """Read a split CSV (train.csv/test.csv) and return a list of vid_ids in
    the file's row order. Handles both shapes:
      * `video_name` only           -> look up in video_mapping
      * `index, video_name`         -> use `index` column directly
    """
    df = pd.read_csv(split_csv)
    if 'index' in df.columns:
        return df['index'].astype(int).tolist()
    if 'video_name' in df.columns:
        return [int(name_to_id[n]) for n in df['video_name']]
    raise RuntimeError(f"{split_csv} has no 'index' or 'video_name' column.")


def _sim_to_dist(Z):
    s = (Z @ Z.T).cpu().numpy()
    d = 1.0 - s
    np.fill_diagonal(d, 0.0)
    return d


# ---------------------------------------------------------------------------
# Test-set human RSM loader (matches cell-4.4 robust loading)
# ---------------------------------------------------------------------------

def _load_csv_first(paths):
    for p in paths:
        if os.path.exists(p):
            return pd.read_csv(p), p
    raise FileNotFoundError(f"Tried: {paths}")


def _load_human_test_rsm(data_dir, interim_dir, test_idx,
                         rsm_override=None, counts_override=None):
    rsm_candidates = [rsm_override] if rsm_override else []
    rsm_candidates += [
        f"{data_dir}/interim/similarity/sim_judg_test_rsm.csv",
        f"{interim_dir}/similarity/sim_judg_test_rsm.csv",
        f"{interim_dir}/sim_judg_test_rsm.csv",
        f"{interim_dir}/49k_files/sim_judg_test_rsm.csv",
        f"{interim_dir}/49k_files/sim_judge_test_rsm.csv",
        f"{interim_dir}/49k_files/sim_judge_test_no_baby_rsm.csv",
        f"{interim_dir}/sim_judge_test_rsm.csv",
    ]
    human_test_df, human_path = _load_csv_first(rsm_candidates)
    if human_test_df.shape[1] in (51, 251):
        human_test_df = human_test_df.iloc[:, 1:]
    human_test = human_test_df.values.astype(np.float32)
    if human_test.shape[0] in (200, 250) and human_test.shape[0] != 50:
        human_test = human_test[np.ix_(test_idx, test_idx)]
    if np.allclose(np.diag(human_test), 1.0):
        human_test = 1.0 - human_test
        np.fill_diagonal(human_test, 0.0)

    try:
        counts_candidates = [counts_override] if counts_override else []
        counts_candidates += [
            f"{data_dir}/interim/similarity/test_df_counts.csv",
            f"{interim_dir}/similarity/test_df_counts.csv",
            f"{interim_dir}/test_df_counts.csv",
            f"{interim_dir}/49k_files/test_df_counts.csv",
            f"{interim_dir}/49k_files/sim_judge_test_counts.csv",
        ]
        counts_df, counts_path = _load_csv_first(counts_candidates)
        if counts_df.shape[1] in (51, 251):
            counts_df = counts_df.iloc[:, 1:]
        counts_test = counts_df.values
        if counts_test.shape == (250, 250):
            counts_test = counts_test[np.ix_(test_idx, test_idx)]
        print(f"[counts] loaded {counts_path}  shape={counts_test.shape}")
    except FileNotFoundError:
        print("[warn] no test counts file found; scoring against all 50*49/2 pairs.")
        counts_test = np.ones_like(human_test)

    return human_test, counts_test, human_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[device] torch.cuda.is_available() = {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[device] using GPU: {torch.cuda.get_device_name(0)}")
    print(f"[device] resolved device = {device}   AMP dtype = {AMP_DTYPE}")

    interim_dir  = args.interim_dir  or f"{args.data_dir}/interim"
    captions_csv = args.captions_csv or f"{args.data_dir}/raw/utils/captions.csv"
    mapping_path = args.mapping_path or f"{args.data_dir}/raw/utils/video_mapping.csv"
    video_dir    = args.video_dir    or f"{args.data_dir}/raw/videos"

    ckpt_dir = f"{args.data_dir}/interim/VideoSimilarityFinetuning/model-{args.run_tag}"
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    out_path = f"{ckpt_dir}/best_model_mpnet.pt"

    # ------------------------------------------------------------------ ids
    train_csv = args.train_csv or f"{args.data_dir}/raw/utils/train.csv"
    test_csv  = args.test_csv  or f"{args.data_dir}/raw/utils/test.csv"

    # video_mapping.csv is authoritative: index column = vid_id, video_name col = filename.
    mapping = pd.read_csv(mapping_path)
    if 'index' not in mapping.columns or 'video_name' not in mapping.columns:
        raise RuntimeError(f"video_mapping.csv expected columns 'index','video_name'; "
                           f"got {list(mapping.columns)}")
    name_to_id = dict(zip(mapping['video_name'], mapping['index'].astype(int)))
    id_to_name = dict(zip(mapping['index'].astype(int), mapping['video_name']))

    train_idx = _load_vid_ids(train_csv, name_to_id)
    test_idx  = _load_vid_ids(test_csv,  name_to_id)
    assert len(train_idx) == 200 and len(test_idx) == 50, \
        f"got train={len(train_idx)}, test={len(test_idx)}"

    # ------------------------------------------------------- captions + MPNet
    # Encode via shared lang_supervision pipeline so training target and
    # downstream eval (text-OOO ceiling, paper figures) consume the SAME SBERT
    # vectors. Don't reintroduce a manual mean-pool / AutoModel path here.
    captions = pd.read_csv(captions_csv)
    print(f"[captions] {len(captions)} rows; columns: {list(captions.columns)}")
    train_names = [id_to_name[i] for i in train_idx]
    test_names  = [id_to_name[i] for i in test_idx]
    print(f"[MPNet] encoding with {args.lang_model} "
          f"(agg='{args.caption_agg}', max_len={args.mpnet_max_seq_length})")
    train_embs = encode_captions_mpnet(
        captions, train_names,
        model_name=args.lang_model,
        caption_agg=args.caption_agg,
        max_seq_length=args.mpnet_max_seq_length,
        batch_size=args.mpnet_batch_size,
        device=device,
    )
    test_embs = encode_captions_mpnet(
        captions, test_names,
        model_name=args.lang_model,
        caption_agg=args.caption_agg,
        max_seq_length=args.mpnet_max_seq_length,
        batch_size=args.mpnet_batch_size,
        device=device,
    )

    mpnet_dsm_train_np = _sim_to_dist(train_embs)
    mpnet_dsm_test_np  = _sim_to_dist(test_embs)
    print(f"[MPNet] train RSM (dissim): {mpnet_dsm_train_np.shape}   range "
          f"[{mpnet_dsm_train_np[np.triu_indices(200, k=1)].min():.3f}, "
          f"{mpnet_dsm_train_np[np.triu_indices(200, k=1)].max():.3f}]")

    # ----------------------------------------------------------- train/val
    train_ids, val_ids = train_test_split(train_idx, test_size=0.20,
                                          random_state=args.seed)
    print(f"[split] train={len(train_ids)}  val={len(val_ids)}")

    pos_full = {v: i for i, v in enumerate(train_idx)}
    val_rows = [pos_full[v] for v in val_ids]
    mpnet_dsm_val_sub = mpnet_dsm_train_np[np.ix_(val_rows, val_rows)]

    # ------------------------------------------------------ video cache
    build_video_cache(list(set(train_idx + val_ids + test_idx)),
                      mapping_path=mapping_path, video_dir=video_dir,
                      num_frames=args.n_frames,
                      image_size=(args.crop_size, args.crop_size),
                      target_fps=args.target_fps)

    # ---------------------------------------------------------- model
    # Use the validated JEPATripletModel from finetune_vjepa_similarity.py:
    #   * deletes the predictor sub-net before LoRA wrapping
    #   * scopes LoRA to encoder.blocks.{qkv,proj,fc1,fc2} only
    #   * linear_dense = per-token Linear(D->128) THEN mean-pool (correct order)
    model = JEPATripletModel(
        model_name=args.model_name,
        readout=args.readout,
        probe_init=args.probe_init,
        probe_frozen=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=args.scheduler_patience, factor=0.5,
    )
    scaler = torch.amp.GradScaler('cuda')

    K               = args.K
    steps_per_epoch = max(1, len(train_ids) // K)

    best_val   = -float('inf')
    early_stop = 0

    mpnet_dsm_train_t = torch.tensor(mpnet_dsm_train_np, dtype=torch.float32, device=device)

    # ------------------------------------------------------- training loop
    for epoch in range(args.num_epochs):
        print(f"\n📆 Epoch {epoch} (MPNet target)")
        model.train()
        total_loss = 0.0

        for step in tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}"):
            optimizer.zero_grad(set_to_none=True)

            subset = np.random.choice(train_ids, size=K, replace=False).tolist()
            E = embed_id_list(model, subset, grad=True, batch_size=args.rsa_batch)

            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                d_model = 1.0 - (E @ E.T)
                rows = np.fromiter((pos_full[i] for i in subset), dtype=int, count=K)
                d_target = mpnet_dsm_train_t[rows][:, rows].to(d_model.dtype)
                iu0, iu1 = torch.triu_indices(K, K, offset=1, device=device)
                loss = corr_loss(d_model[iu0, iu1], d_target[iu0, iu1])

            if not loss.requires_grad:
                continue
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())

        print(f"Epoch loss: {total_loss:.4f}")

        # ---- Validation ----
        model.eval()
        with torch.no_grad():
            E_val = embed_id_list(model, val_ids, grad=False, batch_size=args.eval_batch)
            d_val_model = (1.0 - (E_val @ E_val.T)).cpu().numpy()
        tri = np.triu_indices(len(val_ids), k=1)
        val_corr, _ = spearmanr(d_val_model[tri], mpnet_dsm_val_sub[tri])
        print(f"🧪 Val RSA vs MPNet (Spearman): {val_corr:.4f}")
        scheduler.step(val_corr)

        if val_corr > best_val:
            best_val = val_corr
            early_stop = 0
            torch.save(model.state_dict(), out_path)
            print(f"💾 Saved → {out_path}")
        else:
            early_stop += 1
            if early_stop >= args.early_stop_patience:
                print("⛔️ Early stopping")
                break

    print(f"\n✅ Finished training. Best val RSA vs MPNet: {best_val:.4f}")

    # ------------------------------------------------ test eval
    state = torch.load(out_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    with torch.no_grad():
        E_test = embed_id_list(model, test_idx, grad=False, batch_size=args.eval_batch)
        d_test_model = (1.0 - (E_test @ E_test.T)).cpu().numpy()

    human_test, counts_test, human_path = _load_human_test_rsm(
        args.data_dir, interim_dir, test_idx,
        rsm_override=args.human_test_rsm,
        counts_override=args.human_test_counts,
    )

    tri = np.triu_indices(50, k=1)
    mask = counts_test[tri] > 0
    rho_mpnet, p_mpnet = spearmanr(d_test_model[tri], mpnet_dsm_test_np[tri])
    rho_human, p_human = spearmanr(d_test_model[tri][mask], human_test[tri][mask])
    r2_mpnet = float(rho_mpnet) ** 2
    r2_human = float(rho_human) ** 2

    print(f"\n=============== TEST RSA ===============")
    print(f"  vs MPNet test RSM (sanity):  ρ={rho_mpnet:.4f}  R²={r2_mpnet:.4f}  (p={p_mpnet:.2e})")
    print(f"  vs HUMAN test RSM (masked):  ρ={rho_human:.4f}  R²={r2_human:.4f}  "
          f"(p={p_human:.2e})  n_pairs={int(mask.sum())}")
    print(f"  human RSM source: {human_path}")
    print(f"========================================")

    out_csv = f"{args.data_dir}/results/{args.out_csv_name}"
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        'ablation':           'mpnet_target',
        'model':              args.model_label,
        'run_tag':            args.run_tag,
        'checkpoint':         out_path,
        'val_rsa_vs_mpnet':   float(best_val),
        'test_rsa_vs_mpnet':  float(rho_mpnet),
        'test_R2_vs_mpnet':   r2_mpnet,
        'test_rsa_vs_human':  float(rho_human),
        'test_R2_vs_human':   r2_human,
        'test_p_vs_mpnet':    float(p_mpnet),
        'test_p_vs_human':    float(p_human),
        'n_obs_pairs_human':  int(mask.sum()),
        'lang_model':         args.lang_model,
        'backbone_model_name':args.model_name,
        'readout':            args.readout,
        'probe_init':         args.probe_init,
        'n_frames':           args.n_frames,
        'crop_size':          args.crop_size,
        'target_fps':         args.target_fps,
        'K':                  args.K,
        'lr':                 args.lr,
        'num_epochs':         args.num_epochs,
        'date_executed':      datetime.now().strftime("%Y%m%d-%H%M%S"),
    }]).to_csv(out_csv, index=False)
    print(f"💾 Saved summary → {out_csv}")


if __name__ == '__main__':
    main()
