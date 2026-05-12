#!/home/emcmaho7/.conda/envs/deepjuice_video/bin/python
"""Video neural-encoding runner for V-JEPA (all variants) + TRIBE v2.

Mirrors the official paper script (VideoNeuralEncoding) but routes model loads
through the DeepJuice V-JEPA registry and adds the per-variant extras the
notebook computes:
  * per-layer sweep via FeatureExtractor (TimeSformer-parity) -- all V-JEPA models
  * extra hier_concat pass (paper-canonical readout)           -- V-JEPA 2.1 only
  * extra K400 attentive-probe pass                            -- V-JEPA 1 + probe
  * brain-prediction ridge pipeline                            -- TRIBE v2 (non-encoder)

Usage:
    # One model at a time
    python neural_encoding_vjepa.py --model_name vjepa2.1-vitb-dist-384
    python neural_encoding_vjepa.py --model_name tribev2 --overwrite

    # Submit all 7 under SLURM (see submit_jepa_tribev2.sh)
    bash slurm/submit_jepa_tribev2.sh

Output:
    {data_dir}/interim/VideoNeuralEncoding/model-{model_name}.parquet         (main pass)
    {data_dir}/interim/VideoNeuralEncoding/model-{model_name}-hier_concat.parquet  (2.1 only)
    {data_dir}/interim/VideoNeuralEncoding/model-{model_name}-k400_probe.parquet   (v1+probe only)

Video preprocessing (matches V-JEPA 2.1 ViT-B pretrain config):
    * Frames per clip   : 16
    * Spatial crop      : 256x256 (ShortSideScale + CenterCrop)
    * Temporal sampling : 4 fps   (4-second clip + UniformTemporalSubsample(16))
    * Normalization     : ImageNet mean/std (Meta's pretrain values)
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.mri import Benchmark
from src import neural_alignment, tools, video_ops
from deepjuice.extraction import FeatureExtractor
from deepjuice.model_zoo.options import get_deepjuice_model
from deepjuice.systemops.devices import cuda_device_report

# pytorchvideo transforms used by every V-JEPA / TRIBE cell
from pytorchvideo.transforms import (
    ApplyTransformToKey, ShortSideScale, UniformTemporalSubsample,
)
from torchvision.transforms import Compose, Lambda, CenterCrop
from torchvision.transforms._transforms_video import NormalizeVideo


# ---------------------------------------------------------------------------
# Model registry: maps the paper-style `--model_name` tag to (a) the DeepJuice
# registry uid, (b) which task path to dispatch into, (c) which extra passes
# to run. Tags match the notebook's output pkl.gz filenames so downstream
# analysis can point at either venue interchangeably.
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    # V-JEPA 2.1 distilled -- hier-concat is the paper-canonical readout (arXiv:2603.14482)
    'vjepa2.1-vitb-dist-384': {
        'deepjuice_uid': 'jepa_vjepa2_1_vitb_dist_384',
        'task': 'vjepa_per_layer',
        'extras': ['hier_concat'],
        'family': 'v2_1',
        'batch_size': 16,
    },
    'vjepa2.1-vitl-dist-384': {
        'deepjuice_uid': 'jepa_vjepa2_1_vitl_dist_384',
        'task': 'vjepa_per_layer',
        'extras': ['hier_concat'],
        'family': 'v2_1',
        'batch_size': 8,
    },
    # V-JEPA 2 / 2-AC (arXiv:2506.09985) -- no hier-concat, just per-layer sweep
    'vjepa2-vitl-k710': {
        'deepjuice_uid': 'jepa_vjepa2_vitl16_k710_256',
        'task': 'vjepa_per_layer',
        'extras': [],
        'family': 'v2',
        'batch_size': 8,
    },
    'vjepa2-ac-vitg': {
        'deepjuice_uid': 'jepa_vjepa2_ac_vitg_256',
        'task': 'vjepa_per_layer',
        'extras': [],
        'family': 'v2',
        'batch_size': 4,     # 1B-param encoder
    },
    # V-JEPA 1 (arXiv:2404.08471) -- encoder-only and +K400 probe variants
    'vjepa1-vitl-k400': {
        'deepjuice_uid': 'jepa_vjepa1_vitl16_k400',
        'task': 'vjepa_per_layer',
        'extras': [],
        'family': 'v1',
        'batch_size': 16,
    },
    'vjepa1-vitl-k400probe': {
        'deepjuice_uid': 'jepa_vjepa1_vitl16_k400',
        'task': 'vjepa_per_layer',
        'extras': ['k400_probe'],
        'family': 'v1',
        'batch_size': 16,
    },
}

# Shared video preprocessing.
# Defaults: V-JEPA 2.1 ViT-B pretrain config (16f @ 256² @ 4 fps,
# Meta pretrain_2_1.yaml). Override via env vars for other JEPA
# variants — V-JEPA 1 uses 16f@224²@2fps; V-JEPA 2 uses 16f@256²@2fps;
# V-JEPA 2.1 cooldown uses 64f@256²@4fps.
#   JEPA_N_FRAMES    integer  (CLIP_DURATION)
#   JEPA_TARGET_FPS  float    (drives CLIP_DURATION_SEC = N/FPS)
#   JEPA_CROP_SIZE   integer  (H_RES = W_RES)
CLIP_DURATION     = int(os.environ.get('JEPA_N_FRAMES', 16))
TARGET_FPS        = float(os.environ.get('JEPA_TARGET_FPS', 4.0))
CLIP_DURATION_SEC = CLIP_DURATION / TARGET_FPS
H_RES = W_RES     = int(os.environ.get('JEPA_CROP_SIZE', 256))
print(f"[preprocessing] {CLIP_DURATION}f @ {H_RES}² @ {TARGET_FPS:.2f}fps  "
      f"(clip_seconds={CLIP_DURATION_SEC:.3f})  "
      f"[set via JEPA_N_FRAMES / JEPA_TARGET_FPS / JEPA_CROP_SIZE env vars]")


# ---------------------------------------------------------------------------
# Wrappers for the extra-pass readouts. Same implementations as the notebook.
# ---------------------------------------------------------------------------

class VJEPA21HierConcatPooled(nn.Module):
    """Paper-canonical hier-concat readout: concat of mean-pooled
    norms_block[i](block_out[h_i]) across the distillation heads -> (B, N*D)."""

    def __init__(self, jepa_model):
        super().__init__()
        self.jepa = jepa_model
        enc = jepa_model.encoder
        assert hasattr(enc, 'norms_block') and hasattr(enc, 'video_mod_embed'), \
            'Wrapper requires V-JEPA 2.1 encoder (VisionTransformerEncoderV21).'
        self.hier_layers = list(enc.hierarchical_layers)
        self.hier_set = set(self.hier_layers)
        self.hier_index = {h: i for i, h in enumerate(self.hier_layers)}
        self.embed_dim = enc.norms_block[0].normalized_shape[0]

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        enc = self.jepa.encoder
        B, C, T, H, W = x.shape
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
                outs.append(normed.mean(dim=1))
        assert len(outs) == len(self.hier_layers)
        hier_concat = torch.cat(outs, dim=-1)
        assert hier_concat.shape[-1] == len(self.hier_layers) * self.embed_dim
        return hier_concat


def _build_k400_probe(device):
    """Download + load Meta's K400 attentive probe for V-JEPA 1 ViT-L/16."""
    class _MLP(nn.Module):
        def __init__(self, dim, hidden):
            super().__init__()
            self.fc1 = nn.Linear(dim, hidden)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden, dim)
        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class CrossAttention(nn.Module):
        def __init__(self, dim, num_heads=16):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.q = nn.Linear(dim, dim)
            self.kv = nn.Linear(dim, dim * 2)
            self.proj = nn.Linear(dim, dim)
        def forward(self, q, x):
            B, N, C = q.shape
            S = x.shape[1]
            q_out = self.q(q).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv_out = self.kv(x).reshape(B, S, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv_out[0], kv_out[1]
            attn = (q_out @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(B, N, C)
            return self.proj(out)

    class CrossAttentionBlock(nn.Module):
        def __init__(self, dim, num_heads=16, mlp_ratio=4.0):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.xattn = CrossAttention(dim, num_heads)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = _MLP(dim, int(dim * mlp_ratio))
        def forward(self, q, x):
            q = q + self.xattn(self.norm1(q), x)
            q = q + self.mlp(self.norm2(q))
            return q

    class AttentiveProbe(nn.Module):
        def __init__(self, embed_dim=1024, num_heads=16, num_queries=1, mlp_ratio=4.0):
            super().__init__()
            self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
            nn.init.trunc_normal_(self.query_tokens, std=0.02)
            self.cross_attention_block = CrossAttentionBlock(embed_dim, num_heads, mlp_ratio)
        def forward(self, x):
            q = self.query_tokens.expand(x.shape[0], -1, -1)
            out = self.cross_attention_block(q, x)
            return out.squeeze(1)

    PROBE_URL = 'https://dl.fbaipublicfiles.com/jepa/vitl16/k400-probe.pth.tar'
    cache = os.path.expanduser('~/.cache/torch/hub/checkpoints/vjepa1_vitl16_k400_probe.pth.tar')
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if not os.path.exists(cache):
        print(f'Downloading K400 probe -> {cache}')
        torch.hub.download_url_to_file(PROBE_URL, cache)
    ckpt = torch.load(cache, map_location='cpu', weights_only=False)
    sd = ckpt.get('classifier', ckpt.get('model', ckpt)) if isinstance(ckpt, dict) else ckpt
    cleaned = {}
    for k, v in sd.items():
        key = k
        for prefix in ('module.', 'pooler.', 'classifier.'):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = v
    probe = AttentiveProbe(embed_dim=1024, num_heads=16)
    result = probe.load_state_dict(cleaned, strict=False)
    matched = len(cleaned) - len(result.unexpected_keys)
    print(f'  Probe: {matched} matched, {len(result.missing_keys)} missing, '
          f'{len(result.unexpected_keys)} unexpected')
    return probe.to(device).eval()


class VJEPAWithProbe(nn.Module):
    def __init__(self, jepa_model, probe):
        super().__init__()
        self.jepa = jepa_model
        self.probe = probe

    def forward(self, x):
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)
        z = self.jepa(x)
        if hasattr(z, 'last_hidden_state'):
            z = z.last_hidden_state
        return self.probe(z)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_preprocess():
    return ApplyTransformToKey(key='video', transform=Compose([
        UniformTemporalSubsample(CLIP_DURATION),
        Lambda(lambda x: x / 255.0),
        ShortSideScale(size=H_RES),
        CenterCrop(H_RES),
        NormalizeVideo(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]))


def _resolve_memory_limit(cli_override):
    """Cap memory_limit by system RAM (where DeepJuice stages feature maps on
    CPU) and GPU memory. 0.4 * system_RAM, 0.75 * GPU, whichever is smaller."""
    if cli_override is not None:
        return cli_override
    try:
        import psutil
        sys_ram_gb = int(psutil.virtual_memory().total / (1024 ** 3))
    except ImportError:
        sys_ram_gb = 80  # conservative default
    try:
        gpu_mem_gb = int(float(cuda_device_report(to_pandas=True)[0]['Total Memory'].split()[0]))
    except Exception:
        gpu_mem_gb = 40
    limit_gb = min(int(sys_ram_gb * 0.40), int(gpu_mem_gb * 0.75))
    print(f'  system RAM: {sys_ram_gb} GB, GPU: {gpu_mem_gb} GB, '
          f'memory_limit -> {limit_gb}GB (auto)')
    return f'{limit_gb}GB'


# ---------------------------------------------------------------------------
# Main encoding class
# ---------------------------------------------------------------------------

class VideoNeuralEncoding:
    def __init__(self, args):
        self.process = 'VideoNeuralEncoding'
        self.overwrite = args.overwrite
        self.model_name = args.model_name
        self.data_dir = args.data_dir
        self.memory_limit_cli = args.memory_limit
        self.user = args.user
        self.slack = args.slack

        if self.model_name not in MODEL_REGISTRY:
            raise ValueError(
                f'Unknown model_name {self.model_name!r}. '
                f'Choices: {sorted(MODEL_REGISTRY)}'
            )
        self.cfg = MODEL_REGISTRY[self.model_name]

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.out_dir = Path(self.data_dir) / 'interim' / self.process
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.out_file = self.out_dir / f'model-{self.model_name}.parquet'

        print(vars(self))

    # --- notifications -----------------------------------------------------

    def _slack(self, msg):
        if self.slack:
            try:
                tools.send_slack(msg, channel=self.user)
            except Exception as e:
                print(f'Slack notification failed: {e}')

    # --- pipeline ----------------------------------------------------------

    def run(self):
        if self.out_file.exists() and not self.overwrite:
            print(f'{self.out_file} already exists. Pass --overwrite to rerun.')
            return
        try:
            start = time.time()
            self._slack(f'Started: :video_camera: {self.process} - {self.model_name} (Rockfish)')

            print('Loading fMRI benchmark...')
            benchmark = self._load_benchmark()

            task = self.cfg['task']
            if task == 'vjepa_per_layer':
                self._run_vjepa_per_layer(benchmark)
            elif task == 'tribev2_brain_prediction':
                self._run_tribev2_brain_prediction(benchmark)
            else:
                raise ValueError(f'Unknown task {task!r}')

            elapsed = time.strftime('%H:%M:%S', time.gmtime(time.time() - start))
            print(f'Finished {self.model_name} in {elapsed}')
            self._slack(
                f'Finished: :video_camera: {self.process} - {self.model_name} '
                f'in {elapsed} :white_check_mark:'
            )
        except Exception as err:
            print(f'ERROR during {self.model_name}: {err}')
            self._slack(f'Error: :video_camera: {self.process} - {self.model_name} :x: {err}')
            raise

    def _load_benchmark(self):
        metadata = pd.read_csv(f'{self.data_dir}/interim/ReorganziefMRI/metadata.csv')
        response = pd.read_csv(f'{self.data_dir}/interim/ReorganziefMRI/response_data.csv.gz')
        stimulus = pd.read_csv(f'{self.data_dir}/interim/ReorganziefMRI/stimulus_data.csv')
        b = Benchmark(metadata, stimulus, response)
        b.add_stimulus_path(f'{self.data_dir}/raw/videos/', extension='mp4')
        return b

    # --- V-JEPA per-layer sweep (TimeSformer-parity) -----------------------

    def _run_vjepa_per_layer(self, benchmark):
        print(f'Loading V-JEPA model via DeepJuice: {self.cfg["deepjuice_uid"]}')
        jepa, _ = get_deepjuice_model(self.cfg['deepjuice_uid'])
        jepa.to(self.device).eval()
        jepa.requires_grad_(False)
        print(f'  Model loaded: {type(jepa).__name__}')

        preprocess = _make_preprocess()
        # CLIP_DURATION_SEC (seconds) is pytorchvideo's clip_duration.
        # UniformTemporalSubsample(CLIP_DURATION) inside _make_preprocess()
        # then picks 16 evenly-spaced frames within that 4-second window =
        # 4 fps, matching V-JEPA 2.1 pretrain spec.
        dataloader = video_ops.get_video_loader(
            benchmark.stimulus_data['stimulus_path'],
            CLIP_DURATION_SEC, preprocess, batch_size=self.cfg['batch_size'],
        )
        memory_limit = _resolve_memory_limit(self.memory_limit_cli)

        # Main pass: raw jepa -> FeatureExtractor -> per-layer neural_alignment
        print(f'Main pass: per-layer sweep on raw {self.cfg["family"]} encoder')
        extractor = FeatureExtractor(
            jepa, dataloader, memory_limit=memory_limit, initial_report=True,
            flatten=True, progress=True, exclude_oversize=True,
            input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
        )
        extractor.add_model_uid(self.model_name)
        results = neural_alignment.get_video_benchmarking_results(
            benchmark, extractor, devices=[self.device],
            model_name=self.model_name, test_eval=True,
        )
        results.to_parquet(self.out_file, compression='gzip')
        print(f'Saved main pass: {self.out_file} ({len(results)} rows)')
        del extractor

        # Extra passes (hier_concat for 2.1, K400 probe for V-JEPA 1 + probe).
        # Skipped when --skip_extras is set, so the run produces only the
        # main per-layer encoder parquet.
        if getattr(self.args, 'skip_extras', False):
            print('  [skip_extras] suppressing extra readout passes '
                  f'({list(self.cfg["extras"])}) for {self.cfg["family"]} model')
        else:
            for extra in self.cfg['extras']:
                self._run_extra_pass(benchmark, jepa, preprocess, extra, memory_limit)

        del jepa
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_extra_pass(self, benchmark, jepa, preprocess, extra_type, memory_limit):
        extra_name = f'{self.model_name}-{extra_type}'
        extra_out = self.out_dir / f'model-{extra_name}.parquet'

        if extra_type == 'hier_concat':
            wrapper = VJEPA21HierConcatPooled(jepa).to(self.device).eval()
            print(f'Extra pass: hier_concat readout (arXiv:2603.14482)')
        elif extra_type == 'k400_probe':
            probe = _build_k400_probe(self.device)
            wrapper = VJEPAWithProbe(jepa, probe).to(self.device).eval()
            print(f'Extra pass: K400 attentive probe (arXiv:2404.08471)')
        else:
            raise ValueError(f'Unknown extra_type {extra_type!r}')

        dataloader = video_ops.get_video_loader(
            benchmark.stimulus_data['stimulus_path'],
            CLIP_DURATION_SEC, preprocess, batch_size=self.cfg['batch_size'],
        )
        extractor = FeatureExtractor(
            wrapper, dataloader, memory_limit=memory_limit, initial_report=False,
            flatten=True, progress=True, exclude_oversize=True,
            input_shape=(CLIP_DURATION, 3, H_RES, W_RES),
        )
        extractor.add_model_uid(extra_name)
        results = neural_alignment.get_video_benchmarking_results(
            benchmark, extractor, devices=[self.device],
            model_name=extra_name, test_eval=True,
        )
        results.to_parquet(extra_out, compression='gzip')
        print(f'Saved extra pass: {extra_out} ({len(results)} rows)')

        del wrapper, extractor

    # --- TRIBE v2 brain-prediction path ------------------------------------

    def _run_tribev2_brain_prediction(self, benchmark):
        print('Loading TRIBE v2 via DeepJuice...')
        result = get_deepjuice_model(self.cfg['deepjuice_uid'])
        model = (
            next((x for x in result if hasattr(x, 'get_events_dataframe')), result[0])
            if isinstance(result, tuple) else result
        )
        assert hasattr(model, 'get_events_dataframe'), \
            f'Expected TribeModel, got {type(model).__name__}'
        print(f'  Model loaded: {type(model).__name__}')

        stim_paths = list(benchmark.stimulus_data['stimulus_path'])
        print(f'Running TRIBE v2 inference per video (n={len(stim_paths)})...')
        feats = []
        for vp in tqdm(stim_paths, desc='TRIBE v2'):
            events_df = model.get_events_dataframe(video_path=str(vp))
            preds, _ = model.predict(events=events_df)
            if isinstance(preds, torch.Tensor):
                preds = preds.detach().cpu().float().numpy()
            else:
                preds = np.asarray(preds, dtype=np.float32)
            feats.append(preds.mean(axis=0))      # (n_vertices,)
        X = np.stack(feats, axis=0)               # (n_videos, n_vertices)
        print(f'  TRIBE v2 brain-prediction features: {X.shape}')

        # Try neural_alignment's feature-matrix helper first; fall back to ridge.
        try:
            results = neural_alignment.get_feature_matrix_benchmarking_results(
                benchmark, features=X, model_name=self.model_name,
                feature_map_uid='brain_prediction_pool',
                devices=[self.device], test_eval=True,
            )
        except AttributeError:
            print('  neural_alignment has no feature-matrix helper; manual ridge.')
            from sklearn.linear_model import RidgeCV
            from sklearn.model_selection import train_test_split
            from scipy.stats import pearsonr

            Y = benchmark.response_data.values
            train_idx = getattr(benchmark, 'train_index', None)
            test_idx = getattr(benchmark, 'test_index', None)
            if train_idx is None or test_idx is None:
                train_idx, test_idx = train_test_split(
                    np.arange(X.shape[0]), test_size=0.2, random_state=0,
                )
            X_tr, X_te = X[train_idx], X[test_idx]
            Y_tr, Y_te = Y[train_idx], Y[test_idx]
            ridge = RidgeCV(alphas=np.logspace(-2, 6, 9))
            ridge.fit(X_tr, Y_tr)
            Y_pred = ridge.predict(X_te)
            per_voxel_r = np.array([
                pearsonr(Y_te[:, v], Y_pred[:, v])[0]
                if np.std(Y_pred[:, v]) > 0 else 0.0
                for v in range(Y.shape[1])
            ])
            results = pd.DataFrame({
                'model_uid': self.model_name,
                'layer': 'brain_prediction_pool',
                'voxel': np.arange(Y.shape[1]),
                'test_score': per_voxel_r,
            })
            for col in ('roi_name', 'stream_name'):
                if col in benchmark.response_data.columns:
                    results[col] = benchmark.response_data[col].values

        results.to_parquet(self.out_file, compression='gzip')
        print(f'Saved: {self.out_file} ({len(results)} rows)')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    # Parse --user first so we can use it as the default for --data_dir
    parser.add_argument('--user', type=str, default=os.environ.get('USER', 'kgarci18'))
    args, remaining = parser.parse_known_args()
    user = args.user

    parser.add_argument('--model_name', type=str, required=True,
                        choices=sorted(MODEL_REGISTRY),
                        help='Which model to run (maps to a DeepJuice uid internally).')
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--skip_extras', action=argparse.BooleanOptionalAction, default=False,
                        help="Suppress extra readout passes (hier_concat for V-JEPA 2.1, "
                             "k400_probe for V-JEPA 1 + probe). Use this when you only "
                             "want the main per-layer encoder sweep (e.g. when comparing "
                             "against a finetuned-checkpoint baseline that also uses "
                             "encoder-only mean-pool, not hier_concat).")
    parser.add_argument('--data_dir', '-data', type=str,
                        default=f'/home/{user}/scratch4-lisik3/{user}/SIfMRI_modeling/data')
    parser.add_argument('--memory_limit', type=str, default=None,
                        help='Override auto-sized memory_limit (e.g. "32GB").')
    parser.add_argument('--slack', action=argparse.BooleanOptionalAction, default=False,
                        help='Send Slack notifications via tools.send_slack.')

    args = parser.parse_args(remaining)
    VideoNeuralEncoding(args).run()


if __name__ == '__main__':
    main()
