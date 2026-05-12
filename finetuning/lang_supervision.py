"""Single source of truth for caption→MPNet supervision.

Used by:
  * finetuning/finetune_vjepa_mpnet.py   (RSA-only MPNet target)
  * finetuning/finetune_vjepa_similarity.py (--rsa_target mpnet / --triplet_source mpnet)
  * Colab text-OOO eval (must be patched to import these helpers, or replicate
    the SentenceTransformer.encode call with normalize_embeddings=True)

Same encoder + tokenizer + pooling pipeline is used for training targets and
evaluation ceilings, so the V-JEPA model trains against the *same* MPNet vector
that the language ceiling is computed from.

Schema-wise:
  * encode_captions_mpnet(...) -> torch.Tensor (N, D), L2-normalized
  * build_mpnet_rsm_and_counts(...) -> (rsm_df, counts_df) matching the
    human-rsm schema in finetune_vjepa_similarity.build_rsm_and_counts
  * synthesize_mpnet_triplets(...) -> DataFrame with columns
    [stim1_name, stim2_name, stim3_name, choice] matching the human triplet CSV
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


def _resolve_captions_by_name(captions_df: pd.DataFrame, caption_agg: str = 'concat') -> pd.Series:
    """Aggregate captions.csv to one string per video_name.

    Same logic as finetune_vjepa_mpnet._resolve_captions_by_name; lifted here
    so all entry points use it.

    caption_agg:
      * 'concat' — join all captions per video with ' '
      * 'first'  — keep only the lowest caption_index per video
    """
    cols = set(captions_df.columns)
    if 'representative_caption' in cols:
        if 'video_name' in cols:
            return captions_df.set_index('video_name')['representative_caption']
        if 'stim_name' in cols:
            return captions_df.set_index('stim_name')['representative_caption']

    if {'video_name', 'caption'} <= cols:
        order_col = 'caption_index' if 'caption_index' in cols else None
        df = captions_df.sort_values(['video_name'] + ([order_col] if order_col else []))
        if caption_agg == 'first':
            return (df.drop_duplicates('video_name', keep='first')
                      .set_index('video_name')['caption'])
        return (df.groupby('video_name')['caption']
                  .apply(lambda s: ' '.join(str(c) for c in s if isinstance(c, str))))

    raise RuntimeError(
        f"captions.csv schema not recognized; cols={list(captions_df.columns)}. "
        "Expected either 'representative_caption' or 'video_name'+'caption'."
    )


def encode_captions_mpnet(captions_df: pd.DataFrame,
                          ordered_video_names: list,
                          model_name: str = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
                          caption_agg: str = 'concat',
                          max_seq_length: int | None = None,
                          batch_size: int = 32,
                          device: str = 'cuda') -> torch.Tensor:
    """Return L2-normalized SBERT embeddings (N, D) in the order given by
    ordered_video_names.

    Uses SentenceTransformer.encode with normalize_embeddings=True so the
    model's full pooling head (mean-pool + any model-specific Dense layer) is
    applied — NOT a manual mean-pool over AutoModel.last_hidden_state.

    max_seq_length: if None, uses the model card's default
    (mpnet-base-v2 = 128). Pin explicitly to lock training/eval consistency.
    """
    cap_by_name = _resolve_captions_by_name(captions_df, caption_agg=caption_agg)
    missing = [n for n in ordered_video_names if n not in cap_by_name.index]
    if missing:
        raise KeyError(f"No caption for {len(missing)} videos: e.g. {missing[:5]}")
    captions = [str(cap_by_name.loc[n]) for n in ordered_video_names]

    model = SentenceTransformer(model_name, device=device)
    if max_seq_length is not None:
        model.max_seq_length = int(max_seq_length)

    with torch.no_grad():
        embs = model.encode(
            captions,
            convert_to_tensor=True,
            show_progress_bar=False,
            batch_size=batch_size,
            normalize_embeddings=True,
        ).to(device)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs


def build_mpnet_rsm_and_counts(embeddings: torch.Tensor,
                               ids: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (rsm_df, counts_df) matching the schema produced by
    finetune_vjepa_similarity.build_rsm_and_counts.

    rsm_df : (N, N) cosine-distance DataFrame indexed by id order
             diagonal = 0.0
    counts_df : (N, N) all 1's off-diagonal, 0 on diagonal — every pair is
                "observed" exactly once under MPNet supervision.
    """
    if embeddings.shape[0] != len(ids):
        raise ValueError(f"embeddings rows={embeddings.shape[0]} != len(ids)={len(ids)}")
    Z = embeddings.detach().cpu().numpy()
    sim = Z @ Z.T
    d = (1.0 - sim).astype(np.float32)
    np.fill_diagonal(d, 0.0)
    rsm_df = pd.DataFrame(d, index=ids, columns=ids)

    counts = np.ones_like(d, dtype=np.float32)
    np.fill_diagonal(counts, 0.0)
    counts_df = pd.DataFrame(counts, index=ids, columns=ids)
    return rsm_df, counts_df


def synthesize_mpnet_triplets(embeddings: torch.Tensor,
                              ids: list,
                              n_triplets: int,
                              seed: int = 42) -> pd.DataFrame:
    """Generate synthetic odd-one-out triplets using MPNet as the rater.

    For each random triple (s1, s2, s3) of distinct ids, the 'choice' (odd one
    out) is the video with LOWEST summed cosine similarity to the other two —
    equivalently, the third one when the closest pair is selected as
    (anchor, positive). Mirrors the human odd-one-out task structure so the
    triplet loss is computed identically; only the labeler changes.

    Returns DataFrame with columns ['stim1_name', 'stim2_name', 'stim3_name',
    'choice'] using the integer ids given.
    """
    if embeddings.shape[0] != len(ids):
        raise ValueError(f"embeddings rows={embeddings.shape[0]} != len(ids)={len(ids)}")
    rng = np.random.default_rng(seed)
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need >=3 ids to synthesize triplets; got {n}")

    Z = embeddings.detach().cpu().numpy()
    sim = Z @ Z.T  # cosine since embeddings are L2-normalized

    rows = np.empty((n_triplets, 4), dtype=np.int64)
    seen = set()
    written = 0
    attempts = 0
    max_attempts = n_triplets * 20
    while written < n_triplets and attempts < max_attempts:
        attempts += 1
        idx_triple = rng.choice(n, size=3, replace=False)
        key = tuple(sorted(idx_triple.tolist()))
        if key in seen:
            continue
        seen.add(key)
        i, j, k = idx_triple
        sums = np.array([sim[i, j] + sim[i, k],   # similarity of i to others
                         sim[j, i] + sim[j, k],   # similarity of j to others
                         sim[k, i] + sim[k, j]])  # similarity of k to others
        odd_local = int(np.argmin(sums))
        odd_idx = int(idx_triple[odd_local])
        rows[written] = [int(ids[i]), int(ids[j]), int(ids[k]), int(ids[odd_idx])]
        written += 1

    if written < n_triplets:
        rows = rows[:written]
        print(f"[lang_supervision] WARN: only synthesized {written}/{n_triplets} "
              f"unique triplets after {attempts} attempts (n={n} videos)")

    return pd.DataFrame(rows,
                        columns=['stim1_name', 'stim2_name', 'stim3_name', 'choice'])
