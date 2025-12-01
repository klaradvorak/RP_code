#!/usr/bin/env python3
"""
exp3_preprocess_sbert_seq_hdfs_sorted.py

Preprocessing pipeline for HDFS logs to produce a Hugging Face Dataset with:

- Per-block sequences of:
    - SBERT embeddings of log messages
    - Time-based cyclical features
- Block-level anomaly labels
- First-timestamp string per block

Assumptions
-----------
- The input log file (LOG_PATH) is **globally sorted by block_id**.
  That is:
    - All lines for a given block_id are contiguous.
    - block_id values never decrease as you go down the file.

Pipeline
--------
Phase 1 (optional, controlled in main):
    HDFSv1_by_block_sorted.log
        → stream & chunk on block boundaries
        → parse timestamps + block_ids + messages
        → join anomaly labels
        → add time features
        → SBERT embeddings + merged features
        → group per block_id
        → block-level Parquet shards: block_chunk_XXXX.parquet

Phase 2/3:
    block_chunk_*.parquet
        → load into a single HF Dataset
        → add first_ts_str
        → split into:
            - train: 80% of normal blocks
            - test : remaining normals + all anomalies
        → save DatasetDict({'train', 'test'}) to OUTPUT_HF_DIR
"""

from contextlib import contextmanager
from typing import List

import datetime as dt
import glob
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import time

import numpy as np
import polars as pl
import psutil
import torch
from datasets import Dataset, DatasetDict, concatenate_datasets
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

# Paths
# IMPORTANT:
# LOG_PATH must point to a log that is already sorted by block_id, e.g.
# produced by an external sort as HDFSv1_by_block_sorted.log.
LOG_PATH = "./HDFSv1_by_block_sorted.log"
LABELS_CSV_PATH = "../dataset/hdfs_v1/preprocessed/anomaly_label.csv"

# Directory where Phase 1 will write block-level shards
LINE_PARQUET_DIR = "hdfs_v1_block_level_parquet_shards"

# Final Hugging Face dataset (Phase 2/3 output)
OUTPUT_HF_DIR = "exp3_hdfs_v1_sbert_seq_embedding_dataset_fixed_time"

# SBERT settings
SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_BATCH_SIZE = 4096
EMBED_DIM = 384
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Streaming / chunking
READ_CHUNK_LINES = 500_000  # target lines per chunk; actual chunk ends at block boundary
MAX_TOTAL_LINES = 0         # 0 = all lines, or e.g. 1_000_000 for dev/debug

# Optional: CPU-only multiprocessing SBERT (fallback if you don't want GPU)
USE_CPU_MP = False
CPU_MP_WORKERS = 8


# ---------------------------------------------------------------------------
# Helpers: timestamps + resource usage
# ---------------------------------------------------------------------------

def now_ts() -> str:
    """Return current timestamp as ISO string (seconds precision)."""
    return dt.datetime.now().isoformat(timespec="seconds")


@contextmanager
def timer(label: str):
    """Context manager to time a code block."""
    start = time.time()
    print(f"[{now_ts()}] {label} ...")
    try:
        yield
    finally:
        end = time.time()
        print(f"[{now_ts()}] {label} took {end - start:.2f}s")


def log_resource_usage(tag: str = ""):
    """
    Log basic CPU and memory usage, plus GPU usage if nvidia-smi is available.
    """
    process = psutil.Process()

    cpu = psutil.cpu_percent(interval=None)
    rss = process.memory_info().rss / (1024 ** 2)  # MB

    msg = f"[{now_ts()}] [RES] {tag} | CPU: {cpu:.1f}% | RSS: {rss:.1f} MiB"

    if shutil.which("nvidia-smi") is not None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                encoding="utf-8",
            ).strip().splitlines()
            if out:
                used, total, util = out[0].split(",")
                msg += (
                    f" | GPU: {used.strip()}/{total.strip()} MiB, "
                    f"util {util.strip()}%"
                )
        except Exception:
            # Don't fail just because nvidia-smi is missing or broken
            pass

    print(msg)


# ---------------------------------------------------------------------------
# Polars + parsing
# ---------------------------------------------------------------------------

# Expanded timestamp patterns:
# 1) ISO-like:
#    2023-07-10 14:23:51
#    2023-07-10 14:23:51,123
TS_REGEX_ISO = r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:,\d{1,6})?)"

# 2) Classic HDFS-style:
#    07/10/2023 14:23:51
#    07/10/2023 14:23:51,123
TS_REGEX_HDFS = r"^(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2}(?:,\d{1,6})?)"

# 3) Compact YYMMDD HHMMSS mmm:
#    081109 203518 143
TS_REGEX_COMPACT = r"^(\d{2})(\d{2})(\d{2})\s+(\d{2})(\d{2})(\d{2})(?:\s+(\d{1,3}))?"

# Block ID and message regex
BLK_REGEX = r"(blk_-?\d+)"
MSG_AFTER_COLON = r":\s*(.*)$"
BLK_RE_COMPILED = re.compile(BLK_REGEX)


def parse_hdfs_lines(df_lines: pl.DataFrame) -> pl.DataFrame:
    """
    Parse raw log lines to extract:

      - block_id : str
      - ts       : datetime (nullable)
      - message  : str

    Supported timestamp formats:
      - ISO-like:
          YYYY-MM-DD HH:MM:SS
          YYYY-MM-DD HH:MM:SS,fff...
      - HDFS-style:
          MM/DD/YYYY HH:MM:SS
          MM/DD/YYYY HH:MM:SS,fff...
      - Compact:
          YYMMDD HHMMSS[ mmm]   (e.g. 081109 203518 143)
          interpreted as year = 2000 + YY
    """
    # Extract timestamp candidates and block_id
    df = (
        df_lines
        .with_columns([
            pl.col("line").str.extract(TS_REGEX_ISO, 1).alias("ts_str_iso"),
            pl.col("line").str.extract(TS_REGEX_HDFS, 1).alias("ts_str_hdfs"),
            pl.col("line").str.extract(BLK_REGEX, 1).alias("block_id"),
        ])
        .filter(pl.col("block_id").is_not_null())
    )

    # ISO parse: with & without fractional seconds
    df = df.with_columns([
        pl.col("ts_str_iso").str.strptime(
            pl.Datetime, format="%Y-%m-%d %H:%M:%S,%f", strict=False
        ).alias("ts_iso1"),
        pl.col("ts_str_iso").str.strptime(
            pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False
        ).alias("ts_iso2"),
    ])

    # HDFS parse: with & without fractional seconds
    df = df.with_columns([
        pl.col("ts_str_hdfs").str.strptime(
            pl.Datetime, format="%m/%d/%Y %H:%M:%S,%f", strict=False
        ).alias("ts_hdfs1"),
        pl.col("ts_str_hdfs").str.strptime(
            pl.Datetime, format="%m/%d/%Y %H:%M:%S", strict=False
        ).alias("ts_hdfs2"),
    ])

    # Compact YYMMDD HHMMSS mmm parse: extract components
    df = df.with_columns([
        pl.col("line").str.extract(TS_REGEX_COMPACT, 1).alias("yy"),
        pl.col("line").str.extract(TS_REGEX_COMPACT, 2).alias("mm"),
        pl.col("line").str.extract(TS_REGEX_COMPACT, 3).alias("dd"),
        pl.col("line").str.extract(TS_REGEX_COMPACT, 4).alias("HH"),
        pl.col("line").str.extract(TS_REGEX_COMPACT, 5).alias("MM"),
        pl.col("line").str.extract(TS_REGEX_COMPACT, 6).alias("SS"),
        pl.col("line").str.extract(TS_REGEX_COMPACT, 7).alias("ms_str"),
    ])

    # Convert compact components to a proper datetime:
    #   year = 2000 + YY  (so 08 -> 2008)
    df = df.with_columns([
        pl.col("ms_str").cast(pl.Int64, strict=False).fill_null(0).alias("ms"),
    ])

    df = df.with_columns([
        pl.when(pl.col("yy").is_not_null())
        .then(
            pl.datetime(
                year=(pl.col("yy").cast(pl.Int32) + 2000),
                month=pl.col("mm").cast(pl.Int32),
                day=pl.col("dd").cast(pl.Int32),
                hour=pl.col("HH").cast(pl.Int32),
                minute=pl.col("MM").cast(pl.Int32),
                second=pl.col("SS").cast(pl.Int32),
                microsecond=(pl.col("ms").cast(pl.Int32) * 1000),
            )
        )
        .otherwise(None)
        .alias("ts_compact")
    ])

    # Choose the first non-null timestamp among all formats
    df = df.with_columns([
        pl.coalesce([
            pl.col("ts_iso1"),
            pl.col("ts_iso2"),
            pl.col("ts_hdfs1"),
            pl.col("ts_hdfs2"),
            pl.col("ts_compact"),
        ]).alias("ts")
    ])

    # Extract message after first colon; fallback to whole line
    df = (
        df.with_columns([
            pl.col("line").str.extract(MSG_AFTER_COLON, 1).alias("message_raw"),
        ])
        .with_columns([
            pl.coalesce([pl.col("message_raw"), pl.col("line")]).alias("message"),
        ])
        .select(["block_id", "ts", "message"])
    )

    # Lightweight logging for timestamp coverage
    if df.height:
        null_ts = df.filter(pl.col("ts").is_null()).height
        if null_ts:
            frac = null_ts / df.height
            if frac > 0.1:
                print(
                    f"[{now_ts()}] WARNING: parse_hdfs_lines: {null_ts}/{df.height} "
                    f"rows (~{frac:.1%}) have null ts after all formats."
                )

    return df


def load_labels_polars(labels_csv: str) -> pl.DataFrame:
    """
    Load anomaly labels from CSV into a Polars DataFrame:

    Input CSV columns (flexible naming):
      - block_id / BlockId / blockid
      - label / Label

    Output columns:
      - block_id : str
      - anomaly  : int (0=normal, 1=anomaly)
    """
    df = pl.read_csv(labels_csv, infer_schema_length=1000)

    cols_lower = {c.lower(): c for c in df.columns}
    block_col = cols_lower.get("blockid") or cols_lower.get("block_id") or "BlockId"
    label_col = cols_lower.get("label") or "Label"

    df = df.rename({block_col: "block_id", label_col: "label_raw"})

    df = df.with_columns([
        pl.when(
            pl.col("label_raw")
            .cast(pl.Utf8, strict=False)
            .str.to_lowercase()
            .is_in(["anomaly", "abnormal", "anomalous"])
        )
        .then(pl.lit(1))
        .when(
            pl.col("label_raw")
            .cast(pl.Utf8, strict=False)
            .str.to_lowercase()
            .is_in(["normal", "benign"])
        )
        .then(pl.lit(0))
        .otherwise(
            pl.col("label_raw").cast(pl.Int64, strict=False).fill_null(0)
        )
        .alias("anomaly")
    ]).select(["block_id", "anomaly"])

    print(f"[{now_ts()}] Labels loaded: {df.height:,} rows")
    return df


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Given df with a 'ts' datetime column, add time-based scalar features and
    cyclical encodings (sin/cos) for second, minute, hour, weekday, month.
    """
    df = df.with_columns([
        pl.col("ts").dt.year().alias("year"),
        pl.col("ts").dt.month().alias("month"),
        pl.col("ts").dt.day().alias("day"),
        pl.col("ts").dt.hour().alias("hour"),
        pl.col("ts").dt.minute().alias("minute"),
        pl.col("ts").dt.second().alias("second"),
        pl.col("ts").dt.weekday().alias("weekday"),
    ])

    two_pi = 2.0 * math.pi

    df = df.with_columns([
        (pl.col("second") * (two_pi / 60.0)).sin().alias("second_sin"),
        (pl.col("second") * (two_pi / 60.0)).cos().alias("second_cos"),
        (pl.col("minute") * (two_pi / 60.0)).sin().alias("minute_sin"),
        (pl.col("minute") * (two_pi / 60.0)).cos().alias("minute_cos"),
        (pl.col("hour") * (two_pi / 24.0)).sin().alias("hour_sin"),
        (pl.col("hour") * (two_pi / 24.0)).cos().alias("hour_cos"),
        (pl.col("weekday") * (two_pi / 7.0)).sin().alias("weekday_sin"),
        (pl.col("weekday") * (two_pi / 7.0)).cos().alias("weekday_cos"),
        (pl.col("month") * (two_pi / 12.0)).sin().alias("month_sin"),
        (pl.col("month") * (two_pi / 12.0)).cos().alias("month_cos"),
    ])
    return df


# ---------------------------------------------------------------------------
# SBERT: fast GPU path + optional CPU multiprocessing
# ---------------------------------------------------------------------------

def _encode_batch_gpu(texts: List[str], model: SentenceTransformer) -> np.ndarray:
    """
    Single-process GPU encode: manual tokenizer + forward() for speed.

    Returns
    -------
    np.ndarray of shape (len(texts), EMBED_DIM)
    """
    n = len(texts)
    if n == 0:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)

    embs_out = np.empty((n, EMBED_DIM), dtype=np.float32)
    idx = 0

    for start in range(0, n, SBERT_BATCH_SIZE):
        end = min(start + SBERT_BATCH_SIZE, n)
        batch_texts = texts[start:end]

        features = model.tokenize(batch_texts)
        features = {k: torch.as_tensor(v, device=DEVICE) for k, v in features.items()}

        with torch.inference_mode(), torch.amp.autocast(
            device_type="cuda",
            enabled=torch.cuda.is_available(),
        ):
            out = model(features)
            emb = out["sentence_embedding"]  # [batch, EMBED_DIM]

        batch_np = emb.detach().cpu().numpy()
        embs_out[idx:idx + (end - start), :] = batch_np
        idx += (end - start)

    return embs_out


def _encode_chunk_cpu_worker(args):
    """Worker for CPU multiprocessing SBERT."""
    sub_texts, model_name = args
    local_model = SentenceTransformer(model_name, device="cpu")
    with torch.inference_mode():
        embs = local_model.encode(
            sub_texts,
            batch_size=SBERT_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
            device="cpu",
        )
    return embs


def _encode_cpu_multiprocess(texts: List[str]) -> np.ndarray:
    """
    CPU-only, multi-process SBERT encoding for when GPU is not used.
    """
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)

    n = len(texts)
    num_workers = min(CPU_MP_WORKERS, max(1, mp.cpu_count() - 1))
    chunk_size = max(1, (n + num_workers - 1) // num_workers)

    chunks: List[List[str]] = []
    for i in range(0, n, chunk_size):
        chunks.append(texts[i: i + chunk_size])

    print(f"[{now_ts()}] CPU multiprocessing SBERT: {len(chunks)} chunks, {num_workers} workers")

    with mp.Pool(processes=num_workers) as pool:
        res = pool.map(_encode_chunk_cpu_worker, [(c, SBERT_MODEL_NAME) for c in chunks])

    return np.concatenate(res, axis=0)


def compute_sbert_embeddings(
    df: pl.DataFrame,
    text_col: str,
    model: SentenceTransformer,
) -> pl.DataFrame:
    """
    Compute SBERT embeddings for df[text_col] and attach a new column:

      - 'emb' : List[float] of length EMBED_DIM per row

    The original text column is dropped to save memory.
    """
    texts = df[text_col].to_list()
    n = len(texts)
    print(f"[{now_ts()}] SBERT encode chunk with {n:,} messages")
    log_resource_usage("before SBERT chunk")

    if DEVICE == "cuda":
        embs = _encode_batch_gpu(texts, model)
    else:
        if USE_CPU_MP:
            embs = _encode_cpu_multiprocess(texts)
        else:
            with torch.inference_mode():
                embs = model.encode(
                    texts,
                    batch_size=SBERT_BATCH_SIZE,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    device="cpu",
                )

    assert embs.shape[0] == n, f"Embedding count mismatch: {embs.shape[0]} vs {n}"
    embs = embs.astype(np.float16)
    embs_list = [row.tolist() for row in embs]

    df = df.with_columns([
        pl.Series("emb", embs_list)
    ])

    if text_col in df.columns:
        df = df.drop(text_col)

    log_resource_usage("after SBERT chunk")
    return df


# ---------------------------------------------------------------------------
# Merge features & keep only needed columns
# ---------------------------------------------------------------------------

def build_merged_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Given df with:

      - emb (List[float], len=384)
      - cyclical time features:
          minute_sin/cos, second_sin/cos,
          hour_sin/cos, weekday_sin/cos, month_sin/cos

    Build:
      - merged_features = emb + 10 cyclical floats  -> length 394

    Keep columns:
      - block_id
      - ts
      - merged_features
      - anomaly
    """
    df = df.with_columns([
        pl.concat_list([
            pl.col("emb"),
            pl.col("minute_sin"), pl.col("minute_cos"),
            pl.col("second_sin"), pl.col("second_cos"),
            pl.col("hour_sin"),   pl.col("hour_cos"),
            pl.col("weekday_sin"), pl.col("weekday_cos"),
            pl.col("month_sin"),  pl.col("month_cos"),
        ]).alias("merged_features")
    ])

    cols_to_drop = [
        "emb",
        "year", "month", "day", "hour", "minute", "second", "weekday",
        "second_sin", "second_cos",
        "minute_sin", "minute_cos",
        "hour_sin", "hour_cos",
        "weekday_sin", "weekday_cos",
        "month_sin", "month_cos",
    ]
    existing = [c for c in cols_to_drop if c in df.columns]
    if existing:
        df = df.drop(existing)

    keep_cols = ["block_id", "ts", "merged_features", "anomaly"]
    df = df.select([c for c in keep_cols if c in df.columns])

    log_resource_usage("after build_merged_features")
    return df


# ---------------------------------------------------------------------------
# Phase 1: process sorted HDFS.log -> block-level Parquet shards
# ---------------------------------------------------------------------------

def process_hdfs_to_parquet_shards_sorted():
    """
    Phase 1: Convert a globally block-sorted HDFS log into block-level Parquet shards.

    Assumptions:
      - LOG_PATH is sorted by block_id such that:
          * all lines for a given block_id are contiguous, and
          * block_id is non-decreasing as we scan the file.

    Steps:
      - Read LOG_PATH line by line
      - Cut chunks at block boundaries when READ_CHUNK_LINES is reached
      - For each chunk:
          * parse block_id, timestamps, and messages
          * drop rows with missing timestamps
          * join labels from anomaly_label.csv
          * add time features
          * compute SBERT embeddings
          * build merged_features
          * group by block_id to get one row per block
          * write block_chunk_XXXX.parquet to LINE_PARQUET_DIR
    """
    os.makedirs(LINE_PARQUET_DIR, exist_ok=True)

    labels_df = load_labels_polars(LABELS_CSV_PATH)

    print(f"[{now_ts()}] Loading SBERT model {SBERT_MODEL_NAME} on {DEVICE}")
    model = SentenceTransformer(SBERT_MODEL_NAME, device=DEVICE)
    model.eval()
    log_resource_usage("after SBERT load")

    total_lines = 0
    chunk_idx = 0
    current_lines: List[str] = []
    prev_block_id = None             # for chunk boundary
    global_prev_block_id = None      # for global sortedness check

    with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
        for i, raw_line in enumerate(f):
            if MAX_TOTAL_LINES and i >= MAX_TOTAL_LINES:
                break

            line = raw_line.rstrip("\n")

            # Extract block_id quickly from raw line
            m = BLK_RE_COMPILED.search(line)
            block_id = m.group(1) if m else None

            # Global sortedness check: block_id must never decrease
            if block_id is not None:
                if global_prev_block_id is not None and block_id < global_prev_block_id:
                    raise RuntimeError(
                        f"LOG_PATH is not globally sorted by block_id: "
                        f"{block_id} < {global_prev_block_id} at line {i}. "
                        "Fix the sort step before running this pipeline."
                    )
                global_prev_block_id = block_id

            # If chunk is big enough AND we are at a block boundary, flush it
            if (
                current_lines
                and len(current_lines) >= READ_CHUNK_LINES
                and prev_block_id is not None
                and block_id is not None
                and block_id != prev_block_id
            ):
                _process_one_chunk(current_lines, labels_df, model, chunk_idx)
                chunk_idx += 1
                current_lines = []

            current_lines.append(line)
            total_lines += 1

            if block_id is not None:
                prev_block_id = block_id

        # Process last chunk
        if current_lines:
            _process_one_chunk(current_lines, labels_df, model, chunk_idx)
            chunk_idx += 1

    print(f"[{now_ts()}] Phase 1 done. Total lines processed: {total_lines:,}. Chunks: {chunk_idx}")


def _process_one_chunk(
    lines: List[str],
    labels_df: pl.DataFrame,
    model: SentenceTransformer,
    chunk_idx: int,
):
    """
    Process one chunk of raw log lines into a block-level Parquet file.

    Steps:
      - Convert lines to Polars DataFrame
      - parse_hdfs_lines() → block_id, ts, message
      - Drop rows with missing timestamps (with safety checks)
      - Join labels
      - Add time features
      - Compute SBERT embeddings
      - Build merged_features
      - Sort by block_id + ts
      - Group by block_id to sequences:
          seq_features: List[List[float]]
          anomaly: max anomaly flag within block
          first_ts: earliest timestamp in block
      - Write to block_chunk_XXXX.parquet
    """
    print(f"[{now_ts()}] Processing chunk #{chunk_idx} with {len(lines):,} lines")
    log_resource_usage(f"start chunk #{chunk_idx}")

    with timer(f"chunk #{chunk_idx} end-to-end"):
        df_lines = pl.DataFrame({"line": lines})

        # 1) parse to block_id, ts, message
        df = parse_hdfs_lines(df_lines)
        if df.is_empty():
            print(f"[{now_ts()}] chunk #{chunk_idx}: no valid block_id lines, skipping.")
            return

        # 1a) drop rows with null timestamps and log
        total_before_ts = df.height
        df = df.filter(pl.col("ts").is_not_null())
        dropped_ts = total_before_ts - df.height
        if dropped_ts:
            frac = dropped_ts / max(total_before_ts, 1)
            print(
                f"[{now_ts()}] chunk #{chunk_idx}: dropped {dropped_ts}/{total_before_ts} "
                f"rows with null ts (~{frac:.1%})."
            )
            if frac > 0.5:
                print(
                    f"[{now_ts()}] WARNING: more than 50% of rows in chunk #{chunk_idx} "
                    "have null timestamps. Check timestamp regexes and log format."
                )

        # Fail hard if >25% of rows lose timestamps
        if total_before_ts > 0:
            frac = dropped_ts / total_before_ts
            if frac > 0.25:
                raise RuntimeError(
                    f"[FATAL] chunk #{chunk_idx}: {frac:.1%} of rows had missing timestamps "
                    f"(>{25}%). This indicates bad timestamp regex or different log format. "
                    "Aborting pipeline."
                )

        if df.is_empty():
            print(f"[{now_ts()}] chunk #{chunk_idx}: all rows had null ts after parsing, skipping.")
            return

        # 2) join labels
        df = df.join(labels_df, on="block_id", how="left")

        # 2a) log how many rows are missing labels before default
        total_before_label = df.height
        missing_labels = df.filter(pl.col("anomaly").is_null()).height
        if missing_labels:
            frac_lbl = missing_labels / max(total_before_label, 1)
            print(
                f"[{now_ts()}] chunk #{chunk_idx}: labels missing for "
                f"{missing_labels}/{total_before_label} rows (~{frac_lbl:.1%}), "
                "defaulting to 0."
            )

        df = df.with_columns(
            pl.col("anomaly").fill_null(0).cast(pl.Int64)
        )

        # 3) time features
        df = add_time_features(df)

        # 4) SBERT
        df = compute_sbert_embeddings(df, text_col="message", model=model)

        # 5) merged_features per line
        df = build_merged_features(df)

        # sort within this chunk for deterministic sequences
        df = df.sort(["block_id", "ts"])

        # 6) group by block_id inside this chunk to produce block-level rows
        df_blocks = (
            df.group_by("block_id")
            .agg([
                pl.col("merged_features").alias("seq_features"),
                pl.col("anomaly").max().alias("anomaly"),
                pl.col("ts").min().alias("first_ts"),
            ])
        )

        out_path = os.path.join(LINE_PARQUET_DIR, f"block_chunk_{chunk_idx:04d}.parquet")
        df_blocks.write_parquet(out_path)
        print(f"[{now_ts()}] Wrote {df_blocks.height:,} block rows to {out_path}")
        log_resource_usage(f"end chunk #{chunk_idx}")


# ---------------------------------------------------------------------------
# Phase 2/3: union block-level shards -> HF dataset + first_ts_str
# ---------------------------------------------------------------------------

def build_hf_dataset_from_block_shards(
    train_ratio: float = 0.8,
    seed: int = 42,
):
    """
    Phase 2/3 combined:

      1) Load all block_chunk_*.parquet into a single Hugging Face Dataset.
      2) Add first_ts_str from first_ts datetime.
      3) Split into:
           - train: 80% of normal blocks (anomaly == 0)
           - test : remaining 20% normals + all anomalies.
      4) Save DatasetDict({'train', 'test'}) to OUTPUT_HF_DIR.

    Columns expected in shards:
      - block_id        : str
      - seq_features    : List[List[float]] (per-line merged features)
      - anomaly         : int (0/1)
      - first_ts        : datetime (optional; used to build first_ts_str)
    """
    pattern = os.path.join(LINE_PARQUET_DIR, "block_chunk_*.parquet")
    paths = sorted(glob.glob(pattern))
    print(f"[{now_ts()}] Phase 2/3: loading {len(paths)} block shards into HF Dataset")

    if not paths:
        raise FileNotFoundError(
            f"No block_chunk_*.parquet files found in {LINE_PARQUET_DIR}. "
            "You probably need to run Phase 1 first."
        )

    # 1) load all block-level parquet shards
    hf_ds = Dataset.from_parquet(paths)

    # 2) add first_ts_str from first_ts (if present)
    def add_first_ts_str(batch):
        first_ts = batch.get("first_ts")
        if first_ts is None:
            # Column missing; nothing to do
            any_col = next(iter(batch.values()))
            return {"first_ts_str": [None] * len(any_col)}

        first_ts_str = []
        for x in first_ts:
            if x is None:
                first_ts_str.append(None)
            else:
                # x is usually a Python datetime from pyarrow
                first_ts_str.append(x.strftime("%Y-%m-%d %H:%M:%S"))
        batch["first_ts_str"] = first_ts_str
        return batch

    hf_ds = hf_ds.map(add_first_ts_str, batched=True)

    if "first_ts" in hf_ds.column_names:
        hf_ds = hf_ds.remove_columns(["first_ts"])

    print(f"[{now_ts()}] Full HF dataset built: {len(hf_ds):,} block rows")

    # 3) split into train (normal only) and test (normal + anomaly)
    if "anomaly" not in hf_ds.column_names:
        raise ValueError(
            f"'anomaly' column not found in HF dataset. "
            f"Columns: {hf_ds.column_names}"
        )

    ds_normal = hf_ds.filter(lambda ex: ex["anomaly"] == 0)
    ds_anom = hf_ds.filter(lambda ex: ex["anomaly"] == 1)

    print(f"[{now_ts()}] Normal blocks:  {len(ds_normal):,}")
    print(f"[{now_ts()}] Anomaly blocks: {len(ds_anom):,}")

    # index-based split for speed / reproducibility
    n = len(ds_normal)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    split_point = int(train_ratio * n)
    train_idx = idx[:split_point]
    norm_test_idx = idx[split_point:]

    ds_train_normal = ds_normal.select(train_idx.tolist())
    ds_norm_test = ds_normal.select(norm_test_idx.tolist())

    print(f"[{now_ts()}] Train (normal-only): {len(ds_train_normal):,}")
    print(f"[{now_ts()}] Normal part of test: {len(ds_norm_test):,}")

    # final test = remaining normals + all anomalies
    if len(ds_anom) > 0:
        ds_test = concatenate_datasets([ds_norm_test, ds_anom])
    else:
        ds_test = ds_norm_test

    # sanity check: how many anomalies in test
    test_anoms = int(sum(int(a) for a in ds_test["anomaly"]))
    print(
        f"[{now_ts()}] Final test size: {len(ds_test):,} "
        f"(anomalies in test={test_anoms:,})"
    )

    # 4) save as DatasetDict
    ds_dict = DatasetDict({
        "train": ds_train_normal,
        "test": ds_test,
    })

    print(f"[{now_ts()}] Saving HF train/test splits to {OUTPUT_HF_DIR}")
    ds_dict.save_to_disk(OUTPUT_HF_DIR)
    print(f"[{now_ts()}] Saved HF DatasetDict to {OUTPUT_HF_DIR}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    print(f"[{now_ts()}] Device: {DEVICE}")
    print(f"[{now_ts()}] HDFS log: {LOG_PATH}")
    print(f"[{now_ts()}] USE_CPU_MP = {USE_CPU_MP}")
    log_resource_usage("startup")

    # Phase 1: raw sorted HDFS.log -> block_chunk_*.parquet
    # Uncomment this once you’ve got your sorted log ready:
    #
    # with timer("Phase 1: sorted HDFS.log -> block-level shards"):
    #     process_hdfs_to_parquet_shards_sorted()

    # Phase 2/3: block_chunk_* -> Hugging Face dataset
    with timer("Phase 2/3: block shards -> Hugging Face dataset"):
        build_hf_dataset_from_block_shards()

    print(f"[{now_ts()}] All done. Final HF dataset at: {OUTPUT_HF_DIR}")
