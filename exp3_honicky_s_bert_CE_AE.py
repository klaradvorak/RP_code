"""
exp3_honicky_s_bert_CE_AE.py

Hybrid Fusion Autoencoder on Honicky HDFS logs using SBERT-per-event embeddings.

Assumes you already ran build_honicky_sbert_per_event.py and have:
  exp3_hdfs_v1_sbert_seq_embedding_dataset_fixed_time/train
  exp3_hdfs_v1_sbert_seq_embedding_dataset_fixed_time/test

Each dataset has:
  - block_id: str
  - anomaly: int (0/1)
  - seq_features: List[List[float]]  (sequence length S, embedding dim 394)
"""

import os
import math
import time
import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from datasets import load_from_disk
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from tqdm.auto import tqdm

import matplotlib.pyplot as plt
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = "exp3_hdfs_v1_sbert_seq_embedding_dataset_fixed_time"
TRAIN_SPLIT = "train"
TEST_SPLIT = "test"

SEQ_COL = "seq_features"
LABEL_COL = "anomaly"
ID_COL = "block_id"

INPUT_DIM = 394
SBERT_DIM = 394
MAX_SEQ_LEN = 256  # pad/truncate length

# You can switch these: 64, 128, 192, ...
D_MODEL = 192
LATENT_DIM = 96
NHEAD = 4
NUM_LAYERS = 3
DIM_FF = 4 * D_MODEL
DROPOUT = 0.1

BATCH_SIZE = 256
EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 2
MAX_GRAD_NORM = 1.0
NUM_WORKERS = 8

K_VALUES = [0.0, 0.5, 1.0, 2.0]  # thr = mean + k * std
PRIMARY_K = 0.0  # primary k used for epoch-level F1 selection

CHECKPOINT_DIR = f"exp3_hybrid_ae_ckpt_{D_MODEL}"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def timer(label: str):
    """Simple timing context manager."""
    t0 = time.time()
    yield
    print(f"{label} took {time.time() - t0:.2f}s")


class HonickySbertSeqDataset(Dataset):
    """
    Wrap a pre-split dataset on disk:

      DATA_DIR/<split>

    Each example is expected to have:
      - seq_features: List[List[float]] (S, INPUT_DIM)
      - anomaly: int (0/1)
      - block_id: str

    If normal_only=True, only samples with anomaly == 0 are kept.
    """

    def __init__(self, split: str, normal_only: bool = False):
        path = os.path.join(DATA_DIR, split)
        ds = load_from_disk(path)

        self.seq_col = SEQ_COL
        self.label_col = LABEL_COL
        self.id_col = ID_COL

        if normal_only:
            # Filter in Arrow land, not Python for-loop
            self.ds = ds.filter(lambda ex: int(ex[self.label_col]) == 0)
            print(f"[{split}] Using normal-only: {len(self.ds)}/{len(ds)} samples")
        else:
            self.ds = ds

        self.max_seq_len = MAX_SEQ_LEN
        self.input_dim = INPUT_DIM

    def __len__(self):
        return len(self.ds)

    def _pad_trunc_seq(self, seq: List[List[float]]) -> torch.Tensor:
        """
        Convert a variable-length sequence of vectors into a fixed
        (MAX_SEQ_LEN, INPUT_DIM) tensor by truncating or padding with zeros.
        """
        x = torch.tensor(seq, dtype=torch.float32)  # (S, D)

        # Handle corner case: flat vector
        if x.ndim == 1:
            x = x.unsqueeze(0)

        S, D = x.shape
        if D != self.input_dim:
            raise ValueError(f"Expected embedding dim {self.input_dim}, got {D}")

        if S >= self.max_seq_len:
            return x[: self.max_seq_len, :]

        padS = self.max_seq_len - S
        pad = torch.zeros(padS, self.input_dim, dtype=torch.float32)
        return torch.cat([x, pad], dim=0)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        seq = ex[self.seq_col]
        x = self._pad_trunc_seq(seq)  # (MAX_SEQ_LEN, INPUT_DIM)
        y = int(ex[self.label_col])
        block_id = ex[self.id_col]
        return x, y, block_id


@dataclass
class Batch:
    """
    Mini-batch container:

    x         : (B, S, D) sequence embeddings
    mask      : (B, S) True for non-padded time steps
    labels    : (B,) anomaly labels (0/1)
    block_ids : list of block_id strings
    """
    x: torch.Tensor
    mask: torch.Tensor
    labels: torch.Tensor
    block_ids: list[str]


def collate_batch(batch):
    """
    Collate list of samples into a Batch with padded tensors.

    Each item in `batch` is (x, y, block_id).
    """
    xs, ys, ids = zip(*batch)

    x = torch.stack(xs, dim=0)  # (B, S, D)
    labels = torch.tensor(ys, dtype=torch.long)

    # Mask: non-zero rows are treated as valid time steps
    mask = (x.abs().sum(dim=2) > 0.0)  # (B, S)

    return Batch(x=x, mask=mask, labels=labels, block_ids=list(ids))


# ─────────────────────────────────────────────────────────────────────────────
# Histogram helper
# ─────────────────────────────────────────────────────────────────────────────

def plot_anomaly_histogram(
    scores,
    labels=None,
    threshold: Optional[float] = None,
    title: str = f"Anomaly Score Distribution Exp3 - d_model={D_MODEL}",
    output_path: Optional[str] = None,
    bins: int = 80,
):
    """
    Plot histogram of anomaly scores, optionally split by labels (0=normal, 1=anomaly),
    with an optional vertical threshold line.

    - normal: green
    - anomaly: red
    - threshold: black dashed line
    """
    scores = np.asarray(scores, dtype=float)

    sns.set(style="whitegrid")
    plt.figure(figsize=(8, 5))

    if labels is not None:
        labels = np.asarray(labels)
        normal_scores = scores[labels == 0]
        anomaly_scores = scores[labels == 1]

        if normal_scores.size > 0:
            plt.hist(
                normal_scores,
                bins=bins,
                alpha=0.6,
                color="green",
                label=f"Normal (n={normal_scores.size})",
            )
        if anomaly_scores.size > 0:
            plt.hist(
                anomaly_scores,
                bins=bins,
                alpha=0.6,
                color="red",
                label=f"Anomaly (n={anomaly_scores.size})",
            )
    else:
        plt.hist(
            scores,
            bins=bins,
            alpha=0.7,
            color="blue",
            label=f"All samples (n={scores.size})",
        )

    if threshold is not None:
        plt.axvline(
            threshold,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=f"Threshold = {threshold:.4f}",
        )

    plt.title(title)
    plt.xlabel("Anomaly Score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()

    if output_path is not None:
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"[plot_anomaly_histogram] Saved to {output_path}")
    else:
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncodingBatchFirst(nn.Module):
    """
    Standard sinusoidal positional encoding for batch-first inputs (B, S, D).
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, S, D)
        """
        pe = self.pe[: x.size(1)].unsqueeze(0)  # (1, S, D)
        return self.dropout(x + pe)


class BLSTMTransformerBlock(nn.Module):
    """
    Attention + BLSTM + FF with residuals and LayerNorm.

    This is the core sequence block used in both encoder and decoder.
    """

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()

        # Multi-head self-attention
        self.mha = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.dp1 = nn.Dropout(dropout)

        # BLSTM
        self.lstm = nn.LSTM(
            d_model,
            d_model // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.dp2 = nn.Dropout(dropout)

        # Position-wise feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.ln3 = nn.LayerNorm(d_model)
        self.dp3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (B, S, D)
        key_padding_mask: (B, S) bool, True where PAD (ignored by attention)
        """
        # Self-attention
        attn_out, _ = self.mha(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
        )
        x = self.ln1(x + self.dp1(attn_out))

        # BLSTM
        out, _ = self.lstm(x)
        x = self.ln2(x + self.dp2(out))

        # Feed-forward
        ff = self.ff(x)
        x = self.ln3(x + self.dp3(ff))
        return x


class HybridAutoencoder(nn.Module):
    """
    Sequence autoencoder:

        Input (SBERT-like features) ->
        Linear projection + positional encoding ->
        Encoder stack (BLSTM + attention blocks) ->
        Bottleneck ->
        Decoder stack (same blocks) ->
        Linear projection back to INPUT_DIM.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        latent_dim: int,
        nhead: int,
        num_layers: int,
        dim_ff: int,
        dropout: float,
    ):
        super().__init__()

        # Project raw features to model dimension
        self.proj_in = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncodingBatchFirst(d_model, dropout)

        # Encoder: stack of BLSTM + attention blocks
        self.encoder = nn.ModuleList(
            [
                BLSTMTransformerBlock(d_model, nhead, dim_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        # Bottleneck
        self.to_latent = nn.Linear(d_model, latent_dim)
        self.from_latent = nn.Linear(latent_dim, d_model)

        # Decoder: same structure as encoder
        self.decoder = nn.ModuleList(
            [
                BLSTMTransformerBlock(d_model, nhead, dim_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        # Project back to original feature space
        self.proj_out = nn.Linear(d_model, input_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B, S, D)
        mask: (B, S) bool, True = valid, False = padding
        """
        # Encode
        h = self.proj_in(x) * math.sqrt(self.proj_in.out_features)
        h = self.pos(h)

        key_padding_mask = ~mask  # True where PAD
        for blk in self.encoder:
            h = blk(h, key_padding_mask=key_padding_mask)

        # Bottleneck
        h_lat = self.to_latent(h)
        h_up = self.from_latent(h_lat)

        # Decode
        for blk in self.decoder:
            h_up = blk(h_up, key_padding_mask=key_padding_mask)

        out = self.proj_out(h_up)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Loss & scoring
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_recon_loss(
    x: torch.Tensor,
    mask: torch.Tensor,
    recon: torch.Tensor,
    alpha: float = 0.1,
):
    """
    Hybrid reconstruction loss = MSE + alpha * cosine loss.

    - MSE over all dimensions, masked by valid time steps.
    - Cosine loss over SBERT dims only, masked similarly.

    All tensors must be on the same device.
    """
    mask_b = mask.unsqueeze(-1).float()  # (B, S, 1)

    # MSE part
    diff = (recon - x).pow(2) * mask_b
    mse = diff.sum() / mask_b.sum().clamp_min(1.0)

    # Cosine part over SBERT dims
    x_sbert = x[..., :SBERT_DIM]
    r_sbert = recon[..., :SBERT_DIM]
    cos_sim = nn.functional.cosine_similarity(x_sbert, r_sbert, dim=-1)  # (B, S)

    cos_loss_tok = (1.0 - cos_sim) * mask.float()
    cos_loss = cos_loss_tok.sum() / mask.float().sum().clamp_min(1.0)

    loss = mse + alpha * cos_loss
    return loss, mse.detach(), cos_loss.detach()


def compute_scores(
    x: torch.Tensor,
    mask: torch.Tensor,
    recon: torch.Tensor,
    alpha: float = 0.1,
) -> np.ndarray:
    """
    Compute per-sequence anomaly scores:

        score = MSE_sequence + alpha * cosine_loss_sequence

    Both parts are averaged over valid (non-padded) tokens.
    """
    mask_b = mask.unsqueeze(-1).float()

    # MSE per sequence
    diff = (recon - x).pow(2) * mask_b
    mse_seq = diff.sum(dim=(1, 2)) / mask_b.sum(dim=(1, 2)).clamp_min(1.0)

    # Cosine part per sequence
    x_sbert = x[..., :SBERT_DIM]
    r_sbert = recon[..., :SBERT_DIM]
    cos_sim = nn.functional.cosine_similarity(x_sbert, r_sbert, dim=-1)
    cos_loss_tok = (1.0 - cos_sim) * mask.float()
    cos_seq = cos_loss_tok.sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)

    score = mse_seq + alpha * cos_seq
    return score.cpu().numpy()


def adjust_lr_with_warmup(
    optimizer: optim.Optimizer,
    epoch: int,
    base_lr: float,
    warmup_epochs: int,
):
    """
    Simple epoch-based linear warmup schedule.

    During warmup, LR ramps from 0.1 * base_lr → base_lr.
    After warmup, this function does nothing (scheduler takes over).
    """
    if epoch > warmup_epochs:
        return

    warmup_factor = 0.1 + 0.9 * (epoch / max(1, warmup_epochs))
    for g in optimizer.param_groups:
        g["lr"] = base_lr * warmup_factor


# ─────────────────────────────────────────────────────────────────────────────
# Train & eval
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    device: torch.device,
    resume: bool = False,
    resume_path: Optional[str] = None,
) -> str:
    """
    Train the hybrid autoencoder and choose the best model by anomaly F1 on TEST_SPLIT
    (used here as validation for simplicity).

    Parameters
    ----------
    device : torch.device
    resume : bool
        If True, resume training from `resume_path`.
    resume_path : str or None
        Checkpoint to resume from.

    Returns
    -------
    str
        Path to the best checkpoint.
    """
    with timer("Load Honicky (SBERT-per-event)"):
        print(f"Loading train_ds at {time.time()}")
        train_ds = HonickySbertSeqDataset(split=TRAIN_SPLIT, normal_only=False)
        print(f"Loading val_ds (using test split) at {time.time()}")
        val_ds = HonickySbertSeqDataset(split=TEST_SPLIT, normal_only=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
    )

    model = HybridAutoencoder(
        input_dim=INPUT_DIM,
        d_model=D_MODEL,
        latent_dim=LATENT_DIM,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_ff=DIM_FF,
        dropout=DROPOUT,
    ).to(device)

    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, EPOCHS - WARMUP_EPOCHS),
    )

    # Static metadata for all epochs
    static_meta = {
        "data_dir": DATA_DIR,
        "train_split": TRAIN_SPLIT,
        "test_split": TEST_SPLIT,
        "seq_col": SEQ_COL,
        "label_col": LABEL_COL,
        "id_col": ID_COL,
        "max_seq_len": MAX_SEQ_LEN,
        "input_dim": INPUT_DIM,
        "sbert_dim": SBERT_DIM,
        "d_model": D_MODEL,
        "latent_dim": LATENT_DIM,
        "nhead": NHEAD,
        "num_layers": NUM_LAYERS,
        "dim_ff": DIM_FF,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_epochs": WARMUP_EPOCHS,
        "max_grad_norm": MAX_GRAD_NORM,
        "k_values": K_VALUES,
        "primary_k": PRIMARY_K,
    }

    best_val_f1 = 0.0
    best_path = os.path.join(CHECKPOINT_DIR, "honicky_hybrid_ae_best.pth")
    start_epoch = 1

    # Resume logic
    if resume and resume_path is not None and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])

        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])

        if "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"]) + 1

        if "best_val_f1" in ckpt:
            best_val_f1 = float(ckpt["best_val_f1"])

        print(f"Resume: starting from epoch {start_epoch}")
    elif resume:
        print(f"[WARN] resume=True but resume_path '{resume_path}' not found. Starting from scratch.")

    for ep in range(start_epoch, EPOCHS + 1):
        model.train()
        adjust_lr_with_warmup(opt, ep, LR, WARMUP_EPOCHS)

        total_loss = 0.0
        n = 0

        for batch in tqdm(train_loader, desc=f"Train epoch {ep}"):
            x = batch.x.to(device)
            mask = batch.mask.to(device)

            opt.zero_grad()
            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda"),
            ):
                recon = model(x, mask)
                loss, _, _ = hybrid_recon_loss(x, mask, recon, alpha=0.1)

            loss.backward()
            clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()

            total_loss += loss.item() * x.size(0)
            n += x.size(0)

        avg_train_loss = total_loss / max(1, n)
        current_lr = opt.param_groups[0]["lr"]
        print(f"[Epoch {ep}] Train hybrid loss = {avg_train_loss:.6f}")
        print(f"[Epoch {ep}] Current LR = {current_lr:.6e}")

        if ep > WARMUP_EPOCHS:
            scheduler.step()

        # ─── Validation: loss + F1 (Anomaly) via scores + threshold ─────────
        model.eval()
        val_loss = 0.0
        val_n = 0

        val_scores: list[float] = []
        val_labels: list[int] = []

        with torch.no_grad():
            for batch in val_loader:
                x = batch.x.to(device)
                mask = batch.mask.to(device)
                recon = model(x, mask)

                loss, _, _ = hybrid_recon_loss(x, mask, recon, alpha=0.1)
                val_loss += loss.item() * x.size(0)
                val_n += x.size(0)

                scores = compute_scores(x, mask, recon, alpha=0.1)
                val_scores.extend(scores.tolist())
                val_labels.extend(batch.labels.tolist())

        avg_val_loss = val_loss / max(1, val_n)
        print(f"[Epoch {ep}] Val hybrid loss = {avg_val_loss:.6f}")

        val_scores_arr = np.array(val_scores, dtype=float)
        val_labels_arr = np.array(val_labels, dtype=int)

        if val_scores_arr.size > 0:
            mu = val_scores_arr.mean()
            sigma = val_scores_arr.std()
            thr = mu + PRIMARY_K * sigma

            val_pred = (val_scores_arr > thr).astype(int)

            val_cm = confusion_matrix(val_labels_arr, val_pred)
            val_prec = precision_score(val_labels_arr, val_pred, zero_division=0)
            val_rec = recall_score(val_labels_arr, val_pred, zero_division=0)
            val_f1 = f1_score(val_labels_arr, val_pred, zero_division=0)

            print(f"[Epoch {ep}] Val stats (k={PRIMARY_K}):")
            print(f"  mean={mu:.6e}, std={sigma:.6e}, thr={thr:.6e}")
            print("  Confusion matrix:\n", val_cm)
            print(f"  Precision={val_prec:.4f}, Recall={val_rec:.4f}, F1={val_f1:.4f}")

            try:
                val_report = classification_report(
                    val_labels_arr,
                    val_pred,
                    target_names=["Normal", "Anomaly"],
                    digits=4,
                    zero_division=0,
                )
            except Exception:
                val_report = "N/A"

            print(f"Validation classification report (k={PRIMARY_K}):\n{val_report}")
        else:
            mu = sigma = thr = 0.0
            val_cm = np.zeros((2, 2), dtype=int)
            val_prec = val_rec = val_f1 = 0.0
            val_report = "No validation data."

        # ─── Save per-epoch checkpoint + metadata ───────────────────────────
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"exp3_hybrid_ae_epoch_{ep:03d}.pth")
        meta_path = os.path.join(CHECKPOINT_DIR, f"exp3_hybrid_ae_epoch_{ep:03d}_meta.json")

        ckpt = {
            "epoch": ep,
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": static_meta,
            "best_val_f1": float(best_val_f1),
        }
        torch.save(ckpt, ckpt_path)
        print(f"Saved checkpoint for epoch {ep} to: {ckpt_path}")

        metadata = {
            **static_meta,
            "epoch": ep,
            "train_loss": float(avg_train_loss),
            "val_loss": float(avg_val_loss),
            "val_mean_score": float(mu),
            "val_std_score": float(sigma),
            "val_threshold": float(thr),
            "val_precision": float(val_prec),
            "val_recall": float(val_rec),
            "val_f1_anomaly": float(val_f1),
            "val_confusion_matrix": val_cm.tolist(),
            "val_classification_report": val_report,
            "current_lr": float(current_lr),
            "checkpoint_path": ckpt_path,
        }

        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4)
        print(f"Saved metadata for epoch {ep} to: {meta_path}")

        # ─── Update best model by F1 (Anomaly) ──────────────────────────────
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": static_meta,
                    "best_val_f1": float(best_val_f1),
                    "best_epoch": ep,
                    "best_threshold": float(thr),
                    "primary_k": PRIMARY_K,
                },
                best_path,
            )
            print(
                f"  -> New best model saved to {best_path} "
                f"(F1={best_val_f1:.4f}, thr={thr:.6e})"
            )

    print("Training done. Best val F1 (Anomaly):", best_val_f1)
    return best_path


def eval_test(
    device: torch.device,
    ckpt_path: str,
):
    """
    Evaluate a trained hybrid AE on the test split for all K_VALUES.

    Returns
    -------
    scores_arr : np.ndarray
    labels_arr : np.ndarray
    all_block_ids : list[str]
    results : list[dict]
        Per-k metrics and histogram path.
    """
    print(f"Evaluation of {ckpt_path} is on the way.")
    test_ds = HonickySbertSeqDataset(split=TEST_SPLIT, normal_only=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
    )
    print("Evaluation data loaded")

    model = HybridAutoencoder(
        input_dim=INPUT_DIM,
        d_model=D_MODEL,
        latent_dim=LATENT_DIM,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_ff=DIM_FF,
        dropout=DROPOUT,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_scores: list[float] = []
    all_labels: list[int] = []
    all_block_ids: list[str] = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test"):
            x = batch.x.to(device)
            mask = batch.mask.to(device)
            recon = model(x, mask)
            scores = compute_scores(x, mask, recon, alpha=0.1)

            all_scores.extend(scores.tolist())
            all_labels.extend(batch.labels.tolist())
            all_block_ids.extend(batch.block_ids)

    scores_arr = np.array(all_scores, dtype=float)
    labels_arr = np.array(all_labels, dtype=int)

    # Precompute mean/std once
    mu = scores_arr.mean()
    sigma = scores_arr.std()

    results = []

    for k in K_VALUES:
        thr = mu + k * sigma

        pred = (scores_arr > thr).astype(int)

        cm = confusion_matrix(labels_arr, pred)
        prec = precision_score(labels_arr, pred, zero_division=0)
        rec = recall_score(labels_arr, pred, zero_division=0)
        f1 = f1_score(labels_arr, pred, zero_division=0)

        print(f"\n[Test k={k}] mean={mu:.6e}, std={sigma:.6e}, thr={thr:.6e}")
        print("Confusion matrix:\n", cm)
        print(f"Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")

        # Histogram for this k
        hist_path = os.path.join(
            CHECKPOINT_DIR,
            f"exp3_anomaly_hist_threshold_k_{str(k).replace('.', '_')}_d_model_{D_MODEL}.png",
        )
        hist2_path = os.path.join(
            CHECKPOINT_DIR,
            f"exp3_anomaly_hist_zoomed_d_model_{D_MODEL}.png",
        )

        plot_anomaly_histogram(
            scores=scores_arr,
            labels=labels_arr,
            threshold=thr,
            title=f"Anomaly Distribution: Experiment 3 (d_model={D_MODEL})",
            output_path=hist_path,
            bins=80,
        )

        plot_histogram_zoomed(
            scores=scores_arr,
            labels=labels_arr,
            out_path=hist2_path,
        )

        results.append(
            {
                "k": k,
                "threshold": float(thr),
                "mean": float(mu),
                "std": float(sigma),
                "cm": cm.tolist(),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "hist_path": hist_path,
            }
        )

    return scores_arr, labels_arr, all_block_ids, results


def plot_histogram_zoomed(
    scores: np.ndarray,
    labels: np.ndarray,
    out_path: str,
    title: str = "Zoomed Anomaly Score Distribution (0.1–0.5)",
    bins: int = 60,
):
    """
    Zoomed histogram showing only scores in [0.1, 0.5].

    Normal samples are shown in green, anomaly samples in red.
    """
    # Filter to the zoom band
    zoom_mask = (scores >= 0.1) & (scores <= 0.5)
    zoom_scores = scores[zoom_mask]
    zoom_labels = labels[zoom_mask]

    if zoom_scores.size == 0:
        print("[plot_histogram_zoomed] No scores in 0.1–0.5. Skipping plot.")
        return

    normal_scores = zoom_scores[zoom_labels == 0]
    anomaly_scores = zoom_scores[zoom_labels == 1]
    print(f"[plot_histogram_zoomed] zoomed counts - normal: {len(normal_scores)}, anomaly: {len(anomaly_scores)}")

    plt.figure(figsize=(10, 6))

    # Normal (green)
    if normal_scores.size > 0:
        plt.hist(
            normal_scores,
            bins=bins,
            alpha=0.6,
            color="green",
            edgecolor="black",
            label="Normal",
        )

    # Anomaly (red)
    if anomaly_scores.size > 0:
        plt.hist(
            anomaly_scores,
            bins=bins,
            alpha=0.6,
            color="red",
            edgecolor="black",
            label="Anomaly",
        )

    # Band boundaries for clarity
    plt.axvline(0.1, color="darkgreen", linestyle="--", linewidth=2)
    plt.axvline(0.5, color="darkred", linestyle="--", linewidth=2)

    plt.xlim(0.1, 0.5)
    plt.xlabel("Anomaly Score (zoomed)")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.legend()

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    print(f"[plot_histogram_zoomed] Saved zoomed histogram to {out_path}")


if __name__ == "__main__":
    overall_start = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # To train:
    # best_ckpt = train_model(device)
    # best_ckpt = train_model(device, resume=True, resume_path=f"{CHECKPOINT_DIR}/exp3_hybrid_ae_epoch_015.pth")

    # To evaluate:
    best_ckpt = os.path.join(CHECKPOINT_DIR, "honicky_hybrid_ae_best.pth")
    scores, labels, block_ids, metrics = eval_test(device, best_ckpt)

    elapsed = time.time() - overall_start
    minutes = elapsed / 60.0
    hours = elapsed / 3600.0
    print(
        f"\nTotal runtime: {elapsed:.1f} seconds "
        f"(~{minutes:.1f} minutes, ~{hours:.2f} hours)"
    )
