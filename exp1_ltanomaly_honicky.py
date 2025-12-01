#!/usr/bin/env python3
"""
LTAnomaly-style Hybrid Transformer + BLSTM Classifier
on honicky/hdfs-logs-encoded-blocks.

Key features:
- Train on BOTH classes (Normal + Anomaly) using CrossEntropy.
- Padding mask in MultiheadAttention.
- Bottleneck (latent_dim < d_model).
- Train on honicky 'train' split, eval on 'validation' & 'test'.
- Gradient clipping.
- LR scheduling (warmup + cosine).
- num_workers = 8 for all DataLoaders.
- Save a checkpoint at each epoch with JSON metadata.
- Keep a separate "best" checkpoint (highest validation F1).
"""

import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


# =========================
# CONFIG
# =========================

DATASET_NAME = "honicky/hdfs-logs-encoded-blocks"
SEQ_COL = "tokenized_block"
LABEL_COL = "label"  # "Normal" / "Anomaly"

PAD_IDX = 0
MAX_SEQ_LEN = 256

D_MODEL = 128
LATENT_DIM = 96  # < D_MODEL → bottleneck
NHEAD = 4
NUM_LAYERS = 3
DIM_FF = 768
DROPOUT = 0.1

EMBED_DIM = D_MODEL // 2  # smaller embedding projected up to d_model

BATCH_SIZE = 512
EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 2

MAX_GRAD_NORM = 1.0
NUM_WORKERS = 8

CHECKPOINT_DIR = f"exp1_ltanomaly_honicky_ckpt_d_model_{D_MODEL}"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# =========================
# HELPERS
# =========================

@contextmanager
def timer(label: str):
    """Context manager to time a code block."""
    t0 = time.time()
    yield
    print(f"{label} took {time.time() - t0:.2f}s")


@dataclass
class Batch:
    """Mini-batch container for model inputs."""
    ids: torch.Tensor    # (B, S) token IDs
    mask: torch.Tensor   # (B, S) True for non-pad
    labels: torch.Tensor # (B,) class indices


# =========================
# DATASET
# =========================

class HonickyHDFSDataset(Dataset):
    """
    Wraps a honicky/hdfs-logs-encoded-blocks split.

    By default, includes BOTH classes (normal_only=False) for CE training.
    """

    def __init__(self, split: str, normal_only: bool = False):
        ds_all = load_dataset(DATASET_NAME, split=split)

        self.seq_col = SEQ_COL
        self.label_col = LABEL_COL
        self.pad_idx = PAD_IDX
        self.max_seq = MAX_SEQ_LEN

        # Hard-coded vocab size (pre-estimated).
        self.vocab_size = 50278

        data = []
        for ex in ds_all:
            raw_label = ex[self.label_col]

            # Map labels to {0: Normal, 1: Anomaly}
            if isinstance(raw_label, str):
                y = 0 if raw_label.lower().startswith("normal") else 1
            else:
                y = int(raw_label)

            if normal_only and y != 0:
                # Only keep normal samples if requested
                continue

            seq_ids = ex[self.seq_col]
            data.append((seq_ids, y))

        self.data = data

        # Simple label distribution printout
        labels_np = np.array([y for _, y in self.data])
        unique, counts = np.unique(labels_np, return_counts=True)
        label_dist = {int(u): int(c) for u, c in zip(unique, counts)}
        print(
            f"[{split}] size={len(self.data)}, "
            f"vocab_size≈{self.vocab_size}, "
            f"normal_only={normal_only}, label_dist={label_dist}"
        )

    def __len__(self) -> int:
        return len(self.data)

    def _pad_trunc(self, seq_ids):
        """Pad or truncate a sequence of token IDs to max_seq length."""
        x = torch.tensor(seq_ids, dtype=torch.long)

        if x.numel() >= self.max_seq:
            return x[: self.max_seq]

        pad_len = self.max_seq - x.numel()
        pad = torch.full((pad_len,), self.pad_idx, dtype=torch.long)
        return torch.cat([x, pad], dim=0)

    def __getitem__(self, idx):
        seq_ids, y = self.data[idx]
        x_ids = self._pad_trunc(seq_ids)
        return x_ids, y


def collate_batch(batch):
    """
    Collate function for DataLoader.

    Parameters
    ----------
    batch : list of (x_ids, y)

    Returns
    -------
    Batch
        ids   : (B, S)
        mask  : (B, S) True for non-PAD
        labels: (B,)
    """
    ids_list, y_list = zip(*batch)
    ids = torch.stack(ids_list, dim=0)  # (B, S)
    labels = torch.tensor(y_list, dtype=torch.long)  # (B,)

    mask = ids != PAD_IDX  # (B, S)
    return Batch(ids=ids, mask=mask, labels=labels)


# =========================
# MODEL
# =========================

class PositionalEncodingBatchFirst(nn.Module):
    """Standard sinusoidal positional encoding with batch-first inputs."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, S, D)

        Returns
        -------
        (B, S, D) tensor with positional encoding added.
        """
        pe = self.pe[: x.size(1)].unsqueeze(0)  # (1, S, D)
        return self.dropout(x + pe)


class BLSTMTransformerBlock(nn.Module):
    """
    Hybrid block: Multi-Head Self-Attention + BLSTM + Feed-Forward.

    Uses key_padding_mask in MultiheadAttention to ignore PAD tokens.
    """

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()

        # Self-attention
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

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """
        Parameters
        ----------
        x : (B, S, D)
        key_padding_mask : (B, S) bool or None
            True where positions are PAD and should be ignored by attention.

        Returns
        -------
        (B, S, D)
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


class LTAnomalyHybridClassifier(nn.Module):
    """
    LTAnomaly-style sequence classifier:

    token IDs -> embedding -> positional encoding ->
    encoder blocks -> bottleneck -> pooled -> classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        d_model: int,
        latent_dim: int,
        nhead: int,
        num_layers: int,
        dim_ff: int,
        dropout: float,
        pad_idx: int = PAD_IDX,
        num_classes: int = 2,
    ):
        super().__init__()

        # Input embedding (token IDs → embed_dim)
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx,
        )

        # Project to Transformer dimension
        self.proj_in = nn.Linear(embed_dim, d_model)
        self.pos = PositionalEncodingBatchFirst(d_model, dropout)

        # Stacked hybrid blocks
        self.encoder = nn.ModuleList(
            [
                BLSTMTransformerBlock(d_model, nhead, dim_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        # Bottleneck: d_model → latent_dim
        self.to_latent = nn.Linear(d_model, latent_dim)

        # Final classifier
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        ids : (B, S) token IDs
        mask : (B, S) bool
            True for non-PAD tokens.

        Returns
        -------
        logits : (B, num_classes)
        """
        # Embedding + projection + positional encoding
        emb = self.embedding(ids)  # (B, S, E)
        h = self.proj_in(emb) * math.sqrt(self.proj_in.out_features)
        h = self.pos(h)

        # key_padding_mask expects True for PAD positions
        key_padding_mask = ~mask  # (B, S)

        # Encoder stack
        for blk in self.encoder:
            h = blk(h, key_padding_mask=key_padding_mask)

        # Bottleneck
        latent = self.to_latent(h)  # (B, S, latent_dim)

        # Masked mean pooling over sequence
        mask_f = mask.float().unsqueeze(-1)  # (B, S, 1)
        latent_sum = (latent * mask_f).sum(dim=1)  # (B, latent_dim)
        denom = mask_f.sum(dim=1).clamp_min(1e-6)
        latent_pooled = latent_sum / denom  # (B, latent_dim)

        logits = self.classifier(latent_pooled)  # (B, num_classes)
        return logits


# =========================
# TRAIN / EVAL
# =========================

def adjust_lr_with_warmup(
    optimizer: optim.Optimizer,
    epoch: int,
    base_lr: float,
    warmup_epochs: int,
):
    """
    Simple epoch-based linear warmup schedule.

    During warmup_epochs, LR increases from 0.1 * base_lr to base_lr.
    After warmup, this function does nothing.
    """
    if epoch > warmup_epochs:
        return

    warmup_factor = 0.1 + 0.9 * (epoch / max(1, warmup_epochs))
    for g in optimizer.param_groups:
        g["lr"] = base_lr * warmup_factor


def train_model(device: torch.device) -> str:
    """
    Train the model on the train split and validate on the validation split.

    Returns
    -------
    str
        Path to the best checkpoint (highest validation F1 on anomalies).
    """
    with timer("Loading honicky dataset"):
        train_ds = HonickyHDFSDataset(split="train", normal_only=False)
        val_ds = HonickyHDFSDataset(split="validation", normal_only=False)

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

    # Compute class weights for CE (helps with class imbalance)
    train_labels = np.array([y for _, y in train_ds.data])
    classes = np.array([0, 1])
    class_weights_np = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )
    class_weights = torch.tensor(
        class_weights_np,
        dtype=torch.float32,
        device=device,
    )
    print("Class weights (0=Normal, 1=Anomaly):", class_weights_np)

    model = LTAnomalyHybridClassifier(
        vocab_size=train_ds.vocab_size,
        embed_dim=EMBED_DIM,
        d_model=D_MODEL,
        latent_dim=LATENT_DIM,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_ff=DIM_FF,
        dropout=DROPOUT,
        pad_idx=PAD_IDX,
        num_classes=2,
    ).to(device)

    crit = nn.CrossEntropyLoss(weight=class_weights)
    opt = optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # LR scheduler (cosine, applied after warmup)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, EPOCHS - WARMUP_EPOCHS),
    )

    best_val_f1 = 0.0
    best_path = os.path.join(CHECKPOINT_DIR, "ltanomaly_honicky_best.pth")

    # Static metadata stored with each checkpoint
    static_meta = {
        "dataset_name": DATASET_NAME,
        "seq_col": SEQ_COL,
        "label_col": LABEL_COL,
        "pad_idx": PAD_IDX,
        "max_seq_len": MAX_SEQ_LEN,
        "d_model": D_MODEL,
        "latent_dim": LATENT_DIM,
        "nhead": NHEAD,
        "num_layers": NUM_LAYERS,
        "dim_ff": DIM_FF,
        "dropout": DROPOUT,
        "embed_dim": EMBED_DIM,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_epochs": WARMUP_EPOCHS,
        "max_grad_norm": MAX_GRAD_NORM,
        "class_weights": class_weights_np.tolist(),
    }

    for ep in range(1, EPOCHS + 1):
        model.train()
        adjust_lr_with_warmup(opt, ep, LR, WARMUP_EPOCHS)

        total_loss = 0.0
        n_samples = 0

        for batch in tqdm(train_loader, desc=f"Train epoch {ep}"):
            ids = batch.ids.to(device)
            mask = batch.mask.to(device)
            labels = batch.labels.to(device)

            opt.zero_grad()

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda"),
            ):
                logits = model(ids, mask)
                loss = crit(logits, labels)

            loss.backward()

            # Gradient clipping
            clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            opt.step()

            total_loss += loss.item() * ids.size(0)
            n_samples += ids.size(0)

        avg_loss = total_loss / max(1, n_samples)
        current_lr = opt.param_groups[0]["lr"]

        print(f"[Epoch {ep}] Train CE loss = {avg_loss:.6f}")
        print(f"[Epoch {ep}] Current LR = {current_lr:.6e}")

        # Step scheduler after warmup
        if ep > WARMUP_EPOCHS:
            scheduler.step()

        # ---------- validation ----------
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                ids = batch.ids.to(device)
                mask = batch.mask.to(device)
                labels = batch.labels.to(device)

                logits = model(ids, mask)
                preds = logits.argmax(dim=1)

                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

        if all_preds:
            preds_cat = torch.cat(all_preds)
            labels_cat = torch.cat(all_labels)

            report = classification_report(
                labels_cat.numpy(),
                preds_cat.numpy(),
                digits=4,
                target_names=["Normal", "Anomaly"],
                zero_division=0,
            )
            print("Validation classification report:\n", report)

            f1 = f1_score(
                labels_cat.numpy(),
                preds_cat.numpy(),
                pos_label=1,
            )
            cm = confusion_matrix(
                labels_cat.numpy(),
                preds_cat.numpy(),
            )
            print(f"[Epoch {ep}] Validation F1 (Anomaly) = {f1:.4f}")
            print(f"[Epoch {ep}] Validation confusion matrix:\n{cm}")
        else:
            # No validation data (unlikely)
            f1 = 0.0
            cm = np.zeros((2, 2), dtype=int)
            report = "No validation data."

        # -----------------------------
        # SAVE CHECKPOINT + METADATA
        # -----------------------------
        ckpt_path = os.path.join(
            CHECKPOINT_DIR,
            f"ltanomaly_epoch_{ep:03d}.pth",
        )
        meta_path = os.path.join(
            CHECKPOINT_DIR,
            f"ltanomaly_epoch_{ep:03d}_meta.json",
        )

        ckpt = {
            "epoch": ep,
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "vocab_size": train_ds.vocab_size,
            "config": static_meta,
        }
        torch.save(ckpt, ckpt_path)
        print(f"Saved checkpoint for epoch {ep} to: {ckpt_path}")

        metadata = {
            **static_meta,
            "epoch": ep,
            "train_loss": float(avg_loss),
            "val_f1_anomaly": float(f1),
            "val_confusion_matrix": cm.tolist(),
            "val_classification_report": report,
            "current_lr": float(current_lr),
            "checkpoint_path": ckpt_path,
        }

        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4)
        print(f"Saved metadata for epoch {ep} to: {meta_path}")

        # -----------------------------
        # UPDATE BEST MODEL
        # -----------------------------
        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_size": train_ds.vocab_size,
                    "config": static_meta,
                    "best_val_f1": float(best_val_f1),
                    "best_epoch": ep,
                },
                best_path,
            )
            print(
                f"  -> New best model saved to {best_path} "
                f"(F1={best_val_f1:.4f})"
            )

    print("Training done. Best val F1:", best_val_f1)
    return best_path


def eval_test(
    device: torch.device,
    ckpt_path: str,
):
    """
    Evaluate a trained model on the test split.

    Parameters
    ----------
    device : torch.device
    ckpt_path : str
        Path to checkpoint file (.pth).

    Returns
    -------
    labels_np : np.ndarray
    preds_np  : np.ndarray
    scores_np : np.ndarray
        Anomaly probabilities P(y=1 | x).
    cm        : np.ndarray
        Confusion matrix.
    report    : str
        Classification report.
    """
    test_ds = HonickyHDFSDataset(split="test", normal_only=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
    )

    ckpt = torch.load(ckpt_path, map_location=device)
    vocab_size = ckpt["vocab_size"]
    config = ckpt.get("config", None)

    if config is None:
        # Fallback: use current globals (only if you KNOW they match)
        print(
            "[WARNING] No config in checkpoint; using "
            "current global hyperparameters."
        )
        d_model = D_MODEL
        embed_dim = EMBED_DIM
        latent_dim = LATENT_DIM
        nhead = NHEAD
        num_layers = NUM_LAYERS
        dim_ff = DIM_FF
        dropout = DROPOUT
        pad_idx = PAD_IDX
    else:
        # Use the exact hyperparameters that were used at training time
        d_model = config["d_model"]
        embed_dim = config["embed_dim"]
        latent_dim = config["latent_dim"]
        nhead = config["nhead"]
        num_layers = config["num_layers"]
        dim_ff = config["dim_ff"]
        dropout = config["dropout"]
        pad_idx = config.get("pad_idx", PAD_IDX)

    print("Loaded checkpoint hyperparams:")
    print(
        f"  d_model={d_model}, embed_dim={embed_dim}, "
        f"latent_dim={latent_dim}, nhead={nhead}, "
        f"num_layers={num_layers}, dim_ff={dim_ff}, "
        f"dropout={dropout}"
    )

    model = LTAnomalyHybridClassifier(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        d_model=d_model,
        latent_dim=latent_dim,
        nhead=nhead,
        num_layers=num_layers,
        dim_ff=dim_ff,
        dropout=dropout,
        pad_idx=pad_idx,
        num_classes=2,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    model.eval()
    all_preds = []
    all_labels = []
    all_scores = []  # anomaly probabilities P(y=1)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test"):
            ids = batch.ids.to(device)
            mask = batch.mask.to(device)
            labels = batch.labels.to(device)

            logits = model(ids, mask)  # (B, 2)
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(y=1 | x)
            preds = logits.argmax(dim=1)  # predicted class

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_scores.append(probs.cpu())

    preds_cat = torch.cat(all_preds)
    labels_cat = torch.cat(all_labels)
    scores_cat = torch.cat(all_scores)

    labels_np = labels_cat.numpy()
    preds_np = preds_cat.numpy()
    scores_np = scores_cat.numpy()

    cm = confusion_matrix(labels_np, preds_np)
    report = classification_report(
        labels_np,
        preds_np,
        target_names=["Normal", "Anomaly"],
        digits=4,
        zero_division=0,
    )

    print("Test confusion matrix:\n", cm)
    print("Test classification report:\n", report)

    return labels_np, preds_np, scores_np, cm, report


def plot_anomaly_histogram(
    scores,
    labels=None,
    threshold=None,
    title="Anomaly Score Distribution",
    output_path=None,
    bins=80,
):
    """
    Plot histogram of anomaly scores, optionally split by labels,
    and draw a vertical threshold line.

    Parameters
    ----------
    scores : array-like of float
        Anomaly scores, one per sample (e.g. P(y=1 | x)).
    labels : array-like of int or None
        Optional labels (0 = normal, 1 = anomaly).
        If None, plot all scores together.
    threshold : float or None
        Optional threshold value; draws a vertical line if not None.
    title : str
        Title for the plot.
    output_path : str or None
        If given, save the figure to this path. If None, just show() it.
    bins : int
        Number of histogram bins.
    """
    scores = np.asarray(scores, dtype=float)

    sns.set(style="whitegrid")
    plt.figure(figsize=(8, 5))

    if labels is not None:
        labels = np.asarray(labels)
        normal_scores = scores[labels == 0]
        anomaly_scores = scores[labels == 1]

        # Plot normals
        if normal_scores.size > 0:
            plt.hist(
                normal_scores,
                bins=bins,
                alpha=0.6,
                color="green",
                label=f"Normal (n={normal_scores.size})",
            )

        # Plot anomalies
        if anomaly_scores.size > 0:
            plt.hist(
                anomaly_scores,
                bins=bins,
                alpha=0.6,
                color="red",
                label=f"Anomaly (n={anomaly_scores.size})",
            )
    else:
        # No labels: plot all scores in one color
        plt.hist(
            scores,
            bins=bins,
            alpha=0.7,
            color="blue",
            label=f"All samples (n={scores.size})",
        )

    # Threshold line
    if threshold is not None:
        plt.axvline(
            threshold,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=f"Threshold = {threshold:.4f}",
        )

    plt.title(title)
    plt.xlabel("Anomaly Probability")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"[plot_anomaly_histogram] Saved to {output_path}")
    else:
        plt.show()


def eval_and_plot_experiment(
    device: torch.device,
    d_model_value: int,
    ckpt_root: str,
    out_prefix: str,
    threshold: float = 0.5,
    bins: int = 80,
):
    """
    Helper to evaluate a given checkpoint root and plot anomaly histogram.

    Parameters
    ----------
    device : torch.device
    d_model_value : int
        d_model used in this experiment (for logging / titles).
    ckpt_root : str
        Directory that contains 'ltanomaly_honicky_best.pth'.
    out_prefix : str
        Prefix for the output histogram PNG.
    threshold : float
        Anomaly probability threshold line.
    bins : int
        Number of histogram bins.
    """
    best_ckpt = os.path.join(ckpt_root, "ltanomaly_honicky_best.pth")
    print(f"Evaluating {best_ckpt} (d_model={d_model_value})")

    labels_np, preds_np, scores_np, cm, report = eval_test(device, best_ckpt)

    title = f"Anomaly Distribution: Experiment 1 (d_model={d_model_value})"
    out_path = f"{out_prefix}_anomaly_prob_hist_{d_model_value}.png"

    plot_anomaly_histogram(
        scores=scores_np,
        labels=labels_np,
        threshold=threshold,
        title=title,
        output_path=out_path,
        bins=bins,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Training (uncomment if you want to train instead of just evaluate)
    # best_ckpt = train_model(device)

    # Evaluation of pretrained models with different d_model values
    eval_and_plot_experiment(
        device=device,
        d_model_value=D_MODEL,
        ckpt_root=f"./exp1_ltanomaly_honicky_ckpt_d_model_{D_MODEL}",
        out_prefix="exp1",
        threshold=0.5,
        bins=80,
    )


if __name__ == "__main__":
    main()
