# RP_code
# HDFS Hybrid Transformer + BLSTM Experiments

This repo contains a set of experiments on the Honicky HDFS log datasets using:

- A hybrid **Transformer + BLSTM classifier** on tokenized log IDs.
- A hybrid **sequence autoencoder** on **SBERT-per-event embeddings**.
- A third experiment variant with extended SBERT features and slightly different splitting / thresholding.

The general theme: sequence models with attention + BLSTM, masked pooling, and anomaly detection via either cross-entropy or reconstruction-based scores.

---

## Repo structure (scripts)

### 1. LTAnomaly-style Hybrid Classifier (Exp1)

**File:** `train_ltanomaly_hybrid_classifier.py` (your first script)

**Data source:**

- HuggingFace dataset: `honicky/hdfs-logs-encoded-blocks`
- Columns:
  - `tokenized_block`: `List[int]` (event IDs)
  - `label`: `"Normal"` / `"Anomaly"` (or 0 / 1)

**Model:**

- Token IDs → embedding → linear projection to `d_model` → positional encoding
- Stack of `BLSTMTransformerBlock`:
  - Multi-head self-attention (with key padding mask)
  - BLSTM
  - FFN + residual + LayerNorm
- Bottleneck linear layer `d_model → latent_dim`
- Masked mean pooling over time
- Linear classifier → 2-class logits

**Features:**

- Cross-entropy training with class weights (for class imbalance).
- Gradient clipping (`MAX_GRAD_NORM`).
- LR warmup + cosine decay (`CosineAnnealingLR`).
- Separate **train / validation / test** splits from the HF dataset.
- Per-epoch checkpoint (`.pth`) + JSON metadata:
  - loss, F1, confusion matrix, classification report, LR, etc.
- A separate **best checkpoint** based on validation F1 (Anomaly).
- Histogram plots of anomaly probabilities from the trained classifier for different `d_model` values.

**Typical usage:**

- Train:
  ```bash
  python train_ltanomaly_hybrid_classifier.py
