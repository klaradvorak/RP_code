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

  (In the script) main() can be toggled to:

Train (train_model(device))

Evaluate pre-trained checkpoints and plot histograms for different d_model configs.

2. Hybrid Autoencoder on SBERT-per-event (Exp2)

File: train_honicky_hybrid_ae.py

Data source:

Local HF dataset built by build_honicky_sbert_per_event.py:

honicky_sbert_per_event/train

honicky_sbert_per_event/validation

honicky_sbert_per_event/test

Columns:

block_id: str

anomaly: int (0/1)

seq_embeddings: List[List[float]] (sequence length S, embedding dim 384)

Dataset logic:

HonickySbertSeqDataset(split, normal_only):

When normal_only=True, keeps only anomaly == 0 samples (for AE training).

Sequences are padded/truncated to MAX_SEQ_LEN and zero-padded.

Padding mask is derived from zero rows.

Model:

HybridAutoencoder:

Input (SBERT 384-dim) → Linear(INPUT_DIM → d_model) → positional encoding.

Encoder: NUM_LAYERS blocks of BLSTMTransformerBlock.

Bottleneck: d_model → latent_dim → d_model.

Decoder: same stack of blocks.

Output: Linear(d_model → INPUT_DIM).

Loss / scoring:

hybrid_recon_loss:

Masked MSE over all dims.

alpha * masked cosine loss over SBERT dims only.

compute_scores:

Per-sequence anomaly score = MSE_seq + alpha * cosine_loss_seq.

For evaluation:

Threshold = mean(score) + k * std(score) for each k in K_VALUES.

Training:

Train only on normal samples (normal_only=True for train split).

Validation uses full validation split (normals + anomalies).

LR warmup + cosine schedule, gradient clipping.

Saves per-epoch checkpoints + metadata.

Best model selected by F1 (Anomaly) on validation scores with PRIMARY_K.

Evaluation:

eval_test(device, ckpt_path):

Evaluates on test split for all K_VALUES.

Prints confusion matrix + precision/recall/F1.

Saves histograms of anomaly scores for each k.

Typical usage:

Train:

python train_honicky_hybrid_ae.py


Evaluate a best checkpoint on test:

# inside main() or directly:
python train_honicky_hybrid_ae.py  # with eval_test() hooked up

3. Hybrid Autoencoder with Extended Features (Exp3)

File: exp3_honicky_s_bert_CE_AE.py

Data source:

Local HF dataset:
exp3_hdfs_v1_sbert_seq_embedding_dataset_fixed_time

train

test

Columns:

block_id: str

anomaly: int (0/1)

seq_features: List[List[float]] (S, 394) — SBERT + extra features (e.g., time).

Model:

Same HybridAutoencoder architecture as Exp2, but:

INPUT_DIM = 394, D_MODEL often larger (e.g., 192).

Positional enc, BLSTM + attention blocks, bottleneck, decoder.

Training setup:

train_model():

Currently uses:

train split for training (all samples, not only normals).

test split as a validation proxy (for model selection).

Same training loop pattern as Exp2:

Warmup + cosine LR

Hybrid reconstruction loss

F1-based model selection with PRIMARY_K (often 0.0 here, i.e. thr = mean).

Checkpoints written under:

exp3_hybrid_ae_ckpt_{D_MODEL}.

Evaluation:

eval_test(device, ckpt_path):

Loads best checkpoint.

Computes scores on the test split.

For each k in K_VALUES:

thr = mean(scores) + k * std(scores)

Computes confusion matrix, precision, recall, F1.

Saves:

Full anomaly score histogram.

“Zoomed” histogram in a specific score band (e.g. 0.1–0.5).

Typical usage:

Train from scratch:

python exp3_honicky_s_bert_CE_AE.py
# with train_model(device) enabled in main()


Resume training:

# in main()
best_ckpt = train_model(
    device,
    resume=True,
    resume_path=f"{CHECKPOINT_DIR}/exp3_hybrid_ae_epoch_015.pth",
)


Evaluate best checkpoint:

python exp3_honicky_s_bert_CE_AE.py
# main() calls eval_test() with best_ckpt by default

Environment / Dependencies

You’ll need at least:

Python ≥ 3.9

PyTorch (CPU or CUDA build)

HuggingFace datasets

NumPy

scikit-learn

matplotlib

seaborn

tqdm

Example install (CPU-only):

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install datasets numpy scikit-learn matplotlib seaborn tqdm

