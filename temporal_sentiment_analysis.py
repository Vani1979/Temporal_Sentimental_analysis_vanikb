"""
Temporal Sentiment Analysis using BERT + Mamba + Classification
================================================================
Architecture:
  1. BERT  — contextual token embeddings
  2. Mamba — state-space model for temporal sequence modelling
  3. Classifier — multi-class sentiment head (Negative / Neutral / Positive)

Dependencies:
    pip install torch transformers mamba-ssm einops datasets scikit-learn tqdm matplotlib

Note: mamba-ssm requires a CUDA-capable GPU (sm_80+).
      For CPU-only testing, set USE_MAMBA=False to fall back to a Bi-LSTM temporal encoder.
"""

import math
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup
from torch.optim import AdamW

# ─── toggle ──────────────────────────────────────────────────────────────────
USE_MAMBA = torch.cuda.is_available()          # auto-detect GPU
DEVICE    = torch.device("cuda" if USE_MAMBA else "cpu")
NUM_LABELS = 3                                 # 0=Negative  1=Neutral  2=Positive
LABEL_MAP  = {0: "Negative", 1: "Neutral", 2: "Positive"}

print(f"[info] Device : {DEVICE}  |  Mamba encoder : {USE_MAMBA}")

# ─── 1.  Mamba Temporal Encoder ──────────────────────────────────────────────
if USE_MAMBA:
    try:
        from mamba_ssm import Mamba

        class MambaTemporalEncoder(nn.Module):
            """
            Stack of Mamba SSM blocks for sequential (temporal) modelling.
            Input  : (batch, seq_len, d_model)
            Output : (batch, seq_len, d_model)
            """
            def __init__(self, d_model: int, n_layers: int = 2,
                         d_state: int = 16, d_conv: int = 4, expand: int = 2):
                super().__init__()
                self.layers = nn.ModuleList([
                    Mamba(d_model=d_model, d_state=d_state,
                          d_conv=d_conv, expand=expand)
                    for _ in range(n_layers)
                ])
                self.norm = nn.LayerNorm(d_model)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = x + layer(x)          # residual
                return self.norm(x)

    except ImportError:
        print("[warn] mamba-ssm not installed – falling back to BiLSTM")
        USE_MAMBA = False


if not USE_MAMBA:
    class MambaTemporalEncoder(nn.Module):
        """
        CPU-friendly Bi-LSTM fallback that mimics Mamba's IO signature.
        Input  : (batch, seq_len, d_model)
        Output : (batch, seq_len, d_model)
        """
        def __init__(self, d_model: int, n_layers: int = 2, **kwargs):
            super().__init__()
            self.rnn  = nn.LSTM(d_model, d_model // 2, num_layers=n_layers,
                                batch_first=True, bidirectional=True,
                                dropout=0.1 if n_layers > 1 else 0.0)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.rnn(x)
            return self.norm(out)


# ─── 2.  Temporal Attention Pooling ──────────────────────────────────────────
class TemporalAttentionPool(nn.Module):
    """
    Learns a soft attention mask over the time-steps and returns
    a single weighted-sum vector.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x   : (B, T, D)
        # mask: (B, T)  — 1 = real token, 0 = padding
        logits = self.score(x).squeeze(-1)          # (B, T)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(logits, dim=-1)     # (B, T)
        return (weights.unsqueeze(-1) * x).sum(dim=1)  # (B, D)


# ─── 3.  Full Model ──────────────────────────────────────────────────────────
class TemporalSentimentModel(nn.Module):
    """
    BERT  →  Temporal Encoder (Mamba / BiLSTM)  →  Attention Pool  →  Classifier
    """
    def __init__(self,
                 bert_name  : str = "bert-base-uncased",
                 n_labels   : int = NUM_LABELS,
                 mamba_layers: int = 2,
                 dropout    : float = 0.2):
        super().__init__()
        # --- BERT backbone ------------------------------------------------
        self.bert     = BertModel.from_pretrained(bert_name)
        d_model       = self.bert.config.hidden_size   # 768

        # --- Temporal encoder (Mamba or BiLSTM) ---------------------------
        self.temporal = MambaTemporalEncoder(d_model=d_model,
                                             n_layers=mamba_layers)

        # --- Attention pooling --------------------------------------------
        self.pool     = TemporalAttentionPool(d_model)

        # --- Classification head ------------------------------------------
        self.dropout  = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_labels),
        )

    def forward(self,
                input_ids      : torch.Tensor,
                attention_mask : torch.Tensor,
                token_type_ids : Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. BERT contextual embeddings
        bert_out = self.bert(input_ids=input_ids,
                             attention_mask=attention_mask,
                             token_type_ids=token_type_ids)
        seq_out = bert_out.last_hidden_state          # (B, T, 768)

        # 2. Mamba / BiLSTM temporal modelling
        temporal_out = self.temporal(seq_out)         # (B, T, 768)

        # 3. Attention-weighted pooling
        pooled = self.pool(temporal_out, mask=attention_mask)  # (B, 768)
        pooled = self.dropout(pooled)

        # 4. Classification
        logits = self.classifier(pooled)              # (B, n_labels)
        return logits, pooled


# ─── 4.  Dataset ─────────────────────────────────────────────────────────────
class SentimentDataset(Dataset):
    """
    Expects a list of (text, label) tuples.
    label: 0=Negative, 1=Neutral, 2=Positive
    """
    def __init__(self, samples: List[Tuple[str, int]],
                 tokenizer, max_len: int = 128):
        self.samples   = samples
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        enc = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids"     : enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc.get("token_type_ids",
                                      torch.zeros(self.max_len, dtype=torch.long)).squeeze(0),
            "label"         : torch.tensor(label, dtype=torch.long),
        }


# ─── 5.  Trainer ─────────────────────────────────────────────────────────────
class Trainer:
    def __init__(self, model, train_loader, val_loader,
                 lr=2e-5, epochs=3, warmup_ratio=0.1):
        self.model        = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.epochs       = epochs

        total_steps   = len(train_loader) * epochs
        warmup_steps  = int(total_steps * warmup_ratio)

        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps)
        self.criterion = nn.CrossEntropyLoss()

        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

    def _run_epoch(self, loader, training: bool):
        self.model.train(training)
        total_loss, correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for batch in loader:
                ids  = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                ttids= batch["token_type_ids"].to(DEVICE)
                lbls = batch["label"].to(DEVICE)

                logits, _ = self.model(ids, mask, ttids)
                loss      = self.criterion(logits, lbls)

                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.scheduler.step()

                total_loss += loss.item() * ids.size(0)
                preds       = logits.argmax(dim=-1)
                correct    += (preds == lbls).sum().item()
                total      += ids.size(0)

        return total_loss / total, correct / total

    def train(self):
        for epoch in range(1, self.epochs + 1):
            tr_loss, _       = self._run_epoch(self.train_loader, True)
            val_loss, val_acc = self._run_epoch(self.val_loader, False)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            print(f"Epoch {epoch}/{self.epochs}  "
                  f"train_loss={tr_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  "
                  f"val_acc={val_acc:.4f}")
        return self.history


# ─── 6.  Inference helper ────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, tokenizer, texts: List[str],
            max_len: int = 128, batch_size: int = 16) -> List[dict]:
    model.eval()
    results = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i: i + batch_size]
        enc = tokenizer(chunk, max_length=max_len, padding="max_length",
                        truncation=True, return_tensors="pt")
        ids  = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)
        ttids= enc.get("token_type_ids",
                       torch.zeros_like(ids)).to(DEVICE)

        logits, _ = model(ids, mask, ttids)
        probs  = F.softmax(logits, dim=-1).cpu()
        labels = probs.argmax(dim=-1).tolist()

        for text, label, prob in zip(chunk, labels, probs):
            results.append({
                "text"      : text,
                "sentiment" : LABEL_MAP[label],
                "confidence": round(prob[label].item(), 4),
                "scores"    : {LABEL_MAP[k]: round(prob[k].item(), 4)
                               for k in range(NUM_LABELS)},
            })
    return results


# ─── 7.  Quick demo ──────────────────────────────────────────────────────────
def demo():
    """
    Tiny smoke-test on synthetic data so you can verify the pipeline
    end-to-end without a real dataset.
    """
    from sklearn.model_selection import train_test_split

    # synthetic data (text, label)
    raw = [
        ("The product is absolutely amazing!", 2),
        ("Terrible experience, never buying again.", 0),
        ("It's okay, nothing special.", 1),
        ("I love this so much, highly recommend!", 2),
        ("Worst purchase of my life.", 0),
        ("Decent quality for the price.", 1),
        ("Outstanding customer service and fast delivery.", 2),
        ("Broke after one week. Very disappointed.", 0),
        ("Average product, meets basic expectations.", 1),
        ("Pure joy using this every single day.", 2),
        ("Complete waste of money.", 0),
        ("Neither good nor bad, just mediocre.", 1),
    ] * 8   # replicate to get a slightly larger toy set

    train_data, val_data = train_test_split(raw, test_size=0.2, random_state=42)

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    train_ds  = SentimentDataset(train_data, tokenizer, max_len=64)
    val_ds    = SentimentDataset(val_data,   tokenizer, max_len=64)
    train_dl  = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_dl    = DataLoader(val_ds,   batch_size=8, shuffle=False)

    model   = TemporalSentimentModel()
    trainer = Trainer(model, train_dl, val_dl, lr=2e-5, epochs=2)
    history = trainer.train()

    # inference demo
    test_texts = [
        "I can't believe how good this is!",
        "Awful. Would not recommend to anyone.",
        "It's fine. Does what it says.",
    ]
    preds = predict(model, tokenizer, test_texts)
    print("\n── Inference Results ──")
    for p in preds:
        print(f"  [{p['sentiment']:8s} | {p['confidence']:.2%}]  {p['text']}")

    return model, tokenizer, history


if __name__ == "__main__":
    demo()
