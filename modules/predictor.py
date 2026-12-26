"""Multilingual Transformer fake news predictor.

Supports TWO modes automatically:
1. Local Fine-Tuned Mode:
   If you save your own fine-tuned XLM-RoBERTa / mBERT model files inside
   the `models/` folder (with a `config.json`), this module loads it directly.
2. Pretrained Multilingual Mode (default out-of-the-box):
   If `models/` is empty, it uses `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`
   (a multilingual Transformer trained on 100+ languages) via zero-shot NLI.
"""

import os
from pathlib import Path
from typing import Dict, Optional

# Silence harmless Windows symlink warning from Hugging Face Hub cache
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    DEFAULT_MULTILINGUAL_MODEL,
    MAX_TOKEN_LENGTH,
    MODELS_DIR,
    ZERO_SHOT_FAKE_HYPOTHESIS,
    ZERO_SHOT_REAL_HYPOTHESIS,
)


def has_local_finetuned_model(models_dir: Path = MODELS_DIR) -> bool:
    """Return True if a saved fine-tuned Hugging Face model exists locally."""
    return (models_dir / "config.json").exists()


class FakeNewsPredictor:
    """Loads a multilingual Transformer once and classifies news as Real or Fake."""

    def __init__(
        self,
        model_name: str = DEFAULT_MULTILINGUAL_MODEL,
        models_dir: Path = MODELS_DIR,
    ):
        self.models_dir = Path(models_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if has_local_finetuned_model(self.models_dir):
            self.model_mode = "local_finetuned"
            self.model_source = str(self.models_dir)
            self.model_name = f"Local Fine-Tuned ({self.models_dir.name})"
        else:
            self.model_mode = "pretrained_zero_shot"
            self.model_source = model_name
            self.model_name = model_name

        self.tokenizer = None
        self.model = None
        self._entailment_idx = 0
        self._contradiction_idx = 2

    def load_model(self) -> None:
        """Download (first time only) and load the tokenizer and model into memory."""
        if self.model is not None and self.tokenizer is not None:
            return  # Already loaded

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_source
        )
        self.model.to(self.device)
        self.model.eval()  # Inference mode (faster, no training gradients)

        # Read entailment/contradiction index dynamically for NLI zero-shot models
        if self.model_mode == "pretrained_zero_shot":
            label2id = {
                str(k).lower(): int(v)
                for k, v in (self.model.config.label2id or {}).items()
            }
            self._entailment_idx = label2id.get("entailment", 0)
            self._contradiction_idx = label2id.get("contradiction", 2)

    def _predict_zero_shot(self, text: str) -> Dict[str, float]:
        """Classify text using multilingual NLI entailment vs contradiction."""
        premises = [text, text]
        hypotheses = [ZERO_SHOT_REAL_HYPOTHESIS, ZERO_SHOT_FAKE_HYPOTHESIS]

        inputs = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits  # shape: (2, num_labels)

        # Compare (entailment - contradiction) score for Real vs Fake hypothesis
        entail_vs_contra = (
            logits[:, self._entailment_idx] - logits[:, self._contradiction_idx]
        )
        probs = torch.softmax(entail_vs_contra, dim=0).cpu().tolist()

        return {
            "real_prob": probs[0],
            "fake_prob": probs[1],
        }

    def _predict_finetuned(self, text: str) -> Dict[str, float]:
        """Classify text using a locally fine-tuned Real/Fake Transformer."""
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[0]

        probs = torch.softmax(logits, dim=0).cpu().tolist()
        id2label = self.model.config.id2label or {0: "REAL", 1: "FAKE"}

        fake_idx = 1
        real_idx = 0
        for idx, raw_name in id2label.items():
            name = str(raw_name).lower()
            if any(tag in name for tag in ("fake", "false", "hoax", "misinfo")):
                fake_idx = int(idx)
            elif any(tag in name for tag in ("real", "true", "legit", "reliable")):
                real_idx = int(idx)

        return {
            "real_prob": probs[real_idx],
            "fake_prob": probs[fake_idx],
        }

    def predict(self, text: str) -> Dict[str, object]:
        """Run fake news prediction on cleaned text.

        Args:
            text: Cleaned news headline or article text.

        Returns:
            Dictionary with label ('Real' or 'Fake'), confidence percentage,
            individual probabilities, model mode, and model name.
        """
        self.load_model()

        if self.model_mode == "local_finetuned":
            scores = self._predict_finetuned(text)
        else:
            scores = self._predict_zero_shot(text)

        fake_pct = round(scores["fake_prob"] * 100, 1)
        real_pct = round(100.0 - fake_pct, 1)

        if fake_pct >= real_pct:
            label = "Fake"
            confidence = fake_pct
        else:
            label = "Real"
            confidence = real_pct

        return {
            "label": label,
            "confidence_score": confidence,
            "real_probability": real_pct,
            "fake_probability": fake_pct,
            "model_mode": self.model_mode,
            "model_name": self.model_name,
        }

    def infer_nli_batch(self, pairs: list) -> list:
        """Run Natural Language Inference on (premise, hypothesis) pairs.

        Reuses the already-loaded Transformer model in RAM so the Fact
        Verification Engine adds ZERO extra memory overhead!

        Returns a list of dicts with 'entailment', 'neutral', 'contradiction'
        probabilities (each 0.0 to 1.0). Returns empty list if the active
        model is a binary Real/Fake fine-tuned model without NLI labels.
        """
        if not pairs:
            return []
        self.load_model()

        label2id = {
            str(k).lower(): int(v)
            for k, v in (self.model.config.label2id or {}).items()
        }
        if "entailment" not in label2id or "contradiction" not in label2id:
            return []

        ent_idx = label2id["entailment"]
        con_idx = label2id["contradiction"]
        neu_idx = label2id.get("neutral", -1)

        premises = [str(p) for p, _ in pairs]
        hypotheses = [str(h) for _, h in pairs]

        inputs = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        results = []
        for row in probs:
            results.append({
                "entailment": float(row[ent_idx]),
                "contradiction": float(row[con_idx]),
                "neutral": float(row[neu_idx]) if neu_idx >= 0 else 0.0,
            })
        return results


# Cached singleton instance so the model is loaded only once per session
_cached_predictor: Optional[FakeNewsPredictor] = None


def get_predictor() -> FakeNewsPredictor:
    """Return a shared FakeNewsPredictor instance."""
    global _cached_predictor
    if _cached_predictor is None:
        _cached_predictor = FakeNewsPredictor()
    return _cached_predictor
