"""DistilBERT fine-tuning for 3-class airline sentiment classification."""
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EvalPrediction,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

LABEL2ID = {"positive": 0, "neutral": 1, "negative": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128


class ReviewDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def load_data(csv_path: str) -> Tuple[List[str], List[int]]:
    df = pd.read_csv(csv_path)
    texts = df["text"].tolist()
    labels = [LABEL2ID[s] for s in df["sentiment"]]
    return texts, labels


def compute_metrics(pred: EvalPrediction) -> Dict[str, float]:
    logits, labels = pred.predictions, pred.label_ids
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def train(
    data_path: str = "data/reviews.csv",
    output_dir: str = "models/sentiment",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 2e-5,
):
    texts, labels = load_data(data_path)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LEN)
    val_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=MAX_LEN)

    train_ds = ReviewDataset(train_enc, train_labels)
    val_ds = ReviewDataset(val_enc, val_labels)

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics = trainer.evaluate()
    print(f"\nFinal eval metrics: {json.dumps(metrics, indent=2)}")

    # Print full classification report on val set
    val_preds = np.argmax(trainer.predict(val_ds).predictions, axis=-1)
    print("\nClassification Report:")
    print(classification_report(val_labels, val_preds, target_names=list(LABEL2ID.keys())))

    Path(f"{output_dir}/metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


class SentimentClassifier:
    """Inference wrapper around the fine-tuned DistilBERT model."""

    def __init__(self, model_dir: str = "models/sentiment"):
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def predict(self, texts: List[str]) -> List[Dict]:
        encodings = self.tokenizer(
            texts, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**encodings).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        results = []
        for prob_row in probs:
            pred_id = int(np.argmax(prob_row))
            results.append({
                "label": ID2LABEL[pred_id],
                "score": float(prob_row[pred_id]),
                "scores": {ID2LABEL[i]: float(p) for i, p in enumerate(prob_row)},
            })
        return results

    def predict_one(self, text: str) -> Dict:
        return self.predict([text])[0]
