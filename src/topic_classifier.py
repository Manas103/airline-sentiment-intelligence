"""Zero-shot topic classification for airline reviews using NLI-based models."""
from typing import Dict, List
from transformers import pipeline

TOPICS = ["flight delay", "crew and staff", "customer service", "food and beverage",
          "seat comfort", "boarding process", "baggage handling"]

TOPIC_KEYS = ["delay", "crew", "service", "food", "comfort", "boarding", "baggage"]


class TopicClassifier:
    """Multi-label zero-shot topic classifier using a cross-encoder NLI model.

    Uses facebook/bart-large-mnli by default; swap for a lighter model (e.g.,
    cross-encoder/nli-deberta-v3-small) for faster inference on CPU.
    """

    def __init__(self, model: str = "facebook/bart-large-mnli", threshold: float = 0.40):
        self.clf = pipeline("zero-shot-classification", model=model, multi_label=True)
        self.threshold = threshold

    def classify(self, text: str) -> Dict[str, float]:
        """Return a dict mapping each topic key to its probability score."""
        result = self.clf(text, candidate_labels=TOPICS)
        label_to_score = dict(zip(result["labels"], result["scores"]))
        out = {}
        for topic_label, key in zip(TOPICS, TOPIC_KEYS):
            out[key] = round(label_to_score.get(topic_label, 0.0), 4)
        return out

    def classify_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        results = self.clf(texts, candidate_labels=TOPICS, batch_size=16)
        if isinstance(results, dict):
            results = [results]
        out = []
        for result in results:
            label_to_score = dict(zip(result["labels"], result["scores"]))
            row = {}
            for topic_label, key in zip(TOPICS, TOPIC_KEYS):
                row[key] = round(label_to_score.get(topic_label, 0.0), 4)
            out.append(row)
        return out

    def get_active_topics(self, scores: Dict[str, float]) -> List[str]:
        """Return topic keys whose score exceeds the threshold."""
        return [k for k, v in scores.items() if v >= self.threshold]
