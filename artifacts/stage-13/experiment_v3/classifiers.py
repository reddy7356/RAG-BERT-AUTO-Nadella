"""
Lightweight logistic regression classifiers for comorbidity detection.
"""

import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict
import math

from retrieval_engines import TFIDFVectorizer

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

class LogisticClassifier:
    def __init__(self, input_dim: int, lr: float = 0.05, weight_decay: float = 0.01,
                 seed: int = 0):
        self.input_dim = input_dim
        self.lr = lr
        self.weight_decay = weight_decay
        rng = np.random.RandomState(seed)
        self.weights = rng.randn(input_dim).astype(np.float32) * 0.01
        self.bias = np.float32(0.0)

    def forward(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.weights + self.bias
        return _sigmoid(logits)

    def train_step(self, X: np.ndarray, labels: np.ndarray, alpha: float = 0.3) -> float:
        probs = self.forward(X)
        eps = 1e-7
        probs_c = np.clip(probs, eps, 1 - eps)
        fn_mask = (labels == 1).astype(float)
        sample_weights = 1.0 + alpha * fn_mask
        bce = -(labels * np.log(probs_c) + (1 - labels) * np.log(1 - probs_c))
        loss = float(np.mean(sample_weights * bce))
        grad_logits = sample_weights * (probs_c - labels) / len(labels)
        grad_w = X.T @ grad_logits + self.weight_decay * self.weights
        grad_b = float(np.sum(grad_logits))
        self.weights -= self.lr * grad_w.astype(np.float32)
        self.bias -= np.float32(self.lr * grad_b)
        return loss

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

class AsymmetricClassifier(LogisticClassifier):
    def __init__(self, input_dim: int, lr: float = 0.05, weight_decay: float = 0.01,
                 fn_penalty_weight: float = 2.0, seed: int = 0):
        super().__init__(input_dim, lr, weight_decay, seed)
        self.fn_penalty_weight = fn_penalty_weight
        self.pos_bias = np.float32(0.1)

    def forward(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.weights + self.bias + self.pos_bias
        return _sigmoid(logits)

    def train_step(self, X: np.ndarray, labels: np.ndarray, alpha: float = 0.3) -> float:
        probs = self.forward(X)
        eps = 1e-7
        probs_c = np.clip(probs, eps, 1 - eps)
        gamma = 2.0
        fn_mask = (labels == 1).astype(float)
        fp_mask = (labels == 0).astype(float)
        focal_pos = (1.0 - probs_c) ** gamma
        focal_neg = probs_c ** gamma
        sample_weights = (
            fn_mask * self.fn_penalty_weight * focal_pos
            + fp_mask * 1.0 * focal_neg
        )
        sample_weights = np.where(sample_weights == 0.0, 1.0, sample_weights)
        bce = -(labels * np.log(probs_c) + (1 - labels) * np.log(1 - probs_c))
        loss = float(np.mean(sample_weights * bce))
        grad_logits = sample_weights * (probs_c - labels) / len(labels)
        grad_w = X.T @ grad_logits + self.weight_decay * self.weights
        grad_b = float(np.sum(grad_logits))
        self.weights -= self.lr * grad_w.astype(np.float32)
        self.bias -= np.float32(self.lr * grad_b)
        self.pos_bias -= np.float32(self.lr * grad_b)
        return loss

class RAGFeatureExtractor:
    def __init__(self, vectorizer: TFIDFVectorizer, use_temporal: bool = False):
        self.vectorizer = vectorizer
        self.use_temporal = use_temporal
        self.n_temporal = 2 if use_temporal else 0

    @property
    def feature_dim(self) -> int:
        return len(self.vectorizer.vocab) + self.n_temporal

    def extract(self, query: str, passages: List[Dict],
                temporal_feat: Optional[np.ndarray] = None) -> np.ndarray:
        parts = [query] + [p.get("text", "") for p in passages[:3]]
        combined = " ".join(parts)
        vec = self.vectorizer.transform([combined])[0]
        if self.use_temporal:
            if temporal_feat is not None:
                return np.concatenate([vec, temporal_feat.astype(np.float32)])
            else:
                return np.concatenate([vec, np.zeros(self.n_temporal, dtype=np.float32)])
        return vec

    def extract_batch(self, queries: List[str], retrieved_list: List[List[Dict]],
                      temporal_list: Optional[List] = None) -> np.ndarray:
        feats = []
        for i, (q, passages) in enumerate(zip(queries, retrieved_list)):
            tf = temporal_list[i] if temporal_list is not None else None
            feats.append(self.extract(q, passages, tf))
        return np.stack(feats, axis=0)