"""Classification models."""
import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict
from retrieval import TFIDFVectorizer

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

class LogisticClassifier:
    def __init__(self, input_dim: int, lr: float = 0.05, weight_decay: float = 0.01):
        self.input_dim = input_dim
        self.lr = lr
        self.weight_decay = weight_decay
        rng = np.random.RandomState(42)
        self.weights = rng.randn(input_dim).astype(np.float32) * 0.01
        self.bias = np.float32(0.0)

    def forward(self, X):
        return _sigmoid(X @ self.weights + self.bias)

    def train_step(self, X, labels, alpha=0.5):
        probs = self.forward(X)
        eps = 1e-7
        probs_c = np.clip(probs, eps, 1 - eps)
        fn_mask = (labels == 1).astype(float)
        sample_weights = 1.0 + alpha * fn_mask
        grad_logits = sample_weights * (probs_c - labels) / len(labels)
        grad_w = X.T @ grad_logits + self.weight_decay * self.weights
        grad_b = float(np.sum(grad_logits))
        self.weights -= self.lr * grad_w
        self.bias -= np.float32(self.lr * grad_b)
        bce = -(labels * np.log(probs_c) + (1 - labels) * np.log(1 - probs_c))
        return float(np.mean(sample_weights * bce))

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

class AsymmetricSafetyClassifier(LogisticClassifier):
    def __init__(self, input_dim, lr=0.05, weight_decay=0.01, fn_penalty_weight=2.0):
        super().__init__(input_dim, lr, weight_decay)
        self.fn_penalty_weight = fn_penalty_weight
        self.pos_bias = np.float32(0.1)

    def forward(self, X):
        return _sigmoid(X @ self.weights + self.bias + self.pos_bias)

    def train_step(self, X, labels, alpha=0.5):
        probs = self.forward(X)
        eps = 1e-7
        probs_c = np.clip(probs, eps, 1 - eps)
        gamma = 2.0
        fn_mask = (labels == 1).astype(float)
        fp_mask = (labels == 0).astype(float)
        focal_pos = (1.0 - probs_c) ** gamma
        focal_neg = probs_c ** gamma
        sample_weights = fn_mask * self.fn_penalty_weight * focal_pos + fp_mask * focal_neg
        sample_weights = np.where(sample_weights == 0.0, 1.0, sample_weights)
        bce = -(labels * np.log(probs_c) + (1 - labels) * np.log(1 - probs_c))
        loss = float(np.mean(sample_weights * bce))
        grad_logits = sample_weights * (probs_c - labels) / len(labels)
        grad_w = X.T @ grad_logits + self.weight_decay * self.weights
        grad_b = float(np.sum(grad_logits))
        self.weights -= self.lr * grad_w
        self.bias -= np.float32(self.lr * grad_b)
        self.pos_bias -= np.float32(self.lr * grad_b)
        return loss

class RAGFeatureExtractor:
    def __init__(self, shared_vectorizer: Optional[TFIDFVectorizer] = None):
        if shared_vectorizer is not None:
            self.vectorizer = shared_vectorizer
            self._fitted = True
        else:
            self.vectorizer = TFIDFVectorizer()
            self._fitted = False

    def fit(self, texts):
        self.vectorizer.fit(texts)
        self._fitted = True

    @property
    def feature_dim(self):
        return len(self.vectorizer.vocab)

    def extract(self, query, retrieved_passages):
        context_parts = [query] + [p.get("text", "") for p in retrieved_passages[:3]]
        combined = " ".join(context_parts)
        return self.vectorizer.transform([combined])[0]

    def extract_batch(self, queries, retrieved_list):
        return np.stack([self.extract(q, p) for q, p in zip(queries, retrieved_list)])