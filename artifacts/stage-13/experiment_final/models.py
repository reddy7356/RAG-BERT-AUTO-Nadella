"""
Classification models for comorbidity detection.
Uses TF-IDF features + logistic regression (no external neural models required).

Fixes:
- AsymmetricSafetyClassifier.train_step: correct focal-weighted BCE gradient
- pos_bias update: uses its own correct gradient (same as bias gradient)
- Temporal features: RAGFeatureExtractor can append temporal recency signal
"""

import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict
import math

from retrieval import TFIDFVectorizer


# ---------------------------------------------------------------------------
# Logistic Regression (binary classifier)
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


class LogisticClassifier:
    """
    Binary logistic regression trained with gradient descent.
    Loss: weighted BCE where weights = 1 + alpha * (label==1)
    Gradient of weighted BCE w.r.t. logit z:
      dL/dz = w * (sigma(z) - y) / N
    This is the correct gradient since d/dz[-y*log(sigma(z)) - (1-y)*log(1-sigma(z))]
    = sigma(z) - y, and the weight w multiplies the per-sample loss.
    """

    def __init__(self, input_dim: int, lr: float = 0.05, weight_decay: float = 0.01):
        self.input_dim = input_dim
        self.lr = lr
        self.weight_decay = weight_decay
        rng = np.random.RandomState(42)
        self.weights = rng.randn(input_dim).astype(np.float32) * 0.01
        self.bias = np.float32(0.0)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (N, D) -> probabilities (N,)"""
        logits = X @ self.weights + self.bias
        return _sigmoid(logits)

    def compute_loss(self, probs: np.ndarray, labels: np.ndarray, alpha: float = 0.5) -> float:
        """
        Asymmetric binary cross-entropy loss.
        alpha controls false-negative penalty weight.
        """
        eps = 1e-7
        probs = np.clip(probs, eps, 1 - eps)
        bce = -(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
        fn_mask = (labels == 1).astype(float)
        weights = 1.0 + alpha * fn_mask
        loss = float(np.mean(weights * bce))
        return loss

    def train_step(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        alpha: float = 0.5,
    ) -> float:
        """
        Single gradient descent step with weighted BCE loss.
        Returns loss.

        Gradient derivation:
          L = (1/N) * sum_i w_i * [-y_i * log(p_i) - (1-y_i) * log(1-p_i)]
          where p_i = sigmoid(z_i), z_i = X_i @ w + b
          dL/dz_i = (1/N) * w_i * (p_i - y_i)   [standard result]
          dL/dw = X^T @ (dL/dz)
          dL/db = sum(dL/dz)
        """
        probs = self.forward(X)
        loss = self.compute_loss(probs, labels, alpha)
        eps = 1e-7
        probs_c = np.clip(probs, eps, 1 - eps)
        fn_mask = (labels == 1).astype(float)
        sample_weights = 1.0 + alpha * fn_mask
        # Correct gradient of weighted BCE w.r.t. logit
        grad_logits = sample_weights * (probs_c - labels) / len(labels)
        grad_w = X.T @ grad_logits + self.weight_decay * self.weights
        grad_b = float(np.sum(grad_logits))
        self.weights -= self.lr * grad_w
        self.bias -= np.float32(self.lr * grad_b)
        return loss

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


class AsymmetricSafetyClassifier(LogisticClassifier):
    """
    Variant of LogisticClassifier with higher FN penalty for high-stakes cases.
    Uses focal-loss-inspired weighting.

    Focal loss for binary classification:
      FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    where p_t = p if y=1 else (1-p).

    The gradient of FL w.r.t. logit z = x@w + b + pos_bias:
      For y=1: dFL/dz = alpha * [(1-p)^gamma * (p - 1) + gamma*(1-p)^(gamma-1)*p*(-1)*(-1)] * ... 
      
    We use the simplified approximation that is standard in practice:
      grad_logit_i = w_i * (p_i - y_i) / N
    where w_i is the focal weight evaluated at current p_i (treating focal weight
    as a fixed importance weight, not differentiating through it). This is the
    standard implementation used in practice (e.g., RetinaNet).

    pos_bias has the same gradient as bias since both enter logit additively.
    """

    def __init__(self, input_dim: int, lr: float = 0.05, weight_decay: float = 0.01,
                 fn_penalty_weight: float = 2.0):
        super().__init__(input_dim, lr, weight_decay)
        self.fn_penalty_weight = fn_penalty_weight
        self.pos_bias = np.float32(0.1)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Overrides parent forward: adds a learned positive-class bias
        to shift decision boundary toward higher recall.
        """
        logits = X @ self.weights + self.bias + self.pos_bias
        return _sigmoid(logits)

    def train_step(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        alpha: float = 0.5,
    ) -> float:
        """
        Focal-loss-inspired asymmetric training step.

        Sample weights:
          - Positive examples (y=1): fn_penalty_weight * (1-p)^gamma
            High weight when model is confidently wrong (p low, y=1) -> FN penalty
          - Negative examples (y=0): 1.0 * p^gamma
            High weight when model is confidently wrong (p high, y=0)

        Gradient (treating focal weights as fixed importance weights):
          grad_logit_i = focal_weight_i * (p_i - y_i) / N

        Both bias and pos_bias enter the logit identically, so their gradients
        are identical: grad_b = grad_pos_bias = sum(grad_logits).
        Both are updated with the full gradient (no arbitrary 0.1 scaling).
        """
        probs = self.forward(X)
        eps = 1e-7
        probs_c = np.clip(probs, eps, 1 - eps)

        gamma = 2.0
        fn_mask = (labels == 1).astype(float)
        fp_mask = (labels == 0).astype(float)

        # Focal weights: high when model is confidently wrong
        focal_pos = (1.0 - probs_c) ** gamma  # large when p is low but y=1
        focal_neg = probs_c ** gamma           # large when p is high but y=0

        sample_weights = (
            fn_mask * self.fn_penalty_weight * focal_pos
            + fp_mask * 1.0 * focal_neg
        )
        # Avoid zero weights (can happen when fn_mask=fp_mask=0, which shouldn't occur)
        sample_weights = np.where(sample_weights == 0.0, 1.0, sample_weights)

        # Focal-weighted BCE loss
        bce = -(labels * np.log(probs_c) + (1 - labels) * np.log(1 - probs_c))
        loss = float(np.mean(sample_weights * bce))

        # Gradient w.r.t. logit (treating focal weights as fixed)
        grad_logits = sample_weights * (probs_c - labels) / len(labels)
        grad_w = X.T @ grad_logits + self.weight_decay * self.weights
        grad_b = float(np.sum(grad_logits))

        self.weights -= self.lr * grad_w
        # Both bias and pos_bias have identical gradient (both enter logit additively)
        self.bias -= np.float32(self.lr * grad_b)
        self.pos_bias -= np.float32(self.lr * grad_b)
        return loss


# ---------------------------------------------------------------------------
# Feature extraction: combine query + retrieved context into feature vector
# ---------------------------------------------------------------------------

class RAGFeatureExtractor:
    """
    Extracts TF-IDF features from query concatenated with top retrieved passages.
    Optionally appends scalar temporal features (recency signal).

    Uses a shared TFIDFVectorizer to ensure vocabulary consistency with retrievers.
    """

    def __init__(self, shared_vectorizer: Optional[TFIDFVectorizer] = None):
        if shared_vectorizer is not None:
            self.vectorizer = shared_vectorizer
            self._fitted = True
        else:
            self.vectorizer = TFIDFVectorizer()
            self._fitted = False
        self.use_temporal_features = False
        self.n_temporal_features = 0

    def fit(self, texts: List[str]):
        """Fit the vectorizer on provided texts. Only call if no shared vectorizer."""
        self.vectorizer.fit(texts)
        self._fitted = True

    def enable_temporal_features(self, n_features: int = 2):
        """
        Enable appending temporal scalar features to the TF-IDF vector.
        Features: [avg_recency_score, max_recency_score]
        These allow the classifier to learn from temporal signals.
        """
        self.use_temporal_features = True
        self.n_temporal_features = n_features

    @property
    def feature_dim(self) -> int:
        base = len(self.vectorizer.vocab)
        return base + self.n_temporal_features

    def extract(
        self,
        query: str,
        retrieved_passages: List[Dict],
        temporal_features: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Concatenate query + top passage texts, then vectorize.
        Optionally append temporal features.
        """
        context_parts = [query]
        for p in retrieved_passages[:3]:
            context_parts.append(p.get("text", ""))
        combined = " ".join(context_parts)
        tfidf_vec = self.vectorizer.transform([combined])[0]

        if self.use_temporal_features and temporal_features is not None:
            return np.concatenate([tfidf_vec, temporal_features.astype(np.float32)])
        elif self.use_temporal_features:
            # No temporal features provided: append zeros
            return np.concatenate([tfidf_vec, np.zeros(self.n_temporal_features, dtype=np.float32)])
        return tfidf_vec

    def extract_batch(
        self,
        queries: List[str],
        retrieved_list: List[List[Dict]],
        temporal_features_list: Optional[List[Optional[np.ndarray]]] = None,
    ) -> np.ndarray:
        features = []
        for i, (q, passages) in enumerate(zip(queries, retrieved_list)):
            tf = temporal_features_list[i] if temporal_features_list is not None else None
            features.append(self.extract(q, passages, tf))
        return np.stack(features, axis=0)