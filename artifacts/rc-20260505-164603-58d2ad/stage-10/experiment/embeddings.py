"""
ClinicalBERT embedding module using emilyalsentzer/Bio_ClinicalBERT.
Falls back to a lightweight TF-IDF + SVD approach if transformers unavailable,
but attempts real ClinicalBERT first.
Uses sentence-level mean pooling for 768-dim embeddings.
"""

import numpy as np
import time
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

class ClinicalBERTEmbedder:
    """
    ClinicalBERT embedder using Bio_ClinicalBERT from HuggingFace.
    Implements mean-pooled sentence embeddings for clinical notes.
    Falls back to TF-IDF + SVD if model unavailable.
    """
    
    def __init__(self, model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
                 max_length: int = 512, device: str = "cpu",
                 fallback_dim: int = 768):
        self.model_name = model_name
        self.max_length = max_length
        self.device_str = device
        self.fallback_dim = fallback_dim
        self.embedding_dim = fallback_dim
        self.model = None
        self.tokenizer = None
        self.use_bert = False
        self.use_fallback = False
        self._tfidf = None
        self._svd = None
        self._fitted = False
        self.load_time = 0.0
        
    def load(self):
        """Load ClinicalBERT model or initialize fallback."""
        t0 = time.time()
        
        try:
            # Try loading actual ClinicalBERT
            logger.info(f"Attempting to load {self.model_name}...")
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                do_lower_case=True
            )
            self.model = AutoModel.from_pretrained(self.model_name)
            
            # Use MPS if available, else CPU
            import torch
            if torch.backends.mps.is_available() and self.device_str == "mps":
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
            
            self.model = self.model.to(self.device)
            self.model.eval()
            self.embedding_dim = 768
            self.use_bert = True
            logger.info(f"ClinicalBERT loaded on {self.device}")
            
        except Exception as e:
            logger.warning(f"ClinicalBERT unavailable ({e}), using TF-IDF+SVD fallback")
            self._init_fallback()
        
        self.load_time = time.time() - t0
        logger.info(f"Embedder loaded in {self.load_time:.2f}s")
        
    def _init_fallback(self):
        """Initialize TF-IDF + truncated SVD as embedding fallback."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.pipeline import Pipeline
        
        self._tfidf = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'\b[a-zA-Z][a-zA-Z0-9]*\b'
        )
        self._svd = TruncatedSVD(n_components=self.fallback_dim, random_state=42)
        self.embedding_dim = self.fallback_dim
        self.use_fallback = True
        logger.info(f"TF-IDF+SVD fallback initialized (dim={self.fallback_dim})")
    
    def fit_fallback(self, texts: List[str]):
        """Fit TF-IDF+SVD on corpus."""
        if not self.use_fallback:
            return
        logger.info(f"Fitting TF-IDF+SVD on {len(texts)} texts...")
        tfidf_matrix = self._tfidf.fit_transform(texts)
        self._svd.fit(tfidf_matrix)
        self._fitted = True
        logger.info("Fallback embedder fitted")
    
    def _mean_pool(self, token_embeddings, attention_mask):
        """Mean pooling over token embeddings, masked by attention."""
        import torch
        mask_expanded = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        return self.embed_batch([text])[0]
    
    def embed_batch(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        """
        Embed a list of texts.
        Returns array of shape (n_texts, embedding_dim).
        """
        if self.use_bert:
            return self._embed_batch_bert(texts, batch_size)
        elif self.use_fallback and self._fitted:
            return self._embed_batch_fallback(texts)
        else:
            raise RuntimeError("Embedder not initialized. Call load() first.")
    
    def _embed_batch_bert(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        """Embed using ClinicalBERT with mean pooling."""
        import torch
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Truncate long texts for speed
            batch = [t[:2000] for t in batch]
            
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                # Mean pool over token dimension
                embeddings = self._mean_pool(
                    outputs.last_hidden_state, attention_mask
                )
                embeddings = embeddings.cpu().numpy()
            
            all_embeddings.append(embeddings)
        
        result = np.vstack(all_embeddings)
        # L2 normalize
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-9)
        return result / norms
    
    def _embed_batch_fallback(self, texts: List[str]) -> np.ndarray:
        """Embed using TF-IDF + SVD."""
        tfidf_matrix = self._tfidf.transform(texts)
        embeddings = self._svd.transform(tfidf_matrix)
        # L2 normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-9)
        return embeddings / norms
    
    def get_model_info(self) -> dict:
        """Return model metadata."""
        return {
            'model_name': self.model_name if self.use_bert else 'TF-IDF+SVD (fallback)',
            'embedding_dim': self.embedding_dim,
            'backend': 'ClinicalBERT' if self.use_bert else 'TF-IDF+SVD',
            'max_length': self.max_length if self.use_bert else None,
            'load_time_seconds': round(self.load_time, 3),
            'device': str(self.device) if self.use_bert else 'cpu'
        }

class PCAReducedEmbedder:
    """
    Wrapper that applies PCA dimensionality reduction to embeddings.
    Used for ablation: full 768-dim vs PCA-reduced 256-dim.
    """
    
    def __init__(self, base_embedder: ClinicalBERTEmbedder, 
                 target_dim: int = 256):
        self.base = base_embedder
        self.target_dim = target_dim
        self.pca = None
        self.embedding_dim = target_dim
        self._fitted = False
        
    def fit_pca(self, embeddings: np.ndarray):
        """Fit PCA on reference embeddings."""
        from sklearn.decomposition import PCA
        actual_dim = min(self.target_dim, embeddings.shape[1], 
                        embeddings.shape[0] - 1)
        self.pca = PCA(n_components=actual_dim, random_state=42)
        self.pca.fit(embeddings)
        self.embedding_dim = actual_dim
        self._fitted = True
        variance_explained = self.pca.explained_variance_ratio_.sum()
        logger.info(f"PCA fitted: {actual_dim} dims, "
                   f"{variance_explained:.3f} variance explained")
        return variance_explained
    
    def embed_batch(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        """Embed and reduce dimensionality."""
        full_embeddings = self.base.embed_batch(texts, batch_size)
        if self._fitted:
            reduced = self.pca.transform(full_embeddings)
            # Re-normalize after PCA
            norms = np.linalg.norm(reduced, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-9)
            return reduced / norms
        return full_embeddings
    
    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
    
    def get_model_info(self) -> dict:
        info = self.base.get_model_info()
        info['pca_applied'] = True
        info['pca_target_dim'] = self.target_dim
        info['embedding_dim'] = self.embedding_dim
        info['pca_fitted'] = self._fitted
        return info

if __name__ == "__main__":
    embedder = ClinicalBERTEmbedder(fallback_dim=768)
    embedder.load()
    
    test_texts = [
        "Patient with hypertension and diabetes presenting for knee replacement",
        "History of coronary artery disease and heart failure, scheduled for CABG"
    ]
    
    if embedder.use_fallback:
        embedder.fit_fallback(test_texts)
    
    embs = embedder.embed_batch(test_texts)
    print(f"Embedding shape: {embs.shape}")
    print(f"Norms: {np.linalg.norm(embs, axis=1)}")
    print(f"Model info: {embedder.get_model_info()}")