import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Tuple, Optional


class EmbeddingEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000, stop_words="english", ngram_range=(1, 2)
        )
        from sentence_transformers import SentenceTransformer
        self.sentence_model = SentenceTransformer(model_name)
        self._tfidf_fitted = False

    def fit_tfidf(self, documents: List[str]):
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
        self._tfidf_fitted = True

    def get_tfidf_embeddings(self, documents: List[str]) -> np.ndarray:
        if self._tfidf_fitted:
            return self.tfidf_vectorizer.transform(documents)
        result = self.tfidf_vectorizer.fit_transform(documents)
        self._tfidf_fitted = True
        return result

    def get_sentence_embeddings(self, documents: List[str]) -> np.ndarray:
        return self.sentence_model.encode(documents, show_progress_bar=False)

    def compute_similarity(
        self, resume_embs: np.ndarray, jd_emb: np.ndarray, method: str = "cosine"
    ) -> List[float]:
        if method == "cosine":
            from sklearn.metrics.pairwise import cosine_similarity
            sims = cosine_similarity(resume_embs, jd_emb.reshape(1, -1)).flatten()
        elif method == "dot":
            sims = (resume_embs @ jd_emb).flatten()
        elif method == "euclidean":
            sims = -np.linalg.norm(resume_embs - jd_emb, axis=1)
        else:
            raise ValueError(f"Unknown method: {method}")
        return [float(s) for s in sims]
