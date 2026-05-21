import numpy as np
import faiss
from typing import List, Tuple, Optional


class FAISSVectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.documents: List[str] = []
        self.metadata: List[dict] = []

    def add_embeddings(
        self, embeddings: np.ndarray, documents: List[str], metadata: Optional[List[dict]] = None
    ):
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        self.index.add(embeddings.astype(np.float32))
        self.documents.extend(documents)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{} for _ in documents])

    def search(
        self, query_embedding: np.ndarray, k: int = 5
    ) -> Tuple[List[str], List[float], List[dict]]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        distances, indices = self.index.search(query_embedding.astype(np.float32), k)
        results = []
        scores = []
        meta_list = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                results.append(self.documents[idx])
                scores.append(float(distances[0][i]))
                meta_list.append(self.metadata[idx] if idx < len(self.metadata) else {})
        return results, scores, meta_list

    def reset(self):
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []
        self.metadata = []
