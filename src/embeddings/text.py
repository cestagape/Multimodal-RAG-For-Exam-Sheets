from typing import List, Union
import torch
import numpy as np
import logging
from .base import EmbeddingModel
import logging


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

class TextEmbeddingModel(EmbeddingModel):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None

    def load_model(self):
        """
        Load the pre-trained embedding model into memory
        """
        logger.info(f"Loading TextEmbeddingModel: {self.model_name} on {self.device}...")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name, device=self.device)
        logger.info(f"TextEmbeddingModel {self.model_name} loaded successfully.")

    def embed_documents(self, documents: List[str]) -> np.ndarray:
        """
            Batch process multiple texts into embedding vectors
                
            Returns:
                Numpy array of embeddings (n_texts, embedding_dim)
        """
        if self.model is None:
            self.load_model()
        logger.info(f"Embedding {len(documents)} documents using {self.model_name}")
        embeddings = self.model.encode(documents, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
            Process a single text query into an embedding vector

            Returns:
                Numpy array of embedding (embedding_dim,)
        """
        if self.model is None:
            self.load_model()
            
        embedding = self.model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        return embedding
