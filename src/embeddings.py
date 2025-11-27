

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

import logging


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EmbeddingGenerator:

    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Load the pre-trained embedding model into memory
        
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
            Batch process multiple texts into embedding vectors
                
            Returns:
                Numpy array of embeddings (n_texts, embedding_dim)
        """
        try:
            embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True  # For cosine similarity
            )
            logger.info(f"Generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def generate_single_embedding(self, text: str) -> np.ndarray:
        return self.generate_embeddings([text])[0]

