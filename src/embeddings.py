
# ============================================================================
# FILE: src/embeddings.py
# PURPOSE: Generate embeddings using sentence transformers
# DEPENDENCIES: sentence-transformers, torch
# ============================================================================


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
    """
    Generate and manage embeddings
    
    FILE: src/embeddings.py
    PURPOSE: Interface with sentence-transformer models to create embeddings
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model
        
        METHOD PURPOSE: Load the pre-trained embedding model into memory
        
        Args:
            model_name: Name of sentence-transformer model
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        
        METHOD PURPOSE: Batch process multiple texts into embedding vectors
        
        Args:
            texts: List of text strings
            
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
        """
        Generate embedding for a single text
        
        METHOD PURPOSE: Convenience method for generating query embeddings
        """
        return self.generate_embeddings([text])[0]

