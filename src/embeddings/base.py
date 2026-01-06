from abc import ABC, abstractmethod
from typing import List, Any, Union
import numpy as np
import torch

class EmbeddingModel(ABC):
    """Base class for embedding models."""
    
    @abstractmethod
    def load_model(self):
        """Load the model into memory."""
        pass

    @abstractmethod
    def embed_documents(self, documents: List[Any]) -> np.ndarray:
        """Embed a list of documents (images or text strings)."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query."""
        pass
