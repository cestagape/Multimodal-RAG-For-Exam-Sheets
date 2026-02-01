import torch
from PIL import Image
from typing import List, Union, Any
import numpy as np
from .base import EmbeddingModel

class ColPaliModel(EmbeddingModel):
    def __init__(self, model_name: str = "vidore/colpali-v1.2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None

    def load_model(self):
        from colpali_engine.models.paligemma_colbert_architecture import ColPali
        from transformers import AutoProcessor

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        
        self.model = ColPali.from_pretrained(
            self.model_name,
            torch_dtype=dtype
        ).eval()
        self.model = self.model.to(self.device)
        
        self.processor = AutoProcessor.from_pretrained(self.model_name)

    def embed_documents(self, documents: List[Image.Image]) -> np.ndarray:
        """
            Batch process multiple images into embedding vectors
                
            Returns:
                Numpy array of embeddings (n_images, embedding_dim)
        """
        if self.model is None:
            self.load_model()
            
        with torch.no_grad():
            batch_images = self.processor.process_images(documents).to(self.model.device)
            image_embeddings = self.model(**batch_images)
            # Move to CPU and convert to numpy
            return image_embeddings.cpu().float().numpy()

    def embed_query(self, query: str) -> np.ndarray:
        """
            Process a single text query into an embedding vector

            Returns:
                Numpy array of embedding (embedding_dim,)
        """
        if self.model is None:
            self.load_model()
            
        with torch.no_grad():
            batch_q = self.processor.process_queries([query]).to(self.model.device)
            q_emb = self.model(**batch_q)
            return q_emb.cpu().float().numpy()
