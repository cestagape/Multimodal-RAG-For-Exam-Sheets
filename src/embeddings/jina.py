import torch
import numpy as np
from PIL import Image
from typing import List, Any
from pathlib import Path
import logging

from .base import EmbeddingModel

logger = logging.getLogger(__name__)


class JinaEmbeddingModel(EmbeddingModel):
    """
    Jina-embeddings-v4 model.
    Embeds task images with encode_image() and queries with encode_text().
    Both live in the same embedding space, so cosine similarity works directly.
    """

    def __init__(self, model_name: str = "jina-embeddings-v4"):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        from transformers import AutoModel

        sanitized = self.model_name.replace("/", "_").replace("\\", "_")
        local_path = Path("data") / "models" / sanitized
        model_path = str(local_path) if local_path.exists() else self.model_name

        logger.info(f"Loading Jina model from {model_path} with device_map=auto...")
        self.model = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, device_map="auto"
        )
        self.model.eval()
        logger.info("Jina model loaded.")

    def embed_documents(self, documents: List[Image.Image]) -> np.ndarray:
        """Embed a list of PIL images. Returns shape (N, D)."""
        if self.model is None:
            self.load_model()

        embeddings = []
        with torch.no_grad():
            for img in documents:
                out = self.model.encode_image(images=[img], task="retrieval")
                emb = out[0]
                if isinstance(emb, torch.Tensor):
                    emb = emb.float().cpu().numpy()
                else:
                    emb = np.array(emb, dtype=np.float32)
                embeddings.append(emb.astype(np.float32))

        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a text query. Returns shape (D,)."""
        if self.model is None:
            self.load_model()

        with torch.no_grad():
            out = self.model.encode_text(
                texts=[query], task="retrieval", prompt_name="query"
            )
        emb = out[0]
        if isinstance(emb, torch.Tensor):
            emb = emb.float().cpu().numpy()
        else:
            emb = np.array(emb, dtype=np.float32)
        return emb.astype(np.float32)
