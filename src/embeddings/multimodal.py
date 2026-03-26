import torch
from PIL import Image
from typing import List, Union, Any
import numpy as np
import logging
import gc
from pathlib import Path
from .base import EmbeddingModel

logger = logging.getLogger(__name__)

class ColPaliModel(EmbeddingModel):
    def __init__(self, model_name: str = "vidore/colpali-v1.2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None

    def load_model(self):
        logger.info(f"Loading ColPaliModel: {self.model_name} on {self.device}...")
        from colpali_engine.models import ColPali, ColPaliProcessor
        from huggingface_hub import snapshot_download

        sanitized_name = self.model_name.replace("/", "_").replace("\\", "_")
        local_path = Path("data") / "models" / sanitized_name

        model_name_or_path = self.model_name
        if self._is_hf_repo_id(self.model_name):
            local_path.mkdir(parents=True, exist_ok=True)
            needs_download = (
                (not local_path.exists())
                or (not self._is_local_model_usable(local_path))
            )
            if needs_download:
                logger.info(
                    f"Local model missing or invalid at {local_path}. Downloading {self.model_name}..."
                )
                snapshot_download(
                    repo_id=self.model_name,
                    local_dir=str(local_path),
                    local_dir_use_symlinks=False,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                )
            model_name_or_path = str(local_path)

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        try:
            self.model = ColPali.from_pretrained(
                model_name_or_path,
                torch_dtype=dtype,
                device_map=self.device,
            ).eval()
        except Exception as exc:
            error_text = str(exc).lower()
            if self._is_hf_repo_id(self.model_name) and "header too large" in error_text:
                logger.warning(
                    "Detected corrupted or partial safetensors in local cache. "
                    "Re-downloading model snapshot and retrying once."
                )
                snapshot_download(
                    repo_id=self.model_name,
                    local_dir=str(local_path),
                    local_dir_use_symlinks=False,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                    force_download=True,
                )
                self.model = ColPali.from_pretrained(
                    str(local_path),
                    torch_dtype=dtype,
                    device_map=self.device,
                ).eval()
            else:
                raise

        self.processor = ColPaliProcessor.from_pretrained(model_name_or_path)
        logger.info(f"ColPaliModel {self.model_name} loaded successfully.")

    @staticmethod
    def _is_hf_repo_id(model_name: str) -> bool:
        return "/" in model_name and not Path(model_name).exists()

    @staticmethod
    def _is_lfs_pointer(file_path: Path) -> bool:
        try:
            if not file_path.exists() or file_path.stat().st_size > 2048:
                return False
            first_line = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not first_line:
                return False
            return first_line[0].strip() == "version https://git-lfs.github.com/spec/v1"
        except OSError:
            return False

    def _is_local_model_usable(self, local_path: Path) -> bool:
        if not local_path.exists() or not local_path.is_dir():
            return False

        safetensor_files = list(local_path.rglob("*.safetensors"))
        if not safetensor_files:
            return False

        has_valid_weight_file = False
        for weight_file in safetensor_files:
            if self._is_lfs_pointer(weight_file):
                return False
            if weight_file.stat().st_size > 1024 * 1024:
                has_valid_weight_file = True

        return has_valid_weight_file

    def embed_documents(self, documents: List[Image.Image]) -> np.ndarray:
        """
            Batch process multiple images into embedding vectors
                
            Returns:
                Numpy array of embeddings (n_images, embedding_dim)
        """
        if self.model is None or self.processor is None:
            self.load_model()
            
        embeddings_list = []
        batch_size = 1 # Minimum batch size for safety on limited hardware
        
        logger.info(f"Embedding {len(documents)} images with batch size {batch_size}")

        iterator = range(0, len(documents), batch_size)
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Embedding Pages", unit="batch")
        except ImportError:
            pass

        with torch.no_grad():
            for i in iterator:
                batch_docs = documents[i : i + batch_size]
                
                # Process images
                batch_images = self.processor.process_images(batch_docs).to(self.model.device)
                
                # Forward pass
                image_embeddings = self.model(**batch_images)
                
                # Move to CPU and convert to numpy
                embeddings_list.append(image_embeddings.cpu().float().numpy())
                
                # Explicit memory cleanup
                del batch_images
                del image_embeddings
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

        if embeddings_list:
            return np.concatenate(embeddings_list, axis=0)
        return np.array([])

    def embed_query(self, query: str) -> np.ndarray:
        """
            Process a single text query into an embedding vector

            Returns:
                Numpy array of embedding (embedding_dim,)
        """
        if self.model is None or self.processor is None:
            self.load_model()
            
        with torch.no_grad():
            batch_q = self.processor.process_queries([query]).to(self.model.device)
            q_emb = self.model(**batch_q)
            return q_emb.cpu().float().numpy()
