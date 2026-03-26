from dataclasses import dataclass, field
from typing import Type, Optional, List, Dict
from src.embeddings.base import EmbeddingModel
from src.embeddings.text import TextEmbeddingModel
from src.embeddings.multimodal import ColPaliModel
from src.embeddings.jina import JinaEmbeddingModel

@dataclass
class ModelSpec:
    model_id: str
    is_multimodal: bool
    embedding_class: Type[EmbeddingModel]
    description: str
    is_vlm: bool = False
    model_type: str = "text"  # "text" | "colpali" | "jina"

class ModelRegistry:
    _REGISTRY: Dict[str, ModelSpec] = {
        # --- Text embedding models ---
        "sentence-transformers/all-MiniLM-L6-v2": ModelSpec(
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            is_multimodal=False,
            embedding_class=TextEmbeddingModel,
            description="Efficient text embedding model (Default)",
            model_type="text"
        ),
        "sentence-transformers/all-mpnet-base-v2": ModelSpec(
            model_id="sentence-transformers/all-mpnet-base-v2",
            is_multimodal=False,
            embedding_class=TextEmbeddingModel,
            description="High quality text embedding model",
            model_type="text"
        ),
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ModelSpec(
            model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            is_multimodal=False,
            embedding_class=TextEmbeddingModel,
            description="Multilingual text embedding model",
            model_type="text"
        ),
        # --- Multimodal model ---
        "vidore/colpali-v1.2": ModelSpec(
            model_id="vidore/colpali-v1.2",
            is_multimodal=True,
            embedding_class=ColPaliModel,
            description="Multimodal visual-language model",
            model_type="colpali"
        ),
        "jinaai/jina-embeddings-v4": ModelSpec(
            model_id="jinaai/jina-embeddings-v4",
            is_multimodal=True,
            embedding_class=JinaEmbeddingModel,
            description="Jina multimodal model with task-based chunking",
            model_type="jina"
        ),
        # --- VLM text extraction models ---
        "Qwen/Qwen2.5-VL-3B-Instruct+BAAI/bge-large-en-v1.5": ModelSpec(
            model_id="Qwen/Qwen2.5-VL-3B-Instruct+BAAI/bge-large-en-v1.5",
            is_multimodal=False,
            is_vlm=True,
            embedding_class=TextEmbeddingModel,
            description="Qwen VLM text extraction + BGE-Large embeddings"
        ),
        "facebook/nougat-small+BAAI/bge-large-en-v1.5": ModelSpec(
            model_id="facebook/nougat-small+BAAI/bge-large-en-v1.5",
            is_multimodal=False,
            is_vlm=True,
            embedding_class=TextEmbeddingModel,
            description="Nougat scientific doc extraction + BGE-Large embeddings"
        ),
    }

    @classmethod
    def get_model_spec(cls, model_name: str) -> ModelSpec:
        if model_name not in cls._REGISTRY:
             raise ValueError(f"Model '{model_name}' is not supported. Available models: {list(cls._REGISTRY.keys())}")
        return cls._REGISTRY[model_name]

    @classmethod
    def list_models(cls) -> List[str]:
        return list(cls._REGISTRY.keys())

    @classmethod
    def get_multimodal_models(cls) -> List[str]:
        return [k for k, v in cls._REGISTRY.items() if v.is_multimodal]

    @classmethod
    def get_text_models(cls) -> List[str]:
         return [k for k, v in cls._REGISTRY.items() if not v.is_multimodal and not v.is_vlm]

    @classmethod
    def get_vlm_models(cls) -> List[str]:
        return [k for k, v in cls._REGISTRY.items() if v.is_vlm]
