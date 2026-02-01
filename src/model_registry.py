from dataclasses import dataclass
from typing import Type, Optional, List, Dict
from src.embeddings.base import EmbeddingModel
from src.embeddings.text import TextEmbeddingModel
from src.embeddings.multimodal import ColPaliModel

@dataclass
class ModelSpec:
    model_id: str
    is_multimodal: bool
    embedding_class: Type[EmbeddingModel]
    description: str

class ModelRegistry:
    _REGISTRY: Dict[str, ModelSpec] = {
        "sentence-transformers/all-MiniLM-L6-v2": ModelSpec(
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            is_multimodal=False,
            embedding_class=TextEmbeddingModel,
            description="Efficient text embedding model (Default)"
        ),
        "sentence-transformers/all-mpnet-base-v2": ModelSpec(
            model_id="sentence-transformers/all-mpnet-base-v2",
            is_multimodal=False,
            embedding_class=TextEmbeddingModel,
            description="High quality text embedding model"
        ),
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ModelSpec(
            model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            is_multimodal=False,
            embedding_class=TextEmbeddingModel,
            description="Multilingual text embedding model"
        ),
        "vidore/colpali-v1.2": ModelSpec(
            model_id="vidore/colpali-v1.2",
            is_multimodal=True,
            embedding_class=ColPaliModel,
            description="Multimodal visual-language model"
        )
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
         return [k for k, v in cls._REGISTRY.items() if not v.is_multimodal]
