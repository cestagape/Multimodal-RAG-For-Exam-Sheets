
#  Modify settings here or extend to load from YAML/JSON


from pathlib import Path


class Config:

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", text_extraction_method: str = "pymupdf", dpi: int = None, jina_chunking_mode: str = "task"):
        self.model_name = model_name
        self.text_extraction_method = text_extraction_method
        self.dpi = dpi
        self.jina_chunking_mode = jina_chunking_mode

        # Default text embedding model for nougat/VLM modes when not specified in model_name
        # Options: "all-MiniLM-L6-v2" (fast, smaller) or "BAAI/bge-large-en-v1.5" (better quality, larger)
        self.default_text_embedding_model = "BAAI/bge-large-en-v1.5"

        # Base directories
        base_data = Path("data")
        self.pdfs_dir = base_data / "pdfs"

        # Model-specific directories to allow side-by-side evaluation
        # Replace "/" "\" and "+" to make safe directory names (e.g. "nougat-small+BAAI_bge-large")
        safe_model_name = self.model_name.replace("/", "_").replace("\\", "_").replace("+", "_")

        # If DPI is specified for evaluation purposes, create a separate index
        if self.dpi:
            safe_model_name = f"{safe_model_name}_dpi-{self.dpi}"

        self.embeddings_dir = base_data / "embeddings" / safe_model_name
        self.metadata_dir = base_data / "metadata" / safe_model_name

        self.chunk_size = 512  # Characters per chunk
        self.preview_dpi = 100  # Default image quality for previews

        # Create directories
        for dir_path in [self.embeddings_dir, self.metadata_dir, self.pdfs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
