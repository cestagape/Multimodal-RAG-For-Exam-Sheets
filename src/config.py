
#  Modify settings here or extend to load from YAML/JSON


from pathlib import Path


class Config:
 
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", text_extraction_method: str = "pymupdf"):
        self.model_name = model_name
        self.text_extraction_method = text_extraction_method
        
        # Base directories
        base_data = Path("data")
        self.pdfs_dir = base_data / "pdfs"
        
        # Model-specific directories to allow side-by-side evaluation
        safe_model_name = self.model_name.replace("/", "_").replace("\\", "_")
        self.embeddings_dir = base_data / "embeddings" / safe_model_name
        self.metadata_dir = base_data / "metadata" / safe_model_name
        
        self.chunk_size = 512  # Characters per chunk 
        self.preview_dpi = 100 # Default image quality for previews
        
        # Create directories
        for dir_path in [self.embeddings_dir, self.metadata_dir, self.pdfs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
