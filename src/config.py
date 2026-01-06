
#  Modify settings here or extend to load from YAML/JSON


from pathlib import Path


class Config:
 
    def __init__(self):
        self.model_name = "all-MiniLM-L6-v2"  # Fast and efficient testing model for Version 1 will switch to intfloat/multilingual-e5-large-v2 for Version 2
        
        # Base directories
        base_data = Path("data")
        self.pdfs_dir = base_data / "pdfs"
        
        # Model-specific directories to allow side-by-side evaluation
        safe_model_name = self.model_name.replace("/", "_").replace("\\", "_")
        self.embeddings_dir = base_data / "embeddings" / safe_model_name
        self.metadata_dir = base_data / "metadata" / safe_model_name
        
        self.chunk_size = 512  # Characters per chunk 
        
        # Create directories
        for dir_path in [self.embeddings_dir, self.metadata_dir, self.pdfs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
