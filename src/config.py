
# Configuration management and settings


from pathlib import Path


class Config:
    """
    Configuration management
    
    FILE: src/config.py
    PURPOSE: Centralize all configuration settings
    USAGE: Modify settings here or extend to load from YAML/JSON
    """
    def __init__(self):
        self.model_name = "all-MiniLM-L6-v2"  # Fast and efficient testing model for Version 1 will switch to intfloat/multilingual-e5-large-v2 for Version 2
        self.embeddings_dir = Path("data/embeddings")
        self.metadata_dir = Path("data/metadata")
        self.pdfs_dir = Path("data/pdfs")
        self.chunk_size = 512  # Characters per chunk 
        
        # Create directories
        for dir_path in [self.embeddings_dir, self.metadata_dir, self.pdfs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
