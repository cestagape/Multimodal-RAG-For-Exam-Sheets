import os
from pathlib import Path
from huggingface_hub import snapshot_download

# Configuration
MODELS = [
    "vidore/colpali-v1.2",
    "jinaai/jina-embeddings-v4",
]
DATA_DIR = Path("data")
MODELS_DIR = DATA_DIR / "models"

def download_models():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    for model_name in MODELS:
        print(f"Processing {model_name}...")
        sanitized_name = model_name.replace("/", "_").replace("\\", "_")
        local_dir = MODELS_DIR / sanitized_name
        
        print(f"Downloading {model_name} to {local_dir}...")
        try:
            snapshot_download(
                repo_id=model_name, 
                local_dir=str(local_dir),
                local_dir_use_symlinks=False, # Ensure actual files are present
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"] # Optional: exclude formats we don't need if we know we only need safetensors? Safer to download default.
            )
            print(f"Successfully downloaded {model_name}")
        except Exception as e:
            print(f"Failed to download {model_name}: {e}")

if __name__ == "__main__":
    download_models()
