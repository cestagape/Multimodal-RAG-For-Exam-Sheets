
# ============================================================================
# FILE: src/storage.py
# PURPOSE: Persist and load embeddings and metadata
# DEPENDENCIES: numpy, json
# ============================================================================


import logging
from src.config import Config
from src.models import PageMetadata
import json
from pathlib import Path
from typing import List, Tuple
from dataclasses import asdict
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmbeddingStorage:
    """
    Handle saving and loading of embeddings and metadata
    
    FILE: src/storage.py
    PURPOSE: Manage persistence layer for embeddings (.npy) and metadata (.json)
    """
    
    def __init__(self, config: Config):
        self.config = config
    
    def save(self, pdf_name: str, embeddings: np.ndarray, 
             metadata: List[PageMetadata]) -> None:
        """
        Save embeddings and metadata for a PDF
        
        METHOD PURPOSE: Persist processed PDF data to disk
        
        Args:
            pdf_name: Name of the PDF file
            embeddings: Numpy array of embeddings
            metadata: List of page metadata
        """
        try:
            # Create safe filename
            safe_name = Path(pdf_name).stem
            
            # Save embeddings
            emb_path = self.config.embeddings_dir / f"{safe_name}.npy"
            np.save(emb_path, embeddings)
            logger.info(f"Saved embeddings to {emb_path}")
            
            # Save metadata
            meta_path = self.config.metadata_dir / f"{safe_name}.json"
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump([asdict(m) for m in metadata], f, indent=2, ensure_ascii=False)
            logger.info(f"Saved metadata to {meta_path}")
            
        except Exception as e:
            logger.error(f"Error saving data for {pdf_name}: {e}")
            raise
    
    def load(self, pdf_name: str) -> Tuple[np.ndarray, List[PageMetadata]]:
        """
        Load embeddings and metadata for a PDF
        
        METHOD PURPOSE: Retrieve previously saved PDF data from disk
        
        Args:
            pdf_name: Name of the PDF file
            
        Returns:
            Tuple of (embeddings, metadata)
        """
        try:
            safe_name = Path(pdf_name).stem
            
            # Load embeddings
            emb_path = self.config.embeddings_dir / f"{safe_name}.npy"
            embeddings = np.load(emb_path)
            
            # Load metadata
            meta_path = self.config.metadata_dir / f"{safe_name}.json"
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta_dicts = json.load(f)
            metadata = [PageMetadata(**m) for m in meta_dicts]
            
            logger.info(f"Loaded data for {pdf_name}")
            return embeddings, metadata
            
        except Exception as e:
            logger.error(f"Error loading data for {pdf_name}: {e}")
            raise
    
    def get_all_pdfs(self) -> List[str]:
        """
        Get list of all processed PDFs
        
        METHOD PURPOSE: Discover which PDFs have been previously processed
        """
        return [f.stem for f in self.config.embeddings_dir.glob("*.npy")]
