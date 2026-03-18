

from typing import List, Dict, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.models import PageMetadata

import logging


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RetrievalEngine:
    """
    Perform similarity search and retrieval
    
    FILE: src/retrieval.py
    PURPOSE: In-memory search index using cosine similarity.
             Optimized to use a flattened global index for faster search.
    """
    
    def __init__(self):
        self.pdf_embeddings: Dict[str, np.ndarray] = {}
        self.pdf_metadata: Dict[str, List[PageMetadata]] = {}
        
        # Optimization: Flattened index cache
        self._global_embeddings: Optional[np.ndarray] = None
        self._global_metadata: List[PageMetadata] = []
        self._dirty: bool = False
    
    def _rebuild_index(self):
        """Rebuild the flattened global index from individual PDF data"""
        if not self.pdf_embeddings:
            self._global_embeddings = None
            self._global_metadata = []
            self._dirty = False
            return

        # Collect all embeddings and metadata
        all_embs = []
        all_meta = []
        
        for pdf_name, embs in self.pdf_embeddings.items():
            all_embs.append(embs)
            all_meta.extend(self.pdf_metadata[pdf_name])
            
        if all_embs:
            self._global_embeddings = np.vstack(all_embs)
            self._global_metadata = all_meta
        else:
            self._global_embeddings = None
            self._global_metadata = []
            
        self._dirty = False
        logger.info(f"Rebuilt global index with {len(self._global_metadata)} pages")

    def add_pdf(self, pdf_name: str, embeddings: np.ndarray, 
                metadata: List[PageMetadata]) -> None:
        """
        Add a PDF's embeddings to the search index
        
        METHOD PURPOSE: Register a PDF in the in-memory search index
        """
        self.pdf_embeddings[pdf_name] = embeddings
        self.pdf_metadata[pdf_name] = metadata
        self._dirty = True
        logger.info(f"Added {pdf_name} to retrieval index")

    def remove_pdf(self, pdf_name: str) -> None:
        """
        Remove a PDF from the search index
        """
        if pdf_name in self.pdf_embeddings:
            del self.pdf_embeddings[pdf_name]
            self._dirty = True
        if pdf_name in self.pdf_metadata:
            del self.pdf_metadata[pdf_name]
        logger.info(f"Removed {pdf_name} from retrieval index")
    
    def search(self, query_embedding: np.ndarray, 
               top_k: int = 5) -> List[Dict]:
        """
        Search for most similar pages across all PDFs using flattened index
        
        METHOD PURPOSE: Find and rank pages by cosine similarity to query
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of result dictionaries with scores and metadata
        """
        if not self.pdf_embeddings:
            logger.warning("No PDFs indexed when search called.")
            return []
            
        if self._dirty or self._global_embeddings is None:
            logger.info("Index dirty, rebuilding global index before search...")
            self._rebuild_index()
            
        if self._global_embeddings is None:
            return []
            
        # Compute similarities using global matrix: (1, D) @ (N_total, D).T -> (1, N_total)
        logger.debug(f"Calculating similarities against {self._global_embeddings.shape[0]} embeddings...")
        similarities = cosine_similarity(
            query_embedding.reshape(1, -1),
            self._global_embeddings
        )[0]
        
        # Sort results by score descending
        # Using full argsort is robust and fast enough for typical library sizes
        sorted_indices = np.argsort(similarities)[::-1][:top_k]
            
        results = []
        for idx in sorted_indices:
            meta = self._global_metadata[idx]
            results.append({
                'pdf_name': meta.pdf_name,
                'page_num': meta.page_num,
                'score': float(similarities[idx]),
                'text': meta.text
            })
            
        return results

    def search_colpali(self, query_embedding: np.ndarray, processor, top_k: int = 5) -> List[Dict]:
        """
        Search using ColPali late interaction scoring
        """
        import torch
        logger.info(f"Starting ColPali search across {len(self.pdf_embeddings)} documents.")
        all_results = []
        
        # Convert query to tensor
        qs = torch.from_numpy(query_embedding).float()
        if qs.ndim == 2:
            qs = qs.unsqueeze(0) # [1, Nq, D]
            
        # Search across all PDFs
        for pdf_name, embeddings in self.pdf_embeddings.items():
            # Convert doc embeddings to tensor
            ds = torch.from_numpy(embeddings).float() # [N_pages, N_patches, D]
            
            with torch.no_grad():
                # Score all pages in this PDF
                # qs: [1, Nq, D], ds: [N_pages, N_patches, D]
                scores = processor.score_multi_vector(qs, ds)
                scores = scores.squeeze(0) # [N_pages]
            
            metadata = self.pdf_metadata[pdf_name]
            
            for idx, score in enumerate(scores):
                all_results.append({
                    'pdf_name': metadata[idx].pdf_name,
                    'page_num': metadata[idx].page_num,
                    'score': float(score),
                    'text': metadata[idx].text
                })
                
        all_results.sort(key=lambda x: x['score'], reverse=True)
        return all_results[:top_k]

