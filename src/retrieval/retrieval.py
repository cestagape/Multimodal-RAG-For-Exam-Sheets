

from typing import List, Dict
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
    PURPOSE: In-memory search index using cosine similarity
    """
    
    def __init__(self):
        self.pdf_embeddings: Dict[str, np.ndarray] = {}
        self.pdf_metadata: Dict[str, List[PageMetadata]] = {}
    
    def add_pdf(self, pdf_name: str, embeddings: np.ndarray, 
                metadata: List[PageMetadata]) -> None:
        """
        Add a PDF's embeddings to the search index
        
        METHOD PURPOSE: Register a PDF in the in-memory search index
        """
        self.pdf_embeddings[pdf_name] = embeddings
        self.pdf_metadata[pdf_name] = metadata
        logger.info(f"Added {pdf_name} to retrieval index")

    def remove_pdf(self, pdf_name: str) -> None:
        """
        Remove a PDF from the search index
        """
        if pdf_name in self.pdf_embeddings:
            del self.pdf_embeddings[pdf_name]
        if pdf_name in self.pdf_metadata:
            del self.pdf_metadata[pdf_name]
        logger.info(f"Removed {pdf_name} from retrieval index")
    
    def search(self, query_embedding: np.ndarray, 
               top_k: int = 5) -> List[Dict]:
        """
        Search for most similar pages across all PDFs
        
        METHOD PURPOSE: Find and rank pages by cosine similarity to query
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of result dictionaries with scores and metadata
        """
        all_results = []
        
        # Search across all PDFs
        for pdf_name, embeddings in self.pdf_embeddings.items():
            # Compute similarities
            similarities = cosine_similarity(
                query_embedding.reshape(1, -1),
                embeddings
            )[0]
            
            # Get metadata
            metadata = self.pdf_metadata[pdf_name]
            
            # Create results
            for idx, score in enumerate(similarities):
                all_results.append({
                    'pdf_name': metadata[idx].pdf_name,
                    'page_num': metadata[idx].page_num,
                    'score': float(score),
                    'text': metadata[idx].text
                })
        
        # Sort by score and return top_k
        all_results.sort(key=lambda x: x['score'], reverse=True)
        return all_results[:top_k]

    def search_colpali(self, query_embedding: np.ndarray, processor, top_k: int = 5) -> List[Dict]:
        """
        Search using ColPali late interaction scoring
        """
        import torch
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

