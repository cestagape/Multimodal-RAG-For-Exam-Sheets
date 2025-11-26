
# ============================================================================
# FILE: src/system.py
# PURPOSE: Main orchestrator that ties all components together
# DEPENDENCIES: All above classes
# ============================================================================



import logging
from pathlib import Path
from typing import List, Dict, Optional


from src import Config, PDFProcessor, EmbeddingGenerator, EmbeddingStorage, RetrievalEngine, PageMetadata


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PDFRetrievalSystem:
    """
    Main system orchestrator
    
    FILE: src/system.py
    PURPOSE: High-level API that coordinates all components
    """
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.processor = PDFProcessor()
        self.embedding_gen = EmbeddingGenerator(self.config.model_name)
        self.storage = EmbeddingStorage(self.config)
        self.retrieval = RetrievalEngine()
    
    def process_pdf(self, pdf_path: str) -> None:
        """
        Process a PDF: extract text, generate embeddings, and save
        
        METHOD PURPOSE: End-to-end pipeline for indexing a new PDF
        
        Args:
            pdf_path: Path to PDF file
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        # Extract pages
        pages = self.processor.extract_pages(pdf_path)
        
        # Prepare data
        texts = [self.processor.preprocess_text(text) for _, text in pages]
        pdf_name = Path(pdf_path).name
        
        # Generate embeddings
        embeddings = self.embedding_gen.generate_embeddings(texts)
        
        # Create metadata
        metadata = [
            PageMetadata(
                pdf_name=pdf_name,
                page_num=page_num,
                text=text,
                embedding_index=idx
            )
            for idx, (page_num, text) in enumerate(pages)
        ]
        
        # Save
        self.storage.save(pdf_name, embeddings, metadata)
        
        # Add to retrieval index
        self.retrieval.add_pdf(pdf_name, embeddings, metadata)
        
        logger.info(f"Successfully processed {pdf_name}")
    
    def load_all_pdfs(self) -> None:
        """
        Load all previously processed PDFs into memory
        
        METHOD PURPOSE: Warm up the search index with existing data
        """
        pdf_names = self.storage.get_all_pdfs()
        logger.info(f"Loading {len(pdf_names)} processed PDFs")
        
        for pdf_name in pdf_names:
            embeddings, metadata = self.storage.load(pdf_name)
            self.retrieval.add_pdf(pdf_name, embeddings, metadata)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant pages given a query
        
        METHOD PURPOSE: User-facing search API
        
        Args:
            query: Search query string
            top_k: Number of results to return
            
        Returns:
            List of search results
        """
        logger.info(f"Searching for: {query}")
        
        # Generate query embedding
        query_embedding = self.embedding_gen.generate_single_embedding(query)
        
        # Search
        results = self.retrieval.search(query_embedding, top_k)
        
        logger.info(f"Found {len(results)} results")
        return results
