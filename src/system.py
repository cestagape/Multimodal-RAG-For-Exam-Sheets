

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
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.processor = PDFProcessor()
        self.embedding_gen = EmbeddingGenerator(self.config.model_name)
        self.storage = EmbeddingStorage(self.config)
        self.retrieval = RetrievalEngine()
    
    def process_pdf(self, pdf_path: str) -> None:
        """
        Process a PDF: extract text, generate embeddings, and save
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        # Extract pages
        pages = self.processor.extract_pages(pdf_path)
        
        # Prepare data
        texts = [self.processor.preprocess_text(text) for _, text in pages]
        pdf_name = Path(pdf_path).name
       
        embeddings = self.embedding_gen.generate_embeddings(texts)
        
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
        
        """
        pdf_names = self.storage.get_all_pdfs()
        logger.info(f"Loading {len(pdf_names)} processed PDFs")
        
        for pdf_name in pdf_names:
            embeddings, metadata = self.storage.load(pdf_name)
            self.retrieval.add_pdf(pdf_name, embeddings, metadata)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        logger.info(f"Searching for: {query}")
        
        query_embedding = self.embedding_gen.generate_single_embedding(query)
        
        results = self.retrieval.search(query_embedding, top_k)
        
        logger.info(f"Found {len(results)} results")
        return results
