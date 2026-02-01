

import logging
from pathlib import Path
from typing import List, Dict, Optional

from src.config import Config
from src.models import PageMetadata
from src.retrieval.storage import EmbeddingStorage
from src.retrieval.retrieval import RetrievalEngine
from src.processing.pdf_processor import PDFTextProcessor, PDFImageProcessor, PDFTextOCRProcessor
from src.processing.ocr_engine import get_ocr_engine
from src.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PDFRetrievalSystem:
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        
        # Get model spec from registry
        try:
            self.model_spec = ModelRegistry.get_model_spec(self.config.model_name)
        except ValueError as e:
            logger.error(str(e))
            raise e

        # Determine mode and processor
        if self.model_spec.is_multimodal:
            self.mode = "multimodal"
            self.processor = PDFImageProcessor()
        else:
            self.mode = "text"
            # Choose text processor based on extraction method
            method = self.config.text_extraction_method.lower()
            if method == "pymupdf":
                self.processor = PDFTextProcessor()
            else:
                # Assume OCR
                try:
                    ocr_engine = get_ocr_engine(method)
                    self.processor = PDFTextOCRProcessor(ocr_engine)
                except Exception as e:
                    logger.warning(f"Failed to initialize OCR engine '{method}': {e}. Falling back to PyMuPDF.")
                    self.processor = PDFTextProcessor()
        
        # Initialize embedding model
        self.embedding_gen = self.model_spec.embedding_class(self.config.model_name)
            
        self.storage = EmbeddingStorage(self.config)
        self.retrieval = RetrievalEngine()
    
    def process_pdf(self, pdf_path: str) -> None:
        """
        Process a PDF: extract content, generate embeddings, and save
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        # 1. Extract content
        chunks = self.processor.process(pdf_path)
        
        if not chunks:
            logger.warning(f"No content found in {pdf_path}")
            return

        # 2. Embed
        contents = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_gen.embed_documents(contents)
        
        # 3. Prepare Metadata
        pdf_name = Path(pdf_path).name
        metadata = []
        for idx, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            # Handle text field: if content is text, use it; if image, None
            text_content = chunk["content"] if self.mode == "text" else None
            
            metadata.append(PageMetadata(
                pdf_name=pdf_name,
                page_num=meta["page"],
                text=text_content,
                embedding_index=idx
            ))
        
        # 4. Save
        self.storage.save(pdf_name, embeddings, metadata)
        
        # 5. Add to retrieval index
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
        
        query_embedding = self.embedding_gen.embed_query(query)
        
        if self.mode == "multimodal":
            results = self.retrieval.search_colpali(query_embedding, self.embedding_gen.processor, top_k)
        else:
            results = self.retrieval.search(query_embedding, top_k)
        
        logger.info(f"Found {len(results)} results")
        return results
