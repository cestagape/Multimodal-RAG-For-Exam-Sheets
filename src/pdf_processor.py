
# ============================================================================
# FILE: src/pdf_processor.py
# PURPOSE: PDF extraction and text preprocessing
# DEPENDENCIES: PyMuPDF (fitz)
# ============================================================================


import logging

from typing import List, Tuple
import fitz  # PyMuPDF

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PDFProcessor:
    """
    Handle PDF extraction and text preprocessing
    
    FILE: src/pdf_processor.py
    PURPOSE: Extract text from PDFs and clean it
    """
    
    @staticmethod
    def extract_pages(pdf_path: str) -> List[Tuple[int, str]]:
        """
        Extract text from each page of a PDF
        
        METHOD PURPOSE: Read PDF and extract raw text from each page
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of (page_number, text) tuples
        """
        try:
            doc = fitz.open(pdf_path)
            pages = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                # Clean text
                text = text.strip()
                if text:  # Only include non-empty pages
                    pages.append((page_num, text))
                else:
                    logger.warning(f"Page {page_num} in {pdf_path} is empty")
            
            doc.close()
            logger.info(f"Extracted {len(pages)} pages from {pdf_path}")
            return pages
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise
    
    @staticmethod
    def preprocess_text(text: str) -> str:
        """
        Clean and normalize text
        
        METHOD PURPOSE: Remove extra whitespace and normalize text format
        """
        # Remove excessive whitespace
        text = ' '.join(text.split())
        return text
