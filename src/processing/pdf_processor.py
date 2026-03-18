
import logging

from .base import DocumentProcessor

from PIL import Image
from typing import Any, Dict, List, Tuple
import fitz  # PyMuPDF


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PDFImageProcessor(DocumentProcessor):
    """
    Processes PDFs into images (one per page).
    Suitable for multimodal models like ColPali.
    """
    def __init__(self, dpi: int = 150):
        # 150 DPI is sufficient for ColPali's 448x448 input and much faster/lighter than 300
        self.dpi = dpi

    def process(self, file_path: str) -> List[Dict[str, Any]]:
        images = []
        logger.info(f"PDFImageProcessor: Processing {file_path}")
        try:
            doc = fitz.open(file_path)
            logger.info(f"PDFImageProcessor: Opened {file_path} with {len(doc)} pages")
            for page in doc:
                pix = page.get_pixmap(dpi=self.dpi)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                
                images.append({
                    "content": img,
                    "type": "image",
                    "metadata": {
                        "source": file_path,
                        "page": page.number + 1
                    }
                })
            doc.close()
            logger.info(f"PDFImageProcessor: Successfully converted {len(images)} pages to images")
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
        return images
    
#TODO Align with DocumentProcessor base class? -> return chunks dict
class PDFTextProcessor(DocumentProcessor):
    def process(self, file_path: str) -> List[Dict[str, Any]]:
        """
        For compatibility with DocumentProcessor base class.
        """
        pages = self.extract_pages(file_path)
        chunks = []
        for page_num, text in pages:
            chunks.append({
                "content": self.preprocess_text(text),
                "type": "text",
                "metadata": {
                    "source": file_path,
                    "page": page_num + 1 
                }
            })
        return chunks

    @staticmethod
    def extract_pages(pdf_path: str) -> List[Tuple[int, str]]:
        """
        Read PDF and extract raw text from each page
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
        # Remove excessive whitespace
        text = ' '.join(text.split())
        return text
    
class PDFTextOCRProcessor(DocumentProcessor):
    """
    Processes PDFs into text chunks using an OCR engine.
    """
    def __init__(self, ocr_engine, dpi: int = 300):
        self.ocr_engine = ocr_engine
        self.dpi = dpi

    def process(self, file_path: str) -> List[Dict[str, Any]]:
        chunks = []
        logger.info(f"PDFTextOCRProcessor: Processing {file_path}")
        try:
            doc = fitz.open(file_path)
            logger.info(f"PDFTextOCRProcessor: Opened {file_path} with {len(doc)} pages")
            for page in doc:
                # Convert page to image first for OCR
                pix = page.get_pixmap(dpi=self.dpi) # DPI might need adjustment for OCR
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = self.ocr_engine.extract_text(img)
                
                chunks.append({
                    "content": text,
                    "type": "text",
                    "metadata": {
                        "source": file_path,
                        "page": page.number + 1
                    }
                })
            doc.close()
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
        return chunks