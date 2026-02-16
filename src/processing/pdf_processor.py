
import logging

from .base import DocumentProcessor
from .vlm_extractor import VLMTextExtractor
from .nougat_extractor import NougatTextExtractor

from PIL import Image
from typing import Any, Dict, List, Tuple, Optional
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


class PDFVLMTextProcessor(DocumentProcessor):
    """
    Processes PDFs into text chunks using VLM-based text extraction.

    This processor combines PDFImageProcessor's image extraction with
    VLMTextExtractor's text extraction capabilities. It converts PDF pages
    to images and then uses a Vision-Language Model (Qwen2.5-VL) to extract
    text from those images.

    The extracted text can then be embedded using standard text embedding models,
    providing an alternative to direct PDF text extraction or OCR.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        dpi: int = 300,
        batch_size: int = 1,
        device: Optional[str] = None
    ):
        """
        Initialize PDFVLMTextProcessor.

        Args:
            model_name: HuggingFace model identifier for Qwen2.5-VL
            dpi: Resolution for PDF to image conversion
            batch_size: Number of pages to process in each batch
            device: Computing device ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.dpi = dpi
        self.batch_size = batch_size
        self.vlm_extractor = VLMTextExtractor(model_name=model_name, device=device)
        logger.info(f"PDFVLMTextProcessor initialized with {model_name} at {dpi} DPI")

    def process(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Process a PDF by extracting images and then extracting text using VLM.

        Args:
            file_path: Path to the PDF file to process

        Returns:
            List of chunks, each containing:
                - content: Extracted text (str)
                - type: "text"
                - metadata: dict with source and page number
        """
        chunks = []

        try:
            logger.info(f"Processing PDF with VLM: {file_path}")
            doc = fitz.open(file_path)

            # Convert all pages to images first
            images = []
            page_numbers = []

            for page in doc:
                pix = page.get_pixmap(dpi=self.dpi)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(img)
                page_numbers.append(page.number + 1)

            doc.close()
            logger.info(f"Converted {len(images)} pages to images")

            # Extract text from all images using VLM in batches
            extracted_texts = self.vlm_extractor.extract_text_batch(
                images,
                batch_size=self.batch_size
            )

            # Create chunks with extracted text
            for page_num, text in zip(page_numbers, extracted_texts):
                # Preprocess text (remove excessive whitespace)
                text = ' '.join(text.split())

                if text:  # Only include non-empty pages
                    chunks.append({
                        "content": text,
                        "type": "text",
                        "metadata": {
                            "source": file_path,
                            "page": page_num
                        }
                    })
                else:
                    logger.warning(f"Page {page_num} in {file_path} produced empty text")

            logger.info(f"Extracted text from {len(chunks)} pages using VLM")

        except Exception as e:
            logger.error(f"Error processing {file_path} with VLM: {e}")
            raise

        return chunks


class PDFNougatTextProcessor(DocumentProcessor):
    """
    Processes PDFs into text chunks using Nougat-based text extraction.

    This processor is optimized for scientific documents and academic papers.
    It combines PDF-to-image conversion with Nougat's specialized OCR for
    scientific content, including mathematical equations and LaTeX formatting.

    The extracted text can then be embedded using standard text embedding models.
    """

    def __init__(
        self,
        model_name: str = "facebook/nougat-small",
        dpi: int = 150,
        batch_size: int = 1,
        device: Optional[str] = None
    ):
        """
        Initialize PDFNougatTextProcessor.

        Args:
            model_name: HuggingFace model identifier for Nougat
            dpi: Resolution for PDF to image conversion (150-200 recommended for Nougat)
            batch_size: Number of pages to process in each batch (1 recommended for memory safety)
            device: Computing device ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.dpi = dpi
        self.batch_size = batch_size
        self.nougat_extractor = NougatTextExtractor(model_name=model_name, device=device)
        logger.info(f"PDFNougatTextProcessor initialized with {model_name} at {dpi} DPI")

    def process(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Process a PDF by extracting images and then extracting text using Nougat.

        Args:
            file_path: Path to the PDF file to process

        Returns:
            List of chunks, each containing:
                - content: Extracted text (str, markdown/LaTeX format)
                - type: "text"
                - metadata: dict with source and page number
        """
        chunks = []

        try:
            logger.info(f"Processing PDF with Nougat: {file_path}")
            doc = fitz.open(file_path)

            # Convert all pages to images first
            images = []
            page_numbers = []

            for page in doc:
                pix = page.get_pixmap(dpi=self.dpi)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(img)
                page_numbers.append(page.number + 1)

            doc.close()
            logger.info(f"Converted {len(images)} pages to images")

            # Extract text from all images using Nougat in batches
            extracted_texts = self.nougat_extractor.extract_text_batch(
                images,
                batch_size=self.batch_size
            )

            # Create chunks with extracted text
            for page_num, text in zip(page_numbers, extracted_texts):
                # Preprocess text (remove excessive whitespace)
                text = ' '.join(text.split())

                if text:  # Only include non-empty pages
                    chunks.append({
                        "content": text,
                        "type": "text",
                        "metadata": {
                            "source": file_path,
                            "page": page_num
                        }
                    })
                else:
                    logger.warning(f"Page {page_num} in {file_path} produced empty text")

            logger.info(f"Extracted text from {len(chunks)} pages using Nougat")

        except Exception as e:
            logger.error(f"Error processing {file_path} with Nougat: {e}")
            raise

        return chunks