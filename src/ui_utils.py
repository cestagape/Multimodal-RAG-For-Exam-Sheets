import base64
import fitz  # PyMuPDF
from PIL import Image
import io
import os

def get_pdf_page_image(pdf_path: str, page_num: int = 1, dpi: int = 72) -> Image.Image:
    """
    Generates an image of a specific page of the PDF.
    
    Args:
        pdf_path: Path to the PDF file
        page_num: 1-based page number
        dpi: DPI for rendering (quality control)
    """
    try:
        doc = fitz.open(pdf_path)
        page_idx = page_num - 1
        if 0 <= page_idx < len(doc):
            page = doc[page_idx]
            # Calculate matrix based on DPI (72 is default scale 1.0)
            zoom = dpi / 72
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix)
            img_data = pix.tobytes("png")
            return Image.open(io.BytesIO(img_data))
    except Exception as e:
        # print(f"Error generating preview for {pdf_path} p{page_num}: {e}")
        pass
    return None

def get_pdf_cover(pdf_path: str) -> Image.Image:
    """Generates a thumbnail image of the first page of the PDF."""
    try:
        doc = fitz.open(pdf_path)
        if len(doc) > 0:
            page = doc[0]
            pix = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5)) # Scale down for thumbnail
            img_data = pix.tobytes("png")
            return Image.open(io.BytesIO(img_data))
    except Exception as e:
        # print(f"Error generating thumbnail for {pdf_path}: {e}")
        pass
    return None

def get_base64_pdf(pdf_path: str) -> str:
    """Reads a PDF and returns a base64 string for embedding/downloading."""
    try:
        with open(pdf_path, "rb") as f:
            base64_pdf = base64.b64encode(f.read()).decode('utf-8')
        return f"data:application/pdf;base64,{base64_pdf}"
    except Exception as e:
        # print(f"Error reading PDF {pdf_path}: {e}")
        return ""
