from abc import ABC, abstractmethod
from PIL import Image

class OCREngine(ABC):
    @abstractmethod
    def extract_text(self, image: Image.Image) -> str:
        pass

class TesseractOCR(OCREngine):
    def __init__(self):
        try:
            import pytesseract
            self.pytesseract = pytesseract
        except ImportError:
            raise ImportError("pytesseract is not installed.")

    def extract_text(self, image: Image.Image) -> str:
        return self.pytesseract.image_to_string(image)

class RapidOCR(OCREngine):
    def __init__(self):
        # Placeholder for RapidOCR initialization
        pass

    def extract_text(self, image: Image.Image) -> str:
        # Placeholder implementation
        return ""

class SmolDoclingOCR(OCREngine):
    def __init__(self):
        # Placeholder for SmolDocling initialization
        pass

    def extract_text(self, image: Image.Image) -> str:
        # Placeholder implementation
        return ""

def get_ocr_engine(name: str) -> OCREngine:
    if name.lower() == "tesseract":
        return TesseractOCR()
    elif name.lower() == "rapidocr":
        return RapidOCR()
    elif name.lower() == "docling":
        return SmolDoclingOCR()
    else:
        raise ValueError(f"Unknown OCR engine: {name}")

