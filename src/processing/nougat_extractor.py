"""
Nougat-based text extraction for scientific documents.

This module provides a NougatTextExtractor class that uses Facebook's Nougat model
to extract text from scientific PDF page images. Nougat is specifically designed
for academic papers and outputs markdown/LaTeX formatted text.
"""

import gc
import logging
from typing import List, Optional
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, NougatProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NougatTextExtractor:
    """
    Extract text from scientific document images using Facebook's Nougat model.

    Nougat (Neural Optical Understanding for Academic Documents) is optimized
    for extracting text from scientific papers, including mathematical equations
    and complex formatting.

    Attributes:
        model_name: Name of the Nougat model to use
        device: Computing device (cuda/cpu)
        model: The loaded Nougat model (lazy loaded)
        processor: The model's image/text processor (lazy loaded)
    """

    def __init__(
        self,
        model_name: str = "facebook/nougat-small",
        device: Optional[str] = None
    ):
        """
        Initialize NougatTextExtractor.

        Args:
            model_name: HuggingFace model identifier for Nougat
            device: Device to load model on ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None

        logger.info(f"NougatTextExtractor initialized with model: {model_name}")
        logger.info(f"Device: {self.device}")

    def load_model(self):
        """
        Load the Nougat model and processor into memory.

        This method implements lazy loading - the model is only loaded when
        first needed, not during initialization.
        """
        if self.model is not None:
            logger.debug("Model already loaded")
            return

        logger.info(f"Loading Nougat model: {self.model_name}")

        try:
            # Load processor
            self.processor = NougatProcessor.from_pretrained(self.model_name)

            # Load model with appropriate settings based on device
            if self.device == "cuda":
                self.model = VisionEncoderDecoderModel.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            else:
                self.model = VisionEncoderDecoderModel.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=False,
                )
                self.model.to(self.device)

            self.model.eval()
            logger.info(f"Model loaded successfully on {self.device}")

        except Exception as e:
            logger.error(f"Error loading Nougat model: {e}")
            raise

    def _resize_for_nougat(self, image: Image.Image, max_size: int = 1920) -> Image.Image:
        """
        Resize image if needed to prevent memory issues.

        Args:
            image: PIL Image to resize
            max_size: Maximum dimension (width or height)

        Returns:
            Resized image if needed, original otherwise
        """
        w, h = image.size
        max_dim = max(w, h)

        if max_dim <= max_size:
            return image

        scale = max_size / max_dim
        new_size = (int(w * scale), int(h * scale))
        logger.debug(f"Resizing image from {image.size} to {new_size}")
        return image.resize(new_size, Image.BICUBIC)

    def extract_text(self, image: Image.Image) -> str:
        """
        Extract text from a single image.

        Args:
            image: PIL Image to extract text from

        Returns:
            Extracted text as a string (markdown/LaTeX format)
        """
        # Resize image to prevent memory issues
        image = self._resize_for_nougat(image, max_size=1920)

        # Ensure model is loaded
        if self.model is None:
            self.load_model()

        try:
            # Process image
            pixel_values = self.processor(image, return_tensors="pt").pixel_values

            # Move to device and match model dtype (float16 for CUDA, float32 for CPU)
            if self.device == "cuda":
                pixel_values = pixel_values.to(self.device, dtype=torch.float16)
            else:
                pixel_values = pixel_values.to(self.device)

            # Generate text with inference mode for efficiency
            with torch.inference_mode():
                outputs = self.model.generate(
                    pixel_values,
                    max_new_tokens=512,
                    do_sample=False,  # Deterministic for consistent results
                    num_beams=1,      # Greedy decoding for speed
                )

            # Decode output
            extracted_text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]

            # Cleanup
            del pixel_values, outputs
            if self.device == "cuda":
                torch.cuda.empty_cache()

            return extracted_text.strip()

        except Exception as e:
            logger.error(f"Error extracting text from image: {e}")
            return ""
        finally:
            # Ensure cleanup even on error
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def extract_text_batch(
        self,
        images: List[Image.Image],
        batch_size: int = 1
    ) -> List[str]:
        """
        Extract text from multiple images in batches.

        Note: For Nougat, batch_size=1 is recommended for memory safety,
        especially on GPUs with limited VRAM.

        Args:
            images: List of PIL Images to extract text from
            batch_size: Number of images to process in each batch (default: 1)

        Returns:
            List of extracted text strings, one per image
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()

        logger.info(f"Processing {len(images)} images with batch_size={batch_size}")

        results = []

        # Process in batches (typically batch_size=1 for memory safety)
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(images) - 1) // batch_size + 1

            logger.debug(f"Processing batch {batch_num}/{total_batches}")

            for image in batch:
                text = self.extract_text(image)
                results.append(text)

            # Cleanup between batches
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

        logger.info(f"Extracted text from {len(results)} images")
        return results

    def __del__(self):
        """Clean up resources when the extractor is destroyed."""
        if self.model is not None:
            del self.model
            del self.processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
