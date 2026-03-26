"""
VLM-based text extraction using Qwen2.5-VL-3B.

This module provides a VLMTextExtractor class that uses a Vision-Language Model
to extract text from PDF page images. The extracted text can then be embedded
using standard text embedding models.
"""

import logging
from typing import List, Union, Optional
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from transformers import BitsAndBytesConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VLMTextExtractor:
    """
    Extract text from images using Qwen2.5-VL-3B Vision-Language Model.

    This class uses Qwen2.5-VL-3B to perform OCR-like text extraction from
    PDF page images. The model is loaded lazily (on first use) and supports
    both single image and batch processing.

    Attributes:
        model_name: Name of the Qwen2.5-VL model to use
        device: Computing device (cuda/cpu)
        model: The loaded Qwen2.5-VL model (lazy loaded)
        processor: The model's image/text processor (lazy loaded)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: Optional[str] = None
    ):
        """
        Initialize VLMTextExtractor.

        Args:
            model_name: HuggingFace model identifier for Qwen2.5-VL
            device: Device to load model on ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None

        logger.info(f"VLMTextExtractor initialized with model: {model_name}")
        logger.info(f"Device: {self.device}")

   

    def load_model(self):
        if self.model is not None:
            return

        logger.info(f"Loading VLM model: {self.model_name}")

        try:
            if self.device == "cuda":
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    llm_int8_enable_fp32_cpu_offload=True,
                )

                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    quantization_config=bnb_config,
                    max_memory={0: "4GiB", "cpu": "8GiB"},
                )
            else:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=False,
                ).to(self.device)

            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model.eval()
            logger.info(f"Model loaded successfully on {self.device}")

        except Exception as e:
            logger.error(f"Error loading VLM model: {e}")
            raise

    def _resize_for_vlm(self, image: Image.Image, max_side: int = 1280) -> Image.Image:
            w, h = image.size
            m = max(w, h)
            if m <= max_side:
                return image
            scale = max_side / m
            return image.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
        
    def extract_text(self, image: Image.Image) -> str:
        """
        Extract text from a single image.

        Args:
            image: PIL Image to extract text from

        Returns:
            Extracted text as a string
        """
        
        image = self._resize_for_vlm(image, max_side=1280)
        # Ensure model is loaded
        if self.model is None:
            self.load_model()

        try:
            # Create message for the model with text extraction prompt
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                        },
                        {
                            "type": "text",
                            "text": "Extract all text from this image. Return only the text content, preserving the layout and structure as much as possible."
                        },
                    ],
                }
            ]

            # Prepare inputs for the model
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            
            
            # Move inputs to device and ensure dtype matches model (float16 for quantized models)
            if self.device == "cuda":
                # Convert all floating point tensors to float16 for 4-bit quantized model
                processed_inputs = {}
                for k, v in inputs.items():
                    if hasattr(v, 'to'):
                        if hasattr(v, 'dtype') and torch.is_floating_point(v):
                            # Convert floating point tensors to float16
                            processed_inputs[k] = v.to(self.device, dtype=torch.float16)
                        else:
                            # Keep integer tensors as-is
                            processed_inputs[k] = v.to(self.device)
                    else:
                        processed_inputs[k] = v
                inputs = processed_inputs
            else:
                inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}

            # Generate text
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    do_sample=False  # Deterministic for consistent results
                )

            # Trim input tokens and decode
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]

            extracted_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            return extracted_text.strip()

        except Exception as e:
            logger.error(f"Error extracting text from image: {e}")
            return ""

    def extract_text_batch(
        self,
        images: List[Image.Image],
        batch_size: int = 1
    ) -> List[str]:
        """
        Extract text from multiple images in batches.

        This method processes images in batches for better efficiency when
        dealing with multiple pages.

        Args:
            images: List of PIL Images to extract text from
            batch_size: Number of images to process in each batch

        Returns:
            List of extracted text strings, one per image
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()

        logger.info(f"Processing {len(images)} images in batches of {batch_size}")

        results = []

        # Process in batches
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            logger.debug(f"Processing batch {i//batch_size + 1}/{(len(images)-1)//batch_size + 1}")

            for image in batch:
                text = self.extract_text(image)
                results.append(text)

        logger.info(f"Extracted text from {len(results)} images")
        return results

    def __del__(self):
        """Clean up resources when the extractor is destroyed."""
        if self.model is not None:
            del self.model
            del self.processor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
