import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class TextCache:
    """
    Manages caching of extracted text chunks to avoid re-running OCR/Extraction.
    Structure: data/cache/text_extraction/<method>/<pdf_stem>.json
    """
    def __init__(self, base_data_dir: Path):
        self.cache_dir = base_data_dir / "cache" / "text_extraction"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, pdf_name: str, method: str) -> Path:
        # Sanitize method name
        safe_method = method.lower().replace(" ", "_")
        method_dir = self.cache_dir / safe_method
        method_dir.mkdir(exist_ok=True)
        return method_dir / f"{Path(pdf_name).stem}.json"

    def save(self, pdf_name: str, method: str, chunks: List[Dict[str, Any]]) -> None:
        path = self.get_cache_path(pdf_name, method)
        try:
            # We need to serialize the chunks. 
            # Note: The 'content' field is expected to be text for text extraction.
            # If there are any non-serializable objects, they need handling, 
            # but for text extraction, it's usually just strings and ints path.
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)
            logger.info(f"Cached text for {pdf_name} using {method}")
        except Exception as e:
            logger.error(f"Failed to cache text for {pdf_name}: {e}")

    def load(self, pdf_name: str, method: str) -> Optional[List[Dict[str, Any]]]:
        path = self.get_cache_path(pdf_name, method)
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load cache for {pdf_name}: {e}")
        return None
    
    def exists(self, pdf_name: str, method: str) -> bool:
        return self.get_cache_path(pdf_name, method).exists()
