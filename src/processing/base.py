from abc import ABC, abstractmethod
from typing import List, Any, Dict

class DocumentProcessor(ABC):
    """Base class for processing documents (PDFs) into ingestible chunks (images or text)."""
    
    @abstractmethod
    def process(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Process a file and return a list of chunks.
        Each chunk should contain the content (image or text) and metadata (page number, source file).
        """
        pass
