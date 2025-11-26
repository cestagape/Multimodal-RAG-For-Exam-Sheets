
# Data models and schemas
from dataclasses import dataclass


@dataclass
class PageMetadata:
    """
    Metadata for each PDF page
    
    FILE: src/models.py
    PURPOSE: Store structured information about each PDF page
    """
    pdf_name: str
    page_num: int
    text: str
    embedding_index: int
