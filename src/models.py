
# Data models and schemas
from dataclasses import dataclass
from typing import Optional

@dataclass
class PageMetadata:
    pdf_name: str
    page_num: int
    embedding_index: int
    text: Optional[str] = None # ColPali uses images only
    
