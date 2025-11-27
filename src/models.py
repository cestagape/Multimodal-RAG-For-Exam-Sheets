
# Data models and schemas
from dataclasses import dataclass

@dataclass
class PageMetadata:
    pdf_name: str
    page_num: int
    text: str
    embedding_index: int
