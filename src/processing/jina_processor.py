"""
Task-based PDF processor for Jina-embeddings-v4.

Segments PDFs by header-detected task boundaries (ported from
RAG-for-Exam-Sheets/src/chunking.py) and returns one cropped image per task.
"""

import logging
from typing import Any, Dict, List

import numpy as np
import pymupdf
from PIL import Image

from .base import DocumentProcessor

logger = logging.getLogger(__name__)

MAX_MULTIPAGE_MP = 20
MAX_MULTIPAGE_PIXELS = MAX_MULTIPAGE_MP * 1_000_000


# ---------------------------------------------------------------------------
# Public processor
# ---------------------------------------------------------------------------

class JinaPDFProcessor(DocumentProcessor):
    """
    Chunks a PDF by task headers and renders each task region as a PIL image.
    Falls back to page-level chunks when no headers are found.

    chunking_mode:
      "task" — detect task headers, crop each task region (default)
      "page" — one full-page image per page, no header detection
    """

    def __init__(self, dpi: int = 150, chunking_mode: str = "task"):
        self.dpi = dpi
        self.chunking_mode = chunking_mode

    def process(self, file_path: str) -> List[Dict[str, Any]]:
        logger.info(f"JinaPDFProcessor: processing {file_path} (mode={self.chunking_mode})")

        if self.chunking_mode == "page":
            tasks = _extract_pages_from_pdf(file_path)
        else:
            tasks = _extract_tasks_from_pdf(file_path, dpi=self.dpi)
            if not tasks:
                logger.warning(
                    f"No task headers found in {file_path}. Falling back to page-level chunks."
                )
                tasks = _extract_pages_from_pdf(file_path)

        chunks = []
        for task in tasks:
            img = _render_task_image(file_path, task, dpi=self.dpi)
            first_page = task["pages"][0] + 1  # convert to 1-indexed for UI
            chunks.append({
                "content": img,
                "type": "image",
                "metadata": {
                    "source": file_path,
                    "page": first_page,
                    "task_header": task["header"],
                    "pages": [p + 1 for p in task["pages"]],
                },
            })

        logger.info(f"JinaPDFProcessor: extracted {len(chunks)} chunk(s)")
        return chunks


# ---------------------------------------------------------------------------
# Chunking helpers (ported from RAG-for-Exam-Sheets/src/chunking.py)
# ---------------------------------------------------------------------------

def _extract_tasks_from_pdf(pdf_path: str, dpi: int = 150) -> List[Dict]:
    """Detect headers by font size and split the PDF into task chunks."""
    doc = pymupdf.open(pdf_path)

    all_blocks = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        for block in page.get_text("dict")["blocks"]:
            if "lines" not in block:
                continue
            block_text = ""
            max_font_size = 0
            for line in block["lines"]:
                for span in line["spans"]:
                    block_text += span["text"] + " "
                    max_font_size = max(max_font_size, span["size"])
            if block_text.strip():
                all_blocks.append({
                    "text": block_text.strip(),
                    "bbox": block["bbox"],
                    "page": page_num,
                    "font_size": max_font_size,
                })

    if not all_blocks:
        doc.close()
        return []

    font_sizes = [b["font_size"] for b in all_blocks]
    avg_font_size = np.mean(font_sizes)
    header_threshold = avg_font_size * 1.25

    headers = [b for b in all_blocks if b["font_size"] >= header_threshold]

    # Drop document-level title (first page, top 20%)
    if headers:
        first = headers[0]
        page_height = doc[first["page"]].rect.height
        if first["page"] == 0 and first["bbox"][1] < page_height * 0.2:
            headers = headers[1:]

    if not headers:
        doc.close()
        return []

    tasks = []
    for i, header in enumerate(headers):
        task_blocks = [header]
        start_page = header["page"]
        start_y = header["bbox"][1]

        if i + 1 < len(headers):
            end_page = headers[i + 1]["page"]
            end_y = headers[i + 1]["bbox"][1]
        else:
            end_page = len(doc) - 1
            end_y = doc[end_page].rect.height

        for block in all_blocks:
            if block is header:
                continue
            page = block["page"]
            bbox = block["bbox"]
            if page == start_page:
                if bbox[1] >= start_y:
                    task_blocks.append(block)
            elif start_page < page < end_page:
                task_blocks.append(block)
            elif page == end_page and page != start_page:
                if bbox[1] < end_y:
                    task_blocks.append(block)

        pages_spanned = sorted(set(b["page"] for b in task_blocks))
        bboxes_by_page = {}
        for pn in pages_spanned:
            pb = [b for b in task_blocks if b["page"] == pn]
            if pb:
                bboxes_by_page[pn] = (
                    min(b["bbox"][0] for b in pb),
                    min(b["bbox"][1] for b in pb),
                    max(b["bbox"][2] for b in pb),
                    max(b["bbox"][3] for b in pb),
                )

        tasks.append({
            "text": "\n".join(b["text"] for b in task_blocks),
            "header": header["text"],
            "pages": pages_spanned,
            "bboxes_by_page": bboxes_by_page,
            "is_multipage": len(pages_spanned) > 1,
        })

    doc.close()
    return tasks


def _extract_pages_from_pdf(pdf_path: str) -> List[Dict]:
    """Fallback: one chunk per page."""
    doc = pymupdf.open(pdf_path)
    chunks = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        rect = page.rect
        chunks.append({
            "text": page.get_text("text").strip(),
            "header": f"Page {page_num + 1}",
            "pages": [page_num],
            "bboxes_by_page": {page_num: (rect.x0, rect.y0, rect.x1, rect.y1)},
            "is_multipage": False,
        })
    doc.close()
    return chunks


def _render_task_image(pdf_path: str, task: Dict, dpi: int = 150) -> Image.Image:
    """Crop and render all pages belonging to a task, concatenating vertically."""
    doc = pymupdf.open(pdf_path)
    page_images = []

    for page_num in task["pages"]:
        page = doc[page_num]
        bbox = task["bboxes_by_page"][page_num]
        rect = pymupdf.Rect(bbox)
        mat = pymupdf.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, clip=rect)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        page_images.append(img)

    doc.close()

    if len(page_images) == 1:
        return page_images[0]
    return _concatenate_images_vertically(page_images)


def _concatenate_images_vertically(images: List[Image.Image]) -> Image.Image:
    total_width = max(img.width for img in images)
    total_height = sum(img.height for img in images)
    total_pixels = total_width * total_height

    if total_pixels > MAX_MULTIPAGE_PIXELS:
        scale = (MAX_MULTIPAGE_PIXELS / total_pixels) ** 0.5
        images = [
            img.resize(
                (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                Image.Resampling.LANCZOS,
            )
            for img in images
        ]
        total_width = max(img.width for img in images)
        total_height = sum(img.height for img in images)

    combined = Image.new("RGB", (total_width, total_height), "white")
    y_offset = 0
    for img in images:
        if img.width != total_width:
            new_h = max(1, int(img.height * total_width / img.width))
            img = img.resize((total_width, new_h), Image.Resampling.LANCZOS)
        combined.paste(img, (0, y_offset))
        y_offset += img.height

    return combined
