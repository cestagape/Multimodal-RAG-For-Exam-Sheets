

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

from src.config import Config
from src.models import PageMetadata
from src.retrieval.storage import EmbeddingStorage
from src.retrieval.retrieval import RetrievalEngine
from src.processing.pdf_processor import PDFTextProcessor, PDFImageProcessor, PDFTextOCRProcessor, PDFVLMTextProcessor, PDFNougatTextProcessor
from src.processing.jina_processor import JinaPDFProcessor
from src.processing.ocr_engine import get_ocr_engine
from src.processing.cache import TextCache
from src.model_registry import ModelRegistry
from src.embeddings.text import TextEmbeddingModel
from src.embeddings.multimodal import ColPaliModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PDFRetrievalSystem:

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        logger.info(f"Model name: {self.config.model_name}")

        # Get model spec from registry
        try:
            self.model_spec = ModelRegistry.get_model_spec(self.config.model_name)
        except ValueError as e:
            logger.error(str(e))
            raise e

        # Determine mode and processor
        if self.model_spec.model_type == "jina":
            self.mode = "jina"
            dpi = self.config.dpi if self.config.dpi else 150
            self.processor = JinaPDFProcessor(dpi=dpi, chunking_mode=self.config.jina_chunking_mode)
            self.embedding_gen = self.model_spec.embedding_class(self.config.model_name)
            logger.info(f"Initialized in jina mode with JinaPDFProcessor (DPI: {dpi})")
        elif self.model_spec.is_multimodal:
            self.mode = "multimodal"
            dpi = self.config.dpi if self.config.dpi else 150
            self.processor = PDFImageProcessor(dpi=dpi)
            self.embedding_gen = self.model_spec.embedding_class(self.config.model_name)
            logger.info(f"Initialized in multimodal mode with {self.processor.__class__.__name__} (DPI: {dpi})")
        elif "nougat" in self.config.model_name.lower():
            # Nougat text extraction: Nougat extracts text from images, then text embeddings
            self.mode = "nougat_text"
            # Expected format: "facebook/nougat-small+all-MiniLM-L6-v2" or just "facebook/nougat-small"
            if "+" in self.config.model_name:
                nougat_model, text_model = self.config.model_name.split("+", 1)
            else:
                nougat_model = self.config.model_name
                text_model = self.config.default_text_embedding_model
            self.processor = PDFNougatTextProcessor(model_name=nougat_model)
            self.embedding_gen = TextEmbeddingModel(text_model)
            logger.info(f"Nougat text extraction mode: {nougat_model} + {text_model}")
        elif "qwen" in self.config.model_name.lower() and "vl" in self.config.model_name.lower():
            # VLM text extraction: VLM extracts text from images, then text embeddings
            self.mode = "vlm_text"
            # Expected format: "Qwen/Qwen2.5-VL-3B-Instruct+all-MiniLM-L6-v2" or just the VLM model
            if "+" in self.config.model_name:
                vlm_model, text_model = self.config.model_name.split("+", 1)
            else:
                vlm_model = self.config.model_name
                text_model = self.config.default_text_embedding_model
            self.processor = PDFVLMTextProcessor(model_name=vlm_model)
            self.embedding_gen = TextEmbeddingModel(text_model)
            logger.info(f"VLM text extraction mode: {vlm_model} + {text_model}")
        else:
            # Standard text extraction: Direct PDF text extraction or OCR
            self.mode = "text"
            method = self.config.text_extraction_method.lower()
            if method == "pymupdf":
                self.processor = PDFTextProcessor()
            else:
                try:
                    ocr_engine = get_ocr_engine(method)
                    self.processor = PDFTextOCRProcessor(ocr_engine)
                except Exception as e:
                    logger.warning(f"Failed to initialize OCR engine '{method}': {e}. Falling back to PyMuPDF.")
                    self.processor = PDFTextProcessor()
            self.embedding_gen = TextEmbeddingModel(self.config.model_name)
            logger.info(f"Initialized in text mode with {self.processor.__class__.__name__} (method: {method})")


        self.storage = EmbeddingStorage(self.config)
        self.retrieval = RetrievalEngine()
        
        # Initialize Cache
        base_data = Path("data") # Should match Config logic
        self.text_cache = TextCache(base_data)

    def extract_text(self, pdf_path: str, method: str) -> List[Dict]:
        """
        Extract text from PDF with caching.
        """
        pdf_name = Path(pdf_path).name
        
        # 1. Check Cache
        cached_chunks = self.text_cache.load(pdf_name, method)
        if cached_chunks:
            logger.info(f"Cache hit for {pdf_name} ({method}). Loaded {len(cached_chunks)} chunks.")
            return cached_chunks
            
        # 2. Run Extraction
        logger.info(f"Running extraction for {pdf_name} using {method}")
        method_key = method.lower()
        
        if method_key == "pymupdf":
            processor = PDFTextProcessor()
        else:
            try:
                ocr_engine = get_ocr_engine(method_key)
                processor = PDFTextOCRProcessor(ocr_engine)
            except Exception as e:
                logger.warning(f"Failed to initialize OCR engine '{method}': {e}. Falling back to PyMuPDF.")
                processor = PDFTextProcessor()
                
        chunks = processor.process(pdf_path)
        logger.info(f"Extraction complete for {pdf_name}. Extracted {len(chunks) if chunks else 0} chunks.")
        
        # 3. Save to Cache
        if chunks:
            self.text_cache.save(pdf_name, method, chunks)
            
        return chunks

    def generate_text_index(self, pdf_name: str, chunks: List[Dict], model_name: str) -> None:
        """
        Generate embeddings for a text model using pre-extracted chunks.
        """
        logger.info(f"Generating index for {pdf_name} with {model_name}. Processing {len(chunks)} chunks.")
        
        # Initialize specific model components
        spec = ModelRegistry.get_model_spec(model_name)
        embedding_gen = spec.embedding_class(model_name)
        
        # Create temp storage config for this model
        model_config = Config(model_name=model_name)
        storage = EmbeddingStorage(model_config)
        
        # Embed
        texts = [c["content"] for c in chunks]
        logger.info(f"Starting embedding generation for {len(texts)} text segments...")
        embeddings = embedding_gen.embed_documents(texts)
        logger.info(f"Embedding generation complete. Shape: {embeddings.shape if hasattr(embeddings, 'shape') else 'unknown'}")
        
        # Metadata
        metadata = []
        for idx, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            metadata.append(PageMetadata(
                pdf_name=pdf_name,
                page_num=meta["page"],
                text=chunk["content"],
                embedding_index=idx
            ))
            
        # Save
        storage.save(pdf_name, embeddings, metadata)
        
        # If this is the currently active model, update the live retrieval index
        if self.config.model_name == model_name:
            self.retrieval.add_pdf(pdf_name, embeddings, metadata)

    def run_multimodal_pipeline(self, pdf_path: str, model_name: str, jina_chunking_mode: str = "task") -> None:
        """
        Run full multimodal pipeline (Extraction + Embedding)
        """
        logger.info(f"Running multimodal pipeline for {pdf_path} with {model_name}")

        spec = ModelRegistry.get_model_spec(model_name)
        # Multimodal usually needs the raw PDF or images, so we process from scratch for now
        # (Image caching could be added later)

        if spec.model_type == "jina":
            processor = JinaPDFProcessor(chunking_mode=jina_chunking_mode)
        else:
            processor = PDFImageProcessor()
        embedding_gen = spec.embedding_class(model_name)
        
        model_config = Config(model_name=model_name)
        storage = EmbeddingStorage(model_config)
        
        # 1. Extract Images
        logger.info(f"Extracting images from {pdf_path}...")
        chunks = processor.process(pdf_path)
        if not chunks:
            logger.warning(f"No content extracted from {pdf_path}")
            return
        
        logger.info(f"Extracted {len(chunks)} images.")
            
        # 2. Embed
        # Note: ColPali embeds the images directly
        images = [c["content"] for c in chunks]
        logger.info(f"Generating image embeddings for {len(images)} images...")
        embeddings = embedding_gen.embed_documents(images)
        logger.info(f"Image embedding complete.")
        
        # 3. Save
        pdf_name = Path(pdf_path).name
        metadata = []
        for idx, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            # For Jina, store the task header as text so the UI can display it
            text_content = meta.get("task_header") if spec.model_type == "jina" else None
            metadata.append(PageMetadata(
                pdf_name=pdf_name,
                page_num=meta["page"],
                text=text_content,
                embedding_index=idx
            ))
            
        storage.save(pdf_name, embeddings, metadata)
        
        if self.config.model_name == model_name:
            self.retrieval.add_pdf(pdf_name, embeddings, metadata)

    def run_vlm_pipeline(self, pdf_path: str, model_name: str) -> None:
        """
        Run VLM text extraction + text embedding pipeline.
        Expects a composite model id like:
        - Qwen/Qwen2.5-VL-3B-Instruct+BAAI/bge-large-en-v1.5
        - facebook/nougat-small+BAAI/bge-large-en-v1.5
        """
        logger.info(f"Running VLM pipeline for {pdf_path} with {model_name}")

        spec = ModelRegistry.get_model_spec(model_name)
        if not spec.is_vlm:
            raise ValueError(f"Model '{model_name}' is not a VLM text pipeline model.")

        if "+" in model_name:
            extractor_model, text_model = model_name.split("+", 1)
        else:
            extractor_model = model_name
            text_model = self.config.default_text_embedding_model

        # Match processor family to extractor model
        if "nougat" in extractor_model.lower():
            processor = PDFNougatTextProcessor(model_name=extractor_model)
        else:
            processor = PDFVLMTextProcessor(model_name=extractor_model)

        embedding_gen = TextEmbeddingModel(text_model)
        model_config = Config(model_name=model_name)
        storage = EmbeddingStorage(model_config)

        # 1) Extract text chunks from PDF pages
        chunks = processor.process(pdf_path)
        if not chunks:
            logger.warning(f"No content extracted from {pdf_path}")
            return

        # 2) Embed extracted text
        texts = [c["content"] for c in chunks]
        embeddings = embedding_gen.embed_documents(texts)

        # 3) Save embeddings + metadata
        pdf_name = Path(pdf_path).name
        metadata = []
        for idx, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            metadata.append(PageMetadata(
                pdf_name=pdf_name,
                page_num=meta["page"],
                text=chunk["content"],
                embedding_index=idx
            ))

        storage.save(pdf_name, embeddings, metadata)

        # Update current in-memory index if this system is currently using this model
        if self.config.model_name == model_name:
            self.retrieval.add_pdf(pdf_name, embeddings, metadata)

    def process_pdf(self, pdf_path: str) -> None:
        """
        Process a PDF: extract content, generate embeddings, and save
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        # 1. Extract content
        chunks = self.processor.process(pdf_path)
        
        if not chunks:
            logger.warning(f"No content found in {pdf_path}")
            return

        logger.info(f"Extracted {len(chunks)} chunks/pages.")

        # 2. Embed
        contents = [chunk["content"] for chunk in chunks]
        logger.info(f"Generating embeddings for {len(contents)} items...")
        embeddings = self.embedding_gen.embed_documents(contents)
        logger.info(f"Embeddings generated.")
        
        # 3. Prepare Metadata
        pdf_name = Path(pdf_path).name
        metadata = []
        for idx, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            # Handle text field: if content is text (text, vlm_text, or nougat_text mode), use it; if image (multimodal), None
            if self.mode in ["text", "vlm_text", "nougat_text"]:
                text_content = chunk["content"]
            elif self.mode == "jina":
                text_content = meta.get("task_header")
            else:
                text_content = None

            metadata.append(PageMetadata(
                pdf_name=pdf_name,
                page_num=meta["page"],
                text=text_content,
                embedding_index=idx
            ))
        
        # 4. Save
        self.storage.save(pdf_name, embeddings, metadata)
        
        # 5. Add to retrieval index
        self.retrieval.add_pdf(pdf_name, embeddings, metadata)
        
        logger.info(f"Successfully processed {pdf_name}")
    
    def load_all_pdfs(self) -> None:
        """
        Load all previously processed PDFs into memory
        """
        pdf_names = self.storage.get_all_pdfs()
        logger.info(f"Loading {len(pdf_names)} processed PDFs")
        
        for pdf_name in pdf_names:
            embeddings, metadata = self.storage.load(pdf_name)
            self.retrieval.add_pdf(pdf_name, embeddings, metadata)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        logger.info(f"Searching for: '{query}' (Mode: {self.mode}, Top-K: {top_k})")

        query_embedding = self.embedding_gen.embed_query(query)

        if self.mode == "multimodal":
            # ColPali uses late-interaction scoring
            results = self.retrieval.search_colpali(query_embedding, self.embedding_gen.processor, top_k)
        else:
            # "text", "vlm_text", "nougat_text", and "jina" modes use cosine similarity
            logger.info("Performing cosine similarity search...")
            results = self.retrieval.search(query_embedding, top_k)

        logger.info(f"Found {len(results)} results")
        return results

    def get_document_status(self) -> List[Dict]:
        """
        Get status of all documents in the system across all models.
        """
        pdfs_dir = self.config.pdfs_dir
        if not pdfs_dir.exists():
            return []
            
        all_pdfs = sorted([p for p in pdfs_dir.glob("*.pdf")])
        status_list = []
        
        models = ModelRegistry.list_models()
        
        for pdf_path in all_pdfs:
            pdf_name = pdf_path.name
            
            # File info
            try:
                file_stats = pdf_path.stat()
                size_mb = file_stats.st_size / (1024 * 1024)
            except:
                size_mb = 0
            
            status = {
                "filename": pdf_name,
                "size_mb": round(size_mb, 2),
                "page_count": None
            }
            
            # Check for each model
            for model in models:
                # Create temp config to get exact path
                temp_config = Config(model_name=model)
                safe_name = pdf_path.stem
                
                # Check directly if embedding file exists
                is_indexed = (temp_config.embeddings_dir / f"{safe_name}.npy").exists()
                status[model] = is_indexed
                
                # Try to get page count from metadata if haven't found it yet and index exists
                if is_indexed and status["page_count"] is None:
                    meta_path = temp_config.metadata_dir / f"{safe_name}.json"
                    if meta_path.exists():
                        try:
                            with open(meta_path, 'r', encoding='utf-8') as f:
                                meta = json.load(f)
                                # Assuming meta is a list of PageMetadata dicts
                                if meta:
                                    pages = {m.get('page_num') for m in meta if 'page_num' in m}
                                    if pages:
                                        status["page_count"] = max(pages)
                        except Exception:
                            pass
                
            status_list.append(status)
            
        return status_list

    def delete_document(self, filename: str) -> None:
        """
        Delete a document globally (source PDF and all indices)
        """
        logger.info(f"Deleting document globally: {filename}")
        
        # 1. Delete source PDF
        pdf_path = self.config.pdfs_dir / filename
        if pdf_path.exists():
            pdf_path.unlink()
            
        # 2. Delete from all model indices
        models = ModelRegistry.list_models()
        safe_name = Path(filename).stem
        
        for model in models:
            temp_config = Config(model_name=model)
            
            # Delete embeddings
            emb_path = temp_config.embeddings_dir / f"{safe_name}.npy"
            if emb_path.exists():
                emb_path.unlink()
                
            # Delete metadata
            meta_path = temp_config.metadata_dir / f"{safe_name}.json"
            if meta_path.exists():
                meta_path.unlink()

        # 3. Remove from current memory if loaded
        if self.retrieval:
            # Try removing both full filename and stem to handle inconsistency
            self.retrieval.remove_pdf(filename) 
            self.retrieval.remove_pdf(safe_name)
