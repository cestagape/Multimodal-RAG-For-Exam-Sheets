"""
Example usage of VLM-based text extraction for PDF search.

This example demonstrates how to use the new VLM text extraction mode
in your PDF semantic search application.
"""

from pathlib import Path
from src.config import Config
from src.system import PDFRetrievalSystem

# ============================================================================
# Example 1: Basic Usage - Process and Search with VLM
# ============================================================================

def example_basic_usage():
    """Basic usage of VLM text extraction mode."""
    print("=" * 70)
    print("Example 1: Basic VLM Text Extraction")
    print("=" * 70)

    # Create config with VLM mode
    # Format: "VLM_MODEL+TEXT_EMBEDDING_MODEL"
    config = Config()
    config.model_name = "Qwen/Qwen2.5-VL-3B-Instruct+all-MiniLM-L6-v2"

    # Initialize system
    system = PDFRetrievalSystem(config)
    print(f"Mode: {system.mode}")

    # Process a PDF
    pdf_path = "data/pdfs/exam_paper_2023.pdf"
    if Path(pdf_path).exists():
        print(f"\nProcessing: {pdf_path}")
        system.process_pdf(pdf_path)

        # Search
        query = "What is the first question about?"
        print(f"\nSearching for: '{query}'")
        results = system.search(query, top_k=3)

        # Display results
        for i, result in enumerate(results, 1):
            print(f"\n--- Result {i} ---")
            print(f"PDF: {result['pdf_name']}")
            print(f"Page: {result['page_num']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Text: {result['text'][:150]}...")
    else:
        print(f"PDF not found: {pdf_path}")


# ============================================================================
# Example 2: Compare with Other Modes
# ============================================================================

def example_compare_modes():
    """Compare VLM text extraction with other modes."""
    print("\n" + "=" * 70)
    print("Example 2: Comparing Different Modes")
    print("=" * 70)

    pdf_path = "data/pdfs/exam_paper_2023.pdf"
    query = "derivatives"

    modes = [
        ("all-MiniLM-L6-v2", "text"),
        ("vidore/colpali-v1.2", "multimodal"),
        ("Qwen/Qwen2.5-VL-3B-Instruct", "vlm_text"),
    ]

    if not Path(pdf_path).exists():
        print(f"PDF not found: {pdf_path}")
        return

    for model_name, mode_name in modes:
        print(f"\n--- Testing {mode_name} mode with {model_name} ---")

        config = Config()
        config.model_name = model_name
        system = PDFRetrievalSystem(config)

        # Load or process
        if not system.storage.get_all_pdfs():
            print(f"Processing PDF...")
            system.process_pdf(pdf_path)
        else:
            print(f"Loading cached embeddings...")
            system.load_all_pdfs()

        # Search
        results = system.search(query, top_k=3)
        print(f"Top result: Page {results[0]['page_num']} (score: {results[0]['score']:.4f})")


# ============================================================================
# Example 3: Batch Processing Multiple PDFs
# ============================================================================

def example_batch_processing():
    """Process multiple PDFs with VLM text extraction."""
    print("\n" + "=" * 70)
    print("Example 3: Batch Processing Multiple PDFs")
    print("=" * 70)

    # Setup
    config = Config()
    config.model_name = "Qwen/Qwen2.5-VL-3B-Instruct+all-MiniLM-L6-v2"
    system = PDFRetrievalSystem(config)

    # Get all PDFs
    pdfs_dir = Path("data/pdfs")
    pdf_files = list(pdfs_dir.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDFs to process")

    # Process each PDF
    for i, pdf_path in enumerate(pdf_files, 1):
        print(f"\n[{i}/{len(pdf_files)}] Processing: {pdf_path.name}")
        try:
            system.process_pdf(str(pdf_path))
        except Exception as e:
            print(f"Error processing {pdf_path.name}: {e}")

    # Now you can search across all PDFs
    print("\n" + "-" * 70)
    print("All PDFs processed! You can now search across all documents.")

    query = "calculus"
    results = system.search(query, top_k=5)

    print(f"\nSearch results for '{query}':")
    for result in results:
        print(f"  - {result['pdf_name']} (page {result['page_num']}): {result['score']:.4f}")


# ============================================================================
# Example 4: Custom Configuration
# ============================================================================

def example_custom_config():
    """Use custom VLM configuration."""
    print("\n" + "=" * 70)
    print("Example 4: Custom VLM Configuration")
    print("=" * 70)

    from src.processing.pdf_processor import PDFVLMTextProcessor
    from src.embeddings.text import TextEmbeddingModel

    # Create custom processor with specific settings
    processor = PDFVLMTextProcessor(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        dpi=400,  # Higher resolution for better quality
        batch_size=2,  # Smaller batch for limited VRAM
        device="cuda"  # Force GPU usage
    )

    # Create custom embedding model
    embedding_model = TextEmbeddingModel("sentence-transformers/all-mpnet-base-v2")

    # Use in system (would need to manually set these)
    config = Config()
    system = PDFRetrievalSystem(config)
    system.processor = processor
    system.embedding_gen = embedding_model
    system.mode = "vlm_text"

    print(f"Custom processor: DPI={processor.dpi}, Batch={processor.batch_size}")
    print(f"Custom embedding model: {embedding_model.model_name}")


# ============================================================================
# Example 5: Direct VLM Extractor Usage
# ============================================================================

def example_direct_vlm_usage():
    """Use VLMTextExtractor directly for custom workflows."""
    print("\n" + "=" * 70)
    print("Example 5: Direct VLM Extractor Usage")
    print("=" * 70)

    from src.processing.vlm_extractor import VLMTextExtractor
    from PIL import Image
    import fitz  # PyMuPDF

    # Initialize extractor
    extractor = VLMTextExtractor(model_name="Qwen/Qwen2.5-VL-3B-Instruct")

    # Extract from a specific page
    pdf_path = "data/pdfs/exam_paper_2023.pdf"
    page_num = 0  # First page

    if Path(pdf_path).exists():
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        # Convert to image
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Extract text
        print(f"Extracting text from page {page_num + 1}...")
        text = extractor.extract_text(img)

        print(f"\nExtracted {len(text)} characters")
        print(f"Preview:\n{text[:300]}...")

        doc.close()
    else:
        print(f"PDF not found: {pdf_path}")


# ============================================================================
# Example 6: Search with Different Text Embedding Models
# ============================================================================

def example_different_text_models():
    """Try different text embedding models with VLM extraction."""
    print("\n" + "=" * 70)
    print("Example 6: Different Text Embedding Models")
    print("=" * 70)

    pdf_path = "data/pdfs/exam_paper_2023.pdf"
    query = "linear algebra"

    if not Path(pdf_path).exists():
        print(f"PDF not found: {pdf_path}")
        return

    # Different text embedding models to try with VLM
    text_models = [
        "all-MiniLM-L6-v2",  # Fast, small
        "all-mpnet-base-v2",  # Better quality
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # Multilingual
    ]

    for text_model in text_models:
        print(f"\n--- VLM + {text_model} ---")

        config = Config()
        config.model_name = f"Qwen/Qwen2.5-VL-3B-Instruct+{text_model}"
        system = PDFRetrievalSystem(config)

        # Process (VLM extraction is the same, only embedding differs)
        # In practice, you'd cache the VLM extraction and only re-embed
        system.process_pdf(pdf_path)

        # Search
        results = system.search(query, top_k=3)
        print(f"Top result score: {results[0]['score']:.4f}")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("VLM TEXT EXTRACTION - USAGE EXAMPLES")
    print("=" * 70)

    # Run examples (comment out what you don't need)
    example_basic_usage()
    # example_compare_modes()
    # example_batch_processing()
    # example_custom_config()
    # example_direct_vlm_usage()
    # example_different_text_models()

    print("\n" + "=" * 70)
    print("Examples completed!")
    print("=" * 70)
