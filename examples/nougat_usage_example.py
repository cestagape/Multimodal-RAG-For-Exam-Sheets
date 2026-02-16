"""
Example usage of Nougat-based text extraction for PDF search.

This example demonstrates how to use the Nougat text extraction mode
for scientific documents and academic papers.
"""

from pathlib import Path
from src.config import Config
from src.system import PDFRetrievalSystem


def example_basic_nougat():
    """Basic usage of Nougat text extraction mode."""
    print("=" * 70)
    print("Example 1: Basic Nougat Text Extraction")
    print("=" * 70)

    # Create config with Nougat mode
    # Format: "NOUGAT_MODEL+TEXT_EMBEDDING_MODEL"
    config = Config()
    config.model_name = "facebook/nougat-small+all-MiniLM-L6-v2"

    # Initialize system
    system = PDFRetrievalSystem(config)
    print(f"Mode: {system.mode}")

    # Process a scientific PDF
    pdf_path = "data/pdfs/scientific_paper.pdf"
    if Path(pdf_path).exists():
        print(f"\nProcessing: {pdf_path}")
        system.process_pdf(pdf_path)

        # Search
        query = "What is the main contribution of this paper?"
        print(f"\nSearching for: '{query}'")
        results = system.search(query, top_k=3)

        # Display results
        for i, result in enumerate(results, 1):
            print(f"\n--- Result {i} ---")
            print(f"PDF: {result['pdf_name']}")
            print(f"Page: {result['page_num']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Text: {result['text'][:200]}...")
    else:
        print(f"PDF not found: {pdf_path}")
        print("Using any available PDF for demonstration...")

        # Try to use any PDF in the directory
        pdfs_dir = Path("data/pdfs")
        pdf_files = list(pdfs_dir.glob("*.pdf"))

        if pdf_files:
            pdf_path = str(pdf_files[0])
            print(f"\nProcessing: {pdf_path}")
            system.process_pdf(pdf_path)

            query = "equation"
            print(f"\nSearching for: '{query}'")
            results = system.search(query, top_k=3)

            for i, result in enumerate(results, 1):
                print(f"\n--- Result {i} ---")
                print(f"PDF: {result['pdf_name']}")
                print(f"Page: {result['page_num']}")
                print(f"Score: {result['score']:.4f}")
        else:
            print("No PDFs found in data/pdfs directory")


def example_custom_nougat():
    """Use custom Nougat configuration for scientific documents."""
    print("\n" + "=" * 70)
    print("Example 2: Custom Nougat Configuration")
    print("=" * 70)

    from src.processing.pdf_processor import PDFNougatTextProcessor
    from src.embeddings.text import TextEmbeddingModel

    # Create custom processor with specific settings
    processor = PDFNougatTextProcessor(
        model_name="facebook/nougat-small",
        dpi=150,  # Lower DPI for faster processing (Nougat works well at 150)
        batch_size=1,  # Memory-safe setting
        device="cuda"  # Force GPU usage if available
    )

    # Create custom embedding model
    embedding_model = TextEmbeddingModel("sentence-transformers/all-mpnet-base-v2")

    # Use in system
    config = Config()
    system = PDFRetrievalSystem(config)
    system.processor = processor
    system.embedding_gen = embedding_model
    system.mode = "nougat_text"

    print(f"Custom processor: DPI={processor.dpi}, Batch={processor.batch_size}")
    print(f"Custom embedding model: {embedding_model.model_name}")
    print("Ready to process scientific documents!")


def example_direct_nougat():
    """Use NougatTextExtractor directly for custom workflows."""
    print("\n" + "=" * 70)
    print("Example 3: Direct Nougat Extractor Usage")
    print("=" * 70)

    from src.processing.nougat_extractor import NougatTextExtractor
    from PIL import Image
    import fitz  # PyMuPDF

    # Initialize extractor
    extractor = NougatTextExtractor(model_name="facebook/nougat-small")

    # Extract from a specific page
    pdf_path = "data/pdfs/scientific_paper.pdf"

    pdfs_dir = Path("data/pdfs")
    pdf_files = list(pdfs_dir.glob("*.pdf"))

    if pdf_files:
        pdf_path = str(pdf_files[0])
        page_num = 0  # First page

        print(f"Processing: {Path(pdf_path).name}")
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        # Convert to image (lower DPI for Nougat)
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Extract text
        print(f"Extracting text from page {page_num + 1}...")
        text = extractor.extract_text(img)

        print(f"\nExtracted {len(text)} characters")
        print(f"Preview:\n{text[:400]}...")

        doc.close()
    else:
        print("No PDF files found in data/pdfs directory")


def example_compare_extractors():
    """Compare Nougat with Qwen VLM for scientific documents."""
    print("\n" + "=" * 70)
    print("Example 4: Comparing Nougat vs Qwen VLM")
    print("=" * 70)

    pdfs_dir = Path("data/pdfs")
    pdf_files = list(pdfs_dir.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/pdfs directory")
        return

    pdf_path = str(pdf_files[0])
    query = "methodology"

    extractors = [
        ("facebook/nougat-small+all-MiniLM-L6-v2", "nougat_text", "Nougat (Scientific)"),
        ("Qwen/Qwen2.5-VL-3B-Instruct+all-MiniLM-L6-v2", "vlm_text", "Qwen VLM (General)"),
    ]

    for model_name, expected_mode, description in extractors:
        print(f"\n--- Testing {description} ---")

        config = Config()
        config.model_name = model_name
        system = PDFRetrievalSystem(config)

        print(f"Processing PDF with {description}...")
        try:
            system.process_pdf(pdf_path)

            # Search
            results = system.search(query, top_k=3)
            if results:
                print(f"Top result: Page {results[0]['page_num']} (score: {results[0]['score']:.4f})")
                print(f"Text preview: {results[0]['text'][:150]}...")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("NOUGAT TEXT EXTRACTION - USAGE EXAMPLES")
    print("=" * 70)
    print("\nNougat is optimized for scientific documents with equations and LaTeX.")
    print("It works best with academic papers and technical reports.\n")

    # Run examples (comment out what you don't need)
    example_basic_nougat()
    # example_custom_nougat()
    # example_direct_nougat()
    # example_compare_extractors()

    print("\n" + "=" * 70)
    print("Examples completed!")
    print("=" * 70)
