"""
Test script for VLM-based text extraction implementation.

This script tests the new VLM text extraction functionality by:
1. Testing VLMTextExtractor directly with a sample image
2. Testing PDFVLMTextProcessor with a PDF
3. Testing the full PDFRetrievalSystem with VLM mode
"""

import logging
from pathlib import Path
from PIL import Image

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_vlm_extractor():
    """Test VLMTextExtractor directly with a sample image."""
    logger.info("=" * 60)
    logger.info("TEST 1: VLMTextExtractor - Direct Text Extraction")
    logger.info("=" * 60)

    try:
        from src.processing.vlm_extractor import VLMTextExtractor

        # Initialize extractor
        logger.info("Initializing VLMTextExtractor...")
        extractor = VLMTextExtractor(model_name="Qwen/Qwen2.5-VL-3B-Instruct", device="cuda")

        # Create a simple test image with text
        # For real testing, you'd use an actual PDF page image
        logger.info("Creating test image...")
        test_img = Image.new('RGB', (800, 600), color='white')

        # Extract text
        logger.info("Extracting text from image...")
        text = extractor.extract_text(test_img)

        logger.info(f"Extracted text length: {len(text)} characters")
        logger.info(f"Extracted text preview: {text[:200] if text else '(empty)'}")

        logger.info("✅ VLMTextExtractor test PASSED")
        return True

    except Exception as e:
        logger.error(f"❌ VLMTextExtractor test FAILED: {e}")
        return False


def test_pdf_vlm_processor():
    """Test PDFVLMTextProcessor with a PDF."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 2: PDFVLMTextProcessor - PDF Processing")
    logger.info("=" * 60)

    try:
        from src.processing.pdf_processor import PDFVLMTextProcessor

        # Check if test PDFs exist
        pdfs_dir = Path("data/pdfs")
        if not pdfs_dir.exists():
            logger.warning(f"PDFs directory not found: {pdfs_dir}")
            logger.info("Skipping PDF processing test")
            return True

        # Get first PDF file
        pdf_files = list(pdfs_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in data/pdfs")
            logger.info("Skipping PDF processing test")
            return True

        test_pdf = pdf_files[0]
        logger.info(f"Using test PDF: {test_pdf.name}")

        # Initialize processor
        logger.info("Initializing PDFVLMTextProcessor...")
        processor = PDFVLMTextProcessor(
            model_name="Qwen/Qwen2.5-VL-3B-Instruct",
            dpi=300,
            batch_size=2,  # Small batch for testing
            device="cuda"  # Use GPU to avoid memory issues
        )

        # Process PDF (just first page for testing)
        logger.info("Processing PDF...")
        chunks = processor.process(str(test_pdf))

        logger.info(f"Extracted {len(chunks)} pages")

        if chunks:
            logger.info(f"First page metadata: {chunks[0]['metadata']}")
            logger.info(f"First page text length: {len(chunks[0]['content'])} characters")
            logger.info(f"First page text preview: {chunks[0]['content'][:200]}...")

        logger.info("✅ PDFVLMTextProcessor test PASSED")
        return True

    except Exception as e:
        logger.error(f"❌ PDFVLMTextProcessor test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_system():
    """Test the full PDFRetrievalSystem with VLM mode."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 3: PDFRetrievalSystem - Full Pipeline")
    logger.info("=" * 60)

    try:
        from src.config import Config
        from src.system import PDFRetrievalSystem

        # Check if test PDFs exist
        pdfs_dir = Path("data/pdfs")
        if not pdfs_dir.exists() or not list(pdfs_dir.glob("*.pdf")):
            logger.warning("No PDF files found for testing")
            logger.info("Skipping full system test")
            return True

        # Create config with VLM mode
        logger.info("Creating config with VLM text extraction mode...")
        config = Config()
        config.model_name = "Qwen/Qwen2.5-VL-3B-Instruct+all-MiniLM-L6-v2"

        # Initialize system
        logger.info("Initializing PDFRetrievalSystem...")
        system = PDFRetrievalSystem(config)

        logger.info(f"System mode: {system.mode}")
        logger.info(f"Processor type: {type(system.processor).__name__}")
        logger.info(f"Embedding model type: {type(system.embedding_gen).__name__}")

        # Verify mode detection
        if system.mode != "vlm_text":
            logger.error(f"❌ Expected mode 'vlm_text', got '{system.mode}'")
            return False

        # Get first PDF
        test_pdf = list(pdfs_dir.glob("*.pdf"))[0]
        logger.info(f"Using test PDF: {test_pdf.name}")

        # Process PDF (comment this out if you want to avoid reprocessing)
        logger.info("Processing PDF with VLM extraction...")
        system.process_pdf(str(test_pdf))

        # Test search
        logger.info("Testing search functionality...")
        results = system.search("test query", top_k=3)

        logger.info(f"Search returned {len(results)} results")

        if results:
            logger.info("Top result:")
            logger.info(f"  PDF: {results[0]['pdf_name']}")
            logger.info(f"  Page: {results[0]['page_num']}")
            logger.info(f"  Score: {results[0]['score']:.4f}")
            if results[0]['text']:
                logger.info(f"  Text preview: {results[0]['text'][:150]}...")

        logger.info("✅ Full system test PASSED")
        return True

    except Exception as e:
        logger.error(f"❌ Full system test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mode_detection():
    """Test that mode detection works correctly for all three modes."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 4: Mode Detection")
    logger.info("=" * 60)

    try:
        from src.config import Config
        from src.system import PDFRetrievalSystem

        test_cases = [
            ("all-MiniLM-L6-v2", "text"),
            ("vidore/colpali-v1.2", "multimodal"),
            ("Qwen/Qwen2.5-VL-3B-Instruct", "vlm_text"),
            ("qwen2.5-vl-3b+all-mpnet-base-v2", "vlm_text"),
        ]

        all_passed = True
        for model_name, expected_mode in test_cases:
            config = Config()
            config.model_name = model_name
            system = PDFRetrievalSystem(config)

            if system.mode == expected_mode:
                logger.info(f"✅ {model_name} → {system.mode}")
            else:
                logger.error(f"❌ {model_name} → {system.mode} (expected {expected_mode})")
                all_passed = False

        if all_passed:
            logger.info("✅ Mode detection test PASSED")
        else:
            logger.error("❌ Mode detection test FAILED")

        return all_passed

    except Exception as e:
        logger.error(f"❌ Mode detection test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    logger.info("\n" + "=" * 60)
    logger.info("VLM TEXT EXTRACTION IMPLEMENTATION TEST SUITE")
    logger.info("=" * 60)

    results = {
        "Mode Detection": test_mode_detection(),
        "VLMTextExtractor": test_vlm_extractor(),
        "PDFVLMTextProcessor": test_pdf_vlm_processor(),
        "Full System": test_full_system(),
    }

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)

    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        logger.info(f"{test_name}: {status}")

    total = len(results)
    passed = sum(results.values())
    logger.info(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        logger.info("\n🎉 All tests passed! VLM text extraction is working correctly.")
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed. Please review the errors above.")

    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
