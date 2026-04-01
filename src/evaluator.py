from typing import List, Dict, Any, Set, Tuple
import logging
import pandas as pd
from pathlib import Path
import json

from src.system import PDFRetrievalSystem
from src.config import Config

logger = logging.getLogger(__name__)


def _pdf_stem(pdf_path: Path) -> str:
    return pdf_path.stem

class Evaluator:
    """
    Evaluates different retrieval systems/models against a ground truth dataset.
    """
    
    def __init__(self, test_data_path: str = None, test_data: List[Dict] = None):
        """
        Initialize evaluator with test data.
        
        Args:
            test_data_path: Path to JSON file containing test data
            test_data: Direct list of test cases
            
        Test Data Format:
        [
            {
                "query": "What is the revenue?",
                "relevant_pages": [
                    {"pdf_name": "report_2023.pdf", "page_num": 5},
                    {"pdf_name": "report_2023.pdf", "page_num": 6}
                ]
            },
            ...
        ]
        """
        if test_data_path:
            with open(test_data_path, 'r') as f:
                self.test_data = json.load(f)
        else:
            self.test_data = test_data or []
            
        self.results = {}

    def _calculate_metrics(self, retrieved: List[Dict], ground_truth: List[Dict], k: int = 5) -> Dict[str, float]:
        """
        Calculate Recall@K and MRR@K for a single query.
        """
        # Create set of (pdf, page) tuples for ground truth
        gt_set = {(item['pdf_name'], item['page_num']) for item in ground_truth}
        
        if not gt_set:
            return {"recall": 0.0, "mrr": 0.0}
            
        # Check hits
        hits = 0
        first_hit_rank = None
        
        for rank, result in enumerate(retrieved[:k]):
            # Result has 'pdf_name' and 'page_num'
            res_key = (result['pdf_name'], result['page_num'])
            
            if res_key in gt_set:
                hits += 1
                if first_hit_rank is None:
                    first_hit_rank = rank + 1
        
        recall = hits / len(gt_set)
        mrr = 1.0 / first_hit_rank if first_hit_rank else 0.0
        
        return {"recall": recall, "mrr": mrr}

    def evaluate_on_system(self, system: PDFRetrievalSystem) -> Tuple[Dict[str, float], List[Dict]]:
        """
        Run evaluation on an already initialized and loaded system.
        """
        total_metrics = {"recall": 0.0, "mrr": 0.0}
        detailed_results = []
        
        for case in self.test_data:
            query = case['query']
            ground_truth = case['relevant_pages']
            
            results = system.search(query, top_k=5)
            
            metrics = self._calculate_metrics(results, ground_truth, k=5)
            total_metrics["recall"] += metrics["recall"]
            total_metrics["mrr"] += metrics["mrr"]
            
            detailed_results.append({
                "query": query,
                "ground_truth": ground_truth,
                "retrieved": results,
                "metrics": metrics
            })
            
        # Average
        n = len(self.test_data)
        if n > 0:
            avg_metrics = {k: v / n for k, v in total_metrics.items()}
        else:
            avg_metrics = {"recall": 0.0, "mrr": 0.0}
            
        self.results[system.config.model_name] = avg_metrics
        return avg_metrics, detailed_results

    def evaluate_system(self, model_name: str, extraction_method: str = "pymupdf", ingest: bool = False, jina_chunking_mode: str = "page") -> Tuple[Dict[str, float], List[Dict]]:
        """
        Run evaluation for a specific model configuration.
        
        Args:
            model_name: Name of the model to test
            extraction_method: Method for text extraction (ignored for multimodal models)
            ingest: Whether to re-ingest PDFs before testing
            
        Returns:
            Tuple of (Average Metrics, Detailed Results List)
        """
        logger.info(f"Starting evaluation for model: {model_name} (Extraction: {extraction_method})")
        
        # Setup system
        config = Config(
            model_name=model_name,
            text_extraction_method=extraction_method,
            jina_chunking_mode=jina_chunking_mode,
        )
        system = PDFRetrievalSystem(config)
        
        if ingest:
            # Ingest all PDFs in the pdfs_dir
            pdfs = list(config.pdfs_dir.glob("*.pdf"))
            logger.info(f"Ingesting {len(pdfs)} PDFs for evaluation...")
            for pdf in pdfs:
                system.process_pdf(str(pdf))
        else:
            # Load existing index
            try:
                system.load_all_pdfs()
            except Exception as e:
                logger.error(f"Failed to load index for {model_name}: {e}")
                return {}, []

        return self.evaluate_on_system(system)

    def compare_models(self, models: List[str], extraction_method: str = "pymupdf", ingest: bool = False, jina_chunking_mode: str = "page") -> Tuple[pd.DataFrame, Dict[str, List[Dict]]]:
        """
        Compare multiple models and return a DataFrame of results and detailed logs.
        """
        all_details = {}
        for model in models:
            avg_metrics, details = self.evaluate_system(
                model,
                extraction_method=extraction_method,
                ingest=ingest,
                jina_chunking_mode=jina_chunking_mode,
            )
            all_details[model] = details
            
        df = pd.DataFrame.from_dict(self.results, orient='index')
        return df, all_details

    def evaluate_dpi_variants(self, model_name: str, dpi_list: List[int], jina_chunking_mode: str = "page") -> Tuple[pd.DataFrame, Dict[int, List[Dict]]]:
        """
        Evaluate a single multimodal model across different DPI settings.
        Creates separate indices for each DPI to prevent collisions.
        Returns: (Results DataFrame, Detailed Dict keyed by DPI)
        """
        summary_data = []
        detailed_results = {}
        
        for dpi in dpi_list:
            logger.info(f"--- Starting Evaluation: {model_name} @ {dpi} DPI ---")
            
            # 1. Initialize System with specific DPI Config
            # This creates a unique index path: embeddings/model_name_dpi-XXX
            config = Config(model_name=model_name, dpi=dpi, jina_chunking_mode=jina_chunking_mode)
            system = PDFRetrievalSystem(config)
            
            # 2. Intelligent Ingestion
            # Check if index exists and covers all PDFs
            pdfs = list(config.pdfs_dir.glob("*.pdf"))
            if not pdfs:
                logger.warning("No PDFs found for evaluation")
                continue

            try:
                system.load_all_pdfs()
                existing_docs = set(system.storage.get_all_pdfs())
            except Exception:
                existing_docs = []

            missing_pdfs = [p for p in pdfs if _pdf_stem(p) not in existing_docs]
            
            if missing_pdfs:
                logger.info(f"Ingesting {len(missing_pdfs)} missing PDFs for DPI {dpi}...")
                
                # Load model explicitly if not loaded
                if system.embedding_gen.model is None:
                    system.embedding_gen.load_model()
                    
                for pdf in missing_pdfs:
                    try:
                        # Process PDF (Extract -> Embed -> Store)
                        # This handles both text and multimodal pipelines correctly based on system configuration
                        system.process_pdf(str(pdf))
                    except Exception as e:
                        logger.error(f"Failed to ingest {pdf.name}: {e}")
            
            # 3. Use evaluate_on_system to run tests
            # Note: evaluate_on_system returns avg_metrics, detailed_list
            avg_metrics, details = self.evaluate_on_system(system)
            
            summary_data.append({
                "DPI": dpi,
                "Recall@5": avg_metrics["recall"],
                "MRR@5": avg_metrics["mrr"]
            })
            detailed_results[dpi] = details
            
        # Create DataFrame
        df = pd.DataFrame(summary_data)
        if not df.empty:
            df.set_index("DPI", inplace=True)
            df = df.sort_index()
            
        return df, detailed_results
