from typing import List, Dict, Any, Set, Tuple
import logging
import pandas as pd
from pathlib import Path
import json

from src.system import PDFRetrievalSystem
from src.config import Config

logger = logging.getLogger(__name__)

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

    def evaluate_system(self, model_name: str, extraction_method: str = "pymupdf", ingest: bool = False) -> Tuple[Dict[str, float], List[Dict]]:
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
        config = Config(model_name=model_name, text_extraction_method=extraction_method)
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

    def compare_models(self, models: List[str], extraction_method: str = "pymupdf", ingest: bool = False) -> Tuple[pd.DataFrame, Dict[str, List[Dict]]]:
        """
        Compare multiple models and return a DataFrame of results and detailed logs.
        """
        all_details = {}
        for model in models:
            avg_metrics, details = self.evaluate_system(model, extraction_method=extraction_method, ingest=ingest)
            all_details[model] = details
            
        df = pd.DataFrame.from_dict(self.results, orient='index')
        return df, all_details
