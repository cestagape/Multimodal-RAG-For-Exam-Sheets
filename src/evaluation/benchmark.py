from typing import List, Dict, Any
from .metrics import calculate_recall_at_k, calculate_mrr
from ..retrieval.search_engine import SearchEngine

class Benchmark:
    def __init__(self, search_engine: SearchEngine):
        self.search_engine = search_engine

    def run(self, queries: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Run benchmark on a list of queries.
        queries: List of dicts with 'query' and 'relevant_docs' (list of IDs).
        """
        total_recall_k = 0
        total_mrr = 0
        k = 5
        
        for q in queries:
            query_text = q['query']
            ground_truth = q['relevant_docs']
            
            results = self.search_engine.search(query_text, k=k)
            
            # Transform results to format expected by metrics if needed
            # results is list of (score, metadata)
            formatted_results = [{'score': s, 'metadata': m} for s, m in results]
            
            total_recall_k += calculate_recall_at_k(formatted_results, ground_truth, k)
            total_mrr += calculate_mrr(formatted_results, ground_truth)
            
        n = len(queries)
        if n == 0:
            return {}
            
        return {
            f"Recall@{k}": total_recall_k / n,
            "MRR": total_mrr / n
        }
