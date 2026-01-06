from typing import List, Dict, Any

def calculate_recall_at_k(results: List[Dict[str, Any]], ground_truth_ids: List[str], k: int) -> float:
    """
    Calculate Recall@K.
    results: List of retrieved items (dicts with 'id' or similar).
    ground_truth_ids: List of relevant item IDs.
    """
    if not ground_truth_ids:
        return 0.0
    
    retrieved_ids = [r['metadata']['source'] for r in results[:k]] # Assuming metadata has source/id
    # This is a simplification. You might need page numbers too.
    
    hits = 0
    for gt in ground_truth_ids:
        # Check if gt is in retrieved_ids (fuzzy match or exact match)
        # For now, exact match on source filename
        if any(gt in r for r in retrieved_ids):
            hits += 1
            
    return hits / len(ground_truth_ids)

def calculate_mrr(results: List[Dict[str, Any]], ground_truth_ids: List[str]) -> float:
    """Calculate Mean Reciprocal Rank."""
    if not ground_truth_ids:
        return 0.0
        
    for i, item in enumerate(results):
        # Check if item is relevant
        item_id = item['metadata']['source'] # Simplified
        if any(gt in item_id for gt in ground_truth_ids):
            return 1.0 / (i + 1)
            
    return 0.0
