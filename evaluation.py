"""
Evaluation Metrics for Information Retrieval
Implements MRR, Recall, NDCG, and MAP
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict


class RetrievalEvaluator:
    """Evaluate retrieval results with various metrics"""
    
    def __init__(self, qrels: Dict[str, Dict[str, int]]):
        """
        Initialize evaluator with relevance judgments
        qrels: dict mapping query_id -> {doc_id: relevance_label}
        """
        self.qrels = qrels
    
    def evaluate_query(self, query_id: str, ranked_docs: List[str], 
                       metrics: List[str] = None) -> Dict[str, float]:
        """
        Evaluate a single query
        query_id: query identifier
        ranked_docs: list of doc_ids in ranked order
        metrics: list of metrics to compute (default: all)
        Returns: dict of metric_name -> score
        """
        if metrics is None:
            metrics = ['mrr@10', 'recall@100', 'ndcg@10', 'ndcg@100', 'map']
        
        results = {}
        relevant_docs = self.qrels.get(query_id, {})
        
        for metric in metrics:
            if metric.startswith('mrr'):
                k = int(metric.split('@')[1]) if '@' in metric else len(ranked_docs)
                results[metric] = self.mrr_at_k(ranked_docs, relevant_docs, k)
            elif metric.startswith('recall'):
                k = int(metric.split('@')[1]) if '@' in metric else len(ranked_docs)
                results[metric] = self.recall_at_k(ranked_docs, relevant_docs, k)
            elif metric.startswith('ndcg'):
                k = int(metric.split('@')[1]) if '@' in metric else len(ranked_docs)
                results[metric] = self.ndcg_at_k(ranked_docs, relevant_docs, k)
            elif metric == 'map':
                results[metric] = self.average_precision(ranked_docs, relevant_docs)
        
        return results
    
    def evaluate_all(self, results: Dict[str, List[str]], 
                     metrics: List[str] = None) -> Dict[str, float]:
        """
        Evaluate all queries and compute average metrics
        results: dict mapping query_id -> list of ranked doc_ids
        Returns: dict of metric_name -> average score
        """
        if metrics is None:
            metrics = ['mrr@10', 'recall@100', 'ndcg@10', 'ndcg@100', 'map']
        
        all_scores = defaultdict(list)
        
        for query_id, ranked_docs in results.items():
            if query_id not in self.qrels:
                continue
            
            query_scores = self.evaluate_query(query_id, ranked_docs, metrics)
            for metric, score in query_scores.items():
                all_scores[metric].append(score)
        
        # Compute averages
        avg_scores = {}
        for metric, scores in all_scores.items():
            if scores:
                avg_scores[metric] = np.mean(scores)
            else:
                avg_scores[metric] = 0.0
        
        return avg_scores
    
    @staticmethod
    def mrr_at_k(ranked_docs: List[str], relevant_docs: Dict[str, int], k: int) -> float:
        """
        Mean Reciprocal Rank at k
        Returns the reciprocal rank of the first relevant document
        """
        for i, doc_id in enumerate(ranked_docs[:k]):
            if doc_id in relevant_docs and relevant_docs[doc_id] > 0:
                return 1.0 / (i + 1)
        return 0.0
    
    @staticmethod
    def recall_at_k(ranked_docs: List[str], relevant_docs: Dict[str, int], k: int) -> float:
        """
        Recall at k
        Fraction of relevant documents retrieved in top k
        """
        if not relevant_docs:
            return 0.0
        
        relevant_set = set(doc_id for doc_id, rel in relevant_docs.items() if rel > 0)
        if not relevant_set:
            return 0.0
        
        retrieved_relevant = sum(1 for doc_id in ranked_docs[:k] if doc_id in relevant_set)
        return retrieved_relevant / len(relevant_set)
    
    @staticmethod
    def dcg_at_k(ranked_docs: List[str], relevant_docs: Dict[str, int], k: int) -> float:
        """
        Discounted Cumulative Gain at k
        """
        dcg = 0.0
        for i, doc_id in enumerate(ranked_docs[:k]):
            rel = relevant_docs.get(doc_id, 0)
            # DCG formula: (2^rel - 1) / log2(i + 2)
            dcg += (2 ** rel - 1) / np.log2(i + 2)
        return dcg
    
    @staticmethod
    def ndcg_at_k(ranked_docs: List[str], relevant_docs: Dict[str, int], k: int) -> float:
        """
        Normalized Discounted Cumulative Gain at k
        """
        dcg = RetrievalEvaluator.dcg_at_k(ranked_docs, relevant_docs, k)
        
        # Compute ideal DCG (sort by relevance)
        ideal_docs = sorted(relevant_docs.items(), key=lambda x: x[1], reverse=True)
        ideal_ranked = [doc_id for doc_id, _ in ideal_docs]
        idcg = RetrievalEvaluator.dcg_at_k(ideal_ranked, relevant_docs, k)
        
        if idcg == 0.0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def average_precision(ranked_docs: List[str], relevant_docs: Dict[str, int]) -> float:
        """
        Average Precision (for MAP calculation)
        """
        relevant_set = set(doc_id for doc_id, rel in relevant_docs.items() if rel > 0)
        if not relevant_set:
            return 0.0
        
        num_relevant = 0
        sum_precision = 0.0
        
        for i, doc_id in enumerate(ranked_docs):
            if doc_id in relevant_set:
                num_relevant += 1
                precision_at_i = num_relevant / (i + 1)
                sum_precision += precision_at_i
        
        if num_relevant == 0:
            return 0.0
        
        return sum_precision / len(relevant_set)


def load_qrels(filepath: str) -> Dict[str, Dict[str, int]]:
    """
    Load relevance judgments from TSV file
    
    ✏️ MODIFIED: Updated to handle 4-column format (ignore 2nd column)
    Format: query_id \t 0 \t passage_id \t relevance
    
    Args:
        filepath: Path to qrels file
        
    Returns:
        Dictionary mapping query_id -> {doc_id: relevance}
    """
    qrels = defaultdict(dict)
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:  # ✏️ Changed from 3 to 4
                query_id = parts[0]
                # parts[1] is ignored (always 0)
                doc_id = parts[2]      # ✏️ Changed from parts[1] to parts[2]
                relevance = int(parts[3])  # ✏️ Changed from parts[2] to parts[3]
                qrels[query_id][doc_id] = relevance
            elif len(parts) >= 3:  # Fallback for 3-column format
                query_id = parts[0]
                doc_id = parts[1]
                relevance = int(parts[2])
                qrels[query_id][doc_id] = relevance
    return dict(qrels)


def print_evaluation_results(results: Dict[str, float], system_name: str):
    """Pretty print evaluation results"""
    print(f"\n{system_name} Evaluation Results:")
    print("=" * 50)
    for metric, score in sorted(results.items()):
        print(f"{metric:20s}: {score:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    # Example usage
    print("Evaluation Metrics Module")
    
    # Example qrels
    qrels = {
        'q1': {'d1': 3, 'd2': 1, 'd3': 0},
        'q2': {'d4': 2, 'd5': 1}
    }
    
    # Example results
    results = {
        'q1': ['d1', 'd3', 'd2'],
        'q2': ['d5', 'd4', 'd6']
    }
    
    evaluator = RetrievalEvaluator(qrels)
    scores = evaluator.evaluate_all(results)
    print_evaluation_results(scores, "Example System")