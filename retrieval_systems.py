"""
CS 6913 Assignment 3: BM25 vs Dense Vector Retrieval
Retrieval Systems Implementation
"""

import numpy as np
import h5py
from collections import defaultdict
import math
from typing import List, Dict, Tuple
import faiss
from tqdm import tqdm

from BM25 import BM25Index

class HybridReranker:
    """Hybrid retrieval: BM25 for initial retrieval + vector reranking"""
    
    def __init__(self, bm25_index: BM25Index, vector_embeddings: Dict[str, np.ndarray]):
        """
        Initialize hybrid reranker
        bm25_index: BM25 index for initial retrieval
        vector_embeddings: dict mapping doc_id to embedding vector
        """
        self.bm25_index = bm25_index
        self.vector_embeddings = vector_embeddings
    
    def batch_search(self, queries: List[str], query_embeddings: np.ndarray, 
               initial_k: int = 1000, top_k: int = 100) -> List[Tuple[str, float]]:
        """
        Hybrid search: BM25 initial retrieval followed by vector reranking

        Parameters:
            query: query text
            query_embedding: query embedding vector
            initial_k: number of candidates from BM25
            top_k: final number of results after reranking
        """
        # Step 1: Get initial candidates with BM25
        bm25_results = self.bm25_index.batch_search(queries, top_k=initial_k)
        
        if not bm25_results:
            return []
        
        # Stage 2: Rerank with vectors
        final_results = {}
        for query_id, candidate_doc_ids in bm25_results.items():
            if query_id not in query_embeddings:
                final_results[query_id] = candidate_doc_ids[:top_k]
                continue
            
            query_emb = query_embeddings[query_id]
            
            # Compute vector scores for candidates
            reranked = []
            for doc_id in candidate_doc_ids:
                if doc_id in self.vector_embeddings:
                    doc_emb = self.vector_embeddings[doc_id]
                    score = np.dot(query_emb, doc_emb)
                    reranked.append((doc_id, float(score)))
            
            # Sort by vector score
            reranked.sort(key=lambda x: x[1], reverse=True)
            final_results[query_id] = [doc_id for doc_id, _ in reranked[:top_k]]
        
        return final_results


if __name__ == "__main__":
    # Example usage
    print("Retrieval Systems Implementation")
    print("This module provides BM25, Vector, and Hybrid retrieval systems")
