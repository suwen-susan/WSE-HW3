"""
Main script using C++ BM25 for speed
Python handles Vector search, Hybrid reranking, and evaluation
"""

import argparse
import time
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import h5py
from typing import Dict

# C++ BM25
from bm25_wrapper import BM25Index

# Python implementations for Vector and Hybrid
from vector_index import VectorIndex
from retrieval_systems import HybridReranker


def load_h5_embeddings(file_path, id_key='id', embedding_key='embedding'):
    """
    Load IDs and embeddings from an HDF5 file.

    Parameters:
    - id_key: Dataset name for the IDs inside the HDF5 file.
    - embedding_key: Dataset name for the embeddings inside the HDF5 file.

    Returns:
    - ids: Numpy array of IDs (as strings).
    - embeddings: Numpy array of embeddings (as float32).
    """
    print(f"Loading data from {file_path}...")
    with h5py.File(file_path, 'r') as f:
        ids = np.array(f[id_key]).astype(str)
        embeddings = np.array(f[embedding_key]).astype(np.float32)  

    print(f"Loaded {len(ids)} embeddings.")
    return ids, embeddings


def load_passages_tsv(filepath: str) -> Dict[str, str]:
    """
    Load passages from TSV file
    Format: doc_id \t passage_text
    Returns: dict mapping doc_id to text
    """
    passages = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                doc_id = parts[0]
                text = parts[1]
                passages[doc_id] = text
    return passages


def load_queries_tsv(filepath: str) -> Dict[str, str]:
    """
    Load queries from TSV file
    Format: query_id \t query_text
    Returns: dict mapping query_id to text
    """
    queries = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                query_id = parts[0]
                text = parts[1]
                queries[query_id] = text
    return queries

# Import evaluation
try:
    from evaluation import RetrievalEvaluator, load_qrels, print_evaluation_results
except ImportError:
    print("Warning: evaluation module not found. Please ensure evaluation.py is available.")
    # Define placeholder functions
    def load_qrels(filepath):
        """Placeholder for qrels loading"""
        qrels = {}
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 4:
                    query_id, _, doc_id, relevance = parts[0], parts[1], parts[2], int(parts[3])
                    if query_id not in qrels:
                        qrels[query_id] = {}
                    qrels[query_id][doc_id] = relevance
        return qrels
    
    class RetrievalEvaluator:
        """Placeholder evaluator"""
        def __init__(self, qrels):
            self.qrels = qrels
        
        def evaluate_all(self, results, metrics):
            return {metric: 0.0 for metric in metrics}
    
    def print_evaluation_results(scores, system_name):
        print(f"\n{system_name} Results:")
        for metric, score in scores.items():
            print(f"  {metric}: {score:.4f}")


def save_results(results, output_file):
    """Save results in TREC format"""
    with open(output_file, 'w') as f:
        for query_id, doc_ids in results.items():
            for rank, doc_id in enumerate(doc_ids, 1):
                f.write(f"{query_id}\tQ0\t{doc_id}\t{rank}\t{1.0/rank}\trun\n")



def main():
    parser = argparse.ArgumentParser(description='CS 6913 Assignment 3 - C++ BM25 Version')
    parser.add_argument('--passages_file', required=True)
    parser.add_argument('--passage_embeddings', required=True)
    parser.add_argument('--passage_ids_file', required=True)
    parser.add_argument('--queries_eval_file', required=True)
    parser.add_argument('--queries_dev_file', required=True)
    parser.add_argument('--query_embeddings', required=True)
    parser.add_argument('--qrels_eval_one', required=True)
    parser.add_argument('--qrels_eval_two', required=True)
    parser.add_argument('--qrels_dev', required=True)
    parser.add_argument('--output_dir', default='./results')
    parser.add_argument('--top_k', type=int, default=100)
    parser.add_argument('--cpp_executable', default='./bm25_server.exe',
                       help='Path to C++ BM25 executable')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("CS 6913 Assignment 3 - Hybrid C++/Python Implementation")
    print("="*70)
    print("BM25: C++ (fast)")
    print("Vector/Hybrid/Evaluation: Python")
    print("="*70)
    
    print("\nLoading data...")
    
    # Load passages
    passages = load_passages_tsv(args.passages_file)
    print(f"✓ Loaded {len(passages)} passages")
    
    # Load queries
    queries_eval = load_queries_tsv(args.queries_eval_file)
    queries_dev = load_queries_tsv(args.queries_dev_file)
    print(f"✓ Loaded {len(queries_eval)} eval + {len(queries_dev)} dev queries")
    
    # Load query embeddings
    query_ids, query_emb_array = load_h5_embeddings(args.query_embeddings)
    query_embeddings = {qid: emb for qid, emb in zip(query_ids, query_emb_array)}
    print(f"✓ Loaded embeddings for {len(query_embeddings)} queries")
    
    # Load passage embeddings
    passage_ids_h5, passage_emb_array = load_h5_embeddings(args.passage_embeddings)
    passage_embeddings = {pid: emb for pid, emb in zip(passage_ids_h5, passage_emb_array)}
    print(f"✓ Loaded embeddings for {len(passage_embeddings)} passages")
    
    # Load qrels
    qrels_eval_one = load_qrels(args.qrels_eval_one)
    qrels_eval_two = load_qrels(args.qrels_eval_two)
    qrels_dev = load_qrels(args.qrels_dev)
    
    eval_one_queries = list(qrels_eval_one.keys())
    eval_two_queries = list(qrels_eval_two.keys())
    dev_queries = list(qrels_dev.keys())
    
    # ========== System 1: BM25 (C++) ==========
    # bm25_results_eval_one, bm25_index = run_bm25_cpp_with_fallback(
    #     passages, queries_eval, eval_one_queries, args.cpp_executable, k=args.top_k
    # )
    bm25_index = BM25Index(cpp_executable=args.cpp_executable, index_dir="./index", doc_table="./output/doc_table.txt", k1=0.9, b=0.4)

    print("Running BM25 on eval set 1...")
    query_dict_eval_one = {qid: queries_eval[qid] for qid in eval_one_queries if qid in queries_eval}
    bm25_results_eval_one = bm25_index.batch_search(query_dict_eval_one, top_k=args.top_k)
    save_results(bm25_results_eval_one, output_dir / 'bm25_eval_one.txt')

    print("Running BM25 on eval set 2...")
    query_dict_eval_two = {qid: queries_eval[qid] for qid in eval_two_queries if qid in queries_eval}
    bm25_results_eval_two = bm25_index.batch_search(query_dict_eval_two, top_k=args.top_k)

    save_results(bm25_results_eval_two, output_dir / 'bm25_eval_two.txt')
    
    print("Running BM25 on dev set...")
    query_dict_dev = {qid: queries_dev[qid] for qid in dev_queries if qid in queries_dev}
    bm25_results_dev = bm25_index.batch_search(query_dict_dev, top_k=args.top_k)

    save_results(bm25_results_dev, output_dir / 'bm25_dev.txt')
    
    # ========== System 2: Vector (Python with FAISS) ==========
    print("\n" + "="*70)
    print("SYSTEM 2: Dense Vector Retrieval (HNSW)")
    print("="*70)
    
    vector_index = VectorIndex(dimension=384, m=16, ef_construction=200, ef_search=200)
    vector_index = VectorIndex.load_from_file('./data/hnsw_index.faiss')
    
    # Search eval queries
    print(f"\n Searching {len(eval_one_queries)} queries...")
    vector_results_eval_one = {}
    start_time = time.time()
    for query_id in tqdm(eval_one_queries, desc="Vector search"):
        if query_id in query_embeddings:
            ranked_docs = vector_index.search(query_embeddings[query_id], top_k=args.top_k)
            vector_results_eval_one[query_id] = [doc_id for doc_id, _ in ranked_docs]
    search_time = time.time() - start_time
    
    print(f"Search time: {search_time:.2f} seconds")
    print(f"Average time per query: {search_time/len(eval_one_queries)*1000:.2f} ms")
    
    save_results(vector_results_eval_one, output_dir / 'vector_eval_one.txt')
    
    # Search other query sets
    print("\nRunning Vector on eval set 2...")
    vector_results_eval_two = {}
    for query_id in tqdm(eval_two_queries, desc="Vector search"):
        if query_id in query_embeddings:
            ranked_docs = vector_index.search(query_embeddings[query_id], top_k=args.top_k)
            vector_results_eval_two[query_id] = [doc_id for doc_id, _ in ranked_docs]
    save_results(vector_results_eval_two, output_dir / 'vector_eval_two.txt')
    
    print("Running Vector on dev set...")
    vector_results_dev = {}
    for query_id in tqdm(dev_queries, desc="Vector search"):
        if query_id in query_embeddings:
            ranked_docs = vector_index.search(query_embeddings[query_id], top_k=args.top_k)
            vector_results_dev[query_id] = [doc_id for doc_id, _ in ranked_docs]
    save_results(vector_results_dev, output_dir / 'vector_dev.txt')
    
    # ========== System 3: Hybrid ==========
    print("\n" + "="*70)
    print("SYSTEM 3: Hybrid Retrieval (C++ BM25 + Vector Reranking)")
    print("="*70)
    
    hybrid_reranker = HybridReranker(bm25_index, passage_embeddings)
    
    # Eval set 1
    print(f"\nHybrid search on eval set 1...")
    query_dict_eval_one = {qid: queries_eval[qid] for qid in eval_one_queries if qid in queries_eval}
    query_emb_dict_eval_one = {qid: query_embeddings[qid] for qid in eval_one_queries if qid in query_embeddings}
    
    start_time = time.time()
    hybrid_results_eval_one = hybrid_reranker.batch_search(
        query_dict_eval_one, query_emb_dict_eval_one, initial_k=1000, top_k=args.top_k
    )
    search_time = time.time() - start_time
    
    print(f"Search time: {search_time:.2f} seconds")
    print(f"Average time per query: {search_time/len(eval_one_queries)*1000:.2f} ms")
    
    save_results(hybrid_results_eval_one, output_dir / 'hybrid_eval_one.txt')
    
    # Eval set 2
    print("\nHybrid search on eval set 2...")
    query_dict_eval_two = {qid: queries_eval[qid] for qid in eval_two_queries if qid in queries_eval}
    query_emb_dict_eval_two = {qid: query_embeddings[qid] for qid in eval_two_queries if qid in query_embeddings}
    hybrid_results_eval_two = hybrid_reranker.batch_search(
        query_dict_eval_two, query_emb_dict_eval_two, initial_k=1000, top_k=args.top_k
    )
    save_results(hybrid_results_eval_two, output_dir / 'hybrid_eval_two.txt')
    
    # Dev set
    print("Hybrid search on dev set...")
    query_dict_dev = {qid: queries_dev[qid] for qid in dev_queries if qid in queries_dev}
    query_emb_dict_dev = {qid: query_embeddings[qid] for qid in dev_queries if qid in query_embeddings}
    hybrid_results_dev = hybrid_reranker.batch_search(
        query_dict_dev, query_emb_dict_dev, initial_k=1000, top_k=args.top_k
    )
    save_results(hybrid_results_dev, output_dir / 'hybrid_dev.txt')
    
    # ========== Evaluation ==========
    print("\n" + "="*70)
    print("EVALUATION")
    print("="*70)
    
    # Eval Set 1
    print("\n### Evaluation Set 1 (TREC 2019) ###")
    metrics_graded = ['mrr@10', 'recall@100', 'ndcg@10', 'ndcg@100']
    
    evaluator_one = RetrievalEvaluator(qrels_eval_one)
    bm25_scores_one = evaluator_one.evaluate_all(bm25_results_eval_one, metrics_graded)
    print_evaluation_results(bm25_scores_one, "BM25 (C++)")
    
    vector_scores_one = evaluator_one.evaluate_all(vector_results_eval_one, metrics_graded)
    print_evaluation_results(vector_scores_one, "Vector")
    
    hybrid_scores_one = evaluator_one.evaluate_all(hybrid_results_eval_one, metrics_graded)
    print_evaluation_results(hybrid_scores_one, "Hybrid")
    
    # Eval Set 2
    print("\n### Evaluation Set 2 (TREC 2020) ###")
    evaluator_two = RetrievalEvaluator(qrels_eval_two)
    bm25_scores_two = evaluator_two.evaluate_all(bm25_results_eval_two, metrics_graded)
    print_evaluation_results(bm25_scores_two, "BM25 (C++)")
    
    vector_scores_two = evaluator_two.evaluate_all(vector_results_eval_two, metrics_graded)
    print_evaluation_results(vector_scores_two, "Vector")
    
    hybrid_scores_two = evaluator_two.evaluate_all(hybrid_results_eval_two, metrics_graded)
    print_evaluation_results(hybrid_scores_two, "Hybrid")
    
    # Dev Set
    print("\n### Dev Set (Binary Relevance) ###")
    metrics_binary = ['mrr@10', 'recall@100', 'map']
    
    evaluator_dev = RetrievalEvaluator(qrels_dev)
    bm25_scores_dev = evaluator_dev.evaluate_all(bm25_results_dev, metrics_binary)
    print_evaluation_results(bm25_scores_dev, "BM25 (C++)")
    
    vector_scores_dev = evaluator_dev.evaluate_all(vector_results_dev, metrics_binary)
    print_evaluation_results(vector_scores_dev, "Vector")
    
    hybrid_scores_dev = evaluator_dev.evaluate_all(hybrid_results_dev, metrics_binary)
    print_evaluation_results(hybrid_scores_dev, "Hybrid")
    
    # Save all results
    all_results = {
        'eval_one': {
            'bm25': bm25_scores_one,
            'vector': vector_scores_one,
            'hybrid': hybrid_scores_one
        },
        'eval_two': {
            'bm25': bm25_scores_two,
            'vector': vector_scores_two,
            'hybrid': hybrid_scores_two
        },
        'dev': {
            'bm25': bm25_scores_dev,
            'vector': vector_scores_dev,
            'hybrid': hybrid_scores_dev
        }
    }
    
    with open(output_dir / 'evaluation_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ All results saved to {output_dir}/")
    print("✓ Evaluation complete!")


if __name__ == "__main__":
    main()