import numpy as np
import h5py
from collections import defaultdict
import math
from typing import List, Dict, Tuple
import faiss
from tqdm import tqdm
import pickle


class VectorIndex:
    """
    Dense vector retrieval using FAISS HNSW index
    
    HNSW: Hierarchical Navigable Small World graphs
    - Efficient approximate nearest neighbor search
    - Sub-linear query time: O(log N)
    - In-memory index structure
    """
    
    def __init__(self, dimension=384, m=16, ef_construction=200, ef_search=200):
        """
        Initialize HNSW index with FAISS
        
        Parameters:
            dimension: Embedding dimension (384 for MiniLM)
            m: Number of connections per layer
                Higher = better accuracy, more memory
                Typical range: 4-64
            ef_construction: Search width during index construction
                Higher = better index quality, slower build
                Typical range: 100-800
            ef_search: Search width during query
                Higher = better accuracy, slower search
                Typical range: 50-400
        """
        self.dimension = dimension
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        
        # Create HNSW index for inner product (dot product)
        self.index = faiss.IndexHNSWFlat(dimension, m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        
        self.doc_ids = []  # Maps index position to doc_id
        self.doc_id_to_idx = {}  # Maps doc_id to index position  
   
    @classmethod
    def load_from_file(cls, index_file: str):
        """
        Load a pre-built HNSW index from disk
        
        Parameters:
            index_file: Path to saved FAISS index (created by preprocess_data_enhanced.py)
            
        Returns:
            VectorIndex instance with loaded index
            
        Example:
            vector_index = VectorIndex.load_from_file('data/hnsw_index.faiss')
            results = vector_index.search(query_embedding, top_k=100)
        """
        print(f"Loading pre-built HNSW index from {index_file}...")
        
        # Load FAISS index
        index = faiss.read_index(index_file)
        
        # Load metadata
        metadata_file = index_file + ".meta"
        with open(metadata_file, 'rb') as f:
            metadata = pickle.load(f)
        
        # Create VectorIndex instance
        vector_index = cls(
            dimension=metadata['dimension'],
            m=metadata['m'],
            ef_construction=metadata['ef_construction'],
            ef_search=metadata['ef_search']
        )
        
        # Replace the empty index with loaded one
        vector_index.index = index
        vector_index.doc_ids = metadata['doc_ids']
        vector_index.doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(metadata['doc_ids'])}
        
        print(f" Loaded index with {index.ntotal} vectors")
        print(f"  Dimension: {metadata['dimension']}")
        print(f"  Parameters: m={metadata['m']}, ef_construction={metadata['ef_construction']}, "
              f"ef_search={metadata['ef_search']}")
        
        return vector_index
        
    def build_index(self, embeddings_file: str, doc_ids: List[str]):
        """
        Build FAISS HNSW index from embeddings
        
        Parameters:
            embeddings_file: Path to H5 file containing embeddings
            doc_ids: List of document IDs (must match embedding order)
        """
        print("Building HNSW vector index...")
        print(f"Parameters: m={self.m}, ef_construction={self.ef_construction}, "
              f"ef_search={self.ef_search}")
        
        # Load embeddings from H5 file
        with h5py.File(embeddings_file, 'r') as f:
            embeddings = f['embedding'][:]  # Shape: (num_docs, dimension) 
        
        print(f"Loaded {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
        
        # Verify dimensions match
        if embeddings.shape[1] != self.dimension:
            print(f"Warning: Embedding dimension ({embeddings.shape[1]}) "
                  f"doesn't match expected dimension ({self.dimension})")
            self.dimension = embeddings.shape[1]
        
        # Convert to float32 (FAISS requirement)
        embeddings = embeddings.astype('float32')
        
        # Add vectors to HNSW index
        self.index.add(embeddings)
        
        # Store doc_id mapping
        self.doc_ids = doc_ids
        self.doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    
    def save_to_file(self, output_file: str):
        """
        Save the current index to disk
        
        Parameters:
            output_file: Path to save FAISS index
        """
        print(f"Saving HNSW index to {output_file}...")
        
        # Save FAISS index
        faiss.write_index(self.index, output_file)
        
        # Save metadata
        metadata = {
            'doc_ids': self.doc_ids,
            'dimension': self.dimension,
            'm': self.m,
            'ef_construction': self.ef_construction,
            'ef_search': self.ef_search,
            'num_vectors': self.index.ntotal
        }
        
        metadata_file = output_file + ".meta"
        with open(metadata_file, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"✓ Index saved to: {output_file}")
        print(f"✓ Metadata saved to: {metadata_file}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 100) -> List[Tuple[str, float]]:
        """
        Search for top-k most similar documents using HNSW
        
        Parameters:
            query_embedding: Query vector (shape: (dimension,))
            top_k: Number of results to return
            
        Returns:
            List of (doc_id, score) tuples, sorted by similarity descending
            Score is dot product (inner product)
        """
        # Ensure query is 2D array and float32
        query = query_embedding.reshape(1, -1).astype('float32')
        
        # HNSW search
        scores, indices = self.index.search(query, top_k)
        
        # Convert indices to doc_ids
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.doc_ids) and idx >= 0:
                results.append((self.doc_ids[idx], float(score)))
        
        return results


if __name__ == "__main__":
    print("Vector Index Implementation")
    print("Using FAISS HNSW for efficient nearest neighbor search")