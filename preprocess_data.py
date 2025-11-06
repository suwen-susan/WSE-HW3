"""
Data Preprocessing Script for MS-MARCO Assignment
Extracts the 1M passage subset from the full collection
AND builds HNSW index for efficient retrieval

"""

import argparse
from tqdm import tqdm
import pickle
import os
import h5py
import numpy as np
import faiss


def extract_passage_subset(full_collection_file, passage_ids_file, output_file):
    """
    Extract passages for the 1M subset from full collection
    
    Parameters:
        full_collection_file: Path to full collection.tsv (doc_id \t text)
        passage_ids_file: Path to msmarco_passages_subset.tsv (just IDs)
        output_file: Path to output file (doc_id \t text for subset)
    """
    print("="*70)
    print("Extracting 1M Passage Subset")
    print("="*70)
    
    # Step 1: Load the 1M passage IDs
    print(f"\n 1. Loading passage IDs from {passage_ids_file}...")
    target_ids = set()
    with open(passage_ids_file, 'r', encoding='utf-8') as f:
        for line in f:
            passage_id = line.strip()
            if passage_id:
                target_ids.add(passage_id)
    
    print(f"   Loaded {len(target_ids)} passage IDs")
    
    # Step 2: Extract passages from full collection
    print(f"\n 2. Extracting passages from {full_collection_file}...")
    found_count = 0
    
    with open(full_collection_file, 'r', encoding='utf-8') as fin, \
         open(output_file, 'w', encoding='utf-8') as fout:
        
        for line in tqdm(fin, desc="Processing collection"):
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                doc_id = parts[0]
                if doc_id in target_ids:
                    fout.write(line)
                    found_count += 1
                    
                    # Early termination if we found all
                    if found_count == len(target_ids):
                        break
    
    print(f"\n 3. Results:")
    print(f"   Found: {found_count}/{len(target_ids)} passages")
    print(f"   Output: {output_file}")
    
    if found_count < len(target_ids):
        print(f"   Warning: Missing {len(target_ids) - found_count} passages")
    else:
        print(f"   Success: All passages extracted!")
    
    return found_count == len(target_ids)



def build_and_save_hnsw_index(embeddings_file, doc_ids_file, output_index_file, 
                               m=16, ef_construction=200, ef_search=200):
    """
    Build HNSW index from embeddings and save to disk
    
    Parameters:
        embeddings_file: Path to H5 file containing passage embeddings
        doc_ids_file: Path to file containing passage IDs (one per line)
        output_index_file: Path to save the FAISS index and metadata
        m: HNSW parameter - connections per layer (default: 16)
        ef_construction: Build-time search width (default: 200)
        ef_search: Query-time search width (default: 200)
    
    Returns:
        True if successful
    """
    print("\n" + "="*70)
    print("Building HNSW Vector Index")
    print("="*70)
    
    # Step 1: Load embeddings
    print(f"\n 1. Loading embeddings from {embeddings_file}...")
    with h5py.File(embeddings_file, 'r') as f:
        embeddings = f['embedding'][:]
        print(f"   Shape: {embeddings.shape}")
        print(f"   Dimension: {embeddings.shape[1]}")
        print(f"   Number of vectors: {embeddings.shape[0]}")
    
    # Convert to float32 (FAISS requirement)
    embeddings = embeddings.astype('float32')
    dimension = embeddings.shape[1]
    
    # Step 2: Load document IDs
    print(f"\n 2. Loading document IDs from {doc_ids_file}...")
    doc_ids = []
    with open(doc_ids_file, 'r', encoding='utf-8') as f:
        for line in f:
            doc_id = line.strip()
            if doc_id:
                doc_ids.append(doc_id)
    
    print(f"   Loaded {len(doc_ids)} document IDs")
    
    # Verify alignment
    if len(doc_ids) != len(embeddings):
        print(f"   Warning: Mismatch between embeddings ({len(embeddings)}) "
              f"and doc_ids ({len(doc_ids)})")
        print(f"   Using minimum length: {min(len(embeddings), len(doc_ids))}")
        min_len = min(len(embeddings), len(doc_ids))
        embeddings = embeddings[:min_len]
        doc_ids = doc_ids[:min_len]
    
    # Step 3: Build HNSW index
    print(f"\n 3. Building HNSW index...")
    print(f"   Parameters:")
    print(f"     - m (connections per layer): {m}")
    print(f"     - ef_construction (build quality): {ef_construction}")
    print(f"     - ef_search (query quality): {ef_search}")
    
    # Create HNSW index for inner product (dot product)
    index = faiss.IndexHNSWFlat(dimension, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    
    # Add vectors to index
    print(f"   Adding {len(embeddings)} vectors to index...")
    index.add(embeddings)
    print(f"   ✓ Index built with {index.ntotal} vectors")
    
    # Step 4: Save index and metadata
    print(f"\n4. Saving index to {output_index_file}...")
    
    # Save FAISS index
    faiss.write_index(index, output_index_file)
    
    # Save metadata (doc_ids and parameters)
    metadata_file = output_index_file + ".meta"
    metadata = {
        'doc_ids': doc_ids,
        'dimension': dimension,
        'm': m,
        'ef_construction': ef_construction,
        'ef_search': ef_search,
        'num_vectors': len(embeddings)
    }
    
    with open(metadata_file, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"   ✓ Index saved to: {output_index_file}")
    print(f"   ✓ Metadata saved to: {metadata_file}")
    
    # Step 5: Index statistics
    print(f"\n5. Index Statistics:")
    print(f"   Total vectors: {index.ntotal}")
    print(f"   Dimension: {dimension}")
    print(f"   Memory usage (approx): {index.ntotal * dimension * 4 / 1024 / 1024:.2f} MB")
    
    return True


def load_hnsw_index(index_file):
    """
    Load a pre-built HNSW index from disk
    
    Parameters:
        index_file: Path to saved FAISS index
        
    Returns:
        (index, metadata) tuple
    """ 
    print(f"Loading HNSW index from {index_file}...")
    
    # Load FAISS index
    index = faiss.read_index(index_file)
    
    # Load metadata
    metadata_file = index_file + ".meta"
    with open(metadata_file, 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"✓ Loaded index with {index.ntotal} vectors")
    print(f"  Dimension: {metadata['dimension']}")
    print(f"  Parameters: m={metadata['m']}, ef_construction={metadata['ef_construction']}, "
          f"ef_search={metadata['ef_search']}")
    
    return index, metadata


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess MS-MARCO data for Assignment 3'
    )

    # Passage extraction arguments
    parser.add_argument('--full_collection', 
                       help='Path to full collection.tsv from MS-MARCO')
    parser.add_argument('--passage_ids', 
                       default='data/msmarco_passages_subset.tsv',
                       help='Path to msmarco_passages_subset.tsv')
    parser.add_argument('--output_collection',
                       default='data/collection_subset.tsv',
                       help='Output path for subset collection')
    
    # HNSW index building arguments
    parser.add_argument('--build_index',
                       action='store_true',
                       help='Build HNSW index from embeddings')
    parser.add_argument('--embeddings_file',
                       help='Path to passage embeddings H5 file')
    parser.add_argument('--doc_ids_file',
                       help='Path to file with document IDs (one per line)')
    parser.add_argument('--output_index',
                       default='data/hnsw_index.faiss',
                       help='Output path for FAISS index')
    parser.add_argument('--hnsw_m',
                       type=int,
                       default=16,
                       help='HNSW m parameter (connections per layer)')
    parser.add_argument('--hnsw_ef_construction',
                       type=int,
                       default=200,
                       help='HNSW ef_construction parameter')
    parser.add_argument('--hnsw_ef_search',
                       type=int,
                       default=200,
                       help='HNSW ef_search parameter')
    
    args = parser.parse_args()
    
    # Extract passage subset
    if args.full_collection and args.passage_ids:
        success = extract_passage_subset(
            args.full_collection,
            args.passage_ids,
            args.output_collection
        )
        
        if success:
            print(f"\n✓ You can now use: {args.output_collection}")
    
    # Build HNSW index
    if args.build_index:
        if not args.embeddings_file:
            print("\n Error: --embeddings_file required for index building")
        elif not args.doc_ids_file:
            print("\n Error: --doc_ids_file required for index building")
        else:
            success = build_and_save_hnsw_index(
                args.embeddings_file,
                args.doc_ids_file,
                args.output_index,
                m=args.hnsw_m,
                ef_construction=args.hnsw_ef_construction,
                ef_search=args.hnsw_ef_search
            )
            
            if success:
                print(f"\n✓ HNSW index saved to: {args.output_index}")
                print(f"✓ To use the index, load it with:")
                print(f"  index, metadata = load_hnsw_index('{args.output_index}')")
    
    print("\n" + "="*70)
    print("Preprocessing Complete!")
    print("="*70)


if __name__ == "__main__":
    # Example usage without arguments
    import sys
    if len(sys.argv) == 1:
        print("="*70)
        print("MS-MARCO Data Preprocessing Script")
        print("="*70)
        print("\nUsage examples:\n")
        
        print("1. Extract 1M passage subset:")
        print("   python preprocess_data.py \\")
        print("       --full_collection data/collection.tsv \\")
        print("       --passage_ids data/msmarco_passages_subset.tsv \\")
        print("       --output_collection data/collection_subset.tsv\n")
        
        print("2. Build HNSW index from embeddings:")
        print("   python preprocess_data.py \\")
        print("       --build_index \\")
        print("       --embeddings_file data/msmarco_passages_embeddings.h5 \\")
        print("       --doc_ids_file data/msmarco_passages_subset.tsv \\")
        print("       --output_index data/hnsw_index.faiss \\")
        print("       --hnsw_m 16 \\")
        print("       --hnsw_ef_construction 200 \\")
        print("       --hnsw_ef_search 200\n")
        
        print("3. Do everything:")
        print("   python preprocess_data.py \\")
        print("       --full_collection data/collection.tsv \\")
        print("       --passage_ids data/msmarco_passages_subset.tsv \\")
        print("       --output_collection data/collection_subset.tsv \\")
        print("       --build_index \\")
        print("       --embeddings_file data/msmarco_passages_embeddings.h5 \\")
        print("       --doc_ids_file data/msmarco_passages_subset.tsv \\")
        print("       --output_index data/hnsw_index.faiss \\")
        print("       --verify_embeddings data/msmarco_dev_eval_embeddings.h5 \\")
        print("       --query_files data/queries.eval.tsv data/queries.dev.tsv \\")
        print("       --verify_qrels data/qrels.eval.one.tsv data/qrels.eval.two.tsv")
        print("\n HNSW Parameters Guide:")
        print("  m (default: 16)")
        print("    - Higher = better accuracy, more memory")
        print("    - Typical range: 4-64")
        print("  ef_construction (default: 200)")
        print("    - Higher = better index quality, slower build")
        print("    - Typical range: 100-800")
        print("  ef_search (default: 200)")
        print("    - Higher = better accuracy, slower search")
        print("    - Typical range: 50-400")

        sys.exit(0)
    
    main()