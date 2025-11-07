# CS 6913 Assignment 3: BM25 vs Dense Vector Retrieval

This project implements and compares three retrieval systems for the MS-MARCO passage ranking task:
1. **BM25** - Traditional term-based retrieval (C++ implementation)
2. **Dense Vector Retrieval** - Neural embedding-based retrieval using HNSW (Python/FAISS)
3. **Hybrid Reranking** - BM25 + Vector reranking

## Architecture

**Hybrid C++/Python Implementation:**
- **BM25**: Implemented in C++ for speed (~5-10ms per query)
- **Vector Search**: Python with FAISS for efficient similarity search
- **Hybrid Reranking**: Python orchestration combining both systems
- **Evaluation**: Python implementation of all metrics

This architecture leverages the speed of C++ for lexical matching while maintaining the flexibility of Python for neural retrieval and analysis.

## Project Structure

```
.
├── C++ Components (BM25)
│   ├── bm25.cpp                  # Main BM25 search executable
│   ├── bm25_wrapper.py           # Python wrapper for C++ BM25
│   └── index/                    # Pre-built compressed index
│       ├── lexicon.tsv
│       ├── stats.txt
│       ├── doc_len.bin
│       ├── doc_offset.bin
│       └── doc_content.bin
│
├── Python Components
│   ├── vector_index.py           # FAISS HNSW implementation
│   ├── retrieval_systems.py     # Hybrid reranker
│   ├── evaluation.py             # Evaluation metrics (MRR, Recall, NDCG, MAP)
│   ├── main.py                   # Main orchestration script
│   └── preprocess_data.py        # Data preprocessing and index building
│
├── Data Files
│   └── output/
│       └── doc_table.txt         # Document ID mapping
│
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### Prerequisites
- **C++ Compiler**: g++ or clang with C++11 support
- **Python**: 3.8 or higher
- **RAM**: At least 8GB (for HNSW index with 1M passages)

### Setup

1. **Compile C++ BM25 executable** (if not already compiled):
```bash
# The project expects a pre-compiled executable at ./bm25_server.exe
# Make sure you have the compiled binary before running
```

2. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

Required packages:
- `numpy>=1.21.0`
- `h5py>=3.6.0`
- `faiss-cpu>=1.7.2`
- `tqdm>=4.62.0`

3. **Verify C++ index is built**:
The C++ BM25 system requires a pre-built index in `./index/` with the following files:
- `lexicon.tsv` - Term vocabulary
- `stats.txt` - Collection statistics
- `doc_len.bin` - Document lengths
- `doc_offset.bin` - Document offsets
- `doc_content.bin` - Compressed postings

## Data Files

### Required Files:

**Passages and IDs:**
- `collections.tsv` - Passage texts (doc_id \t text)
- `msmarco_passages_subset.tsv` - List of passage IDs in the 1M subset
- `output/doc_table.txt` - Document ID mapping for C++ index

**Embeddings (H5 format):**
- `msmarco_passages_embeddings.h5` - 384-dim embeddings for 1M passages
- `msmarco_dev_eval_embeddings.h5` - 384-dim embeddings for queries

**Queries:**
- `queries.eval.tsv` - Evaluation queries (query_id \t text)
- `queries.dev.tsv` - Development queries (query_id \t text)

**Relevance Judgments:**
- `qrels.eval.one.tsv` - TREC 2019 (4-column: query_id \t 0 \t doc_id \t relevance)
- `qrels.eval.two.tsv` - TREC 2020 (4-column format)
- `qrels.dev.tsv` - Dev set (binary 0/1)

### H5 File Format:
The H5 files contain two datasets:
- `id`: Array of string IDs
- `embedding`: 2D array of shape (num_items, 384)

## Data Preprocessing

Before running the main pipeline, you need to:

### 1. Extract the 1M Passage Subset
```bash
python preprocess_data.py \
    --full_collection data/collection.tsv \
    --passage_ids data/msmarco_passages_subset.tsv \
    --output_collection data/collection_subset.tsv
```

### 2. Build HNSW Index for Vector Search
```bash
python preprocess_data.py \
    --build_index \
    --embeddings_file data/msmarco_passages_embeddings.h5 \
    --doc_ids_file data/msmarco_passages_subset.tsv \
    --output_index data/hnsw_index.faiss \
    --hnsw_m 16 \
    --hnsw_ef_construction 200 \
    --hnsw_ef_search 200
```

### 3. Generate C++ executable file
```bash
g++ -O2 -std=c++17 -o bm25_server bm25.cpp -I./include
``

**HNSW Parameters Guide:**
- `m` (default: 16) - Connections per layer
  - Higher = better accuracy, more memory
  - Typical range: 4-64
- `ef_construction` (default: 200) - Build-time search width
  - Higher = better index quality, slower build
  - Typical range: 100-800
- `ef_search` (default: 200) - Query-time search width
  - Higher = better accuracy, slower search
  - Typical range: 50-400

## Usage

### Main Pipeline

```bash
python main.py  \
    --passages_file data/collection_subset.tsv  \
    --passage_embeddings data/msmarco_passages_embeddings_subset.h5 \
    --passage_ids_file data/msmarco_passages_subset.tsv   \
    --queries_eval_file data/queries.eval.tsv   \
    --queries_dev_file data/queries.dev.tsv   \
    --query_embeddings data/msmarco_queries_dev_eval_embeddings.h5   \
    --qrels_eval_one data/qrels.eval.one.tsv   \
    --qrels_eval_two data/qrels.eval.two.tsv   \
    --qrels_dev data/qrels.dev.tsv   \
    --output_dir ./results   \
    --top_k 100
```

### Command-line Arguments

- `--cpp_executable`: Path to C++ BM25 executable (default: `./bm25_server.exe`)
- `--top_k`: Number of results per query (default: 100)
- `--output_dir`: Directory for output files (default: `./results`)

### BM25 Parameters

The C++ BM25 implementation uses:
- **k1**: 0.9 (term saturation parameter)
- **b**: 0.4 (length normalization parameter)

These can be modified in `bm25_wrapper.py` when initializing the `BM25Index`.

## Implementation Details

### 1. BM25 Index (C++)
- **Implementation**: Compressed inverted index in C++
- **Parameters**: k1=0.9, b=0.4
- **Index Format**: Binary compressed format
  - `lexicon.tsv`: Term → term_id mapping
  - `doc_len.bin`: Document lengths (binary)
  - `doc_offset.bin`: Posting list offsets (binary)
  - `doc_content.bin`: Compressed postings (binary)
- **Interface**: Python wrapper calls C++ executable via subprocess
- **Time Complexity**: 
  - Search: O(Q × C) where Q=query terms, C=candidates
- **Speed**: ~5-10ms per query

### 2. Vector Index (HNSW)
- **Library**: FAISS (Facebook AI Similarity Search)
- **Algorithm**: HNSW (Hierarchical Navigable Small World)
- **Implementation**: Python with FAISS
- **Parameters**:
  - `m=16`: Connections per layer
  - `ef_construction=200`: Build-time search width
  - `ef_search=200`: Query-time search width
- **Similarity**: Inner product (dot product)
- **Memory**: ~1.5GB for 1M vectors × 384 dimensions
- **Speed**: ~2-5ms per query

### 3. Hybrid Reranking
- **Stage 1**: C++ BM25 retrieves top-1000 candidates
- **Stage 2**: Python vector similarity reranks to top-100
- **Process**:
  1. Python calls C++ BM25 via subprocess
  2. Parse C++ results from temp file
  3. Rerank candidates using FAISS dot product
  4. Return top-k after reranking
- **Advantage**: Combines lexical recall with semantic precision

## Evaluation Metrics

### For Graded Relevance (eval sets):
- **MRR@10**: Mean Reciprocal Rank at 10
- **Recall@100**: Fraction of relevant docs in top 100
- **NDCG@10**: Normalized Discounted Cumulative Gain at 10
- **NDCG@100**: NDCG at 100

### For Binary Relevance (dev set):
- **MRR@10**: Mean Reciprocal Rank at 10
- **Recall@100**: Recall at 100
- **MAP**: Mean Average Precision

### QRels Format
The evaluation module now handles **4-column format**:
```
query_id \t 0 \t doc_id \t relevance
```
The second column (always "0") is ignored during loading.

## Output Files

The script generates the following outputs in `results/`:

### TREC Format Result Files:
```
query_id \t Q0 \t doc_id \t rank \t score \t run_name
```

- `bm25_eval_one.txt` - BM25 results on TREC 2019
- `bm25_eval_two.txt` - BM25 results on TREC 2020
- `bm25_dev.txt` - BM25 results on dev set
- `vector_eval_one.txt` - Vector results on TREC 2019
- `vector_eval_two.txt` - Vector results on TREC 2020
- `vector_dev.txt` - Vector results on dev set
- `hybrid_eval_one.txt` - Hybrid results on TREC 2019
- `hybrid_eval_two.txt` - Hybrid results on TREC 2020
- `hybrid_dev.txt` - Hybrid results on dev set

### Evaluation Summary:
- `evaluation_results.json` - All metrics in JSON format

## Expected Results

Based on typical performance on MS-MARCO:

| System | MRR@10 | NDCG@10 | Recall@100 |
|--------|--------|---------|------------|
| BM25   | ~0.18  | ~0.30   | ~0.60      |
| Vector | ~0.25  | ~0.40   | ~0.75      |
| Hybrid | ~0.28  | ~0.43   | ~0.78      |

*Note: Actual results may vary based on the specific subset and parameters used.*

## Performance Considerations

### Memory Usage:
- **C++ BM25 Index**: ~500MB-1GB (compressed on disk)
- **Python BM25 Wrapper**: Minimal (subprocess-based)
- **HNSW Index**: ~1.5GB (in-memory)
- **Total Peak**: ~3-4GB

### Speed (on modern CPU):

**Indexing:**
- C++ BM25 indexing: Pre-built (offline)
- HNSW indexing: 10-20 minutes for 1M vectors

**Search (per query):**
- BM25 (C++): 5-10ms
- Vector (HNSW): 2-5ms
- Hybrid (BM25 + rerank): 10-15ms

### Batch Processing:
The C++ BM25 wrapper uses batch processing:
- Writes all queries to temp TSV file
- Single C++ process handles all queries
- Results parsed from output file
- More efficient than per-query subprocess calls

## Trade-offs Analysis

### BM25 (C++ Implementation):
**Pros:**
- Extremely fast search (C++ optimized)
- Low memory footprint (compressed index)
- Excellent for exact term matching
- Interpretable scores

**Cons:**
- Requires pre-built index
- Vocabulary mismatch problem
- Cannot capture semantic similarity
- Less flexible than Python

### Dense Vector Retrieval (Python/FAISS):
**Pros:**
- Captures semantic similarity
- Works with paraphrases and synonyms
- Higher recall and NDCG
- No vocabulary mismatch
- Flexible Python interface

**Cons:**
- Higher memory requirements
- Slower indexing
- Less interpretable
- Requires pre-trained embeddings

### Hybrid (C++/Python):
**Pros:**
- Best of both worlds
- Highest overall performance
- Fast BM25 recall + accurate vector reranking
- Balances speed and quality

**Cons:**
- Most complex implementation
- Two-stage processing overhead
- Requires both systems running
- Subprocess communication overhead

### Why Hybrid C++/Python?
- **C++ for BM25**: Optimized lexical matching, proven speed
- **Python for Vectors**: Rich ecosystem (FAISS, NumPy, H5py)
- **Python for Orchestration**: Easy experimentation and evaluation
- **Best of both worlds**: Speed where it matters, flexibility where needed

## Troubleshooting

### Common Issues:

1. **C++ Executable Not Found**
   ```
   FileNotFoundError: C++ executable not found: ./bm25_server.exe
   ```
   - Ensure the C++ BM25 program is compiled
   - Check the `--cpp_executable` path is correct
   - On Linux/Mac, the file might be `./bm25_server` without `.exe`

2. **Missing Index Files**
   ```
   FileNotFoundError: Index directory missing lexicon.tsv
   ```
   - Verify `./index/` directory contains all required files
   - Rebuild the C++ index if necessary

3. **Out of Memory**
   - Reduce HNSW parameters (m, ef_construction)
   - Use a smaller subset of passages
   - Close other applications

4. **Slow HNSW Indexing**
   - Reduce ef_construction parameter
   - Consider using GPU-enabled FAISS
   - Process in batches

5. **QRels Format Error**
   - The code handles both 3-column and 4-column formats
   - Ensure your qrels files have at least 3 columns
   - The 4-column format ignores the second column

6. **Subprocess Timeout**
   - If C++ search hangs, check for corrupted index files
   - Verify input query format is correct (TSV)
   - Check C++ stderr output for error messages

## System Requirements

### Minimum:
- 8GB RAM
- 4 CPU cores
- 10GB disk space

### Recommended:
- 16GB RAM
- 8 CPU cores
- SSD storage for faster index access

## References

- Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond
- Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and robust approximate nearest neighbor search using HNSW
- Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. IEEE Transactions on Big Data
- Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering
- MS MARCO: Microsoft Machine Reading Comprehension Dataset

## License

This code is for educational purposes as part of CS 6913 coursework.

---

**Note on Implementation Choice:**
This hybrid C++/Python architecture was chosen to maximize both speed and flexibility. The C++ BM25 provides production-grade performance for lexical matching, while Python enables rapid prototyping and leverages the rich ecosystem of neural IR tools. This design pattern is common in real-world IR systems where performance-critical components are implemented in compiled languages while orchestration and experimentation remain in high-level languages.
