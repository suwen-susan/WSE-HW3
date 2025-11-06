"""
Wrapper for prebuilt C++ BM25 index
"""

import subprocess
import os
from typing import Dict, List
import tempfile


class BM25Index:
    def __init__(self, cpp_executable="./bm25_server.exe", index_dir="./index", doc_table="./output/doc_table.txt", k1=0.9, b=0.4):
        """
        Args:
            cpp_executable: path to compiled C++ BM25 program
            index_dir: directory with prebuilt compressed index
            doc_table: path to doc_table.txt
        """
        self.cpp_executable = cpp_executable
        self.index_dir = index_dir
        self.doc_table = doc_table
        self.k1 = k1
        self.b = b

        if not os.path.exists(cpp_executable):
            raise FileNotFoundError(f"C++ executable not found: {cpp_executable}")
        if not os.path.exists(os.path.join(index_dir, "lexicon.tsv")):
            raise FileNotFoundError(f"Index directory missing lexicon.tsv: {index_dir}")
        if not os.path.exists(doc_table):
            raise FileNotFoundError(f"Missing doc_table file: {doc_table}")

    def batch_search(self, queries: Dict[str, str], output_path=None, top_k=100) -> Dict[str, List[str]]:
        """
        Perform batch search on prebuilt index.

        Args:
            queries: dict {query_id: query_text}
            output_path: where to save TREC format results (optional)
            top_k: number of results per query
        """
        # write queries to temp file
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".tsv") as qfile:
            for qid, qtext in queries.items():
                qfile.write(f"{qid}\t{qtext}\n")
            qpath = qfile.name

        if output_path is None:
            output_path = tempfile.mktemp(suffix=".txt")

        cmd = [
            self.cpp_executable,
            self.index_dir,
            self.doc_table,
            qpath,
            output_path,
            str(top_k),
            str(self.k1),
            str(self.b),
        ]

        print(f"Running BM25 C++ search on {len(queries)} queries...")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            print(result.stderr)
            raise RuntimeError("BM25 C++ search failed")

        print(result.stdout)

        # parse results
        results = {}
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 5:
                    continue
                qid, _, docid, _, _ = parts[:5]
                results.setdefault(qid, []).append(docid)

        # cleanup
        os.remove(qpath)
        return results


if __name__ == "__main__":
    bm25 = BM25Index(
        cpp_executable="./bm25_server.exe",
        index_dir="./index",
        doc_table="./output/doc_table.txt",
    )

    test_queries = {"q1": "neural networks", "q2": "information retrieval"}
    results = bm25.search(test_queries, top_k=5)
    for qid, docs in results.items():
        print(f"{qid}: {docs}")
