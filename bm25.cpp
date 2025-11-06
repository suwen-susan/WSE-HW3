#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_set>
#include <chrono>
#include <algorithm>

#include "index_reader.hpp"
#include "bm25.hpp"
#include "querier.hpp"
#include "utils.hpp"

using namespace std;

int main(int argc, char* argv[]) {
    if (argc < 5) {
        cout << "Usage:\n"
             << "  " << argv[0] << " <index_dir> <doc_table.txt> <queries.tsv> <output.txt> [top_k]\n"
             << "Example:\n"
             << "  " << argv[0] << " ./index ./output/doc_table.txt queries.eval.tsv results.txt 100\n";
        return 1;
    }

    string indexDir = argv[1];
    string docTablePath = argv[2];
    string queriesFile = argv[3];
    string outputFile = argv[4];
    int topK = (argc >= 6) ? stoi(argv[5]) : 100;
    double k1 = (argc >= 7) ? stod(argv[6]) : 0.9;
    double b  = (argc >= 8) ? stod(argv[7]) : 0.4;

    cout << "===============================" << endl;
    cout << "BM25 Search on Prebuilt Index" << endl;
    cout << "===============================" << endl;
    cout << "Index directory: " << indexDir << endl;
    cout << "Doc table: " << docTablePath << endl;
    cout << "Queries file: " << queriesFile << endl;
    cout << "Output file: " << outputFile << endl;
    cout << "Top K: " << topK << endl;
    cout << endl;

    // ---- Load Index Components ----
    Lexicon lexicon;
    Stats stats;
    DocLen docLen;
    DocTable docTable;
    DocContentFile docContent;

    if (!lexicon.load(indexDir + "/lexicon.tsv")) return 1;
    if (!stats.load(indexDir + "/stats.txt")) return 1;
    if (!docLen.load(indexDir + "/doc_len.bin")) return 1;
    if (!docTable.load(docTablePath)) return 1;

    string offsetPath = indexDir + "/doc_offset.bin";
    string contentPath = indexDir + "/doc_content.bin";
    docContent.load(offsetPath, contentPath);

    cout << "Index loaded successfully!" << endl;
    cout << "Total documents: " << stats.doc_count << endl;
    cout << "Average doc length: " << stats.avgdl << endl;

    // ---- Create Query Evaluator ----
    bm25::Params bm25Params(k1, b);
    QueryEvaluator evaluator(lexicon, stats, docLen, docTable, docContent, indexDir, bm25Params);

    // ---- Load Queries ----
    ifstream qfile(queriesFile);
    ofstream ofile(outputFile);
    if (!qfile.is_open() || !ofile.is_open()) {
        cerr << "Error opening queries or output file." << endl;
        return 1;
    }

    string line;
    int queryCount = 0;
    auto start = chrono::high_resolution_clock::now();

    while (getline(qfile, line)) {
        size_t tabPos = line.find('\t');
        if (tabPos == string::npos) continue;
        string queryID = line.substr(0, tabPos);
        string queryText = line.substr(tabPos + 1);

        vector<string> tokens = tokenize_words(queryText);
        unordered_set<string> uniq(tokens.begin(), tokens.end());

        vector<QueryResult> results = evaluator.processQuery(tokens, "or", topK);

        for (size_t rank = 0; rank < results.size(); rank++) {
            ofile << queryID << "\tQ0\t"
                  << docTable.originalID(results[rank].docID) << "\t"
                  << (rank + 1) << "\t"
                  << results[rank].score << "\tbm25\n";
        }

        queryCount++;
        if (queryCount % 50 == 0)
            cout << "Processed " << queryCount << " queries..." << endl;
    }

    auto end = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end - start);
    cout << "\nFinished " << queryCount << " queries in "
         << duration.count() / 1000.0 << " seconds." << endl;
    cout << "Average per query: " << (duration.count() / double(queryCount)) << " ms" << endl;

    return 0;
}
