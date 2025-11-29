# Information Retrieval System

A complete Information Retrieval System implementing multiple retrieval methods with automatic relevance feedback evaluation.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [System Components](#system-components)
- [Evaluation Methods](#evaluation-methods)
- [Sample Output](#sample-output)
---

## Overview

This system searches and ranks documents from a collection of news articles using five different retrieval methods.  It implements a complete IR pipeline including preprocessing, indexing, retrieval, and evaluation with automatic relevance feedback.

---

## Features

- **Preprocessing**: Tokenization, stopword removal, lemmatization
- **Indexing**: Inverted index with term frequency and document frequency
- **Retrieval Methods**:
  - Boolean AND
  - Boolean OR
  - TF-IDF
  - Cosine Similarity
  - BM25
- **Automatic Evaluation**: Four mixture-based ground truth generation methods
- **Metrics**: Precision, Recall, F1-Score, Average Precision, nDCG

---

## Project Structure

```
information-retrieval-system/
│
├── main.py                 # Main program with search loop and evaluation
├── preprocessing.py        # Tokenization, stopword removal, lemmatization
├── invertedIndex.py        # Inverted index construction
├── boolean.py              # Boolean AND/OR retrieval
├── tfIdf.py                # TF-IDF ranking
├── cosineSimilarity.py     # Cosine similarity ranking
├── bm25.py                 # BM25 ranking
├── evaluation.py           # Evaluation metrics
├── comparison.py           # Method comparison utilities
├── Articles. csv            # Dataset (news articles)
└── README.md               # This file
```

---

## Requirements

- Python 3. 7 or higher
- pandas
- nltk

---

## Installation

### Step 1: Clone or Download the Project

```bash
# If using git
git clone <repository-url>
cd information-retrieval-system

# Or download and extract the zip file
```

### Step 2: Install Required Packages

```bash
pip install pandas nltk
```

### Step 3: Download NLTK Data

The system automatically downloads required NLTK data (WordNet) on first run.  Alternatively, run manually:

```python
import nltk
nltk. download('wordnet')
```

### Step 4: Ensure Dataset is Present

Make sure `Articles.csv` is in the same directory as `main. py`. The CSV file should have an `Article` column containing the document text.

---

## Usage

### Running the System

```bash
python main.py
```

### Using the System

1. **Wait for initialization**: The system loads documents, preprocesses them, and builds the inverted index.

2. **Enter a search query**: Type your query when prompted.

3. **View results**: The system displays:
   - Boolean AND/OR results
   - TF-IDF top 5 results
   - Cosine Similarity top 5 results
   - BM25 top 5 results

4. **View evaluation**: The system automatically evaluates all methods using four ground truth generation approaches:
   - Intersection (documents in top-5 of ALL methods)
   - Majority Vote (documents in top-5 of 2+ methods)
   - Union/Pooling (documents in top-5 of ANY method)
   - Weighted Score (top-5 by combined normalized scores)

5. **Exit**: Type `quit` to exit the system.

### Example Session

```
Enter your search query (or 'quit' to exit): technology market

Query: 'technology market'
Preprocessed: ['technology', 'market']

============================================================
BOOLEAN SEARCH RESULTS
============================================================
AND Search: 127 documents
OR Search: 634 documents

============================================================
TF-IDF RESULTS (Top 5)
============================================================
  1. Doc 45: score = 0.2847
  2. Doc 123: score = 0.2654
  ... 

============================================================
BM25 RESULTS (Top 5)
============================================================
  1. Doc 89: score = 5.4321
  2. Doc 234: score = 5.2198
  ...

============================================================
AUTOMATIC RELEVANCE FEEDBACK USING MIXTURE OF METHODS
============================================================
... 
```

---

## System Components

### 1. Preprocessing (preprocessing.py)

- **tokenize(text)**: Converts text to lowercase, extracts tokens, removes punctuation, filters short tokens
- **remove_stopwords(tokens)**: Removes 150+ common English stopwords
- **lemmatize(word)**: Reduces words to base form using NLTK WordNet
- **preprocessing(dictionary)**: Processes all documents

### 2. Indexing (invertedIndex.py)

- **build_inverted_index(processed_docs)**: Creates inverted index with:
  - Term → Document Frequency (df)
  - Term → Postings {doc_id: term_frequency}
  - Document lengths
  - Average document length

### 3. Retrieval Methods

| File | Function | Description |
|------|----------|-------------|
| boolean.py | boolean_search_and() | Returns docs with ALL query terms |
| boolean.py | boolean_search_or() | Returns docs with ANY query term |
| tfIdf.py | tfIdf() | TF-IDF ranking |
| cosineSimilarity.py | cosine_similarity() | Cosine similarity ranking |
| bm25.py | bm25() | BM25 ranking (k1=1. 5, b=0.75) |

### 4. Evaluation (main.py)

- **Metrics**: precision, recall, f1_score, average_precision, ndcg_at_k
- **Ground Truth Methods**:
  - get_intersection_relevant()
  - get_majority_vote_relevant()
  - get_union_relevant()
  - get_weighted_relevant()

---

## Evaluation Methods

### Ground Truth Generation

| Method | Description | Strictness |
|--------|-------------|------------|
| Intersection | Docs in top-5 of ALL 3 ranked methods | Most strict |
| Majority Vote | Docs in top-5 of 2+ methods | Balanced |
| Union/Pooling | Docs in top-5 of ANY method | Most inclusive |
| Weighted Score | Top-5 by averaged normalized scores | Score-based |

### Metrics Calculated

| Metric | Formula |
|--------|---------|
| Precision | Relevant ∩ Retrieved / Retrieved |
| Recall | Relevant ∩ Retrieved / Relevant |
| F1-Score | 2 × (P × R) / (P + R) |
| Average Precision | Mean of P@k at relevant positions |
| nDCG | DCG / IDCG |

---

## Sample Output

```
==================================================
INFORMATION RETRIEVAL SYSTEM READY
==================================================
Total documents: 2692
Unique terms: 15432
Average doc length: 187.34

Enter your search query (or 'quit' to exit): technology market

Query: 'technology market'
Preprocessed: ['technology', 'market']

==================================================
BOOLEAN SEARCH RESULTS
==================================================
AND Search: 127 documents
Document IDs: [5, 12, 45, 67, 89, 102, 134, 156, 178, 201]

OR Search: 634 documents
Document IDs: [0, 2, 5, 8, 12, 15, 23, 34, 45, 56]

==================================================
TF-IDF RESULTS (Top 5)
==================================================
  1. Doc 45: score = 0. 2847
  2. Doc 123: score = 0.2654
  3. Doc 567: score = 0.2432
  4. Doc 89: score = 0.2298
  5. Doc 234: score = 0.2156

==================================================
COSINE SIMILARITY RESULTS (Top 5)
==================================================
  1. Doc 89: similarity = 0.8765 (87.7%)
  2. Doc 45: similarity = 0.8543 (85.4%)
  3. Doc 234: similarity = 0.8321 (83.2%)
  4. Doc 123: similarity = 0.8123 (81.2%)
  5. Doc 567: similarity = 0.7987 (79.9%)

==================================================
BM25 RESULTS (Top 5)
==================================================
  1. Doc 89: score = 5. 4321
  2. Doc 234: score = 5.2198
  3. Doc 45: score = 5.0876
  4. Doc 123: score = 4.9654
  5. Doc 567: score = 4.7432

================================================================================
AUTOMATIC RELEVANCE FEEDBACK USING MIXTURE OF METHODS
================================================================================

METHOD 2: MAJORITY VOTE (Documents in Top 5 of 2+ methods)

================================================================================
VOTE DETAILS: Which methods ranked each document in Top 5?
================================================================================

Doc ID     Votes    TF-IDF     Cosine     BM25      
--------------------------------------------------
45         3        ✓          ✓          ✓         
89         3        ✓          ✓          ✓         
123        3        ✓          ✓          ✓         
234        3        ✓          ✓          ✓         
567        3        ✓          ✓          ✓         

=========================================================================================================
COMPARISON USING: MAJORITY VOTE (2+ methods)
=========================================================================================================

Method               Results    Precision@5  Recall@5     F1-Score     AP           nDCG@5      
---------------------------------------------------------------------------------------------------------
Boolean AND          127        0.0394       1.0000       0.0758       0.0521       0.4532      
Boolean OR           634        0.0079       1.0000       0. 0157       0.0123       0.3214      
TF-IDF               634        1.0000       1.0000       1.0000       1.0000       1.0000      
Cosine Similarity    634        1.0000       1.0000       1.0000       1. 0000       1.0000      
BM25                 634        1.0000       1.0000       1.0000       1.0000       1.0000      
---------------------------------------------------------------------------------------------------------

Best Method: TF-IDF (F1-Score: 1.0000)

======================================================================
VISUAL COMPARISON (F1-Score)
======================================================================
  Boolean AND          ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 7.6%
  Boolean OR           ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 1.6%
  TF-IDF               ██████████████████████████████ 100.0%
  Cosine Similarity    ██████████████████████████████ 100. 0%
  BM25                 ██████████████████████████████ 100.0%

================================================================================
EVALUATION COMPLETE
================================================================================
```

---

## Troubleshooting

### Error: FileNotFoundError for Articles.csv

Ensure `Articles.csv` is in the same directory as `main.py`. 

### Error: NLTK wordnet not found

Run:
```python
import nltk
nltk. download('wordnet')
```

### Error: Module not found

Ensure all Python files are in the same directory:
- main.py
- preprocessing.py
- invertedIndex.py
- boolean.py
- tfIdf.py
- cosineSimilarity.py
- bm25.py
- evaluation.py
- comparison.py

---

## Author

Haris Ralam

---

## License

This project is for educational purposes. 