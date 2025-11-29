from preprocessing import preprocessing
from invertedIndex import build_inverted_index
from preprocessing import tokenize, remove_stopwords, lemmatize
from boolean import boolean_search_and, boolean_search_or
import pandas as pd
from tfIdf import tfIdf
from cosineSimilarity import cosine_similarity
from bm25 import bm25
import math


# ============================================
# EVALUATION FUNCTIONS
# ============================================

def precision(retrieved, relevant):
    if len(retrieved) == 0:
        return 0.0
    relevant_retrieved = retrieved. intersection(relevant)
    return len(relevant_retrieved) / len(retrieved)


def recall(retrieved, relevant):
    if len(relevant) == 0:
        return 0.0
    relevant_retrieved = retrieved. intersection(relevant)
    return len(relevant_retrieved) / len(relevant)


def f1_score(retrieved, relevant):
    p = precision(retrieved, relevant)
    r = recall(retrieved, relevant)
    if p + r == 0:
        return 0.0
    return 2 * (p * r) / (p + r)


def average_precision(ranked_results, relevant):
    if len(relevant) == 0:
        return 0.0
    
    relevant_count = 0
    precision_sum = 0.0
    
    for k, (doc_id, score) in enumerate(ranked_results, 1):
        if doc_id in relevant:
            relevant_count += 1
            precision_at_k = relevant_count / k
            precision_sum += precision_at_k
    
    if relevant_count == 0:
        return 0.0
    
    return precision_sum / len(relevant)


def ndcg_at_k(ranked_results, relevant, k):
    dcg = 0.0
    for i, (doc_id, score) in enumerate(ranked_results[:k], 1):
        if doc_id in relevant:
            dcg += 1 / math.log2(i + 1)
    
    ideal_k = min(k, len(relevant))
    idcg = 0.0
    for i in range(1, ideal_k + 1):
        idcg += 1 / math. log2(i + 1)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def evaluate_method(ranked_results, relevant, k=5):
    top_k_docs = set([doc_id for doc_id, score in ranked_results[:k]])
    
    return {
        'precision': precision(top_k_docs, relevant),
        'recall': recall(top_k_docs, relevant),
        'f1_score': f1_score(top_k_docs, relevant),
        'average_precision': average_precision(ranked_results, relevant),
        'ndcg': ndcg_at_k(ranked_results, relevant, k)
    }


# ============================================
# MIXTURE RELEVANCE FUNCTIONS
# ============================================

def get_top_k_docs(ranked_results, k=5):
    """Get top K document IDs from ranked results"""
    return set([doc_id for doc_id, score in ranked_results[:k]])


def get_intersection_relevant(tfidf_results, cosine_results, bm25_results, k=5):
    """
    INTERSECTION METHOD
    
    Documents that appear in top K of ALL three methods
    
    Most strict - highest confidence
    """
    tfidf_top = get_top_k_docs(tfidf_results, k)
    cosine_top = get_top_k_docs(cosine_results, k)
    bm25_top = get_top_k_docs(bm25_results, k)
    
    # Intersection of all three
    relevant = tfidf_top.intersection(cosine_top).intersection(bm25_top)
    
    return relevant


def get_majority_vote_relevant(tfidf_results, cosine_results, bm25_results, k=5, min_votes=2):
    """
    MAJORITY VOTE METHOD
    
    Documents that appear in top K of at least 'min_votes' methods
    
    Balanced approach
    """
    tfidf_top = get_top_k_docs(tfidf_results, k)
    cosine_top = get_top_k_docs(cosine_results, k)
    bm25_top = get_top_k_docs(bm25_results, k)
    
    # Count votes for each document
    all_docs = tfidf_top.union(cosine_top).union(bm25_top)
    
    vote_count = {}
    for doc_id in all_docs:
        votes = 0
        if doc_id in tfidf_top:
            votes += 1
        if doc_id in cosine_top:
            votes += 1
        if doc_id in bm25_top:
            votes += 1
        vote_count[doc_id] = votes
    
    # Return docs with at least min_votes
    relevant = set([doc_id for doc_id, votes in vote_count.items() if votes >= min_votes])
    
    return relevant, vote_count


def get_union_relevant(tfidf_results, cosine_results, bm25_results, k=5):
    """
    UNION METHOD (Pooling)
    
    Documents that appear in top K of ANY method
    
    Most inclusive
    """
    tfidf_top = get_top_k_docs(tfidf_results, k)
    cosine_top = get_top_k_docs(cosine_results, k)
    bm25_top = get_top_k_docs(bm25_results, k)
    
    # Union of all three
    relevant = tfidf_top.union(cosine_top). union(bm25_top)
    
    return relevant


def get_weighted_relevant(tfidf_results, cosine_results, bm25_results, k=5):
    """
    WEIGHTED SCORE METHOD
    
    Combine scores from all methods (normalized)
    Top K of combined score are relevant
    """
    # Normalize scores to 0-1 range
    def normalize_scores(results):
        if not results:
            return {}
        max_score = max(score for _, score in results)
        min_score = min(score for _, score in results)
        
        if max_score == min_score:
            return {doc_id: 1.0 for doc_id, _ in results}
        
        return {doc_id: (score - min_score) / (max_score - min_score) 
                for doc_id, score in results}
    
    tfidf_norm = normalize_scores(tfidf_results)
    cosine_norm = normalize_scores(cosine_results)
    bm25_norm = normalize_scores(bm25_results)
    
    # Combine scores (average)
    all_docs = set(tfidf_norm.keys()). union(cosine_norm.keys()).union(bm25_norm.keys())
    
    combined_scores = {}
    for doc_id in all_docs:
        score = 0
        count = 0
        
        if doc_id in tfidf_norm:
            score += tfidf_norm[doc_id]
            count += 1
        if doc_id in cosine_norm:
            score += cosine_norm[doc_id]
            count += 1
        if doc_id in bm25_norm:
            score += bm25_norm[doc_id]
            count += 1
        
        combined_scores[doc_id] = score / count if count > 0 else 0
    
    # Sort by combined score
    sorted_docs = sorted(combined_scores. items(), key=lambda x: x[1], reverse=True)
    
    # Return top K
    relevant = set([doc_id for doc_id, score in sorted_docs[:k]])
    
    return relevant, sorted_docs[:k]


# ============================================
# PRINT FUNCTIONS
# ============================================

def print_comparison_table(results, relevant_docs, method_name):
    print("\n" + "=" * 105)
    print(f"COMPARISON USING: {method_name}")
    print("=" * 105)
    
    print(f"\nRelevant Documents: {relevant_docs}")
    print(f"Number of Relevant: {len(relevant_docs)}")
    
    print(f"\n{'Method':<20} {'Results':<10} {'Precision@5':<12} {'Recall@5':<12} {'F1-Score':<12} {'AP':<12} {'nDCG@5':<12}")
    print("-" * 105)
    
    for method_name, data in results.items():
        metrics = data['metrics']
        print(f"{method_name:<20} "
              f"{data['count']:<10} "
              f"{metrics['precision']:.4f}       "
              f"{metrics['recall']:.4f}       "
              f"{metrics['f1_score']:.4f}       "
              f"{metrics['average_precision']:.4f}       "
              f"{metrics['ndcg']:.4f}")
    
    print("-" * 105)
    
    # Best method
    best_method = max(results. items(), key=lambda x: x[1]['metrics']['f1_score'])
    print(f"\nBest Method: {best_method[0]} (F1-Score: {best_method[1]['metrics']['f1_score']:.4f})")


def print_visual_comparison(results):
    print("\n" + "=" * 70)
    print("VISUAL COMPARISON (F1-Score)")
    print("=" * 70)
    
    max_bar_length = 30
    
    for method_name, data in results. items():
        f1 = data['metrics']['f1_score']
        bar_length = int(f1 * max_bar_length)
        bar = "█" * bar_length + "░" * (max_bar_length - bar_length)
        print(f"  {method_name:<20} {bar} {f1*100:.1f}%")


def print_vote_details(vote_count, tfidf_results, cosine_results, bm25_results, k=5):
    """Print which methods ranked each document"""
    print("\n" + "=" * 80)
    print("VOTE DETAILS: Which methods ranked each document in Top 5?")
    print("=" * 80)
    
    tfidf_top = get_top_k_docs(tfidf_results, k)
    cosine_top = get_top_k_docs(cosine_results, k)
    bm25_top = get_top_k_docs(bm25_results, k)
    
    # Sort by votes
    sorted_votes = sorted(vote_count.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Doc ID':<10} {'Votes':<8} {'TF-IDF':<10} {'Cosine':<10} {'BM25':<10}")
    print("-" * 50)
    
    for doc_id, votes in sorted_votes:
        tfidf_mark = "✓" if doc_id in tfidf_top else "✗"
        cosine_mark = "✓" if doc_id in cosine_top else "✗"
        bm25_mark = "✓" if doc_id in bm25_top else "✗"
        
        print(f"{doc_id:<10} {votes:<8} {tfidf_mark:<10} {cosine_mark:<10} {bm25_mark:<10}")


def print_all_evaluations_summary(all_results):
    """Print summary comparing all evaluation methods"""
    print("\n" + "=" * 120)
    print("SUMMARY: COMPARISON OF ALL EVALUATION METHODS")
    print("=" * 120)
    
    print(f"\n{'Eval Method':<25} {'Relevant Docs':<15} {'Best Retrieval Method':<25} {'Best F1-Score':<15}")
    print("-" * 120)
    
    for eval_method, data in all_results.items():
        relevant_count = len(data['relevant_docs'])
        best = max(data['results']. items(), key=lambda x: x[1]['metrics']['f1_score'])
        print(f"{eval_method:<25} {relevant_count:<15} {best[0]:<25} {best[1]['metrics']['f1_score']:.4f}")
    
    print("-" * 120)


# ============================================
# MAIN PROGRAM
# ============================================

# LOAD DOCUMENTS
print("Loading documents...")
df = pd.read_csv('./Articles.csv', encoding='latin-1')
dictionary = df['Article'].to_dict()

# PREPROCESS DOCUMENTS
print("Preprocessing documents...")
processed_docs = preprocessing(dictionary)

# BUILD INVERTED INDEX
print("Building inverted index...")
inverted_index, doc_length, avg_doc_length = build_inverted_index(processed_docs)

print("\n" + "=" * 60)
print("INFORMATION RETRIEVAL SYSTEM READY")
print("=" * 60)
print(f"Total documents: {len(doc_length)}")
print(f"Unique terms: {len(inverted_index)}")
print(f"Average doc length: {avg_doc_length:.2f}")

# SEARCH LOOP
while True:
    query = input("\nEnter your search query (or 'quit' to exit): ").strip()
    
    if query.lower() == 'quit':
        print("\nGoodbye!")
        break
    
    if not query:
        print("Please enter a valid query.")
        continue
    
    # Preprocess query
    tokens = tokenize(query)
    tokens = remove_stopwords(tokens)
    query_terms = [lemmatize(token) for token in tokens]
    
    print(f"\nQuery: '{query}'")
    print(f"Preprocessed: {query_terms}")
    
    if not query_terms:
        print("No valid terms.  Try another query.")
        continue
    
    # ============================================
    # GET ALL RESULTS
    # ============================================
    
    and_results = boolean_search_and(query_terms, inverted_index)
    or_results = boolean_search_or(query_terms, inverted_index)
    tfidf_results = tfIdf(query_terms, inverted_index, doc_length)
    cosine_results = cosine_similarity(query_terms, inverted_index, doc_length)
    bm25_results = bm25(query_terms, inverted_index, doc_length, avg_doc_length)
    
    # ============================================
    # DISPLAY SEARCH RESULTS
    # ============================================
    
    print("\n" + "=" * 60)
    print("BOOLEAN SEARCH RESULTS")
    print("=" * 60)
    print(f"AND Search: {len(and_results)} documents")
    print(f"Document IDs: {list(and_results)[:10]}")
    print(f"\nOR Search: {len(or_results)} documents")
    print(f"Document IDs: {list(or_results)[:10]}")
    
    print("\n" + "=" * 60)
    print("TF-IDF RESULTS (Top 5)")
    print("=" * 60)
    for rank, (doc_id, score) in enumerate(tfidf_results[:5], 1):
        print(f"  {rank}. Doc {doc_id}: score = {score:.4f}")
    
    print("\n" + "=" * 60)
    print("COSINE SIMILARITY RESULTS (Top 5)")
    print("=" * 60)
    for rank, (doc_id, score) in enumerate(cosine_results[:5], 1):
        print(f"  {rank}.  Doc {doc_id}: similarity = {score:.4f} ({score*100:.1f}%)")
    
    print("\n" + "=" * 60)
    print("BM25 RESULTS (Top 5)")
    print("=" * 60)
    for rank, (doc_id, score) in enumerate(bm25_results[:5], 1):
        print(f"  {rank}.  Doc {doc_id}: score = {score:.4f}")
    
    # ============================================
    # MIXTURE EVALUATION
    # ============================================
    
    print("\n" + "=" * 80)
    print("AUTOMATIC RELEVANCE FEEDBACK USING MIXTURE OF METHODS")
    print("=" * 80)
    
    # Convert boolean to ranked format
    and_ranked = [(doc_id, 1) for doc_id in and_results]
    or_ranked = [(doc_id, 1) for doc_id in or_results]
    
    # Store all evaluation results
    all_evaluations = {}
    
    # ============================================
    # METHOD 1: INTERSECTION (All 3 methods agree)
    # ============================================
    
    print("\n" + "─" * 80)
    print("METHOD 1: INTERSECTION (Documents in Top 5 of ALL methods)")
    print("─" * 80)
    
    intersection_relevant = get_intersection_relevant(tfidf_results, cosine_results, bm25_results, k=5)
    
    print(f"\nTF-IDF Top 5:    {get_top_k_docs(tfidf_results, 5)}")
    print(f"Cosine Top 5:    {get_top_k_docs(cosine_results, 5)}")
    print(f"BM25 Top 5:      {get_top_k_docs(bm25_results, 5)}")
    print(f"\nIntersection:    {intersection_relevant}")
    
    if intersection_relevant:
        results_intersection = {
            'Boolean AND': {'count': len(and_results), 'metrics': evaluate_method(and_ranked, intersection_relevant)},
            'Boolean OR': {'count': len(or_results), 'metrics': evaluate_method(or_ranked, intersection_relevant)},
            'TF-IDF': {'count': len(tfidf_results), 'metrics': evaluate_method(tfidf_results, intersection_relevant)},
            'Cosine Similarity': {'count': len(cosine_results), 'metrics': evaluate_method(cosine_results, intersection_relevant)},
            'BM25': {'count': len(bm25_results), 'metrics': evaluate_method(bm25_results, intersection_relevant)}
        }
        print_comparison_table(results_intersection, intersection_relevant, "INTERSECTION")
        all_evaluations['Intersection'] = {'relevant_docs': intersection_relevant, 'results': results_intersection}
    else:
        print("\nNo documents found in Top 5 of ALL methods.")
    
    # ============================================
    # METHOD 2: MAJORITY VOTE (2+ methods agree)
    # ============================================
    
    print("\n" + "─" * 80)
    print("METHOD 2: MAJORITY VOTE (Documents in Top 5 of 2+ methods)")
    print("─" * 80)
    
    majority_relevant, vote_count = get_majority_vote_relevant(tfidf_results, cosine_results, bm25_results, k=5, min_votes=2)
    
    print_vote_details(vote_count, tfidf_results, cosine_results, bm25_results, k=5)
    
    print(f"\nDocuments with 2+ votes: {majority_relevant}")
    
    if majority_relevant:
        results_majority = {
            'Boolean AND': {'count': len(and_results), 'metrics': evaluate_method(and_ranked, majority_relevant)},
            'Boolean OR': {'count': len(or_results), 'metrics': evaluate_method(or_ranked, majority_relevant)},
            'TF-IDF': {'count': len(tfidf_results), 'metrics': evaluate_method(tfidf_results, majority_relevant)},
            'Cosine Similarity': {'count': len(cosine_results), 'metrics': evaluate_method(cosine_results, majority_relevant)},
            'BM25': {'count': len(bm25_results), 'metrics': evaluate_method(bm25_results, majority_relevant)}
        }
        print_comparison_table(results_majority, majority_relevant, "MAJORITY VOTE (2+ methods)")
        print_visual_comparison(results_majority)
        all_evaluations['Majority Vote'] = {'relevant_docs': majority_relevant, 'results': results_majority}
    
    # ============================================
    # METHOD 3: UNION / POOLING (Any method)
    # ============================================
    
    print("\n" + "─" * 80)
    print("METHOD 3: UNION / POOLING (Documents in Top 5 of ANY method)")
    print("─" * 80)
    
    union_relevant = get_union_relevant(tfidf_results, cosine_results, bm25_results, k=5)
    
    print(f"\nUnion of all Top 5: {union_relevant}")
    
    if union_relevant:
        results_union = {
            'Boolean AND': {'count': len(and_results), 'metrics': evaluate_method(and_ranked, union_relevant)},
            'Boolean OR': {'count': len(or_results), 'metrics': evaluate_method(or_ranked, union_relevant)},
            'TF-IDF': {'count': len(tfidf_results), 'metrics': evaluate_method(tfidf_results, union_relevant)},
            'Cosine Similarity': {'count': len(cosine_results), 'metrics': evaluate_method(cosine_results, union_relevant)},
            'BM25': {'count': len(bm25_results), 'metrics': evaluate_method(bm25_results, union_relevant)}
        }
        print_comparison_table(results_union, union_relevant, "UNION / POOLING")
        all_evaluations['Union/Pooling'] = {'relevant_docs': union_relevant, 'results': results_union}
    
    # ============================================
    # METHOD 4: WEIGHTED COMBINED SCORE
    # ============================================
    
    print("\n" + "─" * 80)
    print("METHOD 4: WEIGHTED COMBINED SCORE (Average of normalized scores)")
    print("─" * 80)
    
    weighted_relevant, weighted_scores = get_weighted_relevant(tfidf_results, cosine_results, bm25_results, k=5)
    
    print(f"\nTop 5 by Combined Score:")
    for doc_id, score in weighted_scores:
        print(f"  Doc {doc_id}: combined score = {score:.4f}")
    
    print(f"\nRelevant (Top 5 Combined): {weighted_relevant}")
    
    if weighted_relevant:
        results_weighted = {
            'Boolean AND': {'count': len(and_results), 'metrics': evaluate_method(and_ranked, weighted_relevant)},
            'Boolean OR': {'count': len(or_results), 'metrics': evaluate_method(or_ranked, weighted_relevant)},
            'TF-IDF': {'count': len(tfidf_results), 'metrics': evaluate_method(tfidf_results, weighted_relevant)},
            'Cosine Similarity': {'count': len(cosine_results), 'metrics': evaluate_method(cosine_results, weighted_relevant)},
            'BM25': {'count': len(bm25_results), 'metrics': evaluate_method(bm25_results, weighted_relevant)}
        }
        print_comparison_table(results_weighted, weighted_relevant, "WEIGHTED COMBINED SCORE")
        all_evaluations['Weighted Score'] = {'relevant_docs': weighted_relevant, 'results': results_weighted}
    
    # ============================================
    # FINAL SUMMARY
    # ============================================
    
    if all_evaluations:
        print_all_evaluations_summary(all_evaluations)
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)