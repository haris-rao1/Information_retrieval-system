from boolean import boolean_search_and, boolean_search_or
from tfIdf import tfIdf
from cosineSimilarity import cosine_similarity
from bm25 import bm25
from evaluation import evaluate_single_query, precision, recall, f1_score


def compare_all_methods(query_terms, inverted_index, doc_length, avg_doc_length, relevant_docs, k=10):
    """
    Compare all retrieval methods
    
    Args:
        query_terms: Preprocessed query tokens
        inverted_index: Inverted index
        doc_length: Document lengths
        avg_doc_length: Average document length
        relevant_docs: Set of relevant document IDs (ground truth)
        k: Number of top results to evaluate
    
    Returns:
        Dictionary of results for each method
    """
    results = {}
    
    # ============================================
    # 1. Boolean AND
    # ============================================
    and_results = boolean_search_and(query_terms, inverted_index)
    and_list = [(doc_id, 1) for doc_id in and_results]  # Convert to ranked format
    results['Boolean AND'] = {
        'results': and_list,
        'count': len(and_results),
        'metrics': evaluate_single_query(and_list, relevant_docs, k)
    }
    
    # ============================================
    # 2. Boolean OR
    # ============================================
    or_results = boolean_search_or(query_terms, inverted_index)
    or_list = [(doc_id, 1) for doc_id in or_results]
    results['Boolean OR'] = {
        'results': or_list,
        'count': len(or_results),
        'metrics': evaluate_single_query(or_list, relevant_docs, k)
    }
    
    # ============================================
    # 3. TF-IDF
    # ============================================
    tfidf_results = tfIdf(query_terms, inverted_index, doc_length)
    results['TF-IDF'] = {
        'results': tfidf_results,
        'count': len(tfidf_results),
        'metrics': evaluate_single_query(tfidf_results, relevant_docs, k)
    }
    
    # ============================================
    # 4. Cosine Similarity
    # ============================================
    cosine_results = cosine_similarity(query_terms, inverted_index, doc_length)
    results['Cosine Similarity'] = {
        'results': cosine_results,
        'count': len(cosine_results),
        'metrics': evaluate_single_query(cosine_results, relevant_docs, k)
    }
    
    # ============================================
    # 5. BM25
    # ============================================
    bm25_results = bm25(query_terms, inverted_index, doc_length, avg_doc_length)
    results['BM25'] = {
        'results': bm25_results,
        'count': len(bm25_results),
        'metrics': evaluate_single_query(bm25_results, relevant_docs, k)
    }
    
    return results


def print_comparison_table(results, k=10):
    """
    Print comparison table for all methods
    """
    print("\n" + "=" * 100)
    print("COMPARISON OF ALL RETRIEVAL METHODS")
    print("=" * 100)
    
    # Header
    print(f"\n{'Method':<20} {'Results':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'AP':<12} {'nDCG@K':<12}")
    print("-" * 100)
    
    # Data rows
    for method_name, data in results.items():
        metrics = data['metrics']
        print(f"{method_name:<20} "
              f"{data['count']:<10} "
              f"{metrics['precision']:. 4f}      "
              f"{metrics['recall']:. 4f}      "
              f"{metrics['f1_score']:.4f}      "
              f"{metrics['average_precision']:.4f}      "
              f"{metrics['ndcg_at_k']:.4f}")
    
    print("-" * 100)
    
    # Find best method
    best_method = max(results. items(), key=lambda x: x[1]['metrics']['f1_score'])
    print(f"\n Best Method (by F1-Score): {best_method[0]}")


def print_top_results(results, top_n=5):
    """
    Print top N results for each method
    """
    print("\n" + "=" * 80)
    print(f"TOP {top_n} RESULTS FOR EACH METHOD")
    print("=" * 80)
    
    for method_name, data in results.items():
        print(f"\n--- {method_name} ---")
        
        if not data['results']:
            print("  No results found.")
            continue
        
        for rank, (doc_id, score) in enumerate(data['results'][:top_n], 1):
            print(f"  {rank}. Doc {doc_id}: score = {score:. 4f}")