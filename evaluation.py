def precision(retrieved, relevant):
    """
    Calculate Precision
    
    Precision = |Relevant ∩ Retrieved| / |Retrieved|
    
    Args:
        retrieved: Set of retrieved document IDs
        relevant: Set of relevant document IDs
    
    Returns:
        Precision score (0 to 1)
    """
    if len(retrieved) == 0:
        return 0.0
    
    relevant_retrieved = retrieved.intersection(relevant)
    return len(relevant_retrieved) / len(retrieved)


def recall(retrieved, relevant):
    """
    Calculate Recall
    
    Recall = |Relevant ∩ Retrieved| / |Relevant|
    
    Args:
        retrieved: Set of retrieved document IDs
        relevant: Set of relevant document IDs
    
    Returns:
        Recall score (0 to 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    relevant_retrieved = retrieved. intersection(relevant)
    return len(relevant_retrieved) / len(relevant)


def f1_score(retrieved, relevant):
    """
    Calculate F1-Score
    
    F1 = 2 × (Precision × Recall) / (Precision + Recall)
    
    Args:
        retrieved: Set of retrieved document IDs
        relevant: Set of relevant document IDs
    
    Returns:
        F1 score (0 to 1)
    """
    p = precision(retrieved, relevant)
    r = recall(retrieved, relevant)
    
    if p + r == 0:
        return 0. 0
    
    return 2 * (p * r) / (p + r)


def precision_at_k(ranked_results, relevant, k):
    """
    Calculate Precision@K
    
    Precision at top K results
    
    Args:
        ranked_results: List of (doc_id, score) sorted by score
        relevant: Set of relevant document IDs
        k: Number of top results to consider
    
    Returns:
        Precision@K score (0 to 1)
    """
    if k == 0:
        return 0.0
    
    top_k = set([doc_id for doc_id, score in ranked_results[:k]])
    return precision(top_k, relevant)


def recall_at_k(ranked_results, relevant, k):
    """
    Calculate Recall@K
    
    Args:
        ranked_results: List of (doc_id, score) sorted by score
        relevant: Set of relevant document IDs
        k: Number of top results to consider
    
    Returns:
        Recall@K score (0 to 1)
    """
    if k == 0:
        return 0.0
    
    top_k = set([doc_id for doc_id, score in ranked_results[:k]])
    return recall(top_k, relevant)


def average_precision(ranked_results, relevant):
    """
    Calculate Average Precision (AP)
    
    AP = (1/|Relevant|) × Σ(Precision@k × rel(k))
    
    Args:
        ranked_results: List of (doc_id, score) sorted by score
        relevant: Set of relevant document IDs
    
    Returns:
        Average Precision score (0 to 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    relevant_count = 0
    precision_sum = 0. 0
    
    for k, (doc_id, score) in enumerate(ranked_results, 1):
        if doc_id in relevant:
            relevant_count += 1
            precision_at_current_k = relevant_count / k
            precision_sum += precision_at_current_k
    
    if relevant_count == 0:
        return 0.0
    
    return precision_sum / len(relevant)


def mean_average_precision(all_ranked_results, all_relevant):
    """
    Calculate Mean Average Precision (MAP)
    
    MAP = (1/|Queries|) × Σ AP(q)
    
    Args:
        all_ranked_results: List of ranked results for each query
        all_relevant: List of relevant doc sets for each query
    
    Returns:
        MAP score (0 to 1)
    """
    if len(all_ranked_results) == 0:
        return 0.0
    
    ap_sum = 0.0
    for ranked_results, relevant in zip(all_ranked_results, all_relevant):
        ap_sum += average_precision(ranked_results, relevant)
    
    return ap_sum / len(all_ranked_results)


def dcg_at_k(ranked_results, relevant, k):
    """
    Calculate Discounted Cumulative Gain at K
    
    DCG@K = Σ(rel_i / log2(i + 1))
    
    Args:
        ranked_results: List of (doc_id, score) sorted by score
        relevant: Set of relevant document IDs
        k: Number of top results to consider
    
    Returns:
        DCG@K score
    """
    import math
    
    dcg = 0.0
    for i, (doc_id, score) in enumerate(ranked_results[:k], 1):
        if doc_id in relevant:
            dcg += 1 / math.log2(i + 1)
    
    return dcg


def ndcg_at_k(ranked_results, relevant, k):
    """
    Calculate Normalized Discounted Cumulative Gain at K
    
    nDCG@K = DCG@K / IDCG@K
    
    Args:
        ranked_results: List of (doc_id, score) sorted by score
        relevant: Set of relevant document IDs
        k: Number of top results to consider
    
    Returns:
        nDCG@K score (0 to 1)
    """
    import math
    
    dcg = dcg_at_k(ranked_results, relevant, k)
    
    # Calculate Ideal DCG (all relevant docs at top)
    ideal_k = min(k, len(relevant))
    idcg = 0.0
    for i in range(1, ideal_k + 1):
        idcg += 1 / math. log2(i + 1)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def evaluate_single_query(ranked_results, relevant, k=10):
    """
    Evaluate a single query with all metrics
    
    Args:
        ranked_results: List of (doc_id, score) sorted by score
        relevant: Set of relevant document IDs
        k: Number of top results for P@K, R@K
    
    Returns:
        Dictionary of all metrics
    """
    top_k_docs = set([doc_id for doc_id, score in ranked_results[:k]])
    
    return {
        'precision': precision(top_k_docs, relevant),
        'recall': recall(top_k_docs, relevant),
        'f1_score': f1_score(top_k_docs, relevant),
        'precision_at_k': precision_at_k(ranked_results, relevant, k),
        'recall_at_k': recall_at_k(ranked_results, relevant, k),
        'average_precision': average_precision(ranked_results, relevant),
        'ndcg_at_k': ndcg_at_k(ranked_results, relevant, k)
    }


def print_evaluation(metrics, method_name):
    """
    Print evaluation metrics nicely
    """
    print(f"\n{'='*50}")
    print(f"EVALUATION: {method_name}")
    print(f"{'='*50}")
    print(f"  Precision:          {metrics['precision']:.4f} ({metrics['precision']*100:.1f}%)")
    print(f"  Recall:             {metrics['recall']:.4f} ({metrics['recall']*100:.1f}%)")
    print(f"  F1-Score:           {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.1f}%)")
    print(f"  Average Precision:  {metrics['average_precision']:.4f}")
    print(f"  nDCG@K:             {metrics['ndcg_at_k']:.4f}")