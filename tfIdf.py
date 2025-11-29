import math


def tfIdf(query_terms, inverted_index, doc_length):
    """
    Compute TF-IDF scores for documents matching query terms
    
    Args:
        query_terms: List of preprocessed query tokens ['technology', 'market']
        inverted_index: {term: {'df': int, 'postings': {doc_id: tf}}}
        doc_length: {doc_id: length}
    
    Returns:
        List of (doc_id, score) sorted by score descending
    """
    
    if not query_terms:
        return []
    
    total_docs = len(doc_length)
    scores = {}
    
    # Calculate TF-IDF for each query term
    for term in query_terms:
        
        # Skip if term not in index
        if term not in inverted_index:
            continue
        
        # Get DF and postings for this term
        df = inverted_index[term]["df"]
        postings = inverted_index[term]["postings"]
        
        # Calculate IDF: log(N / DF)
        idf = math. log(total_docs / (df + 1)) + 1
        
        # Calculate TF-IDF for each document containing this term
        for doc_id, tf in postings.items():
            
            # TF = term frequency / document length
            tf_normalized = tf / doc_length[doc_id]
            
            # TF-IDF = TF × IDF
            tfidf = tf_normalized * idf
            
            # Add to document's total score
            if doc_id not in scores:
                scores[doc_id] = 0
            scores[doc_id] += tfidf
    
    # Sort by score (highest first)
    ranked_results = sorted(scores. items(), key=lambda x: x[1], reverse=True)
    
    return ranked_results