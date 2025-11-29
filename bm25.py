import math


def bm25(query_terms, inverted_index, doc_length, avg_doc_length, k1=1.5, b=0.75):
    
    if not query_terms:
        return []
    
    total_docs = len(doc_length)
    scores = {}
    
    # Calculate BM25 for each query term
    for term in query_terms:
        
        # Skip if term not in index
        if term not in inverted_index:
            continue
        
        # Get DF and postings
        df = inverted_index[term]["df"]
        postings = inverted_index[term]["postings"]
        
        # Calculate IDF (BM25 version)
        idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1)
        
        # Calculate BM25 score for each document
        for doc_id, tf in postings.items():
            
            # Get document length
            dl = doc_length[doc_id]
            
            # Calculate length normalization
            length_norm = 1 - b + b * (dl / avg_doc_length)
            
            # Calculate BM25 term score
            numerator = (k1 + 1) * tf
            denominator = tf + k1 * length_norm
            
            term_score = idf * (numerator / denominator)
            
            # Add to document's total score
            if doc_id not in scores:
                scores[doc_id] = 0
            scores[doc_id] += term_score
    
    # Sort by score (highest first)
    ranked_results = sorted(scores. items(), key=lambda x: x[1], reverse=True)
    
    return ranked_results