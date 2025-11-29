import math


def cosine_similarity(query_terms, inverted_index, doc_length):
    """
    Compute Cosine Similarity scores for documents matching query terms
    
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
    
    # ============================================
    # STEP 1: Build Query Vector
    # ============================================
    query_vector = {}
    
    # Count term frequency in query
    query_tf = {}
    for term in query_terms:
        query_tf[term] = query_tf.get(term, 0) + 1
    
    query_length = len(query_terms)
    
    # Calculate TF-IDF for each query term
    for term, tf in query_tf.items():
        if term in inverted_index:
            df = inverted_index[term]["df"]
            
            # TF (normalized by query length)
            tf_normalized = tf / query_length
            
            # IDF
            idf = math.log(total_docs / (df + 1)) + 1
            
            # TF-IDF weight for query
            query_vector[term] = tf_normalized * idf
    
    if not query_vector:
        return []
    
    # ============================================
    # STEP 2: Find Candidate Documents
    # ============================================
    candidates = set()
    for term in query_terms:
        if term in inverted_index:
            candidates.update(inverted_index[term]["postings"]. keys())
    
    # ============================================
    # STEP 3: Calculate Cosine Similarity for Each Document
    # ============================================
    scores = {}
    
    for doc_id in candidates:
        
        # Build document vector (only for query terms)
        doc_vector = {}
        
        for term in query_vector:
            if term in inverted_index:
                postings = inverted_index[term]["postings"]
                
                if doc_id in postings:
                    tf = postings[doc_id]
                    df = inverted_index[term]["df"]
                    
                    # TF (normalized by document length)
                    tf_normalized = tf / doc_length[doc_id]
                    
                    # IDF
                    idf = math.log(total_docs / (df + 1)) + 1
                    
                    # TF-IDF weight for document
                    doc_vector[term] = tf_normalized * idf
        
        # Calculate Dot Product: Q · D
        dot_product = 0
        for term in query_vector:
            if term in doc_vector:
                dot_product += query_vector[term] * doc_vector[term]
        
        # Calculate Query Magnitude: |Q|
        query_magnitude = 0
        for value in query_vector.values():
            query_magnitude += value ** 2
        query_magnitude = math.sqrt(query_magnitude)
        
        # Calculate Document Magnitude: |D|
        doc_magnitude = 0
        for value in doc_vector.values():
            doc_magnitude += value ** 2
        doc_magnitude = math.sqrt(doc_magnitude)
        
        # Calculate Cosine Similarity: (Q · D) / (|Q| × |D|)
        if query_magnitude > 0 and doc_magnitude > 0:
            similarity = dot_product / (query_magnitude * doc_magnitude)
        else:
            similarity = 0
        
        scores[doc_id] = similarity
    
    # ============================================
    # STEP 4: Sort by Score (Highest First)
    # ============================================
    ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    return ranked_results