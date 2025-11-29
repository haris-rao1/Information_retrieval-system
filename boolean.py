def boolean_search_and(query_terms, inverted_index):
    """
    Boolean AND search - returns documents containing ALL query terms
    
    Input:  query = "technology market"
    Output: {doc_id1, doc_id2, ...}
    """
    if not query_terms:
        return set()
    
    result_sets = []
    for term in query_terms:
        if term in inverted_index:
          
            doc_ids = set(inverted_index[term]["postings"].keys())
            result_sets.append(doc_ids)
        else:
            result_sets.append(set())
    
    if not result_sets:
        return set()
    
    # AND = intersection
    result = result_sets[0]
    for s in result_sets[1:]:
        result = result.intersection(s)
    
    return result


def boolean_search_or(query_terms, inverted_index):
    
    if not query_terms:
        return set()
    
    result = set()
    for term in query_terms:
        if term in inverted_index:
           
            doc_ids = set(inverted_index[term]["postings"].keys())
            result = result.union(doc_ids)
    
    return result