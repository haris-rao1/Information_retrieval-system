from preprocessing import preprocessing


def build_inverted_index(processed_docs):
    
    inverted_index = {}  
    doc_length = {}      

    # Loop over each document
    for doc_id, tokens in processed_docs.items():
        # Store document length
        doc_length[doc_id] = len(tokens)

        # Count how many times each term appears in this document
        term_counts = {}
        for token in tokens:
            term_counts[token] = term_counts.get(token, 0) + 1

        # Update inverted index with TF and DF
        for term, tf in term_counts.items():
            if term not in inverted_index:
                # If term is new, initialize its DF and postings
                inverted_index[term] = {
                    "df": 0,
                    "postings": {}
                }

            # Add term frequency for this document
            inverted_index[term]["postings"][doc_id] = tf

            # Increment DF because this term appears in a new document
            inverted_index[term]["df"] += 1

    # Compute average document length
    total_tokens = sum(doc_length.values())
    number_of_docs = len(doc_length)
    avg_doc_length = total_tokens / number_of_docs

    return inverted_index, doc_length, avg_doc_length