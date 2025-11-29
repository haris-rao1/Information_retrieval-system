
import re
import nltk
nltk. download('wordnet', quiet=True)
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()



# stopword list
STOPWORDS = {
    # Articles
    'a', 'an', 'the',
    
    # Pronouns
    'i', 'me', 'my', 'myself',
    'you', 'your', 'yours', 'yourself', 'yourselves',
    'he', 'him', 'his', 'himself',
    'she', 'her', 'hers', 'herself',
    'it', 'its', 'itself',
    'we', 'us', 'our', 'ours', 'ourselves',
    'they', 'them', 'their', 'theirs', 'themselves',
    'who', 'whom', 'whose',
    'what', 'which',
    'this', 'that', 'these', 'those',
    
    # Prepositions
    'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
    'from', 'up', 'down', 'out', 'off', 'over', 'under',
    'into', 'onto', 'upon', 'through', 'during', 'before',
    'after', 'above', 'below', 'between', 'among', 'about',
    'against', 'along', 'around', 'behind', 'beside', 'besides',
    'beyond', 'within', 'without',
    
    # Conjunctions
    'and', 'or', 'but', 'nor', 'so', 'yet',
    'if', 'then', 'else', 'when', 'where', 'why', 'how',
    'because', 'although', 'though', 'while', 'unless', 'until',
    'whether', 'as', 'than',
    
    # Auxiliary/Modal Verbs
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing', 'done',
    'will', 'would', 'shall', 'should',
    'can', 'could', 'may', 'might', 'must',
    
    # Common Verbs
    'get', 'got', 'getting',
    'make', 'made', 'making',
    'go', 'goes', 'went', 'going', 'gone',
    'come', 'came', 'coming',
    'take', 'took', 'taking', 'taken',
    'see', 'saw', 'seen', 'seeing',
    'know', 'knew', 'known', 'knowing',
    'think', 'thought', 'thinking',
    'say', 'said', 'saying',
    'give', 'gave', 'given', 'giving',
    
    # Adverbs
    'not', 'no', 'yes',
    'very', 'really', 'just', 'only', 'also', 'too',
    'now', 'then', 'here', 'there', 'where', 'when',
    'always', 'never', 'often', 'sometimes', 'usually',
    'again', 'ever', 'already', 'still', 'even',
    'well', 'back', 'away', 'almost', 'enough',
    
    # Quantifiers
    'all', 'any', 'both', 'each', 'every',
    'few', 'many', 'much', 'more', 'most', 'less', 'least',
    'some', 'several', 'such', 'other', 'another',
    'none', 'either', 'neither',
    
    # Others
    'own', 'same', 'different',
    'first', 'last', 'next',
    'new', 'old', 'good', 'bad',
    'big', 'small', 'long', 'short',
    'however', 'therefore', 'thus', 'hence',
    'etc', 'eg', 'ie',
    
    # Contractions (without apostrophe after tokenization)
    's', 't', 'd', 'll', 've', 're', 'm',
    'don', 'doesn', 'didn', 'won', 'wouldn', 'couldn', 'shouldn',
    'isn', 'aren', 'wasn', 'weren', 'hasn', 'haven', 'hadn'
}


# TOKENIZATION AND NORMALIZATION FUNCTION
def tokenize(text):
    text = text.lower()
    tokens = []
    current_word = ""
    
    for char in text:
        if char.isalpha():
            current_word += char
        elif char.isdigit():
            current_word += char
        else:
            if current_word:
                if len(current_word) > 1:
                    if current_word.isdigit():
                        # Only keep numbers with length > 2
                        if len(current_word) > 2:
                            tokens. append(current_word)
                    else:
                        # Not a pure number, keep it
                        tokens.append(current_word)
                current_word = ""
    
    # Handle last word
    if current_word:
        current_word = current_word.strip('-')
        if len(current_word) > 3:
            if current_word.isdigit():
                if len(current_word) > 3:
                    tokens.append(current_word)
            else:
                tokens.append(current_word)
    
    return tokens

# stop word removal function
def remove_stopwords(tokens):
    # Remove stopwords 
    tokensWithOutStopWords = []
    for token in tokens:
        if token not in STOPWORDS:  
            tokensWithOutStopWords.append(token)
    return tokensWithOutStopWords



# implemnted limitization using nltk stemmer can implent your own stemmer if want
# def stem(word):
#     """
#     Simple Porter-like Stemmer (Your own implementation)
#     Removes common English suffixes
#     """
#     # Rule 1: Remove 'ing' ending
#     if word. endswith('ing'):
#         if len(word) > 5:
#             # Check for doubled consonant: running -> run
#             if word[-4] == word[-5]:
#                 return word[:-4]
#             return word[:-3]
    
#     # Rule 2: Remove 'ed' ending
#     if word.endswith('ed'):
#         if len(word) > 4:
#             # doubled consonant: stopped -> stop
#             if word[-3] == word[-4]:
#                 return word[:-3]
#             return word[:-2]
    
#     # Rule 3: Remove 'ly' ending
#     if word.endswith('ly'):
#         if len(word) > 4:
#             return word[:-2]
    
#     # Rule 4: Remove 'es' ending
#     if word.endswith('ed') and len(word) > 4:
#          # Check for doubled consonant: stopped -> stop
#          if word[-3] == word[-4] and word[-3] not in 'aeiou':
#             return word[:-3]
#     # Otherwise just remove 'ed'
#     return word[:-2]
    
#     # Rule 5: Remove 's' ending (but not 'ss')
#     if word.endswith('s') and not word.endswith('ss'):
#         if len(word) > 3:
#             return word[:-1]
    
#     # Rule 6: Remove 'ment' ending
#     if word.endswith('ment'):
#         if len(word) > 6:
#             return word[:-4]
    
#     # Rule 7: Remove 'ness' ending
#     if word. endswith('ness'):
#         if len(word) > 6:
#             return word[:-4]
    
#     # Rule 8: Remove 'tion' ending
#     if word.endswith('tion'):
#         if len(word) > 5:
#             return word[:-4]
    
#     # Rule 9: Remove 'able' or 'ible' ending
#     if word.endswith('able') or word.endswith('ible'):
#         if len(word) > 6:
#             return word[:-4]
    
#     # Rule 10: Remove 'er' ending
#     if word.endswith('er'):
#         if len(word) > 4:
#             return word[:-2]
    
#     # Rule 11: Handle 'ies' -> 'y' (e.g., countries -> country)
#     if word.endswith('ies'):
#         if len(word) > 4:
#             return word[:-3] + 'y'
    
#     return word




def lemmatize(word):
    """Lemmatize a single word"""
    lemma = lemmatizer.lemmatize(word, pos='v')
    if lemma != word:
        return lemma
    return lemmatizer.lemmatize(word, pos='n')

def preprocessing(dictionary):
    processed_dict = {}
    
    for doc_id, text in dictionary.items():
        # Handle None or non-string values
        if not isinstance(text, str):
            processed_dict[doc_id] = []
            continue
        
        # Step 1: Tokenization (includes lowercasing)
        tokens = tokenize(text)
        
        # Step 2: Remove stopwords
        tokens = remove_stopwords(tokens)
        
        # Step 3: Lemmatize (NO extra loop needed!)
        lemmatized_tokens = [lemmatize(token) for token in tokens]
        
        # Store result
        processed_dict[doc_id] = lemmatized_tokens
    
    return processed_dict










