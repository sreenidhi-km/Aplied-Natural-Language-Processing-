import nltk

# Download necessary NLTK data (if not already downloaded)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')
try:
    nltk.data.find('corpora/maxent_ne_chunker')
except LookupError:
    nltk.download('maxent_ne_chunker')
try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words')
try:
    # This explicitly checks for punkt_tab as suggested by the error message.
    # NLTK's punkt tokenizer might use `punkt_tab` for certain language models.
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')
try:
    # Explicitly download the English-specific averaged perceptron tagger if it's missing.
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')


def process_text_with_nltk(text):
    print(f"Original Text:\n{text}\n")

    # 1. Tokenization
    # Word tokenization
    words = nltk.word_tokenize(text)
    print(f"1. Word Tokenization:\n{words}\n")

    # Sentence tokenization
    sentences = nltk.sent_tokenize(text)
    print(f"1. Sentence Tokenization:\n{sentences}\n")

    # 2. POS Tagging (Part-of-Speech Tagging)
    pos_tags = nltk.pos_tag(words)
    print(f"2. POS Tagging:\n{pos_tags}\n")

    # 3. Simple Parsing (Chunking)
    # We'll define a simple grammar for noun phrases (NP)
    grammar = r"""
        NP: {<DT|JJ|NN.*>+}
        VP: {<VB.*><NP|PP|CLAUSE>}
        PP: {<IN><NP>}
    """
    cp = nltk.RegexpParser(grammar)
    tree = cp.parse(pos_tags)
    print(f"3. Simple Parsing (Chunking Tree):\n")
    tree.pretty_print()
    # You can also draw the tree if you have tkinter installed
    # tree.draw()

# Example usage:
sample_text = "NLTK is a powerful library for natural language processing. It helps with tasks like tokenization and parsing."
process_text_with_nltk(sample_text)

another_sample_text = "The quick brown fox jumps over the lazy dog."
process_text_with_nltk(another_sample_text)