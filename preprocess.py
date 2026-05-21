"""
preprocess.py
=============
Text preprocessing pipeline for FakeShield AI.
Handles lowercasing, punctuation removal, stopword removal,
tokenization, and stemming using NLTK.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ---- Download required NLTK data ----
def download_nltk_data():
    """Download NLTK corpora if not already downloaded."""
    packages = ['punkt', 'stopwords', 'averaged_perceptron_tagger', 'punkt_tab']
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()

# Initialize stemmer
stemmer = PorterStemmer()

# Load English stopwords
try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)


def remove_punctuation(text: str) -> str:
    """Remove punctuation characters, keeping spaces."""
    translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
    return text.translate(translator)


def remove_numbers(text: str) -> str:
    """Remove standalone numbers from text."""
    return re.sub(r'\b\d+\b', '', text)


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines to a single space."""
    return re.sub(r'\s+', ' ', text).strip()


def tokenize(text: str) -> list:
    """Tokenize text into words using NLTK."""
    try:
        return word_tokenize(text)
    except Exception:
        # Fallback: simple split
        return text.split()


def remove_stopwords(tokens: list) -> list:
    """Remove English stopwords from token list."""
    return [token for token in tokens if token not in STOP_WORDS]


def stem_tokens(tokens: list) -> list:
    """Apply Porter stemming to each token."""
    return [stemmer.stem(token) for token in tokens]


def preprocess_text(text: str, stem: bool = True) -> str:
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Remove URLs
    3. Remove punctuation
    4. Remove numbers
    5. Tokenize
    6. Remove stopwords
    7. Stem (optional)
    8. Rejoin to string

    Args:
        text: Raw input review string.
        stem: Whether to apply stemming.

    Returns:
        Cleaned, preprocessed string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove URLs
    text = remove_urls(text)

    # Step 3: Remove punctuation
    text = remove_punctuation(text)

    # Step 4: Remove numbers
    text = remove_numbers(text)

    # Step 5: Remove extra whitespace
    text = remove_extra_whitespace(text)

    # Step 6: Tokenize
    tokens = tokenize(text)

    # Step 7: Remove stopwords
    tokens = remove_stopwords(tokens)

    # Step 8: Stem
    if stem:
        tokens = stem_tokens(tokens)

    # Step 9: Rejoin
    return ' '.join(tokens)


def get_raw_features(text: str) -> dict:
    """
    Extract handcrafted features from raw (unprocessed) text.
    These help capture stylistic signals of fake reviews.

    Args:
        text: Raw input review string.

    Returns:
        Dictionary of numeric feature values.
    """
    if not isinstance(text, str):
        text = ""

    # Total character length
    char_len = len(text)

    # Word count
    words = text.split()
    word_count = len(words)

    # Uppercase letter ratio
    upper_count = sum(1 for c in text if c.isupper())
    uppercase_ratio = upper_count / max(char_len, 1)

    # Exclamation and question mark counts
    exclamation_count = text.count('!')
    question_count = text.count('?')

    # Count repeated words (sign of bot behavior)
    word_freq = {}
    for w in words:
        word_freq[w.lower()] = word_freq.get(w.lower(), 0) + 1
    repeated_words = sum(1 for cnt in word_freq.values() if cnt > 2)

    # Promotional phrases commonly used in fake reviews
    promo_phrases = [
        'best product', 'highly recommend', 'must buy', 'amazing product',
        'five stars', '5 stars', 'love this', 'fantastic', 'excellent quality',
        'worth every penny', 'great value', 'perfect product', 'absolutely love',
        'changed my life', 'do not hesitate', 'buy now', 'hurry up', 'best ever',
        'number one', 'top notch', 'world class', 'game changer', 'life changing'
    ]
    text_lower = text.lower()
    promo_count = sum(1 for phrase in promo_phrases if phrase in text_lower)

    # ALL-CAPS words (shouting)
    all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 2)

    # Average word length
    avg_word_len = sum(len(w) for w in words) / max(word_count, 1)

    # Sentence count (split on . ? !)
    sentences = re.split(r'[.!?]+', text)
    sentence_count = max(len([s for s in sentences if s.strip()]), 1)

    # Unique word ratio (vocabulary richness)
    unique_words = len(set(w.lower() for w in words))
    unique_word_ratio = unique_words / max(word_count, 1)

    return {
        'char_len': char_len,
        'word_count': word_count,
        'uppercase_ratio': round(uppercase_ratio, 4),
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'repeated_words': repeated_words,
        'promo_count': promo_count,
        'all_caps_words': all_caps_words,
        'avg_word_len': round(avg_word_len, 4),
        'sentence_count': sentence_count,
        'unique_word_ratio': round(unique_word_ratio, 4),
    }
