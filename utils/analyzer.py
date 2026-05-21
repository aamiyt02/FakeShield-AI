"""
utils/analyzer.py
=================
Core analysis engine for FakeShield AI.
Runs the full detection pipeline on a single review:
  - ML model prediction
  - Sentiment analysis (TextBlob)
  - Suspicion scoring
  - Rule-based AI explanation generation
  - Suspicious word detection
"""

import os
import re
import json
import joblib
import numpy as np
import pandas as pd
from textblob import TextBlob

# Local imports
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from preprocess import preprocess_text, get_raw_features

# ---- Model paths ----
MODEL_DIR   = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
MODELS_PATH = os.path.join(MODEL_DIR, 'all_models.pkl')
VECT_PATH   = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'feature_scaler.pkl')
METRICS_PATH= os.path.join(MODEL_DIR, 'metrics.json')


# ============================================================
# SUSPICIOUS WORD LISTS
# ============================================================

SUSPICIOUS_WORDS = {
    # Hype / exaggeration
    'amazing', 'incredible', 'fantastic', 'unbelievable', 'extraordinary',
    'phenomenal', 'outstanding', 'magnificent', 'spectacular', 'breathtaking',
    'mind-blowing', 'life-changing', 'game-changer', 'revolutionary',
    # Pushy / urgency
    'must buy', 'buy now', 'hurry', 'limited', 'don\'t hesitate', 'immediately',
    'highly recommend', 'do not hesitate',
    # Generic superlatives
    'best ever', 'best product', 'perfect', 'flawless', 'number one', 'top notch',
    'world class', 'excellent', 'superb', 'five stars', 'five star',
    # Emotional manipulation
    'changed my life', 'love love love', 'obsessed', 'cannot live without',
    'thank me later', 'you will not regret', 'worth every penny',
}

SPAM_PATTERNS = [
    r'\b(\w+)\s+\1\b',            # Repeated consecutive words
    r'[!]{3,}',                    # Triple+ exclamation marks
    r'[A-Z]{4,}',                  # Long ALL-CAPS strings
    r'\b(buy|get|order)\s+now\b',  # Buy/order now
    r'\bfive\s*stars?\b',          # "five stars"
]


# ============================================================
# MODEL LOADER
# ============================================================

_cached_artifacts = {}

def load_artifacts():
    """
    Load ML model artifacts from disk with caching.
    Returns (all_models, vectorizer, scaler, metrics_dict).
    """
    global _cached_artifacts
    if _cached_artifacts:
        return (
            _cached_artifacts['models'],
            _cached_artifacts['vectorizer'],
            _cached_artifacts['scaler'],
            _cached_artifacts['metrics'],
        )

    try:
        all_models = joblib.load(MODELS_PATH)
        vectorizer = joblib.load(VECT_PATH)
        scaler     = joblib.load(SCALER_PATH)
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

        _cached_artifacts = {
            'models': all_models,
            'vectorizer': vectorizer,
            'scaler': scaler,
            'metrics': metrics,
        }
        return all_models, vectorizer, scaler, metrics

    except FileNotFoundError:
        return None, None, None, None


# ============================================================
# SENTIMENT ANALYSIS
# ============================================================

def analyze_sentiment(text: str) -> dict:
    """
    Compute TextBlob sentiment (polarity + subjectivity).

    Returns:
        dict with keys: polarity, subjectivity, label, emoji
    """
    blob = TextBlob(text)
    polarity     = round(blob.sentiment.polarity, 4)
    subjectivity = round(blob.sentiment.subjectivity, 4)

    if polarity > 0.2:
        label = 'Positive'
        emoji = '😊'
    elif polarity < -0.2:
        label = 'Negative'
        emoji = '😞'
    else:
        label = 'Neutral'
        emoji = '😐'

    return {
        'polarity':     polarity,
        'subjectivity': subjectivity,
        'label':        label,
        'emoji':        emoji,
    }


# ============================================================
# SUSPICIOUS WORD DETECTOR
# ============================================================

def find_suspicious_words(text: str) -> list:
    """
    Return list of suspicious words/phrases found in the review.
    """
    found = []
    text_lower = text.lower()

    for word in SUSPICIOUS_WORDS:
        if word in text_lower:
            found.append(word)

    # Also match spam regex patterns
    for pattern in SPAM_PATTERNS:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            found.extend([str(m) for m in matches if m])

    return list(set(found))


def highlight_suspicious_text(text: str, suspicious_words: list) -> str:
    """
    Wrap suspicious words in HTML span tags for red highlighting.
    """
    highlighted = text
    for word in suspicious_words:
        if len(word) > 2:  # Skip very short matches
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            highlighted = pattern.sub(
                f'<span class="highlight-word">{word}</span>', highlighted
            )
    return highlighted


# ============================================================
# SUSPICION SCORE CALCULATOR
# ============================================================

def compute_suspicion_score(raw_features: dict, sentiment: dict,
                             suspicious_words: list, ml_prob: float) -> int:
    """
    Compute an overall suspicion score from 0 (authentic) to 100 (fake).
    Combines rule-based signals with the ML model probability.

    Args:
        raw_features:    Dict from get_raw_features()
        sentiment:       Dict from analyze_sentiment()
        suspicious_words: List from find_suspicious_words()
        ml_prob:         Model probability of label='fake' (0–1)

    Returns:
        score: Integer in [0, 100]
    """
    score = 0.0

    # ---- ML model contribution (40% weight) ----
    score += ml_prob * 40

    # ---- Suspicious words (up to 20 points) ----
    word_score = min(len(suspicious_words) * 3, 20)
    score += word_score

    # ---- Uppercase ratio (up to 10 points) ----
    score += min(raw_features.get('uppercase_ratio', 0) * 100, 10)

    # ---- Exclamation marks (up to 10 points) ----
    score += min(raw_features.get('exclamation_count', 0) * 2, 10)

    # ---- Promotional phrases (up to 10 points) ----
    score += min(raw_features.get('promo_count', 0) * 3, 10)

    # ---- Subjectivity penalty (up to 10 points) ----
    score += sentiment.get('subjectivity', 0) * 10

    # ---- Repeated words (up to 5 points) ----
    score += min(raw_features.get('repeated_words', 0) * 2, 5)

    # ---- Very short review (lacks detail) ----
    if raw_features.get('word_count', 100) < 10:
        score += 5

    # ---- Clamp to [0, 100] ----
    return int(min(max(score, 0), 100))


def score_to_authenticity(suspicion_score: int) -> int:
    """Convert suspicion score to authenticity score (inverted)."""
    return 100 - suspicion_score


# ============================================================
# RULE-BASED AI EXPLANATION ENGINE
# ============================================================

def generate_explanation(prediction: str, suspicion_score: int,
                          raw_features: dict, sentiment: dict,
                          suspicious_words: list) -> str:
    """
    Generate a human-readable AI-style explanation for the prediction.
    Completely rule-based — no paid API needed.

    Returns:
        Multi-sentence explanation string.
    """
    parts = []

    # ---- Opening statement based on prediction ----
    if prediction == 'fake':
        parts.append(
            "⚠️ This review exhibits multiple strong indicators of being artificially generated or incentivized."
        )
    elif prediction == 'real':
        parts.append(
            "✅ This review demonstrates characteristics consistent with genuine customer feedback."
        )
    else:  # suspicious
        parts.append(
            "🔍 This review shows some characteristics of authentic feedback but raises several red flags worth noting."
        )

    # ---- Sentiment analysis ----
    pol = sentiment.get('polarity', 0)
    sub = sentiment.get('subjectivity', 0)

    if pol > 0.7:
        parts.append(
            "The language is overwhelmingly positive with extremely high emotional intensity, "
            "which is statistically uncommon in genuine consumer reviews."
        )
    elif pol < -0.3:
        parts.append(
            "The review contains notably negative language, which could indicate a competitor review "
            "or a genuine but frustrated customer."
        )

    if sub > 0.8:
        parts.append(
            "The writing is highly subjective, relying almost entirely on personal opinions "
            "without referencing specific product features or use-case experiences."
        )
    elif sub < 0.3:
        parts.append(
            "The text maintains an objective, balanced tone, which is a positive authenticity signal."
        )

    # ---- Uppercase and exclamation usage ----
    up_ratio = raw_features.get('uppercase_ratio', 0)
    exc_count = raw_features.get('exclamation_count', 0)

    if up_ratio > 0.15:
        parts.append(
            f"Excessive use of capital letters ({round(up_ratio*100, 1)}% uppercase) is a common pattern "
            "in spam reviews designed to grab attention."
        )

    if exc_count > 3:
        parts.append(
            f"The review contains {exc_count} exclamation marks, indicating artificial emotional amplification "
            "that is atypical of organic user reviews."
        )

    # ---- Promotional language ----
    promo = raw_features.get('promo_count', 0)
    if promo > 0:
        parts.append(
            f"Detected {promo} promotional phrase(s) such as 'must buy', 'highly recommend', or 'best ever' — "
            "language frequently associated with sponsored or incentivized reviews."
        )

    # ---- Suspicious words ----
    if len(suspicious_words) > 3:
        examples = ', '.join(f'"{w}"' for w in suspicious_words[:4])
        parts.append(
            f"High density of superlative and emotionally loaded terms including {examples}, "
            "which is a hallmark of fabricated reviews."
        )

    # ---- Review length ----
    word_count = raw_features.get('word_count', 0)
    if word_count < 15:
        parts.append(
            "The review is unusually brief, providing insufficient product-specific detail — "
            "a pattern common in bulk fake reviews."
        )
    elif word_count > 200:
        parts.append(
            "The review is detailed and lengthy, which somewhat supports authenticity "
            "as genuine customers often share comprehensive experiences."
        )

    # ---- Repeated words ----
    rep = raw_features.get('repeated_words', 0)
    if rep > 2:
        parts.append(
            "Repetitive word usage detected, which may indicate automated content generation "
            "or a low-effort templated review."
        )

    # ---- Unique word ratio ----
    uwr = raw_features.get('unique_word_ratio', 1.0)
    if uwr < 0.5:
        parts.append(
            "Low vocabulary diversity suggests the review may follow a repeated template "
            "rather than a personal, authentic account."
        )
    elif uwr > 0.85:
        parts.append(
            "High vocabulary diversity suggests natural, original writing rather than templated content."
        )

    # ---- Closing sentence ----
    if suspicion_score >= 70:
        parts.append(
            f"Overall suspicion score: {suspicion_score}/100. "
            "Exercise caution when relying on this review for purchasing decisions."
        )
    elif suspicion_score >= 40:
        parts.append(
            f"Overall suspicion score: {suspicion_score}/100. "
            "While some concerns exist, the review is not definitively fake."
        )
    else:
        parts.append(
            f"Overall suspicion score: {suspicion_score}/100. "
            "This review appears to be a credible, trustworthy account."
        )

    return " ".join(parts)


# ============================================================
# MAIN ANALYSIS FUNCTION
# ============================================================

def analyze_review(text: str, selected_model: str = None) -> dict:
    """
    Run the complete FakeShield AI analysis pipeline on a single review.

    Args:
        text:           Raw review text from user input.
        selected_model: Name of the model to use (None = best).

    Returns:
        result dict with all analysis outputs.
    """
    # ---- Load artifacts ----
    all_models, vectorizer, scaler, metrics = load_artifacts()

    if all_models is None:
        # Models not trained yet — use heuristic-only mode
        return _heuristic_only_analysis(text)

    # ---- Determine which model to use ----
    best_model_name = metrics.get('best_model', 'Logistic Regression')
    model_name = selected_model if selected_model in all_models else best_model_name
    model = all_models[model_name]

    # ---- Preprocess ----
    processed = preprocess_text(text)
    raw_feats  = get_raw_features(text)

    # ---- Build feature vector ----
    import scipy.sparse as sp
    X_tfidf     = vectorizer.transform([processed])
    X_hand      = np.array([list(raw_feats.values())], dtype=float)
    X_hand_sc   = scaler.transform(X_hand)
    X_combined  = sp.hstack([X_tfidf, sp.csr_matrix(X_hand_sc)])

    # ---- Predict ----
    prediction_raw = model.predict(X_combined)[0]   # 'fake' or 'real'
    try:
        prob_arr = model.predict_proba(X_combined)[0]
        classes  = list(model.classes_)
        fake_idx = classes.index('fake')
        fake_prob = float(prob_arr[fake_idx])
    except Exception:
        fake_prob = 1.0 if prediction_raw == 'fake' else 0.0

    # ---- Sentiment ----
    sentiment = analyze_sentiment(text)

    # ---- Suspicious words ----
    suspicious_words = find_suspicious_words(text)

    # ---- Suspicion score ----
    suspicion_score = compute_suspicion_score(
        raw_feats, sentiment, suspicious_words, fake_prob
    )
    authenticity_score = score_to_authenticity(suspicion_score)

    # ---- Final label (allow suspicious zone) ----
    if 35 <= suspicion_score <= 65:
        final_label = 'suspicious'
    else:
        final_label = prediction_raw  # 'fake' or 'real'

    # ---- Confidence ----
    confidence = round(fake_prob * 100 if final_label == 'fake' else (1 - fake_prob) * 100, 1)

    # ---- Highlighted text ----
    highlighted = highlight_suspicious_text(text, suspicious_words)

    # ---- Explanation ----
    explanation = generate_explanation(
        final_label, suspicion_score, raw_feats, sentiment, suspicious_words
    )

    return {
        'prediction':        final_label,
        'raw_prediction':    prediction_raw,
        'fake_probability':  round(fake_prob * 100, 1),
        'confidence':        confidence,
        'suspicion_score':   suspicion_score,
        'authenticity_score': authenticity_score,
        'sentiment':         sentiment,
        'suspicious_words':  suspicious_words,
        'highlighted_text':  highlighted,
        'explanation':       explanation,
        'raw_features':      raw_feats,
        'model_used':        model_name,
        'processed_text':    processed,
    }


def _heuristic_only_analysis(text: str) -> dict:
    """
    Fallback analysis when ML models are not yet trained.
    Uses only rule-based heuristics.
    """
    raw_feats = get_raw_features(text)
    sentiment = analyze_sentiment(text)
    suspicious_words = find_suspicious_words(text)

    # Heuristic fake probability
    fake_prob = 0.0
    fake_prob += raw_feats.get('uppercase_ratio', 0) * 0.3
    fake_prob += min(raw_feats.get('exclamation_count', 0) / 10, 0.2)
    fake_prob += min(raw_feats.get('promo_count', 0) / 5, 0.3)
    fake_prob += min(len(suspicious_words) / 10, 0.2)
    fake_prob = min(fake_prob, 1.0)

    suspicion_score = compute_suspicion_score(
        raw_feats, sentiment, suspicious_words, fake_prob
    )
    authenticity_score = score_to_authenticity(suspicion_score)

    if suspicion_score >= 65:
        final_label = 'fake'
    elif suspicion_score <= 35:
        final_label = 'real'
    else:
        final_label = 'suspicious'

    highlighted = highlight_suspicious_text(text, suspicious_words)
    explanation = generate_explanation(
        final_label, suspicion_score, raw_feats, sentiment, suspicious_words
    )

    return {
        'prediction':         final_label,
        'raw_prediction':     final_label,
        'fake_probability':   round(fake_prob * 100, 1),
        'confidence':         round(abs(fake_prob - 0.5) * 200, 1),
        'suspicion_score':    suspicion_score,
        'authenticity_score': authenticity_score,
        'sentiment':          sentiment,
        'suspicious_words':   suspicious_words,
        'highlighted_text':   highlighted,
        'explanation':        explanation,
        'raw_features':       raw_feats,
        'model_used':         'Heuristic (train model for ML)',
        'processed_text':     preprocess_text(text),
    }
