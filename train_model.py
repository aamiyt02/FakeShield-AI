"""
train_model.py
==============
Machine Learning training pipeline for FakeShield AI.

This script:
1. Generates a synthetic training dataset (when no Kaggle dataset is available)
2. Preprocesses reviews
3. Extracts TF-IDF features + handcrafted features
4. Trains Logistic Regression, Random Forest, and Naive Bayes
5. Evaluates all models
6. Saves the best model using joblib

Run this script once before launching the app:
    python train_model.py
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
import scipy.sparse as sp

warnings.filterwarnings('ignore')

# ---- Import local module ----
from preprocess import preprocess_text, get_raw_features

# ---- Paths ----
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
DATA_DIR  = os.path.join(os.path.dirname(__file__), 'data')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# ============================================================
# 1. SYNTHETIC DATASET GENERATION
# ============================================================

def generate_synthetic_dataset() -> pd.DataFrame:
    """
    Create a balanced synthetic dataset of fake and real reviews.
    Used when no external CSV dataset is provided.
    """
    fake_reviews = [
        "BEST PRODUCT EVER!!! I absolutely love this!!! BUY NOW!!! Five stars!!!",
        "Amazing amazing amazing! This changed my life completely! Highly recommend to everyone!",
        "WOW this is incredible! Best purchase I have ever made in my entire life!",
        "Perfect product! World class quality! Game changer! Must buy immediately!",
        "This product is absolutely fantastic! 10/10 would buy again! Life changing!",
        "Best thing ever invented!! I love love love this product so much!!!",
        "INCREDIBLE VALUE FOR MONEY!! Do not hesitate to buy this right now!!",
        "Five stars!! Perfect!! Amazing!! Excellent!! Best ever!! Buy it now!!",
        "This is the best product on the market, period. Number one choice forever!",
        "Wow wow wow! Cannot believe how great this is! Everyone must buy this today!",
        "Absolutely love this product! Highly recommend! Five stars! Must buy!",
        "Game changer! Life changing product! Top notch quality! Excellent! Perfect!",
        "Best seller! Amazing quality! Highly recommend to all my friends and family!",
        "I bought this for my family and they all love it! Best decision ever!",
        "Outstanding product! Exceptional quality! Five stars all the way! Perfect!",
        "This product exceeded ALL my expectations!! Buy now! You will NOT regret it!",
        "100% recommend! Best product! Amazing! Fantastic! World class! Five stars!",
        "AMAZING PRODUCT MUST BUY!!! Perfect in every way!!! Changed my life!!!",
        "Great product great quality great price great everything! Highly recommend!",
        "The best purchase I've ever made! Five stars! Amazing! Perfect! Love it!",
        "Cannot believe how great this product is! Buy it now! You'll thank me later!",
        "Exceptional! Outstanding! Magnificent! Perfect! Buy this product immediately!",
        "This product is a miracle!! Changed everything!! Best ever!! Five stars!!!",
        "I am so happy with this purchase! Best product ever! Highly recommend!!!",
        "Absolutely perfect product! Love everything about it! Must buy right now!",
        "FIVE STARS!! Amazing purchase!! Everyone needs this!! Best product ever!!",
        "Highly recommend! Great quality! Great value! Great product! Buy now!",
        "This is revolutionary! Best thing I've ever bought! Amazing! Life changing!",
        "Superb product! Excellent quality! Worth every single penny! Perfect pick!",
        "Outstanding quality and value! Highly recommend to everyone! Best product!",
        "DO NOT buy this product without reading this review! It is the BEST EVER!!",
        "Incredible product! I cannot live without it now! Buy it! You won't regret!",
        "Perfect!! Amazing!! Fantastic!! Excellent!! Best purchase of my lifetime!!",
        "Best product on Amazon! Top rated for good reason! Five stars without doubt!",
        "I recommended this to all my friends and they all love it too! Fantastic buy!",
        "Simply the BEST product available anywhere! Top quality! Buy immediately!",
        "This product is a must-have! Game changer! Amazing value! Highly recommend!",
        "Wow! Just wow! This is so amazing! Buy it now before it sells out! Perfect!",
        "I am obsessed with this product!! Cannot stop recommending it!! Love love love!",
        "BEST BUY EVER!!! Five stars!!! Absolutely perfect in every single way!!!",
    ]

    real_reviews = [
        "I've been using this for 3 weeks. The battery life is decent but not as advertised. Overall okay for the price.",
        "Ordered this blender for smoothies. It works well for soft fruits but struggles with ice. The lid is a bit loose.",
        "The headphones sound quality is good for casual listening. The ear cushions are comfortable. The cable feels flimsy.",
        "Decent product overall. Took about 2 weeks to arrive which was longer than expected. Packaging was fine.",
        "I bought this for my daughter's birthday. She likes it but the colors look slightly different from the pictures.",
        "Good value for money. The build quality is acceptable. Had a minor issue with the packaging but product was fine.",
        "Works as described. Nothing special but does the job. Assembly was straightforward with the instructions provided.",
        "I've had this for a month now. It functions correctly but the design isn't as premium as I expected.",
        "Received this on time. Quality seems okay. I'll update this review after using it longer term.",
        "The product does what it says. Instructions were clear. Took about 15 minutes to set up properly.",
        "I was a bit skeptical at first but it works reasonably well. Some minor quibbles with the finish quality.",
        "Good product for the price point. Nothing extraordinary but delivers on the basic promise.",
        "Used this three times already. Works well for my needs. The manual could be clearer though.",
        "Reasonable quality. The material feels a bit cheap but the functionality is fine for occasional use.",
        "Shipping was quick. Product matches description. I've had no issues in the first two weeks of use.",
        "Solid product. Not the best I've tried but certainly not the worst. Adequate for everyday use.",
        "Had a small defect on arrival but the seller replaced it quickly. Product itself works as expected.",
        "Been using daily for a week. Seems durable. A few minor design choices I'd do differently but overall good.",
        "Does what it claims. Build quality is average. The color was slightly different from the website photo.",
        "Functional product. Easy to set up. The only downside is it can get a bit loud under heavy use.",
        "The product arrived on time and matches the description. Happy with the purchase for the price paid.",
        "Works fine for basic tasks. I wish the battery lasted longer but it charges quickly at least.",
        "Good starter product. Not for heavy use but serves my occasional needs well enough.",
        "Quality is acceptable. Read the instructions before using as it isn't immediately obvious how it works.",
        "Arrived faster than expected. The size is a little smaller than I expected from the photos.",
        "Does the job without any fuss. Would be nice if it came in more color options.",
        "Seems well made for the price. Time will tell how durable it is but initial impressions are positive.",
        "Ordinary product at a fair price. Does what's needed. No major complaints so far.",
        "Took a few minutes to figure out but once you do it's simple to use. Reasonable quality overall.",
        "Product is consistent with the listing. Minor wear during shipping but nothing that affects use.",
        "Works well enough for my needs. The grip could be better but it's functional for the price.",
        "Haven't experienced any issues after two weeks. Seems reliable. The manual included all necessary info.",
        "Decent choice if you're on a budget. Higher price options probably offer better quality but this works.",
        "The fit and finish aren't perfect but the core functionality is solid. Good budget option.",
        "I bought this to replace my old one. It does the same job. Marginally better in some respects.",
        "Gets the job done. The design is a bit clunky but practically it works just fine for me.",
        "Works as described in the listing. Would have given 5 stars but the instruction sheet was confusing.",
        "Exactly what I needed. Simple to use. Good for the intended purpose without any unnecessary complexity.",
        "Solid performer for the price. The quality is what you'd expect in this price range. No surprises.",
        "Arrived well packaged. No damage in transit. Product does what the description says. Satisfied.",
    ]

    # Create a balanced dataframe
    data = (
        [{'review': r, 'label': 'fake'} for r in fake_reviews] +
        [{'review': r, 'label': 'real'} for r in real_reviews]
    )

    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ============================================================
# 2. FEATURE EXTRACTION
# ============================================================

def build_feature_matrix(df: pd.DataFrame, vectorizer: TfidfVectorizer = None,
                          scaler: MinMaxScaler = None, fit: bool = True):
    """
    Combine TF-IDF features with handcrafted numeric features.

    Args:
        df: DataFrame with 'review' and 'processed_review' columns.
        vectorizer: Pre-fitted TF-IDF vectorizer (None if fit=True).
        scaler: Pre-fitted MinMaxScaler (None if fit=True).
        fit: Whether to fit the vectorizer and scaler on this data.

    Returns:
        X_combined: Sparse feature matrix (TF-IDF + handcrafted).
        vectorizer: (Possibly newly fitted) vectorizer.
        scaler: (Possibly newly fitted) scaler.
    """
    # ---- TF-IDF features ----
    if fit:
        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),   # Unigrams + bigrams
            min_df=1,
            max_df=0.95,
            sublinear_tf=True     # Apply log normalization
        )
        X_tfidf = vectorizer.fit_transform(df['processed_review'].fillna(''))
    else:
        X_tfidf = vectorizer.transform(df['processed_review'].fillna(''))

    # ---- Handcrafted numeric features ----
    feature_rows = []
    for _, row in df.iterrows():
        feats = get_raw_features(row['review'])
        feature_rows.append(list(feats.values()))

    X_handcrafted = np.array(feature_rows, dtype=float)

    # ---- Scale handcrafted features to [0, 1] ----
    if fit:
        scaler = MinMaxScaler()
        X_handcrafted_scaled = scaler.fit_transform(X_handcrafted)
    else:
        X_handcrafted_scaled = scaler.transform(X_handcrafted)

    # ---- Combine TF-IDF with handcrafted ----
    X_combined = sp.hstack([X_tfidf, sp.csr_matrix(X_handcrafted_scaled)])

    return X_combined, vectorizer, scaler


# ============================================================
# 3. MODEL TRAINING & EVALUATION
# ============================================================

def train_and_evaluate(X_train, X_test, y_train, y_test) -> dict:
    """
    Train three classifiers and evaluate each on the test set.

    Returns:
        results: dict mapping model_name -> {model, metrics_dict}
    """
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, C=1.0, class_weight='balanced', random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=10,
            class_weight='balanced', random_state=42, n_jobs=-1
        ),
        'Naive Bayes': MultinomialNB(alpha=0.5),
    }

    results = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Handle sparse arrays for Naive Bayes
        X_test_dense = X_test.toarray() if hasattr(X_test, 'toarray') else X_test

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label='fake', zero_division=0)
        rec  = recall_score(y_test, y_pred, pos_label='fake', zero_division=0)
        f1   = f1_score(y_test, y_pred, pos_label='fake', zero_division=0)
        cm   = confusion_matrix(y_test, y_pred, labels=['fake', 'real']).tolist()
        rep  = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        results[name] = {
            'model': model,
            'metrics': {
                'accuracy': round(acc, 4),
                'precision': round(prec, 4),
                'recall': round(rec, 4),
                'f1_score': round(f1, 4),
                'confusion_matrix': cm,
                'report': rep,
            }
        }

        print(f"    Accuracy={acc:.3f}  F1={f1:.3f}")

    return results


# ============================================================
# 4. MAIN TRAINING PIPELINE
# ============================================================

def run_training_pipeline(csv_path: str = None):
    """
    Full training pipeline:
    1. Load or generate dataset
    2. Preprocess
    3. Feature extraction
    4. Train all models
    5. Pick best model by F1
    6. Save artifacts

    Args:
        csv_path: Optional path to a user-provided CSV (columns: review, label).
    """
    print("=" * 60)
    print("  FakeShield AI - Model Training Pipeline")
    print("=" * 60)

    # ---- Load Dataset ----
    if csv_path and os.path.exists(csv_path):
        print(f"\n[1/5] Loading dataset from: {csv_path}")
        df = pd.read_csv(csv_path)

        # Normalise column names (strip whitespace, lowercase)
        df.columns = [c.lower().strip() for c in df.columns]

        # ---- Auto-detect review column ----
        # Supports: 'review', 'text', 'text_', 'review_text', 'content'
        review_col = None
        for candidate in ['review', 'text_', 'text', 'review_text', 'content']:
            if candidate in df.columns:
                review_col = candidate
                break
        if review_col is None:
            raise ValueError(
                f"Could not find review column. Found columns: {list(df.columns)}\n"
                "Rename your review column to 'review' or 'text'."
            )
        if review_col != 'review':
            df.rename(columns={review_col: 'review'}, inplace=True)
            print(f"       Mapped column '{review_col}' -> 'review'")

        # ---- Auto-detect and normalise label column ----
        if 'label' not in df.columns:
            raise ValueError(f"No 'label' column found. Columns: {list(df.columns)}")

        # Map known label variants to 'fake' / 'real'
        LABEL_MAP = {
            # This dataset uses CG (Computer Generated) = fake, OR (Original) = real
            'cg': 'fake',
            'or': 'real',
            # Standard variants
            'fake': 'fake',
            'real': 'real',
            '1': 'fake',
            '0': 'real',
            'yes': 'fake',
            'no': 'real',
        }
        df['label'] = df['label'].astype(str).str.lower().str.strip().map(LABEL_MAP)
        n_before = len(df)
        df = df.dropna(subset=['label', 'review'])
        df = df[df['label'].isin(['fake', 'real'])]
        n_after = len(df)
        if n_before != n_after:
            print(f"       Dropped {n_before - n_after} rows with unknown labels.")

    else:
        print("\n[1/5] No external dataset found — using synthetic data.")
        df = generate_synthetic_dataset()

    # Save dataset for dashboard use
    dataset_path = os.path.join(DATA_DIR, 'training_data.csv')
    df.to_csv(dataset_path, index=False)
    print(f"       Dataset saved -> {dataset_path}  ({len(df)} samples)")

    # ---- Preprocess ----
    print("\n[2/5] Preprocessing reviews...")
    df['processed_review'] = df['review'].apply(preprocess_text)

    # ---- Features ----
    print("\n[3/5] Extracting features (TF-IDF + handcrafted)...")
    X, vectorizer, scaler = build_feature_matrix(df, fit=True)
    y = df['label'].to_numpy()  # Convert to numpy for sklearn compatibility (pandas 3.0+)
    print(f"       Feature matrix shape: {X.shape}")

    # ---- Train/Test Split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"       Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ---- Train Models ----
    print("\n[4/5] Training models...")
    results = train_and_evaluate(X_train, X_test, y_train, y_test)

    # ---- Pick Best Model ----
    best_name = max(results, key=lambda n: results[n]['metrics']['f1_score'])
    best_result = results[best_name]
    print(f"\n  [OK] Best model: {best_name} (F1={best_result['metrics']['f1_score']:.3f})")

    # ---- Save Artifacts ----
    print("\n[5/5] Saving artifacts...")

    # Save all models
    all_models = {name: res['model'] for name, res in results.items()}
    joblib.dump(all_models,   os.path.join(MODEL_DIR, 'all_models.pkl'))
    joblib.dump(vectorizer,   os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
    joblib.dump(scaler,       os.path.join(MODEL_DIR, 'feature_scaler.pkl'))

    # Save best model name and all metrics as JSON
    metrics_payload = {
        'best_model': best_name,
        'models': {name: res['metrics'] for name, res in results.items()},
    }
    metrics_path = os.path.join(MODEL_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"       Models    -> {MODEL_DIR}/all_models.pkl")
    print(f"       Vectorizer -> {MODEL_DIR}/tfidf_vectorizer.pkl")
    print(f"       Scaler    -> {MODEL_DIR}/feature_scaler.pkl")
    print(f"       Metrics   -> {metrics_path}")

    print("\n" + "=" * 60)
    print("  Training complete! Run `streamlit run app.py` to start.")
    print("=" * 60)

    return results, vectorizer, scaler, best_name


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_training_pipeline(csv_path)
