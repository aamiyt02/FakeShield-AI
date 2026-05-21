"""
pages/3_🧠_Model_Insights.py
=============================
Explains how the ML pipeline works and shows evaluation metrics.
"""

import streamlit as st
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.charts import create_confusion_matrix
from utils.analyzer import load_artifacts

# ---- Load CSS ----
def load_css():
    css_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'style.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

st.set_page_config(
    page_title='Model Insights | FakeShield AI',
    page_icon='🧠',
    layout='wide',
)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('## 🧠 Model Insights')
    st.markdown('---')
    st.markdown(
        'This page explains the FakeShield AI machine learning '
        'pipeline and shows the performance metrics of each trained model.'
    )
    st.markdown('---')
    show_pipeline = st.checkbox('Show Pipeline Steps', value=True)
    show_metrics  = st.checkbox('Show Model Metrics',  value=True)

# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    '<h1 class="section-header">🧠 Model Insights</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:rgba(224,224,224,0.7);">Understand how FakeShield AI works under the hood.</p>',
    unsafe_allow_html=True,
)

# ============================================================
# PIPELINE EXPLANATION
# ============================================================

if show_pipeline:
    st.markdown('---')
    st.markdown(
        '<h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.2rem;">⚙️ NLP & ML Pipeline</h2>',
        unsafe_allow_html=True,
    )

    pipeline_steps = [
        ('1️⃣', 'Text Input',
         'The raw review text is received. No preprocessing is applied at this stage.'),
        ('2️⃣', 'Preprocessing',
         'The text is lowercased, URLs removed, punctuation stripped, numbers removed, '
         'and extra whitespace collapsed. NLTK is used for tokenization and stopword removal. '
         'Porter stemming reduces words to their root forms.'),
        ('3️⃣', 'Feature Engineering',
         'Two types of features are extracted:\n'
         '• **TF-IDF features** (up to 5,000 unigrams + bigrams) capture vocabulary patterns.\n'
         '• **Handcrafted features** capture stylistic signals: uppercase ratio, '
         'exclamation count, promotional phrase count, repeated words, etc.'),
        ('4️⃣', 'Model Training',
         'Three classifiers are trained: Logistic Regression (default), Random Forest, '
         'and Naive Bayes. The best-performing model by F1 score is selected automatically.'),
        ('5️⃣', 'Prediction & Scoring',
         'The model outputs a fake/real probability. This is combined with rule-based '
         'heuristic signals to produce the final suspicion score (0–100).'),
        ('6️⃣', 'Explanation Generation',
         'A rule-based engine generates a human-readable explanation based on the '
         'features detected in the review. No paid LLM API is used.'),
    ]

    for icon, title, desc in pipeline_steps:
        st.markdown(
            f'''<div class="glass-card" style="margin-bottom:10px;">
                <div style="display:flex; gap:16px; align-items:flex-start;">
                    <span style="font-size:1.8rem;">{icon}</span>
                    <div>
                        <p style="color:#00d4ff; font-weight:600; margin:0 0 6px;">{title}</p>
                        <p style="color:rgba(224,224,224,0.8); margin:0; line-height:1.6; font-size:0.95rem;">{desc}</p>
                    </div>
                </div>
            </div>''',
            unsafe_allow_html=True,
        )

# ============================================================
# MODEL METRICS
# ============================================================

if show_metrics:
    st.markdown('---')
    st.markdown(
        '<h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.2rem;">📈 Model Performance Metrics</h2>',
        unsafe_allow_html=True,
    )

    _, _, _, metrics = load_artifacts()

    if metrics is None:
        st.info(
            '⚠️ Model has not been trained yet.\n\n'
            'Run `python train_model.py` in your terminal to train the models first.'
        )
    else:
        best_model = metrics.get('best_model', '')
        models_data = metrics.get('models', {})

        # ---- Best model badge ----
        st.markdown(
            f'<div style="text-align:center; margin-bottom:20px;">'
            f'<span class="badge-real">⭐ Best Model: {best_model}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ---- Model comparison table ----
        rows = []
        for name, m in models_data.items():
            rows.append({
                'Model': ('⭐ ' if name == best_model else '') + name,
                'Accuracy':  f"{m['accuracy']*100:.1f}%",
                'Precision': f"{m['precision']*100:.1f}%",
                'Recall':    f"{m['recall']*100:.1f}%",
                'F1 Score':  f"{m['f1_score']*100:.1f}%",
            })

        import pandas as pd
        df_metrics = pd.DataFrame(rows).set_index('Model')
        st.dataframe(df_metrics, use_container_width=True)

        # ---- Confusion matrices per model ----
        st.markdown('<br>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-header">🗂️ Confusion Matrices</p>',
            unsafe_allow_html=True,
        )

        cm_cols = st.columns(min(len(models_data), 3))
        for col, (name, m) in zip(cm_cols, models_data.items()):
            with col:
                st.markdown(
                    f'<p style="text-align:center; color:#00d4ff; font-weight:600;">{name}</p>',
                    unsafe_allow_html=True,
                )
                cm = m.get('confusion_matrix', [[0,0],[0,0]])
                fig_cm = create_confusion_matrix(cm, ['Fake', 'Real'])
                st.plotly_chart(fig_cm, use_container_width=True)

# ============================================================
# TF-IDF EXPLANATION
# ============================================================

st.markdown('---')
st.markdown(
    '<h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.2rem;">📖 Key Concepts</h2>',
    unsafe_allow_html=True,
)

concepts = [
    ('TF-IDF Vectorization',
     'TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numeric '
     'vectors. Words that appear frequently in a review but rarely across all reviews '
     'get higher weights, helping distinguish unique vocabulary patterns.'),
    ('Logistic Regression',
     'A probabilistic linear classifier that learns the relationship between TF-IDF '
     'features and the fake/real label. It outputs a probability between 0 and 1, '
     'making it ideal for confidence scoring.'),
    ('Random Forest',
     'An ensemble of decision trees trained on random subsets of features. It handles '
     'non-linear patterns and is robust to overfitting, often improving accuracy on '
     'diverse review styles.'),
    ('Naive Bayes',
     'A probabilistic classifier based on Bayes\' theorem, assuming feature independence. '
     'Extremely fast and effective for text classification, particularly when training data is limited.'),
    ('Suspicion Score',
     'A 0–100 composite score combining ML probability with rule-based heuristics: '
     'uppercase ratio, exclamation count, promotional language, sentiment subjectivity, '
     'and suspicious word density. Higher = more suspicious.'),
]

for title, desc in concepts:
    with st.expander(f'📌 {title}', expanded=False):
        st.markdown(
            f'<div class="glass-card"><p style="color:rgba(224,224,224,0.85); line-height:1.7;">{desc}</p></div>',
            unsafe_allow_html=True,
        )
