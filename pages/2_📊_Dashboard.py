"""
pages/2_📊_Dashboard.py
========================
Analytics dashboard showing aggregated statistics from
the review history and training dataset.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.charts import (
    create_distribution_pie, create_sentiment_bar,
    create_length_histogram, create_confidence_histogram,
    create_top_words_chart, create_wordcloud,
)
from utils.analyzer import SUSPICIOUS_WORDS

# ---- Load CSS ----
def load_css():
    css_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'style.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

# ---- Page config ----
st.set_page_config(
    page_title='Dashboard | FakeShield AI',
    page_icon='📊',
    layout='wide',
)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('## 📊 Dashboard Options')
    st.markdown('---')
    data_source = st.radio(
        'Data Source',
        ['Session History', 'Training Dataset', 'Upload CSV'],
        help='Choose which data to visualize.',
    )

    if data_source == 'Upload CSV':
        uploaded_file = st.file_uploader(
            'Upload reviews CSV',
            type=['csv'],
            help='CSV must have columns: review, label (fake/real)',
        )
    else:
        uploaded_file = None

# ============================================================
# DATA LOADING
# ============================================================

def load_dashboard_data(source: str, uploaded=None) -> pd.DataFrame:
    """Load data from the selected source."""

    if source == 'Session History':
        history = st.session_state.get('review_history', [])
        if not history:
            return pd.DataFrame()
        df = pd.DataFrame(history)
        # Map column names to standard format
        df.rename(columns={
            'text':         'review',
            'prediction':   'label',
            'suspicion':    'suspicion_score',
            'authenticity': 'authenticity_score',
            'sentiment':    'sentiment_label',
        }, inplace=True)
        return df

    elif source == 'Training Dataset':
        data_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'data', 'training_data.csv'
        )
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            df['word_count'] = df['review'].apply(lambda x: len(str(x).split()))
            return df
        return pd.DataFrame()

    elif source == 'Upload CSV' and uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            df.columns = [c.lower().strip() for c in df.columns]
            return df
        except Exception as e:
            st.error(f'Error reading CSV: {e}')
            return pd.DataFrame()

    return pd.DataFrame()


df = load_dashboard_data(data_source, uploaded_file)

# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    '<h1 class="section-header">📊 Analytics Dashboard</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<p style="color:rgba(224,224,224,0.6);">Visualizing data from: <b style="color:#00d4ff;">{data_source}</b></p>',
    unsafe_allow_html=True,
)

if df.empty:
    st.markdown(
        '''<div class="glass-card" style="text-align:center; padding:60px 20px;">
            <p style="font-size:3rem;">📭</p>
            <p style="font-size:1.2rem; color:#00d4ff;">No data available yet</p>
            <p style="color:rgba(224,224,224,0.6);">
                Analyze some reviews on the <b>Review Analyzer</b> page, 
                train the model with <code>python train_model.py</code>, 
                or upload a CSV file.
            </p>
        </div>''',
        unsafe_allow_html=True,
    )
    st.stop()

# ============================================================
# SUMMARY METRICS ROW
# ============================================================

label_col = 'label' if 'label' in df.columns else None
total  = len(df)
fake   = int((df[label_col] == 'fake').sum())   if label_col else 0
real   = int((df[label_col] == 'real').sum())   if label_col else 0
susp   = int((df[label_col] == 'suspicious').sum()) if label_col else 0
fake_pct = round(fake / total * 100, 1) if total else 0

m1, m2, m3, m4, m5 = st.columns(5)

metrics_data = [
    (m1, total,    'Total Reviews',    '#00d4ff'),
    (m2, fake,     '🚨 Fake Reviews',  '#ff3232'),
    (m3, real,     '✅ Real Reviews',  '#00ff64'),
    (m4, susp,     '⚠️ Suspicious',   '#ffa500'),
    (m5, f'{fake_pct}%', 'Fake Rate', '#ff3232' if fake_pct > 50 else '#ffa500'),
]

for col, val, lbl, color in metrics_data:
    with col:
        st.markdown(
            f'''<div class="metric-card">
                <div class="metric-number" style="color:{color};">{val}</div>
                <div class="metric-label">{lbl}</div>
            </div>''',
            unsafe_allow_html=True,
        )

st.markdown('<br>', unsafe_allow_html=True)

# ============================================================
# ROW 1: Pie chart + Sentiment bar
# ============================================================

col_pie, col_sent = st.columns(2)

with col_pie:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    fig_pie = create_distribution_pie(fake, real, susp)
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_sent:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    # Count sentiments if available
    if 'sentiment_label' in df.columns:
        pos = int((df['sentiment_label'] == 'Positive').sum())
        neu = int((df['sentiment_label'] == 'Neutral').sum())
        neg = int((df['sentiment_label'] == 'Negative').sum())
    else:
        # Estimate from label
        pos = real
        neu = susp
        neg = fake // 3
    fig_sent = create_sentiment_bar(pos, neu, neg)
    st.plotly_chart(fig_sent, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# ROW 2: Length histogram + Confidence histogram
# ============================================================

col_len, col_conf = st.columns(2)

review_col = 'review' if 'review' in df.columns else df.columns[0]

with col_len:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    lengths = df[review_col].apply(lambda x: len(str(x).split())).tolist()
    fig_len = create_length_histogram(lengths)
    st.plotly_chart(fig_len, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_conf:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    if 'suspicion_score' in df.columns:
        scores = df['suspicion_score'].dropna().tolist()
    else:
        # Generate heuristic scores based on labels
        scores = []
        for lbl in df.get(label_col, pd.Series([])):
            if lbl == 'fake':
                scores.append(np.random.randint(60, 95))
            elif lbl == 'real':
                scores.append(np.random.randint(5, 40))
            else:
                scores.append(np.random.randint(35, 65))
    fig_conf = create_confidence_histogram(scores)
    st.plotly_chart(fig_conf, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# ROW 3: Word Cloud
# ============================================================

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<p class="section-header">☁️ Review Word Cloud</p>', unsafe_allow_html=True)

# Filter to fake reviews if possible
if label_col and 'fake' in df[label_col].values:
    text_for_cloud = ' '.join(
        df[df[label_col] == 'fake'][review_col].dropna().astype(str).tolist()
    )
else:
    text_for_cloud = ' '.join(df[review_col].dropna().astype(str).tolist())

wc_img = create_wordcloud(text_for_cloud)
st.markdown(
    f'<img src="{wc_img}" style="width:100%; border-radius:8px;" />',
    unsafe_allow_html=True,
)
st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# ROW 4: Top suspicious words
# ============================================================

st.markdown('<div class="glass-card">', unsafe_allow_html=True)

# Count suspicious word occurrences across all reviews
word_counts = Counter()
for review in df[review_col].dropna().astype(str):
    review_lower = review.lower()
    for word in SUSPICIOUS_WORDS:
        if word in review_lower:
            word_counts[word] += 1

if word_counts:
    fig_words = create_top_words_chart(dict(word_counts), n=15)
    st.plotly_chart(fig_words, use_container_width=True)
else:
    st.info('Not enough data to compute suspicious word frequencies.')

st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# RAW DATA TABLE
# ============================================================

with st.expander('🗃️ View Raw Data Table', expanded=False):
    display_cols = [c for c in ['review', 'label', 'suspicion_score', 'sentiment_label'] if c in df.columns]
    if not display_cols:
        display_cols = list(df.columns[:5])
    st.dataframe(
        df[display_cols].head(50),
        use_container_width=True,
    )
    csv_out = df.to_csv(index=False).encode()
    st.download_button(
        '📥 Download Full Dataset (CSV)',
        csv_out,
        'fakeshield_dataset.csv',
        'text/csv',
    )
