"""
pages/4_📦_Bulk_Analysis.py
============================
Upload a CSV file with multiple reviews and analyze them all at once.
Exports results as a downloadable CSV.
"""

import streamlit as st
import pandas as pd
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.analyzer import analyze_review
from utils.charts import create_distribution_pie, create_confidence_histogram

# ---- Load CSS ----
def load_css():
    css_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'style.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

st.set_page_config(
    page_title='Bulk Analysis | FakeShield AI',
    page_icon='📦',
    layout='wide',
)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('## 📦 Bulk Analysis')
    st.markdown('---')
    st.markdown(
        'Upload a CSV file with a `review` column to analyze '
        'multiple reviews at once.'
    )
    st.markdown('---')
    st.markdown(
        '**CSV Format:**\n'
        '```\nreview,label\n'
        '"This product is great!",fake\n'
        '"Decent build quality...",real\n```'
    )
    st.markdown('---')
    max_rows = st.slider('Max Reviews to Analyze', 10, 500, 50,
                          help='Larger batches take more time.')

# ============================================================
# PAGE HEADER
# ============================================================

st.markdown(
    '<h1 class="section-header">📦 Bulk Review Analysis</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:rgba(224,224,224,0.7);">'
    'Upload a CSV with multiple reviews and analyze them all in one click.</p>',
    unsafe_allow_html=True,
)

# ============================================================
# FILE UPLOAD
# ============================================================

uploaded = st.file_uploader(
    '📁 Upload CSV File',
    type=['csv'],
    help='Must contain a "review" column. Optional "label" column for comparison.',
)

if uploaded is not None:
    try:
        df_raw = pd.read_csv(uploaded)
        df_raw.columns = [c.lower().strip() for c in df_raw.columns]
    except Exception as e:
        st.error(f'❌ Error reading CSV: {e}')
        st.stop()

    if 'review' not in df_raw.columns:
        st.error('❌ CSV must contain a "review" column.')
        st.stop()

    df_raw = df_raw.dropna(subset=['review']).head(max_rows)
    n_reviews = len(df_raw)

    st.success(f'✅ Loaded {n_reviews} reviews. Ready to analyze.')

    # Preview
    with st.expander('👁️ Preview Data', expanded=False):
        st.dataframe(df_raw.head(10), use_container_width=True)

    st.markdown('---')
    analyze_all = st.button(
        f'⚡ Analyze All {n_reviews} Reviews',
        type='primary',
        use_container_width=False,
    )

    if analyze_all:
        # ---- Progress bar ----
        progress_bar = st.progress(0)
        status_text  = st.empty()
        results = []

        for i, row in df_raw.iterrows():
            review_text = str(row['review'])
            result = analyze_review(review_text)
            results.append({
                'review':           review_text[:100] + '...' if len(review_text) > 100 else review_text,
                'actual_label':     row.get('label', 'unknown'),
                'predicted_label':  result['prediction'],
                'authenticity_score': result['authenticity_score'],
                'suspicion_score':  result['suspicion_score'],
                'fake_probability': result['fake_probability'],
                'sentiment':        result['sentiment']['label'],
                'word_count':       result['raw_features']['word_count'],
                'suspicious_words': ', '.join(result['suspicious_words'][:5]),
            })

            # Update progress
            pct = int((len(results) / n_reviews) * 100)
            progress_bar.progress(pct)
            status_text.markdown(
                f'`Processing {len(results)}/{n_reviews}...`'
            )

        progress_bar.progress(100)
        status_text.markdown('✅ Analysis complete!')

        df_results = pd.DataFrame(results)

        # ============================================================
        # SUMMARY METRICS
        # ============================================================
        st.markdown('<br>', unsafe_allow_html=True)
        fake_n = int((df_results['predicted_label'] == 'fake').sum())
        real_n = int((df_results['predicted_label'] == 'real').sum())
        susp_n = int((df_results['predicted_label'] == 'suspicious').sum())
        avg_auth = round(df_results['authenticity_score'].mean(), 1)

        m1, m2, m3, m4 = st.columns(4)
        for col, val, lbl, color in [
            (m1, fake_n,    '🚨 Fake Detected',   '#ff3232'),
            (m2, real_n,    '✅ Real Detected',    '#00ff64'),
            (m3, susp_n,    '⚠️ Suspicious',      '#ffa500'),
            (m4, avg_auth,  '📊 Avg Authenticity', '#00d4ff'),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-number" style="color:{color};">{val}</div>'
                    f'<div class="metric-label">{lbl}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown('<br>', unsafe_allow_html=True)

        # Charts
        col_pie, col_hist = st.columns(2)
        with col_pie:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.plotly_chart(create_distribution_pie(fake_n, real_n, susp_n), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with col_hist:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.plotly_chart(
                create_confidence_histogram(df_results['suspicion_score'].tolist()),
                use_container_width=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        # ---- Results table ----
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-header">📋 Detailed Results</p>', unsafe_allow_html=True)

        # Color-code prediction column
        def color_prediction(val):
            colors = {'fake': 'color: #ff6b6b', 'real': 'color: #00ff64', 'suspicious': 'color: #ffa500'}
            return colors.get(val, '')

        styled_df = df_results.style.applymap(color_prediction, subset=['predicted_label'])
        st.dataframe(styled_df, use_container_width=True, height=400)
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- Download ----
        csv_out = df_results.to_csv(index=False).encode()
        st.download_button(
            '📥 Download Results CSV',
            csv_out,
            'fakeshield_bulk_results.csv',
            'text/csv',
        )

else:
    # ---- Template download ----
    st.markdown(
        '''<div class="glass-card" style="text-align:center; padding:60px 20px;">
            <p style="font-size:3rem;">📋</p>
            <p style="font-size:1.2rem; color:#00d4ff;">Upload a CSV to get started</p>
            <p style="color:rgba(224,224,224,0.6);">
                Your CSV must have a <code>review</code> column.<br>
                An optional <code>label</code> column (fake/real) enables comparison with predictions.
            </p>
        </div>''',
        unsafe_allow_html=True,
    )

    # Provide a sample CSV for download
    sample = pd.DataFrame({
        'review': [
            'AMAZING PRODUCT!!! Best purchase EVER!!! Love love love!!!',
            'Decent blender, works for smoothies. Lid is a bit loose though.',
            'Highly recommend! Five stars! Perfect! Must buy now!',
            'Used it for two weeks. Battery life is okay, not exceptional.',
            'WOW!!! Changed my life!!! Absolutely incredible!!!',
        ],
        'label': ['fake', 'real', 'suspicious', 'real', 'fake'],
    })
    sample_csv = sample.to_csv(index=False).encode()
    st.download_button(
        '📥 Download Sample CSV Template',
        sample_csv,
        'sample_reviews.csv',
        'text/csv',
    )
