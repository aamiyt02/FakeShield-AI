"""
pages/1_🔍_Review_Analyzer.py
==============================
The core analysis page of FakeShield AI.
Users paste a review here and get the full AI analysis.
"""

import streamlit as st
import pandas as pd
import sys, os

# ---- Ensure root is on path ----
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.analyzer import analyze_review, load_artifacts
from utils.charts   import create_gauge_chart, create_feature_radar

# ============================================================
# LOAD CSS
# ============================================================

def load_css():
    css_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'style.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title='Review Analyzer | FakeShield AI',
    page_icon='🔍',
    layout='wide',
)

# ============================================================
# EXAMPLE REVIEWS
# ============================================================

EXAMPLE_REVIEWS = {
    '🔴 Likely Fake': (
        "AMAZING PRODUCT!!! Absolutely love this!! Best purchase EVER!!! "
        "Five stars!! Changed my life!! Highly recommend to EVERYONE!!! "
        "Do NOT hesitate to buy NOW!! Perfect in every way!! WOW WOW WOW!!!"
    ),
    '🟢 Likely Real': (
        "I've been using this blender for about three weeks now. It works well "
        "for smoothies and protein shakes. The motor is a bit loud but manageable. "
        "The lid occasionally feels loose — something to be aware of. Overall, "
        "decent value for the price. Would recommend for light daily use."
    ),
    '🟡 Suspicious': (
        "Really great product, highly recommend! Amazing quality and very fast "
        "shipping. Five stars! Will definitely buy again. Perfect product, love it. "
        "Best purchase this year, everyone should buy this!"
    ),
}

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('## ⚙️ Analysis Settings')
    st.markdown('---')

    # Model selector (only if models are trained)
    all_models, _, _, metrics = load_artifacts()
    if all_models:
        model_options = list(all_models.keys())
        best = metrics.get('best_model', model_options[0])
        idx  = model_options.index(best) if best in model_options else 0
        selected_model = st.selectbox(
            '🤖 ML Model',
            model_options,
            index=idx,
            help='Choose which trained model to use for classification.',
        )
    else:
        selected_model = None
        st.warning('⚠️ Models not trained yet.\nRun `python train_model.py` first.\n\nUsing heuristic mode.')

    st.markdown('---')
    st.markdown('### 📖 About')
    st.markdown(
        'FakeShield AI analyzes review text using NLP features, '
        'machine learning, and rule-based heuristics to detect '
        'suspicious or fake reviews.'
    )
    st.markdown('---')
    st.markdown(
        '<span class="feature-tag">TF-IDF</span> '
        '<span class="feature-tag">TextBlob</span> '
        '<span class="feature-tag">Scikit-learn</span> ',
        unsafe_allow_html=True,
    )

# ============================================================
# MAIN CONTENT
# ============================================================

st.markdown(
    '<h1 class="section-header">🔍 Review Analyzer</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:rgba(224,224,224,0.7); font-size:1rem;">'
    'Paste any product review below and get instant AI-powered fake detection analysis.</p>',
    unsafe_allow_html=True,
)

# ---- Example buttons ----
st.markdown('**📋 Try an Example:**')
ex_cols = st.columns(3)
example_text = ''
for col, (label, text) in zip(ex_cols, EXAMPLE_REVIEWS.items()):
    with col:
        if st.button(label, key=f'ex_{label}', use_container_width=True):
            example_text = text

# ---- Text input ----
review_text = st.text_area(
    '✏️ Paste your review here',
    value=example_text,
    height=180,
    placeholder=(
        'Paste an Amazon, Flipkart, or any e-commerce product review here...\n\n'
        'Example: "This product is absolutely amazing! Best purchase ever!!! '
        'Highly recommend to everyone! Five stars!!!"'
    ),
    key='review_input',
)

word_count = len(review_text.split()) if review_text.strip() else 0
char_count = len(review_text)
col_wc, col_cc, col_sp = st.columns(3)
col_wc.markdown(f'`{word_count}` words', unsafe_allow_html=False)
col_cc.markdown(f'`{char_count}` characters', unsafe_allow_html=False)
col_sp.markdown(f'`{word_count * 5 // 60 + 1}` sec read time', unsafe_allow_html=False)

st.markdown('---')
analyze_btn = st.button('⚡ Analyze Review', type='primary', use_container_width=False)

# ============================================================
# ANALYSIS RESULTS
# ============================================================

if analyze_btn and review_text.strip():
    with st.spinner('🔎 Running FakeShield AI analysis...'):
        result = analyze_review(review_text, selected_model)

    # Save to session history
    if 'review_history' not in st.session_state:
        st.session_state.review_history = []
    st.session_state.review_history.append({
        'text':          review_text[:80] + '...' if len(review_text) > 80 else review_text,
        'prediction':    result['prediction'],
        'suspicion':     result['suspicion_score'],
        'authenticity':  result['authenticity_score'],
        'sentiment':     result['sentiment']['label'],
        'model':         result['model_used'],
    })

    # ============================================================
    # ROW 1: Main prediction + Scores
    # ============================================================
    st.markdown('<br>', unsafe_allow_html=True)
    col_pred, col_auth, col_conf = st.columns([1.2, 1, 1])

    # Prediction badge
    with col_pred:
        pred  = result['prediction']
        badge_class = {'fake': 'badge-fake', 'real': 'badge-real', 'suspicious': 'badge-suspicious'}[pred]
        icons = {'fake': '🚨', 'real': '✅', 'suspicious': '⚠️'}
        label = {'fake': 'FAKE REVIEW', 'real': 'REAL REVIEW', 'suspicious': 'SUSPICIOUS'}[pred]

        st.markdown(
            f'''<div class="glass-card" style="text-align:center;">
                <p style="color:rgba(224,224,224,0.6); font-size:0.85rem; margin-bottom:8px;">VERDICT</p>
                <div class="{badge_class}">{icons[pred]} {label}</div>
                <p style="color:rgba(224,224,224,0.5); font-size:0.8rem; margin-top:12px;">
                    Model: {result["model_used"]}
                </p>
            </div>''',
            unsafe_allow_html=True,
        )

    # Authenticity score ring
    with col_auth:
        auth  = result['authenticity_score']
        color = '#00ff64' if auth >= 65 else ('#ffa500' if auth >= 35 else '#ff3232')
        st.markdown(
            f'''<div class="glass-card" style="text-align:center;">
                <p style="color:rgba(224,224,224,0.6); font-size:0.85rem; margin-bottom:8px;">AUTHENTICITY SCORE</p>
                <div class="score-ring" style="border-color:{color}; box-shadow:0 0 20px {color}50;">
                    <span class="score-number" style="color:{color};">{auth}</span>
                </div>
                <p style="color:{color}; font-size:0.85rem; margin-top:10px;">out of 100</p>
            </div>''',
            unsafe_allow_html=True,
        )

    # Fake probability
    with col_conf:
        fp = result['fake_probability']
        st.markdown(
            f'''<div class="glass-card" style="text-align:center;">
                <p style="color:rgba(224,224,224,0.6); font-size:0.85rem; margin-bottom:8px;">FAKE PROBABILITY</p>
                <div class="score-ring" style="border-color:#ff3232; box-shadow:0 0 20px #ff323240;">
                    <span class="score-number" style="color:#ff3232;">{fp}%</span>
                </div>
                <p style="color:rgba(224,224,224,0.5); font-size:0.85rem; margin-top:10px;">
                    Suspicion: {result["suspicion_score"]}/100
                </p>
            </div>''',
            unsafe_allow_html=True,
        )

    # ============================================================
    # ROW 2: Gauge + Radar
    # ============================================================
    col_gauge, col_radar = st.columns(2)

    with col_gauge:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        fig_gauge = create_gauge_chart(result['suspicion_score'], 'Risk Meter')
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_radar:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        fig_radar = create_feature_radar(result['raw_features'])
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ============================================================
    # ROW 3: Sentiment + Features
    # ============================================================
    col_sent, col_feats = st.columns(2)

    with col_sent:
        sent = result['sentiment']
        pol_color = '#00ff64' if sent['polarity'] > 0.2 else ('#ff3232' if sent['polarity'] < -0.2 else '#ffa500')
        st.markdown(
            f'''<div class="glass-card">
                <p class="section-header">💬 Sentiment Analysis</p>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <span style="font-size:2rem;">{sent["emoji"]}</span>
                    <span style="font-size:1.3rem; font-weight:700; color:{pol_color};">{sent["label"]}</span>
                </div>
                <table style="width:100%; color:#e0e0e0;">
                    <tr>
                        <td style="padding:6px 0; color:rgba(224,224,224,0.6);">Polarity</td>
                        <td style="text-align:right; color:{pol_color}; font-weight:600;">{sent["polarity"]:+.3f}</td>
                    </tr>
                    <tr>
                        <td style="padding:6px 0; color:rgba(224,224,224,0.6);">Subjectivity</td>
                        <td style="text-align:right; color:#00d4ff; font-weight:600;">{sent["subjectivity"]:.3f}</td>
                    </tr>
                </table>
            </div>''',
            unsafe_allow_html=True,
        )

    with col_feats:
        rf = result['raw_features']
        st.markdown(
            f'''<div class="glass-card">
                <p class="section-header">📊 Extracted Features</p>
                <table style="width:100%; color:#e0e0e0; font-size:0.9rem;">
                    <tr>
                        <td style="padding:4px 0; color:rgba(224,224,224,0.6);">Word Count</td>
                        <td style="text-align:right; color:#00d4ff;">{rf["word_count"]}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 0; color:rgba(224,224,224,0.6);">Uppercase Ratio</td>
                        <td style="text-align:right; color:#00d4ff;">{rf["uppercase_ratio"]:.3f}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 0; color:rgba(224,224,224,0.6);">Exclamation Marks</td>
                        <td style="text-align:right; color:#00d4ff;">{rf["exclamation_count"]}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 0; color:rgba(224,224,224,0.6);">Promotional Phrases</td>
                        <td style="text-align:right; color:#ffa500;">{rf["promo_count"]}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 0; color:rgba(224,224,224,0.6);">Repeated Words</td>
                        <td style="text-align:right; color:#ffa500;">{rf["repeated_words"]}</td>
                    </tr>
                    <tr>
                        <td style="padding:4px 0; color:rgba(224,224,224,0.6);">Vocab Diversity</td>
                        <td style="text-align:right; color:#00ff64;">{rf["unique_word_ratio"]:.3f}</td>
                    </tr>
                </table>
            </div>''',
            unsafe_allow_html=True,
        )

    # ============================================================
    # ROW 4: Highlighted text + AI Explanation
    # ============================================================
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-header">🔴 Suspicious Word Highlights</p>', unsafe_allow_html=True)

    susp_words = result.get('suspicious_words', [])
    if susp_words:
        tags_html = ' '.join(
            f'<span class="highlight-word">{w}</span>' for w in susp_words
        )
        st.markdown(tags_html, unsafe_allow_html=True)
        st.markdown('<br>', unsafe_allow_html=True)

    st.markdown(
        f'<div style="background:rgba(0,10,30,0.5); border:1px solid rgba(0,212,255,0.15); '
        f'border-radius:8px; padding:16px; line-height:1.7; color:#e0e0e0;">'
        f'{result["highlighted_text"]}</div>',
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # AI explanation
    st.markdown(
        f'<div class="explanation-box">'
        f'<p style="color:#00d4ff; font-size:0.85rem; font-weight:600; margin-bottom:8px;">🤖 AI ANALYSIS</p>'
        f'{result["explanation"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ============================================================
    # DOWNLOAD REPORT
    # ============================================================
    st.markdown('<br>', unsafe_allow_html=True)
    report_data = {
        'Review Text':       [review_text],
        'Prediction':        [result['prediction'].upper()],
        'Authenticity Score':[result['authenticity_score']],
        'Suspicion Score':   [result['suspicion_score']],
        'Fake Probability %':[result['fake_probability']],
        'Sentiment':         [result['sentiment']['label']],
        'Polarity':          [result['sentiment']['polarity']],
        'Subjectivity':      [result['sentiment']['subjectivity']],
        'Word Count':        [result['raw_features']['word_count']],
        'Suspicious Words':  [', '.join(result['suspicious_words'])],
        'AI Explanation':    [result['explanation']],
        'Model Used':        [result['model_used']],
    }
    report_df = pd.DataFrame(report_data)
    csv_bytes = report_df.to_csv(index=False).encode()

    st.download_button(
        label='📥 Download Analysis Report (CSV)',
        data=csv_bytes,
        file_name='fakeshield_analysis_report.csv',
        mime='text/csv',
    )

elif analyze_btn and not review_text.strip():
    st.warning('⚠️ Please enter a review text to analyze.')
