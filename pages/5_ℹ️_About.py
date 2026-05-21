"""
pages/5_ℹ️_About.py
======================
About page — project overview, tech stack, and team information.
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ---- Load CSS ----
def load_css():
    css_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'style.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

st.set_page_config(
    page_title='About | FakeShield AI',
    page_icon='ℹ️',
    layout='wide',
)

# ============================================================
# HERO
# ============================================================

st.markdown(
    '''<div style="text-align:center; padding:40px 0 20px;">
        <h1 class="hero-title">FakeShield AI</h1>
        <p class="hero-subtitle">AI-Powered Fake Review Detection System</p>
    </div>''',
    unsafe_allow_html=True,
)

# ============================================================
# MISSION
# ============================================================

st.markdown(
    '''<div class="glass-card" style="text-align:center; padding:40px;">
        <p style="font-size:1.1rem; color:rgba(224,224,224,0.85); line-height:1.8; max-width:800px; margin:0 auto;">
            <b style="color:#00d4ff;">FakeShield AI</b> is an open-source, completely free fake review 
            detection system built with Python, NLTK, Scikit-learn, and Streamlit.
            It uses NLP feature engineering combined with machine learning to identify 
            suspicious, incentivized, or artificially generated product reviews across 
            e-commerce platforms like Amazon, Flipkart, and others.
        </p>
    </div>''',
    unsafe_allow_html=True,
)

# ============================================================
# HOW IT WORKS
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
st.markdown(
    '<h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.2rem; text-align:center;">'
    '🔬 How It Works</h2>',
    unsafe_allow_html=True,
)

steps = [
    ('📝', 'Input', 'Paste any product review text'),
    ('🧹', 'Preprocess', 'NLTK cleans and tokenizes the text'),
    ('🔢', 'Features', 'TF-IDF + 11 handcrafted NLP features'),
    ('🤖', 'ML Model', 'Logistic Regression / Random Forest classify'),
    ('📊', 'Score', 'Suspicion score 0–100 computed'),
    ('💡', 'Explain', 'Rule-based AI explanation generated'),
]

cols = st.columns(6)
for col, (icon, title, desc) in zip(cols, steps):
    with col:
        st.markdown(
            f'''<div class="glass-card" style="text-align:center; padding:20px 12px;">
                <p style="font-size:2rem; margin:0;">{icon}</p>
                <p style="color:#00d4ff; font-weight:600; margin:8px 0 4px; font-size:0.9rem;">{title}</p>
                <p style="color:rgba(224,224,224,0.6); font-size:0.8rem; margin:0;">{desc}</p>
            </div>''',
            unsafe_allow_html=True,
        )

# ============================================================
# TECH STACK
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
st.markdown(
    '<h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.2rem; text-align:center;">'
    '🛠️ Tech Stack</h2>',
    unsafe_allow_html=True,
)

tech = [
    ('🐍', 'Python 3.10+',    'Core language'),
    ('🌐', 'Streamlit',       'Web framework'),
    ('🤖', 'Scikit-learn',    'ML algorithms'),
    ('📝', 'NLTK',            'NLP & tokenization'),
    ('💬', 'TextBlob',        'Sentiment analysis'),
    ('📊', 'Plotly',          'Interactive charts'),
    ('☁️', 'WordCloud',       'Word cloud viz'),
    ('🗄️', 'Joblib',          'Model serialization'),
    ('🐼', 'Pandas / NumPy',  'Data processing'),
]

cols = st.columns(3)
for i, (icon, name, desc) in enumerate(tech):
    with cols[i % 3]:
        st.markdown(
            f'''<div class="glass-card" style="padding:14px 18px; margin-bottom:10px;">
                <span style="font-size:1.4rem;">{icon}</span>
                <span style="color:#00d4ff; font-weight:600; margin-left:10px;">{name}</span>
                <span style="color:rgba(224,224,224,0.6); margin-left:8px; font-size:0.9rem;">— {desc}</span>
            </div>''',
            unsafe_allow_html=True,
        )

# ============================================================
# FEATURES
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
st.markdown(
    '<h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.2rem; text-align:center;">'
    '✨ Features</h2>',
    unsafe_allow_html=True,
)

features = [
    '🔍 **Real-time review analysis** with fake/real/suspicious classification',
    '📊 **Interactive analytics dashboard** with Plotly charts',
    '🧠 **Three ML models**: Logistic Regression, Random Forest, Naive Bayes',
    '🎯 **Suspicion score** (0–100) combining ML + rule-based heuristics',
    '💬 **Sentiment analysis** using TextBlob (polarity + subjectivity)',
    '🔴 **Suspicious word highlighting** with visual emphasis',
    '🤖 **AI-style explanations** — 100% rule-based, no paid API',
    '📦 **Bulk CSV analysis** for analyzing hundreds of reviews at once',
    '📥 **Download reports** as CSV for offline review',
    '☁️ **Word cloud visualization** of review text',
    '📋 **Review history tracking** within session',
    '🆓 **Completely free** — no paid APIs, no subscriptions',
]

col_a, col_b = st.columns(2)
for i, feat in enumerate(features):
    with (col_a if i % 2 == 0 else col_b):
        st.markdown(
            f'<div class="glass-card" style="padding:12px 16px; margin-bottom:8px;">{feat}</div>',
            unsafe_allow_html=True,
        )

# ============================================================
# FUTURE ROADMAP
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
with st.expander('🚀 Future Roadmap', expanded=False):
    st.markdown(
        '''<div class="glass-card">
            <ul style="color:rgba(224,224,224,0.85); line-height:2;">
                <li>🌐 <b>Multilingual support</b> (Spanish, Hindi, French)</li>
                <li>🔌 <b>Browser extension</b> for real-time Amazon review scanning</li>
                <li>📡 <b>API endpoint</b> for integration with e-commerce platforms</li>
                <li>🧬 <b>BERT/transformer-based models</b> for improved accuracy</li>
                <li>📱 <b>Mobile-responsive</b> Progressive Web App</li>
                <li>💾 <b>Persistent review database</b> with history tracking</li>
                <li>🤝 <b>Chatbot assistant</b> for guided review analysis</li>
            </ul>
        </div>''',
        unsafe_allow_html=True,
    )

# ============================================================
# DISCLAIMER
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
st.markdown(
    '''<div class="glass-card" style="border-color:rgba(255,165,0,0.4);">
        <p style="color:#ffa500; font-weight:600; margin-bottom:6px;">⚠️ Disclaimer</p>
        <p style="color:rgba(224,224,224,0.75); font-size:0.9rem; line-height:1.6;">
            FakeShield AI is an educational and research tool. Predictions are based on 
            statistical patterns and heuristics — they are not guaranteed to be 100% accurate. 
            Use results as one signal among many when evaluating product reviews. 
            This tool is not affiliated with Amazon, Flipkart, or any other e-commerce platform.
        </p>
    </div>''',
    unsafe_allow_html=True,
)

# ============================================================
# LINKS
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
col_gh, col_str, col_kag = st.columns(3)
with col_gh:
    st.markdown(
        '<div class="glass-card" style="text-align:center;">'
        '<p style="font-size:1.5rem;">🐙</p>'
        '<p style="color:#00d4ff; font-weight:600;">GitHub</p>'
        '<p style="color:rgba(224,224,224,0.6); font-size:0.85rem;">Open-source repository</p>'
        '</div>',
        unsafe_allow_html=True,
    )
with col_str:
    st.markdown(
        '<div class="glass-card" style="text-align:center;">'
        '<p style="font-size:1.5rem;">🚀</p>'
        '<p style="color:#00d4ff; font-weight:600;">Streamlit Cloud</p>'
        '<p style="color:rgba(224,224,224,0.6); font-size:0.85rem;">Free deployment</p>'
        '</div>',
        unsafe_allow_html=True,
    )
with col_kag:
    st.markdown(
        '<div class="glass-card" style="text-align:center;">'
        '<p style="font-size:1.5rem;">📊</p>'
        '<p style="color:#00d4ff; font-weight:600;">Kaggle</p>'
        '<p style="color:rgba(224,224,224,0.6); font-size:0.85rem;">Free datasets</p>'
        '</div>',
        unsafe_allow_html=True,
    )
