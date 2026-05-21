"""
app.py
======
FakeShield AI — Main Home Page
Streamlit entry point.

Run with:
    streamlit run app.py
"""

import streamlit as st
import os

# ============================================================
# PAGE CONFIG  (must be first Streamlit call)
# ============================================================

st.set_page_config(
    page_title='FakeShield AI — Fake Review Detector',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
    menu_items={
        'Get Help':     None,
        'Report a bug': None,
        'About':        '## FakeShield AI\nAI-powered fake review detection.',
    },
)

# ============================================================
# LOAD CUSTOM CSS
# ============================================================

css_path = os.path.join(os.path.dirname(__file__), 'style.css')
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        '''<div style="text-align:center; padding:10px 0;">
            <span style="font-size:3rem;">🛡️</span>
            <h2 style="color:#00d4ff; font-family:Orbitron,sans-serif; font-size:1.1rem; margin-top:8px;">
                FakeShield AI
            </h2>
        </div>''',
        unsafe_allow_html=True,
    )
    st.markdown('---')
    st.markdown(
        '''<p style="color:rgba(224,224,224,0.7); font-size:0.9rem; text-align:center;">
            AI-powered fake review detection using NLP & Machine Learning.
        </p>''',
        unsafe_allow_html=True,
    )
    st.markdown('---')

    # Navigation hints
    st.markdown(
        '''<div style="font-size:0.9rem; color:rgba(224,224,224,0.8);">
            <p style="color:#00d4ff; font-weight:600; margin-bottom:8px;">📍 Navigation</p>
            <p>🏠 Home (this page)</p>
            <p>🔍 Review Analyzer</p>
            <p>📊 Dashboard</p>
            <p>🧠 Model Insights</p>
            <p>📦 Bulk Analysis</p>
            <p>ℹ️ About</p>
        </div>''',
        unsafe_allow_html=True,
    )
    st.markdown('---')

    # Quick start
    with st.expander('⚡ Quick Start', expanded=True):
        st.markdown(
            '''```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the ML model
python train_model.py

# 3. Launch the app
streamlit run app.py
```'''
        )

# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    '''<div style="text-align:center; padding:60px 20px 30px;">
        <div style="
            display:inline-block;
            background:rgba(0,212,255,0.08);
            border:1px solid rgba(0,212,255,0.3);
            border-radius:50px;
            padding:6px 20px;
            margin-bottom:20px;
            font-size:0.85rem;
            color:#00d4ff;
            letter-spacing:2px;
        ">
            🛡️ AI-POWERED FRAUD DETECTION
        </div>
        <h1 class="hero-title">FakeShield AI</h1>
        <p class="hero-subtitle">
            AI-Powered Fake Review Detection Using NLP &amp; Machine Learning
        </p>
        <p style="color:rgba(224,224,224,0.6); max-width:600px; margin:0 auto 30px; line-height:1.7;">
            Instantly detect fake, manipulated, and bot-generated product reviews 
            using advanced NLP feature engineering and machine learning — 
            completely free and open-source.
        </p>
    </div>''',
    unsafe_allow_html=True,
)

# ---- CTA Buttons ----
col_cta1, col_cta2, col_cta3 = st.columns([1, 1, 1])
with col_cta1:
    pass
with col_cta2:
    st.page_link(
        'pages/1_🔍_Review_Analyzer.py',
        label='🔍 Analyze a Review',
        use_container_width=True,
    )
with col_cta3:
    pass

col_cta4, col_cta5, col_cta6 = st.columns([1, 1, 1])
with col_cta4:
    pass
with col_cta5:
    st.page_link(
        'pages/2_📊_Dashboard.py',
        label='📊 View Dashboard',
        use_container_width=True,
    )
with col_cta6:
    pass

st.markdown('<br>', unsafe_allow_html=True)

# ============================================================
# STATISTICS CARDS
# ============================================================

st.markdown(
    '<h2 style="text-align:center; color:#00d4ff; font-family:Orbitron,sans-serif; '
    'font-size:1.1rem; margin-bottom:20px;">📈 Platform Impact</h2>',
    unsafe_allow_html=True,
)

stats = [
    ('40%',  'of online reviews\nare estimated fake',    '#ff3232'),
    ('4.8B', 'product reviews analyzed\nglobally yearly', '#00d4ff'),
    ('$152B','lost annually to fake\nreview manipulation', '#ffa500'),
    ('89%',  'consumers trust online\nreviews as much as friends', '#00ff64'),
]

stat_cols = st.columns(4)
for col, (num, desc, color) in zip(stat_cols, stats):
    with col:
        st.markdown(
            f'''<div class="metric-card glow-pulse">
                <div class="metric-number" style="color:{color}; font-size:2rem;">{num}</div>
                <div class="metric-label" style="line-height:1.5; white-space:pre-line;">{desc}</div>
            </div>''',
            unsafe_allow_html=True,
        )

st.markdown('<br><br>', unsafe_allow_html=True)

# ============================================================
# FEATURE CARDS
# ============================================================

st.markdown(
    '<h2 style="text-align:center; color:#00d4ff; font-family:Orbitron,sans-serif; '
    'font-size:1.1rem; margin-bottom:20px;">⚡ What FakeShield AI Detects</h2>',
    unsafe_allow_html=True,
)

feature_cards = [
    ('🚨', 'Fake Reviews',
     'Identifies artificially generated, bot-written, and incentivized reviews using ML classifiers.'),
    ('💬', 'Sentiment Analysis',
     'Measures emotional polarity and subjectivity using TextBlob to flag emotionally manipulated content.'),
    ('🔴', 'Spam Patterns',
     'Detects excessive exclamation marks, ALL-CAPS text, and repetitive language patterns.'),
    ('🤖', 'Bot-Like Behavior',
     'Identifies robotic writing patterns: templated sentences, repeated words, and low vocabulary diversity.'),
    ('📣', 'Promotional Wording',
     'Flags over-the-top promotional phrases like "must buy", "best ever", and "life-changing".'),
    ('📊', 'Suspicion Score',
     'Generates a 0–100 suspicion score combining ML probability with 11 handcrafted NLP signals.'),
]

fc_rows = [feature_cards[:3], feature_cards[3:]]
for row in fc_rows:
    cols = st.columns(3)
    for col, (icon, title, desc) in zip(cols, row):
        with col:
            st.markdown(
                f'''<div class="glass-card" style="padding:24px; margin-bottom:12px;">
                    <p style="font-size:2rem; margin:0 0 10px;">{icon}</p>
                    <p style="color:#00d4ff; font-weight:600; font-size:1rem; margin-bottom:8px;">{title}</p>
                    <p style="color:rgba(224,224,224,0.7); font-size:0.9rem; line-height:1.6; margin:0;">{desc}</p>
                </div>''',
                unsafe_allow_html=True,
            )

st.markdown('<br>', unsafe_allow_html=True)

# ============================================================
# QUICK DEMO SECTION
# ============================================================

st.markdown('---')
st.markdown(
    '<h2 style="text-align:center; color:#00d4ff; font-family:Orbitron,sans-serif; '
    'font-size:1.1rem; margin-bottom:20px;">🧪 Quick Demo</h2>',
    unsafe_allow_html=True,
)

col_fake, col_real = st.columns(2)

with col_fake:
    st.markdown(
        '''<div class="glass-card" style="border-color:rgba(255,50,50,0.4);">
            <p style="color:#ff6b6b; font-weight:700; font-size:0.85rem; margin-bottom:8px;">
                🚨 FAKE REVIEW EXAMPLE
            </p>
            <p style="color:rgba(224,224,224,0.8); font-style:italic; line-height:1.7; font-size:0.95rem;">
                "AMAZING PRODUCT!!! Absolutely love this!! Best purchase EVER!!! 
                Five stars!! Changed my life!! Highly recommend to EVERYONE!!! 
                Do NOT hesitate to buy NOW!! Perfect in every way!! WOW WOW WOW!!!"
            </p>
            <div style="margin-top:12px;">
                <span class="badge-fake">🚨 FAKE</span>
                <span style="color:#ff6b6b; margin-left:12px; font-size:0.9rem;">Suspicion: 91/100</span>
            </div>
        </div>''',
        unsafe_allow_html=True,
    )

with col_real:
    st.markdown(
        '''<div class="glass-card" style="border-color:rgba(0,255,100,0.4);">
            <p style="color:#00ff64; font-weight:700; font-size:0.85rem; margin-bottom:8px;">
                ✅ REAL REVIEW EXAMPLE
            </p>
            <p style="color:rgba(224,224,224,0.8); font-style:italic; line-height:1.7; font-size:0.95rem;">
                "I've been using this blender for about three weeks. It works well for 
                smoothies but struggles with ice. The lid is a bit loose and the motor 
                gets loud under heavy use. Decent value for the price overall."
            </p>
            <div style="margin-top:12px;">
                <span class="badge-real">✅ REAL</span>
                <span style="color:#00ff64; margin-left:12px; font-size:0.9rem;">Suspicion: 12/100</span>
            </div>
        </div>''',
        unsafe_allow_html=True,
    )

# ============================================================
# PIPELINE OVERVIEW
# ============================================================

st.markdown('<br>', unsafe_allow_html=True)
st.markdown('---')
st.markdown(
    '<h2 style="text-align:center; color:#00d4ff; font-family:Orbitron,sans-serif; '
    'font-size:1.1rem; margin-bottom:24px;">🔬 Detection Pipeline</h2>',
    unsafe_allow_html=True,
)

pipeline_html = '''
<div style="display:flex; align-items:center; justify-content:center; 
            flex-wrap:wrap; gap:10px; margin-bottom:30px;">
    <div style="background:rgba(0,20,50,0.8); border:1px solid rgba(0,212,255,0.4); 
                border-radius:10px; padding:12px 20px; text-align:center; min-width:110px;">
        <p style="font-size:1.4rem; margin:0;">📝</p>
        <p style="color:#00d4ff; font-size:0.8rem; margin:4px 0 0; font-weight:600;">Raw Review</p>
    </div>
    <span style="color:#00d4ff; font-size:1.5rem;">→</span>
    <div style="background:rgba(0,20,50,0.8); border:1px solid rgba(0,212,255,0.4); 
                border-radius:10px; padding:12px 20px; text-align:center; min-width:110px;">
        <p style="font-size:1.4rem; margin:0;">🧹</p>
        <p style="color:#00d4ff; font-size:0.8rem; margin:4px 0 0; font-weight:600;">Preprocess</p>
    </div>
    <span style="color:#00d4ff; font-size:1.5rem;">→</span>
    <div style="background:rgba(0,20,50,0.8); border:1px solid rgba(0,212,255,0.4); 
                border-radius:10px; padding:12px 20px; text-align:center; min-width:110px;">
        <p style="font-size:1.4rem; margin:0;">🔢</p>
        <p style="color:#00d4ff; font-size:0.8rem; margin:4px 0 0; font-weight:600;">TF-IDF</p>
    </div>
    <span style="color:#00d4ff; font-size:1.5rem;">→</span>
    <div style="background:rgba(0,20,50,0.8); border:1px solid rgba(0,212,255,0.4); 
                border-radius:10px; padding:12px 20px; text-align:center; min-width:110px;">
        <p style="font-size:1.4rem; margin:0;">🤖</p>
        <p style="color:#00d4ff; font-size:0.8rem; margin:4px 0 0; font-weight:600;">ML Model</p>
    </div>
    <span style="color:#00d4ff; font-size:1.5rem;">→</span>
    <div style="background:rgba(0,20,50,0.8); border:1px solid rgba(0,212,255,0.4); 
                border-radius:10px; padding:12px 20px; text-align:center; min-width:110px;">
        <p style="font-size:1.4rem; margin:0;">📊</p>
        <p style="color:#00d4ff; font-size:0.8rem; margin:4px 0 0; font-weight:600;">Score</p>
    </div>
    <span style="color:#00d4ff; font-size:1.5rem;">→</span>
    <div style="background:rgba(0,20,50,0.8); border:1px solid rgba(0,212,255,0.4); 
                border-radius:10px; padding:12px 20px; text-align:center; min-width:110px;">
        <p style="font-size:1.4rem; margin:0;">💡</p>
        <p style="color:#00d4ff; font-size:0.8rem; margin:4px 0 0; font-weight:600;">Explain</p>
    </div>
</div>
'''
st.markdown(pipeline_html, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================

st.markdown('---')
st.markdown(
    '''<div style="text-align:center; color:rgba(224,224,224,0.4); font-size:0.85rem; padding:20px 0;">
        <p>🛡️ <b>FakeShield AI</b> — Built with Python, NLTK, Scikit-learn & Streamlit</p>
        <p>Open-source · Free · No paid APIs · Deployable on Streamlit Cloud</p>
    </div>''',
    unsafe_allow_html=True,
)
