"""
utils/charts.py
===============
Chart generation utilities for FakeShield AI dashboard.
All charts use Plotly for interactivity with dark cybersecurity theme.
"""

import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from wordcloud import WordCloud
import io
import base64
from PIL import Image


# ============================================================
# THEME CONSTANTS
# ============================================================

DARK_BG   = '#020818'
CARD_BG   = 'rgba(0,20,50,0.7)'
NEON_CYAN = '#00d4ff'
NEON_BLUE = '#0066ff'
FAKE_RED  = '#ff3232'
REAL_GRN  = '#00ff64'
SUSP_ORG  = '#ffa500'

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,10,30,0.6)',
    font=dict(family='Inter, sans-serif', color='#e0e0e0'),
    margin=dict(l=20, r=20, t=40, b=20),
)


def _apply_dark_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent dark theme to any Plotly figure."""
    fig.update_layout(**PLOTLY_LAYOUT)
    fig.update_xaxes(
        gridcolor='rgba(0,212,255,0.1)',
        zerolinecolor='rgba(0,212,255,0.2)',
    )
    fig.update_yaxes(
        gridcolor='rgba(0,212,255,0.1)',
        zerolinecolor='rgba(0,212,255,0.2)',
    )
    return fig


# ============================================================
# GAUGE CHART – Fake Probability
# ============================================================

def create_gauge_chart(score: int, label: str = 'Suspicion Score') -> go.Figure:
    """
    Create a neon-styled gauge (risk meter) for suspicion score.

    Args:
        score: 0–100 integer.
        label: Chart title.
    """
    color = (
        FAKE_RED  if score >= 65 else
        SUSP_ORG  if score >= 35 else
        REAL_GRN
    )

    fig = go.Figure(go.Indicator(
        mode='gauge+number+delta',
        value=score,
        title={'text': label, 'font': {'size': 16, 'color': NEON_CYAN}},
        number={'font': {'size': 36, 'color': color}, 'suffix': '/100'},
        gauge={
            'axis': {
                'range': [0, 100],
                'tickwidth': 1,
                'tickcolor': 'rgba(0,212,255,0.4)',
                'tickfont': {'color': '#e0e0e0'},
            },
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': 'rgba(0,10,30,0.8)',
            'borderwidth': 1,
            'bordercolor': 'rgba(0,212,255,0.3)',
            'steps': [
                {'range': [0, 35],  'color': 'rgba(0,255,100,0.15)'},
                {'range': [35, 65], 'color': 'rgba(255,165,0,0.15)'},
                {'range': [65, 100],'color': 'rgba(255,50,50,0.15)'},
            ],
            'threshold': {
                'line': {'color': color, 'width': 3},
                'thickness': 0.8,
                'value': score,
            },
        },
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=300,
    )
    return fig


# ============================================================
# PIE CHART – Fake vs Real distribution
# ============================================================

def create_distribution_pie(fake_count: int, real_count: int,
                             suspicious_count: int = 0) -> go.Figure:
    """Pie chart showing the distribution of review labels."""
    labels = ['Fake', 'Real', 'Suspicious']
    values = [fake_count, real_count, suspicious_count]
    colors = [FAKE_RED, REAL_GRN, SUSP_ORG]

    # Filter out zero categories
    filtered = [(l, v, c) for l, v, c in zip(labels, values, colors) if v > 0]
    if not filtered:
        filtered = [('No Data', 1, NEON_CYAN)]

    labels, values, colors = zip(*filtered)

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(
            colors=colors,
            line=dict(color=DARK_BG, width=3),
        ),
        textinfo='label+percent',
        textfont=dict(size=13, color='#e0e0e0'),
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text='Review Label Distribution',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        showlegend=True,
        legend=dict(
            font=dict(color='#e0e0e0'),
            bgcolor='rgba(0,0,0,0)',
        ),
        height=350,
        annotations=[dict(
            text=f'Total<br>{sum(values)}',
            x=0.5, y=0.5,
            font=dict(size=14, color=NEON_CYAN),
            showarrow=False,
        )],
    )
    return fig


# ============================================================
# BAR CHART – Sentiment distribution
# ============================================================

def create_sentiment_bar(pos: int, neu: int, neg: int) -> go.Figure:
    """Horizontal bar chart for sentiment breakdown."""
    categories = ['Positive', 'Neutral', 'Negative']
    values     = [pos, neu, neg]
    colors     = [REAL_GRN, NEON_CYAN, FAKE_RED]

    fig = go.Figure(go.Bar(
        x=values,
        y=categories,
        orientation='h',
        marker=dict(
            color=colors,
            opacity=0.85,
            line=dict(color='rgba(0,212,255,0.3)', width=1),
        ),
        text=values,
        textposition='outside',
        textfont=dict(color='#e0e0e0'),
        hovertemplate='<b>%{y}</b>: %{x} reviews<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text='Sentiment Distribution',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        xaxis_title='Count',
        height=300,
    )
    return fig


# ============================================================
# HISTOGRAM – Review length distribution
# ============================================================

def create_length_histogram(lengths: list) -> go.Figure:
    """Histogram of review word counts."""
    fig = go.Figure(go.Histogram(
        x=lengths,
        nbinsx=20,
        marker=dict(
            color=NEON_BLUE,
            opacity=0.8,
            line=dict(color=NEON_CYAN, width=1),
        ),
        hovertemplate='Length: %{x}<br>Count: %{y}<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text='Review Length Distribution (Words)',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        xaxis_title='Word Count',
        yaxis_title='Number of Reviews',
        height=300,
    )
    return fig


# ============================================================
# HISTOGRAM – Confidence scores
# ============================================================

def create_confidence_histogram(scores: list) -> go.Figure:
    """Histogram of ML confidence scores."""
    fig = go.Figure(go.Histogram(
        x=scores,
        nbinsx=20,
        marker=dict(
            color=SUSP_ORG,
            opacity=0.8,
            line=dict(color=NEON_CYAN, width=1),
        ),
        hovertemplate='Confidence: %{x}%<br>Count: %{y}<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text='Suspicion Score Distribution',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        xaxis_title='Suspicion Score',
        yaxis_title='Count',
        height=300,
    )
    return fig


# ============================================================
# BAR CHART – Top suspicious words
# ============================================================

def create_top_words_chart(word_freq: dict, n: int = 15) -> go.Figure:
    """Horizontal bar chart of top suspicious words."""
    if not word_freq:
        word_freq = {'no data': 1}

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:n]
    words, counts = zip(*sorted_words)

    fig = go.Figure(go.Bar(
        x=counts,
        y=words,
        orientation='h',
        marker=dict(
            color=counts,
            colorscale=[[0, '#003366'], [0.5, NEON_BLUE], [1, FAKE_RED]],
            showscale=False,
            line=dict(color='rgba(0,212,255,0.3)', width=1),
        ),
        text=counts,
        textposition='outside',
        textfont=dict(color='#e0e0e0'),
        hovertemplate='<b>%{y}</b>: %{x} occurrences<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text=f'Top {n} Most Detected Suspicious Words',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        xaxis_title='Occurrences',
        height=420,
    )
    return fig


# ============================================================
# CONFUSION MATRIX HEATMAP
# ============================================================

def create_confusion_matrix(cm: list, labels: list = None) -> go.Figure:
    """
    Heatmap visualization of the confusion matrix.

    Args:
        cm:     2D list [[TP, FP], [FN, TN]] for labels ['fake', 'real']
        labels: Class labels.
    """
    if labels is None:
        labels = ['Fake', 'Real']

    cm_array = np.array(cm)

    fig = go.Figure(go.Heatmap(
        z=cm_array,
        x=[f'Predicted {l}' for l in labels],
        y=[f'Actual {l}' for l in labels],
        colorscale=[
            [0, 'rgba(0,20,50,0.9)'],
            [0.5, f'rgba(0,100,200,0.7)'],
            [1, NEON_CYAN],
        ],
        showscale=True,
        text=cm_array,
        texttemplate='%{text}',
        textfont=dict(size=20, color='white'),
        hoverongaps=False,
        hovertemplate='%{y}<br>%{x}<br>Count: %{z}<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text='Confusion Matrix',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        height=350,
    )
    return fig


# ============================================================
# WORD CLOUD
# ============================================================

def create_wordcloud(text: str, max_words: int = 80) -> str:
    """
    Generate a neon-styled word cloud from review text.
    Returns base64-encoded PNG string.

    Args:
        text: Concatenated review text.
        max_words: Maximum words to show.
    """
    if not text.strip():
        text = "no reviews available yet"

    # Neon color function
    def neon_color(word, font_size, position, orientation, random_state=None, **kwargs):
        hues = [185, 200, 210, 220, 240]  # Cyan/blue hues
        import random
        h = random.choice(hues)
        s = random.randint(70, 100)
        l = random.randint(50, 75)
        return f'hsl({h},{s}%,{l}%)'

    wc = WordCloud(
        width=900,
        height=400,
        background_color='#020818',
        color_func=neon_color,
        max_words=max_words,
        prefer_horizontal=0.85,
        collocations=False,
        font_path=None,
    )

    try:
        wc.generate(text)
    except Exception:
        wc.generate("sample review text visualization placeholder")

    # Save to buffer
    buf = io.BytesIO()
    plt.figure(figsize=(11, 5), facecolor='#020818')
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(buf, format='png', bbox_inches='tight',
                facecolor='#020818', dpi=150)
    plt.close()
    buf.seek(0)

    img_b64 = base64.b64encode(buf.getvalue()).decode()
    return f'data:image/png;base64,{img_b64}'


# ============================================================
# RADAR CHART – Review feature profile
# ============================================================

def create_feature_radar(raw_features: dict) -> go.Figure:
    """Radar chart showing key features of a single review."""
    # Normalise each feature to 0–100 range
    feature_map = {
        'Length Score':         min(raw_features.get('word_count', 0) / 2, 100),
        'CAPS Usage':           raw_features.get('uppercase_ratio', 0) * 500,
        'Exclamation':          min(raw_features.get('exclamation_count', 0) * 15, 100),
        'Promo Language':       min(raw_features.get('promo_count', 0) * 20, 100),
        'Repeated Words':       min(raw_features.get('repeated_words', 0) * 15, 100),
        'Vocab Diversity':      raw_features.get('unique_word_ratio', 1.0) * 100,
    }

    categories = list(feature_map.keys())
    values     = list(feature_map.values())
    # Close the loop
    categories += [categories[0]]
    values     += [values[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        fillcolor='rgba(0,212,255,0.15)',
        line=dict(color=NEON_CYAN, width=2),
        marker=dict(color=NEON_CYAN, size=6),
        hovertemplate='<b>%{theta}</b>: %{r:.1f}<extra></extra>',
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(color='rgba(224,224,224,0.6)', size=9),
                gridcolor='rgba(0,212,255,0.15)',
                linecolor='rgba(0,212,255,0.2)',
            ),
            angularaxis=dict(
                tickfont=dict(color='#e0e0e0', size=11),
                gridcolor='rgba(0,212,255,0.15)',
                linecolor='rgba(0,212,255,0.2)',
            ),
            bgcolor='rgba(0,10,30,0.5)',
        ),
        title=dict(
            text='Review Feature Profile',
            font=dict(size=15, color=NEON_CYAN),
            x=0.5,
        ),
        height=380,
        showlegend=False,
    )
    return fig
