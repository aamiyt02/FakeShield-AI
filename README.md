# 🛡️ FakeShield AI
### AI-Powered Fake Review Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-F7931E?logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.8-green)
![License](https://img.shields.io/badge/License-MIT-blue)
![Free](https://img.shields.io/badge/Cost-100%25%20Free-00d4ff)

**Detect fake, real, and suspicious product reviews using NLP + Machine Learning.**

*Completely free. No paid APIs. Deployable on Streamlit Cloud.*

</div>

---

## 📸 Screenshots

> Launch the app to see the full dark cybersecurity UI with glassmorphism cards, neon accents, and interactive Plotly charts.

---

## 🎯 What It Does

FakeShield AI analyzes product reviews (Amazon, Flipkart, etc.) and determines:

| Output | Description |
|--------|-------------|
| 🚨 **Fake** | Review is likely artificially generated or incentivized |
| ✅ **Real** | Review shows authentic customer feedback patterns |
| ⚠️ **Suspicious** | Review has some red flags but isn't definitively fake |
| 📊 **Suspicion Score** | 0–100 composite score (higher = more suspicious) |
| 📈 **Authenticity Score** | 0–100 inverse of suspicion score |
| 💬 **Sentiment** | Positive / Neutral / Negative with polarity values |
| 💡 **AI Explanation** | Human-readable explanation of why it was flagged |

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | Streamlit |
| **Backend** | Python 3.10+ |
| **ML** | Scikit-learn (Logistic Regression, Random Forest, Naive Bayes) |
| **NLP** | NLTK, TextBlob |
| **Vectorization** | TF-IDF (unigrams + bigrams) |
| **Charts** | Plotly, Matplotlib, WordCloud |
| **Model Storage** | Joblib |
| **Deployment** | Streamlit Cloud |

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/fakeshield-ai.git
cd fakeshield-ai
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the ML Models
```bash
python train_model.py
```
> This creates a synthetic dataset and trains 3 ML models. Only needed once.
> You can also pass your own CSV: `python train_model.py path/to/reviews.csv`

### 4. Launch the App
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📁 Project Structure

```
fake-review-detector/
│
├── app.py                    # 🏠 Home page (Streamlit entry point)
├── train_model.py            # 🤖 ML training pipeline
├── preprocess.py             # 🧹 NLP preprocessing functions
├── requirements.txt          # 📦 Python dependencies
├── style.css                 # 🎨 Custom dark theme CSS
├── README.md                 # 📖 This file
│
├── pages/                    # 📄 Streamlit multipage app
│   ├── 1_🔍_Review_Analyzer.py   # Main analysis page
│   ├── 2_📊_Dashboard.py         # Analytics dashboard
│   ├── 3_🧠_Model_Insights.py    # ML explanation + metrics
│   ├── 4_📦_Bulk_Analysis.py     # CSV bulk analysis
│   └── 5_ℹ️_About.py            # About & tech stack
│
├── utils/                    # 🛠️ Utility modules
│   ├── __init__.py
│   ├── analyzer.py           # Core analysis engine
│   └── charts.py             # Plotly chart generators
│
├── data/                     # 📊 Dataset storage
│   └── training_data.csv     # Generated after train_model.py
│
├── models/                   # 💾 Saved ML artifacts
│   ├── all_models.pkl        # All trained models
│   ├── tfidf_vectorizer.pkl  # Fitted TF-IDF vectorizer
│   ├── feature_scaler.pkl    # MinMaxScaler for handcrafted features
│   └── metrics.json          # Evaluation metrics
│
└── assets/                   # 🖼️ Images and static assets
```

---

## 🔬 Detection Pipeline

```
Raw Review → Preprocess → TF-IDF + Handcrafted Features → ML Model → Suspicion Score → AI Explanation
```

### Preprocessing Steps
1. Lowercase all text
2. Remove URLs, punctuation, numbers
3. Tokenize with NLTK
4. Remove English stopwords
5. Apply Porter stemming

### Handcrafted Features Extracted
| Feature | Description |
|---------|-------------|
| `word_count` | Total word count |
| `char_len` | Character length |
| `uppercase_ratio` | Fraction of uppercase letters |
| `exclamation_count` | Number of `!` characters |
| `question_count` | Number of `?` characters |
| `repeated_words` | Count of words appearing 3+ times |
| `promo_count` | Promotional phrases detected |
| `all_caps_words` | ALL-CAPS words (>2 chars) |
| `avg_word_len` | Average word length |
| `sentence_count` | Number of sentences |
| `unique_word_ratio` | Vocabulary diversity (unique/total) |

---

## 📊 Using Your Own Dataset

Place a CSV file with these columns in the `data/` folder:

```csv
review,label
"This product is amazing!!!",fake
"Decent quality, works as expected.",real
```

Then train with:
```bash
python train_model.py data/your_dataset.csv
```

### Recommended Free Datasets (Kaggle)
- [Amazon Product Reviews](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews)
- [Fake Reviews Dataset](https://www.kaggle.com/search?q=fake+reviews)
- [Yelp Reviews](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset)

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push your project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select the repository and set **Main file path** to `app.py`
5. Click **Deploy**

> **Note**: Add `python train_model.py` to a startup script or use `@st.cache_resource` to auto-train on first launch.

---

## 🧠 Model Performance

After training, evaluation metrics are saved to `models/metrics.json`. Typical performance on balanced data:

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression | ~87% | ~0.87 |
| Random Forest | ~85% | ~0.85 |
| Naive Bayes | ~82% | ~0.82 |

> Performance varies significantly with dataset quality and size.

---

## 🔮 Future Improvements

- [ ] BERT/transformer embeddings for better accuracy
- [ ] Browser extension for real-time Amazon scanning  
- [ ] REST API endpoint for third-party integration
- [ ] Multilingual support (Hindi, Spanish, French)
- [ ] Persistent review history database
- [ ] User authentication and review bookmarking
- [ ] Chatbot assistant for guided analysis

---

## 📜 License

MIT License — free to use, modify, and distribute.

---

## ⚠️ Disclaimer

FakeShield AI is an educational and research tool. Predictions are probabilistic and not guaranteed to be 100% accurate. Do not use as the sole basis for purchasing decisions. Not affiliated with Amazon, Flipkart, or any other platform.

---

<div align="center">
Built with ❤️ using Python, NLTK, Scikit-learn & Streamlit
</div>
