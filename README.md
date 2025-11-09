# 📰 Fake News Detector (BERT + Streamlit)

A machine learning project that detects whether a news article is **real** or **fake** using a **fine-tuned BERT model** and an interactive **Streamlit app**.

---

## 🛠 How It Works

1. **Data Loading**  
   The project uses a Kaggle dataset containing real and fake news articles.  
   The dataset is automatically downloaded using `kagglehub`.

2. **Model Training**  
   - Text data is preprocessed and tokenized.
   - A `bert-base-uncased` model is fine-tuned for binary classification (real vs. fake).
   - The trained model and tokenizer are saved locally.

3. **Prediction App**  
   - A simple Streamlit UI (`app.py`) lets users paste an article.
   - The app loads the saved model and outputs:
     - Whether the news seems **FAKE** or **REAL**
     - A confidence score

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python main.py

# Launch the app
streamlit run app.py
