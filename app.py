import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model and tokenizer
model_path = "./bert_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

st.title("📰 Fake News Detector App (BERT-Powered)")
st.write("Enter a news article below to check if it's real or fake.")

news_text = st.text_area("News Article Text", height=250)

if st.button("Predict"):
    if news_text:
        inputs = tokenizer(news_text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            prediction = torch.softmax(outputs.logits, dim=-1).numpy()[0]

        fake_prob, real_prob = prediction

        if real_prob > fake_prob:
            st.success(f"✅ REAL News (Confidence: {real_prob:.2f})")
        else:
            st.error(f"🚨 FAKE News (Confidence: {fake_prob:.2f})")
    else:
        st.warning("Please enter some text to analyze.")
