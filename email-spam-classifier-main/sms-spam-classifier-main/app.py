import streamlit as st
import pickle
import string
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# --- Text Cleaning ---
def transform_text(text):
    text = text.lower()                           # Lowercase
    text = re.sub(r'\W', ' ', text)               # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()      # Remove extra spaces
    words = text.split()
    filtered = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(filtered)

# --- Load Model and Vectorizer ---
tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

# --- Streamlit UI ---
st.title("Email / SMS Spam Classifier")

input_sms = st.text_area("Enter the message")

if st.button('Predict'):
    # 1. Preprocess
    transformed_sms = transform_text(input_sms)

    # 2. Vectorize
    vector_input = tfidf.transform([transformed_sms])

    # 3. Predict
    result = model.predict(vector_input)[0]

    # 4. Output
    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")
