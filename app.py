import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")

st.title("📧 Spam Email Detection")
st.write("Enter an email message to check whether it is spam.")

user_input = st.text_area("Email content", height=150)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        text_vector = vectorizer.transform([user_input])
        prediction = model.predict(text_vector)

        if prediction[0] == 1:
            st.error("🚨 SPAM EMAIL")
        else:
            st.success("✅ NOT SPAM")
