import streamlit as st
import joblib
import time

# Load saved model and vectorizer
model = joblib.load('spam_classifier_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Page configuration
st.set_page_config(
    page_title="📧 Spam/Ham Email Classifier",
    page_icon="📧",
    layout="centered"
)

# Sidebar info
st.sidebar.title("About")
st.sidebar.info(
    """
    This is a **Spam vs Ham Email Classifier** using Machine Learning.
    
    - Ham emails are normal emails ✅  
    - Spam emails are dangerous/unwanted emails ⚠️  
    - ML Model: Logistic Regression  
    - TF-IDF Vectorizer for text features
    """
)

# Main header
st.title("📧 Spam vs Ham Email Classifier")
st.subheader("Paste your email below to classify it")

# Input section
user_input = st.text_area(
    "Type or paste your email here:",
    placeholder="Subject: ...\nBody: ..."
)

# Predict button
if st.button("Predict"):
    if user_input.strip() != "":
        # Transform input and predict
        input_features = vectorizer.transform([user_input])
        prediction = model.predict(input_features)

        # Display results in columns
        col1, col2 = st.columns(2)

        if prediction[0] == 1:
            # Ham Email
            with col1:
                st.success("✅ This is a Ham Email.")
            with col2:
                st.balloons()  # Professional rising balloons
        else:
            # Spam Email
            with col1:
                st.error("⚠️ This is a Spam Email!")
                st.warning("Be careful! ⚠️")
            with col2:
                # Fire rising simulation
                fire_placeholder = st.empty()
                fire_emojis = ["🔥", "🔥🔥", "🔥🔥🔥"]
                for i in range(15):  # number of rising steps
                    fire_placeholder.markdown(" " * (15 - i) + fire_emojis[i % 3], unsafe_allow_html=True)
                    time.sleep(0.15)

        # Extra info
        st.markdown("---")
        st.info(
            """
            **How it works:**  
            1. The email text is converted into numerical features using **TF-IDF Vectorizer**  
            2. Logistic Regression model predicts whether it's Ham or Spam  
            3. Fun animation shows result: Balloons for Ham, Rising Fire for Spam
            """
        )
    else:
        st.warning("⚠️ Please enter an email to classify!")

