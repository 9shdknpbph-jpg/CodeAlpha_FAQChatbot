import streamlit as st
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI FAQ Chatbot", page_icon="🤖")
st.title("🤖 AI FAQ Chatbot")
st.write("కోర్సులు, ఇంటర్న్‌షిప్ లేదా టెక్నాలజీ గురించి మీ ప్రశ్నను ఇక్కడ అడగండి!")

faqs = {
    "What is Artificial Intelligence?": "Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think, learn, and solve problems.",
    "What is Machine Learning?": "Machine Learning is a subset of AI that allows computers to learn from data and improve their performance without being explicitly programmed.",
    "What is CodeAlpha?": "CodeAlpha is a software development company that offers hands-on internships in domains like Artificial Intelligence, Web Development, Cybersecurity, and Data Science.",
    "How many tasks are required for the CodeAlpha internship?": "You need to complete a minimum of 2 or 3 tasks out of the 4 assigned tasks to successfully earn your completion certificate.",
    "Will I get a certificate after completing the internship?": "Yes, after completing the required tasks and submitting them via the official form, you will receive a QR-verified Completion Certificate.",
    "What programming language is best for AI?": "Python is the most popular programming language for AI and Machine Learning because of its simple syntax and rich libraries like TensorFlow, PyTorch, and scikit-learn.",
    "What is NLP?": "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and generate human language.",
    "How does this chatbot work?": "This chatbot uses text preprocessing and TF-IDF with Cosine Similarity to match your question with the closest FAQ in its database.",
    "What is Streamlit?": "Streamlit is an open-source Python framework that makes it fast and easy to build interactive web applications for AI and data science projects.",
    "Where should I upload my project code?": "You should upload your complete source code to a public GitHub repository named CodeAlpha_ProjectName.",
    "Do I need to post a video on LinkedIn?": "Yes, you must post a short video explanation of your project on LinkedIn along with your GitHub repository link and tag @CodeAlpha.",
    "Hi / Hello": "Hello! I am your FAQ Chatbot. Ask me anything about AI, Python, or the CodeAlpha internship!"
}

questions = list(faqs.keys())
answers = list(faqs.values())

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    return " ".join(tokens)

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("మీ ప్రశ్నను ఇక్కడ టైప్ చేయండి (ఉదా: What is NLP?)..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    processed_input = preprocess(user_input)
    user_vec = vectorizer.transform([processed_input])
    similarities = cosine_similarity(user_vec, tfidf_matrix)
    best_match_idx = similarities.argmax()
    highest_score = similarities[0, best_match_idx]

    if highest_score > 0.15:
        bot_response = answers[best_match_idx]
    else:
        bot_response = "క్షమించండి, ఆ ప్రశ్నకు నా దగ్గర సమాధానం లేదు. దయచేసి AI, Python, లేదా CodeAlpha గురించి అడగండి!"

    st.session_state.messages.append({"role": "assistant", "content": bot_response})
    with st.chat_message("assistant"):
        st.markdown(bot_response)
