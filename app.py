import streamlit as st
import numpy as np
import tensorflow as tf
import pickle
import time
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')

# Page Configuration
st.set_page_config(
    page_title="RNN Keyword Extractor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for UI improvement without visual charts/plots
st.markdown("""
<style>
    /* Clean Professional Header */
    .header-text {
        text-align: center;
        margin-bottom: 0.5rem;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #2c3e50;
        font-weight: 700;
        font-size: 2.8rem;
    }
    .sub-header {
        text-align: center;
        font-size: 1.1rem;
        color: #636e72;
        margin-bottom: 2rem;
    }
    
    /* Minimal Keyword Badges */
    .keyword-badge {
        display: inline-block;
        padding: 6px 16px;
        font-size: 15px;
        font-weight: 500;
        color: white;
        background-color: #0984e3;
        border-radius: 4px;
        margin: 5px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        cursor: default;
    }
    .keyword-badge:hover {
        background-color: #74b9ff;
    }
    
    /* Standard Button Styling */
    div.stButton > button:first-child {
        background-color: #0984e3;
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
        transition: background-color 0.2s ease;
        width: 100%;
        margin-top: 10px;
    }
    div.stButton > button:first-child:hover {
        background-color: #74b9ff;
        color: white;
    }
    
    /* Credits Footer */
    .credits-footer {
        text-align: center;
        padding: 1.5rem;
        margin-top: 3rem;
        border-top: 1px solid #e0e0e0;
        color: #7f8c8d;
        font-size: 0.95rem;
    }
    .author-name {
        color: #2d3436;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Globals and hyperparams
MAX_SEQ_LENGTH = 50

@st.cache_resource()
def load_resources():
    try:
        model = tf.keras.models.load_model('keyword_rnn_model.h5')
        with open('tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
        return model, tokenizer
    except Exception as e:
        return None, None

def preprocess_text(text):
    # Split text into tokens using NLTK
    words = nltk.word_tokenize(text)
    return words

def extract_keywords(model, tokenizer, text, threshold=0.5):
    # Tokenize words to match real input
    words = preprocess_text(text.lower())
    
    # Text to Num Seq
    seq = tokenizer.texts_to_sequences([" ".join(words)])
    
    # Pad sequences
    padded_seq = pad_sequences(seq, maxlen=MAX_SEQ_LENGTH, padding='post', truncating='post')
    
    # Predict output
    predictions = model.predict(padded_seq, verbose=0)[0] # Shape (MAX_SEQ_LENGTH, 1)

    extracted = []
    
    for i in range(min(len(words), MAX_SEQ_LENGTH)):
        score = predictions[i][0]
        if score > threshold:
             extracted.append(words[i])
             
    # Combine consecutive keywords into phrases if they are adjacent
    phrases = []
    temp_phrase = []
    
    for i in range(min(len(words), MAX_SEQ_LENGTH)):
        score = predictions[i][0]
        if score > threshold:
             temp_phrase.append(words[i])
        else:
             if temp_phrase:
                 phrases.append(" ".join(temp_phrase))
                 temp_phrase = []
    if temp_phrase:
        phrases.append(" ".join(temp_phrase))
                 
    return phrases

# UI Header Section
st.markdown("<h1 class='header-text'>Keyword Extraction Model</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Recurrent Neural Network (Bi-LSTM) based keyword extraction from sequence data.</p>", unsafe_allow_html=True)

st.divider()

# Model Loading Module
model, tokenizer = load_resources()

if model is None or tokenizer is None:
    st.error("Model or Tokenizer missing! Please generate them by running `python keyword_model.py` in your terminal.")
    st.stop()
else:
    st.success("Deep Learning Engine is online and ready.")
    st.markdown("<br>", unsafe_allow_html=True)

# Two Column Workspace Structure
col1, col2 = st.columns([1.1, 0.9], gap="large")

with col1:
    st.markdown("### Text Input Sequence")
    
    sample_options = [
        "--- Write Custom Input ---",
        "Convolutional neural networks excel at computer vision and image processing.",
        "Generative adversarial networks synthesize highly realistic images.",
        "Natural language processing enables keyword extraction algorithms.",
        "Gradient descent is the primary optimization routine for neural network architectures."
    ]
    selected_sample = st.selectbox("Quick Test Samples", sample_options)
    
    default_text = "" if selected_sample == "--- Write Custom Input ---" else selected_sample
    
    user_input = st.text_area(
        "Sequence Input:", 
        value=default_text,
        height=140, 
        placeholder="Type or paste your data sequence here...",
        label_visibility="collapsed"
    )
    
    threshold_slider = st.slider(
        "Semantic Confidence Threshold", 
        min_value=0.1, max_value=0.9, value=0.5, step=0.05,
        help="Higher values require the deep learning model to be more confident before extracting a token as a keyword."
    )
    
    extract_btn = st.button("Extract Keywords")

with col2:
    st.markdown("### Inferred Keywords")
    
    # Minimal static box for structure
    container = st.container(border=True)
    
    with container:
        if extract_btn:
            if not user_input.strip():
                st.warning("Please input sequence data for the model to analyze.")
            else:
                with st.spinner("Analyzing text sequence..."):
                    # Add an impressive progress / loading animation for presentation
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.markdown("⏬ **Step 1:** Initializing Bi-LSTM Sequence Extractor...")
                    progress_bar.progress(20)
                    time.sleep(0.4)
                    
                    status_text.markdown("✂️ **Step 2:** Tokenizing NLTK sequences structure...")
                    progress_bar.progress(50)
                    time.sleep(0.4)
                    
                    status_text.markdown("🧠 **Step 3:** Executing Deep Learning Forward Pass...")
                    progress_bar.progress(85)
                    time.sleep(0.5)
                    
                    # Real extraction logic
                    keywords = extract_keywords(model, tokenizer, user_input, threshold=threshold_slider)
                    
                    progress_bar.progress(100)
                    status_text.markdown("✅ **Status:** Extraction protocols completed.")
                    time.sleep(0.4)
                    
                    # Clear animation variables
                    status_text.empty()
                    progress_bar.empty()
                    
                st.caption(f"**Tokens processed:** {len(user_input.split())}")
                if not keywords:
                    st.info("No definitive keywords surpassed the confidence threshold. Try lowering the threshold or providing more context.")
                else:
                    st.markdown("#### Extracted Terms:")
                    # Deduplicate and sort keywords
                    unique_kws = sorted(list(set(keywords)))
                    for kw in unique_kws:
                        st.markdown(f"<span class='keyword-badge'>{kw.title()}</span>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='padding:40px; text-align:center; color:#b2bec3;'>Awaiting input sequence...</div>", unsafe_allow_html=True)

# Footers / Credits Section
st.markdown("""
<br><br>
<div class='credits-footer'>
    Deep Learning Keyword Extraction Module <br>
    Developed by <span class='author-name'>Samarth Sharma</span> | Reg. No: <b>241306073</b>
</div>
""", unsafe_allow_html=True)