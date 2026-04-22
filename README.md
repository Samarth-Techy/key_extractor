# Deep Learning Keyword Extraction Model Using RNN

This project implements a real Bidirectional LSTM (Recurrent Neural Network) to perform sequence labeling to extract keywords from raw text. It also features a clean, professional, visualization-free Streamlit UI.

## Getting Started

Follow these steps to generate and run the deep learning application.

### 1. Install Dependencies
Make sure you have a suitable Python environment. Install the packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

*(Note: NLTK will download the `punkt` tokenizer tokenizer model automatically in `app.py` if not already installed).*

### 2. Train and Build the RNN Model
Since this uses a true deep learning architecture, you need to execute `keyword_model.py` to compile the TF/Keras model and build the sequence tokenizers.
*(Currently, it uses dummy labeled data. Open `keyword_model.py` and replace `generate_dummy_data()` to connect to your final CSV/JSON dataset.)*

Run the script to train:
```bash
python keyword_model.py
```
This script will produce `keyword_rnn_model.h5` and `tokenizer.pickle` in your project folder.

### 3. Launch the Professional Web App Structure (UI)
Start the Streamlit deployment engine which connects the UI components directly to the TensorFlow inference model outputs:
```bash
streamlit run app.py
```

### Features:
- Fully functional Bidirectional LSTM architecture with custom Embeddings logic.
- Real-time text sequence tokenizer integrations.
- Pure prediction capabilities — zero graphic visualizations, charts or visual bloat.
- Easily adaptable interface that scores outputs and renders interactive colored tag badges depending on probability thresholds.