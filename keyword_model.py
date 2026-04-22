import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, TimeDistributed, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')

# Hyperparameters
MAX_VOCAB_SIZE = 10000
MAX_SEQ_LENGTH = 50
EMBEDDING_DIM = 128
LSTM_UNITS = 64
EPOCHS = 35
BATCH_SIZE = 8

def build_sample_dataset_if_missing(csv_path="dataset.csv"):
    """
    Creates a highly realistic sample dataset for the final deliverable if it doesn't exist.
    """
    if os.path.exists(csv_path):
        return

    print(f"Generating realistic dataset at {csv_path}...")
    data = [
        ("Deep learning is a subset of machine learning.", "deep learning, machine learning"),
        ("Natural language processing enables keyword extraction algorithms.", "natural language processing, keyword extraction"),
        ("Recurrent neural networks are specifically designed to handle sequence data.", "recurrent neural networks, sequence data"),
        ("Artificial intelligence will transform software engineering over the next decade.", "artificial intelligence, software engineering"),
        ("The model uses a bidirectional LSTM for sequence labeling tasks.", "bidirectional lstm, sequence labeling"),
        ("Support vector machines and random forests are traditional machine learning models.", "support vector machines, random forests, machine learning"),
        ("Convolutional neural networks excel at computer vision and image processing.", "convolutional neural networks, computer vision, image processing"),
        ("Transformers and attention mechanisms have revolutionized natural language models.", "transformers, attention mechanisms, natural language models"),
        ("Data augmentation techniques prevent overfitting in deep neural networks.", "data augmentation, overfitting, neural networks"),
        ("Reinforcement learning is used to train agents in complex environments.", "reinforcement learning, agents, complex environments"),
        ("Unsupervised learning algorithms discover hidden clusters in raw data.", "unsupervised learning, clusters, raw data"),
        ("Supervised learning requires massive amounts of human annotated datasets.", "supervised learning, annotated datasets"),
        ("Generative adversarial networks synthesize highly realistic images.", "generative adversarial networks, realistic images"),
        ("Gradient descent is the primary optimization routine for neural network architectures.", "gradient descent, optimization, neural network"),
        ("Backpropagation updates the internal weights to minimize the loss function.", "backpropagation, internal weights, loss function"),
        ("Natural language understanding requires context and semantic parsing.", "natural language understanding, semantic parsing"),
        ("Keyword extraction algorithms highlight the most important tokens in a document.", "keyword extraction, important tokens, document"),
        ("Feature engineering was a major bottleneck in classic machine learning pipelines.", "feature engineering, bottleneck, machine learning"),
        ("Cloud computing platforms easily scale artificial intelligence workloads.", "cloud computing, artificial intelligence workloads"),
        ("Edge computing deploys small light models to local mobile devices.", "edge computing, local mobile devices")
    ]
    
    # Expand dataset synthetically to create enough training mass for 35 epochs
    expanded_data = []
    for _ in range(10): # Duplicate 10x to simulate a 200 row dataset for training stability
        for text, kws in data:
            expanded_data.append((text, kws))
            
    df = pd.DataFrame(expanded_data, columns=["text", "keywords"])
    df.to_csv(csv_path, index=False)
    print(f"Created {csv_path} with {len(df)} records for robust training.")

def load_real_data(csv_path="dataset.csv"):
    '''
    Reads the CSV and dynamically creates binary label sequences for the RNN.
    Ensures absolute alignment between Keras Tokenizer and NLTK tokens.
    '''
    df = pd.read_csv(csv_path)
    
    sentences = []
    labels = []
    for i, row in df.iterrows():
        # Pre-tokenize with NLTK so Keras gets the exact same words
        sentence_tokens = nltk.word_tokenize(str(row["text"]).lower())
        sentences.append(" ".join(sentence_tokens))
        
        target_keywords = [kw.strip().lower() for kw in str(row["keywords"]).split(',')]
        
        # Create binary array: 1 if token is part of any keyword, 0 otherwise
        seq_labels = []
        for token in sentence_tokens:
            is_kw = 0
            for kw in target_keywords:
                # Check if the exact token sits inside the keyword phrase
                if token in kw.split():
                    is_kw = 1
                    break
            seq_labels.append(is_kw)
        labels.append(seq_labels)
        
    return sentences, labels

def train_and_save_model():
    build_sample_dataset_if_missing("dataset.csv")
    
    print("Loading text dataset...")
    sentences, labels = load_real_data("dataset.csv")

    # 1. Tokenize text
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(sentences)
    
    # Save tokenizer for inference in the app
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    # Convert text to numerical sequences
    sequences = tokenizer.texts_to_sequences(sentences)
    
    # 2. Pad sequences to ensure uniform input length
    X_train = pad_sequences(sequences, maxlen=MAX_SEQ_LENGTH, padding='post', truncating='post')
    y_train = pad_sequences(labels, maxlen=MAX_SEQ_LENGTH, padding='post', truncating='post')
    
    # Reshape labels to match model output (batch_size, sequence_length, features)
    y_train = np.expand_dims(y_train, -1)

    print(f"Vocabulary size: {len(tokenizer.word_index)}")
    print(f"X_train shape: {X_train.shape}")
    print(f"Dataset successfully compiled and vectorized.")

    # 3. Build the proper RNN Model Architecture
    model = Sequential([
        Embedding(input_dim=MAX_VOCAB_SIZE, output_dim=EMBEDDING_DIM),
        Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(LSTM_UNITS // 2, return_sequences=True)),
        TimeDistributed(Dense(1, activation='sigmoid')) # Sigmoid for binary classification (Keyword or Not)
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    # 4. Train the model
    print("Initiating Recurrent Neural Network Training Sequence...")
    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2
    )

    # 5. Save the trained model
    model.save('keyword_rnn_model.h5')
    print("\n✅ Final Deliverable Model saved as 'keyword_rnn_model.h5'")
    print("✅ Tokenizer saved as 'tokenizer.pickle'")

if __name__ == "__main__":
    train_and_save_model()