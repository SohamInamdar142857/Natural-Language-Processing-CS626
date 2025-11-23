import streamlit as st
import math
import pickle
from collections import defaultdict, Counter
import pandas as pd
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn import svm
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import nltk

with open('svm_model.pkl', 'rb') as file:
    svm_model = pickle.load(file)

import pandas as pd
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn import svm
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import nltk

# Load and preprocess the data
def load_data(file_path):
    data = []
    with open(file_path, 'r') as file:
        sentence = []
        for line in file:
            if line.strip() == '':
                if sentence:
                    data.append(sentence)
                    sentence = []
            else:
                word, pos, chunk, ne = line.strip().split()
                sentence.append((word, pos, chunk, ne))
        if sentence:
            data.append(sentence)
    return data

train_data = load_data(r"CoNLL-2003\eng.train")

# Feature extraction
def word2features(sentence, i):
    word = sentence[i][0]
    #chunk = sentence[i][2]
    postag = sentence[i][1]
    
    features = {
        'word': word,
        'is_upper': word.isupper(),
        'is_title': word.istitle(),
        'is_digit': word.isdigit(),
        'postag': postag,
        #'length': len(word),
        #'word[-1]': word[-1],
        #'word[-2:]': word[-2:],
        #'word[:1]': word[:1],
        #'word[:2]': word[:2],
    }
    if i > 0:
        word1 = sentence[i-1][0]
        postag1 = sentence[i-1][1]
        #chunk1 = sentence[i-1][2]
        features.update({
            '-1:word': word1,
            '-1:postag': postag1,
        })
    else:
        features['BOS'] = True

    if i < len(sentence)-1:
        word1 = sentence[i+1][0]
        postag1 = sentence[i+1][1]
        #chunk1 = sentence[i+1][2]
        features.update({
            '+1:word': word1,
            '+1:postag': postag1,
        })
    else:
        features['EOS'] = True
    
    return features

def sentence_to_features(sentence):
    return [word2features(sentence, i) for i in range(len(sentence))]

def sentence_to_labels(sentence):
    return [(0 if label=='O' else 1) for token, postag, chunk, label in sentence]

X_train = [sentence_to_features(s) for s in train_data[1:]]
y_train = [sentence_to_labels(s) for s in train_data[1:]]
X_train_flat = [item for sublist in X_train for item in sublist]
y_train_flat = [item for sublist in y_train for item in sublist]
vec = DictVectorizer(sparse=True)
le = LabelEncoder()
X_train_vec = vec.fit_transform(X_train_flat)
y_train_enc = le.fit_transform(y_train_flat)
def predict_nei(sentence):
    features = sentence_to_features(sentence)
    # print(features)
    features_vec = vec.transform(features)
    predictions_enc = svm_model.predict(features_vec)
    predictions = le.inverse_transform(predictions_enc)
    output = []
    for (word, tag), label in zip(sentence, predictions):
        output.append(f"{word}_{label}")
    return " ".join(output)

st.title("Tag Prediction")


import nltk
from nltk.tokenize import word_tokenize

# Download the necessary resources
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

# Input sentence
# sentence = "Delhi is the capital of India."
sentence = st.text_input("Enter a sentence:")
# Tokenize the sentence
words = word_tokenize(sentence)

# Perform POS tagging
sentence = nltk.pos_tag(words)
print(sentence)
# sentence=[('Delhi', 'NNP'), ('is', 'VBZ'), ('the', 'DT'), ('capital', 'NN'), ('of', 'IN'), ('India', 'NNP')]
# sentence = [item for sublist in sentence for item in sublist]
# print(pos_tags)

# sentence = st.text_input("Enter a sentence:")


# sentence_with_dummy_labels = [(word, 'O') for word in sentence.split()]
if st.button("Predict Tags"):
    if sentence:
        # features = [sent2features(sentence_with_dummy_labels,word_frequencies)]
        
        predicted_tags = predict_nei(sentence)
        # predicted_tags = predicted_tags[1:-1]
        
        st.write(predicted_tags)
    else:
        st.write("Please enter a sentence.")
