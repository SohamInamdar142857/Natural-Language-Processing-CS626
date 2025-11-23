import streamlit as st
import nltk
import pandas as pd
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn import svm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

nltk.download('averaged_perceptron_tagger')

# Load pre-trained SVM model and encoders
def load_model():
    return joblib.load("svm_model.pkl"), joblib.load("vec.pkl"), joblib.load("le.pkl")

svm_model, vec, le = load_model()

# POS tagging function
def pos_tag_sentence(sentence):
    words = sentence.split()
    pos_tags = nltk.pos_tag(words)
    tagged_sentence = [(word, pos) for word, pos in pos_tags]
    return tagged_sentence

# Feature extraction
def word2features(sentence, i):
    word = sentence[i][0]
    postag = sentence[i][1]
    
    features = {
        'word': word,
        'is_upper': word.isupper(),
        'is_title': word.istitle(),
        'is_digit': word.isdigit(),
        'postag': postag,
        'word[-1]': word[-1],
        'word[-2:]': word[-2:],
        'word[:1]': word[:1],
        'word[:2]': word[:2],
    }
    if i > 0:
        word1 = sentence[i-1][0]
        postag1 = sentence[i-1][1]
        features.update({
            '-1:word': word1,
            '-1:postag': postag1,
        })
    else:
        features['BOS'] = True

    if i < len(sentence)-1:
        word1 = sentence[i+1][0]
        postag1 = sentence[i+1][1]
        features.update({
            '+1:word': word1,
            '+1:postag': postag1,
        })
    else:
        features['EOS'] = True
    
    return features

def sentence_to_features(sentence):
    return [word2features(sentence, i) for i in range(len(sentence))]

# Prediction function
def predict_nei(sentence):
    tagged_sentence = pos_tag_sentence(sentence)
    features = sentence_to_features(tagged_sentence)
    features_vec = vec.transform(features)
    predictions_enc = svm_model.predict(features_vec)
    predictions = le.inverse_transform(predictions_enc)
    output = []
    for (word, tag), label in zip(tagged_sentence, predictions):
        output.append(f"{word}_{label}")
    return " ".join(output)

# Streamlit App
st.title("Named Entity Identification (NEI) with SVM")
st.write("Enter a sentence to identify named entities.")

# User input
sentence = st.text_input("Enter your sentence:", "")

# Predict and display NEI results
if sentence:
    result = predict_nei(sentence)
    st.write("### NEI Result")
    st.write(result)
