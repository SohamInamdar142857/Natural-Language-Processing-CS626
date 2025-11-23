import streamlit as st
import math
import pickle
from collections import defaultdict, Counter


import nltk
from nltk.corpus import brown
import sklearn_crfsuite
from sklearn_crfsuite import metrics
from sklearn.model_selection import train_test_split
from collections import Counter


RARE_WORD_THRESHOLD = 5

def word2features(sent, i, word_freq):
    word = sent[i][0]
    
    # Check if the word is rare or unseen
    is_unknown = word_freq[word] < RARE_WORD_THRESHOLD
    
    features = {
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],
        'word[-2:]': word[-2:],
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
        'word.is_unknown()': is_unknown,  # Add feature for unknown words
    }
    
    if i > 0:
        word1 = sent[i-1][0]
        features.update({
            '-1:word.lower()': word1.lower(),
            '-1:word.istitle()': word1.istitle(),
            '-1:word.isupper()': word1.isupper(),
        })
    else:
        features['BOS'] = True

    if i < len(sent)-1:
        word1 = sent[i+1][0]
        features.update({
            '+1:word.lower()': word1.lower(),
            '+1:word.istitle()': word1.istitle(),
            '+1:word.isupper()': word1.isupper(),
        })
    else:
        features['EOS'] = True

    return features

# Function to convert sentences to features
def sent2features(sent, word_freq):
    return [word2features(sent, i, word_freq) for i in range(len(sent))]

# Function to get labels from a sentence
def sent2labels(sent):
    return [label for token, label in sent]


with open('word_freq.pkl', 'rb') as f:
    word_frequencies = pickle.load(f)



with open('crf_model.pkl', 'rb') as f:
    crf = pickle.load(f)




st.title("Tag Prediction")


sentence = st.text_input("Enter a sentence:")
sentence_with_dummy_labels = [(word, 'O') for word in sentence.split()]
if st.button("Predict Tags"):
    if sentence:
        features = [sent2features(sentence_with_dummy_labels,word_frequencies)]
        
        predicted_tags = crf.predict(features)
        # predicted_tags = predicted_tags[1:-1]
        
        st.write(predicted_tags)
    else:
        st.write("Please enter a sentence.")
