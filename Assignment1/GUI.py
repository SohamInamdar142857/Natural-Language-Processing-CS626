import streamlit as st
import math
import pickle
from collections import defaultdict, Counter

# Load the probabilities and tags
Bigram_probs = defaultdict(Counter)
Lexical_probs = defaultdict(Counter)
with open('tags.pkl', 'rb') as file:
    tags = pickle.load(file)

bigram_file_path = 'Bigram_probs.pkl'
lexical_file_path = 'Lexical_probs.pkl'

with open(bigram_file_path, 'rb') as file:
    Bigram_probs = pickle.load(file)

with open(lexical_file_path, 'rb') as file:
    Lexical_probs = pickle.load(file)

# Define the Viterbi function
def viterbi(sentence, tags, Bigram_probs, Lexical_probs):
    log_V = [{}]
    path = {}

    # Initialize base cases (t == 0)
    for tag in tags:
        if tag == '^':
            log_V[0][tag] = math.log(1) + math.log(1)
        else:
            log_V[0][tag] = math.log(1e-7) + math.log(1e-7)
        path[tag] = [tag]

    # Run Viterbi for t > 0
    for t in range(1, len(sentence)):
        log_V.append({})
        newpath = {}

        for tag in tags:
            curr_prob_log = -1e7
            max_prob_log = -1e7
            state = None
            for prev_tag in tags:
                curr_prob_log = (log_V[t-1][prev_tag] +
                                 math.log(Bigram_probs[prev_tag].get(tag, 0) + 1e-7) +
                                 math.log(Lexical_probs[sentence[t]].get(tag, 0) + 1e-7))
                if curr_prob_log > max_prob_log:
                    max_prob_log = curr_prob_log
                    state = prev_tag

            log_V[t][tag] = max_prob_log
            newpath[tag] = path[state] + [tag]

        path = newpath

    # Return the most likely sequence and its probability
    n = len(sentence) - 1
    log_prob = -1e7
    state = None
    for tag in tags:
        if log_V[n][tag] > log_prob:
            log_prob = log_V[n][tag]
            state = tag
    return path[state]

st.title("Tag Prediction")


sentence = st.text_input("Enter a sentence:")

if st.button("Predict Tags"):
    if sentence:
        sentence=sentence.lower()
        tokens = ['^'] + sentence.split() + ['&']
        tokens = tuple(tokens)
        
        predicted_tags = viterbi(tokens, tags, Bigram_probs, Lexical_probs)
        predicted_tags = predicted_tags[1:-1]
        
        st.write('Predicted Tags: ' + ' '.join(predicted_tags))
    else:
        st.write("Please enter a sentence.")
