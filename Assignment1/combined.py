#Import libraries and download Brown corpus and tagset
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import brown
from sklearn.model_selection import KFold
from collections import defaultdict, Counter


# nltk.download("brown")
# nltk.download("universal_tagset")
import math
import pickle

from nltk.corpus import brown

def initialise_data():
	tagged_sentences = brown.tagged_sents(tagset='universal')
	print("Number of Tagged sentences: ", len(tagged_sentences))
	print(tagged_sentences[0])
	return tagged_sentences
	
def pre_process(tagged_sentences):
	tokenised_sentences=[]
	#Iterate over all sentences and add end token
	for i in range(len(tagged_sentences)):
		temp=[]
		sentence = tagged_sentences[i]
		temp.append(('^','^'))
		for word,tag in sentence:
			temp.append((word.lower(),tag))
		temp.append(('&','&'))
		tokenised_sentences.append(temp)
	print(tokenised_sentences[0])
	tagged_sentences = tokenised_sentences
	
	return tagged_sentences
	
def Calculate_Prob(train_data):
    #Initialize set of tags, counters, probabilities
    tags = set()
    word_tag_counts = defaultdict(Counter)
    POS_transition_count = defaultdict(Counter)
    tag_counts = Counter()
    Bigram_probs = defaultdict(Counter)
    Lexical_probs = defaultdict(Counter)

    # Training process
    for sentence, tags_seq in train_data:
        for i in range(len(tags_seq)):
            word = sentence[i]
            tag = tags_seq[i]
            word_tag_counts[word][tag] += 1
            tag_counts[tag] += 1
            tags.add(tag)
            if i > 0:
                prev_tag = tags_seq[i-1]
                POS_transition_count[prev_tag][tag] += 1

    # Calculate Bigram probabilities
    for prev_tag in POS_transition_count:
        total = sum(POS_transition_count[prev_tag].values())
        for tag in POS_transition_count[prev_tag]:
            # POS_transition_count[prev_tag][tag] += 1
            Bigram_probs[prev_tag][tag] = POS_transition_count[prev_tag][tag] / total
            if(Bigram_probs[prev_tag][tag]==0):
                Bigram_probs[prev_tag][tag]=1e-7

    # Calculate Lexical probabilities
    for word in word_tag_counts:
        for tag in word_tag_counts[word]:
            Lexical_probs[word][tag] = (word_tag_counts[word][tag] +1)/( tag_counts[tag]+ len(word_tag_counts))

    return tags, Bigram_probs, Lexical_probs




def viterbi(sentence, tags, Bigram_probs, Lexical_probs):
    log_V = [{}]
    path = {}

    # Initialize base cases (t == 0)
    for tag in tags:
        if tag=='^':
            log_V[0][tag] = math.log(1)+ math.log(1)
        else:
            log_V[0][tag] = math.log(1e-7)+ math.log(1e-7)
        path[tag] = [tag]

    # Run Viterbi for t > 0
    for t in range(1, len(sentence)):
        log_V.append({})
        newpath = {}

        for tag in tags:
        
            curr_prob_log=-1e7
            max_prob_log=-1e7
            state=None
            for prev_tag in tags:
                curr_prob_log=log_V[t-1][prev_tag] + math.log(Bigram_probs[prev_tag].get(tag, 0)+1e-7) + math.log(Lexical_probs[sentence[t]].get(tag, 0)+1e-7)
                if (curr_prob_log>max_prob_log):
                    max_prob_log=curr_prob_log
                    state=prev_tag

            log_V[t][tag] = max_prob_log
            newpath[tag] = path[state] + [tag]

        path = newpath

    # Return the most likely sequence and its probability
    n = len(sentence) - 1
    log_prob=-1e7
    state=None
    for tag in tags:
        if (log_V[n][tag]>log_prob):
            log_prob=log_V[n][tag]
            state=tag
    return path[state]
	
	

def train_test_store(tagged_sentences):
	
	kf = KFold(n_splits=5, shuffle=True, random_state=42)
	accuracies = []
	all_true_tags = []
	all_pred_tags = []
    
    data = []
	for sentence in tagged_sentences:
		words, tags = zip(*sentence)
		data.append((words, tags))
	for train_index, test_index in kf.split(data):
		train_data = [data[i] for i in train_index]
		test_data = [data[i] for i in test_index]

		tags, Bigram_probs, Lexical_probs = Calculate_Prob(train_data)
		with open('bigram_probs.pkl', 'wb') as file:
		    pickle.dump(Bigram_probs, file)

		with open('lexical_probs.pkl', 'wb') as file:
		    pickle.dump(Lexical_probs, file)
		correct = 0
		total = 0
		for sentence, true_tags in test_data:
			
			pred_tags = viterbi(sentence, tags, Bigram_probs, Lexical_probs)
			all_true_tags.extend(true_tags)
			all_pred_tags.extend(pred_tags)
			correct += sum(p == t for p, t in zip(pred_tags, true_tags))
			total += len(true_tags)

		accuracies.append(correct / total)
		
	print(f"Average Accuracy: {np.mean(accuracies):.4f}")
	
	return all_true_tags, all_pred_tags
	
	
def confusion_mat(all_true_tags, all_pred_tags, mat, tab):
	tags=set(all_pred_tags)
	tag=[]
	for t in tags:
		tag.append(t)
	tags=tag
	
	tags_to_remove = ['^','&']


	# Adjust labels
	tags = [tag for tag in tags if tag not in tags_to_remove]
	
	cm = confusion_matrix(all_true_tags,all_pred_tags, labels=tags)
	
	if mat:
		# Plot confusion matrix
		plt.figure(figsize=(12,12))
		sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=tags, yticklabels=tags)
		plt.xlabel('Predicted Label')
		plt.ylabel('True Label')
		plt.title('Confusion Matrix')
		plt.show()
	
	if tab:
		
		# Generate classification report
		report = classification_report(all_true_tags, all_pred_tags,labels=tags)

		print(report)
		




