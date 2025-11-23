import numpy as np
from matplotlib import pyplot as plt
import re
import string
from sklearn.metrics import f1_score, confusion_matrix
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer
from nltk import download
download('stopwords')

import smart_open
smart_open.open = smart_open.smart_open
import pandas as pd
import preprocessor as p
import gensim.models as gm
import time
import random
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns


import torch 
import torchtext
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchtext.legacy.data import Field, TabularDataset, BucketIterator

from torch.utils.data import DataLoader, Dataset

from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# To store the contents of a tweet in an efficient manner
class Data:
    def __init__(self):
        self.uid = None
        self.content = ''
        self.sentiment = ''

"""# Definining some required functions to load and clean the given data"""
device = 'cpu'
# Function to clean (/pre process) a given tweet
def cleanTweet(data):
    # Doing various pre processing steps to clean the contents of the given tweet
    data.content = re.sub(r'\_', '', data.content) # remove underscores
    data.content = re.sub(r'…', '', data.content) # remove elipses/dots
    data.content = re.sub(r'\.', '', data.content) # remove elipses/dots
    data.content = re.sub(r'^RT[\s]+', '', data.content) # remove retweets
    data.content = re.sub("[#@©àâ€¦¥°¤ð¹ÿœ¾¨‡†§‹²¿¸ˆ]", '', data.content) # remove weird symbols
    data.content = data.content.split("http")[0].split('https')[0] # remove http/https
    data.content = ''.join([i for i in data.content if not i.isdigit()]) # remove digits
    data.content = ''.join([word for word in data.content if word not in string.punctuation]) # remove punctuations
    data.content = TweetTokenizer(preserve_case=False, strip_handles=True,reduce_len=True).tokenize(data.content)
    data.content = ' '.join([i for i in data.content]) # convert to string
    return data

# Loading the stopwords form both engish as well as hinglish
#Stop words English: is, and, has, the, etc.
#Hinglish Stop words: aise, abbey, kya, etc.
def load_stop_words():
    stopwords_english = stopwords.words('english')
    stopwords_hinglish = []
    with open('./stop_hinglish.txt','r') as fp:
        while True:
            line = fp.readline()
            if not line:
                break
            stopwords_hinglish.append(line.strip())
    return stopwords_english, stopwords_hinglish

#Function to read the given file and return the contents in the form of a list of Data objects
def readFile(filename, test_data=False):
    stemmer_english = PorterStemmer()
    stopwords_english, stopwords_hinglish = load_stop_words()
    all_datas = []
    with open(filename, 'r', encoding="utf8") as fp:
        data = Data()
        last_one = False
        while True:
            line = fp.readline()
            if not line:
                last_one = True
            if len(line.split()) > 1 or last_one==True:
                if last_one==True or line.split()[0] == 'meta':
                    if len(data.content) > 0 or last_one==True:
                        all_datas.append(cleanTweet(data))
                        if last_one==True:
                            break
                        data = Data()
                    data.uid = line.split()[1]
                    data.sentiment = line.split()[2] if test_data==False else None
                else:
                    if line.split()[1] == "Eng":
                        if line.split()[0] not in stopwords_english:
                            data.content += stemmer_english.stem(line.split()[0]) + " "
                    elif line.split()[1] == "Hin":
                        if line.split()[0] not in stopwords_hinglish:
                            data.content += line.split()[0] + " "
                    else:
                        data.content += line.split()[0] + " "
        return all_datas


all_tweets = readFile('Hinglish_train_14k_split_conll.txt')

# for i in range(10):
#     print(all_tweets[i].content, "\n", all_tweets[i].sentiment, "\n", all_tweets[i].uid)
#     print("*"*100)
# print(len(all_tweets))

# Remove emojies, reserved words and links
t=[]
for i in range (len(all_tweets)) :
    t.append(p.clean(all_tweets[i].content))
tweets_only_text=t

# print(tweets_only_text[0])  
# print(all_tweets[0].content)
# print(len(tweets_only_text))
t=[]
for i in range(len(tweets_only_text)):
    if re.search("http[.]*",tweets_only_text[i])!=None:
        t.append(tweets_only_text[i][:re.search("http[.]*",tweets_only_text[i]).span()[0]])
tweets=t

cleaned_tweets = []
tokenized_tweets = []
words  = []
for tweet in (tweets_only_text):
    for token in tweet.split():
        if token not in string.punctuation:
            words.append(token.lower())
    cleaned_tweets.append(" ".join(words))
    tokenized_tweets.append(words)
    words = []

# print(all_tweets[0].content)
# print(tweets_only_text[0])
# print(cleaned_tweets[0])
# print(tokenized_tweets[0])

labels=[]
label_map = {'negative':0, 'neutral':1, 'positive':2}
for i in range(len(all_tweets)):
    labels.append(label_map[all_tweets[i].sentiment])


print(f'Cleaned tweets length :- {len(cleaned_tweets)}')
output=labels[:len(cleaned_tweets)]
id = []
for i in range (len(cleaned_tweets)):
    id.append(i)
dict = {'id' :id, 'text':cleaned_tweets, "label":output}
df_tweets = pd.DataFrame(dict)
df_tweets.to_csv('train_data.csv', encoding='utf-8',index=False)
df_tweets = pd.read_csv('train_data.csv')
df_tweets.dropna()
df_tweets.to_csv('train_data.csv', encoding='utf-8',index=False)
# print (df_tweets.head())

# Create word2vec embedding from the code-mixed tweets(tokenized form)
import torch
import torch.nn as nn
import torch.optim as optim
import gensim
from sklearn.metrics import confusion_matrix, f1_score
import numpy as np
import itertools
import matplotlib.pyplot as plt
from torchtext.legacy.data import Field, TabularDataset, BucketIterator
from torch.utils.data import DataLoader
import time
import random

# Load pretrained word2vec embeddings
model_src = gensim.models.KeyedVectors.load_word2vec_format('mapped_src.model')
model_trgt = gensim.downloader.load("glove-twitter-25")

# Prepare the word embedding layer using pre-trained embeddings

class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, 
                 bidirectional, dropout, pad_idx):
        super(LSTM, self).__init__()

        # Initialize embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        # Initialize LSTM
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, 
                            bidirectional=bidirectional, dropout=dropout)

        # Fully connected layer for output
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)

        # Dropout layer for regularization
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, text, text_lengths):
        embedded = self.dropout(self.embedding(text))
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, text_lengths)
        
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        
        # Concatenate the final forward and backward hidden states
        hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        
        return self.fc(hidden)

# Create word2vec embeddings and load them into the model

def create_embedding_matrix(vocab, model, embedding_dim):
    embedding_matrix = np.zeros((len(vocab), embedding_dim))
    for word, idx in vocab.stoi.items():
        if word in model.key_to_index:
            embedding_matrix[idx] = model[word]
        else:
            embedding_matrix[idx] = np.random.uniform(-0.25, 0.25, embedding_dim)
    return torch.FloatTensor(embedding_matrix)

# Define Fields and Dataset
TEXT = Field(tokenize='spacy', lower=True, include_lengths=True)
LABEL = Field(sequential=False, use_vocab=False, dtype=torch.float)

fields = [('id', None), ('text', TEXT), ('label', LABEL)]

# Loading and processing the dataset
dataset = TabularDataset(path="train_data.csv", format="CSV", fields=fields, skip_header=True)

# Split the dataset into train, validation, and test sets
train_data, test_data, valid_data = dataset.split(split_ratio=[0.8, 0.1, 0.1])

# Build vocabulary
TEXT.build_vocab(train_data, vectors="glove.twitter.27B.25d", specials=['<pad>', '<unk>'])
LABEL.build_vocab(train_data)

# Create the model and load pretrained embeddings
pad_idx = TEXT.vocab.stoi['<pad>']
embedding_matrix = create_embedding_matrix(TEXT.vocab, model_src, 25)

# Initialize the model
model = LSTM(len(TEXT.vocab), 25, 256, 1, 2, True, 0.5, pad_idx)

# Replace embedding layer with pretrained weights
model.embedding.weight.data.copy_(embedding_matrix)

# Optimizer and Loss function
optimizer = optim.Adam(model.parameters())
criterion = nn.BCEWithLogitsLoss()

# Move the model and loss function to the correct device (GPU or CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = criterion.to(device)

# Create Iterators
BATCH_SIZE = 128
train_iterator, valid_iterator, test_iterator = BucketIterator.splits(
    (train_data, valid_data, test_data), 
    batch_size=BATCH_SIZE, 
    device=device, 
    sort_within_batch=True,
    sort_key=lambda x: len(x.text)
)

# Helper function for training
def train_epoch(model, iterator, optimizer, criterion):
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for batch in iterator:
        optimizer.zero_grad()

        text, text_lengths = batch.text
        predictions = model(text, text_lengths).squeeze(1)
        
        loss = criterion(predictions, batch.label)
        acc = batch_accuracy(predictions, batch.label)
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        epoch_acc += acc.item()
        
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

# Helper function for evaluating the model
def evaluate_epoch(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for batch in iterator:
            text, text_lengths = batch.text
            predictions = model(text, text_lengths).squeeze(1)

            loss = criterion(predictions, batch.label)
            acc = batch_accuracy(predictions, batch.label)

            epoch_loss += loss.item()
            epoch_acc += acc.item()

    return epoch_loss / len(iterator), epoch_acc / len(iterator)

# Training loop
NUM_EPOCHS = 5
for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_epoch(model, train_iterator, optimizer, criterion)
    valid_loss, valid_acc = evaluate_epoch(model, valid_iterator, criterion)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {train_loss:.3f}, Train Accuracy: {train_acc*100:.2f}%")
    print(f"Valid Loss: {valid_loss:.3f}, Valid Accuracy: {valid_acc*100:.2f}%")

# Prediction function and confusion matrix plot
def predict(model, iterator):
    model.eval()
    predictions, labels = [], []

    with torch.no_grad():
        for batch in iterator:
            text, text_lengths = batch.text
            output = model(text, text_lengths).squeeze(1)
            preds = torch.round(torch.sigmoid(output))
            predictions.extend(preds.cpu().numpy())
            labels.extend(batch.label.cpu().numpy())
    
    return np.array(predictions), np.array(labels)

# Evaluate on the test set
predictions, labels = predict(model, test_iterator)
print(f"F1 Score: {f1_score(labels, predictions, average='weighted'):.3f}")

# Confusion Matrix
cm = confusion_matrix(labels, predictions, labels=[0, 1, 2])
plot_confusion_matrix(cm)

def plot_confusion_matrix(cm, title='Confusion Matrix', cmap=plt.cm.Blues):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    classes = ['negative', 'neutral', 'positive']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()

