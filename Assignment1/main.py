import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
#nltk.download("brown")
#nltk.download("universal_tagset")
from nltk.corpus import brown
tagged_words = brown.tagged_words(tagset='universal')
tags=[]
for pair in tagged_words:
    if ((pair[1] not in tags)):
        tags.append(pair[1])

    print(pair)

print(tags)
