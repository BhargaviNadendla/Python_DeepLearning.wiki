## Problem 2
### Objective:
To implement the word-embeddings using a new clean text dataset
### Approach:
Collected the news data from http://wortschatz.uni-leipzig.de/en/download/ in English. This corpora were built by carefully considering the public sources without considering in detail of the content in it. Cleaned the data by removing the punctuation from it, and line numbers. Split the words in the data and converted it to a numpy array to feed them to the tensor flow and trained the model. Calculated the loss by changing the hyperparameters like optimizer, learning rate, number of steps and batch size and visualized the clustered words and plotting the graph of loss on the tensor board. The results with trying different hyperparameters are as follows:

