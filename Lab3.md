## Problem 2
### Objective:
To implement the word-embeddings using a new clean text dataset
### Approach:
Collected the news data from http://wortschatz.uni-leipzig.de/en/download/ in English. This corpora were built by carefully considering the public sources without considering in detail of the content in it. Cleaned the data by removing the punctuation from it, and line numbers. Split the words in the data and converted it to a numpy array to feed them to the tensor flow and trained the model. Calculated the loss by changing the hyperparameters like optimizer, learning rate, number of steps and batch size and visualized the clustered words and plotting the graph of loss on the tensor board. The results with trying different hyperparameters are as follows:

**Case-1**:

Changing the optimizer to AdamOptimizer and learning rate to 0.001 with 5000 num_steps and batch size 128:
The words are embedded as follows with the loss in each step

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_Words.PNG)

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_0.001_loss.PNG)

The loss plotted on tensorboard is as follows:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_0.001.PNG)
 
The tensorflow graph is as follows 

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_0.001%20(2).png)

**Case-2**:

Changing the optimizer to GradientDecentOptimizer with learning rate 0.1, num_steps 5000 and batch size of 128:
The words embedded are as follows with the loss in each step

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_0.1_words.PNG)

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_0.1_variantloss.PNG)

The loss plotted on tensorboard is as follows:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_0.1_loss.PNG)

The tensorflow graph is as follows:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_tensor.png)

**Case 3**:

Changing the optimizer to AdagradOptimizer with learning rate 0.1, num_steps 5000 and batch size of 128:
The words embedded are as follows with the loss in each step

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Adagrad_0.1words.PNG)


![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Adagrad_0.1variantloss.PNG)

**Case 4**:

Changing the optimizer to RMSOptimizer with learning rate 0.1, num_steps 5000 and batch size of 128:
The words embedded are as follows with the loss in each step:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/RMS_0.1words.PNG)

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/RMS_0.1variantloss.PNG)

**Observations**:
On trying various optimizers, it is evident that for this dataset Gradient Decent Optimizer shows good results with reduced loss. On increasing the learning rate for this dataset from 0.01 to 0.1, the loss is being reduced and this is found true with all the four optimizers. Increase in num_Steps will obviously show good results since it learns from each step, how to group among them. Though, this may overfit the data sometimes.

