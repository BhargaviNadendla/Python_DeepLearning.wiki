## Team: #5
### Name: Sravanthi Gogadi, Class ID: 9
### Name: Bhargavi Nadendla, Class ID: 21
### Youtube link: 
### Partner Wiki link: https://github.com/BhargaviNadendla/Python_DeepLearning/wiki/Lab3
## Introduction:
This assignment is mainly focussed on learning the deep learning algorithms like artificial neural networks and autoencoders applied on the real world data thereby checking the loss and accuracy. We have also implemented the deep learning algorithm to text data to identify the similar words together as clusters.
### Problem 1:
Perform logistic regression on a dataset using tensorflow
### Approach:
For this problem, we have used the popular **Kaggle Breast Cancer Wisconsin dataset** which has 569 data points with 32 different features in which 212 are diagnosed as malignant for performing Logistic Regression. There are many features of cell nucleus on which the diagnosis result is based on for example radius, smoothness, concavity and perimeter of the nucleus cell body etc. We have replaced the malignant 'M' as 1 and Benign 'B' as 0 and have performed the required data preprocessing to find the missing values and normalizing the given features.
### Dataset:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/dataset.PNG)

Later we tested the dataset using various hyperparameters to reduce the loss.
### Tabulated Results
|     Optimizer        | Learning Rate |   Steps |   Loss  |
| -------------        |:-------------:|   -----:|   :---  |
| Adagrad              |    0.001      |   1500  |   1.73  |
| Gradient Descent     |    0.01       |   1000  |   0.46  |
| RMSProp              |    0.01       |   2500  |   0.085 |
| Adam                 |    0.1        |   2000  |   0.023 |        

From the above results it can be found that AdamOptimizer shows good results with reduced loss with combination of learning rate and epochs.
## Tensorflow Graph:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/TensorflowGraph.png)
## Adagrad Optimizer:
### Parameters choosen:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/adagrad.PNG)
### Loss Obtained:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/adagradtloss.PNG)
## Gradient Descent:
### Parameters choosen:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/gradparam.PNG)<br>
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/gradloss.PNG)
### Loss Obtained:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/gradtloss.PNG)
## RMSProp Optimizer:
### Parameters choosen:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/RMSPARAM.PNG)
### Loss Obtained:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/RMSTLOSS.PNG)
## Adam Optimizer:
### Parameters choosen:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/ADAMPARAMLOSS.PNG)
### Loss Obtained:
![](https://github.com/Sravanthi-Gogadi/PythonDeeplearningCourse/blob/master/DeepLearning/LAB1/Documentation/Adamtloss.PNG)
## Problem 2
### Objective:
To implement the word-embeddings using a new clean text dataset
### Approach:
Collected the news data from http://wortschatz.uni-leipzig.de/en/download/ in English. This corpora were built by carefully considering the public sources without considering in detail of the content in it. Cleaned the data by removing the punctuation from it, and line numbers. Split the words in the data and converted it to a numpy array to feed them to the tensor flow and trained the model. Calculated the loss by changing the hyperparameters like optimizer, learning rate, number of steps and batch size and visualized the clustered words and plotting the graph of loss on the tensor board. The results with trying different hyperparameters are as follows:

*Case-1*:

Changing the optimizer to AdamOptimizer and learning rate to 0.001 with 5000 num_steps and batch size 128:
The words are embedded as follows with the loss in each step

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_Words.PNG)

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_0.001_loss.PNG)

The loss plotted on tensorboard is as follows:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_0.001.PNG)
 
The tensorflow graph is as follows 

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/W2V_Adam_0.001%20(2).png)

*Case-2*:

Changing the optimizer to GradientDecentOptimizer with learning rate 0.1, num_steps 5000 and batch size of 128:
The words embedded are as follows with the loss in each step

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_0.1_words.PNG)

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_0.1_variantloss.PNG)

The loss plotted on tensorboard is as follows:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_0.1_loss.PNG)

The tensorflow graph is as follows:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Grad_tensor.png)

*Case 3*:

Changing the optimizer to AdagradOptimizer with learning rate 0.1, num_steps 5000 and batch size of 128:
The words embedded are as follows with the loss in each step

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Adagrad_0.1words.PNG)


![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/Adagrad_0.1variantloss.PNG)

*Case 4*:

Changing the optimizer to RMSOptimizer with learning rate 0.1, num_steps 5000 and batch size of 128:
The words embedded are as follows with the loss in each step:

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/RMS_0.1words.PNG)

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab1/Documentation/RMS_0.1variantloss.PNG)

*Observations*:
On trying various optimizers, it is evident that for this dataset Gradient Decent Optimizer shows good results with reduced loss. On increasing the learning rate for this dataset from 0.01 to 0.1, the loss is being reduced and this is found true with all the four optimizers. Increase in num_Steps will obviously show good results since it learns from each step, how to group among them. Though, this may overfit the data sometimes.