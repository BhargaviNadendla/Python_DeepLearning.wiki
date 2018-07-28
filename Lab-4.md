# DLLAB-2
## TEAM - 5
### Sravanthi Gogadi - 9
### Bhargavi Nadendla - 21
### Youtube link : https://www.youtube.com/watch?v=Xap72ze4Sik&feature=youtu.be 
## Objective:
To learn how to apply deep learning algorithms like Convolutional Neural Network(CNN), Recurrent Neural Network(RNN), LSTM(Long Short Term Memory) on a huge text and compare the three algorithms to know which model better for the text classification. Along with this we also learned how to apply the deep learning algorithm CNN to train the colored images present in the choosen dataset by tuning the hyperparameters to attain the required accuracy. 
### Dataset Used:
I have used Reuters dataset which is widely used for document classification. The data gathered is a text file which has multiple classes and  multiple labels i.e., each document can belong to multiple labels. It has a total of 5485 documents and has about 90 classes, 7769 training documents and 3019 testing documents. The training set has a vocabulary size of 35247. It includes some of the class labels like 'earn', 'money-fx', 'crude', 'trade' etc.
## Text Classification with CNN:
### Approach/Method:
Model was trained with all the available documents. RMSPropOptimizer was found to give the best results with a learning rate of 0.001. The no.of filters were 128 with the sizes of the filter were 3,4,5 and the drop out propability was taken 0.5 and batches were run with each batch size as 128. For the first 50 steps, the accuracy was in between 30-40% and the loss is >3. At the threshold, the accuracy raised to 60% with a loss of 1.9

The below screenshot shows the hyper parameters of the model

![CNN](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/cnn_first.PNG)

The below screenshot shows the convolution pooling layer and the drop out layer

![CNN](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/cnn_1.PNG)

The below screenshot shows the loss and accuracy for the first 50 steps

![loss1](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/cnn_loss1.PNG)

The below screenshot shows the loss and accuracy for the rest of the steps

![loss2](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/cnn_loss2.PNG)

## Text Classification with LSTM:
### Approach/Method:
Model was trained with all the available documents. RMSPropOptimizer with a learning rate of 0.001 and the number of hidden units are 300. The no.of filters were 128 with the sizes of the filter were 3,4,5 and the drop out propability was taken 0.5 and batches were run with each batch size as 128. For the first 50 steps, the accuracy was in between 30-35% and the loss is >3. At the threshold, the accuracy raised to 50% with a loss of 0.5

The below screenshot shows the hyper parameters of the model

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/lstmmodel.PNG)

The below screenshot shows the drop out keep probability which helps the neurons to learn the data

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/lstmmodel1.PNG)

The below screenshot shows the loss variation

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/lstm1.PNG)

## Comparing the dataset with CNN vs LSTM
### CNN

With the reuters dataset being used which is a plain text dataset, the best results were with RMSPropOptimizer with the above mentioned RMS parameters gives better accuracy and less loss. Also Adam performed well with almost nearer accuracies and loss in each step of training. When compared to other optimizers like GradientDescent, and Adagard, RMS did a better job. 

### LSTM

For the reuters dataset, the LSTM was applied and it showed good accuracy and loss with the RMSPropOptimizer again with a learning rate of 0.001. On increasing the learning rate, accuracy and loss varied drastically. LSTM was very slow while training data which took a lot of time with the given dataset of 4825 documents. If this has to be applied on a very large dataset, that wouldn't be an accepted issue. So, trying this on moderate size of datasets gives good results. With all the hyper parameters as mentioned above, RMSPropOptimizer showed good results

### Comparision

For the dataset used, CNN was better suited with the RMS optimizer or Adam's optimizer

## Cifar dataset:
We have used Cifar dataset to apply the deep learning CNN algorithm to classify the data. In this data we have 60000 images belonging to 10 different classes namely airplane, dog,cat etc in which 50000 belong to training dataset and 10000 belong to test data.When we download the dataset we have the images available in 5 different batches which has 10000 images each. There is a requirement to process the data by loading every batch and training the neural network with the colored images accordingly.
## Convolutonal Neural Networks:
CNN is one of the best algorithm that can be used to classify any time of images as it has different hyperparameters to be tuned which would help us to attain very good accuracy with reduced loss. In this we have used Adam optimizer with a batch size of 1024 and the no of epochs to 5 ( as it has to train every batch). As the number of input channels are 3 (red,blue and green) we have taken the parameter as 3 and the filter size included 64,128 and 256.

The below screen shows the CNN model defined for the CIFAR Dataset

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/cifarcnn.PNG)

The screenshot below includes the  hyperparameters used to tune the CNN model to attain good accuracy for the CIFAR Dataset

![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/cifarcnn2.PNG)

The loss and accuracy achieved by applying CNN model for colored images is
![](https://github.com/BhargaviNadendla/Python_DeepLearning/blob/master/Source/Deep%20Learning/Lab2/Documentation/Cifar10dataset.PNG)
