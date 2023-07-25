## Dataset
The dataset used in this media project is the Recognition of human actions by KTH [[1]](https://github.com/weedu34/HAR/wiki/References), which is a dataset of 6 actions i.e. boxing, hand clapping, hand waving, jogging, running and walking, performed by 25 different persons. All videos are shot over homogeneous backgrounds with a static camera with a 25fps frame rate within different scenarios outdoors **s1**, outdoors with scale variation **s2**, outdoors with different clothes **s3**, and indoors **s4**

## Data preprocessing
Our data preprocessing mainly consists of frame extraction, feature extraction, and dimensionality reduction.
### Frame Extraction 

In this step, we are accessing videos that are in Avi file format, converting them into individual grayscale frames of shape (160,120), and saving them within the respective class folder e.g. boxing, walking, etc.
We are using the OS library for getting paths of the respective current working directory, videos folder, and frames folder. Then using the OpenCV library [[2]](https://github.com/weedu34/HAR/wiki/References), we access individual videos convert them into frames, and save them in their respective class e.g. boxing, handwaving, handclapping, etc.

The link to the script is:
[Video2frames](https://github.com/weedu34/HAR/blob/main/v2f%20_HOG%20_final.ipynb)
To use this script, one should have three directories named **videos**, **frames, HOG**.

### Feature Extraction and labeling 
Until now we have grayscaled frames that are converted in the previous step. We extract the features from these individual frames using HOG. Depending upon our chosen parameters for the HOG algorithm, we got 9576 features for each frame. Parallel to feature extraction, labeling is also done for individual frames according to the labeling scheme defined. So, the features of each type of frame for each video have given the same label e.g. all frames of videos of boxing are given **1** as a label. The labeling scheme is defined in the table below.
| Classes | Labels |
| ------ | ------ |
| Boxing | 1 |
| Handclapping | 2 |
| Handwaving | 3|
| Jogging | 4 |
| Running | 5 |
| Walking | 6 |  

The link to the script is [HOG](https://github.com/weedu34/HAR/blob/main/v2f%20_HOG%20_final.ipynb)

### Principle Component Analysis (PCA)

The next step in the data preprocessing is to reduce the number of features extracted in the feature extraction step to make the reservoir model more accurate and fewer computations are needed to train. Before applying PCA to the data, data should be standardized. To do so, we used sklearn.preprocessing library that standardized data by taking the mean of data and standard deviation as 1. As we get the standardized data, we apply PCA to it and check the number of components that have almost 90% of the variance in the data. We used the library sklearn.decomposition for the PCA algorithm.

![PCA Analysis](https://github.com/weedu34/HAR/blob/main/PCA.png)

Figure shows that 90% of the variance is accompanied by almost 2000 components.


### Data Cleaning
One of the major tasks was to clean the data before applying the algorithm. Data cleaning is important to reduce the processing time and to avoid irrelevant data in your algorithm. To clean the data, many automated algorithms are available in Python one of the famous library which is used to process videos is openCV. In our project, the main issue was to delete or remove the frames in which there is no person, especially in running and jogging videos. we apply many algorithms like Haar Cascade(Haar cascade is a classifier that is trained to recognize specific features
of an object, such as the shape of the object, the edges of the object, or the texture of the object) and Canny edge detection, but the results were not so promising as the current data set had too much noise which caused these algorithms to have less impact. To overcome this challenge we saved all the frames and manually delete the empty frames in the videos.

![Frames Distribution Uncleaned Data](https://github.com/weedu34/HAR/blob/main/Frames_Distribution_Uncleaned.png)
![Frame Distribution for Cleaned Data](https://github.com/weedu34/HAR/blob/main/Frames_Distribution_Cleaned.png)

Figures shows the count of frames for all classes when data is uncleaned and after cleaning the data. The major difference comes in the count of frames for classes jogging, running, and walking because when the video is converted into frames, all videos of these classes have empty frames as the subject comes in and out of the static frame which causes aberration in the data.

The script for plotting both types of data is written here [Data-Plotting](https://github.com/weedu34/HAR/blob/main/Data_Plotting.ipynb) 
