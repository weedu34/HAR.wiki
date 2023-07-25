## Dataset
The dataset used in this media project is the Recognition of human actions by KTH [[1]](https://github.com/weedu34/HAR/wiki/References), which is a dataset of 6 actions i.e. boxing, hand clapping, hand waving, jogging, running and walking, performed by 25 different persons. All videos are shot over homogeneous backgrounds with a static camera with a 25fps frame rate within different scenarios outdoors **s1**, outdoors with scale variation **s2**, outdoors with different clothes **s3**, and indoors **s4**

## Data preprocessing
Our data preprocessing mainly consists of frame extraction, feature extraction, and dimensionality reduction.
### Frame Extraction 

In this step, we are accessing videos that are in Avi file format, converting them into individual grayscale frames of shape (160,120), and saving them within the respective class folder e.g. boxing, walking, etc.
We are using the OS library for getting paths of the respective current working directory, videos folder, and frames folder. Then using the OpenCV library [[13]](https://gitlab.tu-ilmenau.de/muwa3421/media-project/-/wikis/References), we access individual videos convert them into frames, and save them in their respective class e.g. boxing, handwaving, handclapping, etc.