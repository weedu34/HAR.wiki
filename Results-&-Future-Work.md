A detailed analysis of the performance of each classification of reservoir size 16384 is shown in Figure below. We can see that for boxing, handclapping, and handwaving; the algorithm showed an accuracy of more than 90%. However, it showed only 47% for jogging videos due to the noise(empty frames) and not detecting the object in the videos clearly.

![Results](https://github.com/weedu34/HAR/blob/main/confusion%20matrix%20for%20Cleaned_Data_16384.png)

To further enhance the model’s performance, it would be beneficial to continue optimizing the hyperparameters and exploring additional processing methods, including data cleaning accurately. By fine-tuning the hyperparameters and leveraging different processing techniques, it may be possible to achieve higher accuracies without compromising training times.
