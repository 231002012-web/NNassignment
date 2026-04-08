Problem Set 01 :
The dataset comprises 5,863 JPEG X-Ray images and is categorised into two types (Pneumonia and Normal), organised into three folders: train, test, and val. Each folder contains subfolders for each image type.

These chest X-ray images (anterior-posterior view) were sourced from paediatric patients aged one to five years at a renowned hospital. The X-rays were part of the routine clinical care of these patients. 

As a data scientist working in the healthcare industry, your task is to develop a convolutional neural network (CNN) model that can classify medical images into their respective categories. The model should be able to accurately identify the type of medical image shown in an image, based on the image itself. 

solution: CNN-Based Medical Image Classification
 Overview
This project solves a medical image classification problem using a Convolutional Neural Network (CNN). The goal is to classify chest X-ray images into two categories: NORMAL and PNEUMONIA.

The dataset contains **5,863 JPEG chest X-ray images** and is divided into three folders:
 `train`
`test`
`val`

Each of these folders contains two subfolders:
 `NORMAL`
`PNEUMONIA`

 Objective
The objective of this problem set is to build a CNN model that can automatically classify chest X-ray images into their correct medical category based on the image content.
Dataset Description
The dataset consists of pediatric chest X-ray images collected from patients aged one to five years. These images are categorized into:
“NORMAL”
“PNEUMONIA”

Data Split
Training images: 5,216  
   NORMAL: 1,341  
   PNEUMONIA: 3,875  
Validation images:16  
   NORMAL: 8  
  PNEUMONIA: 8  
Test images: 624  
   NORMAL: 234  
  PNEUMONIA: 390  



Approach
The solution uses a Convolutional Neural Network (CNN) for binary image classification.

The overall workflow was:
1. Load the dataset from the folder structure.
2. Preprocess the images by resizing and normalizing pixel values.
3. Build a CNN model.
4. Train the model on the training dataset.
5. Validate the model using the validation dataset.
6. Evaluate the final model on the test dataset.
7. Save the trained model for future use.

Methodology
1. Data Preprocessing
The images were loaded using `ImageDataGenerator` from TensorFlow/Keras.

Preprocessing steps:
- Rescaled pixel values by dividing by 255
- Resized all images to “150 x 150”
- Used batch size of “32”

2. Data Augmentation
To improve generalization and reduce overfitting, data augmentation was applied to the training data only.

The following augmentation techniques were used:
- `rotation_range = 20`
- `zoom_range = 0.2`
- `shear_range = 0.2`
- `horizontal_flip = True`

Validation and test images were only rescaled and not augmented.
3. Model Architecture
The CNN model consists of:
 `Conv2D (32 filters)` + `MaxPooling2D`
 `Conv2D (64 filters)` + `MaxPooling2D`
 `Conv2D (128 filters)` + `MaxPooling2D`
`Flatten`
`Dense (128, ReLU)`
 `Dense (1, Sigmoid)`

This architecture was used for binary classification.

4. Model Compilation
The model was compiled with:
 Optimizer: Adam
 Loss Function:Binary Crossentropy
Evaluation Metric: Accuracy
 5. Training
The model was trained for **3 epochs** after applying data augmentation.
 Findings
Initial Observation
The training dataset was imbalanced because the number of PNEUMONIA images was much higher than the number of NORMAL images.

Performance Improvement
At first, the model gave a lower test accuracy. After applying data augmentation, the model performance improved significantly.
 Final Test Results
Test Loss:0.2446
Test Accuracy:0.9135

This means the model achieved approximately 91.35% accuracy on the test dataset
Tools and Libraries Used:
 Python
 TensorFlow / Keras
 Pillow
 SciPy
VS Code
 Trained Model File:
The trained CNN model file (`pneumonia_cnn_model.h5`) is too large for normal GitHub web upload.

Google Drive link:
https://drive.google.com/drive/folders/1iiql14W5XosOJUSO2mjbN3LEaLkz-nfs?usp=sharing
 
Conclusion
The CNN model successfully classified chest X-ray images into NORMAL  and PNEUMONIA categories. The use of data augmentation improved the model’s ability to generalize to unseen test data. The final result shows that the model performed well for this binary medical image classification task.
