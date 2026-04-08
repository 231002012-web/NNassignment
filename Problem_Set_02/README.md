 Problem Set 02 :
A banking institution wants to develop a model that predicts whether a customer will subscribe to a term deposit or not based on their banking behaviour. They have collected a dataset of past customers with information about their demographics, account details, and whether they subscribed to a term deposit or not. The bank wants to build a model using Logistic Regression to predict whether a new customer will subscribe to a term deposit or not based on their banking behaviour.

The dataset used for this problem statement is the "Bank Marketing Data Set" which contains information on customers of a bank. The dataset includes 17 attributes such as customer demographics, account details, and whether the customer subscribed to a term deposit or not. Each customer is classified as either yes or no based on whether they subscribed to a term deposit or not.

solution: Term Deposit Subscription Prediction using Logistic Regression

Overview
This project solves a binary classification problem for a banking institution. The goal is to predict whether a customer will subscribe to a term deposit based on customer demographics and banking-related information.

The dataset used is the Bank Marketing Data Set stored in `bank-full.csv`.
 Objective
The objective of this problem set is to build a Logistic Regression model that predicts whether a customer will subscribe to a term deposit.

Target variable:
 `y`
   `yes` = customer subscribed
   `no` = customer did not subscribe

 Dataset Description
The dataset contains customer information such as:
 age
 job
 marital status
 education
 default
 balance
 housing loan
 personal loan
 contact
 day
 month
 duration
 campaign
 pdays
 previous
 poutcome
 and the target variable `y`

Notes
 The dataset used semicolon (`;`) as separator.
 There were **no missing values** in the dataset.
The target classes were imbalanced:
           `no` = 39922              `yes` = 5289




Approach
The solution uses Logistic Regression for binary classification.

The workflow was:
1. Load the dataset
2. Separate features and target
3. Convert categorical variables into numerical form using one-hot encoding
4. Convert target labels (`yes`/`no`) into binary values (`1`/`0`)
5. Split the dataset into training and testing sets
6. Scale the feature values using `StandardScaler`
7. Train a Logistic Regression model
8. Evaluate model performance using accuracy, confusion matrix, and classification report
9. Save the trained model

Methodology
1. Data Preprocessing
 Loaded the dataset using `pandas`
 Used `sep=';'` because the file is semicolon-separated
Split input and output:
   `X` = all columns except `y`
   `y` = target column
 Applied `pd.get_dummies()` to encode categorical columns
Mapped target values:
   `no` → `0`
  `yes` → `1`

2. Train-Test Split
The dataset was split into:
80% training data
20% testing data

Using:
 `test_size = 0.2`
 `random_state = 42`

3. Feature Scaling
Used `StandardScaler` to standardize the feature values before training the model.

4. Model Used
Logistic Regression
 `max_iter = 2000`


5. Model Evaluation
The model was evaluated using:
Accuracy
 Confusion Matrix
Classification Report

6.Findings
 Final Accuracy
Accuracy: 0.8988
This means the model achieved about 89.88% accuracy on the test dataset.

7.Confusion Matrix

[[7755  197]
 [ 718  373]]
Classification Report Summary
The model performed very well on class 0 (no)
The model was weaker on class 1 (yes)
This happened because the dataset is imbalanced, with many more no values than yes
Conclusion
The Logistic Regression model successfully predicted whether a customer would subscribe to a term deposit or not. The model achieved nearly 90% accuracy, which is a good result for a basic logistic regression solution. However, performance on the minority class (yes) is lower, showing the effect of class imbalance.
Files Included
problem_set_02.py → Python code for the solution
logistic_regression_model.pkl → Saved trained model
README.md → Explanation of approach, methodology, and findings
Tools and Libraries Used
Python
pandas
scikit-learn
joblib
VS Code
