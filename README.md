# Credit Card Fraud Detection 💳

![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-0.24%2B-orange.svg)
![Pandas](https://img.shields.io/badge/pandas-1.3%2B-blueviolet.svg)
![Imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.8%2B-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A comprehensive data science project focused on identifying fraudulent credit card transactions using machine learning. This repository serves as a portfolio piece demonstrating skills in handling highly imbalanced datasets, feature engineering, and model evaluation.

## 📖 Table of Contents
- [Project Overview](#project-overview)
- [The Challenge of Imbalanced Data](#the-challenge-of-imbalanced-data)
- [Methodology](#methodology)
  - [1. Resampling with SMOTE](#1-resampling-with-smote)
  - [2. Anomaly Detection with Isolation Forest](#2-anomaly-detection-with-isolation-forest)
- [Project Structure](#project-structure)
- [🚀 How to Run This Project](#-how-to-run-this-project)
- [📈 Results and Evaluation](#-results-and-evaluation)
- [🛠️ Technologies Used](#️-technologies-used)
- [📄 License](#-license)

## Project Overview

The goal of this project is to build an effective machine learning model to detect fraudulent credit card transactions. Due to the confidential nature of the data, the original features are anonymized and represented as principal components (`V1`, `V2`, ..., `V28`). The only non-anonymized features are `Time` and `Amount`. The primary challenge is the extreme class imbalance, where fraudulent transactions account for a very small percentage of all transactions.

## The Challenge of Imbalanced Data

In fraud detection, the number of legitimate transactions vastly outnumbers the fraudulent ones. A model trained on such data without special consideration will be heavily biased towards the majority class (non-fraudulent) and will likely fail to identify fraudulent transactions, even while achieving high accuracy. This project directly addresses this challenge using two powerful techniques.

## Methodology

We explore and compare two distinct strategies to handle the class imbalance and build a robust detection model.

### 1. Resampling with SMOTE

**SMOTE (Synthetic Minority Over-sampling Technique)** is a data augmentation method that creates synthetic samples of the minority class (fraudulent transactions). By generating new, plausible examples, it helps to balance the class distribution, allowing a standard classification algorithm (like Logistic Regression) to learn the patterns of fraud more effectively.

### 2. Anomaly Detection with Isolation Forest

This approach reframes the problem: instead of trying to find fraud, we try to find *anomalies*. **Isolation Forest** is an unsupervised learning algorithm that is highly effective at identifying outliers in data. It works by "isolating" observations, and since fraudulent transactions are rare and different, they are more susceptible to isolation. This method is powerful because it doesn't require a balanced dataset to work well.

## Project Structure

```
Credit-Card-Fraud-Detection/
├── data/
│   └── creditcard.csv  <-- (You need to add this)
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb
├── src/
│   └── (Empty - for potential helper scripts)
├── .gitignore
├── README.md
└── requirements.txt
```

## 🚀 How to Run This Project

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
    cd Credit-Card-Fraud-Detection
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the Dataset:**
    - Download the "Credit Card Fraud Detection" dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
    - Unzip the file and place `creditcard.csv` inside the `data/` directory.

5.  **Launch Jupyter and run the notebook:**
    ```bash
    jupyter lab
    ```
    - Open the `notebooks/Credit_Card_Fraud_Detection.ipynb` file and run the cells.

## 📈 Results and Evaluation

The performance of both models is evaluated in the Jupyter Notebook. Given the imbalanced nature of the data, we focus on the **Precision-Recall Area Under Curve (PR-AUC)** as our primary metric, as it provides a more accurate measure of a model's performance than standard accuracy.

The notebook includes:
- A detailed Exploratory Data Analysis (EDA).
- Confusion matrices for each model.
- A side-by-side comparison of the Precision-Recall curves.

The results show the trade-offs between the SMOTE-based approach and the Isolation Forest, providing valuable insights into which model might be better suited for a real-world deployment.

## 🛠️ Technologies Used

- **Python**: The core programming language.
- **Pandas**: For data manipulation and analysis.
- **NumPy**: For numerical operations.
- **Scikit-learn**: For machine learning models (Logistic Regression, Isolation Forest) and preprocessing.
- **Imbalanced-learn**: For the SMOTE implementation.
- **Matplotlib & Seaborn**: For data visualization.
- **Jupyter Notebook**: For interactive development and analysis.

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for more details.

---
*This project is for educational and portfolio purposes. The dataset is provided by ULB (Université Libre de Bruxelles) and is available on Kaggle.*