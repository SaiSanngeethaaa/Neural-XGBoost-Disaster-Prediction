## A Hybrid Deep Learning and Machine Learning Approach for Disaster Classification

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)]()
[![Deep Learning](https://img.shields.io/badge/Deep-Learning-purple)]()
[![XGBoost](https://img.shields.io/badge/Algorithm-XGBoost-green)]()
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)]()

## 📌 Project Overview

Neural-XGBoost-Disaster-Prediction is a machine learning project that uses a hybrid Neural Network and XGBoost approach to classify natural disasters into three categories:

- Earthquake
- Flood
- Wildfire

The project combines neural network-based feature extraction with XGBoost classification to explore effective disaster prediction and classification using historical disaster data.

It also includes baseline and improved XGBoost models for performance comparison and a Streamlit dashboard for interactive predictions and visualization.

## 🎯 Objectives

- Analyze historical natural disaster data.
- Perform data preprocessing and feature engineering.
- Handle class imbalance using SMOTE.
- Extract meaningful features using a Neural Network.
- Build a hybrid Neural Network-XGBoost model.
- Compare hybrid and standalone XGBoost models.
- Visualize model performance through graphs and confusion matrices.
- Provide an interactive prediction dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10 | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Classification |
| PyTorch | Neural network |
| SMOTE | Class imbalance handling |
| Matplotlib | Data visualization |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Experimentation |

## 🏗️ Project Architecture

The project follows this workflow:

1. Historical disaster dataset collection.
2. Data inspection and preprocessing.
3. Feature encoding and transformation.
4. Class balancing using SMOTE.
5. Neural Network feature extraction.
6. XGBoost classification.
7. Model evaluation and comparison.
8. Interactive prediction using Streamlit.

### Workflow

```text
          Historical Disaster Dataset
                     |
                     v
             Data Preprocessing
                     |
                     v
             Feature Engineering
                     |
                     v
                SMOTE
                     |
                     v
             Neural Network
             Feature Extraction
                     |
                     v
                XGBoost
              Classification
                     |
                     v
              Model Evaluation
                     |
                     v
             Streamlit Dashboard
                     |
                     v
             Disaster Prediction
```

## 📊 Dataset Information

The project contains the following dataset files:

- `emdat_data.xlsx`
- `selected_disasters.csv`

The dataset is used for preprocessing, feature selection, model training and disaster classification.

The target disaster categories are:

- Earthquake
- Flood
- Wildfire

## 🤖 Models Implemented

Three models are implemented and evaluated:

**1. Hybrid Neural-XGBoost**

Combines neural network feature extraction with XGBoost classification.

**2. Baseline XGBoost**

Uses a standalone XGBoost classifier as a baseline model.

**3. Improved XGBoost**

Implements an improved XGBoost configuration for performance comparison.

## 📈 Model Performance

| Model | Accuracy | Macro F1 Score |
|---|---:|---:|
| Hybrid Neural-XGBoost | 92.68% | 0.8263 |
| Baseline XGBoost | 92.88% | 0.8241 |
| Improved XGBoost | 91.34% | 0.8135 |

### Key Observations

- Baseline XGBoost achieved the highest accuracy of 92.88%.
- Hybrid Neural-XGBoost achieved a macro F1 score of 0.8263.
- The hybrid model achieved a slightly higher macro F1 score than the baseline model.
- The results demonstrate the importance of comparing accuracy and class-wise performance, especially for imbalanced disaster datasets.

## 📉 Model Visualizations

### Accuracy Comparison

![Accuracy Comparison](outputs/plots/accuracy_comparison.png)

### Macro F1 Score Comparison

![Macro F1 Comparison](outputs/plots/macro_f1_comparison.png)

### Hybrid Neural-XGBoost Confusion Matrix

![Hybrid Confusion Matrix](outputs/plots/hybrid_neural_xgboost_confusion_matrix.png)

### Baseline XGBoost Confusion Matrix

![Baseline Confusion Matrix](outputs/plots/baseline_xgboost_confusion_matrix.png)

### Improved XGBoost Confusion Matrix

![Improved Confusion Matrix](outputs/plots/improved_xgboost_confusion_matrix.png)

### Wildfire Classification Comparison

![Wildfire Comparison](outputs/plots/wildfire_comparison.png)

## 📂 Project Structure

```text
Neural-XGBoost-Disaster-Prediction/
│
├── app/
│   └── dashboard.py
│
├── dataset/
│   ├── emdat_data.xlsx
│   └── selected_disasters.csv
│
├── notebooks/
│
├── outputs/
│   └── plots/
│       ├── accuracy_comparison.png
│       ├── macro_f1_comparison.png
│       ├── wildfire_comparison.png
│       ├── baseline_xgboost_confusion_matrix.png
│       ├── hybrid_neural_xgboost_confusion_matrix.png
│       └── improved_xgboost_confusion_matrix.png
│
├── src/
│   ├── balance_data.py
│   ├── baseline_xgboost.py
│   ├── improved_xgboost.py
│   ├── model_comparison.py
│   ├── neural_network.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── regenerate_plots.py
│   ├── train.py
│   └── xgboost_model.py
│
├── inspect_dataset.py
├── test_installation.py
├── test_prediction.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/SaiSanngeethaaa/Neural-XGBoost-Disaster-Prediction.git
```

### Step 2: Navigate to the project directory

```bash
cd Neural-XGBoost-Disaster-Prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

For Windows CMD:

```bash
venv\Scripts\activate
```

### Step 5: Install required libraries

```bash
pip install numpy pandas scikit-learn imbalanced-learn xgboost torch streamlit matplotlib seaborn openpyxl joblib
```

## ▶️ Running the Project

### Run the Streamlit Dashboard

```bash
streamlit run app/dashboard.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

### Training the Models

The training pipeline is available in:

```text
src/train.py
```

Run it from the project root:

```bash
python src/train.py
```

Check the script for any additional configuration or input requirements before running.

## 🚀 Future Enhancements

- Integrate real-time disaster information.
- Improve minority-class classification performance.
- Explore additional deep learning architectures.
- Integrate geographical disaster visualization.
- Develop an early-warning and alerting interface.
- Deploy the application to a cloud platform.
