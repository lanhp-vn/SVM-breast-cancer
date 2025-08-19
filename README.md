# SVM Breast Cancer Classification

This project implements and compares multiple machine learning classifiers for breast cancer diagnosis using the Wisconsin Breast Cancer dataset.

## Dataset
- **Source**: Wisconsin Breast Cancer dataset
- **Features**: 10 numerical features (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension)
- **Target**: Binary classification (Malignant/Benign)
- **Size**: 569 samples (original), 368 samples after outlier removal
- **Class Distribution**: Imbalanced (260 benign, 108 malignant) → Balanced using SMOTE (260 each)

## Models Implemented

### 1. Support Vector Machine (SVM)
- **Best Parameters**: C=1000, gamma=0.001
- **Accuracy**: 91.30%
- **Precision**: 87.50%
- **Recall**: 80.77%
- **F1-Score**: 84.00%

### 2. Logistic Regression
- **Accuracy**: 90.22%
- **Precision**: 87.50%
- **Recall**: 77.78%
- **F1-Score**: 82.35%

### 3. Naive Bayes
- **Best Parameters**: var_smoothing=0.001
- **Accuracy**: 91.30%
- **Precision**: 83.33%
- **Recall**: 83.33%
- **F1-Score**: 83.33%

### 4. Decision Tree
- **Best Parameters**: criterion=gini, max_depth=7, min_samples_split=8
- **Accuracy**: 88.04%
- **Precision**: 87.50%
- **Recall**: 77.78%
- **F1-Score**: 82.35%

### 5. Random Forest
- **Best Parameters**: criterion=gini, max_depth=20, min_samples_split=2
- **Accuracy**: 73.91%
- **Precision**: 87.50%
- **Recall**: 75.00%
- **F1-Score**: 80.77%

## Key Findings

- **Best Overall Performance**: Naive Bayes and SVM tied at 91.30% accuracy
- **Feature Importance**: Concave points (72.9%) and area (9.9%) are most critical for classification
- **Data Preprocessing**: SMOTE oversampling successfully balanced the imbalanced dataset
- **Outlier Removal**: 98th percentile threshold removed extreme values, improving model robustness

## Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **SVM** | 91.30% | 87.50% | 80.77% | 84.00% |
| **Logistic Regression** | 90.22% | 87.50% | 77.78% | 82.35% |
| **Naive Bayes** | 91.30% | 83.33% | 83.33% | 83.33% |
| **Decision Tree** | 88.04% | 87.50% | 77.78% | 82.35% |
| **Random Forest** | 73.91% | 87.50% | 75.00% | 80.77% |

## Technologies Used
- Python, scikit-learn, pandas, numpy
- SMOTE for handling imbalanced data
- GridSearchCV for hyperparameter tuning
- StandardScaler for feature normalization

## Files
- `main.ipynb`: Complete analysis notebook
- `data-breast-cancer.csv`: Dataset
- `README.md`: This file
