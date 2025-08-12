# Fraud Detection Project - Adey Innovations Inc.

## Overview
This project focuses on building robust fraud detection models for both e-commerce transactions and bank credit transactions. The goal is to create accurate models that can identify fraudulent activities while maintaining a good balance between security and user experience.

## Project Structure
```
Fraud Detection/
├── data/                           # Data files
├── notebooks/                      # Jupyter notebooks for analysis
├── src/                           # Source code
│   ├── data_processing/           # Data preprocessing modules
│   ├── feature_engineering/       # Feature engineering modules
│   ├── models/                    # Model training and evaluation
│   └── visualization/             # Plotting and visualization
├── results/                       # Model results and outputs
├── requirements.txt               # Python dependencies
└── README.md                     # This file
```

## Datasets
1. **Fraud_Data.csv** - E-commerce transaction data
2. **IpAddress_to_Country.csv** - IP address to country mapping
3. **creditcard.csv** - Bank transaction data

## Key Features
- Advanced data preprocessing and cleaning
- Feature engineering including geolocation analysis
- Handling class imbalance with SMOTE
- Multiple ML models (Logistic Regression + Ensemble)
- Model explainability using SHAP
- Comprehensive evaluation metrics

## Requirements
- Python 3.8+
- pandas, numpy, scikit-learn
- matplotlib, seaborn
- shap, imbalanced-learn
- jupyter

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run data preprocessing: `python src/data_processing/main.py`
3. Train models: `python src/models/train_models.py`
4. Generate SHAP analysis: `python src/models/explainability.py`

## Business Impact
- Improved fraud detection accuracy
- Reduced false positives and false negatives
- Enhanced customer trust and security
- Real-time monitoring capabilities 