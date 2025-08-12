"""
Fraud Detection Model Module
Handles class imbalance, trains multiple models, and evaluates performance
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, average_precision_score, f1_score,
    roc_curve, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
import warnings
warnings.filterwarnings('ignore')

class FraudDetector:
    """Class to train and evaluate fraud detection models"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.feature_importance = {}
        
    def handle_class_imbalance(self, X: pd.DataFrame, y: pd.Series, 
                              method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
        """Handle class imbalance using various sampling techniques"""
        print(f"Handling class imbalance using {method.upper()}...")
        
        print(f"Original class distribution: {y.value_counts().to_dict()}")
        
        if method == 'smote':
            sampler = SMOTE(random_state=self.random_state)
        elif method == 'undersample':
            sampler = RandomUnderSampler(random_state=self.random_state)
        elif method == 'smoteenn':
            sampler = SMOTEENN(random_state=self.random_state)
        else:
            print("Invalid method, using SMOTE")
            sampler = SMOTE(random_state=self.random_state)
        
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        print(f"Resampled class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        return X_resampled, y_resampled
    
    def prepare_data(self, df: pd.DataFrame, target_col: str, 
                    test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """Prepare data for training by separating features and target"""
        print(f"Preparing data with target column: {target_col}")
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Remove any remaining non-numeric columns
        X = X.select_dtypes(include=[np.number])
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, X_train: pd.DataFrame, y_train: pd.DataFrame,
                                 X_test: pd.DataFrame, y_test: pd.Series,
                                 dataset_name: str) -> Dict[str, Any]:
        """Train logistic regression model"""
        print("Training Logistic Regression model...")
        
        # Handle class imbalance
        X_train_resampled, y_train_resampled = self.handle_class_imbalance(
            X_train, y_train, method='smote'
        )
        
        # Train model
        model = LogisticRegression(random_state=self.random_state, max_iter=1000)
        model.fit(X_train_resampled, y_train_resampled)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate model
        results = self.evaluate_model(y_test, y_pred, y_pred_proba, 'Logistic Regression')
        
        # Store model and results
        self.models[f'{dataset_name}_logistic'] = model
        self.results[f'{dataset_name}_logistic'] = results
        
        # Feature importance (coefficients)
        feature_names = X_train.columns.tolist()
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': np.abs(model.coef_[0])
        }).sort_values('importance', ascending=False)
        
        self.feature_importance[f'{dataset_name}_logistic'] = importance_df
        
        print("Logistic Regression training completed!")
        return results
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.DataFrame,
                           X_test: pd.DataFrame, y_test: pd.Series,
                           dataset_name: str) -> Dict[str, Any]:
        """Train Random Forest model"""
        print("Training Random Forest model...")
        
        # Handle class imbalance
        X_train_resampled, y_train_resampled = self.handle_class_imbalance(
            X_train, y_train, method='smote'
        )
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        model.fit(X_train_resampled, y_train_resampled)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate model
        results = self.evaluate_model(y_test, y_pred, y_pred_proba, 'Random Forest')
        
        # Store model and results
        self.models[f'{dataset_name}_random_forest'] = model
        self.results[f'{dataset_name}_random_forest'] = results
        
        # Feature importance
        feature_names = X_train.columns.tolist()
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.feature_importance[f'{dataset_name}_random_forest'] = importance_df
        
        print("Random Forest training completed!")
        return results
    
    def evaluate_model(self, y_true: pd.Series, y_pred: np.ndarray, 
                      y_pred_proba: np.ndarray, model_name: str) -> Dict[str, Any]:
        """Evaluate model performance using multiple metrics"""
        print(f"Evaluating {model_name}...")
        
        # Basic metrics
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        # AUC metrics
        auc_roc = roc_auc_score(y_true, y_pred_proba)
        auc_pr = average_precision_score(y_true, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        class_report = classification_report(y_true, y_pred, output_dict=True)
        
        results = {
            'model_name': model_name,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc_roc,
            'auc_pr': auc_pr,
            'confusion_matrix': cm,
            'classification_report': class_report,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"{model_name} Results:")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  AUC-ROC: {auc_roc:.4f}")
        print(f"  AUC-PR: {auc_pr:.4f}")
        
        return results
    
    def cross_validate_model(self, X: pd.DataFrame, y: pd.Series, 
                           model, cv_folds: int = 5) -> Dict[str, Any]:
        """Perform cross-validation"""
        print(f"Performing {cv_folds}-fold cross-validation...")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        # Handle class imbalance for CV
        X_resampled, y_resampled = self.handle_class_imbalance(X, y, method='smote')
        
        # CV scores
        cv_scores = cross_val_score(model, X_resampled, y_resampled, cv=cv, scoring='f1')
        
        cv_results = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_min': cv_scores.min(),
            'cv_max': cv_scores.max()
        }
        
        print(f"Cross-validation F1 scores: {cv_scores}")
        print(f"Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return cv_results
    
    def train_all_models(self, fraud_data: pd.DataFrame, credit_card_data: pd.DataFrame) -> Dict[str, Any]:
        """Train all models on both datasets"""
        print("Training all models on both datasets...")
        
        all_results = {}
        
        # Train on fraud data
        if fraud_data is not None:
            print("\n=== Training on E-commerce Fraud Data ===")
            X_train, X_test, y_train, y_test = self.prepare_data(fraud_data, 'class')
            
            # Train models
            lr_results = self.train_logistic_regression(X_train, y_train, X_test, y_test, 'fraud')
            rf_results = self.train_random_forest(X_train, y_train, X_test, y_test, 'fraud')
            
            all_results['fraud_data'] = {
                'logistic_regression': lr_results,
                'random_forest': rf_results
            }
        
        # Train on credit card data
        if credit_card_data is not None:
            print("\n=== Training on Credit Card Fraud Data ===")
            X_train, X_test, y_train, y_test = self.prepare_data(credit_card_data, 'Class')
            
            # Train models
            lr_results = self.train_logistic_regression(X_train, y_train, X_test, y_test, 'credit')
            rf_results = self.train_random_forest(X_train, y_train, X_test, y_test, 'credit')
            
            all_results['credit_card_data'] = {
                'logistic_regression': lr_results,
                'random_forest': rf_results
            }
        
        return all_results
    
    def get_best_model(self, dataset_name: str) -> Tuple[str, Any]:
        """Get the best performing model for a dataset"""
        if dataset_name not in ['fraud_data', 'credit_card_data']:
            raise ValueError("Dataset name must be 'fraud_data' or 'credit_card_data'")
        
        # Compare models based on F1-score (good balance for imbalanced data)
        lr_f1 = self.results[f'{dataset_name}_logistic']['f1_score']
        rf_f1 = self.results[f'{dataset_name}_random_forest']['f1_score']
        
        if lr_f1 > rf_f1:
            best_model_name = 'logistic_regression'
            best_model = self.models[f'{dataset_name}_logistic']
            print(f"Best model for {dataset_name}: Logistic Regression (F1: {lr_f1:.4f})")
        else:
            best_model_name = 'random_forest'
            best_model = self.models[f'{dataset_name}_random_forest']
            print(f"Best model for {dataset_name}: Random Forest (F1: {rf_f1:.4f})")
        
        return best_model_name, best_model
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of all trained models"""
        summary = {}
        
        for dataset in ['fraud_data', 'credit_card_data']:
            if f'{dataset}_logistic' in self.results:
                summary[dataset] = {
                    'logistic_regression': {
                        'f1_score': self.results[f'{dataset}_logistic']['f1_score'],
                        'auc_roc': self.results[f'{dataset}_logistic']['auc_roc'],
                        'auc_pr': self.results[f'{dataset}_logistic']['auc_pr']
                    },
                    'random_forest': {
                        'f1_score': self.results[f'{dataset}_random_forest']['f1_score'],
                        'auc_roc': self.results[f'{dataset}_random_forest']['auc_roc'],
                        'auc_pr': self.results[f'{dataset}_random_forest']['auc_pr']
                    }
                }
        
        return summary

if __name__ == "__main__":
    # Test the fraud detector
    from data_processing.data_loader import FraudDataLoader
    from data_processing.preprocessor import FraudDataPreprocessor
    from feature_engineering.feature_engineer import FraudFeatureEngineer
    
    # Load and process data
    loader = FraudDataLoader()
    fraud_data, ip_country_data, credit_card_data = loader.load_all_data()
    
    preprocessor = FraudDataPreprocessor()
    fraud_clean, ip_clean, credit_clean = preprocessor.preprocess_all_data(
        fraud_data, ip_country_data, credit_card_data
    )
    
    feature_engineer = FraudFeatureEngineer()
    fraud_features = feature_engineer.engineer_fraud_data_features(fraud_clean)
    credit_features = feature_engineer.engineer_credit_card_features(credit_clean)
    
    # Train models
    fraud_detector = FraudDetector()
    results = fraud_detector.train_all_models(fraud_features, credit_features)
    
    print("\n=== Model Training Summary ===")
    summary = fraud_detector.get_model_summary()
    for dataset, models in summary.items():
        print(f"\n{dataset.upper()}:")
        for model_name, metrics in models.items():
            print(f"  {model_name}:")
            for metric, value in metrics.items():
                print(f"    {metric}: {value:.4f}") 