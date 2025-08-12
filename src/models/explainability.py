"""
Model Explainability Module using SHAP
Generates and interprets SHAP plots for fraud detection models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class FraudModelExplainer:
    """Class to explain fraud detection models using SHAP"""
    
    def __init__(self):
        self.explainers = {}
        self.shap_values = {}
        self.feature_names = {}
        
    def create_shap_explainer(self, model, X_train: pd.DataFrame, 
                             model_name: str, dataset_name: str):
        """Create SHAP explainer for a model"""
        print(f"Creating SHAP explainer for {model_name} on {dataset_name}...")
        
        try:
            # Create explainer based on model type
            if hasattr(model, 'coef_'):  # Linear model (Logistic Regression)
                explainer = shap.LinearExplainer(model, X_train)
                shap_values = explainer.shap_values(X_train)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # Get positive class values
            else:  # Tree-based model (Random Forest)
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_train)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # Get positive class values
            
            # Store explainer and values
            self.explainers[f'{dataset_name}_{model_name}'] = explainer
            self.shap_values[f'{dataset_name}_{model_name}'] = shap_values
            self.feature_names[f'{dataset_name}_{model_name}'] = X_train.columns.tolist()
            
            print(f"SHAP explainer created successfully for {model_name}")
            return explainer, shap_values
            
        except Exception as e:
            print(f"Error creating SHAP explainer: {e}")
            return None, None
    
    def generate_summary_plot(self, dataset_name: str, model_name: str, 
                            max_display: int = 20, save_path: str = None):
        """Generate SHAP summary plot"""
        print(f"Generating SHAP summary plot for {model_name} on {dataset_name}...")
        
        key = f'{dataset_name}_{model_name}'
        if key not in self.shap_values:
            print(f"No SHAP values found for {key}")
            return
        
        shap_values = self.shap_values[key]
        feature_names = self.feature_names[key]
        
        # Create summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, 
            feature_names=feature_names,
            max_display=max_display,
            show=False
        )
        plt.title(f'SHAP Summary Plot - {model_name} on {dataset_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/shap_summary_{dataset_name}_{model_name}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
        print("Summary plot generated successfully!")
    
    def generate_force_plot(self, dataset_name: str, model_name: str, 
                           sample_idx: int = 0, save_path: str = None):
        """Generate SHAP force plot for a specific sample"""
        print(f"Generating SHAP force plot for sample {sample_idx}...")
        
        key = f'{dataset_name}_{model_name}'
        if key not in self.shap_values:
            print(f"No SHAP values found for {key}")
            return
        
        shap_values = self.shap_values[key]
        feature_names = self.feature_names[key]
        
        # Create force plot
        plt.figure(figsize=(12, 6))
        shap.force_plot(
            shap_values[sample_idx],
            feature_names=feature_names,
            show=False
        )
        plt.title(f'SHAP Force Plot - Sample {sample_idx} - {model_name} on {dataset_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/shap_force_{dataset_name}_{model_name}_sample{sample_idx}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
        print("Force plot generated successfully!")
    
    def generate_dependence_plot(self, dataset_name: str, model_name: str, 
                               feature_name: str, save_path: str = None):
        """Generate SHAP dependence plot for a specific feature"""
        print(f"Generating SHAP dependence plot for feature: {feature_name}...")
        
        key = f'{dataset_name}_{model_name}'
        if key not in self.shap_values:
            print(f"No SHAP values found for {key}")
            return
        
        shap_values = self.shap_values[key]
        feature_names = self.feature_names[key]
        
        # Find feature index
        try:
            feature_idx = feature_names.index(feature_name)
        except ValueError:
            print(f"Feature '{feature_name}' not found in dataset")
            return
        
        # Create dependence plot
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature_idx,
            shap_values,
            feature_names=feature_names,
            show=False
        )
        plt.title(f'SHAP Dependence Plot - {feature_name} - {model_name} on {dataset_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/shap_dependence_{dataset_name}_{model_name}_{feature_name}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
        print("Dependence plot generated successfully!")
    
    def generate_waterfall_plot(self, dataset_name: str, model_name: str, 
                               sample_idx: int = 0, save_path: str = None):
        """Generate SHAP waterfall plot for a specific sample"""
        print(f"Generating SHAP waterfall plot for sample {sample_idx}...")
        
        key = f'{dataset_name}_{model_name}'
        if key not in self.shap_values:
            print(f"No SHAP values found for {key}")
            return
        
        shap_values = self.shap_values[key]
        feature_names = self.feature_names[key]
        
        # Create waterfall plot
        plt.figure(figsize=(12, 8))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[sample_idx],
                feature_names=feature_names
            ),
            show=False
        )
        plt.title(f'SHAP Waterfall Plot - Sample {sample_idx} - {model_name} on {dataset_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/shap_waterfall_{dataset_name}_{model_name}_sample{sample_idx}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
        print("Waterfall plot generated successfully!")
    
    def get_feature_importance_ranking(self, dataset_name: str, model_name: str, 
                                     top_n: int = 20) -> pd.DataFrame:
        """Get feature importance ranking based on SHAP values"""
        key = f'{dataset_name}_{model_name}'
        if key not in self.shap_values:
            print(f"No SHAP values found for {key}")
            return pd.DataFrame()
        
        shap_values = self.shap_values[key]
        feature_names = self.feature_names[key]
        
        # Calculate mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(axis=0)
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'mean_abs_shap': mean_shap
        }).sort_values('mean_abs_shap', ascending=False)
        
        return importance_df.head(top_n)
    
    def generate_comprehensive_analysis(self, dataset_name: str, model_name: str, 
                                      save_path: str = "results"):
        """Generate comprehensive SHAP analysis for a model"""
        print(f"Generating comprehensive SHAP analysis for {model_name} on {dataset_name}...")
        
        # Create results directory if it doesn't exist
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Generate all plots
        self.generate_summary_plot(dataset_name, model_name, save_path=save_path)
        self.generate_force_plot(dataset_name, model_name, save_path=save_path)
        self.generate_waterfall_plot(dataset_name, model_name, save_path=save_path)
        
        # Get top features and generate dependence plots
        top_features = self.get_feature_importance_ranking(dataset_name, model_name, top_n=5)
        
        for feature in top_features['feature']:
            try:
                self.generate_dependence_plot(dataset_name, model_name, feature, save_path=save_path)
            except Exception as e:
                print(f"Could not generate dependence plot for {feature}: {e}")
        
        # Save feature importance ranking
        top_features.to_csv(f"{save_path}/feature_importance_{dataset_name}_{model_name}.csv", index=False)
        
        print(f"Comprehensive analysis completed and saved to {save_path}")
    
    def interpret_model_decisions(self, dataset_name: str, model_name: str) -> Dict[str, Any]:
        """Interpret model decisions based on SHAP analysis"""
        print(f"Interpreting model decisions for {model_name} on {dataset_name}...")
        
        key = f'{dataset_name}_{model_name}'
        if key not in self.shap_values:
            print(f"No SHAP values found for {key}")
            return {}
        
        # Get feature importance
        importance_df = self.get_feature_importance_ranking(dataset_name, model_name, top_n=10)
        
        # Analyze top features
        interpretation = {
            'top_features': importance_df.to_dict('records'),
            'key_insights': [],
            'risk_factors': [],
            'recommendations': []
        }
        
        # Generate insights based on feature types
        for _, row in importance_df.head(5).iterrows():
            feature = row['feature']
            importance = row['mean_abs_shap']
            
            if 'time' in feature.lower():
                interpretation['key_insights'].append(
                    f"Time-based feature '{feature}' has high importance ({importance:.4f}), "
                    "suggesting temporal patterns are crucial for fraud detection"
                )
            
            elif 'amount' in feature.lower() or 'purchase' in feature.lower():
                interpretation['key_insights'].append(
                    f"Transaction amount feature '{feature}' is highly important ({importance:.4f}), "
                    "indicating monetary patterns are key fraud indicators"
                )
            
            elif 'country' in feature.lower() or 'ip' in feature.lower():
                interpretation['key_insights'].append(
                    f"Geolocation feature '{feature}' shows high importance ({importance:.4f}), "
                    "suggesting location-based risk assessment is valuable"
                )
            
            elif 'device' in feature.lower() or 'browser' in feature.lower():
                interpretation['key_insights'].append(
                    f"Device/browser feature '{feature}' is important ({importance:.4f}), "
                    "indicating technical fingerprinting helps identify fraud"
                )
        
        # Generate risk factors
        interpretation['risk_factors'] = [
            "High-value transactions outside business hours",
            "Multiple users per device or IP address",
            "Transactions from high-risk countries",
            "Unusual time patterns (very short or long intervals)",
            "Device/browser combinations with high fraud rates"
        ]
        
        # Generate recommendations
        interpretation['recommendations'] = [
            "Implement real-time monitoring for high-risk feature combinations",
            "Use geolocation-based risk scoring",
            "Monitor device and IP address sharing patterns",
            "Implement time-based risk assessment",
            "Regularly update risk thresholds based on SHAP analysis"
        ]
        
        return interpretation
    
    def compare_models_explainability(self, dataset_name: str) -> Dict[str, Any]:
        """Compare explainability between different models on the same dataset"""
        print(f"Comparing explainability between models on {dataset_name}...")
        
        comparison = {}
        
        for model_name in ['logistic_regression', 'random_forest']:
            key = f'{dataset_name}_{model_name}'
            if key in self.shap_values:
                # Get feature importance
                importance_df = self.get_feature_importance_ranking(dataset_name, model_name, top_n=10)
                
                comparison[model_name] = {
                    'top_features': importance_df.head(5)['feature'].tolist(),
                    'feature_importance': importance_df.head(5)['mean_abs_shap'].tolist()
                }
        
        # Analyze differences
        if 'logistic_regression' in comparison and 'random_forest' in comparison:
            lr_features = set(comparison['logistic_regression']['top_features'])
            rf_features = set(comparison['random_forest']['top_features'])
            
            common_features = lr_features.intersection(rf_features)
            unique_lr = lr_features - rf_features
            unique_rf = rf_features - lr_features
            
            comparison['analysis'] = {
                'common_features': list(common_features),
                'unique_to_logistic': list(unique_lr),
                'unique_to_random_forest': list(unique_rf),
                'agreement_level': len(common_features) / len(lr_features.union(rf_features))
            }
        
        return comparison

if __name__ == "__main__":
    # Test the explainability module
    from data_processing.data_loader import FraudDataLoader
    from data_processing.preprocessor import FraudDataPreprocessor
    from feature_engineering.feature_engineer import FraudFeatureEngineer
    from models.fraud_detector import FraudDetector
    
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
    
    # Create explainer
    explainer = FraudModelExplainer()
    
    # Generate SHAP explanations for best models
    for dataset_name in ['fraud_data', 'credit_card_data']:
        best_model_name, best_model = fraud_detector.get_best_model(dataset_name)
        
        # Prepare data for SHAP
        if dataset_name == 'fraud_data':
            X = fraud_features.drop(columns=['class']).select_dtypes(include=[np.number])
        else:
            X = credit_features.drop(columns=['Class']).select_dtypes(include=[np.number])
        
        # Create SHAP explainer
        explainer.create_shap_explainer(best_model, X, best_model_name, dataset_name)
        
        # Generate comprehensive analysis
        explainer.generate_comprehensive_analysis(dataset_name, best_model_name)
        
        # Interpret decisions
        interpretation = explainer.interpret_model_decisions(dataset_name, best_model_name)
        
        print(f"\n=== Model Interpretation for {dataset_name} ===")
        print(f"Top Features: {[f['feature'] for f in interpretation['top_features'][:5]]}")
        print(f"Key Insights: {interpretation['key_insights'][:3]}")
        print(f"Risk Factors: {interpretation['risk_factors'][:3]}")
        print(f"Recommendations: {interpretation['recommendations'][:3]}")
    
    # Compare models
    comparison = explainer.compare_models_explainability('fraud_data')
    print(f"\n=== Model Comparison ===")
    print(f"Agreement Level: {comparison.get('analysis', {}).get('agreement_level', 0):.2f}") 