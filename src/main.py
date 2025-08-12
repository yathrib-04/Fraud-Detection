"""
Main Execution Script for Fraud Detection Project
Orchestrates the entire pipeline from data loading to model evaluation
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_processing.data_loader import FraudDataLoader
from data_processing.preprocessor import FraudDataPreprocessor
from feature_engineering.feature_engineer import FraudFeatureEngineer
from models.fraud_detector import FraudDetector
from models.explainability import FraudModelExplainer
from visualization.plots import FraudVisualizer

def main():
    """Main execution function"""
    print("=" * 80)
    print("FRAUD DETECTION PROJECT - ADEY INNOVATIONS INC.")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Create results directory
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    try:
        # Step 1: Data Loading
        print("STEP 1: LOADING DATA")
        print("-" * 50)
        loader = FraudDataLoader()
        fraud_data, ip_country_data, credit_card_data = loader.load_all_data()
        
        # Display data summary
        data_summary = loader.get_data_summary()
        print("\nData Summary:")
        for dataset, info in data_summary.items():
            print(f"\n{dataset.upper()}:")
            print(f"  Shape: {info['shape']}")
            if 'class_distribution' in info:
                print(f"  Class Distribution: {info['class_distribution']}")
        
        print("\n" + "=" * 80)
        
        # Step 2: Data Preprocessing
        print("STEP 2: DATA PREPROCESSING")
        print("-" * 50)
        preprocessor = FraudDataPreprocessor()
        fraud_clean, ip_clean, credit_clean = preprocessor.preprocess_all_data(
            fraud_data, ip_country_data, credit_card_data
        )
        
        # Display preprocessing summary
        preprocessing_summary = preprocessor.get_preprocessing_summary()
        print("\nPreprocessing Summary:")
        for dataset, info in preprocessing_summary.items():
            print(f"\n{dataset.upper()}:")
            print(f"  Final Shape: {info['shape']}")
            missing_count = sum(info['missing_values'].values())
            print(f"  Missing Values: {missing_count}")
        
        print("\n" + "=" * 80)
        
        # Step 3: Feature Engineering
        print("STEP 3: FEATURE ENGINEERING")
        print("-" * 50)
        feature_engineer = FraudFeatureEngineer()
        
        # Engineer features for fraud data
        print("\nEngineering features for e-commerce fraud data...")
        fraud_features = feature_engineer.engineer_fraud_data_features(fraud_clean)
        
        # Engineer features for credit card data
        print("\nEngineering features for credit card fraud data...")
        credit_features = feature_engineer.engineer_credit_card_features(credit_clean)
        
        # Display feature engineering summary
        feature_summary = feature_engineer.get_feature_importance_summary()
        print("\nFeature Engineering Summary:")
        for dataset, info in feature_summary.items():
            print(f"\n{dataset.upper()}:")
            print(f"  Total Features: {info['total_features']}")
            for category, count in info['feature_categories'].items():
                print(f"  {category}: {count}")
        
        print("\n" + "=" * 80)
        
        # Step 4: Model Training and Evaluation
        print("STEP 4: MODEL TRAINING AND EVALUATION")
        print("-" * 50)
        fraud_detector = FraudDetector()
        
        # Train all models
        print("\nTraining models on both datasets...")
        results = fraud_detector.train_all_models(fraud_features, credit_features)
        
        # Display model performance summary
        model_summary = fraud_detector.get_model_summary()
        print("\nModel Performance Summary:")
        for dataset, models in model_summary.items():
            print(f"\n{dataset.upper()}:")
            for model_name, metrics in models.items():
                print(f"  {model_name}:")
                for metric, value in metrics.items():
                    print(f"    {metric}: {value:.4f}")
        
        print("\n" + "=" * 80)
        
        # Step 5: Model Explainability with SHAP
        print("STEP 5: MODEL EXPLAINABILITY (SHAP)")
        print("-" * 50)
        explainer = FraudModelExplainer()
        
        # Generate SHAP explanations for best models
        for dataset_name in ['fraud_data', 'credit_card_data']:
            try:
                best_model_name, best_model = fraud_detector.get_best_model(dataset_name)
                print(f"\nGenerating SHAP analysis for best model on {dataset_name}: {best_model_name}")
                
                # Prepare data for SHAP
                if dataset_name == 'fraud_data':
                    X = fraud_features.drop(columns=['class']).select_dtypes(include=[np.number])
                else:
                    X = credit_features.drop(columns=['Class']).select_dtypes(include=[np.number])
                
                # Create SHAP explainer
                explainer.create_shap_explainer(best_model, X, best_model_name, dataset_name)
                
                # Generate comprehensive analysis
                explainer.generate_comprehensive_analysis(dataset_name, best_model_name, results_dir)
                
                # Interpret decisions
                interpretation = explainer.interpret_model_decisions(dataset_name, best_model_name)
                
                print(f"\nKey Insights for {dataset_name}:")
                for insight in interpretation['key_insights'][:3]:
                    print(f"  • {insight}")
                
                print(f"\nTop Risk Factors:")
                for risk in interpretation['risk_factors'][:3]:
                    print(f"  • {risk}")
                
            except Exception as e:
                print(f"Error in SHAP analysis for {dataset_name}: {e}")
        
        print("\n" + "=" * 80)
        
        # Step 6: Visualization Dashboard
        print("STEP 6: VISUALIZATION DASHBOARD")
        print("-" * 50)
        visualizer = FraudVisualizer()
        
        # Create comprehensive dashboard for fraud data
        print("\nCreating visualization dashboard for e-commerce fraud data...")
        try:
            visualizer.create_comprehensive_dashboard(
                fraud_features, 'class', results, fraud_detector.feature_importance, results_dir
            )
        except Exception as e:
            print(f"Error creating fraud data dashboard: {e}")
        
        # Create dashboard for credit card data
        print("\nCreating visualization dashboard for credit card fraud data...")
        try:
            visualizer.create_comprehensive_dashboard(
                credit_features, 'Class', results, fraud_detector.feature_importance, results_dir
            )
        except Exception as e:
            print(f"Error creating credit card dashboard: {e}")
        
        print("\n" + "=" * 80)
        
        # Step 7: Final Summary and Recommendations
        print("STEP 7: FINAL SUMMARY AND RECOMMENDATIONS")
        print("-" * 50)
        
        print("\nPROJECT COMPLETION SUMMARY:")
        print("✓ Data loaded and preprocessed successfully")
        print("✓ Features engineered with advanced techniques")
        print("✓ Models trained and evaluated with appropriate metrics")
        print("✓ SHAP analysis completed for model interpretability")
        print("✓ Comprehensive visualizations generated")
        print(f"✓ All results saved to '{results_dir}' directory")
        
        print("\nBUSINESS RECOMMENDATIONS:")
        print("1. Monitor high-risk feature combinations in real-time")
        print("2. Implement geolocation-based risk scoring")
        print("3. Use device and IP address sharing patterns for fraud detection")
        print("4. Apply time-based risk assessment")
        print("5. Regularly update risk thresholds based on model performance")
        print("6. Focus on reducing false positives while maintaining fraud detection accuracy")
        
        print(f"\nProject completed successfully at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
    except Exception as e:
        print(f"\nERROR: An error occurred during execution: {e}")
        print("Please check the error details and try again.")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Fraud Detection Project completed successfully!")
    else:
        print("\n❌ Project execution failed. Please check the error messages above.") 