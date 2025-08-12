"""
Visualization Module for Fraud Detection Project
Generates EDA plots, model performance visualizations, and feature importance charts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class FraudVisualizer:
    """Class to create comprehensive visualizations for fraud detection"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
        
    def plot_class_distribution(self, df: pd.DataFrame, target_col: str, 
                               title: str = "Class Distribution", save_path: str = None):
        """Plot class distribution with detailed statistics"""
        plt.figure(figsize=self.figsize)
        
        # Count plot
        ax1 = plt.subplot(1, 2, 1)
        sns.countplot(data=df, x=target_col, palette=self.colors[:2])
        plt.title(f"{title} - Count Plot")
        plt.xlabel("Class")
        plt.ylabel("Count")
        
        # Add value labels on bars
        for i, v in enumerate(df[target_col].value_counts().values):
            plt.text(i, v + v*0.01, str(v), ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        ax2 = plt.subplot(1, 2, 2)
        class_counts = df[target_col].value_counts()
        plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%', 
                colors=self.colors[:2], startangle=90)
        plt.title(f"{title} - Pie Chart")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/class_distribution_{target_col}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Print statistics
        print(f"\nClass Distribution Statistics for {target_col}:")
        print(f"Total samples: {len(df)}")
        print(f"Class 0 (Legitimate): {class_counts.get(0, 0)} ({class_counts.get(0, 0)/len(df)*100:.2f}%)")
        print(f"Class 1 (Fraud): {class_counts.get(1, 0)} ({class_counts.get(1, 0)/len(df)*100:.2f}%)")
        print(f"Imbalance ratio: {class_counts.get(0, 0)/class_counts.get(1, 0):.2f}:1")
    
    def plot_numerical_distributions(self, df: pd.DataFrame, numerical_cols: List[str], 
                                   target_col: str, save_path: str = None):
        """Plot distributions of numerical features by class"""
        n_cols = len(numerical_cols)
        n_rows = (n_cols + 2) // 3  # 3 columns per row
        
        plt.figure(figsize=(18, 5 * n_rows))
        
        for i, col in enumerate(numerical_cols):
            plt.subplot(n_rows, 3, i + 1)
            
            # Plot distributions by class
            for class_val in sorted(df[target_col].unique()):
                subset = df[df[target_col] == class_val]
                plt.hist(subset[col], alpha=0.7, label=f'Class {class_val}', 
                        bins=30, color=self.colors[class_val])
            
            plt.title(f"Distribution of {col} by Class")
            plt.xlabel(col)
            plt.ylabel("Frequency")
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/numerical_distributions_{target_col}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_categorical_distributions(self, df: pd.DataFrame, categorical_cols: List[str], 
                                     target_col: str, save_path: str = None):
        """Plot distributions of categorical features by class"""
        n_cols = len(categorical_cols)
        n_rows = (n_cols + 2) // 3
        
        plt.figure(figsize=(18, 5 * n_rows))
        
        for i, col in enumerate(categorical_cols):
            plt.subplot(n_rows, 3, i + 1)
            
            # Create cross-tabulation
            cross_tab = pd.crosstab(df[col], df[target_col], normalize='index')
            
            # Stacked bar plot
            cross_tab.plot(kind='bar', stacked=True, color=self.colors[:2], ax=plt.gca())
            plt.title(f"Distribution of {col} by Class")
            plt.xlabel(col)
            plt.ylabel("Proportion")
            plt.legend(['Class 0', 'Class 1'])
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/categorical_distributions_{target_col}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_correlation_matrix(self, df: pd.DataFrame, target_col: str, 
                              save_path: str = None):
        """Plot correlation matrix with target variable"""
        # Select numerical columns
        numerical_df = df.select_dtypes(include=[np.number])
        
        # Calculate correlations
        correlations = numerical_df.corr()
        
        # Sort by correlation with target
        target_correlations = correlations[target_col].abs().sort_values(ascending=False)
        
        plt.figure(figsize=(15, 10))
        
        # Plot correlation matrix
        plt.subplot(1, 2, 1)
        mask = np.triu(np.ones_like(correlations, dtype=bool))
        sns.heatmap(correlations, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": .8})
        plt.title("Correlation Matrix")
        
        # Plot top correlations with target
        plt.subplot(1, 2, 2)
        top_correlations = target_correlations.head(15)
        colors = ['red' if x < 0 else 'blue' for x in correlations[target_col][top_correlations.index]]
        
        bars = plt.barh(range(len(top_correlations)), top_correlations.values, color=colors)
        plt.yticks(range(len(top_correlations)), top_correlations.index)
        plt.xlabel("Absolute Correlation with Target")
        plt.title("Top 15 Features by Correlation with Target")
        plt.grid(True, alpha=0.3)
        
        # Add correlation values on bars
        for i, (bar, corr) in enumerate(zip(bars, top_correlations.values)):
            plt.text(corr + 0.01, i, f'{corr:.3f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/correlation_analysis_{target_col}.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
        
        print(f"\nTop 10 Features by Correlation with {target_col}:")
        for i, (feature, corr) in enumerate(target_correlations.head(10).items()):
            print(f"{i+1:2d}. {feature:30s}: {corr:.4f}")
    
    def plot_model_performance_comparison(self, results: Dict[str, Any], 
                                        save_path: str = None):
        """Plot comparison of model performance metrics"""
        # Extract metrics for plotting
        models = []
        f1_scores = []
        auc_roc_scores = []
        auc_pr_scores = []
        
        for dataset_name, dataset_results in results.items():
            for model_name, model_results in dataset_results.items():
                models.append(f"{dataset_name}\n{model_name}")
                f1_scores.append(model_results['f1_score'])
                auc_roc_scores.append(model_results['auc_roc'])
                auc_pr_scores.append(model_results['auc_pr'])
        
        # Create comparison plots
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # F1 Score comparison
        bars1 = axes[0].bar(models, f1_scores, color=self.colors[:len(models)])
        axes[0].set_title("F1 Score Comparison")
        axes[0].set_ylabel("F1 Score")
        axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars1, f1_scores):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # AUC-ROC comparison
        bars2 = axes[1].bar(models, auc_roc_scores, color=self.colors[:len(models)])
        axes[1].set_title("AUC-ROC Comparison")
        axes[1].set_ylabel("AUC-ROC")
        axes[1].set_ylim(0, 1)
        axes[1].tick_params(axis='x', rotation=45)
        
        for bar, score in zip(bars2, auc_roc_scores):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # AUC-PR comparison
        bars3 = axes[2].bar(models, auc_pr_scores, color=self.colors[:len(models)])
        axes[2].set_title("AUC-PR Comparison")
        axes[2].set_ylabel("AUC-PR")
        axes[2].set_ylim(0, 1)
        axes[2].tick_params(axis='x', rotation=45)
        
        for bar, score in zip(bars3, auc_pr_scores):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/model_performance_comparison.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrices(self, results: Dict[str, Any], save_path: str = None):
        """Plot confusion matrices for all models"""
        n_models = sum(len(dataset_results) for dataset_results in results.values())
        n_cols = min(3, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols
        
        plt.figure(figsize=(6 * n_cols, 5 * n_rows))
        
        plot_idx = 1
        for dataset_name, dataset_results in results.items():
            for model_name, model_results in dataset_results.items():
                plt.subplot(n_rows, n_cols, plot_idx)
                
                cm = model_results['confusion_matrix']
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=['Legitimate', 'Fraud'],
                           yticklabels=['Legitimate', 'Fraud'])
                plt.title(f"{dataset_name}\n{model_name}")
                plt.ylabel("True Label")
                plt.xlabel("Predicted Label")
                
                plot_idx += 1
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/confusion_matrices.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(self, feature_importance: Dict[str, pd.DataFrame], 
                               top_n: int = 15, save_path: str = None):
        """Plot feature importance for all models"""
        n_models = len(feature_importance)
        n_cols = min(2, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols
        
        plt.figure(figsize=(8 * n_cols, 6 * n_rows))
        
        for i, (model_key, importance_df) in enumerate(feature_importance.items()):
            plt.subplot(n_rows, n_cols, i + 1)
            
            # Get top features
            top_features = importance_df.head(top_n)
            
            # Create horizontal bar plot
            bars = plt.barh(range(len(top_features)), top_features['importance'], 
                           color=self.colors[i % len(self.colors)])
            
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel("Feature Importance")
            plt.title(f"Feature Importance - {model_key}")
            plt.gca().invert_yaxis()
            plt.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for j, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
                plt.text(bar.get_width() + bar.get_width()*0.01, bar.get_y() + bar.get_height()/2, 
                        f'{importance:.4f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/feature_importance.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curves(self, results: Dict[str, Any], save_path: str = None):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(12, 8))
        
        for dataset_name, dataset_results in results.items():
            for model_name, model_results in dataset_results.items():
                # Calculate ROC curve
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(model_results['y_true'], model_results['probabilities'])
                
                plt.plot(fpr, tpr, label=f"{dataset_name} - {model_name} (AUC = {model_results['auc_roc']:.3f})",
                        linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(f"{save_path}/roc_curves.png", 
                       dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_comprehensive_dashboard(self, df: pd.DataFrame, target_col: str, 
                                     results: Dict[str, Any], feature_importance: Dict[str, pd.DataFrame],
                                     save_path: str = "results"):
        """Create a comprehensive visualization dashboard"""
        print("Creating comprehensive visualization dashboard...")
        
        # Create results directory
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. Class distribution
        self.plot_class_distribution(df, target_col, save_path=save_path)
        
        # 2. Numerical distributions (if numerical columns exist)
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numerical_cols:
            numerical_cols.remove(target_col)
        
        if len(numerical_cols) > 0:
            # Limit to top 9 numerical columns for readability
            top_numerical = numerical_cols[:9]
            self.plot_numerical_distributions(df, top_numerical, target_col, save_path=save_path)
        
        # 3. Categorical distributions (if categorical columns exist)
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if len(categorical_cols) > 0:
            # Limit to top 9 categorical columns
            top_categorical = categorical_cols[:9]
            self.plot_categorical_distributions(df, top_categorical, target_col, save_path=save_path)
        
        # 4. Correlation analysis
        self.plot_correlation_matrix(df, target_col, save_path=save_path)
        
        # 5. Model performance comparison
        self.plot_model_performance_comparison(results, save_path=save_path)
        
        # 6. Confusion matrices
        self.plot_confusion_matrices(results, save_path=save_path)
        
        # 7. Feature importance
        self.plot_feature_importance(feature_importance, save_path=save_path)
        
        print(f"Dashboard created and saved to {save_path}")

if __name__ == "__main__":
    # Test the visualizer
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
    
    # Create visualizations
    visualizer = FraudVisualizer()
    
    # Create dashboard for fraud data
    visualizer.create_comprehensive_dashboard(
        fraud_features, 'class', results, fraud_detector.feature_importance
    ) 