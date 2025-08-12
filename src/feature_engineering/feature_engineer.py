"""
Feature Engineering Module for Fraud Detection Project
Creates transaction frequency, velocity, time-based features, and handles categorical encoding
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class FraudFeatureEngineer:
    """Class to engineer features for fraud detection"""
    
    def __init__(self):
        self.scalers = {}
        self.label_encoders = {}
        self.feature_names = {}
        self.imputers = {}
        
    def create_time_based_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features for fraud data"""
        print("Creating time-based features...")
        
        # Extract time components
        df['hour_of_day'] = df['purchase_time'].dt.hour
        df['day_of_week'] = df['purchase_time'].dt.dayofweek
        df['month'] = df['purchase_time'].dt.month
        df['day_of_month'] = df['purchase_time'].dt.day
        
        # Time since signup
        df['time_since_signup'] = (df['purchase_time'] - df['signup_time']).dt.total_seconds() / 3600  # hours
        
        # Time-based patterns
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_business_hours'] = ((df['hour_of_day'] >= 9) & (df['hour_of_day'] <= 17)).astype(int)
        df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
        
        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def create_transaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create transaction frequency and velocity features"""
        print("Creating transaction features...")
        
        # User-level transaction features
        user_stats = df.groupby('user_id').agg({
            'purchase_value': ['count', 'mean', 'std', 'min', 'max'],
            'purchase_time': ['min', 'max']
        }).reset_index()
        
        user_stats.columns = ['user_id', 'transaction_count', 'avg_amount', 'std_amount', 
                            'min_amount', 'max_amount', 'first_transaction', 'last_transaction']
        
        # Handle NaN values in user stats
        user_stats['std_amount'] = user_stats['std_amount'].fillna(0)
        user_stats['avg_amount'] = user_stats['avg_amount'].fillna(0)
        user_stats['min_amount'] = user_stats['min_amount'].fillna(0)
        user_stats['max_amount'] = user_stats['max_amount'].fillna(0)
        
        # Calculate user velocity features safely
        user_stats['transaction_velocity'] = user_stats['transaction_count'] / \
            ((user_stats['last_transaction'] - user_stats['first_transaction']).dt.total_seconds() / 3600 + 1)
        
        # Merge back to main dataframe
        df = df.merge(user_stats, on='user_id', how='left')
        
        # Device-level features
        device_stats = df.groupby('device_id').agg({
            'user_id': 'nunique',
            'purchase_value': ['mean', 'std']
        }).reset_index()
        
        device_stats.columns = ['device_id', 'unique_users_per_device', 'device_avg_amount', 'device_std_amount']
        
        # Handle NaN values in device stats
        device_stats['device_std_amount'] = device_stats['device_std_amount'].fillna(0)
        device_stats['device_avg_amount'] = device_stats['device_avg_amount'].fillna(0)
        
        df = df.merge(device_stats, on='device_id', how='left')
        
        # IP-level features
        ip_stats = df.groupby('ip_address').agg({
            'user_id': 'nunique',
            'purchase_value': ['mean', 'std']
        }).reset_index()
        
        ip_stats.columns = ['ip_address', 'unique_users_per_ip', 'ip_avg_amount', 'ip_std_amount']
        
        # Handle NaN values in IP stats
        ip_stats['ip_std_amount'] = ip_stats['ip_std_amount'].fillna(0)
        ip_stats['ip_avg_amount'] = ip_stats['ip_avg_amount'].fillna(0)
        
        df = df.merge(ip_stats, on='ip_address', how='left')
        
        # Risk indicators
        df['high_value_transaction'] = (df['purchase_value'] > df['purchase_value'].quantile(0.95)).astype(int)
        df['unusual_hour'] = ((df['hour_of_day'] < 6) | (df['hour_of_day'] > 22)).astype(int)
        df['multiple_users_per_device'] = (df['unique_users_per_device'] > 1).astype(int)
        df['multiple_users_per_ip'] = (df['unique_users_per_ip'] > 1).astype(int)
        
        return df
    
    def create_geolocation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create geolocation-based features"""
        print("Creating geolocation features...")
        
        # Country-level features
        country_stats = df.groupby('country').agg({
            'purchase_value': ['mean', 'std', 'count'],
            'class': 'mean'  # fraud rate by country
        }).reset_index()
        
        country_stats.columns = ['country', 'country_avg_amount', 'country_std_amount', 
                               'country_transaction_count', 'country_fraud_rate']
        
        df = df.merge(country_stats, on='country', how='left')
        
        # Risk indicators based on country
        df['high_risk_country'] = (df['country_fraud_rate'] > df['country_fraud_rate'].quantile(0.8)).astype(int)
        
        return df
    
    def create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create behavioral pattern features"""
        print("Creating behavioral features...")
        
        # Source and browser patterns
        source_fraud_rate = df.groupby('source')['class'].mean().to_dict()
        browser_fraud_rate = df.groupby('browser')['class'].mean().to_dict()
        
        df['source_fraud_rate'] = df['source'].map(source_fraud_rate)
        df['browser_fraud_rate'] = df['browser'].map(browser_fraud_rate)
        
        # Age group features
        df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 50, 100], labels=['18-25', '26-35', '36-50', '50+'])
        age_group_fraud_rate = df.groupby('age_group')['class'].mean().to_dict()
        df['age_group_fraud_rate'] = df['age_group'].map(age_group_fraud_rate)
        
        # Gender-based features
        gender_fraud_rate = df.groupby('sex')['class'].mean().to_dict()
        df['gender_fraud_rate'] = df['sex'].map(gender_fraud_rate)
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features"""
        print("Encoding categorical features...")
        
        # Label encoding for ordinal-like features
        label_columns = ['source', 'browser', 'sex', 'country', 'age_group']
        
        for col in label_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # One-hot encoding for high-cardinality features
        onehot_columns = ['source', 'browser', 'country']
        
        for col in onehot_columns:
            if col in df.columns:
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df, dummies], axis=1)
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Handle any remaining missing values before scaling"""
        print(f"Handling missing values for {dataset_name}...")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Found missing values: {missing_counts[missing_counts > 0]}")
            
            # Separate numerical and categorical columns
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            
            # Handle numerical missing values
            if len(numerical_cols) > 0:
                imputer = SimpleImputer(strategy='median')
                df[numerical_cols] = imputer.fit_transform(df[numerical_cols])
                self.imputers[f'{dataset_name}_numerical'] = imputer
                print(f"Imputed missing values in {len(numerical_cols)} numerical columns")
            
            # Handle categorical missing values
            if len(categorical_cols) > 0:
                for col in categorical_cols:
                    df[col] = df[col].fillna('Unknown')
                print(f"Filled missing values in {len(categorical_cols)} categorical columns")
        else:
            print("No missing values found")
        
        return df
    
    def scale_numerical_features(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Scale numerical features"""
        print(f"Scaling numerical features for {dataset_name}...")
        
        # Identify numerical columns (excluding target and encoded categorical)
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target columns and already encoded columns
        target_cols = ['class', 'Class']
        encoded_cols = [col for col in numerical_cols if col.endswith('_encoded')]
        
        scale_cols = [col for col in numerical_cols if col not in target_cols + encoded_cols]
        
        if scale_cols:
            # Use StandardScaler for most features, MinMaxScaler for bounded features
            scaler = StandardScaler()
            df[scale_cols] = scaler.fit_transform(df[scale_cols])
            self.scalers[dataset_name] = scaler
            
            print(f"Scaled {len(scale_cols)} numerical features")
        
        return df
    
    def engineer_fraud_data_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer all features for fraud data"""
        print("Engineering features for fraud data...")
        
        # Create time-based features
        df = self.create_time_based_features(df)
        
        # Create transaction features
        df = self.create_transaction_features(df)
        
        # Create geolocation features
        df = self.create_geolocation_features(df)
        
        # Create behavioral features
        df = self.create_behavioral_features(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df)
        
        # Handle any remaining missing values
        df = self.handle_missing_values(df, 'fraud_data')
        
        # Scale numerical features
        df = self.scale_numerical_features(df, 'fraud_data')
        
        # Store feature names
        self.feature_names['fraud_data'] = [col for col in df.columns if col != 'class']
        
        print(f"Final fraud data shape: {df.shape}")
        return df
    
    def engineer_credit_card_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for credit card data"""
        print("Engineering features for credit card data...")
        
        # Create time-based features
        df['hour_of_day'] = (df['Time'] // 3600) % 24
        df['day_of_week'] = (df['Time'] // 86400) % 7
        
        # Cyclical encoding for time
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Amount-based features
        df['amount_log'] = np.log1p(df['Amount'])
        df['amount_squared'] = df['Amount'] ** 2
        
        # Transaction velocity (assuming Time is in seconds)
        df['transaction_velocity'] = 1 / (df['Time'] + 1)
        
        # Handle any remaining missing values
        df = self.handle_missing_values(df, 'credit_card_data')
        
        # Scale numerical features
        df = self.scale_numerical_features(df, 'credit_card_data')
        
        # Store feature names
        self.feature_names['credit_card_data'] = [col for col in df.columns if col != 'Class']
        
        print(f"Final credit card data shape: {df.shape}")
        return df
    
    def get_feature_importance_summary(self) -> Dict[str, Any]:
        """Get summary of engineered features"""
        summary = {}
        
        for dataset, features in self.feature_names.items():
            summary[dataset] = {
                'total_features': len(features),
                'feature_categories': {
                    'time_based': len([f for f in features if any(x in f for x in ['hour', 'day', 'time', 'month'])]),
                    'transaction': len([f for f in features if any(x in f for x in ['amount', 'transaction', 'purchase'])]),
                    'geolocation': len([f for f in features if any(x in f for x in ['country', 'ip', 'location'])]),
                    'behavioral': len([f for f in features if any(x in f for x in ['source', 'browser', 'age', 'sex'])]),
                    'encoded': len([f for f in features if f.endswith('_encoded')]),
                    'onehot': len([f for f in features if any(x in f for x in ['_0', '_1', '_2', '_3'])]),
                    'scaled': len([f for f in features if f not in ['hour_of_day', 'day_of_week', 'month', 'day_of_month']])
                }
            }
        
        return summary

if __name__ == "__main__":
    # Test the feature engineer
    from data_processing.data_loader import FraudDataLoader
    from data_processing.preprocessor import FraudDataPreprocessor
    
    loader = FraudDataLoader()
    fraud_data, ip_country_data, credit_card_data = loader.load_all_data()
    
    preprocessor = FraudDataPreprocessor()
    fraud_clean, ip_clean, credit_clean = preprocessor.preprocess_all_data(
        fraud_data, ip_country_data, credit_card_data
    )
    
    feature_engineer = FraudFeatureEngineer()
    
    # Engineer features
    fraud_features = feature_engineer.engineer_fraud_data_features(fraud_clean)
    credit_features = feature_engineer.engineer_credit_card_features(credit_clean)
    
    print("\n=== Feature Engineering Summary ===")
    summary = feature_engineer.get_feature_importance_summary()
    for dataset, info in summary.items():
        print(f"\n{dataset.upper()}:")
        print(f"  Total features: {info['total_features']}")
        for category, count in info['feature_categories'].items():
            print(f"  {category}: {count}") 