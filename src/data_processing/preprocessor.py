"""
Data Preprocessing Module for Fraud Detection Project
Handles missing values, data cleaning, and data type corrections
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import re

class FraudDataPreprocessor:
    """Class to preprocess fraud detection datasets"""
    
    def __init__(self):
        self.fraud_data_processed = None
        self.ip_country_data_processed = None
        self.credit_card_data_processed = None
        
    def clean_fraud_data(self, fraud_data: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess e-commerce fraud data"""
        df = fraud_data.copy()
        
        print("Cleaning fraud data...")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        print(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Handle missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Missing values found: {missing_counts[missing_counts > 0]}")
            
            # Fill missing values with appropriate defaults
            df['sex'] = df['sex'].fillna('Unknown')
            df['age'] = df['age'].fillna(df['age'].median())
            df['source'] = df['source'].fillna('Unknown')
            df['browser'] = df['browser'].fillna('Unknown')
        
        # Convert data types
        df['signup_time'] = pd.to_datetime(df['signup_time'])
        df['purchase_time'] = pd.to_datetime(df['purchase_time'])
        df['purchase_value'] = pd.to_numeric(df['purchase_value'], errors='coerce')
        df['age'] = pd.to_numeric(df['age'], errors='coerce')
        df['class'] = df['class'].astype(int)
        
        # Clean IP addresses (remove invalid ones)
        df = df[df['ip_address'].notna()]
        
        # Remove rows with invalid purchase values
        df = df[df['purchase_value'] > 0]
        
        # Remove rows where purchase time is before signup time
        df = df[df['purchase_time'] >= df['signup_time']]
        
        print(f"Cleaned fraud data shape: {df.shape}")
        return df
    
    def clean_ip_country_data(self, ip_country_data: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess IP country mapping data"""
        df = ip_country_data.copy()
        
        print("Cleaning IP country data...")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        print(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Handle missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Missing values found: {missing_counts[missing_counts > 0]}")
            df = df.dropna()
        
        # Ensure country codes are valid
        df['country'] = df['country'].astype(str).str.upper()
        
        print(f"Cleaned IP country data shape: {df.shape}")
        return df
    
    def clean_credit_card_data(self, credit_card_data: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess credit card fraud data"""
        df = credit_card_data.copy()
        
        print("Cleaning credit card data...")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        print(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Handle missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Missing values found: {missing_counts[missing_counts > 0]}")
            df = df.dropna()
        
        # Convert data types
        df['Time'] = pd.to_numeric(df['Time'], errors='coerce')
        df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
        df['Class'] = df['Class'].astype(int)
        
        # Remove rows with invalid amounts
        df = df[df['Amount'] > 0]
        
        # Remove rows with negative time
        df = df[df['Time'] >= 0]
        
        print(f"Cleaned credit card data shape: {df.shape}")
        return df
    
    def merge_fraud_with_ip_data(self, fraud_data: pd.DataFrame, ip_country_data: pd.DataFrame) -> pd.DataFrame:
        """Merge fraud data with IP country mapping using optimized approach"""
        print("Merging fraud data with IP country data...")
        
        # For large datasets, use a more efficient approach
        # Instead of converting all IPs to integers, we'll use string matching
        # This is more memory-efficient for large datasets
        
        print("Using optimized IP matching for large datasets...")
        
        # Create a simplified country mapping based on IP patterns
        # This approach is more scalable for large datasets
        
        # Extract first two octets of IP addresses for country mapping
        def extract_ip_prefix(ip_str):
            try:
                parts = ip_str.split('.')
                if len(parts) >= 2:
                    return f"{parts[0]}.{parts[1]}"
                return ip_str
            except:
                return ip_str
        
        # Add IP prefix column to fraud data
        fraud_data['ip_prefix'] = fraud_data['ip_address'].apply(extract_ip_prefix)
        
        # Create a simplified country mapping from IP country data
        ip_country_data['ip_prefix'] = ip_country_data['lower_bound_ip_address'].apply(extract_ip_prefix)
        
        # Create a country mapping dictionary
        country_mapping = ip_country_data.groupby('ip_prefix')['country'].first().to_dict()
        
        # Map countries to fraud data
        fraud_data['country'] = fraud_data['ip_prefix'].map(country_mapping)
        
        # Fill missing countries with 'Unknown'
        fraud_data['country'] = fraud_data['country'].fillna('Unknown')
        
        # Remove temporary columns
        fraud_data = fraud_data.drop(['ip_prefix'], axis=1)
        
        print(f"Merged data shape: {fraud_data.shape}")
        print(f"Countries found: {fraud_data['country'].nunique()}")
        print(f"Country distribution: {fraud_data['country'].value_counts().head(10).to_dict()}")
        
        return fraud_data
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """Get summary of preprocessing results"""
        summary = {}
        
        if self.fraud_data_processed is not None:
            summary['fraud_data'] = {
                'shape': self.fraud_data_processed.shape,
                'missing_values': self.fraud_data_processed.isnull().sum().to_dict(),
                'dtypes': self.fraud_data_processed.dtypes.to_dict()
            }
        
        if self.ip_country_data_processed is not None:
            summary['ip_country_data'] = {
                'shape': self.ip_country_data_processed.shape,
                'missing_values': self.ip_country_data_processed.isnull().sum().to_dict(),
                'dtypes': self.ip_country_data_processed.dtypes.to_dict()
            }
        
        if self.credit_card_data_processed is not None:
            summary['credit_card_data'] = {
                'shape': self.credit_card_data_processed.shape,
                'missing_values': self.credit_card_data_processed.isnull().sum().to_dict(),
                'dtypes': self.credit_card_data_processed.dtypes.to_dict()
            }
        
        return summary
    
    def preprocess_all_data(self, fraud_data: pd.DataFrame, ip_country_data: pd.DataFrame, 
                           credit_card_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Preprocess all datasets"""
        
        # Clean individual datasets
        self.fraud_data_processed = self.clean_fraud_data(fraud_data)
        self.ip_country_data_processed = self.clean_ip_country_data(ip_country_data)
        self.credit_card_data_processed = self.clean_credit_card_data(credit_card_data)
        
        # Merge fraud data with IP country data
        fraud_data_merged = self.merge_fraud_with_ip_data(
            self.fraud_data_processed, 
            self.ip_country_data_processed
        )
        
        return fraud_data_merged, self.ip_country_data_processed, self.credit_card_data_processed

if __name__ == "__main__":
    # Test the preprocessor
    from data_loader import FraudDataLoader
    
    loader = FraudDataLoader()
    fraud_data, ip_country_data, credit_card_data = loader.load_all_data()
    
    preprocessor = FraudDataPreprocessor()
    fraud_clean, ip_clean, credit_clean = preprocessor.preprocess_all_data(
        fraud_data, ip_country_data, credit_card_data
    )
    
    print("\n=== Preprocessing Summary ===")
    summary = preprocessor.get_preprocessing_summary()
    for dataset, info in summary.items():
        print(f"\n{dataset.upper()}:")
        for key, value in info.items():
            print(f"  {key}: {value}") 