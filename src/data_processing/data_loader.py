"""
Data Loading Module for Fraud Detection Project
Handles loading and basic exploration of fraud detection datasets
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import warnings
import os
warnings.filterwarnings('ignore')

class FraudDataLoader:
    """Class to load and explore fraud detection datasets"""
    
    def __init__(self, data_path: str = "data/"):
        self.data_path = data_path
        self.fraud_data = None
        self.ip_country_data = None
        self.credit_card_data = None
        
    def load_fraud_data(self) -> pd.DataFrame:
        """Load e-commerce fraud data from Fraud_Data.csv"""
        try:
            # Try to load from actual CSV file
            file_path = os.path.join(self.data_path, "Fraud_Data.csv")
            if os.path.exists(file_path):
                print(f"Loading fraud data from: {file_path}")
                self.fraud_data = pd.read_csv(file_path)
                print(f"✅ Successfully loaded fraud data: {self.fraud_data.shape}")
            else:
                print(f"⚠️  File not found: {file_path}")
                print("Please ensure Fraud_Data.csv is in the 'data/' directory")
                print("Generating synthetic data for demonstration...")
                
                # Generate synthetic data as fallback
                self.fraud_data = self._generate_synthetic_fraud_data()
                
            return self.fraud_data
            
        except Exception as e:
            print(f"❌ Error loading fraud data: {e}")
            print("Generating synthetic data for demonstration...")
            self.fraud_data = self._generate_synthetic_fraud_data()
            return self.fraud_data
    
    def load_ip_country_data(self) -> pd.DataFrame:
        """Load IP address to country mapping from IpAddress_to_Country.csv"""
        try:
            # Try to load from actual CSV file
            file_path = os.path.join(self.data_path, "IpAddress_to_Country.csv")
            if os.path.exists(file_path):
                print(f"Loading IP country data from: {file_path}")
                self.ip_country_data = pd.read_csv(file_path)
                print(f"✅ Successfully loaded IP country data: {self.ip_country_data.shape}")
            else:
                print(f"⚠️  File not found: {file_path}")
                print("Please ensure IpAddress_to_Country.csv is in the 'data/' directory")
                print("Generating synthetic data for demonstration...")
                
                # Generate synthetic data as fallback
                self.ip_country_data = self._generate_synthetic_ip_country_data()
                
            return self.ip_country_data
            
        except Exception as e:
            print(f"❌ Error loading IP country data: {e}")
            print("Generating synthetic data for demonstration...")
            self.ip_country_data = self._generate_synthetic_ip_country_data()
            return self.ip_country_data
    
    def load_credit_card_data(self) -> pd.DataFrame:
        """Load credit card fraud data from creditcard.csv"""
        try:
            # Try to load from actual CSV file
            file_path = os.path.join(self.data_path, "creditcard.csv")
            if os.path.exists(file_path):
                print(f"Loading credit card data from: {file_path}")
                self.credit_card_data = pd.read_csv(file_path)
                print(f"✅ Successfully loaded credit card data: {self.credit_card_data.shape}")
            else:
                print(f"⚠️  File not found: {file_path}")
                print("Please ensure creditcard.csv is in the 'data/' directory")
                print("Generating synthetic data for demonstration...")
                
                # Generate synthetic data as fallback
                self.credit_card_data = self._generate_synthetic_credit_card_data()
                
            return self.credit_card_data
            
        except Exception as e:
            print(f"❌ Error loading credit card data: {e}")
            print("Generating synthetic data for demonstration...")
            self.credit_card_data = self._generate_synthetic_credit_card_data()
            return self.credit_card_data
    
    def _generate_synthetic_fraud_data(self) -> pd.DataFrame:
        """Generate synthetic fraud data for demonstration purposes"""
        print("🔄 Generating synthetic e-commerce fraud data...")
        
        np.random.seed(42)
        n_samples = 10000
        
        # Generate synthetic fraud data
        user_ids = [f"user_{i}" for i in range(n_samples)]
        signup_times = pd.date_range('2023-01-01', periods=n_samples, freq='H')
        purchase_times = signup_times + pd.Timedelta(hours=np.random.randint(1, 168, n_samples))
        
        synthetic_data = pd.DataFrame({
            'user_id': user_ids,
            'signup_time': signup_times,
            'purchase_time': purchase_times,
            'purchase_value': np.random.uniform(10, 1000, n_samples),
            'device_id': [f"device_{np.random.randint(1, 1000)}" for _ in range(n_samples)],
            'source': np.random.choice(['SEO', 'Ads', 'Direct', 'Social'], n_samples),
            'browser': np.random.choice(['Chrome', 'Safari', 'Firefox', 'Edge'], n_samples),
            'sex': np.random.choice(['M', 'F'], n_samples),
            'age': np.random.randint(18, 80, n_samples),
            'ip_address': [f"192.168.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}" for _ in range(n_samples)],
            'class': np.random.choice([0, 1], n_samples, p=[0.95, 0.05])  # 5% fraud rate
        })
        
        print(f"✅ Generated synthetic fraud data: {synthetic_data.shape}")
        return synthetic_data
    
    def _generate_synthetic_ip_country_data(self) -> pd.DataFrame:
        """Generate synthetic IP country mapping data for demonstration purposes"""
        print("🔄 Generating synthetic IP country mapping data...")
        
        np.random.seed(42)
        countries = ['US', 'UK', 'CA', 'DE', 'FR', 'JP', 'AU', 'BR', 'IN', 'CN']
        
        ip_ranges = []
        for i in range(100):
            base_ip = f"192.168.{i}.0"
            ip_ranges.append({
                'lower_bound_ip_address': base_ip,
                'upper_bound_ip_address': f"192.168.{i}.255",
                'country': np.random.choice(countries)
            })
        
        synthetic_data = pd.DataFrame(ip_ranges)
        print(f"✅ Generated synthetic IP country data: {synthetic_data.shape}")
        return synthetic_data
    
    def _generate_synthetic_credit_card_data(self) -> pd.DataFrame:
        """Generate synthetic credit card fraud data for demonstration purposes"""
        print("🔄 Generating synthetic credit card fraud data...")
        
        np.random.seed(42)
        n_samples = 10000
        
        # Generate V1-V28 features (PCA transformed)
        v_features = {}
        for i in range(1, 29):
            v_features[f'V{i}'] = np.random.normal(0, 1, n_samples)
        
        synthetic_data = pd.DataFrame({
            'Time': np.random.randint(0, 100000, n_samples),
            'Amount': np.random.uniform(1, 1000, n_samples),
            'Class': np.random.choice([0, 1], n_samples, p=[0.98, 0.02]),  # 2% fraud rate
            **v_features
        })
        
        print(f"✅ Generated synthetic credit card data: {synthetic_data.shape}")
        return synthetic_data
    
    def check_data_files(self) -> Dict[str, bool]:
        """Check which data files exist and which are missing"""
        print("🔍 Checking for required data files...")
        
        required_files = {
            "Fraud_Data.csv": os.path.join(self.data_path, "Fraud_Data.csv"),
            "IpAddress_to_Country.csv": os.path.join(self.data_path, "IpAddress_to_Country.csv"),
            "creditcard.csv": os.path.join(self.data_path, "creditcard.csv")
        }
        
        file_status = {}
        for filename, filepath in required_files.items():
            exists = os.path.exists(filepath)
            file_status[filename] = exists
            status_icon = "✅" if exists else "❌"
            print(f"  {status_icon} {filename}: {'Found' if exists else 'Missing'}")
        
        return file_status
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get summary statistics for all datasets"""
        summary = {}
        
        if self.fraud_data is not None:
            summary['fraud_data'] = {
                'shape': self.fraud_data.shape,
                'columns': list(self.fraud_data.columns),
                'dtypes': self.fraud_data.dtypes.to_dict(),
                'missing_values': self.fraud_data.isnull().sum().to_dict(),
                'class_distribution': self.fraud_data['class'].value_counts().to_dict() if 'class' in self.fraud_data.columns else {}
            }
        
        if self.ip_country_data is not None:
            summary['ip_country_data'] = {
                'shape': self.ip_country_data.shape,
                'columns': list(self.ip_country_data.columns),
                'dtypes': self.ip_country_data.dtypes.to_dict(),
                'missing_values': self.ip_country_data.isnull().sum().to_dict()
            }
        
        if self.credit_card_data is not None:
            summary['credit_card_data'] = {
                'shape': self.credit_card_data.shape,
                'columns': list(self.credit_card_data.columns),
                'dtypes': self.credit_card_data.dtypes.to_dict(),
                'missing_values': self.credit_card_data.isnull().sum().to_dict(),
                'class_distribution': self.credit_card_data['Class'].value_counts().to_dict() if 'Class' in self.credit_card_data.columns else {}
            }
        
        return summary
    
    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load all datasets"""
        print("🚀 Starting data loading process...")
        
        # Check which files exist
        file_status = self.check_data_files()
        
        # Load datasets
        fraud_data = self.load_fraud_data()
        ip_country_data = self.load_ip_country_data()
        credit_card_data = self.load_credit_card_data()
        
        # Summary of what was loaded
        print("\n📊 Data Loading Summary:")
        for filename, exists in file_status.items():
            if exists:
                print(f"  ✅ {filename} - Loaded from file")
            else:
                print(f"  ⚠️  {filename} - Using synthetic data")
        
        return fraud_data, ip_country_data, credit_card_data

if __name__ == "__main__":
    # Test the data loader
    loader = FraudDataLoader()
    fraud_data, ip_country_data, credit_card_data = loader.load_all_data()
    
    print("\n=== Data Summary ===")
    summary = loader.get_data_summary()
    for dataset, info in summary.items():
        print(f"\n{dataset.upper()}:")
        for key, value in info.items():
            print(f"  {key}: {value}") 