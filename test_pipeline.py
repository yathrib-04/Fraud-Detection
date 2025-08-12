#!/usr/bin/env python3
"""
Test Script for Fraud Detection Pipeline
Verifies that all modules can be imported and basic functionality works
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported"""
    print("Testing module imports...")
    
    try:
        from data_processing.data_loader import FraudDataLoader
        print("✅ FraudDataLoader imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import FraudDataLoader: {e}")
        return False
    
    try:
        from data_processing.preprocessor import FraudDataPreprocessor
        print("✅ FraudDataPreprocessor imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import FraudDataPreprocessor: {e}")
        return False
    
    try:
        from feature_engineering.feature_engineer import FraudFeatureEngineer
        print("✅ FraudFeatureEngineer imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import FraudFeatureEngineer: {e}")
        return False
    
    try:
        from models.fraud_detector import FraudDetector
        print("✅ FraudDetector imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import FraudDetector: {e}")
        return False
    
    try:
        from models.explainability import FraudModelExplainer
        print("✅ FraudModelExplainer imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import FraudModelExplainer: {e}")
        return False
    
    try:
        from visualization.plots import FraudVisualizer
        print("✅ FraudVisualizer imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import FraudVisualizer: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality of key classes"""
    print("\nTesting basic functionality...")
    
    try:
        # Import classes
        from data_processing.data_loader import FraudDataLoader
        from data_processing.preprocessor import FraudDataPreprocessor
        from feature_engineering.feature_engineer import FraudFeatureEngineer
        from models.fraud_detector import FraudDetector
        from models.explainability import FraudModelExplainer
        from visualization.plots import FraudVisualizer
        
        # Test data loader
        loader = FraudDataLoader()
        print("✅ FraudDataLoader instantiated successfully")
        
        # Test preprocessor
        preprocessor = FraudDataPreprocessor()
        print("✅ FraudDataPreprocessor instantiated successfully")
        
        # Test feature engineer
        feature_engineer = FraudFeatureEngineer()
        print("✅ FraudFeatureEngineer instantiated successfully")
        
        # Test fraud detector
        fraud_detector = FraudDetector()
        print("✅ FraudDetector instantiated successfully")
        
        # Test explainer
        explainer = FraudModelExplainer()
        print("✅ FraudModelExplainer instantiated successfully")
        
        # Test visualizer
        visualizer = FraudVisualizer()
        print("✅ FraudVisualizer instantiated successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing basic functionality: {e}")
        return False

def test_data_loading():
    """Test data loading functionality"""
    print("\nTesting data loading...")
    
    try:
        from data_processing.data_loader import FraudDataLoader
        loader = FraudDataLoader()
        fraud_data, ip_country_data, credit_card_data = loader.load_all_data()
        
        if fraud_data is not None and ip_country_data is not None:
            print("✅ Fraud and IP country data loaded successfully")
            print(f"   Fraud data shape: {fraud_data.shape}")
            print(f"   IP country data shape: {ip_country_data.shape}")
            
            if credit_card_data is not None:
                print(f"   Credit card data shape: {credit_card_data.shape}")
            else:
                print("   ⚠️  Credit card data not available (using synthetic)")
            
            return True
        else:
            print("❌ Some datasets failed to load")
            return False
            
    except Exception as e:
        print(f"❌ Error in data loading: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("FRAUD DETECTION PIPELINE - TEST SCRIPT")
    print("=" * 60)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed. Please check your installation.")
        return False
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Basic functionality tests failed.")
        return False
    
    # Test data loading
    if not test_data_loading():
        print("\n❌ Data loading tests failed.")
        return False
    
    print("\n" + "=" * 60)
    print("🎉 ALL TESTS PASSED! The pipeline is ready to use.")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run the main pipeline: python src/main.py")
    print("2. Use the Jupyter notebook: notebooks/fraud_detection_analysis.ipynb")
    print("3. Check the DATA_SETUP.md file for data requirements")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 