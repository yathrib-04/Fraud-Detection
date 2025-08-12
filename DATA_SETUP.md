# Data Setup Guide - Fraud Detection Project

## 📁 Required Data Files

To run the fraud detection project with your real data, you need to place the following CSV files in the `data/` directory:

### 1. **Fraud_Data.csv** - E-commerce Transaction Data
**Location**: `data/Fraud_Data.csv`

**Required Columns**:
- `user_id`: Unique identifier for the user
- `signup_time`: Timestamp when user signed up
- `purchase_time`: Timestamp when purchase was made
- `purchase_value`: Value of the purchase in dollars
- `device_id`: Unique identifier for the device used
- `source`: Source through which user came to site (SEO, Ads, Direct, Social)
- `browser`: Browser used for transaction (Chrome, Safari, Firefox, Edge)
- `sex`: Gender of user (M for male, F for female)
- `age`: Age of the user
- `ip_address`: IP address from which transaction was made
- `class`: Target variable (1 = fraudulent, 0 = legitimate)

**Expected Format**: CSV with headers, datetime format for timestamps

---

### 2. **IpAddress_to_Country.csv** - IP Geolocation Mapping
**Location**: `data/IpAddress_to_Country.csv`

**Required Columns**:
- `lower_bound_ip_address`: Lower bound of IP address range
- `upper_bound_ip_address`: Upper bound of IP address range
- `country`: Country corresponding to the IP address range

**Expected Format**: CSV with headers, IP addresses in standard format

---

### 3. **creditcard.csv** - Bank Transaction Data
**Location**: `data/creditcard.csv`

**Required Columns**:
- `Time`: Seconds elapsed since first transaction
- `V1` to `V28`: Anonymized PCA-transformed features
- `Amount`: Transaction amount in dollars
- `Class`: Target variable (1 = fraudulent, 0 = legitimate)

**Expected Format**: CSV with headers, numerical data

---

## 🚀 How to Set Up Your Data

### Step 1: Create the Data Directory
The `data/` directory has already been created in your project folder.

### Step 2: Add Your CSV Files
1. Copy your `Fraud_Data.csv` file to `data/Fraud_Data.csv`
2. Copy your `IpAddress_to_Country.csv` file to `data/IpAddress_to_Country.csv`
3. Copy your `creditcard.csv` file to `data/creditcard.csv`

### Step 3: Verify File Structure
Your project should look like this:
```
Fraud Detection/
├── data/
│   ├── Fraud_Data.csv          ← Your e-commerce data
│   ├── IpAddress_to_Country.csv ← Your IP mapping data
│   └── creditcard.csv          ← Your credit card data
├── src/
├── notebooks/
├── README.md
└── ... (other files)
```

---

## 🔍 Data Validation

### Check Your Data Format
Before running the project, ensure your data meets these requirements:

#### **Fraud_Data.csv**
- ✅ Contains all required columns
- ✅ Timestamps are in readable format (e.g., "2023-01-01 10:00:00")
- ✅ Purchase values are numeric
- ✅ Age values are numeric
- ✅ Class values are 0 or 1

#### **IpAddress_to_Country.csv**
- ✅ IP addresses are in standard format (e.g., "192.168.1.0")
- ✅ Country codes are valid (e.g., "US", "UK", "CA")
- ✅ No missing values in critical columns

#### **creditcard.csv**
- ✅ All V1-V28 features are numeric
- ✅ Amount values are numeric
- ✅ Class values are 0 or 1
- ✅ No missing values

---

## 🧪 Testing Your Data Setup

### Run the Test Script
```bash
python test_pipeline.py
```

This will:
1. Check if your data files exist
2. Try to load them
3. Validate the data structure
4. Report any issues

### Expected Output
If your data is properly set up, you should see:
```
🔍 Checking for required data files...
  ✅ Fraud_Data.csv: Found
  ✅ IpAddress_to_Country.csv: Found
  ✅ creditcard.csv: Found

🚀 Starting data loading process...
Loading fraud data from: data/Fraud_Data.csv
✅ Successfully loaded fraud data: (XXXX, XX)
Loading IP country data from: data/IpAddress_to_Country.csv
✅ Successfully loaded IP country data: (XXX, X)
Loading credit card data from: data/creditcard.csv
✅ Successfully loaded credit card data: (XXXX, XX)
```

---

## ⚠️ Troubleshooting

### Common Issues and Solutions

#### **File Not Found Errors**
```
⚠️  File not found: data/Fraud_Data.csv
```
**Solution**: Ensure the file is in the correct location and has the exact filename.

#### **Column Name Mismatches**
```
KeyError: 'class' not found in columns
```
**Solution**: Check that your column names match exactly (case-sensitive).

#### **Data Type Errors**
```
ValueError: could not convert string to float
```
**Solution**: Ensure numeric columns contain only numbers.

#### **Missing Values**
```
ValueError: Input contains NaN
```
**Solution**: Handle missing values or use the preprocessing pipeline.

---

## 🔄 Fallback to Synthetic Data

If any of your data files are missing or have issues, the system will automatically generate synthetic data for demonstration purposes. This allows you to:

1. **Test the system** without real data
2. **Understand the workflow** with sample data
3. **Debug issues** before using real data
4. **Demonstrate capabilities** to stakeholders

**Note**: Synthetic data is for testing only. For production use, you must provide real data files.

---

## 📊 Data Quality Recommendations

### Before Running the Project
1. **Validate data types** for each column
2. **Check for missing values** and handle appropriately
3. **Ensure consistent formatting** (dates, numbers, categories)
4. **Verify target variable distribution** (fraud vs. legitimate ratios)
5. **Remove any test or duplicate records**

### Data Size Considerations
- **Small datasets** (< 1,000 records): May need different sampling strategies
- **Large datasets** (> 100,000 records): Consider data sampling for faster development
- **Very large datasets** (> 1M records): May need batch processing approaches

---

## 🎯 Next Steps

Once your data is properly set up:

1. **Run the test script**: `python test_pipeline.py`
2. **Execute the main pipeline**: `python src/main.py`
3. **Use the Jupyter notebook**: `notebooks/fraud_detection_analysis.ipynb`
4. **Review results** in the `results/` directory

---

## 📞 Need Help?

If you encounter issues with data setup:

1. **Check the error messages** carefully
2. **Verify file locations** and names
3. **Validate data formats** against requirements
4. **Run the test script** to identify specific issues
5. **Check file permissions** and access rights

The system is designed to be robust and will provide helpful error messages to guide you through any issues.

---

**Happy Data Loading! 🚀📊** 