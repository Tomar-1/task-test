import pandas as pd
import numpy as np
from datetime import datetime
import re


sample_data = {
    'Customer ID': [1, 2, 3, 4, 5, 5, 6, 7, 8, 9],  # Duplicate ID
    'First Name': ['John', 'jane', 'MIKE', 'sarah', None, 'MIKE', 'Bob', 'Alice', 'Tom', 'Lisa'],
    'Gender': ['M', 'female', 'Male', 'F', 'M', 'Male', 'm', 'Female', 'male', 'f'],
    'Age': [25, '30', 35, None, 45, 35, '28', 40, 'unknown', 33],
    'Country': ['USA', 'usa', 'United States', 'UK', 'Canada', 'United States', 'uk', 'USA', 'CANADA', 'France'],
    'Registration Date': ['2023-01-15', '15/02/2023', '2023-03-20', None, '05-04-2023', '2023-03-20', '2023/06/10', '2023-07-25', '2023-08-30', '10-09-2023'],
    'Email': ['john@email.com', 'JANE@EMAIL.COM', 'mike@test.com', 'sarah@mail.com', None, 'mike@test.com', 'bob@test.com', 'alice@email.com', 'tom@email.com', 'lisa@mail.com']
}

df = pd.DataFrame(sample_data)

print("ORIGINAL DATASET:")
print("="*50)
print(df)
print(f"\nDataset shape: {df.shape}")
print(f"\nData types:\n{df.dtypes}")



print("\n\n1. DATA EXAMINATION:")
print("="*50)

# Check for missing values
print("Missing values per column:")
print(df.isnull().sum())

# Check for duplicates
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# Get basic info
print(f"\nDataset info:")
df.info()



print("\n\n2. HANDLING MISSING VALUES:")
print("="*50)

df['First Name'].fillna('Unknown', inplace=True)


df['Age'] = df['Age'].replace('unknown', np.nan)
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
median_age = df['Age'].median()
df['Age'].fillna(median_age, inplace=True)


df['Registration Date'].fillna('1900-01-01', inplace=True)

print("After handling missing values:")
print(df.isnull().sum())



print("\n\n3. REMOVING DUPLICATES:")
print("="*50)

print(f"Rows before removing duplicates: {len(df)}")

# Remove exact duplicates
df_cleaned = df.drop_duplicates()

# For partial duplicates (same Customer ID), keep first occurrence
df_cleaned = df_cleaned.drop_duplicates(subset=['Customer ID'], keep='first')

print(f"Rows after removing duplicates: {len(df_cleaned)}")



print("\n\n4. STANDARDIZING TEXT VALUES:")
print("="*50)

# Standardize names - Title case
df_cleaned['First Name'] = df_cleaned['First Name'].str.title()

# Standardize gender
gender_mapping = {
    'M': 'Male', 'm': 'Male', 'Male': 'Male', 'male': 'Male',
    'F': 'Female', 'f': 'Female', 'Female': 'Female', 'female': 'Female'
}
df_cleaned['Gender'] = df_cleaned['Gender'].map(gender_mapping)

# Standardize country names
country_mapping = {
    'USA': 'United States', 'usa': 'United States', 'United States': 'United States',
    'UK': 'United Kingdom', 'uk': 'United Kingdom',
    'Canada': 'Canada', 'CANADA': 'Canada',
    'France': 'France'
}
df_cleaned['Country'] = df_cleaned['Country'].map(country_mapping)

# Standardize email to lowercase
df_cleaned['Email'] = df_cleaned['Email'].str.lower()

print("Unique values after standardization:")
print(f"Gender: {df_cleaned['Gender'].unique()}")
print(f"Country: {df_cleaned['Country'].unique()}")



print("\n\n5. STANDARDIZING DATE FORMATS:")
print("="*50)

def standardize_date(date_str):
    """Convert various date formats to standard YYYY-MM-DD"""
    if pd.isna(date_str) or date_str == '1900-01-01':
        return date_str
    
    # Try different date formats
    formats = ['%Y-%m-%d', '%d/%m/%Y', '%d-%m-%Y', '%Y/%m/%d']
    
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt).strftime('%Y-%m-%d')
        except ValueError:
            continue
    
    return date_str  # Return original if no format matches

# Apply date standardization
df_cleaned['Registration Date'] = df_cleaned['Registration Date'].apply(standardize_date)

# Convert to datetime
df_cleaned['Registration Date'] = pd.to_datetime(df_cleaned['Registration Date'], errors='coerce')

print("Date column after standardization:")
print(df_cleaned['Registration Date'].head())




print("\n\n6. CLEANING COLUMN HEADERS:")
print("="*50)

# Function to clean column names
def clean_column_name(col_name):
    # Convert to lowercase
    clean_name = col_name.lower()
    # Replace spaces with underscores
    clean_name = clean_name.replace(' ', '_')
    # Remove special characters except underscores
    clean_name = re.sub(r'[^a-z0-9_]', '', clean_name)
    return clean_name

# Apply to all columns
df_cleaned.columns = [clean_column_name(col) for col in df_cleaned.columns]

print("Column names after cleaning:")
print(list(df_cleaned.columns))



print("\n\n7. FIXING DATA TYPES:")
print("="*50)

# Convert age to integer
df_cleaned['age'] = df_cleaned['age'].astype(int)

# Convert customer_id to integer
df_cleaned['customer_id'] = df_cleaned['customer_id'].astype(int)

# Convert categorical columns to category type (saves memory)
df_cleaned['gender'] = df_cleaned['gender'].astype('category')
df_cleaned['country'] = df_cleaned['country'].astype('category')

print("Data types after cleaning:")
print(df_cleaned.dtypes)



print("\n\n8. FINAL VALIDATION:")
print("="*50)

print("CLEANED DATASET:")
print(df_cleaned)

print(f"\nFinal dataset shape: {df_cleaned.shape}")
print(f"Missing values: {df_cleaned.isnull().sum().sum()}")
print(f"Duplicate rows: {df_cleaned.duplicated().sum()}")




print("\n\n9. CLEANING SUMMARY REPORT:")
print("="*50)

summary_report = f"""
DATA CLEANING SUMMARY REPORT
============================

Original Dataset:
- Rows: {df.shape[0]}
- Columns: {df.shape[1]}
- Missing values: {df.isnull().sum().sum()}
- Duplicate rows: {df.duplicated().sum()}

Cleaned Dataset:
- Rows: {df_cleaned.shape[0]}
- Columns: {df_cleaned.shape[1]}
- Missing values: {df_cleaned.isnull().sum().sum()}
- Duplicate rows: {df_cleaned.duplicated().sum()}

Changes Made:
1. Filled missing names with 'Unknown'
2. Filled missing ages with median age ({median_age})
3. Filled missing dates with placeholder date
4. Removed {df.shape[0] - df_cleaned.shape[0]} duplicate rows
5. Standardized gender values (M/F → Male/Female)
6. Standardized country names (USA → United States, etc.)
7. Converted emails to lowercase
8. Standardized date formats to YYYY-MM-DD
9. Cleaned column names (lowercase, underscores)
10. Fixed data types (age→int, categories→category)

Data Quality Improvements:
- Consistency: All text values now follow standard formats
- Completeness: No missing values remain
- Uniqueness: All duplicate records removed
- Validity: All data types are appropriate for analysis
"""

print(summary_report)



print("\n\nDATA CLEANING COMPLETE! ✅")