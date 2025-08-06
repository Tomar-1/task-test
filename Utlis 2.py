"""
Utility functions for data cleaning operations.

This module contains helper functions used by the DataCleaner class
for various data preprocessing tasks.
"""

import pandas as pd
import numpy as np
import re
from typing import Union, List, Dict, Optional
from datetime import datetime


def detect_date_format(date_string: str) -> Optional[str]:
    """
    Detect the format of a date string.
    
    Args:
        date_string: String containing a date
        
    Returns:
        Format string compatible with strptime, or None if no format detected
    """
    if pd.isna(date_string) or not isinstance(date_string, str):
        return None
    
    # Common date formats to try
    formats = [
        '%Y-%m-%d',      # 2023-01-15
        '%d/%m/%Y',      # 15/01/2023
        '%m/%d/%Y',      # 01/15/2023
        '%d-%m-%Y',      # 15-01-2023
        '%Y/%m/%d',      # 2023/01/15
        '%d.%m.%Y',      # 15.01.2023
        '%Y%m%d',        # 20230115
        '%d %b %Y',      # 15 Jan 2023
        '%d %B %Y',      # 15 January 2023
        '%b %d, %Y',     # Jan 15, 2023
        '%B %d, %Y',     # January 15, 2023
    ]
    
    for fmt in formats:
        try:
            datetime.strptime(date_string.strip(), fmt)
            return fmt
        except ValueError:
            continue
    
    return None


def standardize_country_names(country: str) -> str:
    """
    Standardize country names to consistent format.
    
    Args:
        country: Country name string
        
    Returns:
        Standardized country name
    """
    if pd.isna(country) or not isinstance(country, str):
        return country
    
    country = country.strip().lower()
    
    # Common country name mappings
    country_mappings = {
        'usa': 'United States',
        'us': 'United States',
        'united states of america': 'United States',
        'america': 'United States',
        'uk': 'United Kingdom',
        'britain': 'United Kingdom',
        'great britain': 'United Kingdom',
        'england': 'United Kingdom',
        'deutschland': 'Germany',
        'espana': 'Spain',
        'france': 'France',
        'italia': 'Italy',
        'canada': 'Canada',
        'australia': 'Australia',
        'brasil': 'Brazil',
        'india': 'India',
        'china': 'China',
        'japan': 'Japan',
        'south korea': 'South Korea',
        'korea': 'South Korea',
        'russia': 'Russia',
        'russian federation': 'Russia',
    }
    
    return country_mappings.get(country, country.title())


def clean_phone_number(phone: str) -> str:
    """
    Clean and standardize phone number format.
    
    Args:
        phone: Phone number string
        
    Returns:
        Cleaned phone number
    """
    if pd.isna(phone) or not isinstance(phone, str):
        return phone
    
    # Remove all non-digit characters
    digits = re.sub(r'[^\d]', '', phone)
    
    # Handle different phone number lengths
    if len(digits) == 10:
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    elif len(digits) == 11 and digits[0] == '1':
        return f"+1 ({digits[1:4]}) {digits[4:7]}-{digits[7:]}"
    else:
        return phone  # Return original if can't standardize


def clean_email(email: str) -> str:
    """
    Clean and validate email addresses.
    
    Args:
        email: Email address string
        
    Returns:
        Cleaned email address or original if invalid
    """
    if pd.isna(email) or not isinstance(email, str):
        return email
    
    email = email.strip().lower()
    
    # Basic email validation pattern
    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    
    if re.match(email_pattern, email):
        return email
    else:
        return email  # Return original even if invalid for user review


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Detect outliers using the Interquartile Range (IQR) method.
    
    Args:
        series: Pandas series with numeric data
        multiplier: IQR multiplier for outlier detection
        
    Returns:
        Boolean series indicating outliers
    """
    if not pd.api.types.is_numeric_dtype(series):
        return pd.Series([False] * len(series), index=series.index)
    
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    return (series < lower_bound) | (series > upper_bound)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Detect outliers using Z-score method.
    
    Args:
        series: Pandas series with numeric data
        threshold: Z-score threshold for outlier detection
        
    Returns:
        Boolean series indicating outliers
    """
    if not pd.api.types.is_numeric_dtype(series):
        return pd.Series([False] * len(series), index=series.index)
    
    z_scores = np.abs((series - series.mean()) / series.std())
    return z_scores > threshold


def standardize_categorical_values(series: pd.Series, 
                                 custom_mappings: Dict[str, str] = None) -> pd.Series:
    """
    Standardize categorical values in a series.
    
    Args:
        series: Pandas series with categorical data
        custom_mappings: Dictionary of custom value mappings
        
    Returns:
        Series with standardized values
    """
    if series.dtype != 'object':
        return series
    
    # Apply custom mappings if provided
    if custom_mappings:
        series = series.map(custom_mappings).fillna(series)
    
    # General standardization
    series = series.astype(str).str.strip()
    
    # Handle Yes/No variations
    yes_no_mappings = {
        'yes': 'Yes', 'y': 'Yes', 'true': 'Yes', '1': 'Yes',
        'no': 'No', 'n': 'No', 'false': 'No', '0': 'No'
    }
    
    # Check if this looks like a yes/no column
    unique_lower = set(str(val).lower() for val in series.unique() if pd.notna(val))
    if unique_lower.issubset(set(yes_no_mappings.keys()) | {'yes', 'no'}):
        series = series.str.lower().map(yes_no_mappings).fillna(series)
    
    return series


def infer_column_type(series: pd.Series) -> str:
    """
    Infer the most appropriate data type for a column.
    
    Args:
        series: Pandas series to analyze
        
    Returns:
        String indicating inferred type ('numeric', 'datetime', 'categorical', 'text')
    """
    # Remove null values for analysis
    non_null_series = series.dropna()
    
    if len(non_null_series) == 0:
        return 'text'
    
    # Check if it's already numeric
    if pd.api.types.is_numeric_dtype(series):
        return 'numeric'
    
    # Check if it's already datetime
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'
    
    # Convert to string for pattern matching
    str_series = non_null_series.astype(str)
    
    # Check for numeric patterns
    numeric_pattern = r'^-?\d*\.?\d+
    numeric_matches = str_series.str.match(numeric_pattern).sum()
    if numeric_matches / len(str_series) > 0.8:
        return 'numeric'
    
    # Check for date patterns
    date_patterns = [
        r'\d{4}-\d{2}-\d{2}',
        r'\d{2}/\d{2}/\d{4}',
        r'\d{2}-\d{2}-\d{4}',
        r'\d{1,2}/\d{1,2}/\d{4}'
    ]
    
    date_matches = sum(str_series.str.contains(pattern).sum() for pattern in date_patterns)
    if date_matches / len(str_series) > 0.8:
        return 'datetime'
    
    # Check if categorical (low cardinality relative to length)
    unique_ratio = len(str_series.unique()) / len(str_series)
    if unique_ratio < 0.5 and len(str_series.unique()) < 50:
        return 'categorical'
    
    return 'text'


def memory_usage_of_df(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate detailed memory usage of a DataFrame.
    
    Args:
        df: Pandas DataFrame
        
    Returns:
        Dictionary with memory usage statistics in MB
    """
    memory_usage = df.memory_usage(deep=True)
    
    return {
        'total_mb': memory_usage.sum() / 1024 / 1024,
        'index_mb': memory_usage.iloc[0] / 1024 / 1024,
        'columns_mb': {col: memory_usage.iloc[i+1] / 1024 / 1024 
                      for i, col in enumerate(df.columns)},
        'average_per_row_bytes': memory_usage.sum() / len(df) if len(df) > 0 else 0
    }


def suggest_data_types(df: pd.DataFrame) -> Dict[str, str]:
    """
    Suggest optimal data types for DataFrame columns.
    
    Args:
        df: Pandas DataFrame
        
    Returns:
        Dictionary mapping column names to suggested data types
    """
    suggestions = {}
    
    for col in df.columns:
        current_type = str(df[col].dtype)
        inferred_type = infer_column_type(df[col])
        
        if inferred_type == 'numeric':
            # Check if integer or float
            try:
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                if numeric_series.equals(numeric_series.astype(int, errors='ignore')):
                    # Check range for optimal integer type
                    min_val, max_val = numeric_series.min(), numeric_series.max()
                    if -128 <= min_val and max_val <= 127:
                        suggestions[col] = 'int8'
                    elif -32768 <= min_val and max_val <= 32767:
                        suggestions[col] = 'int16'
                    elif -2147483648 <= min_val and max_val <= 2147483647:
                        suggestions[col] = 'int32'
                    else:
                        suggestions[col] = 'int64'
                else:
                    suggestions[col] = 'float64'
            except:
                suggestions[col] = current_type
                
        elif inferred_type == 'datetime':
            suggestions[col] = 'datetime64[ns]'
            
        elif inferred_type == 'categorical':
            suggestions[col] = 'category'
            
        else:
            suggestions[col] = current_type
    
    return suggestions


def validate_data_quality(df: pd.DataFrame) -> Dict[str, any]:
    """
    Perform comprehensive data quality validation.
    
    Args:
        df: Pandas DataFrame to validate
        
    Returns:
        Dictionary with data quality metrics and issues
    """
    quality_report = {
        'completeness': {},
        'consistency': {},
        'validity': {},
        'uniqueness': {},
        'overall_score': 0
    }
    
    # Completeness check
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()
    quality_report['completeness'] = {
        'missing_percentage': (missing_cells / total_cells) * 100 if total_cells > 0 else 0,
        'columns_with_missing': df.columns[df.isnull().any()].tolist(),
        'complete_rows': len(df.dropna())
    }
    
    # Consistency check
    inconsistent_columns = []
    for col in df.select_dtypes(include=['object']).columns:
        unique_values = df[col].dropna().unique()
        if len(unique_values) > 1:
            # Check for case inconsistencies
            lower_values = [str(val).lower() for val in unique_values]
            if len(set(lower_values)) < len(unique_values):
                inconsistent_columns.append(col)
    
    quality_report['consistency'] = {
        'inconsistent_text_columns': inconsistent_columns
    }
    
    # Validity check (basic patterns)
    validity_issues = {}
    for col in df.columns:
        if 'email' in col.lower():
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}
            invalid_emails = ~df[col].astype(str).str.match(email_pattern, na=False)
            validity_issues[col] = {
                'invalid_count': invalid_emails.sum(),
                'invalid_percentage': (invalid_emails.sum() / len(df)) * 100
            }
        elif 'phone' in col.lower():
            # Basic phone validation (digits only)
            phone_pattern = r'^[\d\s\-\(\)\+\.]+
            invalid_phones = ~df[col].astype(str).str.match(phone_pattern, na=False)
            validity_issues[col] = {
                'invalid_count': invalid_phones.sum(),
                'invalid_percentage': (invalid_phones.sum() / len(df)) * 100
            }
    
    quality_report['validity'] = validity_issues
    
    # Uniqueness check
    quality_report['uniqueness'] = {
        'duplicate_rows': df.duplicated().sum(),
        'duplicate_percentage': (df.duplicated().sum() / len(df)) * 100 if len(df) > 0 else 0
    }
    
    # Calculate overall quality score
    completeness_score = max(0, 100 - quality_report['completeness']['missing_percentage'])
    consistency_score = max(0, 100 - len(inconsistent_columns) * 10)
    uniqueness_score = max(0, 100 - quality_report['uniqueness']['duplicate_percentage'])
    
    quality_report['overall_score'] = (completeness_score + consistency_score + uniqueness_score) / 3
    
    return quality_report


def generate_data_profile(df: pd.DataFrame) -> Dict[str, any]:
    """
    Generate a comprehensive data profile for a DataFrame.
    
    Args:
        df: Pandas DataFrame to profile
        
    Returns:
        Dictionary with detailed data profiling information
    """
    profile = {
        'basic_info': {
            'shape': df.shape,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
            'dtypes': df.dtypes.to_dict()
        },
        'columns': {}
    }
    
    for col in df.columns:
        col_profile = {
            'dtype': str(df[col].dtype),
            'non_null_count': df[col].count(),
            'null_count': df[col].isnull().sum(),
            'null_percentage': (df[col].isnull().sum() / len(df)) * 100,
            'unique_count': df[col].nunique(),
            'unique_percentage': (df[col].nunique() / len(df)) * 100 if len(df) > 0 else 0
        }
        
        # Add type-specific statistics
        if pd.api.types.is_numeric_dtype(df[col]):
            col_profile.update({
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'outliers_iqr': detect_outliers_iqr(df[col]).sum(),
                'outliers_zscore': detect_outliers_zscore(df[col]).sum()
            })
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_profile.update({
                'min_date': df[col].min(),
                'max_date': df[col].max(),
                'date_range_days': (df[col].max() - df[col].min()).days if df[col].max() and df[col].min() else 0
            })
        else:
            # For object/categorical columns
            value_counts = df[col].value_counts().head(10)
            col_profile.update({
                'most_frequent_values': value_counts.to_dict(),
                'average_length': df[col].astype(str).str.len().mean() if df[col].dtype == 'object' else None
            })
        
        profile['columns'][col] = col_profile
    
    # Add data quality assessment
    profile['quality_assessment'] = validate_data_quality(df)
    
    return profile