"""
Data Cleaning and Preprocessing Module

This module provides a comprehensive toolkit for cleaning and preprocessing
messy datasets commonly encountered in data science projects.

Author: Your Name
Date: 2024
License: MIT
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime
from typing import Dict, List, Optional, Union, Tuple
import warnings
warnings.filterwarnings('ignore')

from .utils import detect_date_format, standardize_country_names
from .config import DEFAULT_CONFIG


class DataCleaner:
    """
    A comprehensive data cleaning toolkit for preprocessing messy datasets.
    
    This class provides methods to handle common data quality issues including:
    - Missing values
    - Duplicate records
    - Inconsistent text formatting
    - Date format standardization
    - Column name cleaning
    - Data type optimization
    """
    
    def __init__(self, data: Union[str, pd.DataFrame], config: Dict = None):
        """
        Initialize the DataCleaner with data and configuration.
        
        Args:
            data: File path to CSV or pandas DataFrame
            config: Configuration dictionary for cleaning parameters
        """
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.original_data = self._load_data(data)
        self.data = self.original_data.copy()
        self.cleaning_log = []
        self.stats = {
            'original_shape': self.original_data.shape,
            'missing_values_original': self.original_data.isnull().sum().sum(),
            'duplicates_original': self.original_data.duplicated().sum()
        }
    
    def _load_data(self, data: Union[str, pd.DataFrame]) -> pd.DataFrame:
        """Load data from file path or return DataFrame as-is."""
        if isinstance(data, str):
            try:
                return pd.read_csv(data)
            except Exception as e:
                raise ValueError(f"Could not load data from {data}: {str(e)}")
        elif isinstance(data, pd.DataFrame):
            return data
        else:
            raise TypeError("Data must be a file path (str) or pandas DataFrame")
    
    def _log_action(self, action: str, details: str = ""):
        """Log cleaning actions for reporting."""
        self.cleaning_log.append({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'action': action,
            'details': details
        })
    
    def examine_data(self) -> Dict:
        """
        Examine the dataset for quality issues.
        
        Returns:
            Dictionary containing data quality metrics
        """
        examination = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict(),
            'duplicate_rows': self.data.duplicated().sum(),
            'memory_usage': self.data.memory_usage(deep=True).sum(),
            'sample_data': self.data.head().to_dict()
        }
        
        # Identify potential issues
        examination['issues'] = {
            'high_missing_columns': [col for col, missing in examination['missing_values'].items() 
                                   if missing > len(self.data) * 0.5],
            'mixed_types': self._detect_mixed_types(),
            'inconsistent_text': self._detect_inconsistent_text(),
            'date_columns': self._detect_date_columns()
        }
        
        return examination
    
    def _detect_mixed_types(self) -> List[str]:
        """Detect columns with mixed data types."""
        mixed_type_cols = []
        for col in self.data.select_dtypes(include=['object']).columns:
            sample = self.data[col].dropna().head(100)
            if len(sample) > 0:
                types = set(type(val).__name__ for val in sample)
                if len(types) > 1:
                    mixed_type_cols.append(col)
        return mixed_type_cols
    
    def _detect_inconsistent_text(self) -> Dict[str, List]:
        """Detect columns with inconsistent text formatting."""
        inconsistent = {}
        for col in self.data.select_dtypes(include=['object']).columns:
            unique_vals = self.data[col].dropna().unique()
            if len(unique_vals) <= 20:  # Only check categorical-like columns
                # Check for case inconsistencies
                lower_vals = [str(val).lower() for val in unique_vals]
                if len(set(lower_vals)) < len(unique_vals):
                    inconsistent[col] = list(unique_vals)
        return inconsistent
    
    def _detect_date_columns(self) -> List[str]:
        """Detect columns that might contain dates."""
        date_cols = []
        for col in self.data.select_dtypes(include=['object']).columns:
            sample = self.data[col].dropna().head(10).astype(str)
            date_patterns = [
                r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
                r'\d{2}/\d{2}/\d{4}',  # DD/MM/YYYY or MM/DD/YYYY
                r'\d{2}-\d{2}-\d{4}',  # DD-MM-YYYY
                r'\d{1,2}/\d{1,2}/\d{4}'  # D/M/YYYY
            ]
            
            if any(re.search(pattern, str(val)) for val in sample for pattern in date_patterns):
                date_cols.append(col)
        
        return date_cols
    
    def handle_missing_values(self, strategy: Dict[str, str] = None) -> 'DataCleaner':
        """
        Handle missing values using specified strategies.
        
        Args:
            strategy: Dictionary mapping column names to strategies
                     ('drop', 'mean', 'median', 'mode', 'fill_value')
        """
        if strategy is None:
            strategy = self.config['missing_value_strategy']
        
        original_missing = self.data.isnull().sum().sum()
        
        for column in self.data.columns:
            if self.data[column].isnull().sum() == 0:
                continue
                
            col_strategy = strategy.get(column, strategy.get('default', 'drop'))
            
            if col_strategy == 'drop':
                self.data = self.data.dropna(subset=[column])
            elif col_strategy == 'mean' and self.data[column].dtype in ['int64', 'float64']:
                self.data[column].fillna(self.data[column].mean(), inplace=True)
            elif col_strategy == 'median' and self.data[column].dtype in ['int64', 'float64']:
                self.data[column].fillna(self.data[column].median(), inplace=True)
            elif col_strategy == 'mode':
                mode_val = self.data[column].mode().iloc[0] if not self.data[column].mode().empty else 'Unknown'
                self.data[column].fillna(mode_val, inplace=True)
            elif isinstance(col_strategy, (str, int, float)):
                self.data[column].fillna(col_strategy, inplace=True)
        
        new_missing = self.data.isnull().sum().sum()
        self._log_action(
            'handle_missing_values',
            f'Reduced missing values from {original_missing} to {new_missing}'
        )
        
        return self
    
    def remove_duplicates(self, subset: List[str] = None, keep: str = 'first') -> 'DataCleaner':
        """
        Remove duplicate records.
        
        Args:
            subset: List of columns to consider for duplicate detection
            keep: Which duplicate to keep ('first', 'last', False)
        """
        original_rows = len(self.data)
        
        if subset:
            self.data = self.data.drop_duplicates(subset=subset, keep=keep)
        else:
            self.data = self.data.drop_duplicates(keep=keep)
        
        removed_rows = original_rows - len(self.data)
        self._log_action(
            'remove_duplicates',
            f'Removed {removed_rows} duplicate rows'
        )
        
        return self
    
    def standardize_text(self, columns: List[str] = None, 
                        mappings: Dict[str, Dict] = None) -> 'DataCleaner':
        """
        Standardize text values in specified columns.
        
        Args:
            columns: List of columns to standardize
            mappings: Dictionary of column-specific value mappings
        """
        if columns is None:
            columns = self.data.select_dtypes(include=['object']).columns.tolist()
        
        if mappings is None:
            mappings = self.config.get('text_mappings', {})
        
        for column in columns:
            if column not in self.data.columns:
                continue
                
            # Apply column-specific mappings
            if column in mappings:
                self.data[column] = self.data[column].map(mappings[column]).fillna(self.data[column])
            
            # General text cleaning
            if self.data[column].dtype == 'object':
                # Strip whitespace and standardize case
                self.data[column] = self.data[column].astype(str).str.strip()
                
                # Handle common gender standardization
                if 'gender' in column.lower():
                    gender_map = {
                        'M': 'Male', 'm': 'Male', 'Male': 'Male', 'male': 'Male',
                        'F': 'Female', 'f': 'Female', 'Female': 'Female', 'female': 'Female'
                    }
                    self.data[column] = self.data[column].map(gender_map).fillna(self.data[column])
                
                # Handle country standardization
                elif 'country' in column.lower():
                    self.data[column] = self.data[column].apply(standardize_country_names)
        
        self._log_action('standardize_text', f'Standardized text in {len(columns)} columns')
        return self
    
    def normalize_dates(self, date_columns: List[str] = None, 
                       target_format: str = '%Y-%m-%d') -> 'DataCleaner':
        """
        Normalize date formats across specified columns.
        
        Args:
            date_columns: List of columns containing dates
            target_format: Target date format string
        """
        if date_columns is None:
            date_columns = self._detect_date_columns()
        
        for column in date_columns:
            if column not in self.data.columns:
                continue
                
            original_format = self.data[column].dtype
            
            # Convert to datetime
            self.data[column] = pd.to_datetime(
                self.data[column], 
                infer_datetime_format=True, 
                errors='coerce'
            )
            
            # Format as string if target_format is specified
            if target_format:
                self.data[column] = self.data[column].dt.strftime(target_format)
                self.data[column] = pd.to_datetime(self.data[column], errors='coerce')
        
        self._log_action(
            'normalize_dates',
            f'Normalized {len(date_columns)} date columns to {target_format}'
        )
        return self
    
    def clean_column_names(self) -> 'DataCleaner':
        """Clean column names to follow consistent naming conventions."""
        original_columns = self.data.columns.tolist()
        
        def clean_name(name):
            # Convert to lowercase
            clean = str(name).lower()
            # Replace spaces and special characters with underscores
            clean = re.sub(r'[^\w]', '_', clean)
            # Remove multiple consecutive underscores
            clean = re.sub(r'_+', '_', clean)
            # Remove leading/trailing underscores
            clean = clean.strip('_')
            return clean
        
        self.data.columns = [clean_name(col) for col in self.data.columns]
        
        self._log_action(
            'clean_column_names',
            f'Cleaned {len(original_columns)} column names'
        )
        return self
    
    def optimize_dtypes(self) -> 'DataCleaner':
        """Optimize data types for memory efficiency and correctness."""
        memory_before = self.data.memory_usage(deep=True).sum()
        
        for column in self.data.columns:
            col_data = self.data[column]
            
            # Skip if column is already datetime
            if pd.api.types.is_datetime64_any_dtype(col_data):
                continue
            
            # Try to convert to numeric
            if col_data.dtype == 'object':
                # Try integer conversion first
                try:
                    converted = pd.to_numeric(col_data, errors='coerce')
                    if converted.notna().sum() == col_data.notna().sum():
                        if converted.equals(converted.astype(int, errors='ignore')):
                            self.data[column] = converted.astype('Int64')  # Nullable integer
                        else:
                            self.data[column] = converted.astype('float64')
                        continue
                except:
                    pass
                
                # Convert low-cardinality strings to categories
                if col_data.nunique() < len(col_data) * 0.5 and col_data.nunique() > 1:
                    self.data[column] = col_data.astype('category')
        
        memory_after = self.data.memory_usage(deep=True).sum()
        memory_saved = memory_before - memory_after
        
        self._log_action(
            'optimize_dtypes',
            f'Saved {memory_saved / 1024 / 1024:.2f} MB of memory'
        )
        return self
    
    def clean_all(self) -> pd.DataFrame:
        """
        Apply all cleaning steps in the recommended order.
        
        Returns:
            Cleaned pandas DataFrame
        """
        self.handle_missing_values()
        self.remove_duplicates()
        self.standardize_text()
        self.normalize_dates()
        self.clean_column_names()
        self.optimize_dtypes()
        
        self._log_action('clean_all', 'Applied all cleaning steps')
        return self.data
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """Return the cleaned dataset."""
        return self.data
    
    def generate_report(self) -> Dict:
        """
        Generate a comprehensive cleaning report.
        
        Returns:
            Dictionary containing detailed cleaning statistics and summary
        """
        final_stats = {
            'final_shape': self.data.shape,
            'missing_values_final': self.data.isnull().sum().sum(),
            'duplicates_final': self.data.duplicated().sum(),
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024 / 1024
        }
        
        report = {
            'original_stats': self.stats,
            'final_stats': final_stats,
            'changes': {
                'rows_removed': self.stats['original_shape'][0] - final_stats['final_shape'][0],
                'missing_values_handled': self.stats['missing_values_original'] - final_stats['missing_values_final'],
                'duplicates_removed': self.stats['duplicates_original'] - final_stats['duplicates_final']
            },
            'cleaning_log': self.cleaning_log,
            'data_quality_score': self._calculate_quality_score(),
            'recommendations': self._generate_recommendations()
        }
        
        return report
    
    def _calculate_quality_score(self) -> float:
        """Calculate a data quality score from 0-100."""
        total_cells = self.data.shape[0] * self.data.shape[1]
        if total_cells == 0:
            return 0
        
        # Factors affecting quality score
        missing_penalty = (self.data.isnull().sum().sum() / total_cells) * 30
        duplicate_penalty = (self.data.duplicated().sum() / len(self.data)) * 20
        
        # Bonus for proper data types
        proper_types_bonus = sum(1 for col in self.data.columns 
                               if self.data[col].dtype != 'object') / len(self.data.columns) * 10
        
        score = 100 - missing_penalty - duplicate_penalty + proper_types_bonus
        return max(0, min(100, score))
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations for further data improvement."""
        recommendations = []
        
        # Check for remaining issues
        if self.data.isnull().sum().sum() > 0:
            recommendations.append("Consider handling remaining missing values")
        
        if self.data.duplicated().sum() > 0:
            recommendations.append("Review and remove any remaining duplicates")
        
        # Check for outliers in numeric columns
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if len(self.data) > 10:  # Only check if we have enough data
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((self.data[col] < (Q1 - 1.5 * IQR)) | 
                           (self.data[col] > (Q3 + 1.5 * IQR))).sum()
                if outliers > len(self.data) * 0.05:  # More than 5% outliers
                    recommendations.append(f"Consider reviewing outliers in {col} column")
        
        return recommendations
    
    def save_cleaned_data(self, filepath: str, include_report: bool = True):
        """
        Save cleaned data and optionally generate a report.
        
        Args:
            filepath: Output file path for cleaned data
            include_report: Whether to save a cleaning report
        """
        # Save cleaned data
        self.data.to_csv(filepath, index=False)
        
        if include_report:
            report = self.generate_report()
            report_path = filepath.replace('.csv', '_cleaning_report.txt')
            
            with open(report_path, 'w') as f:
                f.write("DATA CLEANING REPORT\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Original Dataset Shape: {report['original_stats']['original_shape']}\n")
                f.write(f"Final Dataset Shape: {report['final_stats']['final_shape']}\n")
                f.write(f"Rows Removed: {report['changes']['rows_removed']}\n")
                f.write(f"Missing Values Handled: {report['changes']['missing_values_handled']}\n")
                f.write(f"Duplicates Removed: {report['changes']['duplicates_removed']}\n")
                f.write(f"Data Quality Score: {report['data_quality_score']:.1f}/100\n\n")
                
                f.write("CLEANING ACTIONS PERFORMED:\n")
                f.write("-" * 30 + "\n")
                for log_entry in report['cleaning_log']:
                    f.write(f"{log_entry['timestamp']}: {log_entry['action']} - {log_entry['details']}\n")
                
                if report['recommendations']:
                    f.write("\nRECOMMENDATIONS:\n")
                    f.write("-" * 15 + "\n")
                    for rec in report['recommendations']:
                        f.write(f"- {rec}\n")
        
        self._log_action('save_cleaned_data', f'Saved to {filepath}')