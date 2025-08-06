"""
Configuration settings for the Data Cleaning Toolkit.

This module contains default configurations and settings used by the DataCleaner class.
Users can override these settings by providing custom configuration dictionaries.
"""

# Default configuration for data cleaning operations
DEFAULT_CONFIG = {
    # Missing value handling strategies
    'missing_value_strategy': {
        'default': 'median',  # Default strategy for numeric columns
        'text_columns': 'mode',  # Strategy for text columns
        'date_columns': 'drop',  # Strategy for date columns
        'categorical_columns': 'mode'  # Strategy for categorical columns
    },
    
    # Text standardization mappings
    'text_mappings': {
        'gender': {
            'M': 'Male', 'm': 'Male', 'Male': 'Male', 'male': 'Male',
            'F': 'Female', 'f': 'Female', 'Female': 'Female', 'female': 'Female',
            'Other': 'Other', 'other': 'Other', 'O': 'Other', 'o': 'Other'
        },
        'boolean_yes_no': {
            'yes': 'Yes', 'y': 'Yes', 'Y': 'Yes', 'YES': 'Yes', 'true': 'Yes', 'True': 'Yes', '1': 'Yes',
            'no': 'No', 'n': 'No', 'N': 'No', 'NO': 'No', 'false': 'No', 'False': 'No', '0': 'No'
        }
    },
    
    # Date format preferences
    'date_formats': [
        '%Y-%m-%d',      # 2023-01-15 (ISO format - preferred)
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
    ],
    
    # Target date format for standardization
    'target_date_format': '%Y-%m-%d',
    
    # Outlier detection parameters
    'outlier_detection': {
        'iqr_multiplier': 1.5,
        'zscore_threshold': 3.0,
        'max_outlier_percentage': 5.0  # Maximum percentage of outliers to flag as concerning
    },
    
    # Data type optimization settings
    'dtype_optimization': {
        'optimize_integers': True,
        'optimize_floats': True,
        'use_categories': True,
        'category_threshold': 0.5  # Convert to category if unique values < 50% of total
    },
    
    # Column name cleaning settings
    'column_naming': {
        'lowercase': True,
        'replace_spaces': True,
        'replacement_char': '_',
        'remove_special_chars': True,
        'max_length': 50
    },
    
    # Data quality thresholds
    'quality_thresholds': {
        'high_missing_percentage': 50.0,  # Flag columns with > 50% missing
        'high_duplicate_percentage': 10.0,  # Flag if > 10% duplicates
        'min_quality_score': 70.0  # Minimum acceptable quality score
    },
    
    # Memory optimization settings
    'memory_optimization': {
        'downcast_integers': True,
        'downcast_floats': True,
        'use_sparse_arrays': False  # For datasets with many zeros/nulls
    }
}

# Kaggle dataset specific configurations
KAGGLE_DATASET_CONFIGS = {
    'customer_personality_analysis': {
        'missing_value_strategy': {
            'Income': 'median',
            'Age': 'median',
            'default': 'mode'
        },
        'text_mappings': {
            'Education': {
                'Basic': 'Basic',
                'Graduation': 'Graduate',
                'Master': 'Master',
                'PhD': 'PhD',
                '2n Cycle': 'Graduate'
            },
            'Marital_Status': {
                'Single': 'Single',
                'Together': 'Married',
                'Married': 'Married',
                'Divorced': 'Divorced',
                'Widow': 'Widowed',
                'Alone': 'Single',
                'Absurd': 'Other',
                'YOLO': 'Other'
            }
        },
        'expected_columns': ['ID', 'Year_Birth', 'Education', 'Marital_Status', 'Income', 'Kidhome', 'Teenhome']
    },
    
    'medical_appointment_no_shows': {
        'missing_value_strategy': {
            'default': 'mode'
        },
        'text_mappings': {
            'Gender': {
                'M': 'Male',
                'F': 'Female'
            },
            'No-show': {
                'Yes': 'No Show',
                'No': 'Attended'
            }
        },
        'date_columns': ['ScheduledDay', 'AppointmentDay'],
        'expected_columns': ['PatientId', 'AppointmentID', 'Gender', 'ScheduledDay', 'AppointmentDay', 'Age', 'Neighbourhood']
    },
    
    'mall_customer_segmentation': {
        'missing_value_strategy': {
            'Age': 'median',
            'Annual Income (k$)': 'median',
            'Spending Score (1-100)': 'median',
            'default': 'mode'
        },
        'text_mappings': {
            'Gender': {
                'Male': 'Male',
                'Female': 'Female'
            }
        },
        'expected_columns': ['CustomerID', 'Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    },
    
    'netflix_movies_tv_shows': {
        'missing_value_strategy': {
            'director': 'Unknown',
            'cast': 'Unknown',
            'country': 'Unknown',
            'date_added': 'drop',
            'rating': 'Unknown',
            'duration': 'drop'
        },
        'text_mappings': {
            'type': {
                'Movie': 'Movie',
                'TV Show': 'TV Show'
            }
        },
        'date_columns': ['date_added', 'release_year'],
        'expected_columns': ['show_id', 'type', 'title', 'director', 'cast', 'country', 'date_added', 'release_year']
    },
    
    'sales_data': {
        'missing_value_strategy': {
            'default': 'median'
        },
        'date_columns': ['Order Date', 'Ship Date'],
        'numeric_columns': ['Sales', 'Quantity', 'Discount', 'Profit']
    }
}

# Validation rules for common data patterns
VALIDATION_PATTERNS = {
    'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
    'phone_us': r'^[\+]?[1]?[\s\-\.]?[\(]?[0-9]{3}[\)]?[\s\-\.]?[0-9]{3}[\s\-\.]?[0-9]{4}$',
    'ssn_us': r'^\d{3}-\d{2}-\d{4}$',
    'zip_code_us': r'^\d{5}(-\d{4})?$',
    'credit_card': r'^[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}$',
    'url': r'^https?:\/\/(www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b([-a-zA-Z0-9()@:%_\+.~#?&//=]*)$'
}

# Common country name standardizations
COUNTRY_MAPPINGS = {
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
    'brasil': 'Brazil',
    'russia': 'Russia',
    'russian federation': 'Russia',
    'south korea': 'South Korea',
    'korea': 'South Korea'
}

# Function to get configuration for specific dataset
def get_dataset_config(dataset_name: str) -> dict:
    """
    Get configuration for a specific Kaggle dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Configuration dictionary for the dataset
    """
    base_config = DEFAULT_CONFIG.copy()
    
    if dataset_name in KAGGLE_DATASET_CONFIGS:
        dataset_config = KAGGLE_DATASET_CONFIGS[dataset_name]
        # Merge configurations
        for key, value in dataset_config.items():
            if isinstance(value, dict) and key in base_config:
                base_config[key].update(value)
            else:
                base_config[key] = value
    
    return base_config

# Function to validate configuration
def validate_config(config: dict) -> bool:
    """
    Validate configuration dictionary structure.
    
    Args:
        config: Configuration dictionary to validate
        
    Returns:
        True if valid, False otherwise
    """
    required_keys = ['missing_value_strategy', 'target_date_format', 'outlier_detection']
    
    for key in required_keys:
        if key not in config:
            print(f"Warning: Missing required configuration key: {key}")
            return False
    
    return True