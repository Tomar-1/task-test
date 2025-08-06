{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Data Cleaning Tutorial\n",
    "\n",
    "This notebook demonstrates how to use the Data Cleaning Toolkit to clean and preprocess messy datasets.\n",
    "\n",
    "## Table of Contents\n",
    "1. [Setup and Installation](#setup)\n",
    "2. [Loading the Toolkit](#loading)\n",
    "3. [Basic Data Cleaning Example](#basic-example)\n",
    "4. [Advanced Cleaning Techniques](#advanced)\n",
    "5. [Working with Kaggle Datasets](#kaggle)\n",
    "6. [Generating Reports](#reports)\n",
    "7. [Best Practices](#best-practices)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup and Installation {#setup}\n",
    "\n",
    "First, let's install the required packages and import our data cleaning toolkit."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Install required packages (run this once)\n",
    "# !pip install -r ../requirements.txt\n",
    "\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from datetime import datetime\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Import our data cleaning toolkit\n",
    "import sys\n",
    "sys.path.append('../src')\n",
    "\n",
    "from data_cleaner import DataCleaner\n",
    "from utils import generate_data_profile, validate_data_quality\n",
    "from config import get_dataset_config\n",
    "\n",
    "print(\"✅ Data Cleaning Toolkit loaded successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Loading the Toolkit {#loading}\n",
    "\n",
    "Let's create a sample messy dataset to demonstrate the cleaning capabilities."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create a sample messy dataset\n",
    "sample_data = {\n",
    "    'Customer ID': [1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10],  # Duplicate ID\n",
    "    'First Name': ['John', 'jane', 'MIKE', 'sarah', None, 'MIKE', 'Bob', 'Alice', 'Tom', 'Lisa', 'anna'],\n",
    "    'Gender': ['M', 'female', 'Male', 'F', 'M', 'Male', 'm', 'Female', 'male', 'f', 'Other'],\n",
    "    'Age': [25, '30', 35, None, 45, 35, '28', 40, 'unknown', 33, 29],\n",
    "    'Country': ['USA', 'usa', 'United States', 'UK', 'Canada', 'United States', 'uk', 'USA', 'CANADA', 'France', 'germany'],\n",
    "    'Registration Date': ['2023-01-15', '15/02/2023', '2023-03-20', None, '05-04-2023', '2023-03-20', '2023/06/10', '2023-07-25', '2023-08-30', '10-09-2023', '2023-11-15'],\n",
    "    'Email': ['john@email.com', 'JANE@EMAIL.COM', 'mike@test.com', 'sarah@mail.com', None, 'mike@test.com', 'bob@test.com', 'alice@email.com', 'tom@email.com', 'lisa@mail.com', 'anna@test.com'],\n",
    "    'Annual Income': [50000, 60000, None, 45000, 80000, 55000, 52000, None, 58000, 62000, 48000],\n",
    "    'Is Premium': ['yes', 'No', 'YES', 'no', '1', '0', 'true', 'false', 'Y', 'N', 'yes']\n",
    "}\n",
    "\n",
    "# Create DataFrame\n",
    "df = pd.DataFrame(sample_data)\n",
    "\n",
    "print(\"📊 Original Dataset:\")\n",
    "print(f\"Shape: {df.shape}\")\n",
    "print(\"\\nFirst 5 rows:\")\n",
    "display(df.head())\n",
    "\n",
    "print(\"\\n🔍 Data Types:\")\n",
    "print(df.dtypes)\n",
    "\n",
    "print(\"\\n⚠️ Data Quality Issues:\")\n",
    "print(f\"Missing values: {df.isnull().sum().sum()}\")\n",
    "print(f\"Duplicate rows: {df.duplicated().sum()}\")\n",
    "print(f\"Mixed data types in Age column: {df['Age'].apply(type).nunique()} different types\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Basic Data Cleaning Example {#basic-example}\n",
    "\n",
    "Now let's use our DataCleaner to clean this messy dataset."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Initialize the DataCleaner\n",
    "cleaner = DataCleaner(df)\n",
    "\n",
    "print(\"🧹 Initializing DataCleaner...\")\n",
    "print(f\"Original dataset shape: {cleaner.original_data.shape}\")\n",
    "\n",
    "# Examine the data first\n",
    "examination = cleaner.examine_data()\n",
    "print(\"\\n📋 Data Examination Results:\")\n",
    "print(f\"Shape: {examination['shape']}\")\n",
    "print(f\"Missing values per column: {examination['missing_values']}\")\n",
    "print(f\"Duplicate rows: {examination['duplicate_rows']}\")\n",
    "print(f\"Columns with inconsistent text: {examination['issues']['inconsistent_text']}\")\n",
    "print(f\"Detected date columns: {examination['issues']['date_columns']}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Apply all cleaning steps at once\n",
    "print(\"🔧 Applying all cleaning steps...\")\n",
    "cleaned_df = cleaner.clean_all()\n",
    "\n",
    "print(\"\\n✅ Cleaning Complete!\")\n",
    "print(f\"Cleaned dataset shape: {cleaned_df.shape}\")\n",
    "print(\"\\nCleaned data sample:\")\n",
    "display(cleaned_df.head())\n",
    "\n",
    "print(\"\\n📊 Cleaned Data Types:\")\n",
    "print(cleaned_df.dtypes)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Step-by-Step Cleaning {#advanced}\n",
    "\n",
    "Let's clean the data step by step to understand each operation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Start fresh with a new cleaner instance\n",
    "step_cleaner = DataCleaner(df)\n",
    "\n",
    "print(\"📝 Step-by-Step Cleaning Process:\")\n",
    "print(\"\\n1️⃣ Handle Missing Values\")\n",
    "step_cleaner.handle_missing_values({\n",
    "    'Age': 'median',\n",
    "    'First Name': 'Unknown',\n",
    "    'Email': 'unknown@domain.com',\n",
    "    'Annual Income': 'median',\n",
    "    'Registration Date': 'drop'\n",
    "})\n",
    "print(f\"   Missing values after: {step_cleaner.data.isnull().sum().sum()}\")\n",
    "\n",
    "print(\"\\n2️⃣ Remove Duplicates\")\n",
    "step_cleaner.remove_duplicates(subset=['Customer ID'])\n",
    "print(f\"   Rows after duplicate removal: {len(step_cleaner.data)}\")\n",
    "\n",
    "print(\"\\n3️⃣ Standardize Text\")\n",
    "step_cleaner.standardize_text()\n",
    "print(f\"   Gender values: {step_cleaner.data['Gender'].unique()}\")\n",
    "print(f\"   Country values: {step_cleaner.data['Country'].unique()}\")\n",
    "\n",
    "print(\"\\n4️⃣ Normalize Dates\")\n",
    "step_cleaner.normalize_dates()\n",
    "print(f\"   Date column type: {step_cleaner.data['Registration Date'].dtype}\")\n",
    "\n",
    "print(\"\\n5️⃣ Clean Column Names\")\n",
    "step_cleaner.clean_column_names()\n",
    "print(f\"   Column names: {list(step_cleaner.data.columns)}\")\n",
    "\n",
    "print(\"\\n6️⃣ Optimize Data Types\")\n",
    "step_cleaner.optimize_dtypes()\n",
    "print(f\"   Final data types:\")\n",
    "for col, dtype in step_cleaner.data.dtypes.items():\n",
    "    print(f\"     {col}: {dtype}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Working with Kaggle Datasets {#kaggle}\n",
    "\n",
    "Let's demonstrate how to use predefined configurations for popular Kaggle datasets."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create a sample customer personality dataset\n",
    "customer_data = {\n",
    "    'ID': [1, 2, 3, 4, 5],\n",
    "    'Year_Birth': [1970, 1985, None, 1992, 1978],\n",
    "    'Education': ['Graduation', 'Basic', 'Master', '2n Cycle', 'PhD'],\n",
    "    'Marital_Status': ['Single', 'Married', 'Together', 'Divorced', 'YOLO'],\n",
    "    'Income': [58138, None, 46344, 71613, 26646],\n",
    "    'Kidhome': [0, 1, 1, 0, 1],\n",
    "    'Teenhome': [0, 1, 0, 1, 0]\n",
    "}\n",
    "\n",
    "customer_df = pd.DataFrame(customer_data)\n",
    "print(\"🎯 Sample Customer Personality Dataset:\")\n",
    "display(customer_df)\n",
    "\n",
    "# Get configuration for this dataset type\n",
    "config = get_dataset_config('customer_personality_analysis')\n",
    "print(\"\\n⚙️ Using Customer Personality Analysis configuration\")\n",
    "\n",
    "# Clean with dataset-specific configuration\n",
    "customer_cleaner = DataCleaner(customer_df, config=config)\n",
    "cleaned_customer_df = customer_cleaner.clean_all()\n",
    "\n",
    "print(\"\\n✨ Cleaned Customer Dataset:\")\n",
    "display(cleaned_customer_df)\n",
    "\n",
    "print(\"\\n📋 Applied Transformations:\")\n",
    "for log_entry in customer_cleaner.cleaning_log:\n",
    "    print(f\"   {log_entry['action']}: {log_entry['details']}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Generating Comprehensive Reports {#reports}\n",
    "\n",
    "The toolkit can generate detailed reports about the cleaning process."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Generate a comprehensive cleaning report\n",
    "report = cleaner.generate_report()\n",
    "\n",
    "print(\"📊 COMPREHENSIVE CLEANING REPORT\")\n",
    "print(\"=\" * 50)\n",
    "\n",
    "print(f\"\\n📈 DATASET STATISTICS:\")\n",
    "print(f\"Original shape: {report['original_stats']['original_shape']}\")\n",
    "print(f\"Final shape: {report['final_stats']['final_shape']}\")\n",
    "print(f\"Rows removed: {report['changes']['rows_removed']}\")\n",
    "print(f\"Missing values handled: {report['changes']['missing_values_handled']}\")\n",
    "print(f\"Duplicates removed: {report['changes']['duplicates_removed']}\")\n",
    "\n",
    "print(f\"\\n🎯 DATA QUALITY SCORE: {report['data_quality_score']:.1f}/100\")\n",
    "\n",
    "print(f\"\\n💡 RECOMMENDATIONS:\")\n",
    "for rec in report['recommendations']:\n",
    "    print(f\"   • {rec}\")\n",
    "\n",
    "print(f\"\\n📝 CLEANING LOG:\")\n",
    "for i, log_entry in enumerate(report['cleaning_log'][-5:], 1):  # Show last 5 entries\n",
    "    print(f\"   {i}. {log_entry['action']}: {log_entry['details']}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Data Profiling and Quality Assessment {#profiling}\n",
    "\n",
    "Use advanced profiling to understand your data better."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Generate detailed data profile\n",
    "profile = generate_data_profile(cleaned_df)\n",
    "\n",
    "print(\"🔍 DETAILED DATA PROFILE\")\n",
    "print(\"=\" * 40)\n",
    "\n",
    "print(f\"\\n📊 Basic Information:\")\n",
    "print(f\"Shape: {profile['basic_info']['shape']}\")\n",
    "print(f\"Memory usage: {profile['basic_info']['memory_usage_mb']:.2f} MB\")\n",
    "\n",
    "print(f\"\\n📋 Column Analysis:\")\n",
    "for col, col_info in profile['columns'].items():\n",
    "    print(f\"\\n  {col}:\")\n",
    "    print(f\"    Type: {col_info['dtype']}\")\n",
    "    print(f\"    Non-null: {col_info['non_null_count']} ({100-col_info['null_percentage']:.1f}%)\")\n",
    "    print(f\"    Unique values: {col_info['unique_count']} ({col_info['unique_percentage']:.1f}%)\")\n",
    "    \n",
    "    if 'mean' in col_info:\n",
    "        print(f\"    Mean: {col_info['mean']:.2f}\")\n",
    "        print(f\"    Range: {col_info['min']} - {col_info['max']}\")\n",
    "    elif 'most_frequent_values' in col_info:\n",
    "        print(f\"    Most frequent: {dict(list(col_info['most_frequent_values'].items())[:3])}\")\n",
    "\n",
    "print(f\"\\n🎯 Overall Quality Score: {profile['quality_assessment']['overall_score']:.1f}/100\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Visualization of Cleaning Results {#visualization}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create visualizations to show cleaning results\n",
    "fig, axes = plt.subplots(2, 2, figsize=(15, 10))\n",
    "fig.suptitle('Data Cleaning Results Visualization', fontsize=16, fontweight='bold')\n",
    "\n",
    "# 1. Missing values comparison\n",
    "missing_before = df.isnull().sum()\n",
    "missing_after = cleaned_df.isnull().sum()\n",
    "\n",
    "x_pos = range(len(missing_before))\n",
    "axes[0,0].bar([p - 0.2 for p in x_pos], missing_before, width=0.4, label='Before', alpha=0.7, color='red')\n",
    "axes[0,0].bar([p + 0.2 for p in x_pos], missing_after, width=0.4, label='After', alpha=0.7, color='green')\n",
    "axes[0,0].set_xticks(x_pos)\n",
    "axes[0,0].set_xticklabels(missing_before.index, rotation=45, ha='right')\n",
    "axes[0,0].set_ylabel('Missing Values Count')\n",
    "axes[0,0].set_title('Missing Values: Before vs After')\n",
    "axes[0,0].legend()\n",
    "\n",
    "# 2. Data types distribution\n",
    "dtype_counts = cleaned_df.dtypes.value_counts()\n",
    "axes[0,1].pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%', startangle=90)\n",
    "axes[0,1].set_title('Distribution of Data Types (After Cleaning)')\n",
    "\n",
    "# 3. Memory usage comparison\n",
    "memory_before = df.memory_usage(deep=True).sum() / 1024 / 1024  # MB\n",
    "memory_after = cleaned_df.memory_usage(deep=True).sum() / 1024 / 1024  # MB\n",
    "\n",
    "memory_comparison = ['Before Cleaning', 'After Cleaning']\n",
    "memory_values = [memory_before, memory_after]\n",
    "colors = ['red', 'green']\n",
    "\n",
    "bars = axes[1,0].bar(memory_comparison, memory_values, color=colors, alpha=0.7)\n",
    "axes[1,0].set_ylabel('Memory Usage (MB)')\n",
    "axes[1,0].set_title('Memory Usage Comparison')\n",
    "\n",
    "# Add value labels on bars\n",
    "for bar, value in zip(bars, memory_values):\n",
    "    axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,\n",
    "                   f'{value:.3f} MB', ha='center', va='bottom')\n",
    "\n",
    "# 4. Quality score gauge\n",
    "quality_score = report['data_quality_score']\n",
    "theta = np.linspace(0, np.pi, 100)\n",
    "r = np.ones_like(theta)\n",
    "\n",
    "# Create semicircle gauge\n",
    "axes[1,1].plot(theta, r, 'k-', linewidth=2)\n",
    "axes[1,1].fill_between(theta, 0, r, alpha=0.3, color='lightgray')\n",
    "\n",
    "# Add quality score indicator\n",
    "score_angle = np.pi * (1 - quality_score/100)\n",
    "axes[1,1].plot([score_angle, score_angle], [0, 1], 'r-', linewidth=4)\n",
    "axes[1,1].text(np.pi/2, 0.5, f'{quality_score:.1f}/100', ha='center', va='center', \n",
    "               fontsize=14, fontweight='bold')\n",
    "axes[1,1].set_xlim(0, np.pi)\n",
    "axes[1,1].set_ylim(0, 1.2)\n",
    "axes[1,1].set_title('Data Quality Score')\n",
    "axes[1,1].axis('off')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print(f\"\\n📊 Summary Statistics:\")\n",
    "print(f\"Memory saved: {memory_before - memory_after:.3f} MB ({((memory_before - memory_after)/memory_before)*100:.1f}%)\")\n",
    "print(f\"Missing values eliminated: {df.isnull().sum().sum() - cleaned_df.isnull().sum().sum()}\")\n",
    "print(f\"Duplicate rows removed: {len(df) - len(cleaned_df)}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. Best Practices and Tips {#best-practices}\n",
    "\n",
    "Here are some best practices when using the Data Cleaning Toolkit:"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### ✅ Best Practices:\n",
    "\n",
    "1. **Always examine your data first** - Use `examine_data()` to understand issues\n",
    "2. **Keep a copy of original data** - Never overwrite your raw dataset\n",
    "3. **Apply cleaning step by step** - For better control and understanding\n",
    "4. **Generate reports** - Document your cleaning process\n",
    "5. **Validate results** - Check that cleaning makes sense for your domain\n",
    "6. **Use dataset-specific configs** - Leverage predefined configurations\n",
    "7. **Handle outliers carefully** - Don't automatically remove them\n",
    "8. **Test on a sample first** - For large datasets, test on a subset\n",
    "\n",
    "### ⚠️ Common Pitfalls to Avoid:\n",
    "\n",
    "- Removing too many rows due to missing values\n",
    "- Over-standardizing text (losing important variations)\n",
    "- Not validating date conversions\n",
    "- Ignoring domain-specific business rules\n",
    "- Not documenting cleaning decisions"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Save cleaned data and report\n",
    "output_path = '../data/processed/cleaned_sample_data.csv'\n",
    "cleaner.save_cleaned_data(output_path, include_report=True)\n",
    "\n",
    "print(f\"✅ Cleaned data saved to: {output_path}\")\n",
    "print(f\"📋 Cleaning report saved to: {output_path.replace('.csv', '_cleaning_report.txt')}\")\n",
    "print(\"\\n🎉 Tutorial completed successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Next Steps\n",
    "\n",
    "Now that you've learned the basics, try:\n",
    "\n",
    "1. **Load your own dataset** and apply the cleaning techniques\n",
    "2. **Customize configurations** for your specific use case\n",
    "3. **Explore the advanced features** in the API documentation\n",
    "4. **Check out dataset-specific examples** in the other notebooks\n",
    "\n",
    "Happy data cleaning! 🧹✨"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 ],
 "nbformat": 4,
 "nbformat_minor": 4
}