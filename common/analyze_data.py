import pandas as pd
import numpy as np

# Load and analyze the datasets
print("=== DATASET ANALYSIS ===\n")

# Crop and Fertilizer Dataset
print("1. CROP AND FERTILIZER DATASET:")
df1 = pd.read_csv('data_sets/Crop and fertilizer dataset.csv')
print(f"Shape: {df1.shape}")
print(f"Columns: {list(df1.columns)}")
print(f"Unique crops: {df1['Crop'].nunique()}")
print(f"Unique fertilizers: {df1['Fertilizer'].nunique()}")
print(f"Unique districts: {df1['District_Name'].nunique()}")
print(f"Unique soil colors: {df1['Soil_color'].nunique()}")
print("\nFirst few rows:")
print(df1.head())
print("\nData types:")
print(df1.dtypes)
print("\nMissing values:")
print(df1.isnull().sum())

print("\n" + "="*50 + "\n")

# Pesticide Dataset
print("2. PESTICIDE DATASET:")
df2 = pd.read_csv('data_sets/Dataset.csv')
print(f"Shape: {df2.shape}")
print(f"Columns: {list(df2.columns)}")
print(f"Unique areas/countries: {df2['Area'].nunique()}")
print(f"Unique items (pesticide types): {df2['Item'].nunique()}")
print(f"Unique elements: {df2['Element'].nunique()}")
print(f"Year range: {df2['Year'].min()} - {df2['Year'].max()}")
print("\nPesticide types:")
print(df2['Item'].unique())
print("\nEfficiency groups:")
print(df2['Efficiency Group'].unique())
print("\nFirst few rows:")
print(df2.head())
print("\nData types:")
print(df2.dtypes)
print("\nMissing values:")
print(df2.isnull().sum())