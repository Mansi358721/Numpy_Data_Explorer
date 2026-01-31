#!/usr/bin/env python
# coding: utf-8

# # NumPy Data Explorer: Lung Cancer Analysis
# 
# This notebook implements the **NumPy Data Explorer** project requirements using the `survey lung cancer.csv` dataset. 
# 
# ## Objectives
# - Load and Clean Data using core Python and NumPy
# - Perform Array Operations (Slicing, Indexing)
# - Analyze Data using Mathematical & Statistical Functions
# - Demonstrate Reshaping & Broadcasting
# - Compare Performance (NumPy vs Python Lists)
# - Save Processed Data
# 
# ---

# In[ ]:


import numpy as np
import csv
import time
import os

# File Path
file_path = 'survey lung cancer.csv'

print("Libraries imported successfully!")


# ## 1. Data Loading & Array Creation (Functional Req 4.1)
# We will load the CSV data, map categorical strings to numbers, and create a NumPy array.

# In[ ]:


# Helper maps for categorical data
gender_map = {'M': 1, 'F': 0}
yes_no_map = {'YES': 1, 'NO': 0}

raw_data = []
header = []

with open(file_path, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        # Convert row to numerical values
        processed_row = []
        processed_row.append(gender_map.get(row[0], 0))  # GENDER
        processed_row.append(int(row[1]))                # AGE
        # Columns 2 to 14 are already 1 or 2 (keep as integers)
        for val in row[2:15]:
            processed_row.append(int(val))
        processed_row.append(yes_no_map.get(row[15], 0)) # LUNG_CANCER

        raw_data.append(processed_row)

# Create NumPy Array
data_array = np.array(raw_data)

print(f"Data Loaded Successfully.")
print(f"Shape of Array: {data_array.shape}")
print(f"Feature Names: {header}")


# ## 2. Array Operations (Functional Req 4.1)
# Indexing, slicing, and modifying values.

# In[ ]:


# Slice: First 5 rows
print("First 5 rows of dataset:")
print(data_array[:5])

# Indexing: Extract specific columns
# Column 1 is Age (0-indexed)
age_column = data_array[:, 1]
print(f"\nSample Ages: {age_column[:10]}")

# Conditional Indexing: Find all patients with Lung Cancer (Last column == 1)
cancer_patients = data_array[data_array[:, -1] == 1]
print(f"\nNumber of positive lung cancer cases: {len(cancer_patients)}")


# ## 3. Mathematical Processing (Functional Req 4.2)
# Basic arithmetic and aggregate functions.

# In[ ]:


# Calculate Mean Age of all participants
mean_age = np.mean(age_column)
print(f"Mean Age: {mean_age:.2f}")

# Calculate Min and Max Age
min_age = np.min(age_column)
max_age = np.max(age_column)
print(f"Age Range: {min_age} - {max_age}")

# Axis-wise calculation: Sum of all features for first 5 patients (Demo purpose)
row_sums = np.sum(data_array[:5, 2:15], axis=1)
print(f"\nSum of risk factors (cols 2-14) for first 5 patients: {row_sums}")


# ## 4. Statistical Analysis (Functional Req 4.3)
# Standard deviation, variance, and percentiles.

# In[ ]:


# Standard Deviation and Variance of Age
std_dev_age = np.std(age_column)
variance_age = np.var(age_column)

print(f"Age Standard Deviation: {std_dev_age:.2f}")
print(f"Age Variance: {variance_age:.2f}")

# Percentiles using np.percentile
age_percentiles = np.percentile(age_column, [25, 50, 75])
print(f"Age Percentiles (25th, 50th, 75th): {age_percentiles}")


# ## 5. Reshaping & Broadcasting (Functional Req 4.4)
# Manipulating array shapes and dimensions.

# In[ ]:


# Reshape Age column into a 2D matrix (just for demonstration)
# Ensure the size is divisible to reshape, taking a subset if needed
subset_size = 300
age_subset = age_column[:subset_size]
reshaped_ages = age_subset.reshape(30, 10) # 30 rows, 10 columns

print(f"Reshaped Age Matrix Shape: {reshaped_ages.shape}")

# Broadcasting: Add 10 years to every age in the subset matrix without loops
aging_matrix = reshaped_ages + 10
print("\nFirst row of original ages:", reshaped_ages[0])
print("First row of aged matrix (+10):", aging_matrix[0])


# ## 6. Performance Comparison (Functional Req 4.6)
# Comparing NumPy vectorization speed vs Python loops.

# In[ ]:


# Create a large random array to make the time difference noticeble
large_array = np.random.rand(10_000_000)
large_list = list(large_array)

# NumPy Sum
start_time = time.perf_counter()
np_sum = np.sum(large_array)
numpy_duration = time.perf_counter() - start_time

# Python Loop Sum
start_time = time.perf_counter()
py_sum = 0
for x in large_list:
    py_sum += x
python_duration = time.perf_counter() - start_time

print(f"NumPy Time: {numpy_duration:.6f} sec")
print(f"Python Loop Time: {python_duration:.6f} sec")
if numpy_duration > 0:
    print(f"NumPy is {python_duration / numpy_duration:.1f}x faster")
else:
    print("NumPy was too fast to measure comparison properly.")


# ## 7. Data Storage (Functional Req 4.5)
# Saving and loading NumPy arrays.

# In[ ]:


# Save the processed numeric array to a binary .npy file
output_file = 'lung_cancer_processed.npy'
np.save(output_file, data_array)
print(f"Dataset saved to {output_file}")

# Verify by loading it back
loaded_data = np.load(output_file)
print(f"Loaded dataset shape: {loaded_data.shape}")

# Check if identical
print(f"Arrays check identical: {np.array_equal(data_array, loaded_data)}")


# ## Conclusion
# We successfully demonstrated key NumPy capabilities:
# 1. **Loading** and transforming text/CSV data into numeric arrays.
# 2. **Analyzing** biological parameters (Age) using statistical functions.
# 3. **Manipulating** dimensions with reshaping and broadcasting.
# 4. **Benchmarking** performance to show NumPy's efficiency.
# 5. **Persisting** data for future use.
