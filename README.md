# NumPy Data Explorer: Lung Cancer Analysis

## Project Overview
NumPy Data Explorer is a data analysis project designed to explore and manipulate numerical datasets using **NumPy**, focusing on efficient array handling, mathematical operations, and performance benchmarking.

This repository contains an implementation analyzing a **Lung Cancer Survey** dataset.

## Features implemented
- **Data Loading**: Parsing CSV data and converting categorical values to numerical NumPy arrays.
- **Array Operations**: Slicing, indexing, and boolean masking to filter specific patient groups.
- **Statistical Analysis**: Calculating mean, variance, standard deviation, and percentiles for age distributions.
- **Advanced NumPy**: Practical examples of **Reshaping** and **Broadcasting** to manipulate data dimensions.
- **Performance Benchmarking**: Proving NumPy's efficiency (approx. **~95x faster**) compared to standard Python loops.
- **Data Persistence**: Saving and retrieving processed binary data (`.npy` files).

## Files
- `lung_cancer_analysis.ipynb`: The main Jupyter Notebook containing the full analysis and code.
- `survey lung cancer.csv`: The dataset used for the analysis.
- `lung_cancer_processed.npy`: The processed binary file saved during execution.

## How to Run
1. Ensure you have **Python** and **NumPy** installed:
   ```bash
   pip install numpy jupyter
   ```
2. Open the notebook:
   ```bash
   jupyter notebook lung_cancer_analysis.ipynb
   ```
3. Run all cells to see the analysis and benchmarks.

## Author
Mansi358721
