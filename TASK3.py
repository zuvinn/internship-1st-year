# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Dataset (using built-in dataset)
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# -------------------------------
# 1. Basic Information
# -------------------------------
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nStatistical Summary:\n", df.describe())

# -------------------------------
# 2. Missing Values
# -------------------------------
print("\nMissing Values:\n", df.isnull().sum())

# -------------------------------
# 3. Correlation Analysis
# -------------------------------
correlation = df.corr()

plt.figure()
plt.imshow(correlation)
plt.colorbar()
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# 4. Distribution Plots
# -------------------------------
df.hist(figsize=(12,10))
plt.suptitle("Feature Distributions")
plt.show()

# -------------------------------
# 5. Target Distribution
# -------------------------------
plt.figure()
df['target'].value_counts().plot(kind='bar')
plt.title("Target Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# -------------------------------
# 6. Boxplot (Outlier Detection)
# -------------------------------
plt.figure()
df.boxplot(column=['mean radius', 'mean texture'])
plt.title("Boxplot for Outlier Detection")
plt.show()

# -------------------------------
# 7. Scatter Plot
# -------------------------------
plt.figure()
plt.scatter(df['mean radius'], df['mean texture'])
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.title("Scatter Plot")
plt.show()