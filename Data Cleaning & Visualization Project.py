# ===============================
# DATA CLEANING & VISUALIZATION
# ===============================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("StudentPerformanceFactors.csv")

# -------------------------------
# 1. Basic Data Understanding
# -------------------------------
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# -------------------------------
# 2. Data Cleaning
# -------------------------------

# Handle missing values (numerical columns)
df = df.fillna(df.mean(numeric_only=True))

# Remove duplicates
df = df.drop_duplicates()

# -------------------------------
# 3. Cleaned Data Preview
# -------------------------------
print("\nCleaned Data:")
print(df.head())

# -------------------------------
# 4. Data Visualization
# -------------------------------

# Set style
sns.set(style="whitegrid")

# 1. Hours Studied vs Exam Score
plt.figure()
sns.scatterplot(x='Hours_Studied', y='Exam_Score', data=df)
plt.title("Hours Studied vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.show()

# 2. Attendance vs Exam Score
plt.figure()
sns.scatterplot(x='Attendance', y='Exam_Score', data=df)
plt.title("Attendance vs Exam Score")
plt.xlabel("Attendance")
plt.ylabel("Exam Score")
plt.show()

# 3. Sleep Hours Distribution
plt.figure()
plt.hist(df['Sleep_Hours'])
plt.title("Sleep Hours Distribution")
plt.xlabel("Sleep Hours")
plt.ylabel("Frequency")
plt.show()

# 4. Correlation Heatmap
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Matrix")
plt.show()

# -------------------------------
# 5. Key Insights (Printed)
# -------------------------------
print("\nKey Insights:")
print("- More study hours generally lead to higher exam scores")
print("- Higher attendance improves performance")
print("- Sleep plays an important role in student performance")
print("- Positive correlation between study hours and exam score")

# ===============================
# END OF PROJECT
# ===============================