# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# -------------------------------
# 1. Load Stock Market Data
# -------------------------------
stock = "AAPL"
data = yf.download(stock, start="2023-01-01", end="2024-01-01")

# Display first rows
print(data.head())

# -------------------------------
# 2. Basic Information
# -------------------------------
print("\nDataset Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

# -------------------------------
# 3. Closing Price Visualization
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(data['Close'])
plt.title("Apple Stock Closing Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# -------------------------------
# 4. Moving Average
# -------------------------------
data['MA50'] = data['Close'].rolling(50).mean()

plt.figure(figsize=(10,5))
plt.plot(data['Close'], label='Closing Price')
plt.plot(data['MA50'], label='50-Day Moving Average')
plt.title("Closing Price vs Moving Average")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()

# -------------------------------
# 5. Daily Returns
# -------------------------------
data['Daily Return'] = data['Close'].pct_change()

plt.figure(figsize=(10,5))
plt.hist(data['Daily Return'].dropna(), bins=50)
plt.title("Daily Return Distribution")
plt.xlabel("Daily Return")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# 6. Correlation Analysis
# -------------------------------
correlation = data.corr()

plt.figure(figsize=(8,6))
plt.imshow(correlation)
plt.colorbar()
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# 7. Prediction using Linear Regression
# -------------------------------
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Using Open price to predict Close price
X = data[['Open']]
y = data['Close']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nModel Accuracy Score:", model.score(X_test, y_test))
print("Mean Squared Error:", mean_squared_error(y_test, predictions))

# Scatter Plot
plt.figure(figsize=(8,5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Stock Prices")
plt.show()