
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv("Housing.csv")

# Display first five rows
print("First five rows:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Display statistical information
print("\nStatistical Description:")
print(data.describe())

# Check for missing values
print("\nMissing Values:")
print(data.isnull().sum())


# Exploratory Data Analysis (EDA)

# Graph 1: Area vs Price
plt.figure(figsize=(8, 5))
plt.scatter(data["area"], data["price"])

plt.title("House Area vs Price")
plt.xlabel("Area")
plt.ylabel("Price")

plt.savefig("area_vs_price.png")
plt.close()


# Graph 2: Correlation Heatmap
numeric_data = data.select_dtypes(include=["number"])

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.close()



# Step 7: Data Preparation

# Separate input features (X) and target variable (y)
X = data.drop("price", axis=1)
y = data["price"]

print("\nInput Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)



# Step 8: Split dataset into training and testing data

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)



# Step 9: Data Preprocessing

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nProcessed Input Features:")
print(X.head())

# Split the processed dataset again
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nProcessed Training Data Shape:", X_train.shape)
print("Processed Testing Data Shape:", X_test.shape)


# Step 10: Train Linear Regression Model

from sklearn.linear_model import LinearRegression

model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")



# Step 11: Model Evaluation

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Predict house prices using testing data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Display results
print("\nModel Evaluation Results:")

print("Mean Absolute Error (MAE):", mae)

print("Mean Squared Error (MSE):", mse)

print("R2 Score:", r2)



# Step 12: Actual vs Predicted Price Visualization

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

# Display reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.savefig("actual_vs_predicted.png")

plt.show()



# Step 13: Save the Trained Model

import joblib

# Save the trained Linear Regression model
joblib.dump(model, "house_price_model.pkl")

# Save the feature column names
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("\nModel saved successfully!")
