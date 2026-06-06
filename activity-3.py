import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("chocolate_sales.csv")

# Remove missing values
df = df.dropna()

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Remove rows with invalid dates
df = df.dropna(subset=['Date'])

# Extract date features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

# Clean Amount column
df['Amount'] = (
    df['Amount']
    .astype(str)
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
)

df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')

# Clean Boxes Shipped column
df['Boxes Shipped'] = (
    df['Boxes Shipped']
    .astype(str)
    .str.replace(',', '', regex=False)
)

df['Boxes Shipped'] = pd.to_numeric(df['Boxes Shipped'], errors='coerce')

# Remove rows with invalid numeric values
df = df.dropna()

# Encode categorical columns
le_sales = LabelEncoder()
le_country = LabelEncoder()
le_product = LabelEncoder()

df['Sales Person'] = le_sales.fit_transform(df['Sales Person'])
df['Country'] = le_country.fit_transform(df['Country'])
df['Product'] = le_product.fit_transform(df['Product'])

# Features
X = df[
    [
        'Sales Person',
        'Country',
        'Product',
        'Boxes Shipped',
        'Year',
        'Month',
        'Day'
    ]
]

# Target
y = df['Amount']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate model
print("\nModel Performance")
print("------------------")
print("MAE :", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(mean_squared_error(y_test, y_pred) ** 0.5, 2))
print("R² Score:", round(r2_score(y_test, y_pred), 4))

# Show sample predictions
results = pd.DataFrame({
    'Actual Amount': y_test.values,
    'Predicted Amount': y_pred
})

print("\nSample Predictions:")
print(results.head(10))

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Amount")
plt.ylabel("Predicted Amount")
plt.title("Actual vs Predicted Amount")
plt.grid(True)
plt.show()