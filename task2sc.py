# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import make_blobs
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# -------------------------
# 1. Generate synthetic customer data
# -------------------------
# n_samples = number of customers
# n_features = number of features (e.g., Annual Income, Spending Score)
# centers = number of natural clusters in the generated data
X, y = make_blobs(
    n_samples=300,
    n_features=2,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# Create DataFrame for easy handling
df = pd.DataFrame(X, columns=['Annual Income', 'Spending Score'])

# -------------------------
# 2. Display the first few rows
# -------------------------
print("Generated Customer Data (first 5 rows):")
print(df.head())

# -------------------------
# 3. Scale the data using MinMaxScaler (important for K-Means)
# -------------------------
scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

# -------------------------
# 4. Visualize the synthetic data
# -------------------------
plt.figure(figsize=(8, 6))
plt.scatter(df_scaled['Annual Income'], df_scaled['Spending Score'], c='blue', s=50)
plt.title('Synthetic Customer Data')
plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.show()