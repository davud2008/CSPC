import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Download concrete dataset
concrete = fetch_ucirepo(id=165)

# Get inputs and target
X = concrete.data.features
y = concrete.data.targets

# Print dataset information
print(concrete.metadata)
print(concrete.variables)

# Rename columns
X = X.copy()
X.columns = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age"
]

y = y.iloc[:, 0].rename("strength")

# Create data folder
os.makedirs("data", exist_ok=True)

# Save dataset
X.assign(strength=y).to_csv("data/concrete.csv", index=False)

print("\nDataset downloaded successfully!")
print("Shape:", X.shape)
print("Target:", y.name)