import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load the dataset
df = pd.read_csv("data/food_dataset.csv")


# 2. Remove duplicate rows
df = df.drop_duplicates()


# 3. Numerical columns
numerical_columns = [
    "Calories",
    "Protein",
    "Fat",
    "Carbs",
    "Sugar",
    "Fiber",
    "Sodium",
    "Cholesterol",
    "Glycemic_Index",
    "Water_Content",
    "Serving_Size"
]


# 4. Fill missing values
for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())


# 5. Create correlation matrix
correlation_matrix = df[numerical_columns].corr()


# 6. Display correlation matrix
print("\nCorrelation Matrix:")
print(correlation_matrix)


# 7. Create correlation heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Nutritional Features Correlation Heatmap")
plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")

plt.show()


# 8. Display feature statistics
print("\nFeature Statistics:")
print(df[numerical_columns].describe())


print("\nFeature engineering completed successfully!")