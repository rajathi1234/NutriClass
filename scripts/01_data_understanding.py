import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load the dataset
df = pd.read_csv("data/food_dataset.csv")


# 2. Display first 5 rows
print("\nFirst 5 rows:")
print(df.head())


# 3. Display dataset shape
print("\nDataset shape:")
print(df.shape)


# 4. Display column names
print("\nColumn names:")
print(df.columns.tolist())


# 5. Display data types
print("\nData types:")
print(df.dtypes)


# 6. Check missing values
print("\nMissing values:")
print(df.isnull().sum())


# 7. Check duplicate rows
print("\nNumber of duplicate rows:")
print(df.duplicated().sum())


# 8. Display basic statistical information
print("\nStatistical summary:")
print(df.describe())


# 9. Display unique food names
print("\nFood classes:")
print(df["Food_Name"].unique())


# 10. Number of food classes
print("\nNumber of food classes:")
print(df["Food_Name"].nunique())


# 11. Display food class distribution
print("\nFood class distribution:")
print(df["Food_Name"].value_counts())


# 12. Plot food class distribution
plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    x="Food_Name",
    order=df["Food_Name"].value_counts().index
)

plt.title("Food Class Distribution")
plt.xlabel("Food Name")
plt.ylabel("Number of Samples")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("outputs/class_distribution.png")

plt.show()