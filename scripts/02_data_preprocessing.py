import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


# 1. Load the dataset
df = pd.read_csv("data/food_dataset.csv")

print("Original dataset shape:", df.shape)


# 2. Remove duplicate rows
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)


# 3. Separate numerical and categorical columns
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

categorical_columns = [
    "Meal_Type",
    "Preparation_Method",
    "Is_Vegan",
    "Is_Gluten_Free"
]


# 4. Fill missing values in numerical columns
for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())


# 5. Check missing values
print("\nMissing values after filling:")
print(df.isnull().sum())


# 6. Convert categorical columns into numbers
df = pd.get_dummies(
    df,
    columns=["Meal_Type", "Preparation_Method"],
    dtype=int
)


# 7. Convert Boolean columns into integers
df["Is_Vegan"] = df["Is_Vegan"].astype(int)
df["Is_Gluten_Free"] = df["Is_Gluten_Free"].astype(int)


# 8. Separate features and target
X = df.drop("Food_Name", axis=1)
y = df["Food_Name"]


# 9. Encode food names into numbers
label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)


# 10. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 11. Scale the numerical features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 12. Display final dataset information
print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nFood classes:")
print(label_encoder.classes_)

print("\nData preprocessing completed successfully!")