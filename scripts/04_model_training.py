import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

from xgboost import XGBClassifier


# 1. Load the dataset
df = pd.read_csv("data/food_dataset.csv")

print("Original dataset shape:", df.shape)


# 2. Remove duplicate rows
df = df.drop_duplicates()

print("Dataset shape after removing duplicates:", df.shape)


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


# 4. Fill missing numerical values
for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())


# 5. Convert categorical columns into numbers
df = pd.get_dummies(
    df,
    columns=["Meal_Type", "Preparation_Method"],
    dtype=int
)


# 6. Convert Boolean columns into integers
df["Is_Vegan"] = df["Is_Vegan"].astype(int)
df["Is_Gluten_Free"] = df["Is_Gluten_Free"].astype(int)


# 7. Separate features and target
X = df.drop("Food_Name", axis=1)
y = df["Food_Name"]


# 8. Encode target labels
label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)


# 9. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 10. Scale the features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 11. Create the models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),
    
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    
    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=5
    ),
    
    "Support Vector Machine": SVC(
        random_state=42
    ),
    
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),
    
    "XGBoost": XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric="mlogloss"
    )
}


# 12. Train and evaluate models
results = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    results[name] = accuracy

    print("Accuracy:", round(accuracy, 4))


# 13. Display model comparison
print("\nModel Comparison:")

for name, accuracy in results.items():
    print(name, ":", round(accuracy, 4))


# 14. Find the best model
best_model_name = max(results, key=results.get)

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)
print("Best Accuracy:", round(results[best_model_name], 4))


# 15. Save the best model
joblib.dump(best_model, "models/best_model.pkl")


# 16. Save the scaler
joblib.dump(scaler, "models/scaler.pkl")


# 17. Save the label encoder
joblib.dump(label_encoder, "models/label_encoder.pkl")


# 18. Save the feature column names
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")


print("\nModel and preprocessing files saved successfully!")