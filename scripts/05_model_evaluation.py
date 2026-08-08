import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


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


# 5. Convert categorical columns
df = pd.get_dummies(
    df,
    columns=["Meal_Type", "Preparation_Method"],
    dtype=int
)


# 6. Convert Boolean columns
df["Is_Vegan"] = df["Is_Vegan"].astype(int)
df["Is_Gluten_Free"] = df["Is_Gluten_Free"].astype(int)


# 7. Separate features and target
X = df.drop("Food_Name", axis=1)
y = df["Food_Name"]


# 8. Encode target
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)


# 9. Split the data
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


# 11. Create models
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


# 12. Store evaluation results
results = []


# 13. Train and evaluate each model
for name, model in models.items():

    print("\nEvaluating:", name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# 14. Create results DataFrame
results_df = pd.DataFrame(results)


# 15. Display results
print("\nModel Evaluation Results:")
print(results_df)


# 16. Save results
results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# 17. Plot model comparison
plt.figure(figsize=(12, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("outputs/model_comparison.png")

plt.show()


# 18. Load the best model
best_model = joblib.load("models/best_model.pkl")

# Predict using best model
best_predictions = best_model.predict(X_test)


# 19. Create confusion matrix
cm = confusion_matrix(
    y_test,
    best_predictions
)


plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted Food")
plt.ylabel("Actual Food")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.show()


# 20. Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        best_predictions,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


print("\nModel evaluation completed successfully!")