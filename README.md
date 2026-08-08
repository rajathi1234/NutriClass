# NutriClass: Food Classification Using Nutritional Data

## Project Overview

NutriClass is a machine learning classification project that predicts the food category based on nutritional information.

The project uses nutritional attributes such as calories, protein, fat, carbohydrates, sugar, fiber, sodium, cholesterol, glycemic index, water content, and serving size to classify food into different categories.

## Problem Statement

With increasing awareness about nutrition and healthy eating, automatically classifying food based on nutritional characteristics can support dietary applications, food logging systems, health monitoring tools, and meal planning applications.

NutriClass uses machine learning classification algorithms to predict the food category from nutritional and food-related attributes.

## Dataset

The dataset contains:

- 31,700 records
- 16 columns
- 10 food categories

### Target Column

`Food_Name`

### Features

- Calories
- Protein
- Fat
- Carbs
- Sugar
- Fiber
- Sodium
- Cholesterol
- Glycemic_Index
- Water_Content
- Serving_Size
- Meal_Type
- Preparation_Method
- Is_Vegan
- Is_Gluten_Free

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Project Workflow

1. Data Understanding
2. Data Cleaning
3. Missing Value Handling
4. Duplicate Removal
5. Categorical Encoding
6. Feature Scaling
7. Feature Engineering
8. Model Training
9. Model Evaluation
10. Best Model Selection
11. Streamlit Deployment

## Data Preprocessing

The following preprocessing techniques were used:

- Duplicate rows were removed.
- Missing numerical values were filled using median values.
- Categorical variables were converted into numerical values using one-hot encoding.
- Boolean variables were converted into integer values.
- Food names were encoded using LabelEncoder.
- Numerical features were standardized using StandardScaler.
- The dataset was divided into training and testing sets.

## Machine Learning Models

The following classification models were trained and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Support Vector Machine
6. Gradient Boosting
7. XGBoost

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Model Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 99.22% |
| Decision Tree | 98.52% |
| Random Forest | 99.28% |
| K-Nearest Neighbors | 99.16% |
| Support Vector Machine | 99.36% |
| Gradient Boosting | 99.28% |
| XGBoost | 99.33% |

## Best Model

Support Vector Machine achieved the highest test accuracy of approximately **99.36%** among the evaluated models.

## Streamlit Application

The project includes a Streamlit web application.

Users can enter nutritional information such as:

- Calories
- Protein
- Fat
- Carbohydrates
- Sugar
- Fiber
- Sodium
- Cholesterol
- Glycemic Index
- Water Content
- Serving Size
- Meal Type
- Preparation Method
- Vegan status
- Gluten-free status

The application predicts the food category based on the entered information.

## Business Use Cases

- Smart dietary applications
- Health monitoring tools
- Food logging applications
- Educational nutrition platforms
- Grocery and meal planning applications

## How to Run the Project

### 1. Create and activate the virtual environment

```bash
python -m venv .venv

Windows PowerShell:

.venv\Scripts\Activate.ps1
2. Install required libraries
python -m pip install -r requirements.txt
3. Run the Streamlit application
python -m streamlit run scripts/06_streamlit_app.py
Project Structure
NutriClass/
│
├── data/
│   └── food_dataset.csv
│
├── scripts/
│   ├── 01_data_understanding.py
│   ├── 02_data_preprocessing.py
│   ├── 03_feature_engineering.py
│   ├── 04_model_training.py
│   ├── 05_model_evaluation.py
│   └── 06_streamlit_app.py
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── feature_columns.pkl
│
├── outputs/
│   ├── correlation_heatmap.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── confusion_matrix.png
│
├── .gitignore
├── README.md
└── requirements.txt
Conclusion

NutriClass demonstrates how machine learning can be applied to nutritional tabular data to classify food categories.

The project compares multiple machine learning algorithms and provides an interactive Streamlit application for real-time food classification.