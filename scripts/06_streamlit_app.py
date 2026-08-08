import streamlit as st
import pandas as pd
import joblib


# Page configuration
st.set_page_config(
    page_title="NutriClass",
    page_icon="🍎",
    layout="wide"
)


# Title
st.title("🍎 NutriClass")
st.subheader("Food Classification Using Nutritional Data")

st.write(
    "Enter the nutritional information below to predict the food category."
)


# Load saved files
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")


# Create input section
st.header("Enter Nutritional Information")


col1, col2, col3 = st.columns(3)


with col1:

    calories = st.number_input(
        "Calories",
        min_value=0.0,
        value=250.0
    )

    protein = st.number_input(
        "Protein",
        min_value=0.0,
        value=10.0
    )

    fat = st.number_input(
        "Fat",
        min_value=0.0,
        value=10.0
    )

    carbs = st.number_input(
        "Carbs",
        min_value=0.0,
        value=30.0
    )


with col2:

    sugar = st.number_input(
        "Sugar",
        min_value=0.0,
        value=10.0
    )

    fiber = st.number_input(
        "Fiber",
        min_value=0.0,
        value=5.0
    )

    sodium = st.number_input(
        "Sodium",
        min_value=0.0,
        value=300.0
    )

    cholesterol = st.number_input(
        "Cholesterol",
        min_value=0.0,
        value=50.0
    )


with col3:

    glycemic_index = st.number_input(
        "Glycemic Index",
        min_value=0.0,
        value=50.0
    )

    water_content = st.number_input(
        "Water Content",
        min_value=0.0,
        value=50.0
    )

    serving_size = st.number_input(
        "Serving Size",
        min_value=0.0,
        value=150.0
    )

    meal_type = st.selectbox(
        "Meal Type",
        ["Breakfast", "Lunch", "Dinner", "Snack"]
    )


preparation_method = st.selectbox(
    "Preparation Method",
    ["Fried", "Baked", "Boiled", "Grilled", "Raw", "Steamed"]
)


is_vegan = st.selectbox(
    "Is Vegan?",
    ["False", "True"]
)


is_gluten_free = st.selectbox(
    "Is Gluten Free?",
    ["False", "True"]
)


# Prediction button
if st.button("Predict Food"):

    # Create input data
    input_data = pd.DataFrame({
        "Calories": [calories],
        "Protein": [protein],
        "Fat": [fat],
        "Carbs": [carbs],
        "Sugar": [sugar],
        "Fiber": [fiber],
        "Sodium": [sodium],
        "Cholesterol": [cholesterol],
        "Glycemic_Index": [glycemic_index],
        "Water_Content": [water_content],
        "Serving_Size": [serving_size],
        "Meal_Type": [meal_type],
        "Preparation_Method": [preparation_method],
        "Is_Vegan": [is_vegan == "True"],
        "Is_Gluten_Free": [is_gluten_free == "True"]
    })


    # Convert categorical columns
    input_data = pd.get_dummies(
        input_data,
        columns=["Meal_Type", "Preparation_Method"],
        dtype=int
    )


    # Convert Boolean columns
    input_data["Is_Vegan"] = input_data["Is_Vegan"].astype(int)
    input_data["Is_Gluten_Free"] = input_data["Is_Gluten_Free"].astype(int)


    # Make sure input has the same columns as training data
    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )


    # Scale input data
    input_scaled = scaler.transform(input_data)


    # Make prediction
    prediction = model.predict(input_scaled)


    # Convert prediction number back to food name
    predicted_food = label_encoder.inverse_transform(
        prediction
    )[0]


    # Display result
    st.success(
        f"Predicted Food: {predicted_food}"
    )


st.divider()

st.caption(
    "NutriClass - Food Classification Using Nutritional Data"
)