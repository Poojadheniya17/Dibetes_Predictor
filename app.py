from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import math

app = Flask(__name__)

model = joblib.load('diabetes_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect user inputs
        pregnancies = float(request.form['pregnancies'])
        glucose = float(request.form['glucose'])
        bloodpressure = float(request.form['bloodpressure'])
        skinthickness = float(request.form['skinthickness'])
        insulin = float(request.form['insulin'])
        bmi = float(request.form['bmi'])
        dpf = float(request.form['dpf'])
        age = float(request.form['age'])

        # Start with basic 8 features
        input_data = {
            'Pregnancies': pregnancies,
            'Glucose': glucose,
            'BloodPressure': bloodpressure,
            'SkinThickness': skinthickness,
            'Insulin': insulin,
            'BMI': bmi,
            'DiabetesPedigreeFunction': dpf,
            'Age': age
        }

        df = pd.DataFrame([input_data])

        # ------------------- Feature Engineering ------------------

        # Age Group
        df['Age_Group'] = pd.cut(df['Age'],
                                 bins=[20, 30, 40, 50, 60, 100],
                                 labels=['20-30', '31-40', '41-50', '51-60', '60+'])

        # BMI Category
        df['BMI_Category'] = pd.cut(df['BMI'],
                                    bins=[0, 18.5, 24.9, 29.9, 100],
                                    labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

        # Glucose Level
        df['Glucose_Level'] = pd.cut(df['Glucose'],
                                     bins=[0, 99, 125, 200],
                                     labels=['Normal', 'Pre-Diabetic', 'Diabetic'])

        # Age × Glucose
        df['Age_Glucose'] = df['Age'] * df['Glucose']

        # Log of Insulin (Avoid log(0))
        df['Insulin_Log'] = df['Insulin'].apply(lambda x: math.log(x + 1))

        # One-Hot Encoding (Match training exactly)
        df = pd.get_dummies(df, columns=['Age_Group', 'BMI_Category', 'Glucose_Level'], drop_first=True)

        # Ensure all 19 features present, fill missing with 0
        expected_features = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
            'DiabetesPedigreeFunction', 'Age', 'Age_Glucose', 'Insulin_Log',
            'Age_Group_31-40', 'Age_Group_41-50', 'Age_Group_51-60', 'Age_Group_60+',
            'BMI_Category_Normal', 'BMI_Category_Overweight', 'BMI_Category_Obese',
            'Glucose_Level_Pre-Diabetic', 'Glucose_Level_Diabetic'
        ]

        for col in expected_features:
            if col not in df.columns:
                df[col] = 0

        df = df[expected_features]

        # Predict
        prediction = model.predict(df)
        result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"

        return jsonify({'result': f'Result: {result}'})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
