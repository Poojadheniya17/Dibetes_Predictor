# Diabetes Predictor

A machine learning-based web application that predicts whether a person is likely to have diabetes based on health parameters.

---

##  Overview
This project uses a **Machine Learning model** trained on the Pima Indians Diabetes Dataset to predict diabetes probability. The application is built using **Python, Flask, and Scikit-learn** and provides a simple web interface for predictions.

---

## Features
- ✔ Predict diabetes based on user inputs (Glucose, BMI, Age, etc.)
- ✔ Built with **Flask** for backend
- ✔ Machine Learning model using **Scikit-learn**
- ✔ Simple, user-friendly interface
- ✔ Easy to deploy on **Render/Heroku**

---

## Tech Stack
- **Frontend:** HTML, CSS, Bootstrap
- **Backend:** Flask (Python)
- **Machine Learning:** Scikit-learn, Pandas, NumPy
- **Deployment:** Heroku / Render

---
##  Project Structure
```
diabetes-predictor/
│
├── app.py # Flask app
├── model.pkl # Trained ML model
├── requirements.txt # Dependencies
├── templates/ # HTML templates
│ ├── index.html
│
├── static/ # CSS / JS files
│ ├── style.css
│
└── README.md # Documentation
```
---

## Dataset
The dataset used is the **Pima Indians Diabetes Dataset** from Kaggle.  
[Download Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

---

##  Installation & Usage

### 1️)Clone the repository
```bash
git clone https://github.com/your-username/diabetes-predictor.git
cd diabetes-predictor
```
### 2️)Create and activate virtual environment
```bash
python -m venv venv
```
### Activate on Windows
```bash
venv\Scripts\activate
```
### Activate on Mac/Linux
```bash
source venv/bin/activate
```
### 3)Install dependencies
```bash
pip install -r requirements.txt
```

### 4)Run the flask 
```bash
python app.py
```

### 5)Open the app in your browser
```
http://127.0.0.1:5000/
```

### Requirements
All dependencies are listed in requirements.txt.
Generate it using:
```
pip freeze > requirements.txt
```

### Author:
Pooja Dheniya
Email: poojadheniya@gmail.com

GitHub: https://github.com/Poojadheniya17





