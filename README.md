# 👨‍💼 Employee Performance Predictor (End-to-End ML System)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-RandomForest-green)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)
![Streamlit](https://img.shields.io/badge/Deployment-Streamlit-red)

---

## 📌 Project Overview

This project predicts employee performance using Machine Learning techniques based on HR-related features such as experience, training hours, salary, and department.

It also provides **business insights for HR decision-making** and is deployed using **Streamlit for real-time predictions**.

---

## 🎯 Problem Statement

Organizations struggle to:
- Identify high-performing employees
- Detect low performers early
- Make unbiased promotion decisions
- Optimize training programs

This system solves these problems using data-driven ML models.

---

## ⚙️ Tech Stack

- Python 🐍  
- Pandas, NumPy  
- Scikit-learn 🤖  
- Matplotlib, Seaborn 📊  
- Streamlit 🚀  
- Joblib  

---

## 🧠 Machine Learning Workflow

- Data Collection (Synthetic HR Data)
- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training (Random Forest)
- Evaluation & Insights
- Deployment (Streamlit App)

---

## 📊 Key Insights

- Training hours strongly impact performance  
- Experience improves employee output  
- Salary shows moderate correlation with performance  
- Certain departments outperform others  

---

## 📸 Visual Results

### 📌 Performance Distribution
![Performance](images/final_performance_distribution.png)

### 📌 Training Impact
![Training](images/final_training_impact.png)

### 📌 Experience Impact
![Experience](images/final_experience_impact.png)

### 📌 Salary Analysis
![Salary](images/final_salary_analysis.png)

### 📌 Department Performance
![Department](images/department_performance.png)

### 📌 Model Evaluation
![Confusion Matrix](images/confusion_matrix_heatmap.png)

---

## 🚀 Streamlit App Features

- Upload employee dataset (CSV)
- Predict performance instantly
- Visual insights dashboard
- HR decision support tool

---

## 🧪 How to Run Project

```bash
pip install -r requirements.txt
streamlit run app.py