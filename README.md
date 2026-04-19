# 🚀 Employee Performance Predictor using Data Analytics

---

## 📌 Project Overview

This project is a **machine learning-based HR analytics system** that predicts employee performance using synthetic data and presents insights through a **professional interactive dashboard**.

It simulates a real-world company environment where HR teams can:

* analyze workforce performance
* identify high-performing employees
* detect potential low performers
* make data-driven decisions

---

## 🎯 Problem Statement

Organizations often struggle to:

* identify high performers early
* support underperforming employees
* optimize training and development

Due to lack of accessible HR data, this project uses **synthetic employee data** to simulate real-world HR analytics.

---

## 💼 Business Value

This system helps HR teams to:

* improve employee performance tracking
* make promotion and retention decisions
* plan training strategies
* monitor workforce trends

---

## ⚙️ Tech Stack

* Python
* Pandas & NumPy
* Scikit-learn (Random Forest)
* Plotly (Interactive Graphs)
* Streamlit (Dashboard UI)
* Joblib

---

## 🧠 Machine Learning Approach

* Type: **Supervised Learning (Classification)**
* Model: **Random Forest Classifier**
* Target: `performance_label` (High / Low)

---

## 🏗️ Project Architecture

```
            ┌────────────────────────────┐
            │   Synthetic Employee Data  │
            └────────────┬───────────────┘
                         │
                         ▼
            ┌────────────────────────────┐
            │   Data Preprocessing       │
            │ (Encoding, Cleaning)       │
            └────────────┬───────────────┘
                         │
                         ▼
            ┌────────────────────────────┐
            │   Feature Engineering      │
            └────────────┬───────────────┘
                         │
                         ▼
            ┌────────────────────────────┐
            │   Model Training           │
            │   (Random Forest)          │
            └────────────┬───────────────┘
                         │
                         ▼
            ┌────────────────────────────┐
            │   Evaluation Metrics       │
            │ Accuracy, Precision, F1    │
            └────────────┬───────────────┘
                         │
                         ▼
            ┌────────────────────────────┐
            │   Streamlit Dashboard      │
            │ Interactive Visuals + UI   │
            └────────────┬───────────────┘
                         │
                         ▼
            ┌────────────────────────────┐
            │   HR Decision Support      │
            └────────────────────────────┘
```

---

## 📁 Project Structure

```
Employee-Performance-Predictor/
│
├── data/
│   └── employee_data.csv
│
├── models/
│   └── performance_model.pkl
│
├── outputs/
│   ├── sample_predictions.csv
│   └── metrics.txt
│
├── src/
│   ├── data_generator.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── utils.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

---

## 🔄 Workflow

```
Data Generation → Preprocessing → Model Training → Evaluation → Dashboard → Prediction
```

---

## 📊 Dashboard Features

* 📌 KPI Cards (Employees, Salary, F1 Score)
* 📈 Dynamic Interactive Graphs (Plotly)
* 🧠 ML Model Performance Metrics
* 📝 Employee Prediction Form
* 💡 HR Recommendations Engine
* 📋 Employee Data Preview

---

## 📈 Key Visualizations

* Performance Distribution 
![Performance Distribution](images/performance_distribution1.png)
* Department-wise Performance 
![Department Performance](images/department_performance.png)
* Training Hours Impact 
![Training Impact](images/training_impact.png)
---

## 🤖 Model Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* Average Prediction Confidence

---

## 🧪 Synthetic Data Simulation

The dataset is artificially generated with:

* age
* experience
* department
* salary
* training hours
* satisfaction level
* projects handled
* overtime

Performance is calculated using a weighted formula to simulate real HR scenarios.

---

## ▶️ How to Run the Project

### 1️⃣ Create Virtual Environment

#### Windows

```
python -m venv venv
venv\Scripts\activate
```

#### Mac/Linux

```
python3 -m venv venv
source venv/bin/activate
```

---

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Run Training Pipeline

```
python main.py
```

---

### 4️⃣ Launch Dashboard

```
streamlit run app.py
```

---

## 📦 Outputs Generated

```
data/employee_data.csv
models/performance_model.pkl
outputs/sample_predictions.csv
outputs/metrics.txt
```

---

## 🧾 Sample Use Case

1. HR enters employee details
2. Model predicts performance
3. Dashboard shows:

   * prediction result
   * confidence score
   * HR recommendation

---

## 🧠 Example HR Insights

* High performers → retention & promotion
* Low performers → training & mentoring
* Departments with low performance → strategy improvement

---

## 🚀 Future Improvements

* Real HR dataset integration
* Employee attrition prediction
* Salary growth prediction
* Multi-page dashboard
* Cloud deployment

---

## 📌 GitHub Repository Details

**Repository Name**

```
Employee-Performance-Predictor
```

**Description**

```
AI-powered employee performance prediction system using synthetic HR data, machine learning, and a professional Streamlit dashboard.
```

**Topics**

```
python, machine-learning, hr-analytics, streamlit, data-science, random-forest, dashboard, synthetic-data
```

---

## 🧑‍💻 Author

Built as an **industry-oriented portfolio project** for placements and internships.

---

## ⭐ If you like this project

Give it a star ⭐ and use it as inspiration for your own AI/ML portfolio!
