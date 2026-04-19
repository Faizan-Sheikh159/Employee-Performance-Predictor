import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.data_generator import generate_employee_data
from src.train_model import train_and_save_model
from src.preprocess import preprocess_data
from src.utils import ensure_directories


st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


ensure_directories()

if not os.path.exists("data/employee_data.csv") or not os.path.exists("models/performance_model.pkl"):
    df_temp = generate_employee_data(num_samples=500)
    df_temp.to_csv("data/employee_data.csv", index=False)
    train_and_save_model("data/employee_data.csv")


@st.cache_data
def load_data():
    return pd.read_csv("data/employee_data.csv")


@st.cache_resource
def load_model():
    return joblib.load("models/performance_model.pkl")


def read_metrics():
    metrics = {
        "Accuracy": 0.0,
        "Precision": 0.0,
        "Recall": 0.0,
        "F1 Score": 0.0,
        "Average Confidence": 0.0
    }

    if os.path.exists("outputs/metrics.txt"):
        with open("outputs/metrics.txt", "r", encoding="utf-8") as file:
            for line in file:
                for key in metrics.keys():
                    if line.startswith(f"{key}:"):
                        metrics[key] = float(line.split(":")[1].strip())

    return metrics


def prepare_input_dataframe(user_input):
    input_df = pd.DataFrame([user_input])
    input_df["performance_score"] = 0
    input_df["performance_label"] = 0
    input_df["employee_id"] = 0
    return preprocess_data(input_df)


def align_input_with_training_features(processed_input, training_features):
    for column in training_features:
        if column not in processed_input.columns:
            processed_input[column] = 0
    return processed_input[training_features]


def recommendation_from_prediction(prediction):
    if prediction == 1:
        return "High performer detected. Consider retention, recognition, and leadership development planning."
    return "Potential low performer detected. Consider mentoring, training support, and performance review planning."


df = load_data()
model = load_model()
metrics = read_metrics()

processed_df = preprocess_data(df)
training_features = list(
    processed_df.drop(columns=["employee_id", "performance_score", "performance_label"]).columns
)

total_employees = len(df)
high_performers = int(df["performance_label"].sum())
low_performers = int(total_employees - high_performers)
avg_salary = int(df["salary"].mean())


st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081120 0%, #0f172a 50%, #111827 100%);
    color: #f8fafc;
}

.block-container {
    padding-top: 1.2rem;
    padding-left: 2rem;
    padding-right: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1220 0%, #111827 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

.hero {
    background:
        radial-gradient(circle at top right, rgba(59,130,246,0.30), transparent 28%),
        radial-gradient(circle at bottom left, rgba(14,165,233,0.20), transparent 30%),
        linear-gradient(135deg, rgba(15,23,42,0.95), rgba(17,24,39,0.92));
    border: 1px solid rgba(255,255,255,0.08);
    padding: 34px 30px;
    border-radius: 28px;
    margin-bottom: 24px;
    box-shadow: 0 14px 34px rgba(0,0,0,0.28);
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 10px;
    letter-spacing: 0.2px;
    line-height: 1.15;
}

.hero-subtitle {
    font-size: 16px;
    color: #cbd5e1;
    margin-top: 4px;
    line-height: 1.7;
    max-width: 950px;
}

.metric-card {
    background: linear-gradient(145deg, rgba(255,255,255,0.11), rgba(255,255,255,0.05));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 24px;
    padding: 20px 18px;
    min-height: 138px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.22);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: all 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 32px rgba(0,0,0,0.28);
    border: 1px solid rgba(96,165,250,0.28);
}

.metric-label {
    font-size: 14px;
    color: #cbd5e1;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.metric-value {
    font-size: 34px;
    font-weight: 800;
    color: white;
    margin-top: 10px;
    line-height: 1.1;
}

.metric-sub {
    font-size: 13px;
    color: #94a3b8;
    margin-top: 10px;
    line-height: 1.5;
}

.section-title {
    font-size: 28px;
    font-weight: 800;
    color: white;
    margin-top: 30px;
    margin-bottom: 14px;
}

.prediction-box {
    background: linear-gradient(145deg, rgba(255,255,255,0.11), rgba(255,255,255,0.05));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 22px;
    padding: 22px;
    box-shadow: 0 10px 26px rgba(0,0,0,0.22);
}

.stButton > button {
    width: 100%;
    border-radius: 14px;
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    color: white;
    font-weight: 700;
    border: none;
    padding: 0.75rem 1rem;
    transition: 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 18px rgba(37,99,235,0.35);
}

img {
    border-radius: 18px;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <div class="hero-title">Employee Performance Predictor Dashboard</div>
    <div class="hero-subtitle">
        A premium HR analytics workspace built on synthetic employee data, machine learning, and dynamic business insights.
        Track workforce patterns, evaluate performance trends, and predict employee outcomes through an interactive dashboard experience.
    </div>
</div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## Employee Prediction Form")

    age = st.slider("Age", 22, 60, 30)
    experience = st.slider("Experience (Years)", 0, 25, 5)
    department = st.selectbox("Department", ["HR", "IT", "Sales", "Finance", "Operations"])
    salary = st.slider("Salary", 25000, 150000, 50000, step=1000)
    training_hours = st.slider("Training Hours", 5, 100, 30)
    satisfaction_level = st.slider("Satisfaction Level", 1.0, 5.0, 3.5, step=0.1)
    projects_handled = st.slider("Projects Handled", 1, 10, 4)
    overtime = st.selectbox("Overtime", ["Yes", "No"])

    predict_button = st.button("Predict Performance")


k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Employees</div>
        <div class="metric-value">{total_employees}</div>
        <div class="metric-sub">Total workforce records available in the synthetic dataset</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">High Performers</div>
        <div class="metric-value">{high_performers}</div>
        <div class="metric-sub">Employees currently classified as strong performers</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Average Salary</div>
        <div class="metric-value">₹{avg_salary:,}</div>
        <div class="metric-sub">Average compensation level across the organization</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">F1 Score</div>
        <div class="metric-value">{metrics['F1 Score']:.2%}</div>
        <div class="metric-sub">Balanced model performance score for this prediction system</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown('<div class="section-title">Dynamic Business Insights</div>', unsafe_allow_html=True)

chart1, chart2 = st.columns(2)

performance_counts = df["performance_label"].map({0: "Low Performer", 1: "High Performer"}).value_counts().reset_index()
performance_counts.columns = ["Performance", "Count"]

fig_donut = px.pie(
    performance_counts,
    names="Performance",
    values="Count",
    hole=0.6,
    title="Employee Performance Split"
)
fig_donut.update_layout(template="plotly_dark")

dept_summary = df.groupby("department")["performance_label"].mean().reset_index()
dept_summary["performance_label"] = dept_summary["performance_label"] * 100

fig_bar = px.bar(
    dept_summary,
    x="department",
    y="performance_label",
    title="Department-wise High Performer Rate (%)",
    labels={"department": "Department", "performance_label": "High Performer Rate (%)"}
)
fig_bar.update_layout(template="plotly_dark")

with chart1:
    st.plotly_chart(fig_donut, use_container_width=True)

with chart2:
    st.plotly_chart(fig_bar, use_container_width=True)


chart3, chart4 = st.columns(2)
scatter_df = df.copy()
scatter_df["Performance"] = scatter_df["performance_label"].map({0: "Low Performer", 1: "High Performer"})

fig_scatter = px.scatter(
    scatter_df,
    x="experience",
    y="salary",
    color="Performance",
    size="projects_handled",
    hover_name="department",
    hover_data={
        "training_hours": True,
        "satisfaction_level": True,
        "projects_handled": True,
        "experience": True,
        "salary": True,
        "Performance": True
    },
    title="Salary vs Experience Landscape",
    labels={
        "experience": "Experience (Years)",
        "salary": "Salary",
        "projects_handled": "Projects Handled"
    },
    opacity=0.78
)

fig_scatter.update_traces(
    marker=dict(
        sizemode="area",
        line=dict(width=1.4, color="rgba(255,255,255,0.35)")
    )
)

fig_scatter.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    title=dict(
        text="Salary vs Experience Landscape",
        x=0.03,
        xanchor="left",
        font=dict(size=22)
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(l=20, r=20, t=60, b=20),
    xaxis=dict(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.08)",
        zeroline=False
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.08)",
        zeroline=False
    )
)

fig_scatter.update_layout(template="plotly_dark")

training_summary = df.groupby("training_hours")["performance_score"].mean().reset_index()

fig_line = px.line(
    training_summary,
    x="training_hours",
    y="performance_score",
    title="Training Hours vs Average Performance Score",
    labels={"training_hours": "Training Hours", "performance_score": "Average Performance Score"}
)
fig_line.update_layout(template="plotly_dark")

with chart3:
    st.plotly_chart(fig_scatter, use_container_width=True)

with chart4:
    st.plotly_chart(fig_line, use_container_width=True)


st.markdown('<div class="section-title">Model Quality Metrics</div>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
m2.metric("Precision", f"{metrics['Precision']:.2%}")
m3.metric("Recall", f"{metrics['Recall']:.2%}")
m4.metric("Avg Confidence", f"{metrics['Average Confidence']:.2%}")


if predict_button:
    user_input = {
        "age": age,
        "experience": experience,
        "department": department,
        "salary": salary,
        "training_hours": training_hours,
        "satisfaction_level": satisfaction_level,
        "projects_handled": projects_handled,
        "overtime": overtime
    }

    processed_input = prepare_input_dataframe(user_input)
    processed_input = align_input_with_training_features(processed_input, training_features)

    prediction = model.predict(processed_input)[0]
    prediction_proba = model.predict_proba(processed_input)[0]
    confidence = max(prediction_proba)

    label = "High Performer" if prediction == 1 else "Low Performer"
    recommendation = recommendation_from_prediction(prediction)

    st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="prediction-box">
        <h3>{label}</h3>
        <p><strong>Confidence Score:</strong> {confidence:.2%}</p>
        <p><strong>HR Recommendation:</strong> {recommendation}</p>
    </div>
    """, unsafe_allow_html=True)


st.markdown('<div class="section-title">Employee Data Preview</div>', unsafe_allow_html=True)

preview_columns = [
    "employee_id", "age", "experience", "department", "salary",
    "training_hours", "satisfaction_level", "projects_handled",
    "overtime", "performance_label"
]

st.dataframe(df[preview_columns].head(20), use_container_width=True)