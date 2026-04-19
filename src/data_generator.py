import os
import numpy as np
import pandas as pd


def generate_employee_data(num_samples=500):
    np.random.seed(42)

    employee_ids = np.arange(1, num_samples + 1)
    ages = np.random.randint(22, 60, num_samples)
    experience = np.random.randint(0, 21, num_samples)
    departments = np.random.choice(
        ["HR", "IT", "Sales", "Finance", "Operations"],
        num_samples
    )
    salary = np.random.randint(25000, 150001, num_samples)
    training_hours = np.random.randint(5, 101, num_samples)
    satisfaction_level = np.round(np.random.uniform(1.0, 5.0, num_samples), 2)
    projects_handled = np.random.randint(1, 11, num_samples)
    overtime = np.random.choice(["Yes", "No"], num_samples, p=[0.35, 0.65])

    department_bonus = {
        "HR": 2,
        "IT": 6,
        "Sales": 4,
        "Finance": 5,
        "Operations": 3
    }

    overtime_penalty = np.array([6 if value == "Yes" else 0 for value in overtime])
    dept_score = np.array([department_bonus[dept] for dept in departments])

    performance_score = (
        0.35 * experience
        + 0.08 * training_hours
        + 3.5 * satisfaction_level
        + 1.5 * projects_handled
        + dept_score
        - overtime_penalty
        + (salary / 100000) * 5
        + np.random.normal(0, 2.5, num_samples)
    )

    performance_label = np.where(performance_score >= 22, 1, 0)

    df = pd.DataFrame({
        "employee_id": employee_ids,
        "age": ages,
        "experience": experience,
        "department": departments,
        "salary": salary,
        "training_hours": training_hours,
        "satisfaction_level": satisfaction_level,
        "projects_handled": projects_handled,
        "overtime": overtime,
        "performance_score": np.round(performance_score, 2),
        "performance_label": performance_label
    })

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_employee_data(num_samples=500)
    df.to_csv("data/employee_data.csv", index=False)
    print("Synthetic employee dataset created successfully at data/employee_data.csv")
    print(df.head())