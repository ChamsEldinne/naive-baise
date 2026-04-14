from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def train_student_model(csv_path: str | Path) -> tuple[GaussianNB, list[str], dict[str, float], list[list[int]]]:
	# Skip malformed rows and keep a robust ingestion path.
	data = pd.read_csv(csv_path, on_bad_lines="skip")

	if "pass_fail" not in data.columns:
		raise ValueError("Dataset must contain a 'pass_fail' column.")

	data = data.copy()
	data["pass_fail"] = data["pass_fail"].astype(str).str.strip().str.lower()
	data["pass_fail"] = data["pass_fail"].replace({"passed": "pass", "failed": "fail"})

	# Keep only rows with valid binary labels.
	data = data[data["pass_fail"].isin(["pass", "fail"])].copy()

	# Drop rows with missing target or missing feature values.
	feature_cols = [col for col in data.columns if col != "pass_fail"]
	data = data.dropna(subset=feature_cols + ["pass_fail"])

	if data.empty:
		raise ValueError("No valid rows left after cleaning NaN/invalid labels.")

	x_raw = data[feature_cols].copy()
	y = data["pass_fail"].map({"fail": 0, "pass": 1}).astype(int)

	# GaussianNB requires numeric features; encode categoricals with one-hot columns.
	x = pd.get_dummies(x_raw, drop_first=False, dtype=float)

	x_train, x_test, y_train, y_test = train_test_split(
		x,
		y,
		test_size=0.3,
		random_state=42,
		stratify=y,
	)

	model = GaussianNB()
	model.fit(x_train, y_train)
	predictions = model.predict(x_test)

	metrics = {
		"accuracy": accuracy_score(y_test, predictions),
		"precision": precision_score(y_test, predictions, zero_division=0),
		"recall": recall_score(y_test, predictions, zero_division=0),
		"f1_score": f1_score(y_test, predictions, zero_division=0),
	}
	cm = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()

	return model, x.columns.tolist(), metrics, cm


def predict_student_result(model: GaussianNB, feature_names: list[str], student_data: dict) -> str:
	student_df = pd.DataFrame([student_data])
	student_encoded = pd.get_dummies(student_df, drop_first=False, dtype=float)
	student_encoded = student_encoded.reindex(columns=feature_names, fill_value=0.0)

	prediction = model.predict(student_encoded)[0]
	return "pass" if prediction == 1 else "fail"


def plot_confusion_matrix(cm: list[list[int]]) -> None:
	fig = go.Figure(
		data=go.Heatmap(
			z=cm,
			x=["Predicted fail", "Predicted pass"],
			y=["Actual fail", "Actual pass"],
			colorscale="Blues",
			text=cm,
			texttemplate="%{text}",
			textfont={"size": 16},
		)
	)
	fig.update_layout(
		title="Student Pass/Fail Confusion Matrix",
		xaxis_title="Predicted Label",
		yaxis_title="True Label",
	)
	fig.show()


if __name__ == "__main__":
	dataset_path = Path("data/student_data.csv")
	student_model, model_features, test_metrics, confusion = train_student_model(dataset_path)

	sample_student = {
		"gender": "Female",
		"age": 17,
		"parental_education_level": 4,
		"family_income": 50000,
		"daily_study_hours": 3.8,
		"attendance_rate": 0.90,
		"sleep_hours": 8.0,
		"stress_level": 4,
		"motivation_score": 60,
		"private_tutoring": True,
		"internet_quality": 3,
		"math_score": 70,
		"reading_score": 68,
		"writing_score": 72,
	}

	result = predict_student_result(student_model, model_features, sample_student)

	print(f"Model accuracy on test data: {test_metrics['accuracy']:.2%}")
	print(f"Precision: {test_metrics['precision']:.4f}")
	print(f"Recall: {test_metrics['recall']:.4f}")
	print(f"F1 score: {test_metrics['f1_score']:.4f}")
	print(f"Prediction for sample student: {result}")

	plot_confusion_matrix(confusion)
