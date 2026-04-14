from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def train_spam_model(csv_path: str | Path) -> tuple[Pipeline, dict[str, float], list[list[int]]]:
	# Some exported CSV files may contain malformed trailing lines.
	data = pd.read_csv(csv_path, on_bad_lines="skip")

	if "Category" not in data.columns or "Message" not in data.columns:
		raise ValueError(
			"Dataset must contain 'Category' and 'Message' columns."
		)

	# Keep only required columns and remove rows where either field is missing.
	data = data[["Category", "Message"]].dropna(subset=["Category", "Message"]).copy()

	# Normalize text fields and remove empty messages/categories.
	data["Category"] = data["Category"].astype(str).str.strip().str.lower()
	data["Message"] = data["Message"].astype(str).str.strip()
	data = data[(data["Category"] != "") & (data["Message"] != "")]

	if data.empty:
		raise ValueError("No valid rows left after cleaning NaN/empty values.")

	x = data["Message"]
	y = data["Category"].map({"ham": 0, "spam": 1})

	# Drop rows with unexpected categories after normalization.
	valid_rows = y.notna()
	x = x[valid_rows]
	y = y[valid_rows].astype(int)

	if x.empty:
		raise ValueError("No valid 'ham'/'spam' rows left after cleaning.")

	x_train, x_test, y_train, y_test = train_test_split(
		x,
		y,
		test_size=0.3,
		random_state=42,
		stratify=y,
	)

	model = Pipeline(
		[
			("vectorizer", CountVectorizer(binary=False)),
			("classifier", MultinomialNB()),
		]
	)

	model.fit(x_train, y_train)
	predictions = model.predict(x_test)

	metrics = {
		"accuracy": accuracy_score(y_test, predictions),
		"precision": precision_score(y_test, predictions, zero_division=0),
		"recall": recall_score(y_test, predictions, zero_division=0),
		"f1_score": f1_score(y_test, predictions, zero_division=0),
	}
	cm = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()

	return model, metrics, cm


def plot_confusion_matrix(cm: list[list[int]]) -> None:
	fig = go.Figure(
		data=go.Heatmap(
			z=cm,
			x=["Predicted ham", "Predicted spam"],
			y=["Actual ham", "Actual spam"],
			colorscale="Blues",
			text=cm,
			texttemplate="%{text}",
			textfont={"size": 16},
		)
	)
	fig.update_layout(
		title="Confusion Matrix",
		xaxis_title="Predicted Label",
		yaxis_title="True Label",
	)
	fig.show()


def predict_spam(model: Pipeline, email_text: str) -> str:
	prediction = model.predict([email_text])[0]
	return "spam" if prediction == 1 else "not spam"


if __name__ == "__main__":
	dataset_path = Path("data/email.csv")
	spam_model, test_metrics, confusion = train_spam_model(dataset_path)

	sample_email = "Congratulations! You won a free gift card. Click here now!"
	result = predict_spam(spam_model, sample_email)

	print(f"Model accuracy on test data: {test_metrics['accuracy']:.2%}")
	print(f"Precision: {test_metrics['precision']:.4f}")
	print(f"Recall: {test_metrics['recall']:.4f}")
	print(f"F1 score: {test_metrics['f1_score']:.4f}")
	print(f"Prediction for sample email: {result}")

	plot_confusion_matrix(confusion)
