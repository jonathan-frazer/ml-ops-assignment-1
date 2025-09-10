import argparse
import os
from pathlib import Path
from typing import List

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml
import joblib


def load_params(params_path: str) -> dict:
	with open(params_path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def stream_read_features(
	csv_path: str,
	feature_cols: List[str],
	target_col: str,
	chunksize: int,
):
	reader = pd.read_csv(csv_path, chunksize=chunksize)
	for chunk in reader:
		# Select columns to minimize memory
		sub = chunk[feature_cols + [target_col]].dropna()
		y_chunk = sub[target_col]
		X_chunk = sub[feature_cols]
		yield X_chunk, y_chunk


def load_sample_for_schema(csv_path: str, n_rows: int, feature_cols: List[str], target_col: str):
	# Load small sample to infer dtypes and build preprocessing
	df = pd.read_csv(csv_path, nrows=n_rows)
	df = df[feature_cols + [target_col]].dropna()
	return df[feature_cols], df[target_col]


def build_pipeline(numeric_features: List[str], categorical_features: List[str]) -> Pipeline:
	numeric_transformer = Pipeline(
		steps=[("scaler", StandardScaler(with_mean=False))]
	)
	categorical_transformer = Pipeline(
		steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))]
	)
	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, numeric_features),
			("cat", categorical_transformer, categorical_features),
		]
	)
	model = ElasticNet(random_state=42)
	pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
	return pipeline


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--csv", required=True)
	parser.add_argument("--params", default="params.yaml")
	args = parser.parse_args()

	params = load_params(args.params)
	feature_cols: List[str] = params["features"]["input"]
	target_col: str = params["features"]["target"]
	chunksize: int = params["data"]["chunksize"]
	schema_rows: int = params["data"]["schema_rows"]
	test_size: float = params["train"]["test_size"]
	alpha: float = params["model"]["alpha"]
	l1_ratio: float = params["model"]["l1_ratio"]

	X_sample, y_sample = load_sample_for_schema(
		args.csv, schema_rows, feature_cols, target_col
	)
	numeric_features = [c for c in X_sample.columns if X_sample[c].dtype != "object"]
	categorical_features = [c for c in X_sample.columns if X_sample[c].dtype == "object"]

	pipeline = build_pipeline(numeric_features, categorical_features)
	# Set model hyperparameters
	(pipeline.named_steps["model"]).set_params(alpha=alpha, l1_ratio=l1_ratio)

	# Accumulate a manageable in-memory dataset by sampling chunks
	X_all: List[pd.DataFrame] = []
	y_all: List[pd.Series] = []
	row_cap = params["data"]["row_cap"]
	rows_accum = 0
	for X_chunk, y_chunk in stream_read_features(args.csv, feature_cols, target_col, chunksize):
		X_all.append(X_chunk)
		y_all.append(y_chunk)
		rows_accum += len(X_chunk)
		if rows_accum >= row_cap:
			break

	X = pd.concat(X_all, ignore_index=True)
	y = pd.concat(y_all, ignore_index=True)

	# Ensure categorical columns are strings for OneHotEncoder
	for col in categorical_features:
		if col in X.columns:
			X[col] = X[col].astype(str)

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=test_size, random_state=42
	)

	# Use a valid file URI on Windows
	mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
	mlflow.set_experiment("cpu_usage_prediction")
	with mlflow.start_run():
		mlflow.log_params(
			{
				"alpha": alpha,
				"l1_ratio": l1_ratio,
				"test_size": test_size,
				"numeric_features": ",".join(numeric_features),
				"categorical_features": ",".join(categorical_features),
			}
		)
		pipeline.fit(X_train, y_train)
		y_pred = pipeline.predict(X_test)
		mae = mean_absolute_error(y_test, y_pred)
		mse = mean_squared_error(y_test, y_pred)
		rmse = float(np.sqrt(mse))
		r2 = r2_score(y_test, y_pred)
		mlflow.log_metrics({"mae": mae, "mse": mse, "rmse": rmse, "r2": r2})
		mlflow.sklearn.log_model(pipeline, "model")
		os.makedirs("models", exist_ok=True)
		joblib.dump(pipeline, os.path.join("models", "model.joblib"))
		print({"mae": mae, "rmse": rmse, "r2": r2})


if __name__ == "__main__":
	main()


