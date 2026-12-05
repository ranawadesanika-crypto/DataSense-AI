
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix
)


def detect_anomalies(df):
    if df is None or df.empty:
        return {"error": "Please load a dataset first."}

    numeric_df = df.select_dtypes(include=np.number).copy()

    if numeric_df.shape[1] == 0:
        return {"error": "No numerical columns found for anomaly detection."}

    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)

    usable_columns = [
        col for col in numeric_df.columns
        if numeric_df[col].notna().any()
    ]

    numeric_df = numeric_df[usable_columns]

    if numeric_df.empty:
        return {"error": "No usable numerical data found."}

    imputer = SimpleImputer(strategy="median")
    values = imputer.fit_transform(numeric_df)

    model = IsolationForest(
        contamination="auto",
        random_state=42,
        n_estimators=150
    )

    predictions = model.fit_predict(values)

    result = df.copy()
    result["Anomaly_Status"] = np.where(
        predictions == -1,
        "Anomaly",
        "Normal"
    )

    anomaly_count = int((predictions == -1).sum())
    normal_count = int((predictions == 1).sum())

    return {
        "summary": {
            "Total Records": len(result),
            "Normal Records": normal_count,
            "Anomalies Detected": anomaly_count,
            "Anomaly Percentage": round(
                anomaly_count / len(result) * 100, 2
            )
        },
        "results": result,
        "anomalies": result[
            result["Anomaly_Status"] == "Anomaly"
        ].head(100)
    }


def train_supervised_model(df, target, task="classification"):
    if df is None or df.empty:
        return {"error": "Please load a dataset first."}

    if target not in df.columns:
        return {"error": "Selected target column was not found."}

    data = df.dropna(subset=[target]).copy()

    if len(data) < 10:
        return {"error": "At least 10 valid records are recommended."}

    X = data.drop(columns=[target])
    y = data[target]

    X = X.select_dtypes(include=np.number)
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.shape[1] == 0:
        return {"error": "No numerical feature columns are available."}

    valid_features = X.columns[X.notna().any()].tolist()
    X = X[valid_features]

    if X.empty:
        return {"error": "No usable feature data found."}

    if y.nunique() < 2:
        return {"error": "Target must contain at least two distinct values."}

    if task.lower() == "classification":
        if y.nunique() > 50:
            return {
                "error": "Classification target has too many unique values. "
                         "Choose a suitable categorical target."
            }

        if y.value_counts().min() < 2:
            return {
                "error": "Each target class needs at least two records."
            }

        model = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        )

        stratify = y if y.value_counts().min() >= 2 else None

    elif task.lower() == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X = X.loc[valid]
        y = y.loc[valid]

        if len(y) < 10:
            return {"error": "Not enough valid numerical target values."}

        model = RandomForestRegressor(
            n_estimators=150,
            random_state=42
        )

        stratify = None

    else:
        return {
            "error": "Task must be classification or regression."
        }

    if len(X) < 10:
        return {"error": "Not enough records for model training."}

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify
        )

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        if task.lower() == "classification":
            metrics = {
                "Accuracy": round(
                    accuracy_score(y_test, predictions), 4
                ),
                "Precision": round(
                    precision_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                ),
                "Recall": round(
                    recall_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                ),
                "F1 Score": round(
                    f1_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                )
            }

            matrix = confusion_matrix(
                y_test, predictions
            ).tolist()

        else:
            metrics = {
                "MAE": round(
                    mean_absolute_error(y_test, predictions), 4
                ),
                "RMSE": round(
                    np.sqrt(
                        mean_squared_error(y_test, predictions)
                    ), 4
                ),
                "R2 Score": round(
                    r2_score(y_test, predictions), 4
                )
            }

            matrix = None

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": pipeline.named_steps[
                "model"
            ].feature_importances_
        }).sort_values(
            "Importance", ascending=False
        ).reset_index(drop=True)

        return {
            "task": task.title(),
            "target": target,
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "metrics": metrics,
            "feature_importance": importance,
            "confusion_matrix": matrix
        }

    except Exception as error:
        return {"error": f"Model training failed: {error}"}
