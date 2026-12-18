from pathlib import Path
import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "recipe_converter_model.joblib"


def load_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    return joblib.load(model_path)


def predict_recipe(payload: dict, artifact: dict | None = None, model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    if artifact is None:
        artifact = load_artifact(model_path)

    model = artifact["model"]
    threshold = float(artifact["threshold"])
    feature_cols = artifact["feature_cols"]
    num_cols = artifact["num_cols"]

    if not isinstance(payload, dict) or not payload:
        return {"status": "error", "message": "Пустой ввод: передайте словарь признаков."}

    row = {col: payload.get(col, np.nan) for col in feature_cols}
    df_row = pd.DataFrame([row])[feature_cols]

    for col in num_cols:
        raw_val = df_row.iloc[0][col]
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            df_row.loc[0, col] = np.nan
            continue
        num_val = pd.to_numeric(raw_val, errors="coerce")
        if pd.isna(num_val) and not (isinstance(raw_val, float) and np.isnan(raw_val)):
            return {"status": "error", "message": f"Некорректное число в поле '{col}'."}
        if pd.notna(num_val) and float(num_val) < 0:
            return {"status": "error", "message": f"Отрицательное значение в поле '{col}'."}
        df_row.loc[0, col] = float(num_val) if pd.notna(num_val) else np.nan

    try:
        prob = float(model.predict_proba(df_row)[0, 1])
        pred = int(prob >= threshold)
        label = "Простое (подходит новичку)" if pred == 1 else "Среднее/Сложное"
        return {
            "status": "ok",
            "pred": pred,
            "label": label,
            "prob": round(prob, 4),
            "threshold": round(threshold, 2),
        }
    except Exception as exc:
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
