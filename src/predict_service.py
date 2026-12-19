from pathlib import Path
import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "recipe_converter_model.joblib"

# База ингредиентов на base_servings из датасета
RECIPES_INGREDIENTS = {
    "Борщ": {"Свёкла (г)": 300, "Капуста (г)": 400, "Картофель (г)": 350, "Морковь (г)": 120, "Мясо (г)": 400, "Вода (мл)": 2000},
    "Пельмени": {"Мука (г)": 500, "Фарш (г)": 450, "Яйцо (шт)": 1, "Вода (мл)": 200, "Лук (г)": 100},
    "Оливье": {"Картофель (г)": 400, "Морковь (г)": 150, "Яйца (шт)": 4, "Колбаса (г)": 300, "Огурцы (г)": 200, "Горошек (г)": 200, "Майонез (г)": 150},
    "Блины": {"Молоко (мл)": 500, "Мука (г)": 250, "Яйца (шт)": 2, "Сахар (г)": 30, "Масло (мл)": 30},
    "Сырники": {"Творог (г)": 400, "Яйцо (шт)": 1, "Мука (г)": 60, "Сахар (г)": 40},
    "Омлет": {"Яйца (шт)": 3, "Молоко (мл)": 100, "Масло сливочное (г)": 15},
    "Салат Цезарь": {"Куриное филе (г)": 200, "Салат романо (г)": 100, "Помидоры черри (г)": 100, "Сыр пармезан (г)": 40, "Сухарики (г)": 50},
    "Суп куриный": {"Курица (г)": 350, "Картофель (г)": 300, "Морковь (г)": 100, "Вермишель (г)": 80, "Вода (мл)": 1800},
}


def load_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    return joblib.load(model_path)


def convert_portions(df: pd.DataFrame, recipe_name: str, target_servings_raw) -> dict:
    row = df[df["recipe_name"] == recipe_name]
    if row.empty:
        return {"status": "error", "message": f"Блюдо '{recipe_name}' не найдено в базе."}

    if target_servings_raw is None or (isinstance(target_servings_raw, str) and target_servings_raw.strip() == ""):
        return {"status": "error", "message": "Введите количество порций (поле пустое)."}

    target_servings = pd.to_numeric(target_servings_raw, errors="coerce")
    if pd.isna(target_servings):
        return {"status": "error", "message": "Количество порций должно быть числом."}
    if float(target_servings) <= 0:
        return {"status": "error", "message": "Количество порций должно быть больше 0."}

    base = float(row.iloc[0]["base_servings"])
    factor = float(target_servings) / base
    base_ing = RECIPES_INGREDIENTS.get(
        recipe_name,
        {"Ингредиенты (усл. ед. на базу)": float(row.iloc[0]["ingredients_count"])},
    )
    scaled = {k: round(v * factor, 1) for k, v in base_ing.items()}
    return {
        "status": "ok",
        "base_servings": base,
        "target_servings": float(target_servings),
        "factor": round(factor, 2),
        "ingredients": scaled,
        "recipe_row": row.iloc[0],
    }


def predict_recipe_complexity(artifact: dict, recipe_row: pd.Series, target_servings: float) -> dict:
    t_local = float(artifact["threshold"])
    cols = artifact["feature_cols"]
    df_row = pd.DataFrame([{
        "base_servings": float(target_servings),
        "prep_time_min": float(recipe_row["prep_time_min"]),
        "calories_per_serving": float(recipe_row["calories_per_serving"]),
        "ingredients_count": float(recipe_row["ingredients_count"]),
        "category": recipe_row["category"],
        "cuisine": recipe_row["cuisine"],
    }])[cols]
    prob = float(artifact["model"].predict_proba(df_row)[0, 1])
    pred = int(prob >= t_local)
    return {
        "pred": pred,
        "label": "Простое (подходит новичку)" if pred == 1 else "Среднее/Сложное",
        "prob": round(prob, 4),
        "threshold": round(t_local, 2),
    }


def run_converter(df: pd.DataFrame, artifact: dict, recipe_name: str, target_servings_raw) -> dict:
    conv = convert_portions(df, recipe_name, target_servings_raw)
    if conv["status"] == "error":
        return conv
    ml_res = predict_recipe_complexity(artifact, conv["recipe_row"], conv["target_servings"])
    return {
        "status": "ok",
        "recipe_name": recipe_name,
        "base_servings": conv["base_servings"],
        "target_servings": conv["target_servings"],
        "factor": conv["factor"],
        "ingredients": conv["ingredients"],
        "complexity": ml_res,
    }
