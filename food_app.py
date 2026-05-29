from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import re
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# ── Config ──────────────────────────────────────────────
IMG_SIZE = 224

CATEGORY_MAPPING = {
    'Bread': ['bread', 'toast'],
    'Dairy product': ['milk', 'cheese', 'butter'],
    'Dessert': ['cake', 'dessert', 'ice cream'],
    'Egg': ['egg', 'omelet'],
    'Fried food': ['fried rice', 'fries'],
    'Meat': ['chicken', 'meat', 'beef'],
    'Noodles-Pasta': ['pasta', 'noodles'],
    'Rice': ['rice'],
    'Seafood': ['fish', 'seafood'],
    'Soup': ['soup'],
    'Vegetable-Fruit': ['vegetable', 'fruit', 'salad']
}

# ── Load model ───────────────────────────────────────────
model = load_model('food_model.h5')
print("Model loaded successfully!")

# ── Load labels ──────────────────────────────────────────
with open('labels.txt', 'r') as f:
    class_names = [line.strip() for line in f.readlines()]
print(f"Classes: {class_names}")

# ── Load nutrition dataset ───────────────────────────────
nutrition_df = pd.read_csv('nutrition.csv')

# ── Helper functions ─────────────────────────────────────
def clean_numeric(column):
    return column.astype(str).str.replace(r'[^0-9.]', '', regex=True).astype(float)

def get_nutrition(food_category):
    keywords = CATEGORY_MAPPING.get(food_category, [])
    matched_rows = []

    for keyword in keywords:
        matches = nutrition_df[
            nutrition_df['name'].astype(str).str.contains(keyword, case=False, na=False)
        ]
        if not matches.empty:
            matched_rows.append(matches)

    if len(matched_rows) == 0:
        return {'calories': 'Not Found', 'protein': 'Not Found', 'fat': 'Not Found', 'carbs': 'Not Found'}

    final_df = pd.concat(matched_rows)

    final_df['calories'] = clean_numeric(final_df['calories'])
    if 'protein' in final_df.columns:
        final_df['protein'] = clean_numeric(final_df['protein'])
    if 'total_fat' in final_df.columns:
        final_df['total_fat'] = clean_numeric(final_df['total_fat'])
    if 'carbohydrate' in final_df.columns:
        final_df['carbohydrate'] = clean_numeric(final_df['carbohydrate'])

    calories = round(float(final_df['calories'].iloc[0]), 2)
    protein = round(final_df['protein'].mean(), 2) if 'protein' in final_df.columns else 0
    fat = round(final_df['total_fat'].mean(), 2) if 'total_fat' in final_df.columns else 0
    carbs = round(final_df['carbohydrate'].mean(), 2) if 'carbohydrate' in final_df.columns else 0

    return {'calories': calories, 'protein': protein, 'fat': fat, 'carbs': carbs}

# ── Routes ───────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/analyse")
def analyse():
    return render_template("analyse.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Save temp file
    temp_path = "temp_upload.jpg"
    file.save(temp_path)

    try:
        img = image.load_img(temp_path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array)
        predicted_index = np.argmax(prediction)
        predicted_class = class_names[predicted_index]
        confidence = round(float(np.max(prediction)) * 100, 2)

        nutrition = get_nutrition(predicted_class)

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return jsonify({
        "predicted_class": predicted_class,
        "confidence": confidence,
        "nutrition": nutrition
    })

if __name__ == "__main__":
    app.run(debug=True)
