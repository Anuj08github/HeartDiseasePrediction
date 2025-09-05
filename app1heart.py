from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
from werkzeug.datastructures import ImmutableMultiDict

app = Flask(__name__)

# 15-feature order expected by the model (must match training)
FEATURES = [
    'Age','RestingBP','Cholesterol','FastingBS','MaxHR','Oldpeak',
    'Sex_M','ChestPainType_ATA','ChestPainType_NAP','ChestPainType_TA',
    'RestingECG_Normal','RestingECG_ST',
    'ExerciseAngina_Y','ST_Slope_Flat','ST_Slope_Up'
]

# Load model (Pipeline saved with joblib)
model = joblib.load("LG_heart_disease_model.pkl")

def build_feature_vector(form):
    # Numeric inputs (convert strings -> floats)
    age       = float(form.get("Age", 0))
    restingbp = float(form.get("RestingBP", 0))
    chol      = float(form.get("Cholesterol", 0))
    fastingbs = float(form.get("FastingBS", 0))
    maxhr     = float(form.get("MaxHR", 0))
    oldpeak   = float(form.get("Oldpeak", 0))

    # Sex (one-hot Sex_M)
    sex = form.get("Sex", "F").upper()
    sex_m = 1 if sex == "M" else 0

    # Chest pain type -> one-hot (ATA, NAP, TA); ASY baseline = all zeros
    cpt = form.get("ChestPainType", "ASY").upper()
    cpt_ata = 1 if cpt == "ATA" else 0
    cpt_nap = 1 if cpt == "NAP" else 0
    cpt_ta  = 1 if cpt == "TA" else 0

    # Resting ECG -> one-hot (Normal, ST), LVH baseline
    recg = form.get("RestingECG", "LVH").upper()
    recg_normal = 1 if recg == "NORMAL" else 0
    recg_st     = 1 if recg == "ST" else 0

    # Exercise angina
    ea = form.get("ExerciseAngina", "N").upper()
    ea_y = 1 if ea == "Y" else 0

    # ST Slope one-hot (Flat, Up); Down baseline
    slope = form.get("ST_Slope", "Down").capitalize()
    slope_flat = 1 if slope == "Flat" else 0
    slope_up   = 1 if slope == "Up" else 0

    vector = [
        age, restingbp, chol, fastingbs, maxhr, oldpeak,
        sex_m, cpt_ata, cpt_nap, cpt_ta,
        recg_normal, recg_st,
        ea_y, slope_flat, slope_up
    ]
    return np.array(vector, dtype=float).reshape(1, -1)

@app.route("/", methods=["GET"])
def home():
    # Renders the HTML form
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Build feature vector from form submission
        X = build_feature_vector(request.form)

        # Hard prediction (0 or 1)
        pred = int(model.predict(X)[0])

        # Probabilities for both classes: [P(class0), P(class1)]
        proba = model.predict_proba(X)[0].tolist()

        label = "Heart Disease" if pred == 1 else "No Heart Disease"

        # Render same page with result text filled in
        return render_template(
            "index.html",
            prediction_text=f"Prediction: {label}",
            probability_text=f"P(No Disease)={proba[0]:.2f}, P(Disease)={proba[1]:.2f}"
        )
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

# JSON API for programmatic use (Postman, fetch)
@app.route("/predict_json", methods=["POST"])
def predict_json():
    try:
        data = request.get_json(force=True)
        # you already give the final vector directly.
        if "features" in data:
            X = np.array(data["features"], dtype=float).reshape(1, -1)
        # [63, 120, 233, 1, 150, 2.3, 1, 1, 0, 0, 1, 0, 1, 1, 0]
        else:
            # Accept friendly JSON keys: {"Age":..., "Sex":"M", ...}
            X = build_feature_vector(ImmutableMultiDict(data))

        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0].tolist()

        return jsonify({
            "prediction": pred,
            "probability": {
                "class_0_no_disease": proba[0],
                "class_1_disease": proba[1]
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    # In production set host="0.0.0.0" and use a WSGI server
    app.run(debug=True)
