"""
app.py  —  Placement Eligibility Predictor  |  Flask Backend
Run: python app.py
"""
from flask import Flask, request, jsonify, render_template
import joblib, json, numpy as np, os

app = Flask(__name__, template_folder="templates", static_folder="static")

BASE = os.path.dirname(os.path.abspath(__file__))
lr     = joblib.load(os.path.join(BASE, "model/logistic_model.pkl"))
dt     = joblib.load(os.path.join(BASE, "model/decision_tree_model.pkl"))
scaler = joblib.load(os.path.join(BASE, "model/scaler.pkl"))
with open(os.path.join(BASE, "model/metadata.json")) as f:
    META = json.load(f)

THRESHOLDS = {"eligible": 0.65, "borderline_low": 0.40}

def classify(prob):
    if prob >= THRESHOLDS["eligible"]:          return "Eligible"
    elif prob >= THRESHOLDS["borderline_low"]:  return "Borderline"
    else:                                        return "Not Eligible"

def template_meta():
    """Return the meta dict shaped exactly as the Jinja2 templates expect."""
    return {
        "dataset_size":              META["dataset_size"],
        "placement_rate":            META["placement_rate"],
        "logistic_metrics":          META["logistic_metrics"],
        "decision_tree_metrics":     META["decision_tree_metrics"],
    }

@app.route("/")
def index():
    return render_template("index.html", meta=template_meta())

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", meta=META)

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    algo = data.get("algorithm", "logistic")
    try:
        X = np.array([[
            float(data["cgpa"]),
            float(data["aptitude_score"]),
            float(data["communication"]),
            float(data["programming"]),
            float(data["projects"]),
            float(data["internships"]),
        ]])
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    if algo == "logistic":
        X_input, model = scaler.transform(X), lr
    else:
        X_input, model = X, dt

    prob    = float(model.predict_proba(X_input)[0][1])
    verdict = classify(prob)

    vals   = X[0]
    norms  = [vals[0]/10, vals[1]/100, vals[2]/10, vals[3]/10,
              min(vals[4]/10, 1), min(vals[5]/2, 1)]
    labels = ["CGPA","Aptitude","Communication","Programming","Projects","Internships"]
    contribs = sorted(
        [{"feature": labels[i], "value": round(float(vals[i]),2),
          "normalized": round(norms[i],2)} for i in range(len(labels))],
        key=lambda x: -x["normalized"]
    )
    return jsonify({
        "verdict":       verdict,
        "probability":   round(prob * 100, 1),
        "algorithm":     "Logistic Regression" if algo=="logistic" else "Decision Tree",
        "contributions": contribs,
    })

@app.route("/api/metrics")
def metrics():
    """Return the full metadata — exactly what app.js loadMetrics() expects."""
    return jsonify(META)

@app.route("/api/batch", methods=["POST"])
def batch_predict():
    records = request.get_json(force=True)
    results = []
    for rec in records:
        try:
            X    = np.array([[rec["cgpa"], rec["aptitude_score"], rec["communication"],
                               rec["programming"], rec["projects"], rec["internships"]]])
            prob = float(lr.predict_proba(scaler.transform(X))[0][1])
            results.append({"name": rec.get("name","Student"),
                            "probability": round(prob*100,1),
                            "verdict":     classify(prob)})
        except (KeyError, ValueError) as e:
            results.append({"name": rec.get("name","Student"), "error": str(e)})
    return jsonify(results)

if __name__ == "__main__":
    lrA = META['logistic_metrics']['accuracy']
    dtA = META['decision_tree_metrics']['accuracy']
    print(f"Models loaded — LR: {lrA}%  DT: {dtA}%")
    app.run(debug=True, port=5000)
