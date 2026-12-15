import os, json, math, joblib
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd
from flask import Flask, request, render_template, send_file
import plotly

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8192
base = Path(__file__).parent
data = json.loads((base / "results/dashboard.json").read_text())
model = joblib.load(base / "models/best_model.joblib")
decisions = json.loads((base / "results/approval/dashboard.json").read_text())
approval_model = joblib.load(base / "models/approval.joblib")
pages = ["Overview", "Prediction", "Exploration", "Models", "Factors", "Methodology"]


@app.get("/plotly.js")
def plot():
    return send_file(Path(plotly.__file__).parent / "package_data/plotly.min.js")


@app.get("/")
@app.get("/<page>")
@app.get("/policy/<page>")
def dashboard(page="Overview"):
    if page not in pages:
        return "Page unavailable", 404
    policy = request.path.startswith("/policy/")
    return render_template(
        "main.html",
        d=data if policy else decisions,
        prefix="/policy" if policy else "",
        page=page,
        pages=pages,
        approval=not policy,
    )


@app.post("/api/predict")
@app.post("/api/approval")
def predict():
    return (
        score(decisions, approval_model)
        if request.path.endswith("approval")
        else score(data, model)
    )


def score(data, model):
    row = request.get_json(silent=True)
    if not isinstance(row, dict) or row.keys() != data["sample"].keys():
        return {"error": "Complete every field and remove extra keys."}, 400
    for k, (lo, hi) in data["limits"].items():
        if type(row[k]) not in (float, int) or not lo <= row[k] <= hi:
            return {"error": f"{k} must be between {lo} and {hi}."}, 400
    for k, options in data["options"].items():
        if row[k] not in options:
            return {"error": f"Unknown {k}."}, 400
    variants = [row] + [dict(row, **{k: v}) for k, v in data["reference"].items()]
    scores = model.predict_proba(pd.DataFrame(variants)[model.feature_names_in_])[:, 1]
    cut = data["rows"][data["best"]]["cut"]
    return dict(
        target=data["target"],
        score=float(scores[0]),
        cut=cut,
        flag=int(scores[0] >= cut),
        differences=dict(zip(data["reference"], scores[0] - scores[1:])),
    )


if __name__ == "__main__":
    app.run(port=5050)
