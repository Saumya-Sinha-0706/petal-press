import io
import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL.Image import DecompressionBombError

from features import features, load_image

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
results = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
baseline = json.loads((ARTIFACTS / "baseline.json").read_text(encoding="utf-8"))
models = joblib.load(ARTIFACTS / "classifiers.joblib")
for model in models.values():
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1


@app.get("/")
@app.get("/specimens")
@app.get("/why-this-model")
def page():
    return render_template("index.html", results=results, baseline=baseline, page=request.path)


@app.get("/samples/<filename>")
def sample(filename):
    return send_from_directory(ARTIFACTS / "samples", filename)


@app.get("/photo-credits")
def credits():
    return send_from_directory(ARTIFACTS, "photo-credits.txt")


@app.get("/report")
def report():
    return send_from_directory(ROOT / "output" / "pdf", "Petal Press.pdf")


@app.errorhandler(413)
def upload_limit(_error):
    return jsonify(error="Choose an image smaller than 4 MB."), 413


@app.post("/api/predict")
def predict():
    upload = request.files.get("image")
    if upload is None:
        return jsonify(error="Choose a flower photo first."), 400
    try:
        image = load_image(io.BytesIO(upload.read()))
    except (OSError, ValueError, DecompressionBombError):
        return jsonify(error="Use a readable image under 24 megapixels."), 400
    vector = [features(image)]
    predictions = []
    for name, model in models.items():
        probabilities = model.predict_proba(vector)[0]
        ranking = sorted(zip(model.classes_, probabilities), key=lambda item: -item[1])
        predictions.append({
            "model": name,
            "accuracy": results["scores"][name]["accuracy"],
            "crop_accuracy": results["scores"][name]["crop_accuracy"],
            "ranking": [{"label": str(label), "score": float(score)} for label, score in ranking],
        })
    winner = results["winner"]
    best = next(prediction for prediction in predictions if prediction["model"] == winner)
    return jsonify(model=winner, ranking=best["ranking"], predictions=predictions)


