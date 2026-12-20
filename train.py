import json
import shutil
import tarfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from features import features, load_image

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts"
SEED = 42
LABELS = {"daisy": "Daisy", "roses": "Rose", "sunflowers": "Sunflower", "tulips": "Tulip"}


def main():
    OUTPUT.mkdir(exist_ok=True)
    sample_dir = OUTPUT / "samples"
    sample_dir.mkdir(exist_ok=True)
    vectors, crops, names, labels = [], [], [], []
    with tarfile.open(ROOT / "flower_photos.tgz", "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.suffix.lower() != ".jpg" or path.parent.name not in LABELS:
                continue
            with archive.extractfile(member) as stream:
                image = load_image(stream)
            w, h = image.size
            center = image.crop((w // 8, h // 8, w - w // 8, h - h // 8))
            vectors.append(features(image))
            crops.append(features(center))
            names.append(member.name)
            labels.append(LABELS[path.parent.name])
    order = np.argsort(names)
    x, y = np.asarray(vectors)[order], np.asarray(labels)[order]
    crops = np.asarray(crops)[order]
    names = np.asarray(names)[order]
    labels = sorted(LABELS.values())
    train, rest = train_test_split(np.arange(len(y)), test_size=.30, random_state=SEED, stratify=y)
    valid, test = train_test_split(rest, test_size=.50, random_state=SEED, stratify=y[rest])
    models = {
        "Decision tree": DecisionTreeClassifier(max_depth=18, min_samples_leaf=3, random_state=SEED),
        "Bagged trees": BaggingClassifier(
            estimator=DecisionTreeClassifier(min_samples_leaf=2),
            n_estimators=55, max_features=.8, n_jobs=2, random_state=SEED,
        ),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=130, random_state=SEED),
    }
    scores = {}
    for name, model in models.items():
        print(f"Training {name}", flush=True)
        model.fit(x[train], y[train])
        prediction = model.predict(x[test])
        scores[name] = {
            "validation_f1": f1_score(y[valid], model.predict(x[valid]), average="macro"),
            "test_f1": f1_score(y[test], prediction, average="macro"),
            "accuracy": accuracy_score(y[test], prediction),
            "classes": {
                label: metrics["f1-score"] for label, metrics in
                classification_report(y[test], prediction, labels=labels, output_dict=True).items()
                if label in labels
            },
        }
        print(name, scores[name], flush=True)
    winner = max(scores, key=lambda name: scores[name]["validation_f1"])
    model = models[winner]
    prediction = model.predict(x[test])
    cropped = model.predict(crops[test])
    samples = []
    selected = {}
    for label in labels:
        for i in test[y[test] == label][:2]:
            filename = Path(names[i]).name
            selected[names[i]] = sample_dir / filename
            samples.append({"file": filename, "label": label})
    with tarfile.open(ROOT / "flower_photos.tgz", "r|gz") as archive:
        for member in archive:
            target = selected.get(member.name)
            if member.name.endswith("/LICENSE.txt"):
                target = OUTPUT / "photo-credits.txt"
            if target:
                with archive.extractfile(member) as stream, target.open("wb") as file:
                    shutil.copyfileobj(stream, file)
    payload = {
        "winner": winner, "scores": scores, "labels": labels, "samples": samples,
        "feature_count": x.shape[1],
        "sizes": [len(train), len(valid), len(test)],
        "confusion": confusion_matrix(y[test], prediction, labels=labels).tolist(),
        "crop": {
            "changed": int(np.sum(cropped != prediction)),
            "accuracy": accuracy_score(y[test], cropped),
        },
    }
    joblib.dump(model, OUTPUT / "classifier.joblib", compress=3)
    (OUTPUT / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
