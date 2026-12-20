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
LABELS = {
    "daisy": "Daisy", "dandelion": "Dandelion", "roses": "Rose",
    "sunflowers": "Sunflower", "tulips": "Tulip",
}


def center_crop(image):
    width, height = image.size
    return image.crop((width // 8, height // 8, width - width // 8, height - height // 8))


def split_indices(labels):
    train, rest = train_test_split(
        np.arange(len(labels)), test_size=.30, random_state=SEED, stratify=labels,
    )
    valid, test = train_test_split(rest, test_size=.50, random_state=SEED, stratify=labels[rest])
    return train, valid, test


def write_gallery(test_names):
    manifest = json.loads((OUTPUT / "gallery.json").read_text(encoding="utf-8"))
    samples = []
    selected = {}
    sample_dir = OUTPUT / "samples"
    sample_dir.mkdir(exist_ok=True)
    for label, files in manifest.items():
        if len(files) != 5 or len(set(files)) != 5 or any(
            name not in test_names or LABELS.get(Path(name).parent.name) != label for name in files
        ):
            raise ValueError(f"Expected five distinct held-out photos for {label}.")
        for name in files:
            filename = Path(name).name
            selected[name] = sample_dir / filename
            samples.append({"file": filename, "label": label})
    if set(manifest) != set(LABELS.values()):
        raise ValueError("The gallery must cover all flower classes.")
    with tarfile.open(ROOT / "flower_photos.tgz", "r|gz") as archive:
        for member in archive:
            target = selected.get(member.name)
            if member.name.endswith("/LICENSE.txt"):
                target = OUTPUT / "photo-credits.txt"
            if target:
                with archive.extractfile(member) as stream, target.open("wb") as file:
                    shutil.copyfileobj(stream, file)
    return samples


def main():
    OUTPUT.mkdir(exist_ok=True)
    vectors, names, labels = [], [], []
    with tarfile.open(ROOT / "flower_photos.tgz", "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.suffix.lower() != ".jpg" or path.parent.name not in LABELS:
                continue
            with archive.extractfile(member) as stream:
                image = load_image(stream)
            vectors.append(features(image))
            names.append(member.name)
            labels.append(LABELS[path.parent.name])
    order = np.argsort(names)
    x, y = np.asarray(vectors)[order], np.asarray(labels)[order]
    names = np.asarray(names)[order]
    labels = sorted(LABELS.values())
    train, valid, test = split_indices(y)
    test_names = set(names[test])
    crops = {}
    with tarfile.open(ROOT / "flower_photos.tgz", "r|gz") as archive:
        for member in archive:
            if member.name in test_names:
                with archive.extractfile(member) as stream:
                    crops[member.name] = features(center_crop(load_image(stream)))
    test_crops = np.asarray([crops[name] for name in names[test]])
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
            "crop_accuracy": accuracy_score(y[test], model.predict(test_crops)),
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
    cropped = model.predict(test_crops)
    samples = write_gallery(test_names)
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
    joblib.dump(models, OUTPUT / "classifiers.joblib", compress=3)
    (OUTPUT / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
