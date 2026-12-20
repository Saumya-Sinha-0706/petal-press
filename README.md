# Petal Press

Petal Press identifies daisies, dandelions, roses, sunflowers, and tulips. Crop & Recheck compares all three classifiers on a whole photo and a user-selected region. The gallery includes five held-out photos per flower. The interface shows their benchmark accuracies and highlights the validation winner.

- [Live Petal Press website](https://petal-press-liard.vercel.app/)
- [Project report PDF](output/pdf/Petal%20Press.pdf)

## Run locally

Install Python 3.13 and run `python -m pip install -r requirements.txt`, then `python -m flask --app app run`. Open http://127.0.0.1:5000. The app serves the report at `/report` and the assessment at `/why-this-model`.

## Reproduce the model and report

Download the [TensorFlow flower photos archive](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) as `flower_photos.tgz` in the project directory. Run `python train.py` and then `python -m pip install reportlab` followed by `python report.py`. Training saves measured metrics, a fitted classifier, photo credits, and held-out samples under `artifacts/`. All three classifiers use frozen [ONNX Model Zoo MobileNetV2](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) scores alongside color and texture measurements.

## Deploy

Connect the GitHub repository to Render as a Blueprint using `render.yaml`. The checked-in classifier and results allow the service to start without training on the hosting server.
