import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "artifacts" / "results.json").read_text(encoding="utf-8"))
output = ROOT / "output" / "pdf"
output.mkdir(parents=True, exist_ok=True)
styles = getSampleStyleSheet()
styles["Title"].textColor = colors.HexColor("#304d3d")
styles["Title"].fontSize = 30
styles["Title"].leading = 36
styles["Title"].alignment = 0
styles["Normal"].leading = 15
styles["Heading2"].textColor = colors.HexColor("#304d3d")
story = []


def add(text, style="Normal"):
    story.append(Paragraph(text, styles[style]))


def table(rows, widths):
    result = Table(rows, colWidths=widths, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#304d3d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f5eddf"), colors.white]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([result, Spacer(1, 7)])


def percent(value):
    return f"{value:.1%}"


winner = data["winner"]
score = data["scores"][winner]
train, validation, test = data["sizes"]
add("Petal Press", "Title")
add("Classification report and Crop &amp; Recheck experiment", "Heading2")
add("Petal Press classifies a flower photo as daisy, rose, sunflower, or tulip. The website compares the original prediction with a prediction from a user-selected crop.")
add("Data and method", "Heading2")
add(f"The TensorFlow Flower Photos dataset supplies real labeled photographs. We used four categories and split them by class with seed 42 ({train:,} training, {validation:,} validation, {test:,} test). Models share 274 color and texture features, including HSV histograms, a low-resolution RGB grid, and edge percentiles. Only the training split was used to fit the models.")
add("Model comparison", "Heading2")
rows = [["Classifier", "Validation F1", "Test F1", "Test accuracy"]]
for name, metrics in data["scores"].items():
    rows.append([name, percent(metrics["validation_f1"]), percent(metrics["test_f1"]), percent(metrics["accuracy"])])
table(rows, [155, 98, 88, 98])
add("Model choice and suitability", "Heading2")
add(f"{winner} had the highest validation macro F1 ({percent(score['validation_f1'])}) and serves predictions in the website. Macro F1 weights all four classes equally. The single tree uses a depth limit, bagging averages 55 trees fit on bootstrap samples, and histogram gradient boosting fits trees sequentially. The test scores estimate performance on unseen photos from the same source.")
add("Crop &amp; Recheck", "Heading2")
add(f"On the same {test:,} test photos, a fixed center crop retaining roughly 75% of each dimension changed {data['crop']['changed']:,} labels. Accuracy was {percent(score['accuracy'])} with the full photos and {percent(data['crop']['accuracy'])} after cropping. A fixed center crop approximates the feature. In the website, visitors choose the crop themselves.")
add("Limits", "Heading2")
add("Scores are uncalibrated. The classifier always returns a supported flower, so photos of other species or photos with several flowers can produce misleading results.")
story.append(Spacer(1, 8))
add('<link href="https://www.tensorflow.org/tutorials/load_data/images" color="#304d3d">Source: TensorFlow Flower Photos dataset and photo credits</link>')
SimpleDocTemplate(
    str(output / "Petal Press.pdf"), title="Petal Press", author="Petal Press",
    topMargin=42, bottomMargin=42,
).build(story)
