import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PAPER = colors.HexColor("#fff9f5")
CARD = colors.HexColor("#fffdf9")
PLUM = colors.HexColor("#532c47")
LEAF = colors.HexColor("#355444")
PETAL = colors.HexColor("#f6e5ec")
SAGE = colors.HexColor("#e8f0e5")
INK = colors.HexColor("#382b38")

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "artifacts" / "results.json").read_text(encoding="utf-8"))
baseline = json.loads((ROOT / "artifacts" / "baseline.json").read_text(encoding="utf-8"))
output = ROOT / "output" / "pdf"
output.mkdir(parents=True, exist_ok=True)
styles = getSampleStyleSheet()
styles["Title"].textColor = PLUM
styles["Title"].fontName = "Times-Roman"
styles["Title"].fontSize = 39
styles["Title"].leading = 43
styles["Title"].alignment = 0
styles["Normal"].leading = 15
styles["Normal"].textColor = INK
styles["Heading2"].textColor = LEAF
styles["Heading2"].fontName = "Times-Bold"
styles["Heading2"].fontSize = 15
story = []


def add(text, style="Normal"):
    story.append(Paragraph(text, styles[style]))


def table(rows, widths, winning_row):
    result = Table(rows, colWidths=widths, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PETAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), PLUM),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [CARD, PAPER]),
        ("BACKGROUND", (0, winning_row), (-1, winning_row), SAGE),
        ("FONTNAME", (0, winning_row), (-1, winning_row), "Helvetica-Bold"),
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
add("Petal Press classifies a flower photo as daisy, rose, sunflower, or tulip. The website compares all three classifiers on the full photo and a user-selected crop, and highlights the validation winner.")
add("Data and method", "Heading2")
add(f"We retained the original stratified split of TensorFlow Flower Photos ({train:,} training, {validation:,} validation, {test:,} test) and the original tree settings. All three models received {data['feature_count']:,} features per photo. These combine 1,000 raw scores from frozen, ImageNet-pretrained MobileNetV2 with the original 274 color and texture measurements. Only the training split was used to fit the flower classifiers.")
add("Model comparison", "Heading2")
rows = [["Classifier", "Validation F1", "Test F1", "Old accuracy", "New accuracy"]]
for name, metrics in data["scores"].items():
    rows.append([name, percent(metrics["validation_f1"]), percent(metrics["test_f1"]),
                 percent(baseline[name]["accuracy"]), percent(metrics["accuracy"])])
table(rows, [116, 80, 70, 87, 87], list(data["scores"]).index(winner) + 1)
add("Model choice and suitability", "Heading2")
add(f"{winner} had the highest updated validation macro F1 ({percent(score['validation_f1'])}) and supplies the featured prediction. Macro F1 gives all four flower classes equal weight. The comparison covers a depth-limited tree, an ensemble of 55 bootstrap trees, and histogram gradient boosting. Accuracy columns use the same test photos, allowing a direct comparison with the original project.")
add("Crop &amp; Recheck", "Heading2")
crop_scores = ", ".join(f"{name.lower()} {percent(row['crop_accuracy'])}" for name, row in data["scores"].items())
add(f"A fixed center crop retained roughly 75% of each dimension on the same {test:,} test photos. Cropped accuracy was {crop_scores}. The winner changed {data['crop']['changed']:,} predictions after cropping. On the website, visitors choose the crop themselves.")
add("Limits", "Heading2")
add("This update reuses a previously evaluated test split. A fresh photo collection would provide an independent check of the improvement. Scores are uncalibrated, and the site always returns one of the four supported labels.")
story.append(Spacer(1, 8))
add('<link href="https://www.tensorflow.org/tutorials/load_data/images" color="#355444">TensorFlow Flower Photos</link> | <link href="https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet" color="#355444">ONNX Model Zoo MobileNetV2</link>')


def paper(canvas, document):
    width, height = document.pagesize
    canvas.saveState()
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, width, height, fill=1, stroke=0)
    canvas.setFillColor(PETAL)
    canvas.rect(0, height - 12, width, 12, fill=1, stroke=0)
    canvas.setFillColor(SAGE)
    canvas.rect(0, 0, width, 12, fill=1, stroke=0)
    canvas.restoreState()


SimpleDocTemplate(
    str(output / "Petal Press.pdf"), title="Petal Press", author="Petal Press",
    topMargin=42, bottomMargin=42,
).build(story, onFirstPage=paper, onLaterPages=paper)
