import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PINK = colors.HexColor("#F72C5B")
INK = colors.HexColor("#252329")
RULE = colors.HexColor("#dedbe0")

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "artifacts" / "results.json").read_text(encoding="utf-8"))
output = ROOT / "output" / "pdf"
output.mkdir(parents=True, exist_ok=True)
styles = getSampleStyleSheet()
styles["Title"].textColor = INK
styles["Title"].fontName = "Times-Roman"
styles["Title"].fontSize = 39
styles["Title"].leading = 43
styles["Title"].alignment = 0
styles["Normal"].leading = 15
styles["Normal"].textColor = INK
styles["Heading2"].textColor = INK
styles["Heading2"].fontName = "Times-Bold"
styles["Heading2"].fontSize = 15
story = []


def add(text, style="Normal"):
    story.append(Paragraph(text, styles[style]))


def table(rows, widths, winning_row):
    result = Table(rows, colWidths=widths, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, 0), 1.2, PINK),
        ("LINEBELOW", (0, 1), (-1, -1), .5, RULE),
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
add("Petal Press classifies a flower photo as daisy, dandelion, rose, sunflower, or tulip. The website compares all three classifiers on the full photo and a user-selected crop, with five held-out examples per flower in the gallery.")
add("Data and method", "Heading2")
add(f"We used all five classes from TensorFlow Flower Photos and applied a stratified split with seed 42 ({train:,} training, {validation:,} validation, {test:,} test). All three classifiers kept their original settings and received {data['feature_count']:,} features per photo. These combine 1,000 scores from frozen, ImageNet-pretrained MobileNetV2 with 274 color and texture measurements. We fit the flower classifiers on the training split.")
add("Model comparison", "Heading2")
rows = [["Classifier", "Validation F1", "Test F1", "Full accuracy", "Crop accuracy"]]
for name, metrics in data["scores"].items():
    rows.append([name, percent(metrics["validation_f1"]), percent(metrics["test_f1"]),
                 percent(metrics["accuracy"]), percent(metrics["crop_accuracy"])])
table(rows, [116, 80, 70, 87, 87], list(data["scores"]).index(winner) + 1)
add("Model choice and suitability", "Heading2")
add(f"{winner} had the highest validation macro F1 ({percent(score['validation_f1'])}) and supplies the featured prediction. Macro F1 gives all five classes equal weight. The comparison covers a depth-limited tree, an ensemble of 55 bootstrap trees, and histogram gradient boosting.")
add("Crop &amp; Recheck", "Heading2")
add(f"A fixed center crop retained roughly 75% of each dimension on the same {test:,} test photos. The winner changed {data['crop']['changed']:,} predictions after cropping. On the website, visitors choose the crop themselves.")
add("Limits", "Heading2")
add("The accuracy figures describe photos from this dataset. The gallery contains selected examples from the test split. Scores are uncalibrated, and the site always returns one of the five supported labels.")
story.append(Spacer(1, 8))
add('<u><link href="https://www.tensorflow.org/tutorials/load_data/images">TensorFlow Flower Photos</link></u> | <u><link href="https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet">ONNX Model Zoo MobileNetV2</link></u>')


def paper(canvas, document):
    width, height = document.pagesize
    canvas.saveState()
    canvas.setStrokeColor(PINK)
    canvas.setLineWidth(2)
    canvas.line(document.leftMargin + 6, height - 34, width - document.rightMargin - 6, height - 34)
    canvas.restoreState()


SimpleDocTemplate(
    str(output / "Petal Press.pdf"), title="Petal Press", author="Petal Press",
    topMargin=42, bottomMargin=42,
).build(story, onFirstPage=paper, onLaterPages=paper)
