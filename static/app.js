const photo = document.querySelector("#photo");
const canvas = document.querySelector("#image");
const context = canvas.getContext("2d");
const preview = document.querySelector("#preview");
const controls = document.querySelector("#controls");
const status = document.querySelector("#status");
const recheck = document.querySelector("#recheck");
const original = document.querySelector("#original");
const cropped = document.querySelector("#cropped");
const comparison = document.querySelector("#comparison");
const bestModel = document.querySelector("#best-model");
const accuracyNote = document.querySelector("#accuracy-note");
const modelRows = document.querySelector("#model-rows");
const sliders = ["left", "right", "top", "bottom"].map(id => document.getElementById(id));
const samples = JSON.parse(document.querySelector("#samples").textContent);
let bitmap, dragStart, revision = 0;
let originalResult, croppedResult, knownLabel;

function bounds() {
  const [a, b, c, d] = sliders.map(input => Number(input.value) / 100);
  return [Math.min(a, b), Math.max(a, b), Math.min(c, d), Math.max(c, d)];
}

function paint() {
  if (!bitmap) return;
  const [left, right, top, bottom] = bounds();
  const {width, height} = canvas;
  context.clearRect(0, 0, width, height);
  context.drawImage(bitmap, 0, 0, width, height);
  context.strokeStyle = "#fff9df";
  context.lineWidth = Math.max(width, height) / 160;
  context.setLineDash([8, 5]);
  context.strokeRect(left * width, top * height, (right - left) * width, (bottom - top) * height);
}

function point(event) {
  const rect = canvas.getBoundingClientRect();
  const clamp = value => Math.min(100, Math.max(0, Math.round(value * 100)));
  return [clamp((event.clientX - rect.left) / rect.width), clamp((event.clientY - rect.top) / rect.height)];
}

canvas.addEventListener("pointerdown", event => {
  dragStart = point(event);
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", event => {
  if (!dragStart) return;
  const [x, y] = point(event);
  [dragStart[0], x, dragStart[1], y].forEach((value, index) => sliders[index].value = value);
  paint();
});
for (const event of ["pointerup", "pointercancel"]) {
  canvas.addEventListener(event, () => dragStart = null);
}
sliders.forEach(slider => slider.addEventListener("input", paint));

function showResult(target, title, ranking, note = "") {
  const heading = document.createElement("h2");
  heading.textContent = title;
  const name = document.createElement("strong");
  name.textContent = ranking[0].label;
  const details = document.createElement("p");
  details.textContent = `Model score ${Math.round(ranking[0].score * 100)}%. Runner-up ${ranking[1].label}.`;
  const label = document.createElement("p");
  label.textContent = note;
  target.replaceChildren(heading, name, details, label);
}

function predictionCell(prediction) {
  const cell = document.createElement("td");
  if (!prediction) {
    cell.textContent = "Awaiting crop";
    return cell;
  }
  const {label, score} = prediction.ranking[0];
  cell.textContent = label;
  const detail = document.createElement("small");
  detail.textContent = `${(score * 100).toFixed(1)}% model score`;
  if (knownLabel) detail.textContent += label === knownLabel ? " · correct" : " · incorrect";
  cell.append(detail);
  return cell;
}

function showComparison() {
  const result = originalResult || croppedResult;
  bestModel.textContent = `Best overall: ${result.model}, selected by validation macro F1.`;
  const benchmark = "Test accuracy uses held-out full photos and fixed center crops. Model scores describe the individual predictions.";
  accuracyNote.textContent = knownLabel ? `Recorded label: ${knownLabel}. ${benchmark}` : benchmark;
  const before = new Map(originalResult?.predictions.map(item => [item.model, item]));
  const after = new Map(croppedResult?.predictions.map(item => [item.model, item]));
  modelRows.replaceChildren(...result.predictions.map(item => {
    const row = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = item.model;
    if (item.model === result.model) {
      row.className = "winner";
      const badge = document.createElement("small");
      badge.textContent = "Best overall";
      name.append(badge);
    }
    const accuracy = document.createElement("td");
    accuracy.textContent = `${(item.accuracy * 100).toFixed(1)}% / ${(item.crop_accuracy * 100).toFixed(1)}%`;
    const full = before.has(item.model) ? predictionCell(before.get(item.model)) : document.createElement("td");
    if (!before.has(item.model)) full.textContent = "Unavailable";
    row.append(name, accuracy, full, predictionCell(after.get(item.model)));
    return row;
  }));
  comparison.hidden = false;
}

async function classify(target, title, version, crop, note) {
  recheck.disabled = true;
  status.textContent = "Identifying the flower…";
  try {
    const source = bitmap;
    const [left, right, top, bottom] = crop;
    const width = Math.round((right - left) * source.width);
    const height = Math.round((bottom - top) * source.height);
    if (width < 10 || height < 10) throw new Error("Choose a larger crop.");
    const image = document.createElement("canvas");
    const scale = Math.min(1, 1024 / Math.max(width, height));
    image.width = Math.max(1, Math.round(width * scale));
    image.height = Math.max(1, Math.round(height * scale));
    image.getContext("2d").drawImage(source, left * source.width, top * source.height, width, height, 0, 0, image.width, image.height);
    const blob = await new Promise(resolve => image.toBlob(resolve, "image/jpeg", .92));
    const data = new FormData();
    data.append("image", blob, "flower.jpg");
    const response = await fetch("/api/predict", {method: "POST", body: data});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The model could not read this image.");
    if (version !== revision) return;
    showResult(target, title, result.ranking, note);
    if (target === cropped) {
      croppedResult = result;
      const thumbnail = document.createElement("img");
      thumbnail.className = "crop-result";
      thumbnail.alt = "Photo region sent to the model";
      thumbnail.src = image.toDataURL("image/jpeg", .85);
      target.querySelector("strong").before(thumbnail);
    } else {
      originalResult = result;
    }
    showComparison();
    status.textContent = "";
  } catch (error) {
    if (version === revision) status.textContent = error.message;
  } finally {
    if (version === revision) recheck.disabled = false;
  }
}

async function openPhoto(blob, sampleLabel, version) {
  const next = await createImageBitmap(blob);
  if (version !== revision) {
    next.close();
    return;
  }
  bitmap?.close();
  bitmap = next;
  knownLabel = sampleLabel;
  const scale = Math.min(1, 760 / Math.max(bitmap.width, bitmap.height));
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  [12, 88, 12, 88].forEach((value, index) => sliders[index].value = value);
  preview.hidden = controls.hidden = false;
  paint();
  await classify(original, "Original photo", version, [0, 1, 0, 1], sampleLabel ? `Dataset label: ${sampleLabel}` : "");
}

function start() {
  preview.hidden = controls.hidden = true;
  comparison.hidden = true;
  originalResult = croppedResult = knownLabel = undefined;
  original.innerHTML = "<h2>Original photo</h2><p>Loading photo…</p>";
  cropped.innerHTML = "<h2>Cropped photo</h2><p>Select the bloom and recheck it.</p>";
  status.textContent = "";
  return ++revision;
}

photo.addEventListener("change", async () => {
  const file = photo.files[0];
  if (!file) return;
  const version = start();
  try {
    if (file.size > 20 * 1024 * 1024) throw new Error("Choose a photo smaller than 20 MB.");
    await openPhoto(file, "", version);
  } catch (error) {
    if (version === revision) status.textContent = error.message;
  }
});
recheck.addEventListener("click", () => classify(cropped, "Cropped photo", revision, bounds()));

const specimen = samples.find(sample => sample.file === new URLSearchParams(location.search).get("specimen"));
if (specimen) {
  const version = start();
  fetch(`/samples/${encodeURIComponent(specimen.file)}`)
    .then(response => {
      if (!response.ok) throw new Error("The sample could not be loaded.");
      return response.blob();
    })
    .then(blob => openPhoto(blob, specimen.label, version))
    .catch(error => { if (version === revision) status.textContent = error.message; });
}
