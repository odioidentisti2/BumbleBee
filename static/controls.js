const runButton = document.getElementById("controlButton");
const nextButton = document.querySelector(".nav-next");
const fileInput = document.getElementById("control-input");
const gearButton = document.getElementById("parametersButton");
const regions = document.querySelectorAll(".controls, .nav-bar");
const setRunning = (running) => regions.forEach((el) => (el.inert = running));

let datasetInfo = null;
let csvHeaders = null;
let model = null;
const endpoint = `/api/${document.body.dataset.page}`;


function refreshControls() {
  const page = document.body.dataset.page;
  const ready = page === "train" ? Boolean(datasetInfo) : Boolean(datasetInfo && model);
  runButton.disabled = !ready;
  if (gearButton) gearButton.hidden = !ready;
  // nextButton.disabled = true;
}

// Ceheck if model from training page to test page
if (document.body.dataset.hasTrainedModel === "true") {
  model = { trained: true };
  refreshControls();
  refreshConsole({ dataset: datasetInfo, model });
}

document.addEventListener("dataset:selected", (event) => {
  datasetInfo = event.detail.dataset_info;
  csvHeaders = event.detail.csv_headers;
  window.ParametersModal?.setDatasetSize(event.detail.total_rows);
  refreshControls();
  refreshConsole({ dataset: datasetInfo, model });
});

gearButton?.addEventListener("click", () => window.ParametersModal?.open());

document.addEventListener("model:selected", (event) => {
  model = event.detail;
  refreshControls();
  refreshConsole({ dataset: datasetInfo, model });
});

// Extensions each page accepts; the train page only takes a dataset.
const ACCEPTED_BY_PAGE = { train: [".csv"], test: [".csv", ".pt"] };

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (!file) return;

  const name = file.name.toLowerCase();
  const accepted = ACCEPTED_BY_PAGE[document.body.dataset.page] || [".csv"];
  if (!accepted.some((ext) => name.endsWith(ext))) {
    fileInput.value = "";
    showError(`Unsupported file type "${file.name}": expected ${accepted.join(" or ")}.`);
    return;
  }

  if (!name.endsWith(".pt")) return;  // .csv datasets are handled by the CSV import modal

  fileInput.value = "";
  document.dispatchEvent(new CustomEvent("model:selected", {
    detail: { file_name: file.name },
  }));
});

runButton.addEventListener("click", async () => {
  if (!datasetInfo) return;
  runButton.disabled = true;

  setRunning(true);
  clearConsole();

  const body = {
    dataset_info: datasetInfo,
    csv_headers: csvHeaders,
    model_name: model?.trained ? "FROM TRAIN PAGE" : (model?.file_name ?? null),
  };
  if (document.body.dataset.page === "train")
    body.train_config = window.ParametersModal?.values();

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.detail || "Operation failed");
    }

    nextButton.disabled = false;
    // document.dispatchEvent(new CustomEvent("run:succeeded"));
  } catch (error) {
    console.error(error);
    showError(error.message);
    // document.dispatchEvent(new CustomEvent("run:failed", { detail: { error } }));
  } finally {
    setRunning(false);
  }
});