const runButton = document.getElementById("controlButton");
const nextButton = document.querySelector(".nav-next");
const fileInput = document.getElementById("control-input");
const gearButton = document.getElementById("parametersButton");
const regions = document.querySelectorAll(".controls, .nav-bar");
const setRunning = (running) => regions.forEach((el) => (el.inert = running));

// Datasets keyed by role: "training"/"validation" on the train page, "test" on the test page.
let datasets = {};
let model = null;
const endpoint = `/api/${document.body.dataset.page}`;


function refreshControls() {
  const page = document.body.dataset.page;
  const ready = page === "train"
    ? Boolean(datasets.training)
    : Boolean(datasets.test && model);
  runButton.disabled = !ready;
  if (gearButton) gearButton.hidden = !ready;
  // nextButton.disabled = true;
}

// Ceheck if model from training page to test page
if (document.body.dataset.hasTrainedModel === "true") {
  model = { trained: true };
  refreshControls();
  refreshConsole({ dataset: datasets.test, model });
}

document.addEventListener("dataset:selected", (event) => {
  const { dataset_role: role, dataset, total_rows } = event.detail;
  datasets[role] = dataset;
  if (role === "training") window.ParamsModal?.setDatasetSize(total_rows);
  if (role === "validation") window.ParamsModal?.setValidation(true);
  refreshControls();
  if (role !== "validation") refreshConsole({ dataset, model });
});

gearButton?.addEventListener("click", () => window.ParamsModal?.open());

document.addEventListener("model:selected", (event) => {
  model = event.detail;
  refreshControls();
  refreshConsole({ dataset: datasets.test, model });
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
  runButton.disabled = true;

  setRunning(true);
  clearConsole();

  const body = {
    model: model?.trained ? "FROM TRAIN PAGE" : (model?.file_name ?? null),
    trainingset: datasets.training ?? null,
    validationset: datasets.validation ?? null,
    testset: datasets.test ?? null,
  };
  if (document.body.dataset.page === "train")
    body.train_config = window.ParamsModal?.values();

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