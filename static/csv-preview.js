// =========================
// CSV parsing helpers
// =========================

function parseCsvLine(line) {
  const out = [];
  let cur = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];

    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }

    if (ch === "," && !inQuotes) {
      out.push(cur);
      cur = "";
      continue;
    }

    cur += ch;
  }

  out.push(cur);
  return out.map((value) => value.trim());
}

function parseCsvPreview(text, maxRows) {
  const lines = text
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);

  if (!lines.length) {
    return { headers: [], rows: [] };
  }

  const headers = parseCsvLine(lines[0]);
  const rows = [];

  for (let i = 1; i < lines.length && rows.length < maxRows; i += 1) {
    const raw = parseCsvLine(lines[i]);
    rows.push(headers.map((_, idx) => (typeof raw[idx] === "string" ? raw[idx] : "")));
  }

  return { headers, rows };
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// =========================
// Modal shell
// =========================

const isTrainPage = document.body.dataset.page === "train";

function buildModal() {
  const template = document.getElementById("csv-preview-template");
  if (!template) {
    return null;
  }

  const overlay = document.createElement("div");
  overlay.className = "csv-modal-overlay";
  overlay.innerHTML = template.innerHTML;

  document.body.appendChild(overlay);
  return overlay;
}

// =========================
// CSV preview modal
//
// Blocks inside initCsvPreviewModal():
//   - State                 loaded CSV, wizard step, task and tox map
//   - Open / close          modal visibility
//   - Column wizard         SMILES -> TARGET -> CAS steps + back button
//   - Task selector         binary vs regression radios
//   - Tox map               0/1 assignment for binary targets
//   - Rendering + reset     table rendering and state resets
//   - Event wiring          confirm, keyboard, overlay dismissal
//   - File input            reading the chosen .csv
// =========================

function initCsvPreviewModal() {
  if (!document.querySelector(".controls")) {
    return;
  }

  const overlay = buildModal();
  if (!overlay) {
    return;
  }

  const titleNode = overlay.querySelector(".csv-modal-title");
  const thead = overlay.querySelector(".csv-preview-table thead");
  const tbody = overlay.querySelector(".csv-preview-table tbody");
  const backBtn = overlay.querySelector(".csv-modal-back");
  const confirmBtn = overlay.querySelector(".csv-modal-confirm");
  const taskPanel = overlay.querySelector(".task-panel");
  const taskInputs = Array.from(overlay.querySelectorAll('input[name="prediction-task"]'));
  const toxMap = overlay.querySelector(".tox-map");
  const toxMapZero = overlay.querySelector(".tox-map-zero");
  const toxMapOne = overlay.querySelector(".tox-map-one");
  const toxMapToggle = overlay.querySelector(".tox-map-toggle");
  const stepNodes = {
    smiles: overlay.querySelector('[data-step-name="smiles"]'),
    target: overlay.querySelector('[data-step-name="target"]'),
    cas: overlay.querySelector('[data-step-name="cas"]'),
    task: overlay.querySelector('[data-step-name="task"]'),
  };

  // =========================
  // State
  // =========================

  const state = {
    // loaded CSV
    file: null,
    headers: [],
    rows: [],
    // column wizard
    activeStep: 0,
    selections: {
      smiles: -1,
      target: -1,
      cas: -1,
    },
    // task selector + tox map
    task: null,
    toxClasses: null,
    toxSwapped: false,
  };

  // =========================
  // Open / close
  // =========================

  function openModal() {
    overlay.classList.add("is-open");
  }

  function closeModal() {
    overlay.classList.remove("is-open");
  }

  // =========================
  // Column wizard
  // =========================

  const COLUMN_STEPS = ["smiles", "target", "cas"];

  function headerFor(stepName) {
    const idx = state.selections[stepName];
    return idx >= 0 ? state.headers[idx] : null;
  }

  function activeStepName() {
    return COLUMN_STEPS[state.activeStep];
  }

  function isHeaderSelected(idx) {
    return COLUMN_STEPS.some((name) => state.selections[name] === idx);
  }

  function setStepState(stepName, complete, active) {
    const node = stepNodes[stepName];
    node.classList.toggle("is-complete", complete);
    node.classList.toggle("is-active", active);
    node.classList.toggle("is-inactive", !complete && !active);
    const valueNode = node.querySelector(".csv-selection-value");
    if (valueNode) {
      valueNode.textContent = headerFor(stepName) ?? "";
    }
  }

  function updateSteps() {
    COLUMN_STEPS.forEach((name, idx) => {
      setStepState(name, idx < state.activeStep, idx === state.activeStep);
    });
    // The task selector is the final step, and only exists on the train page.
    setStepState("task", false, isTrainPage && state.activeStep === 2);
  }

  function isTargetSkippable() {
    // Test page: the target column is optional (blind predictions).
    return !isTrainPage && state.activeStep === 1 && state.selections.smiles >= 0;
  }

  function updateButtons() {
    backBtn.disabled = state.activeStep === 0;
    confirmBtn.disabled = (state.activeStep !== 2 && !isTargetSkippable())
      || (isTrainPage && !state.task);
  }

  // =========================
  // Task selector
  // =========================

  function updateTaskControls() {
    const isActive = isTrainPage && state.activeStep === 2;

    taskPanel.classList.toggle("is-active", isActive);
    taskPanel.classList.toggle("is-inactive", isTrainPage && !isActive);
    taskPanel.classList.toggle("is-hidden", !isTrainPage);

    taskInputs.forEach((input) => {
      input.disabled = !isActive;
      input.checked = input.value === state.task;
    });

    const show = isActive && state.task === "binary_classification" && Boolean(state.toxClasses);
    toxMap.classList.toggle("is-visible", show);
    toxMap.classList.toggle("is-inactive", !show);
    toxMapToggle.disabled = !show;

    if (show) {
      renderToxMap();
    }
  }

  // =========================
  // Tox map
  // =========================

  // First two distinct labels of the target column, in order of appearance.
  function findToxClasses(targetIndex) {
    const labels = new Set();
    for (const row of state.rows) {
      const label = String(row[targetIndex] ?? "").trim();
      if (label) {
        labels.add(label);
      }
      if (labels.size === 2) {
        break;
      }
    }
    return labels.size === 2 ? [...labels] : null;
  }

  function classForBit(bit) {
    const [classA, classB] = state.toxClasses;
    if (bit === 0) {
      return state.toxSwapped ? classB : classA;
    }
    return state.toxSwapped ? classA : classB;
  }

  // Fills the label next to each digit and mirrors the bar.
  function renderToxMap() {
    toxMapZero.textContent = classForBit(0);
    toxMapOne.textContent = classForBit(1);
    toxMapToggle.checked = state.toxSwapped;
    toxMap.classList.toggle("is-mirrored", state.toxSwapped);
  }

  function currentToxMap() {
    if (!state.toxClasses) {
      return null;
    }
    return { [classForBit(0)]: -1, [classForBit(1)]: 1 };
  }

  // =========================
  // Rendering + reset
  // =========================

  function renderTable() {
    const headerHtml = state.headers
      .map((header, idx) => {
        const selectedClass = isHeaderSelected(idx) ? "is-selected" : "";
        const lockedAttr = isHeaderSelected(idx) ? ' data-locked="true"' : "";
        return `<th class="${selectedClass}" data-col-index="${idx}"${lockedAttr}>${escapeHtml(header)}</th>`;
      })
      .join("");

    thead.innerHTML = `<tr>${headerHtml}</tr>`;
    tbody.innerHTML = state.rows
      .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
      .join("");

    updateSteps();
    updateTaskControls();
    updateButtons();
  }

  function resetState() {
    state.file = null;
    state.headers = [];
    state.rows = [];
    state.activeStep = 0;
    clearStep(0);
  }

  function resetTask() {
    state.task = null;
    state.toxClasses = null;
    state.toxSwapped = false;
  }

  function clearStep(stepIndex) {
    COLUMN_STEPS.slice(stepIndex).forEach((name) => {
      state.selections[name] = -1;
    });

    if (stepIndex < 2) {
      resetTask();
    }
  }

  // =========================
  // Event wiring
  // =========================

  thead.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }

    const colIndex = target.getAttribute("data-col-index");
    if (colIndex === null) {
      return;
    }

    const idx = Number(colIndex);
    if (isHeaderSelected(idx)) {
      return;
    }

    const stepName = activeStepName();
    state.selections[stepName] = idx;

    if (stepName === "smiles") {
      state.activeStep = 1;
    } else if (stepName === "target") {
      state.toxClasses = isTrainPage ? findToxClasses(idx) : null;
      state.toxSwapped = false;
      state.activeStep = 2;
    }

    renderTable();
  });

  backBtn.addEventListener("click", () => {
    if (state.activeStep === 0) {
      return;
    }

    state.activeStep -= 1;
    clearStep(state.activeStep);
    renderTable();
  });

  confirmBtn.addEventListener("click", () => {
    // Test page: ">" on the target step means "no target" — advance to the
    // ID step instead of submitting, so the ID column stays selectable.
    if (isTargetSkippable()) {
      state.activeStep = 2;
      renderTable();
      return;
    }

    closeModal();

    const headerDict = {};
    const smilesHeader = headerFor("smiles");
    if (smilesHeader) {
      headerDict.smiles = smilesHeader;
    }
    const targetHeader = headerFor("target");
    if (targetHeader) {
      headerDict.target = targetHeader;
    }
    const casHeader = headerFor("cas");
    if (casHeader) {
      headerDict.id = casHeader;
    }

    document.dispatchEvent(new CustomEvent("dataset:selected", {
      detail: {
        dataset_info: {
          task: state.task,
          file_name: state.file.name,
          tox_map: currentToxMap(),
        },
        csv_headers: headerDict,
      },
    }));
  });

  taskInputs.forEach((input) => {
    input.addEventListener("change", () => {
      if (input.disabled || !input.checked) {
        return;
      }

      state.task = input.value;
      updateTaskControls();
      updateButtons();
    });
  });

  toxMapToggle.addEventListener("change", () => {
    if (!state.toxClasses) {
      return;
    }

    state.toxSwapped = toxMapToggle.checked;
    renderToxMap();
  });

  overlay.addEventListener("click", (event) => {
    if (event.target === overlay) {
      closeModal();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && overlay.classList.contains("is-open")) {
      closeModal();
    }
  });

  // =========================
  // File input
  // =========================

  function openPreviewForFile(file) {
    if (!(file instanceof File)) {
      return;
    }

    resetState();
    state.file = file;
    titleNode.textContent = `Preview: ${file.name}`;

    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      const parsed = parseCsvPreview(text, 5);
      state.headers = parsed.headers;
      state.rows = parsed.rows;
      renderTable();
      openModal();
    };

    reader.onerror = () => {
      closeModal();
    };

    reader.readAsText(file);
  }

  const fileInput = document.getElementById("control-input");
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (file && file.name.toLowerCase().endsWith(".csv")) {
         openPreviewForFile(file);
      }
    });
  }
 }

 initCsvPreviewModal();