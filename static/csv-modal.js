(function (global) {
  "use strict";

  const TAB_ORDER = ["smiles", "target", "id"];
  const TAB_PLACEHOLDER = ">  Click header";
  // Roles offered by the title-bar dropdown, per page.
  const OPTIONS_BY_PAGE = {
    train: [
      { value: "training", label: "Training set" },
      { value: "validation", label: "Validation set" },
    ],
    test: [{ value: "test", label: "Test set" }],
  };
  const REQUIRED_BY_ROLE = {
    training: new Set(["smiles", "target"]),
    validation: new Set(["smiles", "target"]),
    test: new Set(["smiles"]),
  };

  // ---------- Helpers ----------
  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function signedInt(value) {
    return value === 0 ? "0" : value > 0 ? `+${value}` : `${value}`;
  }

  // ---------- Derivation ----------
  // The backend classifies every column; we only read those flags here.
  function refreshTarget(state) {
    state.flip_colors = false;  // target changed: back to the default orientation
    state.isBinary = null;
    state.legend = null;
    state.targetError = null;
    if (state.fields.target == null) return;

    const col = state.columns[state.fields.target];
    if (!col) return;

    // TARGET validation
    if (state.role !== "training") {  // test
      if (col.distinct_labels != null || col.is_numeric) return;
    } else if (col.is_binary) {  // train
      state.isBinary = true;
      state.legend = col.legend;
      return;
    } else if (col.is_numeric) {
      state.isBinary = false;
      return;
    }
    state.targetError = "Target is neither binary nor numeric.";
  }

  function binaryMap(state) {
    if (state.role !== "training" || !state.isBinary || !state.legend) return null;
    const { low_label, high_label, low_value, high_value } = state.legend;
    return state.flip_colors
      ? { [high_label]: low_value, [low_label]: high_value }
      : { [low_label]: low_value, [high_label]: high_value };
  }

  function flippedFlag(state) {
    return state.role === "training" && state.isBinary === false && state.flip_colors;
  }

  function badSmiles(state) {
    if (state.fields.smiles == null) return null;
    const col = state.columns[state.fields.smiles];
    return col ? col.bad_smiles : null;
  }

  // ---------- State helpers ----------
  function createState(role) {
    return {
      role,
      file: null,
      columns: [],
      total_rows: 0,
      fields: { smiles: null, target: null, id: null },
      activeTab: "smiles",
      isBinary: null,     // train only: true/false once a target is set
      targetError: null,
      legend: null,       // train only: legend for the selected binary target
      flip_colors: false,
    };
  }

  const isRequired = (tab, role) => REQUIRED_BY_ROLE[role].has(tab);
  const isFilled = (state, tab) => state.fields[tab] != null;

  function isReady(state) {
    for (const tab of REQUIRED_BY_ROLE[state.role]) {
      if (!isFilled(state, tab)) return false;
    }
    if (state.targetError) return false;
    return true;
  }

  function nextUnfilledTab(state, fromTab) {
    for (let i = TAB_ORDER.indexOf(fromTab) + 1; i < TAB_ORDER.length; i += 1) {
      if (!isFilled(state, TAB_ORDER[i])) return TAB_ORDER[i];
    }
    return null;
  }

  // ---------- Build + collect DOM ----------
  function buildModal(templateId, host) {
    const template = document.getElementById(templateId);
    if (!template) return null;
    const overlay = document.createElement("div");
    overlay.className = "csv-modal-overlay";
    overlay.innerHTML = template.innerHTML;
    host.appendChild(overlay);
    return overlay;
  }

  function collectDom(overlay) {
    const tabs = {};
    overlay.querySelectorAll("[data-tab]").forEach((el) => {
      tabs[el.dataset.tab] = el;
    });
    return {
      overlay,
      title: overlay.querySelector(".csv-modal-title"),
      role: overlay.querySelector(".csv-modal-role"),
      thead: overlay.querySelector(".csv-table thead"),
      tbody: overlay.querySelector(".csv-table tbody"),
      tabs,
      warning: overlay.querySelector(".csv-smiles-warning"),
      warningValue: overlay.querySelector(".csv-smiles-warning-value"),
      task: overlay.querySelector(".csv-task"),
      taskValue: overlay.querySelector(".csv-task-value"),
      map: overlay.querySelector(".color-map"),
      mapZero: overlay.querySelector('[data-map="zero"]'),
      mapOne: overlay.querySelector('[data-map="one"]'),
      mapBitZero: overlay.querySelector('[data-map-bit="zero"]'),
      mapBitOne: overlay.querySelector('[data-map-bit="one"]'),
      mapToggle: overlay.querySelector(".csv-color-map-toggle"),
      ok: overlay.querySelector(".csv-modal-ok"),
    };
  }

  // ---------- Render ----------
  function renderTable(state, dom) {
    const owner = {};
    for (const tab of TAB_ORDER) {
      if (state.fields[tab] != null) owner[state.fields[tab]] = tab;
    }

    dom.thead.innerHTML = `<tr>${state.columns
      .map((col, idx) => {
        const usedBy = owner[idx];
        const classes = ["csv-th"];
        if (usedBy != null) classes.push("is-selected");
        if (usedBy != null && usedBy !== state.activeTab) classes.push("is-locked");
        if (usedBy === state.activeTab) classes.push("is-active-col");
        return `<th class="${classes.join(" ")}" data-col-index="${idx}">${escapeHtml(col.header)}</th>`;
      })
      .join("")}</tr>`;

    const shown = state.columns.length ? state.columns[0].values.length : 0;
    let body = "";
    for (let r = 0; r < shown; r += 1) {
      body += `<tr>${state.columns
        .map((col) => `<td>${escapeHtml(col.values[r] ?? "")}</td>`)
        .join("")}</tr>`;
    }

    // Backend caps the preview rows; fewer shown than total means there are more.
    dom.tbody.innerHTML = state.total_rows && shown < state.total_rows
      ? `${body}<tr class="csv-more"><td colspan="${state.columns.length}">. . .</td></tr>`
      : body;
  }

  function renderTask(state, dom) {
    const hasTarget = state.fields.target != null;
    const isError = Boolean(state.targetError);
    const showTask = hasTarget && (state.role === "training" || isError);
    dom.task.classList.toggle("is-hidden", !showTask);
    if (!showTask) {
      dom.map.classList.remove("is-visible");
      return;
    }

    const isBinary = state.isBinary === true && Boolean(state.legend);
    const isRegression = state.isBinary === false;
    dom.taskValue.textContent = isError
      ? state.targetError
      : isBinary
        ? "Binary classification"
        : isRegression
          ? "Regression"
          : "";
    dom.taskValue.classList.toggle("is-error", isError);

    const showMap = !isError && state.role === "training" && (isBinary || isRegression);
    dom.map.classList.toggle("is-visible", showMap);
    dom.map.classList.toggle("is-regression", showMap && isRegression);
    dom.map.classList.toggle("is-gradient-flipped", showMap && isRegression && state.flip_colors);
    dom.mapToggle.disabled = !showMap;
    dom.mapToggle.checked = showMap && state.flip_colors;
    dom.mapBitZero.hidden = dom.mapBitOne.hidden = !isBinary;
    if (isBinary) {
      const { low_label, high_label, low_value, high_value } = state.legend;
      dom.mapZero.textContent = `"${state.flip_colors ? high_label : low_label}"`;
      dom.mapOne.textContent = `"${state.flip_colors ? low_label : high_label}"`;
      dom.mapBitZero.textContent = signedInt(low_value);
      dom.mapBitOne.textContent = signedInt(high_value);
    } else if (isRegression) {
      dom.mapZero.textContent = "-";
      dom.mapOne.textContent = "+";
    } else {
      dom.mapZero.textContent = "";
      dom.mapOne.textContent = "";
    }
  }

  function render(state, dom) {
    dom.role.value = state.role;

    for (const tab of TAB_ORDER) {
      const el = dom.tabs[tab];
      if (!el) continue;
      const filled = isFilled(state, tab);
      const required = isRequired(tab, state.role);
      el.classList.toggle("is-active", state.activeTab === tab);
      el.classList.toggle("is-filled", filled);
      el.classList.toggle("is-missing", required && !filled);
      el.classList.toggle("is-optional", !required);
      el.setAttribute("aria-selected", state.activeTab === tab ? "true" : "false");
      const showPlaceholder = !filled && state.activeTab === tab;
      const valueEl = el.querySelector(".csv-tab-value");
      valueEl.textContent = filled
        ? state.columns[state.fields[tab]].header
        : showPlaceholder
          ? TAB_PLACEHOLDER
          : "";
      valueEl.classList.toggle("is-placeholder", showPlaceholder);
    }

    renderTable(state, dom);
    const bad = state.targetError ? null : badSmiles(state);
    dom.warning.classList.toggle("is-hidden", bad == null);
    dom.warningValue.textContent = bad == null ? "" : `'${bad}'`;
    renderTask(state, dom);
    dom.ok.disabled = !isReady(state);
  }

  // ---------- Emit ----------
  function emit(state) {
    const csv_headers = {};
    if (state.fields.smiles != null) csv_headers.smiles = state.columns[state.fields.smiles].header;
    if (state.fields.target != null) csv_headers.target = state.columns[state.fields.target].header;
    if (state.fields.id != null) csv_headers.id = state.columns[state.fields.id].header;

    document.dispatchEvent(
      new CustomEvent("dataset:selected", {
        detail: {
          dataset_role: state.role,
          dataset: {
            file_name: state.file ? state.file.name : null,
            binary_map: binaryMap(state),
            flip_colors: flippedFlag(state),
            csv_headers,
          },
          total_rows: state.total_rows,
        },
      }),
    );
  }

  // ---------- Init ----------
  function init(options) {
    const opts = options || {};
    const templateId = opts.templateId || "csv-modal-template";
    const host = opts.host || document.body;
    const inputId = opts.inputId || null;
    const page = opts.role === "test" ? "test" : "train";

    const overlay = buildModal(templateId, host);
    if (!overlay) {
      console.error(`[csv-modal] template #${templateId} not found`);
      return null;
    }
    const dom = collectDom(overlay);

    const roleOptions = OPTIONS_BY_PAGE[page];
    dom.role.innerHTML = roleOptions
      .map((o) => `<option value="${o.value}">${o.label}</option>`)
      .join("");
    const defaultRole = roleOptions[0].value;

    let state = createState(defaultRole);

    const open = () => overlay.classList.add("is-open");
    const close = () => overlay.classList.remove("is-open");

    dom.thead.addEventListener("click", (event) => {
      const el = event.target instanceof Element ? event.target : event.target.parentElement;
      const th = el && el.closest("th[data-col-index]");
      if (!th) return;

      const idx = Number(th.dataset.colIndex);
      const tab = state.activeTab;
      const usedBy = TAB_ORDER.find((t) => state.fields[t] === idx);

      if (usedBy && usedBy !== tab) return;

      if (usedBy === tab) {
        state.fields[tab] = null;
        if (tab === "target") refreshTarget(state);
      } else {
        state.fields[tab] = idx;
        if (tab === "target") refreshTarget(state);
        const blocked = tab === "target" && Boolean(state.targetError);
        const next = blocked ? null : nextUnfilledTab(state, tab);
        if (next) state.activeTab = next;
      }
      render(state, dom);
    });

    Object.values(dom.tabs).forEach((el) => {
      el.addEventListener("click", () => {
        state.activeTab = el.dataset.tab;
        render(state, dom);
      });
    });

    dom.mapToggle.addEventListener("change", () => {
      state.flip_colors = dom.mapToggle.checked;
      render(state, dom);
    });

    dom.role.addEventListener("change", () => {
      state.role = dom.role.value;
      refreshTarget(state);
      render(state, dom);
    });

    dom.ok.addEventListener("click", () => {
      if (!isReady(state)) return;
      emit(state);
      close();
    });

    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) close();
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && overlay.classList.contains("is-open")) close();
    });

    async function openForFile(file) {
      if (!(file instanceof File)) return;
      state = createState(defaultRole);
      state.file = file;

      let columns, total_rows;
      try {
        const response = await fetch("/api/csv/preview", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ file_name: file.name }),
        });
        if (!response.ok) {
          const result = await response.json().catch(() => ({}));
          throw new Error(result.detail || "Could not read the CSV file.");
        }
        ({ columns, total_rows } = await response.json());
      } catch (error) {
        if (global.showError) global.showError(error.message);
        else console.error(error);
        return;
      }

      state.columns = columns;
      state.total_rows = total_rows;
      dom.title.textContent = `Preview: ${file.name}`;
      render(state, dom);
      open();
    }

    if (inputId) {
      const input = document.getElementById(inputId);
      if (input) {
        input.addEventListener("change", () => {
          const file = input.files && input.files[0];
          if (!file || !file.name.toLowerCase().endsWith(".csv")) return;
          input.value = "";
          openForFile(file);
        });
      }
    }

    return { openForFile, open, close };
  }

  global.CsvModal = { init };

  // Auto-bootstrap on the app pages (train/test): template + file input must exist.
  if (document.getElementById("csv-modal-template") && document.getElementById("control-input")) {
    init({ templateId: "csv-modal-template", inputId: "control-input", role: document.body.dataset.page });
  }
})(window);
