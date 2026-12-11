(function (global) {
  "use strict";

  const MAX_ROWS = 100;
  const TAB_ORDER = ["smiles", "target", "id"];
  const TAB_PLACEHOLDER = ">  Click header";
  const REQUIRED_BY_ROLE = {
    train: new Set(["smiles", "target"]),
    test: new Set(["smiles"]),
  };

  // ---------- Parsing (RFC 4180) ----------
  function parseCsv(text) {
    const src = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
    const rows = [];
    let row = [];
    let field = "";
    let wasQuoted = false;
    let inQuotes = false;
    let i = 0;

    const endField = () => {
      row.push(wasQuoted ? field : field.trim());
      field = "";
      wasQuoted = false;
    };
    const endRow = () => {
      endField();
      rows.push(row);
      row = [];
    };

    while (i < src.length) {
      const ch = src[i];
      if (inQuotes) {
        if (ch === '"') {
          if (src[i + 1] === '"') {
            field += '"';
            i += 2;
            continue;
          }
          inQuotes = false;
          i += 1;
          continue;
        }
        field += ch;
        i += 1;
        continue;
      }
      if (ch === '"') {
        inQuotes = true;
        wasQuoted = true;
        i += 1;
        continue;
      }
      if (ch === ",") {
        endField();
        i += 1;
        continue;
      }
      if (ch === "\r" && src[i + 1] === "\n") {
        endRow();
        i += 2;
        continue;
      }
      if (ch === "\n" || ch === "\r") {
        endRow();
        i += 1;
        continue;
      }
      field += ch;
      i += 1;
    }

    if (field !== "" || wasQuoted || row.length > 0) endRow();

    while (
      rows.length &&
      rows[rows.length - 1].length === 1 &&
      rows[rows.length - 1][0] === ""
    ) {
      rows.pop();
    }

    return { headers: rows.length ? rows[0] : [], rows: rows.slice(1) };
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // ---------- Derivation ----------
  function columnValues(state, colIndex) {
    return state.rows.map((r) => r[colIndex] ?? "");
  }

  // Two distinct values => binary classes, numeric-only => regression.
  function inferTarget(values) {
    const distinct = new Set();
    for (const v of values) {
      const t = v.trim();
      if (t) distinct.add(t);
    }
    if (distinct.size === 2) return { isBinary: true, error: null };
    if (distinct.size === 0) return { isBinary: null, error: "Target column is empty." };
    for (const v of values) {
      const t = v.trim();
      if (t && !Number.isFinite(Number(t))) {
        return {
          isBinary: null,
          error: `Target is neither binary (${distinct.size} classes found) nor numeric-only (e.g., "${t}").`,
        };
      }
    }
    return { isBinary: false, error: null };
  }

  function findBinaryClasses(values) {
    const labels = [];
    for (const v of values) {
      const t = v.trim();
      if (t && !labels.includes(t)) {
        labels.push(t);
        if (labels.length === 2) break;
      }
    }
    return labels.length === 2 ? labels : null;
  }

  function refreshTarget(state) {
    state.flip_colors = false;  // target changed: back to the default orientation
    if (state.fields.target == null) {
      state.isBinary = null;
      state.targetError = null;
      state.classes = null;
      return;
    }
    const values = columnValues(state, state.fields.target);
    const { isBinary, error } = inferTarget(values);
    state.isBinary = isBinary;
    state.targetError = error;
    state.classes = isBinary ? findBinaryClasses(values) : null;
  }

  function binaryMap(state) {
    if (state.role !== "train" || !state.isBinary || !state.classes) return null;
    const [a, b] = state.classes;
    return { [state.flip_colors ? b : a]: -1, [state.flip_colors ? a : b]: 1 };
  }

  function flippedFlag(state) {
    return state.role === "train" && state.isBinary === false && state.flip_colors;
  }

  // ---------- State helpers ----------
  function createState(role) {
    return {
      role: role === "test" ? "test" : "train",
      file: null,
      headers: [],
      rows: [],
      fields: { smiles: null, target: null, id: null },
      activeTab: "smiles",
      isBinary: null,     // null: no target column, or a target error
      targetError: null,
      classes: null,      // the two labels, in file order, when binary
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
    overlay.className = "csv-import-overlay";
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
      title: overlay.querySelector(".csv-import-title"),
      role: overlay.querySelector(".csv-import-role"),
      thead: overlay.querySelector(".csv-import-table thead"),
      tbody: overlay.querySelector(".csv-import-table tbody"),
      tabs,
      task: overlay.querySelector(".csv-import-task"),
      taskValue: overlay.querySelector(".csv-import-task-value"),
      map: overlay.querySelector(".csv-import-map"),
      mapZero: overlay.querySelector('[data-map="zero"]'),
      mapOne: overlay.querySelector('[data-map="one"]'),
      mapToggle: overlay.querySelector(".csv-import-map-toggle"),
      ok: overlay.querySelector(".csv-import-ok"),
    };
  }

  // ---------- Render ----------
  function renderTable(state, dom) {
    const owner = {};
    for (const tab of TAB_ORDER) {
      if (state.fields[tab] != null) owner[state.fields[tab]] = tab;
    }

    dom.thead.innerHTML = `<tr>${state.headers
      .map((header, idx) => {
        const usedBy = owner[idx];
        const classes = ["csv-import-th"];
        if (usedBy != null) classes.push("is-selected");
        if (usedBy != null && usedBy !== state.activeTab) classes.push("is-locked");
        if (usedBy === state.activeTab) classes.push("is-active-col");
        return `<th class="${classes.join(" ")}" data-col-index="${idx}">${escapeHtml(header)}</th>`;
      })
      .join("")}</tr>`;

    const more = state.rows.length > MAX_ROWS;
    const body = state.rows
      .slice(0, MAX_ROWS)
      .map(
        (row) =>
          `<tr>${state.headers
            .map((_, c) => `<td>${escapeHtml(row[c] ?? "")}</td>`)
            .join("")}</tr>`,
      )
      .join("");

    dom.tbody.innerHTML = more
      ? `${body}<tr class="csv-import-more"><td colspan="${state.headers.length}">. . .</td></tr>`
      : body;
  }

  function renderTask(state, dom) {
    const hasTarget = state.fields.target != null;
    dom.task.classList.toggle("is-hidden", !hasTarget);
    if (!hasTarget) {
      dom.map.classList.remove("is-visible");
      return;
    }

    const isError = Boolean(state.targetError);
    const isBinary = state.isBinary === true && Boolean(state.classes);
    const isRegression = state.isBinary === false;
    dom.taskValue.textContent = isError
      ? state.targetError
      : isBinary
        ? "Binary classification"
        : isRegression
          ? "Regression"
          : "";
    dom.taskValue.classList.toggle("is-error", isError);

    const showMap = !isError && state.role === "train" && (isBinary || isRegression);
    dom.map.classList.toggle("is-visible", showMap);
    dom.map.classList.toggle("is-regression", showMap && isRegression);
    dom.map.classList.toggle("is-mirrored", showMap && isBinary && state.flip_colors);
    dom.map.classList.toggle("is-gradient-flipped", showMap && isRegression && state.flip_colors);
    dom.mapToggle.disabled = !showMap;
    dom.mapToggle.checked = showMap && state.flip_colors;
    if (isBinary) {
      const [a, b] = state.classes;
      dom.mapZero.textContent = `"${state.flip_colors ? b : a}"`;
      dom.mapOne.textContent = `"${state.flip_colors ? a : b}"`;
    } else if (isRegression) {
      dom.mapZero.textContent = "-";
      dom.mapOne.textContent = "+";
    } else {
      dom.mapZero.textContent = "";
      dom.mapOne.textContent = "";
    }
  }

  function render(state, dom) {
    dom.role.textContent = state.role === "train" ? "Training set" : "Test set";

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
      const valueEl = el.querySelector(".csv-import-tab-value");
      valueEl.textContent = filled
        ? state.headers[state.fields[tab]]
        : showPlaceholder
          ? TAB_PLACEHOLDER
          : "";
      valueEl.classList.toggle("is-placeholder", showPlaceholder);
    }

    renderTable(state, dom);
    renderTask(state, dom);
    dom.ok.disabled = !isReady(state);
  }

  // ---------- Emit ----------
  function emit(state) {
    const csv_headers = {};
    if (state.fields.smiles != null) csv_headers.smiles = state.headers[state.fields.smiles];
    if (state.fields.target != null) csv_headers.target = state.headers[state.fields.target];
    if (state.fields.id != null) csv_headers.id = state.headers[state.fields.id];

    document.dispatchEvent(
      new CustomEvent("dataset:selected", {
        detail: {
          dataset_info: {
            file_name: state.file ? state.file.name : null,
            binary_map: binaryMap(state),
            flip_colors: flippedFlag(state),
          },
          csv_headers,
        },
      }),
    );
  }

  // ---------- Init ----------
  function init(options) {
    const opts = options || {};
    const templateId = opts.templateId || "csv-import-template";
    const host = opts.host || document.body;
    const inputId = opts.inputId || null;

    const overlay = buildModal(templateId, host);
    if (!overlay) {
      console.error(`[csv-import] template #${templateId} not found`);
      return null;
    }
    const dom = collectDom(overlay);
    let state = createState(opts.role);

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

    function openForFile(file, roleOverride) {
      if (!(file instanceof File)) return;
      const role = roleOverride === "test" || roleOverride === "train" ? roleOverride : state.role;
      state = createState(role);
      state.file = file;

      const reader = new FileReader();
      reader.onload = () => {
        const parsed = parseCsv(typeof reader.result === "string" ? reader.result : "");
        state.headers = parsed.headers;
        state.rows = parsed.rows;
        dom.title.textContent = `Preview: ${file.name}`;
        render(state, dom);
        open();
      };
      reader.onerror = () => close();
      reader.readAsText(file);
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

  global.CsvImport = { init };

  // Auto-bootstrap on the app pages (train/test): template + file input must exist.
  if (document.getElementById("csv-import-template") && document.getElementById("control-input")) {
    init({ templateId: "csv-import-template", inputId: "control-input", role: document.body.dataset.page });
  }
})(window);
