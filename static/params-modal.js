// Training parameters modal: exposes window.ParamsModal { open, close, values, setDatasetSize }
(function () {
  const overlay = document.getElementById('params-overlay');
  if (!overlay) return;

  const DEFAULTS = {
    lr: Number(overlay.dataset.defaultLr),
    batch: Number(overlay.dataset.defaultBatch),
    epochs: Number(overlay.dataset.defaultEpochs),
  };
  const TARGET_UPDATES = 20000;   // fixed update budget (hidden anchor)

  const lrInput     = overlay.querySelector('#params-lr');
  const batchInput  = overlay.querySelector('#params-batch');
  const epochsInput = overlay.querySelector('#params-epochs');
  const defaultHint = overlay.querySelector('#params-epochs-default');

  // Batch size: powers of two (1..128); learning rate: 1-2-5 log ladder.
  const BATCH_OPTIONS = [1, 2, 4, 8, 16, 32, 64, 128];
  const LR_OPTIONS = [0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01];

  let datasetSize = null;   // training-set row count, pushed by controls.js
  let epochsEdited = false;
  let lastBatch = DEFAULTS.batch;
  let lastLr = DEFAULTS.lr;

  function lockTyping(input) {
    input.addEventListener('keydown', (e) => {
      if (!['ArrowUp', 'ArrowDown', 'Tab', 'Enter', 'Escape', 'Shift'].includes(e.key)) e.preventDefault();
    });
    input.addEventListener('paste', (e) => e.preventDefault());
  }

  const stepsPerEpoch = () =>
    datasetSize ? Math.max(1, Math.floor(datasetSize / Number(batchInput.value))) : null;

  function updateDefault() {
    if (!epochsEdited && datasetSize)
      epochsInput.value = Math.max(1, Math.round(TARGET_UPDATES / stepsPerEpoch()));
    updateStepsLabel();
  }

  function updateStepsLabel() {
    const spe = stepsPerEpoch();
    if (spe === null) { defaultHint.textContent = ''; return; }
    const steps = spe * Math.max(1, Number(epochsInput.value) || 1);
    defaultHint.textContent = epochsEdited
      ? `${steps.toLocaleString('en-US')} steps`
      : `Default: ${TARGET_UPDATES.toLocaleString('en-US')} steps`;
  }

  function stepBatch(dir) {
    const i = BATCH_OPTIONS.indexOf(lastBatch);
    lastBatch = BATCH_OPTIONS[Math.min(BATCH_OPTIONS.length - 1, Math.max(0, i + dir))];
    batchInput.value = lastBatch;
    updateDefault();
  }

  function stepLr(dir) {
    const i = LR_OPTIONS.indexOf(lastLr);
    lastLr = LR_OPTIONS[Math.min(LR_OPTIONS.length - 1, Math.max(0, i + dir))];
    lrInput.value = lastLr.toExponential();
  }

  function applyDefaults() {
    lastBatch = DEFAULTS.batch;
    lastLr = DEFAULTS.lr;
    batchInput.value = DEFAULTS.batch;
    lrInput.value = DEFAULTS.lr.toExponential();
    epochsInput.value = DEFAULTS.epochs;
    epochsEdited = false;
    updateDefault();
  }

  lockTyping(batchInput);
  lockTyping(lrInput);

  lrInput.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowUp') { e.preventDefault(); stepLr(1); }
    if (e.key === 'ArrowDown') { e.preventDefault(); stepLr(-1); }
  });
  lrInput.addEventListener('input', () => {
    const v = Number(lrInput.value);
    if (LR_OPTIONS.includes(v)) { lastLr = v; lrInput.value = v.toExponential(); }
    else stepLr(v > lastLr ? 1 : -1);   // native spinner click
  });

  batchInput.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowUp') { e.preventDefault(); stepBatch(1); }
    if (e.key === 'ArrowDown') { e.preventDefault(); stepBatch(-1); }
  });
  batchInput.addEventListener('input', () => {
    if (BATCH_OPTIONS.includes(Number(batchInput.value))) {
      lastBatch = Number(batchInput.value);
      updateDefault();
    } else {
      stepBatch(Number(batchInput.value) > lastBatch ? 1 : -1);   // native spinner click
    }
  });

  // User edits epochs -> steps follow epochs (batch no longer adapts epochs)
  epochsInput.addEventListener('input', () => {
    epochsEdited = true;
    updateStepsLabel();
  });

  overlay.querySelector('#params-reset').addEventListener('click', applyDefaults);
  overlay.querySelector('#params-ok').addEventListener('click', close);
  overlay.addEventListener('click', (e) => { if (e.target === overlay) close(); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && overlay.classList.contains('is-open')) close();
  });

  function open()  { overlay.classList.add('is-open'); }
  function close() { overlay.classList.remove('is-open'); }

  function values() {
    return {
      lr: Number(lrInput.value),
      batch_size: Number(batchInput.value),
      epochs: Math.max(1, Math.round(Number(epochsInput.value) || DEFAULTS.epochs)),
    };
  }

  // `total_rows` comes from the CSV preview (dataset:selected detail).
  function setDatasetSize(totalRows) {
    datasetSize = totalRows;
    updateDefault();
  }

  applyDefaults();
  window.ParamsModal = { open, close, values, setDatasetSize };
})();
