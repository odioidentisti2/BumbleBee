const explainerSelect = document.querySelector(".explainer-select");
const explainerLegend = document.querySelector(".explainer-legend");

const syncLegend = () => {
  if (explainerLegend) explainerLegend.hidden = explainerSelect.value !== "Integrated Gradients";
};

if (explainerSelect) {
  explainerSelect.onchange = () => {
    document.querySelectorAll(".explainer-panel").forEach(c => c.hidden = c.dataset.explainer !== explainerSelect.value);
    syncLegend();
  };
  syncLegend();
}

const toggleTree = (row, open) => {
  document.querySelectorAll(`.tree-row[data-parent="${row.dataset.node}"]`).forEach(child => {
    child.hidden = !open;
    toggleTree(child, open);
  });
};

document.querySelectorAll(".tree-toggle").forEach(btn => btn.onclick = () => {
  const row = btn.closest(".tree-row");
  const open = btn.textContent === "\u25BE";
  btn.textContent = open ? "\u25B8" : "\u25BE";
  toggleTree(row, !open);
});

document.querySelectorAll(".tree-table").forEach(table => {
  const sum = [...table.tBodies[0].rows]
    .reduce((total, row) => total + Number(row.cells[1].dataset.weight), 0);
  table.querySelector('[data-role="sum"]').textContent = sum.toFixed(2);
  const baseline = table.querySelector("tfoot [data-baseline]");
  if (baseline) {
    table.querySelector('[data-role="total"]').textContent = (Number(baseline.dataset.baseline) + sum).toFixed(2);
  }
});