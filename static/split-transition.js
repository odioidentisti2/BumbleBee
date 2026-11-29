// Layout transition module: owns the transition CSS and the reload behaviour.
const css = `
  /* from-* only chooses the start ratio */
  .train-page.from-start .main-split { --split-from: 1fr 1fr; }
  .train-page.from-test  .main-split { --split-from: 1fr 2fr; }

  .test-page.from-start  .main-split { --split-from: 1fr 1fr; }
  .test-page.from-train  .main-split { --split-from: 2fr 1fr; }

  /* --split-to (final ratio) is defined in style.css */
  /* animate only on real navigations, never on reload */
  .split-animate .main-split { animation: split-in 1s ease both; }

  @keyframes split-in {
    from { grid-template-columns: var(--split-from); }
    to   { grid-template-columns: var(--split-to); }
  }
`;

const style = document.createElement("style");
style.textContent = css;
document.head.appendChild(style);

const navType = performance.getEntriesByType("navigation")[0]?.type;
if (navType === "navigate" || navType === "back_forward") {
  document.body.classList.add("split-animate");
}