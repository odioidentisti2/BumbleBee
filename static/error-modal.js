(function (global) {
  "use strict";

  const STYLE = `
.error-modal-overlay {
  position: fixed; inset: 0; display: none;
  align-items: center; justify-content: center;
  background: rgba(10, 18, 26, 0.7); z-index: 1000;
}
.error-modal-overlay.is-open { display: flex; }
.error-modal {
  width: min(560px, 92vw); max-height: 84vh; display: grid;
  grid-template-rows: auto 1fr auto; background: #fff;
  color: var(--charcoal, #17232d); border: 1px solid var(--line-gray, #8a939b);
  border-radius: 12px; overflow: hidden; font-family: system-ui;
}
.error-modal-header {
  background: var(--teal1, #a6ceca); padding: 12px 16px; font-weight: 500;
}
.error-modal-message {
  margin: 0; padding: 16px; overflow: auto; white-space: pre-wrap;
  word-break: break-word;
}
.error-modal-actions {
  display: flex; justify-content: flex-end; padding: 12px 16px;
}
.error-modal-ok {
  padding: 6px 18px; border: 1px solid var(--line-gray, #8a939b);
  border-radius: 6px; background: #fff; color: inherit;
  font: inherit; cursor: pointer;
}
.error-modal-ok:hover { background: var(--gray2, #e8ecef); }`;

  let overlay = null;
  let messageNode = null;

  function ensure() {
    if (overlay) return;

    const style = document.createElement("style");
    style.textContent = STYLE;
    document.head.appendChild(style);

    overlay = document.createElement("div");
    overlay.className = "error-modal-overlay";
    overlay.innerHTML = `
      <div class="error-modal" role="alertdialog" aria-modal="true">
        <div class="error-modal-header"><span class="error-modal-title">Error!</span></div>
        <pre class="error-modal-message"></pre>
        <div class="error-modal-actions">
          <button type="button" class="error-modal-ok">OK</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    messageNode = overlay.querySelector(".error-modal-message");
    overlay.querySelector(".error-modal-ok").addEventListener("click", close);
    overlay.addEventListener("click", (e) => { if (e.target === overlay) close(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  }

  function close() { if (overlay) overlay.classList.remove("is-open"); }

  function showError(message) {
    ensure();
    messageNode.textContent = String(message ?? "Unknown error");
    overlay.classList.add("is-open");
  }

  global.showError = showError;
})(window);