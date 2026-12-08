(function (global) {
  "use strict";
  let overlay = null;
  let messageNode = null;

  function ensure() {
    if (overlay) return;
    overlay = document.createElement("div");
    overlay.className = "error-modal-overlay";
    overlay.innerHTML = `
      <div class="error-modal" role="alertdialog" aria-modal="true">
        <div class="error-modal-header"><span class="error-modal-title">Error</span></div>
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