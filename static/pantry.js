const batchForm = document.querySelector("[data-unit-suggestions]");

if (batchForm) {
  const suggestions = JSON.parse(batchForm.dataset.unitSuggestions);
  const ingredient = batchForm.elements.namedItem("ingredient");
  const unit = batchForm.elements.namedItem("unit");
  const hint = document.getElementById("unit-hint");
  let lastSuggestedUnit = "";

  function suggestUnit(fill) {
    const name = ingredient.value.trim().toLowerCase().replace(/\s+/g, " ");
    const suggested = Object.hasOwn(suggestions, name) ? suggestions[name] : "";
    hint.textContent = suggested ? "Suggested unit: " + suggested : "";
    if (fill && (!unit.value || unit.value === lastSuggestedUnit)) {
      unit.value = suggested;
      lastSuggestedUnit = suggested;
    }
  }

  ingredient.addEventListener("input", () => suggestUnit(true));
  unit.addEventListener("input", () => { lastSuggestedUnit = ""; });
  suggestUnit(false);

  const expiry = batchForm.elements.namedItem("expiry_date");
  const shortcuts = batchForm.querySelector("[data-expiry-shortcuts]");
  const dateButtons = Array.from(shortcuts.querySelectorAll("[data-expiry-value]"));
  function updateExpiryShortcuts() {
    for (const button of dateButtons) {
      button.setAttribute("aria-pressed", String(expiry.value === button.dataset.expiryValue));
    }
  }
  for (const button of dateButtons) {
    button.addEventListener("click", () => {
      expiry.value = button.dataset.expiryValue;
      updateExpiryShortcuts();
    });
  }
  expiry.addEventListener("change", updateExpiryShortcuts);
  window.addEventListener("pageshow", updateExpiryShortcuts);
  updateExpiryShortcuts();
  shortcuts.hidden = false;
}

for (const form of document.querySelectorAll("[data-pending-form]")) {
  const message = form.querySelector("[data-pending-message]");
  form.addEventListener("submit", (event) => {
    if (form.getAttribute("aria-busy") === "true") {
      event.preventDefault();
      return;
    }
    form.setAttribute("aria-busy", "true");
    if (message) message.hidden = false;
  });
  window.addEventListener("pageshow", () => {
    form.removeAttribute("aria-busy");
    if (message) message.hidden = true;
  });
}
