export type Theme = "light" | "dark";

export const THEME_KEY = "chat-manager:theme";

/**
 * Sets the page's theme: the saved choice, or else the system's, which it keeps
 * following until you choose. Runs inline in <head>, before the first paint, so the page
 * doesn't flash the wrong colors.
 */
export const THEME_SCRIPT = `(function () {
  var system = matchMedia("(prefers-color-scheme: dark)");
  function apply() {
    var saved = null;
    try { saved = localStorage.getItem("${THEME_KEY}"); } catch (e) {}
    document.documentElement.dataset.theme =
      saved === "light" || saved === "dark" ? saved : system.matches ? "dark" : "light";
  }
  apply();
  system.addEventListener("change", apply);
})();`;

export function setTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Storage is blocked or full: the choice lasts until the page reloads.
  }
}
