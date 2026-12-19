(() => {
  const tabs = document.querySelector(".nf-patient-tabs");
  let content = document.getElementById("patient-tab-content");
  if (!tabs || !content) return;

  let requestNumber = 0;
  const validTabs = new Set(["evaluations", "reports", "appointments", "wellness", "timeline"]);

  function markActive(tabName) {
    tabs.querySelectorAll("[data-record-tab]").forEach((tab) => {
      const selected = tab.dataset.recordTab === tabName;
      tab.classList.toggle("is-active", selected);
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.tabIndex = selected ? 0 : -1;
    });
  }

  async function navigate(url, tabName, updateHistory) {
    const currentRequest = ++requestNumber;
    tabs.setAttribute("aria-busy", "true");
    content.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(url, {
        headers: {
          Accept: "text/html",
          "X-Requested-With": "XMLHttpRequest",
        },
        credentials: "same-origin",
      });
      if (!response.ok) throw new Error("Could not load patient section.");
      const page = new DOMParser().parseFromString(await response.text(), "text/html");
      const nextContent = page.getElementById("patient-tab-content");
      if (!nextContent || currentRequest !== requestNumber) {
        if (!nextContent) window.location.assign(url);
        return;
      }
      content.replaceWith(nextContent);
      content = nextContent;
      content.setAttribute("aria-busy", "true");
      markActive(tabName);
      if (updateHistory) history.pushState({ patientTab: tabName }, "", url);
    } catch (_error) {
      window.location.assign(url);
    } finally {
      if (currentRequest === requestNumber) {
        tabs.removeAttribute("aria-busy");
        content.removeAttribute("aria-busy");
      }
    }
  }

  tabs.addEventListener("click", (event) => {
    const tab = event.target.closest("[data-record-tab]");
    if (!tab || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(tab.href, tab.dataset.recordTab, true);
  });

  tabs.addEventListener("keydown", (event) => {
    const current = event.target.closest("[data-record-tab]");
    if (!current || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const items = [...tabs.querySelectorAll("[data-record-tab]")];
    const index = items.indexOf(current);
    const nextIndex = event.key === "Home" ? 0
      : event.key === "End" ? items.length - 1
      : (index + (event.key === "ArrowRight" ? 1 : -1) + items.length) % items.length;
    items[nextIndex].focus();
    navigate(items[nextIndex].href, items[nextIndex].dataset.recordTab, true);
  });

  window.addEventListener("popstate", () => {
    const url = new URL(window.location.href);
    const tabName = url.pathname.endsWith("/timeline/")
      ? "timeline"
      : (url.searchParams.get("section") || "evaluations");
    if (validTabs.has(tabName)) navigate(url.href, tabName, false);
  });

  const initialTab = new URL(window.location.href).pathname.endsWith("/timeline/")
    ? "timeline"
    : (new URL(window.location.href).searchParams.get("section") || "evaluations");
  markActive(validTabs.has(initialTab) ? initialTab : "evaluations");
})();
