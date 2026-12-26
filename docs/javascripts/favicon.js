(() => {
  function updateFavicon() {
    const icon = document.querySelector('link[rel="icon"]');
    if (!icon) return;
    const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
    const filename = dark ? "favicon-magma.svg" : "favicon-indigo.svg";
    const href = new URL(filename, icon.href).href;
    if (icon.href !== href) icon.href = href;
  }

  function initialize() {
    new MutationObserver(updateFavicon).observe(document.body, {
      attributes: true,
      attributeFilter: ["data-md-color-scheme"],
    });
    if (typeof document$ !== "undefined") document$.subscribe(updateFavicon);
    else updateFavicon();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize, { once: true });
  else initialize();
})();
