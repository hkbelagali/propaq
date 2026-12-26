(() => {
  let dispose = () => {};

  function initialize() {
    dispose();
    const video = document.querySelector("[data-pq-video]");
    const button = document.querySelector("[data-pq-playback]");
    if (!video || !button) return;

    const controller = new AbortController();
    const mediaBase = document.baseURI;
    const options = { signal: controller.signal };
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const connection = navigator.connection;
    let optedIn = false;
    let userPaused = false;
    let active = true;
    let autoplayBlocked = false;
    let source = "";
    let resumeTime = 0;
    let generation = 0;
    let pendingGeneration = null;

    video.muted = true;
    button.hidden = false;

    function updateLabel() {
      button.textContent = video.paused ? "Play background" : "Pause background";
      button.setAttribute("aria-label", button.textContent);
    }

    function allowed() {
      return optedIn || (!motion.matches && !connection?.saveData);
    }

    async function reconcile() {
      video.autoplay = active && allowed() && !userPaused && !document.hidden && !autoplayBlocked;
      if (!active || !allowed() || userPaused || document.hidden || autoplayBlocked) {
        video.pause();
        updateLabel();
        return;
      }
      if (pendingGeneration === generation || !video.paused) return;
      const currentGeneration = generation;
      pendingGeneration = currentGeneration;
      if (!video.hasAttribute("src")) {
        video.src = source;
        video.load();
      }
      try {
        await video.play();
        if (currentGeneration === generation && (!active || !allowed() || userPaused || document.hidden)) video.pause();
      } catch {
        if (currentGeneration === generation) {
          autoplayBlocked = true;
          video.autoplay = false;
        }
      } finally {
        if (pendingGeneration === currentGeneration) pendingGeneration = null;
        updateLabel();
      }
    }

    function updateTheme() {
      const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
      const nextSource = new URL(dark ? video.dataset.srcDark : video.dataset.srcLight, mediaBase).href;
      if (source === nextSource) return;
      resumeTime = video.currentTime || resumeTime;
      generation += 1;
      source = nextSource;
      video.pause();
      video.removeAttribute("src");
      video.poster = new URL(dark ? video.dataset.posterDark : video.dataset.posterLight, mediaBase).href;
      video.load();
      reconcile();
    }

    button.addEventListener("click", () => {
      if (!video.paused) {
        userPaused = true;
        reconcile();
      } else {
        userPaused = false;
        optedIn = true;
        autoplayBlocked = false;
        reconcile();
      }
    }, options);
    video.addEventListener("loadedmetadata", () => {
      if (resumeTime > 0 && Number.isFinite(video.duration)) video.currentTime = resumeTime % video.duration;
    }, options);
    video.addEventListener("play", updateLabel, options);
    video.addEventListener("pause", updateLabel, options);
    video.addEventListener("error", () => {
      autoplayBlocked = true;
      video.autoplay = false;
      video.removeAttribute("src");
      video.load();
      updateLabel();
    }, options);
    document.addEventListener("visibilitychange", reconcile, options);
    motion.addEventListener("change", () => {
      optedIn = false;
      reconcile();
    }, options);
    connection?.addEventListener("change", reconcile, options);

    const themeObserver = new MutationObserver(updateTheme);
    themeObserver.observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    updateTheme();

    dispose = () => {
      active = false;
      video.autoplay = false;
      generation += 1;
      controller.abort();
      themeObserver.disconnect();
      video.pause();
      if (video.hasAttribute("src")) {
        video.removeAttribute("src");
        video.load();
      }
    };
  }

  if (typeof document$ !== "undefined") document$.subscribe(initialize);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize, { once: true });
  else initialize();
})();
