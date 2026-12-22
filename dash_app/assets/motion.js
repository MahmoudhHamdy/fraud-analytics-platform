/* Counts headline numbers up when a tab opens. The final text is always the exact
   string the server sent, and nothing runs if the visitor asked for less motion. */
(function () {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const LENGTH = 700;

  function count(el) {
    const final = el.textContent;
    const m = final.match(/^(\D*)([\d,]*\.?\d+)(.*)$/);
    if (!m) return;
    const target = parseFloat(m[2].replace(/,/g, ""));
    const places = (m[2].split(".")[1] || "").length;
    let start = null, last = final;
    function step(now) {
      // If the app changed the number meanwhile, leave the new one alone.
      if (!el.isConnected || el.textContent !== last) return;
      if (start === null) start = now;
      const t = Math.min((now - start) / LENGTH, 1);
      last = t === 1 ? final : m[1] + (target * (1 - Math.pow(1 - t, 3))).toLocaleString("en-GB",
        { minimumFractionDigits: places, maximumFractionDigits: places }) + m[3];
      el.textContent = last;
      if (t < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  new MutationObserver(function (changes) {
    for (const c of changes) for (const n of c.addedNodes) {
      if (n.nodeType !== 1) continue;
      // Tiles marked "live" follow the slider, where counting would only lag behind.
      n.querySelectorAll(".tiles:not(.live) .tile b").forEach(count);
    }
  }).observe(document.documentElement, { childList: true, subtree: true });
})();
