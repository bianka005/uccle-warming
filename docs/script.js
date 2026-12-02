// Warming stripes (hero): one stripe per year, colour = annual anomaly (deg C vs 1961-1990).
(function () {
  const el = document.getElementById("stripes"), tip = document.getElementById("tip");
  const years = Object.keys(ANOM).map(Number).sort((a, b) => a - b);
  const vmax = Math.max(...years.map(y => Math.abs(ANOM[y] ?? 0)));
  // diverging blue-white-red scale, symmetric around 0
  const lerp = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const BLUE = [33, 102, 172], WHITE = [247, 247, 247], RED = [178, 24, 43];
  const colour = v => {
    if (v === null) return "#c9c9c9";
    const t = Math.min(Math.abs(v) / vmax, 1);
    return "rgb(" + lerp(WHITE, v < 0 ? BLUE : RED, t).join(",") + ")";
  };
  const text = y => ANOM[y] === null
    ? y + ": excluded (too many missing days)"
    : y + ": " + (ANOM[y] > 0 ? "+" : "") + ANOM[y].toFixed(2) + " °C relative to 1961–1990";
  tip.textContent = "Hover or tap a stripe to read the value for that year.";
  years.forEach(y => {
    const s = document.createElement("i");
    s.style.background = colour(ANOM[y]);
    s.setAttribute("aria-label", text(y));
    s.addEventListener("pointerenter", () => (tip.textContent = text(y)));
    s.addEventListener("pointerdown", () => (tip.textContent = text(y)));
    el.appendChild(s);
  });
})();

// Tabs for the robustness / results tables
document.querySelectorAll(".tabs").forEach(group => {
  const btns = group.querySelectorAll("button");
  btns.forEach(b => b.addEventListener("click", () => {
    btns.forEach(x => {
      x.setAttribute("aria-selected", x === b);
      document.getElementById(x.dataset.target).hidden = x !== b;
    });
  }));
});

// Highlight the current section in the navigation
const links = [...document.querySelectorAll("nav a[href^='#']")];
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) links.forEach(l => l.classList.toggle("on", l.getAttribute("href") === "#" + e.target.id));
}), { rootMargin: "-40% 0px -55% 0px" });
document.querySelectorAll("main section[id]").forEach(s => io.observe(s));
