const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const GENRES = { action: "Action", adventure: "Adventure", animation: "Animation", family: "Family",
  comedy: "Comedy", crime: "Crime", documentary: "Documentary", drama: "Drama",
  fantasy: "Fantasy", "film-noir": "Film noir", history: "History", horror: "Horror",
  musical: "Musical", mystery: "Mystery", romance: "Romance", scifi: "Sci-fi", thriller: "Thriller",
  war: "War", western: "Western" };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const thumb = (f, cls = "") => f.poster
  ? `<img class="${cls}" src="${esc(f.poster.replace("/w342/", "/w92/"))}" alt="" loading="lazy">`
  : `<div class="ph ${cls}">${esc((f.title || "?")[0])}</div>`;
const displayTitle = (f) => f.original_title && f.original_title !== f.title ? `${esc(f.title)} <small>(${esc(f.original_title)})</small>` : esc(f.title);
const fmtRuntime = (m) => (m ? (m >= 60 ? `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}` : `${m} min`) : "");
const years = (f) => (f.year ? (f.year_end && f.year_end !== f.year ? `${f.year}–${f.status === "Returning Series" ? "" : f.year_end}` : `${f.year}`) : "");
const seasons = (f) => (f.n_seasons ? `${f.n_seasons} season${f.n_seasons > 1 ? "s" : ""}` : "");

// ---------------------------------------------------------------- the two modes
// Each mode keeps its own entries and results: switching back and forth loses nothing.
const MODES = {
  movies: {
    noun: "movie", nouns: "movies", tmdbPath: "movie",
    label: "Movies you liked", placeholder: "Movie title…", button: "Find movies",
    tagline: "Enter movies you liked and get movies in the same style.",
    search: "/api/search", recommend: "/api/recommend",
    keyOf: (f) => (f.movie_id != null ? `m${f.movie_id}` : `t${f.tmdb_id}`),
    body: (items) => ({
      movie_ids: items.filter((f) => f.movie_id != null).map((f) => f.movie_id),
      tmdb_ids: items.filter((f) => f.movie_id == null).map((f) => f.tmdb_id),
    }),
    people: (f) => f.directors,
    facts: (f) => [f.year, fmtRuntime(f.runtime)],
  },
  series: {
    noun: "show", nouns: "shows", tmdbPath: "tv",
    label: "TV shows you liked", placeholder: "Show title…", button: "Find shows",
    tagline: "Enter TV shows you liked and get shows in the same style.",
    search: "/api/series/search", recommend: "/api/series/recommend",
    keyOf: (f) => `t${f.tmdb_id}`,
    body: (items) => ({ tmdb_ids: items.map((f) => f.tmdb_id) }),
    people: (f) => f.creators,
    facts: (f) => [years(f), seasons(f)],
  },
};
for (const [name, m] of Object.entries(MODES)) {
  Object.assign(m, {
    name, chosen: new Map(), catalogInfo: "", warning: "",
    slotsEl: $(`.slots[data-mode="${name}"]`), resultsEl: $(`.results[data-mode="${name}"]`),
  });
}
let mode = MODES.movies;

function setMode(name) {
  mode = MODES[name] || MODES.movies;
  for (const b of $$(".modes button")) b.setAttribute("aria-selected", String(b.dataset.mode === mode.name));
  for (const el of $$(".slots, .results")) el.hidden = el.dataset.mode !== mode.name;
  $("#label").textContent = mode.label;
  $("#tagline").textContent = mode.tagline;
  $("#go").textContent = mode.button;
  $("#out").hidden = !mode.resultsEl.innerHTML;
  $("#warning").textContent = mode.warning;
  $("#warning").hidden = !mode.warning;
  document.title = mode.name === "series" ? "watch-this · TV shows" : "watch-this";
  history.replaceState(null, "", mode.name === "series" ? "#series" : location.pathname);
}

// ---------------------------------------------------------------- "liked" boxes
function addEmptySlot(m, focus = false) {
  const node = $("#slot-empty").content.firstElementChild.cloneNode(true);
  $("input", node).placeholder = m.placeholder;
  m.slotsEl.appendChild(node);
  wireSlot(m, node);
  if (focus) $("input", node).focus();
}

function wireSlot(m, slot) {
  const input = $("input", slot);
  const list = $(".suggestions", slot);
  let items = [], active = -1, timer, seq = 0;

  let noMatch = false;
  const render = () => {
    if (noMatch) {
      list.innerHTML = `<li class="none" aria-disabled="true">No ${m.noun} found${m.catalogInfo}.</li>`;
      list.hidden = false;
      return;
    }
    list.innerHTML = items.map((f, i) => {
      const who = m.people(f);
      return `
      <li role="option" aria-selected="${i === active}" data-i="${i}">
        ${thumb(f)}<span><b>${displayTitle(f)}</b><br><small>${f.year ?? ""}${who?.length ? " · " + esc(who[0]) : ""}${f.external ? " · via TMDB" : ""}</small></span>
      </li>`;
    }).join("");
    list.hidden = items.length === 0;
  };
  const pick = (f) => {
    if (!f || m.chosen.has(m.keyOf(f))) { input.value = ""; items = []; render(); return; }
    m.chosen.set(m.keyOf(f), f);
    fillSlot(m, slot, f);
    addEmptySlot(m, true);
  };

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (q.length < 2) { items = []; noMatch = false; render(); return; }
    timer = setTimeout(async () => {
      const my = ++seq;
      const r = await fetch(`${m.search}?q=${encodeURIComponent(q)}`);
      if (my !== seq || !r.ok) return;
      items = (await r.json()).filter((f) => !m.chosen.has(m.keyOf(f)));
      noMatch = items.length === 0;
      active = items.length ? 0 : -1;
      render();
    }, 150);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" && items.length) { active = (active + 1) % items.length; render(); e.preventDefault(); }
    else if (e.key === "ArrowUp" && items.length) { active = (active - 1 + items.length) % items.length; render(); e.preventDefault(); }
    else if (e.key === "Enter" && !list.hidden) { e.preventDefault(); pick(items[active]); }
    else if (e.key === "Escape") { items = []; noMatch = false; render(); }
  });
  input.addEventListener("blur", () => setTimeout(() => { list.hidden = true; }, 150));
  input.addEventListener("focus", () => { if (items.length || noMatch) list.hidden = false; });
  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li");
    if (li && li.dataset.i !== undefined) { e.preventDefault(); pick(items[+li.dataset.i]); }
  });
}

function fillSlot(m, slot, f) {
  slot.className = "slot filled";
  slot.innerHTML = `${thumb(f)}<span class="t"><b>${displayTitle(f)}</b><small>${m.facts(f).filter(Boolean).join(" · ")}</small></span>
    <button type="button" title="Remove" aria-label="Remove">×</button>`;
  $("button", slot).addEventListener("click", () => { m.chosen.delete(m.keyOf(f)); slot.remove(); });
}

// ---------------------------------------------------------------- recommendations
$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const m = mode;
  if (m.chosen.size === 0) { $("input", m.slotsEl)?.focus(); return; }
  const btn = $("#go");
  btn.disabled = true; btn.textContent = "Searching…";
  try {
    const r = await fetch(m.recommend, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ n: 100, ...m.body([...m.chosen.values()]) }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Error");
    showResults(m, data);
  } catch (err) {
    m.resultsEl.innerHTML = `<p class="empty-msg">${esc(err.message)}</p>`;
    if (m === mode) $("#out").hidden = false;
  } finally {
    btn.disabled = false; btn.textContent = mode.button;
  }
});

function showResults(m, data) {
  if (!data.results.length) {
    m.resultsEl.innerHTML = `<p class="empty-msg">No ${m.noun} is close enough in style. Try other ${m.nouns}.</p>`;
  } else {
    m.resultsEl.innerHTML = data.results.map((f) => `
    <a class="card" ${f.tmdb_id ? `href="https://www.themoviedb.org/${m.tmdbPath}/${f.tmdb_id}" target="_blank" rel="noopener"` : ""}>
      ${f.poster ? `<img class="poster" src="${esc(f.poster)}" alt="" loading="lazy">` : `<div class="ph">${esc(f.title[0])}</div>`}
      <div class="body">
        <h3>${displayTitle(f)}</h3>
        <div class="meta">${[...m.facts(f), f.genres.slice(0, 3).map((g) => GENRES[g] || g).join(", ")].filter(Boolean).join(" · ")}</div>
        ${f.overview ? `<div class="ov">${esc(f.overview)}</div>` : ""}
        <div class="because">Because you liked <b>${esc(f.because)}</b>${f.shared?.length ? ` · in common: ${f.shared.map(esc).join(", ")}` : ""}</div>
        <div class="badges">${f.discovery ? `<span class="badge disc" title="Lesser-known ${m.noun}, suggested for variety">discovery</span>` : ""}</div>
      </div>
    </a>`).join("");
  }
  if (m !== mode) return;
  $("#out").hidden = false;
  $("#out").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- start-up
for (const b of $$(".modes button")) b.addEventListener("click", () => setMode(b.dataset.mode));
for (const m of Object.values(MODES)) addEmptySlot(m);
setMode(location.hash === "#series" ? "series" : "movies");

const showWarning = (m, text) => { m.warning = text; if (m === mode) setMode(m.name); };

fetch("/api/status").then((r) => r.json()).then((s) => {
  const m = MODES.movies;
  if (s.movies && !s.tmdb_search) m.catalogInfo = ` in the catalog (${s.movies.toLocaleString("en-US")} movies${s.year_max ? `, up to ${s.year_max}` : ""}). Add a TMDB key to search all movies`;
  if (s.detail) showWarning(m, s.detail);
  else if (!s.enriched) showWarning(m, "Catalog without TMDB data: no posters or synopses (see README).");
}).catch(() => {});

// The toggle only appears when the server has the TV show mode (watchthis/series).
fetch("/api/series/status").then(async (r) => {
  if (r.status === 404) { if (mode.name === "series") setMode("movies"); return; }
  $(".modes").hidden = false;
  const s = await r.json();
  const m = MODES.series;
  if (s.detail) showWarning(m, s.detail);
  else if (s.series && !s.tmdb_search) m.catalogInfo = ` in the catalog (${s.series.toLocaleString("en-US")} shows)`;
}).catch(() => {});
