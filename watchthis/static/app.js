const $ = (s, el = document) => el.querySelector(s);
const slotsEl = $("#slots");
const chosen = new Map(); // key -> movie (key = catalog id, or "t<TMDB id>" outside the catalog)
const keyOf = (f) => (f.movie_id != null ? `m${f.movie_id}` : `t${f.tmdb_id}`);
let catalogInfo = "";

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

// ---------------------------------------------------------------- "liked movie" boxes
function addEmptySlot(focus = false) {
  const node = $("#slot-empty").content.firstElementChild.cloneNode(true);
  slotsEl.appendChild(node);
  wireSlot(node);
  if (focus) $("input", node).focus();
}

function wireSlot(slot) {
  const input = $("input", slot);
  const list = $(".suggestions", slot);
  let items = [], active = -1, timer, seq = 0;

  let noMatch = false;
  const render = () => {
    if (noMatch) {
      list.innerHTML = `<li class="none" aria-disabled="true">No movie found${catalogInfo}.</li>`;
      list.hidden = false;
      return;
    }
    list.innerHTML = items.map((f, i) => `
      <li role="option" aria-selected="${i === active}" data-i="${i}">
        ${thumb(f)}<span><b>${displayTitle(f)}</b><br><small>${f.year ?? ""}${f.directors?.length ? " · " + esc(f.directors[0]) : ""}${f.external ? " · via TMDB" : ""}</small></span>
      </li>`).join("");
    list.hidden = items.length === 0;
  };
  const pick = (f) => {
    if (!f || chosen.has(keyOf(f))) { input.value = ""; items = []; render(); return; }
    chosen.set(keyOf(f), f);
    fillSlot(slot, f);
    addEmptySlot(true);
  };

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (q.length < 2) { items = []; noMatch = false; render(); return; }
    timer = setTimeout(async () => {
      const my = ++seq;
      const r = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
      if (my !== seq || !r.ok) return;
      items = (await r.json()).filter((f) => !chosen.has(keyOf(f)));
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

function fillSlot(slot, f) {
  slot.className = "slot filled";
  slot.innerHTML = `${thumb(f)}<span class="t"><b>${displayTitle(f)}</b><small>${[f.year, fmtRuntime(f.runtime)].filter(Boolean).join(" · ")}</small></span>
    <button type="button" title="Remove" aria-label="Remove">×</button>`;
  $("button", slot).addEventListener("click", () => { chosen.delete(keyOf(f)); slot.remove(); });
}

// ---------------------------------------------------------------- recommendations
$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (chosen.size === 0) { $("#slots input")?.focus(); return; }
  const btn = $("#go");
  btn.disabled = true; btn.textContent = "Searching…";
  try {
    const r = await fetch("/api/recommend", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        n: 24,
        movie_ids: [...chosen.values()].filter((f) => f.movie_id != null).map((f) => f.movie_id),
        tmdb_ids: [...chosen.values()].filter((f) => f.movie_id == null).map((f) => f.tmdb_id),
      }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Error");
    showResults(data);
  } catch (err) {
    $("#out").hidden = false;
    $("#results").innerHTML = `<p class="empty-msg">${esc(err.message)}</p>`;
  } finally {
    btn.disabled = false; btn.textContent = "Find movies";
  }
});

function showResults(data) {
  $("#out").hidden = false;
  if (!data.results.length) {
    $("#results").innerHTML = `<p class="empty-msg">No movie is close enough in style. Try other movies.</p>`;
    return;
  }
  $("#results").innerHTML = data.results.map((f) => `
    <a class="card" ${f.tmdb_id ? `href="https://www.themoviedb.org/movie/${f.tmdb_id}" target="_blank" rel="noopener"` : ""}>
      ${f.poster ? `<img class="poster" src="${esc(f.poster)}" alt="" loading="lazy">` : `<div class="ph">${esc(f.title[0])}</div>`}
      <div class="body">
        <h3>${displayTitle(f)}</h3>
        <div class="meta">${[f.year, fmtRuntime(f.runtime), f.genres.slice(0, 3).map((g) => GENRES[g] || g).join(", ")].filter(Boolean).join(" · ")}</div>
        ${f.overview ? `<div class="ov">${esc(f.overview)}</div>` : ""}
        <div class="because">Because you liked <b>${esc(f.because)}</b>${f.shared?.length ? ` · in common: ${f.shared.map(esc).join(", ")}` : ""}</div>
        <div class="badges">${f.discovery ? `<span class="badge disc" title="Lesser-known movie, suggested for variety">discovery</span>` : ""}</div>
      </div>
    </a>`).join("");
  $("#out").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- start-up
addEmptySlot();
fetch("/api/status").then((r) => r.json()).then((s) => {
  if (s.movies && !s.tmdb_search) catalogInfo = ` in the catalog (${s.movies.toLocaleString("en-US")} movies${s.year_max ? `, up to ${s.year_max}` : ""}). Add a TMDB key to search all movies`;
  if (s.detail) { $("#warning").textContent = s.detail; $("#warning").hidden = false; return; }
  if (!s.enriched) {
    $("#warning").textContent = "Catalog without TMDB data: no posters or synopses (see README).";
    $("#warning").hidden = false;
  }
}).catch(() => {});
