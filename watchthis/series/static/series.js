const $ = (s, el = document) => el.querySelector(s);
const slotsEl = $("#slots");
const chosen = new Map(); // clé « t<id TMDB> » -> série
const keyOf = (f) => `t${f.tmdb_id}`;
let catalogInfo = "";

const GENRES = { action: "Action", aventure: "Aventure", animation: "Animation", famille: "Famille",
  comedie: "Comédie", crime: "Policier", documentaire: "Documentaire", drame: "Drame",
  fantastique: "Fantastique", "film-noir": "Film noir", histoire: "Historique", horreur: "Horreur",
  musical: "Musical", mystere: "Mystère", romance: "Romance", sf: "SF", thriller: "Thriller",
  guerre: "Guerre", western: "Western" };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const thumb = (f, cls = "") => f.poster
  ? `<img class="${cls}" src="${esc(f.poster.replace("/w342/", "/w92/"))}" alt="" loading="lazy">`
  : `<div class="ph ${cls}">${esc((f.title || "?")[0])}</div>`;
const displayTitle = (f) => f.title_fr && f.title_fr !== f.title ? `${f.title_fr} <small>(${esc(f.title)})</small>` : esc(f.title);
const years = (f) => (f.year ? (f.year_end && f.year_end !== f.year ? `${f.year}–${f.status === "Returning Series" ? "" : f.year_end}` : `${f.year}`) : "");
const seasons = (f) => (f.n_seasons ? `${f.n_seasons} saison${f.n_seasons > 1 ? "s" : ""}` : "");
const fmtRuntime = (m) => (m ? (m >= 60 ? `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")}` : `${m} min`) : "");

// ---------------------------------------------------------------- encadrés « série aimée »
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
      list.innerHTML = `<li class="none" aria-disabled="true">Aucune série trouvée${catalogInfo}.</li>`;
      list.hidden = false;
      return;
    }
    list.innerHTML = items.map((f, i) => `
      <li role="option" aria-selected="${i === active}" data-i="${i}">
        ${thumb(f)}<span><b>${displayTitle(f)}</b><br><small>${f.year ?? ""}${f.creators?.length ? " · " + esc(f.creators[0]) : ""}${f.external ? " · via TMDB" : ""}</small></span>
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
      const r = await fetch(`/api/series/search?q=${encodeURIComponent(q)}`);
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
  slot.innerHTML = `${thumb(f)}<span class="t"><b>${displayTitle(f)}</b><small>${[years(f), seasons(f)].filter(Boolean).join(" · ")}</small></span>
    <button type="button" title="Retirer" aria-label="Retirer">×</button>`;
  $("button", slot).addEventListener("click", () => { chosen.delete(keyOf(f)); slot.remove(); });
}

// ---------------------------------------------------------------- recommandations
$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (chosen.size === 0) { $("#slots input")?.focus(); return; }
  const btn = $("#go");
  btn.disabled = true; btn.textContent = "Recherche…";
  try {
    const r = await fetch("/api/series/recommend", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ n: 24, tmdb_ids: [...chosen.values()].map((f) => f.tmdb_id) }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Erreur");
    showResults(data);
  } catch (err) {
    $("#out").hidden = false;
    $("#results").innerHTML = `<p class="empty-msg">${esc(err.message)}</p>`;
  } finally {
    btn.disabled = false; btn.textContent = "Trouver des séries";
  }
});

function showResults(data) {
  $("#out").hidden = false;
  if (!data.results.length) {
    $("#results").innerHTML = `<p class="empty-msg">Aucune série assez proche en style. Essaie avec d'autres séries.</p>`;
    return;
  }
  $("#results").innerHTML = data.results.map((f) => `
    <a class="card" ${f.tmdb_id ? `href="https://www.themoviedb.org/tv/${f.tmdb_id}" target="_blank" rel="noopener"` : ""}>
      ${f.poster ? `<img class="poster" src="${esc(f.poster)}" alt="" loading="lazy">` : `<div class="ph">${esc(f.title[0])}</div>`}
      <div class="body">
        <h3>${displayTitle(f)}</h3>
        <div class="meta">${[years(f), seasons(f), f.genres.slice(0, 3).map((g) => GENRES[g] || g).join(", ")].filter(Boolean).join(" · ")}</div>
        ${f.overview ? `<div class="ov">${esc(f.overview)}</div>` : ""}
        <div class="because">Parce que tu as aimé <b>${esc(f.because)}</b>${f.shared?.length ? ` · en commun : ${f.shared.map(esc).join(", ")}` : ""}</div>
        <div class="badges">${f.discovery ? `<span class="badge disc" title="Série moins connue, proposée pour varier">découverte</span>` : ""}</div>
      </div>
    </a>`).join("");
  $("#out").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- démarrage
addEmptySlot();
fetch("/api/series/status").then((r) => r.json()).then((s) => {
  if (s.detail) { $("#warning").textContent = s.detail; $("#warning").hidden = false; return; }
  if (s.series && !s.tmdb_search) catalogInfo = ` dans le catalogue (${s.series.toLocaleString("fr-FR")} séries)`;
}).catch(() => {});
