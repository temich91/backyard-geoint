/* Backyard Geoint: демонстрационная карта, поиск и вспомогательные элементы страницы. */

const TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const OSM = '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';

/* ---------- Демонстрационная карта ---------- */

const demoPoints = [
  [54.72234, 55.92527],
  [54.72318, 55.92631],
  [54.72154, 55.92655],
  [54.72374, 55.92391],
  [54.72095, 55.92354],
];

const demoMap = L.map("demo-map", {
  center: [54.7223, 55.9253],
  zoom: 16,
  zoomControl: false,
  attributionControl: false,
  dragging: false,
  scrollWheelZoom: false,
  doubleClickZoom: false,
  boxZoom: false,
  keyboard: false,
  touchZoom: false,
});
L.tileLayer(TILES, { attribution: OSM }).addTo(demoMap);

demoPoints.forEach((point, index) => {
  const icon = L.divIcon({
    className: "demo-marker",
    html: `<span class="demo-pin${index === 0 ? " demo-pin--best" : ""}">${index + 1}</span>`,
    iconSize: [28, 36],
    iconAnchor: [14, 34],
  });
  L.marker(point, { icon, interactive: false }).addTo(demoMap);
});
demoMap.fitBounds(demoPoints, { padding: [36, 36] });

/* ---------- Основная карта ---------- */

const map = L.map("map").setView([54.77, 56.06], 13);
map.attributionControl.setPrefix(false);
L.tileLayer(TILES, { attribution: OSM }).addTo(map);

const layer = L.layerGroup().addTo(map);
const stacked = window.matchMedia("(max-width: 900px)");
const form = document.getElementById("bar");
const fileInput = document.getElementById("file");
const queryPreview = document.getElementById("query-preview");
const queryPhoto = document.getElementById("query-photo");
const statusText = document.getElementById("status");
const list = document.getElementById("matches");
const count = document.getElementById("count");
const empty = document.getElementById("empty");
const addressCredit = document.getElementById("address-credit");
const go = document.getElementById("go");
const settings = document.getElementById("settings");
const candidates = document.getElementById("candidates");
const minSimilarity = document.getElementById("min-similarity");
const maxPopupWidth = 400;
let selected = null;
let addressLookup;
let previewUrl;

function resizePopups() {
  const { x, y } = map.getSize();
  const style = map.getContainer().style;
  style.setProperty("--popup-width", `${Math.max(1, Math.min(maxPopupWidth, x - 72))}px`);
  style.setProperty("--popup-photo-height", `${Math.max(1, Math.min(360, y - 128))}px`);
  if (selected?.marker.isPopupOpen()) selected.marker.getPopup().update();
}
map.on("resize", resizePopups);
resizePopups();

fileInput.addEventListener("change", () => {
  queryPreview.hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = fileInput.files[0];
  previewUrl = file ? URL.createObjectURL(file) : undefined;
  if (previewUrl) queryPhoto.src = previewUrl;
  else queryPhoto.removeAttribute("src");
});
queryPhoto.addEventListener("load", () => { queryPreview.hidden = !previewUrl; });
queryPhoto.addEventListener("error", () => { queryPreview.hidden = true; });

function selectResult(entry) {
  if (selected) {
    selected.button.removeAttribute("aria-current");
    selected.marker.getElement().classList.remove("is-active");
    selected.marker.setZIndexOffset(selected.baseZIndex);
  }
  selected = entry;
  if (selected) {
    selected.button.setAttribute("aria-current", "true");
    selected.marker.getElement().classList.add("is-active");
    selected.marker.setZIndexOffset(selected.baseZIndex + 500);
  }
}

function makePopup(m, marker) {
  const popup = document.createElement("div");
  popup.className = "popup-body";
  const title = document.createElement("strong");
  title.textContent = `Вариант ${m.rank}`;
  popup.append(title, document.createElement("br"), `Сходство: ${m.similarity}`, document.createElement("br"));
  if (m.photo) {
    const photo = document.createElement("img");
    photo.className = "popup-photo";
    photo.alt = `Фото из базы: вариант ${m.rank}`;
    photo.addEventListener("load", () => marker.getPopup().update(), { once: true });
    photo.addEventListener("error", () => {
      photo.replaceWith("Фото из базы недоступно");
      marker.getPopup().update();
    }, { once: true });
    photo.src = m.photo;
    popup.append(photo);
  } else {
    popup.append("Фото из базы недоступно");
  }
  return popup;
}

function addMatch(m, addressesEnabled) {
  const point = [m.lat, m.lon];
  const pin = document.createElement("span");
  pin.className = "map-pin";
  const needle = document.createElement("span");
  needle.className = "pin-needle";
  const cap = document.createElement("span");
  cap.className = "pin-cap";
  cap.textContent = m.rank;
  pin.append(needle, cap);
  const icon = L.divIcon({
    className: m.rank === 1 ? "match-marker is-best" : "match-marker",
    iconSize: [32, 39],
    iconAnchor: [14, 34],
    popupAnchor: [0, -30],
    html: pin,
  });
  const baseZIndex = m.rank === 1 ? 1000 : 0;
  const marker = L.marker(point, {
    icon,
    title: `Вариант ${m.rank}`,
    zIndexOffset: baseZIndex,
  }).addTo(layer);
  let popup;
  marker.bindPopup(() => (popup ??= makePopup(m, marker)), {
    maxWidth: maxPopupWidth,
    autoPanPadding: [10, 10],
  });

  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "result";
  const rank = document.createElement("span");
  rank.className = "rank";
  rank.setAttribute("aria-hidden", "true");
  rank.textContent = m.rank;
  const info = document.createElement("span");
  const label = document.createElement("span");
  label.className = "result-label";
  label.textContent = `Вариант ${m.rank}`;
  if (m.rank === 1) {
    const best = document.createElement("span");
    best.className = "best";
    best.textContent = "Лучшее совпадение";
    label.append(best);
  }
  const address = document.createElement("span");
  address.className = "address";
  address.textContent = addressesEnabled ? "Уточняем адрес…" : "Определение адресов отключено";
  const score = document.createElement("span");
  score.className = "score";
  score.textContent = `Сходство: ${m.similarity}`;
  info.append(label, address, score);
  button.append(rank, info);
  item.append(button);
  list.append(item);

  const entry = { button, marker, baseZIndex };
  marker.on("popupopen", () => {
    selectResult(entry);
    if (!stacked.matches) button.scrollIntoView({ block: "nearest" });
  });
  button.addEventListener("click", () => {
    if (stacked.matches) map.getContainer().scrollIntoView({ block: "nearest" });
    map.panTo(point, { animate: false });
    marker.openPopup();
  });
  return { point, address };
}

async function loadAddresses(entries, signal) {
  for (const { point: [lat, lon], address } of entries) {
    if (signal.aborted) return;
    try {
      const params = new URLSearchParams({ lat, lon });
      const response = await fetch(`/api/address?${params}`, { signal });
      if (!response.ok) throw new Error();
      const result = await response.json();
      address.textContent = result.address || "Адрес не найден";
    } catch {
      if (signal.aborted) return;
      address.textContent = "Адрес недоступен";
    }
  }
}

function showEmpty(message) {
  empty.textContent = message;
  empty.hidden = false;
}

form.addEventListener("invalid", (event) => {
  if (settings.contains(event.target)) settings.open = true;
}, true);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const params = new URLSearchParams({ k: candidates.value });
  if (minSimilarity.value !== "") {
    params.set("min_similarity", String(minSimilarity.valueAsNumber));
  }
  addressLookup?.abort();
  selectResult(null);
  layer.clearLayers();
  list.replaceChildren();
  empty.hidden = true;
  count.hidden = true;
  addressCredit.hidden = true;
  statusText.textContent = "Ищем…";
  go.disabled = true;
  try {
    const response = await fetch(`/api/locate?${params}`, { method: "POST", body: new FormData(form) });
    if (!response.ok) {
      const { detail } = await response.json().catch(() => ({}));
      statusText.textContent = typeof detail === "string" ? detail : `Ошибка поиска (HTTP ${response.status})`;
      showEmpty("Не удалось получить результаты.");
      return;
    }
    const { matches, addresses_enabled: addressesEnabled } = await response.json();
    if (matches.length === 0) {
      statusText.textContent = "Совпадений не найдено";
      showEmpty(params.has("min_similarity") ? "Попробуйте снизить порог сходства." : "Попробуйте загрузить другое фото.");
      return;
    }
    const entries = matches.map((m) => addMatch(m, addressesEnabled));
    map.fitBounds(entries.map(({ point }) => point), { maxZoom: 17, padding: [40, 40] });
    count.textContent = matches.length;
    count.hidden = false;
    statusText.textContent = `Найдено: ${matches.length}. Лучшее сходство: ${matches[0].similarity}`;
    if (addressesEnabled) {
      addressCredit.hidden = false;
      addressLookup = new AbortController();
      void loadAddresses(entries, addressLookup.signal);
    }
  } catch {
    statusText.textContent = "Не удалось выполнить поиск. Попробуйте ещё раз.";
    showEmpty("Не удалось получить результаты.");
  } finally {
    go.disabled = false;
  }
});

/* ---------- Подсказка (?) ---------- */

const help = document.querySelector(".help");
const helpTrigger = help?.querySelector(".help__trigger");

function closeHelp() {
  help?.removeAttribute("data-open");
  helpTrigger?.setAttribute("aria-expanded", "false");
}

helpTrigger?.addEventListener("click", (event) => {
  event.stopPropagation();
  const open = help?.hasAttribute("data-open");
  if (open) help.removeAttribute("data-open");
  else help?.setAttribute("data-open", "");
  helpTrigger.setAttribute("aria-expanded", String(!open));
});
document.addEventListener("click", (event) => {
  if (help && !help.contains(event.target)) closeHelp();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeHelp();
});

/* ---------- 3D-демонстрация ---------- */

const desk3dLink = document.getElementById("desk3d-link");
const desk3dStage = document.getElementById("desk3d-stage");
const desk3dStart = document.getElementById("desk3d-start");
const desk3dUrl = `${location.protocol === "https:" ? "https:" : "http:"}//${location.hostname || "127.0.0.1"}:8002`;

if (desk3dLink) desk3dLink.href = desk3dUrl;

desk3dStart?.addEventListener("click", () => {
  if (!desk3dStage) return;
  const frame = document.createElement("iframe");
  frame.src = desk3dUrl;
  frame.title = "3D-демонстрация «Стол поиска»";
  frame.setAttribute("allow", "fullscreen");
  const note = document.createElement("p");
  note.className = "desk3d-loading";
  note.textContent = "Загружаем 3D-стол… Проверьте, что desk3d запущен на порту 8002.";
  desk3dStage.classList.add("is-live");
  desk3dStage.replaceChildren(frame, note);
  frame.addEventListener("load", () => note.remove(), { once: true });
  desk3dStart.disabled = true;
  desk3dStart.textContent = "3D-демо открыто";
});

/* ---------- Запасные варианты для снимков ---------- */

document.querySelectorAll(".js-photo").forEach((img) => {
  const markMissing = () => img.parentElement?.classList.add("is-missing");
  img.addEventListener("error", markMissing, { once: true });
  if (img.complete && img.naturalWidth === 0) markMissing();
});

/* ---------- Размеры карт ---------- */

window.addEventListener("resize", () => {
  demoMap.invalidateSize();
  map.invalidateSize();
});
