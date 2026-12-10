import { createComparison } from "./comparison.js";
import { creditsPlayer } from "./credits/player.js";

const byId = id => document.getElementById(id);
const form = byId("upload-panel");
const input = byId("file");
const stage = byId("stage");
const upload = byId("upload-screen");
const sceneHost = byId("viewport");
const mapView = byId("map-view");
const mapHost = byId("map-canvas");
const mapToggle = byId("map-toggle");
const comparisonDialog = byId("comparison");
const resultsPreview = byId("results-preview");
const comparison = createComparison(comparisonDialog);
const deskHint = byId("gesture").textContent;
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
let sceneModule, flatMapFactory, desk, run, sceneBroken = false;
const player = creditsPlayer({
  showTour: tour => desk?.showTour(tour),
  redraw: () => desk?.redraw(),
  restoreFocus: () => byId(byId("authors-key").hidden ? "stage-title" : "authors-key").focus({ preventScroll: true }),
  reducedMotion: motion,
});
const searchPhotos = () => (run?.matches || []).map(match => match.photo).filter(Boolean);
let previewUrl;
const previews = [
  { frame: byId("upload-preview"), image: byId("upload-photo") },
  { frame: resultsPreview, image: byId("results-photo") },
];

function preloadScene() {
  if (!sceneModule) {
    sceneModule = import("./scene.js").catch(error => {
      sceneModule = undefined;
      throw error;
    });
  }
  return sceneModule;
}

function syncPreview(file) {
  const previousUrl = previewUrl;
  const url = file ? URL.createObjectURL(file) : undefined;
  previewUrl = url;
  for (const { frame, image } of previews) {
    frame.hidden = true;
    if (url) {
      image.src = url;
      void image.decode().then(() => {
        if (previewUrl === url) frame.hidden = false;
      }).catch(() => {});
    } else image.removeAttribute("src");
  }
  if (previousUrl) URL.revokeObjectURL(previousUrl);
}

function syncFile() {
  const file = input.files[0];
  syncPreview(file);
  byId("filename").textContent = file?.name || "До 15 МБ";
  byId("search").disabled = !file;
  byId("upload-status").textContent = "";
  if (file && !sceneBroken) void preloadScene().catch(() => {});
}
input.addEventListener("change", syncFile);
syncFile();

function showStage() {
  stage.inert = false;
  stage.removeAttribute("aria-hidden");
  document.body.classList.add("is-open");
  byId("stage-title").focus({ preventScroll: true });
  upload.inert = true;
  upload.setAttribute("aria-hidden", "true");
}

function selectMatch(rank) {
  if (run) run.selectedRank = rank;
  desk?.select(rank);
  run?.flatMap?.select(rank);
}

function closeDetail() {
  byId("detail").hidden = true;
  byId("detail-photo").removeAttribute("src");
  selectMatch(undefined);
  byId("ranks").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
}

function openDetail(rank) {
  const match = run?.matches?.find(item => item.rank === rank);
  if (!match) return;
  selectMatch(rank);
  for (const button of byId("ranks").children) button.setAttribute("aria-pressed", String(Number(button.dataset.rank) === rank));
  byId("detail-title").textContent = `Вариант ${String(rank).padStart(2, "0")}`;
  byId("detail-meta").textContent = `${match.lat.toFixed(5)}, ${match.lon.toFixed(5)} · сходство ${match.similarity.toFixed(3)}`;
  const photo = byId("detail-photo");
  photo.hidden = true;
  byId("detail-missing").hidden = !!match.photo;
  if (match.photo) photo.src = match.photo;
  else photo.removeAttribute("src");
  byId("detail-source").hidden = !match.source;
  if (match.source) byId("detail-source").href = match.source;
  else byId("detail-source").removeAttribute("href");
  byId("detail").hidden = false;
}

byId("detail-photo").addEventListener("load", event => {
  if (event.currentTarget.hasAttribute("src")) event.currentTarget.hidden = false;
});
byId("detail-photo").addEventListener("error", event => {
  if (!event.currentTarget.hasAttribute("src")) return;
  event.currentTarget.hidden = true;
  byId("detail-missing").hidden = false;
});
byId("close-detail").addEventListener("click", () => {
  const selected = byId("ranks").querySelector('[aria-pressed="true"]');
  closeDetail();
  selected?.focus();
});

function syncAttribution() {
  byId("attribution").hidden = mapView.hidden && !(run?.ready && run.matches?.length);
}

function showFallback() {
  if (run) run.ready = false;
  byId("scene-fallback").hidden = false;
  byId("lamp-key").hidden = byId("authors-key").hidden = true;
  byId("overhead").hidden = byId("gesture").hidden = byId("map-note").hidden = true;
  syncAttribution();
}

function plotDesk(current) {
  if (current !== run || !current.ready || !current.matches?.length) return;
  syncAttribution();
  byId("map-note").textContent = "Подложка карты загружается…";
  byId("map-note").hidden = false;
  desk.setMatches(current.matches);
  desk.select(current.selectedRank);
}

function mapStatus(text) {
  const note = byId("flat-map-note");
  note.textContent = text;
  note.hidden = !text;
}

function plotFlatMap(current) {
  if (current !== run || mapView.hidden || !current.flatMap || !current.matches?.length) return;
  // Повторное открытие не сбрасывает масштаб и положение карты.
  if (!current.mapPlotted) {
    current.flatMap.setMatches(current.matches);
    current.flatMap.select(current.selectedRank);
    current.mapPlotted = true;
  }
  byId("map-fit").hidden = false;
}

async function openFlatMap(current) {
  if (!current.flatMap) {
    mapStatus("Загружаем карту…");
    try {
      flatMapFactory ??= import("./flat-map.js").then(({ prepareFlatMap }) => prepareFlatMap()).catch(error => {
        flatMapFactory = undefined;
        throw error;
      });
      const createFlatMap = await flatMapFactory;
      if (current !== run || mapView.hidden) return;
      current.flatMap ??= createFlatMap(mapHost, { onPick: openDetail, onStatus: mapStatus, reducedMotion: motion.matches });
    } catch {
      if (current === run && !mapView.hidden) mapStatus("Не удалось загрузить карту. Список совпадений по-прежнему доступен.");
      return;
    }
  }
  current.flatMap.resize();
  plotFlatMap(current);
  if (document.activeElement === mapToggle) mapHost.focus({ preventScroll: true });
}

function syncDeskVisibility() {
  desk?.setVisible(mapView.hidden && !comparisonDialog.open);
}

function setMapMode(expanded, focus = true) {
  if (expanded && !run) return;
  stage.classList.toggle("is-map", expanded);
  mapView.hidden = !expanded;
  syncDeskVisibility();
  mapToggle.textContent = expanded ? "К столу" : "Развернуть карту";
  mapToggle.setAttribute("aria-expanded", String(expanded));
  byId("stage-title").textContent = expanded ? "Карта поиска" : "Стол поиска";
  byId("map-gesture").hidden = !expanded;
  byId("map-fit").hidden = true;
  syncAttribution();
  if (focus) mapToggle.focus({ preventScroll: true });
  if (expanded) void openFlatMap(run);
}

async function openScene(current) {
  if (sceneBroken) { showFallback(); return; }
  try {
    if (!desk) {
      const { createDesk } = await preloadScene();
      if (current !== run) return;
      desk = createDesk(sceneHost, {
        onPick: openDetail,
        onExpandMap: () => setMapMode(true),
        onLight(enabled) {
          byId("authors-key").hidden = enabled;
          byId("lamp-key").setAttribute("aria-pressed", String(enabled));
          byId("gesture").textContent = enabled ? deskHint : "Нажмите на надпись «Авторы» на столе";
          if (!enabled) void player.prepare(searchPhotos()).catch(() => {});
        },
        onAuthors: () => player.open(searchPhotos()),
        onMap(loaded, total) {
          const note = byId("map-note");
          note.hidden = loaded > 0 && loaded === total;
          note.textContent = loaded ? "Часть карты недоступна" : "Подложка недоступна — показана координатная сетка";
        },
        onLost() {
          sceneBroken = true;
          player.close();
          desk = undefined;
          sceneHost.replaceChildren();
          showFallback();
        },
      });
    }
    if (current !== run) return;
    syncDeskVisibility();
    desk.open(motion.matches);
    current.ready = true;
    byId("lamp-key").hidden = byId("overhead").hidden = byId("gesture").hidden = false;
    plotDesk(current);
  } catch {
    if (current !== run) return;
    showFallback();
  }
}

function renderRanks(matches) {
  const container = byId("ranks");
  for (const match of matches) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "rank";
    button.dataset.rank = match.rank;
    button.textContent = `№${String(match.rank).padStart(2, "0")}`;
    button.setAttribute("aria-label", `Вариант ${match.rank}`);
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => openDetail(match.rank));
    container.append(button);
  }
  byId("results").hidden = !matches.length;
}

function enterDesk(message) {
  const current = { controller: new AbortController(), ready: false };
  run = current;
  byId("scene-fallback").hidden = true;
  mapToggle.hidden = false;
  byId("stage-status").textContent = message;
  showStage();
  void openScene(current);
  return current;
}

byId("explore").addEventListener("click", () => {
  if (!run) enterDesk("");
});
byId("lamp-key").addEventListener("click", () => desk?.toggleLight());
byId("authors-key").addEventListener("click", () => player.open(searchPhotos()));

form.addEventListener("submit", async event => {
  event.preventDefault();
  const file = input.files[0];
  if (!file || run) return;
  if (file.size > 15 * 1024 * 1024) {
    byId("upload-status").textContent = "Размер фото должен быть не больше 15 МБ.";
    return;
  }
  const current = enterDesk("Сравниваем снимок с уличными кадрами…");
  const data = new FormData();
  data.append("file", file);
  try {
    const response = await fetch("/api/locate", { method: "POST", body: data, signal: current.controller.signal });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Поиск не удался. Попробуйте другое фото.");
    if (current !== run) return;
    current.matches = payload.matches;
    renderRanks(current.matches);
    byId("stage-status").textContent = current.matches.length ? `Найдено вариантов: ${current.matches.length}.` : "Совпадений не найдено.";
    plotDesk(current);
    plotFlatMap(current);
  } catch (error) {
    if (current !== run) return;
    byId("stage-status").textContent = error instanceof TypeError ? "Не удалось связаться с сервером." : error.message;
  }
});

byId("overhead").addEventListener("click", () => desk?.overhead());
mapToggle.addEventListener("click", () => setMapMode(mapView.hidden));
byId("map-fit").addEventListener("click", () => run?.flatMap?.fit());
resultsPreview.addEventListener("click", () => {
  if (!previewUrl || !run?.matches?.length) return;
  comparison.open(previewUrl, run.matches, run.selectedRank);
  syncDeskVisibility();
});
comparisonDialog.addEventListener("close", () => {
  syncDeskVisibility();
  if (!comparisonDialog.open) resultsPreview.focus({ preventScroll: true });
});
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || mapView.hidden || comparisonDialog.open || event.defaultPrevented) return;
  event.preventDefault();
  setMapMode(false);
});
byId("back").addEventListener("click", () => {
  run?.controller.abort();
  run?.flatMap?.remove();
  run = undefined;
  closeDetail();
  desk?.stop();
  setMapMode(false, false);
  mapToggle.hidden = true;
  byId("lamp-key").hidden = byId("authors-key").hidden = true;
  byId("ranks").replaceChildren();
  byId("results").hidden = byId("overhead").hidden = byId("gesture").hidden = byId("attribution").hidden = byId("map-note").hidden = true;
  form.reset();
  syncFile();
  upload.inert = false;
  upload.removeAttribute("aria-hidden");
  document.body.classList.remove("is-open");
  input.focus({ preventScroll: true });
  stage.inert = true;
  stage.setAttribute("aria-hidden", "true");
});
