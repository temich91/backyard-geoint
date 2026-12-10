import { matchLocations, pinOffsets } from "./geo.mjs";

// Leaflet нужен только в развёрнутом режиме. Сбой CDN не мешает загрузке стола.
export async function prepareFlatMap() {
  const cdn = "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/";
  const styles = document.createElement("link");
  styles.rel = "stylesheet";
  styles.href = `${cdn}leaflet.css`;
  styles.integrity = "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=";
  styles.crossOrigin = "anonymous";
  const styled = new Promise((resolve, reject) => {
    styles.onload = resolve;
    styles.onerror = reject;
    document.head.append(styles);
  });
  try {
    const [leaflet] = await Promise.all([import(`${cdn}leaflet-src.esm.js`), styled]);
    return (host, options) => createFlatMap(leaflet, host, options);
  } catch (error) {
    styles.remove();
    throw error;
  }
}

function createFlatMap(L, host, { onPick, onStatus, reducedMotion }) {
  const map = L.map(host, {
    attributionControl: false, zoomControl: false, trackResize: false,
    zoomAnimation: !reducedMotion, fadeAnimation: !reducedMotion, inertia: !reducedMotion,
  }).setView([54.77, 56.06], 13);
  L.control.zoom({ position: "topright", zoomInTitle: "Приблизить", zoomOutTitle: "Отдалить" }).addTo(map);

  let loaded, failed;
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19 }).on({
    loading() { loaded = failed = 0; },
    tileload() { if (++loaded === 1) onStatus(""); },
    tileerror() { failed++; },
    load() {
      onStatus(!failed ? "" : loaded ? "Часть подложки карты недоступна" : "Подложка недоступна — показана координатная сетка");
    },
  }).addTo(map);

  const layer = L.layerGroup().addTo(map);
  const stems = L.layerGroup().addTo(map);
  const pins = new Map();
  let points = [];
  function layoutPins() {
    stems.clearLayers();
    const anchors = points.map(point => map.project(point).round());
    const offsets = pinOffsets(anchors);
    [...pins.values()].forEach((marker, index) => {
      const { x, y } = offsets[index];
      const { style } = marker.getElement();
      style.setProperty("--pin-x", `${x}px`);
      style.setProperty("--pin-y", `${y}px`);
      if (!x && !y) return;
      const from = points[index], to = map.unproject(anchors[index].add([x, y]));
      L.polyline([from, to], { interactive: false, color: "#67442d", weight: 2 }).addTo(stems);
      L.circleMarker(from, { interactive: false, stroke: false, fillColor: "#67442d", fillOpacity: 1, radius: 2 }).addTo(stems);
    });
  }
  map.on("zoomend", layoutPins);

  function fit() {
    if (!points.length) return;
    const { x, y } = map.getSize();
    const side = Math.min(62, x * .18);
    map.fitBounds(points, {
      maxZoom: 17, animate: false,
      paddingTopLeft: [side, Math.min(104, y * .23)],
      paddingBottomRight: [side, Math.min(164, y * .34)],
    });
  }

  function resize() {
    if (host.clientWidth && host.clientHeight) map.invalidateSize();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(host);

  return {
    resize,
    fit,
    setMatches(matches) {
      layer.clearLayers();
      pins.clear();
      points = matchLocations(matches);
      matches.forEach(({ rank }, i) => {
        const title = `Вариант ${rank}`;
        const number = document.createElement("span");
        number.textContent = String(rank).padStart(2, "0");
        const icon = L.divIcon({
          html: number, className: rank === 1 ? "map-pin is-best" : "map-pin",
          iconSize: [32, 32], iconAnchor: [16, 16],
        });
        const marker = L.marker(points[i], { icon, title }).on("click", () => onPick(rank)).addTo(layer);
        const element = marker.getElement();
        element.setAttribute("aria-label", title);
        element.setAttribute("aria-pressed", "false");
        element.addEventListener("keydown", event => {
          if (event.key !== " " && event.key !== "Enter") return;
          event.preventDefault();
          onPick(rank);
        });
        pins.set(rank, marker);
      });
      fit();
      layoutPins();
    },
    select(rank) {
      for (const [candidate, marker] of pins) {
        const selected = candidate === rank;
        marker.getElement().setAttribute("aria-pressed", String(selected));
        marker.setZIndexOffset(selected ? 1000 : 0);
      }
    },
    remove() {
      observer.disconnect();
      map.remove();
    },
  };
}
