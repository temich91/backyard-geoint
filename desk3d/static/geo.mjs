// Web Mercator: одна и та же проекция используется для тайлов, карты и меток.
const tileSize = 256;
export const textureSize = { width: 1024, height: 660 };
export const paperSize = { width: 9.2, depth: 9.2 * textureSize.height / textureSize.width };
const clamp = (n, min, max) => Math.max(min, Math.min(max, n));

// Для обоих режимов оставляем близкие точки рядом даже у линии смены даты.
export function matchLocations(matches) {
  const anchor = matches[0]?.lon;
  return matches.map(({ lat, lon }) => {
    while (lon - anchor > 180) lon -= 360;
    while (lon - anchor < -180) lon += 360;
    return [lat, lon];
  });
}

function project([lat, lon]) {
  const radians = clamp(lat, -85.05112878, 85.05112878) * Math.PI / 180;
  return { x: (lon + 180) / 360, y: (1 - Math.asinh(Math.tan(radians)) / Math.PI) / 2 };
}

export function mapView(matches) {
  if (!matches.length) throw new Error("Для карты нужна хотя бы одна точка");
  const projected = matchLocations(matches).map(project);
  const west = Math.min(...projected.map(p => p.x));
  const east = Math.max(...projected.map(p => p.x));
  const north = Math.min(...projected.map(p => p.y));
  const south = Math.max(...projected.map(p => p.y));
  const { width, height } = textureSize;
  let zoom = 17;
  let world = tileSize * 2 ** zoom;
  while (zoom > 0 && ((east - west) * world > width * .79 || (south - north) * world > height * .76)) {
    zoom--;
    world /= 2;
  }
  const left = (west + east) / 2 * world - width / 2;
  const top = (north + south) / 2 * world - height / 2;
  const tiles = [];
  const count = 2 ** zoom;
  for (let x = Math.floor(left / tileSize); x <= Math.floor((left + width - 1) / tileSize); x++) {
    for (let y = Math.floor(top / tileSize); y <= Math.floor((top + height - 1) / tileSize); y++) {
      if (y < 0 || y >= count) continue;
      const tileX = (x % count + count) % count;
      tiles.push({ url: `https://tile.openstreetmap.org/${zoom}/${tileX}/${y}.png`, x: x * tileSize - left, y: y * tileSize - top });
    }
  }
  return {
    tiles,
    points: projected.map(p => ({
      x: ((p.x * world - left) / width - .5) * paperSize.width,
      z: ((p.y * world - top) / height - .5) * paperSize.depth,
    })),
  };
}

// Смещения подписей в пикселях; географические точки под ними не меняются.
export function pinOffsets(points, gap = 38) {
  const placed = [];
  return points.map(point => {
    for (let radius = 0; ; radius += 8) {
      for (let step = 0; step < (radius ? 8 : 1); step++) {
        const angle = step * Math.PI / 4;
        const x = Math.round(radius * Math.sin(angle)) || 0;
        const y = Math.round(-radius * Math.cos(angle)) || 0;
        const label = { x: point.x + x, y: point.y + y };
        if (placed.some(other => Math.hypot(label.x - other.x, label.y - other.y) < gap)) continue;
        placed.push(label);
        return { x, y };
      }
    }
  });
}

export function placeApart(points, { gapX, gapZ, marginX, marginZ, keepClear = [], clearX = 0, clearZ = 0 }) {
  const xLimit = paperSize.width / 2 - marginX;
  const zLimit = paperSize.depth / 2 - marginZ;
  const grid = [];
  for (let x = -xLimit; x <= xLimit + .001; x += .17) {
    for (let z = -zLimit; z <= zLimit + .001; z += .17) grid.push({ x, z });
  }
  const placed = [];
  for (const point of points) {
    const near = { x: clamp(point.x, -xLimit, xLimit), z: clamp(point.z, -zLimit, zLimit) };
    let best = near;
    let cost = Infinity;
    for (const candidate of [near, ...grid]) {
      if (placed.some(other => Math.abs(other.x - candidate.x) < gapX && Math.abs(other.z - candidate.z) < gapZ)) continue;
      const blocksPin = keepClear.some(other => Math.abs(other.x - candidate.x) < clearX && Math.abs(other.z - candidate.z) < clearZ);
      const distance = (candidate.x - near.x) ** 2 + (candidate.z - near.z) ** 2 + (blocksPin ? 100 : 0);
      if (distance >= cost) continue;
      best = candidate;
      cost = distance;
      if (cost === 0) break;
    }
    placed.push(best);
  }
  return placed;
}
