import { test } from "node:test";
import assert from "node:assert/strict";
import { mapView, matchLocations, paperSize, pinOffsets, placeApart } from "../static/geo.mjs";

test("identical locations are at the center, and nearby east/north matches follow the map axes", () => {
  const center = { lat: 54.77, lon: 56.06 };
  const one = mapView([center]);
  assert.deepEqual(one.points, [{ x: 0, z: 0 }]);
  assert(one.tiles.length > 0 && one.tiles.length <= 20);
  const { points } = mapView([center, { lat: 54.771, lon: 56.061 }]);
  assert(points[1].x > points[0].x && points[1].z < points[0].z);
});

test("the view wraps tiles across the date line", () => {
  const { tiles, points } = mapView([{ lat: 0, lon: 179.999 }, { lat: 0, lon: -179.999 }]);
  assert(points[0].x < points[1].x);
  assert(tiles.some(tile => tile.url.includes("/17/131071/")));
  assert(tiles.some(tile => tile.url.includes("/17/0/")));
});

test("interactive marker locations preserve match order and unwrap either side of the date line", () => {
  const east = { lat: 10, lon: 179.75 };
  const west = { lat: 11, lon: -179.75 };
  assert.deepEqual(matchLocations([east, west, east]), [[10, 179.75], [11, 180.25], [10, 179.75]]);
  assert.deepEqual(matchLocations([west, east]), [[11, -179.75], [10, -180.25]]);
  assert.deepEqual(matchLocations([]), []);
});

test("overlapping interactive pins get separate labels while distant pins stay on their points", () => {
  const points = [{ x: 10, y: 10 }, { x: 10, y: 10 }, { x: 11, y: 12 }, { x: 100, y: 100 }];
  const offsets = pinOffsets(points);
  assert.deepEqual(offsets[0], { x: 0, y: 0 });
  assert.deepEqual(offsets[3], { x: 0, y: 0 });
  const labels = points.map((point, i) => ({ x: point.x + offsets[i].x, y: point.y + offsets[i].y }));
  labels.forEach((point, i) => {
    assert(labels.slice(0, i).every(other => Math.hypot(point.x - other.x, point.y - other.y) >= 38));
  });
});

test("five collocated photos are laid out separately without leaving the paper", () => {
  const rules = { gapX: 1.72, gapZ: 1.38, marginX: .87, marginZ: .56 };
  const placed = placeApart(Array.from({ length: 5 }, () => ({ x: 0, z: 0 })), rules);
  assert.deepEqual(placed[0], { x: 0, z: 0 });
  placed.forEach((point, index) => {
    assert(Math.abs(point.x) <= paperSize.width / 2 - rules.marginX + .002);
    assert(Math.abs(point.z) <= paperSize.depth / 2 - rules.marginZ + .002);
    assert(placed.slice(0, index).every(other => Math.abs(other.x - point.x) >= rules.gapX || Math.abs(other.z - point.z) >= rules.gapZ));
  });
});

test("photo slots prefer not to obscure the pins", () => {
  const center = { x: 0, z: 0 };
  const [slot] = placeApart([center], {
    gapX: 1.72, gapZ: 1.38, marginX: .87, marginZ: .56, keepClear: [center], clearX: .92, clearZ: .67,
  });
  assert(Math.abs(slot.x) >= .92 || Math.abs(slot.z) >= .67);
});
