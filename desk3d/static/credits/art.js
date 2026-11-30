import * as T from "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.min.js";

function paper(w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  const material = new T.MeshStandardMaterial({ map, roughness: .94, side: T.DoubleSide });
  return { canvas, ctx: canvas.getContext("2d"), material, refresh: () => { map.needsUpdate = true; } };
}

function seeded(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function fill(c, color, x, y, w, h) {
  c.fillStyle = color;
  c.fillRect(x, y, w, h);
}

function poly(c, points, { ink, width = 2, color, closed = false } = {}) {
  c.beginPath();
  c.moveTo(...points[0]);
  for (const p of points.slice(1)) c.lineTo(...p);
  if (closed || color) c.closePath();
  if (color) { c.fillStyle = color; c.fill(); }
  if (ink) { c.lineWidth = width; c.strokeStyle = ink; c.stroke(); }
}

function dot(c, x, y, r, color) {
  c.beginPath();
  c.arc(x, y, r, 0, 2 * Math.PI);
  c.fillStyle = color;
  c.fill();
}

function print(c, text, x, y, size, ink, bold = false) {
  c.font = `${bold ? "bold " : ""}${size}px 'Courier New', monospace`;
  c.fillStyle = ink;
  c.fillText(text, x, y);
}

function grain(c, w, h, rng, count, color) {
  for (let i = 0; i < count; i++) {
    fill(c, color, rng() * w, rng() * h, 1 + 2 * rng(), 1 + rng());
  }
}

function grid(c, w, h, step, ink) {
  c.strokeStyle = ink;
  c.lineWidth = 1;
  c.beginPath();
  for (let x = step; x < w; x += step) { c.moveTo(x, 0); c.lineTo(x, h); }
  for (let y = step; y < h; y += step) { c.moveTo(0, y); c.lineTo(w, y); }
  c.stroke();
}

function fitted(c, img, x, y, w, h) {
  const scale = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  const sw = w / scale, sh = h / scale;
  c.drawImage(img, (img.naturalWidth - sw) / 2, (img.naturalHeight - sh) / 2, sw, sh, x, y, w, h);
}

function fetchPhoto(url, paint) {
  if (!url) return;
  const image = new Image();
  image.crossOrigin = "anonymous";
  image.onload = () => paint(image);
  image.src = url;
}

function portrait(url) {
  const sheet = paper(300, 360);
  const { ctx: c } = sheet;
  function draw(image) {
    fill(c, "#fffaf0", 0, 0, 300, 360);
    if (image) fitted(c, image, 13, 14, 274, 329);
    poly(c, [[277, 360], [300, 337], [300, 360]], { color: "#ddd6c6" });
    poly(c, [[278, 359], [278, 339], [299, 338]], { color: "#f2ead9" });
    fill(c, "#dfcda2a8", 114, 0, 68, 11);
    sheet.refresh();
  }
  draw(null);
  fetchPhoto(url, draw);
  return sheet.material;
}

// Small hand-coloured street prints stand in for dataset photographs until supplied.
const streetPalettes = [
  ["#a8c6c9", "#ece2c4", "#bd7053", "#8d9e91", "#475757", "#d3bea0"],
  ["#eac3a4", "#ebe2c9", "#d9ab80", "#a87766", "#4e6262", "#ae9c8c"],
  ["#91acbd", "#d9e5dd", "#aab09d", "#c48f63", "#505961", "#c2c2b4"],
  ["#bed3cb", "#f0dba9", "#c49c64", "#9d7060", "#3e5854", "#b5b09a"],
  ["#a2b6c5", "#e7e4d8", "#aa7766", "#bdc1ad", "#4a5360", "#a6a3a0"],
];

function street(c, id) {
  const [sky, light, warm, cool, ink, pavement] = streetPalettes[id % streetPalettes.length];
  const rand = seeded(810 + 31 * id);
  const w = 256, h = 146, vx = 100 + rand() * 60, vy = 88 + rand() * 12;
  const atmosphere = c.createLinearGradient(0, 0, 0, vy + 10);
  atmosphere.addColorStop(0, sky);
  atmosphere.addColorStop(1, light);
  fill(c, atmosphere, 0, 0, w, h);
  for (let x = 0; x < w; x += 9) {
    const height = 7 + rand() * 12;
    fill(c, "#778887", x, vy - height, 10, height + 3);
  }
  fill(c, pavement, 0, vy, w, h - vy);
  poly(c, [[0, h], [vx, vy], [w, h]], { color: "#626967" });
  poly(c, [[vx, vy], [vx - 6, vy + 43], [vx - 11, h]], { ink: "#dfd3aa", width: 2 });

  for (const direction of [-1, 1]) {
    let last = 0;
    for (const depth of [.16, .29, .51, .76, 1.12]) {
      const near = vx + direction * depth * 149, far = vx + direction * last * 149;
      const nearFoot = vy + depth * 40, farFoot = vy + last * 40;
      const heights = 48 + rand() * 39;
      const a = nearFoot - heights * depth, b = farFoot - heights * last;
      const facade = Math.floor(rand() * 4) === 0 ? light : direction === -1 ? warm : cool;
      poly(c, [[near, a], [far, b], [far, farFoot], [near, nearFoot]], { color: facade });
      poly(c, [[near, a + 1], [far, b + 1]], { width: 1 + 2 * depth, ink });
      const columns = Math.max(1, Math.round(depth * 6));
      for (let col = 0; col < columns; col++) {
        const t = (col + .5) / columns, p = depth * (1 - t) + last * t, x = near * (1 - t) + far * t;
        for (let row = 0; row < 3; row++) {
          fill(c, row === 2 ? ink : "#536668", x - 2 * p, vy + p * (40 - heights + 9 + row * 14), 4.8 * p, 7.4 * p);
        }
      }
      last = depth;
    }
  }
  // Telegraph wires and a single tram give the contact sheet a consistent scale.
  c.strokeStyle = ink;
  c.lineWidth = 1;
  for (let i = 0; i < 2; i++) {
    c.beginPath(); c.moveTo(0, 24 + i * 12); c.quadraticCurveTo(vx, 56 + i * 9, w, 19 + i * 16); c.stroke();
  }
  const carX = vx + (id % 2 ? -1 : 1) * 17;
  fill(c, "#714f40", carX, vy - 3, 22, 10);
  fill(c, "#dfcdad", carX + 2, vy - 2, 17, 4);
  dot(c, carX + 5, vy + 7, 2, ink); dot(c, carX + 17, vy + 7, 2, ink);
  grain(c, w, h, rand, 1400, "#eee4cd27");
}

function printPhoto(tile, index, image) {
  const { ctx: c } = tile;
  fill(c, "#f2e9d6", 0, 0, 280, 180);
  if (image) fitted(c, image, 9, 8, 262, 150);
  else {
    c.save(); c.translate(9, 8); c.scale(262 / 256, 150 / 146);
    street(c, index); c.restore();
  }
  print(c, `КАДР  ${String(index + 1).padStart(3, "0")}`, 12, 172, 10, "#756a55", true);
  tile.refresh();
}

function pin(c, x, y, color = "#9b4836") {
  dot(c, x + 2, y + 4, 5, "#35241856");
  dot(c, x, y, 4, color);
  dot(c, x - 1, y - 1, 1.3, "#f4e2b9");
}

function contactSheet(c, frame, photos) {
  const rand = seeded(363);
  fill(c, "#aa835d", 0, 0, 768, 384);
  grain(c, 768, 384, rand, 7500, "#58402b39");
  grain(c, 768, 384, rand, 5600, "#f6dba138");
  fill(c, "#efe3be", 30, 19, 291, 42);
  print(c, "АРХИВ УЛИЧНЫХ КАДРОВ", 43, 47, 19, "#594632", true);
  pin(c, 34, 22);
  const prints = [[129, 136, -.09], [344, 132, .06], [564, 115, -.07], [207, 290, .08], [461, 273, -.04], [664, 259, .1]];
  const visible = [4, 5, 6][frame];
  if (frame > 0) {
    c.shadowColor = "#392c225d"; c.shadowBlur = 2; c.shadowOffsetY = 3;
    for (const [a, b] of [[0, 1], [1, 3], [3, 4], [2, 4], ...(frame === 2 ? [[2, 5], [4, 5]] : [])]) {
      const [x1, y1] = prints[a], [x2, y2] = prints[b];
      poly(c, [[x1, y1 - 45], [(x1 + x2) / 2, (y1 + y2) / 2 - 40], [x2, y2 - 45]], { ink: "#932e28", width: 2.6 });
    }
    c.shadowBlur = 0; c.shadowOffsetY = 0;
  }
  for (const [i, [x, y, r]] of prints.slice(0, visible).entries()) {
    c.save(); c.translate(x, y); c.rotate(r);
    fill(c, "#44382d55", -72, -44, 152, 98);
    c.drawImage(photos[i % photos.length].canvas, -76, -49, 152, 98);
    pin(c, 0, -44);
    c.restore();
  }
}

function panel(c, base, line, title, sub) {
  fill(c, base, 0, 0, 768, 384);
  grid(c, 768, 384, 18, line + "18");
  c.strokeStyle = line + "93"; c.lineWidth = 1;
  c.strokeRect(12, 12, 744, 360);
  fill(c, base, 26, 20, 569, 41);
  print(c, title, 30, 48, 24, line, true);
  print(c, sub, 537, 352, 13, line, true);
  grain(c, 768, 384, seeded(52), 3600, "#e3ddbb17");
}

function gear(c, x, y, r, ink) {
  const outline = [];
  for (let i = 0; i < 40; i++) {
    const a = i * Math.PI / 20;
    const radius = i % 4 === 0 || i % 4 === 3 ? r * .85 : r;
    outline.push([x + Math.cos(a) * radius, y + Math.sin(a) * radius]);
  }
  poly(c, outline, { ink, closed: true });
  c.beginPath(); c.arc(x, y, r * .38, 0, 2 * Math.PI); c.stroke();
}

function blueprint(c, frame) {
  const ink = "#c2ded6", copper = "#ffc084";
  panel(c, "#264854", ink, "СБОРОЧНЫЙ ЧЕРТЁЖ", "ПРОЕКЦИЯ   1 : 4");
  c.strokeStyle = ink; c.lineWidth = 2;
  c.strokeRect(142, 100, 106, 65); c.strokeRect(151, 110, 88, 36);
  dot(c, 169, 128, 5, ink); dot(c, 216, 128, 5, ink);
  c.strokeRect(184, 166, 22, 13);
  c.strokeRect(131, 181, 127, 84); c.strokeRect(145, 194, 71, 22);
  for (let i = 0; i < 6; i++) fill(c, ink, 154 + 15 * i, 239, 7, 4);
  for (const dir of [-1, 1]) {
    const xx = 194 + 69 * dir;
    gear(c, xx, 196, 12, ink);
    poly(c, [[xx + 9 * dir, 202], [xx + 32 * dir, 244], [xx + 23 * dir, 249], [xx, 210]], { ink, closed: true });
    const x = 194 + dir * 34;
    c.strokeRect(x - 12, 265, 24, 40); c.strokeRect(x - 20, 305, 42, 13);
  }
  const guide = "#8db4b5";
  for (const [x1, x2, y] of [[131, 258, 333], [142, 248, 83]]) {
    poly(c, [[x1, y], [x2, y]], { ink: guide, width: 1 });
    for (const x of [x1, x2]) poly(c, [[x - 3, y + 5], [x + 3, y - 5]], { ink: guide, width: 1.5 });
  }
  print(c, "A", 77, 319, 17, ink, true);
  gear(c, 502, 186, 71, ink); gear(c, 600, 223, 35, ink);
  poly(c, [[501, 187], [559, 102], [643, 102]], { ink: guide, width: 1.5 });
  print(c, "УЗЕЛ 02", 575, 96, 15, ink);
  if (frame > 0) {
    c.strokeStyle = copper; c.lineWidth = 4;
    c.beginPath(); c.ellipse(599, 222, 49, 43, -.45, 0, 6.1); c.stroke();
    poly(c, [[636, 239], [660, 274], [717, 274]], { ink: copper, width: 3 });
    print(c, "Δ 2 мм", 651, 299, 16, copper, true);
  }
  if (frame === 2) poly(c, [[332, 235], [350, 255], [387, 204]], { ink: copper, width: 5 });
}

function arrow(c, a, b, color, width = 3) {
  const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const l = 13, da = .44;
  poly(c, [a, b], { ink: color, width });
  poly(c, [[b[0] - Math.cos(angle - da) * l, b[1] - Math.sin(angle - da) * l], b,
    [b[0] - Math.cos(angle + da) * l, b[1] - Math.sin(angle + da) * l]], { ink: color, width });
}

function vectorStudy(c, frame) {
  const ink = "#d8e6d3", ochre = "#f3c67b", coral = "#ef926e";
  panel(c, "#364c46", ink, "УГОЛ МЕЖДУ ВЕКТОРАМИ", "ИНДЕКС   /   FAISS");
  const origin = [115, 298];
  for (const [to, color, weight] of [[[395, 295], "#aac4af", 2], [[116, 80], "#aac4af", 2],
    [[358, 198], ochre, 4], [[290, 110], coral, 4]]) arrow(c, origin, to, color, weight);
  c.strokeStyle = ink; c.lineWidth = 2;
  c.beginPath(); c.arc(...origin, 75, -.81, -.39); c.stroke();
  print(c, "α", 184, 252, 25, ink); print(c, "q", 358, 187, 22, ochre); print(c, "v", 294, 106, 22, coral);
  print(c, "cos α", 462, 104, 29, ink, true);
  const heights = [90, 75, 71, 50, 33, 28, 17];
  for (const [i, v] of heights.entries()) {
    fill(c, i === 0 ? ochre : "#88a79a", 466 + i * 31, 274 - v * (frame === 0 ? .46 : 1), 17, v * (frame === 0 ? .46 : 1));
  }
  poly(c, [[453, 275], [701, 275]], { ink, width: 2 });
  if (frame > 0) print(c, frame === 1 ? "ранжирование" : "top-k = 5", 466, 305, 18, ochre);
}

function evaluation(c, frame) {
  const ink = "#f0debb", mint = "#b1cbaa", chalk = "#f6cb83";
  panel(c, "#48524b", ink, "ПРОВЕРКА ТОЧНОСТИ", "ПРОТОКОЛ   /   Б");
  if (frame < 2) {
    c.setLineDash([4, 7]); c.strokeStyle = mint; c.lineWidth = 2;
    for (const r of [42, 81]) { c.beginPath(); c.arc(205, 204, r, 0, 2 * Math.PI); c.stroke(); }
    c.setLineDash([]);
    const path = [[95, 262], [149, 220], [162, 234], [198, 201], [249, 172], [281, 193], [321, 151]];
    poly(c, path, { ink: mint, width: 3 });
    for (const [x, y] of path) dot(c, x, y, 4, chalk);
    print(c, "25 м", 233, 192, 14, ink); print(c, "50 м", 113, 144, 14, ink);
    print(c, "Recall@k", 427, 150, 28, ink, true);
    print(c, "k ∈ {1, 5, 10}", 426, 197, 21, mint);
    if (frame === 1) {
      poly(c, [[427, 258], [465, 244], [499, 250], [539, 224], [577, 216], [624, 196], [668, 189]], { ink: chalk, width: 4 });
    }
    return;
  }
  const columns = [88, 311, 422, 533, 668], rows = [91, 143, 199, 255, 309];
  for (const [i, x] of columns.entries()) poly(c, [[x + (i % 2), 91], [x - 1, 308]], { ink, width: 3 });
  for (const [i, y] of rows.entries()) poly(c, [[88, y + 1], [373, y - i % 2], [668, y]], { ink, width: 3 });
  print(c, "РАДИУС", 107, 126, 21, chalk, true);
  ["@1", "@5", "@10"].forEach((v, i) => print(c, v, 337 + 110 * i, 126, 22, chalk, true));
  ["25 м", "50 м", "Ошибка, м"].forEach((v, i) => print(c, v, 107, 180 + i * 56, 22, ink));
  // Bars are illustrative marks on a miniature blackboard, not measured scores.
  for (let i = 0; i < 2; i++) for (let j = 0; j < 3; j++) {
    const x = 330 + j * 111, y = 169 + i * 56;
    fill(c, "#779083", x, y, 69, 6);
    fill(c, mint, x, y, 22 + i * 14 + j * 12, 6);
  }
}

const boardPainters = [contactSheet, blueprint, vectorStudy, evaluation];

export function makeArt(author, portraitURL, photoURLs = []) {
  const photos = Array.from({ length: streetPalettes.length }, (_, i) => {
    const tile = paper(280, 180);
    printPhoto(tile, i);
    return tile;
  });
  const boards = Array.from({ length: 3 }, () => paper(768, 384));
  function paintBoards() {
    boards.forEach((board, frame) => {
      boardPainters[author](board.ctx, frame, photos);
      board.refresh();
    });
  }
  paintBoards();
  if (author === 0 && photoURLs?.length) photos.forEach((tile, i) => {
    fetchPhoto(photoURLs[i % photoURLs.length], image => {
      printPhoto(tile, i, image);
      paintBoards();
    });
  });
  return {
    face: portrait(portraitURL),
    photos: photos.map(tile => tile.material),
    board: boards.map(board => board.material),
  };
}
