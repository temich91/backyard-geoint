import * as T from "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.min.js";
import { mapView, paperSize, placeApart, textureSize } from "./geo.mjs";

const { width, depth } = paperSize;
const floorY = .033;
const up = new T.Vector3(0, 1, 0);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const ease = t => t * t * (3 - 2 * t);
const mat = (color, roughness = .8, metalness = 0) => new T.MeshStandardMaterial({ color, roughness, metalness });
const position = (mesh, x, y, z) => { mesh.position.set(x, y, z); return mesh; };

function canvasSurface(w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return { canvas, ctx: canvas.getContext("2d"), texture };
}

function mesh(geometry, material, target, cast = true) {
  const object = new T.Mesh(geometry, material);
  object.castShadow = cast;
  object.receiveShadow = true;
  target.add(object);
  return object;
}

const box = (target, material, w, h, d, x, y, z) => position(mesh(new T.BoxGeometry(w, h, d), material, target), x, y, z);
const cylinder = (target, material, a, b, length, x, y, z, sides = 24) => position(
  mesh(new T.CylinderGeometry(a, b, length, sides), material, target), x, y, z,
);

function rod(target, material, a, b, radius, tip = radius, sides = 12) {
  const delta = b.clone().sub(a);
  const object = mesh(new T.CylinderGeometry(tip, radius, delta.length(), sides), material, target);
  object.position.copy(a).lerp(b, .5);
  object.quaternion.setFromUnitVectors(up, delta.normalize());
  return object;
}

function flat(target, material, w, d, x, y, z) {
  const object = position(mesh(new T.PlaneGeometry(w, d), material, target, false), x, y, z);
  object.rotation.x = -Math.PI / 2;
  return object;
}

function random(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function woodTexture() {
  const { ctx, texture } = canvasSurface(1024, 512);
  const grad = ctx.createLinearGradient(0, 0, 120, 512);
  for (const [offset, color] of [[0,"#614330"], [.32,"#785239"], [.57,"#62432f"], [.78,"#805b40"], [1,"#6b4733"]]) grad.addColorStop(offset, color);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 512);
  const rnd = random(59);
  for (let i = 0; i < 260; i++) {
    const y = rnd() * 512;
    const wobble = rnd() * 20 - 10;
    ctx.strokeStyle = i % 4 ? `rgba(36,16,12,${rnd() * .19})` : `rgba(231,174,109,${rnd() * .13})`;
    ctx.lineWidth = rnd() * 1.7 + .3;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.bezierCurveTo(220, y - wobble, 370, y + wobble, 610, y - 1);
    ctx.bezierCurveTo(790, y - wobble, 910, y + wobble * .3, 1024, y + wobble * .2);
    ctx.stroke();
  }
  return texture;
}

function addFurniture(scene) {
  const darkWood = mat("#533727", .7);
  const top = new T.MeshStandardMaterial({ color: "#ffffff", map: woodTexture(), roughness: .71 });
  box(scene, [darkWood, darkWood, top, darkWood, darkWood, darkWood], 14.2, .38, 9.8, 0, -.20, 0);
  box(scene, mat("#39271c"), 13.9, .23, 9.5, 0, -.47, 0);
  for (const x of [-6.35, 6.35]) for (const z of [-4.12, 4.12]) {
    box(scene, darkWood, .44, 3.65, .48, x, -2.2, z);
  }
  flat(scene, mat("#3a4438"), 100, 100, 0, -4.03, 0);

  const paper = mat("#f3e8cf");
  box(scene, mat("#7c5135"), width + .40, .021, depth + .54, .02, .004, .05);
  box(scene, paper, width + .32, .025, depth + .47, 0, .019, 0);
  const tape = new T.MeshStandardMaterial({ color: "#cea56f", roughness: .82, transparent: true, opacity: .84 });
  for (const [x, z, angle] of [[-4.51,-2.98,.6],[4.53,-3.0,-.53],[-4.55,2.98,-.49]]) {
    box(scene, tape, .56, .009, .20, x, .044, z).rotation.y = angle;
  }

  const green = mat("#315b48", .43, .27);
  const brass = mat("#b29358", .5, .42);
  const base = new T.Vector3(-5.72, .10, -2.72);
  const elbow = new T.Vector3(-5.72, 2.08, -2.72);
  const lamp = new T.Vector3(-5.18, 2.52, -2.45);
  const fixture = new T.Group();
  scene.add(fixture);
  cylinder(fixture, green, .50, .59, .16, base.x, .075, base.z);
  rod(fixture, brass, base, elbow, .051);
  rod(fixture, brass, elbow, lamp, .043);
  cylinder(fixture, green, .22, .58, .43, lamp.x, lamp.y - .15, lamp.z).rotation.z = -.15;
  const bulb = new T.MeshBasicMaterial({ color: "#ffe2a6" });
  cylinder(fixture, bulb, .41, .42, .021, lamp.x - .03, lamp.y - .372, lamp.z).rotation.z = -.15;
  const glow = new T.PointLight("#ffe0ad", 38, 7.5, 2);
  glow.position.set(lamp.x, lamp.y - .46, lamp.z);
  scene.add(glow);

  const notebook = new T.Group();
  notebook.position.set(5.67, 0, 1.44);
  notebook.rotation.y = -.16;
  scene.add(notebook);
  box(notebook, green, 1.45, .075, 1.90, 0, .034, 0);
  box(notebook, mat("#daceac"), 1.38, .075, 1.83, 0, .095, 0);
  const note = canvasSurface(300, 385);
  note.ctx.fillStyle = "#e7daba";
  note.ctx.fillRect(0, 0, 300, 385);
  note.ctx.strokeStyle = "#887d6455";
  for (let y = 35; y < 370; y += 27) {
    note.ctx.beginPath(); note.ctx.moveTo(15, y); note.ctx.lineTo(284, y); note.ctx.stroke();
  }
  note.ctx.fillStyle = "#45402a";
  note.ctx.font = "bold 35px monospace";
  note.ctx.fillText("ДЕЛО №03", 23, 79);
  note.ctx.font = "18px monospace";
  note.ctx.fillText("СНИМОК → МЕСТО", 22, 115);
  flat(notebook, new T.MeshStandardMaterial({ map: note.texture }), 1.39, 1.83, 0, .134, 0);

  const red = mat("#ad5136", .62);
  const graphite = mat("#303237", .74);
  rod(scene, red, new T.Vector3(-5.83,.066,.51), new T.Vector3(-5.30,.066,2.2), .053, .053, 6);
  rod(scene, mat("#e7bf83"), new T.Vector3(-5.30,.066,2.2), new T.Vector3(-5.24,.066,2.39), .053, .015, 6);
  rod(scene, graphite, new T.Vector3(-5.24,.066,2.39), new T.Vector3(-5.22,.066,2.45), .015, .001, 6);

  const mug = mat("#585b41", .3);
  cylinder(scene, mug, .37, .31, .57, 5.64, .29, -2.30);
  const rim = position(mesh(new T.TorusGeometry(.342,.035,12,32), mug, scene), 5.64, .581, -2.30);
  rim.rotation.x = Math.PI / 2;
  cylinder(scene, mat("#35231a", .29), .337, .337, .02, 5.64, .573, -2.30);
  position(mesh(new T.TorusGeometry(.17,.045,10,24), mug, scene), 5.99, .31, -2.30);

  const ink = canvasSurface(640, 200);
  const pen = ink.ctx;
  pen.strokeStyle = "#fff";
  pen.lineWidth = 5;
  pen.lineCap = "round";
  pen.lineJoin = "round";
  pen.beginPath();
  for (const [x, y] of [[39,32],[596,25],[604,157],[579,172],[36,177],[30,49],[45,34]]) pen.lineTo(x, y);
  pen.stroke();
  pen.fillStyle = "#fff";
  pen.font = 'italic bold 104px "Segoe Print", Georgia, serif';
  pen.textAlign = "center";
  pen.fillText("Авторы", 320, 134);
  const writing = flat(scene, new T.MeshStandardMaterial({
    map: ink.texture, transparent: true, depthWrite: false, roughness: 1,
  }), 3.05, .95, -2.2, .015, 3.86);
  writing.rotation.z = -.045;
  return { fixture, glow, bulb, writing };
}

function addMapSheet(scene, texture) {
  const x = width / 2, z = depth / 2, side = 1.10;
  const outline = new T.Shape();
  outline.moveTo(-x, -z);
  outline.lineTo(x - side, -z);
  outline.lineTo(x, -z + side);
  outline.lineTo(x, z);
  outline.lineTo(-x, z);
  outline.closePath();
  const sheet = new T.ShapeGeometry(outline);
  const coords = sheet.getAttribute("position"), uv = sheet.getAttribute("uv");
  for (let i = 0; i < coords.count; i++) uv.setXY(i, coords.getX(i) / width + .5, coords.getY(i) / depth + .5);
  const paper = mesh(sheet, new T.MeshStandardMaterial({ map: texture, roughness: .9 }), scene, false);
  paper.rotation.x = -Math.PI / 2;
  paper.position.y = floorY;

  // Диагональный сгиб: передний правый угол приподнят и загнут внутрь листа.
  const fold = new T.BufferGeometry();
  fold.setAttribute("position", new T.Float32BufferAttribute([
    x - side, floorY, z,
    x, floorY, z - side,
    x - side * .83, floorY + .29, z - side * .83,
  ], 3));
  fold.setAttribute("uv", new T.Float32BufferAttribute([0, 0, 1, 0, .5, 1], 2));
  fold.computeVertexNormals();
  const back = canvasSurface(128, 128);
  const gradient = back.ctx.createLinearGradient(0, 128, 0, 0);
  gradient.addColorStop(0, "#ac8959");
  gradient.addColorStop(.24, "#e8c994");
  gradient.addColorStop(1, "#fff0cc");
  back.ctx.fillStyle = gradient;
  back.ctx.fillRect(0, 0, 128, 128);
  back.ctx.strokeStyle = "#4a5235";
  back.ctx.lineWidth = 5;
  back.ctx.lineJoin = "round";
  for (const dx of [-1, 1]) for (const dy of [-1, 1]) {
    back.ctx.beginPath();
    back.ctx.moveTo(64 + dx * 19, 84 + dy * 8);
    back.ctx.lineTo(64 + dx * 19, 84 + dy * 19);
    back.ctx.lineTo(64 + dx * 8, 84 + dy * 19);
    back.ctx.stroke();
  }
  back.texture.needsUpdate = true;
  return mesh(fold, new T.MeshStandardMaterial({ map: back.texture, side: T.DoubleSide }), scene);
}

function grid(surface) {
  const { ctx, canvas, texture } = surface;
  ctx.fillStyle = "#e7e0c9";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#9b9a7d55";
  for (let x = 16; x < canvas.width; x += 31) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke();
  }
  for (let y = 16; y < canvas.height; y += 31) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
  }
  ctx.fillStyle = "#58634d";
  ctx.font = "bold 22px monospace";
  ctx.fillText("КООРДИНАТНАЯ СЕТКА  /  СЕВЕР ↑", 18, 39);
  texture.needsUpdate = true;
}

function image(url, crossOrigin = false) {
  return new Promise(resolve => {
    const photo = new Image();
    if (crossOrigin) photo.crossOrigin = "anonymous";
    const finish = result => {
      clearTimeout(timer);
      photo.onload = photo.onerror = null;
      resolve(result);
    };
    const timer = setTimeout(() => finish(null), 6500);
    photo.onload = () => finish(photo);
    photo.onerror = () => finish(null);
    photo.src = url;
  });
}

function drawCard(surface, match, photo = null) {
  const { ctx, texture } = surface;
  const accent = match.rank === 1 ? "#8b4229" : "#3d6147";
  ctx.fillStyle = "#f7eed8";
  ctx.fillRect(0, 0, 512, 350);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 7;
  ctx.strokeRect(3, 3, 506, 344);
  const x = 20, y = 20, w = 472, h = 260;
  ctx.fillStyle = "#d6cfb8";
  ctx.fillRect(x, y, w, h);
  if (photo) {
    const scale = Math.max(w / photo.naturalWidth, h / photo.naturalHeight);
    const sw = w / scale, sh = h / scale;
    ctx.drawImage(photo, (photo.naturalWidth - sw) / 2, (photo.naturalHeight - sh) / 2, sw, sh, x, y, w, h);
  } else {
    ctx.strokeStyle = "#767b64";
    ctx.lineWidth = 4;
    ctx.strokeRect(200, 85, 112, 66);
    ctx.beginPath(); ctx.moveTo(205, 146); ctx.lineTo(232, 117); ctx.lineTo(253, 134); ctx.lineTo(280, 106); ctx.lineTo(307, 146); ctx.stroke();
    ctx.fillStyle = "#414e3e";
    ctx.font = "bold 21px monospace";
    ctx.textAlign = "center";
    ctx.fillText(match.photo ? "ЗАГРУЖАЕМ КАДР" : "НЕТ СНИМКА В БАЗЕ", 256, 202);
    ctx.textAlign = "start";
  }
  ctx.fillStyle = accent;
  ctx.font = "bold 26px monospace";
  ctx.fillText(`№${String(match.rank).padStart(2, "0")}`, 22, 324);
  ctx.font = "bold 21px monospace";
  ctx.fillText(`СХОДСТВО ${match.similarity.toFixed(3)}`, 208, 323);
  texture.needsUpdate = true;
}

function disposeObject(group) {
  group.traverse(child => {
    if (!child.isMesh) return;
    child.geometry.dispose();
    child.material.map?.dispose();
    child.material.dispose();
  });
  group.removeFromParent();
}

export function createDesk(host, { onPick, onMap, onExpandMap, onLost, onLight, onAuthors }) {
  const scene = new T.Scene();
  scene.background = new T.Color("#202820");
  scene.fog = new T.Fog("#202820", 29, 66);
  const renderer = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.65));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.toneMapping = T.NeutralToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.domElement.setAttribute("aria-hidden", "true");
  host.append(renderer.domElement);
  const { fixture, glow, bulb, writing } = addFurniture(scene);

  const ambient = new T.HemisphereLight("#fff1d1", "#858674", 2.2);
  scene.add(ambient);
  const daylight = new T.DirectionalLight("#fff3d9", 2.7);
  daylight.position.set(-5, 9, 5);
  daylight.castShadow = true;
  daylight.shadow.mapSize.set(1024, 1024);
  Object.assign(daylight.shadow.camera, { left: -10, right: 10, top: 10, bottom: -10, far: 30 });
  daylight.shadow.normalBias = .023;
  daylight.shadow.bias = -.0001;
  scene.add(daylight);

  const map = canvasSurface(textureSize.width, textureSize.height);
  map.texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const corner = addMapSheet(scene, map.texture);
  grid(map);

  const camera = new T.PerspectiveCamera(43, 1, .10, 120);
  const target = new T.Vector3(0, .26, .1);
  const end = new T.Vector3();
  const spherical = new T.Spherical();
  const ray = new T.Raycaster();
  const markerLayer = new T.Group();
  scene.add(markerLayer);
  const items = [];
  let theta = .04, phi = .36, zoom = 1;
  let frame = 0, active = false, visible = true, reduced = false, version = 0, selected;
  let flightStart = 0, flightMs = 0, dropStart = 0;
  let drag = null;
  let tour = null;

  function setLampLit(lit) {
    writing.visible = !lit;
    glow.visible = lit;
    bulb.color.set(lit ? "#ffe2a6" : "#665e50");
    ambient.intensity = lit ? 2.2 : .32;
    daylight.intensity = lit ? 2.7 : .24;
    onLight(lit);
    requestDraw();
  }

  function resize() {
    const w = host.clientWidth || 1, h = host.clientHeight || 1;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    requestDraw();
  }
  const sizeObserver = new ResizeObserver(resize);
  sizeObserver.observe(host);
  resize();

  function updateCamera(now) {
    const tangent = Math.tan(T.MathUtils.degToRad(camera.fov / 2));
    const distance = Math.max(11.25, (width / 2 + 1.85) / (tangent * camera.aspect) + .85);
    end.setFromSpherical(spherical.set(distance * zoom, phi, theta)).add(target);
    if (flightMs && now < flightStart + flightMs) {
      const from = new T.Vector3(.57, .40, .716).multiplyScalar(distance + 7.2).add(target);
      const t = clamp((now - flightStart) / flightMs, 0, 1);
      camera.position.copy(from).lerp(end, ease(t));
    } else camera.position.copy(end);
    camera.lookAt(target);
  }

  function requestDraw() {
    if (active && visible && !frame) frame = requestAnimationFrame(draw);
  }

  function draw(now) {
    frame = 0;
    if (tour) {
      if (tour.render(renderer, camera.aspect, now)) requestDraw();
      return;
    }
    updateCamera(now);
    for (const [i, item] of items.entries()) {
      const elapsed = now - dropStart - i * 155;
      const pinProgress = reduced ? 1 : clamp(elapsed / 485, 0, 1);
      item.pin.visible = reduced || elapsed >= 0;
      const impact = !reduced && elapsed >= 485 && elapsed < 680 ? Math.sin((elapsed - 485) / 195 * Math.PI) * .09 : 0;
      item.pin.position.y = floorY + (1 - pinProgress ** 2) * 5.2 + impact;
      item.pin.rotation.z = (1 - pinProgress) * .55;
      const cardProgress = reduced ? 1 : ease(clamp((elapsed - 490) / 295, 0, 1));
      item.card.visible = cardProgress > 0;
      item.post.visible = cardProgress > .22;
      item.anchor.visible = item.pin.visible;
      item.card.quaternion.copy(camera.quaternion);
      item.card.material.opacity = cardProgress;
      item.card.material.color.setScalar(glow.visible ? 1 : .25);
      item.card.scale.setScalar((.78 + cardProgress * .22) * (item.rank === selected ? 1.13 : 1));
    }
    renderer.render(scene, camera);
    const flightRunning = now < flightStart + flightMs;
    const pinsMoving = items.length && now < dropStart + (items.length - 1) * 155 + 790;
    if (!reduced && (flightRunning || pinsMoving)) requestDraw();
  }

  function clearPins() {
    for (const item of items) item.live = false;
    items.length = 0;
    for (const group of [...markerLayer.children]) disposeObject(group);
    selected = undefined;
  }

  async function drawTiles(view, token) {
    let loaded = 0;
    await Promise.all(view.tiles.map(async tile => {
      const photo = await image(tile.url, true);
      if (photo && token === version) {
        map.ctx.drawImage(photo, Math.round(tile.x), Math.round(tile.y), 256, 256);
        map.texture.needsUpdate = true;
        loaded++;
        requestDraw();
      }
    }));
    if (token === version) onMap(loaded, view.tiles.length);
  }

  function setMatches(matches) {
    clearPins();
    const token = ++version;
    if (!matches.length) return;
    const view = mapView(matches);
    const pins = placeApart(view.points, { gapX: .44, gapZ: .40, marginX: .12, marginZ: .12 });
    // Отодвигаем карточки от головок кнопок с учётом обычного угла камеры.
    const cards = placeApart(pins.map(p => ({ x: p.x, z: p.z - .62 })), {
      gapX: 1.72, gapZ: 1.38, marginX: .87, marginZ: .56,
      keepClear: pins.map(p => ({ x: p.x, z: p.z + .28 })), clearX: .92, clearZ: .67,
    });
    grid(map);
    void drawTiles(view, token);
    dropStart = Math.max(performance.now() + 65, flightStart + flightMs + 60);
    matches.forEach((match, i) => {
      const { x, z } = pins[i];
      const original = view.points[i];
      const spot = cards[i];
      const group = new T.Group();
      markerLayer.add(group);
      const pin = new T.Group();
      pin.position.set(x, floorY, z);
      group.add(pin);
      const plastic = mat(i === 0 ? "#b45d2d" : "#8d2325", .27);
      const point = cylinder(pin, mat("#949b94", .3, .75), .020, .010, .24, 0, .12, 0, 10);
      const neck = cylinder(pin, plastic, .082, .115, .19, 0, .31, 0);
      const cap = cylinder(pin, plastic, .136, .118, .073, 0, .43, 0);
      cylinder(pin, plastic, .126, .136, .016, 0, .473, 0);
      for (const obj of [point, neck, cap]) obj.userData.rank = match.rank;
      pin.visible = false;
      const anchor = new T.Group();
      group.add(anchor);
      if (Math.hypot(x - original.x, z - original.z) > .03) {
        const targetDot = mat("#74402d");
        cylinder(anchor, targetDot, .035, .035, .008, original.x, floorY + .004, original.z, 14);
        rod(anchor, targetDot, new T.Vector3(original.x, floorY + .014, original.z), new T.Vector3(x, floorY + .014, z), .008);
      }
      const cardHeight = 1.03;
      const cardY = 1.07 + (i % 3) * .16;
      const surface = canvasSurface(512, 350);
      drawCard(surface, match);
      const card = position(mesh(new T.PlaneGeometry(1.53, cardHeight), new T.MeshBasicMaterial({
        map: surface.texture, toneMapped: false, transparent: true, depthWrite: false,
      }), group, false), spot.x, cardY, spot.z);
      card.visible = false;
      card.userData.rank = match.rank;
      const post = rod(group, mat("#805b3d", .55, .25),
        new T.Vector3(x, floorY + .47, z),
        new T.Vector3(spot.x, cardY - .14, spot.z + .25), .014);
      post.visible = false;
      const item = { card, post, pin, anchor, rank: match.rank, live: true };
      items.push(item);
      if (match.photo) void image(match.photo).then(photo => {
        if (!item.live) return;
        drawCard(surface, photo ? match : { ...match, photo: null }, photo);
        requestDraw();
      });
    });
    requestDraw();
  }

  function hitTarget(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, 1 - (event.clientY - rect.top) / rect.height * 2), camera);
    const targets = items.flatMap(item => [
      ...(item.card.visible ? [item.card] : []),
      ...(item.pin.visible ? item.pin.children.filter(part => part.userData.rank) : []),
    ]);
    targets.push(corner, ...fixture.children);
    if (writing.visible) targets.push(writing);
    return ray.intersectObjects(targets, false)[0]?.object;
  }

  function hit(event) {
    const object = hitTarget(event);
    if (object === corner) onExpandMap();
    else if (object === writing) onAuthors();
    else if (object?.parent === fixture) setLampLit(!glow.visible);
    else if (object) onPick(object.userData.rank);
  }

  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !active || !visible || tour || performance.now() < flightStart + flightMs) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: 0 };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) {
      if (active && visible && !tour && event.pointerType === "mouse") {
        const object = hitTarget(event);
        canvas.style.cursor = object ? "pointer" : "";
        canvas.title = object === corner ? "Развернуть карту" : "";
      }
      return;
    }
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (drag.moved < 4) return;
    theta -= dx * .006;
    phi = clamp(phi - dy * .005, .06, 1.04);
    requestDraw();
  });
  canvas.addEventListener("pointerup", event => {
    if (drag?.id !== event.pointerId) return;
    if (drag.moved < 5) hit(event);
    drag = null;
  });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("wheel", event => {
    if (!active || !visible || tour) return;
    event.preventDefault();
    zoom = clamp(zoom * Math.exp(event.deltaY * .001), .62, 1.45);
    requestDraw();
  }, { passive: false });
  canvas.addEventListener("webglcontextlost", event => {
    event.preventDefault();
    stop();
    sizeObserver.disconnect();
    renderer.dispose();
    onLost();
  });

  function stop() {
    active = false;
    tour = null;
    drag = null;
    cancelAnimationFrame(frame);
    frame = 0;
    version++;
    clearPins();
  }

  return {
    open(noMotion) {
      stop();
      resize();
      grid(map);
      phi = .36; theta = .04; zoom = 1;
      reduced = noMotion;
      setLampLit(true);
      flightStart = performance.now() + (reduced ? 0 : 125);
      flightMs = reduced ? 0 : 1560;
      active = true;
      requestDraw();
    },
    setMatches,
    setVisible(shown) {
      visible = shown;
      if (shown) requestDraw();
      else {
        if (drag && canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
        drag = null;
        canvas.style.cursor = "";
        canvas.removeAttribute("title");
        cancelAnimationFrame(frame);
        frame = 0;
      }
    },
    toggleLight() { setLampLit(!glow.visible); },
    showTour(player) { tour = player; drag = null; requestDraw(); },
    redraw: requestDraw,
    select(rank) { selected = rank; requestDraw(); },
    overhead() { phi = .06; theta = 0; zoom = 1; requestDraw(); },
    stop,
  };
}
