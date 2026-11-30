import * as T from "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.min.js";
import { makeArt } from "./art.js";
import { buildTableau } from "./tableaux.js";
import { cueAt } from "./timeline.mjs";

const spacing = 12;
const palette = ["#617869", "#557888", "#49736c", "#816957"];
const material = (color, roughness = .78, metalness = 0) => new T.MeshStandardMaterial({ color, roughness, metalness });
const wood = material("#795135"), trim = material("#362e26");
const brass = material("#b19761", .43, .48), enamel = material("#28473f", .40, .27);
const globe = new T.MeshBasicMaterial({ color: "#ffe4a9" });
const unitBox = new T.BoxGeometry();

function add(parent, geometry, finish, x, y, z) {
  const part = new T.Mesh(geometry, finish);
  part.position.set(x, y, z);
  part.castShadow = part.receiveShadow = true;
  parent.add(part);
  return part;
}

function box(parent, finish, x, y, z, w, h, d) {
  const part = add(parent, unitBox, finish, x, y, z);
  part.scale.set(w, h, d);
  return part;
}

const shade = new T.LatheGeometry([
  [.02, .24], [.13, .24], [.14, .17], [.22, .15], [.27, .04],
  [.39, -.03], [.48, -.09], [.48, -.115], [.44, -.115],
].map(([x, y]) => new T.Vector2(x, y)), 48);
const cable = new T.CylinderGeometry(.014, .014, 1.5, 8);
const lightDisk = new T.CylinderGeometry(.448, .448, .012, 48);
const boardPlane = new T.PlaneGeometry(3.6, 1.8);
const planks = ["#a28162", "#ab8869", "#97795e", "#a98665"].map(color => material(color));

function makeRoom(author, art) {
  const room = new T.Group();
  room.position.x = author * spacing;
  box(room, trim, 0, -.22, 0, 4.92, .38, 3.65);
  box(room, brass, 0, -.16, 0, 4.96, .034, 3.68);
  for (let i = 0; i < 10; i++) {
    box(room, planks[(i * 7 + author) % 4], 0, -.025, -1.63 + i * .36, 4.9, .05, .354);
  }
  const wall = material(palette[author]);
  box(room, wall, 0, 1.57, -1.72, 4.9, 3.14, .14);
  box(room, trim, 0, .12, -1.63, 4.86, .23, .08);
  box(room, wood, 0, 2.1, -1.53, 3.79, 1.99, .16);
  box(room, brass, 0, 2.1, -1.445, 3.66, 1.86, .035);
  const board = add(room, boardPlane, art.board[0], 0, 2.1, -1.38);
  board.castShadow = false;
  for (const x of [-2.32, 2.32]) box(room, wood, x, 1.58, -1.60, .09, 3.14, .09);
  box(room, trim, 0, 3.15, -1.70, 4.98, .075, .22);

  // The pendant hangs from a real bracket, above the little stage.
  box(room, enamel, -.83, 3.28, -.74, .075, .075, 1.90);
  const wire = add(room, cable, trim, -.83, 3.12, .18);
  wire.scale.y = .19;
  add(room, shade, enamel, -.83, 2.79, .18);
  const lens = add(room, lightDisk, globe, -.83, 2.679, .18);
  lens.castShadow = false;
  const frames = Array.from({ length: 3 }, (_, frame) => buildTableau(author, frame, art));
  room.add(...frames);
  function pose(frame) {
    frames.forEach((group, i) => { group.visible = i === frame; });
    board.material = art.board[frame];
  }
  pose(0);
  return { room, pose };
}

export function makeReel(authors, photos) {
  const scene = new T.Scene();
  scene.background = new T.Color("#172321");
  scene.fog = new T.FogExp2("#172321", .052);
  const rooms = authors.map(({ portrait }, i) => makeRoom(i, makeArt(i, portrait, photos)));
  scene.add(...rooms.map(({ room }) => room));
  box(scene, material("#293a34"), 18, -.59, 0, 160, .32, 100);
  scene.add(new T.HemisphereLight("#f2eee1", "#ac9b80", 1.50));
  const fill = new T.DirectionalLight("#c6dbf0", 1.12);
  const spot = new T.SpotLight("#ffe0a4", 36, 11, 1.14, .72, 2);
  spot.castShadow = true;
  spot.shadow.mapSize.set(1024, 1024);
  spot.shadow.bias = -.00045;
  spot.shadow.normalBias = .012;
  spot.shadow.camera.near = .12;
  scene.add(fill, fill.target, spot, spot.target);

  const camera = new T.PerspectiveCamera(35, 1, .05, 110);
  const aim = new T.Vector3();

  return function render(renderer, aspect, seconds, reduced) {
    const cue = cueAt(seconds);
    const next = Math.min(cue.author + 1, rooms.length - 1);
    const t = reduced ? 0 : T.MathUtils.smootherstep(cue.transfer, 0, 1);
    const x = (cue.author + t) * spacing;
    rooms.forEach(({ room, pose }, i) => {
      room.visible = i === cue.author || (t > 0 && i === next);
      if (room.visible) pose(i === cue.author ? cue.frame : 0);
    });

    // Each arc is a half-circle. The forward offset keeps the board in view at both ends.
    const angle = reduced ? .19 : (cue.progress - .5) * Math.PI;
    const radius = 4.35;
    let eyeX = cue.author * spacing + radius * Math.sin(angle);
    let eyeZ = 1.65 + radius * Math.cos(angle);
    let eyeY = 2.04 + .24 * Math.cos(angle);
    if (cue.transfer > 0 && !reduced) {
      eyeX = T.MathUtils.lerp(cue.author * spacing + radius, next * spacing - radius, t);
      eyeZ = 1.65 + 3.4 * Math.sin(Math.PI * t);
      eyeY += .72 * Math.sin(Math.PI * t);
    }
    aim.set(x, 1.31, -.30);
    camera.position.set(eyeX, eyeY, eyeZ);
    camera.aspect = aspect;
    // Fit the stage and reserve the lower part of the screen for the signature.
    const height = Math.max(4.35, 5.05 / aspect) + 2.4 * Math.sin(Math.PI * t);
    camera.fov = T.MathUtils.radToDeg(2 * Math.atan(height / (2 * camera.position.distanceTo(aim))));
    camera.updateProjectionMatrix();
    camera.lookAt(aim);
    fill.position.set(x + 3, 5, 4);
    fill.target.position.set(x, 1, 0);
    spot.position.set(x - .83, 2.62, .18);
    spot.target.position.set(x + .1, .15, -.2);
    renderer.render(scene, camera);
  };
}
