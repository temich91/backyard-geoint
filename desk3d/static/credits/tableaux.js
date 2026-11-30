import * as T from "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.min.js";

// The figures and tools are posed in metres, with the audience on the +Z side.
const up = new T.Vector3(0, 1, 0);
const cube = new T.BoxGeometry();
const ball = new T.SphereGeometry(1, 20, 14);
const drum = new T.CylinderGeometry(1, 1, 1, 20);
const taper = new T.CylinderGeometry(.70, 1, 1, 16);
const sheet = new T.PlaneGeometry();
const body = new T.LatheGeometry([
  [0, -.50], [.48, -.48], [.71, -.36], [.82, -.04], [1, .24],
  [.95, .35], [.59, .44], [.33, .49], [0, .50],
].map(([x,y]) => new T.Vector2(x,y)), 24);

function paint(color, metalness = 0, roughness = .72) {
  return new T.MeshStandardMaterial({ color, metalness, roughness });
}
const porcelain = paint("#fff9ec", .04, .42);
const joints = paint("#cac9ba", .15, .43);
const paper = paint("#fffaf0");
const clip = paint("#eeb650", .45, .38);
const ink = paint("#263938", .12);
const petrol = paint("#397476", .27);
const mint = paint("#9dc8bb", .17);
const brass = paint("#d29c5f", .50);
const steel = paint("#a9b7ae", .58, .39);
const coral = paint("#d5674b", .17);
const wood = paint("#b4855a");
const carton = paint("#b98456");
const cartonEdge = paint("#d9ac78");
const cartonInside = paint("#795a44");
const screenGlow = new T.MeshBasicMaterial({ color: "#83d9c0" });
const orangeGlow = new T.MeshBasicMaterial({ color: "#ffac6a" });
const workScreen = paint("#203b42");

function group(parent, p = [0,0,0]) {
  const g = new T.Group();
  g.position.fromArray(p);
  parent.add(g);
  return g;
}
function part(parent, geometry, material, p, scale) {
  const object = new T.Mesh(geometry, material);
  object.position.fromArray(p);
  object.scale.fromArray(scale);
  object.castShadow = object.receiveShadow = true;
  parent.add(object);
  return object;
}
const box = (parent, material, p, w,h,d) => part(parent, cube, material, p, [w,h,d]);
const oval = (parent, material, p, x,y,z) => part(parent, ball, material, p, [x,y,z]);
const dot = (parent, material, p, r) => oval(parent, material, p, r,r,r);
function line(parent, a, b, radius, material, geometry = drum) {
  const delta = new T.Vector3().fromArray(b).sub(new T.Vector3().fromArray(a));
  const mid = a.map((n,i) => (n+b[i])/2);
  const object = part(parent, geometry, material, mid, [radius, delta.length(), radius]);
  object.quaternion.setFromUnitVectors(up, delta.normalize());
  return object;
}

// Each pair is an elbow/hand or a knee/ankle in the figure's local coordinates.
function figure(parent, kit, pose = {}) {
  const root = group(parent, pose.at);
  root.rotation.order = "YXZ";
  root.rotation.set(pose.tilt || 0, pose.turn || 0, pose.roll || 0);
  const hip = pose.hip || [0,.87,0];
  const neck = pose.neck || [0,1.46,0];
  const middle = hip.map((v,i) => (v + neck[i])/2);
  const spine = new T.Vector3().fromArray(neck).sub(new T.Vector3().fromArray(hip));
  const shoulders = hip.map((v,i) => v + .81*(neck[i]-v));
  const torso = part(root, body, porcelain, middle, [.245,spine.length(),.166]);
  torso.quaternion.setFromUnitVectors(up, spine.normalize());
  oval(root, joints, hip, .171,.114,.120);
  for (const side of [-1,1]) {
    const [elbow,hand] = (side < 0 ? pose.left : pose.right) ||
      [[side*.31,1.04,.04], [side*.3,.87,.10]];
    const shoulder = [shoulders[0] + side*.19, shoulders[1], shoulders[2]];
    dot(root, joints, shoulder, .078);
    line(root, shoulder, elbow, .083, porcelain, taper);
    dot(root, joints, elbow, .073);
    line(root, elbow, hand, .076, porcelain, taper);
    oval(root, porcelain, hand, .081,.083,.076);
    const [knee,ankle] = (side < 0 ? pose.leftLeg : pose.rightLeg) ||
      [[side*.13,.46,.045],[side*.16,.115,0]];
    const pelvis = [hip[0] + side*.105, hip[1], hip[2]];
    line(root, pelvis, knee, .104, porcelain, taper);
    dot(root, joints, knee, .078);
    line(root, knee, ankle, .089, porcelain, taper);
    dot(root, joints, ankle, .064);
    oval(root, porcelain, [ankle[0], ankle[1]-.032, ankle[2]+.065], .109,.080,.171);
  }
  line(root, neck, [neck[0],neck[1]+.12,neck[2]], .075, joints);
  const head = group(root, [neck[0],neck[1]+.237,neck[2]+.007]);
  head.rotation.order = "YXZ";
  head.rotation.set(pose.nod || 0, pose.look || 0, pose.cock || 0);
  oval(head, porcelain, [0,0,0], .244,.253,.213);
  for (const s of [-1,1]) oval(head, porcelain, [s*.23,-.008,0], .041,.071,.045);

  // A visibly clipped sheet, including a clean margin around a configured portrait.
  const mask = group(head,[0,.002,.197]);
  mask.rotation.z = -.035;
  box(mask,paper,[0,0,.008],.385,.425,.013);
  if (kit.face) part(mask,sheet,kit.face,[0,-.002,.016],[.337,.365,1]);
  box(mask,clip,[0,.203,.022],.117,.031,.026);
  box(mask,steel,[0,.224,.011],.056,.020,.019);
  return root;
}

function photo(parent, kit, n, p, {yaw=0, pitch=0, roll=0, w=.35} = {}) {
  const card = group(parent,p);
  card.rotation.order = "YXZ";
  card.rotation.set(pitch,yaw,roll);
  const h = w*.83;
  box(card,paper,[0,0,0],w,h,.009);
  const material = kit.photos?.length ? kit.photos[n % kit.photos.length] : petrol;
  part(card,sheet,material,[0,h*.048,.005],[w*.88,h*.73,1]);
  return card;
}

function archiveBox(parent,kit, p, rotation = 0, open = true) {
  const g = group(parent, p);
  g.rotation.y = rotation;
  const w=.77,h=.45,d=.58;
  box(g,cartonInside,[0,.045,0], w,.09,d);
  for (const s of [-1,1]) {
    box(g,carton,[0,h/2,s*d/2],w,h,.035);
    box(g,carton,[s*w/2,h/2,0],.035,h,d);
    if (open) {
      box(g,cartonEdge,[s*(w/2+.104),h+.058,0],.253,.018,d)
        .rotation.z = s*.51;
      box(g,cartonEdge,[0,h+.036,s*(d/2+.04)],w,.018,.13)
        .rotation.x = -s*.69;
    }
  }
  box(g,paper,[0,.245,d/2+.023],.26,.109,.004);
  box(g,ink,[0,.25,d/2+.028],.16,.021,.004);
  if (!open) {
    box(g,cartonEdge,[0,h+.017,0],w+.04,.045,d+.04);
    box(g,wood,[0,h+.044,0],.103,.013,d+.05);
  } else {
    for(let i=0;i<5;i++) photo(g,kit,i,[(i-2)*.025,.423+.02*(i%2),-.19+i*.078],
      {pitch:-.16-i*.035,roll:(i%3-1)*.09,w:.44});
  }
  return g;
}

function archive(parent, frame, kit) {
  if (frame === 0) {
    archiveBox(parent,kit,[-1.12,0,-.55],.19,false);
    archiveBox(parent,kit,[.34,0,.38],-.17);
    archiveBox(parent,kit,[1.13,0,-.49],.24,false);
    const person = figure(parent,kit,{at:[-.32,0,-.05],hip:[0,.65,0],neck:[.19,1.12,.22],
      nod:.32,look:-.46,cock:-.14,left:[[-.34,.94,.18],[-.42,.98,.42]],
      right:[[.49,.86,.30],[.52,.57,.47]],leftLeg:[[-.22,.36,.22],[-.33,.11,.05]],
      rightLeg:[[.23,.38,.14],[.21,.11,-.10]]});
    photo(person,kit,2,[-.46,1.07,.45],{yaw:-.50,roll:.17,w:.36});
  } else if (frame === 1) {
    archiveBox(parent,kit,[-1.22,0,.21],.33);
    figure(parent,kit,{at:[-.37,0,-.78],hip:[0,.87,.05],neck:[.07,1.47,-.06],
      look:.54,cock:-.12,left:[[-.37,1.23,-.21],[-.42,1.53,-.35]],
      right:[[.39,1.58,-.30],[.56,1.78,-.55]]});
    photo(parent,kit,1,[-.87,1.60,-1.17],{yaw:.18,roll:.11,w:.39});
    photo(parent,kit,4,[.28,1.82,-1.35],{roll:-.07,w:.42});
    dot(parent,coral,[.28,1.95,-1.32],.034);
  } else {
    archiveBox(parent,kit,[-1.24,0,-.76],-.18,false);
    const rnd = n => ((Math.sin(n*78.233+11.71)*43758.5453)%1+1)%1;
    // Uneven packets support the figure, with loose prints spilling onto the floor.
    for (let i=0; i<32; i++) {
      const a = i*2.4, r = Math.sqrt(i/32)*1.22;
      const x = Math.cos(a)*r, z = Math.sin(a)*r*.72;
      const height = (.30 + rnd(i+8)*.09) * Math.max(0, 1-r*r);
      const w = .39 + rnd(i+2)*.13;
      const pile = group(parent,[x,0,z]);
      pile.rotation.y = rnd(i)*Math.PI;
      if (height > .03) {
        box(pile,paper,[0,height/2,0],w*.97,height,w*.80);
        box(pile,cartonEdge,[.005,height*.58,0],w*.98,.012,w*.81);
      }
      photo(pile,kit,i,[0,height+.011,0],{pitch:-Math.PI/2,roll:(rnd(i+70)-.5)*.05,w});
    }
    figure(parent,kit,{at:[-.82,.36,.39],tilt:-1.48,turn:-1.04,look:.30,cock:-.16,
      left:[[-.45,1.32,.05],[-.55,1.6,.11]],right:[[.46,1.13,.09],[.55,1.01,.12]],
      leftLeg:[[-.23,.44,.18],[-.36,.10,.01]],rightLeg:[[.11,.47,.33],[.24,.15,.02]]});
    photo(parent,kit,2,[.02,.62,-.08],{pitch:-1.32,yaw:-.48,roll:.10,w:.35});
  }
}

function bench(parent,p,w=1.46,h=.72,d=.70) {
  const g = group(parent,p);
  box(g,wood,[0,h-.032,0],w,.074,d);
  for (const s of [-1,1]) {
    const x=s*(w/2-.07);
    for(const t of [-1,1]) box(g,petrol,[x,h/2,t*(d/2-.06)],.066,h-.04,.066);
    box(g,petrol,[x,.15,0],.064,.055,d-.06);
  }
  return g;
}
function stool(parent,p) {
  const g=group(parent,p);
  part(g,drum,wood,[0,.57,0],[.255,.082,.255]);
  for(let i=0;i<3;i++){
    const a=i*2*Math.PI/3;
    line(g,[Math.cos(a)*.16,.55,Math.sin(a)*.16],[Math.cos(a)*.26,.035,Math.sin(a)*.26],.035,ink);
  }
}
function robot(parent,p,open=false) {
  const g=group(parent,p);
  g.rotation.y=-.17;
  for(const s of [-1,1]){
    box(g,ink,[s*.206,.107,.067],.29,.17,.40);
    line(g,[s*.21,.19,0],[s*.21,.48,0],.085,steel);
    for(let i=0;i<3;i++) part(g,drum,ink,[s*.21,.25+i*.077,0],[.091,.031,.091]);
    box(g,petrol,[s*.40,.87,.015],.15,.34,.19).rotation.z=s*.12;
    dot(g,brass,[s*.409,.65,.03],.079);
    for(const j of [-1,1]) box(g,ink,[s*.408+j*.052,.56,.034],.038,.13,.07).rotation.z=-j*.23;
  }
  box(g,petrol,[0,.79,0],.68,.64,.42);
  box(g,ink,[0,.794,.22],.47,.37,.023);
  if(open){
    const panel=group(g,[.255,.795,.227]);
    panel.rotation.y=1.02;
    box(panel,mint,[.17,0,0],.34,.38,.025);
    for(let i=0;i<4;i++) box(g,i%2?brass:steel,[-.11+i*.068,.80,.243],.034,.22,.032);
  } else {
    box(g,mint,[0,.794,.242],.46,.36,.021);
    for(let i=0;i<4;i++) box(g,ink,[-.07,.70+.042*i,.256],.20,.015,.012);
    dot(g,coral,[.15,.83,.267],.043);
  }
  line(g,[0,1.11,0],[0,1.23,0],.13,brass);
  box(g,mint,[0,1.41,0],.59,.38,.40);
  box(g,ink,[0,1.43,.204],.52,.14,.028);
  for(const s of [-1,1]){
    oval(g,screenGlow,[s*.155,1.437,.227],.046,.043,.017);
    oval(g,brass,[s*.315,1.405,0],.045,.095,.095);
  }
  box(g,petrol,[0,1.294,.211],.16,.021,.013);
  line(g,[.17,1.59,0],[.23,1.77,0],.019,steel);
  dot(g,coral,[.24,1.79,0],.045);
  return g;
}
function screwdriver(parent,hand,tip) {
  const joint=hand.map((v,i)=>v+.40*(tip[i]-v));
  const butt=hand.map((v,i)=>v-.28*(tip[i]-v));
  line(parent,joint,tip,.021,steel);
  line(parent,butt,joint,.055,coral);
  line(parent,hand,joint,.058,ink);
}
function pencil(parent,hand,tip) {
  const butt=hand.map((v,i)=>v-.57*(tip[i]-v));
  const split=hand.map((v,i)=>v+.78*(tip[i]-v));
  line(parent,butt,split,.023,brass);
  line(parent,split,tip,.015,ink,taper);
}
function engineer(parent,frame,kit) {
  if(frame===0){
    const chassis = robot(parent, [-.40, 0, -.25], true);
    const worker = group(chassis, [.55, 0, .69]);
    worker.rotation.y = -2.18;
    const screw = [.14, .86, .265];
    const grip = [screw[0], screw[1], screw[2] + .26];
    // Use the same grip point for the tool and the hand, even after rotating the worker.
    const gripInPose = worker.worldToLocal(chassis.localToWorld(new T.Vector3(...grip))).toArray();
    figure(worker, kit, {
      hip: [0, .75, 0], neck: [0, 1.28, .10], nod: .36,
      right: [[.26, .85, .18], gripInPose],
      left: [[-.38, .92, .18], [-.286, 1.03, .455]],
      leftLeg: [[-.20, .43, .24], [-.24, .11, .10]],
      rightLeg: [[.20, .41, .12], [.23, .11, -.12]],
    });
    line(chassis, [.14, .86, .22], screw, .037, brass);
    screwdriver(chassis, grip, screw);
  }else if(frame===1){
    robot(parent,[-.99,0,.20],true);
    const g=figure(parent,kit,{at:[.47,0,-.79],hip:[0,.88,0],neck:[-.07,1.47,-.05],
      look:-.54,cock:.17,left:[[-.40,1.53,-.21],[-.51,1.69,-.42]],
      right:[[.35,1.31,-.20],[.42,1.42,-.48]]});
    pencil(g,[-.51,1.69,-.42],[-.60,1.83,-.60]);
    const ruler=box(g,brass,[.31,1.49,-.51],.56,.065,.020);
    ruler.rotation.z=.31;
  }else{
    robot(parent,[.29,0,.01]);
    stool(parent,[-.43,0,.06]);
    figure(parent,kit,{at:[-.46,0,.04],hip:[0,.68,0],neck:[.31,1.12,0],look:.65,
      nod:.28,cock:-.64,left:[[-.33,.90,.15],[-.07,.84,.32]],
      right:[[.35,.99,.23],[.52,1.08,.23]],
      leftLeg:[[-.18,.52,.35],[-.21,.11,.37]],rightLeg:[[.25,.54,.39],[.22,.11,.42]]});
  }
}

function arrow(parent, from, to, color) {
  const v=new T.Vector3().fromArray(to).sub(new T.Vector3().fromArray(from));
  const stem=new T.Vector3().fromArray(to).addScaledVector(v.clone().normalize(),-.12).toArray();
  line(parent,from,stem,.020,color);
  const tip=part(parent,new T.ConeGeometry(.060,.15,12),color,
    stem.map((n,i)=>(n+to[i])/2),[1,1,1]);
  tip.quaternion.setFromUnitVectors(up,v.normalize());
}
function vectors(parent) {
  const g=group(parent,[-.31,.73,-.15]);
  g.rotation.y=-.28;
  box(g,ink,[0,.044,.005],1.31,.086,.29);
  const halfRing=new T.RingGeometry(.45,.61,52,1,0,Math.PI);
  const surface=paint("#cfa66c",.35);
  surface.side=T.DoubleSide;
  part(g,halfRing,surface,[0,.12,.025],[1,1,1]);
  for(let i=0;i<=18;i++){
    const a=i*Math.PI/18, r=i%3===0?.48:.54;
    line(g,[r*Math.cos(a),.12+r*Math.sin(a),.045],[.602*Math.cos(a),.12+.602*Math.sin(a),.045],i%3===0?.010:.006,ink);
  }
  box(g,brass,[0,.12,.036],1.24,.041,.040);
  arrow(g,[0,.13,.079],[-.49,.67,.079],coral);
  arrow(g,[0,.13,.074],[.60,.48,.074],mint);
  dot(g,paper,[0,.13,.093],.041);
}
function screen(parent,p,w,h,laptop=false) {
  const g=group(parent,p);
  box(g,ink,[0,0,0],w,h,.055);
  box(g,workScreen,[0,0,.033],w*.90,h*.83,.015);
  box(g,mint,[-w*.21,h*.28,.047],w*.35,h*.05,.010);
  const widths=[.40,.27,.48,.34,.22];
  widths.forEach((len,i)=>{
    const indent=i===1||i===3?.07:0;
    box(g,i===3?brass:screenGlow,[(-.38+len/2+indent)*w,(.12-i*.081)*h,.047],w*len,h*.021,.012);
  });
  if(!laptop){
    box(g,steel,[0,-h*.69,-.01],.065,h*.43,.064);
    box(g,ink,[0,-h*.88,0],w*.37,.035,.21);
  }
  return g;
}
function keyboard(parent,p,w=.56,d=.21) {
  box(parent,ink,p,w,.035,d);
  for(let row=0;row<3;row++)
    box(parent,steel,[p[0],p[1]+.021,p[2]+(row-1)*d*.25],w*(row===2?.64:.87),.011,d*.10);
}
function tower(parent,p) {
  const g=group(parent,p);
  box(g,ink,[0,.49,0],.39,.95,.47);
  box(g,petrol,[0,.49,.245],.31,.865,.025);
  for(const y of [.33,.60]){
    const disk=part(g,drum,ink,[0,y,.268],[.117,.021,.117]);
    disk.rotation.x=Math.PI/2;
    for(let i=0;i<3;i++) box(g,mint,[0,y,.286],.166,.022,.014).rotation.z=i*Math.PI/3;
    dot(g,brass,[0,y,.292],.029);
  }
  box(g,screenGlow,[0,.839,.266],.12,.024,.010);
}
function usb(parent,p,angle=0) {
  const g=group(parent,p);
  g.rotation.z=angle;
  box(g,coral,[0,.050,0],.155,.226,.083);
  box(g,brass,[0,-.068,0],.149,.030,.080);
  box(g,steel,[0,.221,0],.118,.122,.053);
  for(const s of [-1,1]) box(g,ink,[s*.027,.231,.029],.025,.030,.006);
  box(g,paper,[0,.07,.044],.061,.025,.006);
}
const sittingLegs = {
  hip:[0,.69,0], leftLeg:[[-.18,.56,.36],[-.22,.115,.40]],
  rightLeg:[[.20,.54,.42],[.24,.115,.46]],
};

// Stage the seat, actor and computer together. In desk coordinates the actor
// faces +Z and each hand rests over its own half of the keyboard.
function typingDesk(parent, kit, portable) {
  const desk = group(parent, [0, 0, -.10]);
  desk.rotation.y = portable ? -1.83 : 1.83;
  bench(desk, [0, 0, .29], portable ? 1.45 : 1.82, .73, .78);
  stool(desk, [0, 0, -.42]);
  const palmY = portable ? .89 : .85;
  figure(desk, kit, {
    ...sittingLegs, at: [0, 0, -.42], neck: [0, 1.23, .07],
    nod: portable ? .19 : .08,
    left:  [[-.235, .86, .15], [-.135, palmY, .455]],
    right: [[ .235, .86, .15], [ .135, palmY, .455]],
  });
  if (portable) {
    laptop(desk, [0, .74, .045]);
    usb(desk, [.51, .79, .21], -1.51);
  } else {
    const monitors = group(desk, [0, 0, .49]);
    monitors.rotation.y = Math.PI;
    screen(monitors, [0, 1.20, 0], .89, .52);
    screen(monitors, [.66, 1.13, .07], .42, .43).rotation.y = -.42;
    keyboard(desk, [0, .755, .035], .56);
    tower(desk, [-1.13, 0, .34]);
  }
}
function workstation(parent,frame,kit) {
  if(frame===0){
    bench(parent,[-.31,0,-.12],1.48);
    vectors(parent);
    const g=figure(parent,kit,{at:[.66,0,.08],hip:[0,.84,0],neck:[-.11,1.40,-.03],
      look:-.98,nod:.36,left:[[-.45,1.22,-.01],[-.58,1.22,-.10]],
      right:[[.33,1.10,.16],[.22,1.19,.30]]});
    pencil(g,[-.58,1.22,-.10],[-.72,1.14,-.15]);
  }else if(frame===1){
    typingDesk(parent, kit, false);
  }else{
    tower(parent,[-1.03,0,-.47]);
    const g=figure(parent,kit,{at:[.02,0,0],look:.60,cock:-.14,nod:-.16,
      left:[[-.41,1.06,.11],[-.25,.93,.20]],
      right:[[.43,1.59,.08],[.49,1.96,.12]],leftLeg:[[-.18,.47,.09],[-.26,.12,0]],
      rightLeg:[[.17,.52,-.04],[.26,.12,-.05]]});
    usb(g,[.49,1.99,.132],-.26);
  }
}

function laptop(parent,p) {
  const g=group(parent,p);
  g.rotation.y=Math.PI;
  box(g,steel,[0,.024,0],.66,.048,.44);
  keyboard(g,[0,.055,.009],.55,.21);
  box(g,ink,[0,.050,.154],.158,.008,.062);
  const lid=screen(g,[0,.246,-.232],.65,.43,true);
  lid.rotation.x=-.19;
}
function analyst(parent,frame,kit) {
  if(frame===0){
    stool(parent,[-.29,0,.05]);
    figure(parent,kit,{at:[-.28,0,.06],...sittingLegs,neck:[-.21,1.11,-.10],nod:-.22,look:-.46,cock:.72,
      left:[[-.38,.89,.04],[-.37,1.16,.02]],
      right:[[.27,.91,.20],[.11,.74,.27]]});
    usb(parent,[-.58,1.97,-.03],2.69);
    for(let i=0;i<3;i++){
      const x=-.65+i*.084;
      line(parent,[x,2.12+.034*(i%2),-.046],[x-.045,2.25+.055*(i%2),-.046],.008,brass);
    }
  }else if(frame===1){
    typingDesk(parent, kit, true);
  }else{
    stool(parent,[-1.05,0,.14]);
    const g=figure(parent,kit,{at:[-.30,0,-.79],hip:[-.04,.87,0],neck:[.09,1.47,-.04],
      look:1.12,cock:-.11,right:[[.42,1.56,-.23],[.53,1.71,-.48]],
      left:[[-.29,1.20,-.23],[-.20,1.31,-.48]]});
    line(g,[.50,1.65,-.40],[.61,1.80,-.605],.035,ink);
    line(g,[.61,1.80,-.605],[.63,1.83,-.638],.017,coral,taper);
    box(g,brass,[.03,1.35,-.54],.65,.064,.030);
  }
}

const makers=[archive,engineer,workstation,analyst];
export function buildTableau(author, frame, kit) {
  const tableau=new T.Group();
  makers[author](tableau,frame,kit);
  return tableau;
}
