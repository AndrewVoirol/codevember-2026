import * as THREE from 'three/webgpu';
import {
  APERTURE_PLANE_OFFSET,
  ARCH_HALF_WIDTH,
  ARCH_RADIUS,
  ARCH_SILL_Y,
  ARCH_SPRING_Y,
  CUBE_HALF,
  PORTAL_FACES,
  PORTAL_FACE_ORDER,
  type PortalFaceId,
} from './portalWorlds';

export interface PortalMaterialsContract {
  matteBasalt: THREE.Material;
  basaltAccent: THREE.Material;
  satinBrass: THREE.Material;
  darkBrassFastener: THREE.Material;
  portalMaterials: Record<PortalFaceId, THREE.Material>;
}

export interface PortalCubeAssembly {
  group: THREE.Group;
  portalMeshes: Record<PortalFaceId, THREE.Mesh>;
  portalHitMeshes: THREE.Mesh[];
  exteriorHitMeshes: THREE.Mesh[];
  solidMeshes: THREE.Mesh[];
  dispose: () => void;
}

interface MeshBuilder {
  positions: number[];
  normals: number[];
  uvs: number[];
}

function createBuilder(): MeshBuilder {
  return { positions: [], normals: [], uvs: [] };
}

function pushTri(
  b: MeshBuilder,
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  p2: THREE.Vector3,
  n: THREE.Vector3
): void {
  b.positions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
  b.normals.push(n.x, n.y, n.z, n.x, n.y, n.z, n.x, n.y, n.z);
  b.uvs.push(0, 0, 1, 0, 0, 1);
}

function pushTriSmooth(
  b: MeshBuilder,
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  p2: THREE.Vector3,
  n0: THREE.Vector3,
  n1: THREE.Vector3,
  n2: THREE.Vector3
): void {
  b.positions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
  b.normals.push(n0.x, n0.y, n0.z, n1.x, n1.y, n1.z, n2.x, n2.y, n2.z);
  b.uvs.push(0, 0, 1, 0, 0, 1);
}

/**
 * Emits a smooth-normal curved quad guaranteed to wind strictly outward CCW around `expectedOutNormal`.
 * Eliminates polygonal faceting bands across semicircular brass arch moldings, stone archivolts & compass rings.
 */
function pushSmoothQuad(
  b: MeshBuilder,
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  p2: THREE.Vector3,
  p3: THREE.Vector3,
  n0: THREE.Vector3,
  n1: THREE.Vector3,
  n2: THREE.Vector3,
  n3: THREE.Vector3,
  expectedOutNormal: THREE.Vector3
): void {
  const e1 = p1.clone().sub(p0);
  const e2 = p2.clone().sub(p0);
  const cross = new THREE.Vector3().crossVectors(e1, e2);
  if (cross.dot(expectedOutNormal) >= 0) {
    pushTriSmooth(b, p0, p1, p2, n0, n1, n2);
    pushTriSmooth(b, p0, p2, p3, n0, n2, n3);
  } else {
    pushTriSmooth(b, p0, p3, p2, n0, n3, n2);
    pushTriSmooth(b, p0, p2, p1, n0, n2, n1);
  }
}

/**
 * Emits a convex polygon sorted counter-clockwise around `outwardNormal`,
 * ensuring exact outward winding (`inwardTri === 0`) and flat architectural bevel normals.
 */
function pushConvexFace(
  b: MeshBuilder,
  verts: THREE.Vector3[],
  outwardNormal: THREE.Vector3
): void {
  if (verts.length < 3) return;
  const n = outwardNormal.clone().normalize();
  const center = new THREE.Vector3();
  for (let i = 0; i < verts.length; i++) center.add(verts[i]);
  center.divideScalar(verts.length);

  const up = Math.abs(n.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const tangent = new THREE.Vector3().crossVectors(up, n).normalize();
  const bitangent = new THREE.Vector3().crossVectors(n, tangent).normalize();

  const sorted = verts
    .map((v) => {
      const rel = v.clone().sub(center);
      return { v, ang: Math.atan2(rel.dot(bitangent), rel.dot(tangent)) };
    })
    .sort((a, bItem) => a.ang - bItem.ang);

  for (let i = 1; i < sorted.length - 1; i++) {
    pushTri(b, sorted[0].v, sorted[i].v, sorted[i + 1].v, n);
  }
}

/**
 * Appends a watertight 26-face chamfered rectangular block centered at `(cx, cy, cz)`
 * directly into `b` (optionally rotated around Y by `rotY`).
 */
function appendChamferedBlock(
  b: MeshBuilder,
  cx: number,
  cy: number,
  cz: number,
  hx: number,
  hy: number,
  hz: number,
  bevel: number,
  rotY = 0
): void {
  const bx = Math.min(bevel, hx * 0.45);
  const by = Math.min(bevel, hy * 0.45);
  const bz = Math.min(bevel, hz * 0.45);
  const ix = hx - bx;
  const iy = hy - by;
  const iz = hz - bz;

  const cosR = Math.cos(rotY);
  const sinR = Math.sin(rotY);

  const xformPt = (x: number, y: number, z: number): THREE.Vector3 => {
    const rx = x * cosR + z * sinR;
    const rz = -x * sinR + z * cosR;
    return new THREE.Vector3(cx + rx, cy + y, cz + rz);
  };
  const xformDir = (x: number, y: number, z: number): THREE.Vector3 => {
    const rx = x * cosR + z * sinR;
    const rz = -x * sinR + z * cosR;
    return new THREE.Vector3(rx, y, rz).normalize();
  };

  const vx = (sx: number, sy: number, sz: number) => xformPt(sx * hx, sy * iy, sz * iz);
  const vy = (sx: number, sy: number, sz: number) => xformPt(sx * ix, sy * hy, sz * iz);
  const vz = (sx: number, sy: number, sz: number) => xformPt(sx * ix, sy * iy, sz * hz);

  for (const s of [-1, 1]) {
    pushConvexFace(b, [vx(s, -1, -1), vx(s, 1, -1), vx(s, 1, 1), vx(s, -1, 1)], xformDir(s, 0, 0));
    pushConvexFace(b, [vy(-1, s, -1), vy(1, s, -1), vy(1, s, 1), vy(-1, s, 1)], xformDir(0, s, 0));
    pushConvexFace(b, [vz(-1, -1, s), vz(1, -1, s), vz(1, 1, s), vz(-1, 1, s)], xformDir(0, 0, s));
  }

  for (const s1 of [-1, 1]) {
    for (const s2 of [-1, 1]) {
      pushConvexFace(
        b,
        [vx(s1, s2, -1), vx(s1, s2, 1), vy(s1, s2, 1), vy(s1, s2, -1)],
        xformDir(s1, s2, 0)
      );
      pushConvexFace(
        b,
        [vx(s1, -1, s2), vx(s1, 1, s2), vz(s1, 1, s2), vz(s1, -1, s2)],
        xformDir(s1, 0, s2)
      );
      pushConvexFace(
        b,
        [vy(-1, s1, s2), vy(1, s1, s2), vz(1, s1, s2), vz(-1, s1, s2)],
        xformDir(0, s1, s2)
      );
    }
  }

  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        pushConvexFace(b, [vx(sx, sy, sz), vy(sx, sy, sz), vz(sx, sy, sz)], xformDir(sx, sy, sz));
      }
    }
  }
}

/**
 * Appends a watertight convex 2D polygon extruded along a cardinal face's outward normal
 * from `dBack` to `dFront`, with an optional slight chamfer inset on the front face.
 */
function appendFaceExtrudedQuad(
  b: MeshBuilder,
  faceId: PortalFaceId,
  quadUv: ReadonlyArray<readonly [number, number]>,
  dBack: number,
  dFront: number,
  frontBevelInset = 0
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);

  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v)
      .addScaledVector(nVec, d);

  // Ensure 2D polygon is strictly CCW in (u, v)
  let area2 = 0;
  for (let i = 0; i < quadUv.length; i++) {
    const [x0, y0] = quadUv[i];
    const [x1, y1] = quadUv[(i + 1) % quadUv.length];
    area2 += x0 * y1 - x1 * y0;
  }
  const poly = area2 >= 0 ? [...quadUv] : [...quadUv].reverse();

  const backVerts = poly.map(([u, v]) => toWorld(u, v, dBack));
  const frontShoulderVerts = poly.map(([u, v]) => toWorld(u, v, dFront - frontBevelInset));

  // Centroid for optional front chamfer cap
  let cu = 0;
  let cv = 0;
  for (let i = 0; i < poly.length; i++) {
    cu += poly[i][0];
    cv += poly[i][1];
  }
  cu /= poly.length;
  cv /= poly.length;

  const hasBevel = frontBevelInset > 1e-5;
  const frontCapVerts = hasBevel
    ? poly.map(([u, v]) => {
        const du = u - cu;
        const dv = v - cv;
        const len = Math.max(1e-5, Math.hypot(du, dv));
        const shrink = Math.min(0.35, frontBevelInset / len);
        return toWorld(u - du * shrink, v - dv * shrink, dFront);
      })
    : poly.map(([u, v]) => toWorld(u, v, dFront));

  // Front & back caps
  pushConvexFace(b, frontCapVerts, nVec);
  pushConvexFace(b, backVerts, nVec.clone().negate());

  // Side walls (and 45-deg bevel collar if beveled)
  const count = poly.length;
  for (let i = 0; i < count; i++) {
    const j = (i + 1) % count;
    const du = poly[j][0] - poly[i][0];
    const dv = poly[j][1] - poly[i][1];
    // For CCW 2D polygon, outward edge normal is (+dv, -du)
    const outSide = new THREE.Vector3()
      .addScaledVector(rVec, dv)
      .addScaledVector(uVec, -du)
      .normalize();

    const upperEdge = hasBevel ? frontShoulderVerts : frontCapVerts;
    pushConvexFace(b, [backVerts[i], backVerts[j], upperEdge[j], upperEdge[i]], outSide);

    if (hasBevel) {
      const bevelN = outSide.clone().add(nVec).normalize();
      pushConvexFace(
        b,
        [frontShoulderVerts[i], frontShoulderVerts[j], frontCapVerts[j], frontCapVerts[i]],
        bevelN
      );
    }
  }
}

/**
 * Appends a watertight closed beveled cylinder / bolt boss along axis `axisDir`
 * centered at `center`, with radius `radius` and total length `length`.
 */
function appendChamferedCylinder(
  b: MeshBuilder,
  center: THREE.Vector3,
  axisDir: THREE.Vector3,
  radius: number,
  length: number,
  segments = 14,
  bevel = 0.004
): void {
  const n = axisDir.clone().normalize();
  const up = Math.abs(n.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const t1 = new THREE.Vector3().crossVectors(up, n).normalize();
  const t2 = new THREE.Vector3().crossVectors(n, t1).normalize();

  const halfL = length * 0.5;
  const bv = Math.min(bevel, radius * 0.35, halfL * 0.4);
  const rCap = radius - bv;

  const ringPts = (zOff: number, r: number): THREE.Vector3[] => {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      const ca = Math.cos(a) * r;
      const sa = Math.sin(a) * r;
      pts.push(
        center
          .clone()
          .addScaledVector(n, zOff)
          .addScaledVector(t1, ca)
          .addScaledVector(t2, sa)
      );
    }
    return pts;
  };

  const botCap = ringPts(-halfL, rCap);
  const botShoulder = ringPts(-halfL + bv, radius);
  const topShoulder = ringPts(halfL - bv, radius);
  const topCap = ringPts(halfL, rCap);

  pushConvexFace(b, topCap, n);
  pushConvexFace(b, botCap, n.clone().negate());

  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const midA = ((i + 0.5) / segments) * Math.PI * 2;
    const radial = t1
      .clone()
      .multiplyScalar(Math.cos(midA))
      .addScaledVector(t2, Math.sin(midA))
      .normalize();

    pushConvexFace(
      b,
      [botShoulder[i], botShoulder[j], topShoulder[j], topShoulder[i]],
      radial
    );
    pushConvexFace(
      b,
      [topShoulder[i], topShoulder[j], topCap[j], topCap[i]],
      radial.clone().add(n).normalize()
    );
    pushConvexFace(
      b,
      [botCap[i], botCap[j], botShoulder[j], botShoulder[i]],
      radial.clone().sub(n).normalize()
    );
  }
}

/**
 * Appends a watertight closed beveled cylinder with smooth analytical cylindrical & 45° bevel normals
 * so studio strip reflections glide continuously across barrel hinge knuckles, finials & turned knobs.
 */
function appendSmoothChamferedCylinder(
  b: MeshBuilder,
  center: THREE.Vector3,
  axisDir: THREE.Vector3,
  radius: number,
  length: number,
  segments = 16,
  bevel = 0.0025,
  bevelBottom = true
): void {
  const n = axisDir.clone().normalize();
  const up = Math.abs(n.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const t1 = new THREE.Vector3().crossVectors(up, n).normalize();
  const t2 = new THREE.Vector3().crossVectors(n, t1).normalize();

  const halfL = length * 0.5;
  const bv = Math.min(bevel, radius * 0.36, halfL * 0.42);
  const bvBot = bevelBottom ? bv : 0;
  const rTopCap = radius - bv;
  const rBotCap = radius - bvBot;

  const botCap: THREE.Vector3[] = [];
  const botShoulder: THREE.Vector3[] = [];
  const topShoulder: THREE.Vector3[] = [];
  const topCap: THREE.Vector3[] = [];
  const radV: THREE.Vector3[] = [];
  const bevTopV: THREE.Vector3[] = [];
  const bevBotV: THREE.Vector3[] = [];

  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const rad = t1.clone().multiplyScalar(ca).addScaledVector(t2, sa).normalize();
    radV.push(rad);
    bevTopV.push(rad.clone().add(n).normalize());
    bevBotV.push(rad.clone().sub(n).normalize());

    botCap.push(center.clone().addScaledVector(n, -halfL).addScaledVector(rad, rBotCap));
    botShoulder.push(center.clone().addScaledVector(n, -halfL + bvBot).addScaledVector(rad, radius));
    topShoulder.push(center.clone().addScaledVector(n, halfL - bv).addScaledVector(rad, radius));
    topCap.push(center.clone().addScaledVector(n, halfL).addScaledVector(rad, rTopCap));
  }

  pushConvexFace(b, topCap, n);
  pushConvexFace(b, botCap, n.clone().negate());

  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const midA = ((i + 0.5) / segments) * Math.PI * 2;
    const midRad = t1
      .clone()
      .multiplyScalar(Math.cos(midA))
      .addScaledVector(t2, Math.sin(midA))
      .normalize();

    pushSmoothQuad(
      b,
      botShoulder[i],
      botShoulder[j],
      topShoulder[j],
      topShoulder[i],
      radV[i],
      radV[j],
      radV[j],
      radV[i],
      midRad
    );
    if (bv > 1e-5) {
      pushSmoothQuad(
        b,
        topShoulder[i],
        topShoulder[j],
        topCap[j],
        topCap[i],
        bevTopV[i],
        bevTopV[j],
        bevTopV[j],
        bevTopV[i],
        midRad.clone().add(n).normalize()
      );
    }
    if (bvBot > 1e-5) {
      pushSmoothQuad(
        b,
        botCap[i],
        botCap[j],
        botShoulder[j],
        botShoulder[i],
        bevBotV[i],
        bevBotV[j],
        bevBotV[j],
        bevBotV[i],
        midRad.clone().sub(n).normalize()
      );
    }
  }
}

/**
 * Appends a watertight 26-face chamfered rectangular box expressed in a portal face's
 * right-handed local coordinates `(u, v, d)` with optional in-plane rotation `rotInPlane` around face normal.
 */
function appendFaceChamferedBox(
  b: MeshBuilder,
  faceId: PortalFaceId,
  cu: number,
  cv: number,
  cd: number,
  hu: number,
  hv: number,
  hd: number,
  bevel: number,
  rotInPlane = 0
): void {
  const f = PORTAL_FACES[faceId];
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);

  const bx = Math.min(bevel, hu * 0.45);
  const by = Math.min(bevel, hv * 0.45);
  const bz = Math.min(bevel, hd * 0.45);
  const ix = hu - bx;
  const iy = hv - by;
  const iz = hd - bz;

  const cosR = Math.cos(rotInPlane);
  const sinR = Math.sin(rotInPlane);

  const xformPt = (x: number, y: number, z: number): THREE.Vector3 => {
    const ru = x * cosR - y * sinR;
    const rv = x * sinR + y * cosR;
    return new THREE.Vector3()
      .addScaledVector(rVec, cu + ru)
      .addScaledVector(uVec, cv + rv)
      .addScaledVector(nVec, cd + z);
  };
  const xformDir = (x: number, y: number, z: number): THREE.Vector3 => {
    const ru = x * cosR - y * sinR;
    const rv = x * sinR + y * cosR;
    return new THREE.Vector3()
      .addScaledVector(rVec, ru)
      .addScaledVector(uVec, rv)
      .addScaledVector(nVec, z)
      .normalize();
  };

  const vx = (sx: number, sy: number, sz: number) => xformPt(sx * hu, sy * iy, sz * iz);
  const vy = (sx: number, sy: number, sz: number) => xformPt(sx * ix, sy * hv, sz * iz);
  const vz = (sx: number, sy: number, sz: number) => xformPt(sx * ix, sy * iy, sz * hd);

  for (const s of [-1, 1]) {
    pushConvexFace(b, [vx(s, -1, -1), vx(s, 1, -1), vx(s, 1, 1), vx(s, -1, 1)], xformDir(s, 0, 0));
    pushConvexFace(b, [vy(-1, s, -1), vy(1, s, -1), vy(1, s, 1), vy(-1, s, 1)], xformDir(0, s, 0));
    pushConvexFace(b, [vz(-1, -1, s), vz(1, -1, s), vz(1, 1, s), vz(-1, 1, s)], xformDir(0, 0, s));
  }

  for (const s1 of [-1, 1]) {
    for (const s2 of [-1, 1]) {
      pushConvexFace(
        b,
        [vx(s1, s2, -1), vx(s1, s2, 1), vy(s1, s2, 1), vy(s1, s2, -1)],
        xformDir(s1, s2, 0)
      );
      pushConvexFace(
        b,
        [vx(s1, -1, s2), vx(s1, 1, s2), vz(s1, 1, s2), vz(s1, -1, s2)],
        xformDir(s1, 0, s2)
      );
      pushConvexFace(
        b,
        [vy(-1, s1, s2), vy(1, s1, s2), vz(1, s1, s2), vz(-1, s1, s2)],
        xformDir(0, s1, s2)
      );
    }
  }

  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        pushConvexFace(b, [vx(sx, sy, sz), vy(sx, sy, sz), vz(sx, sy, sz)], xformDir(sx, sy, sz));
      }
    }
  }
}

/**
 * Appends a true watertight machined slotted screw seated at `baseCenter` along `axisDir`:
 * - Optional countersunk collar washer (`collarBuilder`)
 * - Solid cylindrical screw base forming the real recessed floor of the screwdriver slot
 * - Two opposing strictly convex chamfered D-lobe half-crowns separated by a true physical slot trench
 *   oriented at `slotAngle` so studio light catches crisp opposing bevels along the slot lips.
 */
function appendMachinedSlottedScrew(
  headBuilder: MeshBuilder,
  collarBuilder: MeshBuilder | null,
  baseCenter: THREE.Vector3,
  axisDir: THREE.Vector3,
  radius: number,
  headHeight: number,
  slotAngle: number,
  withCollar = true,
  collarRadiusPad = 0.0042,
  collarHeight = 0.0032
): void {
  const n = axisDir.clone().normalize();
  const negN = n.clone().negate();
  const up = Math.abs(n.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const t1 = new THREE.Vector3().crossVectors(up, n).normalize();
  const t2 = new THREE.Vector3().crossVectors(n, t1).normalize();

  const cosA = Math.cos(slotAngle);
  const sinA = Math.sin(slotAngle);
  const sDir = t1.clone().multiplyScalar(cosA).addScaledVector(t2, sinA).normalize();
  const pDir = t1.clone().multiplyScalar(-sinA).addScaledVector(t2, cosA).normalize();

  let dStart = 0;
  if (withCollar && collarBuilder) {
    const embed = 0.0014;
    const totalCollarH = collarHeight + embed;
    appendSmoothChamferedCylinder(
      collarBuilder,
      baseCenter.clone().addScaledVector(n, (collarHeight - embed) * 0.5),
      n,
      radius + collarRadiusPad,
      totalCollarH,
      10,
      Math.min(0.0013, collarHeight * 0.38),
      false
    );
    dStart = collarHeight - 0.0006;
  }

  // Solid base cylinder forming the recessed floor of the screwdriver slot
  const baseH = headHeight * 0.44;
  const baseEmbed = 0.0014;
  appendSmoothChamferedCylinder(
    headBuilder,
    baseCenter.clone().addScaledVector(n, dStart + (baseH - baseEmbed) * 0.5),
    n,
    radius,
    baseH + baseEmbed,
    10,
    Math.min(0.0012, radius * 0.14),
    false
  );

  // Two opposing strictly convex chamfered D-lobe crowns framing a physical screwdriver slot
  const rCrown = radius * 0.955;
  const halfSlot = radius * 0.185;
  const dBot = dStart + baseH - 0.0004;
  const dTop = dStart + headHeight;
  const lobeH = dTop - dBot;
  const bv = Math.min(radius * 0.20, lobeH * 0.36);

  const alpha0 = Math.asin(Math.min(0.8, halfSlot / rCrown));
  const alpha1 = Math.PI - alpha0;
  const arcSteps = 3;

  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    baseCenter
      .clone()
      .addScaledVector(sDir, u)
      .addScaledVector(pDir, v)
      .addScaledVector(n, d);

  for (const side of [1, -1] as const) {
    const poly2D: Array<[number, number]> = [];
    for (let k = 0; k <= arcSteps; k++) {
      const a = alpha0 + (k / arcSteps) * (alpha1 - alpha0);
      poly2D.push([side * Math.cos(a) * rCrown, side * Math.sin(a) * rCrown]);
    }

    let cu = 0;
    let cv = 0;
    for (let i = 0; i < poly2D.length; i++) {
      cu += poly2D[i][0];
      cv += poly2D[i][1];
    }
    cu /= poly2D.length;
    cv /= poly2D.length;

    const botVerts = poly2D.map(([u, v]) => toWorld(u, v, dBot));
    const shVerts = poly2D.map(([u, v]) => toWorld(u, v, dTop - bv));
    const topVerts = poly2D.map(([u, v]) => {
      const du = u - cu;
      const dv = v - cv;
      const dist = Math.max(1e-5, Math.hypot(du, dv));
      const shrink = Math.min(0.32, bv / dist);
      return toWorld(u - du * shrink, v - dv * shrink, dTop);
    });

    pushConvexFace(headBuilder, topVerts, n);
    pushConvexFace(headBuilder, botVerts, negN);

    const cnt = poly2D.length;
    for (let i = 0; i < cnt; i++) {
      const j = (i + 1) % cnt;
      const du = poly2D[j][0] - poly2D[i][0];
      const dv = poly2D[j][1] - poly2D[i][1];
      // poly2D is strictly CCW in (sDir, pDir), so outward edge normal is (+dv, -du)
      const outSide = sDir.clone().multiplyScalar(dv).addScaledVector(pDir, -du).normalize();
      pushConvexFace(headBuilder, [botVerts[i], botVerts[j], shVerts[j], shVerts[i]], outSide);
      pushConvexFace(
        headBuilder,
        [shVerts[i], shVerts[j], topVerts[j], topVerts[i]],
        outSide.clone().add(n).normalize()
      );
    }
  }
}

/**
 * Emits a seamless 90°-wrapped corner L-bracket plate around corner quadrant `(sx, sz)`
 * spanning `[yMin, yMax]` with continuous 45° outer corner chamfer, crisp top/bottom/end bevels,
 * flush stone-contact back planes, and ZERO overlapping miter seam or notch artifacts.
 */
function appendSeamlessCornerLPlate(
  b: MeshBuilder,
  sx: 1 | -1,
  sz: 1 | -1,
  yMin: number,
  yMax: number,
  armLen: number,
  dInner: number,
  dOuter: number,
  bevel: number
): void {
  const armMin = CUBE_HALF - armLen;
  const bv = Math.min(bevel, (dOuter - dInner) * 0.36, (yMax - yMin) * 0.38);
  const k45 = bv * Math.SQRT2;

  // 9-point perimeter in positive quadrant (a = sx*x, c = sz*z), ordered CW around exterior
  const shAC: ReadonlyArray<readonly [number, number]> = [
    [armMin, dInner],
    [armMin, dOuter - bv],
    [armMin + bv, dOuter],
    [dOuter - bv, dOuter],
    [dOuter, dOuter - bv],
    [dOuter, armMin + bv],
    [dOuter - bv, armMin],
    [dInner, armMin],
    [dInner, dInner],
  ];
  // Top & bottom cap perimeter inset by `bv` on all 7 exposed exterior edges, flush on 2 back edges
  const capAC: ReadonlyArray<readonly [number, number]> = [
    [armMin + bv, dInner],
    [armMin + bv, dOuter - k45],
    [armMin + k45, dOuter - bv],
    [dOuter - k45, dOuter - bv],
    [dOuter - bv, dOuter - k45],
    [dOuter - bv, armMin + k45],
    [dOuter - k45, armMin + bv],
    [dInner, armMin + bv],
    [dInner, dInner],
  ];

  const pt = (ac: readonly [number, number], y: number) =>
    new THREE.Vector3(sx * ac[0], y, sz * ac[1]);

  const yBotSh = yMin + bv;
  const yTopSh = yMax - bv;

  const botCap = capAC.map((p) => pt(p, yMin));
  const botSh = shAC.map((p) => pt(p, yBotSh));
  const topSh = shAC.map((p) => pt(p, yTopSh));
  const topCap = capAC.map((p) => pt(p, yMax));

  const upN = new THREE.Vector3(0, 1, 0);
  const downN = new THREE.Vector3(0, -1, 0);

  // Star-shaped L-cap triangulation from interior corner vertex 8 (strictly non-overlapping)
  for (let i = 0; i < 7; i++) {
    pushConvexFace(b, [topCap[8], topCap[i], topCap[i + 1]], upN);
    pushConvexFace(b, [botCap[8], botCap[i], botCap[i + 1]], downN);
  }

  // Side walls + top/bottom 45° bevel bands on all 9 perimeter edges
  for (let i = 0; i < 9; i++) {
    const j = (i + 1) % 9;
    const da = shAC[j][0] - shAC[i][0];
    const dc = shAC[j][1] - shAC[i][1];
    // For CW perimeter in (a, c), outward normal in (a, c) is (-dc, +da)
    const outN = new THREE.Vector3(sx * -dc, 0, sz * da).normalize();

    if (i < 7) {
      pushConvexFace(b, [botSh[i], botSh[j], topSh[j], topSh[i]], outN);
      pushConvexFace(
        b,
        [topSh[i], topSh[j], topCap[j], topCap[i]],
        outN.clone().add(upN).normalize()
      );
      pushConvexFace(
        b,
        [botCap[i], botCap[j], botSh[j], botSh[i]],
        outN.clone().add(downN).normalize()
      );
    } else if (i === 7) {
      // Flush stone-contact X-back face (a = dInner): exact watertight 6-vertex hexagon closing edge 6->7 bevels
      pushConvexFace(b, [botCap[8], topCap[8], topCap[7], topSh[7], botSh[7], botCap[7]], outN);
    } else {
      // Flush stone-contact Z-back face (c = dInner): exact watertight 6-vertex hexagon closing edge 0->1 bevels
      pushConvexFace(b, [botCap[8], topCap[8], topCap[0], topSh[0], botSh[0], botCap[0]], outN);
    }
  }
}

/**
 * Appends a watertight vertical beveled portal jamb casing (used for Tiers 1, 2, 3) beveled strictly
 * on its vertical front edges so its top end-cap mates seamlessly with the semicircular arch ring.
 */
function appendVerticalBeveledJamb(
  b: MeshBuilder,
  faceId: PortalFaceId,
  uMin: number,
  uMax: number,
  v0: number,
  v1: number,
  d0: number,
  d1: number,
  bevel: number
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
  const negN = nVec.clone().negate();
  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v)
      .addScaledVector(nVec, d);

  const bv = Math.min(bevel, (uMax - uMin) * 0.34, (d1 - d0) * 0.35);

  const bL0 = toWorld(uMin, v0, d0);
  const bR0 = toWorld(uMax, v0, d0);
  const bL1 = toWorld(uMin, v1, d0);
  const bR1 = toWorld(uMax, v1, d0);

  const sL0 = toWorld(uMin, v0, d1 - bv);
  const sR0 = toWorld(uMax, v0, d1 - bv);
  const sL1 = toWorld(uMin, v1, d1 - bv);
  const sR1 = toWorld(uMax, v1, d1 - bv);

  const cL0 = toWorld(uMin + bv, v0, d1);
  const cR0 = toWorld(uMax - bv, v0, d1);
  const cL1 = toWorld(uMin + bv, v1, d1);
  const cR1 = toWorld(uMax - bv, v1, d1);

  const leftN = rVec.clone().negate();
  const rightN = rVec.clone();
  const upN = uVec.clone();
  const downN = uVec.clone().negate();

  pushConvexFace(b, [cL0, cR0, cR1, cL1], nVec);
  pushConvexFace(b, [bL0, bL1, bR1, bR0], negN);
  pushConvexFace(b, [sL0, cL0, cL1, sL1], leftN.clone().add(nVec).normalize());
  pushConvexFace(b, [cR0, sR0, sR1, cR1], rightN.clone().add(nVec).normalize());
  pushConvexFace(b, [bL0, sL0, sL1, bL1], leftN);
  pushConvexFace(b, [sR0, bR0, bR1, sR1], rightN);
  pushConvexFace(b, [bL1, sL1, cL1, cR1, sR1, bR1], upN);
  pushConvexFace(b, [bL0, bR0, sR0, cR0, cL0, sL0], downN);
}

/**
 * Appends a recessed 3-part dovetail masonry cramp (butterfly key) bridging a horizontal
 * ashlar basalt bed joint at `(uCenter, vSeam)` on `faceId` via strictly convex twin trapezoids:
 * - Dark-bronze mortised surround bridging solidly behind the chamfered stone bed-joint groove
 * - Satin-brass twin inlaid butterfly wedges catching grazing light
 * - Central dark-bronze waist locking bar + satin-brass dowel pin
 */
function appendFaceDovetailCramp(
  brassBuilder: MeshBuilder,
  darkBuilder: MeshBuilder,
  faceId: PortalFaceId,
  uCenter: number,
  vSeam: number
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);

  const halfH = 0.034;
  const wEnd = 0.024;
  const wWaist = 0.011;
  const seamGap = 0.0006;

  // Dark-bronze mortised surround (embedded back to CUBE_HALF - 0.014 behind the 11 mm stone seam bevel)
  appendFaceExtrudedQuad(
    darkBuilder,
    faceId,
    [
      [uCenter - wWaist, vSeam + seamGap],
      [uCenter + wWaist, vSeam + seamGap],
      [uCenter + wEnd, vSeam + halfH],
      [uCenter - wEnd, vSeam + halfH],
    ],
    CUBE_HALF - 0.014,
    CUBE_HALF + 0.0028,
    0.0014
  );
  appendFaceExtrudedQuad(
    darkBuilder,
    faceId,
    [
      [uCenter - wEnd, vSeam - halfH],
      [uCenter + wEnd, vSeam - halfH],
      [uCenter + wWaist, vSeam - seamGap],
      [uCenter - wWaist, vSeam - seamGap],
    ],
    CUBE_HALF - 0.014,
    CUBE_HALF + 0.0028,
    0.0014
  );

  // Satin-brass inlaid butterfly key wedges (inset cleanly inside the dark-bronze mortise)
  const wEndIn = 0.0195;
  const wWaistIn = 0.0085;
  const hIn = 0.0305;
  appendFaceExtrudedQuad(
    brassBuilder,
    faceId,
    [
      [uCenter - wWaistIn, vSeam + 0.0016],
      [uCenter + wWaistIn, vSeam + 0.0016],
      [uCenter + wEndIn, vSeam + hIn],
      [uCenter - wEndIn, vSeam + hIn],
    ],
    CUBE_HALF - 0.004,
    CUBE_HALF + 0.0066,
    0.0018
  );
  appendFaceExtrudedQuad(
    brassBuilder,
    faceId,
    [
      [uCenter - wEndIn, vSeam - hIn],
      [uCenter + wEndIn, vSeam - hIn],
      [uCenter + wWaistIn, vSeam - 0.0016],
      [uCenter - wWaistIn, vSeam - 0.0016],
    ],
    CUBE_HALF - 0.004,
    CUBE_HALF + 0.0066,
    0.0018
  );

  // Central dark-bronze waist locking saddle bridging the seam + proud satin-brass center dowel pin
  appendFaceChamferedBox(
    darkBuilder,
    faceId,
    uCenter,
    vSeam,
    CUBE_HALF + 0.0064,
    0.0135,
    0.0046,
    0.0030,
    0.0014
  );
  const pinCenter = new THREE.Vector3()
    .addScaledVector(rVec, uCenter)
    .addScaledVector(uVec, vSeam)
    .addScaledVector(nVec, CUBE_HALF + 0.0098);
  appendSmoothChamferedCylinder(brassBuilder, pinCenter, nVec, 0.0040, 0.0034, 10, 0.0011);
}

/**
 * Appends a precision 5-knuckle mortised architectural barrel hinge on the left vertical jamb
 * (`u < -brassOuterR`) of `faceId` centered vertically at `vCenter`:
 * - 5 alternating satin-brass (pier leaf) & oil-rubbed dark-bronze (portal frame leaf) smooth chamfered knuckles
 * - Continuous recessed dark-bronze internal pintle pin visible across the crisp 1.7 mm knuckle micro-seams
 * - Proud turned domed acorn hinge-pin finials top & bottom
 * - Flush mortised basalt pier leaf (dark-bronze gasket + chamfered satin-brass plate + 3 machined slotted screws)
 * - Returned dark-bronze crank-arms & reveal cheek strip strictly at `|u| >= 0.4385 > 0.438` linking to Tier 1 bezel
 */
function appendFaceBarrelHinge(
  brassBuilder: MeshBuilder,
  darkBuilder: MeshBuilder,
  faceId: PortalFaceId,
  vCenter: number,
  seedIdx: number
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v)
      .addScaledVector(nVec, d);

  // Barrel axis strictly outside aperture opening (|-0.455| - 0.0142 = 0.4408 > 0.438)
  const uBarrel = -0.455;
  const dBarrel = CUBE_HALF + 0.007; // 0.767 -> max d = 0.7812
  const rBarrel = 0.0142;
  const knuckleLen = 0.0205;
  const knucklePitch = 0.0222; // crisp 1.7 mm micro-seam gaps between alternating knuckles

  // Continuous recessed dark-bronze internal pintle pin bridging knuckle gaps
  appendSmoothChamferedCylinder(
    darkBuilder,
    toWorld(uBarrel, vCenter, dBarrel),
    uVec,
    0.0092,
    knucklePitch * 5 + 0.004,
    8,
    0.0012
  );

  // 5 interlocking chamfered barrel knuckles (0,2,4 satin-brass; 1,3 dark-bronze)
  for (let k = -2; k <= 2; k++) {
    const vK = vCenter + k * knucklePitch;
    const targetBuilder = Math.abs(k) % 2 === 0 ? brassBuilder : darkBuilder;
    appendSmoothChamferedCylinder(
      targetBuilder,
      toWorld(uBarrel, vK, dBarrel),
      uVec,
      rBarrel,
      knuckleLen,
      14,
      0.0024
    );
  }

  // Proud turned domed hinge-pin finials top & bottom
  for (const dirY of [1, -1] as const) {
    // Dark-bronze collar washer
    appendSmoothChamferedCylinder(
      darkBuilder,
      toWorld(uBarrel, vCenter + dirY * 0.0568, dBarrel),
      uVec,
      0.0130,
      0.0044,
      10,
      0.0012
    );
    // Turned brass lower acorn collar
    appendSmoothChamferedCylinder(
      brassBuilder,
      toWorld(uBarrel, vCenter + dirY * 0.0616, dBarrel),
      uVec,
      0.0110,
      0.0062,
      10,
      0.0020
    );
    // Turned brass domed tip finial
    appendSmoothChamferedCylinder(
      brassBuilder,
      toWorld(uBarrel, vCenter + dirY * 0.0666, dBarrel),
      uVec,
      0.0072,
      0.0050,
      10,
      0.0022
    );
  }

  // Flush mortised basalt pier leaf (dark-bronze mortise pad + chamfered satin-brass plate)
  appendFaceExtrudedQuad(
    darkBuilder,
    faceId,
    [
      [-0.552, vCenter - 0.057],
      [-0.455, vCenter - 0.057],
      [-0.455, vCenter + 0.057],
      [-0.552, vCenter + 0.057],
    ],
    CUBE_HALF - 0.005,
    CUBE_HALF + 0.0030,
    0.0014
  );
  appendFaceExtrudedQuad(
    brassBuilder,
    faceId,
    [
      [-0.548, vCenter - 0.053],
      [-0.455, vCenter - 0.053],
      [-0.455, vCenter + 0.053],
      [-0.548, vCenter + 0.053],
    ],
    CUBE_HALF + 0.001,
    CUBE_HALF + 0.0086,
    0.0024
  );

  // 3 machined slotted screws in staggered horological triangle pattern seating the pier leaf
  const screwSpecs: ReadonlyArray<readonly [number, number, number]> = [
    [-0.528, vCenter + 0.034, 0.42 + seedIdx * 0.31],
    [-0.494, vCenter, -0.68 + seedIdx * 0.27],
    [-0.528, vCenter - 0.034, 1.15 - seedIdx * 0.23],
  ];
  for (const [su, sv, sAng] of screwSpecs) {
    appendMachinedSlottedScrew(
      darkBuilder,
      brassBuilder,
      toWorld(su, sv, CUBE_HALF + 0.0084),
      nVec,
      0.0078,
      0.0052,
      sAng,
      true,
      0.0034,
      0.0022
    );
  }

  // Returned dark-bronze crank-arms connecting dark knuckles (k = ±1) into the recessed jamb casing
  // Strictly clear of portal opening: |u| >= 0.4383 > 0.438 and proud of 0.4386 stone liner
  for (const k of [-1, 1] as const) {
    const vK = vCenter + k * knucklePitch;
    appendFaceChamferedBox(
      darkBuilder,
      faceId,
      -0.4468,
      vK,
      0.755,
      0.0082,
      0.0082,
      0.013,
      0.0020
    );
  }
  appendFaceChamferedBox(
    darkBuilder,
    faceId,
    -0.4409,
    vCenter,
    0.732,
    0.0026,
    0.035,
    0.020,
    0.0014
  );
}

/**
 * Appends the opposing mechanical portal cam-latch & locking escutcheon (upper/mid right jamb)
 * plus a matching lower compression keep-clasp (right jamb, aligned opposite the lower hinge).
 * Strictly flush on the right basalt pier with all parts strictly clear of the portal aperture (`u >= +0.4385`).
 */
function appendFaceCamLatchAssembly(
  brassBuilder: MeshBuilder,
  darkBuilder: MeshBuilder,
  faceId: PortalFaceId,
  seedIdx: number
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v)
      .addScaledVector(nVec, d);

  // 1. Main Precision Rotary Cam-Latch & Locking Escutcheon (centered cleanly on Course 1 at vL = -0.130)
  const vL = -0.130;
  // Recessed dark-bronze mortise surround
  appendFaceExtrudedQuad(
    darkBuilder,
    faceId,
    [
      [0.448, vL - 0.086],
      [0.564, vL - 0.086],
      [0.564, vL + 0.086],
      [0.448, vL + 0.086],
    ],
    CUBE_HALF - 0.005,
    CUBE_HALF + 0.0030,
    0.0016
  );
  // Chamfered satin-brass strike & lock escutcheon plate
  appendFaceExtrudedQuad(
    brassBuilder,
    faceId,
    [
      [0.452, vL - 0.080],
      [0.558, vL - 0.080],
      [0.558, vL + 0.080],
      [0.452, vL + 0.080],
    ],
    CUBE_HALF + 0.001,
    CUBE_HALF + 0.0090,
    0.0026
  );

  // 4 machined slotted corner screws fastening the escutcheon plate
  const escScrews: ReadonlyArray<readonly [number, number, number]> = [
    [0.469, vL + 0.063, 0.35 + seedIdx * 0.29],
    [0.541, vL + 0.063, -0.52 + seedIdx * 0.21],
    [0.469, vL - 0.063, 1.04 - seedIdx * 0.33],
    [0.541, vL - 0.063, -1.18 + seedIdx * 0.19],
  ];
  for (const [su, sv, sAng] of escScrews) {
    appendMachinedSlottedScrew(
      darkBuilder,
      brassBuilder,
      toWorld(su, sv, CUBE_HALF + 0.0088),
      nVec,
      0.0070,
      0.0048,
      sAng,
      true,
      0.0032,
      0.0020
    );
  }

  // Horizontal sliding dark-bronze keeper bolt / locking tongue + returned inner reveal keeper nose
  appendFaceChamferedBox(
    darkBuilder,
    faceId,
    0.478,
    vL,
    CUBE_HALF + 0.0122,
    0.037,
    0.0132,
    0.0046,
    0.0022
  );
  // Returned keeper lug gripping the outer edge of Tier 1 bezel (u >= 0.4383 > 0.438, proud of 0.4386 stone liner)
  appendFaceChamferedBox(
    darkBuilder,
    faceId,
    0.4422,
    vL,
    0.755,
    0.0039,
    0.0148,
    0.0185,
    0.0016
  );

  // Machined satin-brass bolt-guide staple/bridge straddling the dark-bronze sliding bolt (0.4 mm physical clearance!)
  for (const railSide of [-1, 1] as const) {
    appendFaceChamferedBox(
      brassBuilder,
      faceId,
      0.476,
      vL + railSide * 0.0196,
      CUBE_HALF + 0.0136,
      0.0115,
      0.0052,
      0.0058,
      0.0018
    );
  }
  appendFaceChamferedBox(
    brassBuilder,
    faceId,
    0.476,
    vL,
    CUBE_HALF + 0.0194,
    0.0115,
    0.0248,
    0.0022,
    0.0015
  );

  // Sculpted rotary cam-latch drum, countersunk collar washer, cantilevered thumb-lever & slotted pivot pin
  const uCam = 0.519;
  const vCam = vL;
  // Dark-bronze countersunk collar washer
  appendSmoothChamferedCylinder(
    darkBuilder,
    toWorld(uCam, vCam, CUBE_HALF + 0.0102),
    nVec,
    0.0250,
    0.0062,
    18,
    0.0020
  );
  // Turned satin-brass rotary cam drum
  appendSmoothChamferedCylinder(
    brassBuilder,
    toWorld(uCam, vCam, CUBE_HALF + 0.0158),
    nVec,
    0.0188,
    0.0076,
    18,
    0.0022
  );

  // Cantilevered sculpted rotary thumb-lever angled cleanly downward into its locked detent position
  const leverAng = -1.28; // ~-73 deg from +u (clear of lower-right screw at (0.541, vL-0.063))
  const leverLen = 0.039;
  const midU = uCam + Math.cos(leverAng) * (leverLen * 0.5);
  const midV = vCam + Math.sin(leverAng) * (leverLen * 0.5);
  const tipU = uCam + Math.cos(leverAng) * leverLen;
  const tipV = vCam + Math.sin(leverAng) * leverLen;

  appendFaceChamferedBox(
    brassBuilder,
    faceId,
    midU,
    midV,
    CUBE_HALF + 0.0172,
    leverLen * 0.5,
    0.0068,
    0.0034,
    0.0018,
    leverAng
  );
  // Flared ergonomic thumb-paddle knob + recessed dark-bronze thumb-grip inset
  appendSmoothChamferedCylinder(
    brassBuilder,
    toWorld(tipU, tipV, CUBE_HALF + 0.0182),
    nVec,
    0.0112,
    0.0080,
    16,
    0.0024
  );
  appendSmoothChamferedCylinder(
    darkBuilder,
    toWorld(tipU, tipV, CUBE_HALF + 0.0224),
    nVec,
    0.0066,
    0.0024,
    14,
    0.0010
  );

  // Machined slotted center pivot pin locking the rotary cam drum
  appendMachinedSlottedScrew(
    darkBuilder,
    null,
    toWorld(uCam, vCam, CUBE_HALF + 0.0194),
    nVec,
    0.0092,
    0.0046,
    0.58 + seedIdx * 0.4,
    false
  );

  // Pair of precision rotational detent stop pins flanking the thumb-lever travel arc
  for (const stopSign of [-1, 1] as const) {
    appendSmoothChamferedCylinder(
      darkBuilder,
      toWorld(0.545, vCam + stopSign * 0.022, CUBE_HALF + 0.0114),
      nVec,
      0.0034,
      0.0056,
      10,
      0.0011
    );
  }

  // 2. Lower Matching Compression Keep-Clasp (centered on Course 0 at vK = -0.385, balancing lower barrel hinge)
  const vK = -0.385;
  appendFaceExtrudedQuad(
    darkBuilder,
    faceId,
    [
      [0.448, vK - 0.042],
      [0.532, vK - 0.042],
      [0.532, vK + 0.042],
      [0.448, vK + 0.042],
    ],
    CUBE_HALF - 0.005,
    CUBE_HALF + 0.0030,
    0.0014
  );
  appendFaceExtrudedQuad(
    brassBuilder,
    faceId,
    [
      [0.452, vK - 0.038],
      [0.528, vK - 0.038],
      [0.528, vK + 0.038],
      [0.452, vK + 0.038],
    ],
    CUBE_HALF + 0.001,
    CUBE_HALF + 0.0082,
    0.0022
  );
  for (const sSign of [-1, 1] as const) {
    appendMachinedSlottedScrew(
      darkBuilder,
      brassBuilder,
      toWorld(0.508, vK + sSign * 0.022, CUBE_HALF + 0.0080),
      nVec,
      0.0066,
      0.0046,
      sSign * 0.72 + seedIdx * 0.25,
      true,
      0.0030,
      0.0018
    );
  }
  // Sliding dark-bronze lower catch tongue + returned reveal nose + turned brass compression thumb-stud
  appendFaceChamferedBox(
    darkBuilder,
    faceId,
    0.464,
    vK,
    CUBE_HALF + 0.0110,
    0.024,
    0.0094,
    0.0040,
    0.0018
  );
  appendFaceChamferedBox(
    darkBuilder,
    faceId,
    0.4417,
    vK,
    0.755,
    0.0034,
    0.0108,
    0.0165,
    0.0014
  );
  appendSmoothChamferedCylinder(
    brassBuilder,
    toWorld(0.475, vK, CUBE_HALF + 0.0172),
    nVec,
    0.0080,
    0.0062,
    14,
    0.0020
  );
}

/**
 * Appends a watertight flat-extruded 2D polygon on a horizontal plane (`y = yMin` to `yMax`,
 * supporting crisp 45° bevels on either the top `+Y` cap or bottom `-Y` cap).
 */
function appendHorizontalExtrudedPoly(
  b: MeshBuilder,
  ptsXZ: ReadonlyArray<readonly [number, number]>,
  yMin: number,
  yMax: number,
  bevel = 0,
  bevelOnTop = true
): void {
  // Ensure CCW in (x, -z) so +Y is outward top normal
  let area2 = 0;
  for (let i = 0; i < ptsXZ.length; i++) {
    const [x0, z0] = ptsXZ[i];
    const [x1, z1] = ptsXZ[(i + 1) % ptsXZ.length];
    // (x, -z) signed area
    area2 += x0 * -z1 - x1 * -z0;
  }
  const poly = area2 >= 0 ? [...ptsXZ] : [...ptsXZ].reverse();

  let cx = 0;
  let cz = 0;
  for (let i = 0; i < poly.length; i++) {
    cx += poly[i][0];
    cz += poly[i][1];
  }
  cx /= poly.length;
  cz /= poly.length;

  const hasBevel = bevel > 1e-5;
  const bv = hasBevel ? Math.min(bevel, (yMax - yMin) * 0.44) : 0;

  const yCap = bevelOnTop ? yMax : yMin;
  const ySh = hasBevel ? (bevelOnTop ? yMax - bv : yMin + bv) : yCap;
  const yFlat = bevelOnTop ? yMin : yMax;
  const capN = bevelOnTop ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, -1, 0);
  const flatN = bevelOnTop ? new THREE.Vector3(0, -1, 0) : new THREE.Vector3(0, 1, 0);

  const flatVerts = poly.map(([x, z]) => new THREE.Vector3(x, yFlat, z));
  const shVerts = poly.map(([x, z]) => new THREE.Vector3(x, ySh, z));
  const capVerts = hasBevel
    ? poly.map(([x, z]) => {
        const dx = x - cx;
        const dz = z - cz;
        const len = Math.max(1e-5, Math.hypot(dx, dz));
        const shrink = Math.min(0.32, bv / len);
        return new THREE.Vector3(x - dx * shrink, yCap, z - dz * shrink);
      })
    : shVerts;

  pushConvexFace(b, capVerts, capN);
  pushConvexFace(b, flatVerts, flatN);

  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const dx = poly[j][0] - poly[i][0];
    const dz = poly[j][1] - poly[i][1];
    // Edge tangent is (dx, 0, dz). Outward normal = tangent × (0, 1, 0) = (-dz, 0, dx)
    const outN = new THREE.Vector3(-dz, 0, dx).normalize();
    pushConvexFace(b, [flatVerts[i], flatVerts[j], shVerts[j], shVerts[i]], outN);
    if (hasBevel) {
      pushConvexFace(
        b,
        [shVerts[i], shVerts[j], capVerts[j], capVerts[i]],
        outN.clone().add(capN).normalize()
      );
    }
  }
}

function finalizeGeometry(b: MeshBuilder): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(b.positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(b.normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(b.uvs, 2));
  return geo;
}

/**
 * Generates a smooth angular partition `[0..PI]` containing exact spandrel box corner angles
 * so the continuous basalt spandrel and satin-brass arch molding share identical chord steps
 * with zero radial notches or basalt-vs-brass chord interpenetration.
 */
function buildSpandrelAngles(halfW: number, topH: number): number[] {
  const cornerR = Math.atan2(topH, halfW);
  const cornerL = Math.PI - cornerR;
  const angles: number[] = [];

  const sideSteps = 10;
  const crownSteps = 28;

  for (let i = 0; i <= sideSteps; i++) {
    angles.push((i / sideSteps) * cornerR);
  }
  for (let i = 1; i <= crownSteps; i++) {
    angles.push(cornerR + (i / crownSteps) * (cornerL - cornerR));
  }
  for (let i = 1; i <= sideSteps; i++) {
    angles.push(cornerL + (i / sideSteps) * (Math.PI - cornerL));
  }
  return angles;
}

/**
 * Emits a continuous, watertight, outward-wound semicircular basalt arch spandrel around
 * `innerR` out to the rectangular frame `[±spandrelHalfW, ARCH_SPRING_Y..spandrelTopY]`,
 * with a seamless 45° inner-arch chamfer and ZERO radial joint notches.
 */
function appendContinuousBasaltSpandrel(
  b: MeshBuilder,
  faceId: PortalFaceId,
  angles: readonly number[],
  innerR: number,
  spandrelHalfW: number,
  spandrelTopH: number,
  dBack: number,
  dFront: number,
  innerLipBevel: number
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
  const negN = nVec.clone().negate();

  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v)
      .addScaledVector(nVec, d);

  const outerPt = (theta: number): [number, number] => {
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    const tx = Math.abs(c) > 1e-6 ? spandrelHalfW / Math.abs(c) : 1e6;
    const ty = s > 1e-6 ? spandrelTopH / s : 1e6;
    const t = Math.min(tx, ty);
    return [t * c, ARCH_SPRING_Y + t * s];
  };

  const inBack: THREE.Vector3[] = [];
  const inShoulder: THREE.Vector3[] = [];
  const inFront: THREE.Vector3[] = [];
  const outBack: THREE.Vector3[] = [];
  const outFront: THREE.Vector3[] = [];

  const bv = Math.min(innerLipBevel, (dFront - dBack) * 0.35);
  const frontR = innerR + bv;

  for (let i = 0; i < angles.length; i++) {
    const th = angles[i];
    const c = Math.cos(th);
    const s = Math.sin(th);
    const iu = c * innerR;
    const iv = ARCH_SPRING_Y + s * innerR;
    const fu = c * frontR;
    const fv = ARCH_SPRING_Y + s * frontR;
    const [ou, ov] = outerPt(th);

    inBack.push(toWorld(iu, iv, dBack));
    inShoulder.push(toWorld(iu, iv, dFront - bv));
    inFront.push(toWorld(fu, fv, dFront));
    outBack.push(toWorld(ou, ov, dBack));
    outFront.push(toWorld(ou, ov, dFront));
  }

  const radInVerts: THREE.Vector3[] = [];
  const bevInVerts: THREE.Vector3[] = [];
  for (let i = 0; i < angles.length; i++) {
    const th = angles[i];
    const rIn = new THREE.Vector3()
      .addScaledVector(rVec, -Math.cos(th))
      .addScaledVector(uVec, -Math.sin(th))
      .normalize();
    radInVerts.push(rIn);
    bevInVerts.push(rIn.clone().add(nVec).normalize());
  }

  for (let i = 0; i < angles.length - 1; i++) {
    const thMid = (angles[i] + angles[i + 1]) * 0.5;
    const radialIn = new THREE.Vector3()
      .addScaledVector(rVec, -Math.cos(thMid))
      .addScaledVector(uVec, -Math.sin(thMid))
      .normalize();

    // Seamless front flat stone spandrel face
    pushConvexFace(b, [inFront[i], outFront[i], outFront[i + 1], inFront[i + 1]], nVec);
    // Seamless back face
    pushConvexFace(b, [inBack[i], inBack[i + 1], outBack[i + 1], outBack[i]], negN);
    // Smooth analytical-normal 45° stone inner-arch reveal chamfer (zero polygonal faceting!)
    pushSmoothQuad(
      b,
      inShoulder[i],
      inFront[i],
      inFront[i + 1],
      inShoulder[i + 1],
      bevInVerts[i],
      bevInVerts[i],
      bevInVerts[i + 1],
      bevInVerts[i + 1],
      radialIn.clone().add(nVec).normalize()
    );
    // Smooth analytical-normal cylindrical stone arch intrados
    pushSmoothQuad(
      b,
      inBack[i],
      inShoulder[i],
      inShoulder[i + 1],
      inBack[i + 1],
      radInVerts[i],
      radInVerts[i],
      radInVerts[i + 1],
      radInVerts[i + 1],
      radialIn
    );

    // Outer rectangular perimeter wall (east pier edge, top lintel edge, or west pier edge)
    const edgeVec = outBack[i + 1].clone().sub(outBack[i]);
    const outSideN = new THREE.Vector3().crossVectors(edgeVec, nVec).normalize();
    pushConvexFace(b, [outBack[i], outBack[i + 1], outFront[i + 1], outFront[i]], outSideN);
  }

  // Watertight bottom end-caps at theta = 0 (right springline) and theta = PI (left springline)
  const downN = uVec.clone().negate();
  pushConvexFace(b, [inBack[0], inShoulder[0], inFront[0], outFront[0], outBack[0]], downN);
  const last = angles.length - 1;
  pushConvexFace(
    b,
    [inBack[last], outBack[last], outFront[last], inFront[last], inShoulder[last]],
    downN
  );
}

/**
 * Emits a continuous, watertight, outward-wound semicircular satin-brass arch molding
 * with seamless inner & outer 45° rim bevels and ZERO radial joint notches.
 */
function appendContinuousBrassArchMolding(
  b: MeshBuilder,
  faceId: PortalFaceId,
  angles: readonly number[],
  innerR: number,
  outerR: number,
  dBack: number,
  dFront: number,
  rimBevel: number
): void {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
  const negN = nVec.clone().negate();

  const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v)
      .addScaledVector(nVec, d);

  const bv = Math.min(rimBevel, (outerR - innerR) * 0.28, (dFront - dBack) * 0.35);

  const inBack: THREE.Vector3[] = [];
  const inSh: THREE.Vector3[] = [];
  const inCap: THREE.Vector3[] = [];
  const outCap: THREE.Vector3[] = [];
  const outSh: THREE.Vector3[] = [];
  const outBack: THREE.Vector3[] = [];

  for (let i = 0; i < angles.length; i++) {
    const th = angles[i];
    const c = Math.cos(th);
    const s = Math.sin(th);
    inBack.push(toWorld(c * innerR, ARCH_SPRING_Y + s * innerR, dBack));
    inSh.push(toWorld(c * innerR, ARCH_SPRING_Y + s * innerR, dFront - bv));
    inCap.push(toWorld(c * (innerR + bv), ARCH_SPRING_Y + s * (innerR + bv), dFront));
    outCap.push(toWorld(c * (outerR - bv), ARCH_SPRING_Y + s * (outerR - bv), dFront));
    outSh.push(toWorld(c * outerR, ARCH_SPRING_Y + s * outerR, dFront - bv));
    outBack.push(toWorld(c * outerR, ARCH_SPRING_Y + s * outerR, dBack));
  }

  const radOutVerts: THREE.Vector3[] = [];
  const radInVerts: THREE.Vector3[] = [];
  const bevOutVerts: THREE.Vector3[] = [];
  const bevInVerts: THREE.Vector3[] = [];

  for (let i = 0; i < angles.length; i++) {
    const th = angles[i];
    const rOut = new THREE.Vector3()
      .addScaledVector(rVec, Math.cos(th))
      .addScaledVector(uVec, Math.sin(th))
      .normalize();
    const rIn = rOut.clone().negate();
    radOutVerts.push(rOut);
    radInVerts.push(rIn);
    bevOutVerts.push(rOut.clone().add(nVec).normalize());
    bevInVerts.push(rIn.clone().add(nVec).normalize());
  }

  for (let i = 0; i < angles.length - 1; i++) {
    const thMid = (angles[i] + angles[i + 1]) * 0.5;
    const radOut = new THREE.Vector3()
      .addScaledVector(rVec, Math.cos(thMid))
      .addScaledVector(uVec, Math.sin(thMid))
      .normalize();
    const radIn = radOut.clone().negate();

    // Front brushed-brass plateau (flat face normal along portal normal)
    pushConvexFace(b, [inCap[i], outCap[i], outCap[i + 1], inCap[i + 1]], nVec);
    if (bv > 1e-5) {
      // Smooth analytical-normal inner 45° beveled rim (zero polygonal highlight bands!)
      pushSmoothQuad(
        b,
        inSh[i],
        inCap[i],
        inCap[i + 1],
        inSh[i + 1],
        bevInVerts[i],
        bevInVerts[i],
        bevInVerts[i + 1],
        bevInVerts[i + 1],
        radIn.clone().add(nVec).normalize()
      );
      // Smooth analytical-normal outer 45° beveled rim
      pushSmoothQuad(
        b,
        outCap[i],
        outSh[i],
        outSh[i + 1],
        outCap[i + 1],
        bevOutVerts[i],
        bevOutVerts[i],
        bevOutVerts[i + 1],
        bevOutVerts[i + 1],
        radOut.clone().add(nVec).normalize()
      );
    }
    // Smooth analytical-normal inner aperture bore wall
    pushSmoothQuad(
      b,
      inBack[i],
      inSh[i],
      inSh[i + 1],
      inBack[i + 1],
      radInVerts[i],
      radInVerts[i],
      radInVerts[i + 1],
      radInVerts[i + 1],
      radIn
    );
    // Smooth analytical-normal outer cylindrical seating wall
    pushSmoothQuad(
      b,
      outSh[i],
      outBack[i],
      outBack[i + 1],
      outSh[i + 1],
      radOutVerts[i],
      radOutVerts[i],
      radOutVerts[i + 1],
      radOutVerts[i + 1],
      radOut
    );
    // Back face
    pushConvexFace(b, [outBack[i], inBack[i], inBack[i + 1], outBack[i + 1]], negN);
  }

  // Watertight flat end-caps at theta = 0 and theta = PI meeting vertical brass jambs
  const downN = uVec.clone().negate();
  const last = angles.length - 1;
  if (bv > 1e-5) {
    pushConvexFace(
      b,
      [inBack[0], inSh[0], inCap[0], outCap[0], outSh[0], outBack[0]],
      downN
    );
    pushConvexFace(
      b,
      [inBack[last], outBack[last], outSh[last], outCap[last], inCap[last], inSh[last]],
      downN
    );
  } else {
    pushConvexFace(b, [inBack[0], inCap[0], outCap[0], outBack[0]], downN);
    pushConvexFace(b, [inBack[last], outBack[last], outCap[last], inCap[last]], downN);
  }
}

/**
 * Emits a continuous 360° watertight horizontal brass azimuth ring (top or bottom cap inlay)
 * with smooth circular rim chamfers and ZERO radial segment notches.
 */
function appendContinuousHorizontalRing(
  b: MeshBuilder,
  rIn: number,
  rOut: number,
  yMin: number,
  yMax: number,
  bevel: number,
  bevelOnTop: boolean,
  segments = 48
): void {
  const bv = Math.min(bevel, (rOut - rIn) * 0.28, (yMax - yMin) * 0.42);
  const upN = new THREE.Vector3(0, 1, 0);
  const downN = new THREE.Vector3(0, -1, 0);

  const pt = (ang: number, r: number, y: number): THREE.Vector3 =>
    new THREE.Vector3(Math.sin(ang) * r, y, Math.cos(ang) * r);

  const yCap = bevelOnTop ? yMax : yMin;
  const ySh = bevelOnTop ? yMax - bv : yMin + bv;
  const yFlat = bevelOnTop ? yMin : yMax;
  const capN = bevelOnTop ? upN : downN;
  const flatN = bevelOnTop ? downN : upN;

  const inFlat: THREE.Vector3[] = [];
  const inSh: THREE.Vector3[] = [];
  const inCap: THREE.Vector3[] = [];
  const outCap: THREE.Vector3[] = [];
  const outSh: THREE.Vector3[] = [];
  const outFlat: THREE.Vector3[] = [];

  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    inFlat.push(pt(a, rIn, yFlat));
    inSh.push(pt(a, rIn, ySh));
    inCap.push(pt(a, rIn + bv, yCap));
    outCap.push(pt(a, rOut - bv, yCap));
    outSh.push(pt(a, rOut, ySh));
    outFlat.push(pt(a, rOut, yFlat));
  }

  const radOutV: THREE.Vector3[] = [];
  const radInV: THREE.Vector3[] = [];
  const bevOutV: THREE.Vector3[] = [];
  const bevInV: THREE.Vector3[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    const rOut = new THREE.Vector3(Math.sin(a), 0, Math.cos(a)).normalize();
    const rIn = rOut.clone().negate();
    radOutV.push(rOut);
    radInV.push(rIn);
    bevOutV.push(rOut.clone().add(capN).normalize());
    bevInV.push(rIn.clone().add(capN).normalize());
  }

  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const midA = ((i + 0.5) / segments) * Math.PI * 2;
    const radOut = new THREE.Vector3(Math.sin(midA), 0, Math.cos(midA)).normalize();
    const radIn = radOut.clone().negate();

    pushConvexFace(b, [inCap[i], outCap[i], outCap[j], inCap[j]], capN);
    pushConvexFace(b, [inFlat[i], inFlat[j], outFlat[j], outFlat[i]], flatN);
    pushSmoothQuad(
      b,
      inSh[i],
      inCap[i],
      inCap[j],
      inSh[j],
      bevInV[i],
      bevInV[i],
      bevInV[j],
      bevInV[j],
      radIn.clone().add(capN).normalize()
    );
    pushSmoothQuad(
      b,
      outCap[i],
      outSh[i],
      outSh[j],
      outCap[j],
      bevOutV[i],
      bevOutV[i],
      bevOutV[j],
      bevOutV[j],
      radOut.clone().add(capN).normalize()
    );
    pushSmoothQuad(b, inFlat[i], inSh[i], inSh[j], inFlat[j], radInV[i], radInV[i], radInV[j], radInV[j], radIn);
    pushSmoothQuad(b, outSh[i], outFlat[i], outFlat[j], outSh[j], radOutV[i], radOutV[i], radOutV[j], radOutV[j], radOut);
  }
}

/**
 * Creates a standalone watertight chamfered basalt block geometry (exported for unit tests).
 */
export function createChamferedBasaltBlockGeometry(
  hx: number,
  hy: number,
  hz: number,
  bevel: number
): THREE.BufferGeometry {
  const b = createBuilder();
  appendChamferedBlock(b, 0, 0, 0, hx, hy, hz, bevel);
  return finalizeGeometry(b);
}

/**
 * Builds the recessed arched portal aperture mesh for a cardinal face directly in cube-local space.
 * Strictly outward-wound (`FrontSide`) with outer rim tucked slightly inside the opaque brass frame.
 */
export function createPortalApertureGeometry(faceId: PortalFaceId): THREE.BufferGeometry {
  const f = PORTAL_FACES[faceId];
  const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
  const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
  const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);

  const toWorld = (u: number, v: number): THREE.Vector3 =>
    new THREE.Vector3()
      .addScaledVector(nVec, APERTURE_PLANE_OFFSET)
      .addScaledVector(rVec, u)
      .addScaledVector(uVec, v);

  // Terminates squarely inside the solid recessed satin-brass casing [0.415..0.438]
  // so zero hairline gaps occur and portal edge never peeks into the 0.438..0.439 brass/basalt rabbet
  const hw = ARCH_HALF_WIDTH - 0.004; // 0.431
  const r = ARCH_RADIUS - 0.004; // 0.431
  const sillY = ARCH_SILL_Y + 0.004;

  // Outline strictly CCW in (u, v): bottom-left -> bottom-right -> right spring -> semicircular arc -> left spring
  const perimeter: THREE.Vector3[] = [];
  perimeter.push(toWorld(-hw, sillY));
  perimeter.push(toWorld(hw, sillY));

  const arcSegments = 48;
  for (let i = 0; i <= arcSegments; i++) {
    const theta = (i / arcSegments) * Math.PI;
    const u = Math.cos(theta) * r;
    const v = ARCH_SPRING_Y + Math.sin(theta) * r;
    perimeter.push(toWorld(u, v));
  }

  const center = toWorld(0, (sillY + ARCH_SPRING_Y + r) * 0.45);
  const b = createBuilder();

  for (let i = 0; i < perimeter.length; i++) {
    const p1 = perimeter[i];
    const p2 = perimeter[(i + 1) % perimeter.length];
    pushTri(b, center, p1, p2, nVec);
  }

  return finalizeGeometry(b);
}

/**
 * Constructs the full suspended Matte-Basalt & Machined-Brass Four-Portal Architectural Cube:
 * - 4 stacked ashlar corner basalt piers with crisp beveled courses
 * - Stepped chamfered basalt cornice cap & heavy plinth base
 * - 4 recessed arched stone masonry spandrels (24 beveled voussoir blocks per face) & sills
 * - 4 recessed chamfered satin-brass arch window casings with crown keystone clasps
 * - 8 corner satin-brass joinery L-brackets with countersunk dark-brass rivets
 * - Solid cap & base inlaid satin-brass compass-rose azimuth rings & cardinal/45° ticks
 * - 4 recessed arched portal aperture meshes facing +Z, +X, -Z, -X
 */
export function buildPortalCubeAssembly(
  materials: PortalMaterialsContract
): PortalCubeAssembly {
  const group = new THREE.Group();
  group.name = 'NonEuclideanPortalCube';

  const disposables: THREE.BufferGeometry[] = [];
  const solidMeshes: THREE.Mesh[] = [];
  const exteriorHitMeshes: THREE.Mesh[] = [];

  const registerSolidMesh = (
    name: string,
    builder: MeshBuilder,
    material: THREE.Material,
    castShadow = true,
    receiveShadow = true
  ): THREE.Mesh => {
    const geo = finalizeGeometry(builder);
    disposables.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    mesh.name = name;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    group.add(mesh);
    solidMeshes.push(mesh);
    exteriorHitMeshes.push(mesh);
    return mesh;
  };

  // ---------------------------------------------------------------------------
  // 1. Matte Basalt Primary Masonry (Corner Ashlar Piers + Top Cap + Bottom Plinth)
  // ---------------------------------------------------------------------------
  const basaltMain = createBuilder();

  // Top cornice cap: lower lintel collar + upper chamfered crown slab
  appendChamferedBlock(basaltMain, 0, 0.582, 0, 0.744, 0.062, 0.744, 0.014);
  appendChamferedBlock(basaltMain, 0, 0.701, 0, CUBE_HALF, 0.059, CUBE_HALF, 0.022);

  // Bottom plinth base: upper sill collar + heavy chamfered lower base slab
  appendChamferedBlock(basaltMain, 0, -0.576, 0, 0.744, 0.066, 0.744, 0.014);
  appendChamferedBlock(basaltMain, 0, -0.701, 0, CUBE_HALF, 0.059, CUBE_HALF, 0.022);

  // 4 Heavy Corner Ashlar Piers (4 stacked dressed basalt courses per corner)
  // Start strictly at basaltArchInnerR (0.439) so corner piers never overlap the 0.438 satin-brass jambs
  const basaltArchInnerR = ARCH_RADIUS + 0.004; // 0.439
  const pierCenter = (basaltArchInnerR + CUBE_HALF) * 0.5; // 0.5995
  const pierHalf = (CUBE_HALF - basaltArchInnerR) * 0.5; // 0.1605
  const pierYMin = ARCH_SILL_Y - 0.004;
  const pierYMax = 0.526;
  const courseCount = 4;
  const courseH = (pierYMax - pierYMin) / courseCount;

  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      for (let c = 0; c < courseCount; c++) {
        const cy = pierYMin + (c + 0.5) * courseH;
        appendChamferedBlock(
          basaltMain,
          sx * pierCenter,
          cy,
          sz * pierCenter,
          pierHalf,
          courseH * 0.5,
          pierHalf,
          0.011
        );
      }
    }
  }

  // Watertight inner backing core deep behind the four recessed apertures (0.40 < 0.645)
  appendChamferedBlock(basaltMain, 0, 0, 0, 0.39, 0.46, 0.39, 0.02);

  // 4 Continuous Monolithic Arched Basalt Spandrels (48-segment seamless arch lip) + proud stone sills
  // Inner basalt radius (ARCH_RADIUS + 0.004 = 0.439) clears the satin-brass outer molding (0.438) cleanly -> zero z-fighting!
  const spandrelHalfW = ARCH_HALF_WIDTH + 0.036; // 0.471
  const spandrelTopY = 0.552;
  const spandrelTopH = spandrelTopY - ARCH_SPRING_Y; // 0.467
  const archAngles = buildSpandrelAngles(spandrelHalfW, spandrelTopH);

  for (const faceId of PORTAL_FACE_ORDER) {
    appendContinuousBasaltSpandrel(
      basaltMain,
      faceId,
      archAngles,
      basaltArchInnerR,
      spandrelHalfW,
      spandrelTopH,
      APERTURE_PLANE_OFFSET - 0.008,
      CUBE_HALF - 0.005,
      0.012
    );

    // Sculpted proud outer stone archivolt hood-molding crowning the basalt arch reveal
    // Gives each portal doorway a classical architectural frame line with zero radial notches
    appendContinuousBrassArchMolding(
      basaltMain,
      faceId,
      archAngles,
      basaltArchInnerR + 0.014,
      basaltArchInnerR + 0.052,
      CUBE_HALF - 0.008,
      CUBE_HALF + 0.009,
      0.0055
    );

    // Proud chamfered basalt windowsill ledge beneath each arched opening + lower corbel apron
    appendFaceExtrudedQuad(
      basaltMain,
      faceId,
      [
        [-spandrelHalfW - 0.024, ARCH_SILL_Y - 0.036],
        [spandrelHalfW + 0.024, ARCH_SILL_Y - 0.036],
        [spandrelHalfW + 0.024, ARCH_SILL_Y - 0.001],
        [-spandrelHalfW - 0.024, ARCH_SILL_Y - 0.001],
      ],
      APERTURE_PLANE_OFFSET - 0.008,
      CUBE_HALF + 0.012,
      0.008
    );

    // Matching architectural stone springline impost blocks left & right where arch meets piers
    for (const side of [-1, 1]) {
      const impIn = side * (basaltArchInnerR + 0.014);
      const impOut = side * (basaltArchInnerR + 0.072);
      const u0 = Math.min(impIn, impOut);
      const u1 = Math.max(impIn, impOut);
      appendFaceExtrudedQuad(
        basaltMain,
        faceId,
        [
          [u0, ARCH_SPRING_Y - 0.024],
          [u1, ARCH_SPRING_Y - 0.024],
          [u1, ARCH_SPRING_Y + 0.008],
          [u0, ARCH_SPRING_Y + 0.008],
        ],
        CUBE_HALF - 0.01,
        CUBE_HALF + 0.012,
        0.005
      );
    }
  }

  registerSolidMesh('BasaltArchitecturalCube', basaltMain, materials.matteBasalt, true, true);

  // ---------------------------------------------------------------------------
  // 2. Honed Dark Basalt Accent Reveals (Cornice Undercut, Mortar Grooves & Window Jamb Liners)
  // ---------------------------------------------------------------------------
  const basaltAccent = createBuilder();

  // Crisp cornice & plinth horizontal shadow-reveal collars
  appendChamferedBlock(basaltAccent, 0, 0.642, 0, 0.735, 0.014, 0.735, 0.005);
  appendChamferedBlock(basaltAccent, 0, -0.642, 0, 0.735, 0.014, 0.735, 0.005);

  // Recessed honed dark-basalt circular compass-bed plates on top & bottom caps (frames inlaid brass rose cleanly)
  for (const signY of [1, -1] as const) {
    appendChamferedCylinder(
      basaltAccent,
      new THREE.Vector3(0, signY * (CUBE_HALF - 0.0015), 0),
      new THREE.Vector3(0, signY, 0),
      0.688,
      0.006,
      48,
      0.002
    );
  }

  // Recessed chamfered stone jamb cheek sleeves strictly outside the brass jambs (|u| >= 0.4386 > 0.438)
  // inset 0.4 mm proud of the 0.439 corner pier face to eliminate any coplanar stone-on-stone z-fighting
  // plus dark stone rabbet backing rings strictly behind the aperture plane (d in [0.629, 0.640])
  for (const faceId of PORTAL_FACE_ORDER) {
    for (const side of [-1, 1]) {
      const uInner = side * (basaltArchInnerR - 0.0004); // 0.4386 (strictly clears 0.438 brass & 0.439 pier!)
      const uOuter = side * (basaltArchInnerR + 0.009); // 0.448
      const u0 = Math.min(uInner, uOuter);
      const u1 = Math.max(uInner, uOuter);
      appendFaceExtrudedQuad(
        basaltAccent,
        faceId,
        [
          [u0, ARCH_SILL_Y],
          [u1, ARCH_SILL_Y],
          [u1, ARCH_SPRING_Y + 0.001],
          [u0, ARCH_SPRING_Y + 0.001],
        ],
        APERTURE_PLANE_OFFSET - 0.008,
        CUBE_HALF - 0.012,
        0.004
      );
    }

    // Dark stone backing rabbet sealing the 1 mm architectural shadow reveal behind brass & spandrel
    appendContinuousBrassArchMolding(
      basaltAccent,
      faceId,
      archAngles,
      ARCH_RADIUS - 0.015,
      ARCH_RADIUS + 0.018,
      APERTURE_PLANE_OFFSET - 0.016,
      APERTURE_PLANE_OFFSET - 0.005,
      0.0
    );
  }

  registerSolidMesh('BasaltRecessedReveals', basaltAccent, materials.basaltAccent, true, true);

  // ---------------------------------------------------------------------------
  // 3. Machined Satin-Brass & Oil-Rubbed Dark-Bronze Architectural/Horological Hardware:
  //    - 3-Tier Precision-Machined Optical Portal Bezels with 15° Radial Vernier Bosses
  //    - 5-Knuckle Mortised Barrel Hinges (left jamb) & Mechanical Cam-Latches (right jamb)
  //    - Multi-Part Crown Keystone Clasps, Dovetail Masonry Cramps & Seamless Corner Brackets
  // ---------------------------------------------------------------------------
  const brassFrames = createBuilder();
  const brassBrackets = createBuilder();
  const brassFasteners = createBuilder();

  // 3-Tier Optical Portal Bezel radial & depth schedule (strictly inside basaltArchInnerR = 0.439)
  const brassOuterR = ARCH_RADIUS + 0.003; // 0.438 (strictly clears 0.439 basalt reveal)
  const tier1InR = 0.424;
  const tier1D0 = 0.684;
  const tier1D1 = 0.744; // proud inside reveal so studio strip lighting sweeps across chamfers
  const tier1Bevel = 0.0044;

  const tier2InR = 0.414;
  const tier2OutR = 0.426; // 2 mm radial interlock behind Tier 1 -> zero gap or coplanar wall
  const tier2D0 = 0.662;
  const tier2D1 = 0.712; // 32 mm recessed dark-bronze shadow-rabbet step
  const tier2Bevel = 0.0032;

  const tier3InR = 0.406;
  const tier3OutR = 0.416; // 2 mm radial interlock behind Tier 2
  const tier3D0 = APERTURE_PLANE_OFFSET - 0.003; // 0.642 (seals cleanly behind 0.645 aperture plane)
  const tier3D1 = 0.678; // 34 mm recessed gleaming inner glazing lip
  const tier3Bevel = 0.0028;

  // Exact horizontal ashlar stone bed-joint heights shared with corner pier courses above
  const ashlarSeams = [
    pierYMin + 1 * courseH, // -0.254
    pierYMin + 2 * courseH, // +0.006
    pierYMin + 3 * courseH, // +0.266
  ] as const;

  for (let faceIdx = 0; faceIdx < PORTAL_FACE_ORDER.length; faceIdx++) {
    const faceId = PORTAL_FACE_ORDER[faceIdx];
    const f = PORTAL_FACES[faceId];
    const nVec = new THREE.Vector3(f.normal[0], f.normal[1], f.normal[2]);
    const rVec = new THREE.Vector3(f.right[0], f.right[1], f.right[2]);
    const uVec = new THREE.Vector3(f.up[0], f.up[1], f.up[2]);
    const toWorld = (u: number, v: number, d: number): THREE.Vector3 =>
      new THREE.Vector3()
        .addScaledVector(rVec, u)
        .addScaledVector(uVec, v)
        .addScaledVector(nVec, d);

    // TIER 1: Outer proud chamfered satin-brass arch molding
    appendContinuousBrassArchMolding(
      brassFrames,
      faceId,
      archAngles,
      tier1InR,
      brassOuterR,
      tier1D0,
      tier1D1,
      tier1Bevel
    );

    // Radial 15° degree calibration pips / vernier bosses around Tier 1 arch perimeter
    // (15° cadence skipping 0°, 90° keystone, 180° -> alternating major 30° brass+bronze & minor 15° bronze lugs)
    for (let deg = 15; deg <= 165; deg += 15) {
      if (deg === 90) continue;
      const th = (deg * Math.PI) / 180;
      const isMajor30 = deg % 30 === 0;
      const rMid = 0.4312;
      const cu = Math.cos(th) * rMid;
      const cv = ARCH_SPRING_Y + Math.sin(th) * rMid;

      if (isMajor30) {
        // Major 30° satin-brass chamfered vernier boss + crisp dark-bronze radial calibration bar
        appendFaceChamferedBox(
          brassFrames,
          faceId,
          cu,
          cv,
          tier1D1 + 0.0025,
          0.0062,
          0.0072,
          0.0055,
          0.0020,
          th
        );
        appendFaceChamferedBox(
          brassFasteners,
          faceId,
          cu,
          cv,
          tier1D1 + 0.0085,
          0.0050,
          0.0026,
          0.0028,
          0.0010,
          th
        );
      } else {
        // Minor 15° dark-bronze bevel lug catching rhythmic grazing studio glints
        appendFaceChamferedBox(
          brassFasteners,
          faceId,
          cu,
          cv,
          tier1D1 + 0.0018,
          0.0058,
          0.0046,
          0.0046,
          0.0017,
          th
        );
      }
    }

    // TIER 2: Recessed stepped oil-rubbed dark-bronze inner shadow-rabbet arch bezel
    appendContinuousBrassArchMolding(
      brassFasteners,
      faceId,
      archAngles,
      tier2InR,
      tier2OutR,
      tier2D0,
      tier2D1,
      tier2Bevel
    );

    // TIER 3: Inner gleaming chamfered satin-brass glazing lip sealing the portal aperture plane
    appendContinuousBrassArchMolding(
      brassFrames,
      faceId,
      archAngles,
      tier3InR,
      tier3OutR,
      tier3D0,
      tier3D1,
      tier3Bevel
    );

    // Left & right vertical 3-tier jamb casings + 2-tier springline astragal collars
    for (const side of [-1, 1] as const) {
      // Tier 1 vertical satin-brass jamb
      appendVerticalBeveledJamb(
        brassFrames,
        faceId,
        side > 0 ? tier1InR : -brassOuterR,
        side > 0 ? brassOuterR : -tier1InR,
        ARCH_SILL_Y + 0.020,
        ARCH_SPRING_Y,
        tier1D0,
        tier1D1,
        tier1Bevel
      );
      // Tier 2 vertical dark-bronze shadow-rabbet jamb
      appendVerticalBeveledJamb(
        brassFasteners,
        faceId,
        side > 0 ? tier2InR : -tier2OutR,
        side > 0 ? tier2OutR : -tier2InR,
        ARCH_SILL_Y + 0.025,
        ARCH_SPRING_Y,
        tier2D0,
        tier2D1,
        tier2Bevel
      );
      // Tier 3 vertical inner satin-brass glazing lip jamb
      appendVerticalBeveledJamb(
        brassFrames,
        faceId,
        side > 0 ? tier3InR : -tier3OutR,
        side > 0 ? tier3OutR : -tier3InR,
        ARCH_SILL_Y + 0.031,
        ARCH_SPRING_Y,
        tier3D0,
        tier3D1,
        tier3Bevel
      );

      // 2-tier machined springline astragal collar (satin-brass molding + dark-bronze central fillet band)
      const astIn = side > 0 ? tier2InR + 0.001 : -brassOuterR - 0.0002;
      const astOut = side > 0 ? brassOuterR + 0.0002 : -(tier2InR + 0.001);
      appendFaceExtrudedQuad(
        brassFrames,
        faceId,
        [
          [astIn, ARCH_SPRING_Y - 0.011],
          [astOut, ARCH_SPRING_Y - 0.011],
          [astOut, ARCH_SPRING_Y + 0.010],
          [astIn, ARCH_SPRING_Y + 0.010],
        ],
        tier1D0 + 0.002,
        tier1D1 + 0.005,
        0.0030
      );
      const bandIn = side > 0 ? tier2InR - 0.001 : -brassOuterR + 0.0004;
      const bandOut = side > 0 ? brassOuterR - 0.0004 : -(tier2InR - 0.001);
      appendFaceExtrudedQuad(
        brassFasteners,
        faceId,
        [
          [bandIn, ARCH_SPRING_Y - 0.0040],
          [bandOut, ARCH_SPRING_Y - 0.0040],
          [bandOut, ARCH_SPRING_Y + 0.0032],
          [bandIn, ARCH_SPRING_Y + 0.0032],
        ],
        tier1D1 + 0.002,
        tier1D1 + 0.0085,
        0.0014
      );
    }

    // 3-Tier Stepped Sill Threshold Bar + Beveled Retention Strip + 3 Machined Sill Screws
    // Tier 1 proud satin-brass sill threshold bar
    appendFaceExtrudedQuad(
      brassFrames,
      faceId,
      [
        [-brassOuterR, ARCH_SILL_Y + 0.001],
        [brassOuterR, ARCH_SILL_Y + 0.001],
        [brassOuterR, ARCH_SILL_Y + 0.020],
        [-brassOuterR, ARCH_SILL_Y + 0.020],
      ],
      tier1D0,
      tier1D1 + 0.006,
      0.0042
    );
    // Tier 2 recessed dark-bronze sill shadow-rabbet bar
    appendFaceExtrudedQuad(
      brassFasteners,
      faceId,
      [
        [-tier2OutR, ARCH_SILL_Y + 0.015],
        [tier2OutR, ARCH_SILL_Y + 0.015],
        [tier2OutR, ARCH_SILL_Y + 0.027],
        [-tier2OutR, ARCH_SILL_Y + 0.027],
      ],
      tier2D0,
      tier2D1 + 0.004,
      0.0028
    );
    // Tier 3 inner gleaming satin-brass sill glazing retention strip
    appendFaceExtrudedQuad(
      brassFrames,
      faceId,
      [
        [-tier3OutR, ARCH_SILL_Y + 0.023],
        [tier3OutR, ARCH_SILL_Y + 0.023],
        [tier3OutR, ARCH_SILL_Y + 0.033],
        [-tier3OutR, ARCH_SILL_Y + 0.033],
      ],
      tier3D0,
      tier3D1 + 0.002,
      0.0024
    );
    // 3 machined slotted retention screws anchoring the front sill threshold bar
    for (let si = -1; si <= 1; si++) {
      appendMachinedSlottedScrew(
        brassFasteners,
        brassFrames,
        toWorld(si * 0.27, ARCH_SILL_Y + 0.0105, tier1D1 + 0.0058),
        nVec,
        0.0056,
        0.0038,
        0.35 + si * 0.62 + faceIdx * 0.28,
        true,
        0.0024,
        0.0016
      );
    }

    // Multi-Part Mechanical Crown Keystone Calibration Clasp
    // Base stepped satin-brass trapezoidal agrafe seated cleanly above the arch crown
    appendFaceExtrudedQuad(
      brassFrames,
      faceId,
      [
        [-0.042, ARCH_SPRING_Y + basaltArchInnerR + 0.001],
        [0.042, ARCH_SPRING_Y + basaltArchInnerR + 0.001],
        [0.060, ARCH_SPRING_Y + basaltArchInnerR + 0.076],
        [-0.060, ARCH_SPRING_Y + basaltArchInnerR + 0.076],
      ],
      tier1D1 - 0.002,
      CUBE_HALF + 0.013,
      0.0048
    );
    // Recessed dark-bronze retention bridge straddling the keystone waist
    appendFaceExtrudedQuad(
      brassFasteners,
      faceId,
      [
        [-0.049, ARCH_SPRING_Y + basaltArchInnerR + 0.023],
        [0.049, ARCH_SPRING_Y + basaltArchInnerR + 0.023],
        [0.052, ARCH_SPRING_Y + basaltArchInnerR + 0.055],
        [-0.052, ARCH_SPRING_Y + basaltArchInnerR + 0.055],
      ],
      CUBE_HALF + 0.011,
      CUBE_HALF + 0.0175,
      0.0024
    );
    // Lower & upper stepped satin-brass crown bezel caps flanking the retention bridge
    appendFaceExtrudedQuad(
      brassFrames,
      faceId,
      [
        [-0.031, ARCH_SPRING_Y + basaltArchInnerR + 0.007],
        [0.031, ARCH_SPRING_Y + basaltArchInnerR + 0.007],
        [0.035, ARCH_SPRING_Y + basaltArchInnerR + 0.022],
        [-0.035, ARCH_SPRING_Y + basaltArchInnerR + 0.022],
      ],
      CUBE_HALF + 0.011,
      CUBE_HALF + 0.0195,
      0.0024
    );
    appendFaceExtrudedQuad(
      brassFrames,
      faceId,
      [
        [-0.040, ARCH_SPRING_Y + basaltArchInnerR + 0.056],
        [0.040, ARCH_SPRING_Y + basaltArchInnerR + 0.056],
        [0.045, ARCH_SPRING_Y + basaltArchInnerR + 0.070],
        [-0.045, ARCH_SPRING_Y + basaltArchInnerR + 0.070],
      ],
      CUBE_HALF + 0.011,
      CUBE_HALF + 0.0195,
      0.0024
    );
    // Central 90° zenith calibration rib + dual machined slotted locking pins on the retention bridge
    appendFaceChamferedBox(
      brassFrames,
      faceId,
      0,
      ARCH_SPRING_Y + basaltArchInnerR + 0.039,
      CUBE_HALF + 0.0190,
      0.0062,
      0.034,
      0.0030,
      0.0018
    );
    for (const pinSide of [-1, 1] as const) {
      appendMachinedSlottedScrew(
        brassFrames,
        brassFasteners,
        toWorld(pinSide * 0.027, ARCH_SPRING_Y + basaltArchInnerR + 0.039, CUBE_HALF + 0.0173),
        nVec,
        0.0078,
        0.0048,
        pinSide * 0.55 + faceIdx * 0.37,
        true,
        0.0028,
        0.0016
      );
    }

    // Precision 5-Knuckle Mortised Barrel Hinges on Left Jamb (2 per face: upper Course 1, lower Course 0)
    appendFaceBarrelHinge(brassFrames, brassFasteners, faceId, -0.105, faceIdx * 2);
    appendFaceBarrelHinge(brassFrames, brassFasteners, faceId, -0.385, faceIdx * 2 + 1);

    // Opposing Mechanical Cam-Latch & Locking Escutcheon + Lower Keep-Clasp on Right Jamb
    appendFaceCamLatchAssembly(brassFrames, brassFasteners, faceId, faceIdx);

    // Recessed Brass & Dark-Bronze Dovetail Masonry Cramps (Butterfly Keys) bridging horizontal ashlar seams
    for (const vSeam of ashlarSeams) {
      appendFaceDovetailCramp(brassFrames, brassFasteners, faceId, -0.648, vSeam);
      appendFaceDovetailCramp(brassFrames, brassFasteners, faceId, 0.648, vSeam);
    }
  }

  // 8 Seamless 90°-Wrapped Corner Joinery L-Brackets (zero corner-fold notch!) with Stepped Borders & Slotted Screws
  const cornerYPositions = [0.696, -0.696] as const;

  for (let cyIdx = 0; cyIdx < cornerYPositions.length; cyIdx++) {
    const cy = cornerYPositions[cyIdx];
    const sy: 1 | -1 = cy > 0 ? 1 : -1;
    for (const sx of [-1, 1] as const) {
      for (const sz of [-1, 1] as const) {
        const cornerSeed = cyIdx * 4 + (sx > 0 ? 2 : 0) + (sz > 0 ? 1 : 0);

        // Stepped recessed dark-bronze border framing plates behind both bracket legs
        // (dInner = CUBE_HALF - 0.022 seats cleanly behind the 22 mm basalt crown corner chamfer -> zero undercut gap!)
        const cornerSeatIn = CUBE_HALF - 0.022;
        const vertTrimY0 = Math.min(cy - sy * 0.028, cy - sy * 0.197);
        const vertTrimY1 = Math.max(cy - sy * 0.028, cy - sy * 0.197);
        appendSeamlessCornerLPlate(
          brassFasteners,
          sx,
          sz,
          vertTrimY0,
          vertTrimY1,
          0.072,
          cornerSeatIn,
          CUBE_HALF + 0.0072,
          0.0024
        );
        appendSeamlessCornerLPlate(
          brassFasteners,
          sx,
          sz,
          cy - 0.0325,
          cy + 0.0325,
          0.218,
          cornerSeatIn,
          CUBE_HALF + 0.0078,
          0.0024
        );

        // Seamless vertical satin-brass corner L-return clasping the stone pier (dOuter = CUBE_HALF + 0.0118)
        const vertY0 = Math.min(cy - sy * 0.024, cy - sy * 0.192);
        const vertY1 = Math.max(cy - sy * 0.024, cy - sy * 0.192);
        appendSeamlessCornerLPlate(
          brassBrackets,
          sx,
          sz,
          vertY0,
          vertY1,
          0.066,
          cornerSeatIn,
          CUBE_HALF + 0.0118,
          0.0032
        );

        // Seamless horizontal satin-brass corner L-band lapping 3 mm proudly OVER vertical leg (zero fold seam!)
        appendSeamlessCornerLPlate(
          brassBrackets,
          sx,
          sz,
          cy - 0.028,
          cy + 0.028,
          0.210,
          cornerSeatIn,
          CUBE_HALF + 0.0148,
          0.0036
        );

        // 6 True Machined Slotted Screws per corner (4 along horizontal L-band + 2 on vertical pier returns)
        const horizBase = CUBE_HALF + 0.0146;
        const vertBase = CUBE_HALF + 0.0116;

        const addBracketScrew = (
          pos: THREE.Vector3,
          dir: THREE.Vector3,
          rad: number,
          sAng: number
        ) => {
          appendMachinedSlottedScrew(
            brassFasteners,
            brassBrackets,
            pos,
            dir,
            rad,
            0.0054,
            sAng,
            true,
            0.0040,
            0.0022
          );
        };

        // Outer & inner horizontal slotted screws on ±Z arm
        addBracketScrew(
          new THREE.Vector3(sx * (CUBE_HALF - 0.165), cy, sz * horizBase),
          new THREE.Vector3(0, 0, sz),
          0.0102,
          0.38 + cornerSeed * 0.27
        );
        addBracketScrew(
          new THREE.Vector3(sx * (CUBE_HALF - 0.070), cy, sz * horizBase),
          new THREE.Vector3(0, 0, sz),
          0.0102,
          -0.64 + cornerSeed * 0.19
        );
        // Outer & inner horizontal slotted screws on ±X arm
        addBracketScrew(
          new THREE.Vector3(sx * horizBase, cy, sz * (CUBE_HALF - 0.165)),
          new THREE.Vector3(sx, 0, 0),
          0.0102,
          1.12 - cornerSeed * 0.23
        );
        addBracketScrew(
          new THREE.Vector3(sx * horizBase, cy, sz * (CUBE_HALF - 0.070)),
          new THREE.Vector3(sx, 0, 0),
          0.0102,
          -0.25 + cornerSeed * 0.31
        );
        // Vertical return slotted screws on ±Z & ±X pier straps
        addBracketScrew(
          new THREE.Vector3(sx * (CUBE_HALF - 0.032), cy - sy * 0.145, sz * vertBase),
          new THREE.Vector3(0, 0, sz),
          0.0096,
          0.84 - cornerSeed * 0.17
        );
        addBracketScrew(
          new THREE.Vector3(sx * vertBase, cy - sy * 0.145, sz * (CUBE_HALF - 0.032)),
          new THREE.Vector3(sx, 0, 0),
          0.0096,
          -0.91 + cornerSeed * 0.29
        );
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 4. Solid Cap & Base Enriched Observatory Compass-Rose Azimuth Inlays
  // ---------------------------------------------------------------------------
  const brassCompass = createBuilder();

  const buildCompassInlayOnCap = (signY: 1 | -1) => {
    const yBase = signY > 0 ? CUBE_HALF - 0.002 : -CUBE_HALF - 0.0062;
    const yTop = signY > 0 ? CUBE_HALF + 0.0062 : -CUBE_HALF + 0.002;
    const yStepMin = signY > 0 ? CUBE_HALF - 0.002 : -CUBE_HALF - 0.0044;
    const yStepMax = signY > 0 ? CUBE_HALF + 0.0044 : -CUBE_HALF + 0.002;
    const bevel = 0.0024;
    const bevelOnTop = signY > 0;
    const axisY = new THREE.Vector3(0, signY, 0);

    // Outer stepped dark-bronze calibration bezel ring + 3 continuous satin-brass azimuth rings + dark vernier bands
    appendContinuousHorizontalRing(brassFasteners, 0.663, 0.684, yStepMin, yStepMax, 0.0018, bevelOnTop, 48);
    appendContinuousHorizontalRing(brassCompass, 0.636, 0.664, yBase, yTop, bevel, bevelOnTop, 48);
    appendContinuousHorizontalRing(brassCompass, 0.455, 0.482, yBase, yTop, bevel, bevelOnTop, 48);
    appendContinuousHorizontalRing(brassFasteners, 0.436, 0.456, yStepMin, yStepMax, 0.0018, bevelOnTop, 48);
    appendContinuousHorizontalRing(brassCompass, 0.185, 0.205, yBase, yTop, bevel, bevelOnTop, 48);
    appendContinuousHorizontalRing(brassFasteners, 0.204, 0.218, yStepMin, yStepMax, 0.0016, bevelOnTop, 48);

    // 4 Cardinal compass-rose pointers (stepped 3 mm proud of azimuth rings) + crisp dark-bronze needle spine ribs
    const ptrMin = signY > 0 ? yBase : yBase - 0.003;
    const ptrMax = signY > 0 ? yTop + 0.003 : yTop;
    const ribMin = signY > 0 ? yTop + 0.001 : yBase - 0.0052;
    const ribMax = signY > 0 ? yTop + 0.0052 : yBase - 0.001;
    for (let k = 0; k < 4; k++) {
      const ang = (k * Math.PI) / 2;
      const sx = Math.sin(ang);
      const sz = Math.cos(ang);
      const tx = Math.cos(ang);
      const tz = -Math.sin(ang);
      const rBase = 0.218;
      const rMid = 0.345;
      const rTip = k === 0 ? 0.634 : 0.608; // North pointer slightly longer for orientation clarity
      const halfW = k === 0 ? 0.044 : 0.036;

      appendHorizontalExtrudedPoly(
        brassCompass,
        [
          [sx * rBase, sz * rBase],
          [sx * rMid + tx * halfW, sz * rMid + tz * halfW],
          [sx * rTip, sz * rTip],
          [sx * rMid - tx * halfW, sz * rMid - tz * halfW],
        ],
        ptrMin,
        ptrMax,
        bevel,
        bevelOnTop
      );

      // Raised dark-bronze central needle spine rib along each cardinal pointer
      const rRib0 = 0.246;
      const rRib1 = k === 0 ? 0.585 : 0.560;
      const ribHW = 0.0056;
      appendHorizontalExtrudedPoly(
        brassFasteners,
        [
          [sx * rRib0 - tx * ribHW, sz * rRib0 - tz * ribHW],
          [sx * rRib0 + tx * ribHW, sz * rRib0 + tz * ribHW],
          [sx * rRib1 + tx * (ribHW * 0.35), sz * rRib1 + tz * (ribHW * 0.35)],
          [sx * rRib1 - tx * (ribHW * 0.35), sz * rRib1 - tz * (ribHW * 0.35)],
        ],
        ribMin,
        ribMax,
        0.0013,
        bevelOnTop
      );
    }

    // 4 Intercardinal 45° split-corner ticks (strictly outside 0.482 outer ring -> zero z-fighting)
    for (let k = 0; k < 4; k++) {
      const ang = ((k * 90 + 45) * Math.PI) / 180;
      const sx = Math.sin(ang);
      const sz = Math.cos(ang);
      const tx = Math.cos(ang);
      const tz = -Math.sin(ang);
      const r0 = 0.486;
      const r1 = 0.620;
      const hw = 0.0155;
      appendHorizontalExtrudedPoly(
        brassCompass,
        [
          [sx * r0 - tx * hw, sz * r0 - tz * hw],
          [sx * r0 + tx * hw, sz * r0 + tz * hw],
          [sx * r1 + tx * (hw * 0.45), sz * r1 + tz * (hw * 0.45)],
          [sx * r1 - tx * (hw * 0.45), sz * r1 - tz * (hw * 0.45)],
        ],
        yBase,
        yTop,
        bevel * 0.8,
        bevelOnTop
      );
    }

    // 8 Fine inner 22.5° vernier ticks around the mid azimuth ring (r in 0.486..0.538)
    for (let k = 0; k < 16; k++) {
      if (k % 2 === 0) continue; // skip 0/45/90/... already marked
      const ang = (k * Math.PI) / 8;
      const sx = Math.sin(ang);
      const sz = Math.cos(ang);
      const tx = Math.cos(ang);
      const tz = -Math.sin(ang);
      const r0 = 0.486;
      const r1 = 0.538;
      const hw = 0.0076;
      appendHorizontalExtrudedPoly(
        brassCompass,
        [
          [sx * r0 - tx * hw, sz * r0 - tz * hw],
          [sx * r0 + tx * hw, sz * r0 + tz * hw],
          [sx * r1 + tx * hw, sz * r1 + tz * hw],
          [sx * r1 - tx * hw, sz * r1 - tz * hw],
        ],
        yBase,
        yTop,
        bevel * 0.6,
        bevelOnTop
      );
    }

    // 16 Fine secondary 15° degree calibration ticks around the outer track (r in 0.558..0.632, strictly clear of 22.5° ticks)
    for (let deg = 0; deg < 360; deg += 15) {
      if (deg % 45 === 0) continue; // skip 0/45/90/... already occupied by cardinal pointers & 45° ticks
      const ang = (deg * Math.PI) / 180;
      const sx = Math.sin(ang);
      const sz = Math.cos(ang);
      const tx = Math.cos(ang);
      const tz = -Math.sin(ang);
      const isMajor30 = deg % 30 === 0;
      const r0 = isMajor30 ? 0.558 : 0.584;
      const r1 = 0.632;
      const hw = isMajor30 ? 0.0080 : 0.0052;
      appendHorizontalExtrudedPoly(
        isMajor30 ? brassCompass : brassFasteners,
        [
          [sx * r0 - tx * hw, sz * r0 - tz * hw],
          [sx * r0 + tx * hw, sz * r0 + tz * hw],
          [sx * r1 + tx * (hw * 0.72), sz * r1 + tz * (hw * 0.72)],
          [sx * r1 - tx * (hw * 0.72), sz * r1 - tz * (hw * 0.72)],
        ],
        isMajor30 ? yBase : yStepMin,
        isMajor30 ? yTop : yStepMax,
        isMajor30 ? bevel * 0.65 : 0.0014,
        bevelOnTop
      );
    }

    // Tiered 4-Stage Central Observatory Bearing Cap with 4 Machined Slotted Collar Screws
    // Tier 1: dark-bronze bearing seat flange
    appendSmoothChamferedCylinder(
      brassFasteners,
      new THREE.Vector3(0, signY * (CUBE_HALF + 0.0020), 0),
      axisY,
      0.144,
      0.0082,
      28,
      0.0022
    );
    // Tier 2: turned satin-brass bearing housing ring
    appendSmoothChamferedCylinder(
      brassCompass,
      new THREE.Vector3(0, signY * (CUBE_HALF + 0.0056), 0),
      axisY,
      0.120,
      0.0110,
      28,
      0.0026
    );
    // Tier 3: dark-bronze inner jewel pivot bezel
    appendSmoothChamferedCylinder(
      brassFasteners,
      new THREE.Vector3(0, signY * (CUBE_HALF + 0.0106), 0),
      axisY,
      0.058,
      0.0090,
      22,
      0.0022
    );
    // Tier 4: satin-brass domed center pivot cap
    appendSmoothChamferedCylinder(
      brassCompass,
      new THREE.Vector3(0, signY * (CUBE_HALF + 0.0144), 0),
      axisY,
      0.031,
      0.0074,
      18,
      0.0025
    );
    // 4 machined slotted collar screws seating the bearing cap flange at intercardinal 45° angles
    for (let k = 0; k < 4; k++) {
      const ang = ((k * 90 + 45) * Math.PI) / 180;
      const rScrew = 0.089;
      appendMachinedSlottedScrew(
        brassFasteners,
        brassCompass,
        new THREE.Vector3(Math.sin(ang) * rScrew, signY * (CUBE_HALF + 0.0109), Math.cos(ang) * rScrew),
        axisY,
        0.0098,
        0.0048,
        ang + 0.42 * (k + 1),
        true,
        0.0034,
        0.0018
      );
    }
  };

  buildCompassInlayOnCap(1);
  buildCompassInlayOnCap(-1);

  registerSolidMesh('BrassArchWindowFrames', brassFrames, materials.satinBrass, true, true);
  registerSolidMesh('BrassCornerBrackets', brassBrackets, materials.satinBrass, true, true);
  registerSolidMesh('BrassCompassRoseInlay', brassCompass, materials.satinBrass, true, true);
  registerSolidMesh('DarkBrassFasteners', brassFasteners, materials.darkBrassFastener, true, true);

  // ---------------------------------------------------------------------------
  // 5. Four Recessed Arched Non-Euclidean Portal Aperture Meshes (+Z, +X, -Z, -X)
  // ---------------------------------------------------------------------------
  const portalMeshes = {} as Record<PortalFaceId, THREE.Mesh>;
  const portalHitMeshes: THREE.Mesh[] = [];

  for (const faceId of PORTAL_FACE_ORDER) {
    const geo = createPortalApertureGeometry(faceId);
    disposables.push(geo);
    const mesh = new THREE.Mesh(geo, materials.portalMaterials[faceId]);
    mesh.name = `PortalAperture_${faceId}`;
    mesh.userData.portalFace = faceId;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    group.add(mesh);
    portalMeshes[faceId] = mesh;
    portalHitMeshes.push(mesh);
  }

  return {
    group,
    portalMeshes,
    portalHitMeshes,
    exteriorHitMeshes,
    solidMeshes,
    dispose: () => {
      for (let i = 0; i < disposables.length; i++) {
        disposables[i].dispose();
      }
    },
  };
}
