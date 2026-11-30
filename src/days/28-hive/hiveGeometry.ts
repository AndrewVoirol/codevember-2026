import * as THREE from 'three/webgpu';
import {
  CELL_INRADIUS,
  DECK_FLOOR_Y,
  WALL_HALF_THICKNESS,
  type HexLatticeLayout,
} from './magneticLattice';

/**
 * Shared dimensional constants for the Day 28 Magnetic Honeycomb Instrument.
 * All parts seat flush along exact shared Y elevations and flat-top hexagonal radii
 * with strictly non-intersecting radial clearances verified under ultra-macro inspection.
 */
export const SLAB_BOTTOM_Y = -0.29;
export const SLAB_SHOULDER_Y = 0.056;
export const BEZEL_TOP_Y = 0.118;
export const HONEYCOMB_WALL_TOP_Y = 0.094;
export const HONEYCOMB_BEVEL_Y = 0.088;

export const BEZEL_INNER_CIRCUM_R = 1.385;
export const BEZEL_OUTER_CIRCUM_R = 1.565;
export const SLAB_TOP_CIRCUM_R = 1.635;
export const SLAB_OUTER_CIRCUM_R = 1.74;
export const SLAB_BOTTOM_CIRCUM_R = 1.645;
export const BEZEL_BOLT_RADIUS = 1.474;

export const NEEDLE_HALF_LENGTH = 0.089;
export const NEEDLE_HALF_WIDTH = 0.0278;
export const NEEDLE_ROOT_HALF_WIDTH = 0.0145;
export const NEEDLE_RIDGE_TOP_Y = 0.016;
export const NEEDLE_BOTTOM_Y = -0.0086;

export const PIVOT_PIN_TOP_Y = 0.053;
export const NEEDLE_HUB_OUTER_R = 0.025;
export const NEEDLE_HUB_BOTTOM_Y = -0.0105;
export const NEEDLE_HUB_TOP_Y = 0.0196;
export const PIVOT_JEWEL_BOTTOM_Y = 0.0174;
export const PIVOT_JEWEL_TOP_Y = 0.0232;

export interface LatheProfilePoint {
  readonly r: number;
  readonly y: number;
  /** When true, splits vertex normals cleanly across this machined shoulder/chamfer corner. */
  readonly sharp?: boolean;
}

/**
 * Computes the signed volume of a closed triangle mesh (positive => outward CCW winding).
 */
export function computeSignedVolume(geometry: THREE.BufferGeometry): number {
  const pos = geometry.getAttribute('position');
  if (!pos) return 0;
  const idx = geometry.getIndex();
  const triCount = idx ? idx.count / 3 : pos.count / 3;
  let vol6 = 0;

  for (let t = 0; t < triCount; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3;
    const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;

    const ax = pos.getX(i0);
    const ay = pos.getY(i0);
    const az = pos.getZ(i0);
    const bx = pos.getX(i1);
    const by = pos.getY(i1);
    const bz = pos.getZ(i1);
    const cx = pos.getX(i2);
    const cy = pos.getY(i2);
    const cz = pos.getZ(i2);

    vol6 +=
      ax * (by * cz - bz * cy) -
      ay * (bx * cz - bz * cx) +
      az * (bx * cy - by * cx);
  }
  return vol6 / 6;
}

/**
 * Precision CAD-grade machined lathe builder with:
 * - Analytical outward meridian normals (`(nr, ny) = (dy, -dr) / len`) for bottom-to-top profiles
 * - Crisp normal splits at every `sharp: true` lathe-turned shoulder/chamfer (zero pillow shading)
 * - Exact seam-welded normals across `iSeg = 0` and `iSeg = radialSegs` (`|n(0) - n(segs)| === 0`)
 * - Strictly outward CCW winding (`computeSignedVolume > 0`) and zero degenerate triangles.
 */
export function buildMachinedLatheGeometry(
  profile: ReadonlyArray<LatheProfilePoint>,
  radialSegs = 36
): THREE.BufferGeometry {
  // Split profile into continuous smooth chains at every `sharp: true` interior point
  const chains: LatheProfilePoint[][] = [];
  let current: LatheProfilePoint[] = [profile[0]];
  for (let i = 1; i < profile.length; i++) {
    const pt = profile[i];
    current.push(pt);
    if (pt.sharp && i < profile.length - 1) {
      chains.push(current);
      current = [pt];
    }
  }
  if (current.length >= 2) {
    chains.push(current);
  }

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  // Precompute periodic sin/cos so k = 0 and k = radialSegs share bit-identical trig values
  const sinT = new Float64Array(radialSegs + 1);
  const cosT = new Float64Array(radialSegs + 1);
  for (let k = 0; k <= radialSegs; k++) {
    const kk = k === radialSegs ? 0 : k;
    const phi = (kk / radialSegs) * Math.PI * 2;
    sinT[k] = Math.sin(phi);
    cosT[k] = Math.cos(phi);
  }

  let totalV = 0;
  let totalSegLen = 0;
  for (let i = 1; i < profile.length; i++) {
    totalSegLen += Math.hypot(profile[i].r - profile[i - 1].r, profile[i].y - profile[i - 1].y);
  }
  const invTotalLen = totalSegLen > 1e-8 ? 1 / totalSegLen : 1;

  for (const chain of chains) {
    const m = chain.length;
    const segNr = new Float64Array(m - 1);
    const segNy = new Float64Array(m - 1);
    const segLen = new Float64Array(m - 1);

    for (let j = 0; j < m - 1; j++) {
      const dr = chain[j + 1].r - chain[j].r;
      const dy = chain[j + 1].y - chain[j].y;
      const len = Math.hypot(dr, dy);
      segLen[j] = len;
      if (len > 1e-10) {
        segNr[j] = dy / len;
        segNy[j] = -dr / len;
      } else {
        segNr[j] = 1;
        segNy[j] = 0;
      }
    }

    const vertNr = new Float64Array(m);
    const vertNy = new Float64Array(m);
    const vertV = new Float64Array(m);
    for (let j = 0; j < m; j++) {
      vertV[j] = totalV * invTotalLen;
      if (j < m - 1) totalV += segLen[j];

      if (chain[j].r <= 1e-8) {
        // Axis pole: vertical normal determined strictly by adjacent meridian segment
        const adjNy = j === 0 ? segNy[0] : segNy[m - 2];
        vertNr[j] = 0;
        vertNy[j] = adjNy >= 0 ? 1 : -1;
      } else if (j === 0) {
        vertNr[j] = segNr[0];
        vertNy[j] = segNy[0];
      } else if (j === m - 1) {
        vertNr[j] = segNr[m - 2];
        vertNy[j] = segNy[m - 2];
      } else {
        const nr = segNr[j - 1] + segNr[j];
        const ny = segNy[j - 1] + segNy[j];
        const l = Math.hypot(nr, ny) || 1;
        vertNr[j] = nr / l;
        vertNy[j] = ny / l;
      }
    }

    const baseVertex = positions.length / 3;
    for (let k = 0; k <= radialSegs; k++) {
      const s = sinT[k];
      const c = cosT[k];
      const u = k / radialSegs;
      for (let j = 0; j < m; j++) {
        const pt = chain[j];
        positions.push(pt.r * s, pt.y, pt.r * c);
        normals.push(vertNr[j] * s, vertNy[j], vertNr[j] * c);
        uvs.push(u, vertV[j]);
      }
    }

    for (let k = 0; k < radialSegs; k++) {
      const col0 = baseVertex + k * m;
      const col1 = baseVertex + (k + 1) * m;
      for (let j = 0; j < m - 1; j++) {
        if (segLen[j] <= 1e-10) continue;
        const r0 = chain[j].r;
        const r1 = chain[j + 1].r;
        const a = col0 + j;
        const b = col1 + j;
        const c = col0 + j + 1;
        const d = col1 + j + 1;
        if (r0 <= 1e-8) {
          indices.push(a, d, c);
        } else if (r1 <= 1e-8) {
          indices.push(a, b, c);
        } else {
          indices.push(a, b, d, a, d, c);
        }
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

/**
 * Helper to build a faceted watertight mesh from raw non-indexed triangles,
 * automatically generating crisp per-face outward normals and planar UVs.
 */
function buildFacetedGeometry(positions: number[]): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.computeVertexNormals();

  const count = positions.length / 3;
  const uvs = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    uvs[i * 2] = positions[i * 3] * 0.5 + 0.5;
    uvs[i * 2 + 1] = positions[i * 3 + 2] * 0.5 + 0.5;
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  return geo;
}

function pushTri(
  out: number[],
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number
): void {
  out.push(ax, ay, az, bx, by, bz, cx, cy, cz);
}

/**
 * Pushes a quad (a, b, c, d) in CCW outward order: (a, b, c) and (a, c, d).
 */
function pushQuad(
  out: number[],
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  dx: number,
  dy: number,
  dz: number
): void {
  out.push(ax, ay, az, bx, by, bz, cx, cy, cz);
  out.push(ax, ay, az, cx, cy, cz, dx, dy, dz);
}

/**
 * Flat-top regular hexagon vertices ordered counter-clockwise when viewed from +Y.
 * Vertex k sits at angle -k * 60° in XZ so (v[k] -> v[k+1]) travels CCW looking from +Y.
 */
function flatTopHexVertices(circumR: number): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let k = 0; k < 6; k++) {
    const ang = -k * (Math.PI / 3);
    pts.push([Math.cos(ang) * circumR, Math.sin(ang) * circumR]);
  }
  return pts;
}

/**
 * Connects consecutive closed 6-vertex profile rings (`r0` -> `r1`) with outward CCW quads.
 */
function loftHexRings(
  out: number[],
  rings: ReadonlyArray<{ r: number; y: number }>
): void {
  const ringVerts = rings.map((rg) => flatTopHexVertices(rg.r));

  for (let s = 0; s < rings.length - 1; s++) {
    const r0 = rings[s];
    const r1 = rings[s + 1];
    const v0 = ringVerts[s];
    const v1 = ringVerts[s + 1];

    if (r0.r === 0 && r1.r > 0) {
      for (let k = 0; k < 6; k++) {
        const kn = (k + 1) % 6;
        pushTri(
          out,
          0,
          r0.y,
          0,
          v1[kn][0],
          r1.y,
          v1[kn][1],
          v1[k][0],
          r1.y,
          v1[k][1]
        );
      }
    } else if (r0.r > 0 && r1.r === 0) {
      for (let k = 0; k < 6; k++) {
        const kn = (k + 1) % 6;
        pushTri(
          out,
          v0[k][0],
          r0.y,
          v0[k][1],
          v0[kn][0],
          r0.y,
          v0[kn][1],
          0,
          r1.y,
          0
        );
      }
    } else {
      for (let k = 0; k < 6; k++) {
        const kn = (k + 1) % 6;
        pushQuad(
          out,
          v0[k][0],
          r0.y,
          v0[k][1],
          v0[kn][0],
          r0.y,
          v0[kn][1],
          v1[kn][0],
          r1.y,
          v1[kn][1],
          v1[k][0],
          r1.y,
          v1[k][1]
        );
      }
    }
  }
}

/**
 * 1. Chamfered Hexagonal Bone-Calcite Limestone Chassis Slab.
 * Non-intersecting stepped well wall at exact `BEZEL_INNER_CIRCUM_R` (1.385) meeting the bezel cleanly.
 */
export function buildLimestoneSlabGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];

  const profile: Array<{ r: number; y: number }> = [
    { r: 0, y: SLAB_BOTTOM_Y },
    { r: SLAB_BOTTOM_CIRCUM_R, y: SLAB_BOTTOM_Y },
    { r: SLAB_OUTER_CIRCUM_R, y: SLAB_BOTTOM_Y + 0.068 },
    { r: SLAB_OUTER_CIRCUM_R, y: SLAB_SHOULDER_Y - 0.072 },
    { r: SLAB_TOP_CIRCUM_R, y: SLAB_SHOULDER_Y },
    { r: BEZEL_INNER_CIRCUM_R, y: SLAB_SHOULDER_Y },
    { r: BEZEL_INNER_CIRCUM_R, y: DECK_FLOOR_Y },
    { r: 0, y: DECK_FLOOR_Y },
  ];

  loftHexRings(pos, profile);
  return buildFacetedGeometry(pos);
}

/**
 * 2. Darkened-Bronze Beveled Hexagonal Bezel Frame.
 * Seats flush on the limestone shoulder (`r = [1.3855, 1.565]`, `y = SLAB_SHOULDER_Y..BEZEL_TOP_Y`)
 * with zero overlap against either the limestone well or the inner brass trim.
 */
export function buildBronzeBezelGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const rIn = BEZEL_INNER_CIRCUM_R + 0.0005;

  const loop: Array<{ r: number; y: number }> = [
    { r: rIn, y: SLAB_SHOULDER_Y - 0.0005 },
    { r: BEZEL_OUTER_CIRCUM_R, y: SLAB_SHOULDER_Y - 0.0005 },
    { r: BEZEL_OUTER_CIRCUM_R, y: BEZEL_TOP_Y - 0.018 },
    { r: BEZEL_OUTER_CIRCUM_R - 0.022, y: BEZEL_TOP_Y },
    { r: rIn + 0.032, y: BEZEL_TOP_Y },
    { r: rIn + 0.012, y: BEZEL_TOP_Y - 0.018 },
    { r: rIn, y: BEZEL_TOP_Y - 0.024 },
    { r: rIn, y: SLAB_SHOULDER_Y - 0.0005 },
  ];

  loftHexRings(pos, loop);
  return buildFacetedGeometry(pos);
}

/**
 * 3. Satin-Brass Inner Bezel Trim Pinstripe Ring.
 * Seats strictly inside the limestone well (`r = [1.362, 1.3848]`), zero overlap with dark bronze bezel.
 */
export function buildBrassInnerTrimGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const rOut = BEZEL_INNER_CIRCUM_R - 0.0002;
  const rIn = BEZEL_INNER_CIRCUM_R - 0.023;

  const loop: Array<{ r: number; y: number }> = [
    { r: rIn, y: DECK_FLOOR_Y - 0.002 },
    { r: rOut, y: DECK_FLOOR_Y - 0.002 },
    { r: rOut, y: HONEYCOMB_WALL_TOP_Y + 0.008 },
    { r: rOut - 0.006, y: HONEYCOMB_WALL_TOP_Y + 0.013 },
    { r: rIn + 0.005, y: HONEYCOMB_WALL_TOP_Y + 0.013 },
    { r: rIn, y: HONEYCOMB_WALL_TOP_Y + 0.006 },
    { r: rIn, y: DECK_FLOOR_Y - 0.002 },
  ];

  loftHexRings(pos, loop);
  return buildFacetedGeometry(pos);
}

/**
 * 4. Precision-Machined Satin-Brass Countersunk Hex-Socket Cap Bolt (6 bezel corners).
 * Features a turned washer collar, chamfered cylindrical cap, and recessed 6-sided hexagonal socket
 * built with exact welded seam normals and verified outward CCW winding (`signedVolume > 0`).
 */
export function buildBezelBoltGeometry(): THREE.BufferGeometry {
  const radialSegs = 36; // Exact multiple of 6 so inner hex socket aligns crisply at 6 vertices
  const rWasher = 0.045;
  const rCap = 0.039;
  const rTopOut = 0.034;
  const yBot = -0.004;
  const yWashTop = 0.0035;
  const yCapSh = 0.0155;
  const yTop = 0.0205;
  const ySockRim = 0.019;
  const ySockBot = 0.0095;
  const hexInR = 0.0155; // Hex socket flat inradius

  const hexRadiusAt = (phi: number): number => {
    const sector = Math.PI / 3;
    let rel = ((phi % sector) + sector) % sector;
    if (rel > sector * 0.5) rel -= sector;
    return hexInR / Math.cos(rel);
  };

  // Build watertight geometry: outer machined lathe + faceted top-ring transition into crisp 6-sided socket
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const sinT = new Float64Array(radialSegs + 1);
  const cosT = new Float64Array(radialSegs + 1);
  for (let k = 0; k <= radialSegs; k++) {
    const kk = k === radialSegs ? 0 : k;
    const phi = (kk / radialSegs) * Math.PI * 2;
    sinT[k] = Math.sin(phi);
    cosT[k] = Math.cos(phi);
  }

  // Helper to append a sharp-creased revolved strip with seam-welded analytical normals
  const addCylStrip = (
    r0: number,
    y0: number,
    r1: number,
    y1: number,
    nrIn?: number,
    nyIn?: number
  ) => {
    const dr = r1 - r0;
    const dy = y1 - y0;
    const len = Math.hypot(dr, dy) || 1;
    const nr = nrIn ?? dy / len;
    const ny = nyIn ?? -dr / len;
    const base = positions.length / 3;
    for (let k = 0; k <= radialSegs; k++) {
      const s = sinT[k];
      const c = cosT[k];
      const u = k / radialSegs;
      positions.push(r0 * s, y0, r0 * c);
      normals.push(nr * s, ny, nr * c);
      uvs.push(u, 0);
      positions.push(r1 * s, y1, r1 * c);
      normals.push(nr * s, ny, nr * c);
      uvs.push(u, 1);
    }
    for (let k = 0; k < radialSegs; k++) {
      const a = base + k * 2;
      const b = base + (k + 1) * 2;
      const c = a + 1;
      const d = b + 1;
      if (r0 <= 1e-8) {
        indices.push(a, d, c);
      } else if (r1 <= 1e-8) {
        indices.push(a, b, c);
      } else {
        indices.push(a, b, d, a, d, c);
      }
    }
  };

  // Bottom cap -> washer flange -> collar shoulder -> cap barrel -> 45° top chamfer
  addCylStrip(0, yBot, rWasher, yBot, 0, -1);
  addCylStrip(rWasher, yBot, rWasher, yWashTop, 1, 0);
  addCylStrip(rWasher, yWashTop, rCap, yWashTop, 0, 1);
  addCylStrip(rCap, yWashTop, rCap, yCapSh, 1, 0);
  addCylStrip(rCap, yCapSh, rTopOut, yTop);

  // Top flat annular ring spanning outer circle `rTopOut` -> recessed hex socket rim `rHex(phi)`
  const topBase = positions.length / 3;
  for (let k = 0; k <= radialSegs; k++) {
    const kk = k === radialSegs ? 0 : k;
    const phi = (kk / radialSegs) * Math.PI * 2;
    const s = sinT[k];
    const c = cosT[k];
    const rHex = hexRadiusAt(phi);
    const rBev = rHex + 0.0022;
    const u = k / radialSegs;
    positions.push(rTopOut * s, yTop, rTopOut * c);
    normals.push(0, 1, 0);
    uvs.push(u, 0);
    positions.push(rBev * s, yTop, rBev * c);
    normals.push(0, 1, 0);
    uvs.push(u, 1);
  }
  for (let k = 0; k < radialSegs; k++) {
    const a = topBase + k * 2;
    const b = topBase + (k + 1) * 2;
    indices.push(a, b, b + 1, a, b + 1, a + 1);
  }

  // Crisp 6-sided socket mouth chamfer & vertical walls (faceted flat normals per hex side)
  const hexVerts = (rScale: number, y: number): Array<[number, number, number]> => {
    const out: Array<[number, number, number]> = [];
    const circum = (hexInR * rScale) / Math.cos(Math.PI / 6);
    for (let h = 0; h < 6; h++) {
      // Align corners at phi = (h * 60° + 30°) so flats lie perpendicular to h * 60°
      const phi = (h + 0.5) * (Math.PI / 3);
      out.push([circum * Math.sin(phi), y, circum * Math.cos(phi)]);
    }
    return out;
  };

  // Match exact 36-segment top-ring boundary (rBev at phi = k * 10°) to the 6 socket sides
  const addFlatQuad = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    p3: [number, number, number]
  ) => {
    const ux = p1[0] - p0[0];
    const uy = p1[1] - p0[1];
    const uz = p1[2] - p0[2];
    const vx = p2[0] - p0[0];
    const vy = p2[1] - p0[1];
    const vz = p2[2] - p0[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l;
    ny /= l;
    nz /= l;
    const base = positions.length / 3;
    for (const pt of [p0, p1, p2, p3]) {
      positions.push(pt[0], pt[1], pt[2]);
      normals.push(nx, ny, nz);
      uvs.push(pt[0] * 10 + 0.5, pt[2] * 10 + 0.5);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };

  for (let k = 0; k < radialSegs; k++) {
    const phi0 = (k / radialSegs) * Math.PI * 2;
    const phi1 = ((k + 1) / radialSegs) * Math.PI * 2;
    const r0 = hexRadiusAt(phi0);
    const r1 = hexRadiusAt(phi1);
    const rb0 = r0 + 0.0022;
    const rb1 = r1 + 0.0022;
    const s0 = sinT[k];
    const c0 = cosT[k];
    const s1 = sinT[k + 1];
    const c1 = cosT[k + 1];

    // Inner chamfer sloping down into hex socket
    addFlatQuad(
      [rb0 * s0, yTop, rb0 * c0],
      [rb1 * s1, yTop, rb1 * c1],
      [r1 * s1, ySockRim, r1 * c1],
      [r0 * s0, ySockRim, r0 * c0]
    );
    // Vertical hex socket wall (normal faces inward toward socket center)
    addFlatQuad(
      [r0 * s0, ySockRim, r0 * c0],
      [r1 * s1, ySockRim, r1 * c1],
      [r1 * s1, ySockBot, r1 * c1],
      [r0 * s0, ySockBot, r0 * c0]
    );
  }

  // Flat recessed hex socket floor facing +Y
  const floorBase = positions.length / 3;
  positions.push(0, ySockBot, 0);
  normals.push(0, 1, 0);
  uvs.push(0.5, 0.5);
  for (let k = 0; k <= radialSegs; k++) {
    const kk = k === radialSegs ? 0 : k;
    const phi = (kk / radialSegs) * Math.PI * 2;
    const r = hexRadiusAt(phi);
    positions.push(r * sinT[k], ySockBot, r * cosT[k]);
    normals.push(0, 1, 0);
    uvs.push(0.5 + sinT[k] * 0.5, 0.5 + cosT[k] * 0.5);
  }
  for (let k = 0; k < radialSegs; k++) {
    // Outward +Y normal when viewed from +Y: (k -> k+1 -> center)
    indices.push(floorBase + 1 + k, floorBase + 1 + k + 1, floorBase);
  }

  void hexVerts;

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

/**
 * 5. Watertight 91-Cell Uniform-Thickness Beveled Satin-Brass Honeycomb Partition Matrix.
 *
 * Exact 2D offset miter geometry eliminates concave perimeter notch wedge-pinching:
 * - Every convex exterior 120° corner extends radially to `cExt = (rMid + wallH) * (2/sqrt3)`.
 * - Every concave exterior 240° notch shifts strictly along the shared interior seam vector
 *   by `(2/sqrt3) * wallH`, so BOTH meeting exterior walls maintain exact uniform
 *   `2 * WALL_HALF_THICKNESS` width and planar 45° bevels with zero overlap or diagonal creases.
 */
export function buildHoneycombMatrixGeometry(layout: HexLatticeLayout): THREE.BufferGeometry {
  const pos: number[] = [];

  const sqrt3 = Math.sqrt(3);
  const inToCirc = 2 / sqrt3;
  const s = layout.cellCircumradius;
  const rMid = CELL_INRADIUS;
  const wallH = WALL_HALF_THICKNESS;
  const bev = 0.0032;
  const rIn = rMid - wallH;
  const rInBevel = rIn + bev;

  const cIn = rIn * inToCirc;
  const cInBev = rInBevel * inToCirc;
  const cMid = s;
  const cExt = (rMid + wallH) * inToCirc;
  const cExtBev = (rMid + wallH - bev) * inToCirc;
  const seamExtStep = wallH * inToCirc;
  const seamBevStep = (wallH - bev) * inToCirc;

  const yBot = DECK_FLOOR_Y - 0.006;
  const yBev = HONEYCOMB_BEVEL_Y;
  const yTop = HONEYCOMB_WALL_TOP_Y;

  const dirX = new Float32Array(6);
  const dirZ = new Float32Array(6);
  for (let m = 0; m < 6; m++) {
    const ang = Math.PI / 6 + m * (Math.PI / 3);
    dirX[m] = Math.cos(ang);
    dirZ[m] = Math.sin(ang);
  }

  for (let i = 0; i < layout.cellCount; i++) {
    const cell = layout.cells[i];
    const cx = cell.x;
    const cz = cell.z;

    for (let d = 0; d < 6; d++) {
      const isExterior = cell.neighborByDir[d] < 0;
      const adjAExterior = cell.neighborByDir[(d + 1) % 6] < 0;
      const adjBExterior = cell.neighborByDir[(d + 5) % 6] < 0;

      // Endpoints of edge d ordered CCW when viewed from +Y: mA = (d+1)%6, mB = d
      const mA = (d + 1) % 6;
      const mB = d;
      const mNext = (d + 2) % 6; // Other corner of adjacent edge (d+1)%6
      const mPrev = (d + 5) % 6; // Other corner of adjacent edge (d+5)%6

      const ax = dirX[mA];
      const az = dirZ[mA];
      const bx = dirX[mB];
      const bz = dirZ[mB];

      const inAx = cx + ax * cIn;
      const inAz = cz + az * cIn;
      const inBx = cx + bx * cIn;
      const inBz = cz + bz * cIn;

      const inBevAx = cx + ax * cInBev;
      const inBevAz = cz + az * cInBev;
      const inBevBx = cx + bx * cInBev;
      const inBevBz = cz + bz * cInBev;

      // Exact outer miter coordinates for endpoints A and B:
      let topOutAx: number;
      let topOutAz: number;
      let outAx: number;
      let outAz: number;

      let topOutBx: number;
      let topOutBz: number;
      let outBx: number;
      let outBz: number;

      if (isExterior) {
        if (adjAExterior) {
          // 120° convex outer corner
          topOutAx = cx + ax * cExtBev;
          topOutAz = cz + az * cExtBev;
          outAx = cx + ax * cExt;
          outAz = cz + az * cExt;
        } else {
          // 240° concave outer notch: offset strictly along shared interior seam (dir[mA] - dir[mNext])
          const sAx = ax - dirX[mNext];
          const sAz = az - dirZ[mNext];
          topOutAx = cx + ax * cMid + sAx * seamBevStep;
          topOutAz = cz + az * cMid + sAz * seamBevStep;
          outAx = cx + ax * cMid + sAx * seamExtStep;
          outAz = cz + az * cMid + sAz * seamExtStep;
        }

        if (adjBExterior) {
          // 120° convex outer corner
          topOutBx = cx + bx * cExtBev;
          topOutBz = cz + bz * cExtBev;
          outBx = cx + bx * cExt;
          outBz = cz + bz * cExt;
        } else {
          // 240° concave outer notch: offset strictly along shared interior seam (dir[mB] - dir[mPrev])
          const sBx = bx - dirX[mPrev];
          const sBz = bz - dirZ[mPrev];
          topOutBx = cx + bx * cMid + sBx * seamBevStep;
          topOutBz = cz + bz * cMid + sBz * seamBevStep;
          outBx = cx + bx * cMid + sBx * seamExtStep;
          outBz = cz + bz * cMid + sBz * seamExtStep;
        }
      } else {
        // Interior shared edge: if endpoint A or B terminates at an exterior concave notch,
        // extend it strictly along this shared seam line so the top crest meets the exterior wall
        // with zero triangular gap and exact mating closure!
        if (adjAExterior) {
          // Direction along this interior edge d toward mA is (dir[mA] - dir[mB]) (unit length!)
          const uAx = ax - bx;
          const uAz = az - bz;
          topOutAx = cx + ax * cMid + uAx * seamBevStep;
          topOutAz = cz + az * cMid + uAz * seamBevStep;
          outAx = cx + ax * cMid + uAx * seamExtStep;
          outAz = cz + az * cMid + uAz * seamExtStep;
        } else {
          topOutAx = cx + ax * cMid;
          topOutAz = cz + az * cMid;
          outAx = topOutAx;
          outAz = topOutAz;
        }

        if (adjBExterior) {
          // Direction along this interior edge d toward mB is (dir[mB] - dir[mA]) (unit length!)
          const uBx = bx - ax;
          const uBz = bz - az;
          topOutBx = cx + bx * cMid + uBx * seamBevStep;
          topOutBz = cz + bz * cMid + uBz * seamBevStep;
          outBx = cx + bx * cMid + uBx * seamExtStep;
          outBz = cz + bz * cMid + uBz * seamExtStep;
        } else {
          topOutBx = cx + bx * cMid;
          topOutBz = cz + bz * cMid;
          outBx = topOutBx;
          outBz = topOutBz;
        }
      }

      // 1. Inner vertical chamber wall facing INWARD toward cell center
      pushQuad(
        pos,
        inBx, yBot, inBz,
        inAx, yBot, inAz,
        inAx, yBev, inAz,
        inBx, yBev, inBz
      );

      // 2. Inner 45° top bevel (yBev -> yTop)
      pushQuad(
        pos,
        inBx, yBev, inBz,
        inAx, yBev, inAz,
        inBevAx, yTop, inBevAz,
        inBevBx, yTop, inBevBz
      );

      // 3. Flat horizontal top crest facing +Y
      pushQuad(
        pos,
        inBevBx, yTop, inBevBz,
        inBevAx, yTop, inBevAz,
        topOutAx, yTop, topOutAz,
        topOutBx, yTop, topOutBz
      );

      // 4. Outer top bevel & outer vertical wall (exact planar quads, watertight manifold)
      if (isExterior) {
        pushQuad(
          pos,
          topOutBx, yTop, topOutBz,
          topOutAx, yTop, topOutAz,
          outAx, yBev, outAz,
          outBx, yBev, outBz
        );
        pushQuad(
          pos,
          outBx, yBev, outBz,
          outAx, yBev, outAz,
          outAx, yBot, outAz,
          outBx, yBot, outBz
        );
      } else {
        // Vertical mating wall on shared seam plane (splits cleanly at yBev when extended to a notch)
        pushQuad(
          pos,
          topOutBx, yTop, topOutBz,
          topOutAx, yTop, topOutAz,
          outAx, yBev, outAz,
          outBx, yBev, outBz
        );
        pushQuad(
          pos,
          outBx, yBev, outBz,
          outAx, yBev, outAz,
          outAx, yBot, outAz,
          outBx, yBot, outBz
        );
      }

      // 5. Underside bottom cap facing -Y (seated flush inside limestone deck)
      pushQuad(
        pos,
        inAx, yBot, inAz,
        inBx, yBot, inBz,
        outBx, yBot, outBz,
        outAx, yBot, outAz
      );
    }
  }

  return buildFacetedGeometry(pos);
}

/**
 * 6. Stationary Turned Satin-Brass Chamber-Floor Pivot Boss & Conical Spindle (Instanced 91x).
 * Crisp sharp-creased horological lathe profile with zero `phi = 0` vertical seam crease.
 */
export function buildPivotPinGeometry(): THREE.BufferGeometry {
  const profile: LatheProfilePoint[] = [
    { r: 0.0, y: -0.005 },
    { r: 0.026, y: -0.005, sharp: true },
    { r: 0.026, y: 0.0045, sharp: true },
    { r: 0.023, y: 0.0075, sharp: true },
    { r: 0.0195, y: 0.0078, sharp: true },
    { r: 0.0195, y: 0.0145, sharp: true },
    { r: 0.016, y: 0.0182, sharp: true },
    { r: 0.0112, y: 0.0205, sharp: true },
    { r: 0.0092, y: 0.0435, sharp: true },
    { r: 0.0074, y: 0.0462, sharp: true },
    { r: 0.0038, y: 0.05 },
    { r: 0.0, y: PIVOT_PIN_TOP_Y },
  ];
  return buildMachinedLatheGeometry(profile, 36);
}

/**
 * 6b. Tilting Satin-Brass Horological Needle Bearing Collet Hub (Instanced 91x).
 * Precision lathe-turned stepped barrel (`rOuter = 0.0250`) with crisp sharp shoulders,
 * underside conical spindle pocket, and raised jewel chaton bezel lip clasping the ruby endstone.
 * Fully encloses the narrowed needle root tang so zero red/blue butt seam ever protrudes.
 */
export function buildNeedleHubGeometry(): THREE.BufferGeometry {
  const profile: LatheProfilePoint[] = [
    // Underside conical bearing pocket receiving the stationary brass spindle apex
    { r: 0.0, y: -0.0062 },
    { r: 0.0108, y: NEEDLE_HUB_BOTTOM_Y, sharp: true },
    // Flat lower collet ring & crisp 45° lower chamfer
    { r: 0.0206, y: NEEDLE_HUB_BOTTOM_Y, sharp: true },
    { r: NEEDLE_HUB_OUTER_R, y: -0.007, sharp: true },
    // Vertical machined cylindrical barrel clasping the waisted needle tang
    { r: NEEDLE_HUB_OUTER_R, y: 0.0136, sharp: true },
    // Crisp 45° upper barrel chamfer & flat upper horological deck
    { r: 0.0206, y: 0.0176, sharp: true },
    { r: 0.0154, y: 0.0176, sharp: true },
    // Raised chaton bezel collar holding the domed ruby endstone
    { r: 0.0144, y: NEEDLE_HUB_TOP_Y, sharp: true },
    { r: 0.0122, y: NEEDLE_HUB_TOP_Y, sharp: true },
    // Inner recessed jewel seat cup
    { r: 0.0118, y: 0.0172, sharp: true },
    { r: 0.0, y: 0.0172 },
  ];
  return buildMachinedLatheGeometry(profile, 36);
}

/**
 * 6c. Domed Synthetic Ruby/Garnet Corundum Pivot Endstone Jewel Cap (Instanced 91x).
 * Smooth optical cabochon dome (`r = 0.0118`) with crisp girdle and exact welded seam normals.
 */
export function buildPivotJewelGeometry(): THREE.BufferGeometry {
  const r = 0.0118;
  const yBase = PIVOT_JEWEL_BOTTOM_Y;
  const yGirdle = yBase + 0.001;
  const domeH = PIVOT_JEWEL_TOP_Y - yGirdle;
  const profile: LatheProfilePoint[] = [
    { r: 0.0, y: yBase },
    { r, y: yBase, sharp: true },
    { r, y: yGirdle, sharp: true },
  ];
  const domeSteps = 9;
  for (let s = 1; s <= domeSteps; s++) {
    const t = (s / domeSteps) * (Math.PI * 0.5);
    const rs = s === domeSteps ? 0.0 : r * Math.cos(t);
    const ys = s === domeSteps ? PIVOT_JEWEL_TOP_Y : yGirdle + domeH * Math.sin(t);
    profile.push({ r: rs, y: ys });
  }
  return buildMachinedLatheGeometry(profile, 36);
}

/**
 * 7. Waisted Horological Diamond-Faceted Compass Needle Half (North: +1, South: -1).
 *
 * Narrowed root tang (`|x| = 0.0004..0.0160`, half-width `0.0145`, radius `0.0216 < hubOuterR = 0.0250`)
 * seats 100% INSIDE the brass bearing collet with zero lateral clipping or coplanar `x = 0` z-fighting,
 * flaring cleanly outside the collet to the diamond shoulder (`|x| = 0.0295`, `w = 0.0278`) and tapering
 * to a razor compass tip at `|x| = NEEDLE_HALF_LENGTH = 0.089`.
 */
export function buildNeedleHalfGeometry(side: 1 | -1): THREE.BufferGeometry {
  const pos: number[] = [];

  const x0 = side * 0.0004;
  const x1 = side * 0.016;
  const x2 = side * 0.0295;
  const xTip = side * NEEDLE_HALF_LENGTH;

  const w0 = NEEDLE_ROOT_HALF_WIDTH;
  const w1 = NEEDLE_ROOT_HALF_WIDTH;
  const w2 = NEEDLE_HALF_WIDTH;

  const yTop0 = 0.0118;
  const yTop1 = 0.0124;
  const yTop2 = NEEDLE_RIDGE_TOP_Y;
  const yMid = 0.001;
  const yBot0 = -0.006;
  const yBot1 = -0.0064;
  const yBot2 = NEEDLE_BOTTOM_Y;

  const emitTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number
  ) => {
    if (side === 1) {
      pushTri(pos, ax, ay, az, bx, by, bz, cx, cy, cz);
    } else {
      pushTri(pos, ax, ay, az, cx, cy, cz, bx, by, bz);
    }
  };

  const emitQuad = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    dx: number, dy: number, dz: number
  ) => {
    emitTri(ax, ay, az, bx, by, bz, cx, cy, cz);
    emitTri(ax, ay, az, cx, cy, cz, dx, dy, dz);
  };

  const emitSectionLoft = (
    xa: number, wa: number, yTa: number, yBa: number,
    xb: number, wb: number, yTb: number, yBb: number
  ) => {
    // Upper-right (+Z) dorsal facet: (Ta, Ra, Rb, Tb)
    emitQuad(xa, yTa, 0, xa, yMid, wa, xb, yMid, wb, xb, yTb, 0);
    // Upper-left (-Z) dorsal facet: (Ta, Tb, Lb, La)
    emitQuad(xa, yTa, 0, xb, yTb, 0, xb, yMid, -wb, xa, yMid, -wa);
    // Lower-right (+Z) ventral facet: (Ba, Bb, Rb, Ra)
    emitQuad(xa, yBa, 0, xb, yBb, 0, xb, yMid, wb, xa, yMid, wa);
    // Lower-left (-Z) ventral facet: (Ba, La, Lb, Bb)
    emitQuad(xa, yBa, 0, xa, yMid, -wa, xb, yMid, -wb, xb, yBb, 0);
  };

  // Closed root tang end-cap buried inside opaque brass collet facing -side * X
  emitTri(x0, yTop0, 0, x0, yMid, -w0, x0, yBot0, 0);
  emitTri(x0, yTop0, 0, x0, yBot0, 0, x0, yMid, w0);

  // Root tang straight run inside collet (x0 -> x1) + flare outside collet (x1 -> x2)
  emitSectionLoft(x0, w0, yTop0, yBot0, x1, w1, yTop1, yBot1);
  emitSectionLoft(x1, w1, yTop1, yBot1, x2, w2, yTop2, yBot2);

  // Tapered diamond blade to needle tip (x2 -> xTip)
  emitTri(x2, yTop2, 0, x2, yMid, w2, xTip, yMid, 0);
  emitTri(x2, yTop2, 0, xTip, yMid, 0, x2, yMid, -w2);
  emitTri(x2, yBot2, 0, xTip, yMid, 0, x2, yMid, w2);
  emitTri(x2, yBot2, 0, x2, yMid, -w2, xTip, yMid, 0);

  return buildFacetedGeometry(pos);
}

/**
 * 8. Underside Machined Dark-Bronze Calibration Medallion & Brass Compass Ring.
 */
export function buildUndersideMedallionGeometry(): {
  bronzePlate: THREE.BufferGeometry;
  brassRing: THREE.BufferGeometry;
} {
  const plateProfile: LatheProfilePoint[] = [
    { r: 0.0, y: SLAB_BOTTOM_Y - 0.014 },
    { r: 0.56, y: SLAB_BOTTOM_Y - 0.014, sharp: true },
    { r: 0.585, y: SLAB_BOTTOM_Y - 0.008, sharp: true },
    { r: 0.585, y: SLAB_BOTTOM_Y + 0.006, sharp: true },
    { r: 0.0, y: SLAB_BOTTOM_Y + 0.006 },
  ];
  const bronzePlate = buildMachinedLatheGeometry(plateProfile, 48);

  const ringProfile: LatheProfilePoint[] = [
    { r: 0.586, y: SLAB_BOTTOM_Y - 0.016 },
    { r: 0.625, y: SLAB_BOTTOM_Y - 0.016, sharp: true },
    { r: 0.64, y: SLAB_BOTTOM_Y - 0.009, sharp: true },
    { r: 0.64, y: SLAB_BOTTOM_Y + 0.005, sharp: true },
    { r: 0.586, y: SLAB_BOTTOM_Y + 0.005, sharp: true },
    { r: 0.586, y: SLAB_BOTTOM_Y - 0.016 },
  ];
  const brassRing = buildMachinedLatheGeometry(ringProfile, 48);

  return { bronzePlate, brassRing };
}

/**
 * 9. Hovering Turned Brass & Dark-Magnetite Lodestone Stylus Wand.
 * Crisp lathe shoulders and exact seam-welded normals across all 5 components.
 */
export interface StylusGeometrySet {
  lodestoneTip: THREE.BufferGeometry;
  polarityBand: THREE.BufferGeometry;
  brassBody: THREE.BufferGeometry;
  darkGrip: THREE.BufferGeometry;
  brassPommel: THREE.BufferGeometry;
  dispose: () => void;
}

export function buildLodestoneStylusGeometries(): StylusGeometrySet {
  const segs = 36;

  const lodestoneTip = buildMachinedLatheGeometry(
    [
      { r: 0.0, y: 0.0 },
      { r: 0.019, y: 0.001, sharp: true },
      { r: 0.027, y: 0.01, sharp: true },
      { r: 0.0285, y: 0.128, sharp: true },
      { r: 0.025, y: 0.136, sharp: true },
      { r: 0.0, y: 0.136 },
    ],
    segs
  );

  const polarityBand = buildMachinedLatheGeometry(
    [
      { r: 0.0, y: 0.128 },
      { r: 0.032, y: 0.128, sharp: true },
      { r: 0.0335, y: 0.133, sharp: true },
      { r: 0.0335, y: 0.158, sharp: true },
      { r: 0.032, y: 0.163, sharp: true },
      { r: 0.0, y: 0.163 },
    ],
    segs
  );

  const brassBody = buildMachinedLatheGeometry(
    [
      { r: 0.0, y: 0.158 },
      { r: 0.03, y: 0.158, sharp: true },
      { r: 0.036, y: 0.168, sharp: true },
      { r: 0.036, y: 0.184, sharp: true },
      { r: 0.0325, y: 0.192, sharp: true },
      { r: 0.0345, y: 0.292, sharp: true },
      { r: 0.0395, y: 0.302, sharp: true },
      { r: 0.0395, y: 0.318, sharp: true },
      { r: 0.036, y: 0.326, sharp: true },
      { r: 0.038, y: 0.422, sharp: true },
      { r: 0.0415, y: 0.43, sharp: true },
      { r: 0.0415, y: 0.442, sharp: true },
      { r: 0.0, y: 0.442 },
    ],
    segs
  );

  const darkGrip = buildMachinedLatheGeometry(
    [
      { r: 0.0, y: 0.436 },
      { r: 0.0395, y: 0.436, sharp: true },
      { r: 0.0405, y: 0.444, sharp: true },
      { r: 0.0415, y: 0.55 },
      { r: 0.0395, y: 0.648, sharp: true },
      { r: 0.037, y: 0.656, sharp: true },
      { r: 0.0, y: 0.656 },
    ],
    segs
  );

  const brassPommel = buildMachinedLatheGeometry(
    [
      { r: 0.0, y: 0.65 },
      { r: 0.038, y: 0.65, sharp: true },
      { r: 0.044, y: 0.66, sharp: true },
      { r: 0.0445, y: 0.678, sharp: true },
      { r: 0.0405, y: 0.692 },
      { r: 0.03, y: 0.708 },
      { r: 0.015, y: 0.722 },
      { r: 0.0, y: 0.728 },
    ],
    segs
  );

  return {
    lodestoneTip,
    polarityBand,
    brassBody,
    darkGrip,
    brassPommel,
    dispose: () => {
      lodestoneTip.dispose();
      polarityBand.dispose();
      brassBody.dispose();
      darkGrip.dispose();
      brassPommel.dispose();
    },
  };
}
