import * as THREE from 'three/webgpu';
import { evalKubelkaMunkCpu, MINERAL_PALETTE, type PigmentKey } from '../../core/palette';

/**
 * Day 30 — Dissolve:
 * Pure TypeScript physical simulation for effervescent mineral-pigment cubes dissolving
 * inside a suspended thick-walled borosilicate laboratory beaker.
 *
 * Physical Systems Coupled Here (Zero Per-Frame Heap Allocations):
 *  1. Curvature-Weighted Crystal Dissolution & Exact Volume-Conserving Corner Rounding
 *     (Gibbs-Thomson / Ostwald-Freundlich corner exposure + 3D etching pits + buoyant wafer sliver).
 *  2. Exact Solute Mass Conservation (`totalSolidMass + bathSoluteMass === totalInjectedMass`)
 *     with per-pigment Beer-Lambert optical extinction & reflectance mixing across up to 4 cubes.
 *  3. Rankine/Lamb-Oseen Vortex Swirl Field (`omega(r)`), Secondary Ekman Circulation,
 *     and Slender Borosilicate Glass Stirring Rod Coupling.
 *  4. 2D Circular Gravity-Capillary Free-Surface Wave PDE (`48x48` HalfFloat DataTexture)
 *     driven by cube entry splashes, stirring rod wakes, and popping effervescent bubbles.
 *  5. 2,000-Instance Rising Effervescent Silver Micro-Bubble Pool nucleating directly off
 *     the live eroded facets of submerged dissolving crystals.
 */

// ---------------------------------------------------------------------------
// Shared Physical Apparatus Constants (Griffin Low-Form Laboratory Beaker)
// ---------------------------------------------------------------------------
export const BEAKER_OUTER_RADIUS = 0.78;
export const BEAKER_WALL_THICKNESS = 0.042;
export const BEAKER_INNER_RADIUS = BEAKER_OUTER_RADIUS - BEAKER_WALL_THICKNESS; // 0.738
export const BEAKER_BOTTOM_OUTER_Y = -0.793;
export const BEAKER_BASE_THICKNESS = 0.068;
export const BEAKER_INNER_FLOOR_Y = BEAKER_BOTTOM_OUTER_Y + BEAKER_BASE_THICKNESS; // -0.725
export const BEAKER_TOP_Y = 0.90;

export const WATER_FILL_FRACTION = 0.78;
export const WATER_REST_Y =
  BEAKER_INNER_FLOOR_Y + (BEAKER_TOP_Y - BEAKER_INNER_FLOOR_Y) * WATER_FILL_FRACTION; // +0.5425
export const WATER_RADIUS = BEAKER_INNER_RADIUS - 0.004; // 0.734

export const CUBE_INITIAL_HALF = 0.138;
export const CUBE_UNIT_MASS = 1.0;
export const MAX_ACTIVE_CUBES = 4;
export const MAX_SWIRL_OMEGA = 10.5;

export const BUBBLE_COUNT = 2400;
export const CRUMB_COUNT = 384;
export const MAX_CRUMB_EMITTERS = 8;
export const WAVE_RES = 48;
const WAVE_CELLS = WAVE_RES * WAVE_RES;

export const DISSOLVE_PIGMENT_CYCLE: readonly PigmentKey[] = [
  'celadonGlauconite',
  'realgarAmber',
  'azuritePrussian',
  'cinnabarVermilion',
  'yellowOchre',
] as const;

const SQRT2 = Math.SQRT2;
const SQRT3 = Math.sqrt(3);
const FILLET_FRAC_INITIAL = 0.055;
const FILLET_FRAC_FINAL = 0.96;

/** Exact rounded-cube dimensionless volume coefficient V / H^3 as a function of fillet fraction f_c. */
function roundedBoxVolumeCoeff(fc: number): number {
  const omf = 1.0 - fc;
  return (
    8.0 * omf * omf * omf +
    24.0 * omf * omf * fc +
    6.0 * Math.PI * omf * fc * fc +
    (4.0 / 3.0) * Math.PI * fc * fc * fc
  );
}

const PHI_INITIAL = roundedBoxVolumeCoeff(FILLET_FRAC_INITIAL);

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstepCpu(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// Deterministic hash & 3D irrational-angle FBM (matching TSL shader contract; zero star harmonics)
function fractCpu(x: number): number {
  return x - Math.floor(x);
}

function hash31Cpu(x: number, y: number, z: number): number {
  let px = fractCpu(x * 0.1031 + 1.0);
  let py = fractCpu(y * 0.103 + 1.0);
  let pz = fractCpu(z * 0.0973 + 1.0);
  const d = px * (py + 33.33) + py * (pz + 33.33) + pz * (px + 33.33);
  px += d;
  py += d;
  pz += d;
  return fractCpu((px + py) * pz);
}

function valueNoise3DCpu(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);
  const uz = fz * fz * (3.0 - 2.0 * fz);

  const n000 = hash31Cpu(ix, iy, iz);
  const n100 = hash31Cpu(ix + 1, iy, iz);
  const n010 = hash31Cpu(ix, iy + 1, iz);
  const n110 = hash31Cpu(ix + 1, iy + 1, iz);
  const n001 = hash31Cpu(ix, iy, iz + 1);
  const n101 = hash31Cpu(ix + 1, iy, iz + 1);
  const n011 = hash31Cpu(ix, iy + 1, iz + 1);
  const n111 = hash31Cpu(ix + 1, iy + 1, iz + 1);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;

  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  return nxy0 + (nxy1 - nxy0) * uz;
}

export function mineralPittingFbmCpu(x: number, y: number, z: number): number {
  const c = 0.80901699;
  const s = 0.58778525;
  const v0 = valueNoise3DCpu(x, y, z);
  const x1 = (x * c - z * s) * 2.03;
  const y1 = (y * c + x * s) * 2.03;
  const z1 = (z * c + y * s) * 2.03;
  const v1 = valueNoise3DCpu(x1, y1, z1);
  const x2 = (y1 * c - x1 * s) * 2.07;
  const y2 = (z1 * c + y1 * s) * 2.07;
  const z2 = (x1 * c + z1 * s) * 2.07;
  const v2 = valueNoise3DCpu(x2, y2, z2);
  return v0 * 0.57 + v1 * 0.29 + v2 * 0.14;
}

// ---------------------------------------------------------------------------
// Curvature-Weighted Crystal Erosion Model (Shared Analytically with TSL)
// ---------------------------------------------------------------------------
export interface CrystalErosionMetrics {
  mass: number;
  progress: number;
  halfExtent: number;
  coreHalf: number;
  filletRadius: number;
  filletFraction: number;
  scaleY: number;
  scaleXZ: number;
  pitAmp: number;
  /** Surface radius at flat face center (1, 0, 0) */
  faceRadius: number;
  /** Surface radius at edge midpoint (1, 1, 0) */
  edgeRadius: number;
  /** Surface radius at sharp corner (1, 1, 1) */
  cornerRadius: number;
  /** Absolute inward erosion at flat face center since m = 1 */
  faceErosion: number;
  /** Absolute inward erosion at corner since m = 1 */
  cornerErosion: number;
  /** Fractional erosion [0..1] at flat face center */
  faceErosionFraction: number;
  /** Fractional erosion [0..1] at corner (strictly > faceErosionFraction for all 0 < m < 1) */
  cornerErosionFraction: number;
  /** Ratio cornerRadius / faceRadius (drops strictly from ~1.692 toward ~1.02) */
  cornerToFaceRatio: number;
}

const INITIAL_FACE_RADIUS = CUBE_INITIAL_HALF;
const INITIAL_CORNER_RADIUS =
  CUBE_INITIAL_HALF * (SQRT3 * (1.0 - FILLET_FRAC_INITIAL) + FILLET_FRAC_INITIAL);

export function evalCrystalErosionMetrics(massInput: number): CrystalErosionMetrics {
  const mass = clamp(massInput, 0.0, 1.0);
  const progress = 1.0 - mass;

  if (mass <= 1e-6) {
    return {
      mass: 0,
      progress: 1,
      halfExtent: 0,
      coreHalf: 0,
      filletRadius: 0,
      filletFraction: FILLET_FRAC_FINAL,
      scaleY: 0.68,
      scaleXZ: 1.0 / Math.sqrt(0.68),
      pitAmp: 0,
      faceRadius: 0,
      edgeRadius: 0,
      cornerRadius: 0,
      faceErosion: INITIAL_FACE_RADIUS,
      cornerErosion: INITIAL_CORNER_RADIUS,
      faceErosionFraction: 1,
      cornerErosionFraction: 1,
      cornerToFaceRatio: 1,
    };
  }

  // Corners have maximum local Sherwood boundary-layer exposure -> round smoothly early in dissolution
  const roundRamp = 1.0 - Math.pow(Math.max(0.0, 1.0 - progress), 1.85);
  const filletFraction =
    FILLET_FRAC_INITIAL + (FILLET_FRAC_FINAL - FILLET_FRAC_INITIAL) * roundRamp;
  const phi = roundedBoxVolumeCoeff(filletFraction);

  // Exact volume-conserving half-extent H(m) so geometric volume tracks remaining crystal mass
  const halfExtent = CUBE_INITIAL_HALF * Math.cbrt((mass * PHI_INITIAL) / phi);
  const filletRadius = halfExtent * filletFraction;
  const coreHalf = halfExtent - filletRadius;

  // Late-stage gentle buoyant mineral-tablet flattening (strictly volume-preserving: scaleXZ^2 * scaleY == 1)
  const sliverT = smoothstepCpu(0.56, 0.98, progress);
  const scaleY = 1.0 - 0.34 * sliverT;
  const scaleXZ = 1.0 / Math.sqrt(scaleY);

  // Smooth convective dissolution relief envelope (gentle natural mineral porosity, zero walnut-lump craters)
  const pitEnv = Math.sin(Math.PI * clamp(progress / 0.98, 0.0, 1.0));
  const pitAmp = 0.092 * pitEnv * halfExtent;

  // Radial extents before anisotropic sliver flattening (for clean isotropic corner-vs-face measure)
  const faceRadius = halfExtent;
  const edgeRadius = SQRT2 * coreHalf + filletRadius;
  const cornerRadius = SQRT3 * coreHalf + filletRadius;

  const faceErosion = INITIAL_FACE_RADIUS - faceRadius;
  const cornerErosion = INITIAL_CORNER_RADIUS - cornerRadius;
  const faceErosionFraction = faceErosion / INITIAL_FACE_RADIUS;
  const cornerErosionFraction = cornerErosion / INITIAL_CORNER_RADIUS;

  return {
    mass,
    progress,
    halfExtent,
    coreHalf,
    filletRadius,
    filletFraction,
    scaleY,
    scaleXZ,
    pitAmp,
    faceRadius,
    edgeRadius,
    cornerRadius,
    faceErosion,
    cornerErosion,
    faceErosionFraction,
    cornerErosionFraction,
    cornerToFaceRatio: cornerRadius / Math.max(1e-6, faceRadius),
  };
}

// Module-scope scratch vectors exclusively for zero-GC crystal manifold & tetrahedral normal math
const _morphP1 = new THREE.Vector3();
const _morphP2 = new THREE.Vector3();
const _morphP3 = new THREE.Vector3();
const _morphP4 = new THREE.Vector3();
const _morphD1 = new THREE.Vector3();
const _morphD2 = new THREE.Vector3();
const _morphNr = new THREE.Vector3();
const _morphRef = new THREE.Vector3();
const _morphT1 = new THREE.Vector3();
const _morphT2 = new THREE.Vector3();

/**
 * Evaluates local erosion activity [0..1] on a unit-cube surface point `(ux, uy, uz) in [-1, 1]^3`
 * for a given dissolution progress [0..1] and crystal seed. Peaks strongly at actively spalling
 * corners/edges, steep karst pit rims, and underside convective scrub zones.
 */
export function evalCrystalPitActivity(
  ux: number,
  uy: number,
  uz: number,
  progressInput: number,
  seed: number
): number {
  const progress = clamp(progressInput, 0.0, 1.0);
  const uLen = Math.hypot(ux, uy, uz);
  const curvExp = clamp((uLen - 1.0) / (SQRT3 - 1.0), 0.0, 1.0);
  const edgeCornerMask = smoothstepCpu(0.22, 0.92, curvExp);

  const shiftAx = seed * 4.7;
  const shiftAy = seed * 2.3;
  const shiftAz = seed * 6.1;
  const shiftBx = seed * 7.9 + 11.3;
  const shiftBy = seed * 3.7 - 5.1;
  const shiftBz = seed * 5.3 + 8.7;
  const shiftCx = seed * 2.9 - 4.2;
  const shiftCy = seed * 6.7 + 9.4;
  const shiftCz = seed * 8.1 - 3.6;

  // (a) Early-to-mid corner & edge stepped spall bites (progress 0.04..0.55)
  const spallEnv =
    smoothstepCpu(0.03, 0.14, progress) * (1.0 - 0.58 * smoothstepCpu(0.46, 0.88, progress));
  const spallFbm = mineralPittingFbmCpu(
    ux * 2.15 + shiftAx,
    uy * 2.15 + shiftAy,
    uz * 2.15 + shiftAz
  );
  const rawBite = smoothstepCpu(0.35, 0.71, spallFbm);
  const s3 = rawBite * 3.0;
  const s3Floor = Math.floor(s3);
  const steppedBite = (s3Floor + smoothstepCpu(0.16, 0.84, s3 - s3Floor)) / 3.0;

  // (b) Discrete sharp-rimmed crystalline etch pits (keeps ~70% of each face smooth water-glossed planes)
  const pitEnv =
    smoothstepCpu(0.05, 0.18, progress) * (1.0 - 0.50 * smoothstepCpu(0.82, 0.98, progress));
  const fMacro = mineralPittingFbmCpu(
    ux * 3.15 + shiftBx,
    uy * 3.15 + shiftBy,
    uz * 3.15 + shiftBz
  );
  const pitThresh = 0.585 - 0.085 * smoothstepCpu(0.08, 0.72, progress);
  const eMacro = clamp((fMacro - pitThresh) / 0.20, 0.0, 1.0);
  const sMacro = smoothstepCpu(0.0, 1.0, eMacro);
  const omMacro = 1.0 - sMacro;
  const craterMacro = 1.0 - omMacro * omMacro * Math.sqrt(Math.max(1e-5, omMacro));
  const rimLip =
    smoothstepCpu(pitThresh - 0.065, pitThresh - 0.012, fMacro) *
    (1.0 - smoothstepCpu(pitThresh - 0.012, pitThresh + 0.036, fMacro));

  const fMid = valueNoise3DCpu(ux * 6.4 + shiftCx, uy * 6.4 + shiftCy, uz * 6.4 + shiftCz);
  const eMid = clamp((fMid - 0.63) / 0.24, 0.0, 1.0);
  const sMid = smoothstepCpu(0.0, 1.0, eMid);
  const omMid = 1.0 - sMid;
  const craterMid = 1.0 - omMid * omMid;

  // (c) Underside convective scrub bias (always edge0 < edge1 for WGSL parity)
  const underAct = (1.0 - smoothstepCpu(-0.85, 0.15, uy)) * 0.14;

  const cornerSpallAct = edgeCornerMask * (0.50 + 0.50 * steppedBite) * (0.48 + 0.52 * spallEnv);
  const pitRimAct = (0.72 * rimLip + 0.64 * craterMacro + 0.34 * craterMid) * (0.26 + 0.74 * pitEnv);

  return clamp(cornerSpallAct * 0.68 + pitRimAct * 0.48 + underAct + curvExp * 0.18, 0.0, 1.0);
}

/**
 * Evaluates the exact 3-scale watertight 3D crystal local position (in exact analytical
 * lockstep with `evalCrystalMorphPack` in `dissolveMaterials.ts`).
 * Models crystallographic hopper face bowls, discrete sharp-rimmed etch pits, and stepped cleavage
 * corner/edge spall bites while preserving ~70% smooth water-glossed crystal planes.
 */
function evalCrystalMorphPointCpu(
  ux: number,
  uy: number,
  uz: number,
  m: CrystalErosionMetrics,
  seed: number,
  outPos: THREE.Vector3
): THREE.Vector3 {
  const halfExtent = m.halfExtent;
  const coreHalf = m.coreHalf;
  const filletRadius = m.filletRadius;
  const progress = m.progress;

  const px = ux * halfExtent;
  const py = uy * halfExtent;
  const pz = uz * halfExtent;

  const qx = clamp(px, -coreHalf, coreHalf);
  const qy = clamp(py, -coreHalf, coreHalf);
  const qz = clamp(pz, -coreHalf, coreHalf);

  const dx = px - qx;
  const dy = py - qy;
  const dz = pz - qz;
  const dLen = Math.hypot(dx, dy, dz);

  let rx = px;
  let ry = py;
  let rz = pz;
  if (dLen > 1e-5) {
    const inv = filletRadius / dLen;
    rx = qx + dx * inv;
    ry = qy + dy * inv;
    rz = qz + dz * inv;
  }

  const baseR = Math.hypot(rx, ry, rz);
  const invBaseR = 1.0 / Math.max(baseR, 1e-6);
  const dirX = rx * invBaseR;
  const dirY = ry * invBaseR;
  const dirZ = rz * invBaseR;

  const uLen = Math.hypot(ux, uy, uz);
  const curvExp = clamp((uLen - 1.0) / (SQRT3 - 1.0), 0.0, 1.0);
  const edgeCornerMask = smoothstepCpu(0.22, 0.92, curvExp);

  const shiftAx = seed * 4.7;
  const shiftAy = seed * 2.3;
  const shiftAz = seed * 6.1;
  const shiftBx = seed * 7.9 + 11.3;
  const shiftBy = seed * 3.7 - 5.1;
  const shiftBz = seed * 5.3 + 8.7;
  const shiftCx = seed * 2.9 - 4.2;
  const shiftCy = seed * 6.7 + 9.4;
  const shiftCz = seed * 8.1 - 3.6;

  // (a) Smooth asymmetric convective corner & edge softening (progress 0.04..0.70, zero harsh stair steps)
  const spallEnv =
    smoothstepCpu(0.03, 0.18, progress) * (1.0 - 0.58 * smoothstepCpu(0.50, 0.92, progress));
  const spallFbm = mineralPittingFbmCpu(
    ux * 1.85 + shiftAx,
    uy * 1.85 + shiftAy,
    uz * 1.85 + shiftAz
  );
  const smoothBite = smoothstepCpu(0.28, 0.76, spallFbm);
  const spallDepth = halfExtent * 0.085 * spallEnv * edgeCornerMask * (0.35 + 0.65 * smoothBite);

  // (b) Smooth crystallographic hopper face concavity + delicate flow-washed dissolution dimples
  const pitEnv =
    smoothstepCpu(0.05, 0.22, progress) * (1.0 - 0.52 * smoothstepCpu(0.80, 0.98, progress));
  const facePitGate =
    smoothstepCpu(0.06, 0.26, progress) +
    (1.0 - smoothstepCpu(0.06, 0.26, progress)) * smoothstepCpu(0.15, 0.65, curvExp);
  const fMacro = mineralPittingFbmCpu(
    ux * 2.35 + shiftBx,
    uy * 2.35 + shiftBy,
    uz * 2.35 + shiftBz
  );
  const pitThresh = 0.50 - 0.06 * smoothstepCpu(0.08, 0.72, progress);
  const eMacro = clamp((fMacro - pitThresh) / 0.34, 0.0, 1.0);
  const craterMacro = smoothstepCpu(0.0, 1.0, eMacro);

  const fMid = valueNoise3DCpu(ux * 4.4 + shiftCx, uy * 4.4 + shiftCy, uz * 4.4 + shiftCz);
  const eMid = clamp((fMid - 0.54) / 0.34, 0.0, 1.0);
  const craterMid = smoothstepCpu(0.0, 1.0, eMid);

  // Smooth central hopper bowl on each crystal face (hydrodynamic boundary-layer thinning toward edges)
  const faceCenterMask = 1.0 - smoothstepCpu(0.06, 0.62, curvExp);
  const hopperBowl = faceCenterMask * pitEnv * 0.052 * (0.76 + 0.24 * spallFbm);

  const pitCurvWeight = 0.74 + 0.26 * curvExp;
  const pitCarve =
    halfExtent *
    (hopperBowl +
      pitEnv *
        facePitGate *
        pitCurvWeight *
        (0.074 * craterMacro + 0.022 * craterMid));

  // (c) Gentle underside convective boundary-layer wash (zero sawtooth terrace wrinkles)
  const underBias =
    (1.0 - smoothstepCpu(-0.85, 0.20, uy)) *
    smoothstepCpu(0.08, 0.36, progress) *
    0.032 *
    (0.65 + 0.35 * fMacro);
  const cleavageDepth = halfExtent * underBias;

  // Strict radial star-shaped floor guarantees zero self-intersection and minRadius > 0.36 * halfExtent
  const totalCarve = spallDepth + pitCarve + cleavageDepth;
  const minSafeR = halfExtent * 0.38;
  const finalR = Math.max(minSafeR, baseR - totalCarve);

  outPos.set(
    dirX * finalR * m.scaleXZ,
    dirY * finalR * m.scaleY,
    dirZ * finalR * m.scaleXZ
  );
  return outPos;
}

/**
 * Evaluates a deformed 3D crystal surface point & exact 4-tap tetrahedral geometric outward normal
 * for a unit-cube vertex `(ux, uy, uz) in [-1, 1]^3`, matching the exact TSL GPU vertex morph.
 */
export function evalCrystalSurfacePoint(
  ux: number,
  uy: number,
  uz: number,
  mass: number,
  seed: number,
  outPos: THREE.Vector3,
  outNormal?: THREE.Vector3
): THREE.Vector3 {
  const m = evalCrystalErosionMetrics(mass);
  if (m.halfExtent <= 1e-6) {
    outPos.set(0, 0, 0);
    if (outNormal) outNormal.set(0, 1, 0);
    return outPos;
  }

  evalCrystalMorphPointCpu(ux, uy, uz, m, seed, outPos);

  if (outNormal) {
    // 4-tap tetrahedral finite differences projected onto unit cube surface (matches TSL evalCrystalNormalView)
    const eps = 0.022;
    const sampleProj = (vx: number, vy: number, vz: number, target: THREE.Vector3) => {
      const mAbs = Math.max(Math.abs(vx), Math.abs(vy), Math.abs(vz), 1e-6);
      evalCrystalMorphPointCpu(vx / mAbs, vy / mAbs, vz / mAbs, m, seed, target);
    };

    sampleProj(ux + eps, uy - eps, uz - eps, _morphP1);
    sampleProj(ux - eps, uy - eps, uz + eps, _morphP2);
    sampleProj(ux - eps, uy + eps, uz - eps, _morphP3);
    sampleProj(ux + eps, uy + eps, uz + eps, _morphP4);

    _morphNr.set(ux, uy, uz).normalize();
    if (Math.abs(_morphNr.y) < 0.9) {
      _morphRef.set(0, 1, 0);
    } else {
      _morphRef.set(1, 0, 0);
    }
    _morphT1.crossVectors(_morphRef, _morphNr).normalize();
    _morphT2.crossVectors(_morphNr, _morphT1);

    const w11 = _morphT1.x - _morphT1.y - _morphT1.z;
    const w21 = -_morphT1.x - _morphT1.y + _morphT1.z;
    const w31 = -_morphT1.x + _morphT1.y - _morphT1.z;
    const w41 = _morphT1.x + _morphT1.y + _morphT1.z;

    const w12 = _morphT2.x - _morphT2.y - _morphT2.z;
    const w22 = -_morphT2.x - _morphT2.y + _morphT2.z;
    const w32 = -_morphT2.x + _morphT2.y - _morphT2.z;
    const w42 = _morphT2.x + _morphT2.y + _morphT2.z;

    _morphD1
      .set(0, 0, 0)
      .addScaledVector(_morphP1, w11)
      .addScaledVector(_morphP2, w21)
      .addScaledVector(_morphP3, w31)
      .addScaledVector(_morphP4, w41);
    _morphD2
      .set(0, 0, 0)
      .addScaledVector(_morphP1, w12)
      .addScaledVector(_morphP2, w22)
      .addScaledVector(_morphP3, w32)
      .addScaledVector(_morphP4, w42);

    outNormal.crossVectors(_morphD1, _morphD2);
    if (outNormal.lengthSq() > 1e-12) {
      outNormal.normalize();
    } else {
      outNormal.copy(_morphNr);
    }
  }

  return outPos;
}

// ---------------------------------------------------------------------------
// Data Interfaces
// ---------------------------------------------------------------------------
export interface DissolvingCubeState {
  id: number;
  slotIndex: number;
  active: boolean;
  pigmentIndex: number;
  pigmentKey: PigmentKey;
  seed: number;
  initialMass: number;
  mass: number;
  dissolvedMass: number;
  submerged: boolean;
  /** Smooth 0..1 submergence fraction (0 in dry air above meniscus -> 1 fully below meniscus) */
  submergeFraction: number;
  /** Live meniscus Y height right above/around this crystal */
  localSurfY: number;
  splashTriggered: boolean;
  submergedSec: number;
  ageSec: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  quat: THREE.Quaternion;
  angVel: THREE.Vector3;
  buoyantLift: number;
  lastDissolveRate: number;
}

export interface StirringRodState {
  active: boolean;
  /** Smooth immersion blend [0 = lifted above rim, 1 = dipped inside water column] */
  dip: number;
  x: number;
  z: number;
  vx: number;
  vz: number;
  tiltX: number;
  tiltZ: number;
}

export interface Day30TelemetryState {
  activeCubeCount: number;
  totalDissolvedCount: number;
  meanCubeMass: number;
  activeBubbles: number;
  surfaceBubbles: number;
  adheredBubbles?: number;
  activeCrumbs: number;
  swirlAngularVel: number;
  bathConcentration: number;
}

// Module-scope scratch math objects (strictly zero per-frame allocations)
const _tmpQuat = new THREE.Quaternion();
const _tmpAxis = new THREE.Vector3();
const _tmpLocalPt = new THREE.Vector3();
const _tmpLocalNorm = new THREE.Vector3();
const _tmpWorldPt = new THREE.Vector3();
const _tmpWorldNorm = new THREE.Vector3();
const _tmpUp = new THREE.Vector3(0, 1, 0);
const _tmpBodyAxis = new THREE.Vector3();

// ---------------------------------------------------------------------------
// Main Pure Physical Dissolution, Swirl, Wave & Bubble Simulation Class
// ---------------------------------------------------------------------------
export class BeakerDissolveSim {
  readonly cubes: DissolvingCubeState[] = [];
  readonly rod: StirringRodState = {
    active: false,
    dip: 0,
    x: 0.24,
    z: 0.14,
    vx: 0,
    vz: 0,
    tiltX: 0.18,
    tiltZ: -0.14,
  };

  // Exact solute mass conservation ledger + 3-zone vertical stratification
  totalInjectedMass = 0;
  bathSoluteMass = 0;
  bathBottomConc = 0;
  bathMidConc = 0;
  bathTopConc = 0;
  totalDissolvedCount = 0;
  readonly pigmentSoluteMass = new Float64Array(DISSOLVE_PIGMENT_CYCLE.length);
  readonly bathExtinctionRgb = new THREE.Vector3(0.08, 0.06, 0.05);
  readonly bathTintRgb = new THREE.Vector3(0.76, 0.84, 0.86);
  readonly bathScatterRgb = new THREE.Vector3(0.12, 0.16, 0.17);
  readonly bathKM_K = new THREE.Vector3(0.02, 0.02, 0.02);
  readonly bathKM_S = new THREE.Vector3(0.05, 0.05, 0.05);

  // Hydrodynamic vortex, off-center vortex core, confined dipole slosh & secondary Ekman circulation
  swirlAngularVel = 0;
  vortexCenterX = 0;
  vortexCenterZ = 0;
  sloshVx = 0;
  sloshVz = 0;
  ekmanStrength = 0;
  simTime = 0;

  // 2D Circular Gravity-Capillary Free-Surface Wave PDE (`48x48` HalfFloat)
  readonly waveCurr = new Float32Array(WAVE_CELLS);
  readonly wavePrev = new Float32Array(WAVE_CELLS);
  readonly waveNext = new Float32Array(WAVE_CELLS);
  readonly waveInside = new Uint8Array(WAVE_CELLS);
  readonly waveTexData = new Uint16Array(WAVE_CELLS * 4);
  readonly waveTexture: THREE.DataTexture;

  // 3-State Effervescent Silver Micro-Bubble Pool (SoA, zero GC)
  // bubbleState: 0 = dead, 1 = rising/swirling column, 2 = meniscus-riding surface bubble, 3 = nucleating crystal-skin pearl
  readonly bubbleAlive = new Uint8Array(BUBBLE_COUNT);
  readonly bubbleState = new Uint8Array(BUBBLE_COUNT);
  readonly bubbleSurfTimer = new Float32Array(BUBBLE_COUNT);
  readonly bubbleVisualGrowth = new Float32Array(BUBBLE_COUNT);
  readonly bubbleLocalUx = new Float32Array(BUBBLE_COUNT);
  readonly bubbleLocalUy = new Float32Array(BUBBLE_COUNT);
  readonly bubbleLocalUz = new Float32Array(BUBBLE_COUNT);
  readonly bubblePosX = new Float32Array(BUBBLE_COUNT);
  readonly bubblePosY = new Float32Array(BUBBLE_COUNT);
  readonly bubblePosZ = new Float32Array(BUBBLE_COUNT);
  readonly bubbleVelX = new Float32Array(BUBBLE_COUNT);
  readonly bubbleVelY = new Float32Array(BUBBLE_COUNT);
  readonly bubbleVelZ = new Float32Array(BUBBLE_COUNT);
  readonly bubbleRadius = new Float32Array(BUBBLE_COUNT);
  readonly bubblePhase = new Float32Array(BUBBLE_COUNT);
  readonly bubbleCubeSlot = new Int8Array(BUBBLE_COUNT);
  activeBubbleCount = 0;
  surfaceBubbleCount = 0;
  adheredBubbleCount = 0;

  // Detaching Solid Mineral Crumb / Granule Pool (SoA, zero GC)
  readonly crumbAlive = new Uint8Array(CRUMB_COUNT);
  readonly crumbPosX = new Float32Array(CRUMB_COUNT);
  readonly crumbPosY = new Float32Array(CRUMB_COUNT);
  readonly crumbPosZ = new Float32Array(CRUMB_COUNT);
  readonly crumbVelX = new Float32Array(CRUMB_COUNT);
  readonly crumbVelY = new Float32Array(CRUMB_COUNT);
  readonly crumbVelZ = new Float32Array(CRUMB_COUNT);
  readonly crumbRotX = new Float32Array(CRUMB_COUNT);
  readonly crumbRotY = new Float32Array(CRUMB_COUNT);
  readonly crumbRotZ = new Float32Array(CRUMB_COUNT);
  readonly crumbSpin = new Float32Array(CRUMB_COUNT);
  readonly crumbScale = new Float32Array(CRUMB_COUNT);
  readonly crumbInitScale = new Float32Array(CRUMB_COUNT);
  readonly crumbLife = new Float32Array(CRUMB_COUNT);
  readonly crumbMaxLife = new Float32Array(CRUMB_COUNT);
  readonly crumbPigmentIndex = new Uint8Array(CRUMB_COUNT);
  activeCrumbCount = 0;

  // Coupled erosion telemetry (spall activity, fracture-pocket & floor-crumb bubble nucleation)
  crumbNucleatedBubbleCount = 0;
  floorCrumbBubbleCount = 0;
  lastSpallActivityMean = 0;
  private spallActivitySamples = 0;

  // Pre-allocated zero-GC scratch tables for top-K active crumb schlieren emitter selection
  private readonly _emitterIndices = new Int32Array(MAX_CRUMB_EMITTERS);
  private readonly _emitterScores = new Float32Array(MAX_CRUMB_EMITTERS);

  private nextCubeId = 1;
  private pigmentCursor = 0;
  private bubbleSpawnCursor = 0;
  private bubbleEmitAccum = 0;
  private rodBubbleAccum = 0;
  private crumbSpawnCursor = 0;
  private crumbEmitAccum = 0;
  private popRippleBudget = 0;
  private waveAmbientTimer = 0;
  private rngState = 1337911;

  constructor(seedStarter = true) {
    // Initialize circular beaker wave mask
    for (let iy = 0; iy < WAVE_RES; iy++) {
      const nz = ((iy + 0.5) / WAVE_RES) * 2.0 - 1.0;
      for (let ix = 0; ix < WAVE_RES; ix++) {
        const nx = ((ix + 0.5) / WAVE_RES) * 2.0 - 1.0;
        this.waveInside[iy * WAVE_RES + ix] = nx * nx + nz * nz < 0.965 ? 1 : 0;
      }
    }

    this.waveTexture = new THREE.DataTexture(
      this.waveTexData,
      WAVE_RES,
      WAVE_RES,
      THREE.RGBAFormat,
      THREE.HalfFloatType
    );
    this.waveTexture.minFilter = THREE.LinearFilter;
    this.waveTexture.magFilter = THREE.LinearFilter;
    this.waveTexture.wrapS = THREE.ClampToEdgeWrapping;
    this.waveTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.waveTexture.generateMipmaps = false;

    // Pre-allocate MAX_ACTIVE_CUBES fixed slots
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      this.cubes.push({
        id: 0,
        slotIndex: i,
        active: false,
        pigmentIndex: 0,
        pigmentKey: DISSOLVE_PIGMENT_CYCLE[0],
        seed: (i + 1) * 1.731,
        initialMass: CUBE_UNIT_MASS,
        mass: 0,
        dissolvedMass: 0,
        submerged: false,
        submergeFraction: 0,
        localSurfY: WATER_REST_Y,
        splashTriggered: false,
        submergedSec: 0,
        ageSec: 0,
        pos: new THREE.Vector3(0, BEAKER_INNER_FLOOR_Y + CUBE_INITIAL_HALF, 0),
        vel: new THREE.Vector3(),
        quat: new THREE.Quaternion(),
        angVel: new THREE.Vector3(),
        buoyantLift: 0,
        lastDissolveRate: 0,
      });
    }

    if (seedStarter) {
      this.seedStarterCrystal();
    } else {
      this.packWaveTexture();
    }
  }

  private nextRand(): number {
    // Deterministic Mulberry32 step (zero allocations)
    let t = (this.rngState += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /**
   * Flushes the beaker clean with clear water and drops one crisp starter mineral cube.
   */
  flushBeaker(dropStarter = true): void {
    this.totalInjectedMass = 0;
    this.bathSoluteMass = 0;
    this.bathBottomConc = 0;
    this.bathMidConc = 0;
    this.bathTopConc = 0;
    this.pigmentSoluteMass.fill(0);
    this.pigmentCursor = 0;
    this.swirlAngularVel = 0;
    this.vortexCenterX = 0;
    this.vortexCenterZ = 0;
    this.sloshVx = 0;
    this.sloshVz = 0;
    this.ekmanStrength = 0;
    this.waveCurr.fill(0);
    this.wavePrev.fill(0);
    this.waveNext.fill(0);
    this.bubbleAlive.fill(0);
    this.bubbleState.fill(0);
    this.bubbleSurfTimer.fill(0);
    this.bubbleVisualGrowth.fill(1);
    this.activeBubbleCount = 0;
    this.surfaceBubbleCount = 0;
    this.adheredBubbleCount = 0;
    this.bubbleEmitAccum = 0;
    this.rodBubbleAccum = 0;
    this.crumbAlive.fill(0);
    this.activeCrumbCount = 0;
    this.crumbEmitAccum = 0;
    this.crumbNucleatedBubbleCount = 0;
    this.floorCrumbBubbleCount = 0;
    this.lastSpallActivityMean = 0;
    this.spallActivitySamples = 0;

    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      const c = this.cubes[i];
      c.active = false;
      c.mass = 0;
      c.dissolvedMass = 0;
      c.submerged = false;
      c.submergeFraction = 0;
      c.localSurfY = WATER_REST_Y;
      c.splashTriggered = false;
      c.submergedSec = 0;
      c.lastDissolveRate = 0;
    }

    this.updateBathOptics();
    if (dropStarter) {
      this.seedStarterCrystal();
    } else {
      this.packWaveTexture();
    }
  }

  /**
   * Drops the hero boot crystal already plunging cleanly through the meniscus so Frame 1
   * showcases crisp bevels, splash ripples, rising micro-bubbles, and peeling solute ribbons.
   */
  seedStarterCrystal(): DissolvingCubeState {
    const slot = this.cubes[0];
    const pigIdx = this.pigmentCursor % DISSOLVE_PIGMENT_CYCLE.length;
    this.pigmentCursor = (this.pigmentCursor + 1) % DISSOLVE_PIGMENT_CYCLE.length;

    slot.id = this.nextCubeId++;
    slot.active = true;
    slot.pigmentIndex = pigIdx;
    slot.pigmentKey = DISSOLVE_PIGMENT_CYCLE[pigIdx];
    slot.seed = 2.417 + slot.id * 0.713;
    slot.initialMass = CUBE_UNIT_MASS;
    slot.mass = CUBE_UNIT_MASS;
    slot.dissolvedMass = 0;
    slot.submerged = true;
    slot.submergeFraction = 1.0;
    slot.localSurfY = WATER_REST_Y;
    slot.splashTriggered = true;
    slot.submergedSec = 0.65;
    slot.ageSec = 0.65;
    slot.pos.set(0.04, BEAKER_INNER_FLOOR_Y + CUBE_INITIAL_HALF + 0.24, 0.03);
    slot.vel.set(-0.04, -0.46, 0.03);
    slot.quat.setFromEuler(new THREE.Euler(0.24, 0.46, -0.18));
    slot.angVel.set(0.55, 0.42, -0.36);
    slot.buoyantLift = 0;
    slot.lastDissolveRate = 0.045;

    this.totalInjectedMass += CUBE_UNIT_MASS;
    // Live entry splash on the meniscus + gentle natural swirling convective motion
    this.injectSplash(0.04, 0.03, -0.032, 0.24);
    this.injectSplash(-0.06, -0.05, 0.012, 0.32);
    this.swirlAngularVel = 0.38;

    // Pre-seed effervescent micro-bubble stream & fine floor-settling mineral grains
    this.seedInitialBubbleColumn(slot, 320);
    this.seedInitialCrumbs(slot, 36);
    this.updateBathOptics();
    this.packWaveTexture();
    return slot;
  }

  /**
   * Drops a fresh crisp dry crystalline mineral cube into the beaker from just above the pouring rim.
   * Cycles cleanly through the 5 mineral pigments; up to 4 concurrent cubes can dissolve at once.
   */
  dropCube(worldX?: number, worldZ?: number, pigmentOverride?: PigmentKey): DissolvingCubeState | null {
    // Pick an inactive slot, or recycle the smallest nearly-gone cube if all 4 slots are full
    let slot: DissolvingCubeState | null = null;
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      if (!this.cubes[i].active) {
        slot = this.cubes[i];
        break;
      }
    }
    if (!slot) {
      let smallestIdx = 0;
      let minMass = Infinity;
      for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
        if (this.cubes[i].mass < minMass) {
          minMass = this.cubes[i].mass;
          smallestIdx = i;
        }
      }
      slot = this.cubes[smallestIdx];
      // Conserve exact mass of displaced tiny remnant by dissolving it cleanly into the bath
      if (slot.mass > 0) {
        this.bathSoluteMass += slot.mass;
        this.bathBottomConc += slot.mass * 0.5;
        this.bathMidConc += slot.mass * 0.35;
        this.bathTopConc += slot.mass * 0.15;
        this.pigmentSoluteMass[slot.pigmentIndex] += slot.mass;
        slot.dissolvedMass += slot.mass;
        slot.mass = 0;
        this.totalDissolvedCount++;
      }
    }

    let pigIdx: number;
    if (pigmentOverride !== undefined) {
      const found = DISSOLVE_PIGMENT_CYCLE.indexOf(pigmentOverride);
      pigIdx = found >= 0 ? found : this.pigmentCursor % DISSOLVE_PIGMENT_CYCLE.length;
    } else {
      pigIdx = this.pigmentCursor % DISSOLVE_PIGMENT_CYCLE.length;
      this.pigmentCursor = (this.pigmentCursor + 1) % DISSOLVE_PIGMENT_CYCLE.length;
    }

    const maxSpawnR = WATER_RADIUS * 0.56;
    let sx = worldX !== undefined ? worldX : (this.nextRand() - 0.5) * maxSpawnR * 1.4;
    let sz = worldZ !== undefined ? worldZ : (this.nextRand() - 0.5) * maxSpawnR * 1.4;
    const sr = Math.hypot(sx, sz);
    if (sr > maxSpawnR) {
      sx = (sx / sr) * maxSpawnR;
      sz = (sz / sr) * maxSpawnR;
    }

    slot.id = this.nextCubeId++;
    slot.active = true;
    slot.pigmentIndex = pigIdx;
    slot.pigmentKey = DISSOLVE_PIGMENT_CYCLE[pigIdx];
    slot.seed = 1.13 + slot.id * 1.6180339;
    slot.initialMass = CUBE_UNIT_MASS;
    slot.mass = CUBE_UNIT_MASS;
    slot.dissolvedMass = 0;
    slot.submerged = false;
    slot.submergeFraction = 0;
    slot.localSurfY = WATER_REST_Y + this.sampleMeniscusOffsetY(sx, sz);
    slot.splashTriggered = false;
    slot.submergedSec = 0;
    slot.ageSec = 0;

    // Clear any stale adhered crystal-skin bubbles from this recycled slot so falling dry cube has ZERO bubbles!
    for (let b = 0; b < BUBBLE_COUNT; b++) {
      if (this.bubbleAlive[b] === 1 && this.bubbleState[b] === 3 && this.bubbleCubeSlot[b] === slot.slotIndex) {
        this.bubbleState[b] = 1;
        this.bubbleVisualGrowth[b] = 1.0;
      }
    }

    // Drop cleanly above the water surface as a crisp DRY mineral block so user sees the plunge & splash ripple
    slot.pos.set(sx, BEAKER_TOP_Y + 0.16, sz);
    slot.vel.set((this.nextRand() - 0.5) * 0.08, -0.55, (this.nextRand() - 0.5) * 0.08);
    slot.quat.setFromEuler(
      new THREE.Euler(
        (this.nextRand() - 0.5) * 0.9,
        this.nextRand() * Math.PI * 2.0,
        (this.nextRand() - 0.5) * 0.9
      )
    );
    slot.angVel.set(
      (this.nextRand() - 0.5) * 3.0,
      (this.nextRand() - 0.5) * 2.4,
      (this.nextRand() - 0.5) * 3.0
    );
    slot.buoyantLift = 0;
    slot.lastDissolveRate = 0;

    this.totalInjectedMass += CUBE_UNIT_MASS;
    this.updateBathOptics();
    return slot;
  }

  /**
   * Subtle tactile air-current / meniscus surface shear when hovering over the open beaker without dipping the rod.
   */
  applyHoverBreeze(worldX: number, worldZ: number, vx: number, vz: number, dtSec: number): void {
    const dt = clamp(dtSec, 0.001, 0.05);
    const speed = Math.hypot(vx, vz);
    if (!Number.isFinite(speed) || speed < 0.04) return;
    const clampedSpd = Math.min(3.0, speed);
    this.sloshVx = clamp(this.sloshVx + vx * 0.22 * dt, -1.6, 1.6);
    this.sloshVz = clamp(this.sloshVz + vz * 0.22 * dt, -1.6, 1.6);
    if (clampedSpd > 0.18) {
      this.injectSplash(worldX, worldZ, -clamp(clampedSpd * 0.0014, 0.0004, 0.0045), 0.15);
    }
  }

  /**
   * Updates the borosilicate glass stirring rod pointer target and imparts both tangential
   * vortex torque (`r x v`) AND confined-cylinder dipole lateral momentum (`sloshVx/Vz`) + meniscus wake.
   */
  setStirringRodTarget(active: boolean, targetX: number, targetZ: number, dtSec: number): void {
    const dt = clamp(dtSec, 0.001, 0.05);
    this.rod.active = active;

    if (!active) {
      this.rod.vx *= Math.exp(-10.0 * dt);
      this.rod.vz *= Math.exp(-10.0 * dt);
      return;
    }

    const maxR = WATER_RADIUS - 0.055;
    let tx = targetX;
    let tz = targetZ;
    const r = Math.hypot(tx, tz);
    if (r > maxR) {
      tx = (tx / r) * maxR;
      tz = (tz / r) * maxR;
    }

    const prevX = this.rod.x;
    const prevZ = this.rod.z;
    const follow = 1.0 - Math.exp(-24.0 * dt);
    this.rod.x += (tx - this.rod.x) * follow;
    this.rod.z += (tz - this.rod.z) * follow;

    const vx = (this.rod.x - prevX) / dt;
    const vz = (this.rod.z - prevZ) / dt;
    this.rod.vx = this.rod.vx * 0.56 + vx * 0.44;
    this.rod.vz = this.rod.vz * 0.56 + vz * 0.44;

    // Gentle laboratory wrist tilt opposing motion
    this.rod.tiltX = clamp(0.16 - this.rod.vz * 0.08, -0.28, 0.36);
    this.rod.tiltZ = clamp(-0.14 + this.rod.vx * 0.08, -0.36, 0.28);

    // Engage fluid momentum immediately as soon as rod begins dipping (dip > 0.04 or active stroke)
    const dipGain = Math.max(0.38, this.rod.dip);
    this.applyStirImpulse(this.rod.x, this.rod.z, this.rod.vx * dipGain, this.rod.vz * dipGain, dt);
  }

  /**
   * Direct physical tangential torque impulse (`r x v`) + confined-cylinder dipole momentum (`v`)
   * from a stirring stroke at `(rx, rz)` with velocity `(vx, vz)`.
   */
  applyStirImpulse(rx: number, rz: number, vx: number, vz: number, dtSec: number): void {
    const dt = clamp(dtSec, 0.001, 0.05);
    const speed = Math.hypot(vx, vz);
    if (!Number.isFinite(speed) || speed < 1e-4) return;

    // 1. Angular momentum transfer tau_y = (r x v)_y = z * vx - x * vz
    //    Even near-center strokes slightly offset from vortexCenter impart smooth eddy spin!
    const relX = rx - this.vortexCenterX * 0.5;
    const relZ = rz - this.vortexCenterZ * 0.5;
    const tauY = relZ * vx - relX * vz;
    const dOmega = clamp(tauY * 15.5 * dt, -3.8, 3.8);
    this.swirlAngularVel = clamp(this.swirlAngularVel + dOmega, -MAX_SWIRL_OMEGA, MAX_SWIRL_OMEGA);

    // 2. Confined-cylinder dipole / lateral slosh momentum (guarantees straight center-crossing strokes
    //    visibly sweep rising bubble columns & dye ribbons in the direction of the rod!)
    this.sloshVx = clamp(this.sloshVx + vx * 2.35 * dt, -1.85, 1.85);
    this.sloshVz = clamp(this.sloshVz + vz * 2.35 * dt, -1.85, 1.85);

    // 3. Gently tug the vortex core toward off-center stirring orbits (clamped safely inside inner 32% radius)
    const vcFollow = Math.min(1.0, speed * 0.85 * dt);
    this.vortexCenterX = clamp(
      this.vortexCenterX + (rx * 0.28 - this.vortexCenterX) * vcFollow,
      -WATER_RADIUS * 0.30,
      WATER_RADIUS * 0.30
    );
    this.vortexCenterZ = clamp(
      this.vortexCenterZ + (rz * 0.28 - this.vortexCenterZ) * vcFollow,
      -WATER_RADIUS * 0.30,
      WATER_RADIUS * 0.30
    );

    // 4. Inject crisp rod-wake capillary disturbance on meniscus
    const wakeStrength = clamp(speed * 0.0042, 0.001, 0.015);
    this.injectSplash(rx, rz, -wakeStrength, 0.14);
  }

  /**
   * Evaluates horizontal fluid velocity `(vx, vz)` combining Lamb-Oseen swirl around `(vortexCenterX, vortexCenterZ)`
   * and confined-cylinder dipole slosh circulation (incompressible return flow along curved glass walls).
   */
  evalFluidVelocityXZ(x: number, z: number, out: { vx: number; vz: number }): void {
    let vx = 0;
    let vz = 0;

    // A. Lamb-Oseen / Rankine rotational vortex around live vortex core (vortexCenterX, vortexCenterZ)
    if (Math.abs(this.swirlAngularVel) >= 1e-5) {
      const dxV = x - this.vortexCenterX;
      const dzV = z - this.vortexCenterZ;
      const rWall = Math.hypot(x, z);
      const rNorm = clamp(rWall / WATER_RADIUS, 0.0, 1.0);
      const r2 = rNorm * rNorm;
      const wallNoSlip = Math.max(0.0, 1.0 - r2 * r2 * rNorm);
      const omegaLocal = this.swirlAngularVel * (0.24 + 0.82 * wallNoSlip);
      vx += omegaLocal * dzV;
      vz += -omegaLocal * dxV;
    }

    // B. Confined-cylinder dipole slosh cell: forward flow in central core (r < 0.70 R),
    //    smoothly turning tangentially & returning along outer curved walls so div(u_horiz) ≈ 0!
    const sloshMagSq = this.sloshVx * this.sloshVx + this.sloshVz * this.sloshVz;
    if (sloshMagSq > 1e-7) {
      const r = Math.hypot(x, z);
      const rN = clamp(r / WATER_RADIUS, 0.0, 1.0);
      const rN2 = rN * rN;
      const wallTap = Math.max(0.0, 1.0 - rN2 * rN2);
      if (r > 1e-4) {
        const rxN = x / r;
        const rzN = z / r;
        // Radial component vanishes at wall (1 - rN^2); azimuthal component speeds up around flanks!
        const sDotR = this.sloshVx * rxN + this.sloshVz * rzN;
        const sTanX = this.sloshVx - sDotR * rxN;
        const sTanZ = this.sloshVz - sDotR * rzN;
        const radProfile = 1.0 - 1.25 * rN2;
        const tanProfile = (1.0 - 0.25 * rN2) * wallTap;
        vx += (rxN * sDotR * radProfile + sTanX * tanProfile) * 0.88;
        vz += (rzN * sDotR * radProfile + sTanZ * tanProfile) * 0.88;
      } else {
        vx += this.sloshVx * 0.88;
        vz += this.sloshVz * 0.88;
      }
    }

    out.vx = vx;
    out.vz = vz;
  }

  /**
   * Evaluates full 3D incompressible beaker fluid velocity `(vx, vy, vz)` at `(x, y, z)`,
   * uniting vortex swirl, dipole slosh, direct immersed glass-rod wake, secondary Ekman circulation,
   * and buoyant bubble-plume water updrafts so bubbles and solution move together cohesively.
   */
  evalFluidVelocity3D(
    x: number,
    y: number,
    z: number,
    out: { vx: number; vy: number; vz: number }
  ): void {
    this.evalFluidVelocityXZ(x, z, out);
    let vx = out.vx;
    let vy = 0;
    let vz = out.vz;

    const rHoriz = Math.hypot(x, z);
    const rNorm = clamp(rHoriz / WATER_RADIUS, 0.0, 1.0);
    const heightAboveFloor = Math.max(0.0, y - BEAKER_INNER_FLOOR_Y);
    const distBelowTop = Math.max(0.0, WATER_REST_Y - y);
    const floorLayer = Math.exp(-heightAboveFloor * 9.5);
    const topLayer = Math.exp(-distBelowTop * 9.0);

    // 1. Secondary Ekman meridional circulation under active swirl:
    //    inward along floor -> upward up the central vortex funnel -> outward near top -> downward at wall
    if (this.ekmanStrength > 0.005) {
      const dxV = x - this.vortexCenterX;
      const dzV = z - this.vortexCenterZ;
      const rV = Math.hypot(dxV, dzV);
      if (rV > 1e-4) {
        const radialSign = topLayer * 0.22 - floorLayer * 0.34;
        vx += (dxV / rV) * radialSign * this.ekmanStrength;
        vz += (dzV / rV) * radialSign * this.ekmanStrength;
      }
      const rVNorm2 = (rV * rV) / (WATER_RADIUS * WATER_RADIUS);
      vy +=
        this.ekmanStrength *
        (0.28 * Math.exp(-rVNorm2 * 5.0) - 0.14 * smoothstepCpu(0.54, 0.95, rNorm));
    }

    // 2. Direct immersed borosilicate stirring-rod hydrodynamic wake & vortex shedding
    if (this.rod.dip > 0.06) {
      const rodBottomY =
        BEAKER_TOP_Y + 0.35 - this.rod.dip * (BEAKER_TOP_Y - BEAKER_INNER_FLOOR_Y + 0.24);
      if (y >= rodBottomY - 0.08) {
        const dxR = x - this.rod.x;
        const dzR = z - this.rod.z;
        const dRSq = dxR * dxR + dzR * dzR;
        if (dRSq < 0.22) {
          const rodWake = Math.exp(-dRSq * 22.0) * this.rod.dip;
          const rodSpd = Math.hypot(this.rod.vx, this.rod.vz);
          vx += (this.rod.vx * 0.92 - dzR * rodSpd * 1.35) * rodWake;
          vz += (this.rod.vz * 0.92 + dxR * rodSpd * 1.35) * rodWake;
          vy -= Math.min(0.18, rodSpd * 0.06) * rodWake * topLayer;
        }
      }
    }

    // 3. Buoyant effervescent bubble-plume water updraft above each submerged fizzing block
    //    + radial fountain divergence right under the free surface
    for (let k = 0; k < MAX_ACTIVE_CUBES; k++) {
      const c = this.cubes[k];
      if (!c.active || !c.submerged || c.mass <= 0.005) continue;
      if (y < c.pos.y - 0.04) continue;
      const dxC = x - c.pos.x;
      const dzC = z - c.pos.z;
      const dCSq = dxC * dxC + dzC * dzC;
      if (dCSq < 0.16) {
        const plumeMask = Math.exp(-dCSq * 28.0) * c.submergeFraction;
        const fizzDrive = 0.12 + 0.10 * Math.pow(c.mass, 0.4);
        vy += fizzDrive * plumeMask * (1.0 - topLayer * 0.85);
        if (topLayer > 0.05 && dCSq > 1e-6) {
          const dC = Math.sqrt(dCSq);
          const spread = topLayer * fizzDrive * 0.85 * plumeMask;
          vx += (dxC / dC) * spread;
          vz += (dzC / dC) * spread;
        }
      }
    }

    out.vx = vx;
    out.vy = vy;
    out.vz = vz;
  }

  /**
   * Injects a zero-mean volume-conserving capillary splash dimple + collar into the 2D meniscus PDE.
   */
  injectSplash(worldX: number, worldZ: number, strength: number, radiusNorm = 0.22): void {
    const normX = clamp(worldX / WATER_RADIUS, -0.92, 0.92);
    const normZ = clamp(worldZ / WATER_RADIUS, -0.92, 0.92);
    const invSigma2 = 1.0 / Math.max(0.003, radiusNorm * radiusNorm);
    const cutoff = 5.5 * radiusNorm * radiusNorm;

    for (let iy = 0; iy < WAVE_RES; iy++) {
      const gz = ((iy + 0.5) / WAVE_RES) * 2.0 - 1.0;
      const dz = gz - normZ;
      const row = iy * WAVE_RES;
      for (let ix = 0; ix < WAVE_RES; ix++) {
        const idx = row + ix;
        if (this.waveInside[idx] === 0) continue;
        const gx = ((ix + 0.5) / WAVE_RES) * 2.0 - 1.0;
        const dx = gx - normX;
        const d2 = dx * dx + dz * dz;
        if (d2 > cutoff) continue;
        const g = Math.exp(-d2 * invSigma2) * (1.0 - 0.46 * d2 * invSigma2);
        this.waveCurr[idx] = clamp(this.waveCurr[idx] + strength * g, -0.055, 0.055);
      }
    }
  }

  /**
   * Samples current interpolated wave height (plus parabolic vortex depression centered on vortexCore
   * and subtle lateral slosh tilt) at world `(x, z)`.
   */
  sampleMeniscusOffsetY(worldX: number, worldZ: number): number {
    const nx = clamp(worldX / WATER_RADIUS, -1.0, 1.0);
    const nz = clamp(worldZ / WATER_RADIUS, -1.0, 1.0);

    const fx = clamp((nx * 0.5 + 0.5) * (WAVE_RES - 1), 0.0, WAVE_RES - 1);
    const fz = clamp((nz * 0.5 + 0.5) * (WAVE_RES - 1), 0.0, WAVE_RES - 1);
    const x0 = Math.floor(fx);
    const z0 = Math.floor(fz);
    const x1 = Math.min(WAVE_RES - 1, x0 + 1);
    const z1 = Math.min(WAVE_RES - 1, z0 + 1);
    const tx = fx - x0;
    const tz = fz - z0;

    const h00 = this.waveCurr[z0 * WAVE_RES + x0];
    const h10 = this.waveCurr[z0 * WAVE_RES + x1];
    const h01 = this.waveCurr[z1 * WAVE_RES + x0];
    const h11 = this.waveCurr[z1 * WAVE_RES + x1];
    const waveH = (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz;

    // Volume-conserving parabolic free-surface vortex funnel centered on live vortex core!
    const vxN = (worldX - this.vortexCenterX) / WATER_RADIUS;
    const vzN = (worldZ - this.vortexCenterZ) / WATER_RADIUS;
    const r2 = Math.min(1.15, vxN * vxN + vzN * vzN);
    const omegaSq = Math.min(85.0, this.swirlAngularVel * this.swirlAngularVel);
    const vortexDip = 0.00148 * omegaSq * (2.0 * r2 - 1.0);

    // Subtle hydrostatic free-surface tilt under lateral dipole slosh
    const sloshTilt = (nx * this.sloshVx + nz * this.sloshVz) * 0.011;

    return clamp(waveH + vortexDip + sloshTilt, -0.095, 0.095);
  }

  /**
   * Advances the complete coupled beaker dissolution simulation by `dtSec`.
   */
  step(dtSec: number): void {
    const dt = clamp(dtSec, 0.001, 0.04);
    this.simTime += dt;
    this.popRippleBudget = 3;

    // 1. Smoothly & responsively lower / lift borosilicate stirring rod
    const dipGoal = this.rod.active ? 1.0 : 0.0;
    this.rod.dip += (dipGoal - this.rod.dip) * (1.0 - Math.exp(-18.0 * dt));

    // 2. Viscous decay of bulk vortex swirl (strictly monotonic when rod inactive), dipole slosh & precessing vortex core
    const linDecay = Math.exp(-0.42 * dt);
    const quadDecay = 1.0 / (1.0 + 0.075 * Math.abs(this.swirlAngularVel) * dt);
    this.swirlAngularVel = clamp(
      this.swirlAngularVel * linDecay * quadDecay,
      -MAX_SWIRL_OMEGA,
      MAX_SWIRL_OMEGA
    );
    if (Math.abs(this.swirlAngularVel) < 1e-4) this.swirlAngularVel = 0;

    // Viscous relaxation of lateral dipole slosh & gentle precession of off-center vortex core back toward axis
    const sloshDecay = Math.exp(-1.65 * dt);
    this.sloshVx *= sloshDecay;
    this.sloshVz *= sloshDecay;
    if (Math.hypot(this.sloshVx, this.sloshVz) < 1e-5) {
      this.sloshVx = 0;
      this.sloshVz = 0;
    }

    if (Math.hypot(this.vortexCenterX, this.vortexCenterZ) > 1e-5) {
      const precAng = this.swirlAngularVel * 0.32 * dt;
      const cosP = Math.cos(precAng);
      const sinP = Math.sin(precAng);
      const vcDecay = Math.exp(-1.15 * dt);
      const nxV = (this.vortexCenterX * cosP + this.vortexCenterZ * sinP) * vcDecay;
      const nzV = (-this.vortexCenterX * sinP + this.vortexCenterZ * cosP) * vcDecay;
      this.vortexCenterX = nxV;
      this.vortexCenterZ = nzV;
    }

    const targetEkman = Math.min(1.0, (this.swirlAngularVel * this.swirlAngularVel) / 16.0);
    this.ekmanStrength += (targetEkman - this.ekmanStrength) * (1.0 - Math.exp(-3.8 * dt));

    // 3. Step dissolving mineral cubes (kinematics, buoyancy, curvature dissolution, solute conservation)
    this.stepCubes(dt);

    // 3b. Turbulent & convective vertical mixing across 3-zone solution stratification
    //     At rest: dense dissolved brine pools richly in the lower beaker, diffusing gently upward.
    //     When swirled/stirred: vortex & Ekman eddies rapidly blend all dissolved pigments throughout the column!
    const rodSpd = this.rod.dip > 0.1 ? Math.hypot(this.rod.vx, this.rod.vz) : 0;
    const sloshSpd = Math.hypot(this.sloshVx, this.sloshVz);
    const bubbleMix = Math.min(0.18, this.activeBubbleCount * 0.00008);
    const mixRate =
      0.045 +
      bubbleMix +
      Math.abs(this.swirlAngularVel) * 0.32 +
      rodSpd * 0.55 +
      sloshSpd * 0.40;
    const mixAlpha = 1.0 - Math.exp(-mixRate * dt);
    const eqConc = this.bathSoluteMass;
    // Neighbor exchange (bottom <-> mid <-> top) + eddy homogenization
    const midBot = (this.bathBottomConc - this.bathMidConc) * mixAlpha * 0.55;
    const midTop = (this.bathMidConc - this.bathTopConc) * mixAlpha * 0.55;
    this.bathBottomConc -= midBot;
    this.bathMidConc += midBot - midTop;
    this.bathTopConc += midTop;
    const eddyPull = mixAlpha * 0.35;
    this.bathBottomConc += (eqConc - this.bathBottomConc) * eddyPull;
    this.bathMidConc += (eqConc - this.bathMidConc) * eddyPull;
    this.bathTopConc += (eqConc - this.bathTopConc) * eddyPull;

    // 4a. Step 384-instance detaching fine mineral salt grains flaking off active submerged eroding sites
    this.stepCrumbs(dt);

    // 4b. Step 2,400-instance 3-state effervescent silver micro-bubble pool
    this.stepBubbles(dt);

    // 5. Step 2D circular gravity-capillary meniscus wave PDE & pack HalfFloat DataTexture
    this.stepWavePde(dt);

    // 5b. Lock meniscus-riding surface bubbles bit-flush onto the post-PDE live water surface
    if (this.surfaceBubbleCount > 0) {
      for (let i = 0; i < BUBBLE_COUNT; i++) {
        if (this.bubbleAlive[i] === 1 && this.bubbleState[i] === 2) {
          this.bubblePosY[i] =
            WATER_REST_Y +
            this.sampleMeniscusOffsetY(this.bubblePosX[i], this.bubblePosZ[i]) -
            this.bubbleRadius[i] * 0.32;
        }
      }
    }

    // 6. Update accumulated multi-pigment Kubelka-Munk & Beer-Lambert bath optics
    this.updateBathOptics();
  }

  private stepCubes(dt: number): void {
    const fluidVel = { vx: 0, vz: 0 };
    const swirlMag = Math.abs(this.swirlAngularVel);
    const sloshMag = Math.hypot(this.sloshVx, this.sloshVz);
    const rodSpeed = this.rod.dip > 0.15 ? Math.hypot(this.rod.vx, this.rod.vz) : 0;

    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      const c = this.cubes[i];
      if (!c.active) continue;

      c.ageSec += dt;
      const metrics = evalCrystalErosionMetrics(c.mass);
      const effHalfY = Math.max(0.012, metrics.halfExtent * metrics.scaleY);
      const effRadXZ = Math.max(0.016, metrics.halfExtent * metrics.scaleXZ * 1.12);

      // Live water-surface height & continuous dry-to-wet submergence fraction [0..1]
      const surfY = WATER_REST_Y + this.sampleMeniscusOffsetY(c.pos.x, c.pos.z);
      c.localSurfY = surfY;
      c.submergeFraction = clamp((surfY - (c.pos.y - effHalfY)) / (2.0 * effHalfY), 0.0, 1.0);

      if (!c.submerged) {
        c.vel.y -= 6.8 * dt;
        c.pos.addScaledVector(c.vel, dt);
        this.integrateCubeRotation(c, dt);

        const nextSurfY = WATER_REST_Y + this.sampleMeniscusOffsetY(c.pos.x, c.pos.z);
        c.localSurfY = nextSurfY;
        c.submergeFraction = clamp(
          (nextSurfY - (c.pos.y - effHalfY)) / (2.0 * effHalfY),
          0.0,
          1.0
        );

        if (c.pos.y - effHalfY * 0.45 <= nextSurfY) {
          c.submerged = true;
          c.submergedSec = 0;
          if (!c.splashTriggered) {
            c.splashTriggered = true;
            this.injectSplash(c.pos.x, c.pos.z, -0.042, 0.24);
            // Entrain air-cavity splash bubbles strictly BELOW the meniscus (zero mid-air confetti!)
            this.spawnSplashBubbles(c, 42);
          }
          // Immediate hydrodynamic entry drag decelerates air plunge into smooth underwater sink
          c.vel.y *= 0.46;
          c.vel.x *= 0.62;
          c.vel.z *= 0.62;
        }
        continue;
      }

      c.submergedSec += dt;

      // ---- Submerged Hydrodynamics & Effervescent Bubble-Jet Rocking/Lift ----
      this.evalFluidVelocityXZ(c.pos.x, c.pos.z, fluidVel);

      // Secondary Ekman tea-leaf inflow near bottom draws cubes smoothly toward vortex core
      const dxV = c.pos.x - this.vortexCenterX;
      const dzV = c.pos.z - this.vortexCenterZ;
      const rXZ = Math.hypot(dxV, dzV);
      const nearFloor = smoothstepCpu(
        BEAKER_INNER_FLOOR_Y + 0.45,
        BEAKER_INNER_FLOOR_Y + 0.05,
        c.pos.y
      );
      let ekmanFx = 0;
      let ekmanFz = 0;
      if (rXZ > 0.03 && this.ekmanStrength > 0.02) {
        const pull = -this.ekmanStrength * nearFloor * 0.44;
        ekmanFx = (dxV / rXZ) * pull;
        ekmanFz = (dzV / rXZ) * pull;
      }

      // Direct rod-to-cube gentle nudge when sweeping stirring rod brushes past a cube
      let rodPushX = 0;
      let rodPushZ = 0;
      if (this.rod.dip > 0.20) {
        const dxR = c.pos.x - this.rod.x;
        const dzR = c.pos.z - this.rod.z;
        const dR = Math.hypot(dxR, dzR);
        const minSep = effRadXZ + 0.048;
        if (dR < minSep && dR > 1e-4) {
          const push = ((minSep - dR) / minSep) * 4.2;
          rodPushX = (dxR / dR) * push + this.rod.vx * 0.52;
          rodPushZ = (dzR / dR) * push + this.rod.vz * 0.52;
        }
      }

      // Physical dissolution-rate-coupled buoyant wafer lift (weighty on floor while heavy, levitating softly as sliver)
      const sliverLift = smoothstepCpu(0.32, 0.03, c.mass);
      const effervescenceFactor = clamp(c.lastDissolveRate * 14.0, 0.25, 2.2);
      const microReleaseA =
        Math.sin(this.simTime * 2.3 + c.seed * 6.3) * 0.65 +
        Math.sin(this.simTime * 5.7 + c.seed * 11.1) * 0.35;
      const microReleaseB =
        Math.cos(this.simTime * 2.9 + c.seed * 3.7) * 0.65 +
        Math.cos(this.simTime * 6.4 + c.seed * 8.9) * 0.35;
      const netGravityY = -(1.80 + 2.50 * c.mass);
      const bubbleLiftY =
        (0.24 + 2.95 * sliverLift) * (0.85 + 0.18 * microReleaseA) +
        this.ekmanStrength * (0.06 + 1.65 * sliverLift) * Math.exp(-rXZ * rXZ * 6.0);
      c.buoyantLift = clamp(bubbleLiftY / Math.max(0.5, Math.abs(netGravityY)), 0.0, 2.0);

      // Fluid drag relaxes cube velocity toward swirling + sloshing liquid velocity
      const dragRate = 3.8 + 2.8 * (1.0 - c.mass);
      c.vel.x += ((fluidVel.vx - c.vel.x) * dragRate + ekmanFx + rodPushX) * dt;
      c.vel.z += ((fluidVel.vz - c.vel.z) * dragRate + ekmanFz + rodPushZ) * dt;
      c.vel.y += (netGravityY + bubbleLiftY - c.vel.y * (3.5 + 2.4 * sliverLift)) * dt;

      c.pos.addScaledVector(c.vel, dt);

      // Floor collision & grounded viscous seating
      const floorLimitY = BEAKER_INNER_FLOOR_Y + effHalfY * 0.96;
      const onFloor = c.pos.y <= floorLimitY + 0.008;
      if (c.pos.y < floorLimitY) {
        c.pos.y = floorLimitY;
        if (c.vel.y < -0.05) {
          c.vel.y = -c.vel.y * 0.10;
        } else if (c.vel.y < 0) {
          c.vel.y = 0;
        }
        const floorDrag = Math.exp(-2.0 * dt);
        c.vel.x *= floorDrag;
        c.vel.z *= floorDrag;
      }

      // Keep lifted buoyant slivers safely below the water meniscus
      const ceilingY = surfY - effHalfY * 1.15;
      if (c.pos.y > ceilingY && c.submergedSec > 0.25) {
        c.pos.y = ceilingY;
        if (c.vel.y > 0) c.vel.y *= -0.2;
      }

      // Smooth cylindrical glass inner wall containment
      const maxCubeR = WATER_RADIUS - effRadXZ * 0.96;
      const curR = Math.hypot(c.pos.x, c.pos.z);
      if (curR > maxCubeR && curR > 1e-5) {
        const nx = c.pos.x / curR;
        const nz = c.pos.z / curR;
        c.pos.x = nx * maxCubeR;
        c.pos.z = nz * maxCubeR;
        const vRad = c.vel.x * nx + c.vel.z * nz;
        if (vRad > 0) {
          c.vel.x -= 1.25 * vRad * nx;
          c.vel.z -= 1.25 * vRad * nz;
        }
      }

      // Dissolution-coupled bubble-release micro-torques
      const rockTorqueAmp =
        (0.08 + 1.35 * sliverLift) * effervescenceFactor + 0.16 * swirlMag + 0.14 * sloshMag;
      const angDamp = onFloor && c.mass > 0.40 ? 4.8 : 3.2;
      c.angVel.x += (microReleaseA * rockTorqueAmp - c.angVel.x * angDamp) * dt;
      c.angVel.z += (microReleaseB * rockTorqueAmp - c.angVel.z * angDamp) * dt;
      const targetSpinY =
        this.swirlAngularVel * (0.68 + 0.42 * sliverLift) +
        Math.sin(this.simTime * 1.6 + c.seed) * (0.05 + 0.58 * sliverLift);
      c.angVel.y += (targetSpinY - c.angVel.y) * 3.2 * dt;

      // Full 6-face gravity seating: align whichever local cube face normal (±X, ±Y, ±Z) is closest to +Y
      if (onFloor && c.mass > 0.35 && swirlMag < 2.2) {
        let bestDot = -1;
        let bestAxisIdx = 1;
        let bestSign = 1;
        for (let aIdx = 0; aIdx < 3; aIdx++) {
          _tmpBodyAxis
            .set(aIdx === 0 ? 1 : 0, aIdx === 1 ? 1 : 0, aIdx === 2 ? 1 : 0)
            .applyQuaternion(c.quat);
          const absY = Math.abs(_tmpBodyAxis.y);
          if (absY > bestDot) {
            bestDot = absY;
            bestAxisIdx = aIdx;
            bestSign = _tmpBodyAxis.y >= 0 ? 1 : -1;
          }
        }
        if (bestDot < 0.999) {
          _tmpBodyAxis
            .set(
              bestAxisIdx === 0 ? bestSign : 0,
              bestAxisIdx === 1 ? bestSign : 0,
              bestAxisIdx === 2 ? bestSign : 0
            )
            .applyQuaternion(c.quat);
          _tmpAxis.crossVectors(_tmpBodyAxis, _tmpUp);
          c.angVel.addScaledVector(_tmpAxis, 4.6 * c.mass * dt);
        }
      }

      this.integrateCubeRotation(c, dt);

      // Refresh submergence fraction after kinematic integration
      const postSurfY = WATER_REST_Y + this.sampleMeniscusOffsetY(c.pos.x, c.pos.z);
      c.localSurfY = postSurfY;
      c.submergeFraction = clamp(
        (postSurfY - (c.pos.y - effHalfY)) / (2.0 * effHalfY),
        0.0,
        1.0
      );

      // ---- Curvature-Enhanced & Convective Sherwood Dissolution Rate ----
      // Proportional to wet submerged fraction & convective boundary-layer flow speed!
      const areaExposure = 0.24 + 0.76 * Math.pow(Math.max(0.0, c.mass), 0.52);
      const convectiveSherwood =
        1.0 + 0.28 * swirlMag + 0.36 * Math.min(2.5, rodSpeed) + 0.22 * sloshMag;
      const wetFactor = Math.max(0.15, c.submergeFraction);
      const dissolveRate = 0.068 * areaExposure * convectiveSherwood * wetFactor;
      c.lastDissolveRate = dissolveRate;

      let dm = dissolveRate * dt;
      if (c.mass - dm <= 1e-5) {
        dm = c.mass;
        c.mass = 0;
        c.dissolvedMass += dm;
        c.active = false;
        c.lastDissolveRate = 0;
        this.totalDissolvedCount++;
      } else {
        c.mass -= dm;
        c.dissolvedMass += dm;
      }

      // Exact solute mass conservation transfer: deltaSolid + deltaBath === 0
      this.bathSoluteMass += dm;
      this.pigmentSoluteMass[c.pigmentIndex] += dm;

      // Deposit dissolved solute into vertical zones based on cube elevation + dense brine sinking
      const hFrac = clamp(
        (c.pos.y - BEAKER_INNER_FLOOR_Y) / Math.max(0.1, WATER_REST_Y - BEAKER_INNER_FLOOR_Y),
        0.0,
        1.0
      );
      const wTop = 0.06 + 0.34 * smoothstepCpu(0.55, 0.95, hFrac);
      const wMid = 0.22 + 0.28 * (1.0 - Math.abs(hFrac - 0.45));
      const wBot = Math.max(0.15, 1.0 - wTop - wMid);
      const wSum = wBot + wMid + wTop;
      // Scale zone concentrations by 3x since each zone represents ~1/3 of the column height (average == bathSoluteMass!)
      this.bathBottomConc += (dm * 3.0 * wBot) / wSum;
      this.bathMidConc += (dm * 3.0 * wMid) / wSum;
      this.bathTopConc += (dm * 3.0 * wTop) / wSum;
    }

    // Soft-sphere separation between concurrent dissolving cubes
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      const a = this.cubes[i];
      if (!a.active || !a.submerged) continue;
      const rA = evalCrystalErosionMetrics(a.mass).halfExtent * 1.15;
      for (let j = i + 1; j < MAX_ACTIVE_CUBES; j++) {
        const b = this.cubes[j];
        if (!b.active || !b.submerged) continue;
        const rB = evalCrystalErosionMetrics(b.mass).halfExtent * 1.15;
        const dx = b.pos.x - a.pos.x;
        const dy = b.pos.y - a.pos.y;
        const dz = b.pos.z - a.pos.z;
        const dist = Math.hypot(dx, dy, dz);
        const minDist = rA + rB;
        if (dist < minDist && dist > 1e-5) {
          const overlap = (minDist - dist) * 0.5;
          const nx = dx / dist;
          const ny = dy / dist;
          const nz = dz / dist;
          a.pos.x -= nx * overlap;
          a.pos.y -= ny * overlap * 0.35;
          a.pos.z -= nz * overlap;
          b.pos.x += nx * overlap;
          b.pos.y += ny * overlap * 0.35;
          b.pos.z += nz * overlap;
          a.vel.x -= nx * overlap * 4.0;
          a.vel.z -= nz * overlap * 4.0;
          b.vel.x += nx * overlap * 4.0;
          b.vel.z += nz * overlap * 4.0;
        }
      }
    }
  }

  private integrateCubeRotation(c: DissolvingCubeState, dt: number): void {
    const wLen = c.angVel.length();
    if (wLen > 1e-5) {
      _tmpAxis.copy(c.angVel).divideScalar(wLen);
      _tmpQuat.setFromAxisAngle(_tmpAxis, wLen * dt);
      c.quat.premultiply(_tmpQuat).normalize();
    }
  }

  // -------------------------------------------------------------------------
  // 3-State Effervescent Silver Micro-Bubble Lifecycle:
  //   State 3: Crystal-Skin Nucleation & Growth (pinned exclusively to SUBMERGED crystal faces!)
  //   State 1: Hydrodynamic Rising & Swirl-Advected Column (3-tier Stokes/helical size spectrum)
  //   State 2: Meniscus-Riding Vortex Raft & Rim Crown -> Capillary Micro-Pop Ripples
  // -------------------------------------------------------------------------
  private allocBubbleSlot(): number {
    let fallbackIdx = this.bubbleSpawnCursor;
    let lowestY = Infinity;
    for (let probe = 0; probe < 84; probe++) {
      const idx = (this.bubbleSpawnCursor + probe) % BUBBLE_COUNT;
      if (this.bubbleAlive[idx] === 0) {
        this.bubbleSpawnCursor = (idx + 1) % BUBBLE_COUNT;
        return idx;
      }
      if (this.bubbleState[idx] === 1 && this.bubblePosY[idx] < lowestY) {
        lowestY = this.bubblePosY[idx];
        fallbackIdx = idx;
      }
    }
    this.bubbleSpawnCursor = (fallbackIdx + 1) % BUBBLE_COUNT;
    return fallbackIdx;
  }

  private spawnBubbleOnCube(cube: DissolvingCubeState, heightProgress = 0): void {
    if (!cube.submerged || cube.submergeFraction <= 0.02) return;

    // Sample a submerged point on one of the 6 unit cube faces (rejecting dry above-meniscus points!)
    let ux = 0;
    let uy = -1;
    let uz = 0;
    let foundSubmerged = false;

    for (let attempt = 0; attempt < 5; attempt++) {
      const face = Math.floor(this.nextRand() * 6);
      const s1 = this.nextRand() * 2.0 - 1.0;
      const s2 = this.nextRand() * 2.0 - 1.0;
      // Gently concentrate effervescence along high-curvature edges & active pores while fizzing across faces
      const u1 = Math.sign(s1) * Math.pow(Math.abs(s1), 0.76);
      const u2 = Math.sign(s2) * Math.pow(Math.abs(s2), 0.76);

      if (face === 0) {
        ux = 1;
        uy = u1;
        uz = u2;
      } else if (face === 1) {
        ux = -1;
        uy = u1;
        uz = u2;
      } else if (face === 2) {
        ux = u1;
        uy = 1;
        uz = u2;
      } else if (face === 3) {
        ux = u1;
        uy = -1;
        uz = u2;
      } else if (face === 4) {
        ux = u1;
        uy = u2;
        uz = 1;
      } else {
        ux = u1;
        uy = u2;
        uz = -1;
      }

      evalCrystalSurfacePoint(ux, uy, uz, cube.mass, cube.seed, _tmpLocalPt, _tmpLocalNorm);
      _tmpWorldPt.copy(_tmpLocalPt).applyQuaternion(cube.quat).add(cube.pos);
      const localMeniscusY =
        WATER_REST_Y + this.sampleMeniscusOffsetY(_tmpWorldPt.x, _tmpWorldPt.z);
      if (_tmpWorldPt.y <= localMeniscusY - 0.010) {
        foundSubmerged = true;
        break;
      }
    }

    if (!foundSubmerged) return;

    _tmpWorldNorm.copy(_tmpLocalNorm).applyQuaternion(cube.quat);
    const idx = this.allocBubbleSlot();

    // Realistic 3-tier effervescent bubble size spectrum:
    //  ~46% fine champagne-mist micro-bubbles (r = 0.0020..0.0037) swept tightly with swirling dye
    //  ~40% medium lively fizz pearls (r = 0.0037..0.0062) climbing in helical spirals
    //  ~14% larger coalesced silver bubbles (r = 0.0062..0.0086) wobbling & popping into meniscus ripples
    const uSize = this.nextRand();
    let r: number;
    if (uSize < 0.46) {
      r = 0.0020 + this.nextRand() * 0.0017;
    } else if (uSize < 0.86) {
      r = 0.0037 + this.nextRand() * 0.0025;
    } else {
      r = 0.0062 + Math.pow(this.nextRand(), 1.35) * 0.0024;
    }

    const startOnMeniscus = heightProgress > 0.82;
    // Live-emitted bubbles (heightProgress === 0): ~52% nucleate & grow briefly on the crystal skin (State 3)!
    const startAdhered = heightProgress === 0 && this.nextRand() < 0.52;

    this.bubbleAlive[idx] = 1;
    this.bubbleRadius[idx] = r;
    this.bubblePhase[idx] = this.nextRand() * Math.PI * 2.0;
    this.bubbleCubeSlot[idx] = cube.slotIndex;
    this.bubbleLocalUx[idx] = ux;
    this.bubbleLocalUy[idx] = uy;
    this.bubbleLocalUz[idx] = uz;

    if (startAdhered) {
      const flowShear =
        Math.abs(this.swirlAngularVel) * 0.35 +
        Math.hypot(cube.vel.x, cube.vel.y, cube.vel.z) * 0.85;
      const dwell = (0.07 + this.nextRand() * 0.20) / (1.0 + flowShear);
      this.bubbleState[idx] = 3;
      this.bubbleSurfTimer[idx] = dwell;
      this.bubbleVisualGrowth[idx] = 0.32;
      this.bubblePosX[idx] = _tmpWorldPt.x + _tmpWorldNorm.x * r * 0.55;
      this.bubblePosY[idx] = _tmpWorldPt.y + _tmpWorldNorm.y * r * 0.55;
      this.bubblePosZ[idx] = _tmpWorldPt.z + _tmpWorldNorm.z * r * 0.55;
      this.bubbleVelX[idx] = cube.vel.x;
      this.bubbleVelY[idx] = cube.vel.y;
      this.bubbleVelZ[idx] = cube.vel.z;
      return;
    }

    this.bubbleVisualGrowth[idx] = 1.0;
    this.bubbleState[idx] = startOnMeniscus ? 2 : 1;
    this.bubbleSurfTimer[idx] = startOnMeniscus ? 0.42 + this.nextRand() * 0.95 : 0;

    const riseSpan = Math.max(0.05, WATER_REST_Y - _tmpWorldPt.y);
    let bx = _tmpWorldPt.x + _tmpWorldNorm.x * (r + 0.0028);
    let bz = _tmpWorldPt.z + _tmpWorldNorm.z * (r + 0.0028);
    if (startOnMeniscus) {
      const ang = this.nextRand() * Math.PI * 2.0;
      const spread = 0.04 + Math.pow(this.nextRand(), 0.72) * (WATER_RADIUS * 0.62);
      bx = clamp(cube.pos.x + Math.cos(ang) * spread, -WATER_RADIUS * 0.94, WATER_RADIUS * 0.94);
      bz = clamp(cube.pos.z + Math.sin(ang) * spread, -WATER_RADIUS * 0.94, WATER_RADIUS * 0.94);
    }
    const rH = Math.hypot(bx, bz);
    if (rH > WATER_RADIUS - 0.014) {
      bx = (bx / rH) * (WATER_RADIUS - 0.014);
      bz = (bz / rH) * (WATER_RADIUS - 0.014);
    }

    this.bubblePosX[idx] = bx;
    this.bubblePosY[idx] = startOnMeniscus
      ? WATER_REST_Y + this.sampleMeniscusOffsetY(bx, bz) - r * 0.32
      : _tmpWorldPt.y + _tmpWorldNorm.y * (r + 0.0028) + heightProgress * riseSpan * 0.94;
    this.bubblePosZ[idx] = bz;

    this.bubbleVelX[idx] =
      cube.vel.x * 0.35 + _tmpWorldNorm.x * 0.055 + (this.nextRand() - 0.5) * 0.036;
    this.bubbleVelY[idx] = startOnMeniscus ? 0 : 0.16 + r * 42.0 + this.nextRand() * 0.10;
    this.bubbleVelZ[idx] =
      cube.vel.z * 0.35 + _tmpWorldNorm.z * 0.055 + (this.nextRand() - 0.5) * 0.036;
  }

  private spawnSplashBubbles(cube: DissolvingCubeState, count: number): void {
    const entrySurfY = WATER_REST_Y + this.sampleMeniscusOffsetY(cube.pos.x, cube.pos.z);
    for (let k = 0; k < count; k++) {
      const idx = this.allocBubbleSlot();
      const ang = this.nextRand() * Math.PI * 2.0;
      const dist = 0.03 + this.nextRand() * 0.15;
      const r = 0.0024 + Math.pow(this.nextRand(), 1.8) * 0.0058;

      this.bubbleAlive[idx] = 1;
      this.bubbleState[idx] = 1;
      this.bubbleVisualGrowth[idx] = 1.0;
      this.bubbleSurfTimer[idx] = 0;
      this.bubblePosX[idx] = clamp(
        cube.pos.x + Math.cos(ang) * dist,
        -WATER_RADIUS * 0.9,
        WATER_RADIUS * 0.9
      );
      this.bubblePosY[idx] = entrySurfY - 0.04 - this.nextRand() * 0.20;
      this.bubblePosZ[idx] = clamp(
        cube.pos.z + Math.sin(ang) * dist,
        -WATER_RADIUS * 0.9,
        WATER_RADIUS * 0.9
      );
      this.bubbleVelX[idx] = Math.cos(ang) * (0.12 + this.nextRand() * 0.14);
      this.bubbleVelY[idx] = -0.18 - this.nextRand() * 0.20;
      this.bubbleVelZ[idx] = Math.sin(ang) * (0.12 + this.nextRand() * 0.14);
      this.bubbleRadius[idx] = r;
      this.bubblePhase[idx] = this.nextRand() * Math.PI * 2.0;
      this.bubbleCubeSlot[idx] = cube.slotIndex;
    }
  }

  private seedInitialBubbleColumn(cube: DissolvingCubeState, count: number): void {
    let surfCount = 0;
    for (let k = 0; k < count; k++) {
      const hFrac = this.nextRand();
      this.spawnBubbleOnCube(cube, Math.max(0.01, hFrac));
      if (hFrac > 0.82) surfCount++;
    }
    this.activeBubbleCount = count;
    this.surfaceBubbleCount = surfCount;
  }

  private stepBubbles(dt: number): void {
    // 1. Emit fresh effervescent micro-bubbles directly from active submerged dissolving crystals
    //    Rate scales with submerged surface area AND convective flow (fresh undersaturated water boosts fizz!)
    const swirlAbs = Math.abs(this.swirlAngularVel);
    const sloshMag = Math.hypot(this.sloshVx, this.sloshVz);
    const rodSpeed = this.rod.dip > 0.15 ? Math.hypot(this.rod.vx, this.rod.vz) : 0;

    let rawEmitRate = 0;
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      const c = this.cubes[i];
      if (!c.active || !c.submerged || c.mass <= 0 || c.submergeFraction <= 0.02) continue;
      const flowBoost = 1.0 + 0.18 * swirlAbs + 0.22 * sloshMag + 0.20 * Math.min(2.5, rodSpeed);
      const cubeRate =
        (260.0 + 170.0 * Math.pow(c.mass, 0.45)) * c.submergeFraction * flowBoost;
      rawEmitRate += cubeRate;
    }
    const totalEmitRate = Math.min(620.0, rawEmitRate);

    this.bubbleEmitAccum += totalEmitRate * dt;
    const toSpawn = Math.min(64, Math.floor(this.bubbleEmitAccum));
    this.bubbleEmitAccum -= toSpawn;

    if (toSpawn > 0) {
      let spawned = 0;
      for (let pass = 0; pass < MAX_ACTIVE_CUBES && spawned < toSpawn; pass++) {
        for (let i = 0; i < MAX_ACTIVE_CUBES && spawned < toSpawn; i++) {
          const c = this.cubes[i];
          if (!c.active || !c.submerged || c.mass <= 0 || c.submergeFraction <= 0.02) continue;
          const share = Math.max(1, Math.ceil(toSpawn / MAX_ACTIVE_CUBES));
          for (let s = 0; s < share && spawned < toSpawn; s++) {
            this.spawnBubbleOnCube(c, 0);
            spawned++;
          }
        }
      }
    }

    // 1b. Gas-saturated solution cavitation / trailing wake micro-bubbles off fast stirring rod tip!
    if (this.rod.dip > 0.25 && rodSpeed > 0.45 && (rawEmitRate > 0 || this.bathSoluteMass > 0.05)) {
      this.rodBubbleAccum += Math.min(85.0, rodSpeed * 28.0) * dt;
      const rodToSpawn = Math.min(6, Math.floor(this.rodBubbleAccum));
      this.rodBubbleAccum -= rodToSpawn;
      const rodTipY = clamp(
        BEAKER_TOP_Y + 0.35 - this.rod.dip * (BEAKER_TOP_Y - BEAKER_INNER_FLOOR_Y + 0.24) + 0.08,
        BEAKER_INNER_FLOOR_Y + 0.04,
        WATER_REST_Y - 0.05
      );
      for (let b = 0; b < rodToSpawn; b++) {
        const yB = rodTipY + this.nextRand() * 0.28;
        this.spawnBubbleAtWorldPoint(
          this.rod.x + (this.nextRand() - 0.5) * 0.03,
          yB,
          this.rod.z + (this.nextRand() - 0.5) * 0.03,
          -this.rod.vx * 0.15,
          1.0,
          -this.rod.vz * 0.15,
          -1,
          0.0018,
          0.0038
        );
      }
    }

    // 2. Advect all live bubbles across State 3 (crystal-skin growth) -> State 1 (3D swirl/slosh rise) -> State 2 (meniscus crown)
    const fluid3D = { vx: 0, vy: 0, vz: 0 };
    const maxRiseR = WATER_RADIUS - 0.018;
    const maxSurfR = WATER_RADIUS - 0.013;
    const floorY = BEAKER_INNER_FLOOR_Y + 0.014;
    const t = this.simTime;
    let aliveCount = 0;
    let surfCount = 0;
    let adheredCount = 0;
    this.popRippleBudget = 5;

    for (let i = 0; i < BUBBLE_COUNT; i++) {
      if (this.bubbleAlive[i] === 0) continue;

      const state = this.bubbleState[i];
      const rad = this.bubbleRadius[i];
      const ph = this.bubblePhase[i];

      // ---- STATE 3: Nucleating & Growing Silver Pearl Pinned to Submerged Crystal Skin ----
      if (state === 3) {
        const slotIdx = this.bubbleCubeSlot[i];
        const cube = slotIdx >= 0 && slotIdx < MAX_ACTIVE_CUBES ? this.cubes[slotIdx] : null;
        const remDwell = this.bubbleSurfTimer[i] - dt;

        if (!cube || !cube.active || !cube.submerged || cube.mass <= 0.002) {
          // Parent crystal vanished -> release immediately into rising stream!
          this.bubbleState[i] = 1;
          this.bubbleVisualGrowth[i] = 1.0;
        } else {
          evalCrystalSurfacePoint(
            this.bubbleLocalUx[i],
            this.bubbleLocalUy[i],
            this.bubbleLocalUz[i],
            cube.mass,
            cube.seed,
            _tmpLocalPt,
            _tmpLocalNorm
          );
          _tmpWorldPt.copy(_tmpLocalPt).applyQuaternion(cube.quat).add(cube.pos);
          _tmpWorldNorm.copy(_tmpLocalNorm).applyQuaternion(cube.quat);

          const surfHere =
            WATER_REST_Y + this.sampleMeniscusOffsetY(_tmpWorldPt.x, _tmpWorldPt.z);
          if (_tmpWorldPt.y > surfHere - 0.006) {
            // Crystal rotated face above meniscus -> pop immediately so ZERO bubbles appear in air!
            this.bubbleAlive[i] = 0;
            this.bubbleState[i] = 0;
            continue;
          }

          if (remDwell > 0) {
            this.bubbleSurfTimer[i] = remDwell;
            const grown = clamp(this.bubbleVisualGrowth[i] + dt * 4.2, 0.32, 1.0);
            this.bubbleVisualGrowth[i] = grown;
            const effR = rad * grown;
            this.bubblePosX[i] = _tmpWorldPt.x + _tmpWorldNorm.x * effR * 0.62;
            this.bubblePosY[i] = Math.max(floorY, _tmpWorldPt.y + _tmpWorldNorm.y * effR * 0.62);
            this.bubblePosZ[i] = _tmpWorldPt.z + _tmpWorldNorm.z * effR * 0.62;
            this.bubbleVelX[i] = cube.vel.x;
            this.bubbleVelY[i] = cube.vel.y;
            this.bubbleVelZ[i] = cube.vel.z;
            aliveCount++;
            adheredCount++;
            continue;
          }

          // Capillary detachment! Snap off into rising fluid stream with normal pop + fluid carry
          this.bubbleState[i] = 1;
          this.bubbleVisualGrowth[i] = 1.0;
          this.bubblePosX[i] = _tmpWorldPt.x + _tmpWorldNorm.x * (rad + 0.0025);
          this.bubblePosY[i] = Math.max(floorY, _tmpWorldPt.y + _tmpWorldNorm.y * (rad + 0.0025));
          this.bubblePosZ[i] = _tmpWorldPt.z + _tmpWorldNorm.z * (rad + 0.0025);
          this.evalFluidVelocity3D(
            this.bubblePosX[i],
            this.bubblePosY[i],
            this.bubblePosZ[i],
            fluid3D
          );
          this.bubbleVelX[i] = fluid3D.vx * 0.65 + _tmpWorldNorm.x * 0.065;
          this.bubbleVelY[i] = Math.max(0.12, fluid3D.vy + 0.14 + rad * 32.0);
          this.bubbleVelZ[i] = fluid3D.vz * 0.65 + _tmpWorldNorm.z * 0.065;
        }
      }

      let x = this.bubblePosX[i];
      let y = this.bubblePosY[i];
      let z = this.bubblePosZ[i];

      this.evalFluidVelocity3D(x, y, z, fluid3D);

      // ---- STATE 2: Meniscus-Riding Vortex Raft & Capillary Rim Crown ----
      if (this.bubbleState[i] === 2) {
        const remTime = this.bubbleSurfTimer[i] - dt;
        if (remTime <= 0) {
          this.bubbleAlive[i] = 0;
          this.bubbleState[i] = 0;
          if (this.popRippleBudget > 0 && rad > 0.0036) {
            this.popRippleBudget--;
            this.injectSplash(x, z, 0.0032 + rad * 0.22, 0.088);
          }
          continue;
        }
        this.bubbleSurfTimer[i] = remTime;

        // Outward fountain spread from parent cube's rising plume axis
        const slotIdx = this.bubbleCubeSlot[i];
        let fountainX = 0;
        let fountainZ = 0;
        if (slotIdx >= 0 && slotIdx < MAX_ACTIVE_CUBES && this.cubes[slotIdx].active) {
          const dxC = x - this.cubes[slotIdx].pos.x;
          const dzC = z - this.cubes[slotIdx].pos.z;
          const dC = Math.hypot(dxC, dzC);
          if (dC > 0.006 && dC < 0.34) {
            const spreadSpeed = 0.20 * Math.exp(-dC * 6.8);
            fountainX = (dxC / dC) * spreadSpeed;
            fountainZ = (dzC / dC) * spreadSpeed;
          } else if (dC <= 0.006) {
            fountainX = Math.cos(ph) * 0.12;
            fountainZ = Math.sin(ph) * 0.12;
          }
        }

        // Capillary rim attraction when calm vs. vortex-collar swirl ring when actively spun!
        const rHoriz = Math.hypot(x, z);
        const dxV = x - this.vortexCenterX;
        const dzV = z - this.vortexCenterZ;
        const rV = Math.hypot(dxV, dzV);
        let radialDriftX = 0;
        let radialDriftZ = 0;

        if (swirlAbs > 1.2 && rV > 0.09) {
          // Low-pressure vortex dimple draws surface foam into a sparkling swirling collar around the funnel!
          const vortexSurfPull = -Math.min(0.32, swirlAbs * 0.038 * (rV - 0.09));
          radialDriftX = (dxV / rV) * vortexSurfPull;
          radialDriftZ = (dzV / rV) * vortexSurfPull;
        } else if (rHoriz > WATER_RADIUS * 0.48) {
          const pull = 0.082 * smoothstepCpu(WATER_RADIUS * 0.48, WATER_RADIUS * 0.94, rHoriz);
          radialDriftX = (x / rHoriz) * pull;
          radialDriftZ = (z / rHoriz) * pull;
        }

        const surfRelax = 1.0 - Math.exp(-8.5 * dt);
        this.bubbleVelX[i] +=
          (fluid3D.vx * 0.94 + fountainX + radialDriftX - this.bubbleVelX[i]) * surfRelax;
        this.bubbleVelZ[i] +=
          (fluid3D.vz * 0.94 + fountainZ + radialDriftZ - this.bubbleVelZ[i]) * surfRelax;
        this.bubbleVelY[i] = 0;

        x += this.bubbleVelX[i] * dt;
        z += this.bubbleVelZ[i] * dt;

        const rNew = Math.hypot(x, z);
        if (rNew > maxSurfR && rNew > 1e-5) {
          const sc = maxSurfR / rNew;
          x *= sc;
          z *= sc;
          const nx = x / maxSurfR;
          const nz = z / maxSurfR;
          const vRad = this.bubbleVelX[i] * nx + this.bubbleVelZ[i] * nz;
          if (vRad > 0) {
            this.bubbleVelX[i] -= vRad * nx;
            this.bubbleVelZ[i] -= vRad * nz;
          }
        }

        y = WATER_REST_Y + this.sampleMeniscusOffsetY(x, z) - rad * 0.32;

        this.bubblePosX[i] = x;
        this.bubblePosY[i] = y;
        this.bubblePosZ[i] = z;
        aliveCount++;
        surfCount++;
        continue;
      }

      // ---- STATE 1: Hydrodynamic 3D Swirl/Slosh-Advected Rising Stream ----
      // Size-dependent Stokes / Hadamard-Rybczynski buoyant slip:
      //  - Fine micro-bubbles (r ~ 0.002): slow slip (~0.18..0.28), high fluid coupling -> travel multiple loops with swirled liquid!
      //  - Larger silver pearls (r ~ 0.0065): brisk slip (~0.52..0.72), helical path wobble!
      const slipVy = 0.11 + rad * 58.0;
      const targetVy = Math.max(0.08, fluid3D.vy + slipVy);

      // Helical path instability scales physically with bubble Reynolds number (tiny bubbles stay laminar; larger ones wobble)
      const wobbleGate = smoothstepCpu(0.0024, 0.0070, rad);
      const wobbleFreq = 5.8 + (i % 7) * 0.53;
      const wobbleAmp = 0.012 + wobbleGate * 0.048;
      const wobX = Math.sin(t * wobbleFreq + ph) * wobbleAmp;
      const wobZ = Math.cos(t * wobbleFreq * 0.87 + ph * 1.31) * wobbleAmp;

      // Proportional radial pressure-gradient buoyancy (-grad(p)/rho = -k * omega^2 * r_rel):
      // Smoothly spirals rising bubbles into a rotating helical funnel around vortexCenter without collapsing to r = 0!
      let vortexInX = 0;
      let vortexInZ = 0;
      if (swirlAbs > 0.25) {
        const dxV = x - this.vortexCenterX;
        const dzV = z - this.vortexCenterZ;
        const rV = Math.hypot(dxV, dzV);
        if (rV > 0.042) {
          // Linear in (rV - 0.042) so inward drift vanishes gently around a graceful helical core radius!
          const omega2 = Math.min(64.0, swirlAbs * swirlAbs);
          const inwardSpeed = Math.min(0.52, 0.020 * omega2 * (rV - 0.042));
          vortexInX = -(dxV / rV) * inwardSpeed;
          vortexInZ = -(dzV / rV) * inwardSpeed;
        }
      }

      // Smaller bubbles relax much faster (~16/s) to fluid velocity so they faithfully trace every swirl & eddy!
      const horizDragRate = clamp(16.0 - rad * 820.0, 8.5, 16.0);
      const relaxXZ = 1.0 - Math.exp(-horizDragRate * dt);
      const relaxY = 1.0 - Math.exp(-6.2 * dt);

      this.bubbleVelX[i] += (fluid3D.vx + wobX + vortexInX - this.bubbleVelX[i]) * relaxXZ;
      this.bubbleVelY[i] += (targetVy - this.bubbleVelY[i]) * relaxY;
      this.bubbleVelZ[i] += (fluid3D.vz + wobZ + vortexInZ - this.bubbleVelZ[i]) * relaxXZ;

      x += this.bubbleVelX[i] * dt;
      y += this.bubbleVelY[i] * dt;
      z += this.bubbleVelZ[i] * dt;

      if (y < floorY) y = floorY;

      const rNew = Math.hypot(x, z);
      if (rNew > maxRiseR && rNew > 1e-5) {
        const scale = maxRiseR / rNew;
        x *= scale;
        z *= scale;
        const nx = x / maxRiseR;
        const nz = z / maxRiseR;
        const vRad = this.bubbleVelX[i] * nx + this.bubbleVelZ[i] * nz;
        if (vRad > 0) {
          this.bubbleVelX[i] -= vRad * nx;
          this.bubbleVelZ[i] -= vRad * nz;
        }
      }

      // Arrive cleanly at the deformable water meniscus: ~74% linger as sparkling surface bubbles, ~26% burst immediately!
      const surfY = WATER_REST_Y + this.sampleMeniscusOffsetY(x, z) - rad * 0.35;
      if (y >= surfY) {
        if (this.popRippleBudget > 0 && rad > 0.0042) {
          this.popRippleBudget--;
          this.injectSplash(x, z, 0.0036 + rad * 0.20, 0.090);
        }
        const lingerProb = 0.78 - clamp((rad - 0.003) * 35.0, 0.0, 0.30);
        if (this.nextRand() < lingerProb) {
          this.bubbleState[i] = 2;
          this.bubbleSurfTimer[i] = 0.42 + this.nextRand() * 0.92;
          this.bubblePosX[i] = x;
          this.bubblePosY[i] = WATER_REST_Y + this.sampleMeniscusOffsetY(x, z) - rad * 0.32;
          this.bubblePosZ[i] = z;
          this.bubbleVelY[i] = 0;
          aliveCount++;
          surfCount++;
          continue;
        }
        this.bubbleAlive[i] = 0;
        this.bubbleState[i] = 0;
        continue;
      }

      this.bubblePosX[i] = x;
      this.bubblePosY[i] = y;
      this.bubblePosZ[i] = z;
      aliveCount++;
    }

    this.activeBubbleCount = aliveCount;
    this.surfaceBubbleCount = surfCount;
    this.adheredBubbleCount = adheredCount;
  }

  // -------------------------------------------------------------------------
  // Direct World-Space Micro-Bubble Nucleation Helper (Fracture Pockets, Crumbs & Rod Wake)
  // -------------------------------------------------------------------------
  private spawnBubbleAtWorldPoint(
    wx: number,
    wy: number,
    wz: number,
    nx: number,
    ny: number,
    nz: number,
    cubeSlot: number,
    rMin: number,
    rMax: number
  ): void {
    const localSurfY = WATER_REST_Y + this.sampleMeniscusOffsetY(wx, wz);
    if (wy > localSurfY - 0.010) return;

    const idx = this.allocBubbleSlot();
    const r = rMin + Math.pow(this.nextRand(), 1.35) * (rMax - rMin);

    let bx = wx + nx * (r + 0.0025);
    let by = clamp(wy + ny * (r + 0.0025), BEAKER_INNER_FLOOR_Y + 0.014, localSurfY - 0.014);
    let bz = wz + nz * (r + 0.0025);
    const maxR = WATER_RADIUS - 0.022;
    const rHoriz = Math.hypot(bx, bz);
    if (rHoriz > maxR && rHoriz > 1e-5) {
      bx = (bx / rHoriz) * maxR;
      bz = (bz / rHoriz) * maxR;
    }

    this.bubbleAlive[idx] = 1;
    this.bubbleState[idx] = 1;
    this.bubbleVisualGrowth[idx] = 1.0;
    this.bubbleSurfTimer[idx] = 0;
    this.bubblePosX[idx] = bx;
    this.bubblePosY[idx] = by;
    this.bubblePosZ[idx] = bz;
    this.bubbleVelX[idx] = nx * 0.055 + (this.nextRand() - 0.5) * 0.032;
    this.bubbleVelY[idx] = 0.18 + r * 34.0 + this.nextRand() * 0.08;
    this.bubbleVelZ[idx] = nz * 0.055 + (this.nextRand() - 0.5) * 0.032;
    this.bubbleRadius[idx] = r;
    this.bubblePhase[idx] = this.nextRand() * Math.PI * 2.0;
    this.bubbleCubeSlot[idx] = cubeSlot;
  }

  // -------------------------------------------------------------------------
  // Detaching Fine Crystalline Mineral Salt Grains Settling on the Glass Floor
  // -------------------------------------------------------------------------
  private emitSingleCrumbFromUnitSite(
    cube: DissolvingCubeState,
    ux: number,
    uy: number,
    uz: number,
    preAgeFrac: number,
    scaleMult: number
  ): void {
    evalCrystalSurfacePoint(ux, uy, uz, cube.mass, cube.seed, _tmpLocalPt, _tmpLocalNorm);
    _tmpWorldPt.copy(_tmpLocalPt).applyQuaternion(cube.quat).add(cube.pos);
    const localSurfY = WATER_REST_Y + this.sampleMeniscusOffsetY(_tmpWorldPt.x, _tmpWorldPt.z);
    if (_tmpWorldPt.y > localSurfY - 0.014) return;

    const idx = this.crumbSpawnCursor;
    this.crumbSpawnCursor = (this.crumbSpawnCursor + 1) % CRUMB_COUNT;

    _tmpWorldNorm.copy(_tmpLocalNorm).applyQuaternion(cube.quat);

    // Fine crystalline mineral salt grains (0.0030..0.0084; zero oversized mid-air confetti!)
    const massScale = 0.62 + 0.38 * Math.pow(Math.max(0.02, cube.mass), 0.4);
    const initScale = (0.0030 + Math.pow(this.nextRand(), 1.45) * 0.0056) * massScale * scaleMult;
    const maxLife = (2.2 + this.nextRand() * 2.8) * (0.75 + 0.25 * scaleMult);
    const life = clamp(1.0 - preAgeFrac, 0.14, 1.0);

    const peelSpeed = 0.028 + this.nextRand() * 0.048;
    // Inherit parent crystal velocity + negative mineral buoyancy (rho_salt ~ 2.16 > rho_water!)
    // so detached grains ALWAYS settle downward toward the glass floor rather than hovering above plunging cubes!
    const initVx =
      cube.vel.x * 0.78 + _tmpWorldNorm.x * peelSpeed + (this.nextRand() - 0.5) * 0.032;
    const initVy =
      Math.min(0.0, cube.vel.y * 0.85) +
      Math.min(0.01, _tmpWorldNorm.y * peelSpeed * 0.35) -
      (0.14 + this.nextRand() * 0.16);
    const initVz =
      cube.vel.z * 0.78 + _tmpWorldNorm.z * peelSpeed + (this.nextRand() - 0.5) * 0.032;

    const floorY = BEAKER_INNER_FLOOR_Y + initScale * 0.9;
    let px = _tmpWorldPt.x + _tmpWorldNorm.x * (initScale * 0.65 + 0.002);
    let py = _tmpWorldPt.y + _tmpWorldNorm.y * (initScale * 0.65 + 0.002);
    let pz = _tmpWorldPt.z + _tmpWorldNorm.z * (initScale * 0.65 + 0.002);

    if (preAgeFrac > 0) {
      const tPre = preAgeFrac * maxLife * 0.45;
      px += initVx * tPre;
      py += initVy * tPre - 0.16 * tPre * tPre;
      pz += initVz * tPre;
    }

    py = clamp(py, floorY, localSurfY - 0.025);
    const rHoriz = Math.hypot(px, pz);
    const maxR = WATER_RADIUS - 0.025;
    if (rHoriz > maxR && rHoriz > 1e-5) {
      px = (px / rHoriz) * maxR;
      pz = (pz / rHoriz) * maxR;
    }

    this.crumbAlive[idx] = 1;
    this.crumbPosX[idx] = px;
    this.crumbPosY[idx] = py;
    this.crumbPosZ[idx] = pz;
    this.crumbVelX[idx] = initVx;
    this.crumbVelY[idx] = initVy;
    this.crumbVelZ[idx] = initVz;
    this.crumbRotX[idx] = this.nextRand() * Math.PI * 2.0;
    this.crumbRotY[idx] = this.nextRand() * Math.PI * 2.0;
    this.crumbRotZ[idx] = this.nextRand() * Math.PI * 2.0;
    this.crumbSpin[idx] = (this.nextRand() - 0.5) * 4.2;
    this.crumbInitScale[idx] = initScale;
    this.crumbScale[idx] = initScale * Math.pow(life, 0.72);
    this.crumbLife[idx] = life;
    this.crumbMaxLife[idx] = maxLife;
    this.crumbPigmentIndex[idx] = cube.pigmentIndex;
  }

  private spawnCrumbOnCube(cube: DissolvingCubeState, preAgeFrac = 0): void {
    if (!cube.submerged || cube.submergeFraction < 0.35) return;
    const progress = clamp(1.0 - cube.mass, 0.0, 1.0);

    // Best-of-6 site-locked selection scored by evalCrystalPitActivity (favoring lower submerged edges!)
    let bestUx = 1;
    let bestUy = -1;
    let bestUz = 1;
    let bestScore = -1;
    let bestAct = 0;

    for (let k = 0; k < 6; k++) {
      const face = Math.floor(this.nextRand() * 6);
      const s1 = this.nextRand() * 2.0 - 1.0;
      const s2 = this.nextRand() * 2.0 - 1.0;
      const expBias = k < 4 ? 0.55 : 0.92;
      const u1 = Math.sign(s1) * Math.pow(Math.abs(s1), expBias);
      const u2 = Math.sign(s2) * Math.pow(Math.abs(s2), expBias);

      let cx = 0;
      let cy = 0;
      let cz = 0;
      if (face === 0) {
        cx = 1;
        cy = u1;
        cz = u2;
      } else if (face === 1) {
        cx = -1;
        cy = u1;
        cz = u2;
      } else if (face === 2) {
        cx = u1;
        cy = 1;
        cz = u2;
      } else if (face === 3) {
        cx = u1;
        cy = -1;
        cz = u2;
      } else if (face === 4) {
        cx = u1;
        cy = u2;
        cz = 1;
      } else {
        cx = u1;
        cy = u2;
        cz = -1;
      }

      const act = evalCrystalPitActivity(cx, cy, cz, progress, cube.seed);
      const score = act + this.nextRand() * 0.14;
      if (score > bestScore) {
        bestScore = score;
        bestAct = act;
        bestUx = cx;
        bestUy = cy;
        bestUz = cz;
      }
    }

    // Track running mean spall site activity for diagnostics & tests
    this.spallActivitySamples++;
    const blend = 1.0 / Math.min(64, this.spallActivitySamples);
    this.lastSpallActivityMean += (bestAct - this.lastSpallActivityMean) * blend;

    // 1. Detach primary mineral grain at the locked active corner/pit site
    this.emitSingleCrumbFromUnitSite(cube, bestUx, bestUy, bestUz, preAgeFrac, 1.0);

    // 2. Immediate Grain <-> Bubble Nucleation Coupling:
    //    Nucleate 1-2 nascent silver micro-bubbles directly inside the freshly exposed mineral pore!
    if (preAgeFrac === 0) {
      const pocketBubbles = this.nextRand() < 0.62 ? 2 : 1;
      for (let b = 0; b < pocketBubbles; b++) {
        this.spawnBubbleAtWorldPoint(
          _tmpWorldPt.x + (this.nextRand() - 0.5) * 0.006,
          _tmpWorldPt.y + (this.nextRand() - 0.5) * 0.006,
          _tmpWorldPt.z + (this.nextRand() - 0.5) * 0.006,
          _tmpWorldNorm.x,
          _tmpWorldNorm.y,
          _tmpWorldNorm.z,
          cube.slotIndex,
          0.0022,
          0.0050
        );
        this.crumbNucleatedBubbleCount++;
      }
    }

    // 3. Occasional fine companion salt grain
    if (
      preAgeFrac === 0 &&
      progress >= 0.05 &&
      progress <= 0.62 &&
      bestAct > 0.52 &&
      this.nextRand() < 0.22
    ) {
      const jx = bestUx + (this.nextRand() - 0.5) * 0.18;
      const jy = bestUy + (this.nextRand() - 0.5) * 0.18;
      const jz = bestUz + (this.nextRand() - 0.5) * 0.18;
      const mAbs = Math.max(Math.abs(jx), Math.abs(jy), Math.abs(jz), 1e-5);
      this.emitSingleCrumbFromUnitSite(
        cube,
        jx / mAbs,
        jy / mAbs,
        jz / mAbs,
        0,
        0.55 + this.nextRand() * 0.25
      );
    }
  }

  private seedInitialCrumbs(cube: DissolvingCubeState, count: number): void {
    for (let k = 0; k < count; k++) {
      this.spawnCrumbOnCube(cube, 0.25 + this.nextRand() * 0.65);
    }
    let live = 0;
    for (let i = 0; i < CRUMB_COUNT; i++) {
      if (this.crumbAlive[i] === 1) live++;
    }
    this.activeCrumbCount = live;
  }

  private stepCrumbs(dt: number): void {
    let totalEmitRate = 0;
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      const c = this.cubes[i];
      if (!c.active || !c.submerged || c.mass <= 0 || c.submergedSec < 0.22) continue;
      // Restrained, realistic crystalline salt grain shedding (~24..42 fine settling grains/sec)
      const cubeRate =
        (24.0 + 18.0 * Math.pow(c.mass, 0.35)) *
        c.submergeFraction *
        (1.0 + 0.22 * Math.abs(this.swirlAngularVel));
      totalEmitRate += cubeRate;
    }

    this.crumbEmitAccum += totalEmitRate * dt;
    const toSpawn = Math.min(10, Math.floor(this.crumbEmitAccum));
    this.crumbEmitAccum -= toSpawn;

    if (toSpawn > 0) {
      let spawned = 0;
      for (let pass = 0; pass < MAX_ACTIVE_CUBES && spawned < toSpawn; pass++) {
        for (let i = 0; i < MAX_ACTIVE_CUBES && spawned < toSpawn; i++) {
          const c = this.cubes[i];
          if (!c.active || !c.submerged || c.mass <= 0 || c.submergedSec < 0.22) continue;
          const share = Math.max(1, Math.ceil(toSpawn / MAX_ACTIVE_CUBES));
          for (let s = 0; s < share && spawned < toSpawn; s++) {
            this.spawnCrumbOnCube(c, 0);
            spawned++;
          }
        }
      }
    }

    const fluidVel = { vx: 0, vz: 0 };
    const maxR = WATER_RADIUS - 0.022;
    const topY = WATER_REST_Y - 0.026;
    const swirlAbs = Math.abs(this.swirlAngularVel);
    const t = this.simTime;
    let aliveCount = 0;
    let crumbBubbleBudget = 10;

    for (let i = 0; i < CRUMB_COUNT; i++) {
      if (this.crumbAlive[i] === 0) continue;

      const nextLife = this.crumbLife[i] - dt / this.crumbMaxLife[i];
      if (nextLife <= 0.005) {
        this.crumbAlive[i] = 0;
        this.crumbScale[i] = 0;
        continue;
      }

      this.crumbLife[i] = nextLife;
      const sc = this.crumbInitScale[i] * Math.pow(nextLife, 0.72);
      this.crumbScale[i] = sc;

      let x = this.crumbPosX[i];
      let y = this.crumbPosY[i];
      let z = this.crumbPosZ[i];

      this.evalFluidVelocityXZ(x, z, fluidVel);

      // Dense mineral salt grains settle promptly to the glass floor and gather into a tea-leaf Ekman spiral!
      const dxV = x - this.vortexCenterX;
      const dzV = z - this.vortexCenterZ;
      const rV = Math.hypot(dxV, dzV);
      const nearFloor = smoothstepCpu(BEAKER_INNER_FLOOR_Y + 0.18, BEAKER_INNER_FLOOR_Y + 0.01, y);
      let ekX = 0;
      let ekZ = 0;
      if (rV > 0.025 && this.ekmanStrength > 0.02) {
        const pull = -this.ekmanStrength * nearFloor * 0.42;
        ekX = (dxV / rV) * pull;
        ekZ = (dzV / rV) * pull;
      }

      const sinkTerminal =
        -(0.22 + sc * 26.0) + this.ekmanStrength * 0.14 * Math.exp(-rV * rV * 6.0);
      const flutter = Math.sin(t * (4.1 + (i % 9) * 0.41) + i * 1.7) * 0.024;
      const relaxXZ = 1.0 - Math.exp(-(5.4 + swirlAbs * 0.45) * dt);
      const relaxY = 1.0 - Math.exp(-5.2 * dt);

      this.crumbVelX[i] += (fluidVel.vx + ekX + flutter - this.crumbVelX[i]) * relaxXZ;
      this.crumbVelZ[i] += (fluidVel.vz + ekZ - flutter * 0.8 - this.crumbVelZ[i]) * relaxXZ;
      this.crumbVelY[i] += (sinkTerminal - this.crumbVelY[i]) * relaxY;

      x += this.crumbVelX[i] * dt;
      y += this.crumbVelY[i] * dt;
      z += this.crumbVelZ[i] * dt;

      const floorY = BEAKER_INNER_FLOOR_Y + sc * 0.85;
      if (y < floorY) {
        y = floorY;
        this.crumbVelY[i] = Math.max(0, -this.crumbVelY[i] * 0.06);
        const fDrag = Math.exp(-2.8 * dt);
        this.crumbVelX[i] *= fDrag;
        this.crumbVelZ[i] *= fDrag;
      } else if (y > topY) {
        y = topY;
        if (this.crumbVelY[i] > 0) this.crumbVelY[i] *= -0.15;
      }

      const rNew = Math.hypot(x, z);
      if (rNew > maxR && rNew > 1e-5) {
        const s = maxR / rNew;
        x *= s;
        z *= s;
      }

      const spinRate = this.crumbSpin[i] * (y <= floorY + 0.004 ? 0.22 : 1.0);
      this.crumbRotX[i] += spinRate * dt;
      this.crumbRotY[i] += spinRate * 0.78 * dt;
      this.crumbRotZ[i] += spinRate * 0.54 * dt;

      this.crumbPosX[i] = x;
      this.crumbPosY[i] = y;
      this.crumbPosZ[i] = z;

      // Live sinking & floor-resting mineral crumbs (crumbScale > 0.0055) shed occasional
      // delicate pinpoint rising micro-bubbles (r ~ 0.0028..0.0055) while dissolving!
      if (crumbBubbleBudget > 0 && sc > 0.0055) {
        const shedProb = dt * (1.35 + sc * 85.0);
        if (this.nextRand() < shedProb) {
          crumbBubbleBudget--;
          this.spawnBubbleAtWorldPoint(
            x,
            y + sc * 0.65,
            z,
            0.0,
            1.0,
            0.0,
            -1,
            0.0028,
            0.0055
          );
          this.crumbNucleatedBubbleCount++;
          this.floorCrumbBubbleCount++;
        }
      }

      aliveCount++;
    }

    this.activeCrumbCount = aliveCount;
  }

  // -------------------------------------------------------------------------
  // 2D Circular Gravity-Capillary Free-Surface Wave PDE
  // -------------------------------------------------------------------------
  private stepWavePde(dt: number): void {
    // Gentle non-repeating capillary micro-shimmer from effervescent surface tension
    this.waveAmbientTimer += dt;
    if (this.waveAmbientTimer > 0.45 && this.activeBubbleCount > 20) {
      this.waveAmbientTimer = 0;
      const ang = this.simTime * 2.3999632;
      const rr = (0.12 + 0.46 * fractCpu(this.simTime * 0.6180339)) * WATER_RADIUS;
      this.injectSplash(Math.cos(ang) * rr, Math.sin(ang) * rr, 0.0026, 0.12);
    }

    const substeps = 2;
    const c2 = 0.21; // CFL-safe (< 0.5)
    const atten = Math.exp(-dt * 2.15);

    for (let s = 0; s < substeps; s++) {
      for (let iy = 0; iy < WAVE_RES; iy++) {
        const row = iy * WAVE_RES;
        const yUp = Math.max(0, iy - 1) * WAVE_RES;
        const yDn = Math.min(WAVE_RES - 1, iy + 1) * WAVE_RES;

        for (let ix = 0; ix < WAVE_RES; ix++) {
          const idx = row + ix;
          if (this.waveInside[idx] === 0) {
            this.waveNext[idx] = 0;
            continue;
          }
          const hC = this.waveCurr[idx];
          const xL = Math.max(0, ix - 1);
          const xR = Math.min(WAVE_RES - 1, ix + 1);

          // Neumann dH/dn = 0 reflection at circular borosilicate glass wall
          const hL = this.waveInside[row + xL] ? this.waveCurr[row + xL] : hC;
          const hR = this.waveInside[row + xR] ? this.waveCurr[row + xR] : hC;
          const hU = this.waveInside[yUp + ix] ? this.waveCurr[yUp + ix] : hC;
          const hD = this.waveInside[yDn + ix] ? this.waveCurr[yDn + ix] : hC;

          const lap = hL + hR + hU + hD - 4.0 * hC;
          const vel = (hC - this.wavePrev[idx]) * atten;
          const next = hC + vel + c2 * lap - 0.011 * hC;
          this.waveNext[idx] = clamp(next, -0.055, 0.055);
        }
      }

      this.wavePrev.set(this.waveCurr);
      this.waveCurr.set(this.waveNext);
    }

    this.packWaveTexture();
  }

  private packWaveTexture(): void {
    const worldCellSize = (2.0 * WATER_RADIUS) / WAVE_RES;
    const invTwoDx = 1.0 / (2.0 * worldCellSize);
    const toHalf = THREE.DataUtils.toHalfFloat;

    for (let iy = 0; iy < WAVE_RES; iy++) {
      const row = iy * WAVE_RES;
      const yUp = Math.max(0, iy - 1) * WAVE_RES;
      const yDn = Math.min(WAVE_RES - 1, iy + 1) * WAVE_RES;

      for (let ix = 0; ix < WAVE_RES; ix++) {
        const idx = row + ix;
        const inside = this.waveInside[idx];
        const hC = inside ? this.waveCurr[idx] : 0;

        const xL = Math.max(0, ix - 1);
        const xR = Math.min(WAVE_RES - 1, ix + 1);
        const hL = this.waveInside[row + xL] ? this.waveCurr[row + xL] : hC;
        const hR = this.waveInside[row + xR] ? this.waveCurr[row + xR] : hC;
        const hU = this.waveInside[yUp + ix] ? this.waveCurr[yUp + ix] : hC;
        const hD = this.waveInside[yDn + ix] ? this.waveCurr[yDn + ix] : hC;

        const dHdx = inside ? (hR - hL) * invTwoDx : 0;
        const dHdz = inside ? (hD - hU) * invTwoDx : 0;

        const base = idx * 4;
        this.waveTexData[base] = toHalf(hC);
        this.waveTexData[base + 1] = toHalf(dHdx);
        this.waveTexData[base + 2] = toHalf(dHdz);
        this.waveTexData[base + 3] = toHalf(inside ? 1.0 : 0.0);
      }
    }
    this.waveTexture.needsUpdate = true;
  }

  // -------------------------------------------------------------------------
  // Multi-Pigment Kubelka-Munk & Beer-Lambert Bath Optics (Zero Muddy Brown!)
  // -------------------------------------------------------------------------
  private updateBathOptics(): void {
    // Pure laboratory distilled water baseline extinction (crystal-clear faint cool mineral tint)
    let extR = 0.068;
    let extG = 0.044;
    let extB = 0.038;

    let kmKr = 0;
    let kmKg = 0;
    let kmKb = 0;
    let kmSr = 0;
    let kmSg = 0;
    let kmSb = 0;
    let weightSum = 0;

    for (let k = 0; k < DISSOLVE_PIGMENT_CYCLE.length; k++) {
      const m = this.pigmentSoluteMass[k];
      if (m <= 1e-7) continue;
      const p = MINERAL_PALETTE[DISSOLVE_PIGMENT_CYCLE[k]];
      // Restrained Beer-Lambert molar extinction so overlapping complementary pigments stay luminous & translucent!
      const cScale = m * 0.24;
      extR += p.extinctionRgb[0] * cScale;
      extG += p.extinctionRgb[1] * cScale;
      extB += p.extinctionRgb[2] * cScale;

      kmKr += p.absorptionK[0] * m;
      kmKg += p.absorptionK[1] * m;
      kmKb += p.absorptionK[2] * m;
      kmSr += p.scatteringS[0] * m;
      kmSg += p.scatteringS[1] * m;
      kmSb += p.scatteringS[2] * m;
      weightSum += m;
    }

    this.bathExtinctionRgb.set(extR, extG, extB);

    if (weightSum > 1e-6) {
      const invW = 1.0 / weightSum;
      const kNorm: [number, number, number] = [kmKr * invW, kmKg * invW, kmKb * invW];
      const sNorm: [number, number, number] = [kmSr * invW, kmSg * invW, kmSb * invW];
      this.bathKM_K.set(kNorm[0], kNorm[1], kNorm[2]);
      this.bathKM_S.set(sNorm[0], sNorm[1], sNorm[2]);

      // Evaluate true 2-flux Kubelka-Munk glaze over studio-lit water backing
      const kmGlaze = evalKubelkaMunkCpu(kNorm, sNorm, Math.min(1.6, 0.35 + weightSum * 0.45), [
        0.52,
        0.56,
        0.58,
      ]);

      // Subtractive Beer-Lambert spectral passband transmittance through backlit laboratory solution:
      // Complementary mineral solutes (e.g., Realgar Amber + Azurite Prussian) pass their shared
      // Viridian/Sea-Teal optical window instead of averaging linearly into muddy brown!
      const invExtNorm = 1.0 / Math.max(weightSum * 0.24, 1e-6);
      const specExtR = Math.max(0, extR - 0.068) * invExtNorm;
      const specExtG = Math.max(0, extG - 0.044) * invExtNorm;
      const specExtB = Math.max(0, extB - 0.038) * invExtNorm;
      const optDepth = Math.min(0.92, 0.34 + weightSum * 0.20);
      const beerR = 0.84 * Math.exp(-specExtR * optDepth);
      const beerG = 0.88 * Math.exp(-specExtG * optDepth);
      const beerB = 0.90 * Math.exp(-specExtB * optDepth);

      let rMix = beerR * 0.62 + kmGlaze[0] * 0.38;
      let gMix = beerG * 0.62 + kmGlaze[1] * 0.38;
      let bMix = beerB * 0.62 + kmGlaze[2] * 0.38;

      const luma = 0.2126 * rMix + 0.7152 * gMix + 0.0722 * bMix;
      const targetMinLuma = 0.14;
      if (luma < targetMinLuma && luma > 1e-5) {
        const lift = targetMinLuma / luma;
        rMix *= lift;
        gMix *= lift;
        bMix *= lift;
      }
      // Gentle chroma preservation when blending multiple distinct minerals
      const chromaBoost = 1.28;
      const newLuma = 0.2126 * rMix + 0.7152 * gMix + 0.0722 * bMix;
      rMix = clamp(newLuma + (rMix - newLuma) * chromaBoost, 0.02, 0.94);
      gMix = clamp(newLuma + (gMix - newLuma) * chromaBoost, 0.02, 0.94);
      bMix = clamp(newLuma + (bMix - newLuma) * chromaBoost, 0.02, 0.94);

      this.bathTintRgb.set(rMix, gMix, bMix);
      this.bathScatterRgb.set(rMix * 0.88, gMix * 0.90, bMix * 0.92);
    } else {
      this.bathKM_K.set(0.02, 0.02, 0.02);
      this.bathKM_S.set(0.05, 0.05, 0.05);
      this.bathTintRgb.set(0.68, 0.78, 0.80);
      this.bathScatterRgb.set(0.10, 0.14, 0.15);
    }
  }

  /**
   * Populates up to `maxCount` (default `MAX_CRUMB_EMITTERS = 8`) heaviest active sinking /
   * floor-dissolving mineral crumbs into pre-allocated uniform buffers (strictly zero GC)
   * so the GPU schlieren compute pass trails refractive tendrils behind falling crumbs.
   */
  collectActiveCrumbEmitters(
    outPosScale: readonly THREE.Vector4[],
    outColor: readonly THREE.Vector3[],
    maxCount = Math.min(MAX_CRUMB_EMITTERS, outPosScale.length, outColor.length)
  ): number {
    const cap = Math.min(MAX_CRUMB_EMITTERS, maxCount);
    let count = 0;

    for (let i = 0; i < CRUMB_COUNT; i++) {
      if (this.crumbAlive[i] === 0) continue;
      const sc = this.crumbScale[i];
      const life = this.crumbLife[i];
      if (sc <= 0.0048 || life <= 0.08) continue;

      // Favor heavy actively sinking crumbs and vigorous fresh floor-dissolving mineral chunks
      const fallingBoost = this.crumbPosY[i] > BEAKER_INNER_FLOOR_Y + 0.035 ? 1.28 : 1.0;
      const score = sc * (0.72 + 0.52 * life) * fallingBoost;

      if (count < cap) {
        let pos = count;
        while (pos > 0 && score > this._emitterScores[pos - 1]) {
          this._emitterScores[pos] = this._emitterScores[pos - 1];
          this._emitterIndices[pos] = this._emitterIndices[pos - 1];
          pos--;
        }
        this._emitterScores[pos] = score;
        this._emitterIndices[pos] = i;
        count++;
      } else if (score > this._emitterScores[cap - 1]) {
        let pos = cap - 1;
        while (pos > 0 && score > this._emitterScores[pos - 1]) {
          this._emitterScores[pos] = this._emitterScores[pos - 1];
          this._emitterIndices[pos] = this._emitterIndices[pos - 1];
          pos--;
        }
        this._emitterScores[pos] = score;
        this._emitterIndices[pos] = i;
      }
    }

    for (let j = 0; j < count; j++) {
      const idx = this._emitterIndices[j];
      outPosScale[j].set(
        this.crumbPosX[idx],
        this.crumbPosY[idx],
        this.crumbPosZ[idx],
        this.crumbScale[idx]
      );
      const pigKey = DISSOLVE_PIGMENT_CYCLE[this.crumbPigmentIndex[idx]] ?? DISSOLVE_PIGMENT_CYCLE[0];
      const rgb = MINERAL_PALETTE[pigKey].rInfLinear;
      outColor[j].set(rgb[0], rgb[1], rgb[2]);
    }
    for (let j = count; j < cap; j++) {
      outPosScale[j].set(0, BEAKER_INNER_FLOOR_Y, 0, 0);
      outColor[j].set(0, 0, 0);
    }

    return count;
  }

  getTotalSolidMass(): number {
    let sum = 0;
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      if (this.cubes[i].active) sum += this.cubes[i].mass;
    }
    return sum;
  }

  /** Bath concentration in cube-equivalent solute mass per unit beaker bath volume. */
  getBathConcentration(): number {
    return this.bathSoluteMass;
  }

  getTelemetry(): Day30TelemetryState {
    let activeCubeCount = 0;
    let solidSum = 0;
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      if (this.cubes[i].active && this.cubes[i].mass > 0) {
        activeCubeCount++;
        solidSum += this.cubes[i].mass;
      }
    }
    return {
      activeCubeCount,
      totalDissolvedCount: this.totalDissolvedCount,
      meanCubeMass: activeCubeCount > 0 ? Number((solidSum / activeCubeCount).toFixed(4)) : 0,
      activeBubbles: this.activeBubbleCount,
      surfaceBubbles: this.surfaceBubbleCount,
      activeCrumbs: this.activeCrumbCount,
      swirlAngularVel: Number(this.swirlAngularVel.toFixed(4)),
      bathConcentration: Number(this.bathSoluteMass.toFixed(4)),
    };
  }

  dispose(): void {
    this.waveTexture.dispose();
  }
}
