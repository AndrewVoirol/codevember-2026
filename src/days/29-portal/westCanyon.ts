import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  atan,
  clamp,
  cos,
  dot,
  exp,
  float,
  floor,
  fract,
  length,
  max,
  min,
  mix,
  normalize,
  pow,
  reflect,
  sin,
  smoothstep,
  sqrt,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { MINERAL_PALETTE } from '../../core/palette';
import type { PortalFaceId } from './portalWorlds';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

export interface WestPortalSharedHelpers {
  uCamLocal: any;
  uTime: any;
  uHoverWest: any;
  uPointerWest: any;
  buildPortalLocalRayNodes: (
    faceId: PortalFaceId,
    uCamLocal: any
  ) => { ro: any; rd: any; edgeAo: any };
  mineralToothFbm: (p: any, scale: any) => any;
}

// ---------------------------------------------------------------------------
// Shared Architectural & Geological Constants (Strict 1:1 CPU / GPU Parity)
// ---------------------------------------------------------------------------

const TWO_PI = Math.PI * 2;

/** Deep canyon chasm river elevation (4.65 m below threshold sill). */
export const WEST_GORGE_WATER_Y = -6.4;

/**
 * Recessed left-cliff calcified travertine catch-basin & turquoise waterfall pool.
 * Positioned deeply inside the carved left grotto (x = -2.14 m, outer lip <= -1.26 m)
 * so at least 0.45 m of open chasm air separates the travertine rim from the bridge cables (x >= -0.80 m).
 */
export const WEST_POOL_X = -2.14;
export const WEST_POOL_Z = 4.18;
export const WEST_POOL_WATER_Y = -2.06;
export const WEST_POOL_OUTER_R = 0.86;
export const WEST_POOL_INNER_R = 0.72;

/** Carved upper-left cliff spillway notch feeding the free-falling waterfall sheet. */
const FALL_UPPER_LIP_X = -2.32;
const FALL_UPPER_Z = 4.18;
const FALL_UPPER_TOP_Y = 0.62;
const FALL_UPPER_BOT_Y = WEST_POOL_WATER_Y;

/** Lower spillover cascade from the travertine rimstone lip down to the -6.40 m gorge river. */
const FALL_LOWER_LIP_X = -1.3;
const FALL_LOWER_Z = 4.24;
const FALL_LOWER_TOP_Y = -2.08;
const FALL_LOWER_BOT_Y = WEST_GORGE_WATER_Y;

/** Twin foreground forged blackened-iron cable mooring capstans on the cliffhead landing. */
export const WEST_CAPSTAN_X = 1.08;
export const WEST_CAPSTAN_Z = 0.48;
const LANDING_TOP_Y = -1.75;

/**
 * Watertight gravity catenary timber-and-iron suspension bridge geometry constants:
 * - Near stanchions at z = 0.96 m sit squarely on chiseled stone piers inside the z <= 1.14 m cliffhead slab.
 * - Far anchor bollards at z = 11.20 m sit squarely on the z >= 11.02 m sanctuary promontory below column height.
 */
export const WEST_BRIDGE_Z0 = 1.1;
export const WEST_BRIDGE_Z1 = 11.06;
const BRIDGE_SPAN = WEST_BRIDGE_Z1 - WEST_BRIDGE_Z0; // 9.96 m
const BRIDGE_DECK_HALF_W = 0.68;
export const WEST_BRIDGE_TOWER_X = 0.88;
export const WEST_STANCHION_NEAR_Z = 0.96;
export const WEST_STANCHION_FAR_Z = 11.2;
const BRIDGE_CABLE_SPAN = WEST_STANCHION_FAR_Z - WEST_STANCHION_NEAR_Z; // 10.24 m
const PLANK_PITCH = 0.24;
const HANGER_PITCH = 0.64;

/** Far sunlit Petra / Nabataean rock-cut cliff sanctuary constants. */
export const WEST_SANCTUARY_FACE_Z = 13.45;
const TERRACE_TOP_Y = -1.62;

// ---------------------------------------------------------------------------
// Pure Analytical CPU Helpers (Exact 1:1 Parity with TSL Helpers Below)
// ---------------------------------------------------------------------------

function clampCpu(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function smoothstepCpu(e0: number, e1: number, x: number): number {
  const t = clampCpu((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function invSmoothstepCpu(e0: number, e1: number, x: number): number {
  return 1 - smoothstepCpu(e0, e1, x);
}

/** Algebraic rational bell curve 1 / (1 + x^2 + 0.5 x^4) avoiding exp() inside inner loops. */
function bellCpu(x: number): number {
  const x2 = x * x;
  return 1 / (1 + x2 + 0.5 * x2 * x2);
}

/** Fast bounded rational step tanh-like terrace shaper x / sqrt(1 + x^2) (|d/dx| <= 1). */
function softSignCpu(x: number): number {
  return x / Math.sqrt(1 + x * x);
}

function sdBox3Cpu(
  px: number,
  py: number,
  pz: number,
  bx: number,
  by: number,
  bz: number
): number {
  const qx = Math.abs(px) - bx;
  const qy = Math.abs(py) - by;
  const qz = Math.abs(pz) - bz;
  return (
    Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) +
    Math.min(Math.max(qx, Math.max(qy, qz)), 0)
  );
}

function sdCapsuleCpu(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  r: number
): number {
  const pax = px - ax;
  const pay = py - ay;
  const paz = pz - az;
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const h = clampCpu(
    (pax * bax + pay * bay + paz * baz) / Math.max(1e-6, bax * bax + bay * bay + baz * baz),
    0,
    1
  );
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - r;
}

function sminCpu(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/** Catenary bridge deck elevation y_deck(z) dipping in mid-span and rising to -1.62 m at the cliff sanctuary. */
export function evalBridgeDeckYCpu(pz: number): number {
  const s = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
  return -1.75 + 0.13 * s - 0.42 * 4.0 * s * (1.0 - s);
}

/**
 * Main suspension cable elevation y_cable(z) connecting foreground stanchion saddles (-0.62 m at z = 0.96)
 * to compact far stone-pier anchor bollards (-0.98 m at z = 11.20, keeping the Petra columns unobstructed).
 */
export function evalBridgeCableYCpu(pz: number): number {
  const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
  return -0.62 - 0.36 * sc - 0.86 * 4.0 * sc * (1.0 - sc);
}

/** Wind-stabilized Roebling cradled cable half-width x_cable(z): 0.88 m at stone piers narrowing to 0.72 m at mid-span. */
export function evalBridgeCableXCpu(pz: number): number {
  const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
  return WEST_BRIDGE_TOWER_X - 0.16 * 4.0 * sc * (1.0 - sc);
}

/** Cradled bridge deck half-width x_deck(z): 0.68 m at stone abutments waisting gently to 0.60 m at mid-span. */
export function evalBridgeDeckHalfWCpu(pz: number): number {
  const s = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
  return BRIDGE_DECK_HALF_W - 0.08 * 4.0 * s * (1.0 - s);
}

/**
 * World 3 — West (`-X`): Vertiginous Catenary Timber-and-Iron Suspension Bridge,
 * Recessed Travertine Waterfall Grotto, Fracture-Cleaved Sandstone Arch,
 * and Sunlit Petra Rock-Cut Cliff Sanctuary over a 6.4 m Deep Gorge.
 *
 * Exact 1:1 CPU mirror of GPU `westCanyonParts`.
 */
export function evalWestCanyonSdfCpu(
  px: number,
  py: number,
  pz: number,
  timeSec = 0
): number {
  const swayBase = timeSec === 0 ? 0 : 0.016 * Math.sin(timeSec * 1.12);

  let dWater = py - WEST_GORGE_WATER_Y;
  let dSandstone = 1e4;
  let dLimestone = 1e4;
  let dTimber = 1e4;
  let dIron = 1e4;

  // 1. Stratified fracture-jointed Navajo sandstone slot canyon walls & 45° corner spurs
  const depthRamp = smoothstepCpu(0.0, 1.85, pz);
  const gorgeCurveX = depthRamp * (0.24 * Math.sin(pz * 0.21 - 0.22));
  const relX = px - gorgeCurveX;

  // Stepped sedimentary cliff benches (bounded |grad| <= 0.35)
  const bedCoord = py * 2.15 + pz * 0.14 - px * 0.07;
  const strataBench =
    0.068 * softSignCpu(2.2 * Math.sin(bedCoord)) +
    0.024 * Math.sin(bedCoord * 1.9 + 0.6) +
    0.036 * Math.cos(pz * 1.05 + 0.32 * Math.sin(py * 0.8));

  const sweepWave =
    depthRamp * (0.18 * Math.cos(pz * 0.24) + 0.11 * Math.sin(py * 0.52 + pz * 0.15));

  // Angular chiseled canyon-wall buttresses framing 225° SW & 315° NW 45° corners cleanly
  const sideR = smoothstepCpu(-0.15, 0.55, relX);
  const sideL = smoothstepCpu(-0.15, 0.55, -relX);
  const zR = (pz - 3.22) / 1.06;
  const zL = (pz - 2.62) / 0.92;
  const finFacetR = 0.84 + 0.16 * softSignCpu(2.0 * Math.sin(py * 1.65 + 0.4));
  const finFacetL = 0.84 + 0.16 * softSignCpu(2.0 * Math.cos(py * 1.65 - 0.3));
  const finPinch =
    sideR * 0.5 * bellCpu(zR) * finFacetR + sideL * 0.38 * bellCpu(zL) * finFacetL;

  // Deeply carved left-cliff waterfall & travertine pool grotto around z = 4.18, x < 0
  // Pushes solid left wall back to x ~ -3.2 m so the entire travertine terrace sits >= 0.45 m clear of the bridge!
  const poolAlcoveBell = bellCpu((pz - WEST_POOL_Z) / 1.38);
  const leftAlcoveRecess =
    sideL *
    poolAlcoveBell *
    smoothstepCpu(-3.8, -2.1, py) *
    invSmoothstepCpu(0.95, 1.85, py) *
    1.46;

  // Carved upper-left sandstone spillway notch (y > +0.42 m at z ~ 4.18 m) feeding the waterfall
  const spillwayBell = bellCpu((pz - FALL_UPPER_Z) / 0.24);
  const spillwayNotch = sideL * spillwayBell * smoothstepCpu(0.38, 0.68, py) * 0.62;

  const mouthOpen = 0.78 / (1 + Math.max(0, pz) * 0.65);
  const rimT = Math.max(0, py - 2.95);
  const skyFlare = rimT * 0.95 + rimT * rimT * 0.62;
  const deepGorgeNarrow = smoothstepCpu(-2.4, -5.8, py) * 0.32;
  const amphitheaterOpen = smoothstepCpu(6.4, 11.0, pz) * 2.95;

  const canyonHalfW =
    1.78 +
    mouthOpen +
    sweepWave +
    strataBench +
    skyFlare +
    amphitheaterOpen +
    leftAlcoveRecess +
    spillwayNotch -
    finPinch -
    deepGorgeNarrow;

  const dWalls = (canyonHalfW - Math.abs(relX)) * 0.86;
  dSandstone = dWalls;
  let dBest = Math.min(dWater, dSandstone);

  // 2. Foreground Cliffhead Flagstone Landing, Masonry Tower Piers & Twin Forged-Iron Capstans (z <= 1.55)
  if (pz - 1.55 < dBest + 0.04) {
    // Extended top flagstone slab spanning z = -0.02 .. +1.14 m so near bridge stanchions (z = 0.96) sit 100% on stone!
    const lipChisel = 0.018 * Math.sin(px * 3.2) + 0.01 * Math.cos(px * 7.5);
    const dSlabTop =
      sdBox3Cpu(px, py + 1.845, pz - 0.56, 1.66, 0.095, 0.58 + lipChisel) * 0.94 - 0.012;
    const dSlabCorbel = sdBox3Cpu(px, py + 2.06, pz - 0.48, 1.54, 0.14, 0.5) - 0.016;
    const cliffButtressX = 1.58 + 0.06 * Math.sin(py * 2.6);
    const dCliffAbutment =
      sdBox3Cpu(px, py + 4.35, pz - 0.36, cliffButtressX, 2.25, 0.5) - 0.03;

    // Dressed stone bridge-tower plinths at (±0.88, -1.75..-1.63, 0.96) anchoring the near iron stanchions
    const dNearStonePier =
      sdBox3Cpu(
        Math.abs(px) - WEST_BRIDGE_TOWER_X,
        py + 1.69,
        pz - WEST_STANCHION_NEAR_Z,
        0.115,
        0.06,
        0.115
      ) - 0.008;

    // Recessed wrought-iron bridge sill beam flush against the cliff lip at z = 1.10 m
    const dSillIron =
      sdBox3Cpu(px, py + 1.775, pz - WEST_BRIDGE_Z0, 0.74, 0.028, 0.036) - 0.005;

    dLimestone = Math.min(dLimestone, Math.min(dSlabTop, Math.min(dSlabCorbel, dNearStonePier)));
    dSandstone = Math.min(dSandstone, dCliffAbutment);
    dIron = Math.min(dIron, dSillIron);

    // Twin lathe-turned forged blackened-iron cable mooring capstans at (±1.08, -1.75..-1.26, 0.48)
    const cx = Math.abs(px) - WEST_CAPSTAN_X;
    const cz = pz - WEST_CAPSTAN_Z;
    const cRad = Math.hypot(cx, cz);
    const ch = py - LANDING_TOP_Y;
    if (cRad - 0.28 < dBest + 0.04 && ch > -0.1 && ch < 0.62) {
      const dCapBase = Math.max(cRad - 0.21, Math.abs(ch - 0.028) - 0.028) - 0.006;
      const waist = ch - 0.195;
      const coilGroove = 0.0022 * Math.sin(ch * 86.0);
      const drumR = 0.116 + 0.42 * waist * waist + coilGroove;
      const dCapDrum = Math.max((cRad - drumR) * 0.88, Math.abs(ch - 0.195) - 0.145);
      const dCapHead = Math.max(cRad - 0.165, Math.abs(ch - 0.365) - 0.028) - 0.006;
      const dCapDome = Math.hypot(cRad * 0.92, (ch - 0.412) * 1.45) * 0.72 - 0.07;
      const dCapstan = Math.min(dCapBase, Math.min(dCapDrum, Math.min(dCapHead, dCapDome)));
      dIron = Math.min(dIron, dCapstan);
    }

    // Taut diagonal iron back-stay anchor cables from capstan drum waist (±1.08, -1.55, 0.48)
    // cleanly into the forged collar ring on the near stanchion (±0.88, -0.62, 0.96)
    const dBackStay = sdCapsuleCpu(
      Math.abs(px),
      py,
      pz,
      WEST_CAPSTAN_X,
      -1.55,
      WEST_CAPSTAN_Z,
      WEST_BRIDGE_TOWER_X,
      -0.62,
      WEST_STANCHION_NEAR_Z,
      0.017
    );
    dIron = Math.min(dIron, dBackStay);

    dBest = Math.min(dWater, Math.min(dSandstone, Math.min(dLimestone, dIron)));
  }

  // 3. Watertight Gravity Catenary Timber-and-Iron Suspension Bridge (z = 0.96 .. 11.20 m)
  const yDeckApprox = evalBridgeDeckYCpu(pz);
  const yCableApprox = evalBridgeCableYCpu(pz);
  const xCableApprox = evalBridgeCableXCpu(pz);
  const dBridgeEnv = Math.max(
    Math.abs(px) - (xCableApprox + 0.12),
    Math.max(
      Math.abs(pz - 6.08) - 5.26,
      Math.max((yDeckApprox - 0.31 - py) * 0.92, (py - (yCableApprox + 0.16)) * 0.9)
    )
  );
  if (dBridgeEnv < dBest + 0.04) {
    const sSpan = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
    const swayX = Math.sin(Math.PI * sSpan) * swayBase;
    const bx = px - swayX;
    const absBx = Math.abs(bx);

    const yDeck = yDeckApprox;
    const deckSlope = (0.13 - 1.68 * (1.0 - 2.0 * sSpan)) / BRIDGE_SPAN;
    const deckCos = 1 / Math.sqrt(1 + deckSlope * deckSlope);

    // Individual weathered cedar planks (pitch = 0.24 m, 4.0 cm open air gap between slats)
    const plankIdx = Math.floor((pz - WEST_BRIDGE_Z0) / PLANK_PITCH + 0.5);
    const plankCenterZ = clampCpu(
      plankIdx * PLANK_PITCH + WEST_BRIDGE_Z0,
      WEST_BRIDGE_Z0 + 0.09,
      WEST_BRIDGE_Z1 - 0.09
    );
    const dzPlank = pz - plankCenterZ;
    const plankHash = Math.sin(plankIdx * 19.37);
    const xDeckNow = evalBridgeDeckHalfWCpu(pz);
    const plankW = xDeckNow + 0.01 * plankHash;
    const plankYOff = 0.0035 * Math.cos(plankIdx * 11.13);
    const dPlank =
      sdBox3Cpu(bx, (py - (yDeck + plankYOff)) * deckCos, dzPlank, plankW, 0.025, 0.098) * 0.96 -
      0.004;

    // Twin longitudinal underside timber stringer beams supporting the planks
    const dStringers =
      sdBox3Cpu(
        absBx - (xDeckNow - 0.13),
        (py - (yDeck - 0.054)) * deckCos,
        pz - 6.08,
        0.04,
        0.032,
        4.98
      ) *
        0.96 -
      0.004;
    dTimber = Math.min(dTimber, Math.min(dPlank, dStringers));

    // Twin main Roebling-cradled catenary forged-iron suspension cables + mid-height safety wire
    const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
    const yCable = yCableApprox;
    const xCable = xCableApprox;
    const cableSlopeY = (-0.36 - 3.44 * (1.0 - 2.0 * sc)) / BRIDGE_CABLE_SPAN;
    const cableSlopeX = (-0.64 * (1.0 - 2.0 * sc)) / BRIDGE_CABLE_SPAN;
    const cableCos = 1 / Math.sqrt(1 + cableSlopeY * cableSlopeY + cableSlopeX * cableSlopeX);
    const zInCableSpan = Math.max(WEST_STANCHION_NEAR_Z - pz, pz - WEST_STANCHION_FAR_Z);

    const dMainCable = Math.max(
      Math.hypot((absBx - xCable) * 0.98, (py - yCable) * cableCos) - 0.026,
      zInCableSpan
    );
    // Mid-wire converges strictly onto xCable (= 0.88) at both stanchions (sc = 0 & sc = 1) so ZERO severed ends protrude!
    const midCradle = 4.0 * sc * (1.0 - sc);
    const xMidWire = xCable - (xCable - (0.52 * xCable + 0.48 * xDeckNow)) * midCradle;
    const yMidWire = 0.52 * yCable + 0.48 * (yDeck + 0.08);
    const dMidWire = Math.max(
      Math.hypot((absBx - xMidWire) * 0.98, (py - yMidWire) * cableCos) - 0.013,
      zInCableSpan
    );

    // Near (z = 0.96) & Far (z = 11.20) forged-iron stanchion posts with base flanges, cable collars & finials
    const nearPostR = Math.hypot(absBx - WEST_BRIDGE_TOWER_X, pz - WEST_STANCHION_NEAR_Z);
    const dNearFlange =
      sdBox3Cpu(
        absBx - WEST_BRIDGE_TOWER_X,
        py + 1.615,
        pz - WEST_STANCHION_NEAR_Z,
        0.072,
        0.018,
        0.072
      ) - 0.004;
    const dNearCollar = Math.max(nearPostR - 0.054, Math.abs(py - -0.62) - 0.022) - 0.004;
    const dNearShaft = Math.max(nearPostR - 0.042, Math.max(-1.64 - py, py - -0.57));
    const dNearBall = Math.hypot(nearPostR, py - -0.54) - 0.06;
    const dNearPost = Math.min(
      Math.min(dNearFlange, dNearCollar),
      Math.min(dNearShaft, dNearBall)
    );

    // Compact far iron anchor bollards seated on the far stone promontory (tops at -0.91 m, below Petra columns!)
    const farPostR = Math.hypot(absBx - WEST_BRIDGE_TOWER_X, pz - WEST_STANCHION_FAR_Z);
    const dFarFlange =
      sdBox3Cpu(
        absBx - WEST_BRIDGE_TOWER_X,
        py + 1.545,
        pz - WEST_STANCHION_FAR_Z,
        0.07,
        0.018,
        0.07
      ) - 0.004;
    const dFarShaft = Math.max(farPostR - 0.042, Math.max(-1.57 - py, py - -0.94));
    const dFarBall = Math.hypot(farPostR, py - -0.91) - 0.056;
    const dFarPost = Math.min(dFarFlange, Math.min(dFarShaft, dFarBall));

    // Inclined forged-iron hanger rods connecting main cable to cradled deck edge + underside plumb-weights
    const hIdx = Math.floor((pz - 1.58) / HANGER_PITCH + 0.5);
    const hZ = clampCpu(hIdx * HANGER_PITCH + 1.58, 1.58, 10.54);
    const yCabH = evalBridgeCableYCpu(hZ);
    const xCabH = evalBridgeCableXCpu(hZ);
    const yDeckH = evalBridgeDeckYCpu(hZ);
    const xDeckH = evalBridgeDeckHalfWCpu(hZ);
    const dHangerUpper = sdCapsuleCpu(absBx, py, pz, xCabH, yCabH, hZ, xDeckH, yDeckH, hZ, 0.01);
    const dHangerDrop = sdCapsuleCpu(
      absBx,
      py,
      pz,
      xDeckH,
      yDeckH,
      hZ,
      xDeckH,
      yDeckH - 0.22,
      hZ,
      0.009
    );
    const dHangerRod = Math.min(dHangerUpper, dHangerDrop);

    const xTurn = 0.5 * (xCabH + xDeckH);
    const yTurn = 0.5 * (yCabH + yDeckH);
    const turnR = Math.hypot(absBx - xTurn, pz - hZ);
    const dTurnbuckle = Math.max(turnR - 0.02, Math.abs(py - yTurn) - 0.044) - 0.004;
    const plumbR = Math.hypot(absBx - xDeckH, pz - hZ);
    const dPlumbBob = Math.hypot(plumbR * 0.95, (py - (yDeckH - 0.22)) * 0.74) * 0.84 - 0.031;

    dIron = Math.min(
      dIron,
      Math.min(
        dMainCable,
        Math.min(
          dMidWire,
          Math.min(
            dNearPost,
            Math.min(dFarPost, Math.min(dHangerRod, Math.min(dTurnbuckle, dPlumbBob)))
          )
        )
      )
    );
    dBest = Math.min(dBest, Math.min(dTimber, dIron));
  }

  // 4. Recessed Left-Cliff Natural Sandstone Grotto, Low Calcified Travertine Rimstone Lip & Turquoise Pool
  //    (Strictly x <= -1.25 m, >= 0.45 m clear of the suspension bridge!)
  const dPoolZoneBound = Math.max(px - -1.05, Math.abs(pz - WEST_POOL_Z) - 1.65);
  if (dPoolZoneBound < dBest + 0.05) {
    const pDxMain = (px - WEST_POOL_X) * 1.04;
    const pDzMain = (pz - WEST_POOL_Z) * 0.88;
    const rMain = Math.hypot(pDxMain, pDzMain);

    const rNorthLobe = Math.hypot((px - (WEST_POOL_X - 0.14)) * 1.1, pz - (WEST_POOL_Z + 0.68));
    const rSouthLobe = Math.hypot((px - (WEST_POOL_X - 0.12)) * 1.1, pz - (WEST_POOL_Z - 0.64));

    const stepFlute = 0.022 * softSignCpu(2.4 * Math.sin(py * 11.0 + pz * 2.5));
    const corbelBack = 0.44 * smoothstepCpu(-2.12, -3.55, py);

    // Rugged stratified sandstone rock shelf cradling the basin from below (never a tall white porcelain tank!)
    const dRockBenchMain =
      Math.max(
        rMain - (WEST_POOL_OUTER_R + 0.04 - corbelBack + stepFlute),
        Math.max(-3.55 - py, py - (WEST_POOL_WATER_Y - 0.2))
      ) *
        0.85 -
      0.035;
    const dLowerLobeA =
      Math.max(
        rNorthLobe - (0.68 - corbelBack * 0.8 + stepFlute),
        Math.max(-3.65 - py, py - (WEST_POOL_WATER_Y - 0.34))
      ) *
        0.85 -
      0.035;
    const dLowerLobeB =
      Math.max(
        rSouthLobe - (0.66 - corbelBack * 0.8 + stepFlute),
        Math.max(-3.6 - py, py - (WEST_POOL_WATER_Y - 0.44))
      ) *
        0.85 -
      0.035;
    const dGrottoBench = sminCpu(dRockBenchMain, Math.min(dLowerLobeA, dLowerLobeB), 0.14);

    // Low 24 cm scalloped calcified travertine rimstone lip crowning the water edge (-2.28 .. -2.025 m)
    const rimWave = 0.018 * Math.sin(pz * 5.2 + px * 3.8);
    const dRimRingSolid =
      Math.max(
        rMain - (WEST_POOL_OUTER_R + rimWave),
        Math.max(WEST_POOL_WATER_Y - 0.24 - py, py - (WEST_POOL_WATER_Y + 0.032 + rimWave * 0.4))
      ) *
        0.86 -
      0.024;

    const dBowlHollow = Math.max(
      rMain - WEST_POOL_INNER_R,
      WEST_POOL_WATER_Y - 0.46 + 0.18 * (rMain * rMain) - py
    );
    dSandstone = Math.max(sminCpu(dSandstone, dGrottoBench, 0.12), -dBowlHollow);
    dLimestone = Math.min(dLimestone, Math.max(dRimRingSolid, -dBowlHollow));

    // Turquoise catch-basin water surface at y = -2.06 m nestled inside the sculpted rimstone lip
    const dCatchWater = Math.max(py - WEST_POOL_WATER_Y, rMain - (WEST_POOL_INNER_R + 0.03));
    dWater = Math.min(dWater, dCatchWater);

    // Broad stepped canyon-rim sandstone bench along the upper grotto wall with carved V-cleft spillway (zero Lego block!)
    const benchTaper = 0.55 * smoothstepCpu(0.55, -0.35, py);
    const benchEdgeWave = 0.08 * Math.sin(pz * 1.9 + 0.4) + 0.04 * softSignCpu(2.5 * Math.cos(pz * 3.8));
    const dSpillBench =
      sdBox3Cpu(
        px + 2.68 + benchTaper - benchEdgeWave,
        py - 0.34,
        pz - FALL_UPPER_Z,
        0.46,
        0.38,
        1.38
      ) *
        0.84 -
      0.06;
    const dSpillCut =
      sdBox3Cpu(px + 2.28, py - 0.58, pz - FALL_UPPER_Z, 0.32, 0.2, 0.16 + 0.08 * Math.max(0, py - 0.45)) -
      0.02;
    dSandstone = Math.max(sminCpu(dSandstone, dSpillBench, 0.14), -dSpillCut);

    dBest = Math.min(dWater, Math.min(dSandstone, Math.min(dLimestone, dBest)));
  }

  // 5. Rugged Fracture-Cleaved Natural Sandstone Arch (z ~ 5.42 m, 1.24 m behind the waterfall!)
  const dArchEnv = Math.max(Math.abs(pz - 5.42) - 1.08, -0.75 - py);
  if (dArchEnv < dBest + 0.05) {
    const ax = px;
    const az = pz - 5.42;
    const dxArch = ax - 0.48;
    const archRiseRight = 0.15 * clampCpu(ax, -2.2, 2.2);
    const archSpineY = 0.84 + archRiseRight - 0.165 * dxArch * dxArch;

    const stepBlock =
      0.044 * softSignCpu(3.6 * Math.sin(ax * 2.05 - py * 0.6)) +
      0.024 * softSignCpu(3.2 * Math.cos(ax * 4.3 + az * 1.9));
    const cleavageNotch = 0.022 * (0.5 + 0.5 * Math.cos(ax * 5.2 + py * 1.8));
    const zFacet = 0.036 * softSignCpu(3.2 * Math.cos(ax * 2.8 - az * 1.8));

    const dSlabMain =
      sdBox3Cpu(
        ax,
        py - archSpineY + stepBlock,
        az - 0.045 * Math.sin(ax * 1.3),
        3.6,
        0.22 - cleavageNotch,
        0.31 + zFacet
      ) - 0.012;
    const dSlabUpper =
      sdBox3Cpu(
        ax - 0.16,
        py - (archSpineY + 0.28) - stepBlock * 0.65,
        az + 0.07,
        3.4,
        0.175 - cleavageNotch * 0.5,
        0.24 - zFacet * 0.4
      ) - 0.012;
    const dSlabUnderRib =
      sdBox3Cpu(
        ax + 0.14,
        py - (archSpineY - 0.22) + stepBlock * 0.55,
        az - 0.06,
        3.45,
        0.115,
        0.2
      ) - 0.012;

    const dArch = Math.min(dSlabMain, Math.min(dSlabUpper, dSlabUnderRib)) * 0.82;
    dSandstone = sminCpu(dSandstone, dArch, 0.048);
    dBest = Math.min(dBest, dSandstone);
  }

  // 6. Sunlit Petra / Nabataean Rock-Cut Cliff Sanctuary & Stepped Left Mesa Rim (z >= 10.55 m)
  if (10.55 - pz < dBest + 0.05) {
    const absX = Math.abs(px);

    // Carved natural canyon sandstone promontory (continuous sandstone mass + thin flush rose-limestone forecourt paving!)
    const promHalfW = 1.12 + 0.78 * smoothstepCpu(11.05, 13.25, pz);
    const corbelTuck =
      0.86 * smoothstepCpu(-1.7, -3.95, py) +
      0.16 * smoothstepCpu(-1.7, -2.55, py) * invSmoothstepCpu(12.2, 13.0, pz);
    const dFarPromontoryCap =
      sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.12), pz - 12.28, promHalfW - 0.02, 0.095, 1.28) * 0.85 -
      0.025;
    const dFarPaving =
      sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.018), pz - 12.28, promHalfW - 0.08, 0.018, 1.2) * 0.86 -
      0.006;
    const dFarStonePier =
      sdBox3Cpu(
        absX - WEST_BRIDGE_TOWER_X,
        py - (TERRACE_TOP_Y + 0.03),
        pz - WEST_STANCHION_FAR_Z,
        0.105,
        0.035,
        0.105
      ) - 0.006;
    const dFarSillIron =
      sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.018), pz - WEST_BRIDGE_Z1, 0.7, 0.024, 0.035) - 0.004;

    const dFarCliffPillar =
      sdBox3Cpu(
        px,
        py + 4.22,
        pz - 12.62,
        promHalfW - corbelTuck + 0.06 * softSignCpu(2.2 * Math.sin(py * 2.4 + px * 0.4)),
        2.52,
        1.45
      ) *
        0.85 -
      0.045;
    dLimestone = Math.min(dLimestone, Math.min(dFarPaving, dFarStonePier));
    dIron = Math.min(dIron, dFarSillIron);
    dSandstone = Math.min(dSandstone, sminCpu(dFarPromontoryCap, dFarCliffPillar, 0.08));

    // Bounded rear sandstone cliff mesa (z = 13.82 .. 16.2 m)
    const cliffFaceWave =
      0.05 * softSignCpu(2.4 * Math.sin(py * 2.7 + px * 0.25)) +
      0.14 * smoothstepCpu(1.6, 3.4, absX);
    const rimHeight = 0.72 + 0.22 * smoothstepCpu(1.75, 3.8, absX) + 0.04 * Math.sin(px * 1.1);
    let dRearCliff =
      sdBox3Cpu(
        px,
        py - 0.5 * (rimHeight - 6.8),
        pz - (15.05 + cliffFaceWave),
        8.5,
        0.5 * (rimHeight + 6.8),
        1.22
      ) * 0.88;

    // Arched/gabled rock-cut sanctuary alcove overhang carved into the sandstone cliff (never a raw CAD box!)
    const alcoveArchDrop = 0.11 * absX * absX;
    const dSanctuaryAlcoveCut =
      sdBox3Cpu(px, py - (-0.56 - 0.5 * alcoveArchDrop), pz - 13.52, 1.9, 1.18 - 0.5 * alcoveArchDrop, 0.5) *
        0.92 -
      0.04;
    const dDoorwayVoid = sdBox3Cpu(px, py - -1.0, pz - 13.95, 0.36, 0.48, 0.95);
    const dInnerChamberBack = 14.88 - pz;
    dRearCliff = Math.min(Math.max(dRearCliff, -Math.max(dSanctuaryAlcoveCut, dDoorwayVoid)), 1e4);
    dSandstone = Math.min(dSandstone, Math.max(dRearCliff, -dDoorwayVoid));
    dSandstone = Math.min(
      dSandstone,
      Math.max(dInnerChamberBack, Math.max(absX - 0.85, Math.abs(py + 0.94) - 0.95))
    );

    // Sculpted Nabataean rose-limestone Petra facade elements inside the cliff alcove (z ~ 13.42 m)
    if (Math.abs(pz - 13.42) - 0.85 < dBest + 0.04 && absX < 2.25 && py > -1.85 && py < 0.75) {
      const dStylo1 = sdBox3Cpu(px, py - -1.54, pz - 13.18, 1.82, 0.08, 0.42) - 0.01;
      const dStylo2 = sdBox3Cpu(px, py - -1.4, pz - 13.3, 1.68, 0.065, 0.3) - 0.01;

      // Recessed ashlar back-wall strictly clipped below the architrave (y <= -0.18 m) so ZERO wall sticks above the pediment!
      const dFacadeWallRaw = sdBox3Cpu(px, py - -0.82, pz - 13.58, 1.72, 0.64, 0.14);
      const dFacadeWall = Math.max(dFacadeWallRaw, -dDoorwayVoid);

      const dDoorFrameOuter = sdBox3Cpu(px, py - -0.98, pz - 13.44, 0.47, 0.54, 0.075) - 0.008;
      const dDoorFrame = Math.max(dDoorFrameOuter, -dDoorwayVoid);
      const dDoorHood = sdBox3Cpu(px, py - -0.4, pz - 13.4, 0.54, 0.048, 0.11) - 0.008;

      const colCenter = absX < 1.03 ? 0.68 : 1.38;
      const colLx = absX - colCenter;
      const colLz = pz - 13.38;
      const colRad = Math.hypot(colLx, colLz);
      const colPhi = Math.atan2(colLz, colLx === 0 && colLz === 0 ? 1e-5 : colLx);
      const colFlute = 0.0065 * Math.abs(Math.sin(6.0 * colPhi));
      const dColShaft = Math.max((colRad - (0.112 - colFlute)) * 0.88, Math.abs(py - -0.86) - 0.48);
      const dColBase = sdBox3Cpu(colLx, py - -1.32, colLz, 0.148, 0.042, 0.148) - 0.008;
      const dColCap = sdBox3Cpu(colLx, py - -0.35, colLz, 0.158, 0.052, 0.158) - 0.008;
      const dColumns = Math.min(dColShaft, Math.min(dColBase, dColCap));

      const dArchitrave = sdBox3Cpu(px, py - -0.23, pz - 13.38, 1.68, 0.068, 0.16) - 0.008;
      const dCornice = sdBox3Cpu(px, py - -0.12, pz - 13.33, 1.78, 0.048, 0.22) - 0.008;

      const pedRoofY = 0.28 - 0.23 * absX;
      const dPedTympanum = Math.max(
        Math.max(absX - 1.66, -0.12 - py),
        Math.max((py - pedRoofY) * 0.94, Math.abs(pz - 13.42) - 0.13)
      );
      const dPedRaking =
        Math.max(
          absX - 1.76,
          Math.max(Math.abs((py - pedRoofY) * 0.94) - 0.042, Math.abs(pz - 13.32) - 0.21)
        ) - 0.008;

      const urnRad = Math.hypot(px, pz - 13.34);
      const dApexUrn = Math.min(
        Math.max(urnRad - 0.085, Math.abs(py - 0.38) - 0.085) - 0.01,
        Math.hypot(urnRad * 0.95, (py - 0.49) * 1.2) * 0.82 - 0.055
      );

      const dTempleStone = Math.min(
        dStylo1,
        Math.min(
          dStylo2,
          Math.min(
            dFacadeWall,
            Math.min(
              dDoorFrame,
              Math.min(
                dDoorHood,
                Math.min(
                  dColumns,
                  Math.min(
                    dArchitrave,
                    Math.min(dCornice, Math.min(dPedTympanum, Math.min(dPedRaking, dApexUrn)))
                  )
                )
              )
            )
          )
        )
      );
      dLimestone = Math.min(dLimestone, dTempleStone);
    }

    // Distant stepped Monument-Valley stratified red-rock mesa rising on the upper-left canyon rim
    const butteTalus = 0.34 * smoothstepCpu(1.15, -0.65, py);
    const butteStepY =
      0.08 * softSignCpu(2.6 * Math.sin(px * 1.65 + 0.5)) -
      0.16 * smoothstepCpu(-2.65, -1.35, px);
    const dButteMain =
      sdBox3Cpu(px + 2.98, py - (0.12 + butteStepY), pz - 19.8, 1.42 + butteTalus, 1.52, 1.42) *
        0.84 -
      0.08;
    const dButteCap = sdBox3Cpu(px + 3.32, py - 1.52, pz - 19.85, 0.92, 0.24, 1.18) * 0.88 - 0.05;
    const dHighButteL = sminCpu(dButteMain, dButteCap, 0.12);
    dSandstone = Math.min(dSandstone, dHighButteL);

    dBest = Math.min(dBest, Math.min(dSandstone, Math.min(dLimestone, dIron)));
  }

  return Math.min(dWater, Math.min(dSandstone, Math.min(dLimestone, Math.min(dTimber, dIron))));
}

// ---------------------------------------------------------------------------
// Pure Analytical TSL SDF Helpers (Zero Implicit-LOD Textures / Zero Derivatives)
// ---------------------------------------------------------------------------

function invSmoothstep(lo: number, hi: number, x: TslNode) {
  return lo < hi
    ? float(1.0).sub(smoothstep(float(lo), float(hi), x))
    : smoothstep(float(hi), float(lo), x);
}

const bellTsl = Fn(([x_in]: [TslNode]) => {
  const x = float(x_in);
  const x2 = x.mul(x);
  return float(1.0).div(float(1.0).add(x2).add(x2.mul(x2).mul(0.5)));
});

const softSignTsl = Fn(([x_in]: [TslNode]) => {
  const x = float(x_in);
  return x.div(sqrt(float(1.0).add(x.mul(x))));
});

const safeAtan2 = Fn(([y_in, x_in]: [TslNode, TslNode]) => {
  const y = float(y_in);
  const x = float(x_in);
  const safeX = x.add(x.lessThan(0.0).select(float(-1e-5), float(1e-5)));
  return atan(y, safeX);
});

const sdBox3Tsl = Fn(([p_in, b_in]: [TslNode, TslNode]) => {
  const q = abs(vec3(p_in)).sub(vec3(b_in));
  return length(max(q, vec3(0.0))).add(min(max(q.x, max(q.y, q.z)), float(0.0)));
});

const sdCapsuleTsl = Fn(([p_in, a_in, b_in, r_in]: [TslNode, TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const a = vec3(a_in);
  const b = vec3(b_in);
  const pa = p.sub(a);
  const ba = b.sub(a);
  const h = clamp(dot(pa, ba).div(max(float(1e-6), dot(ba, ba))), float(0.0), float(1.0));
  return length(pa.sub(ba.mul(h))).sub(float(r_in));
});

const sminTsl = Fn(([a_in, b_in, k_in]: [TslNode, TslNode, TslNode]) => {
  const a = float(a_in);
  const b = float(b_in);
  const k = float(k_in);
  const h = max(k.sub(abs(a.sub(b))), float(0.0)).div(k);
  return min(a, b).sub(h.mul(h).mul(k).mul(0.25));
});

const evalBridgeDeckYTsl = Fn(([pz_in]: [TslNode]) => {
  const s = clamp(float(pz_in).sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
  return float(-1.75).add(s.mul(0.13)).sub(s.mul(float(1.0).sub(s)).mul(1.68));
});

const evalBridgeCableYTsl = Fn(([pz_in]: [TslNode]) => {
  const sc = clamp(
    float(pz_in).sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN),
    float(0.0),
    float(1.0)
  );
  return float(-0.62).sub(sc.mul(0.36)).sub(sc.mul(float(1.0).sub(sc)).mul(3.44));
});

const evalBridgeCableXTsl = Fn(([pz_in]: [TslNode]) => {
  const sc = clamp(
    float(pz_in).sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN),
    float(0.0),
    float(1.0)
  );
  return float(WEST_BRIDGE_TOWER_X).sub(sc.mul(float(1.0).sub(sc)).mul(0.64));
});

const evalBridgeDeckHalfWTsl = Fn(([pz_in]: [TslNode]) => {
  const s = clamp(float(pz_in).sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
  return float(BRIDGE_DECK_HALF_W).sub(s.mul(float(1.0).sub(s)).mul(0.32));
});

/**
 * Ultra-fast branchless coarse bounding envelope for Stage-1 empty-space sphere tracing.
 * Strictly underestimates (`dEnv <= dExact`) across open canyon air & sky.
 */
const westCanyonEnvelopeSdf = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const dGorgeWater = p.y.sub(WEST_GORGE_WATER_Y);

  const depthRamp = smoothstep(float(0.0), float(1.85), p.z);
  const gorgeCurveX = depthRamp.mul(sin(p.z.mul(0.21).sub(0.22)).mul(0.24));
  const mouthOpen = float(0.78).div(float(1.0).add(max(float(0.0), p.z).mul(0.65)));
  const rimT = max(float(0.0), p.y.sub(2.95));
  const skyFlare = rimT.mul(0.95).add(rimT.mul(rimT).mul(0.62));
  const amphitheaterOpen = smoothstep(float(6.4), float(11.0), p.z).mul(2.95);
  const safeHalfW = float(1.14).add(mouthOpen).add(skyFlare).add(amphitheaterOpen);
  const dWallBound = safeHalfW.sub(abs(p.x.sub(gorgeCurveX))).mul(0.84);

  const dNearBox = sdBox3Tsl(vec3(p.x, p.y.add(3.8), p.z.sub(0.58)), vec3(1.82, 2.75, 0.92));

  const yDeckEnv = evalBridgeDeckYTsl(p.z);
  const yCabEnv = evalBridgeCableYTsl(p.z);
  const xCabEnv = evalBridgeCableXTsl(p.z);
  const dBridgeBox = max(
    abs(p.x).sub(xCabEnv.add(0.14)),
    max(
      abs(p.z.sub(6.08)).sub(5.32),
      max(yDeckEnv.sub(0.33).sub(p.y).mul(0.9), p.y.sub(yCabEnv.add(0.18)).mul(0.88))
    )
  );

  const dFallBox = sdBox3Tsl(vec3(p.x.add(2.05), p.y.add(1.65), p.z.sub(WEST_POOL_Z)), vec3(1.1, 2.55, 1.65));
  const dArchBox = sdBox3Tsl(vec3(p.x, p.y.sub(0.68), p.z.sub(5.42)), vec3(3.85, 1.48, 1.02));

  const dRearMesaBox = sdBox3Tsl(vec3(p.x, p.y.add(2.85), p.z.sub(13.65)), vec3(8.6, 3.88, 2.75));
  const dButteLBox = sdBox3Tsl(vec3(p.x.add(2.95), p.y.sub(0.25), p.z.sub(19.8)), vec3(1.85, 1.82, 1.6));
  const dFarZone = min(dRearMesaBox, dButteLBox);

  return min(
    dGorgeWater,
    min(dWallBound, min(dNearBox, min(dBridgeBox, min(dFallBox, min(dArchBox, dFarZone)))))
  );
});

/**
 * Exact 1:1 GPU TSL counterpart to `evalWestCanyonSdfCpu`.
 * Returns `vec4(dTotal, dTimber, dIron, dLimestone)` so relative surface deltas
 * (`dPart - dTotal`) classify materials with 0% distance bleed across all 28 m!
 */
const westCanyonParts = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);

  const dWater = float(p.y.sub(WEST_GORGE_WATER_Y)).toVar();
  const dSandstone = float(1e4).toVar();
  const dLimestone = float(1e4).toVar();
  const dTimber = float(1e4).toVar();
  const dIron = float(1e4).toVar();

  // 1. Stratified fracture-jointed Navajo sandstone slot canyon walls & 45° corner spurs
  const depthRamp = smoothstep(float(0.0), float(1.85), p.z);
  const gorgeCurveX = depthRamp.mul(sin(p.z.mul(0.21).sub(0.22)).mul(0.24));
  const relX = p.x.sub(gorgeCurveX);

  const bedCoord = p.y.mul(2.15).add(p.z.mul(0.14)).sub(p.x.mul(0.07));
  const strataBench = softSignTsl(sin(bedCoord).mul(2.2))
    .mul(0.068)
    .add(sin(bedCoord.mul(1.9).add(0.6)).mul(0.024))
    .add(cos(p.z.mul(1.05).add(sin(p.y.mul(0.8)).mul(0.32))).mul(0.036));

  const sweepWave = depthRamp.mul(
    cos(p.z.mul(0.24)).mul(0.18).add(sin(p.y.mul(0.52).add(p.z.mul(0.15))).mul(0.11))
  );

  const sideR = smoothstep(float(-0.15), float(0.55), relX);
  const sideL = smoothstep(float(-0.15), float(0.55), relX.negate());
  const zR = p.z.sub(3.22).div(1.06);
  const zL = p.z.sub(2.62).div(0.92);
  const finFacetR = float(0.84).add(softSignTsl(sin(p.y.mul(1.65).add(0.4)).mul(2.0)).mul(0.16));
  const finFacetL = float(0.84).add(softSignTsl(cos(p.y.mul(1.65).sub(0.3)).mul(2.0)).mul(0.16));
  const finPinch = sideR
    .mul(0.5)
    .mul(bellTsl(zR))
    .mul(finFacetR)
    .add(sideL.mul(0.38).mul(bellTsl(zL)).mul(finFacetL));

  const poolAlcoveBell = bellTsl(p.z.sub(WEST_POOL_Z).div(1.38));
  const leftAlcoveRecess = sideL
    .mul(poolAlcoveBell)
    .mul(smoothstep(float(-3.8), float(-2.1), p.y))
    .mul(invSmoothstep(0.95, 1.85, p.y))
    .mul(1.46);

  const spillwayBell = bellTsl(p.z.sub(FALL_UPPER_Z).div(0.24));
  const spillwayNotch = sideL
    .mul(spillwayBell)
    .mul(smoothstep(float(0.38), float(0.68), p.y))
    .mul(0.62);

  const mouthOpen = float(0.78).div(float(1.0).add(max(float(0.0), p.z).mul(0.65)));
  const rimT = max(float(0.0), p.y.sub(2.95));
  const skyFlare = rimT.mul(0.95).add(rimT.mul(rimT).mul(0.62));
  const deepGorgeNarrow = invSmoothstep(-5.8, -2.4, p.y).mul(0.32);
  const amphitheaterOpen = smoothstep(float(6.4), float(11.0), p.z).mul(2.95);

  const canyonHalfW = float(1.78)
    .add(mouthOpen)
    .add(sweepWave)
    .add(strataBench)
    .add(skyFlare)
    .add(amphitheaterOpen)
    .add(leftAlcoveRecess)
    .add(spillwayNotch)
    .sub(finPinch)
    .sub(deepGorgeNarrow);

  dSandstone.assign(canyonHalfW.sub(abs(relX)).mul(0.86));
  const dBest = min(dWater, dSandstone).toVar();

  // 2. Foreground Cliffhead Flagstone Landing, Masonry Tower Piers & Twin Forged-Iron Capstans
  If(p.z.sub(1.55).lessThan(dBest.add(0.04)), () => {
    const lipChisel = sin(p.x.mul(3.2)).mul(0.018).add(cos(p.x.mul(7.5)).mul(0.01));
    const dSlabTop = sdBox3Tsl(
      vec3(p.x, p.y.add(1.845), p.z.sub(0.56)),
      vec3(float(1.66), float(0.095), float(0.58).add(lipChisel))
    )
      .mul(0.94)
      .sub(0.012);
    const dSlabCorbel = sdBox3Tsl(vec3(p.x, p.y.add(2.06), p.z.sub(0.48)), vec3(1.54, 0.14, 0.5)).sub(0.016);
    const cliffButtressX = float(1.58).add(sin(p.y.mul(2.6)).mul(0.06));
    const dCliffAbutment = sdBox3Tsl(
      vec3(p.x, p.y.add(4.35), p.z.sub(0.36)),
      vec3(cliffButtressX, float(2.25), float(0.5))
    ).sub(0.03);

    const dNearStonePier = sdBox3Tsl(
      vec3(abs(p.x).sub(WEST_BRIDGE_TOWER_X), p.y.add(1.69), p.z.sub(WEST_STANCHION_NEAR_Z)),
      vec3(0.115, 0.06, 0.115)
    ).sub(0.008);

    const dSillIron = sdBox3Tsl(
      vec3(p.x, p.y.add(1.775), p.z.sub(WEST_BRIDGE_Z0)),
      vec3(0.74, 0.028, 0.036)
    ).sub(0.005);

    dLimestone.assign(min(dLimestone, min(dSlabTop, min(dSlabCorbel, dNearStonePier))));
    dSandstone.assign(min(dSandstone, dCliffAbutment));
    dIron.assign(min(dIron, dSillIron));

    const cx = abs(p.x).sub(WEST_CAPSTAN_X);
    const cz = p.z.sub(WEST_CAPSTAN_Z);
    const cRad = length(vec2(cx, cz));
    const ch = p.y.sub(LANDING_TOP_Y);

    If(cRad.sub(0.28).lessThan(dBest.add(0.04)).and(ch.greaterThan(-0.1)).and(ch.lessThan(0.62)), () => {
      const dCapBase = max(cRad.sub(0.21), abs(ch.sub(0.028)).sub(0.028)).sub(0.006);
      const waist = ch.sub(0.195);
      const coilGroove = sin(ch.mul(86.0)).mul(0.0022);
      const drumR = float(0.116).add(waist.mul(waist).mul(0.42)).add(coilGroove);
      const dCapDrum = max(cRad.sub(drumR).mul(0.88), abs(ch.sub(0.195)).sub(0.145));
      const dCapHead = max(cRad.sub(0.165), abs(ch.sub(0.365)).sub(0.028)).sub(0.006);
      const dCapDome = length(vec2(cRad.mul(0.92), ch.sub(0.412).mul(1.45))).mul(0.72).sub(0.07);
      dIron.assign(min(dIron, min(dCapBase, min(dCapDrum, min(dCapHead, dCapDome)))));
    });

    const dBackStay = sdCapsuleTsl(
      vec3(abs(p.x), p.y, p.z),
      vec3(WEST_CAPSTAN_X, -1.55, WEST_CAPSTAN_Z),
      vec3(WEST_BRIDGE_TOWER_X, -0.62, WEST_STANCHION_NEAR_Z),
      float(0.017)
    );
    dIron.assign(min(dIron, dBackStay));
    dBest.assign(min(dWater, min(dSandstone, min(dLimestone, dIron))));
  });

  // 3. Watertight Gravity Catenary Timber-and-Iron Suspension Bridge
  const yDeckApprox = evalBridgeDeckYTsl(p.z);
  const yCableApprox = evalBridgeCableYTsl(p.z);
  const xCableApprox = evalBridgeCableXTsl(p.z);
  const dBridgeEnv = max(
    abs(p.x).sub(xCableApprox.add(0.12)),
    max(
      abs(p.z.sub(6.08)).sub(5.26),
      max(yDeckApprox.sub(0.31).sub(p.y).mul(0.92), p.y.sub(yCableApprox.add(0.16)).mul(0.9))
    )
  );
  If(dBridgeEnv.lessThan(dBest.add(0.04)), () => {
    const sSpan = clamp(p.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
    const swayX = sin(sSpan.mul(Math.PI)).mul(swayAmp);
    const bx = p.x.sub(swayX);
    const absBx = abs(bx);

    const yDeck = yDeckApprox;
    const deckSlope = float(0.13).sub(float(1.0).sub(sSpan.mul(2.0)).mul(1.68)).div(BRIDGE_SPAN);
    const deckCos = float(1.0).div(sqrt(float(1.0).add(deckSlope.mul(deckSlope))));

    const plankIdx = floor(p.z.sub(WEST_BRIDGE_Z0).div(PLANK_PITCH).add(0.5));
    const plankCenterZ = clamp(
      plankIdx.mul(PLANK_PITCH).add(WEST_BRIDGE_Z0),
      float(WEST_BRIDGE_Z0 + 0.09),
      float(WEST_BRIDGE_Z1 - 0.09)
    );
    const dzPlank = p.z.sub(plankCenterZ);
    const plankHash = sin(plankIdx.mul(19.37));
    const xDeckNow = evalBridgeDeckHalfWTsl(p.z);
    const plankW = xDeckNow.add(plankHash.mul(0.01));
    const plankYOff = cos(plankIdx.mul(11.13)).mul(0.0035);
    const dPlank = sdBox3Tsl(
      vec3(bx, p.y.sub(yDeck.add(plankYOff)).mul(deckCos), dzPlank),
      vec3(plankW, float(0.025), float(0.098))
    )
      .mul(0.96)
      .sub(0.004);

    const dStringers = sdBox3Tsl(
      vec3(absBx.sub(xDeckNow.sub(0.13)), p.y.sub(yDeck.sub(0.054)).mul(deckCos), p.z.sub(6.08)),
      vec3(0.04, 0.032, 4.98)
    )
      .mul(0.96)
      .sub(0.004);
    dTimber.assign(min(dTimber, min(dPlank, dStringers)));

    const sc = clamp(p.z.sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN), float(0.0), float(1.0));
    const yCable = yCableApprox;
    const xCable = xCableApprox;
    const cableSlopeY = float(-0.36).sub(float(1.0).sub(sc.mul(2.0)).mul(3.44)).div(BRIDGE_CABLE_SPAN);
    const cableSlopeX = float(1.0).sub(sc.mul(2.0)).mul(-0.64).div(BRIDGE_CABLE_SPAN);
    const cableCos = float(1.0).div(
      sqrt(float(1.0).add(cableSlopeY.mul(cableSlopeY)).add(cableSlopeX.mul(cableSlopeX)))
    );
    const zInCableSpan = max(float(WEST_STANCHION_NEAR_Z).sub(p.z), p.z.sub(WEST_STANCHION_FAR_Z));

    const dMainCable = max(
      length(vec2(absBx.sub(xCable).mul(0.98), p.y.sub(yCable).mul(cableCos))).sub(0.026),
      zInCableSpan
    );
    const midCradle = sc.mul(float(1.0).sub(sc)).mul(4.0);
    const xMidTarget = xCable.mul(0.52).add(xDeckNow.mul(0.48));
    const xMidWire = mix(xCable, xMidTarget, midCradle);
    const yMidWire = yCable.mul(0.52).add(yDeck.add(0.08).mul(0.48));
    const dMidWire = max(
      length(vec2(absBx.sub(xMidWire).mul(0.98), p.y.sub(yMidWire).mul(cableCos))).sub(0.013),
      zInCableSpan
    );

    const nearPostR = length(vec2(absBx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_NEAR_Z)));
    const dNearFlange = sdBox3Tsl(
      vec3(absBx.sub(WEST_BRIDGE_TOWER_X), p.y.add(1.615), p.z.sub(WEST_STANCHION_NEAR_Z)),
      vec3(0.072, 0.018, 0.072)
    ).sub(0.004);
    const dNearCollar = max(nearPostR.sub(0.054), abs(p.y.add(0.62)).sub(0.022)).sub(0.004);
    const dNearShaft = max(nearPostR.sub(0.042), max(float(-1.64).sub(p.y), p.y.sub(-0.57)));
    const dNearBall = length(vec2(nearPostR, p.y.add(0.54))).sub(0.06);
    const dNearPost = min(min(dNearFlange, dNearCollar), min(dNearShaft, dNearBall));

    const farPostR = length(vec2(absBx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_FAR_Z)));
    const dFarFlange = sdBox3Tsl(
      vec3(absBx.sub(WEST_BRIDGE_TOWER_X), p.y.add(1.545), p.z.sub(WEST_STANCHION_FAR_Z)),
      vec3(0.07, 0.018, 0.07)
    ).sub(0.004);
    const dFarShaft = max(farPostR.sub(0.042), max(float(-1.57).sub(p.y), p.y.sub(-0.94)));
    const dFarBall = length(vec2(farPostR, p.y.add(0.91))).sub(0.056);
    const dFarPost = min(dFarFlange, min(dFarShaft, dFarBall));

    const hIdx = floor(p.z.sub(1.58).div(HANGER_PITCH).add(0.5));
    const hZ = clamp(hIdx.mul(HANGER_PITCH).add(1.58), float(1.58), float(10.54));
    const yCabH = evalBridgeCableYTsl(hZ);
    const xCabH = evalBridgeCableXTsl(hZ);
    const yDeckH = evalBridgeDeckYTsl(hZ);
    const xDeckH = evalBridgeDeckHalfWTsl(hZ);
    const dHangerUpper = sdCapsuleTsl(
      vec3(absBx, p.y, p.z),
      vec3(xCabH, yCabH, hZ),
      vec3(xDeckH, yDeckH, hZ),
      float(0.01)
    );
    const dHangerDrop = sdCapsuleTsl(
      vec3(absBx, p.y, p.z),
      vec3(xDeckH, yDeckH, hZ),
      vec3(xDeckH, yDeckH.sub(0.22), hZ),
      float(0.009)
    );
    const dHangerRod = min(dHangerUpper, dHangerDrop);

    const xTurn = xCabH.add(xDeckH).mul(0.5);
    const yTurn = yCabH.add(yDeckH).mul(0.5);
    const turnR = length(vec2(absBx.sub(xTurn), p.z.sub(hZ)));
    const dTurnbuckle = max(turnR.sub(0.02), abs(p.y.sub(yTurn)).sub(0.044)).sub(0.004);
    const plumbR = length(vec2(absBx.sub(xDeckH), p.z.sub(hZ)));
    const dPlumbBob = length(vec2(plumbR.mul(0.95), p.y.sub(yDeckH.sub(0.22)).mul(0.74)))
      .mul(0.84)
      .sub(0.031);

    dIron.assign(
      min(
        dIron,
        min(
          dMainCable,
          min(
            dMidWire,
            min(dNearPost, min(dFarPost, min(dHangerRod, min(dTurnbuckle, dPlumbBob))))
          )
        )
      )
    );
    dBest.assign(min(dBest, min(dTimber, dIron)));
  });

  // 4. Recessed Left-Cliff Natural Sandstone Grotto, Low Calcified Travertine Rimstone Lip & Turquoise Pool
  const dPoolZoneBound = max(p.x.add(1.05), abs(p.z.sub(WEST_POOL_Z)).sub(1.65));
  If(dPoolZoneBound.lessThan(dBest.add(0.05)), () => {
    const pDxMain = p.x.sub(WEST_POOL_X).mul(1.04);
    const pDzMain = p.z.sub(WEST_POOL_Z).mul(0.88);
    const rMain = length(vec2(pDxMain, pDzMain));

    const rNorthLobe = length(
      vec2(p.x.sub(WEST_POOL_X - 0.14).mul(1.1), p.z.sub(WEST_POOL_Z + 0.68))
    );
    const rSouthLobe = length(
      vec2(p.x.sub(WEST_POOL_X - 0.12).mul(1.1), p.z.sub(WEST_POOL_Z - 0.64))
    );

    const stepFlute = softSignTsl(sin(p.y.mul(11.0).add(p.z.mul(2.5))).mul(2.4)).mul(0.022);
    const corbelBack = invSmoothstep(-3.55, -2.12, p.y).mul(0.44);

    const dRockBenchMain = max(
      rMain.sub(float(WEST_POOL_OUTER_R + 0.04).sub(corbelBack).add(stepFlute)),
      max(float(-3.55).sub(p.y), p.y.sub(WEST_POOL_WATER_Y - 0.2))
    )
      .mul(0.85)
      .sub(0.035);
    const dLowerLobeA = max(
      rNorthLobe.sub(float(0.68).sub(corbelBack.mul(0.8)).add(stepFlute)),
      max(float(-3.65).sub(p.y), p.y.sub(WEST_POOL_WATER_Y - 0.34))
    )
      .mul(0.85)
      .sub(0.035);
    const dLowerLobeB = max(
      rSouthLobe.sub(float(0.66).sub(corbelBack.mul(0.8)).add(stepFlute)),
      max(float(-3.6).sub(p.y), p.y.sub(WEST_POOL_WATER_Y - 0.44))
    )
      .mul(0.85)
      .sub(0.035);
    const dGrottoBench = sminTsl(dRockBenchMain, min(dLowerLobeA, dLowerLobeB), float(0.14));

    const rimWave = sin(p.z.mul(5.2).add(p.x.mul(3.8))).mul(0.018);
    const dRimRingSolid = max(
      rMain.sub(float(WEST_POOL_OUTER_R).add(rimWave)),
      max(
        float(WEST_POOL_WATER_Y - 0.24).sub(p.y),
        p.y.sub(float(WEST_POOL_WATER_Y + 0.032).add(rimWave.mul(0.4)))
      )
    )
      .mul(0.86)
      .sub(0.024);

    const dBowlHollow = max(
      rMain.sub(WEST_POOL_INNER_R),
      float(WEST_POOL_WATER_Y - 0.46).add(rMain.mul(rMain).mul(0.18)).sub(p.y)
    );
    dSandstone.assign(max(sminTsl(dSandstone, dGrottoBench, float(0.12)), dBowlHollow.negate()));
    dLimestone.assign(min(dLimestone, max(dRimRingSolid, dBowlHollow.negate())));

    const dCatchWater = max(p.y.sub(WEST_POOL_WATER_Y), rMain.sub(WEST_POOL_INNER_R + 0.03));
    dWater.assign(min(dWater, dCatchWater));

    const benchTaper = invSmoothstep(-0.35, 0.55, p.y).mul(0.55);
    const benchEdgeWave = sin(p.z.mul(1.9).add(0.4))
      .mul(0.08)
      .add(softSignTsl(cos(p.z.mul(3.8)).mul(2.5)).mul(0.04));
    const dSpillBench = sdBox3Tsl(
      vec3(p.x.add(float(2.68).add(benchTaper).sub(benchEdgeWave)), p.y.sub(0.34), p.z.sub(FALL_UPPER_Z)),
      vec3(0.46, 0.38, 1.38)
    )
      .mul(0.84)
      .sub(0.06);
    const dSpillCut = sdBox3Tsl(
      vec3(p.x.add(2.28), p.y.sub(0.58), p.z.sub(FALL_UPPER_Z)),
      vec3(float(0.32), float(0.2), float(0.16).add(max(float(0.0), p.y.sub(0.45)).mul(0.08)))
    ).sub(0.02);
    dSandstone.assign(max(sminTsl(dSandstone, dSpillBench, float(0.14)), dSpillCut.negate()));

    dBest.assign(min(dWater, min(dSandstone, min(dLimestone, dBest))));
  });

  // 5. Rugged Fracture-Cleaved Natural Sandstone Arch (z ~ 5.42 m)
  const dArchEnv = max(abs(p.z.sub(5.42)).sub(1.08), float(-0.75).sub(p.y));
  If(dArchEnv.lessThan(dBest.add(0.05)), () => {
    const ax = p.x;
    const az = p.z.sub(5.42);
    const dxArch = ax.sub(0.48);
    const archRiseRight = clamp(ax, float(-2.2), float(2.2)).mul(0.15);
    const archSpineY = float(0.84).add(archRiseRight).sub(dxArch.mul(dxArch).mul(0.165));

    const stepBlock = softSignTsl(sin(ax.mul(2.05).sub(p.y.mul(0.6))).mul(3.6))
      .mul(0.044)
      .add(softSignTsl(cos(ax.mul(4.3).add(az.mul(1.9))).mul(3.2)).mul(0.024));
    const cleavageNotch = cos(ax.mul(5.2).add(p.y.mul(1.8))).mul(0.5).add(0.5).mul(0.022);
    const zFacet = softSignTsl(cos(ax.mul(2.8).sub(az.mul(1.8))).mul(3.2)).mul(0.036);

    const dSlabMain = sdBox3Tsl(
      vec3(ax, p.y.sub(archSpineY).add(stepBlock), az.sub(sin(ax.mul(1.3)).mul(0.045))),
      vec3(float(3.6), float(0.22).sub(cleavageNotch), float(0.31).add(zFacet))
    ).sub(0.012);
    const dSlabUpper = sdBox3Tsl(
      vec3(ax.sub(0.16), p.y.sub(archSpineY.add(0.28)).sub(stepBlock.mul(0.65)), az.add(0.07)),
      vec3(float(3.4), float(0.175).sub(cleavageNotch.mul(0.5)), float(0.24).sub(zFacet.mul(0.4)))
    ).sub(0.012);
    const dSlabUnderRib = sdBox3Tsl(
      vec3(ax.add(0.14), p.y.sub(archSpineY.sub(0.22)).add(stepBlock.mul(0.55)), az.sub(0.06)),
      vec3(3.45, 0.115, 0.2)
    ).sub(0.012);

    const dArch = min(dSlabMain, min(dSlabUpper, dSlabUnderRib)).mul(0.82);
    dSandstone.assign(sminTsl(dSandstone, dArch, float(0.048)));
    dBest.assign(min(dBest, dSandstone));
  });

  // 6. Sunlit Petra / Nabataean Rock-Cut Cliff Sanctuary & Stepped Left Mesa Rim (z >= 10.55 m)
  If(float(10.55).sub(p.z).lessThan(dBest.add(0.05)), () => {
    const absX = abs(p.x);

    const promHalfW = float(1.12).add(smoothstep(float(11.05), float(13.25), p.z).mul(0.78));
    const corbelTuck = invSmoothstep(-3.95, -1.7, p.y)
      .mul(0.86)
      .add(invSmoothstep(-2.55, -1.7, p.y).mul(invSmoothstep(12.2, 13.0, p.z)).mul(0.16));
    const dFarPromontoryCap = sdBox3Tsl(
      vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.12), p.z.sub(12.28)),
      vec3(promHalfW.sub(0.02), float(0.095), float(1.28))
    )
      .mul(0.85)
      .sub(0.025);
    const dFarPaving = sdBox3Tsl(
      vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.018), p.z.sub(12.28)),
      vec3(promHalfW.sub(0.08), float(0.018), float(1.2))
    )
      .mul(0.86)
      .sub(0.006);
    const dFarStonePier = sdBox3Tsl(
      vec3(absX.sub(WEST_BRIDGE_TOWER_X), p.y.sub(TERRACE_TOP_Y + 0.03), p.z.sub(WEST_STANCHION_FAR_Z)),
      vec3(0.105, 0.035, 0.105)
    ).sub(0.006);
    const dFarSillIron = sdBox3Tsl(
      vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.018), p.z.sub(WEST_BRIDGE_Z1)),
      vec3(0.7, 0.024, 0.035)
    ).sub(0.004);

    const dFarCliffPillar = sdBox3Tsl(
      vec3(p.x, p.y.add(4.22), p.z.sub(12.62)),
      vec3(
        promHalfW.sub(corbelTuck).add(softSignTsl(sin(p.y.mul(2.4).add(p.x.mul(0.4))).mul(2.2)).mul(0.06)),
        float(2.52),
        float(1.45)
      )
    )
      .mul(0.85)
      .sub(0.045);
    dLimestone.assign(min(dLimestone, min(dFarPaving, dFarStonePier)));
    dIron.assign(min(dIron, dFarSillIron));
    dSandstone.assign(min(dSandstone, sminTsl(dFarPromontoryCap, dFarCliffPillar, float(0.08))));

    const cliffFaceWave = softSignTsl(sin(p.y.mul(2.7).add(p.x.mul(0.25))).mul(2.4))
      .mul(0.05)
      .add(smoothstep(float(1.6), float(3.4), absX).mul(0.14));
    const rimHeight = float(0.72)
      .add(smoothstep(float(1.75), float(3.8), absX).mul(0.22))
      .add(sin(p.x.mul(1.1)).mul(0.04));
    const dRearCliffRaw = sdBox3Tsl(
      vec3(p.x, p.y.sub(rimHeight.sub(6.8).mul(0.5)), p.z.sub(float(15.05).add(cliffFaceWave))),
      vec3(float(8.5), rimHeight.add(6.8).mul(0.5), float(1.22))
    ).mul(0.88);

    const alcoveArchDrop = absX.mul(absX).mul(0.11);
    const dSanctuaryAlcoveCut = sdBox3Tsl(
      vec3(p.x, p.y.add(float(0.56).add(alcoveArchDrop.mul(0.5))), p.z.sub(13.52)),
      vec3(float(1.9), float(1.18).sub(alcoveArchDrop.mul(0.5)), float(0.5))
    )
      .mul(0.92)
      .sub(0.04);
    const dDoorwayVoid = sdBox3Tsl(vec3(p.x, p.y.add(1.0), p.z.sub(13.95)), vec3(0.36, 0.48, 0.95));
    const dInnerChamberBack = max(
      float(14.88).sub(p.z),
      max(absX.sub(0.85), abs(p.y.add(0.94)).sub(0.95))
    );
    const dRearCliff = max(dRearCliffRaw, max(dSanctuaryAlcoveCut, dDoorwayVoid).negate());
    dSandstone.assign(min(dSandstone, min(dRearCliff, dInnerChamberBack)));

    If(
      abs(p.z.sub(13.42))
        .sub(0.85)
        .lessThan(dBest.add(0.04))
        .and(absX.lessThan(2.25))
        .and(p.y.greaterThan(-1.85))
        .and(p.y.lessThan(0.75)),
      () => {
        const dStylo1 = sdBox3Tsl(vec3(p.x, p.y.add(1.54), p.z.sub(13.18)), vec3(1.82, 0.08, 0.42)).sub(0.01);
        const dStylo2 = sdBox3Tsl(vec3(p.x, p.y.add(1.4), p.z.sub(13.3)), vec3(1.68, 0.065, 0.3)).sub(0.01);

        // Strictly clipped below y = -0.18 m so ZERO rectangular wall protrudes behind the triangular pediment!
        const dFacadeWallRaw = sdBox3Tsl(vec3(p.x, p.y.add(0.82), p.z.sub(13.58)), vec3(1.72, 0.64, 0.14));
        const dFacadeWall = max(dFacadeWallRaw, dDoorwayVoid.negate());

        const dDoorFrameOuter = sdBox3Tsl(vec3(p.x, p.y.add(0.98), p.z.sub(13.44)), vec3(0.47, 0.54, 0.075)).sub(0.008);
        const dDoorFrame = max(dDoorFrameOuter, dDoorwayVoid.negate());
        const dDoorHood = sdBox3Tsl(vec3(p.x, p.y.add(0.4), p.z.sub(13.4)), vec3(0.54, 0.048, 0.11)).sub(0.008);

        const colCenter = absX.lessThan(1.03).select(float(0.68), float(1.38));
        const colLx = absX.sub(colCenter);
        const colLz = p.z.sub(13.38);
        const colRad = length(vec2(colLx, colLz));
        const colPhi = safeAtan2(colLz, colLx);
        const colFlute = abs(sin(colPhi.mul(6.0))).mul(0.0065);
        const dColShaft = max(colRad.sub(float(0.112).sub(colFlute)).mul(0.88), abs(p.y.add(0.86)).sub(0.48));
        const dColBase = sdBox3Tsl(vec3(colLx, p.y.add(1.32), colLz), vec3(0.148, 0.042, 0.148)).sub(0.008);
        const dColCap = sdBox3Tsl(vec3(colLx, p.y.add(0.35), colLz), vec3(0.158, 0.052, 0.158)).sub(0.008);
        const dColumns = min(dColShaft, min(dColBase, dColCap));

        const dArchitrave = sdBox3Tsl(vec3(p.x, p.y.add(0.23), p.z.sub(13.38)), vec3(1.68, 0.068, 0.16)).sub(0.008);
        const dCornice = sdBox3Tsl(vec3(p.x, p.y.add(0.12), p.z.sub(13.33)), vec3(1.78, 0.048, 0.22)).sub(0.008);

        const pedRoofY = float(0.28).sub(absX.mul(0.23));
        const dPedTympanum = max(
          max(absX.sub(1.66), float(-0.12).sub(p.y)),
          max(p.y.sub(pedRoofY).mul(0.94), abs(p.z.sub(13.42)).sub(0.13))
        );
        const dPedRaking = max(
          absX.sub(1.76),
          max(abs(p.y.sub(pedRoofY).mul(0.94)).sub(0.042), abs(p.z.sub(13.32)).sub(0.21))
        ).sub(0.008);

        const urnRad = length(vec2(p.x, p.z.sub(13.34)));
        const dApexUrn = min(
          max(urnRad.sub(0.085), abs(p.y.sub(0.38)).sub(0.085)).sub(0.01),
          length(vec2(urnRad.mul(0.95), p.y.sub(0.49).mul(1.2))).mul(0.82).sub(0.055)
        );

        const dTempleStone = min(
          dStylo1,
          min(
            dStylo2,
            min(
              dFacadeWall,
              min(
                dDoorFrame,
                min(
                  dDoorHood,
                  min(
                    dColumns,
                    min(dArchitrave, min(dCornice, min(dPedTympanum, min(dPedRaking, dApexUrn))))
                  )
                )
              )
            )
          )
        );
        dLimestone.assign(min(dLimestone, dTempleStone));
      }
    );

    const butteTalus = invSmoothstep(-0.65, 1.15, p.y).mul(0.34);
    const butteStepY = softSignTsl(sin(p.x.mul(1.65).add(0.5)).mul(2.6))
      .mul(0.08)
      .sub(smoothstep(float(-2.65), float(-1.35), p.x).mul(0.16));
    const dButteMain = sdBox3Tsl(
      vec3(p.x.add(2.98), p.y.sub(float(0.12).add(butteStepY)), p.z.sub(19.8)),
      vec3(float(1.42).add(butteTalus), float(1.52), float(1.42))
    )
      .mul(0.84)
      .sub(0.08);
    const dButteCap = sdBox3Tsl(vec3(p.x.add(3.32), p.y.sub(1.52), p.z.sub(19.85)), vec3(0.92, 0.24, 1.18))
      .mul(0.88)
      .sub(0.05);
    const dHighButteL = sminTsl(dButteMain, dButteCap, float(0.12));
    dSandstone.assign(min(dSandstone, dHighButteL));
  });

  const dTotal = min(dWater, min(dSandstone, min(dLimestone, min(dTimber, dIron))));
  return vec4(dTotal, dTimber, dIron, dLimestone);
});

const westCanyonSdf = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  return westCanyonParts(p_in, swayAmp_in).x;
});

/**
 * Dedicated lean shadow & AO occluder SDF (~30% of full `westCanyonParts` ALU).
 */
const westCanyonShadowSdf = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);
  const absX = abs(p.x);

  const depthRamp = smoothstep(float(0.0), float(1.85), p.z);
  const gorgeCurveX = depthRamp.mul(sin(p.z.mul(0.21).sub(0.22)).mul(0.24));
  const relX = p.x.sub(gorgeCurveX);
  const sideR = smoothstep(float(-0.15), float(0.55), relX);
  const sideL = smoothstep(float(-0.15), float(0.55), relX.negate());
  const finPinch = sideR
    .mul(0.5)
    .mul(bellTsl(p.z.sub(3.22).div(1.06)))
    .add(sideL.mul(0.38).mul(bellTsl(p.z.sub(2.62).div(0.92))));
  const poolRecess = sideL
    .mul(bellTsl(p.z.sub(WEST_POOL_Z).div(1.38)))
    .mul(smoothstep(float(-3.8), float(-2.1), p.y))
    .mul(invSmoothstep(0.95, 1.85, p.y))
    .mul(1.46);
  const mouthOpen = float(0.78).div(float(1.0).add(max(float(0.0), p.z).mul(0.65)));
  const rimT = max(float(0.0), p.y.sub(2.95));
  const skyFlare = rimT.mul(0.95).add(rimT.mul(rimT).mul(0.62));
  const amphitheaterOpen = smoothstep(float(6.4), float(11.0), p.z).mul(2.95);
  const canyonHalfW = float(1.8)
    .add(mouthOpen)
    .add(skyFlare)
    .add(amphitheaterOpen)
    .add(poolRecess)
    .sub(finPinch);
  const dOut = canyonHalfW.sub(abs(relX)).mul(0.86).toVar();

  // Natural arch shadow caster
  If(abs(p.z.sub(5.42)).lessThan(1.15).and(p.y.greaterThan(-0.7)), () => {
    const dxArch = p.x.sub(0.48);
    const archSpineY = float(0.84)
      .add(clamp(p.x, float(-2.2), float(2.2)).mul(0.15))
      .sub(dxArch.mul(dxArch).mul(0.165));
    const dArch = min(
      sdBox3Tsl(vec3(p.x, p.y.sub(archSpineY), p.z.sub(5.42)), vec3(3.6, 0.24, 0.32)),
      sdBox3Tsl(vec3(p.x.sub(0.16), p.y.sub(archSpineY.add(0.26)), p.z.sub(5.36)), vec3(3.4, 0.18, 0.24))
    );
    dOut.assign(min(dOut, dArch));
  });

  // Bridge cables, stanchions & foreground capstans shadow caster
  If(absX.lessThan(1.35).and(p.z.lessThan(11.35)).and(p.y.lessThan(-0.4)), () => {
    const dCap = max(
      length(vec2(absX.sub(WEST_CAPSTAN_X), p.z.sub(WEST_CAPSTAN_Z))).sub(0.16),
      max(float(-1.75).sub(p.y), p.y.sub(-1.28))
    );
    const sSpan = clamp(p.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
    const bx = abs(p.x.sub(sin(sSpan.mul(Math.PI)).mul(swayAmp)));
    const yDeck = evalBridgeDeckYTsl(p.z);
    const yCab = evalBridgeCableYTsl(p.z);
    const xCab = evalBridgeCableXTsl(p.z);
    const xDeck = evalBridgeDeckHalfWTsl(p.z);
    const dDeck = sdBox3Tsl(vec3(bx, p.y.sub(yDeck), p.z.sub(6.08)), vec3(xDeck, float(0.028), float(4.98)));
    const dCab = max(
      length(vec2(bx.sub(xCab), p.y.sub(yCab))).sub(0.026),
      max(float(WEST_STANCHION_NEAR_Z).sub(p.z), p.z.sub(WEST_STANCHION_FAR_Z))
    );
    const dNearP = max(
      length(vec2(bx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_NEAR_Z))).sub(0.046),
      max(float(-1.66).sub(p.y), p.y.sub(-0.54))
    );
    dOut.assign(min(dOut, min(dCap, min(dDeck, min(dCab, dNearP)))));
  });

  // Petra facade columns & cornice shadow caster
  If(p.z.greaterThan(12.8).and(p.z.lessThan(14.2)).and(absX.lessThan(2.0)).and(p.y.lessThan(0.6)), () => {
    const colCenter = absX.lessThan(1.03).select(float(0.68), float(1.38));
    const dCol = max(
      length(vec2(absX.sub(colCenter), p.z.sub(13.38))).sub(0.112),
      abs(p.y.add(0.86)).sub(0.52)
    );
    const dCornice = sdBox3Tsl(vec3(p.x, p.y.add(0.12), p.z.sub(13.33)), vec3(1.78, 0.055, 0.22));
    const pedRoofY = float(0.28).sub(absX.mul(0.23));
    const dPed = max(
      absX.sub(1.76),
      max(abs(p.y.sub(pedRoofY)).sub(0.045), abs(p.z.sub(13.32)).sub(0.21))
    );
    dOut.assign(min(dOut, min(dCol, min(dCornice, dPed))));
  });

  return dOut;
});

/**
 * Lean 3-tap forward-difference normal reusing already-evaluated `dCenter`.
 */
const westCanyonNormalFast = Fn(
  ([p_in, swayAmp_in, dCenter_in, eps_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const p = vec3(p_in);
    const dc = float(dCenter_in);
    const e = float(eps_in);
    const dx = westCanyonSdf(p.add(vec3(e, 0.0, 0.0)), swayAmp_in).sub(dc);
    const dy = westCanyonSdf(p.add(vec3(0.0, e, 0.0)), swayAmp_in).sub(dc);
    const dz = westCanyonSdf(p.add(vec3(0.0, 0.0, e)), swayAmp_in).sub(dc);
    return normalize(vec3(dx, dy, dz));
  }
);

/** Energy-conserving GGX specular lobe for forged iron, wet desert varnish & water surface glints. */
const evalGgxSpec = Fn(
  ([n_in, v_in, l_in, rough_in, f0_in]: [TslNode, TslNode, TslNode, TslNode, TslNode]) => {
    const N = vec3(n_in);
    const V = vec3(v_in);
    const L = vec3(l_in);
    const rough = clamp(float(rough_in), float(0.05), float(0.96));
    const f0 = vec3(f0_in);

    const H = normalize(V.add(L));
    const nDotL = max(float(0.0), dot(N, L));
    const nDotV = max(float(1e-4), dot(N, V));
    const nDotH = max(float(0.0), dot(N, H));
    const vDotH = clamp(dot(V, H), float(0.0), float(1.0));

    const a = rough.mul(rough);
    const a2 = a.mul(a);
    const denom = nDotH.mul(nDotH).mul(a2.sub(1.0)).add(1.0);
    const D = a2.div(max(float(1e-5), denom.mul(denom).mul(Math.PI)));

    const k = rough.add(1.0).mul(rough.add(1.0)).div(8.0);
    const gV = nDotV.div(nDotV.mul(float(1.0).sub(k)).add(k));
    const gL = nDotL.div(nDotL.mul(float(1.0).sub(k)).add(k));

    const oneMinusVh = float(1.0).sub(vDotH);
    const o2 = oneMinusVh.mul(oneMinusVh);
    const fres = f0.add(vec3(1.0).sub(f0).mul(o2.mul(o2).mul(oneMinusVh)));

    return fres.mul(D.mul(gV).mul(gL).div(max(float(1e-4), nDotV.mul(4.0)))).mul(nDotL);
  }
);

const toneMapMineral = Fn(([raw_in]: [TslNode]) => {
  const raw = max(vec3(0.0), vec3(raw_in));
  const cCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const lum = dot(raw, vec3(0.2126, 0.7152, 0.0722));
  const num = raw.mul(raw.mul(2.18).add(0.035));
  const den = raw.mul(raw.mul(2.24).add(0.82)).add(0.12);
  const compressed = num.div(den);
  const warmRoll = smoothstep(float(2.4), float(6.8), lum).mul(0.24);
  return mix(compressed, cCalcite.mul(0.98), warmRoll);
});

/**
 * Creates the West (-X) Canyon Portal Material:
 * Watertight Catenary Timber-and-Iron Suspension Bridge, Recessed Multi-Tier Travertine Waterfall Grotto,
 * Translucent Galilean Free-Fall Spray Curtain, Fracture-Jointed Sandstone Arch, and Nabataean Cliff Sanctuary.
 */
export function createWestPortalMaterial(
  helpers: WestPortalSharedHelpers
): THREE.MeshBasicNodeMaterial {
  const {
    uCamLocal,
    uTime,
    uHoverWest,
    uPointerWest,
    buildPortalLocalRayNodes,
    mineralToothFbm,
  } = helpers;

  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cBurntSienna = vec3(...MINERAL_PALETTE.burntSienna.rInfLinear);
  const cHematiteRust = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear);
  const cCinnabar = vec3(...MINERAL_PALETTE.cinnabarVermilion.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
  const cLapis = vec3(...MINERAL_PALETTE.lapisUltramarine.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

  const evalWestDesertSky = Fn(([rd_in, sunDir_in]: [TslNode, TslNode]) => {
    const d = normalize(vec3(rd_in));
    const sunD = vec3(sunDir_in);

    const skyElev = clamp(d.y.mul(3.4).add(0.16), float(0.0), float(1.0));
    const horizonWarm = mix(
      mix(cBoneCalcite.mul(0.88), cYellowOchre.mul(0.82), float(0.28)),
      cAzurite.mul(1.25),
      float(0.45)
    );
    const ceruleanMid = mix(cAzurite.mul(1.55), cLapis.mul(1.22), float(0.46)).add(
      cBoneCalcite.mul(0.11)
    );
    const deepZenith = mix(cLapis.mul(1.18), cAzurite.mul(1.28), float(0.48));

    const lowerGrad = mix(horizonWarm, ceruleanMid, smoothstep(float(0.0), float(0.34), skyElev));
    const baseSky = mix(lowerGrad, deepZenith, smoothstep(float(0.28), float(0.88), skyElev));

    const sunCos = max(float(0.0), dot(d, sunD));
    const sunHalo = mix(cRealgarAmber, cBoneCalcite, float(0.56)).mul(pow(sunCos, float(10.0)).mul(0.45));
    return baseSky.add(sunHalo);
  });

  const evalCanyonEnv = Fn(([reflDir_in, rough_in, sunDir_in]: [TslNode, TslNode, TslNode]) => {
    const R = normalize(vec3(reflDir_in));
    const rough = clamp(float(rough_in), float(0.06), float(0.95));
    const sunD = vec3(sunDir_in);

    const skyMask = smoothstep(float(0.14).sub(rough.mul(0.12)), float(0.72), R.y);
    const skyCol = evalWestDesertSky(R, sunD).mul(float(1.25).sub(rough.mul(0.4)));

    const sunlitCliff = mix(cBurntSienna.mul(0.32), cYellowOchre.mul(0.36), float(0.45));
    const shadedCliff = mix(cAzurite.mul(0.14), cRawUmber.mul(0.14), float(0.5));
    const wallRefl = mix(shadedCliff, sunlitCliff, clamp(R.x.mul(0.5).add(0.5), float(0.0), float(1.0)));

    const nadirPool = mix(cCeladon.mul(0.52), cVerdigris.mul(0.48), float(0.48)).mul(
      invSmoothstep(-0.88, -0.24, R.y)
    );

    const sunAlign = max(float(0.0), dot(R, sunD));
    const sunExp = mix(float(26.0), float(5.0), rough);
    const sunGlint = mix(cBoneCalcite, cSporeSulfur, float(0.28))
      .mul(pow(sunAlign, sunExp))
      .mul(float(1.65).sub(rough.mul(0.85)));

    const doorBounce = mix(cBoneCalcite, cWarmKaolin, float(0.35))
      .mul(pow(max(float(0.0), R.z.negate()), float(4.0)))
      .mul(float(0.72).sub(rough.mul(0.3)));

    return mix(wallRefl.add(nadirPool), skyCol, skyMask).add(sunGlint).add(doorBounce);
  });

  /**
   * Analytical Translucent Galilean Free-Fall Waterfall Curtain & Rising Plunge Mist:
   * Intersects camera rays against 2 layered parabolic projectile water sheets (`z ~ 4.18 m`)
   * plus a 3D spherical spray cloud around the catch-basin plunge (`t < tSolid`).
   * Zero solid clay-tube geometry, zero step-exhaustion, genuine backlit water translucency!
   */
  const evalTranslucentWaterfall = Fn(
    ([ro_in, rd_in, tMax_in, sunDir_in]: [TslNode, TslNode, TslNode, TslNode]) => {
      const ro = vec3(ro_in);
      const rd = vec3(rd_in);
      const tMax = float(tMax_in);
      const sunD = vec3(sunDir_in);

      const accumCol = vec3(0.0).toVar();
      const accumAlpha = float(0.0).toVar();

      // Early-out spatial frustum gate: waterfall & plunge mist strictly inhabit x < -0.92 near z ~ 4.18 m!
      // Skips 100% of FBM taps across the remaining 88% of screen pixels with bit-identical output.
      const safeRdZ = rd.z.abs().lessThan(1e-4).select(float(1e-4), rd.z);
      const tMidFall = float(FALL_UPPER_Z).sub(ro.z).div(safeRdZ);
      const xAtFallPlane = ro.x.add(rd.x.mul(tMidFall));

      If(tMidFall.greaterThan(0.05).and(xAtFallPlane.lessThan(-0.88)), () => {
        // Upper free-fall sheet (y = +0.62 -> -2.06 m) pouring out of the carved sandstone spillway notch!
        for (let layer = 0; layer < 2; layer++) {
          const zPlane = layer === 0 ? FALL_UPPER_Z - 0.045 : FALL_UPPER_Z + 0.045;
          const tZ = float(zPlane).sub(ro.z).div(safeRdZ);
          If(tZ.greaterThan(0.1).and(tZ.lessThan(tMax)), () => {
            const pS = ro.add(rd.mul(tZ));
            const yMask = smoothstep(float(FALL_UPPER_BOT_Y - 0.04), float(FALL_UPPER_BOT_Y + 0.14), pS.y).mul(
              invSmoothstep(FALL_UPPER_TOP_Y - 0.08, FALL_UPPER_TOP_Y + 0.03, pS.y)
            );
            If(yMask.greaterThan(0.005), () => {
              const dropFrac = clamp(
                float(FALL_UPPER_TOP_Y).sub(pS.y).div(FALL_UPPER_TOP_Y - FALL_UPPER_BOT_Y),
                float(0.0),
                float(1.0)
              );
              const xParabolic = float(FALL_UPPER_LIP_X).add(sqrt(dropFrac.add(0.012)).mul(0.42));
              const halfSpreadX = float(0.075).add(dropFrac.mul(0.15));
              const xProfile = float(1.0).sub(
                smoothstep(halfSpreadX.mul(0.28), halfSpreadX, abs(pS.x.sub(xParabolic)))
              );

              If(xProfile.greaterThan(0.005), () => {
                const fallTau = sqrt(dropFrac.add(0.02)).mul(13.5).sub(uTime.mul(layer === 0 ? 5.6 : 6.4));
                const streamFbm = mineralToothFbm(
                  vec3(pS.x.mul(9.5), fallTau, float(layer * 3.7).add(pS.z.mul(8.0))),
                  float(1.35)
                );
                const fineJet = sin(pS.x.mul(48.0).add(fallTau.mul(2.1))).mul(0.25).add(0.5);
                const ribbon = smoothstep(float(0.26), float(0.76), streamFbm.mul(0.74).add(fineJet.mul(0.26)));
                const velThin = float(1.0).div(float(1.0).add(dropFrac.mul(0.38)));
                const layerAlpha = clamp(
                  yMask.mul(xProfile).mul(ribbon.mul(0.72).add(0.16)).mul(velThin).mul(0.56),
                  float(0.0),
                  float(0.65)
                );

                const forwardSun = pow(max(float(0.0), dot(rd, sunD.negate())), float(3.0)).mul(0.35);
                const coreTint = mix(cCeladon.mul(0.95), cVerdigris.mul(0.78), float(0.34));
                const sheetCol = mix(coreTint, cBoneCalcite.mul(1.22), smoothstep(float(0.25), float(0.78), ribbon))
                  .mul(float(0.88).add(forwardSun));

                const rem = float(1.0).sub(accumAlpha);
                accumCol.addAssign(sheetCol.mul(layerAlpha.mul(rem)));
                accumAlpha.addAssign(layerAlpha.mul(rem));
              });
            });
          });
        }

        // Lower secondary cascade spilling over the travertine rimstone lip (-2.08 -> -6.40 m)
        const tZLow = float(FALL_LOWER_Z).sub(ro.z).div(safeRdZ);
        If(tZLow.greaterThan(0.1).and(tZLow.lessThan(tMax)), () => {
          const pL = ro.add(rd.mul(tZLow));
          const yMaskL = smoothstep(float(FALL_LOWER_BOT_Y), float(FALL_LOWER_BOT_Y + 0.35), pL.y).mul(
            invSmoothstep(FALL_LOWER_TOP_Y - 0.12, FALL_LOWER_TOP_Y + 0.04, pL.y)
          );
          If(yMaskL.greaterThan(0.005), () => {
            const dropL = clamp(
              float(FALL_LOWER_TOP_Y).sub(pL.y).div(FALL_LOWER_TOP_Y - FALL_LOWER_BOT_Y),
              float(0.0),
              float(1.0)
            );
            const xCurveL = float(FALL_LOWER_LIP_X).add(sqrt(dropL.add(0.015)).mul(0.28));
            const xProfL = invSmoothstep(0.04, 0.16, abs(pL.x.sub(xCurveL)));
            If(xProfL.greaterThan(0.005), () => {
              const tauL = sqrt(dropL.add(0.02)).mul(15.0).sub(uTime.mul(5.8));
              const fbmL = mineralToothFbm(vec3(pL.x.mul(11.0), tauL, float(9.2)), float(1.4));
              const alphaL = clamp(
                yMaskL.mul(xProfL).mul(smoothstep(float(0.28), float(0.8), fbmL)).mul(0.52),
                float(0.0),
                float(0.55)
              );
              const colL = mix(cCeladon.mul(0.68), cBoneCalcite.mul(0.95), fbmL);
              const remL = float(1.0).sub(accumAlpha);
              accumCol.addAssign(colL.mul(alphaL.mul(remL)));
              accumAlpha.addAssign(alphaL.mul(remL));
            });
          });
        });

        // Soft 3D spherical rising plunge-mist cloud at the travertine pool impact
        const mistCenter = vec3(FALL_UPPER_LIP_X + 0.42, WEST_POOL_WATER_Y + 0.12, FALL_UPPER_Z);
        const oc = ro.sub(mistCenter);
        const tClosest = clamp(dot(oc.negate(), rd), float(0.1), tMax);
        const pMist = ro.add(rd.mul(tClosest));
        const dMistSq = dot(pMist.sub(mistCenter), pMist.sub(mistCenter));
        If(dMistSq.lessThan(0.42), () => {
          const mistRadial = invSmoothstep(0.06, 0.42, dMistSq);
          const mistFbm = mineralToothFbm(
            pMist.mul(3.2).sub(vec3(float(0.0), uTime.mul(0.85), float(0.0))),
            float(1.2)
          );
          const mistAlpha = clamp(mistRadial.mul(mistFbm).mul(0.36), float(0.0), float(0.34));
          const mistCol = mix(cCeladon.mul(0.92), cBoneCalcite.mul(1.12), float(0.68));
          const remM = float(1.0).sub(accumAlpha);
          accumCol.addAssign(mistCol.mul(mistAlpha.mul(remM)));
          accumAlpha.addAssign(mistAlpha.mul(remM));
        });
      });

      return vec4(accumCol, accumAlpha);
    }
  );

  const portalWest = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
  portalWest.colorNode = Fn(() => {
    const { ro, rd, edgeAo } = buildPortalLocalRayNodes('west', uCamLocal);
    const hoverW = uHoverWest;
    const ptr = uPointerWest;

    const swayAmp = sin(uTime.mul(1.12))
      .mul(0.016)
      .add(ptr.x.mul(hoverW).mul(0.075).mul(cos(uTime.mul(1.65))));

    const sunShiftX = ptr.x.mul(hoverW).mul(0.2).add(sin(uTime.mul(0.24)).mul(0.02));
    const sunShiftY = ptr.y.mul(hoverW).mul(0.11);
    const sunDir = normalize(
      vec3(float(0.46).add(sunShiftX), float(0.77).add(sunShiftY), float(-0.44))
    );

    // Stage 1: Fast branchless coarse-envelope empty-space sphere tracing
    const t = float(0.02).toVar();
    const hit = float(0.0).toVar();
    const maxDist = float(28.5);

    Loop(22, () => {
      const p = ro.add(rd.mul(t));
      const dEnv = westCanyonEnvelopeSdf(p);
      If(dEnv.lessThan(0.03).or(t.greaterThan(maxDist)), () => {
        Break();
      });
      t.addAssign(dEnv.mul(0.95));
    });

    // Stage 2: Exact detail sphere tracing with post-silhouette escape acceleration
    const prevD = float(1e4).toVar();
    If(t.lessThanEqual(maxDist), () => {
      Loop(88, () => {
        const p = ro.add(rd.mul(t));
        const d = westCanyonSdf(p, swayAmp);
        const hitEps = max(float(0.0025), t.mul(0.00155));
        If(d.lessThan(hitEps), () => {
          hit.assign(1.0);
          Break();
        });
        const escaping = d.greaterThan(prevD);
        const stepFactor = escaping.select(float(0.98), d.greaterThan(0.08).select(float(0.95), float(0.9)));
        prevD.assign(d);
        t.addAssign(max(hitEps, d.mul(stepFactor)));
        If(t.greaterThan(maxDist), () => {
          Break();
        });
      });
    });

    // Zero 1-px sky halos on silhouette edges: if a grazing ray exhausted steps inside the canyon (`t < maxDist - 0.5`),
    // advance it to the rear sandstone cliff plane (`z = 13.86`) rather than leaking skyCol or shading empty air!
    If(hit.lessThan(0.5).and(t.lessThan(maxDist.sub(0.5))), () => {
      const tRearEst = clamp(float(13.86).sub(ro.z).div(max(float(0.08), rd.z)), t, maxDist);
      const pRearEst = ro.add(rd.mul(tRearEst));
      If(pRearEst.y.lessThan(0.68), () => {
        t.assign(tRearEst);
        hit.assign(1.0);
      });
    });

    const skyCol = evalWestDesertSky(rd, sunDir);
    const finalCol = skyCol.toVar();
    const tScene = t.toVar();

    If(hit.greaterThan(0.5), () => {
      const pHit = ro.add(rd.mul(t));
      const V = rd.negate();
      const parts = westCanyonParts(pHit, swayAmp);

      const dTotal = parts.x;
      const dTimberPart = parts.y;
      const dIronPart = parts.z;
      const dLimePart = parts.w;

      const normEps = max(float(0.0015), t.mul(0.00065));
      const nGeom = westCanyonNormalFast(pHit, swayAmp, dTotal, normEps);

      // ---------------------------------------------------------------------
      // Exact Relative-Delta Material Classification (Zero Distance Bleed!)
      // Comparing `dPart - dTotal` keeps thin 1 cm cables & far stanchions 100% iron at t = 12 m!
      // ---------------------------------------------------------------------
      const rPoolCheck = length(
        vec2(pHit.x.sub(WEST_POOL_X).mul(1.04), pHit.z.sub(WEST_POOL_Z).mul(0.88))
      );
      const dCatchSurf = max(pHit.y.sub(WEST_POOL_WATER_Y), rPoolCheck.sub(WEST_POOL_INNER_R + 0.035));
      const dWaterPart = min(pHit.y.sub(WEST_GORGE_WATER_Y), dCatchSurf);

      const isPoolWater = invSmoothstep(0.002, 0.009, dWaterPart.sub(dTotal)).mul(
        smoothstep(float(0.68), float(0.92), nGeom.y)
      );
      const isIron = invSmoothstep(0.0015, 0.006, dIronPart.sub(dTotal)).mul(
        float(1.0).sub(isPoolWater)
      );
      const isTimber = invSmoothstep(0.0015, 0.006, dTimberPart.sub(dTotal))
        .mul(float(1.0).sub(isPoolWater))
        .mul(float(1.0).sub(isIron));
      const isLimestone = invSmoothstep(0.0015, 0.006, dLimePart.sub(dTotal))
        .mul(float(1.0).sub(isPoolWater))
        .mul(float(1.0).sub(isIron))
        .mul(float(1.0).sub(isTimber));
      const isSandstone = clamp(
        float(1.0).sub(max(max(isPoolWater, isIron), max(isTimber, isLimestone))),
        float(0.0),
        float(1.0)
      );

      // True 3D tetrahedral mineral FBM grain (zero axis-aligned egg-carton checkerboard on planar cliffs!)
      const grain = float(0.5).toVar();
      If(isIron.lessThan(0.92).and(isPoolWater.lessThan(0.92)), () => {
        grain.assign(mineralToothFbm(pHit, float(3.4)));
      });
      const fineGrain = grain;

      // ---------------------------------------------------------------------
      // 1. Aeolian Cross-Bedded Navajo Sandstone + Wet Spillway Varnish (Zero Pinstripe Pajamas!)
      // ---------------------------------------------------------------------
      // Sweeping inclined dune foresets bounded by gently dipping truncation planes
      const duneSetCoord = pHit.y.mul(1.05).add(pHit.z.mul(0.09)).sub(pHit.x.mul(0.06)).add(grain.mul(0.28));
      const duneSetId = floor(duneSetCoord);
      const setDipX = sin(duneSetId.mul(2.73)).mul(1.35);
      const setDipZ = cos(duneSetId.mul(1.91)).mul(1.15);
      const foresetPhase = pHit.y
        .mul(7.2)
        .add(pHit.x.mul(setDipX))
        .add(pHit.z.mul(setDipZ))
        .add(grain.mul(1.65));
      const foresetWave = sin(foresetPhase).mul(0.5).add(0.5);
      const partingSeam = smoothstep(float(0.92), float(0.99), abs(fract(duneSetCoord).sub(0.5)).mul(2.0));

      const inArchZone = bellTsl(pHit.z.sub(5.42).div(0.95)).mul(smoothstep(float(-0.2), float(0.25), pHit.y));
      const archJointCoordA = pHit.x.mul(4.1).sub(pHit.y.mul(2.7)).add(grain.mul(1.4));
      const archJointCoordB = pHit.x.mul(6.8).add(pHit.z.mul(3.4)).sub(pHit.y.mul(1.8)).add(grain.mul(1.1));
      const archFracture = clamp(
        smoothstep(float(0.91), float(0.985), sin(archJointCoordA).mul(0.5).add(0.5)).add(
          smoothstep(float(0.93), float(0.99), cos(archJointCoordB).mul(0.5).add(0.5)).mul(0.75)
        ),
        float(0.0),
        float(1.0)
      ).mul(inArchZone);

      // Aperiodic 3D seepage desert varnish (never periodic sin(x * 5.8) vertical wallpaper stripes!)
      const varnishNoise = mineralToothFbm(
        vec3(pHit.x.mul(0.95), pHit.y.mul(0.22), pHit.z.mul(0.95)),
        float(1.0)
      );
      const wetChuteMask = bellTsl(pHit.z.sub(FALL_UPPER_Z).div(0.58))
        .mul(invSmoothstep(-1.85, -1.15, pHit.x))
        .mul(invSmoothstep(0.65, 1.15, pHit.y));
      const desertVarnish = clamp(
        smoothstep(float(0.56), float(0.84), varnishNoise)
          .mul(invSmoothstep(0.22, 0.55, abs(nGeom.y)))
          .mul(float(1.0).sub(inArchZone.mul(0.65)))
          .add(wetChuteMask.mul(0.75)),
        float(0.0),
        float(1.0)
      );

      const sandstoneWarm = mix(cBurntSienna.mul(0.86), cYellowOchre.mul(0.84), foresetWave.mul(0.32).add(grain.mul(0.18)));
      const sandstoneRed = mix(
        sandstoneWarm,
        mix(cHematiteRust.mul(0.74), cCinnabar.mul(0.68), float(0.24)),
        smoothstep(float(0.35), float(0.78), grain).mul(0.26)
      );
      const sandstoneBanded = mix(sandstoneRed, cRawUmber.mul(0.34), partingSeam.mul(0.48)).add(
        cWarmKaolin.mul(fineGrain.sub(0.5).mul(0.11))
      );
      const varnishTone = mix(cRawUmber.mul(0.15), cHematiteRust.mul(0.2), float(0.38));
      const sandstoneAlbedo = mix(
        mix(sandstoneBanded, varnishTone, desertVarnish.mul(0.58)),
        cRawUmber.mul(0.14),
        archFracture.mul(0.65)
      );

      // ---------------------------------------------------------------------
      // 2. Foreground Dressed Rim Flagstone, Travertine Terraces & Nabataean Rose-Limestone Sanctuary
      //    (Pure 3D mineral FBM + subtle rose-ochre Petra veins — ZERO swirling plywood contour rings!)
      // ---------------------------------------------------------------------
      const isTravertineBasin = invSmoothstep(-1.15, -0.75, pHit.x)
        .mul(smoothstep(float(2.0), float(2.6), pHit.z))
        .mul(invSmoothstep(5.6, 6.2, pHit.z));
      const isFarTemple = smoothstep(float(10.8), float(11.4), pHit.z);
      const isFlutedColOrPed = isFarTemple.mul(
        smoothstep(float(-1.36), float(-1.28), pHit.y).mul(invSmoothstep(13.48, 13.55, pHit.z))
      );
      const inDarkDoorRecess = invSmoothstep(0.35, 0.42, abs(pHit.x))
        .mul(smoothstep(float(-1.48), float(-1.4), pHit.y))
        .mul(invSmoothstep(-0.5, -0.44, pHit.y))
        .mul(smoothstep(float(13.52), float(13.68), pHit.z));

      const inDentilBand = isFarTemple
        .mul(smoothstep(float(-0.215), float(-0.2), pHit.y))
        .mul(invSmoothstep(-0.155, -0.14, pHit.y))
        .mul(invSmoothstep(1.68, 1.75, abs(pHit.x)));
      const dentilTooth = smoothstep(float(0.35), float(0.75), sin(pHit.x.mul(36.0)).mul(0.5).add(0.5));

      const alongStone = abs(nGeom.z).greaterThan(abs(nGeom.x)).select(pHit.x, pHit.z);
      const lBlkU = alongStone.mul(1.32).add(1024.0);
      const lBlkV = (abs(nGeom.y).greaterThan(0.75).select(pHit.z, pHit.y)).mul(1.95).add(1024.0);
      const lRowShift = fract(floor(lBlkV).mul(0.5).add(1024.0));
      const uLBlk = fract(lBlkU.add(lRowShift).add(1024.0));
      const vLBlk = fract(lBlkV);
      const limeJoint = max(
        smoothstep(float(0.474), float(0.496), abs(uLBlk.sub(0.5))),
        smoothstep(float(0.47), float(0.495), abs(vLBlk.sub(0.5)))
      )
        .mul(float(1.0).sub(clamp(isTravertineBasin, float(0.0), float(1.0))))
        .mul(float(1.0).sub(isFlutedColOrPed.mul(0.95)));
      const lBlkTint = fract(abs(sin(floor(lBlkU).mul(19.7).add(floor(lBlkV).mul(53.3))).mul(43758.5453)));

      const nearFlagstoneCol = mix(
        mix(cWarmKaolin.mul(0.92), cYellowOchre.mul(0.82), float(0.24).add(lBlkTint.mul(0.1))),
        cBoneCalcite.mul(1.02),
        clamp(float(0.46).add(fineGrain.sub(0.5).mul(0.22)).sub(grain.sub(0.5).mul(0.16)), float(0.22), float(0.74))
      );
      // Authentic Wadi Musa rose-sandstone/limestone subtle horizontal mineral veins on Petra sanctuary
      const petraVein = sin(pHit.y.mul(5.2).add(pHit.x.mul(0.45)).add(grain.mul(1.1))).mul(0.5).add(0.5);
      const petraRoseCol = mix(
        mix(cWarmKaolin.mul(0.96), cYellowOchre.mul(0.92), float(0.38).add(fineGrain.sub(0.5).mul(0.12))),
        cBurntSienna.mul(0.78),
        float(0.18).add(petraVein.mul(0.11)).add(lBlkTint.mul(0.05))
      );
      const travertineCream = mix(
        mix(cWarmKaolin.mul(0.96), cBoneCalcite.mul(1.04), float(0.55)),
        cYellowOchre.mul(0.84),
        grain.mul(0.24)
      );
      const baseLimeCol = mix(
        mix(nearFlagstoneCol, petraRoseCol, isFarTemple),
        travertineCream,
        clamp(isTravertineBasin, float(0.0), float(1.0))
      );

      const wetRimMask = clamp(isTravertineBasin, float(0.0), float(1.0)).mul(
        invSmoothstep(WEST_POOL_WATER_Y + 0.08, WEST_POOL_WATER_Y + 0.34, pHit.y)
      );
      const wetTravertine = mix(
        baseLimeCol,
        mix(cCeladon.mul(0.62), cRawUmber.mul(0.48), float(0.48)),
        wetRimMask.mul(0.44)
      );
      const limestoneAlbedo = mix(wetTravertine, cRawUmber.mul(0.34), limeJoint.mul(0.46))
        .mul(float(1.0).sub(inDentilBand.mul(dentilTooth).mul(0.52)))
        .mul(float(1.0).sub(inDarkDoorRecess.mul(0.92)));

      // ---------------------------------------------------------------------
      // 3. Bleached Silvered Desert Cedar Suspension-Bridge Planks
      // ---------------------------------------------------------------------
      const sSpanHit = clamp(pHit.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
      const bxHit = pHit.x.sub(sin(sSpanHit.mul(Math.PI)).mul(swayAmp));
      const plankIdxShade = floor(pHit.z.sub(WEST_BRIDGE_Z0).div(PLANK_PITCH).add(0.5));
      const plankVar = fract(abs(sin(plankIdxShade.mul(37.19)).mul(43758.5453)));
      const woodGrainCoord = bxHit.mul(4.5).add(fineGrain.sub(0.5).mul(0.6)).add(plankVar.mul(3.1));
      const woodFiber = sin(woodGrainCoord.mul(16.0).add(grain.mul(3.5))).mul(0.5).add(0.5);
      const footWear = invSmoothstep(0.18, 0.54, abs(bxHit));
      const isPlankTop = smoothstep(float(0.55), float(0.85), nGeom.y);
      const boltStain = smoothstep(float(0.46), float(0.62), abs(bxHit));
      const cedarSide = mix(cRawUmber.mul(0.28), cWarmKaolin.mul(0.42), woodFiber.mul(0.32));
      const cedarTop = mix(
        mix(cRawUmber.mul(0.44), cWarmKaolin.mul(0.76), float(0.56)),
        cBoneCalcite.mul(0.84),
        footWear.mul(0.34).add(woodFiber.mul(0.2)).add(plankVar.mul(0.16))
      );
      const timberAlbedo = mix(mix(cedarSide, cedarTop, isPlankTop), cRawUmber.mul(0.16), boltStain.mul(0.4));

      // ---------------------------------------------------------------------
      // 4. Hand-Forged Blackened Wrought Iron & Coiled Wire-Rope (100% True Gunmetal Across Entire Span!)
      // ---------------------------------------------------------------------
      const ropeTwist = sin(pHit.z.mul(92.0).add(pHit.y.mul(44.0))).mul(0.5).add(0.5);
      const ironAlbedo = mix(vec3(0.014, 0.016, 0.02), vec3(0.028, 0.031, 0.036), ropeTwist.mul(0.45));

      const solidAlbedo = mix(
        mix(mix(sandstoneAlbedo, limestoneAlbedo, isLimestone), timberAlbedo, isTimber),
        ironAlbedo,
        isIron
      );

      // ---------------------------------------------------------------------
      // Clean Tangent-Projected Micro-Normal Perturbation (Zero Sinusoidal Moire!)
      // ---------------------------------------------------------------------
      const microTooth = fineGrain.sub(0.5);
      const rawBump = vec3(
        microTooth.mul(0.055).add(cos(archJointCoordA).mul(archFracture).mul(0.13)),
        cos(foresetPhase)
          .mul(0.045)
          .sub(sin(archJointCoordB).mul(archFracture).mul(0.1))
          .mul(isSandstone)
          .add(sin(vLBlk.mul(TWO_PI)).mul(limeJoint).mul(0.075).mul(isLimestone)),
        sin(woodGrainCoord.mul(16.0))
          .mul(0.058)
          .mul(isTimber)
          .add(microTooth.mul(0.042).mul(isLimestone))
      );
      const tanBump = rawBump.sub(nGeom.mul(dot(rawBump, nGeom)));
      const n = normalize(nGeom.add(tanBump));

      const stoneRough = mix(float(0.84), float(0.32), desertVarnish);
      const limeRough = mix(float(0.62), float(0.24), wetRimMask);
      const timberRough = mix(float(0.78), float(0.56), footWear);
      const ironRough = float(0.32);
      const matRough = mix(
        mix(mix(stoneRough, limeRough, isLimestone), timberRough, isTimber),
        ironRough,
        isIron
      );
      const matF0 = mix(vec3(0.038), vec3(0.24, 0.26, 0.3), isIron);

      // ---------------------------------------------------------------------
      // 16-Step Smooth Golden-Hour Shadow March (0.032 m min step eliminates cornice comb banding!)
      // ---------------------------------------------------------------------
      const sh = float(1.0).toVar();
      If(isPoolWater.lessThan(0.5), () => {
        const ts = float(0.048).toVar();
        Loop(13, () => {
          const hs = westCanyonShadowSdf(pHit.add(nGeom.mul(0.02)).add(sunDir.mul(ts)), swayAmp);
          sh.assign(min(sh, clamp(hs.mul(10.5).div(ts), float(0.0), float(1.0))));
          ts.addAssign(clamp(hs, float(0.036), float(0.98)));
          If(sh.lessThan(0.015).or(ts.greaterThan(14.5)), () => {
            Break();
          });
        });
      });

      const ao = clamp(
        westCanyonSdf(pHit.add(nGeom.mul(0.15)), swayAmp)
          .div(0.15)
          .mul(0.58)
          .add(westCanyonShadowSdf(pHit.add(nGeom.mul(0.56)), swayAmp).div(0.56).mul(0.42)),
        float(0.18),
        float(1.0)
      );

      const nDotL = max(float(0.0), dot(n, sunDir));
      const sunRadiance = mix(cBoneCalcite, cRealgarAmber, float(0.28)).mul(2.85);

      const skyHemi = clamp(n.y.mul(0.5).add(0.5), float(0.0), float(1.0));
      const ledgeTopRim = smoothstep(float(0.18), float(0.68), n.y).mul(isSandstone);
      const coolAzuriteShade = mix(cAzurite.mul(0.95), cLapis.mul(0.78), float(0.36))
        .mul(float(0.16).add(skyHemi.mul(0.34)).add(ledgeTopRim.mul(0.22)))
        .mul(float(1.0).sub(sh.mul(0.32)))
        .mul(ao);

      const warmCanyonBounce = mix(cBurntSienna, cYellowOchre, float(0.48))
        .mul(float(0.12).add(abs(n.x).mul(0.24)).add(ledgeTopRim.mul(0.28)).add(max(float(0.0), n.y.negate()).mul(0.18)))
        .mul(ao);

      const distToPool = length(
        vec3(pHit.x.sub(WEST_POOL_X), pHit.y.sub(WEST_POOL_WATER_Y).mul(0.65), pHit.z.sub(WEST_POOL_Z))
      );
      const poolProx = bellTsl(distToPool.div(2.25)).add(
        invSmoothstep(-5.8, -3.2, pHit.y).mul(max(float(0.0), n.y.negate()).mul(0.55))
      );
      const causticWave = sin(pHit.x.mul(5.2).add(pHit.z.mul(4.6)).sub(uTime.mul(2.3))).mul(0.5).add(0.5);
      const turquoiseBounce = mix(cCeladon, cVerdigris, causticWave.mul(0.55))
        .mul(poolProx.mul(0.3))
        .mul(ao);

      const specSun = evalGgxSpec(n, V, sunDir, matRough, matF0).mul(sunRadiance).mul(sh);
      const reflDir = reflect(rd, n);
      const rawEnvCol = evalCanyonEnv(reflDir, matRough, sunDir);
      const envLum = dot(rawEnvCol, vec3(0.2126, 0.7152, 0.0722));
      const neutralSteelEnv = mix(rawEnvCol, cBoneCalcite.mul(envLum.mul(0.92)), float(0.8));
      const envCol = mix(rawEnvCol, neutralSteelEnv, isIron);
      const nDotV = clamp(dot(n, V), float(0.0), float(1.0));
      const schlick = pow(float(1.0).sub(nDotV), float(5.0));
      const envWeight = mix(
        desertVarnish.mul(0.06).add(wetRimMask.mul(0.16)),
        float(0.34).add(schlick.mul(0.22)),
        isIron
      );

      const diffuseIrrad = sunRadiance
        .mul(nDotL.mul(sh).mul(float(1.0).sub(isIron.mul(0.82))))
        .add(coolAzuriteShade)
        .add(warmCanyonBounce)
        .add(turquoiseBounce);

      const litSolid = solidAlbedo
        .mul(diffuseIrrad)
        .add(specSun)
        .add(envCol.mul(mix(vec3(1.0), matF0.mul(1.8), isIron)).mul(envWeight))
        .toVar();

      litSolid.mulAssign(float(1.0).sub(inDarkDoorRecess.mul(0.93)));

      // ---------------------------------------------------------------------
      // 5. Physically Grounded Beer-Lambert Turquoise Plunge Pool & Deep Gorge River
      //    (True geometric bowl depth + refractive floor caustics + Gerstner ripples — ZERO bullseye paint rings!)
      // ---------------------------------------------------------------------
      If(isPoolWater.greaterThan(0.5), () => {
        const isUpperBasin = pHit.y.greaterThan(-4.0).select(float(1.0), float(0.0));
        const srcX = isUpperBasin.greaterThan(0.5).select(float(FALL_UPPER_LIP_X + 0.42), float(FALL_LOWER_LIP_X + 0.28));
        const srcZ = isUpperBasin.greaterThan(0.5).select(float(FALL_UPPER_Z), float(FALL_LOWER_Z));
        const rImpact = length(vec2(pHit.x.sub(srcX), pHit.z.sub(srcZ)));

        // Multi-directional capillary/gravity wave normals (zero pigment bullseye modulation!)
        const wFbmA = mineralToothFbm(
          vec3(pHit.x.mul(3.8).add(uTime.mul(0.55)), float(0.2), pHit.z.mul(3.8).sub(uTime.mul(0.42))),
          float(1.5)
        );
        const wFbmB = mineralToothFbm(
          vec3(pHit.x.mul(7.6).sub(uTime.mul(0.75)), float(1.7), pHit.z.mul(7.6).add(uTime.mul(0.62))),
          float(1.5)
        );
        const rippleDecay = bellTsl(rImpact.div(0.85));
        const rippleSlope = cos(rImpact.mul(24.0).sub(uTime.mul(6.2))).mul(rippleDecay).mul(0.048);
        const dWaveX = pHit.x
          .sub(srcX)
          .div(max(float(0.08), rImpact))
          .mul(rippleSlope)
          .add(wFbmA.sub(0.5).mul(0.075))
          .add(wFbmB.sub(0.5).mul(0.045));
        const dWaveZ = pHit.z
          .sub(srcZ)
          .div(max(float(0.08), rImpact))
          .mul(rippleSlope)
          .add(wFbmB.sub(0.5).mul(0.075))
          .sub(wFbmA.sub(0.5).mul(0.045));
        const nWater = normalize(vec3(dWaveX.negate(), float(1.0), dWaveZ.negate()));

        // Strictly geometric water column depth above the concave travertine bowl floor!
        const normBasinR = clamp(rPoolCheck.div(WEST_POOL_INNER_R + 0.03), float(0.0), float(1.0));
        const geomBowlDepth = float(0.46).sub(normBasinR.mul(normBasinR).mul(0.32));
        const viewSlant = float(1.0).div(max(float(0.32), abs(rd.y)));
        const opticalPath = isUpperBasin
          .greaterThan(0.5)
          .select(geomBowlDepth.mul(min(viewSlant, float(2.4))), float(1.95));

        // Refracted submerged travertine floor with live sunlit water caustics
        const pSubmerged = pHit.sub(vec3(dWaveX.mul(0.18), geomBowlDepth, dWaveZ.mul(0.18)));
        const causticA = sin(pSubmerged.x.mul(13.5).add(pSubmerged.z.mul(11.2)).sub(uTime.mul(2.8)));
        const causticB = cos(pSubmerged.x.mul(10.8).sub(pSubmerged.z.mul(14.6)).add(uTime.mul(2.3)));
        const causticNet = pow(clamp(causticA.mul(causticB).mul(0.5).add(0.5), float(0.0), float(1.0)), float(3.0));
        const submergedFloor = mix(cWarmKaolin.mul(0.76), cYellowOchre.mul(0.68), float(0.32)).add(
          mix(cBoneCalcite, cCeladon, float(0.45)).mul(causticNet.mul(0.55))
        );

        // Beer-Lambert spectral attenuation + fine suspended calcite/glauconite mineral scatter
        const beerT = vec3(
          exp(opticalPath.mul(-2.65)),
          exp(opticalPath.mul(-0.92)),
          exp(opticalPath.mul(-0.74))
        ).mul(isUpperBasin);
        const upperVolumeScatter = mix(cVerdigris.mul(0.66), cCeladon.mul(0.78), float(0.46));
        const deepGorgeWater = mix(
          mix(cVerdigris.mul(0.24), cCeladon.mul(0.22), float(0.4)),
          cAzurite.mul(0.22),
          float(0.45)
        );
        const inScatter = mix(deepGorgeWater, upperVolumeScatter, isUpperBasin);
        const refractedPool = submergedFloor.mul(beerT).add(inScatter.mul(vec3(1.0).sub(beerT)));

        // Organic FBM-broken aerated whitewater foam crown around plunge impact (zero circular bullseye!)
        const foamNoise = mineralToothFbm(
          vec3(pHit.x.mul(6.5), uTime.mul(0.9), pHit.z.mul(6.5)),
          float(1.4)
        );
        const plungeCrown = bellTsl(rImpact.div(0.28)).mul(smoothstep(float(0.22), float(0.74), foamNoise));
        const waterBody = mix(refractedPool, cBoneCalcite.mul(1.08), clamp(plungeCrown.mul(0.88), float(0.0), float(0.86)));

        const wNdotV = clamp(dot(nWater, V), float(0.03), float(1.0));
        const rawFresW = float(0.02).add(float(0.98).mul(pow(float(1.0).sub(wNdotV), float(5.0))));
        const fresW = mix(min(rawFresW.mul(0.28), float(0.18)), min(rawFresW.mul(0.55), float(0.32)), isUpperBasin);
        const wRefl = evalCanyonEnv(reflect(rd, nWater), float(0.08), sunDir);
        const wSunSpec = evalGgxSpec(nWater, V, sunDir, float(0.07), vec3(0.02)).mul(sunRadiance);

        const litWater = waterBody
          .mul(isUpperBasin.mul(0.52).add(0.48))
          .mul(float(1.0).sub(fresW))
          .add(wRefl.mul(fresW))
          .add(wSunSpec.mul(0.65));

        litSolid.assign(litWater);
      });

      // Depth-stratified atmospheric perspective (muted smoky desert-chasm mist; NEVER saturates foreground iron!)
      const inDeepChasm = invSmoothstep(-3.6, -1.65, pHit.y).mul(smoothstep(float(5.2), float(10.5), t));
      const upperFogFactor = clamp(float(1.0).sub(exp(t.mul(-0.0095))), float(0.0), float(0.28)).mul(
        float(1.0).sub(isIron.mul(0.65))
      );
      const chasmFogFactor = clamp(inDeepChasm.mul(0.46).add(upperFogFactor), float(0.0), float(0.54));

      const upperAerialCol = mix(
        mix(cWarmKaolin.mul(0.86), cYellowOchre.mul(0.82), float(0.38)),
        cAzurite.mul(0.95),
        float(0.36)
      );
      const deepAbyssCol = mix(
        mix(cAzurite.mul(0.26), cCeladon.mul(0.22), float(0.42)),
        cRawUmber.mul(0.2),
        float(0.34)
      );
      const aerialCol = mix(upperAerialCol, deepAbyssCol, invSmoothstep(-3.3, -1.45, pHit.y));
      const effectiveFog = chasmFogFactor.mul(float(1.0).sub(inDarkDoorRecess.mul(0.9)));
      finalCol.assign(mix(litSolid, aerialCol, effectiveFog));
    });

    // Composite Translucent Volumetric Gravity Waterfall Curtain & Rising Plunge Mist in front of `tScene`!
    const fallRgba = evalTranslucentWaterfall(ro, rd, tScene, sunDir);
    finalCol.assign(finalCol.mul(float(1.0).sub(fallRgba.w)).add(fallRgba.xyz));

    // 5-Tap Diagonal Golden-Hour Canyon Sun-Blade (starts past z = 3.5 m so foreground iron stays crisp black!)
    const beamAccum = float(0.0).toVar();
    const maxBeamT = min(tScene, float(15.2));
    for (let s = 0; s < 5; s++) {
      const fracS = (s + 0.42) / 5.0;
      const pB = ro.add(rd.mul(maxBeamT.mul(fracS)));

      const diagCoord = pB.y.sub(pB.x.mul(0.92)).add(0.62).sub(ptr.y.mul(hoverW).mul(0.28));
      const inDiagonalBlade = bellTsl(diagCoord.div(0.76))
        .mul(smoothstep(float(3.8), float(6.8), pB.z))
        .mul(invSmoothstep(12.6, 14.6, pB.z));

      const sunClear = smoothstep(
        float(0.12),
        float(0.72),
        westCanyonEnvelopeSdf(pB.add(sunDir.mul(1.85)))
      );

      beamAccum.addAssign(inDiagonalBlade.mul(sunClear).mul(0.062));
    }

    const sunBladeRadiance = mix(cRealgarAmber, mix(cYellowOchre, cBoneCalcite, float(0.55)), float(0.58)).mul(
      beamAccum.mul(float(1.0).add(hoverW.mul(0.32)))
    );

    const nearFrameAo = mix(float(1.0), edgeAo, exp(tScene.mul(-0.85)));
    return toneMapMineral(finalCol.add(sunBladeRadiance).mul(nearFrameAo));
  })();

  return portalWest;
}
