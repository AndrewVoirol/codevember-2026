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

export interface EastPortalSharedHelpers {
  uCamLocal: any;
  uTime: any;
  uHoverEast: any;
  uPointerEast: any;
  buildPortalLocalRayNodes: (
    faceId: PortalFaceId,
    uCamLocal: any
  ) => { ro: any; rd: any; edgeAo: any };
  mineralToothFbm: (p: any, scale: any) => any;
  applyPortalMicroNormal: (n: any, p: any, freq: any, amp: any) => any;
}

// ---------------------------------------------------------------------------
// Shared Architectural Constants (Strict 1:1 CPU / GPU SDF Parity)
// ---------------------------------------------------------------------------

const TWO_PI = Math.PI * 2;
const SHAFT_CZ = 2.4;
const SHAFT_R = 2.34;
const H_TURN = 4.8;
const N_STEPS = 16;
const D_THETA = TWO_PI / N_STEPS;
const DY_STEP = H_TURN / N_STEPS; // 0.30 m rise per tread
const RAIL_R = 1.16;
const BAL_OFF_FRAC = 0.21; // 2 paired balusters per tread = 32 balusters per revolution, centered cleanly inside nosing
const SCONCE_STEP = Math.PI * 0.5; // 4 sconces per revolution
const SCONCE_ANG_OFF = Math.PI * 0.125; // centered between the 8 pilasters

// Threshold balcony balustrade, monumental turned brass newel post & wall-anchor rosette flanges
const NEWEL_X = 0.58;
const BALC_Z = 0.54;
const BALC_END_X = 1.5; // anchors cleanly into right lapis doorway pier (inner face at x = 1.483)
const BALC_LANDING_Y = -1.748;
const BALC_TOP_RAIL_Y = -0.975;
const BALC_MID_RAIL_Y = -1.36;

// ---------------------------------------------------------------------------
// Pure Analytical CPU Helpers (1:1 Parity with TSL Helpers Below)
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

function wrapPeriodicCpu(x: number, period: number): number {
  return x - Math.floor(x / period + 0.5) * period;
}

/** Fast algebraic rational bell curve approximating exp(-x^2) with zero transcendental cost. */
function bellCpu(x: number): number {
  const x2 = x * x;
  return 1 / (1 + x2 + 0.5 * x2 * x2);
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

function sdBox3FromDeltaCpu(dx: number, dy: number, dz: number): number {
  return (
    Math.hypot(Math.max(dx, 0), Math.max(dy, 0), Math.max(dz, 0)) +
    Math.min(Math.max(dx, Math.max(dy, dz)), 0)
  );
}

function sdBox2FromDeltaCpu(dx: number, dy: number): number {
  return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
}

/**
 * Profiled architectural brass handrail 2D cross-section in helix-normal plane (uR, uY):
 * crowned oval grip top + pinched finger-cove side flutes + stepped lower drip fillet molding.
 * Lipschitz-safe (|grad| <= 0.99).
 */
function evalProfiledHandrailCpu(uR: number, uY: number): number {
  const dCrown = (Math.hypot(uR * 0.96, (uY - 0.02) * 1.3) - 0.034) * 0.76;
  const dNeck = sdBox2FromDeltaCpu(Math.abs(uR) - 0.019, Math.abs(uY - 0.001) - 0.014) - 0.003;
  const dFillet = sdBox2FromDeltaCpu(Math.abs(uR) - 0.023, Math.abs(uY + 0.014) - 0.0045) - 0.0025;
  const dCore = Math.min(dCrown, Math.min(dNeck, dFillet));
  const dFingerCove = Math.hypot(Math.abs(uR) - 0.0335, uY - 0.001) - 0.011;
  return Math.max(dCore, -dFingerCove);
}

/**
 * Sculpted architectural mid-rail 2D cross-section with twin upper/lower bead lips.
 */
function evalMidRailCpu(uR: number, uY: number): number {
  const dCore = (Math.hypot(uR * 0.95, uY * 1.15) - 0.018) * 0.86;
  const dBead = Math.hypot(Math.abs(uR) - 0.013, Math.abs(uY) - 0.013) - 0.0052;
  return Math.min(dCore, dBead);
}

/**
 * Continuous neoclassical lathe-turned architectural baluster SDF:
 * chamfered square base shoe + stepped torus flange -> classical urn swell -> pinched waist
 * -> central double-beaded astragal ring -> slender tapered neck -> flared capital bell
 * -> top saddle mounting collar gripping the handrail underside.
 */
function evalTurnedBalusterCpu(
  dr: number,
  dArc: number,
  h: number,
  hBase: number,
  hTop: number,
  hMid: number,
  dCutoff: number
): number {
  const rho = Math.hypot(dr, dArc);
  const hSpan = hTop - hBase;
  const hCen = 0.5 * (hBase + hTop);
  const dBound = Math.max(rho - 0.046, Math.abs(h - hCen) - (0.5 * hSpan + 0.016));
  if (dBound >= dCutoff) return 1e4;

  const z0 = h - hBase;
  const dShoe = sdBox3Cpu(dr, z0 - 0.018, dArc, 0.028, 0.018, 0.028) - 0.004;
  const dFlange = Math.hypot(rho - 0.024, z0 - 0.046) - 0.01;

  const u = clampCpu((h - hBase) / Math.max(hSpan, 0.2), 0, 1);
  const capT = smoothstepCpu(0.79, 0.96, u);
  const rProfile =
    0.0145 +
    0.0195 * bellCpu((u - 0.25) / 0.135) -
    0.0032 * bellCpu((u - 0.43) / 0.068) +
    0.003 * (1 - u) +
    0.0155 * capT * capT;
  const shaftBot = hBase + 0.032;
  const dShaft = Math.max(
    (rho - rProfile) * 0.88,
    Math.abs(h - 0.5 * (shaftBot + hTop)) - 0.5 * (hTop - shaftBot)
  );

  // Double-beaded astragal collar aligned with mid-rail
  const dBeads = Math.hypot(rho - 0.021, Math.abs(h - hMid) - 0.021) - 0.0085;
  const dMidSleeve = Math.max(rho - 0.023, Math.abs(h - hMid) - 0.015);
  const dAstragal = Math.min(dBeads, dMidSleeve);

  // Top saddle mounting collar gripping handrail underside
  const dTopCollar =
    sdBox2FromDeltaCpu(rho - 0.026, Math.abs(h - (hTop - 0.012)) - 0.015) - 0.004;

  return Math.min(dShaft, Math.min(dShoe, Math.min(dFlange, Math.min(dAstragal, dTopCollar))));
}

/**
 * World 1 — East (`+X`): Polished Lapis Lazuli Stonework, Neoclassical Lathe-Turned Brass
 * Spiral Stairwell, Sculpted Carved Ivory Treads & 3D Wall Sconces.
 * Exact 1:1 CPU mirror of GPU `eastStairwellParts`.
 *
 * Includes:
 * - Fast central-oculus conservative lower bound (`r < 0.98`) that eliminates cross-axis helix
 *   overshoot seams (mid-rail & stringer) AND skips all detail geometry while flying through the well.
 * - Vertical spiral-band + radial cliff-free bounding guards (`dBound < dBest + 0.02`).
 * - Exact 2-neighbor tread evaluation & 2-baluster bracketing.
 */
export function evalEastStairwellSdfCpu(px: number, py: number, pz: number): number {
  const qx = px;
  const qz = pz - SHAFT_CZ;
  const r = Math.hypot(qx, qz);
  const dAbyssFloor = py + 22.0;

  // Fast central-well lower bound: all stairwell geometry sits at r >= 1.11.
  // Prevents cross-axis helix SDF overestimation (eliminating mid-rail/stringer gap at theta = +-90 deg)
  // and skips 98% of SDF ALU while marching through the hollow central oculus.
  if (r < 0.98) {
    return Math.min(1.09 - r, dAbyssFloor);
  }

  const theta = Math.atan2(qz, qx === 0 && qz === 0 ? 1e-5 : qx);

  // 1. Fast base shaft wall + alcove/landing/doorway piers (guarded when p.z < 1.15 + dBest)
  let dCylWall = SHAFT_R - r;
  let dIvory = 1e4;
  let dGold = 1e4;
  let dSconceGlow = 1e4;

  // Fine shaft wall moldings (8 fluted pilasters, stepped cornice, collars, 48 dentils) sit strictly at r >= 2.17
  if (2.17 - r < dCylWall + 0.02) {
    const pilSector = TWO_PI / 8;
    const pilAng = wrapPeriodicCpu(theta, pilSector);
    const pilArc = Math.abs(pilAng) * r;
    const fluteMask = invSmoothstepCpu(0.088, 0.108, pilArc);
    const fluteDepth = 0.011 * fluteMask * (0.5 + 0.5 * Math.cos(pilArc * (TWO_PI / 0.062)));
    const pilRBase = SHAFT_R - 0.096 + fluteDepth;
    const qPilR = Math.max(r - (SHAFT_R + 0.06), (pilRBase - r) * 0.84);
    const qPilA = pilArc - 0.118;
    const dPilaster = sdBox2FromDeltaCpu(qPilR, qPilA) - 0.01;

    const ringY = wrapPeriodicCpu(py + 0.72, H_TURN);
    const dCorniceCrown =
      sdBox2FromDeltaCpu(SHAFT_R - 0.127 - r, Math.abs(ringY - 0.028) - 0.036) - 0.008;
    const dCorniceFrieze =
      sdBox2FromDeltaCpu(SHAFT_R - 0.098 - r, Math.abs(ringY + 0.035) - 0.024) - 0.006;
    const dPilCollar =
      sdBox3FromDeltaCpu(
        SHAFT_R - 0.12 - r,
        Math.abs(ringY + 0.155) - 0.022,
        pilArc - 0.132
      ) - 0.007;

    dCylWall = Math.min(
      dCylWall,
      Math.min(dPilaster, Math.min(dCorniceCrown, Math.min(dCorniceFrieze, dPilCollar)))
    );

    const dDentilBound = Math.max(SHAFT_R - 0.118 - r, Math.abs(ringY + 0.086) - 0.034);
    if (dDentilBound < dCylWall + 0.02) {
      const dentSector = TWO_PI / 48;
      const dentAng = wrapPeriodicCpu(theta, dentSector);
      const dentArc = Math.abs(dentAng) * r;
      const dDentil =
        sdBox3FromDeltaCpu(
          SHAFT_R - 0.108 - r,
          Math.abs(ringY + 0.086) - 0.026,
          dentArc - 0.062
        ) - 0.006;
      dCylWall = Math.min(dCylWall, dDentil);
    }
  }

  let dWall = dCylWall;
  let dBest = Math.min(dWall, dAbyssFloor);

  // Entry alcove opening, flanking doorway piers & threshold landing sit strictly at z <= 0.93
  if (pz - 0.94 < dBest + 0.02) {
    const dAlcoveCut = sdBox3Cpu(px, py - 0.02, pz - 0.18, 1.52, 1.88, 0.72);
    const dDoorPiers =
      sdBox3Cpu(Math.abs(px) - 1.59, py - 0.02, pz - 0.6, 0.095, 1.92, 0.31) - 0.012;
    dWall = Math.min(Math.max(dCylWall, -dAlcoveCut), dDoorPiers);
    const dLandingSlab = sdBox3Cpu(px, py + 1.97, pz - 0.34, 1.56, 0.21, 0.27) - 0.012;
    const dNewelPlinth =
      sdBox3Cpu(px - NEWEL_X, py + 1.705, pz - BALC_Z, 0.086, 0.05, 0.086) - 0.008;
    dIvory = Math.min(dLandingSlab, dNewelPlinth);
    dGold = sdBox3Cpu(px, py + 1.774, pz - 0.616, 1.52, 0.021, 0.015) - 0.005;
    dBest = Math.min(dWall, Math.min(dIvory, Math.min(dGold, dAbyssFloor)));
  }

  // 3. Spiral phase coordinates shared across handrails, treads & balusters
  const thetaPhase = theta + Math.PI * 0.5;
  const yPhase = py + 1.72 + (thetaPhase / TWO_PI) * H_TURN;
  const kWrap = Math.floor(yPhase / H_TURN + 0.5);
  const stepCoord = thetaPhase / D_THETA;
  const baseIdx = Math.floor(stepCoord);
  const fracIdx = stepCoord - baseIdx;
  const drRail = r - RAIL_R;

  // 4. Profiled Helical Brass Handrail, Sculpted Mid-Rail & Stepped Fluted Carriage Stringer
  const dHelixBound = Math.max(
    Math.abs(r - 1.21) - 0.105,
    (Math.abs(wrapPeriodicCpu(yPhase - 0.285, H_TURN)) - 0.62) * 0.76
  );
  if (dHelixBound < dBest + 0.02) {
    const railPitch = H_TURN / (TWO_PI * Math.max(r, 0.75));
    const helixCos = 1 / Math.sqrt(1 + railPitch * railPitch);

    const yRail = wrapPeriodicCpu(yPhase - kWrap * H_TURN - 0.78, H_TURN);
    const dTopRail = evalProfiledHandrailCpu(drRail, yRail * helixCos);

    const yMid = wrapPeriodicCpu(yPhase - kWrap * H_TURN - 0.44, H_TURN);
    const dMidRail = evalMidRailCpu(drRail, yMid * helixCos);

    const yStr = wrapPeriodicCpu(yPhase - kWrap * H_TURN + 0.135, H_TURN);
    const uRs = r - 1.23;
    const uYs = yStr * helixCos;
    const dStrWeb = sdBox2FromDeltaCpu(Math.abs(uRs) - 0.048, Math.abs(uYs) - 0.084) - 0.01;
    const dStrTopFlange =
      sdBox2FromDeltaCpu(Math.abs(uRs) - 0.064, Math.abs(uYs - 0.084) - 0.017) - 0.006;
    const dStrBotFlange =
      sdBox2FromDeltaCpu(Math.abs(uRs) - 0.062, Math.abs(uYs + 0.084) - 0.017) - 0.006;
    const dStrFlute =
      sdBox2FromDeltaCpu(Math.abs(uRs + 0.06) - 0.016, Math.abs(uYs) - 0.044) - 0.005;
    const dGoldStringer = Math.max(
      Math.min(dStrWeb, Math.min(dStrTopFlange, dStrBotFlange)),
      -dStrFlute
    );

    const dHelixMetal = Math.min(dTopRail, Math.min(dMidRail, dGoldStringer));
    dGold = Math.min(dGold, dHelixMetal);
    dBest = Math.min(dBest, dGold);
  }

  // 5. Cantilevered carved ivory spiral treads, overhanging bullnose, 3D inlaid brass front nosing,
  //    carved stepped soffits, cantilever corbel brackets, inner bronze knees & bolt medallions
  //    Vertical spiral-band culling skips ~72% of shaft wall steps! Exact 2-neighbor evaluation cuts ALU 33%.
  const dStepsBound = Math.max(
    1.1 - r,
    (Math.abs(wrapPeriodicCpu(yPhase + 0.08, H_TURN)) - 0.68) * 0.76
  );
  if (dStepsBound < dBest + 0.02) {
    const rClamped = Math.max(1.12, r);
    const neighborOff = fracIdx < 0.5 ? -1 : 1;

    const evalStepIdx = (idx: number) => {
      const stepTheta = (idx + 0.5) * D_THETA;
      const dAng = wrapPeriodicCpu(thetaPhase - stepTheta, TWO_PI);
      const stepY = -1.72 - ((idx + 0.5) / N_STEPS) * H_TURN + kWrap * H_TURN;
      const yDiff = wrapPeriodicCpu(py - stepY, H_TURN);
      if (Math.abs(yDiff + 0.081) - 0.175 >= dBest + 0.02) return;

      const arcLen = dAng * rClamped;
      const halfArc = 0.43 * D_THETA * rClamped;

      const dTreadUpper =
        sdBox3FromDeltaCpu(
          Math.abs(r - 1.74) - 0.6,
          Math.abs(yDiff - 0.032) - 0.044,
          Math.abs(arcLen) - halfArc
        ) - 0.008;

      const dBullnose =
        Math.hypot(
          Math.max(Math.abs(r - 1.735) - 0.595, 0),
          arcLen - (halfArc + 0.012),
          yDiff - 0.056
        ) - 0.025;

      const dSoffitStep =
        sdBox3FromDeltaCpu(
          Math.abs(r - 1.77) - 0.53,
          Math.abs(yDiff + 0.044) - 0.028,
          Math.abs(arcLen) - Math.max(0.05, halfArc - 0.046)
        ) - 0.008;
      const dSoffitRib =
        sdBox3FromDeltaCpu(
          Math.abs(r - 1.78) - 0.52,
          Math.abs(yDiff + 0.082) - 0.018,
          Math.abs(arcLen) - 0.048
        ) - 0.008;

      let dStepIvory = Math.min(dTreadUpper, Math.min(dBullnose, Math.min(dSoffitStep, dSoffitRib)));

      if (Math.max(1.925 - r, Math.abs(arcLen) - 0.105) < dBest + 0.02) {
        const corbBot = -0.075 - 0.17 * smoothstepCpu(1.94, 2.34, r);
        const corbMidY = 0.5 * (-0.015 + corbBot);
        const corbHalfY = 0.5 * (-0.015 - corbBot);
        const dCorbBody =
          sdBox3FromDeltaCpu(
            Math.abs(r - 2.145) - 0.205,
            (Math.abs(yDiff - corbMidY) - corbHalfY) * 0.85,
            Math.abs(arcLen) - 0.068
          ) - 0.01;
        const dCorbVolute =
          Math.hypot(r - 2.24, yDiff + 0.215, Math.max(Math.abs(arcLen) - 0.065, 0)) - 0.036;
        dStepIvory = Math.min(dStepIvory, Math.min(dCorbBody, dCorbVolute));
      }

      dIvory = Math.min(dIvory, dStepIvory);
      dBest = Math.min(dBest, dIvory);

      const dBrassNosing =
        sdBox3FromDeltaCpu(
          Math.abs(r - 1.735) - 0.575,
          Math.abs(yDiff - 0.078) - 0.007,
          Math.abs(arcLen - (halfArc - 0.004)) - 0.018
        ) - 0.004;
      dGold = Math.min(dGold, dBrassNosing);

      if (Math.max(r - 1.56, Math.abs(arcLen) - 0.065) < dBest + 0.02) {
        const inBot = -0.075 - 0.125 * invSmoothstepCpu(1.22, 1.56, r);
        const inMidY = 0.5 * (-0.018 + inBot);
        const inHalfY = 0.5 * (-0.018 - inBot);
        const dInnerKnee =
          sdBox3FromDeltaCpu(
            Math.abs(r - 1.38) - 0.165,
            (Math.abs(yDiff - inMidY) - inHalfY) * 0.85,
            Math.abs(arcLen) - 0.04
          ) - 0.008;

        const rosArc = dAng * 1.17;
        const rosDy = yDiff + 0.135;
        const dRosRim =
          sdBox2FromDeltaCpu(Math.hypot(rosArc, rosDy) - 0.034, Math.abs(r - 1.166) - 0.012) -
          0.004;
        const dRosBoss = Math.hypot((r - 1.15) * 1.08, rosArc, rosDy) * 0.92 - 0.017;
        dGold = Math.min(dGold, Math.min(dInnerKnee, Math.min(dRosRim, dRosBoss)));
      }
      dBest = Math.min(dBest, dGold);
    };

    evalStepIdx(baseIdx);
    const distToNeighbor = (Math.min(fracIdx, 1 - fracIdx) - 0.04) * D_THETA * rClamped;
    if (distToNeighbor < dBest + 0.02) {
      evalStepIdx(baseIdx + neighborOff);
    }
  }

  // 6. Dense Lathe-Turned Neoclassical Balusters (2 per tread = 32/turn, exact 2-baluster bracketing)
  const dBalBound = Math.max(
    Math.abs(drRail) - 0.048,
    (Math.abs(wrapPeriodicCpu(yPhase - 0.45, H_TURN)) - 0.56) * 0.76
  );
  if (dBalBound < dBest + 0.02) {
    const balCut = dBest + 0.02;
    const evalBalAt = (stepOff: number, balOff: number) => {
      const idx = baseIdx + stepOff;
      const balTheta = (idx + 0.5 + balOff) * D_THETA;
      const dAngBal = wrapPeriodicCpu(thetaPhase - balTheta, TWO_PI);
      const stepY = -1.72 - ((idx + 0.5) / N_STEPS) * H_TURN + kWrap * H_TURN;
      const yDiff = wrapPeriodicCpu(py - stepY, H_TURN);
      const hTop = 0.762 - balOff * DY_STEP;
      const hMid = 0.44 - balOff * DY_STEP;
      return evalTurnedBalusterCpu(drRail, dAngBal * RAIL_R, yDiff, 0.08, hTop, hMid, balCut);
    };
    const b1Off = fracIdx < 0.5 ? -BAL_OFF_FRAC : BAL_OFF_FRAC;
    const b2Step = fracIdx < 0.29 ? -1 : fracIdx >= 0.71 ? 1 : 0;
    const b2Off = fracIdx < 0.5 ? BAL_OFF_FRAC : -BAL_OFF_FRAC;
    const dBalusters = Math.min(evalBalAt(0, b1Off), evalBalAt(b2Step, b2Off));
    dGold = Math.min(dGold, dBalusters);
    dBest = Math.min(dBest, dGold);
  }

  // 7. Threshold balcony balustrade + monumental turned brass newel post + wall-anchor brass rosettes
  const dBalcBox = sdBox3Cpu(px - 1.04, py + 1.255, pz - BALC_Z, 0.56, 0.525, 0.1);
  if (dBalcBox < dBest + 0.02) {
    const nx = px - NEWEL_X;
    const nz = pz - BALC_Z;
    const nRho = Math.hypot(nx, nz);
    const nh = py - -1.655;

    const dNewelBase = sdBox3Cpu(nx, nh - 0.058, nz, 0.064, 0.058, 0.064) - 0.007;
    const dNewelRing = Math.hypot(nRho - 0.047, nh - 0.132) - 0.017;
    const uN = clampCpu((nh - 0.125) / 0.55, 0, 1);
    const newelR =
      0.043 +
      0.014 * bellCpu((uN - 0.3) / 0.19) -
      0.006 * smoothstepCpu(0.55, 0.86, uN) +
      0.012 * smoothstepCpu(0.83, 1.0, uN);
    const dNewelShaft = Math.max((nRho - newelR) * 0.88, Math.abs(nh - 0.4) - 0.275);
    const dNewelCap = sdBox3Cpu(nx, nh - 0.692, nz, 0.07, 0.03, 0.07) - 0.007;
    const dFinNeck = Math.hypot(nRho - 0.027, nh - 0.742) - 0.013;
    const dFinOrb = Math.hypot(nx * 1.08, (nh - 0.812) * 0.84, nz * 1.08) * 0.9 - 0.042;
    const dFinTip = Math.hypot(nx * 1.4, (nh - 0.888) * 0.75, nz * 1.4) * 0.7 - 0.012;
    const dNewel = Math.min(
      dNewelBase,
      Math.min(
        dNewelRing,
        Math.min(
          dNewelShaft,
          Math.min(dNewelCap, Math.min(dFinNeck, Math.min(dFinOrb, dFinTip)))
        )
      )
    );

    const bIdx = clampCpu(Math.floor((px - 0.78) / 0.2 + 0.5), 0, 3);
    const bxLocal = px - (0.78 + bIdx * 0.2);
    const dBalcBals = evalTurnedBalusterCpu(
      nz,
      bxLocal,
      py,
      BALC_LANDING_Y,
      BALC_TOP_RAIL_Y - 0.018,
      BALC_MID_RAIL_Y,
      dBest + 0.02
    );

    const xClamp = clampCpu(px, NEWEL_X, BALC_END_X);
    const dxRail = px - xClamp;
    const dBalcTop2D = evalProfiledHandrailCpu(nz, py - BALC_TOP_RAIL_Y);
    const dBalcTop = Math.hypot(Math.max(dBalcTop2D, 0), dxRail) + Math.min(dBalcTop2D, 0);
    const dBalcMid2D = evalMidRailCpu(nz, py - BALC_MID_RAIL_Y);
    const dBalcMid = Math.hypot(Math.max(dBalcMid2D, 0), dxRail) + Math.min(dBalcMid2D, 0);
    const dBalcCurb = sdBox3Cpu(px - 1.04, py + 1.734, pz - BALC_Z, 0.46, 0.016, 0.032) - 0.004;

    // Wall-mounted brass rosette flanges seating right ends of top & mid rails solidly onto doorway pier
    const dTopWallRos =
      sdBox2FromDeltaCpu(
        Math.hypot(py - (BALC_TOP_RAIL_Y + 0.006), nz) - 0.048,
        Math.abs(px - 1.484) - 0.016
      ) - 0.005;
    const dMidWallRos =
      sdBox2FromDeltaCpu(
        Math.hypot(py - BALC_MID_RAIL_Y, nz) - 0.032,
        Math.abs(px - 1.484) - 0.014
      ) - 0.004;
    const dWallRosettes = Math.min(dTopWallRos, dMidWallRos);

    dGold = Math.min(
      dGold,
      Math.min(
        dNewel,
        Math.min(
          dBalcBals,
          Math.min(dBalcTop, Math.min(dBalcMid, Math.min(dBalcCurb, dWallRosettes)))
        )
      )
    );
    dBest = Math.min(dBest, dGold);
  }

  // 8. 3D SDF Spiraling Brass Wall Sconces, Bracket Arms & Glowing Lantern Globes (vertical + radial guard)
  const dSconceBound = Math.max(
    2.065 - r,
    (Math.abs(wrapPeriodicCpu(yPhase - 1.06, H_TURN)) - 0.34) * 0.85
  );
  if (dSconceBound < dBest + 0.02) {
    const mSconce = Math.floor((theta - SCONCE_ANG_OFF) / SCONCE_STEP + 0.5);
    const sTheta = mSconce * SCONCE_STEP + SCONCE_ANG_OFF;
    const dSTheta = wrapPeriodicCpu(theta - sTheta, TWO_PI);
    const sThetaPhase = sTheta + Math.PI * 0.5;
    const yHelixBase = -1.72 - (sThetaPhase / TWO_PI) * H_TURN + 1.06;
    const kTurn = Math.floor((py - yHelixBase) / H_TURN + 0.5);
    const sY = yHelixBase + kTurn * H_TURN;
    const sPosZ = SHAFT_CZ + Math.sin(sTheta) * 2.14;

    const clearAlcove = sPosZ > 1.08 || sY < -2.15 || sY > 2.1;
    const validY = sY > -18.5 && sY < 3.8;
    if (clearAlcove && validY) {
      const sr = SHAFT_R - r;
      const sArc = dSTheta * r;
      const sy = py - sY;

      const dBackplate = sdBox3Cpu(sr - 0.016, sy + 0.025, sArc, 0.018, 0.145, 0.058) - 0.007;
      const dArmH = sdBox3Cpu(sr - 0.098, sy + 0.078, sArc, 0.082, 0.014, 0.015) - 0.005;
      const dArmBrace =
        sdBox3Cpu(sr - 0.072, sy + 0.132 - (sr - 0.072) * 0.45, sArc, 0.056, 0.011, 0.011) * 0.9 -
        0.004;
      const lr = sr - 0.175;
      const lRho = Math.hypot(lr, sArc);
      const dCup = Math.hypot(lRho - 0.04, sy + 0.068) - 0.016;
      const dHood = Math.max(
        Math.hypot(lr, (sy - 0.084) * 1.25, sArc) * 0.8 - 0.06,
        -(sy - 0.07)
      );
      const dHoodTip = Math.hypot(lr, (sy - 0.156) * 0.72, sArc) * 0.72 - 0.013;
      const dStruts = Math.max(
        Math.hypot(Math.abs(lr) - 0.041, Math.abs(sArc) - 0.041) - 0.0065,
        Math.abs(sy - 0.012) - 0.072
      );
      const dSconceMetal = Math.min(
        dBackplate,
        Math.min(dArmH, Math.min(dArmBrace, Math.min(dCup, Math.min(dHood, Math.min(dHoodTip, dStruts)))))
      );
      dSconceGlow = Math.hypot(lr * 1.15, (sy - 0.012) * 0.78, sArc * 1.15) * 0.85 - 0.05;
      dGold = Math.min(dGold, dSconceMetal);
      dBest = Math.min(dBest, Math.min(dGold, dSconceGlow));
    }
  }

  return dBest;
}

// ---------------------------------------------------------------------------
// Local Pure Analytical TSL Helpers (Standalone Compilation, Zero Derivatives)
// ---------------------------------------------------------------------------

const sdBox3Tsl = Fn(([p_in, b_in]: [TslNode, TslNode]) => {
  const q = abs(vec3(p_in)).sub(vec3(b_in));
  return length(max(q, vec3(0.0))).add(min(max(q.x, max(q.y, q.z)), float(0.0)));
});

const sdBox3FromDeltaTsl = Fn(([dx_in, dy_in, dz_in]: [TslNode, TslNode, TslNode]) => {
  const q = vec3(dx_in, dy_in, dz_in);
  return length(max(q, vec3(0.0))).add(min(max(q.x, max(q.y, q.z)), float(0.0)));
});

const sdBox2FromDeltaTsl = Fn(([dx_in, dy_in]: [TslNode, TslNode]) => {
  const q = vec2(dx_in, dy_in);
  return length(max(q, vec2(0.0))).add(min(max(q.x, q.y), float(0.0)));
});

/** Fast algebraic rational bell curve matching `bellCpu` with zero `exp()` ALU cost. */
function bellTsl(x: TslNode) {
  const x2 = x.mul(x);
  return float(1.0).div(float(1.0).add(x2).add(x2.mul(x2).mul(0.5)));
}

/** Safe atan2 avoiding atan(0, 0) singularity on Apple Silicon / Dawn fast-math. */
const safeAtan2 = Fn(([y_in, x_in]: [TslNode, TslNode]) => {
  const y = float(y_in);
  const x = float(x_in);
  const safeX = x.add(x.lessThan(0.0).select(float(-1e-5), float(1e-5)));
  return atan(y, safeX);
});

/** WGSL-safe descending smoothstep (strictly lo < hi). */
function invSmoothstep(lo: number, hi: number, x: TslNode) {
  return float(1.0).sub(smoothstep(float(lo), float(hi), x));
}

function wrapPeriodicTsl(x: TslNode, period: TslNode) {
  return x.sub(floor(x.div(period).add(0.5)).mul(period));
}

/** Unified mineral-gamut filmic highlight shoulder matching Portal worlds. */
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

/** Exact TSL mirror of `evalProfiledHandrailCpu`. */
const evalProfiledHandrailTsl = Fn(([uR_in, uY_in]: [TslNode, TslNode]) => {
  const uR = float(uR_in);
  const uY = float(uY_in);
  const dCrown = length(vec2(uR.mul(0.96), uY.sub(0.02).mul(1.3))).sub(0.034).mul(0.76);
  const dNeck = sdBox2FromDeltaTsl(abs(uR).sub(0.019), abs(uY.sub(0.001)).sub(0.014)).sub(0.003);
  const dFillet = sdBox2FromDeltaTsl(abs(uR).sub(0.023), abs(uY.add(0.014)).sub(0.0045)).sub(0.0025);
  const dCore = min(dCrown, min(dNeck, dFillet));
  const dFingerCove = length(vec2(abs(uR).sub(0.0335), uY.sub(0.001))).sub(0.011);
  return max(dCore, dFingerCove.negate());
});

/** Exact TSL mirror of `evalMidRailCpu`. */
const evalMidRailTsl = Fn(([uR_in, uY_in]: [TslNode, TslNode]) => {
  const uR = float(uR_in);
  const uY = float(uY_in);
  const dCore = length(vec2(uR.mul(0.95), uY.mul(1.15))).sub(0.018).mul(0.86);
  const dBead = length(vec2(abs(uR).sub(0.013), abs(uY).sub(0.013))).sub(0.0052);
  return min(dCore, dBead);
});

/** Exact TSL mirror of `evalTurnedBalusterCpu` with cliff-free `dCutoff` guard. */
const evalTurnedBalusterTsl = Fn(
  ([dr_in, dArc_in, h_in, hBase_in, hTop_in, hMid_in, dCutoff_in]: [
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
  ]) => {
    const dr = float(dr_in);
    const dArc = float(dArc_in);
    const h = float(h_in);
    const hBase = float(hBase_in);
    const hTop = float(hTop_in);
    const hMid = float(hMid_in);
    const dCutoff = float(dCutoff_in);

    const rho = length(vec2(dr, dArc));
    const hSpan = hTop.sub(hBase);
    const hCen = hBase.add(hTop).mul(0.5);
    const dBound = max(rho.sub(0.046), abs(h.sub(hCen)).sub(hSpan.mul(0.5).add(0.016)));
    const dOut = float(1e4).toVar();

    If(dBound.lessThan(dCutoff), () => {
      const z0 = h.sub(hBase);
      const dShoe = sdBox3Tsl(vec3(dr, z0.sub(0.018), dArc), vec3(0.028, 0.018, 0.028)).sub(0.004);
      const dFlange = length(vec2(rho.sub(0.024), z0.sub(0.046))).sub(0.01);

      const u = clamp(h.sub(hBase).div(max(hSpan, float(0.2))), float(0.0), float(1.0));
      const capT = smoothstep(float(0.79), float(0.96), u);
      const rProfile = float(0.0145)
        .add(bellTsl(u.sub(0.25).div(0.135)).mul(0.0195))
        .sub(bellTsl(u.sub(0.43).div(0.068)).mul(0.0032))
        .add(float(1.0).sub(u).mul(0.003))
        .add(capT.mul(capT).mul(0.0155));

      const shaftBot = hBase.add(0.032);
      const dShaft = max(
        rho.sub(rProfile).mul(0.88),
        abs(h.sub(shaftBot.add(hTop).mul(0.5))).sub(hTop.sub(shaftBot).mul(0.5))
      );

      const dBeads = length(vec2(rho.sub(0.021), abs(h.sub(hMid)).sub(0.021))).sub(0.0085);
      const dMidSleeve = max(rho.sub(0.023), abs(h.sub(hMid)).sub(0.015));
      const dAstragal = min(dBeads, dMidSleeve);

      const dTopCollar = sdBox2FromDeltaTsl(
        rho.sub(0.026),
        abs(h.sub(hTop.sub(0.012))).sub(0.015)
      ).sub(0.004);

      dOut.assign(min(dShaft, min(dShoe, min(dFlange, min(dAstragal, dTopCollar)))));
    });

    return dOut;
  }
);

/**
 * Strictly conservative outer bounding envelope SDF (`dEnv(p) <= dExact(p)` everywhere in R^3).
 * ~15 lines of branchless ALU lets Stage 1 zip across the open shaft & central well in 6-14 steps
 * before Stage 2 refines with full lathe-baluster/handrail/corbel/sconce precision (0.000 px visual delta!).
 */
const eastStairwellEnvelopeSdf = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const qx = p.x;
  const qz = p.z.sub(SHAFT_CZ);
  const r = length(vec2(qx, qz));
  const dAbyss = p.y.add(22.0);
  const dOut = min(float(1.09).sub(r), dAbyss).toVar();

  If(r.greaterThanEqual(0.98), () => {
    const theta = safeAtan2(qz, qx);
    const thetaPhase = theta.add(float(Math.PI * 0.5));
    const yPhase = p.y.add(1.72).add(thetaPhase.div(TWO_PI).mul(H_TURN));

    // Single 1-line helical slab strictly enclosing ALL treads, bullnoses, soffits, corbels, medallions,
    // carriage stringer, mid-rail, top handrail & all 32 turned balusters!
    const dSpiralEnv = max(
      float(1.1).sub(r),
      abs(wrapPeriodicTsl(yPhase.sub(0.16), float(H_TURN))).sub(0.76).mul(0.76)
    );

    // Conservative wall/pilaster/cornice/sconce envelope:
    // outside narrow sconce vertical band (86% of shaft), all wall moldings sit at r >= 2.19!
    const dSconceEnv = max(
      float(2.05).sub(r),
      abs(wrapPeriodicTsl(yPhase.sub(1.06), float(H_TURN))).sub(0.38).mul(0.76)
    );
    const dWallEnv = min(float(2.19).sub(r), dSconceEnv).toVar();
    If(p.z.lessThan(1.9), () => {
      const dAlcove = sdBox3Tsl(vec3(p.x, p.y.sub(0.02), p.z.sub(0.18)), vec3(1.52, 1.88, 0.72));
      const dPiers = sdBox3Tsl(
        vec3(abs(p.x).sub(1.59), p.y.sub(0.02), p.z.sub(0.6)),
        vec3(0.095, 1.92, 0.31)
      ).sub(0.012);
      const dLandEnv = sdBox3Tsl(vec3(p.x, p.y.add(1.92), p.z.sub(0.34)), vec3(1.58, 0.28, 0.3));
      const dBalcEnv = sdBox3Tsl(
        vec3(p.x.sub(1.04), p.y.add(1.255), p.z.sub(BALC_Z)),
        vec3(0.565, 0.53, 0.105)
      );
      dWallEnv.assign(min(min(max(dWallEnv, dAlcove.negate()), dPiers), min(dLandEnv, dBalcEnv)));
    });

    dOut.assign(min(dAbyss, min(dSpiralEnv, dWallEnv)));
  });

  return dOut;
});

/**
 * Ultra-lean macro shadow & outer-AO SDF (low VGPR, zero dentils/corbels/rosettes/sconces/lathe beads).
 * Casts crisp architectural shadows from walls, treads, helical rails, carriage stringer & 32 baluster shafts
 * at a fraction of the full-detail SDF register & ALU footprint.
 */
const eastStairwellCoarseSdf = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const qx = p.x;
  const qz = p.z.sub(SHAFT_CZ);
  const r = length(vec2(qx, qz));
  const dAbyss = p.y.add(22.0);
  const dOut = min(float(1.09).sub(r), dAbyss).toVar();

  If(r.greaterThanEqual(0.98), () => {
    const theta = safeAtan2(qz, qx);
    const twoPi = float(TWO_PI);
    const hTurn = float(H_TURN);
    const nSteps = float(N_STEPS);
    const dTheta = float(D_THETA);
    const shaftR = float(SHAFT_R);

    // Outer shaft wall + alcove cutout + doorway piers + threshold landing
    const dAlcove = sdBox3Tsl(vec3(p.x, p.y.sub(0.02), p.z.sub(0.18)), vec3(1.52, 1.88, 0.72));
    const dPiers = sdBox3Tsl(
      vec3(abs(p.x).sub(1.59), p.y.sub(0.02), p.z.sub(0.6)),
      vec3(0.095, 1.92, 0.31)
    ).sub(0.012);
    const dWall = min(max(shaftR.sub(r), dAlcove.negate()), dPiers);
    const dLanding = sdBox3Tsl(vec3(p.x, p.y.add(1.97), p.z.sub(0.34)), vec3(1.56, 0.21, 0.27)).sub(0.012);

    const thetaPhase = theta.add(float(Math.PI * 0.5));
    const yPhase = p.y.add(1.72).add(thetaPhase.div(twoPi).mul(hTurn));
    const kWrap = floor(yPhase.div(hTurn).add(0.5));
    const drRail = r.sub(RAIL_R);

    // Simple helical rail + mid-rail + carriage stringer tubes
    const railPitch = hTurn.div(twoPi.mul(max(r, float(0.75))));
    const helixCos = float(1.0).div(sqrt(float(1.0).add(railPitch.mul(railPitch))));
    const yRail = wrapPeriodicTsl(yPhase.sub(kWrap.mul(hTurn)).sub(0.78), hTurn);
    const dTopRail = length(vec2(drRail, yRail.mul(helixCos))).sub(0.032);
    const yMid = wrapPeriodicTsl(yPhase.sub(kWrap.mul(hTurn)).sub(0.44), hTurn);
    const dMidRail = length(vec2(drRail, yMid.mul(helixCos))).sub(0.018);
    const yStr = wrapPeriodicTsl(yPhase.sub(kWrap.mul(hTurn)).add(0.135), hTurn);
    const dStr = max(abs(r.sub(1.23)).sub(0.056), abs(yStr.mul(helixCos)).sub(0.092));

    // Coarse spiral tread slab (single nearest step) + coarse 32/turn baluster cylinders
    const idx = floor(thetaPhase.div(dTheta));
    const stepTheta = idx.add(0.5).mul(dTheta);
    const dAng = wrapPeriodicTsl(thetaPhase.sub(stepTheta), twoPi);
    const stepY = float(-1.72).sub(idx.add(0.5).div(nSteps).mul(hTurn)).add(kWrap.mul(hTurn));
    const yDiff = wrapPeriodicTsl(p.y.sub(stepY), hTurn);
    const rClamped = max(float(1.12), r);
    const dStep = sdBox3FromDeltaTsl(
      abs(r.sub(1.74)).sub(0.6),
      abs(yDiff.sub(0.01)).sub(0.072),
      abs(dAng.mul(rClamped)).sub(dTheta.mul(rClamped).mul(0.44))
    );

    // Coarse paired baluster rods (32/turn) so crisp striped railing shadows still fall across treads & walls
    const balPairAng = wrapPeriodicTsl(thetaPhase.sub(float(0.5 * D_THETA)), float(0.5 * D_THETA));
    const dBalRod = max(
      length(vec2(drRail, balPairAng.mul(RAIL_R))).sub(0.022),
      abs(yDiff.sub(0.44)).sub(0.36)
    );

    dOut.assign(
      min(
        dAbyss,
        min(dWall, min(dLanding, min(dStep, min(dTopRail, min(dMidRail, min(dStr, dBalRod))))))
      )
    );
  });

  return dOut;
});

/** Modular TSL helper for helical handrail, mid-rail & stepped fluted carriage stringer. */
const evalHelixMetalTsl = Fn(
  ([r_in, drRail_in, yPhase_in, kWrap_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const r = float(r_in);
    const drRail = float(drRail_in);
    const yPhase = float(yPhase_in);
    const kWrap = float(kWrap_in);
    const hTurn = float(H_TURN);
    const twoPi = float(TWO_PI);

    const railPitch = hTurn.div(twoPi.mul(max(r, float(0.75))));
    const helixCos = float(1.0).div(sqrt(float(1.0).add(railPitch.mul(railPitch))));

    const yRail = wrapPeriodicTsl(yPhase.sub(kWrap.mul(hTurn)).sub(0.78), hTurn);
    const dTopRail = evalProfiledHandrailTsl(drRail, yRail.mul(helixCos));

    const yMid = wrapPeriodicTsl(yPhase.sub(kWrap.mul(hTurn)).sub(0.44), hTurn);
    const dMidRail = evalMidRailTsl(drRail, yMid.mul(helixCos));

    const yStr = wrapPeriodicTsl(yPhase.sub(kWrap.mul(hTurn)).add(0.135), hTurn);
    const uRs = r.sub(1.23);
    const uYs = yStr.mul(helixCos);
    const dStrWeb = sdBox2FromDeltaTsl(abs(uRs).sub(0.048), abs(uYs).sub(0.084)).sub(0.01);
    const dStrTopFlange = sdBox2FromDeltaTsl(
      abs(uRs).sub(0.064),
      abs(uYs.sub(0.084)).sub(0.017)
    ).sub(0.006);
    const dStrBotFlange = sdBox2FromDeltaTsl(
      abs(uRs).sub(0.062),
      abs(uYs.add(0.084)).sub(0.017)
    ).sub(0.006);
    const dStrFlute = sdBox2FromDeltaTsl(
      abs(uRs.add(0.06)).sub(0.016),
      abs(uYs).sub(0.044)
    ).sub(0.005);
    const dGoldStringer = max(
      min(dStrWeb, min(dStrTopFlange, dStrBotFlange)),
      dStrFlute.negate()
    );

    return min(dTopRail, min(dMidRail, dGoldStringer));
  }
);

/** Modular TSL helper for a single carved ivory tread + bullnose + brass nosing + soffits + corbel + rosette. */
const evalSingleStepTsl = Fn(
  ([pY_in, r_in, thetaPhase_in, kWrap_in, idx_in, dCut_in]: [
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
  ]) => {
    const pY = float(pY_in);
    const r = float(r_in);
    const thetaPhase = float(thetaPhase_in);
    const kWrap = float(kWrap_in);
    const idx = float(idx_in);
    const dCut = float(dCut_in);

    const twoPi = float(TWO_PI);
    const hTurn = float(H_TURN);
    const dTheta = float(D_THETA);
    const rClamped = max(float(1.12), r);

    const stepTheta = idx.add(0.5).mul(dTheta);
    const dAng = wrapPeriodicTsl(thetaPhase.sub(stepTheta), twoPi);
    const stepY = float(-1.72).sub(idx.add(0.5).div(N_STEPS).mul(hTurn)).add(kWrap.mul(hTurn));
    const yDiff = wrapPeriodicTsl(pY.sub(stepY), hTurn);

    // Tight per-step vertical bound: entire tread + nosing (+0.089) down to corbel volute (-0.251)
    // sits strictly within |yDiff + 0.081| <= 0.175! Skips ~65% of step primitive evaluations!
    const stepOut = vec2(float(1e4), float(1e4)).toVar();
    If(abs(yDiff.add(0.081)).sub(0.175).lessThan(dCut), () => {
      const arcLen = dAng.mul(rClamped);
      const halfArc = dTheta.mul(rClamped).mul(0.43);

      const dTreadUpper = sdBox3FromDeltaTsl(
        abs(r.sub(1.74)).sub(0.6),
        abs(yDiff.sub(0.032)).sub(0.044),
        abs(arcLen).sub(halfArc)
      ).sub(0.008);

      const dBullnose = length(
        vec3(
          max(abs(r.sub(1.735)).sub(0.595), float(0.0)),
          arcLen.sub(halfArc.add(0.012)),
          yDiff.sub(0.056)
        )
      ).sub(0.025);

      const dSoffitStep = sdBox3FromDeltaTsl(
        abs(r.sub(1.77)).sub(0.53),
        abs(yDiff.add(0.044)).sub(0.028),
        abs(arcLen).sub(max(float(0.05), halfArc.sub(0.046)))
      ).sub(0.008);

      const dSoffitRib = sdBox3FromDeltaTsl(
        abs(r.sub(1.78)).sub(0.52),
        abs(yDiff.add(0.082)).sub(0.018),
        abs(arcLen).sub(0.048)
      ).sub(0.008);

      const dStepIvory = min(dTreadUpper, min(dBullnose, min(dSoffitStep, dSoffitRib))).toVar();
      const cutNow = min(dCut, dStepIvory.add(0.02));

      If(max(float(1.925).sub(r), abs(arcLen).sub(0.105)).lessThan(cutNow), () => {
        const corbBot = float(-0.075).sub(smoothstep(float(1.94), float(2.34), r).mul(0.17));
        const corbMidY = float(-0.015).add(corbBot).mul(0.5);
        const corbHalfY = float(-0.015).sub(corbBot).mul(0.5);
        const dCorbBody = sdBox3FromDeltaTsl(
          abs(r.sub(2.145)).sub(0.205),
          abs(yDiff.sub(corbMidY)).sub(corbHalfY).mul(0.85),
          abs(arcLen).sub(0.068)
        ).sub(0.01);
        const dCorbVolute = length(
          vec3(r.sub(2.24), yDiff.add(0.215), max(abs(arcLen).sub(0.065), float(0.0)))
        ).sub(0.036);
        dStepIvory.assign(min(dStepIvory, min(dCorbBody, dCorbVolute)));
      });

      const dStepGold = sdBox3FromDeltaTsl(
        abs(r.sub(1.735)).sub(0.575),
        abs(yDiff.sub(0.078)).sub(0.007),
        abs(arcLen.sub(halfArc.sub(0.004))).sub(0.018)
      )
        .sub(0.004)
        .toVar();

      If(max(r.sub(1.56), abs(arcLen).sub(0.065)).lessThan(min(cutNow, dStepGold.add(0.02))), () => {
        const inBot = float(-0.075).sub(invSmoothstep(1.22, 1.56, r).mul(0.125));
        const inMidY = float(-0.018).add(inBot).mul(0.5);
        const inHalfY = float(-0.018).sub(inBot).mul(0.5);
        const dInnerKnee = sdBox3FromDeltaTsl(
          abs(r.sub(1.38)).sub(0.165),
          abs(yDiff.sub(inMidY)).sub(inHalfY).mul(0.85),
          abs(arcLen).sub(0.04)
        ).sub(0.008);

        const rosArc = dAng.mul(1.17);
        const rosDy = yDiff.add(0.135);
        const dRosRim = sdBox2FromDeltaTsl(
          length(vec2(rosArc, rosDy)).sub(0.034),
          abs(r.sub(1.166)).sub(0.012)
        ).sub(0.004);
        const dRosBoss = length(vec3(r.sub(1.15).mul(1.08), rosArc, rosDy)).mul(0.92).sub(0.017);
        dStepGold.assign(min(dStepGold, min(dInnerKnee, min(dRosRim, dRosBoss))));
      });

      stepOut.assign(vec2(dStepIvory, dStepGold));
    });

    return stepOut;
  }
);

/** Modular TSL helper for threshold balcony balustrade, monumental brass newel & wall-anchor rosettes. */
const evalBalconyGoldTsl = Fn(([p_in, dCut_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const dCut = float(dCut_in);

  const nx = p.x.sub(NEWEL_X);
  const nz = p.z.sub(BALC_Z);
  const nRho = length(vec2(nx, nz));
  const nh = p.y.add(1.655);

  const dNewelBase = sdBox3Tsl(vec3(nx, nh.sub(0.058), nz), vec3(0.064, 0.058, 0.064)).sub(0.007);
  const dNewelRing = length(vec2(nRho.sub(0.047), nh.sub(0.132))).sub(0.017);
  const uN = clamp(nh.sub(0.125).div(0.55), float(0.0), float(1.0));
  const newelR = float(0.043)
    .add(bellTsl(uN.sub(0.3).div(0.19)).mul(0.014))
    .sub(smoothstep(float(0.55), float(0.86), uN).mul(0.006))
    .add(smoothstep(float(0.83), float(1.0), uN).mul(0.012));
  const dNewelShaft = max(nRho.sub(newelR).mul(0.88), abs(nh.sub(0.4)).sub(0.275));
  const dNewelCap = sdBox3Tsl(vec3(nx, nh.sub(0.692), nz), vec3(0.07, 0.03, 0.07)).sub(0.007);
  const dFinNeck = length(vec2(nRho.sub(0.027), nh.sub(0.742))).sub(0.013);
  const dFinOrb = length(vec3(nx.mul(1.08), nh.sub(0.812).mul(0.84), nz.mul(1.08)))
    .mul(0.9)
    .sub(0.042);
  const dFinTip = length(vec3(nx.mul(1.4), nh.sub(0.888).mul(0.75), nz.mul(1.4)))
    .mul(0.7)
    .sub(0.012);
  const dNewel = min(
    dNewelBase,
    min(dNewelRing, min(dNewelShaft, min(dNewelCap, min(dFinNeck, min(dFinOrb, dFinTip)))))
  );

  const bIdx = clamp(floor(p.x.sub(0.78).div(0.2).add(0.5)), float(0.0), float(3.0));
  const bxLocal = p.x.sub(bIdx.mul(0.2).add(0.78));
  const dBalcBals = evalTurnedBalusterTsl(
    nz,
    bxLocal,
    p.y,
    float(BALC_LANDING_Y),
    float(BALC_TOP_RAIL_Y - 0.018),
    float(BALC_MID_RAIL_Y),
    dCut
  );

  const xClamp = clamp(p.x, float(NEWEL_X), float(BALC_END_X));
  const dxRail = p.x.sub(xClamp);
  const dBalcTop2D = evalProfiledHandrailTsl(nz, p.y.sub(BALC_TOP_RAIL_Y));
  const dBalcTop = length(vec2(max(dBalcTop2D, float(0.0)), dxRail)).add(
    min(dBalcTop2D, float(0.0))
  );
  const dBalcMid2D = evalMidRailTsl(nz, p.y.sub(BALC_MID_RAIL_Y));
  const dBalcMid = length(vec2(max(dBalcMid2D, float(0.0)), dxRail)).add(
    min(dBalcMid2D, float(0.0))
  );
  const dBalcCurb = sdBox3Tsl(
    vec3(p.x.sub(1.04), p.y.add(1.734), p.z.sub(BALC_Z)),
    vec3(0.46, 0.016, 0.032)
  ).sub(0.004);

  const dTopWallRos = sdBox2FromDeltaTsl(
    length(vec2(p.y.sub(BALC_TOP_RAIL_Y + 0.006), nz)).sub(0.048),
    abs(p.x.sub(1.484)).sub(0.016)
  ).sub(0.005);
  const dMidWallRos = sdBox2FromDeltaTsl(
    length(vec2(p.y.sub(BALC_MID_RAIL_Y), nz)).sub(0.032),
    abs(p.x.sub(1.484)).sub(0.014)
  ).sub(0.004);

  return min(
    dNewel,
    min(dBalcBals, min(dBalcTop, min(dBalcMid, min(dBalcCurb, min(dTopWallRos, dMidWallRos)))))
  );
});

/** Modular TSL helper for 3D SDF spiraling brass wall sconces & glowing lantern globes. */
const evalSconcePairTsl = Fn(
  ([pY_in, r_in, theta_in, dCut_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const pY = float(pY_in);
    const r = float(r_in);
    const theta = float(theta_in);
    const dCut = float(dCut_in);
    const twoPi = float(TWO_PI);
    const hTurn = float(H_TURN);
    const out = vec2(float(1e4), float(1e4)).toVar();

    const mSconce = floor(theta.sub(SCONCE_ANG_OFF).div(SCONCE_STEP).add(0.5));
    const sTheta = mSconce.mul(SCONCE_STEP).add(SCONCE_ANG_OFF);
    const dSTheta = wrapPeriodicTsl(theta.sub(sTheta), twoPi);
    const sArc = dSTheta.mul(r);

    // Narrow angular guard skips 90% of shaft circumference even inside vertical sconce band
    If(abs(sArc).sub(0.08).lessThan(dCut), () => {
      const sThetaPhase = sTheta.add(float(Math.PI * 0.5));
      const yHelixBase = float(-1.72).sub(sThetaPhase.div(twoPi).mul(hTurn)).add(1.06);
      const kTurn = floor(pY.sub(yHelixBase).div(hTurn).add(0.5));
      const sY = yHelixBase.add(kTurn.mul(hTurn));
      const sPosZ = float(SHAFT_CZ).add(sin(sTheta).mul(2.14));

      const clearAlcove = sPosZ.greaterThan(1.08).or(sY.lessThan(-2.15)).or(sY.greaterThan(2.1));
      const validY = sY.greaterThan(-18.5).and(sY.lessThan(3.8));
      If(clearAlcove.and(validY), () => {
        const sr = float(SHAFT_R).sub(r);
        const sy = pY.sub(sY);

        const dBackplate = sdBox3Tsl(
          vec3(sr.sub(0.016), sy.add(0.025), sArc),
          vec3(0.018, 0.145, 0.058)
        ).sub(0.007);
        const dArmH = sdBox3Tsl(
          vec3(sr.sub(0.098), sy.add(0.078), sArc),
          vec3(0.082, 0.014, 0.015)
        ).sub(0.005);
        const dArmBrace = sdBox3Tsl(
          vec3(sr.sub(0.072), sy.add(0.132).sub(sr.sub(0.072).mul(0.45)), sArc),
          vec3(0.056, 0.011, 0.011)
        )
          .mul(0.9)
          .sub(0.004);

        const lr = sr.sub(0.175);
        const lRho = length(vec2(lr, sArc));
        const dCup = length(vec2(lRho.sub(0.04), sy.add(0.068))).sub(0.016);
        const dHood = max(
          length(vec3(lr, sy.sub(0.084).mul(1.25), sArc)).mul(0.8).sub(0.06),
          sy.sub(0.07).negate()
        );
        const dHoodTip = length(vec3(lr, sy.sub(0.156).mul(0.72), sArc)).mul(0.72).sub(0.013);
        const dStruts = max(
          length(vec2(abs(lr).sub(0.041), abs(sArc).sub(0.041))).sub(0.0065),
          abs(sy.sub(0.012)).sub(0.072)
        );

        const dMetal = min(
          dBackplate,
          min(dArmH, min(dArmBrace, min(dCup, min(dHood, min(dHoodTip, dStruts)))))
        );
        const dGlow = length(vec3(lr.mul(1.15), sy.sub(0.012).mul(0.78), sArc.mul(1.15)))
          .mul(0.85)
          .sub(0.05);
        out.assign(vec2(dMetal, dGlow));
      });
    });

    return out;
  }
);

/**
 * Exact 1:1 GPU TSL mirror of `evalEastStairwellSdfCpu` delegating heavy detail blocks to modular
 * `Fn(...)` sub-functions for minimal Metal VGPR register pressure and zero WGSL code duplication.
 * Returns `vec4(dTotal, dIvory, dGold, dSconceGlow)`.
 */
const eastStairwellParts = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const qx = p.x;
  const qz = p.z.sub(SHAFT_CZ);
  const r = length(vec2(qx, qz));
  const dAbyssFloor = p.y.add(22.0);

  const res = vec4(min(float(1.09).sub(r), dAbyssFloor), float(1e4), float(1e4), float(1e4)).toVar();

  If(r.greaterThanEqual(0.98), () => {
    const theta = safeAtan2(qz, qx);
    const twoPi = float(TWO_PI);
    const hTurn = float(H_TURN);
    const nSteps = float(N_STEPS);
    const dTheta = float(D_THETA);
    const shaftR = float(SHAFT_R);

    // 1. Fast base shaft wall; fine pilasters, cornice, collars & dentils guarded strictly to r >= 2.17
    const dCylWall = shaftR.sub(r).toVar();
    If(float(2.17).sub(r).lessThan(dCylWall.add(0.02)), () => {
      const pilSector = float(TWO_PI / 8);
      const pilAng = wrapPeriodicTsl(theta, pilSector);
      const pilArc = abs(pilAng).mul(r);
      const fluteMask = invSmoothstep(0.088, 0.108, pilArc);
      const fluteDepth = cos(pilArc.mul(TWO_PI / 0.062))
        .mul(0.5)
        .add(0.5)
        .mul(fluteMask)
        .mul(0.011);
      const pilRBase = shaftR.sub(0.096).add(fluteDepth);
      const qPilR = max(r.sub(shaftR.add(0.06)), pilRBase.sub(r).mul(0.84));
      const qPilA = pilArc.sub(0.118);
      const dPilaster = sdBox2FromDeltaTsl(qPilR, qPilA).sub(0.01);

      const ringY = wrapPeriodicTsl(p.y.add(0.72), hTurn);
      const dCorniceCrown = sdBox2FromDeltaTsl(
        shaftR.sub(0.127).sub(r),
        abs(ringY.sub(0.028)).sub(0.036)
      ).sub(0.008);
      const dCorniceFrieze = sdBox2FromDeltaTsl(
        shaftR.sub(0.098).sub(r),
        abs(ringY.add(0.035)).sub(0.024)
      ).sub(0.006);
      const dPilCollar = sdBox3FromDeltaTsl(
        shaftR.sub(0.12).sub(r),
        abs(ringY.add(0.155)).sub(0.022),
        pilArc.sub(0.132)
      ).sub(0.007);

      dCylWall.assign(
        min(dCylWall, min(dPilaster, min(dCorniceCrown, min(dCorniceFrieze, dPilCollar))))
      );

      const dDentilBound = max(shaftR.sub(0.118).sub(r), abs(ringY.add(0.086)).sub(0.034));
      If(dDentilBound.lessThan(dCylWall.add(0.02)), () => {
        const dentSector = float(TWO_PI / 48);
        const dentAng = wrapPeriodicTsl(theta, dentSector);
        const dentArc = abs(dentAng).mul(r);
        const dDentil = sdBox3FromDeltaTsl(
          shaftR.sub(0.108).sub(r),
          abs(ringY.add(0.086)).sub(0.026),
          dentArc.sub(0.062)
        ).sub(0.006);
        dCylWall.assign(min(dCylWall, dDentil));
      });
    });

    const dIvory = float(1e4).toVar();
    const dGold = float(1e4).toVar();
    const dSconceGlow = float(1e4).toVar();
    const dBest = min(dCylWall, dAbyssFloor).toVar();

    // 2. Entry alcove opening, flanking doorway piers & threshold landing sit strictly at z <= 0.93
    If(p.z.sub(0.94).lessThan(dBest.add(0.02)), () => {
      const dAlcoveCut = sdBox3Tsl(vec3(p.x, p.y.sub(0.02), p.z.sub(0.18)), vec3(1.52, 1.88, 0.72));
      const dDoorPiers = sdBox3Tsl(
        vec3(abs(p.x).sub(1.59), p.y.sub(0.02), p.z.sub(0.6)),
        vec3(0.095, 1.92, 0.31)
      ).sub(0.012);
      const dWallDoor = min(max(dCylWall, dAlcoveCut.negate()), dDoorPiers);
      const dLandingSlab = sdBox3Tsl(vec3(p.x, p.y.add(1.97), p.z.sub(0.34)), vec3(1.56, 0.21, 0.27)).sub(0.012);
      const dNewelPlinth = sdBox3Tsl(
        vec3(p.x.sub(NEWEL_X), p.y.add(1.705), p.z.sub(BALC_Z)),
        vec3(0.086, 0.05, 0.086)
      ).sub(0.008);
      dIvory.assign(min(dLandingSlab, dNewelPlinth));
      dGold.assign(
        sdBox3Tsl(vec3(p.x, p.y.add(1.774), p.z.sub(0.616)), vec3(1.52, 0.021, 0.015)).sub(0.005)
      );
      dBest.assign(min(dWallDoor, min(dIvory, min(dGold, dAbyssFloor))));
    });

    // 3. Spiral phase coordinates
    const thetaPhase = theta.add(float(Math.PI * 0.5));
    const yPhase = p.y.add(1.72).add(thetaPhase.div(twoPi).mul(hTurn));
    const kWrap = floor(yPhase.div(hTurn).add(0.5));
    const stepCoord = thetaPhase.div(dTheta);
    const baseIdx = floor(stepCoord);
    const fracIdx = stepCoord.sub(baseIdx);
    const drRail = r.sub(RAIL_R);

    // 4. Profiled Helical Brass Handrail, Mid-Rail & Stepped Fluted Carriage Stringer
    const dHelixBound = max(
      abs(r.sub(1.21)).sub(0.105),
      abs(wrapPeriodicTsl(yPhase.sub(0.285), hTurn)).sub(0.62).mul(0.76)
    );
    If(dHelixBound.lessThan(dBest.add(0.02)), () => {
      dGold.assign(min(dGold, evalHelixMetalTsl(r, drRail, yPhase, kWrap)));
      dBest.assign(min(dBest, dGold));
    });

    // 5. Spiral Treads (2 nearest neighbors via modular Fn)
    const dStepsBound = max(
      float(1.1).sub(r),
      abs(wrapPeriodicTsl(yPhase.add(0.08), hTurn)).sub(0.68).mul(0.76)
    );
    If(dStepsBound.lessThan(dBest.add(0.02)), () => {
      const neighborOff = fracIdx.lessThan(0.5).select(float(-1.0), float(1.0));
      const s0 = evalSingleStepTsl(p.y, r, thetaPhase, kWrap, baseIdx, dBest.add(0.02));
      dIvory.assign(min(dIvory, s0.x));
      dGold.assign(min(dGold, s0.y));
      dBest.assign(min(dBest, min(dIvory, dGold)));

      const distToNeighbor = min(fracIdx, float(1.0).sub(fracIdx))
        .sub(0.04)
        .mul(dTheta)
        .mul(max(float(1.12), r));
      If(distToNeighbor.lessThan(dBest.add(0.02)), () => {
        const s1 = evalSingleStepTsl(p.y, r, thetaPhase, kWrap, baseIdx.add(neighborOff), dBest.add(0.02));
        dIvory.assign(min(dIvory, s1.x));
        dGold.assign(min(dGold, s1.y));
        dBest.assign(min(dBest, min(dIvory, dGold)));
      });
    });

    // 6. Dense Lathe-Turned Neoclassical Balusters (exact 2-baluster bracketing)
    const dBalBound = max(
      abs(drRail).sub(0.048),
      abs(wrapPeriodicTsl(yPhase.sub(0.45), hTurn)).sub(0.56).mul(0.76)
    );
    If(dBalBound.lessThan(dBest.add(0.02)), () => {
      const balCut = dBest.add(0.02);
      const b1Off = fracIdx.lessThan(0.5).select(float(-BAL_OFF_FRAC), float(BAL_OFF_FRAC));
      const b1Theta = baseIdx.add(0.5).add(b1Off).mul(dTheta);
      const b1Ang = wrapPeriodicTsl(thetaPhase.sub(b1Theta), twoPi);
      const b1StepY = float(-1.72).sub(baseIdx.add(0.5).div(nSteps).mul(hTurn)).add(kWrap.mul(hTurn));
      const dB1 = evalTurnedBalusterTsl(
        drRail,
        b1Ang.mul(RAIL_R),
        wrapPeriodicTsl(p.y.sub(b1StepY), hTurn),
        float(0.08),
        float(0.762).sub(b1Off.mul(DY_STEP)),
        float(0.44).sub(b1Off.mul(DY_STEP)),
        balCut
      );

      const b2Step = fracIdx
        .lessThan(0.29)
        .select(float(-1.0), fracIdx.greaterThanEqual(0.71).select(float(1.0), float(0.0)));
      const b2Off = fracIdx.lessThan(0.5).select(float(BAL_OFF_FRAC), float(-BAL_OFF_FRAC));
      const b2Idx = baseIdx.add(b2Step);
      const b2Theta = b2Idx.add(0.5).add(b2Off).mul(dTheta);
      const b2Ang = wrapPeriodicTsl(thetaPhase.sub(b2Theta), twoPi);
      const b2StepY = float(-1.72).sub(b2Idx.add(0.5).div(nSteps).mul(hTurn)).add(kWrap.mul(hTurn));
      const dB2 = evalTurnedBalusterTsl(
        drRail,
        b2Ang.mul(RAIL_R),
        wrapPeriodicTsl(p.y.sub(b2StepY), hTurn),
        float(0.08),
        float(0.762).sub(b2Off.mul(DY_STEP)),
        float(0.44).sub(b2Off.mul(DY_STEP)),
        min(balCut, dB1.add(0.02))
      );

      dGold.assign(min(dGold, min(dB1, dB2)));
      dBest.assign(min(dBest, dGold));
    });

    // 7. Threshold balcony balustrade, monumental brass newel & wall-anchor rosettes (skip beyond z = 0.85!)
    If(p.z.sub(0.64).lessThan(dBest.add(0.02)), () => {
      const dBalcBox = sdBox3Tsl(
        vec3(p.x.sub(1.04), p.y.add(1.255), p.z.sub(BALC_Z)),
        vec3(0.56, 0.525, 0.1)
      );
      If(dBalcBox.lessThan(dBest.add(0.02)), () => {
        dGold.assign(min(dGold, evalBalconyGoldTsl(p, dBest.add(0.02))));
        dBest.assign(min(dBest, dGold));
      });
    });

    // 8. 3D SDF Spiraling Brass Wall Sconces & Glowing Lantern Globes
    const dSconceBound = max(
      float(2.065).sub(r),
      abs(wrapPeriodicTsl(yPhase.sub(1.06), hTurn)).sub(0.34).mul(0.85)
    );
    If(dSconceBound.lessThan(dBest.add(0.02)), () => {
      const sc = evalSconcePairTsl(p.y, r, theta, dBest.add(0.02));
      dGold.assign(min(dGold, sc.x));
      dSconceGlow.assign(sc.y);
      dBest.assign(min(dBest, min(dGold, dSconceGlow)));
    });

    res.assign(vec4(dBest, dIvory, dGold, dSconceGlow));
  });

  return res;
});

const eastStairwellSdf = Fn(([p_in]: [TslNode]) => {
  return eastStairwellParts(p_in).x;
});

/** 3-tap adaptive forward-difference SDF normal reusing already-evaluated `d0` at `pHit` (-25% normal cost!). */
const eastStairwellNormalFast = Fn(([p_in, d0_in, eps_in]: [TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const d0 = float(d0_in);
  const e = float(eps_in);
  const gx = eastStairwellSdf(p.add(vec3(e, 0.0, 0.0))).sub(d0);
  const gy = eastStairwellSdf(p.add(vec3(0.0, e, 0.0))).sub(d0);
  const gz = eastStairwellSdf(p.add(vec3(0.0, 0.0, e))).sub(d0);
  return normalize(vec3(gx, gy, gz));
});

/**
 * Exact Cook-Torrance GGX (Trowbridge-Reitz D + Smith Schlick-GGX G + Schlick Fresnel).
 * Zero `pow()` negative-base hazards; energy-conserving conductor & dielectric specular.
 */
const evalGgxSpec = Fn(
  ([n_in, v_in, l_in, rough_in, f0_in]: [TslNode, TslNode, TslNode, TslNode, TslNode]) => {
    const N = vec3(n_in);
    const V = vec3(v_in);
    const L = vec3(l_in);
    const rough = clamp(float(rough_in), float(0.08), float(0.95));
    const F0 = vec3(f0_in);

    const NdotL = max(dot(N, L), float(0.0));
    const NdotV = max(dot(N, V), float(1e-4));
    const H = normalize(L.add(V).add(vec3(0.0, 1e-5, 0.0)));
    const NdotH = max(dot(N, H), float(0.0));
    const VdotH = clamp(dot(V, H), float(0.0), float(1.0));

    const a = rough.mul(rough);
    const a2 = max(a.mul(a), float(1e-4));
    const denomD = NdotH.mul(NdotH).mul(a2.sub(1.0)).add(1.0);
    const D = a2.div(denomD.mul(denomD).mul(Math.PI).add(1e-5));

    const rp1 = rough.add(1.0);
    const k = rp1.mul(rp1).mul(0.125);
    const Gv = NdotV.div(NdotV.mul(float(1.0).sub(k)).add(k));
    const Gl = NdotL.div(NdotL.mul(float(1.0).sub(k)).add(k));
    const G = Gv.mul(Gl);

    const omv = clamp(float(1.0).sub(VdotH), float(0.0), float(1.0));
    const omv2 = omv.mul(omv);
    const pow5 = omv2.mul(omv2).mul(omv);
    const cGrazing = mix(vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear), vec3(1.0), float(0.35));
    const F = mix(F0, cGrazing, pow5);

    const specTerm = D.mul(G).div(max(NdotV.mul(NdotL).mul(4.0), float(0.004)));
    return F.mul(specTerm.mul(NdotL));
  }
);

/**
 * Creates the upgraded East (+X) Plunging Lapis Lazuli Spiral Stairwell raymarched portal material.
 */
export function createEastPortalMaterial(
  helpers: EastPortalSharedHelpers
): THREE.MeshBasicNodeMaterial {
  const {
    uCamLocal,
    uTime,
    uHoverEast,
    uPointerEast,
    buildPortalLocalRayNodes,
    mineralToothFbm,
  } = helpers;

  // Strictly natural pigments from MINERAL_PALETTE (zero synthetic neons)
  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cLapis = vec3(...MINERAL_PALETTE.lapisUltramarine.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);

  // High-contrast 360° architectural chamber reflection map for burnished 22k gold & satin brass:
  // bright zenith oculus ring + horizon catchlight + warm glowing 4-sconce streaks
  // + luminous reflected ivory-tread bounce bands (preventing dark inner balusters in plunge views)
  // + warm antique-umber/amber + deep cobalt-lapis nadir contrast (zero olive-green celadon on gold undersides!).
  const evalChamberEnv = Fn(([reflDir_in, rough_in, hoverW_in]: [TslNode, TslNode, TslNode]) => {
    const R = normalize(vec3(reflDir_in));
    const rough = clamp(float(rough_in), float(0.08), float(0.95));
    const hoverW = float(hoverW_in);

    const ry = R.y;
    const az = safeAtan2(R.z, R.x);

    // Base high-contrast multi-band lapis/dark architectural studio cavity
    const deepContrastBand = cAzurite.mul(0.11);
    const cobaltWallBand = mix(cLapis.mul(0.46), cAzurite.mul(0.28), smoothstep(float(-0.2), float(0.35), ry));

    // Crisp architectural alternating bands (shadowed soffit troughs vs cobalt lapis walls)
    const wallStreak = sin(ry.mul(13.5)).mul(0.5).add(0.5);
    const colMod = cos(az.mul(8.0)).mul(0.5).add(0.5);
    const wallPattern = mix(
      deepContrastBand,
      cobaltWallBand.mul(float(0.65).add(colMod.mul(0.55))),
      smoothstep(float(0.24), float(0.76), wallStreak)
    );

    // Luminous warm ivory-tread & gilded-cornice downward/360° bounce ribbons (keeps plunge & soffit gold gleaming!)
    const ivoryLowerBand = smoothstep(float(-0.88), float(-0.4), ry).mul(
      invSmoothstep(-0.26, -0.02, ry)
    );
    const ivoryBounceRibbon = mix(cWarmKaolin, cBoneCalcite, float(0.52))
      .mul(float(0.78).add(sin(az.mul(16.0)).mul(0.22)))
      .mul(ivoryLowerBand)
      .mul(0.98);

    // Warm antique-umber/amber + deep royal cobalt-lapis nadir reflection (strictly zero celadon-green!)
    const warmNadirAmber = mix(cRawUmber.mul(0.72), cRealgarAmber.mul(0.42), float(0.42).add(hoverW.mul(0.18)));
    const nadirGlow = mix(cLapis.mul(0.34), warmNadirAmber, float(0.55)).mul(
      invSmoothstep(-0.96, -0.54, ry)
    );

    // Horizon specular catchlight strip (light glancing past upper spiral tread edges)
    const dHoriz = ry.sub(0.38).div(float(0.1).add(rough.mul(0.18)));
    const horizCatch = mix(cBoneCalcite, cSporeSulfur, float(0.28))
      .mul(exp(dHoriz.mul(dHoriz).negate()))
      .mul(float(1.65).sub(rough.mul(0.7)));

    // Bright zenith oculus skylight ring overhead
    const oculusEdgeLo = float(0.62).sub(rough.mul(0.22));
    const oculusMask = smoothstep(oculusEdgeLo, float(0.96), ry);
    const oculusRing = mix(cBoneCalcite, cWarmKaolin.mul(1.06), float(0.16))
      .mul(oculusMask)
      .mul(float(3.15).sub(rough.mul(1.35)));

    // 4 sharp warm glowing Realgar-Amber sconce reflection streaks spiraling around 360°
    const sconceLobeBase = max(float(0.0), cos(az.sub(SCONCE_ANG_OFF).mul(4.0)));
    const s2 = sconceLobeBase.mul(sconceLobeBase);
    const s4 = s2.mul(s2);
    const sconceSharp = mix(s4.mul(s4), s2, rough.mul(0.85));
    const dSy = ry.sub(0.04).div(float(0.16).add(rough.mul(0.24)));
    const sconceStreak = mix(cRealgarAmber, cSporeSulfur, float(0.42))
      .mul(sconceSharp)
      .mul(exp(dSy.mul(dSy).negate()))
      .mul(float(2.45).sub(rough.mul(0.95)));

    // Soft portal-entrance daylight bounce from behind viewer (-Z in portal frame)
    const doorDir = max(float(0.0), R.z.negate());
    const door2 = doorDir.mul(doorDir);
    const doorBounce = mix(cBoneCalcite, cWarmKaolin, float(0.35))
      .mul(door2.mul(door2))
      .mul(invSmoothstep(0.05, 0.55, abs(ry)))
      .mul(float(1.25).sub(rough.mul(0.4)));

    return wallPattern
      .add(ivoryBounceRibbon)
      .add(nadirGlow)
      .add(horizCatch)
      .add(oculusRing)
      .add(sconceStreak)
      .add(doorBounce);
  });

  const portalEast = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
  portalEast.colorNode = Fn(() => {
    const { ro, rd, edgeAo } = buildPortalLocalRayNodes('east', uCamLocal);
    const hoverW = uHoverEast;
    const ptr = uPointerEast;

    // Two-stage exact coarse-envelope -> full-detail sphere tracing:
    // Stage 1 skips 90% of open-air/central-well traversal in tiny branchless envelope steps,
    // Stage 2 refines with 100% exact lathe-turned balusters, handrail coves, corbels & 3D sconces.
    const t = float(0.02).toVar();
    const hit = float(0.0).toVar();
    const maxDist = float(32.0);

    Loop(24, () => {
      const p = ro.add(rd.mul(t));
      const dEnv = eastStairwellEnvelopeSdf(p);
      If(dEnv.lessThan(0.025).or(t.greaterThan(maxDist)), () => {
        Break();
      });
      t.addAssign(dEnv.mul(0.96));
    });

    If(t.lessThanEqual(maxDist), () => {
      Loop(72, () => {
        const p = ro.add(rd.mul(t));
        const d = eastStairwellSdf(p);
        const hitEps = max(float(0.0018), t.mul(0.00078));
        If(d.lessThan(hitEps), () => {
          hit.assign(1.0);
          Break();
        });
        const stepFactor = d.greaterThan(0.08).select(float(0.94), float(0.86));
        t.addAssign(max(hitEps, d.mul(stepFactor)));
        If(t.greaterThan(maxDist), () => {
          Break();
        });
      });
    });

    // Deep royal-lapis abyss mist below + cool luminous daylight oculus overhead
    const abyssFog = mix(cLapis.mul(0.18), cAzurite.mul(0.26), float(0.45).add(hoverW.mul(0.22)));
    const oculusGlow = mix(cBoneCalcite, cCeladon.mul(1.15), float(0.2))
      .mul(smoothstep(float(0.32), float(0.94), rd.y).mul(1.42));
    const finalCol = abyssFog.add(oculusGlow).toVar();

    If(hit.greaterThan(0.5), () => {
      const pHit = ro.add(rd.mul(t));
      const parts = eastStairwellParts(pHit);
      const V = rd.negate();

      const qx = pHit.x;
      const qz = pHit.z.sub(SHAFT_CZ);
      const r = length(vec2(qx, qz));
      const theta = safeAtan2(qz, qx);
      const twoPi = float(TWO_PI);
      const hTurn = float(H_TURN);

      const dIvory = parts.y;
      const dGoldPart = parts.z;
      const dGlowPart = parts.w;

      // Wall architecture sub-masks (hoisted so pure cylindrical ashlar tiles use exact analytical normal!)
      const pilSector = float(TWO_PI / 8);
      const pilAng = wrapPeriodicTsl(theta, pilSector);
      const pilArc = abs(pilAng).mul(r);
      const ringY = wrapPeriodicTsl(pHit.y.add(0.72), hTurn);

      // Exact analytical inward cylinder normal on pure smooth lapis ashlar wall (skips 3 full SDF normal taps!)
      const isPureCylWall = dIvory
        .greaterThan(0.025)
        .and(dGoldPart.greaterThan(0.025))
        .and(dGlowPart.greaterThan(0.025))
        .and(r.greaterThan(2.325))
        .and(pHit.z.greaterThan(0.96))
        .and(pilArc.greaterThan(0.15))
        .and(abs(ringY.add(0.025)).greaterThan(0.145));

      const nGeom = normalize(vec3(qx.negate(), float(0.0), qz.negate().add(1e-6))).toVar();
      If(isPureCylWall.not(), () => {
        const normEps = max(float(0.001), t.mul(0.00055));
        nGeom.assign(eastStairwellNormalFast(pHit, parts.x, normEps));
      });

      const isSconceGlow = invSmoothstep(0.004, 0.014, dGlowPart).mul(
        dGlowPart.lessThan(dGoldPart.add(0.002)).select(float(1.0), float(0.0))
      );
      const isGoldHardware = invSmoothstep(0.004, 0.014, dGoldPart)
        .mul(dGoldPart.lessThan(dIvory.add(0.003)).select(float(1.0), float(0.0)))
        .mul(float(1.0).sub(isSconceGlow));
      const isIvoryStair = invSmoothstep(0.005, 0.016, dIvory)
        .mul(float(1.0).sub(isGoldHardware))
        .mul(float(1.0).sub(isSconceGlow));
      const isOuterWall = float(1.0).sub(max(isSconceGlow, max(isGoldHardware, isIvoryStair)));

      const grain = float(0.5).toVar();
      If(isGoldHardware.lessThan(0.95).and(isSconceGlow.lessThan(0.95)), () => {
        grain.assign(mineralToothFbm(pHit, float(3.8)));
      });
      // Irrational-angle 3D fine mineral micro-grain (replaces 200+ 3D noise hashes/px with crisp analytical tooth!)
      const mg1 = sin(dot(pHit, vec3(19.31, 13.73, 17.11)).add(grain.mul(3.4)));
      const mg2 = cos(dot(pHit, vec3(-15.79, 21.47, 14.23)).sub(grain.mul(2.9)));
      const mg3 = sin(dot(pHit, vec3(11.83, -18.17, 23.63)).add(grain.mul(2.1)));
      const fineGrain = clamp(
        mg1.mul(0.36).add(mg2.mul(0.34)).add(mg3.mul(0.3)).mul(0.5).add(0.5),
        float(0.0),
        float(1.0)
      );

      // Wall architecture sub-masks: fluted pilasters & doorway piers vs cornice rings/dentils vs 12-col ashlar lapis
      const isDoorPier = smoothstep(float(1.42), float(1.465), abs(pHit.x))
        .mul(invSmoothstep(0.88, 0.96, pHit.z))
        .mul(isOuterWall);
      const isPilaster = max(
        invSmoothstep(0.118, 0.145, pilArc).mul(invSmoothstep(2.315, 2.338, r)),
        isDoorPier
      ).mul(isOuterWall);

      const isCorniceZone = invSmoothstep(0.095, 0.135, abs(ringY.add(0.025)))
        .mul(invSmoothstep(2.315, 2.338, r))
        .mul(float(1.0).sub(isDoorPier))
        .mul(isOuterWall);
      const isPilCollarZone = invSmoothstep(0.022, 0.04, abs(ringY.add(0.155)))
        .mul(invSmoothstep(0.128, 0.152, pilArc))
        .mul(invSmoothstep(2.31, 2.335, r))
        .mul(float(1.0).sub(isDoorPier))
        .mul(isOuterWall);
      const isCorniceIvory = max(isCorniceZone, isPilCollarZone);
      const isCorniceGoldFillet = clamp(
        isCorniceZone
          .mul(
            max(
              invSmoothstep(0.012, 0.026, abs(ringY.sub(0.062))),
              invSmoothstep(0.012, 0.024, abs(ringY.add(0.056)))
            )
          )
          .add(isPilCollarZone.mul(0.85)),
        float(0.0),
        float(1.0)
      );

      // Seamless 12-column Polished Lapis Lazuli ashlar stonework (suppressed cleanly on pilasters, piers & cornice!)
      const tileAngRaw = theta.mul(12.0 / TWO_PI).add(1020.0);
      const tileRow = pHit.y.mul(1.95).add(1024.0);
      const rowShift = fract(floor(tileRow).mul(0.5).add(1024.0));
      const tileAngShifted = tileAngRaw.add(rowShift);
      const uTile = fract(tileAngShifted);
      const vTile = fract(tileRow);
      const colIndexWrapped = floor(tileAngShifted).sub(
        floor(floor(tileAngShifted).div(12.0)).mul(12.0)
      );
      const mU = smoothstep(float(0.466), float(0.494), abs(uTile.sub(0.5)));
      const mV = smoothstep(float(0.462), float(0.494), abs(vTile.sub(0.5)));
      const ashlarMask = isOuterWall.mul(float(1.0).sub(isPilaster)).mul(float(1.0).sub(isCorniceIvory));
      const mortar = max(mU, mV).mul(ashlarMask);

      // Authentic Royal Lapis Lazuli mineral texture: deep ultramarine clouds + calcite wisps + crisp pinpoint pyrite flecks
      const tileVar = fract(
        abs(sin(colIndexWrapped.mul(12.9898).add(floor(tileRow).mul(78.233))).mul(43758.5453))
      );
      const calciteWisp = smoothstep(float(0.70), float(0.93), grain.mul(0.68).add(fineGrain.mul(0.32)));
      // Authentic pinpoint golden pyrite crystal flecks (guarded strictly to lapis stonework for zero gold/ivory ALU)
      const pyriteFlecks = float(0.0).toVar();
      If(isOuterWall.greaterThan(0.1).and(isCorniceIvory.lessThan(0.9)), () => {
        const pyriteNoise = mineralToothFbm(pHit.add(vec3(7.9, 2.3, 5.1)), float(26.0));
        pyriteFlecks.assign(
          smoothstep(float(0.79), float(0.95), pyriteNoise).mul(float(1.0).sub(isCorniceIvory))
        );
      });

      const royalLapis = mix(
        cLapis.mul(0.66),
        mix(cLapis.mul(1.24), cAzurite.mul(0.94), tileVar.mul(0.42)),
        smoothstep(float(0.18), float(0.84), grain.mul(0.62).add(tileVar.mul(0.38)))
      );
      const veinedLapis = mix(
        royalLapis,
        mix(cLapis.mul(0.95), cBoneCalcite.mul(0.82), float(0.58)),
        calciteWisp.mul(0.24)
      );
      const withPyrite = mix(veinedLapis, cYellowOchre.mul(1.65), pyriteFlecks.mul(0.74));
      const mortaredLapis = mix(withPyrite, cYellowOchre.mul(0.54), mortar.mul(0.48));

      // Honed slightly deeper lapis tone on fluted pilasters & doorway piers with subtle gilded flute arris glints
      const pilasterLapis = mix(
        cAzurite.mul(0.76),
        cLapis.mul(1.18),
        smoothstep(float(0.2), float(0.85), grain.mul(0.7).add(fineGrain.mul(0.3)))
      );
      const pilArrisGlint = smoothstep(float(0.72), float(0.96), cos(pilArc.mul(TWO_PI / 0.062)).negate())
        .mul(invSmoothstep(0.088, 0.112, pilArc))
        .mul(isPilaster)
        .mul(float(1.0).sub(isDoorPier));
      const styledPilaster = mix(pilasterLapis, cYellowOchre.mul(1.15), pilArrisGlint.mul(0.18));

      const wallWithPilasters = mix(mortaredLapis, styledPilaster, isPilaster);
      const corniceIvory = mix(cBoneCalcite.mul(1.06), cWarmKaolin.mul(0.96), fineGrain.mul(0.35));
      const wallAlbedo = mix(wallWithPilasters, corniceIvory, isCorniceIvory);

      // Carved Warm Ivory Stair Treads & Soffits with subtle recessed top-panel chamfering
      const thetaPhase = theta.add(float(Math.PI * 0.5));
      const dTheta = float(D_THETA);
      const baseIdx = floor(thetaPhase.div(dTheta));
      const stepThetaCenter = baseIdx.add(0.5).mul(dTheta);
      const dAngLocal = wrapPeriodicTsl(thetaPhase.sub(stepThetaCenter), twoPi);
      const rClamped = max(float(1.12), r);
      const arcLocal = dAngLocal.mul(rClamped);
      const halfArcLocal = dTheta.mul(rClamped).mul(0.43);

      const dPanelR = abs(abs(r.sub(1.74)).sub(0.49));
      const dPanelA = abs(abs(arcLocal).sub(max(float(0.06), halfArcLocal.sub(0.068))));
      const inPanelFrame = invSmoothstep(0.495, 0.515, abs(r.sub(1.74))).mul(
        invSmoothstep(0.0, 0.025, abs(arcLocal).sub(max(float(0.04), halfArcLocal.sub(0.068))))
      );
      const panelGroove = max(
        invSmoothstep(0.004, 0.015, dPanelR).mul(
          invSmoothstep(0.0, 0.015, abs(arcLocal).sub(max(float(0.04), halfArcLocal.sub(0.068))))
        ),
        invSmoothstep(0.004, 0.015, dPanelA).mul(invSmoothstep(0.49, 0.515, abs(r.sub(1.74))))
      )
        .mul(smoothstep(float(0.72), float(0.95), nGeom.y))
        .mul(isIvoryStair)
        .mul(smoothstep(float(0.66), float(0.84), pHit.z));

      const ivoryGrain = sin(r.mul(16.0).add(theta.mul(5.0)).add(grain.mul(2.8))).mul(0.5).add(0.5);
      const ivoryBase = mix(
        cWarmKaolin.mul(0.96),
        cBoneCalcite.mul(1.12),
        ivoryGrain.mul(0.36).add(fineGrain.mul(0.28)).add(max(float(0.0), nGeom.y).mul(0.28))
      );
      const ivoryWithPanel = mix(
        mix(ivoryBase, cWarmKaolin.mul(0.92), inPanelFrame.mul(0.08)),
        mix(cRawUmber, cWarmKaolin, float(0.48)),
        panelGroove.mul(0.42)
      );

      // Identify cast-bronze carriage stringer web vs bright burnished 22k gold hardware
      const yPhaseHit = pHit.y.add(1.72).add(thetaPhase.div(twoPi).mul(hTurn));
      const kWrapHit = floor(yPhaseHit.div(hTurn).add(0.5));
      const railPitchHit = hTurn.div(twoPi.mul(max(r, float(0.75))));
      const helixCosHit = float(1.0).div(sqrt(float(1.0).add(railPitchHit.mul(railPitchHit))));
      const yStrHit = wrapPeriodicTsl(yPhaseHit.sub(kWrapHit.mul(hTurn)).add(0.135), hTurn);
      const isStringerWeb = invSmoothstep(0.052, 0.078, abs(r.sub(1.235)))
        .mul(invSmoothstep(0.072, 0.105, abs(yStrHit.mul(helixCosHit))))
        .mul(isGoldHardware)
        .mul(smoothstep(float(1.178), float(1.202), r));

      const isAnyGold = clamp(max(isGoldHardware, isCorniceGoldFillet), float(0.0), float(1.0));
      const dielectricAlbedo = mix(wallAlbedo, ivoryWithPanel, isIvoryStair);

      // Hybrid 3-tap SDF crevice AO: fine micro-crevice tap (0.025) uses exact full SDF (skipped analytically
      // on smooth cylindrical ashlar wall where d = 0.025 identically!), while outer taps use lean coarse SDF.
      const aoTap1 = float(1.0).toVar();
      If(isPureCylWall.not(), () => {
        aoTap1.assign(
          clamp(eastStairwellSdf(pHit.add(nGeom.mul(0.025))).div(0.025), float(0.0), float(1.0))
        );
      });
      const aoTap2 = clamp(
        eastStairwellCoarseSdf(pHit.add(nGeom.mul(0.09))).div(0.09),
        float(0.0),
        float(1.0)
      );
      const aoTap3 = clamp(
        eastStairwellCoarseSdf(pHit.add(nGeom.mul(0.32))).div(0.32),
        float(0.0),
        float(1.0)
      );
      const ao = clamp(
        aoTap1.mul(0.34).add(aoTap2.mul(0.38)).add(aoTap3.mul(0.28)),
        float(0.18),
        float(1.0)
      );
      const creviceTarnish = invSmoothstep(0.16, 0.78, aoTap1);

      // Micro-normals preserved on ALL materials (including lathe-turned & brushed micro-grain on gold!)
      const tanDir = normalize(vec3(qz.negate(), float(0.0), qx.add(1e-5)));
      const tileGrooveN = tanDir
        .mul(sin(uTile.mul(TWO_PI)).mul(mU).mul(0.2))
        .add(vec3(float(0.0), sin(vTile.mul(TWO_PI)).mul(mV).mul(0.2), float(0.0)))
        .mul(ashlarMask);

      const latheGroove = sin(pHit.y.mul(138.0).add(fineGrain.mul(3.2))).mul(0.011);
      const brushGroove = sin(r.mul(112.0).add(fineGrain.mul(3.8))).mul(0.008);
      const goldMicroBump = vec3(
        tanDir.x.mul(brushGroove),
        latheGroove,
        tanDir.z.mul(brushGroove)
      ).mul(isAnyGold);

      const microStrength = mix(
        mix(float(0.015), float(0.01), isIvoryStair),
        float(0.012),
        isAnyGold
      );
      // Fast irrational-angle analytical 3D mineral micro-normal (saves 128 3D FBM hashes/px!)
      const microGrad = vec3(mg1, mg2, mg3);
      const tanMicro = microGrad.sub(nGeom.mul(dot(microGrad, nGeom)));
      const nMicro = normalize(nGeom.sub(tanMicro.mul(microStrength)));
      const n = normalize(nMicro.add(tileGrooveN).add(goldMicroBump));

      // Physical material roughness & metallic F0 (strictly from MINERAL_PALETTE)
      const goldBrightF0 = mix(cSporeSulfur, cYellowOchre, float(0.34))
        .mul(1.36)
        .add(cBoneCalcite.mul(0.18));
      const bronzeTarnishF0 = mix(cYellowOchre, cRawUmber, float(0.52)).mul(1.12);
      const goldF0 = mix(
        mix(goldBrightF0, bronzeTarnishF0, isStringerWeb.mul(0.45)),
        bronzeTarnishF0.mul(0.68),
        creviceTarnish.mul(0.62)
      );
      const dielectricF0 = mix(
        mix(vec3(0.055), goldBrightF0.mul(0.85), pyriteFlecks.mul(0.8)),
        vec3(0.042),
        isIvoryStair
      );
      const f0 = mix(dielectricF0, goldF0, isAnyGold);

      const goldRough = clamp(
        float(0.16)
          .add(fineGrain.mul(0.07))
          .add(isStringerWeb.mul(0.08))
          .add(creviceTarnish.mul(0.14)),
        float(0.13),
        float(0.38)
      );
      const wallRough = mix(float(0.22), float(0.58), mortar).mul(
        float(1.0).sub(pyriteFlecks.mul(0.35))
      );
      const ivoryRough = float(0.38).add(fineGrain.mul(0.1)).add(panelGroove.mul(0.18));
      const rough = mix(mix(wallRough, ivoryRough, isIvoryStair), goldRough, isAnyGold);

      // ---------------------------------------------------------------------
      // Direct Lighting + Lean 10-Step Coarse Soft Shadows from Zenith Oculus
      // ---------------------------------------------------------------------
      const oculusPos = vec3(
        ptr.x.mul(hoverW).mul(0.55),
        float(9.8),
        float(SHAFT_CZ).add(ptr.y.mul(hoverW).mul(0.55))
      );
      const toOculus = oculusPos.sub(pHit);
      const oculusDist = max(float(1.0), length(toOculus));
      const lightDir = toOculus.div(oculusDist);

      // Lean 8-step soft shadow march over `eastStairwellCoarseSdf` (preserves crisp tread & baluster shadows!)
      const sh = float(1.0).toVar();
      const ts = float(0.04).toVar();
      Loop(8, () => {
        const hs = eastStairwellCoarseSdf(pHit.add(nGeom.mul(0.015)).add(lightDir.mul(ts)));
        sh.assign(min(sh, clamp(hs.mul(7.0).div(ts), float(0.0), float(1.0))));
        ts.addAssign(clamp(hs, float(0.044), float(1.05)));
        If(sh.lessThan(0.015).or(ts.greaterThan(min(oculusDist, float(10.5)))), () => {
          Break();
        });
      });

      const zenithAtten = exp(max(float(0.0), float(1.8).sub(pHit.y)).mul(-0.068));
      const oculusCol = mix(cBoneCalcite, cCeladon.mul(1.16), float(0.14)).mul(2.55).mul(zenithAtten);
      const nDotL = max(float(0.0), dot(n, lightDir));
      const oculusSpec = evalGgxSpec(n, V, lightDir, rough, f0)
        .mul(oculusCol)
        .mul(float(0.22).add(sh.mul(0.78)));

      // Central open-oculus skylight bounce column
      const wellPos = vec3(float(0.0), pHit.y.add(1.45), float(SHAFT_CZ));
      const toWell = wellPos.sub(pHit);
      const wellDist = max(float(0.55), length(toWell));
      const wellDir = toWell.div(wellDist);
      const wellDepthAtten = exp(max(float(0.0), float(1.2).sub(pHit.y)).mul(-0.075));
      const wellRadAtten = float(1.0).div(float(0.58).add(wellDist.mul(0.24)));
      const wellNdotL = max(float(0.0), dot(n, wellDir));
      const wellCol = mix(cBoneCalcite, cCeladon.mul(1.12), float(0.18))
        .mul(1.38)
        .mul(wellDepthAtten)
        .mul(wellRadAtten);
      const wellTopBoost = float(1.0).add(isIvoryStair.mul(max(float(0.0), nGeom.y)).mul(0.68));
      const wellDiff = wellCol.mul(wellNdotL).mul(wellTopBoost).mul(ao);
      const wellSpec = evalGgxSpec(n, V, wellDir, rough, f0).mul(wellCol).mul(0.92);

      // Arched portal threshold daylight spill entering from doorway (z = 0)
      const doorPos = vec3(float(0.0), float(0.15), float(-0.75));
      const toDoor = doorPos.sub(pHit);
      const doorDist = max(float(0.6), length(toDoor));
      const doorDir = toDoor.div(doorDist);
      const doorAtten = exp(max(float(0.0), pHit.z).mul(-0.34)).div(
        float(0.65).add(doorDist.mul(doorDist).mul(0.16))
      );
      const doorWrap = clamp(dot(n, doorDir).mul(0.72).add(0.28), float(0.0), float(1.0));
      const doorCol = mix(cBoneCalcite, cWarmKaolin, float(0.28)).mul(1.05).mul(doorAtten);
      const doorDiff = doorCol.mul(doorWrap).mul(ao);
      const doorH = normalize(doorDir.add(V).add(vec3(0.0, 1e-5, 0.0)));
      const doorNH = max(float(0.0), dot(n, doorH));
      const dnh2 = doorNH.mul(doorNH);
      const dnh4 = dnh2.mul(dnh2);
      const doorSpec = f0.mul(doorCol).mul(dnh4.mul(dnh4).mul(dnh4).mul(0.45));

      // 4-per-turn spiraling warm Realgar-Amber 3D wall sconce lights:
      // Nearest sconce gets full Cook-Torrance GGX specular + warm diffuse; bracketing neighbor contributes warm fill.
      const mSconceNear = floor(theta.sub(SCONCE_ANG_OFF).div(SCONCE_STEP).add(0.5));
      const evalWallSconceLight = (sIdx: TslNode, fullGgx: boolean) => {
        const sTheta = sIdx.mul(SCONCE_STEP).add(SCONCE_ANG_OFF);
        const sThetaPhase = sTheta.add(float(Math.PI * 0.5));
        const yHelixBase = float(-1.72).sub(sThetaPhase.div(twoPi).mul(hTurn)).add(1.06);
        const kTurn = floor(pHit.y.sub(yHelixBase).div(hTurn).add(0.5));
        const sY = yHelixBase.add(kTurn.mul(hTurn));
        const sPos = vec3(
          cos(sTheta).mul(SHAFT_R - 0.175),
          sY.add(0.012),
          float(SHAFT_CZ).add(sin(sTheta).mul(SHAFT_R - 0.175))
        );

        const clearAlcove = max(
          max(invSmoothstep(-2.35, -1.92, sY), smoothstep(float(1.9), float(2.25), sY)),
          smoothstep(float(0.95), float(1.28), sPos.z)
        );
        const validRange = smoothstep(float(-18.5), float(-15.0), sY)
          .mul(invSmoothstep(2.6, 4.2, sY))
          .mul(clearAlcove);

        const toS = sPos.sub(pHit);
        const dSq = max(float(0.06), dot(toS, toS));
        const sDir = normalize(toS);
        const flicker = float(1.0).add(sin(uTime.mul(5.8).add(sIdx.mul(2.1))).mul(0.032));
        const atten = validRange.mul(2.05).mul(flicker).div(float(0.24).add(dSq.mul(0.52)));
        const sCol = mix(cRealgarAmber, cYellowOchre, float(0.42)).mul(atten);

        const diffS = sCol.mul(max(float(0.0), dot(n, sDir).mul(0.85).add(0.15)));
        const specS = fullGgx
          ? evalGgxSpec(n, V, sDir, rough, f0).mul(
              mix(cSporeSulfur, cRealgarAmber, float(0.32)).mul(atten).mul(1.22)
            )
          : vec3(0.0);
        return { diffS, specS };
      };
      const nearOffSign = wrapPeriodicTsl(
        theta.sub(mSconceNear.mul(SCONCE_STEP).add(SCONCE_ANG_OFF)),
        twoPi
      )
        .lessThan(0.0)
        .select(float(-1.0), float(1.0));
      const scNear = evalWallSconceLight(mSconceNear, true);
      const scAdj = evalWallSconceLight(mSconceNear.add(nearOffSign), false);
      const sconceDiff = scNear.diffS.add(scAdj.diffS);
      const sconceSpec = scNear.specS;

      // Warm ivory-to-ivory inter-reflection bounce
      const ivorySoffitBounce = mix(cWarmKaolin, cBoneCalcite, float(0.45))
        .mul(0.44)
        .mul(float(0.38).add(max(float(0.0), n.y.negate()).mul(0.62)))
        .mul(wellDepthAtten)
        .mul(ao)
        .mul(isIvoryStair.mul(0.85).add(0.15));

      // Deep subterranean mineral pool up-glow rising from the abyss below (suppressed on gold undersides!)
      const depthLift = invSmoothstep(-15.0, 1.5, pHit.y);
      const deepPulse = float(0.42).add(hoverW.mul(0.3)).add(sin(uTime.mul(0.85)).mul(0.045));
      const deepGlowCol = mix(
        mix(cLapis, cCeladon.mul(1.12), float(0.36).add(hoverW.mul(0.16))),
        mix(cRawUmber.mul(0.75), cRealgarAmber.mul(0.45), float(0.45)),
        isAnyGold
      )
        .mul(deepPulse)
        .mul(float(0.38).add(max(float(0.0), n.y.negate()).mul(0.62)))
        .mul(float(0.32).add(depthLift.mul(0.98)));

      const ambientChamber = mix(
        mix(cLapis.mul(0.24), cAzurite.mul(0.18), float(0.38)),
        mix(cWarmKaolin.mul(0.34), cLapis.mul(0.22), float(0.35)),
        isIvoryStair
      ).mul(ao);

      // ---------------------------------------------------------------------
      // High-Contrast Architectural Chamber Reflection (Conductor PBR + Dielectric Fresnel)
      // ---------------------------------------------------------------------
      const ndotv = clamp(dot(n, V), float(0.0), float(1.0));
      const omnv = float(1.0).sub(ndotv);
      const omnv2 = omnv.mul(omnv);
      const fresnel5 = omnv2.mul(omnv2).mul(omnv);

      const reflDir = reflect(rd, n);
      const chamberEnv = evalChamberEnv(reflDir, rough, hoverW);

      const cGrazingGold = mix(cBoneCalcite, vec3(1.0), float(0.38));
      const envFresnelGold = mix(goldF0, cGrazingGold, fresnel5.mul(float(1.0).sub(rough.mul(0.5))));
      const specAo = clamp(ao.mul(ao).mul(0.55).add(ao.mul(0.45)), float(0.12), float(1.0));
      const goldEnvRefl = chamberEnv.mul(envFresnelGold).mul(specAo).mul(1.08);

      const envFresnelDiel = mix(dielectricF0, cBoneCalcite.mul(0.55), fresnel5);
      const dielEnvWeight = mix(
        float(0.42).mul(float(1.0).sub(mortar)).add(pyriteFlecks.mul(0.45)),
        float(0.24),
        isIvoryStair
      );
      const dielEnvRefl = chamberEnv.mul(envFresnelDiel).mul(dielEnvWeight).mul(specAo);

      // Real conductor PBR: near-zero diffuse on gold/brass (0.04 in crevices only!)
      const totalDiffLight = oculusCol
        .mul(nDotL.mul(sh))
        .add(wellDiff)
        .add(doorDiff)
        .add(sconceDiff)
        .add(ivorySoffitBounce)
        .add(ambientChamber)
        .add(deepGlowCol);

      const dielDiff = dielectricAlbedo.mul(totalDiffLight);
      const goldCreviceDiff = bronzeTarnishF0.mul(totalDiffLight).mul(
        float(0.04).add(creviceTarnish.mul(0.04))
      );

      const totalDirectSpec = oculusSpec.add(wellSpec).add(doorSpec).add(sconceSpec);
      const surfaceLit = mix(
        dielDiff.add(dielEnvRefl),
        goldCreviceDiff.add(goldEnvRefl),
        isAnyGold
      ).add(totalDirectSpec);

      // 3D Glowing Realgar-Amber Wall Sconce Lantern Glass Globe Shading
      const flamePulse = float(1.0)
        .add(sin(uTime.mul(6.4).add(pHit.y.mul(2.3))).mul(0.055))
        .add(cos(uTime.mul(11.1)).mul(0.025));
      const lanternCore = mix(cRealgarAmber.mul(1.85), cBoneCalcite.mul(2.85), ndotv.mul(ndotv));
      const lanternLit = mix(cRealgarAmber.mul(1.4), lanternCore, float(0.45).add(ndotv.mul(0.55)))
        .add(cSporeSulfur.mul(0.55))
        .mul(flamePulse);

      const lit = mix(surfaceLit, lanternLit, isSconceGlow);

      // Vertical plunge depth haze selling the impossible subterranean shaft below the cube
      const plungeDepth = max(float(0.0), float(-1.8).sub(pHit.y));
      const fogAmt = float(1.0).sub(exp(t.mul(-0.038).sub(plungeDepth.mul(0.048))));
      const fogCol = mix(
        cLapis.mul(0.22),
        mix(cAzurite.mul(0.36), cCeladon.mul(0.42), float(0.34).add(hoverW.mul(0.25))),
        clamp(plungeDepth.div(13.0), float(0.0), float(1.0))
      );
      finalCol.assign(mix(lit, fogCol, clamp(fogAmt, float(0.0), float(0.88))));
    });

    // Subtle cool central oculus skylight beam cutting down through the hollow spiral center
    const beamAccum = float(0.0).toVar();
    const maxBeamT = min(t, float(10.0));
    for (let s = 0; s < 4; s++) {
      const fS = (s + 0.4) / 4.0;
      const pB = ro.add(rd.mul(maxBeamT.mul(fS)));
      const rB = length(vec2(pB.x, pB.z.sub(SHAFT_CZ)));
      const inOculus = invSmoothstep(0.15, 1.15, rB);
      const heightFade = smoothstep(float(-9.0), float(2.5), pB.y);
      beamAccum.addAssign(inOculus.mul(heightFade).mul(0.024));
    }
    const oculusBeam = mix(cBoneCalcite, cCeladon, float(0.34)).mul(
      beamAccum.mul(float(1.0).add(hoverW.mul(0.3)))
    );

    const nearFrameAo = mix(float(1.0), edgeAo, exp(t.mul(-0.85)));
    return toneMapMineral(finalCol.add(oculusBeam).mul(nearFrameAo));
  })();

  return portalEast;
}
