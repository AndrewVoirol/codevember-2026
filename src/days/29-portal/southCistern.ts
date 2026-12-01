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

export interface SouthPortalSharedHelpers {
  uCamLocal: any;
  uTime: any;
  uHoverSouth: any;
  uPointerSouth: any;
  buildPortalLocalRayNodes: (
    faceId: PortalFaceId,
    uCamLocal: any
  ) => { ro: any; rd: any; edgeAo: any };
  mineralToothFbm: (p: any, scale: any) => any;
}

// ---------------------------------------------------------------------------
// Shared Architectural Constants (Strict 1:1 CPU / GPU SDF Parity)
// ---------------------------------------------------------------------------

const TWO_PI = Math.PI * 2;
const WATER_Y = -1.76;
const WALL_HALF_W = 2.62;
const VAULT_CENTER_Y = 0.45;
const VAULT_R = 2.62;
const PIER_X = 1.88;
const BAY_SPACING = 3.2;
const FIRST_PIER_Z = 1.85;
const LAST_PIER_Z = 21.05;
const FIRST_MID_Z = 3.45;
const LAST_MID_Z = 19.45;

// Foreground threshold mooring bollards flanking the carved jade quay
const BOLLARD_X = 1.24;
const BOLLARD_Z = 0.56;

// Three rigid-body swinging cloisonné-bronze & blown-amber sanctuary pendulum lamps
const LAMP_PIVOT_Y = 3.05;
const LAMP1_X = 0.0;
const LAMP1_Z = 3.42;
const LAMP1_LEN = 2.86;
const LAMP2_X = -0.24;
const LAMP2_Z = 9.65;
const LAMP2_LEN = 2.58;
const LAMP3_X = 0.22;
const LAMP3_Z = 15.85;
const LAMP3_LEN = 2.32;

// Sanctuary apse, pierced rose oculus & stepped altar focal monument
const APSE_Z = 23.0;
const APSE_R = 1.45;
const OCULUS_Y = 1.22;
const OCULUS_Z = 24.34;
const OCULUS_R = 0.38;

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

function sdBox2FromDeltaCpu(dx: number, dy: number): number {
  return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
}

/**
 * Exact 1:1 CPU mirror of `evalPendulumLampTsl`:
 * Cloisonné-bronze & hand-blown amber sanctuary lamp swinging rigidly around `(pivX, 3.05, pivZ)`.
 * Features:
 * - Sculpted octagonal vault boss rosette + suspension clevis ring
 * - Turned bronze rod + sculptural double-collared urn chain beads + 3-rod tripod suspension bridle
 * - Stepped lotus-crown gallery ring + 8 crenellated crown petals + 8-ribbed ogee cupola dome + finial hook
 * - 3D pierced octagonal filigree cage + arched upper fretwork + riveted upper/lower torus gallery collars
 * - Hand-blown tapered amphora amber glass heart
 * - 12-flute gadrooned gilded under-bowl + bronze calyx + carved Imperial-Jade teardrop finial + bronze acorn tip
 */
function evalPendulumLampCpu(
  px: number,
  py: number,
  pz: number,
  pivX: number,
  pivZ: number,
  rodLen: number,
  swingAngle: number,
  dCutoff: number
): number {
  const rx = px - pivX;
  const ry = py - LAMP_PIVOT_Y;
  const rz = pz - pivZ;

  // Conservative radial bounding cylinder around pivot/swing arc (clears full hover swing + crown petals!)
  const radPivot = Math.hypot(rx, rz);
  if (radPivot - 0.64 >= dCutoff) return 1e4;

  const cs = Math.cos(-swingAngle);
  const sn = Math.sin(-swingAngle);
  const lx = rx * cs - ry * sn;
  const lyPiv = rx * sn + ry * cs;
  const ly = lyPiv + rodLen; // Centered on glowing lamp heart (ly = 0)
  const rL = Math.hypot(lx, rz);

  // Tight rotated bounding capsule around lamp + rod + ceiling boss
  const dLampCap = Math.max(rL - 0.34, Math.max(-0.62 - ly, lyPiv - 0.14));
  if (dLampCap >= dCutoff) return 1e4;

  // 1. Hand-blown tapered amphora amber glass vessel (ly in [-0.24, +0.24])
  const yNorm = clampCpu(ly / 0.27, -1, 1);
  const shoulder = 0.016 * bellCpu((ly - 0.065) / 0.13);
  const vesselR = 0.184 * (1 - 0.25 * yNorm * yNorm) + shoulder;
  const dGlass = Math.max((rL - vesselR) * 0.88, Math.abs(ly) - 0.242) - 0.01;

  let dMetal = 1e4;
  let dFinial = 1e4;

  // 2. Main lamp filigree cage, lotus cupola, tripod bridle & gadrooned under-bowl (ly in [-0.62, +0.84])
  if (Math.max(rL - 0.33, Math.abs(ly - 0.11) - 0.74) < dCutoff) {
    const phiL = Math.atan2(rz, lx === 0 && rz === 0 ? 1e-5 : lx);
    const ribStep = Math.PI / 4; // 8-fold octagonal symmetry
    const ribAng = wrapPeriodicCpu(phiL, ribStep);
    const ribArc = Math.abs(ribAng) * Math.max(0.12, rL);

    // 8 profiled vertical filigree cage ribs with slight outward ogee bow & mid-height astragal beads
    const ribBow = 0.008 * bellCpu(ly / 0.16);
    const ribR = 0.208 + ribBow;
    const dCageRibs = Math.max(Math.hypot(rL - ribR, ribArc) - 0.0115, Math.abs(ly) - 0.258);
    const dMidBeads = Math.hypot(rL - (ribR + 0.005), ribArc, ly) - 0.0175;

    // Upper & lower molded gallery rings with 16 delicate perimeter rivet beads
    const dCollarTop = sdBox2FromDeltaCpu(Math.abs(rL - 0.222) - 0.022, Math.abs(ly - 0.248) - 0.016) - 0.006;
    const dCollarBot = sdBox2FromDeltaCpu(Math.abs(rL - 0.21) - 0.02, Math.abs(ly + 0.246) - 0.015) - 0.006;
    const fretStep = Math.PI / 8; // 16 perimeter beads
    const fretAng = wrapPeriodicCpu(phiL, fretStep);
    const fretArc = Math.abs(fretAng) * Math.max(0.15, rL);
    const dGalleryStuds =
      Math.hypot(rL - 0.242, fretArc, Math.abs(ly) - 0.248) - 0.0095;

    // Pierced arched upper fretwork gallery scallops tucked below top collar (ly in [0.165, 0.24])
    const archCuspY = 0.19 + 0.028 * Math.cos(ribAng * 8.0);
    const dFretBand = Math.max(
      Math.abs(rL - 0.204) - 0.009,
      Math.max(ly - 0.242, archCuspY - ly)
    );

    // Flared crown cornice + 8 crenellated lotus crown petals around canopy rim
    const dCapRing =
      sdBox2FromDeltaCpu(Math.abs(rL - 0.238) - 0.052, Math.abs(ly - 0.292) - 0.021) - 0.009;
    const dCrownPetals =
      Math.hypot((rL - 0.285) * 1.15, ribArc * 0.85, (ly - 0.326) * 0.72) * 0.76 - 0.019;

    // Sculpted ogee cupola dome (exact algebraic parity with TSL: curved bell profile + 8 raised meridian ribs)
    const uDome = clampCpu((ly - 0.305) / 0.225, 0, 1);
    const oneMinusU = Math.max(0, 1 - uDome);
    const ogeeShape = Math.sqrt(oneMinusU) * (0.55 + oneMinusU * 0.45);
    const ogeeR =
      0.218 * ogeeShape * (0.86 + 0.24 * Math.cos(uDome * Math.PI * 0.75)) + 0.026;
    const domeRibLift = 0.0085 * bellCpu(ribArc / 0.018) * (1 - uDome * 0.7);
    const dDomeBody = Math.max(
      (rL - (ogeeR + domeRibLift)) * 0.62,
      Math.abs(ly - 0.417) - 0.116
    );
    const dSpireCollar = Math.hypot(rL - 0.036, ly - 0.542) - 0.016;
    const dSpireFinial = Math.hypot(lx * 1.1, (ly - 0.585) * 0.75, rz * 1.1) * 0.8 - 0.028;

    // 3-strand splayed tripod suspension bridle fanning from upper collar (ly=0.79, r=0.03) to crown lugs (ly=0.305, r=0.275)
    const bridleStep = TWO_PI / 3;
    const brAng = wrapPeriodicCpu(phiL - Math.PI / 6, bridleStep);
    const brArc = Math.abs(brAng) * Math.max(0.04, rL);
    const tBr = clampCpu((0.79 - ly) / 0.485, 0, 1);
    const rBrTarget = 0.028 + tBr * 0.248;
    const dBridle = Math.max(
      Math.hypot((rL - rBrTarget) * 0.88, brArc) - 0.0095,
      Math.max(0.295 - ly, ly - 0.8)
    );
    const dBridleHub = Math.hypot(rL - 0.032, ly - 0.805) - 0.019;

    // 12-flute gadrooned gilded lower bowl + pinched bronze calyx collar
    const gadroonWave = 0.009 * Math.cos(phiL * 12.0);
    const uBowl = clampCpu((-0.242 - ly) / 0.142, 0, 1);
    const bowlR = 0.206 * Math.sqrt(Math.max(0.01, 1 - uBowl * uBowl * 0.86)) + gadroonWave * (1 - uBowl * 0.6);
    const dBowl = Math.max((rL - bowlR) * 0.8, Math.abs(ly + 0.313) - 0.072);
    const dCalyx = Math.hypot(rL - 0.056, ly + 0.392) - 0.018;

    // Tiny burnished bronze acorn drop beneath the carved jade finial tip
    const dAcornTip = Math.hypot(lx * 1.2, (ly + 0.556) * 0.85, rz * 1.2) * 0.85 - 0.016;

    dMetal = Math.min(
      dCageRibs,
      Math.min(
        dMidBeads,
        Math.min(
          dCollarTop,
          Math.min(
            dCollarBot,
            Math.min(
              dGalleryStuds,
              Math.min(
                dFretBand,
                Math.min(
                  dCapRing,
                  Math.min(
                    dCrownPetals,
                    Math.min(
                      dDomeBody,
                      Math.min(
                        dSpireCollar,
                        Math.min(
                          dSpireFinial,
                          Math.min(dBridle, Math.min(dBridleHub, Math.min(dBowl, Math.min(dCalyx, dAcornTip))))
                        )
                      )
                    )
                  )
                )
              )
            )
          )
        )
      )
    );

    // Carved fluted Imperial-Jade teardrop plumb-bob finial (ly in [-0.545, -0.392])
    const uFin = clampCpu((-0.392 - ly) / 0.15, 0, 1);
    const finProfile = 0.062 * Math.sin(uFin * Math.PI * 0.88 + 0.18) * (1 - 0.22 * uFin);
    const finFlute = 0.0032 * Math.cos(phiL * 8.0) * Math.sin(uFin * Math.PI);
    dFinial = Math.max((rL - (finProfile + finFlute)) * 0.84, Math.abs(ly + 0.467) - 0.076);
  }

  // 3. Suspension rod + sculpted double-collared urn chain beads (ly >= 0.74 up to vault boss clevis)
  if (ly > 0.72 - dCutoff) {
    const dRod = Math.max(rL - 0.0165, Math.max(0.79 - ly, lyPiv + 0.255));
    const beadPhase = wrapPeriodicCpu(ly - 1.05, 0.46);
    const dUrnBead = Math.hypot(rL * 1.15, beadPhase * 0.74) * 0.78 - 0.027;
    const dBeadRings = Math.hypot(rL - 0.021, Math.abs(beadPhase) - 0.044) - 0.009;
    const dBeads = Math.max(Math.min(dUrnBead, dBeadRings), Math.max(0.86 - ly, lyPiv + 0.34));
    dMetal = Math.min(dMetal, Math.min(dRod, dBeads));
  }

  // 4. Sculpted octagonal stepped vault ceiling boss rosette seated cleanly FLUSH below crown spine (y = 2.873 => ry = -0.177)
  if (Math.max(radPivot - 0.19, Math.abs(ry + 0.235) - 0.115) < dCutoff) {
    const phiB = Math.atan2(rz, rx === 0 && rz === 0 ? 1e-5 : rx);
    const petalMod = 0.012 * Math.cos(phiB * 8.0);
    const dBossPlate =
      sdBox2FromDeltaCpu((radPivot - (0.145 + petalMod)) * 0.88, Math.abs(ry + 0.19) - 0.024) - 0.008;
    const dBossCup = Math.hypot(rx, (ry + 0.225) * 1.35, rz) * 0.86 - 0.082;
    const dClevisRing = Math.hypot(Math.hypot(rx, ry + 0.285) - 0.026, Math.abs(rz)) - 0.009;
    dMetal = Math.min(dMetal, Math.min(dBossPlate, Math.min(dBossCup, dClevisRing)));
  }

  return Math.min(dGlass, Math.min(dMetal, dFinial));
}

/**
 * World 2 — South (`-Z`): Intricately Carved Imperial Nephrite-Jade Water Sanctuary & Cloisonné-Bronze Pendulum Lamps.
 * Exact 1:1 CPU mirror of GPU `southCisternParts` (including water plane at y = -1.76).
 */
export function evalSouthCisternSdfCpu(
  px: number,
  py: number,
  pz: number,
  timeSec = 0
): number {
  const dWater = py - WATER_Y;
  const absX = Math.abs(px);

  // Base vaulted sanctuary shell (side walls + curved barrel vault)
  const dSideWalls = WALL_HALF_W - absX;
  const vaultR = Math.hypot(px, Math.max(0, py - VAULT_CENTER_Y));
  const dVaultCeiling = VAULT_R - vaultR;
  let dShellWall = dSideWalls;
  let dStoneFeatures = 1e4;
  let dMetal = 1e4;
  let dBest = Math.min(dWater, Math.min(dShellWall, dVaultCeiling));

  // 1. Foreground carved jade landing quay, inlaid bronze nosing & twin mooring bollards (z <= 1.22)
  if (pz - 1.22 < dBest + 0.02) {
    const dQuayTop = sdBox3Cpu(px, py + 1.855, pz - 0.42, 1.44, 0.103, 0.27) - 0.012;
    const dQuayLow = sdBox3Cpu(px, py + 1.915, pz - 0.8, 1.24, 0.145, 0.17) - 0.012;
    const dQuayNose = sdBox3Cpu(px, py + 1.752, pz - 0.695, 1.4, 0.012, 0.014) - 0.004;

    // Flanking carved jade mooring pedestals with lathe-turned antique-bronze lotus finials & hanging rings
    const bx = absX - BOLLARD_X;
    const bz = pz - BOLLARD_Z;
    const bRho = Math.hypot(bx, bz);
    const bh = py - -1.74;
    const dBolBase = sdBox3Cpu(bx, bh - 0.06, bz, 0.125, 0.06, 0.125) - 0.01;
    const dBolShaft = sdBox3Cpu(bx, bh - 0.24, bz, 0.088, 0.15, 0.088) - 0.014;
    const dBolCap = sdBox3Cpu(bx, bh - 0.41, bz, 0.114, 0.032, 0.114) - 0.008;

    const dBolCollar = Math.hypot(bRho - 0.062, bh - 0.456) - 0.016;
    const dBolUrn = Math.hypot(bx * 1.05, (bh - 0.525) * 0.84, bz * 1.05) * 0.88 - 0.052;
    const dBolTip = Math.hypot(bx * 1.35, (bh - 0.605) * 0.72, bz * 1.35) * 0.76 - 0.016;
    // Hanging bronze mooring ring facing inward toward the nave water channel
    const inwardSign = px < 0 ? 1 : -1;
    const mx = px - (px < 0 ? -BOLLARD_X : BOLLARD_X) - inwardSign * 0.1;
    const dMoorBoss = Math.hypot(mx + inwardSign * 0.015, bh - 0.255, bz) - 0.024;
    const dMoorRing = Math.hypot(Math.hypot(bh - 0.195, bz) - 0.056, mx) - 0.0105;

    dStoneFeatures = Math.min(
      dStoneFeatures,
      Math.min(
        dQuayTop,
        Math.min(dQuayLow, Math.min(dBolBase, Math.min(dBolShaft, Math.min(dBolCap, Math.min(dBolUrn, dBolTip)))))
      )
    );
    dMetal = Math.min(
      dMetal,
      Math.min(dQuayNose, Math.min(dBolCollar, Math.min(dMoorBoss, dMoorRing)))
    );
    dBest = Math.min(dBest, Math.min(dStoneFeatures, dMetal));
  }

  // 2. Clustered 4-colonnette carved jade piers, 3D bronze annulets, lotus capitals, side-aisle arches & wall niches
  const bayIdx = Math.floor((pz - FIRST_PIER_Z) / BAY_SPACING + 0.5);
  const bayZ = clampCpu(bayIdx * BAY_SPACING + FIRST_PIER_Z, FIRST_PIER_Z, LAST_PIER_Z);
  const lz = pz - bayZ;
  const midIdx = Math.floor((pz - FIRST_MID_Z) / BAY_SPACING + 0.5);
  const midBayZ = clampCpu(midIdx * BAY_SPACING + FIRST_MID_Z, FIRST_MID_Z, LAST_MID_Z);
  const mlz = pz - midBayZ;

  if (1.42 - absX < dBest + 0.02) {
    const pierX = absX - PIER_X;
    const dPierCore = sdBox3Cpu(pierX, py + 0.44, lz, 0.21, 1.36, 0.21) - 0.016;
    const colX = Math.abs(pierX) - 0.192;
    const colZ = Math.abs(lz) - 0.192;
    const dColonnettes = Math.max(Math.hypot(colX, colZ) - 0.078, Math.abs(py + 0.34) - 1.12);

    // Stepped water-emerging plinth & Attic torus base
    const dPierBase1 = sdBox3Cpu(pierX, py + 1.72, lz, 0.37, 0.2, 0.37) - 0.014;
    const dPierBase2 = sdBox3Cpu(pierX, py + 1.49, lz, 0.3, 0.08, 0.3) - 0.012;
    const pierRho = Math.hypot(pierX, lz);
    const dPierTorus = Math.hypot(pierRho - 0.262, py + 1.39) - 0.036;

    // Flared carved Byzantine lotus-bell capital + stepped chamfered impost abacus
    const capT = smoothstepCpu(0.74, 0.94, py);
    const capHalf = 0.245 + capT * 0.105;
    const dCapBell = sdBox3Cpu(pierX, py - 0.84, lz, capHalf, 0.105, capHalf) * 0.88 - 0.016;
    const dCapAbacus = sdBox3Cpu(pierX, py - 0.975, lz, 0.385, 0.058, 0.385) - 0.012;

    const dPier = Math.min(
      dPierCore,
      Math.min(
        dColonnettes,
        Math.min(dPierBase1, Math.min(dPierBase2, Math.min(dPierTorus, Math.min(dCapBell, dCapAbacus))))
      )
    );

    // Real 3D blackened wrought-iron pier tension collars & authentic Byzantine cistern tie-rods + mid-bay turnbuckles!
    const dMidBand = sdBox3Cpu(pierX, py + 0.38, lz, 0.272, 0.022, 0.272) - 0.008;
    const dNeckBand = sdBox3Cpu(pierX, py - 0.73, lz, 0.272, 0.024, 0.272) - 0.008;
    const dTieLong = Math.max(
      Math.hypot(pierX, py - 0.88) - 0.018,
      Math.max(FIRST_PIER_Z - pz, pz - LAST_PIER_Z)
    );
    const dTurnbuckle =
      Math.max(Math.hypot(pierX, py - 0.88) - 0.032, Math.abs(mlz) - 0.095) - 0.005;
    const dTieTrans = Math.max(
      Math.hypot(lz, py - 0.88) - 0.017,
      Math.max(PIER_X - absX, absX - (WALL_HALF_W + 0.02))
    );
    const dIronHardware = Math.min(
      dMidBand,
      Math.min(dNeckBand, Math.min(dTieLong, Math.min(dTurnbuckle, dTieTrans)))
    );

    // Longitudinal side-aisle arches with double-stepped archivolt rim & proud keystone
    const sideArchR = Math.hypot(mlz, Math.max(0, py - 0.78));
    const dSideBeam = sdBox3Cpu(pierX, py - 1.28, pz - 11.4, 0.24, 0.44, 10.7);
    const dSideArchVoid = sideArchR - 1.12;
    const dSideArchBase = Math.max(dSideBeam, -dSideArchVoid);
    const dSideArchMold =
      Math.max(Math.abs(pierX) - 0.28, Math.max(Math.abs(sideArchR - 1.155) - 0.056, 0.82 - py)) - 0.01;
    const dSideKeystone = sdBox3Cpu(pierX, py - 1.92, mlz, 0.305, 0.125, 0.11) - 0.01;
    const dSideArcade = Math.min(dSideArchBase, Math.min(dSideArchMold, dSideKeystone));

    // Recessed arched blind wall niches carved into outer dark slate cistern walls (|x| = 2.62) + springline cornice
    const dNicheArch = Math.hypot(mlz, Math.max(0, py - 0.06)) - 0.56;
    const dNicheBox = sdBox3Cpu(absX - (WALL_HALF_W + 0.06), py + 0.22, mlz, 0.24, 0.88, 0.56);
    const dNicheCut = Math.max(dNicheBox, dNicheArch);
    dShellWall = Math.max(dSideWalls, -dNicheCut);
    const dSpringCornice =
      sdBox3Cpu(absX - (WALL_HALF_W - 0.05), py - 0.86, pz - 11.4, 0.085, 0.058, 11.2) - 0.01;

    dStoneFeatures = Math.min(dStoneFeatures, Math.min(dSpringCornice, Math.min(dPier, dSideArcade)));
    dMetal = Math.min(dMetal, dIronHardware);
    dBest = Math.min(dWater, Math.min(dVaultCeiling, Math.min(dShellWall, Math.min(dStoneFeatures, dMetal))));
  }

  let dStone = Math.min(dVaultCeiling, Math.min(dShellWall, dStoneFeatures));

  // 3. Profiled double-order transverse vault ribs, longitudinal crown spine, coffer frames & cross-nave forged-iron tie-rods (py >= 0.30)
  if (0.3 - py < dBest + 0.02) {
    const archR = Math.hypot(px, py - VAULT_CENTER_Y);
    const dRibMain = Math.max(Math.abs(archR - 2.41) - 0.145, Math.abs(lz) - 0.215) - 0.01;
    const dRibRoll = Math.hypot(archR - 2.255, lz) - 0.066;
    const dRibUpper = Math.max(Math.min(dRibMain, dRibRoll), 0.38 - py);

    // Longitudinal crown ridge spine rib uniting every bay & framing the lantern ceiling bosses
    const dCrownSpine = sdBox3Cpu(px, py - 2.98, pz - 11.4, 0.115, 0.095, 11.4) - 0.012;
    // Recessed stone coffer border molding between bay ribs along the upper vault intrados
    const dCofferRib = Math.max(
      Math.abs(archR - 2.55) - 0.055,
      Math.max(Math.abs(Math.abs(mlz) - 0.86) - 0.065, 1.05 - py)
    ) - 0.008;

    // Alternating-bay cross-nave forged wrought-iron tension tie-rods (z = 1.85, 8.25, 14.65, 21.05)
    // anchored dead-center into the limestone impost abaci (y = 0.96) with centered forged turnbuckles!
    const tieBayIdx = Math.floor((pz - FIRST_PIER_Z) / (BAY_SPACING * 2) + 0.5);
    const tieBayZ = clampCpu(tieBayIdx * (BAY_SPACING * 2) + FIRST_PIER_Z, FIRST_PIER_Z, LAST_PIER_Z);
    const tlz = pz - tieBayZ;
    const tieR = Math.hypot(tlz, py - 0.96);
    const zTieCap = Math.max(FIRST_PIER_Z - 0.35 - pz, pz - (LAST_PIER_Z + 0.35));
    const dCrossTieRod = Math.max(tieR - 0.02, Math.max(absX - PIER_X, zTieCap));
    const dCrossTurnbuckle = Math.max(tieR - 0.038, Math.max(absX - 0.135, zTieCap)) - 0.005;

    dStone = Math.min(dStone, Math.min(dRibUpper, Math.min(dCrownSpine, dCofferRib)));
    dMetal = Math.min(dMetal, Math.min(dCrossTieRod, dCrossTurnbuckle));
    dBest = Math.min(dBest, Math.min(dStone, dMetal));
  }

  // 4. Vaulted sanctuary apse, ribbed semi-dome conch, pierced rose oculus, altar dais & twin braziers (z >= 20.6)
  if (20.6 - pz < dBest + 0.02) {
    const dBackWallRaw = APSE_Z - pz;
    const dApseVoid = Math.hypot(px, Math.max(0, py - VAULT_CENTER_Y), pz - APSE_Z) - APSE_R;
    const ocRad = Math.hypot(px, py - OCULUS_Y);
    const dOculusVoid = Math.max(ocRad - OCULUS_R, Math.abs(pz - OCULUS_Z) - 0.32);
    const dApseWall = Math.max(dBackWallRaw, -Math.min(dApseVoid, dOculusVoid));

    // Double-order carved pale-limestone triumphal arch cleanly separated from proud blackened-iron inner arch band (zero overlap!)
    const apseArchR = Math.hypot(px, Math.max(0, py - VAULT_CENTER_Y));
    const dApseArchOuter =
      Math.max(Math.abs(apseArchR - 1.64) - 0.11, Math.abs(pz - 22.94) - 0.11) - 0.014;
    const dApseArchInner =
      Math.max(Math.abs(apseArchR - 1.43) - 0.032, Math.abs(pz - 22.78) - 0.048) - 0.008;

    // Pierced bronze wheel-tracery inside the high sanctuary oculus (center r < 0.127 stays strictly open air!)
    const ocPhi = Math.atan2(py - OCULUS_Y, px === 0 && py === OCULUS_Y ? 1e-5 : px);
    const spokeAng = wrapPeriodicCpu(ocPhi, Math.PI / 4);
    const spokeArc = Math.abs(spokeAng) * Math.max(0.14, ocRad);
    const dOcRim = Math.hypot(ocRad - 0.365, pz - 24.36) - 0.024;
    const dOcHub = Math.hypot(ocRad - 0.145, pz - 24.36) - 0.017;
    const dOcSpokes = Math.max(
      Math.hypot(spokeArc, pz - 24.36) - 0.013,
      Math.max(0.145 - ocRad, ocRad - 0.37)
    );
    const dOcTracery = Math.min(dOcRim, Math.min(dOcHub, dOcSpokes));

    // Stepped carved jade sanctuary dais & altar mensa + inlaid bronze lip + twin flanking altar braziers
    const dAltarStep1 = sdBox3Cpu(px, py + 1.62, pz - 23.42, 0.92, 0.16, 0.72) - 0.015;
    const dAltarStep2 = sdBox3Cpu(px, py + 1.38, pz - 23.54, 0.68, 0.14, 0.5) - 0.014;
    const dAltarBase = sdBox3Cpu(px, py + 0.96, pz - 23.62, 0.44, 0.3, 0.32) - 0.014;
    const dAltarTop = sdBox3Cpu(px, py + 0.62, pz - 23.62, 0.52, 0.065, 0.38) - 0.012;
    const dAltarTrim = sdBox3Cpu(px, py + 0.62, pz - 23.62, 0.534, 0.018, 0.392) - 0.006;

    // Twin bronze altar braziers at x = ±0.43, z = 23.58 (flanking altar mensa, keeping apse interior strictly open!)
    const brx = absX - 0.43;
    const brz = pz - 23.58;
    const brRho = Math.hypot(brx, brz);
    const dBrazStem = Math.max(brRho - 0.032, Math.abs(py + 0.47) - 0.09);
    const dBrazBowl = Math.hypot(brx, (py + 0.365) * 1.4, brz) * 0.88 - 0.062;
    const dBrazFlame = Math.hypot(brx, (py + 0.295) * 0.85, brz) * 0.9 - 0.024;
    const dBraziers = Math.min(dBrazStem, Math.min(dBrazBowl, dBrazFlame));

    dStone = Math.min(
      dStone,
      Math.min(
        dApseWall,
        Math.min(
          dApseArchOuter,
          Math.min(dAltarStep1, Math.min(dAltarStep2, Math.min(dAltarBase, dAltarTop)))
        )
      )
    );
    dMetal = Math.min(dMetal, Math.min(dApseArchInner, Math.min(dOcTracery, Math.min(dAltarTrim, dBraziers))));
    dBest = Math.min(dBest, Math.min(dStone, dMetal));
  }

  // 5. Three true rigid-body pendulum sanctuary lamps receding down the jade nave
  const th1 = Math.sin(timeSec * 1.15) * 0.052;
  const th2 = Math.sin(timeSec * 0.82 + 1.7) * 0.036;
  const th3 = Math.sin(timeSec * 0.65 + 3.1) * 0.028;

  const dL1 = evalPendulumLampCpu(px, py, pz, LAMP1_X, LAMP1_Z, LAMP1_LEN, th1, dBest + 0.02);
  dBest = Math.min(dBest, dL1);
  const dL2 = evalPendulumLampCpu(px, py, pz, LAMP2_X, LAMP2_Z, LAMP2_LEN, th2, dBest + 0.02);
  dBest = Math.min(dBest, dL2);
  const dL3 = evalPendulumLampCpu(px, py, pz, LAMP3_X, LAMP3_Z, LAMP3_LEN, th3, dBest + 0.02);
  dBest = Math.min(dBest, dL3);

  return dBest;
}

// ---------------------------------------------------------------------------
// Local Pure Analytical TSL Helpers (Standalone Compilation, Zero Derivatives)
// ---------------------------------------------------------------------------

const sdBox3Tsl = Fn(([p_in, b_in]: [TslNode, TslNode]) => {
  const q = abs(vec3(p_in)).sub(vec3(b_in));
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

/** Unified mineral-gamut filmic highlight shoulder matching all Day 29 Portal worlds. */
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
 * Exact Cook-Torrance GGX (Trowbridge-Reitz D + Smith Schlick-GGX G + Schlick Fresnel).
 * Zero `pow()` negative-base hazards; energy-conserving conductor & dielectric specular.
 */
const evalGgxSpec = Fn(
  ([n_in, v_in, l_in, rough_in, f0_in]: [TslNode, TslNode, TslNode, TslNode, TslNode]) => {
    const N = vec3(n_in);
    const V = vec3(v_in);
    const L = vec3(l_in);
    const rough = clamp(float(rough_in), float(0.045), float(0.95));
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

// ---------------------------------------------------------------------------
// Modular TSL SDF Helpers (Zero Duplication, Low Metal VGPR Register Pressure)
// ---------------------------------------------------------------------------

/**
 * Strictly conservative outer bounding envelope SDF (`dEnv(p) <= dExact(p)` everywhere in open nave).
 * Lets Stage 1 zip across the 23 m long sanctuary corridor in 5-12 tiny branchless steps before
 * Stage 2 refines with full filigree lantern / colonnette / rib / oculus detail (0.000 px visual delta!).
 */
const southCisternEnvelopeSdf = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const absX = abs(p.x);

  // Conservative corridor side-pier envelope (all piers/abaci sit at |x| >= 1.48)
  const dPierEnv = float(1.48).sub(absX);
  // Conservative upper vault rib, crown spine & boss clevis envelope
  const vaultR = length(vec2(p.x, max(float(0.0), p.y.sub(VAULT_CENTER_Y))));
  const dVaultEnv = min(float(2.18).sub(vaultR), float(2.84).sub(p.y));
  // Conservative sanctuary apse & dais envelope (all apse features sit at z >= 22.65)
  const dApseEnv = float(22.65).sub(p.z);
  // Conservative foreground quay & bollard envelope (all quay/bollard geometry sits at z <= 1.08, y <= -1.08)
  const dQuayEnv = max(p.z.sub(1.08), p.y.add(1.08));

  // Conservative radial cylinders enclosing all 3 swinging pendulum lamps (clears max hover swing + crown petals!)
  const dL1Env = length(vec2(p.x.sub(LAMP1_X), p.z.sub(LAMP1_Z))).sub(0.62);
  const dL2Env = length(vec2(p.x.sub(LAMP2_X), p.z.sub(LAMP2_Z))).sub(0.54);
  const dL3Env = length(vec2(p.x.sub(LAMP3_X), p.z.sub(LAMP3_Z))).sub(0.5);
  const dLampsEnv = min(dL1Env, min(dL2Env, dL3Env));

  return min(min(dPierEnv, dVaultEnv), min(min(dApseEnv, dQuayEnv), dLampsEnv));
});

/** Exact 1:1 TSL mirror of `evalPendulumLampCpu`. Returns `vec3(dGlass, dMetal, dJadeFinial)`. */
const evalPendulumLampTsl = Fn(
  ([p_in, pivX_in, pivZ_in, rodLen_in, swingAngle_in, dCut_in]: [
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
  ]) => {
    const p = vec3(p_in);
    const pivX = float(pivX_in);
    const pivZ = float(pivZ_in);
    const rodLen = float(rodLen_in);
    const swingAngle = float(swingAngle_in);
    const dCut = float(dCut_in);

    const out = vec3(float(1e4), float(1e4), float(1e4)).toVar();
    const rx = p.x.sub(pivX);
    const ry = p.y.sub(LAMP_PIVOT_Y);
    const rz = p.z.sub(pivZ);

    // Fast branch-minimized AABB pre-guard (zero sqrt/hypot across ~96% of corridor!)
    If(abs(rz).sub(0.64).lessThan(dCut).and(abs(rx).sub(0.64).lessThan(dCut)), () => {
      const radPivot = length(vec2(rx, rz));
      const negAng = swingAngle.negate();
      const cs = cos(negAng);
      const sn = sin(negAng);
      const lx = rx.mul(cs).sub(ry.mul(sn));
      const lyPiv = rx.mul(sn).add(ry.mul(cs));
      const ly = lyPiv.add(rodLen);
      const rL = length(vec2(lx, rz));

      const dLampCap = max(rL.sub(0.34), max(float(-0.62).sub(ly), lyPiv.sub(0.14)));
      If(dLampCap.lessThan(dCut), () => {
        // 1. Hand-blown tapered amphora amber glass heart
        const yNorm = clamp(ly.div(0.27), float(-1.0), float(1.0));
        const shoulder = bellTsl(ly.sub(0.065).div(0.13)).mul(0.016);
        const vesselR = float(0.184)
          .mul(float(1.0).sub(yNorm.mul(yNorm).mul(0.25)))
          .add(shoulder);
        const dGlass = max(rL.sub(vesselR).mul(0.88), abs(ly).sub(0.242)).sub(0.01);

        const dMetal = float(1e4).toVar();
        const dFinial = float(1e4).toVar();

        // 2. Main filigree cage, lotus cupola, tripod bridle, gadrooned bowl & jade teardrop finial
        If(max(rL.sub(0.33), abs(ly.sub(0.11)).sub(0.74)).lessThan(dCut), () => {
          const phiL = safeAtan2(rz, lx);
          const ribStep = float(Math.PI / 4);
          const ribAng = wrapPeriodicTsl(phiL, ribStep);
          const ribArc = abs(ribAng).mul(max(float(0.12), rL));

          const ribBow = bellTsl(ly.div(0.16)).mul(0.008);
          const ribR = float(0.208).add(ribBow);
          const dCageRibs = max(length(vec2(rL.sub(ribR), ribArc)).sub(0.0115), abs(ly).sub(0.258));
          const dMidBeads = length(vec3(rL.sub(ribR.add(0.005)), ribArc, ly)).sub(0.0175);

          const dCollarTop = sdBox2FromDeltaTsl(
            abs(rL.sub(0.222)).sub(0.022),
            abs(ly.sub(0.248)).sub(0.016)
          ).sub(0.006);
          const dCollarBot = sdBox2FromDeltaTsl(
            abs(rL.sub(0.21)).sub(0.02),
            abs(ly.add(0.246)).sub(0.015)
          ).sub(0.006);

          const fretStep = float(Math.PI / 8);
          const fretAng = wrapPeriodicTsl(phiL, fretStep);
          const fretArc = abs(fretAng).mul(max(float(0.15), rL));
          const dGalleryStuds = length(vec3(rL.sub(0.242), fretArc, abs(ly).sub(0.248))).sub(0.0095);

          const archCuspY = float(0.19).add(cos(ribAng.mul(8.0)).mul(0.028));
          const dFretBand = max(
            abs(rL.sub(0.204)).sub(0.009),
            max(ly.sub(0.242), archCuspY.sub(ly))
          );

          const dCapRing = sdBox2FromDeltaTsl(
            abs(rL.sub(0.238)).sub(0.052),
            abs(ly.sub(0.292)).sub(0.021)
          ).sub(0.009);
          const dCrownPetals = length(
            vec3(rL.sub(0.285).mul(1.15), ribArc.mul(0.85), ly.sub(0.326).mul(0.72))
          )
            .mul(0.76)
            .sub(0.019);

          // Sculpted ogee cupola dome (algebraic sqrt avoids negative-base pow!)
          const uDome = clamp(ly.sub(0.305).div(0.225), float(0.0), float(1.0));
          const oneMinusU = max(float(0.0), float(1.0).sub(uDome));
          const ogeeShape = sqrt(oneMinusU).mul(float(0.55).add(oneMinusU.mul(0.45)));
          const ogeeR = float(0.218)
            .mul(ogeeShape)
            .mul(float(0.86).add(cos(uDome.mul(Math.PI * 0.75)).mul(0.24)))
            .add(0.026);
          const domeRibLift = bellTsl(ribArc.div(0.018))
            .mul(0.0085)
            .mul(float(1.0).sub(uDome.mul(0.7)));
          const dDomeBody = max(
            rL.sub(ogeeR.add(domeRibLift)).mul(0.62),
            abs(ly.sub(0.417)).sub(0.116)
          );
          const dSpireCollar = length(vec2(rL.sub(0.036), ly.sub(0.542))).sub(0.016);
          const dSpireFinial = length(vec3(lx.mul(1.1), ly.sub(0.585).mul(0.75), rz.mul(1.1)))
            .mul(0.8)
            .sub(0.028);

          // 3-rod tripod suspension bridle
          const bridleStep = float(TWO_PI / 3);
          const brAng = wrapPeriodicTsl(phiL.sub(Math.PI / 6), bridleStep);
          const brArc = abs(brAng).mul(max(float(0.04), rL));
          const tBr = clamp(float(0.79).sub(ly).div(0.485), float(0.0), float(1.0));
          const rBrTarget = float(0.028).add(tBr.mul(0.248));
          const dBridle = max(
            length(vec2(rL.sub(rBrTarget).mul(0.88), brArc)).sub(0.0095),
            max(float(0.295).sub(ly), ly.sub(0.8))
          );
          const dBridleHub = length(vec2(rL.sub(0.032), ly.sub(0.805))).sub(0.019);

          // 12-flute gadrooned gilded lower bowl + pinched calyx collar + bronze acorn tip
          const gadroonWave = cos(phiL.mul(12.0)).mul(0.009);
          const uBowl = clamp(float(-0.242).sub(ly).div(0.142), float(0.0), float(1.0));
          const bowlR = float(0.206)
            .mul(sqrt(max(float(0.01), float(1.0).sub(uBowl.mul(uBowl).mul(0.86)))))
            .add(gadroonWave.mul(float(1.0).sub(uBowl.mul(0.6))));
          const dBowl = max(rL.sub(bowlR).mul(0.8), abs(ly.add(0.313)).sub(0.072));
          const dCalyx = length(vec2(rL.sub(0.056), ly.add(0.392))).sub(0.018);
          const dAcornTip = length(vec3(lx.mul(1.2), ly.add(0.556).mul(0.85), rz.mul(1.2)))
            .mul(0.85)
            .sub(0.016);

          dMetal.assign(
            min(
              dCageRibs,
              min(
                dMidBeads,
                min(
                  dCollarTop,
                  min(
                    dCollarBot,
                    min(
                      dGalleryStuds,
                      min(
                        dFretBand,
                        min(
                          dCapRing,
                          min(
                            dCrownPetals,
                            min(
                              dDomeBody,
                              min(
                                dSpireCollar,
                                min(
                                  dSpireFinial,
                                  min(dBridle, min(dBridleHub, min(dBowl, min(dCalyx, dAcornTip))))
                                )
                              )
                            )
                          )
                        )
                      )
                    )
                  )
                )
              )
            )
          );

          // Carved 8-flute Imperial-Jade teardrop finial
          const uFin = clamp(float(-0.392).sub(ly).div(0.15), float(0.0), float(1.0));
          const finProfile = sin(uFin.mul(Math.PI * 0.88).add(0.18))
            .mul(0.062)
            .mul(float(1.0).sub(uFin.mul(0.22)));
          const finFlute = cos(phiL.mul(8.0)).mul(0.0032).mul(sin(uFin.mul(Math.PI)));
          dFinial.assign(max(rL.sub(finProfile.add(finFlute)).mul(0.84), abs(ly.add(0.467)).sub(0.076)));
        });

        // 3. Turned bronze rod + double-collared urn chain beads (attaches cleanly into flush boss clevis)
        If(ly.greaterThan(float(0.72).sub(dCut)), () => {
          const dRod = max(rL.sub(0.0165), max(float(0.79).sub(ly), lyPiv.add(0.255)));
          const beadPhase = wrapPeriodicTsl(ly.sub(1.05), float(0.46));
          const dUrnBead = length(vec2(rL.mul(1.15), beadPhase.mul(0.74))).mul(0.78).sub(0.027);
          const dBeadRings = length(vec2(rL.sub(0.021), abs(beadPhase).sub(0.044))).sub(0.009);
          const dBeads = max(min(dUrnBead, dBeadRings), max(float(0.86).sub(ly), lyPiv.add(0.34)));
          dMetal.assign(min(dMetal, min(dRod, dBeads)));
        });

        // 4. Sculpted octagonal stepped vault ceiling boss rosette seated cleanly FLUSH below crown spine
        If(max(radPivot.sub(0.19), abs(ry.add(0.235)).sub(0.115)).lessThan(dCut), () => {
          const phiB = safeAtan2(rz, rx);
          const petalMod = cos(phiB.mul(8.0)).mul(0.012);
          const dBossPlate = sdBox2FromDeltaTsl(
            radPivot.sub(float(0.145).add(petalMod)).mul(0.88),
            abs(ry.add(0.19)).sub(0.024)
          ).sub(0.008);
          const dBossCup = length(vec3(rx, ry.add(0.225).mul(1.35), rz)).mul(0.86).sub(0.082);
          const dClevisRing = length(
            vec2(length(vec2(rx, ry.add(0.285))).sub(0.026), abs(rz))
          ).sub(0.009);
          dMetal.assign(min(dMetal, min(dBossPlate, min(dBossCup, dClevisRing))));
        });

        out.assign(vec3(dGlass, dMetal, dFinial));
      });
    });

    return out;
  }
);

/** Modular TSL helper for foreground jade quay, bronze nosing & twin mooring bollards. Returns `vec2(dStone, dMetal)`. */
const evalQuayAndBollardsTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const absX = abs(p.x);
  const dQuayTop = sdBox3Tsl(vec3(p.x, p.y.add(1.855), p.z.sub(0.42)), vec3(1.44, 0.103, 0.27)).sub(0.012);
  const dQuayLow = sdBox3Tsl(vec3(p.x, p.y.add(1.915), p.z.sub(0.8)), vec3(1.24, 0.145, 0.17)).sub(0.012);
  const dQuayNose = sdBox3Tsl(vec3(p.x, p.y.add(1.752), p.z.sub(0.695)), vec3(1.4, 0.012, 0.014)).sub(0.004);

  const bx = absX.sub(BOLLARD_X);
  const bz = p.z.sub(BOLLARD_Z);
  const bRho = length(vec2(bx, bz));
  const bh = p.y.add(1.74);
  const dBolBase = sdBox3Tsl(vec3(bx, bh.sub(0.06), bz), vec3(0.125, 0.06, 0.125)).sub(0.01);
  const dBolShaft = sdBox3Tsl(vec3(bx, bh.sub(0.24), bz), vec3(0.088, 0.15, 0.088)).sub(0.014);
  const dBolCap = sdBox3Tsl(vec3(bx, bh.sub(0.41), bz), vec3(0.114, 0.032, 0.114)).sub(0.008);

  const dBolCollar = length(vec2(bRho.sub(0.062), bh.sub(0.456))).sub(0.016);
  const dBolUrn = length(vec3(bx.mul(1.05), bh.sub(0.525).mul(0.84), bz.mul(1.05))).mul(0.88).sub(0.052);
  const dBolTip = length(vec3(bx.mul(1.35), bh.sub(0.605).mul(0.72), bz.mul(1.35))).mul(0.76).sub(0.016);

  const inwardSign = p.x.lessThan(0.0).select(float(1.0), float(-1.0));
  const bolCenterX = p.x.lessThan(0.0).select(float(-BOLLARD_X), float(BOLLARD_X));
  const mx = p.x.sub(bolCenterX).sub(inwardSign.mul(0.1));
  const dMoorBoss = length(vec3(mx.add(inwardSign.mul(0.015)), bh.sub(0.255), bz)).sub(0.024);
  const dMoorRing = length(vec2(length(vec2(bh.sub(0.195), bz)).sub(0.056), mx)).sub(0.0105);

  // Carved limestone bollard urn cap sits on stone; forged blackened-iron handles mooring ring, boss & quay strap!
  const dStone = min(
    dQuayTop,
    min(dQuayLow, min(dBolBase, min(dBolShaft, min(dBolCap, min(dBolUrn, dBolTip)))))
  );
  const dMetal = min(dQuayNose, min(dBolCollar, min(dMoorBoss, dMoorRing)));
  return vec2(dStone, dMetal);
});

/** Modular TSL helper for clustered verd-antique piers, limestone capitals, blackened-iron tie-rods & dark slate niches. */
const evalClusteredPiersAndWallsTsl = Fn(([p_in, lz_in, mlz_in]: [TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const lz = float(lz_in);
  const mlz = float(mlz_in);
  const absX = abs(p.x);
  const pierX = absX.sub(PIER_X);

  const dPierCore = sdBox3Tsl(vec3(pierX, p.y.add(0.44), lz), vec3(0.21, 1.36, 0.21)).sub(0.016);
  const colX = abs(pierX).sub(0.192);
  const colZ = abs(lz).sub(0.192);
  const dColonnettes = max(length(vec2(colX, colZ)).sub(0.078), abs(p.y.add(0.34)).sub(1.12));

  const dPierBase1 = sdBox3Tsl(vec3(pierX, p.y.add(1.72), lz), vec3(0.37, 0.2, 0.37)).sub(0.014);
  const dPierBase2 = sdBox3Tsl(vec3(pierX, p.y.add(1.49), lz), vec3(0.3, 0.08, 0.3)).sub(0.012);
  const pierRho = length(vec2(pierX, lz));
  const dPierTorus = length(vec2(pierRho.sub(0.262), p.y.add(1.39))).sub(0.036);

  const capT = smoothstep(float(0.74), float(0.94), p.y);
  const capHalf = float(0.245).add(capT.mul(0.105));
  const dCapBell = sdBox3Tsl(vec3(pierX, p.y.sub(0.84), lz), vec3(capHalf, float(0.105), capHalf))
    .mul(0.88)
    .sub(0.016);
  const dCapAbacus = sdBox3Tsl(vec3(pierX, p.y.sub(0.975), lz), vec3(0.385, 0.058, 0.385)).sub(0.012);
  const dPier = min(
    dPierCore,
    min(dColonnettes, min(dPierBase1, min(dPierBase2, min(dPierTorus, min(dCapBell, dCapAbacus)))))
  );

  // Real 3D blackened wrought-iron shaft clamping collars & Byzantine cistern tie-rods + mid-bay turnbuckles!
  const dMidBand = sdBox3Tsl(vec3(pierX, p.y.add(0.38), lz), vec3(0.272, 0.022, 0.272)).sub(0.008);
  const dNeckBand = sdBox3Tsl(vec3(pierX, p.y.sub(0.73), lz), vec3(0.272, 0.024, 0.272)).sub(0.008);
  const dTieLong = max(
    length(vec2(pierX, p.y.sub(0.88))).sub(0.018),
    max(float(FIRST_PIER_Z).sub(p.z), p.z.sub(LAST_PIER_Z))
  );
  const dTurnbuckle = max(length(vec2(pierX, p.y.sub(0.88))).sub(0.032), abs(mlz).sub(0.095)).sub(0.005);
  const dTieTrans = max(
    length(vec2(lz, p.y.sub(0.88))).sub(0.017),
    max(float(PIER_X).sub(absX), absX.sub(WALL_HALF_W + 0.02))
  );
  const dIronHardware = min(
    dMidBand,
    min(dNeckBand, min(dTieLong, min(dTurnbuckle, dTieTrans)))
  );

  // Side-aisle arches + archivolt rim + proud keystone
  const sideArchR = length(vec2(mlz, max(float(0.0), p.y.sub(0.78))));
  const dSideBeam = sdBox3Tsl(vec3(pierX, p.y.sub(1.28), p.z.sub(11.4)), vec3(0.24, 0.44, 10.7));
  const dSideArchBase = max(dSideBeam, sideArchR.sub(1.12).negate());
  const dSideArchMold = max(
    abs(pierX).sub(0.28),
    max(abs(sideArchR.sub(1.155)).sub(0.056), float(0.82).sub(p.y))
  ).sub(0.01);
  const dSideKeystone = sdBox3Tsl(vec3(pierX, p.y.sub(1.92), mlz), vec3(0.305, 0.125, 0.11)).sub(0.01);
  const dSideArcade = min(dSideArchBase, min(dSideArchMold, dSideKeystone));

  // Carved blind niches in outer dark slate cistern walls + continuous springline cornice
  const dSideWalls = float(WALL_HALF_W).sub(absX);
  const dNicheArch = length(vec2(mlz, max(float(0.0), p.y.sub(0.06)))).sub(0.56);
  const dNicheBox = sdBox3Tsl(vec3(absX.sub(WALL_HALF_W + 0.06), p.y.add(0.22), mlz), vec3(0.24, 0.88, 0.56));
  const dWallCarved = max(dSideWalls, max(dNicheBox, dNicheArch).negate());
  const dSpringCornice = sdBox3Tsl(
    vec3(absX.sub(WALL_HALF_W - 0.05), p.y.sub(0.86), p.z.sub(11.4)),
    vec3(0.085, 0.058, 11.2)
  ).sub(0.01);

  const dStone = min(dWallCarved, min(dSpringCornice, min(dPier, dSideArcade)));
  return vec2(dStone, dIronHardware);
});

/** Modular TSL helper for double-order transverse vault ribs, crown spine, coffers & alternating-bay cross-nave iron tie-rods. */
const evalVaultRibsAndTieRodsTsl = Fn(([p_in, lz_in, mlz_in]: [TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const lz = float(lz_in);
  const mlz = float(mlz_in);
  const absX = abs(p.x);
  const archR = length(vec2(p.x, p.y.sub(VAULT_CENTER_Y)));
  const dRibMain = max(abs(archR.sub(2.41)).sub(0.145), abs(lz).sub(0.215)).sub(0.01);
  const dRibRoll = length(vec2(archR.sub(2.255), lz)).sub(0.066);
  const dRibUpper = max(min(dRibMain, dRibRoll), float(0.38).sub(p.y));
  const dCrownSpine = sdBox3Tsl(vec3(p.x, p.y.sub(2.98), p.z.sub(11.4)), vec3(0.115, 0.095, 11.4)).sub(0.012);
  const dCofferRib = max(
    abs(archR.sub(2.55)).sub(0.055),
    max(abs(abs(mlz).sub(0.86)).sub(0.065), float(1.05).sub(p.y))
  ).sub(0.008);

  const tieBayZ = clamp(
    floor(p.z.sub(FIRST_PIER_Z).div(BAY_SPACING * 2).add(0.5)).mul(BAY_SPACING * 2).add(FIRST_PIER_Z),
    float(FIRST_PIER_Z),
    float(LAST_PIER_Z)
  );
  const tieR = length(vec2(p.z.sub(tieBayZ), p.y.sub(0.96)));
  const zTieCap = max(float(FIRST_PIER_Z - 0.35).sub(p.z), p.z.sub(LAST_PIER_Z + 0.35));
  const dCrossTieRod = max(tieR.sub(0.02), max(absX.sub(PIER_X), zTieCap));
  const dCrossTurnbuckle = max(tieR.sub(0.038), max(absX.sub(0.135), zTieCap)).sub(0.005);

  return vec2(min(dRibUpper, min(dCrownSpine, dCofferRib)), min(dCrossTieRod, dCrossTurnbuckle));
});

/** Modular TSL helper for vaulted sanctuary apse, pierced wheel-tracery oculus, altar dais & twin braziers. */
const evalSanctuaryApseTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const absX = abs(p.x);

  const dBackWallRaw = float(APSE_Z).sub(p.z);
  const dApseVoid = length(vec3(p.x, max(float(0.0), p.y.sub(VAULT_CENTER_Y)), p.z.sub(APSE_Z))).sub(APSE_R);
  const ocRad = length(vec2(p.x, p.y.sub(OCULUS_Y)));
  const dOculusVoid = max(ocRad.sub(OCULUS_R), abs(p.z.sub(OCULUS_Z)).sub(0.32));
  const dApseWall = max(dBackWallRaw, min(dApseVoid, dOculusVoid).negate());

  const apseArchR = length(vec2(p.x, max(float(0.0), p.y.sub(VAULT_CENTER_Y))));
  const dApseArchOuter = max(
    abs(apseArchR.sub(1.64)).sub(0.11),
    abs(p.z.sub(22.94)).sub(0.11)
  ).sub(0.014);
  const dApseArchInner = max(
    abs(apseArchR.sub(1.43)).sub(0.032),
    abs(p.z.sub(22.78)).sub(0.048)
  ).sub(0.008);

  // Pierced bronze rose-wheel tracery inside oculus
  const ocPhi = safeAtan2(p.y.sub(OCULUS_Y), p.x);
  const spokeAng = wrapPeriodicTsl(ocPhi, float(Math.PI / 4));
  const spokeArc = abs(spokeAng).mul(max(float(0.14), ocRad));
  const dOcRim = length(vec2(ocRad.sub(0.365), p.z.sub(24.36))).sub(0.024);
  const dOcHub = length(vec2(ocRad.sub(0.145), p.z.sub(24.36))).sub(0.017);
  const dOcSpokes = max(
    length(vec2(spokeArc, p.z.sub(24.36))).sub(0.013),
    max(float(0.145).sub(ocRad), ocRad.sub(0.37))
  );
  const dOcTracery = min(dOcRim, min(dOcHub, dOcSpokes));

  // Stepped jade sanctuary dais + altar mensa + inlaid bronze lip + twin bronze braziers & live flames
  const dAltarStep1 = sdBox3Tsl(vec3(p.x, p.y.add(1.62), p.z.sub(23.42)), vec3(0.92, 0.16, 0.72)).sub(0.015);
  const dAltarStep2 = sdBox3Tsl(vec3(p.x, p.y.add(1.38), p.z.sub(23.54)), vec3(0.68, 0.14, 0.5)).sub(0.014);
  const dAltarBase = sdBox3Tsl(vec3(p.x, p.y.add(0.96), p.z.sub(23.62)), vec3(0.44, 0.3, 0.32)).sub(0.014);
  const dAltarTop = sdBox3Tsl(vec3(p.x, p.y.add(0.62), p.z.sub(23.62)), vec3(0.52, 0.065, 0.38)).sub(0.012);
  const dAltarTrim = sdBox3Tsl(vec3(p.x, p.y.add(0.62), p.z.sub(23.62)), vec3(0.534, 0.018, 0.392)).sub(0.006);

  const brx = absX.sub(0.43);
  const brz = p.z.sub(23.58);
  const brRho = length(vec2(brx, brz));
  const dBrazStem = max(brRho.sub(0.032), abs(p.y.add(0.47)).sub(0.09));
  const dBrazBowl = length(vec3(brx, p.y.add(0.365).mul(1.4), brz)).mul(0.88).sub(0.062);
  const dBrazFlame = length(vec3(brx, p.y.add(0.295).mul(0.85), brz)).mul(0.9).sub(0.024);
  const dBraziers = min(dBrazStem, dBrazBowl);

  const dStone = min(
    dApseWall,
    min(dApseArchOuter, min(dAltarStep1, min(dAltarStep2, min(dAltarBase, dAltarTop))))
  );
  const dMetal = min(dApseArchInner, min(dOcTracery, min(dAltarTrim, dBraziers)));
  return vec3(dStone, dMetal, dBrazFlame);
});

/**
 * Exact 1:1 GPU TSL mirror of `evalSouthCisternSdfCpu` (excluding water plane handled analytically).
 * Returns `vec4(dTotal, dLanternGlass, dGoldMetal, dJadeFinial)`.
 */
const southCisternParts = Fn(([p_in, thVec_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const th = vec3(thVec_in);
  const absX = abs(p.x);

  const dSideWalls = float(WALL_HALF_W).sub(absX);
  const vaultR = length(vec2(p.x, max(float(0.0), p.y.sub(VAULT_CENTER_Y))));
  const dVaultCeiling = float(VAULT_R).sub(vaultR);

  const dShellWall = dSideWalls.toVar();
  const dStoneFeatures = float(1e4).toVar();
  const dGlass = float(1e4).toVar();
  const dMetal = float(1e4).toVar();
  const dBest = min(dShellWall, dVaultCeiling).toVar();

  // 1. Foreground jade quay, inlaid bronze nosing & twin mooring bollards
  If(p.z.sub(1.22).lessThan(dBest.add(0.02)), () => {
    const q = evalQuayAndBollardsTsl(p);
    dStoneFeatures.assign(min(dStoneFeatures, q.x));
    dMetal.assign(min(dMetal, q.y));
    dBest.assign(min(dBest, min(q.x, q.y)));
  });

  // Shared bay indices for piers, niches & vault ribs
  const bayIdx = floor(p.z.sub(FIRST_PIER_Z).div(BAY_SPACING).add(0.5));
  const bayZ = clamp(bayIdx.mul(BAY_SPACING).add(FIRST_PIER_Z), float(FIRST_PIER_Z), float(LAST_PIER_Z));
  const lz = p.z.sub(bayZ);
  const midIdx = floor(p.z.sub(FIRST_MID_Z).div(BAY_SPACING).add(0.5));
  const midBayZ = clamp(midIdx.mul(BAY_SPACING).add(FIRST_MID_Z), float(FIRST_MID_Z), float(LAST_MID_Z));
  const mlz = p.z.sub(midBayZ);

  // 2. Clustered jade piers, 3D bronze annulets, side-aisle arches & blind wall niches
  If(float(1.42).sub(absX).lessThan(dBest.add(0.02)), () => {
    const pw = evalClusteredPiersAndWallsTsl(p, lz, mlz);
    // Replace raw side wall strictly with niche-carved shell while preserving foreground quay/bollards intact
    dShellWall.assign(pw.x);
    dMetal.assign(min(dMetal, pw.y));
    dBest.assign(min(dVaultCeiling, min(dShellWall, min(dStoneFeatures, dMetal))));
  });

  const dStone = min(dVaultCeiling, min(dShellWall, dStoneFeatures)).toVar();
  const dFinial = float(1e4).toVar();

  // 3. Profiled double-order transverse vault ribs, longitudinal crown spine, coffer moldings & cross-nave iron tie-rods
  If(float(0.3).sub(p.y).lessThan(dBest.add(0.02)), () => {
    const vr = evalVaultRibsAndTieRodsTsl(p, lz, mlz);
    dStone.assign(min(dStone, vr.x));
    dMetal.assign(min(dMetal, vr.y));
    dBest.assign(min(dBest, min(dStone, dMetal)));
  });

  // 4. Vaulted sanctuary apse, pierced rose oculus, altar dais & twin glowing braziers
  If(float(20.6).sub(p.z).lessThan(dBest.add(0.02)), () => {
    const ap = evalSanctuaryApseTsl(p);
    dStone.assign(min(dStone, ap.x));
    dMetal.assign(min(dMetal, ap.y));
    dGlass.assign(min(dGlass, ap.z));
    dBest.assign(min(dBest, min(ap.x, min(ap.y, ap.z))));
  });

  // 5. Three swinging cloisonné-bronze & blown-amber pendulum sanctuary lamps (AABB fast-cull lives inside Fn!)
  const l1 = evalPendulumLampTsl(p, float(LAMP1_X), float(LAMP1_Z), float(LAMP1_LEN), th.x, dBest.add(0.02));
  dGlass.assign(min(dGlass, l1.x));
  dMetal.assign(min(dMetal, l1.y));
  dFinial.assign(min(dFinial, l1.z));
  dBest.assign(min(dBest, min(l1.x, min(l1.y, l1.z))));

  const l2 = evalPendulumLampTsl(p, float(LAMP2_X), float(LAMP2_Z), float(LAMP2_LEN), th.y, dBest.add(0.02));
  dGlass.assign(min(dGlass, l2.x));
  dMetal.assign(min(dMetal, l2.y));
  dFinial.assign(min(dFinial, l2.z));
  dBest.assign(min(dBest, min(l2.x, min(l2.y, l2.z))));

  const l3 = evalPendulumLampTsl(p, float(LAMP3_X), float(LAMP3_Z), float(LAMP3_LEN), th.z, dBest.add(0.02));
  dGlass.assign(min(dGlass, l3.x));
  dMetal.assign(min(dMetal, l3.y));
  dFinial.assign(min(dFinial, l3.z));
  dBest.assign(min(dBest, min(l3.x, min(l3.y, l3.z))));

  return vec4(dBest, dGlass, dMetal, dFinial);
});

const southCisternSolidSdf = Fn(([p_in, thVec_in]: [TslNode, TslNode]) => {
  return southCisternParts(p_in, thVec_in).x;
});

/** Standalone lean coarse pendulum lamp Fn (prevents 3x WGSL inline expansion & Metal VGPR spill!). */
const evalCoarseLampTsl = Fn(
  ([p_in, pivX_in, pivZ_in, rodLen_in, swAng_in, dCut_in]: [
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
  ]) => {
    const p = vec3(p_in);
    const rx = p.x.sub(float(pivX_in));
    const ry = p.y.sub(LAMP_PIVOT_Y);
    const rz = p.z.sub(float(pivZ_in));
    const dCut = float(dCut_in);
    const out = vec3(float(1e4), float(1e4), float(1e4)).toVar();

    If(abs(rz).sub(0.62).lessThan(dCut).and(abs(rx).sub(0.62).lessThan(dCut)), () => {
      const cs = cos(float(swAng_in).negate());
      const sn = sin(float(swAng_in).negate());
      const lx = rx.mul(cs).sub(ry.mul(sn));
      const lyPiv = rx.mul(sn).add(ry.mul(cs));
      const ly = lyPiv.add(float(rodLen_in));
      const rL = length(vec2(lx, rz));

      const yNorm = clamp(ly.div(0.27), float(-1.0), float(1.0));
      const dG = max(rL.sub(float(0.19).mul(float(1.0).sub(yNorm.mul(yNorm).mul(0.24)))), abs(ly).sub(0.245));
      const dCap = max(rL.sub(0.275), abs(ly.sub(0.29)).sub(0.032));
      const dDome = length(vec3(lx, ly.sub(0.39).mul(1.25), rz)).sub(0.185);
      const dBowl = length(vec3(lx, ly.add(0.31).mul(1.4), rz)).sub(0.205);
      const dRod = max(rL.sub(0.017), max(float(0.52).sub(ly), lyPiv.add(0.22)));
      const dFinR = length(vec3(lx.mul(1.1), ly.add(0.465).mul(0.75), rz.mul(1.1))).mul(0.82).sub(0.056);
      const dM = min(dCap, min(dDome, min(dBowl, dRod)));
      out.assign(vec3(dG, dM, dFinR));
    });

    return out;
  }
);

/**
 * Lean macro SDF for outer AO taps and crisp water-mirror reflections.
 * Zero 3x inline closure expansion -> stays strictly under Apple Silicon 128-VGPR full-occupancy budget!
 */
const southCisternCoarseParts = Fn(([p_in, thVec_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const th = vec3(thVec_in);
  const absX = abs(p.x);

  const dSideWalls = float(WALL_HALF_W).sub(absX);
  const vaultR = length(vec2(p.x, max(float(0.0), p.y.sub(VAULT_CENTER_Y))));
  const dVaultCeiling = float(VAULT_R).sub(vaultR);
  const dStone = min(dSideWalls, dVaultCeiling).toVar();
  const dGlass = float(1e4).toVar();
  const dMetal = float(1e4).toVar();
  const dFinial = float(1e4).toVar();
  const dBest = dStone.toVar();

  If(p.z.sub(1.1).lessThan(dBest.add(0.02)), () => {
    const dQuay = sdBox3Tsl(vec3(p.x, p.y.add(1.86), p.z.sub(0.5)), vec3(1.44, 0.11, 0.38));
    const dBol = sdBox3Tsl(vec3(absX.sub(BOLLARD_X), p.y.add(1.44), p.z.sub(BOLLARD_Z)), vec3(0.11, 0.32, 0.11));
    dStone.assign(min(dStone, min(dQuay, dBol)));
    dBest.assign(min(dBest, dStone));
  });

  const bayIdx = floor(p.z.sub(FIRST_PIER_Z).div(BAY_SPACING).add(0.5));
  const bayZ = clamp(bayIdx.mul(BAY_SPACING).add(FIRST_PIER_Z), float(FIRST_PIER_Z), float(LAST_PIER_Z));
  const lz = p.z.sub(bayZ);

  If(float(1.44).sub(absX).lessThan(dBest.add(0.02)), () => {
    const pierX = absX.sub(PIER_X);
    const dPier = sdBox3Tsl(vec3(pierX, p.y.add(0.42), lz), vec3(0.27, 1.44, 0.27));
    const dCap = sdBox3Tsl(vec3(pierX, p.y.sub(0.92), lz), vec3(0.38, 0.11, 0.38));
    const midIdx = floor(p.z.sub(FIRST_MID_Z).div(BAY_SPACING).add(0.5));
    const midBayZ = clamp(midIdx.mul(BAY_SPACING).add(FIRST_MID_Z), float(FIRST_MID_Z), float(LAST_MID_Z));
    const sideArchR = length(vec2(p.z.sub(midBayZ), max(float(0.0), p.y.sub(0.78))));
    const dSideBeam = sdBox3Tsl(vec3(pierX, p.y.sub(1.28), p.z.sub(11.4)), vec3(0.24, 0.44, 10.7));
    const dSideArcade = max(dSideBeam, sideArchR.sub(1.12).negate());
    dStone.assign(min(dStone, min(dPier, min(dCap, dSideArcade))));
    dBest.assign(min(dBest, dStone));
  });

  If(float(0.32).sub(p.y).lessThan(dBest.add(0.02)), () => {
    const archR = length(vec2(p.x, p.y.sub(VAULT_CENTER_Y)));
    const dRib = max(max(abs(archR.sub(2.38)).sub(0.16), abs(lz).sub(0.21)), float(0.38).sub(p.y));
    const dSpine = sdBox3Tsl(vec3(p.x, p.y.sub(2.98), p.z.sub(11.4)), vec3(0.115, 0.095, 11.4));
    dStone.assign(min(dStone, min(dRib, dSpine)));
    dBest.assign(min(dBest, dStone));
  });

  If(float(21.2).sub(p.z).lessThan(dBest.add(0.02)), () => {
    const dBackRaw = float(APSE_Z).sub(p.z);
    const dApseVoid = length(vec3(p.x, max(float(0.0), p.y.sub(VAULT_CENTER_Y)), p.z.sub(APSE_Z))).sub(APSE_R);
    const dOcVoid = max(length(vec2(p.x, p.y.sub(OCULUS_Y))).sub(OCULUS_R), abs(p.z.sub(OCULUS_Z)).sub(0.32));
    const dApse = max(dBackRaw, min(dApseVoid, dOcVoid).negate());
    const dAltar = sdBox3Tsl(vec3(p.x, p.y.add(1.18), p.z.sub(23.56)), vec3(0.68, 0.58, 0.52));
    dStone.assign(min(dStone, min(dApse, dAltar)));
    dBest.assign(min(dBest, dStone));
  });

  const c1 = evalCoarseLampTsl(p, float(LAMP1_X), float(LAMP1_Z), float(LAMP1_LEN), th.x, dBest.add(0.02));
  dGlass.assign(min(dGlass, c1.x));
  dMetal.assign(min(dMetal, c1.y));
  dFinial.assign(min(dFinial, c1.z));
  dBest.assign(min(dBest, min(c1.x, min(c1.y, c1.z))));

  const c2 = evalCoarseLampTsl(p, float(LAMP2_X), float(LAMP2_Z), float(LAMP2_LEN), th.y, dBest.add(0.02));
  dGlass.assign(min(dGlass, c2.x));
  dMetal.assign(min(dMetal, c2.y));
  dFinial.assign(min(dFinial, c2.z));
  dBest.assign(min(dBest, min(c2.x, min(c2.y, c2.z))));

  const c3 = evalCoarseLampTsl(p, float(LAMP3_X), float(LAMP3_Z), float(LAMP3_LEN), th.z, dBest.add(0.02));
  dGlass.assign(min(dGlass, c3.x));
  dMetal.assign(min(dMetal, c3.y));
  dFinial.assign(min(dFinial, c3.z));
  dBest.assign(min(dBest, min(c3.x, min(c3.y, c3.z))));

  return vec4(dBest, dGlass, dMetal, dFinial);
});

const southCisternCoarseSdf = Fn(([p_in, thVec_in]: [TslNode, TslNode]) => {
  return southCisternCoarseParts(p_in, thVec_in).x;
});

/** 3-tap adaptive forward-difference SDF normal reusing already-evaluated `d0` at `pHit` (-25% normal cost!). */
const southCisternNormalFast = Fn(([p_in, thVec_in, d0_in, eps_in]: [TslNode, TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const d0 = float(d0_in);
  const e = float(eps_in);
  const gx = southCisternSolidSdf(p.add(vec3(e, 0.0, 0.0)), thVec_in).sub(d0);
  const gy = southCisternSolidSdf(p.add(vec3(0.0, e, 0.0)), thVec_in).sub(d0);
  const gz = southCisternSolidSdf(p.add(vec3(0.0, 0.0, e)), thVec_in).sub(d0);
  return normalize(vec3(gx, gy, gz));
});

/** Lean 3-tap forward-difference normal on coarse SDF for reflected surfaces. */
const southCisternCoarseNormal = Fn(([p_in, thVec_in, d0_in, eps_in]: [TslNode, TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const d0 = float(d0_in);
  const e = float(eps_in);
  const gx = southCisternCoarseSdf(p.add(vec3(e, 0.0, 0.0)), thVec_in).sub(d0);
  const gy = southCisternCoarseSdf(p.add(vec3(0.0, e, 0.0)), thVec_in).sub(d0);
  const gz = southCisternCoarseSdf(p.add(vec3(0.0, 0.0, e)), thVec_in).sub(d0);
  return normalize(vec3(gx, gy, gz));
});

// ---------------------------------------------------------------------------
// Public Material Factory for South (-Z) Imperial Jade Sanctuary & Cistern
// ---------------------------------------------------------------------------

export function createSouthPortalMaterial(
  helpers: SouthPortalSharedHelpers
): THREE.MeshBasicNodeMaterial {
  const {
    uCamLocal,
    uTime,
    uHoverSouth,
    uPointerSouth,
    buildPortalLocalRayNodes,
    mineralToothFbm,
  } = helpers;

  // Strictly natural pigments from MINERAL_PALETTE (zero synthetic neons)
  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cMoss = vec3(...MINERAL_PALETTE.mossUmbrous.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);

  /**
   * High-contrast 360° Cistern reflection environment calibrated for hand-forged blackened wrought iron,
   * cool hammered pewter edges, polished verd-antique shafts & wet limestone:
   * - Deep dark wet-slate hollows vs pale chalk-lime vault reflection bands (crisp forged-iron modeling!)
   * - Sharp warm Realgar-Amber lantern filament catchlights along the nave axis
   * - Cool moonlit silver-celadon apse oculus glint (+Z) & doorway daylight bounce (-Z)
   * - Luminous emerald-amber mirror-water bounce from below (-Y)
   */
  const evalSanctuaryEnv = Fn(([reflDir_in, rough_in, pulse_in]: [TslNode, TslNode, TslNode]) => {
    const R = normalize(vec3(reflDir_in));
    const rough = clamp(float(rough_in), float(0.06), float(0.95));
    const pulse = float(pulse_in);

    const ry = R.y;
    const az = safeAtan2(R.z, R.x);

    // Alternating dark blue-slate structural rib troughs & cool misty lime-plaster vault reflections
    const vaultRibBand = sin(ry.mul(10.5).add(cos(az.mul(4.0)).mul(0.8))).mul(0.5).add(0.5);
    const darkCavern = mix(cAzurite.mul(0.09), cMoss.mul(0.06), float(0.45));
    const paleVaultWall = mix(cCeladon.mul(0.36), cBoneCalcite.mul(0.48), smoothstep(float(-0.1), float(0.55), ry));
    const archPattern = mix(darkCavern, paleVaultWall, smoothstep(float(0.32), float(0.82), vaultRibBand));

    // Restrained warm candle-ivory oil-lantern catchlights along nave axis (zero brass/copper wash on forged iron!)
    const lampAlignZ = max(float(0.0), abs(R.z));
    const lz2 = lampAlignZ.mul(lampAlignZ);
    const lz4 = lz2.mul(lz2);
    const lampAzSharp = mix(lz4.mul(lz4), lz2, rough.mul(0.82));
    const dLy = ry.sub(0.08).div(float(0.14).add(rough.mul(0.22)));
    const lanternCatch = mix(cBoneCalcite, cSporeSulfur, float(0.36))
      .mul(lampAzSharp)
      .mul(exp(dLy.mul(dLy).negate()))
      .mul(float(1.65).sub(rough.mul(0.65)))
      .mul(pulse);

    // Cool silver-calcite side-aisle catchlight (sculpts blackened iron filigree ribs with crisp cool-pewter rims!)
    const sideLobe = max(float(0.0), abs(R.x));
    const sx2 = sideLobe.mul(sideLobe);
    const dSy = ry.sub(0.16).div(float(0.18).add(rough.mul(0.24)));
    const sideCatch = mix(cBoneCalcite, mix(cCeladon, cAzurite.mul(1.35), float(0.28)), float(0.38))
      .mul(sx2.mul(sx2))
      .mul(exp(dSy.mul(dSy).negate()))
      .mul(float(2.05).sub(rough.mul(0.65)));

    // Cool overhead misty lime-plaster vault crown reflection (reads as crisp silver-steel glint on forged iron!)
    const crownMask = smoothstep(float(0.62).sub(rough.mul(0.24)), float(0.95), ry);
    const crownGlint = mix(cBoneCalcite.mul(0.76), cCeladon.mul(0.72), float(0.42))
      .mul(crownMask)
      .mul(float(1.9).sub(rough.mul(0.65)));

    // Portal doorway cool-moonlit studio bounce from behind viewer (-Z)
    const doorDir = max(float(0.0), R.z.negate());
    const d2 = doorDir.mul(doorDir);
    const doorBounce = mix(cBoneCalcite, cCeladon, float(0.3))
      .mul(d2.mul(d2))
      .mul(invSmoothstep(0.08, 0.58, abs(ry)))
      .mul(float(1.85).sub(rough.mul(0.55)));

    // Deep emerald-water & cool celadon nadir shimmer rising onto undersides of bowls, arch ribs & capitals
    const nadirMask = invSmoothstep(-0.92, -0.32, ry);
    const waterUpBounce = mix(cVerdigris.mul(0.46), cCeladon.mul(0.58), lz2.mul(0.55).add(0.18))
      .mul(nadirMask)
      .mul(float(1.15).sub(rough.mul(0.35)))
      .mul(pulse);

    return archPattern
      .add(lanternCatch)
      .add(sideCatch)
      .add(crownGlint)
      .add(doorBounce)
      .add(waterUpBounce);
  });

  /**
   * Shared analytical water caustic field projected both downward onto submerged masonry
   * AND softly upward onto wet jade piers, arch soffits & vault crown!
   * Zero synthetic Voronoi polka-dots; uses dual irrational-angle interference caustics.
   */
  const evalCisternCaustic = Fn(([xz_in, t_in]: [TslNode, TslNode]) => {
    const xz = vec2(xz_in);
    const t = float(t_in);
    const w1 = sin(xz.x.mul(3.9).add(xz.y.mul(2.3)).add(t.mul(1.15)));
    const w2 = cos(xz.x.mul(-2.7).add(xz.y.mul(4.1)).sub(t.mul(0.92)));
    const w3 = sin(xz.x.mul(6.2).sub(xz.y.mul(5.4)).add(t.mul(1.48)));
    const ridgeA = float(1.0).sub(abs(w1.add(w2).mul(0.5)));
    const ridgeB = float(1.0).sub(abs(w2.sub(w3).mul(0.5)));
    const rA2 = ridgeA.mul(ridgeA);
    const rB2 = ridgeB.mul(ridgeB);
    return clamp(rA2.mul(rA2).mul(0.65).add(rB2.mul(rB2).mul(0.5)), float(0.0), float(1.0));
  });

  /**
   * Shared analytical point-light evaluation for the 3 swinging sanctuary lamps,
   * including exact analytical side-aisle jade pier & arcade spandrel occlusion across `|x| = 1.88`.
   */
  const evalSanctuaryLampLight = Fn(
    ([
      pHit_in,
      n_in,
      v_in,
      rough_in,
      f0_in,
      isMetal_in,
      isFinial_in,
      lPos_in,
      intensity_in,
      doGgx_in,
    ]: [TslNode, TslNode, TslNode, TslNode, TslNode, TslNode, TslNode, TslNode, TslNode, TslNode]) => {
      const pHit = vec3(pHit_in);
      const n = vec3(n_in);
      const V = vec3(v_in);
      const rough = float(rough_in);
      const f0 = vec3(f0_in);
      const isMetal = float(isMetal_in);
      const isFinial = float(isFinial_in);
      const lp = vec3(lPos_in);
      const intensity = float(intensity_in);

      const toL = lp.sub(pHit);
      const dSq = max(float(0.09), dot(toL, toL));
      const lDir = normalize(toL);

      // Analytical side-aisle pier & spandrel shadow occlusion strictly guarded to side-aisle pixels (|x| > 1.94)!
      // Skips 100% of occlusion math across the entire central nave, piers, vaults, quay, apse & lamps!
      const pierShadow = float(1.0).toVar();
      If(abs(pHit.x).greaterThan(1.94), () => {
        const sideSign = pHit.x.lessThan(0.0).select(float(-1.0), float(1.0));
        const pierPlaneX = sideSign.mul(PIER_X);
        const dxRay = pHit.x.sub(lp.x);
        const safeDx = dxRay.add(dxRay.lessThan(0.0).select(float(-1e-4), float(1e-4)));
        const sCross = pierPlaneX.sub(lp.x).div(safeDx);
        If(sCross.greaterThan(0.04).and(sCross.lessThan(0.98)), () => {
          const zCross = mix(lp.z, pHit.z, sCross);
          const yCross = mix(lp.y, pHit.y, sCross);

          const bayIdxS = floor(zCross.sub(FIRST_PIER_Z).div(BAY_SPACING).add(0.5));
          const bayZS = clamp(bayIdxS.mul(BAY_SPACING).add(FIRST_PIER_Z), float(FIRST_PIER_Z), float(LAST_PIER_Z));
          const dzPier = abs(zCross.sub(bayZS));
          const inPierBand = invSmoothstep(0.24, 0.39, dzPier).mul(invSmoothstep(0.92, 1.08, yCross));

          const midIdxS = floor(zCross.sub(FIRST_MID_Z).div(BAY_SPACING).add(0.5));
          const midZS = clamp(midIdxS.mul(BAY_SPACING).add(FIRST_MID_Z), float(FIRST_MID_Z), float(LAST_MID_Z));
          const archR2 = length(vec2(zCross.sub(midZS), max(float(0.0), yCross.sub(0.78))));
          const inSpandrel = smoothstep(float(1.04), float(1.22), archR2).mul(
            smoothstep(float(0.78), float(0.98), yCross)
          );
          pierShadow.assign(float(1.0).sub(max(inPierBand, inSpandrel.mul(0.85)).mul(0.84)));
        });
      });

      const atten = intensity.div(float(0.26).add(dSq.mul(0.175))).mul(pierShadow);
      const rawNdotL = dot(n, lDir);
      // Soft mineral subsurface wrap on translucent nephrite jade vs sharp cosine on bronze
      const nDotL = mix(max(float(0.0), rawNdotL.add(0.18).div(1.18)), max(float(0.0), rawNdotL), isMetal);

      // Subsurface translucency rim through thin carved jade colonnettes, ribs & pendant finials
      // (calibrated so the 0.46m-close teardrop finial glows deep backlit Imperial Emerald instead of mint white!)
      const backDot = clamp(dot(lDir.negate(), V.negate()).mul(0.5).add(0.5), float(0.0), float(1.0));
      const back2 = backDot.mul(backDot);
      const sss = back2
        .mul(backDot)
        .mul(float(0.14).add(isFinial.mul(0.14)))
        .mul(float(1.0).sub(isMetal))
        .mul(atten);

      const specOut = vec3(0.0).toVar();
      If(float(doGgx_in).greaterThan(0.5), () => {
        specOut.assign(evalGgxSpec(n, V, lDir, rough, f0).mul(atten));
      });

      return vec4(nDotL.mul(atten), specOut.x, specOut.y, sss);
    }
  );

  /**
   * Primary high-craft shading of Imperial Jade stonework, antique cloisonné-bronze hardware,
   * hand-blown optic-ribbed amber lantern glass & pierced sanctuary oculus.
   */
  const shadeSouthPrimary = Fn(
    ([
      pHit_in,
      rayD_in,
      distVal_in,
      thVec_in,
      l1_in,
      l2_in,
      l3_in,
      pulse_in,
      hoverW_in,
      t_in,
    ]: [
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
    ]) => {
      const pHit = vec3(pHit_in);
      const rayD = vec3(rayD_in);
      const V = rayD.negate();
      const distVal = float(distVal_in);
      const thVec = vec3(thVec_in);
      const l1 = vec3(l1_in);
      const l2 = vec3(l2_in);
      const l3 = vec3(l3_in);
      const pulse = float(pulse_in);
      const hoverW = float(hoverW_in);
      const t = float(t_in);

      const parts = southCisternParts(pHit, thVec);
      const dGlass = parts.y;
      const dMetal = parts.z;
      const dFinial = parts.w;

      const isLanternGlass = invSmoothstep(0.005, 0.015, dGlass).mul(
        dGlass.lessThan(min(dMetal, dFinial).add(0.003)).select(float(1.0), float(0.0))
      );
      const isGoldMetal = invSmoothstep(0.005, 0.015, dMetal)
        .mul(dMetal.lessThan(dFinial.add(0.003)).select(float(1.0), float(0.0)))
        .mul(float(1.0).sub(isLanternGlass));
      const isJadeFinial = invSmoothstep(0.005, 0.015, dFinial).mul(
        float(1.0).sub(max(isLanternGlass, isGoldMetal))
      );

      // Lean 3-tap forward-difference SDF normal reusing already-evaluated `parts.x` (zero VGPR bloat!)
      const normEps = max(float(0.0014), distVal.mul(0.00068));
      const nGeom = southCisternNormalFast(pHit, thVec, parts.x, normEps);

      // ---------------------------------------------------------------------
      // Distinct 5-Material Architectural Classification (ZERO uniform green-stone soup, ZERO yellow brass!)
      //   1. Pale Carved Proconnesian / Bone-Calcite Limestone: quay, bollards, pier plinths, lotus capitals, apse arch & altar
      //   2. Smooth Polished Verd-Antique Emerald Serpentine: clustered monolithic column shafts
      //   3. Pale Damp Chalk-Lime Vault Plaster: curved barrel-vault ceiling bays (catches warm water caustics!)
      //   4. Dark Honed Charcoal-Slate & Wet Umber Masonry: vault ribs, crown spine, side-aisle arches, outer cistern walls & apse conch
      //   5. Hand-Forged Blackened Wrought Iron + Pewter Highlights + Verdigris Patina: lanterns, tie-rods, collars, mooring rings & rose wheel
      // ---------------------------------------------------------------------
      const absXHit = abs(pHit.x);
      const vaultRadHit = length(vec2(pHit.x, max(float(0.0), pHit.y.sub(VAULT_CENTER_Y))));
      const apseRadHit = length(vec2(pHit.x, max(float(0.0), pHit.y.sub(VAULT_CENTER_Y))));

      // 1. Pale Carved Limestone zones
      const isQuayZone = invSmoothstep(0.95, 1.06, pHit.z).mul(invSmoothstep(-1.12, -1.02, pHit.y));
      const inPierColX = smoothstep(float(1.42), float(1.5), absXHit).mul(invSmoothstep(2.26, 2.34, absXHit));
      const inNaveZ = smoothstep(float(1.15), float(1.28), pHit.z).mul(invSmoothstep(22.1, 22.35, pHit.z));
      const isPierBaseLimestone = inPierColX.mul(inNaveZ).mul(invSmoothstep(-1.33, -1.27, pHit.y));
      const isPierCapLimestone = inPierColX
        .mul(inNaveZ)
        .mul(smoothstep(float(0.72), float(0.76), pHit.y))
        .mul(invSmoothstep(1.03, 1.08, pHit.y));
      const isAltarLimestone = smoothstep(float(22.62), float(22.74), pHit.z)
        .mul(invSmoothstep(0.94, 1.02, absXHit))
        .mul(invSmoothstep(-0.54, -0.48, pHit.y));
      const isApseArchLimestone = smoothstep(float(22.82), float(22.88), pHit.z)
        .mul(invSmoothstep(23.06, 23.14, pHit.z))
        .mul(smoothstep(float(1.51), float(1.55), apseRadHit))
        .mul(invSmoothstep(1.75, 1.8, apseRadHit));
      const isLimestone = clamp(
        max(
          isQuayZone,
          max(isPierBaseLimestone, max(isPierCapLimestone, max(isAltarLimestone, isApseArchLimestone)))
        ),
        float(0.0),
        float(1.0)
      );

      // 2. Smooth Polished Verd-Antique Emerald Column Shafts (between limestone base and limestone capital!)
      const isVerdColumn = inPierColX
        .mul(inNaveZ)
        .mul(smoothstep(float(-1.33), float(-1.27), pHit.y))
        .mul(invSmoothstep(0.72, 0.76, pHit.y))
        .mul(float(1.0).sub(isLimestone));

      // 3. Pale Damp Lime-Plaster Vault Ceiling Webs (strictly the smooth curved intrados between dark stone ribs!)
      const isVaultPlaster = smoothstep(float(2.555), float(2.59), vaultRadHit)
        .mul(smoothstep(float(0.72), float(0.94), pHit.y))
        .mul(invSmoothstep(22.45, 22.68, pHit.z))
        .mul(float(1.0).sub(isLimestone));

      // 4. Dark Honed Charcoal-Slate Structural Ribs, Side Spandrels & Wet Recessed Outer Cistern Walls
      const isOuterWetWall = smoothstep(float(2.38), float(2.46), absXHit).mul(invSmoothstep(0.82, 0.96, pHit.y));
      const isDarkSlate = clamp(
        float(1.0).sub(max(isLimestone, max(isVerdColumn, isVaultPlaster))),
        float(0.0),
        float(1.0)
      );

      // Dressed stonework ashlar courses strictly on dark slate outer walls, spandrels & apse (zero mortar on polished columns or smooth plaster!)
      const alongWallCoord = abs(nGeom.z).greaterThan(abs(nGeom.x)).select(pHit.x, pHit.z);
      const blockU = alongWallCoord.mul(1.18).add(1024.0);
      const blockV = pHit.y.mul(2.05).add(1024.0);
      const rowIdx = floor(blockV);
      const rowShift = fract(rowIdx.mul(0.5).add(1024.0));
      const blockUShifted = blockU.add(rowShift);
      const colIdx = floor(blockUShifted);
      const uBlk = fract(blockUShifted);
      const vBlk = fract(blockV);

      const mortarEdgeX = smoothstep(float(0.472), float(0.496), abs(uBlk.sub(0.5)));
      const mortarEdgeY = smoothstep(float(0.466), float(0.495), abs(vBlk.sub(0.5)));
      const isQuayDeck = smoothstep(float(0.75), float(0.95), nGeom.y)
        .mul(invSmoothstep(0.68, 0.78, pHit.z))
        .mul(invSmoothstep(-1.755, -1.725, pHit.y));
      const isFlatAshlar = isDarkSlate
        .mul(float(1.0).sub(max(isJadeFinial, max(isGoldMetal, isLanternGlass))))
        .mul(float(1.0).sub(smoothstep(float(0.68), float(0.92), abs(nGeom.y)).mul(0.65)));
      const mortar = max(mortarEdgeX, mortarEdgeY).mul(isFlatAshlar);

      // Per-block deterministic mineral hash so stone variation breaks cleanly across mortar joints!
      const blockVar = fract(abs(sin(colIdx.mul(19.19).add(rowIdx.mul(73.17))).mul(43758.5453)));
      const blockShiftVec = vec3(blockVar.mul(3.7), blockVar.mul(2.3), blockVar.mul(4.1)).mul(isFlatAshlar);

      // Single-FBM mineral clouding with fast analytical trig domain-warp (-67% 3D FBM hash ALU!)
      const jadeCloud = float(0.5).toVar();
      If(isGoldMetal.lessThan(0.95).and(isLanternGlass.lessThan(0.95)), () => {
        const pBlock = pHit.add(blockShiftVec);
        const wA = sin(dot(pBlock, vec3(1.73, 1.29, 1.51)));
        const wB = cos(dot(pBlock, vec3(-1.31, 1.87, 1.19)));
        const wC = sin(dot(pBlock, vec3(1.41, -1.53, 1.97)));
        jadeCloud.assign(
          mineralToothFbm(pBlock.add(vec3(wA.mul(0.52), wB.mul(0.42), wC.mul(0.48))), float(2.8))
        );
      });

      // Irrational-angle analytical 3D micro-grain (crisp micro-normals, hammered iron tooth & plaster pore!)
      const mg1 = sin(dot(pHit, vec3(18.73, 14.29, 16.41)).add(jadeCloud.mul(3.1)));
      const mg2 = cos(dot(pHit, vec3(-15.17, 20.83, 13.67)).sub(jadeCloud.mul(2.6)));
      const mg3 = sin(dot(pHit, vec3(12.41, -17.93, 22.19)).add(jadeCloud.mul(2.2)));
      const microField = clamp(
        mg1.mul(0.36).add(mg2.mul(0.34)).add(mg3.mul(0.3)).mul(0.5).add(0.5),
        float(0.0),
        float(1.0)
      );

      // Delicate monotonic hairline mineral veins (for polished verd-antique columns & honed limestone!)
      const pMineral = pHit.add(blockShiftVec);
      const fissureGate = smoothstep(float(0.54), float(0.86), jadeCloud);
      const fissurePhase = pMineral.y
        .mul(2.8)
        .add(pMineral.x.mul(2.1))
        .sub(pMineral.z.mul(1.6))
        .add(jadeCloud.mul(1.45));
      const sinFis = abs(sin(fissurePhase));
      const hairlineVein = exp(sinFis.mul(sinFis).mul(-95.0)).mul(fissureGate);

      // Material A: Cool Weathered Proconnesian Silver-Limestone (quay, plinths, capitals, apse arch & altar — ZERO peach/orange!)
      const limestoneBase = mix(
        mix(cCeladon.mul(0.58), cAzurite.mul(0.46), float(0.24)),
        mix(cBoneCalcite.mul(0.86), cCeladon.mul(0.76), float(0.16)),
        smoothstep(float(0.18), float(0.84), jadeCloud.mul(0.72).add(microField.mul(0.28)))
      );
      const limestoneStone = mix(
        limestoneBase,
        mix(cAzurite.mul(0.36), cCeladon.mul(0.54), float(0.48)),
        hairlineVein.mul(0.28)
      );

      // Material B: Smooth Polished Verd-Antique Emerald Serpentine (monolithic clustered column shafts!)
      const verdDeep = mix(cMoss.mul(0.24), mix(cVerdigris.mul(0.52), cAzurite.mul(0.38), float(0.28)), float(0.64));
      const verdRich = mix(cVerdigris.mul(0.86), cCeladon.mul(0.74), jadeCloud.mul(0.64));
      const verdColumnStone = mix(
        mix(verdDeep, verdRich, smoothstep(float(0.22), float(0.84), jadeCloud)),
        mix(cBoneCalcite.mul(0.84), cCeladon.mul(0.96), float(0.52)),
        hairlineVein.mul(0.38)
      );

      // Material C: Cool Misty Dove-Lime Groin-Vault Ceiling Plaster (neutral silver-celadon plaster catching dancing water caustics!)
      const springDamp = invSmoothstep(0.82, 1.85, pHit.y);
      const plasterDry = mix(cCeladon.mul(0.54), cBoneCalcite.mul(0.7), jadeCloud.mul(0.65).add(microField.mul(0.25)));
      const plasterDamp = mix(cVerdigris.mul(0.4), cCeladon.mul(0.48), jadeCloud.mul(0.5));
      const vaultPlasterAlbedo = mix(plasterDry, plasterDamp, springDamp.mul(0.5).add(jadeCloud.mul(0.16)));

      // Material D: Cool Wet Charcoal-Blue Slate Ribs & Recessed Dark Slate Outer Cistern Walls!
      const slateDeep = mix(cAzurite.mul(0.14), cMoss.mul(0.11), float(0.38));
      const slateMid = mix(
        mix(cAzurite.mul(0.24), cCeladon.mul(0.2), blockVar.mul(0.45).add(0.28)),
        cVerdigris.mul(0.22),
        isOuterWetWall.mul(0.36)
      );
      const darkSlateBody = mix(slateDeep, slateMid, smoothstep(float(0.2), float(0.84), jadeCloud));
      const distDamp = exp(distVal.mul(-0.085));
      const darkSlateStone = mix(darkSlateBody, cAzurite.mul(0.08), mortar.mul(0.76).mul(distDamp));

      // Combine the 4 distinct architectural stonework materials cleanly
      const archStone = darkSlateStone
        .mul(isDarkSlate)
        .add(vaultPlasterAlbedo.mul(isVaultPlaster))
        .add(verdColumnStone.mul(isVerdColumn))
        .add(limestoneStone.mul(isLimestone));

      // Foreground limestone quay recessed border, carved rainwater drainage runnel & dark forged-iron threshold strip
      const quayInlayFrame = max(
        invSmoothstep(0.008, 0.022, abs(absXHit.sub(0.92))).mul(invSmoothstep(0.24, 0.62, abs(pHit.z.sub(0.42)))),
        invSmoothstep(0.008, 0.022, abs(abs(pHit.z.sub(0.42)).sub(0.17))).mul(invSmoothstep(0.92, 0.96, absXHit))
      ).mul(isQuayDeck);
      const quayRunnel = invSmoothstep(0.008, 0.022, abs(pHit.z.sub(0.52)))
        .mul(invSmoothstep(0.84, 0.9, absXHit))
        .mul(isQuayDeck);
      const quayInnerPanel = invSmoothstep(0.92, 0.96, absXHit)
        .mul(invSmoothstep(0.17, 0.21, abs(pHit.z.sub(0.42))))
        .mul(isQuayDeck);

      // Physical cistern waterline weathering: dark glossy capillary wet band + faint mineral salt tide-line
      const capillaryWet = invSmoothstep(-1.76, -1.36, pHit.y);
      const dampRise = invSmoothstep(-1.76, -0.95, pHit.y);
      const tideLine = bellTsl(pHit.y.sub(-1.58).div(0.032))
        .mul(smoothstep(float(0.32), float(0.8), microField))
        .mul(float(1.0).sub(smoothstep(float(0.75), float(0.95), abs(nGeom.y))));

      const withQuayPanel = mix(archStone, archStone.mul(0.84), quayInnerPanel.mul(0.26).add(quayRunnel.mul(0.45)));
      const withTide = mix(withQuayPanel, mix(cBoneCalcite.mul(0.76), cCeladon.mul(0.72), float(0.45)), tideLine.mul(0.26));
      const wetStone = withTide.mul(float(1.0).sub(capillaryWet.mul(0.34)));

      // Deep jewel-like Burmese Imperial-Jadeite teardrop pendant finial (rich translucent emerald core + celadon rim!)
      const ndotvPre = clamp(dot(nGeom, V), float(0.0), float(1.0));
      const finRim = float(1.0).sub(ndotvPre);
      const finialJade = mix(
        mix(cMoss.mul(0.2), cVerdigris.mul(0.56), float(0.65)),
        mix(cVerdigris.mul(0.92), cCeladon.mul(0.96), float(0.45)),
        clamp(finRim.mul(finRim).mul(0.9).add(hairlineVein.mul(0.2)), float(0.0), float(1.0))
      );
      const dielectricAlbedo = mix(wetStone, finialJade, isJadeFinial);

      // Merge inlaid quay iron pinstripe into blackened wrought-iron conductor mask (computed BEFORE AO taps to free VGPRs!)
      const isAnyIron = clamp(max(isGoldMetal, quayInlayFrame), float(0.0), float(1.0));

      // Crisp micro-normals & stone roughness computed BEFORE 3-tap AO so 11 live scalar temps die before SDF calls!
      const grooveBump = vec3(
        float(0.0),
        sin(vBlk.mul(TWO_PI)).mul(mortarEdgeY).mul(0.18),
        float(0.0)
      ).mul(isFlatAshlar).mul(distDamp);
      const hammeredPeen = sin(pHit.y.mul(96.0).add(microField.mul(4.5))).mul(0.014);
      const ironMicro = vec3(mg1.mul(0.012), hammeredPeen, mg3.mul(0.012)).mul(isAnyIron).mul(distDamp);
      const stoneMicroAmp = mix(
        mix(float(0.026), float(0.009), isVerdColumn),
        float(0.016),
        isLimestone
      )
        .mul(float(1.0).sub(dampRise.mul(0.45)))
        .mul(distDamp);
      const microAmp = mix(stoneMicroAmp, float(0.014).mul(distDamp), isAnyIron);
      const microGrad = vec3(mg1, mg2, mg3);
      const tanMicro = microGrad.sub(nGeom.mul(dot(microGrad, nGeom)));
      const nMicro = normalize(nGeom.sub(tanMicro.mul(microAmp)));
      const n = normalize(
        mix(nMicro.add(grooveBump).add(ironMicro), nGeom, isLanternGlass)
      );

      const baseStoneRough = mix(
        mix(float(0.46), float(0.56), isVaultPlaster),
        mix(float(0.38), float(0.15), isVerdColumn),
        max(isLimestone, isVerdColumn)
      );
      const stoneRough = clamp(
        mix(baseStoneRough, float(0.115), capillaryWet)
          .add(microField.sub(0.5).mul(0.06))
          .add(mortar.mul(0.28)),
        float(0.095),
        float(0.72)
      );
      const dielEnvWeight = mix(
        float(0.22)
          .add(isVerdColumn.mul(0.44))
          .add(capillaryWet.mul(0.56))
          .mul(float(1.0).sub(mortar.mul(0.85))),
        float(0.52),
        isJadeFinial
      );

      // Hybrid 3-tap SDF crevice AO (fine tap 0.03 full SDF + 2 outer taps lean coarse SDF!)
      const aoTap1 = clamp(
        southCisternSolidSdf(pHit.add(nGeom.mul(0.03)), thVec).div(0.03),
        float(0.0),
        float(1.0)
      );
      const aoTap2 = clamp(
        southCisternCoarseSdf(pHit.add(nGeom.mul(0.14)), thVec).div(0.14),
        float(0.0),
        float(1.0)
      );
      const aoTap3 = clamp(
        southCisternCoarseSdf(pHit.add(nGeom.mul(0.46)), thVec).div(0.46),
        float(0.0),
        float(1.0)
      );
      const ao = clamp(aoTap1.mul(0.32).add(aoTap2.mul(0.38)).add(aoTap3.mul(0.3)), float(0.18), float(1.0));
      const crevicePatina = invSmoothstep(0.18, 0.78, aoTap1);

      // True Charcoal-Blackened Hand-Forged Wrought Iron + Cool Gunmetal-Pewter Edge Catch + Subtle Verdigris Patina (ZERO bronze/copper!)
      const ironCrestMask = smoothstep(float(0.44), float(0.88), aoTap1);
      const ironPewterF0 = mix(cBoneCalcite.mul(0.36), cAzurite.mul(0.56), float(0.36)); // cool hammered gunmetal-pewter edge catch
      const ironBodyF0 = vec3(0.075, 0.088, 0.104); // deep blackened forged iron body
      const ironVerdigrisPatina = mix(cAzurite.mul(0.16), cVerdigris.mul(0.36), float(0.55)); // cool oxidized damp cistern patina
      const ironF0 = mix(
        mix(ironBodyF0, ironPewterF0, ironCrestMask.mul(0.54)),
        ironVerdigrisPatina,
        crevicePatina.mul(0.42)
      );

      const dielF0 = mix(mix(vec3(0.036), vec3(0.064), isVerdColumn), vec3(0.074), capillaryWet);
      const f0 = mix(dielF0, ironF0, isAnyIron);

      const distantMetalSoften = smoothstep(float(16.0), float(23.0), pHit.z).mul(0.12);
      const metalRough = clamp(
        float(0.28)
          .add(microField.mul(0.09))
          .sub(ironCrestMask.mul(0.07))
          .add(distantMetalSoften)
          .add(crevicePatina.mul(0.16)),
        float(0.18),
        float(0.54)
      );
      const rough = mix(mix(stoneRough, float(0.14), isJadeFinial), metalRough, isAnyIron);

      // ---------------------------------------------------------------------
      // Multi-Source Sanctuary Lighting: Cool Moonlit Subterranean Vault + Restrained Candle-Ivory Oil Lanterns!
      // (Zero orange-gold flood: preserves cool pale silver-limestone, dove-lime plaster & charcoal-iron fidelity!)
      // ---------------------------------------------------------------------
      const warmLanternCol = mix(cBoneCalcite, mix(cSporeSulfur, cRealgarAmber, float(0.34)), float(0.42));
      const warmSpecCol = mix(cBoneCalcite, cSporeSulfur, float(0.2));

      // Compute full GGX for Lamp 1 (hero) + nearest of Lamp 2/3 to keep ALU tight
      const dToL2Sq = dot(pHit.sub(l2), pHit.sub(l2));
      const dToL3Sq = dot(pHit.sub(l3), pHit.sub(l3));
      const doGgxL2 = dToL2Sq.lessThan(dToL3Sq).select(float(1.0), float(0.0));
      const doGgxL3 = float(1.0).sub(doGgxL2);

      const lt1 = evalSanctuaryLampLight(pHit, n, V, rough, f0, isAnyIron, isJadeFinial, l1, float(2.05).mul(pulse), float(1.0));
      const lt2 = evalSanctuaryLampLight(pHit, n, V, rough, f0, isAnyIron, isJadeFinial, l2, float(1.65), doGgxL2);
      const lt3 = evalSanctuaryLampLight(pHit, n, V, rough, f0, isAnyIron, isJadeFinial, l3, float(1.42), doGgxL3);

      const totalLampDiff = lt1.x.add(lt2.x).add(lt3.x);
      const totalLampSss = lt1.w.add(lt2.w).add(lt3.w);
      const specScalar1 = lt1.y;
      const specScalar2 = lt2.y.add(lt3.y);
      const directLampSpec = f0
        .div(max(vec3(0.04), vec3(f0.x)))
        .mul(specScalar1.add(specScalar2))
        .mul(warmSpecCol);

      // High pierced blackened-iron sanctuary rose oculus pouring COOL MOONLIT SILVER-CELADON light onto the limestone altar!
      const oculusCenter = vec3(float(0.0), float(OCULUS_Y), float(24.58));
      const ocRad = length(vec2(pHit.x, pHit.y.sub(OCULUS_Y)));
      const isSanctuaryOculus = smoothstep(float(24.48), float(24.6), pHit.z)
        .mul(invSmoothstep(0.32, 0.4, ocRad))
        .mul(float(1.0).sub(max(isLanternGlass, isGoldMetal)));
      const toOculus = oculusCenter.sub(pHit);
      const ocDistSq = max(float(0.25), dot(toOculus, toOculus));
      const ocDir = normalize(toOculus);
      const inApseZone = smoothstep(float(19.6), float(22.3), pHit.z);
      const ocAtten = inApseZone.mul(3.15).div(float(0.42).add(ocDistSq.mul(0.24)));
      const ocDiff = max(float(0.0), dot(n, ocDir)).mul(ocAtten);
      const sanctuaryMoonCol = mix(cBoneCalcite, mix(cCeladon.mul(1.18), cAzurite.mul(1.55), float(0.34)), float(0.5));

      // Subtle twin altar brazier warm candle glow right over the pale limestone altar mensa
      const brazPos = vec3(pHit.x.lessThan(0.0).select(float(-0.43), float(0.43)), float(-0.295), float(23.58));
      const toBraz = brazPos.sub(pHit);
      const brazDSq = max(float(0.04), dot(toBraz, toBraz));
      const brazGlow = inApseZone
        .mul(0.72)
        .mul(pulse)
        .div(float(0.16).add(brazDSq.mul(1.7)))
        .mul(max(float(0.0), dot(n, normalize(toBraz)).mul(0.75).add(0.25)));

      // Cool moonlit mineral daylight entering from the front arched portal threshold (z = 0)
      const doorPos = vec3(float(0.0), float(0.15), float(-0.85));
      const toDoor = doorPos.sub(pHit);
      const doorDist = max(float(0.6), length(toDoor));
      const doorDir = toDoor.div(doorDist);
      const doorAtten = exp(max(float(0.0), pHit.z).mul(-0.24)).div(
        float(0.56).add(doorDist.mul(doorDist).mul(0.12))
      );
      const doorCol = mix(cBoneCalcite, mix(cCeladon, cAzurite.mul(1.25), float(0.3)), float(0.42)).mul(1.28).mul(doorAtten);
      const doorDiff = doorCol.mul(clamp(dot(n, doorDir).mul(0.72).add(0.28), float(0.0), float(1.0))).mul(ao);

      // Signature Cistern Optical Nuance: Vivid Cool Emerald-Silver Water Caustics dancing upward onto
      // dove-lime vault plaster bays, pale limestone capitals & polished verd-antique serpentine shafts!
      const causticUp = evalCisternCaustic(
        vec2(pHit.x.mul(0.96), pHit.z.mul(0.96).add(pHit.y.mul(0.32))),
        t
      );
      const upwardFacing = max(float(0.0), n.y.negate().mul(0.78).add(0.22));
      const waterProx = exp(max(float(0.0), pHit.y.sub(WATER_Y)).mul(-0.26));
      const lampCausticProx = float(1.0)
        .div(float(0.75).add(dot(vec2(pHit.x.sub(l1.x), pHit.z.sub(l1.z)), vec2(pHit.x.sub(l1.x), pHit.z.sub(l1.z))).mul(0.08)))
        .add(
          float(0.8).div(
            float(0.9).add(dot(vec2(pHit.x.sub(l2.x), pHit.z.sub(l2.z)), vec2(pHit.x.sub(l2.x), pHit.z.sub(l2.z))).mul(0.07))
          )
        );
      const vaultCausticBounce = mix(cCeladon.mul(1.18), cBoneCalcite.mul(1.12), float(0.36))
        .mul(causticUp)
        .mul(upwardFacing)
        .mul(waterProx.mul(0.55).add(0.45))
        .mul(lampCausticProx)
        .mul(float(0.58).add(isVaultPlaster.mul(0.42)).add(hoverW.mul(0.32)))
        .mul(pulse)
        .mul(ao);

      // Cool subterranean moonlit-slate ambient & deep emerald-celadon water up-bounce
      const coolCisternAmb = mix(cAzurite.mul(0.26), cCeladon.mul(0.34), float(0.48))
        .mul(float(0.72).add(max(float(0.0), n.y).mul(0.34)))
        .mul(ao);
      const waterUpFill = mix(cVerdigris, cCeladon, float(0.62))
        .mul(max(float(0.0), n.y.negate()).mul(0.32))
        .mul(ao);
      const jadeSssGlow = mix(cVerdigris, cCeladon, float(0.45))
        .mul(totalLampSss)
        .mul(max(isVerdColumn.mul(0.65), isJadeFinial));

      // ---------------------------------------------------------------------
      // High-Contrast Sanctuary Reflection Environment (Blackened Wrought Iron PBR + Stone Fresnel)
      // ---------------------------------------------------------------------
      const ndotv = clamp(dot(n, V), float(0.0), float(1.0));
      const omnv = float(1.0).sub(ndotv);
      const omnv2 = omnv.mul(omnv);
      const fresnel5 = omnv2.mul(omnv2).mul(omnv);

      const reflDir = reflect(rayD, n);
      const envCol = evalSanctuaryEnv(reflDir, rough, pulse);
      const specAo = clamp(ao.mul(ao).mul(0.55).add(ao.mul(0.45)), float(0.14), float(1.0));

      const cGrazingPewter = mix(cBoneCalcite.mul(0.78), cAzurite.mul(0.85), float(0.34));
      const envFresnelIron = mix(ironF0, cGrazingPewter, fresnel5.mul(float(1.0).sub(rough.mul(0.45))));
      const ironEnvRefl = envCol.mul(envFresnelIron).mul(specAo).mul(1.02);

      const envFresnelDiel = mix(dielF0, cCeladon.mul(0.62), fresnel5);
      const dielEnvRefl = envCol.mul(envFresnelDiel).mul(dielEnvWeight).mul(specAo);

      // Real conductor PBR on hand-forged blackened wrought iron (dark forged scale + subtle verdigris patina + crisp gunmetal-pewter rim!)
      const totalDiffLight = warmLanternCol
        .mul(totalLampDiff.add(brazGlow))
        .add(sanctuaryMoonCol.mul(ocDiff))
        .add(doorDiff)
        .add(vaultCausticBounce)
        .add(coolCisternAmb)
        .add(waterUpFill);

      const dielLit = dielectricAlbedo.mul(totalDiffLight).add(jadeSssGlow).add(dielEnvRefl);
      const ironPatinaDiff = mix(ironBodyF0, ironVerdigrisPatina, crevicePatina.mul(0.65))
        .mul(totalDiffLight)
        .mul(float(0.09).add(crevicePatina.mul(0.1)));
      const ironLit = ironPatinaDiff.add(ironEnvRefl);

      const surfaceLit = mix(dielLit, ironLit, isAnyIron).add(directLampSpec);

      // Cool moonlit silver-celadon sanctuary rose oculus backlit behind the 8-spoke blackened-iron wheel!
      const oculusGlowCol = mix(
        mix(cCeladon.mul(1.75), cAzurite.mul(2.15), float(0.26)),
        cBoneCalcite.mul(3.15),
        invSmoothstep(0.0, 0.34, ocRad)
      );
      const stoneWithOculus = mix(surfaceLit, oculusGlowCol, isSanctuaryOculus);

      // Hand-blown optic-ribbed frosted alabaster-ivory oil glass with warm honey rim & living wick heart!
      const d1Len = length(pHit.sub(l1));
      const d2Len = length(pHit.sub(l2));
      const d3Len = length(pHit.sub(l3));
      const near12 = d1Len.lessThan(d2Len).select(l1, l2);
      const nearLantern = min(d1Len, d2Len).lessThan(d3Len).select(near12, l3);
      const qNear = pHit.sub(nearLantern);
      const glassPhi = safeAtan2(qNear.z, qNear.x);

      // 16 fine blown-glass optic flutes + soft honey oil reservoir + crisp candle-ivory flame heart
      const opticFlute = sin(glassPhi.mul(16.0)).mul(0.5).add(0.5);
      const oilReservoir = invSmoothstep(-0.22, -0.06, qNear.y);
      const meniscusLine = bellTsl(qNear.y.sub(-0.075).div(0.012));
      const wickSway = sin(t.mul(8.3).add(qNear.y.mul(12.0))).mul(0.008);
      const flameDist = length(vec2(qNear.x.sub(wickSway), qNear.y.sub(0.015).mul(0.68)));
      const flameCore = invSmoothstep(0.0, 0.125, flameDist);
      const edgeThick = omnv.mul(omnv);

      const deepHoneyEdge = mix(
        mix(cRealgarAmber.mul(1.72), cYellowOchre.mul(1.75), float(0.45)),
        mix(cRawUmber.mul(0.55), cRealgarAmber.mul(0.82), float(0.42)),
        clamp(edgeThick.mul(0.54).add(oilReservoir.mul(0.36)), float(0.0), float(0.78))
      );
      const brightWick = mix(mix(cSporeSulfur.mul(3.05), cBoneCalcite.mul(3.1), float(0.45)), cBoneCalcite.mul(4.5), flameCore);
      const blownGlass = mix(
        deepHoneyEdge,
        brightWick,
        clamp(float(0.32).add(flameCore.mul(0.62)).add(opticFlute.mul(0.08)), float(0.0), float(1.0))
      )
        .add(cSporeSulfur.mul(meniscusLine.mul(0.4)))
        .mul(pulse)
        .add(envCol.mul(fresnel5.mul(0.55)));

      const combined = mix(stoneWithOculus, blownGlass, isLanternGlass);

      // Restrained deep slate-emerald atmospheric depth veil preserving sanctuary apse crispness
      const fogT = float(1.0).sub(exp(distVal.mul(-0.028)));
      const fogCol = mix(cAzurite.mul(0.075), cVerdigris.mul(0.068), float(0.45));
      return mix(combined, fogCol, clamp(fogT, float(0.0), float(0.72)));
    }
  );

  /**
   * Lean high-fidelity reflection shader for mirror water (`~35%` ALU of primary, preserving
   * gleaming bronze conductor PBR, blown-amber glass, apse oculus & emerald-jade vaults).
   */
  const shadeSouthReflected = Fn(
    ([pHit_in, rayD_in, distVal_in, thVec_in, l1_in, l2_in, l3_in, pulse_in]: [
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
    ]) => {
      const pHit = vec3(pHit_in);
      const rayD = vec3(rayD_in);
      const V = rayD.negate();
      const distVal = float(distVal_in);
      const thVec = vec3(thVec_in);
      const l1 = vec3(l1_in);
      const l2 = vec3(l2_in);
      const l3 = vec3(l3_in);
      const pulse = float(pulse_in);

      const parts = southCisternCoarseParts(pHit, thVec);
      const isGlass = invSmoothstep(0.008, 0.022, parts.y).mul(
        parts.y.lessThan(min(parts.z, parts.w).add(0.004)).select(float(1.0), float(0.0))
      );
      const isMetal = invSmoothstep(0.008, 0.022, parts.z)
        .mul(parts.z.lessThan(parts.w.add(0.004)).select(float(1.0), float(0.0)))
        .mul(float(1.0).sub(isGlass));
      const isFinialR = invSmoothstep(0.008, 0.022, parts.w).mul(float(1.0).sub(max(isGlass, isMetal)));

      const normEps = max(float(0.003), distVal.mul(0.0012));
      const n = southCisternCoarseNormal(pHit, thVec, parts.x, normEps);

      // Matching 5-material architectural separation in mirror water (0 FBM hashes!)
      const absXR = abs(pHit.x);
      const vaultRadR = length(vec2(pHit.x, max(float(0.0), pHit.y.sub(VAULT_CENTER_Y))));
      const inPierR = smoothstep(float(1.42), float(1.52), absXR)
        .mul(invSmoothstep(2.24, 2.34, absXR))
        .mul(smoothstep(float(1.15), float(1.3), pHit.z))
        .mul(invSmoothstep(22.1, 22.35, pHit.z));
      const isLimestoneR = max(
        inPierR.mul(max(invSmoothstep(-1.32, -1.25, pHit.y), smoothstep(float(0.72), float(0.76), pHit.y).mul(invSmoothstep(1.03, 1.08, pHit.y)))),
        max(
          invSmoothstep(0.95, 1.06, pHit.z).mul(invSmoothstep(-1.12, -1.02, pHit.y)),
          smoothstep(float(22.6), float(22.8), pHit.z).mul(invSmoothstep(0.96, 1.05, absXR)).mul(invSmoothstep(-0.52, -0.45, pHit.y))
        )
      );
      const isVerdColR = inPierR
        .mul(smoothstep(float(-1.32), float(-1.25), pHit.y))
        .mul(invSmoothstep(0.72, 0.76, pHit.y));
      const isVaultPlasterR = smoothstep(float(2.55), float(2.59), vaultRadR)
        .mul(smoothstep(float(0.74), float(0.94), pHit.y))
        .mul(invSmoothstep(22.45, 22.68, pHit.z));

      const wave = sin(pHit.x.mul(2.4).add(pHit.y.mul(3.1)).add(pHit.z.mul(1.8))).mul(0.5).add(0.5);
      // Balanced silky reflection albedos (prevents harsh flat binary orange/black camo patches on water ripples!)
      const vaultSoftGrad = smoothstep(float(0.8), float(2.7), pHit.y).mul(0.32).add(0.42);
      const slateReflAlb = mix(cAzurite.mul(0.18), cCeladon.mul(0.22), wave.mul(0.55).add(0.2));
      const plasterReflAlb = mix(cCeladon.mul(0.36), cBoneCalcite.mul(0.52), wave.mul(0.45).add(0.2)).mul(vaultSoftGrad);
      const verdReflAlb = mix(cMoss.mul(0.3), cVerdigris.mul(0.78), wave.mul(0.6).add(0.2));
      const limeReflAlb = mix(cCeladon.mul(0.54), cBoneCalcite.mul(0.8), wave.mul(0.5));
      const archReflAlb = mix(
        mix(mix(slateReflAlb, plasterReflAlb, isVaultPlasterR), verdReflAlb, isVerdColR),
        limeReflAlb,
        isLimestoneR
      );
      const stoneAlbR = mix(archReflAlb, mix(cVerdigris.mul(0.82), cCeladon.mul(0.96), float(0.45)), isFinialR);

      const evalFastPt = (lp: TslNode, inten: TslNode) => {
        const toL = vec3(lp).sub(pHit);
        const dSq = max(float(0.12), dot(toL, toL));
        const lD = normalize(toL);
        return max(float(0.0), dot(n, lD).add(0.24).div(1.24))
          .mul(inten)
          .div(float(0.28).add(dSq.mul(0.165)));
      };
      const diffSum = evalFastPt(l1, float(2.1).mul(pulse))
        .add(evalFastPt(l2, float(1.7)))
        .add(evalFastPt(l3, float(1.45)));

      // Cool moonlit silver-celadon apse oculus illumination in reflection!
      const ocCenterR = vec3(float(0.0), float(OCULUS_Y), float(24.58));
      const toOcR = ocCenterR.sub(pHit);
      const ocDistSqR = max(float(0.25), dot(toOcR, toOcR));
      const inApseR = smoothstep(float(19.5), float(22.2), pHit.z);
      const ocDiffR = inApseR
        .mul(3.15)
        .div(float(0.42).add(ocDistSqR.mul(0.24)))
        .mul(max(float(0.0), dot(n, normalize(toOcR)).add(0.18).div(1.18)));

      const warmCol = mix(cBoneCalcite, mix(cSporeSulfur, cRealgarAmber, float(0.32)), float(0.4));
      const sanctuaryMoonR = mix(cBoneCalcite, mix(cCeladon.mul(1.18), cAzurite.mul(1.52), float(0.34)), float(0.5));
      const envRefl = evalSanctuaryEnv(reflect(rayD, n), float(0.28), pulse);
      const cisternAmbR = mix(cAzurite.mul(0.26), cCeladon.mul(0.34), max(float(0.0), n.y.negate()).mul(0.65));
      const stoneLitR = stoneAlbR
        .mul(warmCol.mul(diffSum).add(sanctuaryMoonR.mul(ocDiffR)).add(cisternAmbR))
        .mul(vec3(0.84, 0.96, 0.92))
        .add(envRefl.mul(0.05));

      // Blackened hand-forged wrought iron with cool gunmetal-pewter sheen in mirror reflection (ZERO brass!)
      const ironReflF0 = mix(vec3(0.09, 0.11, 0.13), cAzurite.mul(0.44), float(0.38));
      const ironLitR = envRefl.mul(ironReflF0).mul(1.05).add(ironReflF0.mul(warmCol).mul(diffSum.mul(0.12)));

      // Reflected cool moonlit silver-celadon sanctuary oculus with crisp 8-spoke blackened-iron rose wheel!
      const ocRad = length(vec2(pHit.x, pHit.y.sub(OCULUS_Y)));
      const isOc = smoothstep(float(24.44), float(24.6), pHit.z)
        .mul(invSmoothstep(0.32, 0.4, ocRad))
        .mul(float(1.0).sub(max(isGlass, isMetal)));
      const ocPhiR = safeAtan2(pHit.y.sub(OCULUS_Y), pHit.x);
      const ocSpokeR = smoothstep(float(0.88), float(0.97), abs(cos(ocPhiR.mul(4.0)))).mul(
        smoothstep(float(0.12), float(0.16), ocRad)
      );
      const ocHubRingR = invSmoothstep(0.015, 0.032, abs(ocRad.sub(0.145)));
      const ocRimRingR = smoothstep(float(0.33), float(0.375), ocRad);
      const ocTraceryMask = clamp(max(ocSpokeR, max(ocHubRingR, ocRimRingR)), float(0.0), float(1.0));
      const ocGlowRaw = mix(
        mix(cCeladon.mul(1.7), cAzurite.mul(2.05), float(0.26)),
        cBoneCalcite.mul(2.95),
        invSmoothstep(0.0, 0.32, ocRad)
      );
      const ocGlow = mix(ocGlowRaw, vec3(0.04, 0.05, 0.06), ocTraceryMask.mul(0.92));

      // Faithful warm candle-ivory blown-glass lantern reflection framed by dark blackened-iron filigree bars!
      const ndotv = clamp(dot(n, V), float(0.0), float(1.0));
      const d1R = length(pHit.sub(l1));
      const d2R = length(pHit.sub(l2));
      const d3R = length(pHit.sub(l3));
      const near12R = d1R.lessThan(d2R).select(l1, l2);
      const nearLR = min(d1R, d2R).lessThan(d3R).select(near12R, l3);
      const qReflL = pHit.sub(nearLR);
      const phiReflL = safeAtan2(qReflL.z, qReflL.x);
      const reflCageBar = smoothstep(float(0.85), float(0.95), abs(cos(phiReflL.mul(4.0))));
      const reflFlameCore = invSmoothstep(0.0, 0.13, length(vec2(qReflL.x, qReflL.y.mul(0.7))));
      const reflDeepAmber = mix(
        mix(cRealgarAmber.mul(1.72), cYellowOchre.mul(1.65), float(0.42)),
        cRawUmber.mul(0.58),
        float(1.0).sub(ndotv).mul(0.45)
      );
      const reflWarmCore = mix(mix(cSporeSulfur.mul(3.0), cBoneCalcite.mul(3.0), float(0.45)), cBoneCalcite.mul(4.2), reflFlameCore);
      const glassCore = mix(reflDeepAmber, reflWarmCore, float(0.34).add(reflFlameCore.mul(0.58))).mul(pulse);
      const glassCol = mix(glassCore, vec3(0.05, 0.06, 0.07), reflCageBar.mul(0.88));

      // Analytical blackened-iron pier bands in reflection
      const isReflPierBand = inPierR
        .mul(
          max(
            invSmoothstep(0.018, 0.038, abs(pHit.y.add(0.38))),
            invSmoothstep(0.02, 0.042, abs(pHit.y.sub(0.73)))
          )
        )
        .mul(float(1.0).sub(max(isGlass, isFinialR)));
      const isAnyReflIron = max(isMetal, isReflPierBand);

      const baseCol = mix(mix(stoneLitR, ironLitR, isAnyReflIron), ocGlow, isOc);
      const combined = mix(baseCol, glassCol, isGlass);

      const fogT = float(1.0).sub(exp(distVal.mul(-0.028)));
      const fogCol = mix(cAzurite.mul(0.075), cVerdigris.mul(0.068), float(0.45));
      return mix(combined, fogCol, clamp(fogT, float(0.0), float(0.72)));
    }
  );

  // ===========================================================================
  // Assemble Final South (-Z) Raymarched Portal Material
  // ===========================================================================
  const portalSouth = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
  portalSouth.colorNode = Fn(() => {
    const { ro, rd, edgeAo } = buildPortalLocalRayNodes('south', uCamLocal);
    const hoverW = uHoverSouth;
    const ptr = uPointerSouth;

    // Rigid-body pendulum angular kinematics synchronized 1:1 with `evalSouthCisternSdfCpu`
    const th1 = sin(uTime.mul(1.15)).mul(0.052).add(ptr.x.mul(hoverW).mul(0.055));
    const th2 = sin(uTime.mul(0.82).add(1.7)).mul(0.036);
    const th3 = sin(uTime.mul(0.65).add(3.1)).mul(0.028);
    const thVec = vec3(th1, th2, th3);

    // Exact world positions of all 3 swinging lamp flame hearts
    const l1Pos = vec3(sin(th1).mul(LAMP1_LEN), float(LAMP_PIVOT_Y).sub(cos(th1).mul(LAMP1_LEN)), float(LAMP1_Z));
    const l2Pos = vec3(
      float(LAMP2_X).add(sin(th2).mul(LAMP2_LEN)),
      float(LAMP_PIVOT_Y).sub(cos(th2).mul(LAMP2_LEN)),
      float(LAMP2_Z)
    );
    const l3Pos = vec3(
      float(LAMP3_X).add(sin(th3).mul(LAMP3_LEN)),
      float(LAMP_PIVOT_Y).sub(cos(th3).mul(LAMP3_LEN)),
      float(LAMP3_Z)
    );

    // Organic flickering sanctuary oil-lamp flame cadence
    const flamePulse = float(1.0)
      .add(sin(uTime.mul(6.4)).mul(0.044))
      .add(cos(uTime.mul(11.3)).mul(0.024));

    // Analytical obsidian-jade mirror water plane (y = -1.76)
    const waterY = float(WATER_Y);
    const tWaterRaw = waterY.sub(ro.y).div(rd.y.lessThan(-1e-4).select(rd.y, float(-1.0)));
    const hitsWaterPlane = rd.y
      .lessThan(-1e-4)
      .and(tWaterRaw.greaterThan(0.005))
      .and(tWaterRaw.lessThan(26.5));
    const tWater = hitsWaterPlane.select(tWaterRaw, float(100.0));

    // Two-stage exact coarse-envelope -> full-detail sphere tracing for primary solid geometry
    const tSolid = float(0.02).toVar();
    const hitSolid = float(0.0).toVar();
    const maxDist = min(float(27.0), tWater.add(0.06));

    Loop(16, () => {
      const p = ro.add(rd.mul(tSolid));
      // 1-register exact conservative Chebyshev guard (max(|dz|,|dy|) <= hypot(dz,dy)) for alternating-bay cross-nave tie-rods!
      const dTieEnv = max(
        abs(p.y.sub(0.96)),
        abs(fract(p.z.sub(FIRST_PIER_Z).mul(1 / (BAY_SPACING * 2)).add(0.5)).sub(0.5)).mul(BAY_SPACING * 2)
      ).sub(0.048);
      const dEnv = min(southCisternEnvelopeSdf(p), dTieEnv);
      If(dEnv.lessThan(0.025).or(tSolid.greaterThan(maxDist)), () => {
        Break();
      });
      tSolid.addAssign(dEnv.mul(0.96));
    });

    If(tSolid.lessThanEqual(maxDist), () => {
      Loop(58, () => {
        const p = ro.add(rd.mul(tSolid));
        const d = southCisternSolidSdf(p, thVec);
        const hitEps = max(float(0.0024), tSolid.mul(0.00095));
        If(d.lessThan(hitEps), () => {
          hitSolid.assign(1.0);
          Break();
        });
        const stepMul = d.greaterThan(0.08).select(float(0.93), float(0.85));
        tSolid.addAssign(max(hitEps, d.mul(stepMul)));
        If(tSolid.greaterThan(maxDist), () => {
          Break();
        });
      });
    });

    const fogFloor = mix(cVerdigris.mul(0.088), cAzurite.mul(0.068), float(0.34));
    const finalCol = fogFloor.toVar();
    const tVisual = min(tSolid, tWater).toVar();

    const waterIsNearest = hitsWaterPlane.and(tWater.lessThan(tSolid));

    If(waterIsNearest, () => {
      const pW = ro.add(rd.mul(tWater));
      const pWx = float(pW.x);
      const pWz = float(pW.z);
      const tSec = float(uTime);

      // 1. Living Cistern Water Normals:
      //    - Mirror-still obsidian water at rest with barely perceptible breathing micro-swell
      //    - Gentle periodic sanctuary drip-packet from near left front pier/arch (x=-0.95, z=2.35)
      //    - Interactive gravity-capillary dispersive wavelets radiating from pointer hover!
      const dripCycle = fract(tSec.mul(0.22));
      const dripRad = dripCycle.mul(3.4);
      const dDripVec = vec2(pWx.add(0.95), pWz.sub(2.35));
      const dDrip = length(dDripVec);
      const dripRingDist = dDrip.sub(dripRad);
      const dripPacket = float(bellTsl(dripRingDist.div(0.22)))
        .mul(smoothstep(float(0.02), float(0.14), dripCycle))
        .mul(invSmoothstep(0.55, 0.96, dripCycle))
        .mul(exp(dDrip.mul(-0.45)));
      const dripGrad = sin(dripRingDist.mul(14.5)).mul(dripPacket).mul(0.0085);
      const dripDir = dDripVec.div(max(float(0.06), dDrip));

      const rippleCenter = vec2(float(ptr.x).mul(1.32), float(3.4).add(float(ptr.y).mul(2.4)));
      const dRipVec = vec2(pWx, pWz).sub(rippleCenter);
      const dRip = length(dRipVec);
      const ripEnv = exp(dRip.mul(-0.62)).mul(float(hoverW));
      // Dispersive multi-octave capillary wavelets (crisp fluid optics without harsh binary vault tearing!)
      const ripGrad = cos(dRip.mul(10.5).sub(tSec.mul(5.4)))
        .mul(0.65)
        .add(cos(dRip.mul(17.2).sub(tSec.mul(8.6))).mul(0.35))
        .mul(ripEnv)
        .mul(0.0145);
      const ripDir = dRipVec.div(max(float(0.06), dRip));

      const ambGx = cos(pWx.mul(3.4).add(pWz.mul(1.5)).add(tSec.mul(0.85)))
        .mul(0.0012)
        .add(sin(pWz.mul(5.8).sub(pWx.mul(2.1)).sub(tSec.mul(1.1))).mul(0.0009));
      const ambGz = sin(pWz.mul(4.1).sub(pWx.mul(1.6)).add(tSec.mul(0.75)))
        .mul(0.0014)
        .add(cos(pWx.mul(5.1).add(pWz.mul(3.4)).sub(tSec.mul(1.05))).mul(0.0009));

      const nWater = normalize(
        vec3(
          ambGx.add(dripDir.x.mul(dripGrad)).add(ripDir.x.mul(ripGrad)).negate(),
          float(1.0),
          ambGz.add(dripDir.y.mul(dripGrad)).add(ripDir.y.mul(ripGrad)).negate()
        )
      );

      // True physical dielectric Schlick Fresnel (F0 = 0.024 -> crisp plunge transparency + grazing mirror!)
      const ndotvW = clamp(dot(nWater, rd.negate()), float(0.0), float(1.0));
      const omW = float(1.0).sub(ndotvW);
      const omW2 = omW.mul(omW);
      const fresnelW = float(0.028).add(float(0.952).mul(omW2.mul(omW2).mul(omW)));

      // 2. True Two-Stage Mirror Reflection March (Envelope -> Lean Coarse SDF)
      const rdRefl = normalize(reflect(rd, nWater));
      const tR = float(0.04).toVar();
      const hitR = float(0.0).toVar();

      Loop(10, () => {
        const pR = pW.add(rdRefl.mul(tR));
        const dEnvR = southCisternEnvelopeSdf(pR);
        If(dEnvR.lessThan(0.04).or(tR.greaterThan(25.0)), () => {
          Break();
        });
        tR.addAssign(dEnvR.mul(0.95));
      });

      If(tR.lessThanEqual(25.0), () => {
        Loop(28, () => {
          const pR = pW.add(rdRefl.mul(tR));
          const dR = southCisternCoarseSdf(pR, thVec);
          const epsR = max(float(0.006), tR.mul(0.002));
          If(dR.lessThan(epsR), () => {
            hitR.assign(1.0);
            Break();
          });
          tR.addAssign(max(epsR, dR.mul(0.9)));
          If(tR.greaterThan(25.0), () => {
            Break();
          });
        });
      });

      const reflCol = fogFloor.toVar();
      If(hitR.greaterThan(0.5), () => {
        reflCol.assign(
          shadeSouthReflected(
            pW.add(rdRefl.mul(tR)),
            rdRefl,
            tR.add(tWater.mul(0.24)),
            thVec,
            l1Pos,
            l2Pos,
            l3Pos,
            flamePulse
          )
        );
      });

      // 3. Clear Emerald-Spring Underwater Refraction (Snell Refraction + 3 Submerged Immersion Steps + Pier Plinths + Beer-Lambert!)
      const cosI = ndotvW;
      const sinT2 = max(float(0.0), float(1.0).sub(cosI.mul(cosI))).mul(0.5625);
      const cosT = sqrt(max(float(0.05), float(1.0).sub(sinT2)));
      const rdRefr = normalize(rd.mul(0.75).add(nWater.mul(float(0.75).mul(cosI).sub(cosT))));
      const invNegRy = float(1.0).div(max(float(0.14), rdRefr.y.negate()));

      // Analytical depth intersection across 2 crisp submerged carved jade immersion steps & inlaid cistern bed (-2.36)
      const tFloorSub = float(WATER_Y - -2.36).mul(invNegRy);

      const tStep3 = float(WATER_Y - -1.87).mul(invNegRy);
      const pS3 = pW.add(rdRefr.mul(tStep3));
      const hitsS3 = pS3.z
        .greaterThan(0.86)
        .and(pS3.z.lessThan(1.36))
        .and(abs(pS3.x).lessThan(1.26));

      const tStep4 = float(WATER_Y - -2.04).mul(invNegRy);
      const pS4 = pW.add(rdRefr.mul(tStep4));
      const hitsS4 = pS4.z
        .greaterThan(1.32)
        .and(pS4.z.lessThan(1.86))
        .and(abs(pS4.x).lessThan(1.3));

      const tPlinth = float(WATER_Y - -1.94).mul(invNegRy);
      const pPl = pW.add(rdRefr.mul(tPlinth));
      const plBayIdx = floor(pPl.z.sub(FIRST_PIER_Z).div(BAY_SPACING).add(0.5));
      const plBayZ = clamp(plBayIdx.mul(BAY_SPACING).add(FIRST_PIER_Z), float(FIRST_PIER_Z), float(LAST_PIER_Z));
      const hitsSubPlinth = abs(abs(pPl.x).sub(PIER_X)).lessThan(0.48).and(abs(pPl.z.sub(plBayZ)).lessThan(0.48));

      const tSub = hitsS3.select(
        tStep3,
        hitsS4.select(tStep4, hitsSubPlinth.select(tPlinth, tFloorSub))
      );
      const pSub = pW.add(rdRefr.mul(tSub));

      // Submerged pale honed limestone immersion steps descending into dark wet slate cistern paving!
      const isSubLimestone = hitsS3.or(hitsS4).or(hitsSubPlinth).select(float(1.0), float(0.0));
      const subU = fract(pSub.x.mul(1.05).add(1024.0));
      const subV = fract(pSub.z.mul(1.05).add(1024.0));
      const subGrout = max(
        smoothstep(float(0.465), float(0.495), abs(subU.sub(0.5))),
        smoothstep(float(0.465), float(0.495), abs(subV.sub(0.5)))
      );
      const stepEdgeLift = hitsS3
        .select(invSmoothstep(0.02, 0.08, abs(pSub.z.sub(1.34))), float(0.0))
        .add(hitsS4.select(invSmoothstep(0.02, 0.08, abs(pSub.z.sub(1.84))), float(0.0)));
      const subSlateBed = mix(cAzurite.mul(0.24), cMoss.mul(0.28), float(0.45));
      const subLimestoneStep = mix(cCeladon.mul(0.66), cBoneCalcite.mul(0.88), float(0.55)).add(
        cBoneCalcite.mul(stepEdgeLift.mul(0.32))
      );
      const subMasonry = mix(subSlateBed, subLimestoneStep, isSubLimestone).mul(
        float(1.0).sub(subGrout.mul(0.62))
      );

      const subCaustic = evalCisternCaustic(vec2(pSub.x.mul(1.42), pSub.z.mul(1.42)), uTime);
      const subLampProx = float(1.25)
        .div(float(0.42).add(dot(vec2(pSub.x.sub(l1Pos.x), pSub.z.sub(l1Pos.z)), vec2(pSub.x.sub(l1Pos.x), pSub.z.sub(l1Pos.z))).mul(0.11)))
        .add(
          float(0.9).div(
            float(0.72).add(dot(vec2(pSub.x.sub(l2Pos.x), pSub.z.sub(l2Pos.z)), vec2(pSub.x.sub(l2Pos.x), pSub.z.sub(l2Pos.z))).mul(0.09))
          )
        );
      const subLight = mix(cCeladon.mul(0.58), cBoneCalcite.mul(1.45), subCaustic.mul(0.76).add(0.18))
        .mul(subLampProx)
        .mul(flamePulse);
      const subRadiant = subMasonry.mul(subLight.add(cCeladon.mul(0.34)));

      // Clear deep emerald-slate spring water Beer-Lambert absorption (pale cool limestone steps glow clearly underwater!)
      const waterExtinction = vec3(1.18, 0.44, 0.52);
      const waterTrans = exp(waterExtinction.mul(tSub.negate()));
      const waterInScatter = mix(cAzurite.mul(0.045), cVerdigris.mul(0.105), float(0.62)).mul(
        vec3(1.0).sub(waterTrans)
      );
      const refractedWater = subRadiant.mul(waterTrans).add(waterInScatter);

      // 4. Lean Crisp Candle-Ivory Water-Ripple Shimmer (pure algebraic pow-256 — crisp & zero VGPR bloat!)
      const evalFastWaterGlint = (lPos: TslNode, gain: TslNode) => {
        const toL = vec3(lPos).sub(pW);
        const dSq = max(float(0.42), dot(toL, toL));
        const hW = normalize(normalize(toL).sub(rd));
        const nh = max(float(0.0), dot(nWater, hW));
        const nh2 = nh.mul(nh);
        const nh4 = nh2.mul(nh2);
        const nh8 = nh4.mul(nh4);
        const nh16 = nh8.mul(nh8);
        const nh64 = nh16.mul(nh16).mul(nh16).mul(nh16);
        const nh256 = nh64.mul(nh64).mul(nh64).mul(nh64);
        return nh256.mul(gain).div(float(0.62).add(dSq.mul(0.13)));
      };
      const spSum = evalFastWaterGlint(l1Pos, float(1.15))
        .add(evalFastWaterGlint(l2Pos, float(0.78)))
        .add(evalFastWaterGlint(l3Pos, float(0.48)));
      const sparkleCol = mix(cBoneCalcite, cSporeSulfur, float(0.3))
        .mul(min(float(0.82), spSum))
        .mul(flamePulse);

      // Balanced physical Fresnel blend: clear submerged immersion steps in steep plunge + vivid luminous mirror down nave!
      const reflMix = clamp(fresnelW.mul(1.12).add(0.22), float(0.22), float(0.95));
      const waterShaded = mix(refractedWater, reflCol, reflMix).add(sparkleCol);
      const waterFog = float(1.0).sub(exp(tWater.mul(-0.028)));
      finalCol.assign(mix(waterShaded, fogFloor, clamp(waterFog, float(0.0), float(0.72))));
    }).Else(() => {
      If(hitSolid.greaterThan(0.5), () => {
        finalCol.assign(
          shadeSouthPrimary(
            ro.add(rd.mul(tSolid)),
            rd,
            tSolid,
            thVec,
            l1Pos,
            l2Pos,
            l3Pos,
            flamePulse,
            hoverW,
            uTime
          )
        );
      });
    });

    // Subtle atmospheric candlelight halos around all 3 swinging lanterns + diagonal sanctuary oculus light shaft!
    const evalHalo = (lPos: TslNode, sharpK: TslNode, gain: TslNode) => {
      const toRay = vec3(lPos).sub(ro);
      const tClose = clamp(dot(toRay, rd), float(0.0), tVisual);
      const diff = ro.add(rd.mul(tClose)).sub(vec3(lPos));
      const dSq = dot(diff, diff);
      return exp(dSq.mul(sharpK.negate())).mul(gain);
    };
    const haloSum = evalHalo(l1Pos, float(5.4), float(0.22))
      .add(evalHalo(l1Pos, float(1.15), float(0.036)))
      .add(evalHalo(l2Pos, float(3.8), float(0.17)))
      .add(evalHalo(l3Pos, float(3.1), float(0.14)));

    // Delicate 3-tap volumetric golden-celadon light shaft slanting from the pierced sanctuary rose oculus down onto the altar!
    const oculusBeam = float(0.0).toVar();
    If(tVisual.greaterThan(16.0), () => {
      const tStart = max(float(18.5), tVisual.mul(0.74));
      const tEnd = min(tVisual, float(24.4));
      for (let s = 0; s < 3; s++) {
        const fS = (s + 0.5) / 3.0;
        const pB = ro.add(rd.mul(mix(tStart, tEnd, float(fS))));
        // Ray shaft slopes gently downward from oculus (0, 1.22, 24.34) toward altar & water (0, -1.6, 21.6)
        const shaftDz = max(float(0.0), float(24.34).sub(pB.z));
        const shaftCenterY = float(OCULUS_Y).sub(shaftDz.mul(0.86));
        const shaftRad = float(0.36).add(shaftDz.mul(0.14));
        const dShaft = length(vec2(pB.x, pB.y.sub(shaftCenterY)));
        const inShaft = invSmoothstep(0.0, 1.0, dShaft.div(shaftRad));
        const zFade = smoothstep(float(20.6), float(23.8), pB.z);
        oculusBeam.addAssign(inShaft.mul(zFade).mul(0.068));
      }
    });

    const lanternHalo = mix(cBoneCalcite, mix(cSporeSulfur, cRealgarAmber, float(0.36)), float(0.48))
      .mul(haloSum.mul(flamePulse))
      .add(mix(cCeladon, cBoneCalcite, float(0.6)).mul(oculusBeam.mul(1.42)));

    const nearFrameAo = mix(float(1.0), edgeAo, exp(tVisual.mul(-0.85)));
    return toneMapMineral(finalCol.add(lanternHalo).mul(nearFrameAo));
  })();

  return portalSouth;
}
