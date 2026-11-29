import { MINERAL_PALETTE } from '../../core/palette';
import { LavaFlowField, type LavaInjectionParams } from './lavaFlowField';

/**
 * Day 23 - Magma: Pure Geomechanics, Hydraulic Fracture & Viscoplastic Thermal Solver
 *
 * Models a pressurized magma chamber sealed beneath a stratified basalt & ochre-tuff
 * rock core clamped inside a triaxial rock-mechanics steel press:
 *  - Andersonian stress-regime coupling:
 *      Extensional (tectonicCompression < 0) -> vertical magma dikes wedge rock columns apart
 *      and erupt viscous pahoehoe magma lobes across the upper crest.
 *      Compressional (tectonicCompression > 0) -> rising magma deflects laterally into glowing
 *      horizontal sills along sedimentary bedding planes, physically heaving and doming
 *      the upper rock slabs into an anticlinal laccolith bulge.
 *  - Physical blackbody cooling & viscoplastic re-cracking:
 *      1180°C pale-gold core -> realgar amber -> cinnabar vermilion -> dark blistering crust
 *      -> glossy black volcanic obsidian (roughness ~ 0.14) that fractures back open with
 *      glowing cinnabar seams when fresh chamber pressure surges.
 */

// ---------------------------------------------------------------------------
// Shared Geometric Dimensions (meters / stage units)
// ---------------------------------------------------------------------------

export const CORE_WIDTH = 1.60;
export const CORE_HALF_W = CORE_WIDTH * 0.5; // 0.80
export const CORE_HEIGHT = 1.30;
export const CORE_HALF_H = CORE_HEIGHT * 0.5; // 0.65
export const CORE_DEPTH = 1.10;
export const CORE_HALF_D = CORE_DEPTH * 0.5; // 0.55

/** Magma chamber spans y in [-0.65, -0.22]; stratified overburden spans [-0.22, +0.65]. */
export const CHAMBER_BOTTOM_Y = -CORE_HALF_H; // -0.65
export const CHAMBER_ROOF_Y = -0.22;
export const CHAMBER_HEIGHT = CHAMBER_ROOF_Y - CHAMBER_BOTTOM_Y; // 0.43

export const OVERBURDEN_BOTTOM_Y = CHAMBER_ROOF_Y; // -0.22
export const OVERBURDEN_TOP_Y = CORE_HALF_H; // +0.65
export const OVERBURDEN_HEIGHT = OVERBURDEN_TOP_Y - OVERBURDEN_BOTTOM_Y; // 0.87

export const STRATA_TIERS = 3;
export const SLAB_COLUMNS = 4;
export const SLAB_COUNT = STRATA_TIERS * SLAB_COLUMNS; // 12 interlocking slabs

/** Bedding plane elevations between the 3 strata horizons */
export const TIER_BOUNDARIES_Y: readonly number[] = [
  OVERBURDEN_BOTTOM_Y, // -0.22 (base of Lower Vesicular Basalt)
  0.07, // Lower bedding plane (Basalt -> Banded Ochre Tuff)
  0.36, // Upper bedding plane (Ochre Tuff -> Upper Columnar Basalt Cap)
  OVERBURDEN_TOP_Y, // +0.65 (top crest)
];

/** Rest X boundaries of the 4 interlocking columns (3 vertical dike seams between them) */
export const COLUMN_BOUNDARIES_X: readonly number[] = [-0.80, -0.35, 0.0, 0.35, 0.80];

/** Vertical dike seam rest X positions: center (primary), left flank, right flank */
export const DIKE_SEAM_X: readonly [number, number, number] = [0.0, -0.35, 0.35];

/** Horizontal sill bedding elevations: lower sill (Basalt/Tuff), upper sill (Tuff/Cap) */
export const SILL_BED_Y: readonly [number, number] = [0.07, 0.36];

/** Strict press-frame physical clearance limits */
export const MAX_HEAVE_DISPLACEMENT = 0.24; // Keeps top crest safely below upper tie-beam (y = 0.94)
export const MAX_PLATEN_EXTENSION = 0.125; // Max outward clamp travel at compression = -1 (tightly tracks expanding rock)
export const MAX_PLATEN_COMPRESSION = 0.016; // Max inward elastic clamp preload at compression = +1 (realistic rock strain)
export const MAX_PISTON_TRAVEL = 0.112; // Keeps 80%+ of quartz window filled with deep churning magma even at peak pressure
export const ACME_THREAD_PITCH = 0.048; // Exact helical lead pitch (4.8 cm axial travel per revolution)
export const MAX_LOBES = 44;
export const ROCK_CHIP_COUNT = 44;
export const EMBER_COUNT = 56;
export const FUME_WISP_COUNT = 16;

export type StressRegime = 'extensional' | 'transitional' | 'compressional';

export interface DikeState {
  index: number;
  baseX: number;
  /** Intrusion ascent height above CHAMBER_ROOF_Y in meters [0, OVERBURDEN_HEIGHT + 0.06] */
  height: number;
  /** Physical lateral opening aperture in meters [0, 0.105] */
  aperture: number;
  /** Normalized surface thermal state [0 = obsidian (<380C), 1 = 1180C incandescent] */
  temperature: number;
  /** Normalized molten core temperature [0, 1] */
  coreTemp: number;
  /** Amount of solid quenched obsidian remaining in the fissure [0, 1] */
  quenchedObsidian: number;
  /** Bright re-cracking seam pulse when fresh pressure breaks cooled crust [0, 1] */
  reCrackPulse: number;
  /** Whether the dike has breached the upper rock crest */
  breachedCrest: boolean;
}

export interface SillState {
  index: number;
  baseY: number;
  /** Lateral half-width of the glowing sill lens from center [0, CORE_HALF_W - 0.01] */
  halfWidth: number;
  /** Vertical opening thickness of the sill lens in meters [0, 0.125] */
  thickness: number;
  /** Surface temperature [0, 1] */
  temperature: number;
  /** Core melt temperature [0, 1] */
  coreTemp: number;
  /** Cooled obsidian persistence [0, 1] */
  quenchedObsidian: number;
  /** Re-cracking pulse [0, 1] */
  reCrackPulse: number;
}

export interface RockSlabState {
  index: number;
  tier: number; // 0 = lower basalt, 1 = ochre tuff, 2 = upper basalt cap
  col: number; // 0..3 left-to-right
  restCenterX: number;
  restCenterY: number;
  dx: number;
  dy: number;
  dz: number;
  velX: number;
  velY: number;
  /** Roll rotation around Z (radians) from dome arch curvature / dike wedging */
  rotZ: number;
  velRotZ: number;
  /** Subtle pitch/yaw micro-jostle during hydraulic fracturing */
  rotX: number;
  /** Thermal glow absorbed along fractured walls [0, 1] */
  seamHeat: number;
}

export interface MagmaLobeState {
  index: number;
  active: boolean;
  ventType: 'crest-dike' | 'face-dike' | 'flank-sill';
  ventIndex: number;
  /** Rest anchor relative to its parent vent before slab heave/offset */
  localOffsetX: number;
  localOffsetY: number;
  localOffsetZ: number;
  /** World-space position synced to moving rock fissure mouth */
  posX: number;
  posY: number;
  posZ: number;
  /** Sluggish gravitational ooze travel vector */
  flowX: number;
  flowY: number;
  flowZ: number;
  /** Extruded growth envelope [0, 1] */
  growth: number;
  /** Viscous pillow dimensions (meters) */
  radiusX: number;
  radiusY: number;
  radiusZ: number;
  /** Yaw orientation along flow */
  yaw: number;
  /** Pitch droop along crest/flank */
  pitch: number;
  /** Roll tilt along face/slope */
  roll: number;
  /** Internal molten core temperature [0, 1] */
  coreTemp: number;
  /** Outer skin temperature [0, 1] (cools faster -> glossy black obsidian) */
  crustTemp: number;
  /** Re-cracking seam intensity [0, 1] */
  crackIntensity: number;
  /** Accumulated ropy pahoehoe wrinkle factor [0, 1] */
  wrinkle: number;
  /** Age in simulation seconds */
  ageSec: number;
  /** Deterministic per-lobe shader seed */
  seed: number;
}

export interface RockChipState {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  vRotX: number;
  vRotY: number;
  vRotZ: number;
  age: number;
  life: number;
  scale: number;
  /** 0 = dark vesicular basalt chip, 1 = banded yellow-ochre tuff chip */
  stratumTone: number;
  bounces: number;
}

export interface EmberMoteState {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  life: number;
  heat: number;
  scale: number;
  seed: number;
  /** true = parabolic ballistic molten spatter droplet; false = ultra-fine buoyant cinder spark */
  ballistic: boolean;
}

export interface FumeWispState {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  life: number;
  density: number;
  underlitHeat: number;
  scaleXZ: number;
  scaleY: number;
  yaw: number;
  seed: number;
}

export interface Day23Telemetry {
  chamberPressure: number;
  tectonicCompression: number;
  activeDikeHeight: number;
  sillFraction: number;
  heaveDisplacement: number;
  extrudedLobes: number;
  stressRegime: StressRegime;
  pistonTravel: number;
  platenOffset: number;
  maxSillThickness: number;
  avgLobeCrustTemp: number;
  quenchedObsidianFraction: number;
  hairlineCrackOpenness: number;
  activeRockChips: number;
  activeEmbers: number;
  gaugeNeedleAngle: number;
  lavaVolume: number;
  lavaCrestCoverage: number;
  lavaFaceDripCoverage: number;
  lavaAvgCrustTemp: number;
  lavaQuenchedFraction: number;
  chamberSquish: number;
  simTimeSec: number;
}

// ---------------------------------------------------------------------------
// Physical Blackbody Thermal Scale (Anchored in Mineral Palette, Zero Neons)
// ---------------------------------------------------------------------------

const OBSIDIAN_RGB: readonly [number, number, number] = [0.011, 0.012, 0.015];
const HEMATITE_RGB = MINERAL_PALETTE.hematiteRust.rInfLinear;
const CINNABAR_RGB = MINERAL_PALETTE.cinnabarVermilion.rInfLinear;
const REALGAR_RGB = MINERAL_PALETTE.realgarAmber.rInfLinear;
const OCHRE_RGB = MINERAL_PALETTE.yellowOchre.rInfLinear;
const CALCITE_RGB = MINERAL_PALETTE.boneCalcite.rInfLinear;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Evaluates physically motivated magma blackbody cooling color + emissive radiance
 * and obsidian glass roughness for normalized thermal state `temp01` in [0, 1]:
 *   0.00 -> <380°C quenched glossy volcanic obsidian (roughness ~ 0.14, emission = 0)
 *   0.20 -> ~580°C blistering dark hematite-rust crust (roughness ~ 0.50)
 *   0.45 -> ~780°C glowing cinnabar vermilion melt
 *   0.72 -> ~980°C bright realgar amber melt
 *   1.00 -> ~1180°C incandescent pale-gold core
 */
export function evalMagmaBlackbody(temp01: number): {
  albedoLinear: [number, number, number];
  emissiveLinear: [number, number, number];
  roughness: number;
  luminance: number;
  temperatureC: number;
} {
  const t = clamp(temp01, 0, 1);
  const temperatureC = 320 + t * 860; // 320°C (quenched obsidian) .. 1180°C (basaltic melt)

  // Piecewise smooth mineral blackbody ramp (matching TSL shader contract)
  let r: number;
  let g: number;
  let b: number;

  if (t < 0.22) {
    const u = smoothstep(0.0, 0.22, t);
    r = lerp(OBSIDIAN_RGB[0], HEMATITE_RGB[0] * 0.55, u);
    g = lerp(OBSIDIAN_RGB[1], HEMATITE_RGB[1] * 0.28, u);
    b = lerp(OBSIDIAN_RGB[2], HEMATITE_RGB[2] * 0.22, u);
  } else if (t < 0.48) {
    const u = smoothstep(0.22, 0.48, t);
    r = lerp(HEMATITE_RGB[0] * 0.55, CINNABAR_RGB[0] * 1.12, u);
    g = lerp(HEMATITE_RGB[1] * 0.28, CINNABAR_RGB[1] * 0.72, u);
    b = lerp(HEMATITE_RGB[2] * 0.22, CINNABAR_RGB[2] * 0.25, u);
  } else if (t < 0.76) {
    const u = smoothstep(0.48, 0.76, t);
    r = lerp(CINNABAR_RGB[0] * 1.12, REALGAR_RGB[0] * 1.28, u);
    g = lerp(CINNABAR_RGB[1] * 0.72, REALGAR_RGB[1] * 1.08, u);
    b = lerp(CINNABAR_RGB[2] * 0.25, REALGAR_RGB[2] * 0.40, u);
  } else {
    const u = smoothstep(0.76, 1.0, t);
    const paleGoldR = lerp(OCHRE_RGB[0], CALCITE_RGB[0], 0.52);
    const paleGoldG = lerp(OCHRE_RGB[1], CALCITE_RGB[1], 0.52);
    const paleGoldB = lerp(OCHRE_RGB[2], CALCITE_RGB[2], 0.46);
    r = lerp(REALGAR_RGB[0] * 1.28, paleGoldR * 1.32, u);
    g = lerp(REALGAR_RGB[1] * 1.08, paleGoldG * 1.24, u);
    b = lerp(REALGAR_RGB[2] * 0.40, paleGoldB * 1.02, u);
  }

  // Stefan-Boltzmann-inspired thermal emission envelope: strictly zero on cooled obsidian,
  // smoothly monotonic up to warm HDR core radiance (no digital clip)
  const emissiveGain = Math.pow(smoothstep(0.06, 1.0, t), 2.35) * 2.35;
  const er = r * emissiveGain;
  const eg = g * emissiveGain;
  const eb = b * emissiveGain;

  // Glossy black volcanic obsidian glass when cooled (roughness ~ 0.14), rough blistering
  // clinker transition around t ~ 0.25 (roughness ~ 0.52), smooth viscous melt at high t (~ 0.24)
  const blisterBump = Math.exp(-Math.pow((t - 0.26) / 0.14, 2)) * 0.38;
  const meltLift = smoothstep(0.45, 0.95, t) * 0.10;
  const roughness = clamp(0.14 + blisterBump + meltLift, 0.13, 0.58);

  const totalR = r + er;
  const totalG = g + eg;
  const totalB = b + eb;
  const luminance = 0.2126 * totalR + 0.7152 * totalG + 0.0722 * totalB;

  return {
    albedoLinear: [r, g, b],
    emissiveLinear: [er, eg, eb],
    roughness,
    luminance,
    temperatureC,
  };
}

/**
 * Computes the Andersonian stress-regime sill dominance fraction in [0.04, 0.96]
 * strictly from tectonicCompression in [-1, +1].
 */
export function computeSillFraction(tectonicCompression: number): number {
  const c = clamp(tectonicCompression, -1, 1);
  const logistic = 1 / (1 + Math.exp(-4.8 * (c - 0.04)));
  return clamp(logistic, 0.04, 0.96);
}

/**
 * Evaluates a piecewise-linear polyline along normalized parameter t in [0, 1]
 * to produce genuine angular cleaved stone facets instead of smooth sine curves.
 */
function sampleAngularPolyline(pts: ReadonlyArray<readonly [number, number]>, tRaw: number): number {
  const t = clamp(tRaw, 0, 1);
  for (let i = 0; i < pts.length - 1; i++) {
    const t0 = pts[i][0];
    const t1 = pts[i + 1][0];
    if (t <= t1 || i === pts.length - 2) {
      const u = clamp((t - t0) / Math.max(1e-5, t1 - t0), 0, 1);
      return pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u;
    }
  }
  return pts[pts.length - 1][1];
}

// Asymmetric angular fracture-plane polylines with authentic en-echelon lateral jogs
// right at the lower (yNorm ~ 0.333) and upper (yNorm ~ 0.667) basalt/tuff bedding planes!
const SEAM_Y_POLYLINES: Readonly<Record<number, ReadonlyArray<readonly [number, number]>>> = {
  // Left flank vertical fault (base x = -0.35): sharp conjugate segments + bedding jogs
  1: [
    [0.0, -0.012],
    [0.18, 0.022],
    [0.31, -0.008],
    [0.355, -0.036], // en-echelon jog along lower basalt/tuff bedding contact!
    [0.52, -0.006],
    [0.645, 0.026],
    [0.69, 0.002], // en-echelon step at upper tuff/basalt cap contact!
    [0.84, -0.024],
    [1.0, 0.010],
  ],
  // Central primary feeder dike (base x = 0.0): dramatic stepped angular basalt/tuff cleavage
  2: [
    [0.0, -0.016],
    [0.16, 0.026],
    [0.31, -0.006],
    [0.355, 0.032], // pronounced en-echelon jog stepping right onto welded tuff bed!
    [0.50, 0.004],
    [0.645, -0.030],
    [0.69, -0.004], // conjugate step back into upper columnar basalt cap!
    [0.83, 0.024],
    [1.0, -0.010],
  ],
  // Right flank vertical fault (base x = +0.35): distinct asymmetric stepped fracture
  3: [
    [0.0, 0.014],
    [0.19, -0.020],
    [0.315, 0.012],
    [0.36, 0.036], // en-echelon step along lower tuff horizon!
    [0.53, -0.004],
    [0.64, -0.026],
    [0.685, 0.006], // upper bedding jog
    [0.85, 0.022],
    [1.0, -0.012],
  ],
};

// Piecewise-linear Z-cleavage steps so front-to-back fracture walls show real angular rock facets
const SEAM_Z_POLYLINES: Readonly<Record<number, ReadonlyArray<readonly [number, number]>>> = {
  1: [
    [0.0, -0.010],
    [0.28, 0.012],
    [0.56, -0.009],
    [0.82, 0.011],
    [1.0, -0.006],
  ],
  2: [
    [0.0, 0.011],
    [0.24, -0.013],
    [0.52, 0.012],
    [0.78, -0.010],
    [1.0, 0.009],
  ],
  3: [
    [0.0, -0.008],
    [0.30, -0.012],
    [0.58, 0.013],
    [0.84, -0.009],
    [1.0, 0.008],
  ],
};

/**
 * Deterministic angular fracture boundary profile shared by geometry builder & solver
 * so neighboring rock slabs interlock cleanly along sharp cleaved faces & en-echelon bedding jogs.
 */
export function evalColumnSeamX(seamIdx: number, y: number, z: number): number {
  if (seamIdx <= 0) return COLUMN_BOUNDARIES_X[0];
  if (seamIdx >= SLAB_COLUMNS) return COLUMN_BOUNDARIES_X[SLAB_COLUMNS];
  const base = COLUMN_BOUNDARIES_X[seamIdx];
  const yNorm = clamp((y - OVERBURDEN_BOTTOM_Y) / OVERBURDEN_HEIGHT, 0, 1);
  const zNorm = clamp((z + CORE_HALF_D) / CORE_DEPTH, 0, 1);
  const yPoly = SEAM_Y_POLYLINES[seamIdx] ?? SEAM_Y_POLYLINES[2];
  const zPoly = SEAM_Z_POLYLINES[seamIdx] ?? SEAM_Z_POLYLINES[2];
  const jagY = sampleAngularPolyline(yPoly, yNorm);
  const jagZ = sampleAngularPolyline(zPoly, zNorm);
  return base + jagY + jagZ;
}

const BEDDING_X_POLYLINES: Readonly<Record<number, ReadonlyArray<readonly [number, number]>>> = {
  // Lower volcanic unconformity (Lower Basalt -> Welded Ochre Tuff)
  1: [
    [0.0, -0.008],
    [0.20, 0.014],
    [0.42, -0.015],
    [0.64, 0.017],
    [0.84, -0.010],
    [1.0, 0.009],
  ],
  // Upper volcanic unconformity (Welded Ochre Tuff -> Upper Columnar Basalt)
  2: [
    [0.0, 0.010],
    [0.22, -0.014],
    [0.46, 0.016],
    [0.70, -0.013],
    [0.88, 0.012],
    [1.0, -0.007],
  ],
  // Rough cleaved upper basalt crown topography
  3: [
    [0.0, -0.011],
    [0.18, 0.012],
    [0.38, -0.008],
    [0.54, 0.016],
    [0.74, -0.012],
    [0.90, 0.010],
    [1.0, -0.009],
  ],
};

/**
 * Deterministic stepped volcanic unconformity bedding surface shared between stacked strata tiers.
 */
export function evalBeddingPlaneY(tierBoundaryIdx: number, x: number, z: number): number {
  const base = TIER_BOUNDARIES_Y[tierBoundaryIdx];
  if (tierBoundaryIdx === 0) return base; // Flat seat onto steel chamber roof collar
  const xNorm = clamp((x + CORE_HALF_W) / CORE_WIDTH, 0, 1);
  const zNorm = clamp((z + CORE_HALF_D) / CORE_DEPTH, 0, 1);
  const poly = BEDDING_X_POLYLINES[tierBoundaryIdx] ?? BEDDING_X_POLYLINES[1];
  const stepX = sampleAngularPolyline(poly, xNorm);
  const phase = tierBoundaryIdx * 1.73;
  const stepZ =
    Math.cos(zNorm * Math.PI * 2.4 + phase) * 0.007 +
    Math.sin(zNorm * Math.PI * 5.2 - phase) * 0.003;
  return base + stepX + stepZ;
}

// ---------------------------------------------------------------------------
// Deterministic Seeded PRNG (Zero Math.random jitter across tests)
// ---------------------------------------------------------------------------

function hashUnit(seed: number): number {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

// ---------------------------------------------------------------------------
// Main Tectonic Magma-Intrusion Solver
// ---------------------------------------------------------------------------

export interface TectonicSolverOptions {
  initialPressure?: number;
  initialCompression?: number;
  preWarmSec?: number;
}

export class TectonicMagmaSolver {
  chamberPressure: number;
  targetPressure: number;
  tectonicCompression: number;
  targetCompression: number;

  /** Computed Andersonian sill-vs-dike ratio in [0.04, 0.96] */
  sillFraction: number;
  /** Peak vertical dike ascent height above chamber roof (meters) */
  activeDikeHeight = 0;
  /** Peak vertical overburden dome heave (meters) */
  heaveDisplacement = 0;
  /** Hydraulic piston vertical travel into chamber (meters) */
  pistonTravel = 0;
  /** Signed outward offset of lateral clamp platens (positive = open tension, negative = squeezed) */
  platenOffset = 0;
  /** Mechanical screw rotation angle (radians) coupled strictly to platenOffset */
  clampScrewAngle = 0;
  /** Instantaneous pressure rate dP/dt used to trigger live obsidian re-cracking */
  pressureSurge = 0;
  /** Instantaneous lateral clamp inward compression rate dC/dt (drives magma toothpaste squeeze-out!) */
  compressionRate = 0;
  /** Damped viscoplastic hydraulic squish oscillation [-1, +1] (molten chamber & pillow compliance!) */
  chamberSquish = 0;
  private chamberSquishVel = 0;
  /** Secondary branching hairline pressure-crack dilation state in [0, 1] */
  hairlineCrackOpenness = 0;
  /** Peak hairline fracture scar retained in rock even after depressurization */
  hairlineCrackPeak = 0;
  /** Radiant blackbody heat glowing inside radiating secondary hairline fissures [0, 1] */
  hairlineCrackHeat = 0;
  /** Expressive Bourdon pressure-gauge needle angle (radians) with spring inertia & peak flutter */
  gaugeNeedleAngle = 2.18;
  /** Bourdon needle angular velocity (rad/s) */
  private gaugeNeedleVel = 0;
  /** Elapsed simulation time (seconds) */
  simTimeSec = 0;

  readonly dikes: DikeState[];
  readonly sills: SillState[];
  readonly slabs: RockSlabState[];
  readonly lobes: MagmaLobeState[];
  readonly rockChips: RockChipState[];
  readonly embers: EmberMoteState[];
  readonly fumeWisps: FumeWispState[];
  /** Continuous wrap-around 2D viscoplastic Bingham-fluid lava mantle solver */
  readonly lavaFlow: LavaFlowField;

  private prevPressure: number;
  private prevCompression: number;
  private readonly prevDikeApertures: Float32Array = new Float32Array(3);
  private readonly prevDikeHeights: Float32Array = new Float32Array(3);
  private readonly prevSillThicknesses: Float32Array = new Float32Array(2);
  private readonly scratchDikeHeights: [number, number, number] = [0, 0, 0];
  private readonly scratchDikeApertures: [number, number, number] = [0, 0, 0];
  private readonly scratchDikeTemps: [number, number, number] = [0, 0, 0];
  private readonly scratchDikeBreached: [boolean, boolean, boolean] = [false, false, false];
  private readonly scratchSillHalfWidths: [number, number] = [0, 0];
  private readonly scratchSillThicknesses: [number, number] = [0, 0];
  private readonly scratchSillTemps: [number, number] = [0, 0];
  private readonly lavaStepParams: LavaInjectionParams;
  private lobeSpawnCursor = 0;
  private lobeSpawnCooldown = 0;
  private chipSpawnCursor = 0;
  private chipSpawnAcc = 0;
  private emberSpawnCursor = 0;
  private emberSpawnAcc = 0;
  private fumeSpawnCursor = 0;
  private fumeSpawnAcc = 0;
  private isPumpingHold = false;
  private holdPumpRate = 0;

  constructor(options: TectonicSolverOptions = {}) {
    this.chamberPressure = clamp(options.initialPressure ?? 0.56, 0, 1);
    this.targetPressure = this.chamberPressure;
    this.prevPressure = this.chamberPressure;
    this.gaugeNeedleAngle = 2.18 - this.chamberPressure * 4.36;
    this.tectonicCompression = clamp(options.initialCompression ?? -0.32, -1, 1);
    this.targetCompression = this.tectonicCompression;
    this.prevCompression = this.tectonicCompression;
    this.sillFraction = computeSillFraction(this.tectonicCompression);
    this.lavaFlow = new LavaFlowField();
    this.lavaStepParams = {
      chamberPressure: this.chamberPressure,
      pressureSurge: 0,
      compressionRate: 0,
      sillFraction: this.sillFraction,
      simTimeSec: 0,
      dikeHeights: this.scratchDikeHeights,
      dikeApertures: this.scratchDikeApertures,
      dikeTemps: this.scratchDikeTemps,
      dikeBreached: this.scratchDikeBreached,
      sillHalfWidths: this.scratchSillHalfWidths,
      sillThicknesses: this.scratchSillThicknesses,
      sillTemps: this.scratchSillTemps,
      evalColumnSeamX,
      evalBeddingPlaneY,
      evalCrestRockY: (x: number, z: number) => this.evalLiveCrestSurfaceY(x, z),
    };

    // 3 vertical dikes: central primary (0), left flank (1), right flank (2)
    this.dikes = DIKE_SEAM_X.map((baseX, index) => ({
      index,
      baseX,
      height: 0,
      aperture: 0,
      temperature: 0,
      coreTemp: 0,
      quenchedObsidian: 0,
      reCrackPulse: 0,
      breachedCrest: false,
    }));

    // 2 horizontal sills: lower bedding plane (0) and upper bedding plane (1)
    this.sills = SILL_BED_Y.map((baseY, index) => ({
      index,
      baseY,
      halfWidth: 0,
      thickness: 0,
      temperature: 0,
      coreTemp: 0,
      quenchedObsidian: 0,
      reCrackPulse: 0,
    }));

    // 12 interlocking stratified rock slabs (3 tiers x 4 columns)
    this.slabs = [];
    for (let tier = 0; tier < STRATA_TIERS; tier++) {
      const yMid = 0.5 * (TIER_BOUNDARIES_Y[tier] + TIER_BOUNDARIES_Y[tier + 1]);
      for (let col = 0; col < SLAB_COLUMNS; col++) {
        const xMid = 0.5 * (COLUMN_BOUNDARIES_X[col] + COLUMN_BOUNDARIES_X[col + 1]);
        this.slabs.push({
          index: tier * SLAB_COLUMNS + col,
          tier,
          col,
          restCenterX: xMid,
          restCenterY: yMid,
          dx: 0,
          dy: 0,
          dz: 0,
          velX: 0,
          velY: 0,
          rotZ: 0,
          velRotZ: 0,
          rotX: 0,
          seamHeat: 0,
        });
      }
    }

    // Pre-allocated pool of MAX_LOBES viscoplastic pahoehoe lobes
    this.lobes = [];
    for (let i = 0; i < MAX_LOBES; i++) {
      this.lobes.push({
        index: i,
        active: false,
        ventType: 'crest-dike',
        ventIndex: 0,
        localOffsetX: 0,
        localOffsetY: 0,
        localOffsetZ: 0,
        posX: 0,
        posY: OVERBURDEN_TOP_Y,
        posZ: 0,
        flowX: 0,
        flowY: 0,
        flowZ: 0,
        growth: 0,
        radiusX: 0.06,
        radiusY: 0.035,
        radiusZ: 0.06,
        yaw: 0,
        pitch: 0,
        roll: 0,
        coreTemp: 0,
        crustTemp: 0,
        crackIntensity: 0,
        wrinkle: 0,
        ageSec: 0,
        seed: (i + 1) * 1.371,
      });
    }

    // Pre-allocated pool of angular dislodged volcanic basalt/tuff spall chips
    this.rockChips = [];
    for (let i = 0; i < ROCK_CHIP_COUNT; i++) {
      this.rockChips.push({
        active: false,
        x: 0,
        y: -10,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        rotX: 0,
        rotY: 0,
        rotZ: 0,
        vRotX: 0,
        vRotY: 0,
        vRotZ: 0,
        age: 0,
        life: 1,
        scale: 0,
        stratumTone: 0,
        bounces: 0,
      });
    }

    // Pre-allocated pool of ballistic volcanic spatter droplets & ultra-fine cinder sparks
    this.embers = [];
    for (let i = 0; i < EMBER_COUNT; i++) {
      this.embers.push({
        active: false,
        x: 0,
        y: OVERBURDEN_TOP_Y,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        age: 0,
        life: 1,
        heat: 0,
        scale: 0,
        seed: (i + 1) * 2.137,
        ballistic: i % 5 !== 0,
      });
    }

    // Pre-allocated pool of subtle backlit volcanic mineral fume / heat-shimmer wisps
    this.fumeWisps = [];
    for (let i = 0; i < FUME_WISP_COUNT; i++) {
      this.fumeWisps.push({
        active: false,
        x: 0,
        y: OVERBURDEN_TOP_Y,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        age: 0,
        life: 1,
        density: 0,
        underlitHeat: 0,
        scaleXZ: 0.06,
        scaleY: 0.08,
        yaw: 0,
        seed: (i + 1) * 3.719,
      });
    }

    // Optional deterministic pre-warm so Frame 0 opens as an active, sculpted specimen
    const preWarm = options.preWarmSec ?? 2.4;
    if (preWarm > 0) {
      const steps = Math.ceil(preWarm * 60);
      for (let s = 0; s < steps; s++) {
        this.step(1 / 60);
      }
      // Settle Bourdon needle smoothly onto initial boot pressure without artificial initial whip
      this.gaugeNeedleAngle = 2.18 - this.chamberPressure * 4.36;
      this.gaugeNeedleVel = 0;
    }
  }

  /** Directly commands target chamber pressure in [0, 1]. */
  setTargetPressure(pressure01: number): void {
    this.targetPressure = clamp(pressure01, 0, 1);
  }

  /** Adds a relative delta to target chamber pressure (used by vertical piston drag). */
  nudgePressure(delta: number): void {
    this.targetPressure = clamp(this.targetPressure + delta, 0, 1);
  }

  /** Enables or disables continuous hold-click hydraulic chamber pumping. */
  setHoldPump(active: boolean, ratePerSec = 0.42): void {
    this.isPumpingHold = active;
    this.holdPumpRate = ratePerSec;
  }

  /** Directly commands horizontal tectonic stress in [-1 (tension), +1 (compression)]. */
  setTargetCompression(compression: number): void {
    this.targetCompression = clamp(compression, -1, 1);
  }

  /** Adds a relative delta to horizontal tectonic stress (used by lateral clamp drag). */
  nudgeCompression(delta: number): void {
    this.targetCompression = clamp(this.targetCompression + delta, -1, 1);
  }

  /**
   * Direct tactile viscoplastic squish/poke on soft extruded lava pillows.
   * Cold quenched obsidian refuses deformation cleanly.
   */
  applySquishPoke(
    worldX: number,
    worldY: number,
    worldZ: number,
    strength: number,
    radius = 0.17
  ): void {
    this.lavaFlow.applySquishPoke(worldX, worldY, worldZ, strength, radius);
  }

  /**
   * Evaluates live top basalt crest surface elevation (including slab heave & dome tilt)
   * so continuous crest lava flows physically downhill off an arching laccolith dome!
   */
  evalLiveCrestSurfaceY(x: number, z: number): number {
    const baseY = evalBeddingPlaneY(STRATA_TIERS, x, z);
    const col = x < -0.35 ? 0 : x < 0 ? 1 : x < 0.35 ? 2 : 3;
    const slab = this.slabs[2 * SLAB_COLUMNS + col];
    const slopeY = Math.sin(slab.rotZ) * (x - (slab.restCenterX + slab.dx));
    return baseY + slab.dy + slopeY;
  }

  /**
   * Releases chamber pressure, rapidly quenches active dikes/sills/lobes toward
   * glossy black obsidian veins, and relaxes overburden plates cleanly for a new regime.
   */
  quenchAndReset(clearLobes = false): void {
    this.isPumpingHold = false;
    this.targetPressure = 0;
    this.chamberPressure *= 0.25;
    this.pressureSurge = 0;
    this.chamberSquishVel *= 0.2;
    this.lavaFlow.quench(clearLobes);

    for (let i = 0; i < this.dikes.length; i++) {
      const d = this.dikes[i];
      if (d.height > 0.08) {
        d.quenchedObsidian = Math.max(d.quenchedObsidian, 0.85);
      }
      d.temperature *= 0.18;
      d.coreTemp *= 0.25;
      d.reCrackPulse = 0;
      d.breachedCrest = false;
    }

    for (let i = 0; i < this.sills.length; i++) {
      const s = this.sills[i];
      if (s.halfWidth > 0.08) {
        s.quenchedObsidian = Math.max(s.quenchedObsidian, 0.85);
      }
      s.temperature *= 0.18;
      s.coreTemp *= 0.25;
      s.reCrackPulse = 0;
    }

    for (let i = 0; i < this.lobes.length; i++) {
      const l = this.lobes[i];
      if (clearLobes) {
        l.active = false;
        l.growth = 0;
      } else if (l.active) {
        // Quench extruded pahoehoe tongues straight toward glossy obsidian crust
        l.crustTemp = Math.min(l.crustTemp, 0.08);
        l.coreTemp = Math.min(l.coreTemp, 0.24);
        l.crackIntensity = 0;
        l.wrinkle = Math.min(1, l.wrinkle + 0.35);
      }
    }

    // Cool secondary hairline cracks immediately toward quenched dark mineral scars & snuff embers/fumes
    this.hairlineCrackHeat *= 0.16;
    this.emberSpawnAcc = 0;
    this.fumeSpawnAcc = 0;
    for (let i = 0; i < this.embers.length; i++) {
      const e = this.embers[i];
      if (e.active) {
        e.heat *= 0.22;
        e.age = Math.max(e.age, e.life * 0.76);
      }
    }
    for (let i = 0; i < this.fumeWisps.length; i++) {
      const fw = this.fumeWisps[i];
      if (fw.active) {
        fw.underlitHeat *= 0.15;
        fw.age = Math.max(fw.age, fw.life * 0.72);
      }
    }
  }

  /** Advances the coupled geomechanics, fracture, slab heave & thermal cooling model. */
  step(dtRaw: number): void {
    const dt = clamp(dtRaw, 0.0005, 0.05);
    this.simTimeSec += dt;

    if (this.isPumpingHold) {
      this.targetPressure = clamp(this.targetPressure + this.holdPumpRate * dt, 0, 1);
    }

    // 1. Smooth hydraulic pressure & mechanical screw-clamp response
    const pAlpha = 1 - Math.exp(-dt * 7.5);
    this.prevPressure = this.chamberPressure;
    this.chamberPressure = clamp(
      this.chamberPressure + (this.targetPressure - this.chamberPressure) * pAlpha,
      0,
      1
    );
    const dPdt = (this.chamberPressure - this.prevPressure) / dt;
    if (dPdt > 0.05) {
      this.pressureSurge = Math.min(1, this.pressureSurge + dPdt * dt * 2.8);
    } else {
      this.pressureSurge *= Math.exp(-dt * 2.4);
    }

    const cAlpha = 1 - Math.exp(-dt * 8.5);
    this.prevCompression = this.tectonicCompression;
    this.tectonicCompression = clamp(
      this.tectonicCompression + (this.targetCompression - this.tectonicCompression) * cAlpha,
      -1,
      1
    );
    const rawCompRate = (this.tectonicCompression - this.prevCompression) / dt;
    this.compressionRate += (rawCompRate - this.compressionRate) * (1 - Math.exp(-dt * 9.0));

    // Viscoplastic hydraulic squish oscillator: responds to rapid piston strokes & lateral jaw squeezes
    // with dense molten-taffy elasticity (zero jitter, decays smoothly at equilibrium)
    const squishDrive = dPdt * 0.65 + Math.max(0, rawCompRate) * 0.42;
    const squishAcc = -this.chamberSquish * 28.0 - this.chamberSquishVel * 6.8 + squishDrive * 5.2;
    this.chamberSquishVel += squishAcc * dt;
    this.chamberSquish = clamp(this.chamberSquish + this.chamberSquishVel * dt, -1, 1);

    // 2. Mechanical press kinematics (piston stroke + lateral screw-clamp travel & thread pitch)
    this.pistonTravel = this.chamberPressure * MAX_PISTON_TRAVEL;
    if (this.tectonicCompression <= 0) {
      this.platenOffset = -this.tectonicCompression * MAX_PLATEN_EXTENSION;
    } else {
      this.platenOffset = -this.tectonicCompression * MAX_PLATEN_COMPRESSION;
    }
    // Exact ACME thread lead coupling (pitch = 0.048 m/rev -> 1 full turn per 4.8 cm travel)
    this.clampScrewAngle = (-this.platenOffset / ACME_THREAD_PITCH) * Math.PI * 2;

    // 3. Andersonian stress regime partition (extensional dikes vs. compressional sills)
    this.sillFraction = computeSillFraction(this.tectonicCompression);
    const dikeFraction = 1 - this.sillFraction;
    const P = this.chamberPressure;
    const c = this.tectonicCompression;

    // 4. Vertical Dike Propagation, Aperture & Thermal Cooling
    let maxDikeH = 0;
    for (let i = 0; i < this.dikes.length; i++) {
      const d = this.dikes[i];
      const isCentral = i === 0;
      const flankPenalty = isCentral ? 0.0 : 0.10;
      const pCrit = 0.12 + flankPenalty + Math.max(0, c + 0.25) * 0.26;
      const overP = Math.max(0, P - pCrit) / Math.max(0.18, 1 - pCrit);

      // Under strong compression (high sillFraction), vertical dikes arrest near lower/mid bedding
      // and feed sideways into horizontal sills; under tension they shoot through the crest!
      const ceilingFrac = isCentral
        ? clamp(0.32 + dikeFraction * 0.74, 0.30, 1.06)
        : clamp(0.18 + dikeFraction * 0.84, 0.16, 1.02);
      const targetHeight = overP > 0 ? OVERBURDEN_HEIGHT * ceilingFrac * Math.pow(overP, 0.72) : 0;

      // Dikes climb crisply when pressurized; when pressure drops, molten magma FREEZES IN PLACE
      // inside the fractured rock as a solidifying dark obsidian intrusive vein (only slight thermal
      // contraction, NEVER draining away like water!). When switching to compressional clamps while
      // still pressurized, lateral rock jaws squeeze the dike narrower and redirect melt into sills.
      if (targetHeight > d.height) {
        const climbRate = (1.15 + 1.55 * dikeFraction) * dt;
        d.height = Math.min(targetHeight, d.height + (targetHeight - d.height) * Math.min(1, climbRate * 3.4) + 0.085 * dt * overP);
      } else if (P < 0.22 || this.targetPressure < P - 0.04) {
        // Real volcanic cooling: depressurizing magma inside cold rock cracks solidifies IN PLACE
        // with only minimal thermal contraction (~2-3%/s while still liquid, zero once crusted!)
        const liquidShrink = Math.max(0, 1 - d.quenchedObsidian) * smoothstep(0.18, 0.70, d.temperature);
        d.height = Math.max(targetHeight, d.height * Math.exp(-dt * 0.045 * liquidShrink));
        if (d.height < 0.005) d.height = 0;
      } else {
        // Under active pressure + compressional switch, narrow & shorten gracefully toward sill ceiling
        d.height += (targetHeight - d.height) * (1 - Math.exp(-dt * 1.45));
      }

      // Aperture widens sharply in extensional tension and gets squeezed tight under compression
      const lateralAllowance = clamp(0.35 + (1 - c) * 0.52, 0.10, 1.15);
      const targetAperture =
        (isCentral ? 0.088 : 0.058) *
        Math.pow(overP, 0.85) *
        (0.20 + 0.80 * dikeFraction) *
        lateralAllowance;
      const apertureRate = targetAperture > d.aperture ? 5.0 : 2.8;
      d.aperture += (targetAperture - d.aperture) * (1 - Math.exp(-dt * apertureRate));
      d.aperture = clamp(d.aperture, 0, 0.105);

      // Two-layer thermal cooling & live obsidian re-cracking:
      // Outer skin (d.temperature) cools faster (~4-7s) into silvery-obsidian glass, while insulated
      // core (d.coreTemp) retains cherry-orange heat much longer (~10-18s) inside cooling cracks!
      const activeFlowHeat = clamp(overP * (0.55 + 0.55 * dikeFraction), 0, 1);
      if (activeFlowHeat > d.coreTemp) {
        const reCrackBoost = d.quenchedObsidian * clamp((activeFlowHeat - d.temperature) * 2.6, 0, 1);
        d.reCrackPulse = Math.min(
          1,
          d.reCrackPulse + reCrackBoost * dt * 8.0 + (this.pressureSurge + Math.max(0, this.compressionRate) * 0.45) * 0.90 * dt
        );
        d.coreTemp += (activeFlowHeat - d.coreTemp) * (1 - Math.exp(-dt * 4.5));
      } else {
        const coolK = 0.16 + 0.34 * (1 - P);
        d.coreTemp = Math.max(0, d.coreTemp - (0.045 + 0.19 * d.coreTemp * d.coreTemp) * coolK * dt);
      }

      const targetSkin = clamp(d.coreTemp * (0.72 + 0.28 * overP) + d.reCrackPulse * 0.38, 0, 1);
      if (targetSkin > d.temperature) {
        d.temperature += (targetSkin - d.temperature) * (1 - Math.exp(-dt * 5.0));
      } else {
        // Radiative T^4-like surface chill forms silvery-obsidian skin well ahead of core solidification
        const t2 = d.temperature * d.temperature;
        d.temperature = Math.max(0, d.temperature - (0.095 + 0.44 * t2) * dt);
      }
      d.reCrackPulse *= Math.exp(-dt * 1.35);

      if (d.height > 0.08 && d.temperature < 0.42) {
        d.quenchedObsidian = Math.min(1, d.quenchedObsidian + dt * 0.42);
      } else if (d.temperature > 0.74) {
        d.quenchedObsidian = Math.max(0, d.quenchedObsidian - dt * 0.45);
      }

      d.breachedCrest = d.height >= OVERBURDEN_HEIGHT * 0.78 && d.aperture > 0.015 && P > 0.32;
      if (d.height > maxDikeH) maxDikeH = d.height;
    }
    this.activeDikeHeight = clamp(maxDikeH, 0, OVERBURDEN_HEIGHT + 0.06);

    // 5. Horizontal Sill Intrusion along Sedimentary Bedding Planes
    for (let i = 0; i < this.sills.length; i++) {
      const s = this.sills[i];
      const isLower = i === 0;
      const pCrit = (isLower ? 0.14 : 0.24) + Math.max(0, 0.25 - c) * 0.24;
      const overP = Math.max(0, P - pCrit) / Math.max(0.18, 1 - pCrit);

      // Horizontal sills grow strongly under compressional clamping (high sillFraction)
      const sillAuthority = isLower
        ? clamp(0.16 + this.sillFraction * 0.94, 0.16, 1.0)
        : clamp(0.06 + this.sillFraction * 0.96, 0.06, 1.0);

      const targetHalfW =
        overP > 0 ? (CORE_HALF_W - 0.01) * sillAuthority * Math.pow(overP, 0.68) : 0;
      const targetThick =
        (isLower ? 0.118 : 0.086) * Math.pow(overP, 0.88) * Math.pow(this.sillFraction, 0.95);

      if (targetHalfW > s.halfWidth) {
        s.halfWidth += (targetHalfW - s.halfWidth) * (1 - Math.exp(-dt * 3.1));
      } else if (P < 0.22 || this.targetPressure < P - 0.04) {
        // Horizontal sills ALSO freeze in place as solidified basaltic/obsidian sheets on depressurization!
        const liquidShrink = Math.max(0, 1 - s.quenchedObsidian) * smoothstep(0.18, 0.70, s.temperature);
        s.halfWidth = Math.max(targetHalfW, s.halfWidth * Math.exp(-dt * 0.045 * liquidShrink));
        if (s.halfWidth < 0.005) s.halfWidth = 0;
      } else {
        s.halfWidth += (targetHalfW - s.halfWidth) * (1 - Math.exp(-dt * 1.3));
      }

      const thickRate = targetThick > s.thickness ? 4.4 : 2.6;
      s.thickness += (targetThick - s.thickness) * (1 - Math.exp(-dt * thickRate));
      s.thickness = clamp(s.thickness, 0, isLower ? 0.125 : 0.095);

      const activeHeat = clamp(overP * (0.40 + 0.65 * this.sillFraction), 0, 1);
      if (activeHeat > s.coreTemp) {
        const reCrackBoost = s.quenchedObsidian * clamp((activeHeat - s.temperature) * 2.6, 0, 1);
        s.reCrackPulse = Math.min(1, s.reCrackPulse + reCrackBoost * dt * 7.5 + this.pressureSurge * 0.85 * dt);
        s.coreTemp += (activeHeat - s.coreTemp) * (1 - Math.exp(-dt * 4.4));
      } else {
        const coolK = 0.16 + 0.34 * (1 - P);
        s.coreTemp = Math.max(0, s.coreTemp - (0.045 + 0.18 * s.coreTemp * s.coreTemp) * coolK * dt);
      }

      const targetSkin = clamp(s.coreTemp * (0.74 + 0.26 * overP) + s.reCrackPulse * 0.38, 0, 1);
      if (targetSkin > s.temperature) {
        s.temperature += (targetSkin - s.temperature) * (1 - Math.exp(-dt * 4.8));
      } else {
        const t2 = s.temperature * s.temperature;
        s.temperature = Math.max(0, s.temperature - (0.095 + 0.42 * t2) * dt);
      }
      s.reCrackPulse *= Math.exp(-dt * 1.35);

      if (s.halfWidth > 0.16 && (s.thickness > 0.014 || s.quenchedObsidian > 0.05) && s.temperature < 0.42) {
        s.quenchedObsidian = Math.min(1, s.quenchedObsidian + dt * 0.42);
      } else if (s.temperature > 0.74) {
        s.quenchedObsidian = Math.max(0, s.quenchedObsidian - dt * 0.55);
      }
    }

    // 6. Interlocking 12-Slab Overburden Kinematics (Wedging, Laccolith Dome Heave & Platen Bounds)
    const centerAp = this.dikes[0].aperture;
    const leftAp = this.dikes[1].aperture;
    const rightAp = this.dikes[2].aperture;
    const lowerSillT = this.sills[0].thickness;
    const upperSillT = this.sills[1].thickness;
    const lowerSillFrac = this.sills[0].halfWidth / CORE_HALF_W;
    const upperSillFrac = this.sills[1].halfWidth / CORE_HALF_W;

    // Basal chamber pressure cushion adds subtle elastic dome lift across Tier 0 under high compression
    const basalLift = P * (0.012 + 0.022 * this.sillFraction);
    // Strict lateral containment inside the left/right forged-iron platens (inner platen face at ±(CORE_HALF_W + platenOffset + 0.004))
    const maxOuterEdgeX = CORE_HALF_W + this.platenOffset;

    let maxHeave = 0;

    for (let i = 0; i < this.slabs.length; i++) {
      const slab = this.slabs[i];
      const tier = slab.tier;
      const col = slab.col;

      const colLeftRest = COLUMN_BOUNDARIES_X[col];
      const colRightRest = COLUMN_BOUNDARIES_X[col + 1];
      const halfW = 0.5 * (colRightRest - colLeftRest);
      const halfH = 0.5 * (TIER_BOUNDARIES_Y[tier + 1] - TIER_BOUNDARIES_Y[tier]);
      const effHalfH = halfH + 0.009; // includes bedding undulation allowance

      // Height-gated dike reach for this tier (so upper slabs wedge only once dikes reach them)
      const tierBaseH = TIER_BOUNDARIES_Y[tier] - OVERBURDEN_BOTTOM_Y;
      const centerReach = smoothstep(tierBaseH - 0.08, tierBaseH + 0.22, this.dikes[0].height);
      const leftReach = smoothstep(tierBaseH - 0.08, tierBaseH + 0.22, this.dikes[1].height);
      const rightReach = smoothstep(tierBaseH - 0.08, tierBaseH + 0.22, this.dikes[2].height);

      // Dome radial profile: center columns (1, 2) dome highest; outer columns (0, 3) shoulder lower
      const radialNorm = Math.abs(slab.restCenterX) / CORE_HALF_W; // ~0.22 inner, ~0.72 outer
      const domeProfile = 1.0 - 0.44 * radialNorm * radialNorm;
      const lowerSillSupport = smoothstep(radialNorm * 0.65, radialNorm * 0.65 + 0.28, lowerSillFrac + 0.15);
      const upperSillSupport = smoothstep(radialNorm * 0.65, radialNorm * 0.65 + 0.28, upperSillFrac + 0.12);

      // Anticlinal dome outward tilt (left slabs tilt CCW +rotZ, right slabs tilt CW -rotZ)
      const sideSign = col < 2 ? 1 : -1;
      const isOuter = col === 0 || col === 3;
      const domeTiltMag =
        (lowerSillT * (tier >= 1 ? 0.92 : 0.18) + upperSillT * (tier >= 2 ? 0.78 : 0.12)) *
        (isOuter ? 0.88 : 0.56);
      const wedgeTiltMag =
        (centerAp * centerReach * (isOuter ? 0.42 : 0.62) +
          (col === 0 ? leftAp * leftReach : col === 3 ? rightAp * rightReach : 0) * 0.58) *
        (0.46 + 0.30 * tier);
      // Outer slabs held by steel platens stay within physically realistic tilt (< 6.5 deg)
      const maxTilt = isOuter ? 0.112 : 0.135;
      const targetRotZ = clamp(sideSign * (domeTiltMag + wedgeTiltMag), -maxTilt, maxTilt);

      // Target lateral displacement from dike wedging + slight inward elastic compression
      const elasticSqueeze = Math.max(0, c) * MAX_PLATEN_COMPRESSION * (slab.restCenterX / CORE_HALF_W);
      let targetDx = -elasticSqueeze;
      if (col === 0) {
        targetDx -= centerAp * 0.50 * centerReach + leftAp * 0.78 * leftReach;
      } else if (col === 1) {
        targetDx -= centerAp * 0.52 * centerReach;
      } else if (col === 2) {
        targetDx += centerAp * 0.52 * centerReach;
      } else {
        targetDx += centerAp * 0.50 * centerReach + rightAp * 0.78 * rightReach;
      }

      // Compute rotated outer corner horizontal reach so tilted slabs NEVER clip into lateral platens
      const targetRotReachX = halfW * Math.cos(targetRotZ) + effHalfH * Math.abs(Math.sin(targetRotZ));
      if (col === 0) {
        const minAllowedDx = -maxOuterEdgeX + targetRotReachX - slab.restCenterX;
        if (targetDx < minAllowedDx) targetDx = minAllowedDx;
      } else if (col === 3) {
        const maxAllowedDx = maxOuterEdgeX - targetRotReachX - slab.restCenterX;
        if (targetDx > maxAllowedDx) targetDx = maxAllowedDx;
      }
      targetDx = clamp(targetDx, -0.14, 0.14);

      let targetDy = basalLift * domeProfile;
      if (tier >= 1) {
        targetDy += lowerSillT * domeProfile * (0.45 + 0.55 * lowerSillSupport);
      }
      if (tier >= 2) {
        targetDy += upperSillT * domeProfile * (0.45 + 0.55 * upperSillSupport);
      }
      // Mild upward shoulder lift during vigorous extensional dike wedging
      targetDy += centerAp * 0.22 * centerReach * (tier === 2 ? 1.0 : tier === 1 ? 0.55 : 0.2);
      // Ensure Tier 0 lowest rotated corner rests cleanly atop the steel chamber roof (never dips below -0.22)
      if (tier === 0) {
        const cornerLift = halfW * Math.abs(Math.sin(targetRotZ)) + halfH * (Math.cos(targetRotZ) - 1);
        targetDy = Math.max(targetDy, Math.max(0, cornerLift));
      }
      targetDy = clamp(targetDy, 0, MAX_HEAVE_DISPLACEMENT);

      // Overdamped spring-damper integration (rock mass inertia, zero oscillation jitter)
      const stiffness = 34.0;
      const damping = 11.6;
      const accX = (targetDx - slab.dx) * stiffness - slab.velX * damping;
      const accY = (targetDy - slab.dy) * stiffness - slab.velY * damping;
      const accR = (targetRotZ - slab.rotZ) * (stiffness * 0.85) - slab.velRotZ * damping;

      slab.velX += accX * dt;
      slab.velY += accY * dt;
      slab.velRotZ += accR * dt;

      slab.dx += slab.velX * dt;
      slab.dy = clamp(slab.dy + slab.velY * dt, 0, MAX_HEAVE_DISPLACEMENT);
      slab.rotZ = clamp(slab.rotZ + slab.velRotZ * dt, -maxTilt, maxTilt);

      // Hard physical clamp against steel lateral platens accounting for rotated slab corners!
      const rotReachX = halfW * Math.cos(slab.rotZ) + effHalfH * Math.abs(Math.sin(slab.rotZ));
      if (col === 0) {
        const minAllowedDx = Math.max(-maxOuterEdgeX - colLeftRest, -maxOuterEdgeX + rotReachX - slab.restCenterX);
        if (slab.dx < minAllowedDx) {
          slab.dx = minAllowedDx;
          if (slab.velX < 0) slab.velX = 0;
        }
      }
      if (col === 3) {
        const maxAllowedDx = Math.min(maxOuterEdgeX - colRightRest, maxOuterEdgeX - rotReachX - slab.restCenterX);
        if (slab.dx > maxAllowedDx) {
          slab.dx = maxAllowedDx;
          if (slab.velX > 0) slab.velX = 0;
        }
      }
      // Hard floor clamp on Tier 0 so rotated bottom corners never sink below CHAMBER_ROOF_Y into casing walls
      if (tier === 0) {
        const minRoofDy = Math.max(0, halfW * Math.abs(Math.sin(slab.rotZ)) + halfH * (Math.cos(slab.rotZ) - 1));
        if (slab.dy < minRoofDy) {
          slab.dy = minRoofDy;
          if (slab.velY < 0) slab.velY = 0;
        }
      }

      // Subtle Z-breathing & pitch jostle on high pressure
      slab.dz = (col === 1 || col === 2 ? 0.005 : -0.003) * P * Math.sin(tier * 1.7 + col);
      slab.rotX = ((col % 2 === 0 ? 1 : -1) * 0.012 * P * (tier + 1)) / 3;

      // Radiant fracture-wall seam heat absorbed by this slab
      const adjDikeHeat = Math.max(
        (col === 1 || col === 2 ? this.dikes[0].temperature * centerReach : 0),
        (col === 0 || col === 1 ? this.dikes[1].temperature * leftReach : 0),
        (col === 2 || col === 3 ? this.dikes[2].temperature * rightReach : 0)
      );
      const adjSillHeat = Math.max(
        tier <= 1 ? this.sills[0].temperature * lowerSillSupport : 0,
        tier >= 1 ? this.sills[1].temperature * upperSillSupport : 0
      );
      const targetHeat = clamp(Math.max(adjDikeHeat, adjSillHeat) * 0.95 + P * 0.14, 0, 1);
      slab.seamHeat += (targetHeat - slab.seamHeat) * (1 - Math.exp(-dt * 4.0));

      if (slab.dy > maxHeave) maxHeave = slab.dy;
    }
    this.heaveDisplacement = clamp(maxHeave, 0, MAX_HEAVE_DISPLACEMENT);

    // 6b. Secondary Hairline Pressure-Crack Network Dilation, Internal Radiance & Bourdon Needle Dynamics
    const maxAperture = Math.max(this.dikes[0].aperture, this.dikes[1].aperture, this.dikes[2].aperture);
    const maxSillT = Math.max(this.sills[0].thickness, this.sills[1].thickness);
    const fractureDrive = clamp(
      P * 0.56 +
        (maxAperture / 0.082) * 0.42 +
        (maxSillT / 0.11) * 0.36 +
        this.pressureSurge * 0.34,
      0,
      1
    );
    if (fractureDrive > this.hairlineCrackPeak) {
      this.hairlineCrackPeak = Math.min(1, this.hairlineCrackPeak + (fractureDrive - this.hairlineCrackPeak) * (1 - Math.exp(-dt * 4.2)));
    }
    const crackFloor = Math.min(0.42, this.hairlineCrackPeak * 0.42);
    const targetOpen = Math.max(crackFloor, fractureDrive);
    const openRate = targetOpen > this.hairlineCrackOpenness ? 5.2 : 1.8;
    this.hairlineCrackOpenness = clamp(
      this.hairlineCrackOpenness + (targetOpen - this.hairlineCrackOpenness) * (1 - Math.exp(-dt * openRate)),
      0,
      1
    );

    const activeIntrusionTemp = Math.max(
      this.dikes[0].temperature,
      this.dikes[1].temperature,
      this.dikes[2].temperature,
      this.sills[0].temperature,
      this.sills[1].temperature
    );
    const targetCrackHeat = clamp(
      activeIntrusionTemp * (0.48 + 0.52 * P) + this.pressureSurge * 0.38,
      0,
      1
    );
    const heatRate = targetCrackHeat > this.hairlineCrackHeat ? 4.8 : 2.1;
    this.hairlineCrackHeat = clamp(
      this.hairlineCrackHeat + (targetCrackHeat - this.hairlineCrackHeat) * (1 - Math.exp(-dt * heatRate)),
      0,
      1
    );

    // Expressive Bourdon pressure gauge needle (underdamped spring + hydraulic peak flutter)
    const targetGaugeAngle = 2.18 - P * 4.36;
    const flutterAmp = (this.pressureSurge * 0.042 + Math.max(0, P - 0.62) * 0.036) * (0.6 + 0.4 * Math.sin(this.simTimeSec * 19.3));
    const flutter = Math.sin(this.simTimeSec * 43.7) * flutterAmp;
    const gaugeAcc = (targetGaugeAngle + flutter - this.gaugeNeedleAngle) * 86.0 - this.gaugeNeedleVel * 12.2;
    this.gaugeNeedleVel += gaugeAcc * dt;
    this.gaugeNeedleAngle = clamp(this.gaugeNeedleAngle + this.gaugeNeedleVel * dt, -2.30, 2.30);

    // 7. Continuous 2D Viscoplastic Bingham-Fluid Lava Mantle & Tracked Breakout Toes
    this.scratchDikeHeights[0] = this.dikes[0].height;
    this.scratchDikeHeights[1] = this.dikes[1].height;
    this.scratchDikeHeights[2] = this.dikes[2].height;
    this.scratchDikeApertures[0] = this.dikes[0].aperture;
    this.scratchDikeApertures[1] = this.dikes[1].aperture;
    this.scratchDikeApertures[2] = this.dikes[2].aperture;
    this.scratchDikeTemps[0] = this.dikes[0].temperature;
    this.scratchDikeTemps[1] = this.dikes[1].temperature;
    this.scratchDikeTemps[2] = this.dikes[2].temperature;
    this.scratchDikeBreached[0] = this.dikes[0].breachedCrest;
    this.scratchDikeBreached[1] = this.dikes[1].breachedCrest;
    this.scratchDikeBreached[2] = this.dikes[2].breachedCrest;
    this.scratchSillHalfWidths[0] = this.sills[0].halfWidth;
    this.scratchSillHalfWidths[1] = this.sills[1].halfWidth;
    this.scratchSillThicknesses[0] = this.sills[0].thickness;
    this.scratchSillThicknesses[1] = this.sills[1].thickness;
    this.scratchSillTemps[0] = this.sills[0].temperature;
    this.scratchSillTemps[1] = this.sills[1].temperature;

    this.lavaStepParams.chamberPressure = this.chamberPressure;
    this.lavaStepParams.pressureSurge = this.pressureSurge;
    this.lavaStepParams.compressionRate = this.compressionRate;
    this.lavaStepParams.sillFraction = this.sillFraction;
    this.lavaStepParams.simTimeSec = this.simTimeSec;

    // Fresh cauldron pressure surge or inward clamp squeeze violently re-cracks hardened obsidian crust!
    const reCrackImpulse =
      Math.max(0, this.pressureSurge - 0.14) * 1.45 + Math.max(0, this.compressionRate - 0.12) * 1.15;
    if (reCrackImpulse > 0.02 && this.lavaFlow.activeCellCount > 0) {
      this.lavaFlow.reCrackCooledCrust(reCrackImpulse * dt * 7.5);
    }

    this.lavaFlow.step(dt, this.lavaStepParams);

    this.updatePahoehoeLobes(dt);

    // 8. Dislodged Angular Basalt/Tuff Spall Chips, Ballistic Spatter & Volcanic Fume Wisps (Zero Alloc)
    this.updateRockChips(dt);
    this.updateEmbers(dt);
    this.updateFumeWisps(dt);

    // Snapshot apertures/heights/thicknesses for next tick's brittle fracture-snap spall detection
    for (let i = 0; i < 3; i++) {
      this.prevDikeApertures[i] = this.dikes[i].aperture;
      this.prevDikeHeights[i] = this.dikes[i].height;
    }
    for (let i = 0; i < 2; i++) this.prevSillThicknesses[i] = this.sills[i].thickness;
  }

  private updatePahoehoeLobes(dt: number): void {
    const P = this.chamberPressure;
    this.lobeSpawnCooldown = Math.max(0, this.lobeSpawnCooldown - dt);

    // Spawn fresh viscous magma tongues across 3 physical vent families:
    //  1. Crest dike pahoehoe spillovers draping over upper basalt lips
    //  2. Front/back vertical dike face-mouth magma pillows bulging proud of clefts
    //  3. Compressional horizontal sill bedding-plane flank beads & overhanging tongues
    if (this.lobeSpawnCooldown <= 0 && P > 0.34) {
      let spawned = false;
      let activeCrestLobes = 0;
      let activeFaceLobes = 0;
      let activeFlankLobes = 0;
      for (let k = 0; k < this.lobes.length; k++) {
        const lk = this.lobes[k];
        if (!lk.active) continue;
        if (lk.ventType === 'crest-dike') activeCrestLobes++;
        else if (lk.ventType === 'face-dike') activeFaceLobes++;
        else activeFlankLobes++;
      }

      // Interleave 2-3 sparse slumped vertical face-cleft ooze drips organically alongside rich crest spillovers
      const wantSparseFaceDrip = activeFaceLobes < 3 && this.lobeSpawnCursor % 5 === 2;
      if (wantSparseFaceDrip) {
        for (let i = 0; i < this.dikes.length; i++) {
          const d = this.dikes[i];
          if (d.height > 0.40 && d.aperture > 0.016 && d.temperature > 0.42) {
            this.spawnLobe('face-dike', i);
            spawned = true;
            break;
          }
        }
      }

      // Priority 1: Extensional crest dike braided pahoehoe spillovers (star of the top basalt lip!)
      if (!spawned && activeCrestLobes < 22) {
        for (let i = 0; i < this.dikes.length; i++) {
          const d = this.dikes[i];
          if (d.breachedCrest && d.temperature > 0.38) {
            this.spawnLobe('crest-dike', i);
            spawned = true;
            break;
          }
        }
      }

      // Priority 2: Sparse slumped front/rear vertical dike fissure-lip tongues (max 4 organically spaced drips, NEVER stacked beads!)
      if (!spawned && activeFaceLobes < 4) {
        for (let i = 0; i < this.dikes.length; i++) {
          const d = this.dikes[i];
          if (d.height > 0.40 && d.aperture > 0.016 && d.temperature > 0.42) {
            this.spawnLobe('face-dike', i);
            spawned = true;
            break;
          }
        }
      }

      // Priority 3: Compressional bedding-plane sill side-ooze pillows & dripping flank beads
      if (!spawned && activeFlankLobes < 12) {
        for (let i = 0; i < this.sills.length; i++) {
          const s = this.sills[i];
          if (s.thickness > 0.024 && s.halfWidth > 0.34 && s.temperature > 0.40) {
            this.spawnLobe('flank-sill', i);
            spawned = true;
            break;
          }
        }
      }

      if (spawned) {
        this.lobeSpawnCooldown = clamp(0.56 - P * 0.28, 0.22, 0.62);
      }
    }

    const maxPressX = CORE_HALF_W + this.platenOffset - 0.045;
    const maxPressY = OVERBURDEN_TOP_Y + MAX_HEAVE_DISPLACEMENT + 0.028;

    // Update all active extruded lobes: anchor tracking, viscous spread, blackbody cooling & re-cracking
    for (let i = 0; i < this.lobes.length; i++) {
      const lobe = this.lobes[i];
      if (!lobe.active) continue;

      lobe.ageSec += dt;

      // Determine whether this lobe's feeder vent is currently supplying hot pressurized magma
      let ventOverpressure = 0;
      let ventTemp = 0;
      let parentSlabDy = 0;
      let parentSlabDx = 0;
      let parentRotSlopeY = 0;

      if (lobe.ventType === 'crest-dike') {
        const d = this.dikes[lobe.ventIndex];
        ventOverpressure = d.breachedCrest ? clamp((P - 0.30) * 1.4, 0, 1) : 0;
        ventTemp = d.temperature;
        const col = lobe.localOffsetX < -0.35 ? 0 : lobe.localOffsetX < 0 ? 1 : lobe.localOffsetX < 0.35 ? 2 : 3;
        const slab = this.slabs[2 * SLAB_COLUMNS + col];
        parentSlabDy = slab.dy;
        parentSlabDx = slab.dx;
        parentRotSlopeY = Math.sin(slab.rotZ) * (lobe.localOffsetX - slab.restCenterX);
      } else if (lobe.ventType === 'face-dike') {
        const d = this.dikes[lobe.ventIndex];
        const colBoundaryIdx = lobe.ventIndex === 0 ? 2 : lobe.ventIndex === 1 ? 1 : 3;
        const yRel = clamp(lobe.localOffsetY, 0.14, OVERBURDEN_HEIGHT - 0.08);
        const tierIdx = yRel < 0.29 ? 0 : yRel < 0.58 ? 1 : 2;
        const sL = this.slabs[tierIdx * SLAB_COLUMNS + (colBoundaryIdx - 1)];
        const sR = this.slabs[tierIdx * SLAB_COLUMNS + colBoundaryIdx];
        ventOverpressure =
          d.height >= yRel && d.aperture > 0.010 ? clamp((P - 0.28) * 1.38 * (1 - this.sillFraction * 0.55), 0, 1) : 0;
        ventTemp = d.temperature;
        parentSlabDx = 0.5 * (sL.dx + sR.dx);
        parentSlabDy = 0.5 * (sL.dy + sR.dy);
        parentRotSlopeY = 0;
      } else {
        const s = this.sills[lobe.ventIndex];
        ventOverpressure = s.thickness > 0.020 ? clamp((P - 0.26) * 1.35 * this.sillFraction, 0, 1) : 0;
        ventTemp = s.temperature;
        const tierBelow = lobe.ventIndex;
        const tierAbove = lobe.ventIndex + 1;
        const col = lobe.localOffsetX < -0.35 ? 0 : lobe.localOffsetX < 0 ? 1 : lobe.localOffsetX < 0.35 ? 2 : 3;
        const slabBelow = this.slabs[tierBelow * SLAB_COLUMNS + col];
        const slabAbove = this.slabs[tierAbove * SLAB_COLUMNS + col];
        parentSlabDy = 0.5 * (slabBelow.dy + slabAbove.dy);
        parentSlabDx = 0.5 * (slabBelow.dx + slabAbove.dx);
        parentRotSlopeY = Math.sin(0.5 * (slabBelow.rotZ + slabAbove.rotZ)) * (lobe.localOffsetX - slabBelow.restCenterX);
      }

      // Viscous inflation & sluggish gravitational pahoehoe creep while hot and fed
      const fluidity = smoothstep(0.18, 0.85, lobe.coreTemp);
      if (ventOverpressure > 0.05 && lobe.growth < 1.0) {
        const growStep = (0.40 + 0.54 * ventOverpressure) * (0.35 + 0.65 * fluidity) * dt;
        lobe.growth = Math.min(1.0, lobe.growth + growStep);
        if (lobe.ventType === 'face-dike') {
          // Sag gently downward & pillow slightly proud over the vertical cleft lip
          lobe.localOffsetY = clamp(lobe.localOffsetY + lobe.flowY * growStep * 0.026, 0.12, OVERBURDEN_HEIGHT - 0.05);
          lobe.localOffsetZ += lobe.flowZ * growStep * 0.016;
          lobe.localOffsetX += lobe.flowX * growStep * 0.014;
        } else {
          lobe.localOffsetX += lobe.flowX * growStep * 0.048;
          lobe.localOffsetY += lobe.flowY * growStep * 0.016;
          lobe.localOffsetZ += lobe.flowZ * growStep * 0.026;
        }
      }

      // Sync world coordinates strictly to the moving overburden slab & press envelope (zero floating/clipping!)
      if (lobe.ventType === 'crest-dike') {
        const baseY = evalBeddingPlaneY(STRATA_TIERS, lobe.localOffsetX, lobe.localOffsetZ);
        lobe.posX = clamp(lobe.localOffsetX + parentSlabDx, -maxPressX, maxPressX);
        lobe.posY = clamp(baseY + parentSlabDy + parentRotSlopeY + lobe.localOffsetY, OVERBURDEN_TOP_Y - 0.03, maxPressY);
        lobe.posZ = clamp(lobe.localOffsetZ, -CORE_HALF_D + 0.05, CORE_HALF_D - 0.05);
      } else if (lobe.ventType === 'face-dike') {
        const colBoundaryIdx = lobe.ventIndex === 0 ? 2 : lobe.ventIndex === 1 ? 1 : 3;
        const d = this.dikes[lobe.ventIndex];
        const zSign = lobe.localOffsetZ >= 0 ? 1 : -1;
        const zFace = zSign * CORE_HALF_D;
        const yRest = OVERBURDEN_BOTTOM_Y + lobe.localOffsetY;
        const seamX = evalColumnSeamX(colBoundaryIdx, yRest, zFace);
        // When compressional clamping seals the vertical dike shut, tuck face drips cleanly back into the seam!
        const closedPinch = this.sillFraction > 0.60 && d.aperture < 0.014 ? 0.022 : 0;
        lobe.posX = clamp(seamX + lobe.localOffsetX + parentSlabDx, -maxPressX, maxPressX);
        lobe.posY = clamp(yRest + parentSlabDy, CHAMBER_ROOF_Y + 0.07, maxPressY - 0.03);
        lobe.posZ = clamp(lobe.localOffsetZ - zSign * closedPinch, -(CORE_HALF_D + 0.016), CORE_HALF_D + 0.016);
      } else {
        const bedY = evalBeddingPlaneY(lobe.ventIndex + 1, lobe.localOffsetX, lobe.localOffsetZ);
        lobe.posX = clamp(lobe.localOffsetX + parentSlabDx, -maxPressX, maxPressX);
        lobe.posY = clamp(bedY + parentSlabDy + parentRotSlopeY + lobe.localOffsetY, CHAMBER_ROOF_Y + 0.07, maxPressY - 0.03);
        lobe.posZ = clamp(lobe.localOffsetZ, -(CORE_HALF_D + 0.022), CORE_HALF_D + 0.022);
      }

      // Live Cooling & Obsidian Re-Cracking Dynamics:
      // Outer skin cools quickly via radiative + air cooling into glossy jet-black obsidian (~5-7s)
      // while core stays warmer longer; a fresh pressure surge fractures the dark obsidian skin!
      const freshFeed = ventOverpressure * ventTemp;
      const surgeCrack =
        (this.pressureSurge * 1.48 + Math.max(0, freshFeed - lobe.crustTemp) * 0.96) *
        smoothstep(0.02, 0.48, 0.55 - lobe.crustTemp);

      if (surgeCrack > 0.04 && P > 0.35) {
        lobe.crackIntensity = Math.min(1.0, lobe.crackIntensity + surgeCrack * dt * 3.8);
        lobe.coreTemp = Math.min(0.96, lobe.coreTemp + surgeCrack * dt * 0.85);
        lobe.wrinkle = Math.min(1.0, lobe.wrinkle + dt * 0.30);
      } else {
        lobe.crackIntensity *= Math.exp(-dt * 0.72);
      }

      // Outer crust cools strongly into glossy volcanic obsidian over ~4-6s when unpressurized,
      // while forming dramatic tearing dark crust islands over hot glowing seams when fed
      const crustFloor = clamp(freshFeed * (0.48 - lobe.growth * 0.16) + 0.02, 0.02, 0.90);
      const crustCoolRate =
        (0.118 + 0.24 * lobe.crustTemp * lobe.crustTemp) * (1.0 - 0.35 * freshFeed);
      if (freshFeed > lobe.crustTemp && lobe.growth < 0.72) {
        lobe.crustTemp += (freshFeed * 0.90 - lobe.crustTemp) * (1 - Math.exp(-dt * 2.2));
      } else if (lobe.crustTemp < crustFloor) {
        lobe.crustTemp += (crustFloor - lobe.crustTemp) * (1 - Math.exp(-dt * 1.8));
      } else {
        lobe.crustTemp = Math.max(crustFloor, lobe.crustTemp - crustCoolRate * dt);
      }

      // Core cools more slowly than crust so fresh cracks reveal glowing cinnabar-amber interior
      const coreFloor = clamp(freshFeed * 0.74 + 0.03, 0.03, 0.98);
      const coreCoolRate = (0.062 + 0.14 * lobe.coreTemp * lobe.coreTemp) * (1.0 - 0.65 * freshFeed);
      if (freshFeed > lobe.coreTemp && lobe.growth < 0.85) {
        lobe.coreTemp += (freshFeed - lobe.coreTemp) * (1 - Math.exp(-dt * 1.8));
      } else if (lobe.coreTemp < coreFloor) {
        lobe.coreTemp += (coreFloor - lobe.coreTemp) * (1 - Math.exp(-dt * 1.6));
      } else {
        lobe.coreTemp = Math.max(coreFloor, lobe.coreTemp - coreCoolRate * dt);
      }

      // Accumulate ropy pahoehoe skin wrinkles as viscous melt cools
      if (lobe.crustTemp > 0.08 && lobe.crustTemp < 0.75) {
        lobe.wrinkle = Math.min(1.0, lobe.wrinkle + dt * 0.14);
      }
    }
  }

  private spawnLobe(ventType: 'crest-dike' | 'face-dike' | 'flank-sill', ventIndex: number): void {
    // Prefer an unused slot; if full, recycle the oldest lobe
    let slotIdx = -1;
    for (let i = 0; i < this.lobes.length; i++) {
      if (!this.lobes[i].active) {
        slotIdx = i;
        break;
      }
    }
    if (slotIdx === -1) {
      let oldestAge = -1;
      for (let i = 0; i < this.lobes.length; i++) {
        if (this.lobes[i].ageSec > oldestAge) {
          oldestAge = this.lobes[i].ageSec;
          slotIdx = i;
        }
      }
    }

    const lobe = this.lobes[slotIdx];
    this.lobeSpawnCursor++;
    const s1 = hashUnit(this.lobeSpawnCursor * 3.17 + ventIndex * 11.3);
    const s2 = hashUnit(this.lobeSpawnCursor * 7.41 + slotIdx * 5.9);
    const s3 = hashUnit(this.lobeSpawnCursor * 13.7 + ventIndex * 2.3);
    const s4 = hashUnit(this.lobeSpawnCursor * 19.1 + slotIdx * 3.7);

    lobe.active = true;
    lobe.ventType = ventType;
    lobe.ventIndex = ventIndex;
    lobe.ageSec = 0;
    lobe.growth = 0.22;
    lobe.coreTemp = clamp(0.86 + 0.14 * this.chamberPressure, 0.76, 0.99);
    lobe.crustTemp = clamp(0.66 + 0.22 * this.chamberPressure, 0.56, 0.92);
    lobe.crackIntensity = 0.72;
    lobe.wrinkle = 0.20 + s3 * 0.24;

    if (ventType === 'crest-dike') {
      const seamX = DIKE_SEAM_X[ventIndex];
      // Bias slightly forward on early lobes so rich braided crest pillows visibly drape toward the front basalt lip!
      const zPos =
        this.lobeSpawnCursor % 4 === 1
          ? 0.26 + s1 * 0.22
          : (s1 - 0.5) * (CORE_DEPTH - 0.16);
      const side = s2 > 0.5 ? 1 : -1;
      // Compound braided toe sizes: broad low-slung parent pillows + budding satellite pahoehoe toes
      // Keep central crest spillovers cleanly clear of the two brass heave-follower feet at (x=±0.25, z=0.28)
      const isSatellite = s4 > 0.56;
      const rawOffsetX = seamX + side * (isSatellite ? 0.048 + s3 * 0.056 : 0.012 + s3 * 0.034);
      const nearFollowerFoot = Math.abs(Math.abs(rawOffsetX) - 0.25) < 0.095 && Math.abs(zPos - 0.28) < 0.11;
      lobe.localOffsetX = nearFollowerFoot ? seamX + side * 0.045 : rawOffsetX;
      lobe.localOffsetY = -0.005 + s2 * 0.008;
      lobe.localOffsetZ = zPos;
      lobe.flowX = side * (0.64 + s3 * 0.42);
      lobe.flowY = -0.04;
      lobe.flowZ = zPos > 0.34 ? 0.34 + s2 * 0.22 : (s2 - 0.5) * 0.46;
      lobe.radiusX = isSatellite ? 0.066 + s1 * 0.046 : 0.102 + s1 * 0.068;
      lobe.radiusY = isSatellite ? 0.028 + s2 * 0.016 : 0.040 + s2 * 0.024;
      lobe.radiusZ = isSatellite ? 0.082 + s3 * 0.050 : 0.116 + s3 * 0.074;
      lobe.yaw = Math.atan2(lobe.flowX, lobe.flowZ);
      lobe.pitch = -0.06 - s3 * 0.12;
      lobe.roll = side * (0.04 + s4 * 0.07);
      lobe.posX = lobe.localOffsetX;
      lobe.posY = OVERBURDEN_TOP_Y + lobe.localOffsetY;
      lobe.posZ = lobe.localOffsetZ;
    } else if (ventType === 'face-dike') {
      const d = this.dikes[ventIndex];
      const frontOrBack = s2 > 0.34 ? 1 : -1;
      // Anchor organically near bedding intersections where pressurized dikes swell into slumped downward lava tongues
      const ledgeBand = (this.lobeSpawnCursor % 2 === 0 ? 0.56 : 0.29) + (s1 - 0.5) * 0.08;
      const yRel = clamp(ledgeBand, 0.22, Math.max(0.26, Math.min(d.height - 0.08, OVERBURDEN_HEIGHT - 0.09)));
      const sideBias = (s3 - 0.5) * 0.010;
      lobe.localOffsetX = sideBias;
      lobe.localOffsetY = yRel;
      // Deeply fused into the cleft mouth so it reads as an elongated slumped viscous lava tongue (never a loose bead!)
      lobe.localOffsetZ = frontOrBack * (CORE_HALF_D - 0.020);
      lobe.flowX = sideBias * 0.8;
      lobe.flowY = -0.82 - s4 * 0.28;
      lobe.flowZ = frontOrBack * (0.28 + s3 * 0.14);
      lobe.radiusX = 0.036 + s1 * 0.020;
      lobe.radiusY = 0.058 + s2 * 0.028;
      lobe.radiusZ = 0.024 + s3 * 0.012;
      lobe.yaw = (s3 - 0.5) * 0.16;
      lobe.pitch = frontOrBack * (0.32 + s4 * 0.18);
      lobe.roll = (s1 - 0.5) * 0.12;
      const colBoundaryIdx = ventIndex === 0 ? 2 : ventIndex === 1 ? 1 : 3;
      lobe.posX = evalColumnSeamX(colBoundaryIdx, OVERBURDEN_BOTTOM_Y + yRel, frontOrBack * CORE_HALF_D) + sideBias;
      lobe.posY = OVERBURDEN_BOTTOM_Y + yRel;
      lobe.posZ = lobe.localOffsetZ;
    } else {
      const sill = this.sills[ventIndex];
      const frontOrBack = s2 > 0.30 ? 1 : -1;
      const xPos = (s1 - 0.5) * Math.min(CORE_WIDTH - 0.34, sill.halfWidth * 1.62);
      lobe.localOffsetX = xPos;
      lobe.localOffsetY = -0.006 + (s3 - 0.5) * 0.010;
      lobe.localOffsetZ = frontOrBack * (CORE_HALF_D - 0.006);
      lobe.flowX = (s1 - 0.5) * 0.30;
      lobe.flowY = -0.62 - s4 * 0.26;
      lobe.flowZ = frontOrBack * 0.46;
      lobe.radiusX = 0.084 + s1 * 0.068;
      lobe.radiusY = 0.028 + s2 * 0.020;
      lobe.radiusZ = 0.038 + s3 * 0.024;
      lobe.yaw = (s1 - 0.5) * 0.34;
      lobe.pitch = frontOrBack * (0.28 + s3 * 0.24);
      lobe.roll = (s4 - 0.5) * 0.16;
      lobe.posX = lobe.localOffsetX;
      lobe.posY = SILL_BED_Y[ventIndex];
      lobe.posZ = lobe.localOffsetZ;
    }
  }

  /**
   * Zero-allocation physical spall chip update: dislodges tiny angular basalt & yellow-ochre
   * tuff chips whenever vertical dikes or horizontal sills actively widen, tumbling them down
   * onto the lower steel base platen deck with gravity & damped bounce.
   */
  private updateRockChips(dt: number): void {
    let dikeOpenRate = 0;
    let widestDike = 0;
    let stratumSnapBoost = 0;
    for (let i = 0; i < 3; i++) {
      const dv = Math.max(0, (this.dikes[i].aperture - this.prevDikeApertures[i]) / dt);
      if (dv > dikeOpenRate) {
        dikeOpenRate = dv;
        widestDike = i;
      }
      // Crisp brittle rock-fracture spall burst right as a dike tip snaps across a bedding contact or crest!
      const hPrev = this.prevDikeHeights[i];
      const hCur = this.dikes[i].height;
      if (
        (hPrev < 0.29 && hCur >= 0.29) ||
        (hPrev < 0.58 && hCur >= 0.58) ||
        (hPrev < 0.78 && hCur >= 0.78)
      ) {
        stratumSnapBoost += 4.5;
        widestDike = i;
      }
    }
    let sillOpenRate = 0;
    let widestSill = 0;
    for (let i = 0; i < 2; i++) {
      const sv = Math.max(0, (this.sills[i].thickness - this.prevSillThicknesses[i]) / dt);
      if (sv > sillOpenRate) {
        sillOpenRate = sv;
        widestSill = i;
      }
    }

    const spallDrive =
      dikeOpenRate * 46.0 + sillOpenRate * 38.0 + this.pressureSurge * 12.0 + stratumSnapBoost;
    if (spallDrive > 0.35 && this.chamberPressure > 0.22) {
      this.chipSpawnAcc += dt * Math.min(28.0, spallDrive);
      while (this.chipSpawnAcc >= 1.0) {
        this.chipSpawnAcc -= 1.0;
        const chip = this.rockChips[this.chipSpawnCursor];
        this.chipSpawnCursor = (this.chipSpawnCursor + 1) % ROCK_CHIP_COUNT;

        const seed = this.simTimeSec * 37.3 + this.chipSpawnCursor * 13.1;
        const r1 = hashUnit(seed + 1.1);
        const r2 = hashUnit(seed + 4.7);
        const r3 = hashUnit(seed + 9.3);
        const r4 = hashUnit(seed + 15.9);
        const frontSign = r2 > 0.28 ? 1 : -1;

        chip.active = true;
        chip.age = 0;
        chip.life = 1.65 + r1 * 1.15;
        chip.bounces = 0;
        chip.scale = 0.0085 + r3 * 0.011;

        if (sillOpenRate > dikeOpenRate && this.sills[widestSill].halfWidth > 0.18) {
          const s = this.sills[widestSill];
          const xSpawn = (r1 - 0.5) * Math.min(CORE_WIDTH - 0.26, s.halfWidth * 1.7);
          const bedY = evalBeddingPlaneY(widestSill + 1, xSpawn, frontSign * CORE_HALF_D);
          chip.x = xSpawn;
          chip.y = bedY + this.heaveDisplacement * 0.55 + (r4 - 0.5) * 0.025;
          chip.z = frontSign * (CORE_HALF_D + 0.014);
          chip.vx = (r1 - 0.5) * 0.22;
          chip.vy = 0.06 + r3 * 0.16;
          chip.vz = frontSign * (0.20 + r4 * 0.26);
          // Sill 0 borders lower basalt/tuff; sill 1 borders tuff/upper basalt
          chip.stratumTone = r4 > 0.42 ? 1.0 : 0.0;
        } else {
          const d = this.dikes[widestDike];
          const colBoundaryIdx = widestDike === 0 ? 2 : widestDike === 1 ? 1 : 3;
          const yRel = 0.12 + r1 * Math.max(0.18, Math.min(d.height, OVERBURDEN_HEIGHT));
          const yWorld = OVERBURDEN_BOTTOM_Y + yRel;
          const seamX = evalColumnSeamX(colBoundaryIdx, yWorld, frontSign * CORE_HALF_D);
          chip.x = seamX + (r3 - 0.5) * 0.032;
          chip.y = yWorld + this.heaveDisplacement * 0.45;
          chip.z = frontSign * (CORE_HALF_D + 0.014);
          chip.vx = (r3 - 0.5) * 0.26;
          chip.vy = 0.08 + r4 * 0.22;
          chip.vz = frontSign * (0.18 + r1 * 0.28);
          // Match exact stratigraphic tier color: middle tier (y in [0.07, 0.36]) spawns ochre tuff chips!
          chip.stratumTone = yWorld > TIER_BOUNDARIES_Y[1] && yWorld < TIER_BOUNDARIES_Y[2] ? 1.0 : 0.0;
        }

        chip.rotX = r1 * Math.PI * 2;
        chip.rotY = r2 * Math.PI * 2;
        chip.rotZ = r3 * Math.PI * 2;
        chip.vRotX = (r1 - 0.5) * 11.0;
        chip.vRotY = (r2 - 0.5) * 11.0;
        chip.vRotZ = (r4 - 0.5) * 11.0;
      }
    }

    // Integrate active rock chips with gravity & clean bounce on lower steel platen deck
    const deckFloorY = CHAMBER_BOTTOM_Y + 0.016;
    for (let i = 0; i < ROCK_CHIP_COUNT; i++) {
      const chip = this.rockChips[i];
      if (!chip.active) continue;

      chip.age += dt;
      if (chip.age >= chip.life) {
        chip.active = false;
        continue;
      }

      chip.vy -= 3.65 * dt;
      chip.x += chip.vx * dt;
      chip.y += chip.vy * dt;
      chip.z += chip.vz * dt;
      chip.rotX += chip.vRotX * dt;
      chip.rotY += chip.vRotY * dt;
      chip.rotZ += chip.vRotZ * dt;

      // Bounce on lower base platen deck (x in [-1.38, 1.38], z in [-0.66, 0.66])
      if (
        chip.y < deckFloorY &&
        Math.abs(chip.x) < 1.36 &&
        Math.abs(chip.z) < 0.66 &&
        chip.vy < 0
      ) {
        chip.y = deckFloorY;
        chip.vy = -chip.vy * 0.24;
        chip.vx *= 0.56;
        chip.vz *= 0.56;
        chip.vRotX *= 0.45;
        chip.vRotY *= 0.45;
        chip.vRotZ *= 0.45;
        chip.bounces++;
        if (Math.abs(chip.vy) < 0.05) {
          chip.vy = 0;
          chip.vRotX *= 0.2;
          chip.vRotY *= 0.2;
          chip.vRotZ *= 0.2;
        }
      }

      // Cull chips that fall cleanly past the press base
      if (chip.y < CHAMBER_BOTTOM_Y - 0.85) {
        chip.active = false;
      }
    }
  }

  /**
   * Zero-allocation volcanic spatter & micro-cinder update:
   *  - Ballistic molten basalt spatter droplets follow parabolic gravity arcs & quench rapidly via T^4 cooling
   *  - Ultra-fine pinpoint micro-cinders swirl in turbulent thermal eddies (zero floating square fireplace confetti!)
   */
  private updateEmbers(dt: number): void {
    const P = this.chamberPressure;
    const d0 = this.dikes[0];
    const d1 = this.dikes[1];
    const d2 = this.dikes[2];
    const crestErupting = d0.breachedCrest || d1.breachedCrest || d2.breachedCrest;
    const activeFrontVent = d0.height > 0.56 && d0.aperture > 0.024 && d0.temperature > 0.46;

    if ((crestErupting || activeFrontVent) && P > 0.36) {
      const surgeBoost = this.pressureSurge * 18.0 + Math.max(0, this.compressionRate) * 10.0;
      const rate = (crestErupting ? 7.2 : 3.6) + P * 8.5 + surgeBoost;
      this.emberSpawnAcc += dt * rate;
      while (this.emberSpawnAcc >= 1.0) {
        this.emberSpawnAcc -= 1.0;
        const ep = this.embers[this.emberSpawnCursor];
        this.emberSpawnCursor = (this.emberSpawnCursor + 1) % EMBER_COUNT;

        const seed = this.simTimeSec * 47.1 + this.emberSpawnCursor * 19.3;
        const r1 = hashUnit(seed + 0.7);
        const r2 = hashUnit(seed + 5.3);
        const r3 = hashUnit(seed + 11.9);
        const r4 = hashUnit(seed + 17.4);

        let dikeIdx = 0;
        if (d1.breachedCrest && r3 < 0.26) dikeIdx = 1;
        else if (d2.breachedCrest && r3 > 0.74) dikeIdx = 2;

        const isBallistic = r4 > 0.34;
        ep.active = true;
        ep.ballistic = isBallistic;
        ep.age = 0;
        ep.life = isBallistic ? 0.68 + r1 * 0.52 : 0.78 + r1 * 0.62;
        ep.seed = seed;

        const zVent = crestErupting ? 0.14 + (r2 - 0.5) * 0.62 : CORE_HALF_D + 0.018;
        const seamX = evalColumnSeamX(dikeIdx === 0 ? 2 : dikeIdx === 1 ? 1 : 3, OVERBURDEN_TOP_Y, zVent);
        ep.x = seamX + (r1 - 0.5) * 0.065;
        if (crestErupting) {
          ep.y = this.evalLiveCrestSurfaceY(ep.x, zVent) + 0.024;
          ep.z = zVent;
        } else {
          ep.y = OVERBURDEN_BOTTOM_Y + d0.height * (0.68 + r2 * 0.28);
          ep.z = CORE_HALF_D + 0.022;
        }

        if (isBallistic) {
          // Crisp parabolic molten spatter burst popping out of tearing lava bubbles!
          const az = r1 * Math.PI * 2;
          const speedLat = 0.08 + r2 * 0.24;
          ep.vx = Math.cos(az) * speedLat;
          ep.vz = Math.sin(az) * speedLat + (crestErupting ? 0 : 0.16);
          ep.vy = 0.38 + r3 * 0.48 + this.pressureSurge * 0.25;
          ep.heat = 0.88 + r3 * 0.11;
          ep.scale = 0.28 + r4 * 0.26;
        } else {
          // Ultra-fine buoyant micro-cinder pinpoint carried in helical thermal updraft
          ep.vx = (r1 - 0.5) * 0.18;
          ep.vy = 0.24 + r3 * 0.22;
          ep.vz = (r2 - 0.5) * 0.18;
          ep.heat = 0.76 + r3 * 0.20;
          ep.scale = 0.16 + r1 * 0.16;
        }
      }
    }

    const quenchDecay = P < 0.12 ? 2.8 : 1.0;
    for (let i = 0; i < EMBER_COUNT; i++) {
      const ep = this.embers[i];
      if (!ep.active) continue;

      ep.age += dt * quenchDecay;
      if (ep.age >= ep.life) {
        ep.active = false;
        ep.heat = 0;
        continue;
      }

      if (ep.ballistic) {
        // True parabolic gravity trajectory + air drag + rapid T^4 radiative quenching
        ep.vy -= 2.75 * dt;
        ep.vx *= Math.exp(-dt * 1.4);
        ep.vz *= Math.exp(-dt * 1.4);
        ep.x += ep.vx * dt;
        ep.y += ep.vy * dt;
        ep.z += ep.vz * dt;
        const h2 = ep.heat * ep.heat;
        ep.heat = Math.max(0.04, ep.heat - (0.55 + 1.65 * h2) * dt * quenchDecay);

        // Bounce / stick onto top basalt crest if falling back onto rock
        if (ep.vy < 0 && Math.abs(ep.x) < CORE_HALF_W && Math.abs(ep.z) < CORE_HALF_D) {
          const rockY = this.evalLiveCrestSurfaceY(ep.x, ep.z) + 0.018;
          if (ep.y < rockY) {
            ep.y = rockY;
            ep.vy = -ep.vy * 0.18;
            ep.vx *= 0.35;
            ep.vz *= 0.35;
            if (Math.abs(ep.vy) < 0.06) {
              ep.active = false;
              ep.heat = 0;
              continue;
            }
          }
        }
      } else {
        // Turbulent multi-frequency thermal eddy swirl + fast cooling to dark ash
        const swirlA = this.simTimeSec * 4.2 + ep.seed;
        const swirlB = this.simTimeSec * 6.7 - ep.seed * 1.37;
        ep.vx += (Math.cos(swirlA) * 0.28 + Math.sin(swirlB) * 0.14) * dt;
        ep.vz += (Math.sin(swirlA * 1.13) * 0.24 + Math.cos(swirlB) * 0.14) * dt;
        ep.vy = Math.max(0.08, ep.vy * Math.exp(-dt * 0.85));
        ep.x += ep.vx * dt;
        ep.y += ep.vy * dt;
        ep.z += ep.vz * dt;
        ep.heat = Math.max(0.02, ep.heat - (0.72 + 1.35 * ep.heat * ep.heat) * dt * quenchDecay);
      }
    }
  }

  /**
   * Zero-allocation subtle backlit volcanic mineral-vapor / heat-shimmer plume update:
   * Rises softly off breached hot vents, catching warm amber under-glow right near the molten
   * fissure mouth before dissipating cleanly below the upper tie-beam.
   */
  private updateFumeWisps(dt: number): void {
    const P = this.chamberPressure;
    const d0 = this.dikes[0];
    const d1 = this.dikes[1];
    const d2 = this.dikes[2];
    const maxLavaHeat = Math.max(d0.temperature, this.lavaFlow.avgCrustTemp * 1.35);
    const activeVent = (d0.breachedCrest || d1.breachedCrest || d2.breachedCrest) && P > 0.24 && maxLavaHeat > 0.28;

    if (activeVent) {
      const rate = 2.8 + P * 3.8 + this.pressureSurge * 4.5;
      this.fumeSpawnAcc += dt * rate;
      while (this.fumeSpawnAcc >= 1.0) {
        this.fumeSpawnAcc -= 1.0;
        const fw = this.fumeWisps[this.fumeSpawnCursor];
        this.fumeSpawnCursor = (this.fumeSpawnCursor + 1) % FUME_WISP_COUNT;

        const seed = this.simTimeSec * 29.7 + this.fumeSpawnCursor * 11.3;
        const r1 = hashUnit(seed + 1.3);
        const r2 = hashUnit(seed + 6.1);
        const r3 = hashUnit(seed + 13.7);

        let dikeIdx = 0;
        if (d1.breachedCrest && r3 < 0.24) dikeIdx = 1;
        else if (d2.breachedCrest && r3 > 0.76) dikeIdx = 2;

        const zVent = 0.12 + (r2 - 0.5) * 0.56;
        const seamX = evalColumnSeamX(dikeIdx === 0 ? 2 : dikeIdx === 1 ? 1 : 3, OVERBURDEN_TOP_Y, zVent);

        fw.active = true;
        fw.age = 0;
        fw.life = 1.45 + r1 * 0.85;
        fw.seed = seed;
        fw.x = seamX + (r1 - 0.5) * 0.09;
        fw.z = zVent;
        fw.y = this.evalLiveCrestSurfaceY(fw.x, fw.z) + 0.032;
        fw.vx = (r1 - 0.5) * 0.055;
        fw.vy = 0.11 + r3 * 0.075 + P * 0.04;
        fw.vz = (r2 - 0.5) * 0.055;
        fw.density = 0.55 + 0.45 * P;
        fw.underlitHeat = clamp(0.45 + 0.50 * maxLavaHeat, 0.25, 0.95);
        fw.scaleXZ = 0.052 + r2 * 0.034;
        fw.scaleY = 0.068 + r3 * 0.042;
        fw.yaw = r1 * Math.PI * 2;
      }
    }

    const quenchFade = P < 0.12 ? 2.4 : 1.0;
    for (let i = 0; i < FUME_WISP_COUNT; i++) {
      const fw = this.fumeWisps[i];
      if (!fw.active) continue;

      fw.age += dt * quenchFade;
      if (fw.age >= fw.life) {
        fw.active = false;
        fw.density = 0;
        continue;
      }

      const drift = this.simTimeSec * 1.9 + fw.seed;
      fw.vx += Math.cos(drift) * 0.045 * dt;
      fw.vz += Math.sin(drift * 1.17) * 0.045 * dt;
      fw.x += fw.vx * dt;
      fw.y += fw.vy * dt;
      fw.z += fw.vz * dt;
      // Gently expand & shear upward while cooling away from the glowing vent lip
      fw.scaleXZ += 0.042 * dt;
      fw.scaleY += 0.058 * dt;
      fw.yaw += 0.35 * dt;
      fw.underlitHeat *= Math.exp(-dt * 2.2 * quenchFade);
    }
  }

  /** Returns the current geological stress regime classification. */
  getStressRegime(): StressRegime {
    if (this.tectonicCompression < -0.22) return 'extensional';
    if (this.tectonicCompression > 0.22) return 'compressional';
    return 'transitional';
  }

  /** Returns the active extruded pahoehoe lobe count. */
  getActiveLobeCount(): number {
    let count = 0;
    for (let i = 0; i < this.lobes.length; i++) {
      if (this.lobes[i].active) count++;
    }
    return count;
  }

  /** Returns read-only telemetry snapshot matching window.__DAY23__.getState(). */
  getState(): Day23Telemetry {
    let lobeCount = 0;
    let sumCrustTemp = 0;
    let quenchedCount = 0;

    for (let i = 0; i < this.lobes.length; i++) {
      const l = this.lobes[i];
      if (!l.active) continue;
      lobeCount++;
      sumCrustTemp += l.crustTemp;
      if (l.crustTemp < 0.20) quenchedCount++;
    }

    let chipCount = 0;
    for (let i = 0; i < this.rockChips.length; i++) {
      if (this.rockChips[i].active) chipCount++;
    }
    let emberCount = 0;
    for (let i = 0; i < this.embers.length; i++) {
      if (this.embers[i].active) emberCount++;
    }

    const maxSillThick = Math.max(this.sills[0].thickness, this.sills[1].thickness);

    return {
      chamberPressure: Number(this.chamberPressure.toFixed(4)),
      tectonicCompression: Number(this.tectonicCompression.toFixed(4)),
      activeDikeHeight: Number(this.activeDikeHeight.toFixed(4)),
      sillFraction: Number(this.sillFraction.toFixed(4)),
      heaveDisplacement: Number(this.heaveDisplacement.toFixed(4)),
      extrudedLobes: lobeCount,
      stressRegime: this.getStressRegime(),
      pistonTravel: Number(this.pistonTravel.toFixed(4)),
      platenOffset: Number(this.platenOffset.toFixed(4)),
      maxSillThickness: Number(maxSillThick.toFixed(4)),
      avgLobeCrustTemp: lobeCount > 0 ? Number((sumCrustTemp / lobeCount).toFixed(4)) : 0,
      quenchedObsidianFraction: lobeCount > 0 ? Number((quenchedCount / lobeCount).toFixed(4)) : 0,
      hairlineCrackOpenness: Number(this.hairlineCrackOpenness.toFixed(4)),
      activeRockChips: chipCount,
      activeEmbers: emberCount,
      gaugeNeedleAngle: Number(this.gaugeNeedleAngle.toFixed(4)),
      lavaVolume: Number(this.lavaFlow.totalVolume.toFixed(4)),
      lavaCrestCoverage: Number(this.lavaFlow.crestCoverage.toFixed(4)),
      lavaFaceDripCoverage: Number(this.lavaFlow.faceDripCoverage.toFixed(4)),
      lavaAvgCrustTemp: Number(this.lavaFlow.avgCrustTemp.toFixed(4)),
      lavaQuenchedFraction: Number(this.lavaFlow.quenchedFraction.toFixed(4)),
      chamberSquish: Number(this.chamberSquish.toFixed(4)),
      simTimeSec: Number(this.simTimeSec.toFixed(3)),
    };
  }
}
