import {
  Fn,
  abs,
  atan,
  clamp,
  dot,
  float,
  length,
  max,
  min,
  mix,
  sin,
  smoothstep,
  sqrt,
  vec2,
  vec3,
} from 'three/tsl';
import type { PortalFaceId } from './portalWorlds';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type TslNode = any;

// ---------------------------------------------------------------------------
// Public Shared Interfaces (Frozen Contract Across Config / SDF / Materials / Facade)
// ---------------------------------------------------------------------------

/** Backwards-compatible shared helper bag passed by `materials.ts` to `createWestPortalMaterial`. */
export interface WestPortalSharedHelpers {
  uCamLocal: TslNode;
  uTime: TslNode;
  uHoverWest: TslNode;
  uPointerWest: TslNode;
  buildPortalLocalRayNodes: (
    faceId: PortalFaceId,
    uCamLocal: TslNode
  ) => { ro: TslNode; rd: TslNode; edgeAo: TslNode };
  mineralToothFbm: (p: TslNode, scale: TslNode) => TslNode;
}

/**
 * Frozen GPU TSL SDF module interface implemented by `westCanyonSdf.ts` and consumed
 * by `westCanyon.ts` (raymarcher) and `westCanyonMaterials.ts` (shadows, AO, reflections, accents).
 *
 * Separates the lean primary march (`westCanyonSdf`) from the one-time `pHit` 6-material + emissive
 * classification (`westCanyonParts` + `westCanyonAccents`) so the inner sphere-trace loop stays fast.
 */
export interface WestCanyonSdfApi {
  /** Strictly conservative Stage-1 empty-space bounding envelope (`dEnv <= dExact` across z ∈ [0, 28]). */
  westCanyonEnvelopeSdf: TslNode;
  /** Lean primary-march scalar distance `(p, swayAmp) => float`. */
  westCanyonSdf: TslNode;
  /** Geometrically consistent shadow, AO & water-reflection SDF `(p, swayAmp) => float` (zero self-shadow mismatch). */
  westCanyonShadowSdf: TslNode;
  /** Primary surface distance pack `(p, swayAmp) => vec4(dTotal, dTimber, dIron, dLimestone)` evaluated once at `pHit`. */
  westCanyonParts: TslNode;
  /**
   * Accent & architectural sub-material distance pack `(p, swayAmp) => vec4(dBronze, dTravertine, dSanctuary, dBrazier)`
   * evaluated once at `pHit` for burnished bronze collars/turnbuckles/rivets, calcified travertine rimstone,
   * carved rose-sandstone Petra sanctuary masonry, and glowing recessed sanctuary braziers.
   */
  westCanyonAccents: TslNode;
  /** Surface normal evaluator `(p, swayAmp, dCenter, eps) => vec3`. */
  westCanyonNormal: TslNode;
  /** Exact water surface distance & basin flag `(p) => vec2(dWaterTotal, isUpperBasin)`. */
  evalWestWaterSdfTsl: TslNode;
  /** Shared elliptical travertine basin radial metric `(p) => float`. */
  evalWestBasinRadiusTsl: TslNode;
  /** Optional shared wall half-width evaluator `(py, pz) => float` for cliff-proximity splash/wetness masks. */
  evalWestCanyonWallHalfWTsl?: TslNode;
  /**
   * Bridge & capstan 4-way hardware separation pack `(p, swayAmp) => vec4(dTimber, dIron, dRope, dBronze)`
   * evaluated ONLY on bridge/capstan hits for clean hardware isolation and lower VGPR pressure.
   */
  westCanyonBridgeParts?: TslNode;
}

/** Frozen shading context passed from `westCanyon.ts` into `westCanyonMaterials.ts`. */
export interface WestShadeContext {
  pHit: TslNode;
  ro: TslNode;
  rd: TslNode;
  t: TslNode;
  swayAmp: TslNode;
  /** `vec4(dTotal, dTimber, dIron, dLimestone)` from `sdf.westCanyonParts`. */
  parts: TslNode;
  /** `vec4(dBronze, dTravertine, dSanctuary, dBrazier)` from `sdf.westCanyonAccents`. */
  accents: TslNode;
  nGeom: TslNode;
  sunDir: TslNode;
  uTime: TslNode;
  hoverW: TslNode;
  ptr: TslNode;
  mineralToothFbm: (p: TslNode, scale: TslNode) => TslNode;
  sdf: WestCanyonSdfApi;
}

// ---------------------------------------------------------------------------
// Shared Architectural & Geological Constants (Strict 1:1 CPU / GPU Parity)
// ---------------------------------------------------------------------------

export const TWO_PI = Math.PI * 2;

/** Deep canyon chasm river elevation (4.65 m below portal threshold sill). */
export const WEST_GORGE_WATER_Y = -6.4;

/**
 * Cliff-anchored left-grotto Pamukkale/Havasu travertine rimstone terrace & plunge pool.
 * Tucked deeply into the left cliff (`x = -2.26 m`, `outerR = 0.80 m`, `x_max <= -1.46 m`) so:
 * - Rear of the travertine terrace embeds solidly (`>= 0.18 m`) into the sandstone cliff (zero floating gap).
 * - Front rim clears the left bridge suspension cable (`x = -0.742 m`) by `>= 0.68 m` of open chasm air.
 */
export const WEST_POOL_X = -2.26;
export const WEST_POOL_Z = 4.18;
export const WEST_POOL_WATER_Y = -2.06;
export const WEST_POOL_OUTER_R = 0.8;
export const WEST_POOL_INNER_R = 0.64;
export const WEST_POOL_X_SCALE = 1.04;
export const WEST_POOL_Z_SCALE = 0.88;

/**
 * Cliff-embedded upper-left sandstone spillway channel & waterfall exit lip.
 * The rock channel embeds back into the cliff (`x <= -3.60 m`, zero sky gap behind)
 * with floor at `y = 0.56 m` launching water cleanly from `x = -2.48 m, y = 0.62 m`
 * (`>= 0.04 m` rock clearance at exit) into the plunge pool at `x ≈ -2.14 m`.
 */
export const FALL_UPPER_LIP_X = -2.48;
export const FALL_UPPER_Z = WEST_POOL_Z;
export const FALL_UPPER_TOP_Y = 0.62;
export const FALL_UPPER_BOT_Y = WEST_POOL_WATER_Y;
export const FALL_UPPER_ARC_DX = 0.34;
export const FALL_UPPER_CHANNEL_FLOOR_Y = 0.56;
export const FALL_UPPER_IMPACT_X = FALL_UPPER_LIP_X + Math.sqrt(1.014) * FALL_UPPER_ARC_DX;

/**
 * Recessed travertine rimstone weir notch & tighter lower spillover cascade down to `-6.40 m`.
 * Launches cleanly off the recessed canyon-side weir (`x = -1.46 m, z = 4.34 m`) with rock apron
 * tapering inward beneath it and rightmost plume edge `<= -1.17 m` (`>= 0.43 m` clear of bridge cables).
 */
export const FALL_LOWER_LIP_X = -1.46;
export const FALL_LOWER_Z = 4.34;
export const FALL_LOWER_TOP_Y = -2.07;
export const FALL_LOWER_BOT_Y = WEST_GORGE_WATER_Y;
export const FALL_LOWER_ARC_DX = 0.18;
export const FALL_LOWER_WEIR_HALF_Z = 0.14;

/** Twin foreground forged charcoal-iron cable mooring capstans on the cliffhead landing. */
export const WEST_CAPSTAN_X = 1.08;
export const WEST_CAPSTAN_Z = 0.48;
export const LANDING_TOP_Y = -1.75;

/**
 * Watertight gravity catenary timber-and-iron suspension bridge constants:
 * - Near stanchions at `z = 0.96 m` sit squarely on dressed stone plinths inside the `z <= 1.14 m` slab.
 * - Far anchor bollards at `z = 11.20 m` sit on the sanctuary promontory with forged far back-stay tie-rods
 *   anchoring into twin wall/plinth mooring rings at `(±1.08, -1.52, 12.15)`.
 */
export const WEST_BRIDGE_Z0 = 1.1;
export const WEST_BRIDGE_Z1 = 11.06;
export const BRIDGE_SPAN = WEST_BRIDGE_Z1 - WEST_BRIDGE_Z0; // 9.96 m
export const BRIDGE_DECK_HALF_W = 0.68;
export const WEST_BRIDGE_TOWER_X = 0.88;
export const WEST_STANCHION_NEAR_Z = 0.96;
export const WEST_STANCHION_FAR_Z = 11.2;
export const BRIDGE_CABLE_SPAN = WEST_STANCHION_FAR_Z - WEST_STANCHION_NEAR_Z; // 10.24 m
export const PLANK_PITCH = 0.24;
export const HANGER_PITCH = 0.64;
export const HANGER_Z0 = 1.58;
export const HANGER_Z1 = 10.54;

/** Twin far forged-iron back-stay anchor rings seating bridge cable tension into the sanctuary promontory. */
export const WEST_FAR_ANCHOR_X = 1.08;
export const WEST_FAR_ANCHOR_Y = -1.52;
export const WEST_FAR_ANCHOR_Z = 12.15;

/**
 * Shared 3-strand laid-rope & capstan drum coil constants (exact 1:1 geometry ↔ shading phase parity):
 * - `WEST_ROPE_CABLE_LAY_K`: rad/m helical twist along main catenary hawsers & back-stays.
 * - `WEST_ROPE_MID_LAY_K`: rad/m helical twist along mid-railing safety ropes.
 * - `WEST_CAPSTAN_COIL_*`: lower/upper drum coil Y bounds, vertical wrap pitch, and circumferential lay frequency.
 */
export const WEST_ROPE_STRANDS = 3;
export const WEST_ROPE_CABLE_LAY_K = 26.0;
export const WEST_ROPE_MID_LAY_K = 36.0;
export const WEST_CAPSTAN_COIL_Y0 = -1.665;
export const WEST_CAPSTAN_COIL_Y1 = -1.435;
export const WEST_CAPSTAN_COIL_PITCH = 0.038;
export const WEST_CAPSTAN_COIL_LAY_K = 24.0;

/** Tapered fracture-cleaved natural sandstone arch (`z = 5.42 m`, full springing depth down to `y = -2.25 m`). */
export const WEST_ARCH_Z = 5.42;
export const WEST_ARCH_APEX_X = 0.48;
export const WEST_ARCH_CROWN_Y = 0.92;
export const WEST_ARCH_CURV = 0.155;
export const WEST_ARCH_TILT_X = 0.15;
export const WEST_ARCH_BOUND_Y_MIN = -2.25;

/**
 * Towering Nabataean / Petra rock-cut cliff sanctuary constants (`z = 13.45 m`):
 * - Rear sandstone cliff rises to `y >= +3.55 m` framing a narrow sunlit slot sky.
 * - Arched rock-cut alcove preserves open air `> 0.05 m` at `(1.45, 0.12, 13.58)` above the raking cornice.
 * - Deep inner sanctum doorway cuts cleanly to `SANCTUARY_DOOR_Z = 14.88 m` on both CPU & GPU.
 * - Twin glowing tripod braziers sit on Stylobate Step 2 at `(±0.50, -1.02, 13.12)` flanking the doorway.
 */
export const WEST_SANCTUARY_FACE_Z = 13.45;
export const TERRACE_TOP_Y = -1.62;
export const SANCTUARY_DOOR_Z = 14.88;
export const SANCTUARY_CLIFF_RIM_Y = 3.55;
export const SANCTUARY_ALCOVE_HALF_W = 1.98;
export const SANCTUARY_ALCOVE_TOP_Y = 0.78;
export const SANCTUARY_ALCOVE_ARCH_DROP = 0.09;

/** Twin warm glowing sanctuary tripod braziers seated on Stylobate Step 2 flanking the recessed doorway. */
export const WEST_BRAZIER_X = 0.5;
export const WEST_BRAZIER_Y = -1.02;
export const WEST_BRAZIER_Z = 13.12;
export const WEST_BRAZIER_BASE_Y = -1.325;

// ---------------------------------------------------------------------------
// Pure Analytical CPU Helpers (Exact 1:1 Parity with TSL Helpers Below)
// ---------------------------------------------------------------------------

export function clampCpu(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function smoothstepCpu(e0: number, e1: number, x: number): number {
  const t = clampCpu((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function invSmoothstepCpu(e0: number, e1: number, x: number): number {
  return 1 - smoothstepCpu(e0, e1, x);
}

/** Algebraic rational bell curve `1 / (1 + x^2 + 0.5 x^4)` avoiding `exp()` inside inner loops. */
export function bellCpu(x: number): number {
  const x2 = x * x;
  return 1 / (1 + x2 + 0.5 * x2 * x2);
}

/** Bounded rational terrace shaper `x / sqrt(1 + x^2)` (`|d/dx| <= 1`). */
export function softSignCpu(x: number): number {
  return x / Math.sqrt(1 + x * x);
}

export function sdBox3Cpu(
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

export function sdCapsuleCpu(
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

export function sminCpu(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/** Smooth polynomial maximum `-smin(-a, -b, k)` for Lipschitz-safe 3D CSG smooth-subtraction (`smax(solid, -cavity, k)`). */
export function smaxCpu(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}

/** Gentle sinusoidal canyon gorge centerline curve `x_center(z)`. */
export function evalCanyonCurveXCpu(pz: number): number {
  const depthRamp = smoothstepCpu(0.0, 1.85, pz);
  return depthRamp * 0.24 * Math.sin(pz * 0.21 - 0.22);
}

/** Catenary bridge deck elevation `y_deck(z)` dipping in mid-span and rising to `-1.62 m` at the cliff sanctuary. */
export function evalBridgeDeckYCpu(pz: number): number {
  const s = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
  return -1.75 + 0.13 * s - 0.42 * 4.0 * s * (1.0 - s);
}

/**
 * Main suspension cable elevation `y_cable(z)` connecting foreground stanchion saddles (`-0.62 m` at `z = 0.96`)
 * to far stone-pier anchor bollards (`-0.98 m` at `z = 11.20`, keeping the Petra columns unobstructed).
 */
export function evalBridgeCableYCpu(pz: number): number {
  const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
  return -0.62 - 0.36 * sc - 0.86 * 4.0 * sc * (1.0 - sc);
}

/** Wind-stabilized Roebling cradled cable half-width `x_cable(z)`: `0.88 m` at piers narrowing to `0.72 m` at mid-span. */
export function evalBridgeCableXCpu(pz: number): number {
  const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
  return WEST_BRIDGE_TOWER_X - 0.16 * 4.0 * sc * (1.0 - sc);
}

/** Cradled bridge deck half-width `x_deck(z)`: `0.68 m` at abutments waisting gently to `0.60 m` at mid-span. */
export function evalBridgeDeckHalfWCpu(pz: number): number {
  const s = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
  return BRIDGE_DECK_HALF_W - 0.08 * 4.0 * s * (1.0 - s);
}

/**
 * Exact hanger-interpolated mid-height safety wire X coordinate `x_mid(z)`:
 * - Passes through the exact midpoint (`0.5 * (xCable + xDeck)`) of ALL 15 hanger rods & turnbuckles (`z ∈ [1.58, 10.54]`, `0.000 m` gap).
 * - Smoothly converges onto `WEST_BRIDGE_TOWER_X` (`0.88 m`) inside both stanchions at `sc = 0` and `sc = 1` (zero protruding wire ends).
 */
export function evalMidWireXCpu(pz: number): number {
  const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
  const xCab = evalBridgeCableXCpu(pz);
  const xDeck = evalBridgeDeckHalfWCpu(pz);
  const xHangerMid = 0.5 * (xCab + xDeck);
  const endBlend = smoothstepCpu(0.0, 0.058, sc) * invSmoothstepCpu(0.942, 1.0, sc);
  return xCab + (xHangerMid - xCab) * endBlend;
}

/** Exact hanger-interpolated mid-height safety wire Y coordinate `y_mid(z) = 0.5 * (yCable + yDeck)`. */
export function evalMidWireYCpu(pz: number): number {
  return 0.5 * (evalBridgeCableYCpu(pz) + evalBridgeDeckYCpu(pz));
}

/** Parabolic centerline elevation `y_arch(x)` of the natural sandstone arch at `z = WEST_ARCH_Z`. */
export function evalArchSpineYCpu(px: number): number {
  const dx = px - WEST_ARCH_APEX_X;
  const riseRight = WEST_ARCH_TILT_X * clampCpu(px, -2.2, 2.2);
  return WEST_ARCH_CROWN_Y + riseRight - WEST_ARCH_CURV * dx * dx;
}

/** Shared elliptical travertine catch-basin radial metric in the XZ plane. */
export function evalBasinRadiusCpu(px: number, pz: number): number {
  return Math.hypot((px - WEST_POOL_X) * WEST_POOL_X_SCALE, (pz - WEST_POOL_Z) * WEST_POOL_Z_SCALE);
}

// ---------------------------------------------------------------------------
// Pure Analytical TSL Helpers (Exact 1:1 Parity with CPU Helpers Above)
// ---------------------------------------------------------------------------

/** WGSL-safe descending smoothstep (`lo < hi` enforced for Dawn/Tint). */
export function invSmoothstep(lo: number, hi: number, x: TslNode) {
  return lo < hi
    ? float(1.0).sub(smoothstep(float(lo), float(hi), x))
    : smoothstep(float(hi), float(lo), x);
}

export const bellTsl = Fn(([x_in]: [TslNode]) => {
  const x = float(x_in);
  const x2 = x.mul(x);
  return float(1.0).div(float(1.0).add(x2).add(x2.mul(x2).mul(0.5)));
});

export const softSignTsl = Fn(([x_in]: [TslNode]) => {
  const x = float(x_in);
  return x.div(sqrt(float(1.0).add(x.mul(x))));
});

export const safeAtan2 = Fn(([y_in, x_in]: [TslNode, TslNode]) => {
  const y = float(y_in);
  const x = float(x_in);
  const safeX = x.add(x.lessThan(0.0).select(float(-1e-5), float(1e-5)));
  return atan(y, safeX);
});

export const sdBox3Tsl = Fn(([p_in, b_in]: [TslNode, TslNode]) => {
  const q = abs(vec3(p_in)).sub(vec3(b_in));
  return length(max(q, vec3(0.0))).add(min(max(q.x, max(q.y, q.z)), float(0.0)));
});

export const sdCapsuleTsl = Fn(([p_in, a_in, b_in, r_in]: [TslNode, TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const a = vec3(a_in);
  const b = vec3(b_in);
  const pa = p.sub(a);
  const ba = b.sub(a);
  const h = clamp(dot(pa, ba).div(max(float(1e-6), dot(ba, ba))), float(0.0), float(1.0));
  return length(pa.sub(ba.mul(h))).sub(float(r_in));
});

export const sminTsl = Fn(([a_in, b_in, k_in]: [TslNode, TslNode, TslNode]) => {
  const a = float(a_in);
  const b = float(b_in);
  const k = float(k_in);
  const h = max(k.sub(abs(a.sub(b))), float(0.0)).div(k);
  return min(a, b).sub(h.mul(h).mul(k).mul(0.25));
});

export const smaxTsl = Fn(([a_in, b_in, k_in]: [TslNode, TslNode, TslNode]) => {
  const a = float(a_in);
  const b = float(b_in);
  const k = float(k_in);
  const h = max(k.sub(abs(a.sub(b))), float(0.0)).div(k);
  return max(a, b).add(h.mul(h).mul(k).mul(0.25));
});

export const evalCanyonCurveXTsl = Fn(([pz_in]: [TslNode]) => {
  const pz = float(pz_in);
  const depthRamp = smoothstep(float(0.0), float(1.85), pz);
  return depthRamp.mul(sin(pz.mul(0.21).sub(0.22)).mul(0.24));
});

export const evalBridgeDeckYTsl = Fn(([pz_in]: [TslNode]) => {
  const s = clamp(float(pz_in).sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
  return float(-1.75).add(s.mul(0.13)).sub(s.mul(float(1.0).sub(s)).mul(1.68));
});

export const evalBridgeCableYTsl = Fn(([pz_in]: [TslNode]) => {
  const sc = clamp(
    float(pz_in).sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN),
    float(0.0),
    float(1.0)
  );
  return float(-0.62).sub(sc.mul(0.36)).sub(sc.mul(float(1.0).sub(sc)).mul(3.44));
});

export const evalBridgeCableXTsl = Fn(([pz_in]: [TslNode]) => {
  const sc = clamp(
    float(pz_in).sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN),
    float(0.0),
    float(1.0)
  );
  return float(WEST_BRIDGE_TOWER_X).sub(sc.mul(float(1.0).sub(sc)).mul(0.64));
});

export const evalBridgeDeckHalfWTsl = Fn(([pz_in]: [TslNode]) => {
  const s = clamp(float(pz_in).sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
  return float(BRIDGE_DECK_HALF_W).sub(s.mul(float(1.0).sub(s)).mul(0.32));
});

export const evalMidWireXTsl = Fn(([pz_in]: [TslNode]) => {
  const pz = float(pz_in);
  const sc = clamp(
    pz.sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN),
    float(0.0),
    float(1.0)
  );
  const xCab = evalBridgeCableXTsl(pz);
  const xDeck = evalBridgeDeckHalfWTsl(pz);
  const xHangerMid = xCab.add(xDeck).mul(0.5);
  const endBlend = smoothstep(float(0.0), float(0.058), sc).mul(invSmoothstep(0.942, 1.0, sc));
  return mix(xCab, xHangerMid, endBlend);
});

export const evalMidWireYTsl = Fn(([pz_in]: [TslNode]) => {
  const pz = float(pz_in);
  return evalBridgeCableYTsl(pz).add(evalBridgeDeckYTsl(pz)).mul(0.5);
});

export const evalArchSpineYTsl = Fn(([px_in]: [TslNode]) => {
  const px = float(px_in);
  const dx = px.sub(WEST_ARCH_APEX_X);
  const riseRight = clamp(px, float(-2.2), float(2.2)).mul(WEST_ARCH_TILT_X);
  return float(WEST_ARCH_CROWN_Y).add(riseRight).sub(dx.mul(dx).mul(WEST_ARCH_CURV));
});

export const evalBasinRadiusTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  return length(
    vec2(p.x.sub(WEST_POOL_X).mul(WEST_POOL_X_SCALE), p.z.sub(WEST_POOL_Z).mul(WEST_POOL_Z_SCALE))
  );
});
