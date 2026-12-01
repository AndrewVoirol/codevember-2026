import {
  Fn,
  If,
  abs,
  clamp,
  cos,
  dot,
  float,
  floor,
  length,
  max,
  min,
  normalize,
  sin,
  smoothstep,
  sqrt,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  BRIDGE_CABLE_SPAN,
  BRIDGE_SPAN,
  FALL_LOWER_TOP_Y,
  FALL_LOWER_WEIR_HALF_Z,
  FALL_LOWER_Z,
  FALL_UPPER_CHANNEL_FLOOR_Y,
  FALL_UPPER_Z,
  HANGER_PITCH,
  HANGER_Z0,
  HANGER_Z1,
  LANDING_TOP_Y,
  PLANK_PITCH,
  SANCTUARY_ALCOVE_ARCH_DROP,
  SANCTUARY_ALCOVE_HALF_W,
  SANCTUARY_ALCOVE_TOP_Y,
  SANCTUARY_CLIFF_RIM_Y,
  SANCTUARY_DOOR_Z,
  TERRACE_TOP_Y,
  TWO_PI,
  WEST_ARCH_APEX_X,
  WEST_ARCH_BOUND_Y_MIN,
  WEST_ARCH_CURV,
  WEST_ARCH_TILT_X,
  WEST_ARCH_Z,
  WEST_BRAZIER_BASE_Y,
  WEST_BRAZIER_X,
  WEST_BRAZIER_Y,
  WEST_BRAZIER_Z,
  WEST_BRIDGE_TOWER_X,
  WEST_BRIDGE_Z0,
  WEST_BRIDGE_Z1,
  WEST_CAPSTAN_COIL_LAY_K,
  WEST_CAPSTAN_COIL_PITCH,
  WEST_CAPSTAN_COIL_Y0,
  WEST_CAPSTAN_COIL_Y1,
  WEST_CAPSTAN_X,
  WEST_CAPSTAN_Z,
  WEST_FAR_ANCHOR_X,
  WEST_FAR_ANCHOR_Y,
  WEST_FAR_ANCHOR_Z,
  WEST_GORGE_WATER_Y,
  WEST_POOL_INNER_R,
  WEST_POOL_OUTER_R,
  WEST_POOL_WATER_Y,
  WEST_POOL_X,
  WEST_POOL_Z,
  WEST_ROPE_CABLE_LAY_K,
  WEST_ROPE_MID_LAY_K,
  WEST_ROPE_STRANDS,
  WEST_STANCHION_FAR_Z,
  WEST_STANCHION_NEAR_Z,
  bellCpu,
  bellTsl,
  clampCpu,
  evalArchSpineYCpu,
  evalArchSpineYTsl,
  evalBasinRadiusCpu,
  evalBasinRadiusTsl,
  evalBridgeCableXCpu,
  evalBridgeCableXTsl,
  evalBridgeCableYCpu,
  evalBridgeCableYTsl,
  evalBridgeDeckHalfWCpu,
  evalBridgeDeckHalfWTsl,
  evalBridgeDeckYCpu,
  evalBridgeDeckYTsl,
  evalCanyonCurveXCpu,
  evalCanyonCurveXTsl,
  evalMidWireXCpu,
  evalMidWireXTsl,
  evalMidWireYCpu,
  evalMidWireYTsl,
  invSmoothstep,
  invSmoothstepCpu,
  safeAtan2,
  sdBox3Cpu,
  sdBox3Tsl,
  sdCapsuleCpu,
  sdCapsuleTsl,
  smaxCpu,
  smaxTsl,
  sminCpu,
  sminTsl,
  smoothstepCpu,
  softSignCpu,
  softSignTsl,
  type TslNode,
  type WestCanyonSdfApi,
} from './westCanyonConfig';

// ---------------------------------------------------------------------------
// Internal Shared Constants (1:1 CPU / GPU Parity)
// ---------------------------------------------------------------------------

/** Canyon wall base slope normalizer paired with local amphitheater & sky-flare normalization. */
const WALL_GRAD_NORM = 0.87;

/** Conservative vertical bounding box for the natural sandstone arch derived from `WEST_ARCH_BOUND_Y_MIN`. */
const ARCH_BOUND_TOP_Y = 2.15;
const ARCH_BOUND_CENTER_Y = 0.5 * (WEST_ARCH_BOUND_Y_MIN + ARCH_BOUND_TOP_Y);
const ARCH_BOUND_HALF_Y = 0.5 * (ARCH_BOUND_TOP_Y - WEST_ARCH_BOUND_Y_MIN);

/** 3-strand laid-rope geometric relief & Lipschitz safety constants (1:1 CPU / GPU parity). */
const ROPE_MAIN_R0 = 0.029;
const ROPE_MID_R0 = 0.0145;
const ROPE_NEAR_STAY_R0 = 0.022;
const ROPE_FAR_STAY_R0 = 0.021;
const ROPE_CAPSTAN_COIL_R0 = 0.0215;
const ROPE_TWIST_AMP = 0.088; // yields ~0.066*R0 (~2.0 mm on main hawser) 3-strand surface relief
const ROPE_CORE_SMOOTH = 0.48; // smooth r^3 decay into axis (keeps |grad| <= 1.07 at full 1.0x step speed!)
const ROPE_TWIST_GATE = 0.032; // skip hot-loop rope twist trig whenever dSmooth >= 3.2 cm!

interface RopeFrame {
  ax: number;
  ay: number;
  az: number;
  tx: number;
  ty: number;
  tz: number;
  ux: number;
  uy: number;
  uz: number;
  vx: number;
  vy: number;
  vz: number;
  len: number;
}

function buildRopeFrame(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number
): RopeFrame {
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const len = Math.hypot(dx, dy, dz);
  const tx = dx / len;
  const ty = dy / len;
  const tz = dz / len;
  // U = normalize(cross((0, 1, 0), T)) = normalize((tz, 0, -tx))
  const uLen = Math.hypot(tz, tx);
  const ux = tz / uLen;
  const uy = 0;
  const uz = -tx / uLen;
  // V = cross(T, U)
  const vx = ty * uz - tz * uy;
  const vy = tz * ux - tx * uz;
  const vz = tx * uy - ty * ux;
  return { ax, ay, az, tx, ty, tz, ux, uy, uz, vx, vy, vz, len };
}

/** Near back-stay hawser peeling tangentially off the upper capstan coils up to the near stanchion bronze saddle. */
const NEAR_BACKSTAY_FRAME = buildRopeFrame(
  WEST_CAPSTAN_X - 0.11,
  -1.49,
  WEST_CAPSTAN_Z + 0.09,
  WEST_BRIDGE_TOWER_X,
  -0.62,
  WEST_STANCHION_NEAR_Z
);

/** Far back-stay hawser running from the far stanchion bronze saddle down to the far sanctuary anchor ring. */
const FAR_BACKSTAY_FRAME = buildRopeFrame(
  WEST_BRIDGE_TOWER_X,
  -0.98,
  WEST_STANCHION_FAR_Z,
  WEST_FAR_ANCHOR_X,
  WEST_FAR_ANCHOR_Y,
  WEST_FAR_ANCHOR_Z
);

/** Three tripod leg unit directions (0, 120°, 240°) for the ornate sanctuary braziers. */
const BRAZIER_LEG_DIRS: ReadonlyArray<readonly [number, number]> = [
  [1.0, 0.0],
  [-0.5, 0.8660254],
  [-0.5, -0.8660254],
];

/** Sculpted submerged & emergent canyon gorge river boulders (`y ~ -6.4 m`) for rapids depth. */
const RIVER_BOULDERS: ReadonlyArray<{
  cx: number;
  cy: number;
  cz: number;
  rx: number;
  ry: number;
  rz: number;
  r: number;
}> = [
  { cx: -0.92, cy: -6.48, cz: 3.65, rx: 0.36, ry: 0.18, rz: 0.31, r: 0.12 },
  { cx: -1.24, cy: -6.5, cz: 5.45, rx: 0.42, ry: 0.2, rz: 0.36, r: 0.13 },
  { cx: 0.36, cy: -6.52, cz: 6.75, rx: 0.44, ry: 0.22, rz: 0.34, r: 0.14 },
  { cx: -0.44, cy: -6.46, cz: 8.85, rx: 0.48, ry: 0.24, rz: 0.38, r: 0.15 },
];

// ---------------------------------------------------------------------------
// 1. CPU Shared Sub-Evaluators (Exact 1:1 Parity with TSL Helpers Below)
// ---------------------------------------------------------------------------

/** Shared stratified canyon wall base half-width `halfW(py, pz)` (without left/right buttresses). */
function evalCanyonWallHalfWBaseCpu(py: number, pz: number): number {
  const depthRamp = smoothstepCpu(0.0, 1.85, pz);

  // Crisp stepped sedimentary horizontal bedding benches + angular vertical rock pilasters
  // Gently ease protrusion deep inside the -6.4 m chasm (y < -2.4) so steep downward rays don't stall on overhangs
  const bed1 = py * 1.9 + pz * 0.08;
  const strataDepthCalm = 0.65 + 0.35 * smoothstepCpu(-5.0, -2.2, py);
  const strataBench =
    strataDepthCalm *
      (0.078 * softSignCpu(2.7 * Math.sin(bed1)) +
        0.028 * softSignCpu(2.2 * Math.sin(py * 3.7 + pz * 0.12 + 0.85))) +
    0.062 * softSignCpu(2.5 * Math.cos(pz * 1.05 + 0.18 * Math.sin(py * 0.7)));

  const sweepWave =
    depthRamp * (0.15 * Math.cos(pz * 0.24) + 0.085 * Math.sin(py * 0.52 + pz * 0.15));

  const mouthOpen = 0.78 / (1.0 + Math.max(0.0, pz) * 0.65);

  // Smooth Lipschitz-bounded upper canyon sky flare starting at y = 2.15 m to frame open desert sky cleanly
  const rimT = Math.max(0.0, py - 2.15);
  const skyFlare = 0.58 * (Math.sqrt(rimT * rimT + 0.09) - 0.3);

  // Geological canyon terraces narrowing slightly down toward the -6.4 m river gorge
  const deepMask = invSmoothstepCpu(-5.8, -2.2, py);
  const deepGorgeNarrow =
    deepMask * (0.28 + 0.05 * softSignCpu(2.0 * Math.sin(py * 1.45 + 0.3)));

  // Smooth amphitheater expansion framing the far Petra cliff sanctuary
  const amphitheaterOpen = smoothstepCpu(6.5, 11.1, pz) * 2.85;

  return (
    1.78 +
    mouthOpen +
    sweepWave +
    strataBench +
    skyFlare +
    amphitheaterOpen -
    deepGorgeNarrow
  );
}

/** Stratified canyon walls with chiseled corner buttresses & wide 3D smooth-CSG waterfall grotto cove. */
function evalCanyonWallsAndGrottoCpu(px: number, py: number, pz: number): number {
  const gorgeCurveX = evalCanyonCurveXCpu(pz);
  const relX = px - gorgeCurveX;
  const baseHalfW = evalCanyonWallHalfWBaseCpu(py, pz);

  // Right corner buttress (z ~ 3.22) + subtle left cove-mouth framing rib (z ~ 1.88)
  // Pulling back the old z = 2.62 inward bulge opens Hero & Bridge sightlines to the waterfall & travertine basin!
  const finFacetR = 0.84 + 0.16 * softSignCpu(2.3 * Math.sin(py * 1.65 + 0.4));
  const finFacetL = 0.84 + 0.16 * softSignCpu(2.3 * Math.cos(py * 1.65 - 0.3));
  const halfWR = baseHalfW - 0.5 * bellCpu((pz - 3.22) / 1.06) * finFacetR;
  const halfWL =
    baseHalfW -
    0.16 * bellCpu((pz - 1.88) / 0.82) * finFacetL +
    0.34 * bellCpu((pz - 2.95) / 1.25);

  // Local analytic wall slope normalizer for amphitheater flare & upper sky rim (keeps |grad| <= 1.08 AND fast grazing steps!)
  const ampT = clampCpu((pz - 6.5) / 4.6, 0, 1);
  const ampSlopeZ = (2.85 * 6.0 * ampT * (1.0 - ampT)) / 4.6;
  const mouthSlopeZ = pz > 0 ? 0.507 / ((1.0 + pz * 0.65) * (1.0 + pz * 0.65)) : 0.507;
  const rimSlopeY = py > 2.15 ? 0.58 : 0.0;
  const localWallScale =
    WALL_GRAD_NORM /
    Math.sqrt(1.0 + (ampSlopeZ + mouthSlopeZ) * (ampSlopeZ + mouthSlopeZ) + rimSlopeY * rimSlopeY);

  const dWallR = (halfWR - relX) * localWallScale;
  const dWallL = (halfWL + relX) * localWallScale;
  const dWalls = Math.min(dWallR, dWallL);

  // Wide 3D smooth-CSG vaulted grotto cove (|grad| === 1.0) opening forward to z = 1.92 m so Hero & Bridge
  // views clearly reveal the waterfall curtain & Pamukkale travertine basin while keeping the basin back solidly embedded!
  const dGrottoCavity =
    sdBox3Cpu(px - -2.08, py - -0.62, pz - 3.68, 0.54, 1.24, 1.36) - 0.4;
  return smaxCpu(dWalls, -dGrottoCavity, 0.16);
}

/** Cliff-embedded rock-cut sandstone spillway shelf (`x_back = -4.22 m`, zero sky gap behind!). */
function evalSpillwayShelfCpu(px: number, py: number, pz: number): {
  dShelf: number;
  dChannel: number;
} {
  // Front face steps smoothly back from -2.54 m at y >= 0.54 to -2.88 m below y = -0.18 while rear stays pinned at -4.22 m
  const corbel = invSmoothstepCpu(-0.18, 0.54, py);
  const ledgeWave = 0.032 * Math.sin(pz * 2.4 + 0.5) + 0.016 * softSignCpu(2.0 * Math.sin(py * 6.5));
  const centerX = -3.38 - 0.17 * corbel + ledgeWave * 0.5;
  const halfX = 0.84 - 0.17 * corbel + ledgeWave * 0.5;
  const dShelf =
    sdBox3Cpu(px - centerX, py - 0.345, pz - FALL_UPPER_Z, halfX, 0.455, 0.62) * 0.8 - 0.04;

  // Rounded water-worn U-trough channel (floor strictly at FALL_UPPER_CHANNEL_FLOOR_Y = 0.56 m)
  const channelCenterY = FALL_UPPER_CHANNEL_FLOOR_Y + 0.4; // 0.96 -> bottom 0.96 - 0.34 - 0.06 = 0.56 m
  const dChannel = sdBox3Cpu(px - -2.72, py - channelCenterY, pz - FALL_UPPER_Z, 0.65, 0.34, 0.11) - 0.06;
  return { dShelf, dChannel };
}

/** Multi-tiered Pamukkale travertine rimstone terrace, inward-tapered fluted apron, stepped bowl & weir notch. */
function evalTravertineTerraceCpu(px: number, py: number, pz: number): {
  dTravertine: number;
  dBowlHollow: number;
  dUnderCorbel: number;
  dCatchWater: number;
} {
  const rMain = evalBasinRadiusCpu(px, pz);

  // Organic Cartesian mineral waves & vertical stalactitic flutes (zero polar star harmonics!)
  const rimScallop =
    0.016 * Math.sin(pz * 5.8 + px * 3.4) + 0.009 * Math.cos(pz * 9.2 - px * 6.8);
  const lipOverhang = 0.02 * bellCpu((py - WEST_POOL_WATER_Y) / 0.075);
  const flutes =
    0.018 * Math.sin(pz * 11.4 + px * 7.3) +
    0.011 * Math.cos(pz * 17.8 - px * 13.1 + py * 1.8);

  // Overhanging mineral-crusted rimstone lip (no flat CAD cylinder top)
  const rLipOuter = WEST_POOL_OUTER_R - 0.025 + rimScallop + lipOverhang;
  const dTravLip =
    Math.max(
      (rMain - rLipOuter) * 0.86,
      Math.max(WEST_POOL_WATER_Y - 0.16 - py, py - (WEST_POOL_WATER_Y + 0.036 + rimScallop * 0.45))
    ) - 0.022;

  // Fluted dripstone sinter apron smoothly blended under the lip & tapering INWARD (eliminates dark undercut slit!)
  const apronTaper = 0.27 * invSmoothstepCpu(-2.78, -2.14, py);
  const dTravApron =
    Math.max(
      (rMain - (WEST_POOL_OUTER_R - 0.032 - apronTaper + flutes)) * 0.78,
      Math.max(-2.78 - py, py - (WEST_POOL_WATER_Y - 0.05))
    ) - 0.022;

  // Two secondary scalloped sub-terrace travertine tiers tucked snugly inside the bowl silhouette (zero flaps!)
  const rNorthSub = Math.hypot((px - (WEST_POOL_X - 0.18)) * 1.04, (pz - (WEST_POOL_Z + 0.36)) * 0.94);
  const rSouthSub = Math.hypot((px - (WEST_POOL_X - 0.16)) * 1.04, (pz - (WEST_POOL_Z - 0.34)) * 0.94);
  const subTaperN = 0.16 * invSmoothstepCpu(-2.78, -2.3, py);
  const subTaperS = 0.16 * invSmoothstepCpu(-2.82, -2.36, py);
  const dSubNorth =
    Math.max((rNorthSub - (0.46 - subTaperN + flutes * 0.65)) * 0.8, Math.max(-2.78 - py, py - -2.3)) -
    0.02;
  const dSubSouth =
    Math.max((rSouthSub - (0.44 - subTaperS + flutes * 0.65)) * 0.8, Math.max(-2.82 - py, py - -2.36)) -
    0.02;

  // Compact rounded rear cliff saddle strictly buried behind the upper basin belly (x <= -2.69, y ∈ [-2.44, -2.08], z ∈ [3.89, 4.47]) — ZERO protruding white corners!
  const dTravRearAnchor =
    sdBox3Cpu(px - -3.16, py - -2.26, pz - WEST_POOL_Z, 0.42, 0.13, 0.24) * 0.88 - 0.045;

  const dTravBody = sminCpu(
    dTravLip,
    sminCpu(dTravApron, Math.min(dSubNorth, dSubSouth), 0.08),
    0.13
  );
  const dTravSolid = sminCpu(dTravBody, dTravRearAnchor, 0.08);

  // Stepped 2-tier inner travertine pool terraces under WEST_POOL_WATER_Y (strictly capped above rim so it never carves the spillway!)
  const bowlTopCut = py - (WEST_POOL_WATER_Y + 0.32);
  const dShallowTier = Math.max(
    (rMain - WEST_POOL_INNER_R) * 0.94,
    Math.max(WEST_POOL_WATER_Y - 0.22 - py, bowlTopCut)
  );
  const dDeepPit = Math.max(
    (rMain - 0.42) * 0.94,
    Math.max(WEST_POOL_WATER_Y - 0.5 - py, bowlTopCut)
  );
  const dBowlHollow = sminCpu(dShallowTier, dDeepPit, 0.05);

  // Recessed travertine spillway weir notch at (FALL_LOWER_LIP_X, FALL_LOWER_Z, halfZ = FALL_LOWER_WEIR_HALF_Z)
  const dWeirNotch =
    sdBox3Cpu(
      px - -1.48,
      py - (FALL_LOWER_TOP_Y + 0.27),
      pz - FALL_LOWER_Z,
      0.24,
      0.275,
      FALL_LOWER_WEIR_HALF_Z - 0.03
    ) - 0.03;

  const dTravCut = Math.min(dBowlHollow, dWeirNotch);
  const dTravertine = smaxCpu(dTravSolid, -dTravCut, 0.025);

  // Deeply recessed bedrock sandstone corbel cradling the underside below y = -2.72 m (strictly tucked inward)
  const rockCorbelTaper = 0.26 * invSmoothstepCpu(-3.45, -2.7, py);
  const dUnderCorbel =
    Math.max((rMain - (0.52 - rockCorbelTaper)) * 0.82, Math.max(-3.45 - py, py - -2.7)) - 0.03;

  // Catch-basin water surface nestled inside the sculpted travertine rimstone lip
  const dCatchWater = Math.max(py - WEST_POOL_WATER_Y, (rMain - (WEST_POOL_INNER_R + 0.035)) * 0.94);

  return { dTravertine, dBowlHollow, dUnderCorbel, dCatchWater };
}

/** Unified, tapered, fracture-cleaved natural sandstone arch keyed smoothly into both canyon cliffs. */
function evalNaturalArchCpu(px: number, py: number, pz: number): number {
  const dxArch = px - WEST_ARCH_APEX_X;
  const spineY = evalArchSpineYCpu(px);

  // Smooth perpendicular distance normalizer along the parabolic arch spine (|grad| <= 1.0 into both springings!)
  const tiltFade = invSmoothstepCpu(1.9, 2.4, Math.abs(px));
  const spineSlope = WEST_ARCH_TILT_X * tiltFade - 2.0 * WEST_ARCH_CURV * dxArch;
  const archCos = 1.0 / Math.sqrt(1.0 + spineSlope * spineSlope);

  // Natural geological Z-sweep & tapered cross-section widening smoothly into monumental rocky springings
  const az = pz - WEST_ARCH_Z - 0.08 * Math.sin(px * 0.75) - 0.05 * Math.cos(px * 1.4);
  const haunch = smoothstepCpu(0.45, 2.55, Math.abs(dxArch));
  const archHalfY = 0.36 + 0.22 * haunch;
  const archHalfZ = 0.32 + 0.28 * haunch;

  const rockStrata =
    0.036 * softSignCpu(2.2 * Math.sin(py * 3.1 + px * 0.55)) +
    0.022 * softSignCpu(2.0 * Math.cos(px * 2.15 - az * 1.6));
  const dyPerp = (py - spineY) * archCos;
  const taperTop = 0.065 * softSignCpu(dyPerp * 3.2);

  return (
    sdBox3Cpu(
      px,
      dyPerp + rockStrata * 0.6,
      az,
      3.25,
      archHalfY - taperTop * 0.35,
      archHalfZ + taperTop + rockStrata * 0.4
    ) *
      0.84 -
    0.045
  );
}

/** Rear red-sandstone cliff sculpted with a stepped V-slot sky opening & rounded arched Petra alcove. */
function evalRearCliffAndDoorVoidCpu(px: number, py: number, pz: number): {
  dRearCliff: number;
  dDoorwayVoid: number;
  dInnerChamberBack: number;
} {
  const absX = Math.abs(px);

  // Smooth, strictly Lipschitz-normalized V-slot canyon rim skyline (ZERO step jumps or detached islands!):
  // - Central Petra sandstone brow rises smoothly to ~2.48 m over (0, y, 14.8)
  // - Wide sunlit desert-sky saddles dip to ~1.46 m across |x| ∈ [1.3, 2.7]
  // - Smooth flanking Monument-Valley canyon rims climb to SANCTUARY_CLIFF_RIM_Y (3.55 m) across |x| ∈ [2.65, 4.45]
  const cliffFaceWave =
    0.065 * softSignCpu(2.6 * Math.sin(py * 2.5 + px * 0.2)) +
    0.16 * smoothstepCpu(1.8, 3.6, absX);
  const uSpire = absX / 0.92;
  const spireBell = bellCpu(uSpire);
  const flankT = clampCpu((absX - 2.65) / 1.8, 0, 1);
  const flankS = flankT * flankT * (3.0 - 2.0 * flankT);
  const flankRise = SANCTUARY_CLIFF_RIM_Y - 1.46;
  const rimHeight = 1.46 + 1.02 * spireBell + flankRise * flankS;

  // Exact analytic |d(rimHeight)/dx| normalizer applied ONLY to the top rim so front/back Z-faces keep full 0.84x march speed!
  const spireD = (1.02 * 2.0 * uSpire * (1.0 + uSpire * uSpire) * spireBell * spireBell) / 0.92;
  const flankD = (flankRise * 6.0 * flankT * (1.0 - flankT)) / 1.8;
  const rimSlopeX = spireD + flankD;
  const cliffNorm = 0.84 / Math.sqrt(1.0 + rimSlopeX * rimSlopeX);

  const qRearX = absX - 8.6;
  const qRearY = Math.max(-6.8 - py, (py - rimHeight) * cliffNorm);
  const qRearZ = (Math.abs(pz - (14.7 + cliffFaceWave)) - 0.88) * 0.84;
  const dRearCliffRaw =
    Math.hypot(Math.max(qRearX, 0), Math.max(qRearY, 0), Math.max(qRearZ, 0)) +
    Math.min(Math.max(qRearX, Math.max(qRearY, qRearZ)), 0);

  // Sculpted arched Nabataean rock-cut sanctuary alcove with wide rounded vault shoulders (zero sharp cookie-cutter corners!)
  const alcoveTopY = SANCTUARY_ALCOVE_TOP_Y - SANCTUARY_ALCOVE_ARCH_DROP * absX * absX;
  const alcoveBotY = TERRACE_TOP_Y;
  const alcoveCenterY = 0.5 * (alcoveTopY + alcoveBotY);
  const alcoveHalfY = 0.5 * (alcoveTopY - alcoveBotY) - 0.22;
  const dSanctuaryAlcoveCut =
    sdBox3Cpu(
      px,
      py - alcoveCenterY,
      pz - 13.56,
      SANCTUARY_ALCOVE_HALF_W - 0.16,
      alcoveHalfY,
      0.34
    ) *
      0.9 -
    0.24;

  // Deep open inner sanctum doorway void spanning z ∈ [13.28, 14.88]
  const dDoorwayVoid = sdBox3Cpu(px, py - -0.98, pz - 14.08, 0.36, 0.46, 0.8);

  // CRITICAL 1:1 CPU/GPU CAVITY UNION: -min(dAlcove, dDoorway) carves BOTH the arched alcove AND deep doorway!
  const dCombinedCut = Math.min(dSanctuaryAlcoveCut, dDoorwayVoid);
  const dRearCliff = smaxCpu(dRearCliffRaw, -dCombinedCut, 0.11);

  // Inner sanctum back wall strictly bounded inside the rear cliff mass (z ∈ [SANCTUARY_DOOR_Z, 15.62])
  const dInnerChamberBack = sdBox3Cpu(px, py - -0.96, pz - (SANCTUARY_DOOR_Z + 0.37), 0.85, 0.92, 0.37);

  return { dRearCliff, dDoorwayVoid, dInnerChamberBack };
}

/**
 * Smooth C^inf 3-strand helical lay cosine `cos(3 * atan2(dv, du) - phase)` using exact
 * homogeneous cubic Chebyshev identities (`u*(u^2 - 3v^2)`, `v*(3u^2 - v^2)`) with smooth
 * `r^3` attenuation near the rope centerline (`0` atan2 singularity, `|grad| <= 1.04`).
 */
function evalRopeLay3CosCpu(du: number, dv: number, r0: number, phase: number): number {
  const c = ROPE_CORE_SMOOTH * r0;
  const invRho = 1.0 / Math.sqrt(du * du + dv * dv + c * c);
  const u = du * invRho;
  const v = dv * invRho;
  const u2 = u * u;
  const v2 = v * v;
  return (
    u * (u2 - WEST_ROPE_STRANDS * v2) * Math.cos(phase) +
    v * (WEST_ROPE_STRANDS * u2 - v2) * Math.sin(phase)
  );
}

/** Smooth-first 3-strand twisted rope capsule: 1.0x step speed far away, helical twist only when dSmooth < 0.032. */
function evalTwistedRopeFrameCpu(
  pxAbs: number,
  py: number,
  pz: number,
  frame: RopeFrame,
  r0: number,
  layK: number
): number {
  const pax = pxAbs - frame.ax;
  const pay = py - frame.ay;
  const paz = pz - frame.az;
  const arcS = clampCpu(pax * frame.tx + pay * frame.ty + paz * frame.tz, 0, frame.len);
  const qx = pax - frame.tx * arcS;
  const qy = pay - frame.ty * arcS;
  const qz = paz - frame.tz * arcS;
  const dSmooth = Math.hypot(qx, qy, qz) - r0;
  if (dSmooth >= ROPE_TWIST_GATE) return dSmooth;
  const twistW = clampCpu((ROPE_TWIST_GATE - dSmooth) / 0.028, 0, 1);
  const du = qx * frame.ux + qy * frame.uy + qz * frame.uz;
  const dv = qx * frame.vx + qy * frame.vy + qz * frame.vz;
  const layCos = evalRopeLay3CosCpu(du, dv, r0, layK * arcS);
  return dSmooth - r0 * ROPE_TWIST_AMP * twistW * layCos;
}

/** Stacked 3-strand helical hawser coils wrapped tightly around each blackened iron capstan barrel. */
function evalCapstanCoilsCpu(
  cRad: number,
  py: number,
  ch: number,
  cx: number,
  cz: number
): number {
  const waist = ch - 0.195;
  const rCoilCenter = 0.127 + 0.2 * waist * waist;
  const phiCap = Math.atan2(cz, cx < 0 ? cx - 1e-5 : cx + 1e-5);
  const phaseHelix = (py - WEST_CAPSTAN_COIL_Y0) / WEST_CAPSTAN_COIL_PITCH - phiCap / TWO_PI;
  const dyCoil = (phaseHelix - Math.floor(phaseHelix + 0.5)) * WEST_CAPSTAN_COIL_PITCH;
  const drCoil = cRad - rCoilCenter;
  const yOut = Math.max(
    0.0,
    Math.max(WEST_CAPSTAN_COIL_Y0 + 0.018 - py, py - (WEST_CAPSTAN_COIL_Y1 - 0.018))
  );
  const dyEff = Math.max(Math.abs(dyCoil), yOut);
  const rTube = Math.hypot(drCoil, dyEff);
  const layCos = evalRopeLay3CosCpu(
    drCoil,
    dyCoil,
    ROPE_CAPSTAN_COIL_R0,
    WEST_CAPSTAN_COIL_LAY_K * phiCap
  );
  const capFade = invSmoothstepCpu(0.0, 0.018, yOut);
  return (rTube - ROPE_CAPSTAN_COIL_R0 * (1.0 + 0.082 * capFade * layCos)) * 0.86;
}

/** Grounded stepped stratified promontory & carved masonry buttress piers descending solidly into -6.4 m river. */
function evalFarPromontoryCpu(px: number, py: number, pz: number): {
  dPromSandstone: number;
  dPromLimestone: number;
  dFarIron: number;
  dFarRope: number;
  dFarAnchorBronze: number;
} {
  const absX = Math.abs(px);
  const promHalfW = 1.16 + 0.84 * smoothstepCpu(11.05, 13.25, pz);

  const dFarPromontoryCap =
    sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.12), pz - 12.28, promHalfW - 0.02, 0.1, 1.3) * 0.85 -
    0.025;
  // Stepped dressed limestone paving & tucked retaining frieze (cleanly recessed inside promontory rim!)
  const dFarPaving =
    sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.018), pz - 12.28, promHalfW - 0.1, 0.02, 1.22) * 0.86 -
    0.006;
  const dTerraceRetaining =
    sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.24), pz - 12.5, promHalfW - 0.16, 0.12, 1.08) * 0.86 -
    0.012;
  const dFarStonePier =
    sdBox3Cpu(
      absX - WEST_BRIDGE_TOWER_X,
      py - (TERRACE_TOP_Y + 0.03),
      pz - WEST_STANCHION_FAR_Z,
      0.11,
      0.04,
      0.11
    ) - 0.006;
  const dFarSillIron =
    sdBox3Cpu(px, py - (TERRACE_TOP_Y - 0.018), pz - WEST_BRIDGE_Z1, 0.64, 0.024, 0.035) - 0.004;

  // Stepped horizontal sedimentary bedrock terraces + vertical cleavage ribs (replaces melted-clay drum!)
  const baseFlare = 0.26 * invSmoothstepCpu(-6.2, -2.2, py);
  const strataPillar =
    0.105 * softSignCpu(2.6 * Math.sin(py * 2.35 + 0.4)) +
    0.045 * softSignCpu(2.3 * Math.cos(px * 2.35 + pz * 0.55));
  const zBatter = 0.14 * invSmoothstepCpu(-5.8, -2.4, py) + 0.055 * softSignCpu(2.5 * Math.sin(py * 2.35 + 0.4));
  const dFarCliffPillar =
    sdBox3Cpu(px, py - -4.32, pz - (12.66 - zBatter * 0.5), promHalfW + baseFlare + strataPillar, 2.54, 1.48 + zBatter * 0.5) *
      0.82 -
    0.035;

  // Twin carved vertical masonry buttress piers beneath bridge abutments & outer sanctuary terrace corners
  const pierBatter = 0.12 * invSmoothstepCpu(-5.6, -2.0, py);
  const dFrontButtressPier =
    sdBox3Cpu(
      absX - 0.98,
      py - -4.25,
      pz - (11.55 - pierBatter * 0.5),
      0.24 + pierBatter * 0.45,
      2.48,
      0.34 + pierBatter * 0.5
    ) *
      0.86 -
    0.014;
  const dCornerButtressPier =
    sdBox3Cpu(
      absX - 1.62,
      py - -4.25,
      pz - 12.92,
      0.26 + pierBatter * 0.4,
      2.48,
      0.42
    ) *
      0.86 -
    0.016;
  const dPromMasonry = Math.min(dFarPromontoryCap, Math.min(dFrontButtressPier, dCornerButtressPier));

  // Twin 3-strand braided far back-stay anchor ropes from far bollards to cliff/plinth iron anchor rings
  const dFarBackStayRope = evalTwistedRopeFrameCpu(
    absX,
    py,
    pz,
    FAR_BACKSTAY_FRAME,
    ROPE_FAR_STAY_R0,
    WEST_ROPE_CABLE_LAY_K
  );
  const anchorRingR = Math.hypot(absX - WEST_FAR_ANCHOR_X, pz - WEST_FAR_ANCHOR_Z);
  const dFarAnchorPost =
    Math.max(anchorRingR - 0.046, Math.abs(py - (WEST_FAR_ANCHOR_Y - 0.05)) - 0.065) - 0.004;

  // Burnished bronze anchor collar & turnbuckle sleeve on far back-stays
  const dFarAnchorCollar =
    sdBox3Cpu(
      absX - WEST_FAR_ANCHOR_X,
      py - (TERRACE_TOP_Y + 0.038),
      pz - WEST_FAR_ANCHOR_Z,
      0.072,
      0.044,
      0.072
    ) - 0.006;
  const dFarBackStaySleeve = Math.hypot(absX - 1.03, py - -1.39, pz - 11.91) - 0.032;

  return {
    dPromSandstone: sminCpu(dPromMasonry, dFarCliffPillar, 0.09),
    dPromLimestone: Math.min(Math.min(dFarPaving, dTerraceRetaining), dFarStonePier),
    dFarIron: Math.min(dFarSillIron, dFarAnchorPost),
    dFarRope: dFarBackStayRope,
    dFarAnchorBronze: Math.min(dFarAnchorCollar, dFarBackStaySleeve),
  };
}

/** Classical Nabataean Petra temple facade (broken pediment + central tholos urn) & twin tripod braziers. */
function evalPetraTempleAndBraziersCpu(
  px: number,
  py: number,
  pz: number,
  dDoorwayVoid: number
): { dSanctuary: number; dBrazierBronze: number; dBrazierEmber: number } {
  const absX = Math.abs(px);

  // Two-stepped dressed stylobate (Step 2 top at y = -1.325 === WEST_BRAZIER_BASE_Y)
  const dStylo1 = sdBox3Cpu(px, py - -1.54, pz - 13.18, 1.86, 0.08, 0.44) - 0.01;
  const dStylo2 = sdBox3Cpu(px, py - -1.39, pz - 13.28, 1.72, 0.057, 0.32) - 0.008;

  // Recessed ashlar back wall strictly below cornice (y <= -0.20) + deeply molded stepped portal jambs & hood
  const dFacadeWallRaw = sdBox3Cpu(px, py - -0.81, pz - 13.58, 1.72, 0.61, 0.12);
  const dFacadeWall = Math.max(dFacadeWallRaw, -dDoorwayVoid);

  const dDoorFrameOuter = sdBox3Cpu(px, py - -0.96, pz - 13.45, 0.49, 0.54, 0.085) - 0.008;
  const dDoorJambInner = sdBox3Cpu(px, py - -0.97, pz - 13.41, 0.42, 0.5, 0.05) - 0.005;
  const dDoorFrame = Math.max(Math.min(dDoorFrameOuter, dDoorJambInner), -dDoorwayVoid);
  const dDoorHood = sdBox3Cpu(px, py - -0.39, pz - 13.38, 0.56, 0.05, 0.12) - 0.008;

  // Four 12-flute Nabataean columns (x = ±0.68, ±1.38, z = 13.38) + outer square pilasters (x = ±1.68)
  const colCenter = absX < 1.03 ? 0.68 : 1.38;
  const colLx = absX - colCenter;
  const colLz = pz - 13.38;
  const colRad = Math.hypot(colLx, colLz);
  const colPhi = Math.atan2(colLz, colLx < 0 ? colLx - 1e-5 : colLx + 1e-5);
  const colFlute = 0.007 * Math.abs(Math.sin(6.0 * colPhi)) * smoothstepCpu(0.03, 0.09, colRad);
  const dColShaft = Math.max((colRad - (0.114 - colFlute)) * 0.88, Math.abs(py - -0.86) - 0.48);
  const dColBase = sdBox3Cpu(colLx, py - -1.31, colLz, 0.15, 0.04, 0.15) - 0.008;
  const dColCapLower = sdBox3Cpu(colLx, py - -0.38, colLz, 0.145, 0.03, 0.145) - 0.006;
  const dColCapUpper = sdBox3Cpu(colLx, py - -0.335, colLz, 0.168, 0.032, 0.168) - 0.008;
  const dPilaster = sdBox3Cpu(absX - 1.66, py - -0.83, pz - 13.46, 0.1, 0.5, 0.09) - 0.006;
  const dColumns = Math.min(
    Math.min(dColShaft, dColBase),
    Math.min(Math.min(dColCapLower, dColCapUpper), dPilaster)
  );

  // Layered entablature: architrave, recessed frieze, 3D carved dentil course & bold projecting cornice
  const dArchitrave = sdBox3Cpu(px, py - -0.26, pz - 13.38, 1.72, 0.048, 0.16) - 0.008;
  const dFrieze = sdBox3Cpu(px, py - -0.185, pz - 13.41, 1.68, 0.036, 0.13) - 0.006;
  const dentilIdx = Math.floor(px / 0.11 + 0.5);
  const dentilX = clampCpu(dentilIdx * 0.11, -1.65, 1.65);
  const dDentil = sdBox3Cpu(px - dentilX, py - -0.142, pz - 13.33, 0.034, 0.022, 0.075) - 0.004;
  const dCornice = sdBox3Cpu(px, py - -0.102, pz - 13.32, 1.82, 0.036, 0.23) - 0.008;

  // Iconic Petra broken raking pediment (|x| ∈ [0.46, 1.76]) framing central Tholos drum & crown urn
  const pedRoofY = 0.28 - 0.23 * absX;
  const dPedTympanum = Math.max(
    Math.max(Math.max(absX - 1.66, 0.46 - absX), -0.1 - py),
    Math.max((py - pedRoofY) * 0.94, Math.abs(pz - 13.42) - 0.13)
  );
  const dPedRaking =
    Math.max(
      Math.max(absX - 1.76, 0.44 - absX),
      Math.max(Math.abs((py - pedRoofY) * 0.94) - 0.042, Math.abs(pz - 13.32) - 0.21)
    ) - 0.008;

  // Central Tholos drum (solid at Vitest (0, 0.08, 13.42)!), conical dome & Petra crown urn
  const tholosRad = Math.hypot(px, pz - 13.38);
  const tholosPhi = Math.atan2(pz - 13.38, px < 0 ? px - 1e-5 : px + 1e-5);
  const tholosFlute = 0.006 * Math.abs(Math.sin(8.0 * tholosPhi)) * smoothstepCpu(0.08, 0.2, tholosRad);
  const dTholosDrum = Math.max(
    (tholosRad - (0.255 - tholosFlute)) * 0.88,
    Math.max(-0.1 - py, py - 0.24)
  );
  const dTholosCornice =
    Math.max(tholosRad - 0.295, Math.abs(py - 0.255) - 0.024) - 0.006;
  const coneT = clampCpu((py - 0.27) / 0.14, 0, 1);
  const dTholosRoof =
    Math.max((tholosRad - (0.275 - 0.17 * coneT)) * 0.8, Math.max(0.27 - py, py - 0.41)) - 0.008;
  const dApexUrn = Math.min(
    Math.max(tholosRad - 0.072, Math.abs(py - 0.44) - 0.05) - 0.008,
    Math.hypot(tholosRad * 0.94, (py - 0.515) * 1.18) * 0.82 - 0.056
  );

  const dSanctuary = Math.min(
    Math.min(Math.min(dStylo1, dStylo2), Math.min(dFacadeWall, Math.min(dDoorFrame, dDoorHood))),
    Math.min(
      Math.min(dColumns, Math.min(dArchitrave, Math.min(dFrieze, Math.min(dDentil, dCornice)))),
      Math.min(
        Math.min(dPedTympanum, dPedRaking),
        Math.min(Math.min(dTholosDrum, dTholosCornice), Math.min(dTholosRoof, dApexUrn))
      )
    )
  );

  // Twin ornate bronze tripod braziers at (±WEST_BRAZIER_X, WEST_BRAZIER_Y, WEST_BRAZIER_Z)
  let dBrazierBronze = 1e4;
  let dBrazierEmber = 1e4;
  const bx = absX - WEST_BRAZIER_X;
  const bz = pz - WEST_BRAZIER_Z;
  const bRad = Math.hypot(bx, bz);
  const dBrazierBound = Math.max(bRad - 0.18, Math.abs(py - -1.14) - 0.26);
  if (dBrazierBound < 0.35) {
    const dFootRing =
      Math.max(bRad - 0.092, Math.abs(py - (WEST_BRAZIER_BASE_Y + 0.014)) - 0.014) - 0.004;
    let dLegs = 1e4;
    for (let i = 0; i < 3; i++) {
      const [lx, lz] = BRAZIER_LEG_DIRS[i];
      const dLeg = sdCapsuleCpu(
        bx,
        py,
        bz,
        lx * 0.076,
        WEST_BRAZIER_BASE_Y + 0.012,
        lz * 0.076,
        lx * 0.088,
        WEST_BRAZIER_Y - 0.025,
        lz * 0.088,
        0.011
      );
      dLegs = Math.min(dLegs, dLeg);
    }
    const dMidRing = Math.max(Math.abs(bRad - 0.078) - 0.01, Math.abs(py - -1.18) - 0.01) - 0.003;
    const bowlFlare = 0.076 + 0.42 * clampCpu(py - (WEST_BRAZIER_Y - 0.055), 0, 0.075);
    const dBowlOuter =
      Math.max((bRad - bowlFlare) * 0.88, Math.abs(py - (WEST_BRAZIER_Y - 0.014)) - 0.04) - 0.005;
    const dBowlRim =
      Math.max(Math.abs(bRad - 0.106) - 0.012, Math.abs(py - (WEST_BRAZIER_Y + 0.022)) - 0.01) -
      0.003;
    const dBowlInnerCut = Math.max(bRad - 0.084, WEST_BRAZIER_Y - 0.015 - py);
    const dBowl = Math.min(Math.max(dBowlOuter, -dBowlInnerCut), dBowlRim);
    dBrazierBronze = Math.min(Math.min(dFootRing, dMidRing), Math.min(dLegs, dBowl));

    // Glowing coal/ember mound cradled inside the brazier bowl (returned in accents.w)
    dBrazierEmber =
      Math.hypot(bRad * 0.94, (py - (WEST_BRAZIER_Y + 0.018)) * 1.35) * 0.72 - 0.05;
  }

  return { dSanctuary, dBrazierBronze, dBrazierEmber };
}

/** Sculpted submerged & emergent sandstone boulders in the -6.4 m gorge river. */
function evalRiverBouldersCpu(px: number, py: number, pz: number): number {
  let dMin = 1e4;
  for (let i = 0; i < RIVER_BOULDERS.length; i++) {
    const b = RIVER_BOULDERS[i];
    const facet = 0.024 * softSignCpu(2.0 * Math.sin(px * 3.4 + pz * 2.7 + i * 1.9));
    const dB =
      sdBox3Cpu(px - b.cx, py - b.cy, pz - b.cz, b.rx + facet, b.ry, b.rz - facet * 0.7) * 0.88 -
      b.r;
    if (dB < dMin) dMin = dB;
  }
  return dMin;
}

// ---------------------------------------------------------------------------
// 2. Public CPU SDF Evaluators (Exact 1:1 Mirror of GPU TSL Exports)
// ---------------------------------------------------------------------------

/**
 * Strictly conservative CPU Stage-1 bounding envelope (`dEnv <= dExact` across z ∈ [0, 28]).
 * Exact 1:1 mirror of `WEST_CANYON_SDF.westCanyonEnvelopeSdf`.
 */
export function evalWestCanyonEnvelopeCpu(px: number, py: number, pz: number): number {
  const dGorgeWater = py - WEST_GORGE_WATER_Y;
  const dRiverBouldersBox = sdBox3Cpu(px - -0.35, py - -6.42, pz - 6.25, 1.85, 0.55, 3.65);

  const gorgeCurveX = evalCanyonCurveXCpu(pz);
  const mouthOpen = 0.78 / (1.0 + Math.max(0.0, pz) * 0.65);
  const rimT = Math.max(0.0, py - 2.15);
  const skyFlare = 0.58 * (Math.sqrt(rimT * rimT + 0.09) - 0.3);
  const deepGorgeMax = invSmoothstepCpu(-5.8, -2.2, py) * 0.34;
  const amphitheaterOpen = smoothstepCpu(6.5, 11.1, pz) * 2.85;
  const maxFinR = 0.5 * bellCpu((pz - 3.22) / 1.06);
  const maxFinL = 0.16 * bellCpu((pz - 1.88) / 0.82);
  const leftCoveOpen = 0.34 * bellCpu((pz - 2.95) / 1.25);

  // Tight conservative wall bound (subtract max sweepWave 0.235 + strataBench 0.168 + 0.06 margin)
  const safeBaseHalfW =
    1.78 - 0.465 + mouthOpen + skyFlare + amphitheaterOpen - deepGorgeMax;
  const relX = px - gorgeCurveX;
  const ampT = clampCpu((pz - 6.5) / 4.6, 0, 1);
  const ampSlopeZ = (2.85 * 6.0 * ampT * (1.0 - ampT)) / 4.6;
  const mouthSlopeZ = pz > 0 ? 0.507 / ((1.0 + pz * 0.65) * (1.0 + pz * 0.65)) : 0.507;
  const rimSlopeY = py > 2.15 ? 0.58 : 0.0;
  const envWallScale =
    0.82 /
    Math.sqrt(1.0 + (ampSlopeZ + mouthSlopeZ) * (ampSlopeZ + mouthSlopeZ) + rimSlopeY * rimSlopeY);
  const rawWall = Math.min(
    safeBaseHalfW - maxFinR - relX,
    safeBaseHalfW - maxFinL + leftCoveOpen + relX
  );
  const dWallBound = rawWall < 0 ? rawWall * 0.9 : rawWall * envWallScale;

  const dNearBox = sdBox3Cpu(px, py - -3.8, pz - 0.55, 1.85, 2.9, 0.98);

  const yDeckEnv = evalBridgeDeckYCpu(pz);
  const yCabEnv = evalBridgeCableYCpu(pz);
  const xCabEnv = evalBridgeCableXCpu(pz);
  const dBridgeBox = Math.max(
    (Math.abs(px) - (xCabEnv + 0.2)) * 0.88,
    Math.max(
      (Math.abs(pz - 6.08) - 5.36) * 0.88,
      Math.max((yDeckEnv - 0.36 - py) * 0.84, (py - (yCabEnv + 0.24)) * 0.88)
    )
  );

  const rawSpill = sdBox3Cpu(px - -3.35, py - 0.36, pz - FALL_UPPER_Z, 1.02, 0.62, 0.78);
  const dSpillEnvBox = Math.min(rawSpill, rawSpill * 0.8);
  const rawTrav = sdBox3Cpu(px - -2.42, py - -2.62, pz - WEST_POOL_Z, 1.24, 0.96, 1.06);
  const dTravEnvBox = Math.min(rawTrav, rawTrav * 0.8);
  const rawArch = sdBox3Cpu(px, py - ARCH_BOUND_CENTER_Y, pz - WEST_ARCH_Z, 3.7, ARCH_BOUND_HALF_Y + 0.08, 1.15);
  const dArchBox = Math.min(rawArch, rawArch * 0.82);
  const dFarZoneBox = Math.max(
    Math.abs(px) - 8.8,
    Math.max(
      Math.max(-6.9 - py, (py - 4.2) * 0.41),
      (Math.abs(pz - 13.45) - 2.55) * 0.8
    )
  );

  return Math.min(
    Math.min(dGorgeWater, dRiverBouldersBox),
    Math.min(
      Math.min(dWallBound, dNearBox),
      Math.min(
        Math.min(dBridgeBox, Math.min(dSpillEnvBox, dTravEnvBox)),
        Math.min(dArchBox, dFarZoneBox)
      )
    )
  );
}

/**
 * Exact 1:1 CPU mirror of `WEST_CANYON_SDF.westCanyonSdf`.
 * Evaluates full West Canyon architecture, stratified geology, travertine terrace,
 * natural arch, 3-strand laid-rope & cedar suspension bridge, bronze hardware, Petra sanctuary, and braziers.
 */
export function evalWestCanyonSdfCpu(
  px: number,
  py: number,
  pz: number,
  timeSec = 0
): number {
  const swayBase = timeSec === 0 ? 0 : 0.016 * Math.sin(timeSec * 1.12);

  let dWater = py - WEST_GORGE_WATER_Y;
  let dSandstone = evalCanyonWallsAndGrottoCpu(px, py, pz);
  let dLimestone = 1e4;
  let dTimber = 1e4;
  let dIron = 1e4;
  let dRope = 1e4;
  let dBronze = 1e4;
  let dBrazier = 1e4;

  let dBest = Math.min(dWater, dSandstone);

  // Zone 2: Foreground Cliffhead Flagstone Landing, Dressed Piers, Capstans & Helical Coils (z <= 1.55, y <= -0.45)
  if (Math.max(pz - 1.55, py - -0.45) * 0.9 < dBest + 0.04) {
    const lipChisel = 0.018 * Math.sin(px * 3.2) + 0.01 * Math.cos(px * 7.5);
    const dSlabTop =
      sdBox3Cpu(px, py + 1.845, pz - 0.56, 1.66, 0.095, 0.58 + lipChisel) * 0.94 - 0.012;
    const dSlabCorbel = sdBox3Cpu(px, py + 2.06, pz - 0.48, 1.54, 0.14, 0.5) - 0.016;
    const cliffButtressX = 1.58 + 0.06 * Math.sin(py * 2.6);
    const dCliffAbutment =
      sdBox3Cpu(px, py + 4.35, pz - 0.36, cliffButtressX, 2.25, 0.5) - 0.03;

    const dNearStonePier =
      sdBox3Cpu(
        Math.abs(px) - WEST_BRIDGE_TOWER_X,
        py + 1.69,
        pz - WEST_STANCHION_NEAR_Z,
        0.115,
        0.06,
        0.115
      ) - 0.008;

    const dSillIron =
      sdBox3Cpu(px, py + 1.775, pz - WEST_BRIDGE_Z0, 0.74, 0.028, 0.036) - 0.005;

    dLimestone = Math.min(dLimestone, Math.min(dSlabTop, Math.min(dSlabCorbel, dNearStonePier)));
    dSandstone = Math.min(dSandstone, dCliffAbutment);
    dIron = Math.min(dIron, dSillIron);

    // Fixed Foreground Capstans: strictly conservative bounding cylinder (0.72x scale = zero dome or coil clip!)
    const cx = Math.abs(px) - WEST_CAPSTAN_X;
    const cz = pz - WEST_CAPSTAN_Z;
    const cRad = Math.hypot(cx, cz);
    const ch = py - LANDING_TOP_Y;
    const dCapBound = Math.max(cRad - 0.26, Math.abs(ch - 0.24) - 0.28) * 0.72;
    if (dCapBound < dBest + 0.04) {
      const dCapBase = Math.max(cRad - 0.21, Math.abs(ch - 0.028) - 0.028) - 0.006;
      const waist = ch - 0.195;
      const drumR = 0.106 + 0.44 * waist * waist;
      const dCapDrum = Math.max((cRad - drumR) * 0.9, Math.abs(ch - 0.195) - 0.145);
      const dCapHead = Math.max(cRad - 0.165, Math.abs(ch - 0.365) - 0.028) - 0.006;
      const dCapDome = Math.hypot(cRad * 0.92, (ch - 0.412) * 1.45) * 0.72 - 0.07;
      dIron = Math.min(dIron, Math.min(dCapBase, Math.min(dCapDrum, Math.min(dCapHead, dCapDome))));

      // Stacked 3-strand helical hawser coils tightly guarded on cRad < 0.22 && y ∈ (-1.72, -1.38)
      const rCoilOuter = 0.127 + ROPE_CAPSTAN_COIL_R0 + 0.2 * waist * waist;
      const dCoilSmooth =
        Math.max(
          cRad - rCoilOuter,
          Math.max(WEST_CAPSTAN_COIL_Y0 - py, py - WEST_CAPSTAN_COIL_Y1)
        ) * 0.86;
      let dCapCoils = dCoilSmooth;
      if (cRad < 0.22 && py > -1.72 && py < -1.38 && dCoilSmooth < 0.038) {
        const coilW = clampCpu((0.038 - dCoilSmooth) / 0.032, 0, 1);
        const dExactCoils = evalCapstanCoilsCpu(cRad, py, ch, cx, cz);
        dCapCoils = dCoilSmooth + (dExactCoils - dCoilSmooth) * coilW;
      }
      dRope = Math.min(dRope, dCapCoils);

      // Burnished bronze capstan rim bands
      const dCapBronzeTop = Math.max(Math.abs(cRad - 0.168) - 0.009, Math.abs(ch - 0.365) - 0.015) - 0.003;
      const dCapBronzeBase = Math.max(Math.abs(cRad - 0.212) - 0.008, Math.abs(ch - 0.036) - 0.011) - 0.002;
      dBronze = Math.min(dBronze, Math.min(dCapBronzeTop, dCapBronzeBase));
    }

    // Taut 3-strand braided near back-stay rope feeding tangentially off capstan coils to near stanchion saddle
    const dBackStay = evalTwistedRopeFrameCpu(
      Math.abs(px),
      py,
      pz,
      NEAR_BACKSTAY_FRAME,
      ROPE_NEAR_STAY_R0,
      WEST_ROPE_CABLE_LAY_K
    );
    dRope = Math.min(dRope, dBackStay);

    dBest = Math.min(
      dWater,
      Math.min(dSandstone, Math.min(dLimestone, Math.min(dIron, Math.min(dRope, dBronze))))
    );
  }

  // Zone 3: Watertight Gravity Catenary Cedar, 3-Strand Rope & Iron Suspension Bridge + Bronze Hardware
  const yDeckApprox = evalBridgeDeckYCpu(pz);
  const yCableApprox = evalBridgeCableYCpu(pz);
  const xCableApprox = evalBridgeCableXCpu(pz);
  const dBridgeEnv = Math.max(
    (Math.abs(px) - (xCableApprox + 0.18)) * 0.88,
    Math.max(
      (Math.abs(pz - 6.08) - 5.32) * 0.88,
      Math.max((yDeckApprox - 0.34 - py) * 0.84, (py - (yCableApprox + 0.22)) * 0.88)
    )
  );
  if (dBridgeEnv < dBest + 0.04) {
    const sSpan = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
    const swayX = Math.sin(Math.PI * sSpan) * swayBase;
    const bx = px - swayX;
    const absBx = Math.abs(bx);

    const yDeck = yDeckApprox;
    const deckSlope = (0.13 - 1.68 * (1.0 - 2.0 * sSpan)) / BRIDGE_SPAN;
    const deckCos = 1.0 / Math.sqrt(1.0 + deckSlope * deckSlope);

    // Individual hand-hewn desert-cedar planks: deterministic ±1.6 mm per-plank height variance + crisp 3 mm chamfer
    const plankIdx = clampCpu(Math.floor((pz - WEST_BRIDGE_Z0) / PLANK_PITCH + 0.5), 0, 41);
    const plankCenterZ = plankIdx * PLANK_PITCH + WEST_BRIDGE_Z0;
    const dzPlank = pz - plankCenterZ;
    const xDeckNow = evalBridgeDeckHalfWCpu(pz);
    const plankFlat = invSmoothstepCpu(0.1, 0.119, Math.abs(dzPlank));
    const plankW = xDeckNow + 0.004 * Math.sin(plankIdx * 7.23) * plankFlat;
    const plankYOff = 0.0016 * Math.sin(plankIdx * 12.9898) * plankFlat;
    const dyPlank = (py - (yDeck + plankYOff)) * deckCos;
    const dPlankBox = sdBox3Cpu(bx, dyPlank, dzPlank, plankW, 0.026, 0.097) * 0.96 - 0.002;
    const dPlankChamfer = (Math.abs(dyPlank) + Math.abs(dzPlank) - (0.028 + 0.099 - 0.003)) * 0.70710678;
    const dPlank = Math.max(dPlankBox, dPlankChamfer);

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

    // Burnished bronze deck carriage-bolt heads along twin stringer lines (exact 1.0 Euclidean scale)
    const boltR = Math.hypot(absBx - (xDeckNow - 0.13), dzPlank);
    const dDeckBolts =
      Math.max(boltR - 0.014, Math.abs(py - (yDeck + plankYOff + 0.028)) - 0.007) - 0.004;
    dBronze = Math.min(dBronze, dDeckBolts);

    // Fuller 3-strand braided main catenary hawsers + mid-railing ropes (smooth-first, twist only when dSmooth < 0.032!)
    const sc = clampCpu((pz - WEST_STANCHION_NEAR_Z) / BRIDGE_CABLE_SPAN, 0, 1);
    const yCable = yCableApprox;
    const xCable = xCableApprox;
    const cableSlopeY = (-0.36 - 3.44 * (1.0 - 2.0 * sc)) / BRIDGE_CABLE_SPAN;
    const cableSlopeX = (-0.64 * (1.0 - 2.0 * sc)) / BRIDGE_CABLE_SPAN;
    const cableCos = 1.0 / Math.sqrt(1.0 + cableSlopeY * cableSlopeY + cableSlopeX * cableSlopeX);
    const zInCableSpan = Math.max(WEST_STANCHION_NEAR_Z - pz, pz - WEST_STANCHION_FAR_Z);

    const dxMain = absBx - xCable;
    const dyMain = py - yCable;
    const dMainSmooth = Math.hypot(dxMain * 0.98, dyMain * cableCos) - ROPE_MAIN_R0;
    let dMainTube = dMainSmooth;
    if (dMainSmooth < ROPE_TWIST_GATE && zInCableSpan < ROPE_TWIST_GATE) {
      const mainW = clampCpu((ROPE_TWIST_GATE - dMainSmooth) / 0.028, 0, 1);
      const mainLayCos = evalRopeLay3CosCpu(
        dxMain,
        dyMain,
        ROPE_MAIN_R0,
        WEST_ROPE_CABLE_LAY_K * (pz - WEST_STANCHION_NEAR_Z)
      );
      dMainTube = dMainSmooth - ROPE_MAIN_R0 * ROPE_TWIST_AMP * mainW * mainLayCos;
    }
    const dMainCable = Math.max(dMainTube, zInCableSpan);

    const xMidWire = evalMidWireXCpu(pz);
    const yMidWire = evalMidWireYCpu(pz);
    const dxMid = absBx - xMidWire;
    const dyMid = py - yMidWire;
    const dMidSmooth = Math.hypot(dxMid * 0.98, dyMid * cableCos) - ROPE_MID_R0;
    let dMidTube = dMidSmooth;
    if (dMidSmooth < ROPE_TWIST_GATE && zInCableSpan < ROPE_TWIST_GATE) {
      const midW = clampCpu((ROPE_TWIST_GATE - dMidSmooth) / 0.028, 0, 1);
      const midLayCos = evalRopeLay3CosCpu(
        dxMid,
        dyMid,
        ROPE_MID_R0,
        WEST_ROPE_MID_LAY_K * (pz - WEST_STANCHION_NEAR_Z)
      );
      dMidTube = dMidSmooth - ROPE_MID_R0 * ROPE_TWIST_AMP * midW * midLayCos;
    }
    const dMidWire = Math.max(dMidTube, zInCableSpan);
    dRope = Math.min(dRope, Math.min(dMainCable, dMidWire));

    // Near & Far forged-iron stanchion posts + burnished bronze saddle collars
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
    const dNearShaft = Math.max(nearPostR - 0.042, Math.max(-1.64 - py, py - -0.57));
    const dNearBall = Math.hypot(nearPostR, py - -0.54) - 0.06;
    const dNearPost = Math.min(dNearFlange, Math.min(dNearShaft, dNearBall));
    const dNearBronzeCollar = Math.min(
      Math.max(nearPostR - 0.058, Math.abs(py - -0.62) - 0.026) - 0.004,
      Math.max(nearPostR - 0.052, Math.abs(py - -1.185) - 0.018) - 0.003
    );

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
    const dFarBronzeCollar = Math.min(
      Math.max(farPostR - 0.056, Math.abs(py - -0.98) - 0.024) - 0.004,
      Math.max(farPostR - 0.05, Math.abs(py - -1.3) - 0.016) - 0.003
    );

    // Inclined hanger rods, plumb-weights, bronze rope-seizing clamp sleeves & bronze turnbuckle sleeves
    const hIdx = Math.floor((pz - HANGER_Z0) / HANGER_PITCH + 0.5);
    const hZ = clampCpu(hIdx * HANGER_PITCH + HANGER_Z0, HANGER_Z0, HANGER_Z1);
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
    const dTurnbuckleBronze = Math.max(turnR - 0.023, Math.abs(py - yTurn) - 0.048) - 0.004;
    const dCableClampBronze =
      sdBox3Cpu(absBx - xCabH, py - yCabH, pz - hZ, 0.035, 0.036, 0.024) - 0.004;
    const plumbR = Math.hypot(absBx - xDeckH, pz - hZ);
    const dPlumbBob = Math.hypot(plumbR * 1.08, (py - (yDeckH - 0.22)) * 0.96) * 0.9 - 0.034;

    dIron = Math.min(dIron, Math.min(Math.min(dNearPost, dFarPost), Math.min(dHangerRod, dPlumbBob)));
    dBronze = Math.min(
      dBronze,
      Math.min(Math.min(dNearBronzeCollar, dFarBronzeCollar), Math.min(dTurnbuckleBronze, dCableClampBronze))
    );
    dBest = Math.min(dBest, Math.min(dTimber, Math.min(dIron, Math.min(dRope, dBronze))));
  }

  // Zone 4a: Cliff-Embedded Rock-Cut Spillway Channel (tightly bounded to y ∈ [-0.30, +1.52]; strictly encloses dChannel!)
  const dSpillBound =
    Math.max(
      px - -1.8,
      Math.max(Math.abs(pz - FALL_UPPER_Z) - 0.82, Math.max(-0.3 - py, py - 1.52))
    ) * 0.8;
  if (dSpillBound < Math.max(dBest, 0) + 0.05) {
    const { dShelf, dChannel } = evalSpillwayShelfCpu(px, py, pz);
    dSandstone = smaxCpu(sminCpu(dSandstone, dShelf, 0.12), -dChannel, 0.04);
    dBest = Math.min(
      dWater,
      Math.min(dSandstone, Math.min(dLimestone, Math.min(dTimber, Math.min(dIron, Math.min(dRope, dBronze)))))
    );
  }

  // Zone 4b: Multi-Tiered Pamukkale Travertine Rimstone Terrace (tightly bounded to y ∈ [-3.60, -1.68])
  const dTravBound =
    Math.max(
      px - -1.18,
      Math.max(Math.abs(pz - WEST_POOL_Z) - 1.2, Math.max(-3.6 - py, py - -1.68))
    ) * 0.78;
  if (dTravBound < Math.max(dBest, 0) + 0.05) {
    const { dTravertine, dBowlHollow, dUnderCorbel, dCatchWater } = evalTravertineTerraceCpu(
      px,
      py,
      pz
    );
    dSandstone = Math.max(sminCpu(dSandstone, dUnderCorbel, 0.1), -dBowlHollow);
    dLimestone = Math.min(dLimestone, dTravertine);
    dWater = Math.min(dWater, dCatchWater);

    dBest = Math.min(
      dWater,
      Math.min(dSandstone, Math.min(dLimestone, Math.min(dTimber, Math.min(dIron, Math.min(dRope, dBronze)))))
    );
  }

  // Zone 5: Sculpted Natural Rock Bridge Arch (strictly conservative guard down to WEST_ARCH_BOUND_Y_MIN)
  const dArchEnv = Math.max(
    Math.abs(px) - 3.6,
    Math.max(Math.abs(py - ARCH_BOUND_CENTER_Y) - ARCH_BOUND_HALF_Y, Math.abs(pz - WEST_ARCH_Z) - 1.08)
  );
  if (dArchEnv < dBest + 0.05) {
    const dArch = evalNaturalArchCpu(px, py, pz);
    dSandstone = sminCpu(dSandstone, dArch, 0.22);
    dBest = Math.min(dBest, dSandstone);
  }

  // Zone 6: Monumental Cliff-Carved Petra Sanctuary, Grounded Promontory & Twin Braziers (z >= 10.55)
  if (10.55 - pz < dBest + 0.05) {
    const prom = evalFarPromontoryCpu(px, py, pz);
    dSandstone = Math.min(dSandstone, prom.dPromSandstone);
    dLimestone = Math.min(dLimestone, prom.dPromLimestone);
    dIron = Math.min(dIron, prom.dFarIron);
    dRope = Math.min(dRope, prom.dFarRope);
    dBronze = Math.min(dBronze, prom.dFarAnchorBronze);

    const cliff = evalRearCliffAndDoorVoidCpu(px, py, pz);
    dSandstone = Math.min(dSandstone, Math.min(cliff.dRearCliff, cliff.dInnerChamberBack));

    // Conservative Chebyshev 3D box guard around temple facade & braziers (scaled 0.78 <= min inner scale 0.80, ZERO jump!)
    const dTempleBound =
      Math.max(
        Math.abs(px) - 2.15,
        Math.max(Math.abs(py - -0.52) - 1.25, Math.abs(pz - 13.36) - 0.72)
      ) * 0.78;
    if (dTempleBound < dBest + 0.04) {
      const temple = evalPetraTempleAndBraziersCpu(px, py, pz, cliff.dDoorwayVoid);
      dLimestone = Math.min(dLimestone, temple.dSanctuary);
      dBronze = Math.min(dBronze, temple.dBrazierBronze);
      dBrazier = Math.min(dBrazier, temple.dBrazierEmber);
    }

    dBest = Math.min(
      dBest,
      Math.min(
        dSandstone,
        Math.min(dLimestone, Math.min(dIron, Math.min(dRope, Math.min(dBronze, dBrazier))))
      )
    );
  }

  // Zone 7: Submerged & Emergent Gorge River Boulders (y <= -5.85 m)
  if (py - -5.85 < dBest + 0.05) {
    const dBoulders = evalRiverBouldersCpu(px, py, pz);
    dSandstone = Math.min(dSandstone, dBoulders);
    dBest = Math.min(dBest, dSandstone);
  }

  return Math.min(
    dWater,
    Math.min(
      dSandstone,
      Math.min(dLimestone, Math.min(dTimber, Math.min(dIron, Math.min(dRope, Math.min(dBronze, dBrazier)))))
    )
  );
}

/**
 * Ultra-lean geometrically consistent CPU shadow, AO & water-reflection SDF.
 * Shares exact macro canyon walls, grotto cove, and rear cliff silhouette while replacing
 * micro-ornamented travertine lobes, arch strata, bridge hardware, and Petra flutes/braziers
 * with strictly inner-shrunk macro proxies (~2.5-3× faster, 0 self-shadow mismatches!).
 * Exact 1:1 mirror of `WEST_CANYON_SDF.westCanyonShadowSdf`.
 */
export function evalWestCanyonShadowCpu(
  px: number,
  py: number,
  pz: number,
  timeSec = 0
): number {
  const swayBase = timeSec === 0 ? 0 : 0.016 * Math.sin(timeSec * 1.12);
  const absX = Math.abs(px);

  let dOut = evalCanyonWallsAndGrottoCpu(px, py, pz);

  // Ultra-lean split spillway & travertine shadow silhouettes (skips each zone when vertically clear!)
  const dSpillShBound =
    Math.max(
      px - -1.8,
      Math.max(Math.abs(pz - FALL_UPPER_Z) - 0.82, Math.max(-0.3 - py, py - 1.52))
    ) * 0.8;
  if (dSpillShBound < Math.max(dOut, 0) + 0.05) {
    const corbel = invSmoothstepCpu(-0.18, 0.54, py);
    const dShelfSh =
      sdBox3Cpu(
        px - (-3.41 - 0.17 * corbel),
        py - 0.345,
        pz - FALL_UPPER_Z,
        0.8 - 0.17 * corbel,
        0.43,
        0.58
      ) *
        0.82 -
      0.03;
    const dChanSh =
      sdBox3Cpu(
        px - -2.72,
        py - (FALL_UPPER_CHANNEL_FLOOR_Y + 0.4),
        pz - FALL_UPPER_Z,
        0.66,
        0.35,
        0.12
      ) - 0.06;
    dOut = smaxCpu(sminCpu(dOut, dShelfSh, 0.1), -dChanSh, 0.04);
  }

  const dTravShBound =
    Math.max(
      px - -1.18,
      Math.max(Math.abs(pz - WEST_POOL_Z) - 1.2, Math.max(-3.6 - py, py - -1.68))
    ) * 0.78;
  if (dTravShBound < Math.max(dOut, 0) + 0.05) {
    const rMain = evalBasinRadiusCpu(px, pz);
    const apronTaper = 0.27 * invSmoothstepCpu(-2.76, -2.14, py);
    const dTravSh = Math.max(
      (rMain - (WEST_POOL_OUTER_R - 0.055 - apronTaper)) * 0.82,
      Math.max(-2.74 - py, py - (WEST_POOL_WATER_Y + 0.01))
    );
    const dBowlSh = Math.max(
      (rMain - (WEST_POOL_INNER_R + 0.015)) * 0.94,
      Math.max(WEST_POOL_WATER_Y - 0.48 - py, py - (WEST_POOL_WATER_Y + 0.3))
    );
    dOut = Math.min(dOut, Math.max(dTravSh, -dBowlSh));
  }

  // Lean inner-shrunk natural rock arch silhouette (skips trig strata & taperTop, preserves exact spine + smin!)
  const dArchEnv = Math.max(
    absX - 3.6,
    Math.max(Math.abs(py - ARCH_BOUND_CENTER_Y) - ARCH_BOUND_HALF_Y, Math.abs(pz - WEST_ARCH_Z) - 1.08)
  );
  if (dArchEnv < dOut + 0.05) {
    const dxArch = px - WEST_ARCH_APEX_X;
    const spineY = evalArchSpineYCpu(px);
    const tiltFade = invSmoothstepCpu(1.9, 2.4, absX);
    const spineSlope = WEST_ARCH_TILT_X * tiltFade - 2.0 * WEST_ARCH_CURV * dxArch;
    const archCos = 1.0 / Math.sqrt(1.0 + spineSlope * spineSlope);
    const az = pz - WEST_ARCH_Z - 0.08 * Math.sin(px * 0.75) - 0.05 * Math.cos(px * 1.4);
    const haunch = smoothstepCpu(0.45, 2.55, Math.abs(dxArch));
    const dArchSh =
      sdBox3Cpu(px, (py - spineY) * archCos, az, 3.25, 0.31 + 0.21 * haunch, 0.27 + 0.26 * haunch) *
        0.84 -
      0.035;
    dOut = sminCpu(dOut, dArchSh, 0.2);
  }

  // Macro bridge deck & landing shadow caster only (no thin 3.6 cm stanchion posts stalling Loop(10) cliff shadows!)
  if (absX < 1.35 && pz < 11.35 && py < -1.48 && py > -2.65) {
    const sSpan = clampCpu((pz - WEST_BRIDGE_Z0) / BRIDGE_SPAN, 0, 1);
    const bx = Math.abs(px - Math.sin(Math.PI * sSpan) * swayBase);
    const yDeck = evalBridgeDeckYCpu(pz);
    const xDeck = evalBridgeDeckHalfWCpu(pz);
    const dDeck = sdBox3Cpu(bx, py - yDeck, pz - 6.08, xDeck - 0.015, 0.018, 4.95);
    const dLanding = sdBox3Cpu(px, py + 1.865, pz - 0.56, 1.62, 0.08, 0.54);
    dOut = Math.min(dOut, Math.min(dDeck, dLanding));
  }

  // Lean far promontory monolith & exact carved V-slot rear cliff silhouette (skips flutes/dentils/braziers/back-stays!)
  if (10.55 - pz < dOut + 0.05) {
    const promHalfW = 1.14 + 0.8 * smoothstepCpu(11.05, 13.25, pz);
    const dPromSh =
      sdBox3Cpu(px, py - -4.25, pz - 12.6, promHalfW, 2.58, 1.42) * 0.84 - 0.02;
    const cliff = evalRearCliffAndDoorVoidCpu(px, py, pz);
    dOut = Math.min(dOut, Math.min(dPromSh, Math.min(cliff.dRearCliff, cliff.dInnerChamberBack)));

    // Minimal Petra cornice/wall shadow proxy strictly inside sanctuary volume
    if (pz > 12.75 && pz < 14.05 && absX < 1.9 && py > -1.65 && py < 0.45) {
      const dCornice = sdBox3Cpu(px, py - -0.102, pz - 13.32, 1.78, 0.03, 0.2);
      const dWall = Math.max(
        sdBox3Cpu(px, py - -0.81, pz - 13.58, 1.68, 0.58, 0.1),
        -cliff.dDoorwayVoid
      );
      dOut = Math.min(dOut, Math.min(dCornice, dWall));
    }
  }

  return dOut;
}

// ---------------------------------------------------------------------------
// 3. GPU TSL Shared Sub-Evaluators (Outlined WGSL `fn`s, Exact 1:1 CPU Parity)
// ---------------------------------------------------------------------------

/** Shared wall half-width evaluator `(py, pz) => float` for cliff-proximity splash/wetness masks. */
const evalWestCanyonWallHalfWTsl = Fn(([py_in, pz_in]: [TslNode, TslNode]) => {
  const py = float(py_in);
  const pz = float(pz_in);
  const depthRamp = smoothstep(float(0.0), float(1.85), pz);

  const bed1 = py.mul(1.9).add(pz.mul(0.08));
  const strataDepthCalm = float(0.65).add(smoothstep(float(-5.0), float(-2.2), py).mul(0.35));
  const strataBench = softSignTsl(sin(bed1).mul(2.7))
    .mul(0.078)
    .add(softSignTsl(sin(py.mul(3.7).add(pz.mul(0.12)).add(0.85)).mul(2.2)).mul(0.028))
    .mul(strataDepthCalm)
    .add(softSignTsl(cos(pz.mul(1.05).add(sin(py.mul(0.7)).mul(0.18))).mul(2.5)).mul(0.062));

  const sweepWave = depthRamp.mul(
    cos(pz.mul(0.24)).mul(0.15).add(sin(py.mul(0.52).add(pz.mul(0.15))).mul(0.085))
  );

  const mouthOpen = float(0.78).div(float(1.0).add(max(float(0.0), pz).mul(0.65)));
  const rimT = max(float(0.0), py.sub(2.15));
  const skyFlare = sqrt(rimT.mul(rimT).add(0.09)).sub(0.3).mul(0.58);
  const deepMask = invSmoothstep(-5.8, -2.2, py);
  const deepGorgeNarrow = deepMask.mul(
    float(0.28).add(softSignTsl(sin(py.mul(1.45).add(0.3)).mul(2.0)).mul(0.05))
  );
  const amphitheaterOpen = smoothstep(float(6.5), float(11.1), pz).mul(2.85);

  return float(1.78)
    .add(mouthOpen)
    .add(sweepWave)
    .add(strataBench)
    .add(skyFlare)
    .add(amphitheaterOpen)
    .sub(deepGorgeNarrow);
}).setLayout({
  name: 'westWallHalfW',
  type: 'float',
  inputs: [
    { name: 'py', type: 'float' },
    { name: 'pz', type: 'float' },
  ],
});

const evalCanyonWallsAndGrottoTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const gorgeCurveX = evalCanyonCurveXTsl(p.z);
  const relX = p.x.sub(gorgeCurveX);
  const baseHalfW = evalWestCanyonWallHalfWTsl(p.y, p.z);

  const finFacetR = float(0.84).add(softSignTsl(sin(p.y.mul(1.65).add(0.4)).mul(2.3)).mul(0.16));
  const finFacetL = float(0.84).add(softSignTsl(cos(p.y.mul(1.65).sub(0.3)).mul(2.3)).mul(0.16));
  const halfWR = baseHalfW.sub(bellTsl(p.z.sub(3.22).div(1.06)).mul(0.5).mul(finFacetR));
  const halfWL = baseHalfW
    .sub(bellTsl(p.z.sub(1.88).div(0.82)).mul(0.16).mul(finFacetL))
    .add(bellTsl(p.z.sub(2.95).div(1.25)).mul(0.34));

  const ampT = clamp(p.z.sub(6.5).div(4.6), float(0.0), float(1.0));
  const ampSlopeZ = ampT.mul(float(1.0).sub(ampT)).mul((2.85 * 6.0) / 4.6);
  const zPos = max(float(0.0), p.z);
  const mouthDen = float(1.0).add(zPos.mul(0.65));
  const mouthSlopeZ = float(0.507).div(mouthDen.mul(mouthDen));
  const rimSlopeY = p.y.greaterThan(2.15).select(float(0.58), float(0.0));
  const zSlopeSum = ampSlopeZ.add(mouthSlopeZ);
  const localWallScale = float(WALL_GRAD_NORM).div(
    sqrt(float(1.0).add(zSlopeSum.mul(zSlopeSum)).add(rimSlopeY.mul(rimSlopeY)))
  );

  const dWalls = min(halfWR.sub(relX), halfWL.add(relX)).mul(localWallScale);
  const dGrottoCavity = sdBox3Tsl(
    vec3(p.x.add(2.08), p.y.add(0.62), p.z.sub(3.68)),
    vec3(0.54, 1.24, 1.36)
  ).sub(0.4);
  return smaxTsl(dWalls, dGrottoCavity.negate(), float(0.16));
}).setLayout({
  name: 'westCanyonWalls',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Returns `vec2(dShelf, dChannel)`. */
const evalSpillwayShelfTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const corbel = invSmoothstep(-0.18, 0.54, p.y);
  const ledgeWave = sin(p.z.mul(2.4).add(0.5))
    .mul(0.032)
    .add(softSignTsl(sin(p.y.mul(6.5)).mul(2.0)).mul(0.016));
  const centerX = float(-3.38).sub(corbel.mul(0.17)).add(ledgeWave.mul(0.5));
  const halfX = float(0.84).sub(corbel.mul(0.17)).add(ledgeWave.mul(0.5));
  const dShelf = sdBox3Tsl(
    vec3(p.x.sub(centerX), p.y.sub(0.345), p.z.sub(FALL_UPPER_Z)),
    vec3(halfX, float(0.455), float(0.62))
  )
    .mul(0.8)
    .sub(0.04);

  const channelCenterY = FALL_UPPER_CHANNEL_FLOOR_Y + 0.4;
  const dChannel = sdBox3Tsl(
    vec3(p.x.add(2.72), p.y.sub(channelCenterY), p.z.sub(FALL_UPPER_Z)),
    vec3(0.65, 0.34, 0.11)
  ).sub(0.06);
  return vec2(dShelf, dChannel);
}).setLayout({
  name: 'westSpillway',
  type: 'vec2',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Returns `vec4(dTravertine, dBowlHollow, dUnderCorbel, dCatchWater)`. */
const evalTravertineTerraceTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const rMain = evalBasinRadiusTsl(p);

  const rimScallop = sin(p.z.mul(5.8).add(p.x.mul(3.4)))
    .mul(0.016)
    .add(cos(p.z.mul(9.2).sub(p.x.mul(6.8))).mul(0.009));
  const lipOverhang = bellTsl(p.y.sub(WEST_POOL_WATER_Y).div(0.075)).mul(0.02);
  const flutes = sin(p.z.mul(11.4).add(p.x.mul(7.3)))
    .mul(0.018)
    .add(cos(p.z.mul(17.8).sub(p.x.mul(13.1)).add(p.y.mul(1.8))).mul(0.011));

  const rLipOuter = float(WEST_POOL_OUTER_R - 0.025).add(rimScallop).add(lipOverhang);
  const dTravLip = max(
    rMain.sub(rLipOuter).mul(0.86),
    max(
      float(WEST_POOL_WATER_Y - 0.16).sub(p.y),
      p.y.sub(float(WEST_POOL_WATER_Y + 0.036).add(rimScallop.mul(0.45)))
    )
  ).sub(0.022);

  const apronTaper = invSmoothstep(-2.78, -2.14, p.y).mul(0.27);
  const dTravApron = max(
    rMain.sub(float(WEST_POOL_OUTER_R - 0.032).sub(apronTaper).add(flutes)).mul(0.78),
    max(float(-2.78).sub(p.y), p.y.sub(WEST_POOL_WATER_Y - 0.05))
  ).sub(0.022);

  const rNorthSub = length(
    vec2(p.x.sub(WEST_POOL_X - 0.18).mul(1.04), p.z.sub(WEST_POOL_Z + 0.36).mul(0.94))
  );
  const rSouthSub = length(
    vec2(p.x.sub(WEST_POOL_X - 0.16).mul(1.04), p.z.sub(WEST_POOL_Z - 0.34).mul(0.94))
  );
  const subTaperN = invSmoothstep(-2.78, -2.3, p.y).mul(0.16);
  const subTaperS = invSmoothstep(-2.82, -2.36, p.y).mul(0.16);
  const dSubNorth = max(
    rNorthSub.sub(float(0.46).sub(subTaperN).add(flutes.mul(0.65))).mul(0.8),
    max(float(-2.78).sub(p.y), p.y.sub(-2.3))
  ).sub(0.02);
  const dSubSouth = max(
    rSouthSub.sub(float(0.44).sub(subTaperS).add(flutes.mul(0.65))).mul(0.8),
    max(float(-2.82).sub(p.y), p.y.sub(-2.36))
  ).sub(0.02);

  const dTravRearAnchor = sdBox3Tsl(
    vec3(p.x.add(3.16), p.y.add(2.26), p.z.sub(WEST_POOL_Z)),
    vec3(0.42, 0.13, 0.24)
  )
    .mul(0.88)
    .sub(0.045);

  const dTravBody = sminTsl(
    dTravLip,
    sminTsl(dTravApron, min(dSubNorth, dSubSouth), float(0.08)),
    float(0.13)
  );
  const dTravSolid = sminTsl(dTravBody, dTravRearAnchor, float(0.08));

  const bowlTopCut = p.y.sub(WEST_POOL_WATER_Y + 0.32);
  const dShallowTier = max(
    rMain.sub(WEST_POOL_INNER_R).mul(0.94),
    max(float(WEST_POOL_WATER_Y - 0.22).sub(p.y), bowlTopCut)
  );
  const dDeepPit = max(
    rMain.sub(0.42).mul(0.94),
    max(float(WEST_POOL_WATER_Y - 0.5).sub(p.y), bowlTopCut)
  );
  const dBowlHollow = sminTsl(dShallowTier, dDeepPit, float(0.05));

  const dWeirNotch = sdBox3Tsl(
    vec3(p.x.add(1.48), p.y.sub(FALL_LOWER_TOP_Y + 0.27), p.z.sub(FALL_LOWER_Z)),
    vec3(0.24, 0.275, FALL_LOWER_WEIR_HALF_Z - 0.03)
  ).sub(0.03);

  const dTravertine = smaxTsl(dTravSolid, min(dBowlHollow, dWeirNotch).negate(), float(0.025));

  const rockCorbelTaper = invSmoothstep(-3.45, -2.7, p.y).mul(0.26);
  const dUnderCorbel = max(
    rMain.sub(float(0.52).sub(rockCorbelTaper)).mul(0.82),
    max(float(-3.45).sub(p.y), p.y.sub(-2.7))
  ).sub(0.03);

  const dCatchWater = max(
    p.y.sub(WEST_POOL_WATER_Y),
    rMain.sub(WEST_POOL_INNER_R + 0.035).mul(0.94)
  );

  return vec4(dTravertine, dBowlHollow, dUnderCorbel, dCatchWater);
}).setLayout({
  name: 'westTravertine',
  type: 'vec4',
  inputs: [{ name: 'p', type: 'vec3' }],
});

const evalNaturalArchTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const dxArch = p.x.sub(WEST_ARCH_APEX_X);
  const spineY = evalArchSpineYTsl(p.x);

  const tiltFade = invSmoothstep(1.9, 2.4, abs(p.x));
  const spineSlope = tiltFade.mul(WEST_ARCH_TILT_X).sub(dxArch.mul(2.0 * WEST_ARCH_CURV));
  const archCos = float(1.0).div(sqrt(float(1.0).add(spineSlope.mul(spineSlope))));

  const az = p.z.sub(WEST_ARCH_Z).sub(sin(p.x.mul(0.75)).mul(0.08)).sub(cos(p.x.mul(1.4)).mul(0.05));
  const haunch = smoothstep(float(0.45), float(2.55), abs(dxArch));
  const archHalfY = float(0.36).add(haunch.mul(0.22));
  const archHalfZ = float(0.32).add(haunch.mul(0.28));

  const rockStrata = softSignTsl(sin(p.y.mul(3.1).add(p.x.mul(0.55))).mul(2.2))
    .mul(0.036)
    .add(softSignTsl(cos(p.x.mul(2.15).sub(az.mul(1.6))).mul(2.0)).mul(0.022));
  const dyPerp = p.y.sub(spineY).mul(archCos);
  const taperTop = softSignTsl(dyPerp.mul(3.2)).mul(0.065);

  return sdBox3Tsl(
    vec3(p.x, dyPerp.add(rockStrata.mul(0.6)), az),
    vec3(float(3.25), archHalfY.sub(taperTop.mul(0.35)), archHalfZ.add(taperTop).add(rockStrata.mul(0.4)))
  )
    .mul(0.84)
    .sub(0.045);
}).setLayout({
  name: 'westArch',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Outlined C^inf 3-strand helical lay cosine `cos(3 * atan2(dv, du) - phase)` (0 atan2 singularity!). */
const evalRopeLay3CosTsl = Fn(([du_in, dv_in, r0_in, phase_in]: [TslNode, TslNode, TslNode, TslNode]) => {
  const du = float(du_in);
  const dv = float(dv_in);
  const c = float(r0_in).mul(ROPE_CORE_SMOOTH);
  const invRho = float(1.0).div(sqrt(du.mul(du).add(dv.mul(dv)).add(c.mul(c))));
  const u = du.mul(invRho);
  const v = dv.mul(invRho);
  const u2 = u.mul(u);
  const v2 = v.mul(v);
  const phase = float(phase_in);
  return u
    .mul(u2.sub(v2.mul(WEST_ROPE_STRANDS)))
    .mul(cos(phase))
    .add(v.mul(u2.mul(WEST_ROPE_STRANDS).sub(v2)).mul(sin(phase)));
}).setLayout({
  name: 'westRopeLay3',
  type: 'float',
  inputs: [
    { name: 'du', type: 'float' },
    { name: 'dv', type: 'float' },
    { name: 'r0', type: 'float' },
    { name: 'phase', type: 'float' },
  ],
});

/** Outlined 3-strand helical capstan drum rope windings (`WEST_CAPSTAN_COIL_Y0 .. Y1`). */
const evalCapstanCoilsTsl = Fn(([cRad_in, py_in, ch_in, cx_in, cz_in]: [TslNode, TslNode, TslNode, TslNode, TslNode]) => {
  const cRad = float(cRad_in);
  const py = float(py_in);
  const waist = float(ch_in).sub(0.195);
  const rCoilCenter = float(0.127).add(waist.mul(waist).mul(0.2));
  const phiCap = safeAtan2(cz_in, cx_in);
  const phaseHelix = py.sub(WEST_CAPSTAN_COIL_Y0).div(WEST_CAPSTAN_COIL_PITCH).sub(phiCap.div(TWO_PI));
  const dyCoil = phaseHelix.sub(floor(phaseHelix.add(0.5))).mul(WEST_CAPSTAN_COIL_PITCH);
  const drCoil = cRad.sub(rCoilCenter);
  const yOut = max(
    float(0.0),
    max(float(WEST_CAPSTAN_COIL_Y0 + 0.018).sub(py), py.sub(WEST_CAPSTAN_COIL_Y1 - 0.018))
  );
  const dyEff = max(abs(dyCoil), yOut);
  const rTube = length(vec2(drCoil, dyEff));
  const layCos = evalRopeLay3CosTsl(
    drCoil,
    dyCoil,
    float(ROPE_CAPSTAN_COIL_R0),
    phiCap.mul(WEST_CAPSTAN_COIL_LAY_K)
  );
  const capFade = invSmoothstep(0.0, 0.018, yOut);
  return rTube.sub(float(ROPE_CAPSTAN_COIL_R0).mul(float(1.0).add(capFade.mul(layCos).mul(0.082)))).mul(0.86);
}).setLayout({
  name: 'westCapstanCoils',
  type: 'float',
  inputs: [
    { name: 'cRad', type: 'float' },
    { name: 'py', type: 'float' },
    { name: 'ch', type: 'float' },
    { name: 'cx', type: 'float' },
    { name: 'cz', type: 'float' },
  ],
});

/** Outlined smooth-first 3-strand near back-stay rope (1.0x step speed far away, twist only when dSmooth < 0.032). */
const evalNearBackStayRopeTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const pAbs = vec3(abs(p.x), p.y, p.z);
  const pa = pAbs.sub(vec3(NEAR_BACKSTAY_FRAME.ax, NEAR_BACKSTAY_FRAME.ay, NEAR_BACKSTAY_FRAME.az));
  const T = vec3(NEAR_BACKSTAY_FRAME.tx, NEAR_BACKSTAY_FRAME.ty, NEAR_BACKSTAY_FRAME.tz);
  const arcS = clamp(dot(pa, T), float(0.0), float(NEAR_BACKSTAY_FRAME.len));
  const q = pa.sub(T.mul(arcS));
  const dSmooth = length(q).sub(ROPE_NEAR_STAY_R0);
  const dOut = dSmooth.toVar();
  If(dSmooth.lessThan(ROPE_TWIST_GATE), () => {
    const U = vec3(NEAR_BACKSTAY_FRAME.ux, NEAR_BACKSTAY_FRAME.uy, NEAR_BACKSTAY_FRAME.uz);
    const V = vec3(NEAR_BACKSTAY_FRAME.vx, NEAR_BACKSTAY_FRAME.vy, NEAR_BACKSTAY_FRAME.vz);
    const twistW = clamp(float(ROPE_TWIST_GATE).sub(dSmooth).div(0.028), float(0.0), float(1.0));
    const layCos = evalRopeLay3CosTsl(
      dot(q, U),
      dot(q, V),
      float(ROPE_NEAR_STAY_R0),
      arcS.mul(WEST_ROPE_CABLE_LAY_K)
    );
    dOut.assign(dSmooth.sub(twistW.mul(layCos).mul(ROPE_NEAR_STAY_R0 * ROPE_TWIST_AMP)));
  });
  return dOut;
}).setLayout({
  name: 'westNearBackStay',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Outlined smooth-first 3-strand far back-stay rope (1.0x step speed far away, twist only when dSmooth < 0.032). */
const evalFarBackStayRopeTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const pAbs = vec3(abs(p.x), p.y, p.z);
  const pa = pAbs.sub(vec3(FAR_BACKSTAY_FRAME.ax, FAR_BACKSTAY_FRAME.ay, FAR_BACKSTAY_FRAME.az));
  const T = vec3(FAR_BACKSTAY_FRAME.tx, FAR_BACKSTAY_FRAME.ty, FAR_BACKSTAY_FRAME.tz);
  const arcS = clamp(dot(pa, T), float(0.0), float(FAR_BACKSTAY_FRAME.len));
  const q = pa.sub(T.mul(arcS));
  const dSmooth = length(q).sub(ROPE_FAR_STAY_R0);
  const dOut = dSmooth.toVar();
  If(dSmooth.lessThan(ROPE_TWIST_GATE), () => {
    const U = vec3(FAR_BACKSTAY_FRAME.ux, FAR_BACKSTAY_FRAME.uy, FAR_BACKSTAY_FRAME.uz);
    const V = vec3(FAR_BACKSTAY_FRAME.vx, FAR_BACKSTAY_FRAME.vy, FAR_BACKSTAY_FRAME.vz);
    const twistW = clamp(float(ROPE_TWIST_GATE).sub(dSmooth).div(0.028), float(0.0), float(1.0));
    const layCos = evalRopeLay3CosTsl(
      dot(q, U),
      dot(q, V),
      float(ROPE_FAR_STAY_R0),
      arcS.mul(WEST_ROPE_CABLE_LAY_K)
    );
    dOut.assign(dSmooth.sub(twistW.mul(layCos).mul(ROPE_FAR_STAY_R0 * ROPE_TWIST_AMP)));
  });
  return dOut;
}).setLayout({
  name: 'westFarBackStay',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Returns `vec2(dCliffAbutment, dLimeOut)` for the foreground cliffhead flagstone landing & stone piers. */
const evalNearLandingStoneTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const lipChisel = sin(p.x.mul(3.2)).mul(0.018).add(cos(p.x.mul(7.5)).mul(0.01));
  const dSlabTop = sdBox3Tsl(
    vec3(p.x, p.y.add(1.845), p.z.sub(0.56)),
    vec3(float(1.66), float(0.095), float(0.58).add(lipChisel))
  )
    .mul(0.94)
    .sub(0.012);
  const dSlabCorbel = sdBox3Tsl(vec3(p.x, p.y.add(2.06), p.z.sub(0.48)), vec3(1.54, 0.14, 0.5)).sub(
    0.016
  );
  const cliffButtressX = float(1.58).add(sin(p.y.mul(2.6)).mul(0.06));
  const dCliffAbutment = sdBox3Tsl(
    vec3(p.x, p.y.add(4.35), p.z.sub(0.36)),
    vec3(cliffButtressX, float(2.25), float(0.5))
  ).sub(0.03);

  const dNearStonePier = sdBox3Tsl(
    vec3(abs(p.x).sub(WEST_BRIDGE_TOWER_X), p.y.add(1.69), p.z.sub(WEST_STANCHION_NEAR_Z)),
    vec3(0.115, 0.06, 0.115)
  ).sub(0.008);

  return vec2(dCliffAbutment, min(dSlabTop, min(dSlabCorbel, dNearStonePier)));
}).setLayout({
  name: 'westLandingStone',
  type: 'vec2',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Returns `vec3(dIron, dRope, dBronze)` for foreground sill iron, capstans + helical coils + rim bands, and near back-stay rope. */
const evalCapstanHardwareTsl = Fn(([p_in, dBest_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const dBest = float(dBest_in);

  const dSillIron = sdBox3Tsl(
    vec3(p.x, p.y.add(1.775), p.z.sub(WEST_BRIDGE_Z0)),
    vec3(0.74, 0.028, 0.036)
  ).sub(0.005);

  const dIronOut = dSillIron.toVar();
  const dRopeOut = evalNearBackStayRopeTsl(p).toVar();
  const dBronzeOut = float(1e4).toVar();

  // Strictly conservative bounding cylinder around twin foreground capstans (0.72x scale = zero dome or coil clip!)
  const cx = abs(p.x).sub(WEST_CAPSTAN_X);
  const cz = p.z.sub(WEST_CAPSTAN_Z);
  const cRad = length(vec2(cx, cz));
  const ch = p.y.sub(LANDING_TOP_Y);
  const dCapBound = max(cRad.sub(0.26), abs(ch.sub(0.24)).sub(0.28)).mul(0.72);
  If(dCapBound.lessThan(dBest.add(0.04)), () => {
    const dCapBase = max(cRad.sub(0.21), abs(ch.sub(0.028)).sub(0.028)).sub(0.006);
    const waist = ch.sub(0.195);
    const drumR = float(0.106).add(waist.mul(waist).mul(0.44));
    const dCapDrum = max(cRad.sub(drumR).mul(0.9), abs(ch.sub(0.195)).sub(0.145));
    const dCapHead = max(cRad.sub(0.165), abs(ch.sub(0.365)).sub(0.028)).sub(0.006);
    const dCapDome = length(vec2(cRad.mul(0.92), ch.sub(0.412).mul(1.45))).mul(0.72).sub(0.07);
    dIronOut.assign(min(dIronOut, min(dCapBase, min(dCapDrum, min(dCapHead, dCapDome)))));

    // Smooth 2-op coil cylinder proxy outside; evaluate 3-strand helical coils strictly inside cRad < 0.22 && y ∈ (-1.72, -1.38)
    const rCoilOuter = float(0.127 + ROPE_CAPSTAN_COIL_R0).add(waist.mul(waist).mul(0.2));
    const dCoilSmooth = max(
      cRad.sub(rCoilOuter),
      max(float(WEST_CAPSTAN_COIL_Y0).sub(p.y), p.y.sub(WEST_CAPSTAN_COIL_Y1))
    ).mul(0.86);
    const dCapCoils = dCoilSmooth.toVar();
    If(
      cRad
        .lessThan(0.22)
        .and(p.y.greaterThan(-1.72))
        .and(p.y.lessThan(-1.38))
        .and(dCoilSmooth.lessThan(0.038)),
      () => {
        const coilW = clamp(float(0.038).sub(dCoilSmooth).div(0.032), float(0.0), float(1.0));
        const dExactCoils = evalCapstanCoilsTsl(cRad, p.y, ch, cx, cz);
        dCapCoils.assign(dCoilSmooth.add(dExactCoils.sub(dCoilSmooth).mul(coilW)));
      }
    );
    dRopeOut.assign(min(dRopeOut, dCapCoils));

    const dCapBronzeTop = max(abs(cRad.sub(0.168)).sub(0.009), abs(ch.sub(0.365)).sub(0.015)).sub(0.003);
    const dCapBronzeBase = max(abs(cRad.sub(0.212)).sub(0.008), abs(ch.sub(0.036)).sub(0.011)).sub(0.002);
    dBronzeOut.assign(min(dCapBronzeTop, dCapBronzeBase));
  });

  return vec3(dIronOut, dRopeOut, dBronzeOut);
}).setLayout({
  name: 'westCapstanHardware',
  type: 'vec3',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'dBest', type: 'float' },
  ],
});

/** Returns `vec3(dIron, dRope, dBronze)` for far sill iron, far anchor rings, far back-stay rope & far bronze collars/sleeves. */
const evalFarHardwareTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const absX = abs(p.x);
  const dFarSillIron = sdBox3Tsl(
    vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.018), p.z.sub(WEST_BRIDGE_Z1)),
    vec3(0.64, 0.024, 0.035)
  ).sub(0.004);
  const dFarBackStayRope = evalFarBackStayRopeTsl(p);
  const anchorRingR = length(vec2(absX.sub(WEST_FAR_ANCHOR_X), p.z.sub(WEST_FAR_ANCHOR_Z)));
  const dFarAnchorPost = max(
    anchorRingR.sub(0.046),
    abs(p.y.sub(WEST_FAR_ANCHOR_Y - 0.05)).sub(0.065)
  ).sub(0.004);
  const dFarAnchorCollar = sdBox3Tsl(
    vec3(absX.sub(WEST_FAR_ANCHOR_X), p.y.sub(TERRACE_TOP_Y + 0.038), p.z.sub(WEST_FAR_ANCHOR_Z)),
    vec3(0.072, 0.044, 0.072)
  ).sub(0.006);
  const dFarBackStaySleeve = length(vec3(absX.sub(1.03), p.y.add(1.39), p.z.sub(11.91))).sub(0.032);
  return vec3(
    min(dFarSillIron, dFarAnchorPost),
    dFarBackStayRope,
    min(dFarAnchorCollar, dFarBackStaySleeve)
  );
}).setLayout({
  name: 'westFarHardware',
  type: 'vec3',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/**
 * Lean pure-scalar bridge evaluator for the hot primary raymarch loop (`westCanyonSdf`):
 * carries only scalar `dBridge` / `dMin` (zero dead `vec4` material registers!) and skips tiny
 * decorative bronze bolts, rope clamps & turnbuckle sleeves whenever far from bridge core.
 */
const evalBridgeSpanScalarTsl = Fn(([p_in, swayAmp_in, dBest_in]: [TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);

  const sSpan = clamp(p.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
  const bx = p.x.sub(sin(sSpan.mul(Math.PI)).mul(swayAmp));
  const absBx = abs(bx);

  const yDeck = evalBridgeDeckYTsl(p.z);
  const deckSlope = float(0.13).sub(float(1.0).sub(sSpan.mul(2.0)).mul(1.68)).div(BRIDGE_SPAN);
  const deckCos = float(1.0).div(sqrt(float(1.0).add(deckSlope.mul(deckSlope))));

  // Hand-hewn desert-cedar planks: deterministic ±1.6 mm per-plank height variance + crisp 3 mm 45-deg chamfer
  const plankIdx = clamp(floor(p.z.sub(WEST_BRIDGE_Z0).div(PLANK_PITCH).add(0.5)), float(0.0), float(41.0));
  const plankCenterZ = plankIdx.mul(PLANK_PITCH).add(WEST_BRIDGE_Z0);
  const dzPlank = p.z.sub(plankCenterZ);
  const xDeckNow = evalBridgeDeckHalfWTsl(p.z);
  const plankFlat = invSmoothstep(0.1, 0.119, abs(dzPlank));
  const plankW = xDeckNow.add(sin(plankIdx.mul(7.23)).mul(0.004).mul(plankFlat));
  const plankYOff = sin(plankIdx.mul(12.9898)).mul(0.0016).mul(plankFlat);
  const dyPlank = p.y.sub(yDeck.add(plankYOff)).mul(deckCos);
  const dPlankBox = sdBox3Tsl(
    vec3(bx, dyPlank, dzPlank),
    vec3(plankW, float(0.026), float(0.097))
  )
    .mul(0.96)
    .sub(0.002);
  const dPlankChamfer = abs(dyPlank)
    .add(abs(dzPlank))
    .sub(0.028 + 0.099 - 0.003)
    .mul(0.70710678);
  const dPlank = max(dPlankBox, dPlankChamfer);

  const dStringers = sdBox3Tsl(
    vec3(absBx.sub(xDeckNow.sub(0.13)), p.y.sub(yDeck.sub(0.054)).mul(deckCos), p.z.sub(6.08)),
    vec3(0.04, 0.032, 4.98)
  )
    .mul(0.96)
    .sub(0.004);

  // Fuller 3-strand braided main catenary hawsers & mid-railing ropes (smooth-first, twist only when dSmooth < 0.032!)
  const sc = clamp(p.z.sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN), float(0.0), float(1.0));
  const yCable = evalBridgeCableYTsl(p.z);
  const xCable = evalBridgeCableXTsl(p.z);
  const cableSlopeY = float(-0.36).sub(float(1.0).sub(sc.mul(2.0)).mul(3.44)).div(BRIDGE_CABLE_SPAN);
  const cableSlopeX = float(1.0).sub(sc.mul(2.0)).mul(-0.64).div(BRIDGE_CABLE_SPAN);
  const cableCos = float(1.0).div(
    sqrt(float(1.0).add(cableSlopeY.mul(cableSlopeY)).add(cableSlopeX.mul(cableSlopeX)))
  );
  const zInCableSpan = max(float(WEST_STANCHION_NEAR_Z).sub(p.z), p.z.sub(WEST_STANCHION_FAR_Z));

  const dxMain = absBx.sub(xCable);
  const dyMain = p.y.sub(yCable);
  const dMainSmooth = length(vec2(dxMain.mul(0.98), dyMain.mul(cableCos))).sub(ROPE_MAIN_R0);
  const dMainTube = dMainSmooth.toVar();
  If(dMainSmooth.lessThan(ROPE_TWIST_GATE).and(zInCableSpan.lessThan(ROPE_TWIST_GATE)), () => {
    const mainW = clamp(float(ROPE_TWIST_GATE).sub(dMainSmooth).div(0.028), float(0.0), float(1.0));
    const mainLayCos = evalRopeLay3CosTsl(
      dxMain,
      dyMain,
      float(ROPE_MAIN_R0),
      p.z.sub(WEST_STANCHION_NEAR_Z).mul(WEST_ROPE_CABLE_LAY_K)
    );
    dMainTube.assign(dMainSmooth.sub(mainW.mul(mainLayCos).mul(ROPE_MAIN_R0 * ROPE_TWIST_AMP)));
  });
  const dMainCable = max(dMainTube, zInCableSpan);

  const xMidWire = evalMidWireXTsl(p.z);
  const yMidWire = evalMidWireYTsl(p.z);
  const dxMid = absBx.sub(xMidWire);
  const dyMid = p.y.sub(yMidWire);
  const dMidSmooth = length(vec2(dxMid.mul(0.98), dyMid.mul(cableCos))).sub(ROPE_MID_R0);
  const dMidTube = dMidSmooth.toVar();
  If(dMidSmooth.lessThan(ROPE_TWIST_GATE).and(zInCableSpan.lessThan(ROPE_TWIST_GATE)), () => {
    const midW = clamp(float(ROPE_TWIST_GATE).sub(dMidSmooth).div(0.028), float(0.0), float(1.0));
    const midLayCos = evalRopeLay3CosTsl(
      dxMid,
      dyMid,
      float(ROPE_MID_R0),
      p.z.sub(WEST_STANCHION_NEAR_Z).mul(WEST_ROPE_MID_LAY_K)
    );
    dMidTube.assign(dMidSmooth.sub(midW.mul(midLayCos).mul(ROPE_MID_R0 * ROPE_TWIST_AMP)));
  });
  const dMidWire = max(dMidTube, zInCableSpan);

  const dBridge = min(min(dPlank, dStringers), min(dMainCable, dMidWire)).toVar();
  const dMin = min(float(dBest_in), dBridge).toVar();

  // Sub-guard 1: Near forged stanchion & bronze saddle collars (skipped for all z > 1.35 m)
  const dNearStanchionBound = max(
    abs(p.z.sub(WEST_STANCHION_NEAR_Z)).sub(0.1),
    abs(absBx.sub(WEST_BRIDGE_TOWER_X)).sub(0.1)
  );
  If(dNearStanchionBound.lessThan(dMin.add(0.03)), () => {
    const nearPostR = length(vec2(absBx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_NEAR_Z)));
    const dNearFlange = sdBox3Tsl(
      vec3(absBx.sub(WEST_BRIDGE_TOWER_X), p.y.add(1.615), p.z.sub(WEST_STANCHION_NEAR_Z)),
      vec3(0.072, 0.018, 0.072)
    ).sub(0.004);
    const dNearShaft = max(nearPostR.sub(0.042), max(float(-1.64).sub(p.y), p.y.sub(-0.57)));
    const dNearBall = length(vec2(nearPostR, p.y.add(0.54))).sub(0.06);
    const dNearBronzeCollar = min(
      max(nearPostR.sub(0.058), abs(p.y.add(0.62)).sub(0.026)).sub(0.004),
      max(nearPostR.sub(0.052), abs(p.y.add(1.185)).sub(0.018)).sub(0.003)
    );
    const dNearAll = min(min(dNearFlange, min(dNearShaft, dNearBall)), dNearBronzeCollar);
    dBridge.assign(min(dBridge, dNearAll));
    dMin.assign(min(dMin, dNearAll));
  });

  // Sub-guard 2: Far forged bollard & bronze collars (skipped for all z < 10.65 m)
  const dFarStanchionBound = max(
    abs(p.z.sub(WEST_STANCHION_FAR_Z)).sub(0.1),
    abs(absBx.sub(WEST_BRIDGE_TOWER_X)).sub(0.1)
  );
  If(dFarStanchionBound.lessThan(dMin.add(0.03)), () => {
    const farPostR = length(vec2(absBx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_FAR_Z)));
    const dFarFlange = sdBox3Tsl(
      vec3(absBx.sub(WEST_BRIDGE_TOWER_X), p.y.add(1.545), p.z.sub(WEST_STANCHION_FAR_Z)),
      vec3(0.07, 0.018, 0.07)
    ).sub(0.004);
    const dFarShaft = max(farPostR.sub(0.042), max(float(-1.57).sub(p.y), p.y.sub(-0.94)));
    const dFarBall = length(vec2(farPostR, p.y.add(0.91))).sub(0.056);
    const dFarBronzeCollar = min(
      max(farPostR.sub(0.056), abs(p.y.add(0.98)).sub(0.024)).sub(0.004),
      max(farPostR.sub(0.05), abs(p.y.add(1.3)).sub(0.016)).sub(0.003)
    );
    const dFarAll = min(min(dFarFlange, min(dFarShaft, dFarBall)), dFarBronzeCollar);
    dBridge.assign(min(dBridge, dFarAll));
    dMin.assign(min(dMin, dFarAll));
  });

  // Sub-guard 3: Inclined hanger rods, plumb-bobs & bronze clamps/turnbuckles (strictly conservative 0.90x bound)
  const dHangerZoneBound = max(
    max(xDeckNow.sub(0.08).sub(absBx), absBx.sub(xCable.add(0.08))),
    max(float(HANGER_Z0 - 0.08).sub(p.z), p.z.sub(HANGER_Z1 + 0.08))
  ).mul(0.9);
  If(dHangerZoneBound.lessThan(dMin.add(0.03)), () => {
    const hIdx = floor(p.z.sub(HANGER_Z0).div(HANGER_PITCH).add(0.5));
    const hZ = clamp(hIdx.mul(HANGER_PITCH).add(HANGER_Z0), float(HANGER_Z0), float(HANGER_Z1));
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
    const plumbR = length(vec2(absBx.sub(xDeckH), p.z.sub(hZ)));
    const dPlumbBob = length(vec2(plumbR.mul(1.08), p.y.sub(yDeckH.sub(0.22)).mul(0.96)))
      .mul(0.9)
      .sub(0.034);
    dBridge.assign(min(dBridge, min(dHangerRod, dPlumbBob)));
    dMin.assign(min(dMin, min(dHangerRod, dPlumbBob)));

    // Skip tiny bronze clamps & turnbuckle sleeves unless strictly within 5.5 cm of bridge core & near hanger/cable!
    If(dBridge.lessThan(0.055).and(min(dHangerRod, dMainCable).lessThan(dMin.add(0.032))), () => {
      const xTurn = xCabH.add(xDeckH).mul(0.5);
      const yTurn = yCabH.add(yDeckH).mul(0.5);
      const turnR = length(vec2(absBx.sub(xTurn), p.z.sub(hZ)));
      const dTurnbuckleBronze = max(turnR.sub(0.023), abs(p.y.sub(yTurn)).sub(0.048)).sub(0.004);
      const dCableClampBronze = sdBox3Tsl(
        vec3(absBx.sub(xCabH), p.y.sub(yCabH), p.z.sub(hZ)),
        vec3(0.035, 0.036, 0.024)
      ).sub(0.004);
      dBridge.assign(min(dBridge, min(dTurnbuckleBronze, dCableClampBronze)));
    });
  });

  // Sub-guard 4: Tiny deck carriage-bolt heads (skipped whenever dBridge > 0.055 OR outside tight 3D bolt box!)
  const dBoltBound = max(
    abs(p.y.sub(yDeck.add(0.028))).sub(0.015),
    max(abs(absBx.sub(xDeckNow.sub(0.13))).sub(0.02), abs(dzPlank).sub(0.02))
  );
  If(dBridge.lessThan(0.055).and(dBoltBound.lessThan(dMin.add(0.01))), () => {
    const boltR = length(vec2(absBx.sub(xDeckNow.sub(0.13)), dzPlank));
    const dDeckBolts = max(boltR.sub(0.014), abs(p.y.sub(yDeck.add(plankYOff).add(0.028))).sub(0.007)).sub(0.004);
    dBridge.assign(min(dBridge, dDeckBolts));
  });

  return dBridge;
}).setLayout({
  name: 'westBridgeSpanScalar',
  type: 'float',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
    { name: 'dBest', type: 'float' },
  ],
});

/**
 * 4-way bridge span classifier `(p, swayAmp, dBest) => vec4(dTimber, dIron, dRope, dBronze)`
 * evaluated ONCE at `pHit` via `westCanyonBridgeParts`.
 */
const evalBridgeSpanPartsTsl = Fn(([p_in, swayAmp_in, dBest_in]: [TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);

  const sSpan = clamp(p.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
  const bx = p.x.sub(sin(sSpan.mul(Math.PI)).mul(swayAmp));
  const absBx = abs(bx);

  const yDeck = evalBridgeDeckYTsl(p.z);
  const deckSlope = float(0.13).sub(float(1.0).sub(sSpan.mul(2.0)).mul(1.68)).div(BRIDGE_SPAN);
  const deckCos = float(1.0).div(sqrt(float(1.0).add(deckSlope.mul(deckSlope))));

  const plankIdx = clamp(floor(p.z.sub(WEST_BRIDGE_Z0).div(PLANK_PITCH).add(0.5)), float(0.0), float(41.0));
  const plankCenterZ = plankIdx.mul(PLANK_PITCH).add(WEST_BRIDGE_Z0);
  const dzPlank = p.z.sub(plankCenterZ);
  const xDeckNow = evalBridgeDeckHalfWTsl(p.z);
  const plankFlat = invSmoothstep(0.1, 0.119, abs(dzPlank));
  const plankW = xDeckNow.add(sin(plankIdx.mul(7.23)).mul(0.004).mul(plankFlat));
  const plankYOff = sin(plankIdx.mul(12.9898)).mul(0.0016).mul(plankFlat);
  const dyPlank = p.y.sub(yDeck.add(plankYOff)).mul(deckCos);
  const dPlankBox = sdBox3Tsl(
    vec3(bx, dyPlank, dzPlank),
    vec3(plankW, float(0.026), float(0.097))
  )
    .mul(0.96)
    .sub(0.002);
  const dPlankChamfer = abs(dyPlank)
    .add(abs(dzPlank))
    .sub(0.028 + 0.099 - 0.003)
    .mul(0.70710678);
  const dPlank = max(dPlankBox, dPlankChamfer);

  const dStringers = sdBox3Tsl(
    vec3(absBx.sub(xDeckNow.sub(0.13)), p.y.sub(yDeck.sub(0.054)).mul(deckCos), p.z.sub(6.08)),
    vec3(0.04, 0.032, 4.98)
  )
    .mul(0.96)
    .sub(0.004);
  const dTimber = min(dPlank, dStringers);

  const sc = clamp(p.z.sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN), float(0.0), float(1.0));
  const yCable = evalBridgeCableYTsl(p.z);
  const xCable = evalBridgeCableXTsl(p.z);
  const cableSlopeY = float(-0.36).sub(float(1.0).sub(sc.mul(2.0)).mul(3.44)).div(BRIDGE_CABLE_SPAN);
  const cableSlopeX = float(1.0).sub(sc.mul(2.0)).mul(-0.64).div(BRIDGE_CABLE_SPAN);
  const cableCos = float(1.0).div(
    sqrt(float(1.0).add(cableSlopeY.mul(cableSlopeY)).add(cableSlopeX.mul(cableSlopeX)))
  );
  const zInCableSpan = max(float(WEST_STANCHION_NEAR_Z).sub(p.z), p.z.sub(WEST_STANCHION_FAR_Z));

  const dxMain = absBx.sub(xCable);
  const dyMain = p.y.sub(yCable);
  const dMainSmooth = length(vec2(dxMain.mul(0.98), dyMain.mul(cableCos))).sub(ROPE_MAIN_R0);
  const dMainTube = dMainSmooth.toVar();
  If(dMainSmooth.lessThan(ROPE_TWIST_GATE).and(zInCableSpan.lessThan(ROPE_TWIST_GATE)), () => {
    const mainW = clamp(float(ROPE_TWIST_GATE).sub(dMainSmooth).div(0.028), float(0.0), float(1.0));
    const mainLayCos = evalRopeLay3CosTsl(
      dxMain,
      dyMain,
      float(ROPE_MAIN_R0),
      p.z.sub(WEST_STANCHION_NEAR_Z).mul(WEST_ROPE_CABLE_LAY_K)
    );
    dMainTube.assign(dMainSmooth.sub(mainW.mul(mainLayCos).mul(ROPE_MAIN_R0 * ROPE_TWIST_AMP)));
  });
  const dMainCable = max(dMainTube, zInCableSpan);

  const xMidWire = evalMidWireXTsl(p.z);
  const yMidWire = evalMidWireYTsl(p.z);
  const dxMid = absBx.sub(xMidWire);
  const dyMid = p.y.sub(yMidWire);
  const dMidSmooth = length(vec2(dxMid.mul(0.98), dyMid.mul(cableCos))).sub(ROPE_MID_R0);
  const dMidTube = dMidSmooth.toVar();
  If(dMidSmooth.lessThan(ROPE_TWIST_GATE).and(zInCableSpan.lessThan(ROPE_TWIST_GATE)), () => {
    const midW = clamp(float(ROPE_TWIST_GATE).sub(dMidSmooth).div(0.028), float(0.0), float(1.0));
    const midLayCos = evalRopeLay3CosTsl(
      dxMid,
      dyMid,
      float(ROPE_MID_R0),
      p.z.sub(WEST_STANCHION_NEAR_Z).mul(WEST_ROPE_MID_LAY_K)
    );
    dMidTube.assign(dMidSmooth.sub(midW.mul(midLayCos).mul(ROPE_MID_R0 * ROPE_TWIST_AMP)));
  });
  const dMidWire = max(dMidTube, zInCableSpan);

  const dRope = min(dMainCable, dMidWire);
  const dIron = float(1e4).toVar();
  const dBronze = float(1e4).toVar();
  const dMin = min(float(dBest_in), min(dTimber, dRope)).toVar();

  // Deck carriage-bolt heads along twin stringer lines
  const dBoltBound = max(
    abs(p.y.sub(yDeck.add(0.028))).sub(0.015),
    max(abs(absBx.sub(xDeckNow.sub(0.13))).sub(0.02), abs(dzPlank).sub(0.02))
  );
  If(dBoltBound.lessThan(dMin.add(0.015)), () => {
    const boltR = length(vec2(absBx.sub(xDeckNow.sub(0.13)), dzPlank));
    const dDeckBolts = max(boltR.sub(0.014), abs(p.y.sub(yDeck.add(plankYOff).add(0.028))).sub(0.007)).sub(0.004);
    dBronze.assign(min(dBronze, dDeckBolts));
    dMin.assign(min(dMin, dDeckBolts));
  });

  // Near forged stanchion & bronze saddle collars
  const dNearStanchionBound = max(
    abs(p.z.sub(WEST_STANCHION_NEAR_Z)).sub(0.1),
    abs(absBx.sub(WEST_BRIDGE_TOWER_X)).sub(0.1)
  );
  If(dNearStanchionBound.lessThan(dMin.add(0.03)), () => {
    const nearPostR = length(vec2(absBx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_NEAR_Z)));
    const dNearFlange = sdBox3Tsl(
      vec3(absBx.sub(WEST_BRIDGE_TOWER_X), p.y.add(1.615), p.z.sub(WEST_STANCHION_NEAR_Z)),
      vec3(0.072, 0.018, 0.072)
    ).sub(0.004);
    const dNearShaft = max(nearPostR.sub(0.042), max(float(-1.64).sub(p.y), p.y.sub(-0.57)));
    const dNearBall = length(vec2(nearPostR, p.y.add(0.54))).sub(0.06);
    const dNearPost = min(dNearFlange, min(dNearShaft, dNearBall));
    const dNearBronzeCollar = min(
      max(nearPostR.sub(0.058), abs(p.y.add(0.62)).sub(0.026)).sub(0.004),
      max(nearPostR.sub(0.052), abs(p.y.add(1.185)).sub(0.018)).sub(0.003)
    );
    dIron.assign(min(dIron, dNearPost));
    dBronze.assign(min(dBronze, dNearBronzeCollar));
    dMin.assign(min(dMin, min(dNearPost, dNearBronzeCollar)));
  });

  // Far forged bollard & bronze saddle collars
  const dFarStanchionBound = max(
    abs(p.z.sub(WEST_STANCHION_FAR_Z)).sub(0.1),
    abs(absBx.sub(WEST_BRIDGE_TOWER_X)).sub(0.1)
  );
  If(dFarStanchionBound.lessThan(dMin.add(0.03)), () => {
    const farPostR = length(vec2(absBx.sub(WEST_BRIDGE_TOWER_X), p.z.sub(WEST_STANCHION_FAR_Z)));
    const dFarFlange = sdBox3Tsl(
      vec3(absBx.sub(WEST_BRIDGE_TOWER_X), p.y.add(1.545), p.z.sub(WEST_STANCHION_FAR_Z)),
      vec3(0.07, 0.018, 0.07)
    ).sub(0.004);
    const dFarShaft = max(farPostR.sub(0.042), max(float(-1.57).sub(p.y), p.y.sub(-0.94)));
    const dFarBall = length(vec2(farPostR, p.y.add(0.91))).sub(0.056);
    const dFarPost = min(dFarFlange, min(dFarShaft, dFarBall));
    const dFarBronzeCollar = min(
      max(farPostR.sub(0.056), abs(p.y.add(0.98)).sub(0.024)).sub(0.004),
      max(farPostR.sub(0.05), abs(p.y.add(1.3)).sub(0.016)).sub(0.003)
    );
    dIron.assign(min(dIron, dFarPost));
    dBronze.assign(min(dBronze, dFarBronzeCollar));
    dMin.assign(min(dMin, min(dFarPost, dFarBronzeCollar)));
  });

  // Inclined hanger rods, plumb-bobs, bronze rope-seizing clamps & bronze turnbuckle sleeves
  const dHangerZoneBound = max(
    max(xDeckNow.sub(0.08).sub(absBx), absBx.sub(xCable.add(0.08))),
    max(float(HANGER_Z0 - 0.08).sub(p.z), p.z.sub(HANGER_Z1 + 0.08))
  ).mul(0.9);
  If(dHangerZoneBound.lessThan(dMin.add(0.03)), () => {
    const hIdx = floor(p.z.sub(HANGER_Z0).div(HANGER_PITCH).add(0.5));
    const hZ = clamp(hIdx.mul(HANGER_PITCH).add(HANGER_Z0), float(HANGER_Z0), float(HANGER_Z1));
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
    const plumbR = length(vec2(absBx.sub(xDeckH), p.z.sub(hZ)));
    const dPlumbBob = length(vec2(plumbR.mul(1.08), p.y.sub(yDeckH.sub(0.22)).mul(0.96)))
      .mul(0.9)
      .sub(0.034);
    dIron.assign(min(dIron, min(dHangerRod, dPlumbBob)));
    dMin.assign(min(dMin, min(dHangerRod, dPlumbBob)));

    If(min(dHangerRod, dMainCable).lessThan(dMin.add(0.04)), () => {
      const xTurn = xCabH.add(xDeckH).mul(0.5);
      const yTurn = yCabH.add(yDeckH).mul(0.5);
      const turnR = length(vec2(absBx.sub(xTurn), p.z.sub(hZ)));
      const dTurnbuckleBronze = max(turnR.sub(0.023), abs(p.y.sub(yTurn)).sub(0.048)).sub(0.004);
      const dCableClampBronze = sdBox3Tsl(
        vec3(absBx.sub(xCabH), p.y.sub(yCabH), p.z.sub(hZ)),
        vec3(0.035, 0.036, 0.024)
      ).sub(0.004);
      dBronze.assign(min(dBronze, min(dTurnbuckleBronze, dCableClampBronze)));
    });
  });

  return vec4(dTimber, dIron, dRope, dBronze);
}).setLayout({
  name: 'westBridgeSpanParts',
  type: 'vec4',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
    { name: 'dBest', type: 'float' },
  ],
});

/** Returns `vec3(dRearCliff, dDoorwayVoid, dInnerChamberBack)`. */
const evalRearCliffAndDoorVoidTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const absX = abs(p.x);

  const cliffFaceWave = softSignTsl(sin(p.y.mul(2.5).add(p.x.mul(0.2))).mul(2.6))
    .mul(0.065)
    .add(smoothstep(float(1.8), float(3.6), absX).mul(0.16));
  const uSpire = absX.div(0.92);
  const spireBell = bellTsl(uSpire);
  const flankT = clamp(absX.sub(2.65).div(1.8), float(0.0), float(1.0));
  const flankS = flankT.mul(flankT).mul(float(3.0).sub(flankT.mul(2.0)));
  const flankRise = SANCTUARY_CLIFF_RIM_Y - 1.46;
  const rimHeight = float(1.46).add(spireBell.mul(1.02)).add(flankS.mul(flankRise));

  const spireD = uSpire
    .mul(float(1.0).add(uSpire.mul(uSpire)))
    .mul(spireBell.mul(spireBell))
    .mul((1.02 * 2.0) / 0.92);
  const flankD = flankT.mul(float(1.0).sub(flankT)).mul((flankRise * 6.0) / 1.8);
  const rimSlopeX = spireD.add(flankD);
  const cliffNorm = float(0.84).div(sqrt(float(1.0).add(rimSlopeX.mul(rimSlopeX))));

  const qRearX = absX.sub(8.6);
  const qRearY = max(float(-6.8).sub(p.y), p.y.sub(rimHeight).mul(cliffNorm));
  const qRearZ = abs(p.z.sub(float(14.7).add(cliffFaceWave))).sub(0.88).mul(0.84);
  const dRearCliffRaw = length(
    vec3(max(qRearX, float(0.0)), max(qRearY, float(0.0)), max(qRearZ, float(0.0)))
  ).add(min(max(qRearX, max(qRearY, qRearZ)), float(0.0)));

  const alcoveTopY = float(SANCTUARY_ALCOVE_TOP_Y).sub(absX.mul(absX).mul(SANCTUARY_ALCOVE_ARCH_DROP));
  const alcoveCenterY = alcoveTopY.add(TERRACE_TOP_Y).mul(0.5);
  const alcoveHalfY = alcoveTopY.sub(TERRACE_TOP_Y).mul(0.5).sub(0.22);
  const dSanctuaryAlcoveCut = sdBox3Tsl(
    vec3(p.x, p.y.sub(alcoveCenterY), p.z.sub(13.56)),
    vec3(float(SANCTUARY_ALCOVE_HALF_W - 0.16), alcoveHalfY, float(0.34))
  )
    .mul(0.9)
    .sub(0.24);

  const dDoorwayVoid = sdBox3Tsl(vec3(p.x, p.y.add(0.98), p.z.sub(14.08)), vec3(0.36, 0.46, 0.8));

  // CRITICAL 1:1 CPU/GPU CAVITY UNION: -min(dAlcove, dDoorway) carves BOTH arched alcove AND deep doorway!
  const dCombinedCut = min(dSanctuaryAlcoveCut, dDoorwayVoid);
  const dRearCliff = smaxTsl(dRearCliffRaw, dCombinedCut.negate(), float(0.11));

  const dInnerChamberBack = sdBox3Tsl(
    vec3(p.x, p.y.add(0.96), p.z.sub(SANCTUARY_DOOR_Z + 0.37)),
    vec3(0.85, 0.92, 0.37)
  );

  return vec3(dRearCliff, dDoorwayVoid, dInnerChamberBack);
}).setLayout({
  name: 'westRearCliff',
  type: 'vec3',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Returns `vec2(dPromSandstone, dPromLimestone)` for the grounded stepped sanctuary promontory stone only. */
const evalFarPromontoryStoneTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const absX = abs(p.x);
  const promHalfW = float(1.16).add(smoothstep(float(11.05), float(13.25), p.z).mul(0.84));

  const dFarPromontoryCap = sdBox3Tsl(
    vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.12), p.z.sub(12.28)),
    vec3(promHalfW.sub(0.02), float(0.1), float(1.3))
  )
    .mul(0.85)
    .sub(0.025);
  const dFarPaving = sdBox3Tsl(
    vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.018), p.z.sub(12.28)),
    vec3(promHalfW.sub(0.1), float(0.02), float(1.22))
  )
    .mul(0.86)
    .sub(0.006);
  const dTerraceRetaining = sdBox3Tsl(
    vec3(p.x, p.y.sub(TERRACE_TOP_Y - 0.24), p.z.sub(12.5)),
    vec3(promHalfW.sub(0.16), float(0.12), float(1.08))
  )
    .mul(0.86)
    .sub(0.012);
  const dFarStonePier = sdBox3Tsl(
    vec3(absX.sub(WEST_BRIDGE_TOWER_X), p.y.sub(TERRACE_TOP_Y + 0.03), p.z.sub(WEST_STANCHION_FAR_Z)),
    vec3(0.11, 0.04, 0.11)
  ).sub(0.006);

  const baseFlare = invSmoothstep(-6.2, -2.2, p.y).mul(0.26);
  const strataPillar = softSignTsl(sin(p.y.mul(2.35).add(0.4)).mul(2.6))
    .mul(0.105)
    .add(softSignTsl(cos(p.x.mul(2.35).add(p.z.mul(0.55))).mul(2.3)).mul(0.045));
  const zBatter = invSmoothstep(-5.8, -2.4, p.y)
    .mul(0.14)
    .add(softSignTsl(sin(p.y.mul(2.35).add(0.4)).mul(2.5)).mul(0.055));
  const dFarCliffPillar = sdBox3Tsl(
    vec3(p.x, p.y.add(4.32), p.z.sub(float(12.66).sub(zBatter.mul(0.5)))),
    vec3(promHalfW.add(baseFlare).add(strataPillar), float(2.54), float(1.48).add(zBatter.mul(0.5)))
  )
    .mul(0.82)
    .sub(0.035);

  const pierBatter = invSmoothstep(-5.6, -2.0, p.y).mul(0.12);
  const dFrontButtressPier = sdBox3Tsl(
    vec3(absX.sub(0.98), p.y.add(4.25), p.z.sub(float(11.55).sub(pierBatter.mul(0.5)))),
    vec3(float(0.24).add(pierBatter.mul(0.45)), float(2.48), float(0.34).add(pierBatter.mul(0.5)))
  )
    .mul(0.86)
    .sub(0.014);
  const dCornerButtressPier = sdBox3Tsl(
    vec3(absX.sub(1.62), p.y.add(4.25), p.z.sub(12.92)),
    vec3(float(0.26).add(pierBatter.mul(0.4)), float(2.48), float(0.42))
  )
    .mul(0.86)
    .sub(0.016);
  const dPromMasonry = min(dFarPromontoryCap, min(dFrontButtressPier, dCornerButtressPier));

  return vec2(
    sminTsl(dPromMasonry, dFarCliffPillar, float(0.09)),
    min(min(dFarPaving, dTerraceRetaining), dFarStonePier)
  );
}).setLayout({
  name: 'westFarPromStone',
  type: 'vec2',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Returns `vec3(dSanctuary, dBrazierBronze, dBrazierEmber)`. */
const evalPetraTempleAndBraziersTsl = Fn(([p_in, dDoorwayVoid_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const dDoorwayVoid = float(dDoorwayVoid_in);
  const absX = abs(p.x);

  const dStylo1 = sdBox3Tsl(vec3(p.x, p.y.add(1.54), p.z.sub(13.18)), vec3(1.86, 0.08, 0.44)).sub(0.01);
  const dStylo2 = sdBox3Tsl(vec3(p.x, p.y.add(1.39), p.z.sub(13.28)), vec3(1.72, 0.057, 0.32)).sub(0.008);

  const dFacadeWallRaw = sdBox3Tsl(vec3(p.x, p.y.add(0.81), p.z.sub(13.58)), vec3(1.72, 0.61, 0.12));
  const dFacadeWall = max(dFacadeWallRaw, dDoorwayVoid.negate());

  const dDoorFrameOuter = sdBox3Tsl(vec3(p.x, p.y.add(0.96), p.z.sub(13.45)), vec3(0.49, 0.54, 0.085)).sub(
    0.008
  );
  const dDoorJambInner = sdBox3Tsl(vec3(p.x, p.y.add(0.97), p.z.sub(13.41)), vec3(0.42, 0.5, 0.05)).sub(
    0.005
  );
  const dDoorFrame = max(min(dDoorFrameOuter, dDoorJambInner), dDoorwayVoid.negate());
  const dDoorHood = sdBox3Tsl(vec3(p.x, p.y.add(0.39), p.z.sub(13.38)), vec3(0.56, 0.05, 0.12)).sub(0.008);

  const colCenter = absX.lessThan(1.03).select(float(0.68), float(1.38));
  const colLx = absX.sub(colCenter);
  const colLz = p.z.sub(13.38);
  const colRad = length(vec2(colLx, colLz));
  const colPhi = safeAtan2(colLz, colLx);
  const colFlute = abs(sin(colPhi.mul(6.0))).mul(0.007).mul(smoothstep(float(0.03), float(0.09), colRad));
  const dColShaft = max(colRad.sub(float(0.114).sub(colFlute)).mul(0.88), abs(p.y.add(0.86)).sub(0.48));
  const dColBase = sdBox3Tsl(vec3(colLx, p.y.add(1.31), colLz), vec3(0.15, 0.04, 0.15)).sub(0.008);
  const dColCapLower = sdBox3Tsl(vec3(colLx, p.y.add(0.38), colLz), vec3(0.145, 0.03, 0.145)).sub(0.006);
  const dColCapUpper = sdBox3Tsl(vec3(colLx, p.y.add(0.335), colLz), vec3(0.168, 0.032, 0.168)).sub(0.008);
  const dPilaster = sdBox3Tsl(vec3(absX.sub(1.66), p.y.add(0.83), p.z.sub(13.46)), vec3(0.1, 0.5, 0.09)).sub(
    0.006
  );
  const dColumns = min(
    min(dColShaft, dColBase),
    min(min(dColCapLower, dColCapUpper), dPilaster)
  );

  const dArchitrave = sdBox3Tsl(vec3(p.x, p.y.add(0.26), p.z.sub(13.38)), vec3(1.72, 0.048, 0.16)).sub(0.008);
  const dFrieze = sdBox3Tsl(vec3(p.x, p.y.add(0.185), p.z.sub(13.41)), vec3(1.68, 0.036, 0.13)).sub(0.006);
  const dentilIdx = floor(p.x.div(0.11).add(0.5));
  const dentilX = clamp(dentilIdx.mul(0.11), float(-1.65), float(1.65));
  const dDentil = sdBox3Tsl(vec3(p.x.sub(dentilX), p.y.add(0.142), p.z.sub(13.33)), vec3(0.034, 0.022, 0.075)).sub(
    0.004
  );
  const dCornice = sdBox3Tsl(vec3(p.x, p.y.add(0.102), p.z.sub(13.32)), vec3(1.82, 0.036, 0.23)).sub(0.008);

  const pedRoofY = float(0.28).sub(absX.mul(0.23));
  const dPedTympanum = max(
    max(max(absX.sub(1.66), float(0.46).sub(absX)), float(-0.1).sub(p.y)),
    max(p.y.sub(pedRoofY).mul(0.94), abs(p.z.sub(13.42)).sub(0.13))
  );
  const dPedRaking = max(
    max(absX.sub(1.76), float(0.44).sub(absX)),
    max(abs(p.y.sub(pedRoofY).mul(0.94)).sub(0.042), abs(p.z.sub(13.32)).sub(0.21))
  ).sub(0.008);

  const tholosRad = length(vec2(p.x, p.z.sub(13.38)));
  const tholosPhi = safeAtan2(p.z.sub(13.38), p.x);
  const tholosFlute = abs(sin(tholosPhi.mul(8.0)))
    .mul(0.006)
    .mul(smoothstep(float(0.08), float(0.2), tholosRad));
  const dTholosDrum = max(
    tholosRad.sub(float(0.255).sub(tholosFlute)).mul(0.88),
    max(float(-0.1).sub(p.y), p.y.sub(0.24))
  );
  const dTholosCornice = max(tholosRad.sub(0.295), abs(p.y.sub(0.255)).sub(0.024)).sub(0.006);
  const coneT = clamp(p.y.sub(0.27).div(0.14), float(0.0), float(1.0));
  const dTholosRoof = max(
    tholosRad.sub(float(0.275).sub(coneT.mul(0.17))).mul(0.8),
    max(float(0.27).sub(p.y), p.y.sub(0.41))
  ).sub(0.008);
  const dApexUrn = min(
    max(tholosRad.sub(0.072), abs(p.y.sub(0.44)).sub(0.05)).sub(0.008),
    length(vec2(tholosRad.mul(0.94), p.y.sub(0.515).mul(1.18))).mul(0.82).sub(0.056)
  );

  const dSanctuary = min(
    min(min(dStylo1, dStylo2), min(dFacadeWall, min(dDoorFrame, dDoorHood))),
    min(
      min(dColumns, min(dArchitrave, min(dFrieze, min(dDentil, dCornice)))),
      min(
        min(dPedTympanum, dPedRaking),
        min(min(dTholosDrum, dTholosCornice), min(dTholosRoof, dApexUrn))
      )
    )
  );

  const dBrazierBronze = float(1e4).toVar();
  const dBrazierEmber = float(1e4).toVar();
  const bx = absX.sub(WEST_BRAZIER_X);
  const bz = p.z.sub(WEST_BRAZIER_Z);
  const bRad = length(vec2(bx, bz));
  const dBrazierBound = max(bRad.sub(0.18), abs(p.y.add(1.14)).sub(0.26));
  If(dBrazierBound.lessThan(0.35), () => {
    const dFootRing = max(
      bRad.sub(0.092),
      abs(p.y.sub(WEST_BRAZIER_BASE_Y + 0.014)).sub(0.014)
    ).sub(0.004);
    const pB = vec3(bx, p.y, bz);
    const dLeg0 = sdCapsuleTsl(
      pB,
      vec3(0.076, WEST_BRAZIER_BASE_Y + 0.012, 0.0),
      vec3(0.088, WEST_BRAZIER_Y - 0.025, 0.0),
      float(0.011)
    );
    const dLeg1 = sdCapsuleTsl(
      pB,
      vec3(-0.038, WEST_BRAZIER_BASE_Y + 0.012, 0.06581793),
      vec3(-0.044, WEST_BRAZIER_Y - 0.025, 0.07621024),
      float(0.011)
    );
    const dLeg2 = sdCapsuleTsl(
      pB,
      vec3(-0.038, WEST_BRAZIER_BASE_Y + 0.012, -0.06581793),
      vec3(-0.044, WEST_BRAZIER_Y - 0.025, -0.07621024),
      float(0.011)
    );
    const dLegs = min(dLeg0, min(dLeg1, dLeg2));
    const dMidRing = max(abs(bRad.sub(0.078)).sub(0.01), abs(p.y.add(1.18)).sub(0.01)).sub(0.003);
    const bowlFlare = float(0.076).add(
      clamp(p.y.sub(WEST_BRAZIER_Y - 0.055), float(0.0), float(0.075)).mul(0.42)
    );
    const dBowlOuter = max(
      bRad.sub(bowlFlare).mul(0.88),
      abs(p.y.sub(WEST_BRAZIER_Y - 0.014)).sub(0.04)
    ).sub(0.005);
    const dBowlRim = max(
      abs(bRad.sub(0.106)).sub(0.012),
      abs(p.y.sub(WEST_BRAZIER_Y + 0.022)).sub(0.01)
    ).sub(0.003);
    const dBowlInnerCut = max(bRad.sub(0.084), float(WEST_BRAZIER_Y - 0.015).sub(p.y));
    const dBowl = min(max(dBowlOuter, dBowlInnerCut.negate()), dBowlRim);
    dBrazierBronze.assign(min(min(dFootRing, dMidRing), min(dLegs, dBowl)));

    dBrazierEmber.assign(
      length(vec2(bRad.mul(0.94), p.y.sub(WEST_BRAZIER_Y + 0.018).mul(1.35)))
        .mul(0.72)
        .sub(0.05)
    );
  });

  return vec3(dSanctuary, dBrazierBronze, dBrazierEmber);
}).setLayout({
  name: 'westPetraTemple',
  type: 'vec3',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'dDoor', type: 'float' },
  ],
});

const evalRiverBouldersTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const dMin = float(1e4).toVar();
  for (let i = 0; i < RIVER_BOULDERS.length; i++) {
    const b = RIVER_BOULDERS[i];
    const facet = softSignTsl(sin(p.x.mul(3.4).add(p.z.mul(2.7)).add(i * 1.9)).mul(2.0)).mul(0.024);
    const dB = sdBox3Tsl(
      vec3(p.x.sub(b.cx), p.y.sub(b.cy), p.z.sub(b.cz)),
      vec3(float(b.rx).add(facet), float(b.ry), float(b.rz).sub(facet.mul(0.7)))
    )
      .mul(0.88)
      .sub(b.r);
    dMin.assign(min(dMin, dB));
  }
  return dMin;
}).setLayout({
  name: 'westRiverBoulders',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec3' }],
});

// ---------------------------------------------------------------------------
// 4. Frozen `WestCanyonSdfApi` Outlined WGSL Implementations
// ---------------------------------------------------------------------------

/** Strictly conservative Stage-1 empty-space bounding envelope (`dEnv <= dExact` across z ∈ [0, 28]). */
const westCanyonEnvelopeSdf = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const dGorgeWater = p.y.sub(WEST_GORGE_WATER_Y);
  const dRiverBouldersBox = sdBox3Tsl(
    vec3(p.x.add(0.35), p.y.add(6.42), p.z.sub(6.25)),
    vec3(1.85, 0.55, 3.65)
  );

  const gorgeCurveX = evalCanyonCurveXTsl(p.z);
  const mouthOpen = float(0.78).div(float(1.0).add(max(float(0.0), p.z).mul(0.65)));
  const rimT = max(float(0.0), p.y.sub(2.15));
  const skyFlare = sqrt(rimT.mul(rimT).add(0.09)).sub(0.3).mul(0.58);
  const deepGorgeMax = invSmoothstep(-5.8, -2.2, p.y).mul(0.34);
  const amphitheaterOpen = smoothstep(float(6.5), float(11.1), p.z).mul(2.85);
  const maxFinR = bellTsl(p.z.sub(3.22).div(1.06)).mul(0.5);
  const maxFinL = bellTsl(p.z.sub(1.88).div(0.82)).mul(0.16);
  const leftCoveOpen = bellTsl(p.z.sub(2.95).div(1.25)).mul(0.34);

  const safeBaseHalfW = float(1.78 - 0.465)
    .add(mouthOpen)
    .add(skyFlare)
    .add(amphitheaterOpen)
    .sub(deepGorgeMax);
  const relX = p.x.sub(gorgeCurveX);
  const ampT = clamp(p.z.sub(6.5).div(4.6), float(0.0), float(1.0));
  const ampSlopeZ = ampT.mul(float(1.0).sub(ampT)).mul((2.85 * 6.0) / 4.6);
  const zPos = max(float(0.0), p.z);
  const mouthDen = float(1.0).add(zPos.mul(0.65));
  const mouthSlopeZ = float(0.507).div(mouthDen.mul(mouthDen));
  const rimSlopeY = p.y.greaterThan(2.15).select(float(0.58), float(0.0));
  const zSlopeSum = ampSlopeZ.add(mouthSlopeZ);
  const envWallScale = float(0.82).div(
    sqrt(float(1.0).add(zSlopeSum.mul(zSlopeSum)).add(rimSlopeY.mul(rimSlopeY)))
  );
  const rawWall = min(
    safeBaseHalfW.sub(maxFinR).sub(relX),
    safeBaseHalfW.sub(maxFinL).add(leftCoveOpen).add(relX)
  );
  const dWallBound = rawWall.lessThan(0.0).select(rawWall.mul(0.9), rawWall.mul(envWallScale));

  const dNearBox = sdBox3Tsl(vec3(p.x, p.y.add(3.8), p.z.sub(0.55)), vec3(1.85, 2.9, 0.98));

  const yDeckEnv = evalBridgeDeckYTsl(p.z);
  const yCabEnv = evalBridgeCableYTsl(p.z);
  const xCabEnv = evalBridgeCableXTsl(p.z);
  const dBridgeBox = max(
    abs(p.x).sub(xCabEnv.add(0.2)).mul(0.88),
    max(
      abs(p.z.sub(6.08)).sub(5.36).mul(0.88),
      max(yDeckEnv.sub(0.36).sub(p.y).mul(0.84), p.y.sub(yCabEnv.add(0.24)).mul(0.88))
    )
  );

  const rawSpill = sdBox3Tsl(
    vec3(p.x.add(3.35), p.y.sub(0.36), p.z.sub(FALL_UPPER_Z)),
    vec3(1.02, 0.62, 0.78)
  );
  const dSpillEnvBox = min(rawSpill, rawSpill.mul(0.8));
  const rawTrav = sdBox3Tsl(
    vec3(p.x.add(2.42), p.y.add(2.62), p.z.sub(WEST_POOL_Z)),
    vec3(1.24, 0.96, 1.06)
  );
  const dTravEnvBox = min(rawTrav, rawTrav.mul(0.8));
  const rawArch = sdBox3Tsl(
    vec3(p.x, p.y.sub(ARCH_BOUND_CENTER_Y), p.z.sub(WEST_ARCH_Z)),
    vec3(3.7, ARCH_BOUND_HALF_Y + 0.08, 1.15)
  );
  const dArchBox = min(rawArch, rawArch.mul(0.82));
  const dFarZoneBox = max(
    abs(p.x).sub(8.8),
    max(
      max(float(-6.9).sub(p.y), p.y.sub(4.2).mul(0.41)),
      abs(p.z.sub(13.45)).sub(2.55).mul(0.8)
    )
  );

  return min(
    min(dGorgeWater, dRiverBouldersBox),
    min(
      min(dWallBound, dNearBox),
      min(min(dBridgeBox, min(dSpillEnvBox, dTravEnvBox)), min(dArchBox, dFarZoneBox))
    )
  );
}).setLayout({
  name: 'westCanyonEnvelopeSdf',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/**
 * Lean scalar primary-march SDF `(p, swayAmp) => float` for the Stage-2 raymarch loop & detail normals.
 * Outlined WGSL `fn` tracking only scalar `dBest` / `dSandstone` / `dOther` registers (zero dead material
 * `vec4` registers in the hot loop) with 1:1 geometric parity to `evalWestCanyonSdfCpu`.
 */
const westCanyonSdf = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);

  const dSandstone = evalCanyonWallsAndGrottoTsl(p).toVar();
  const dOther = p.y.sub(WEST_GORGE_WATER_Y).toVar();
  const dBest = min(dOther, dSandstone).toVar();

  // Zone 2: Foreground landing, stone piers, capstans + helical coils & near back-stay rope
  If(max(p.z.sub(1.55), p.y.add(0.45)).mul(0.9).lessThan(dBest.add(0.04)), () => {
    const landStone = evalNearLandingStoneTsl(p);
    dSandstone.assign(min(dSandstone, landStone.x));
    dOther.assign(min(dOther, landStone.y));
    const capHw = evalCapstanHardwareTsl(p, min(dOther, dSandstone));
    dOther.assign(min(dOther, min(capHw.x, min(capHw.y, capHw.z))));
    dBest.assign(min(dOther, dSandstone));
  });

  // Zone 3: Pure-scalar catenary cedar, 3-strand rope & iron bridge (coarse 4-op pre-guard skips parabolas!)
  const dBridgeQuick = max(
    abs(p.x).sub(1.1),
    max(abs(p.z.sub(6.08)).sub(5.36), max(float(-2.55).sub(p.y), p.y.add(0.36)))
  ).mul(0.84);
  If(dBridgeQuick.lessThan(dBest.add(0.04)), () => {
    const yDeckApprox = evalBridgeDeckYTsl(p.z);
    const yCableApprox = evalBridgeCableYTsl(p.z);
    const xCableApprox = evalBridgeCableXTsl(p.z);
    const dBridgeEnv = max(
      abs(p.x).sub(xCableApprox.add(0.18)).mul(0.88),
      max(
        abs(p.z.sub(6.08)).sub(5.32).mul(0.88),
        max(yDeckApprox.sub(0.34).sub(p.y).mul(0.84), p.y.sub(yCableApprox.add(0.22)).mul(0.88))
      )
    );
    If(dBridgeEnv.lessThan(dBest.add(0.04)), () => {
      dOther.assign(min(dOther, evalBridgeSpanScalarTsl(p, swayAmp, dBest)));
      dBest.assign(min(dOther, dSandstone));
    });
  });

  // Zone 4a: Cliff-embedded rock-cut spillway channel (tightly bounded to y ∈ [-0.30, +1.52])
  const dSpillBound = max(
    p.x.add(1.8),
    max(abs(p.z.sub(FALL_UPPER_Z)).sub(0.82), max(float(-0.3).sub(p.y), p.y.sub(1.52)))
  ).mul(0.8);
  If(dSpillBound.lessThan(max(dBest, float(0.0)).add(0.05)), () => {
    const spill = evalSpillwayShelfTsl(p);
    dSandstone.assign(smaxTsl(sminTsl(dSandstone, spill.x, float(0.12)), spill.y.negate(), float(0.04)));
    dBest.assign(min(dOther, dSandstone));
  });

  // Zone 4b: Multi-tiered Pamukkale travertine terrace (tightly bounded to y ∈ [-3.60, -1.68])
  const dTravBound = max(
    p.x.add(1.18),
    max(abs(p.z.sub(WEST_POOL_Z)).sub(1.2), max(float(-3.6).sub(p.y), p.y.add(1.68)))
  ).mul(0.78);
  If(dTravBound.lessThan(max(dBest, float(0.0)).add(0.05)), () => {
    const trav = evalTravertineTerraceTsl(p);
    dSandstone.assign(max(sminTsl(dSandstone, trav.z, float(0.1)), trav.y.negate()));
    dOther.assign(min(dOther, min(trav.x, trav.w)));
    dBest.assign(min(dOther, dSandstone));
  });

  // Zone 5: Unified tapered natural sandstone arch keyed smoothly into both cliffs
  const dArchEnv = max(
    abs(p.x).sub(3.6),
    max(abs(p.y.sub(ARCH_BOUND_CENTER_Y)).sub(ARCH_BOUND_HALF_Y), abs(p.z.sub(WEST_ARCH_Z)).sub(1.08))
  );
  If(dArchEnv.lessThan(dBest.add(0.05)), () => {
    dSandstone.assign(sminTsl(dSandstone, evalNaturalArchTsl(p), float(0.22)));
    dBest.assign(min(dOther, dSandstone));
  });

  // Zone 6: Towering cliff-carved Petra sanctuary, grounded promontory, far back-stay rope & twin braziers
  If(float(10.55).sub(p.z).lessThan(dBest.add(0.05)), () => {
    const promStone = evalFarPromontoryStoneTsl(p);
    const cliff = evalRearCliffAndDoorVoidTsl(p);
    dSandstone.assign(min(dSandstone, min(promStone.x, min(cliff.x, cliff.z))));
    dOther.assign(min(dOther, promStone.y));
    dBest.assign(min(dOther, dSandstone));

    const dFarHwBound = max(
      abs(p.x).sub(1.28),
      max(abs(p.y.add(1.35)).sub(0.55), abs(p.z.sub(11.65)).sub(0.7))
    ).mul(0.94);
    If(dFarHwBound.lessThan(dBest.add(0.04)), () => {
      const farHw = evalFarHardwareTsl(p);
      dOther.assign(min(dOther, min(farHw.x, min(farHw.y, farHw.z))));
      dBest.assign(min(dOther, dSandstone));
    });

    const dTempleBound = max(
      abs(p.x).sub(2.15),
      max(abs(p.y.add(0.52)).sub(1.25), abs(p.z.sub(13.36)).sub(0.72))
    ).mul(0.78);
    If(dTempleBound.lessThan(dBest.add(0.04)), () => {
      const temple = evalPetraTempleAndBraziersTsl(p, cliff.y);
      dOther.assign(min(dOther, min(temple.x, min(temple.y, temple.z))));
      dBest.assign(min(dOther, dSandstone));
    });
  });

  // Zone 7: Submerged & emergent gorge river boulders
  If(p.y.add(5.85).lessThan(dBest.add(0.05)), () => {
    dSandstone.assign(min(dSandstone, evalRiverBouldersTsl(p)));
    dBest.assign(min(dOther, dSandstone));
  });

  return dBest;
}).setLayout({
  name: 'westCanyonSdf',
  type: 'float',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
  ],
});

/**
 * Dedicated 4-way bridge & capstan hardware classifier `(p, swayAmp) => vec4(dTimber, dIron, dRope, dBronze)`
 * evaluated ONCE on bridge, capstan, or far-anchor hits for clean separation of cedar planks, charcoal iron,
 * 3-strand braided hemp rope (hawsers, mid-ropes, capstan coils, near & far back-stays), and antique bronze.
 */
const westCanyonBridgeParts = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);
  const absX = abs(p.x);

  const dTimber = float(1e4).toVar();
  const dIron = float(1e4).toVar();
  const dRope = float(1e4).toVar();
  const dBronze = float(1e4).toVar();

  // 1. Near foreground capstans, coiled drum rope windings, near back-stay rope & near sill iron
  If(
    p.z
      .lessThan(1.55)
      .and(absX.lessThan(1.48))
      .and(p.y.greaterThan(-2.05))
      .and(p.y.lessThan(-0.42)),
    () => {
      const capHw = evalCapstanHardwareTsl(p, float(0.16));
      dIron.assign(min(dIron, capHw.x));
      dRope.assign(min(dRope, capHw.y));
      dBronze.assign(min(dBronze, capHw.z));
    }
  );

  // 2. Main catenary bridge span (planks, stringers, stanchions, hangers, main/mid ropes, bronze collars/bolts)
  const yDeckApprox = evalBridgeDeckYTsl(p.z);
  const yCableApprox = evalBridgeCableYTsl(p.z);
  const xCableApprox = evalBridgeCableXTsl(p.z);
  const dBridgeEnv = max(
    absX.sub(xCableApprox.add(0.18)).mul(0.88),
    max(
      abs(p.z.sub(6.08)).sub(5.32).mul(0.88),
      max(yDeckApprox.sub(0.34).sub(p.y).mul(0.84), p.y.sub(yCableApprox.add(0.22)).mul(0.88))
    )
  );
  If(dBridgeEnv.lessThan(0.16), () => {
    const br = evalBridgeSpanPartsTsl(p, swayAmp, float(0.16));
    dTimber.assign(min(dTimber, br.x));
    dIron.assign(min(dIron, br.y));
    dRope.assign(min(dRope, br.z));
    dBronze.assign(min(dBronze, br.w));
  });

  // 3. Far back-stay rope, far sill iron, far cliff anchor rings & far bronze anchor collars/turnbuckle sleeves
  If(
    p.z
      .greaterThan(10.8)
      .and(p.z.lessThan(12.45))
      .and(absX.lessThan(1.38))
      .and(p.y.greaterThan(-2.05))
      .and(p.y.lessThan(-0.72)),
    () => {
      const farHw = evalFarHardwareTsl(p);
      dIron.assign(min(dIron, farHw.x));
      dRope.assign(min(dRope, farHw.y));
      dBronze.assign(min(dBronze, farHw.z));
    }
  );

  return vec4(dTimber, dIron, dRope, dBronze);
}).setLayout({
  name: 'westCanyonBridgeParts',
  type: 'vec4',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
  ],
});

/**
 * Primary surface distance pack `(p, swayAmp) => vec4(dTotal, dTimber, dIron, dLimestone)`
 * evaluated ONCE at `pHit`. Delegates all bridge/capstan/far-anchor hardware classification to
 * `westCanyonBridgeParts` (zero duplicated bridge AST!) while safely grouping iron + rope + bronze
 * into `dIron` for backwards compatibility with callers not reading `westCanyonBridgeParts`.
 */
const westCanyonParts = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);
  const absX = abs(p.x);

  const dWater = p.y.sub(WEST_GORGE_WATER_Y).toVar();
  const dSandstone = evalCanyonWallsAndGrottoTsl(p).toVar();
  const dLimestone = float(1e4).toVar();
  const dTimber = float(1e4).toVar();
  const dIron = float(1e4).toVar();
  const dExtra = float(1e4).toVar(); // tracks sanctuary braziers so dTotal === westCanyonSdf at pHit!
  const dBest = min(dWater, dSandstone).toVar();

  // Foreground landing stone only (hardware handled once via westCanyonBridgeParts below!)
  If(max(p.z.sub(1.55), p.y.add(0.45)).mul(0.9).lessThan(min(dBest, float(0.14)).add(0.04)), () => {
    const landStone = evalNearLandingStoneTsl(p);
    dSandstone.assign(min(dSandstone, landStone.x));
    dLimestone.assign(min(dLimestone, landStone.y));
    dBest.assign(min(dBest, min(dSandstone, dLimestone)));
  });

  // Single unified bridge + capstan + far-anchor hardware evaluation via outlined westCanyonBridgeParts
  const yDeckApprox = evalBridgeDeckYTsl(p.z);
  const yCableApprox = evalBridgeCableYTsl(p.z);
  const xCableApprox = evalBridgeCableXTsl(p.z);
  const dBridgeEnv = max(
    absX.sub(xCableApprox.add(0.18)).mul(0.88),
    max(
      abs(p.z.sub(6.08)).sub(5.32).mul(0.88),
      max(yDeckApprox.sub(0.34).sub(p.y).mul(0.84), p.y.sub(yCableApprox.add(0.22)).mul(0.88))
    )
  );
  const inNearHw = p.z
    .lessThan(1.55)
    .and(absX.lessThan(1.48))
    .and(p.y.greaterThan(-2.05))
    .and(p.y.lessThan(-0.42));
  const inFarHw = p.z
    .greaterThan(10.8)
    .and(p.z.lessThan(12.45))
    .and(absX.lessThan(1.38))
    .and(p.y.greaterThan(-2.05))
    .and(p.y.lessThan(-0.72));
  If(dBridgeEnv.lessThan(min(dBest, float(0.14)).add(0.04)).or(inNearHw).or(inFarHw), () => {
    const bp = westCanyonBridgeParts(p, swayAmp);
    dTimber.assign(min(dTimber, bp.x));
    dIron.assign(min(dIron, min(bp.y, min(bp.z, bp.w))));
    dBest.assign(min(dBest, min(dTimber, dIron)));
  });

  const dSpillBound = max(
    p.x.add(1.8),
    max(abs(p.z.sub(FALL_UPPER_Z)).sub(0.82), max(float(-0.3).sub(p.y), p.y.sub(1.52)))
  ).mul(0.8);
  If(dSpillBound.lessThan(clamp(dBest, float(0.0), float(0.14)).add(0.05)), () => {
    const spill = evalSpillwayShelfTsl(p);
    dSandstone.assign(smaxTsl(sminTsl(dSandstone, spill.x, float(0.12)), spill.y.negate(), float(0.04)));
    dBest.assign(min(dBest, dSandstone));
  });

  const dTravBound = max(
    p.x.add(1.18),
    max(abs(p.z.sub(WEST_POOL_Z)).sub(1.2), max(float(-3.6).sub(p.y), p.y.add(1.68)))
  ).mul(0.78);
  If(dTravBound.lessThan(clamp(dBest, float(0.0), float(0.14)).add(0.05)), () => {
    const trav = evalTravertineTerraceTsl(p);
    dSandstone.assign(max(sminTsl(dSandstone, trav.z, float(0.1)), trav.y.negate()));
    dLimestone.assign(min(dLimestone, trav.x));
    dWater.assign(min(dWater, trav.w));
    dBest.assign(min(dWater, min(dSandstone, min(dLimestone, min(dTimber, dIron)))));
  });

  const dArchEnv = max(
    absX.sub(3.6),
    max(abs(p.y.sub(ARCH_BOUND_CENTER_Y)).sub(ARCH_BOUND_HALF_Y), abs(p.z.sub(WEST_ARCH_Z)).sub(1.08))
  );
  If(dArchEnv.lessThan(min(dBest, float(0.16)).add(0.08)), () => {
    dSandstone.assign(sminTsl(dSandstone, evalNaturalArchTsl(p), float(0.22)));
    dBest.assign(min(dBest, dSandstone));
  });

  If(float(10.55).sub(p.z).lessThan(min(dBest, float(0.14)).add(0.05)), () => {
    const promStone = evalFarPromontoryStoneTsl(p);
    const cliff = evalRearCliffAndDoorVoidTsl(p);
    dSandstone.assign(min(dSandstone, min(promStone.x, min(cliff.x, cliff.z))));
    dLimestone.assign(min(dLimestone, promStone.y));
    dBest.assign(min(dBest, min(dSandstone, dLimestone)));

    const dTempleBound = max(
      absX.sub(2.15),
      max(abs(p.y.add(0.52)).sub(1.25), abs(p.z.sub(13.36)).sub(0.72))
    ).mul(0.78);
    If(dTempleBound.lessThan(min(dBest, float(0.14)).add(0.04)), () => {
      const temple = evalPetraTempleAndBraziersTsl(p, cliff.y);
      dLimestone.assign(min(dLimestone, temple.x));
      dExtra.assign(min(dExtra, min(temple.y, temple.z)));
    });
  });

  If(p.y.add(5.85).lessThan(min(dBest, float(0.14)).add(0.05)), () => {
    dSandstone.assign(min(dSandstone, evalRiverBouldersTsl(p)));
  });

  const dTotal = min(dWater, min(dSandstone, min(dLimestone, min(dTimber, min(dIron, dExtra)))));
  return vec4(dTotal, dTimber, dIron, dLimestone);
}).setLayout({
  name: 'westCanyonParts',
  type: 'vec4',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
  ],
});

/**
 * Ultra-lean non-bridge accent classifier `(p, swayAmp) => vec4(dBronze, dTravertine, dSanctuary, dBrazier)`.
 * Evaluates ONLY travertine terrace (`dTravertine`), Petra rose-sandstone masonry (`dSanctuary`),
 * and sanctuary tripod braziers (`dBrazier` + brazier `dBronze` strictly inside `z > 12.2`).
 * Never touches bridge, capstan, landing, or far-anchor hardware (all handled once in `westCanyonBridgeParts`).
 */
const westCanyonAccents = Fn(([p_in, _swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);

  const dBronze = float(1e4).toVar();
  const dTravertine = float(1e4).toVar();
  const dSanctuary = float(1e4).toVar();
  const dBrazier = float(1e4).toVar();

  // 1. Multi-tiered Pamukkale travertine rimstone terrace (tightly bounded to y ∈ [-3.60, -1.70])
  const dTravBound = max(
    p.x.add(1.18),
    max(abs(p.z.sub(WEST_POOL_Z)).sub(1.2), max(float(-3.6).sub(p.y), p.y.add(1.7)))
  );
  If(dTravBound.lessThan(0.15), () => {
    dTravertine.assign(evalTravertineTerraceTsl(p).x);
  });

  // 2. Petra rose-sandstone sanctuary masonry & twin glowing tripod braziers (strictly z > 12.2)
  If(p.z.greaterThan(12.2), () => {
    const dTempleBound = max(
      abs(p.x).sub(2.15),
      max(abs(p.y.add(0.52)).sub(1.25), abs(p.z.sub(13.36)).sub(0.72))
    ).mul(0.78);
    If(dTempleBound.lessThan(0.15), () => {
      const dDoorwayVoid = sdBox3Tsl(vec3(p.x, p.y.add(0.98), p.z.sub(14.08)), vec3(0.36, 0.46, 0.8));
      const temple = evalPetraTempleAndBraziersTsl(p, dDoorwayVoid);
      dSanctuary.assign(temple.x);
      dBronze.assign(temple.y);
      dBrazier.assign(temple.z);
    });
  });

  return vec4(dBronze, dTravertine, dSanctuary, dBrazier);
}).setLayout({
  name: 'westCanyonAccents',
  type: 'vec4',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
  ],
});

/**
 * Ultra-lean geometrically consistent shadow, AO & water-reflection SDF `(p, swayAmp) => float`.
 * Outlined WGSL `fn` (emitted ONCE instead of inlined 9x across shadow/AO/reflection/sunbeams!).
 */
const westCanyonShadowSdf = Fn(([p_in, swayAmp_in]: [TslNode, TslNode]) => {
  const p = vec3(p_in);
  const swayAmp = float(swayAmp_in);
  const absX = abs(p.x);

  const dOut = evalCanyonWallsAndGrottoTsl(p).toVar();

  // Ultra-lean split spillway & travertine shadow silhouettes (each vertically isolated!)
  const dSpillShBound = max(
    p.x.add(1.8),
    max(abs(p.z.sub(FALL_UPPER_Z)).sub(0.82), max(float(-0.3).sub(p.y), p.y.sub(1.52)))
  ).mul(0.8);
  If(dSpillShBound.lessThan(max(dOut, float(0.0)).add(0.05)), () => {
    const corbel = invSmoothstep(-0.18, 0.54, p.y);
    const dShelfSh = sdBox3Tsl(
      vec3(p.x.sub(float(-3.41).sub(corbel.mul(0.17))), p.y.sub(0.345), p.z.sub(FALL_UPPER_Z)),
      vec3(float(0.8).sub(corbel.mul(0.17)), float(0.43), float(0.58))
    )
      .mul(0.82)
      .sub(0.03);
    const dChanSh = sdBox3Tsl(
      vec3(p.x.add(2.72), p.y.sub(FALL_UPPER_CHANNEL_FLOOR_Y + 0.4), p.z.sub(FALL_UPPER_Z)),
      vec3(0.66, 0.35, 0.12)
    ).sub(0.06);
    dOut.assign(smaxTsl(sminTsl(dOut, dShelfSh, float(0.1)), dChanSh.negate(), float(0.04)));
  });

  const dTravShBound = max(
    p.x.add(1.18),
    max(abs(p.z.sub(WEST_POOL_Z)).sub(1.2), max(float(-3.6).sub(p.y), p.y.add(1.68)))
  ).mul(0.78);
  If(dTravShBound.lessThan(max(dOut, float(0.0)).add(0.05)), () => {
    const rMain = evalBasinRadiusTsl(p);
    const apronTaper = invSmoothstep(-2.76, -2.14, p.y).mul(0.27);
    const dTravSh = max(
      rMain.sub(float(WEST_POOL_OUTER_R - 0.055).sub(apronTaper)).mul(0.82),
      max(float(-2.74).sub(p.y), p.y.sub(WEST_POOL_WATER_Y + 0.01))
    );
    const dBowlSh = max(
      rMain.sub(WEST_POOL_INNER_R + 0.015).mul(0.94),
      max(float(WEST_POOL_WATER_Y - 0.48).sub(p.y), p.y.sub(WEST_POOL_WATER_Y + 0.3))
    );
    dOut.assign(min(dOut, max(dTravSh, dBowlSh.negate())));
  });

  // Lean inner-shrunk natural rock arch silhouette (skips trig strata & taperTop!)
  const dArchEnv = max(
    absX.sub(3.6),
    max(abs(p.y.sub(ARCH_BOUND_CENTER_Y)).sub(ARCH_BOUND_HALF_Y), abs(p.z.sub(WEST_ARCH_Z)).sub(1.08))
  );
  If(dArchEnv.lessThan(dOut.add(0.05)), () => {
    const dxArch = p.x.sub(WEST_ARCH_APEX_X);
    const spineY = evalArchSpineYTsl(p.x);
    const tiltFade = invSmoothstep(1.9, 2.4, absX);
    const spineSlope = tiltFade.mul(WEST_ARCH_TILT_X).sub(dxArch.mul(2.0 * WEST_ARCH_CURV));
    const archCos = float(1.0).div(sqrt(float(1.0).add(spineSlope.mul(spineSlope))));
    const az = p.z.sub(WEST_ARCH_Z).sub(sin(p.x.mul(0.75)).mul(0.08)).sub(cos(p.x.mul(1.4)).mul(0.05));
    const haunch = smoothstep(float(0.45), float(2.55), abs(dxArch));
    const dArchSh = sdBox3Tsl(
      vec3(p.x, p.y.sub(spineY).mul(archCos), az),
      vec3(float(3.25), float(0.31).add(haunch.mul(0.21)), float(0.27).add(haunch.mul(0.26)))
    )
      .mul(0.84)
      .sub(0.035);
    dOut.assign(sminTsl(dOut, dArchSh, float(0.2)));
  });

  // Macro bridge deck & landing shadow caster only (no thin 3.6 cm stanchion posts stalling Loop(10) cliff shadows!)
  If(
    absX
      .lessThan(1.35)
      .and(p.z.lessThan(11.35))
      .and(p.y.lessThan(-1.48))
      .and(p.y.greaterThan(-2.65)),
    () => {
      const sSpan = clamp(p.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
      const bx = abs(p.x.sub(sin(sSpan.mul(Math.PI)).mul(swayAmp)));
      const yDeck = evalBridgeDeckYTsl(p.z);
      const xDeck = evalBridgeDeckHalfWTsl(p.z);
      const dDeck = sdBox3Tsl(
        vec3(bx, p.y.sub(yDeck), p.z.sub(6.08)),
        vec3(xDeck.sub(0.015), float(0.018), float(4.95))
      );
      const dLanding = sdBox3Tsl(vec3(p.x, p.y.add(1.865), p.z.sub(0.56)), vec3(1.62, 0.08, 0.54));
      dOut.assign(min(dOut, min(dDeck, dLanding)));
    }
  );

  // Lean far promontory monolith & exact carved V-slot rear cliff silhouette
  If(float(10.55).sub(p.z).lessThan(dOut.add(0.05)), () => {
    const promHalfW = float(1.14).add(smoothstep(float(11.05), float(13.25), p.z).mul(0.8));
    const dPromSh = sdBox3Tsl(
      vec3(p.x, p.y.add(4.25), p.z.sub(12.6)),
      vec3(promHalfW, float(2.58), float(1.42))
    )
      .mul(0.84)
      .sub(0.02);
    const cliff = evalRearCliffAndDoorVoidTsl(p);
    dOut.assign(min(dOut, min(dPromSh, min(cliff.x, cliff.z))));

    If(
      p.z
        .greaterThan(12.75)
        .and(p.z.lessThan(14.05))
        .and(absX.lessThan(1.9))
        .and(p.y.greaterThan(-1.65))
        .and(p.y.lessThan(0.45)),
      () => {
        const dCornice = sdBox3Tsl(vec3(p.x, p.y.add(0.102), p.z.sub(13.32)), vec3(1.78, 0.03, 0.2));
        const dWall = max(
          sdBox3Tsl(vec3(p.x, p.y.add(0.81), p.z.sub(13.58)), vec3(1.68, 0.58, 0.1)),
          cliff.y.negate()
        );
        dOut.assign(min(dOut, min(dCornice, dWall)));
      }
    );
  });

  return dOut;
}).setLayout({
  name: 'westCanyonShadowSdf',
  type: 'float',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
  ],
});

/**
 * Lean rock-only normal tap evaluator for `westCanyonNormal` outside architectural detail zones.
 * Mathematically identical to `westCanyonSdf` whenever `inDetail === false` (~3-5× faster on ~70% of pixels!).
 */
const evalCanyonRockNormalSdfTsl = Fn(
  ([p_in, needArch_in, needFar_in, needRiver_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const p = vec3(p_in);
    const dSandstone = evalCanyonWallsAndGrottoTsl(p).toVar();
    const dOut = min(p.y.sub(WEST_GORGE_WATER_Y), dSandstone).toVar();

    If(float(needArch_in).greaterThan(0.5), () => {
      dSandstone.assign(sminTsl(dSandstone, evalNaturalArchTsl(p), float(0.22)));
      dOut.assign(min(dOut, dSandstone));
    });
    If(float(needFar_in).greaterThan(0.5), () => {
      const promStone = evalFarPromontoryStoneTsl(p);
      const cliff = evalRearCliffAndDoorVoidTsl(p);
      dSandstone.assign(min(dSandstone, min(promStone.x, min(cliff.x, cliff.z))));
      dOut.assign(min(dOut, min(dSandstone, promStone.y)));
      const dFarHwBound = max(
        abs(p.x).sub(1.28),
        max(abs(p.y.add(1.35)).sub(0.55), abs(p.z.sub(11.65)).sub(0.7))
      ).mul(0.94);
      If(dFarHwBound.lessThan(dOut.add(0.04)), () => {
        const farHw = evalFarHardwareTsl(p);
        dOut.assign(min(dOut, min(farHw.x, min(farHw.y, farHw.z))));
      });
    });
    If(float(needRiver_in).greaterThan(0.5), () => {
      dOut.assign(min(dOut, evalRiverBouldersTsl(p)));
    });

    return dOut;
  }
).setLayout({
  name: 'westRockNormalSdf',
  type: 'float',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'needArch', type: 'float' },
    { name: 'needFar', type: 'float' },
    { name: 'needRiver', type: 'float' },
  ],
});

/**
 * Zone-Fast 3-tap forward-difference surface normal reusing already-evaluated `dCenter`.
 * Outside architectural detail boxes (landing/capstans, bridge, spillway, travertine, Petra temple),
 * routes all 3 taps through lean `evalCanyonRockNormalSdfTsl` for 3-5× cheaper normals with ZERO seams!
 */
const westCanyonNormal = Fn(
  ([p_in, swayAmp_in, dCenter_in, eps_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const p = vec3(p_in);
    const dc = float(dCenter_in);
    const e = float(eps_in);
    const absX = abs(p.x);

    const dBridgeQuick = max(
      absX.sub(1.1),
      max(abs(p.z.sub(6.08)).sub(5.36), max(float(-2.55).sub(p.y), p.y.add(0.36)))
    ).mul(0.84);
    const inBridge = float(0.0).toVar();
    If(dBridgeQuick.lessThan(0.08), () => {
      const yDeckApprox = evalBridgeDeckYTsl(p.z);
      const yCableApprox = evalBridgeCableYTsl(p.z);
      const xCableApprox = evalBridgeCableXTsl(p.z);
      const dBridgeEnv = max(
        absX.sub(xCableApprox.add(0.18)).mul(0.88),
        max(
          abs(p.z.sub(6.08)).sub(5.32).mul(0.88),
          max(yDeckApprox.sub(0.34).sub(p.y).mul(0.84), p.y.sub(yCableApprox.add(0.22)).mul(0.88))
        )
      );
      inBridge.assign(dBridgeEnv.lessThan(0.08).select(float(1.0), float(0.0)));
    });
    const dSpillBound = max(
      p.x.add(1.8),
      max(abs(p.z.sub(FALL_UPPER_Z)).sub(0.82), max(float(-0.3).sub(p.y), p.y.sub(1.52)))
    ).mul(0.8);
    const dTravBound = max(
      p.x.add(1.18),
      max(abs(p.z.sub(WEST_POOL_Z)).sub(1.2), max(float(-3.6).sub(p.y), p.y.add(1.68)))
    ).mul(0.78);

    const inLanding = p.z.lessThan(1.65).and(p.y.lessThan(-0.35));
    const inSpill = dSpillBound.lessThan(0.16);
    const inTrav = dTravBound.lessThan(0.14);
    const inTemple = p.z
      .greaterThan(12.5)
      .and(absX.lessThan(2.25))
      .and(p.y.greaterThan(-1.85))
      .and(p.y.lessThan(0.85));
    const inDetail = inLanding.or(inBridge.greaterThan(0.5)).or(inSpill).or(inTrav).or(inTemple);

    const dx = float(0.0).toVar();
    const dy = float(0.0).toVar();
    const dz = float(0.0).toVar();

    If(inDetail, () => {
      dx.assign(westCanyonSdf(p.add(vec3(e, 0.0, 0.0)), swayAmp_in).sub(dc));
      dy.assign(westCanyonSdf(p.add(vec3(0.0, e, 0.0)), swayAmp_in).sub(dc));
      dz.assign(westCanyonSdf(p.add(vec3(0.0, 0.0, e)), swayAmp_in).sub(dc));
    }).Else(() => {
      const dArchEnv = max(
        absX.sub(3.6),
        max(abs(p.y.sub(ARCH_BOUND_CENTER_Y)).sub(ARCH_BOUND_HALF_Y), abs(p.z.sub(WEST_ARCH_Z)).sub(1.08))
      );
      const needArch = dArchEnv.lessThan(0.26).select(float(1.0), float(0.0));
      const needFar = p.z.greaterThan(10.4).select(float(1.0), float(0.0));
      const needRiver = p.y.lessThan(-5.7).select(float(1.0), float(0.0));
      dx.assign(evalCanyonRockNormalSdfTsl(p.add(vec3(e, 0.0, 0.0)), needArch, needFar, needRiver).sub(dc));
      dy.assign(evalCanyonRockNormalSdfTsl(p.add(vec3(0.0, e, 0.0)), needArch, needFar, needRiver).sub(dc));
      dz.assign(evalCanyonRockNormalSdfTsl(p.add(vec3(0.0, 0.0, e)), needArch, needFar, needRiver).sub(dc));
    });

    return normalize(vec3(dx, dy, dz));
  }
).setLayout({
  name: 'westCanyonNormal',
  type: 'vec3',
  inputs: [
    { name: 'p', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
    { name: 'dCenter', type: 'float' },
    { name: 'eps', type: 'float' },
  ],
});

/** Exact water surface distance & upper-basin flag `(p) => vec2(dWaterTotal, isUpperBasin)`. */
const evalWestWaterSdfTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const dGorgeWater = p.y.sub(WEST_GORGE_WATER_Y);
  const rMain = evalBasinRadiusTsl(p);
  const dCatchWater = max(
    p.y.sub(WEST_POOL_WATER_Y),
    rMain.sub(WEST_POOL_INNER_R + 0.035).mul(0.94)
  );
  const dWaterTotal = min(dGorgeWater, dCatchWater);
  const isUpperBasin = p.y.greaterThan(-4.0).select(float(1.0), float(0.0));
  return vec2(dWaterTotal, isUpperBasin);
}).setLayout({
  name: 'westWaterSdf',
  type: 'vec2',
  inputs: [{ name: 'p', type: 'vec3' }],
});

/** Frozen GPU TSL SDF contract exported for `westCanyon.ts` and `westCanyonMaterials.ts`. */
export const WEST_CANYON_SDF: WestCanyonSdfApi = {
  westCanyonEnvelopeSdf,
  westCanyonSdf,
  westCanyonShadowSdf,
  westCanyonParts,
  westCanyonBridgeParts,
  westCanyonAccents,
  westCanyonNormal,
  evalWestWaterSdfTsl,
  evalWestBasinRadiusTsl: evalBasinRadiusTsl,
  evalWestCanyonWallHalfWTsl,
};
