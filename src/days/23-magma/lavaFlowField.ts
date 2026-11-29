/**
 * Day 23 - Magma: Continuous Wrap-Around 2D Viscoplastic Bingham-Fluid Lava Mantle
 *
 * Simulates cohesive, heavy, squishy volcanic basaltic magma (pahoehoe) flowing
 * seamlessly across ONE unified continuous 2D manifold wrapping:
 *   Back Rock Face (-Z, bottom -> top)
 *   -> Back Rounded Cliff Rim
 *   -> Top Basalt Crest (-Z -> +Z)
 *   -> Front Rounded Cliff Rim
 *   -> Front Rock Face (+Z, top -> bottom)
 *
 * Key volcanic physics modeled with strictly zero per-frame heap allocations:
 *  - Arrhenian temperature-dependent viscosity: eta(T) = exp(4.8 * (1 - T_eff))
 *  - Bingham yield-stress crust arrest: chilled skin locks steep rounded 1.5-3.5 cm
 *    bulbous flow snouts & dark levees while insulated hotter core continues creeping
 *    and inflating behind the crust until pressure breaks out fresh incandescent toes.
 *  - Spatially coherent viscoplastic skin advection: lateral crust coupling prevents
 *    unphysical vertical shear stripes, bowing transverse pahoehoe ropes gently forward
 *    into authentic U-shaped convex-downstream festoons.
 *  - Two-layer thermal cooling: exposed outer skin (T_crust) chills via T^4 radiative +
 *    convective air loss through cherry-crimson & dark garnet into a satin silvery-pewter
 *    basaltic glass pellicle and charcoal obsidian, while insulated core (T_core) retains
 *    deep incandescent heat ready to re-crack under hydraulic surges.
 */

export const LAVA_NU = 108;
export const LAVA_BACK_ROWS = 30; // s = 0..29 (bottom -> top on -Z face)
export const LAVA_RIM_ROWS = 4; // 4 smooth rounded corner rows at each cliff lip
export const LAVA_TOP_ROWS = 44; // s = 34..77 (-Z -> +Z across top basalt crest)
export const LAVA_FRONT_ROWS = 30; // s = 82..111 (top -> bottom on +Z face)
export const LAVA_NS =
  LAVA_BACK_ROWS + LAVA_RIM_ROWS + LAVA_TOP_ROWS + LAVA_RIM_ROWS + LAVA_FRONT_ROWS; // 112 rows
export const LAVA_CELL_COUNT = LAVA_NU * LAVA_NS; // 12,096 cells

export const BACK_END_ROW = LAVA_BACK_ROWS - 1; // 29
export const TOP_START_ROW = LAVA_BACK_ROWS + LAVA_RIM_ROWS; // 34
export const TOP_END_ROW = TOP_START_ROW + LAVA_TOP_ROWS - 1; // 77
export const FRONT_START_ROW = TOP_END_ROW + LAVA_RIM_ROWS + 1; // 82
export const FRONT_END_ROW = LAVA_NS - 1; // 111

/** Manifold coordinate bounds inside the rock core */
export const LAVA_HALF_W = 0.775;
export const LAVA_HALF_D = 0.550;
export const LAVA_FACE_MIN_Y = -0.185;
export const LAVA_FACE_MAX_Y = 0.636;
export const MAX_LAVA_THICKNESS = 0.086;

export interface LavaManifoldSample {
  zone: 'back' | 'back-rim' | 'top' | 'front-rim' | 'front';
  restX: number;
  restY: number;
  restZ: number;
  /** Outward rest surface normal */
  nx: number;
  ny: number;
  nz: number;
  /** Downhill gravity component along +s row direction */
  gravS: number;
}

export interface LavaInjectionParams {
  chamberPressure: number;
  pressureSurge: number;
  compressionRate: number; // positive = squeezing clamps INWARD!
  sillFraction: number;
  simTimeSec: number;
  dikeHeights: readonly [number, number, number];
  dikeApertures: readonly [number, number, number];
  dikeTemps: readonly [number, number, number];
  dikeBreached: readonly [boolean, boolean, boolean];
  sillHalfWidths: readonly [number, number];
  sillThicknesses: readonly [number, number];
  sillTemps: readonly [number, number];
  evalColumnSeamX: (seamIdx: number, y: number, z: number) => number;
  evalBeddingPlaneY: (tierBoundaryIdx: number, x: number, z: number) => number;
  /** Evaluates live vertical rock surface dome offset dy(x, z) at top crest */
  evalCrestRockY: (x: number, z: number) => number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const span = edge1 - edge0;
  if (Math.abs(span) < 1e-6) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / span, 0, 1);
  return t * t * (3 - 2 * t);
}

function hash2D(ix: number, iy: number): number {
  const s = Math.sin(ix * 127.1 + iy * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function smoothNoise2D(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2D(ix, iy);
  const b = hash2D(ix + 1, iy);
  const c = hash2D(ix, iy + 1);
  const d = hash2D(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

/**
 * Evaluates the canonical rest geometry coordinate & outward normal for grid cell (u, s)
 * on the seamless wrap-around Back -> Back-Rim -> Top Crest -> Front-Rim -> Front manifold.
 */
export function evalManifoldRestCoord(
  u: number,
  s: number,
  out: LavaManifoldSample
): LavaManifoldSample {
  const uNorm = u / (LAVA_NU - 1); // [0, 1]
  const x = (uNorm * 2 - 1) * LAVA_HALF_W;
  const rimR = 0.022;
  const topY = LAVA_FACE_MAX_Y + 0.014; // ~0.650

  out.restX = x;

  if (s <= BACK_END_ROW) {
    // Back face (-Z): climbs from bottom (s=0) to top (s=BACK_END_ROW)
    const frac = s / BACK_END_ROW;
    out.zone = 'back';
    out.restY = LAVA_FACE_MIN_Y + frac * (LAVA_FACE_MAX_Y - LAVA_FACE_MIN_Y);
    out.restZ = -LAVA_HALF_D;
    out.nx = 0;
    out.ny = 0;
    out.nz = -1;
    out.gravS = -1.0; // Gravity pulls toward smaller s (downward -Y)
  } else if (s < TOP_START_ROW) {
    // Back rounded cliff edge: smooth 90 deg arc from normal (0,0,-1) to (0,1,0)
    const frac = (s - BACK_END_ROW) / (LAVA_RIM_ROWS + 1);
    const angle = frac * Math.PI * 0.5;
    out.zone = 'back-rim';
    out.restY = LAVA_FACE_MAX_Y + Math.sin(angle) * rimR;
    out.restZ = -(LAVA_HALF_D - rimR) - Math.cos(angle) * rimR;
    out.nx = 0;
    out.ny = Math.sin(angle);
    out.nz = -Math.cos(angle);
    out.gravS = -Math.cos(angle);
  } else if (s <= TOP_END_ROW) {
    // Top crest (+Y): z spans from back rim to front rim
    const frac = (s - TOP_START_ROW) / (LAVA_TOP_ROWS - 1);
    out.zone = 'top';
    out.restY = topY;
    out.restZ = (frac * 2 - 1) * (LAVA_HALF_D - rimR);
    out.nx = 0;
    out.ny = 1;
    out.nz = 0;
    out.gravS = 0.0;
  } else if (s < FRONT_START_ROW) {
    // Front rounded cliff edge: smooth 90 deg arc from normal (0,1,0) to (0,0,+1)
    const frac = (s - TOP_END_ROW) / (LAVA_RIM_ROWS + 1);
    const angle = frac * Math.PI * 0.5;
    out.zone = 'front-rim';
    out.restY = LAVA_FACE_MAX_Y + Math.cos(angle) * rimR;
    out.restZ = LAVA_HALF_D - rimR + Math.sin(angle) * rimR;
    out.nx = 0;
    out.ny = Math.cos(angle);
    out.nz = Math.sin(angle);
    out.gravS = Math.sin(angle); // Gravity pulls downward over the front lip
  } else {
    // Front face (+Z): descends from top (s=FRONT_START_ROW) to bottom (s=FRONT_END_ROW)
    const frac = (s - FRONT_START_ROW) / (LAVA_FRONT_ROWS - 1);
    out.zone = 'front';
    out.restY = LAVA_FACE_MAX_Y - frac * (LAVA_FACE_MAX_Y - LAVA_FACE_MIN_Y);
    out.restZ = LAVA_HALF_D;
    out.nx = 0;
    out.ny = 0;
    out.nz = 1;
    out.gravS = 1.0; // Gravity pulls strongly toward larger s (downward -Y)
  }

  return out;
}

export class LavaFlowField {
  readonly nu = LAVA_NU;
  readonly ns = LAVA_NS;
  readonly count = LAVA_CELL_COUNT;

  /** Physical extruded magma depth per cell (meters, [0, MAX_LAVA_THICKNESS]) */
  readonly thickness = new Float32Array(LAVA_CELL_COUNT);
  /** Spatially filleted C2-smooth thickness for zero-stairstep rounded 3D lobe shorelines */
  readonly smoothThickness = new Float32Array(LAVA_CELL_COUNT);
  /** Insulated molten interior temperature [0 = 280C solid, 1 = 1180C incandescent] */
  readonly coreTemp = new Float32Array(LAVA_CELL_COUNT);
  /** Radiatively cooled outer skin temperature [0, 1] */
  readonly crustTemp = new Float32Array(LAVA_CELL_COUNT);
  /** Live mechanical skin tearing / stretching factor [0, 1] */
  readonly strainTear = new Float32Array(LAVA_CELL_COUNT);
  /** Solidified pahoehoe glass/obsidian skin thickness [0, 1] */
  readonly crustThickness = new Float32Array(LAVA_CELL_COUNT);
  /** Coherent viscoplastic skin travel phase (drives U-shaped transverse pahoehoe ropes) */
  readonly flowPhase = new Float32Array(LAVA_CELL_COUNT);
  /** Smoothed 2D tangent flow velocity (m/s) along U and S */
  readonly velU = new Float32Array(LAVA_CELL_COUNT);
  readonly velS = new Float32Array(LAVA_CELL_COUNT);
  /** Kelvin-Voigt viscoplastic elastic bulge / squish displacement (meters) */
  readonly inflateOffset = new Float32Array(LAVA_CELL_COUNT);
  readonly inflateVel = new Float32Array(LAVA_CELL_COUNT);

  /** Precomputed rest manifold tables (zero alloc per tick) */
  readonly restX = new Float32Array(LAVA_CELL_COUNT);
  readonly restY = new Float32Array(LAVA_CELL_COUNT);
  readonly restZ = new Float32Array(LAVA_CELL_COUNT);
  readonly gravS = new Float32Array(LAVA_CELL_COUNT);
  /** Static micro-topography roughness + obstacle mask (heave-follower feet & platen walls) */
  readonly microTopo = new Float32Array(LAVA_CELL_COUNT);
  readonly obstacleMask = new Float32Array(LAVA_CELL_COUNT);
  /** Precomputed horizontal ledge friction drag along bedding contacts */
  readonly ledgeCatch = new Float32Array(LAVA_CELL_COUNT);

  /** Scratch double-buffers for conservative finite-volume updates (zero GC!) */
  private readonly nextH = new Float32Array(LAVA_CELL_COUNT);
  private readonly nextCoreT = new Float32Array(LAVA_CELL_COUNT);
  private readonly nextCrustT = new Float32Array(LAVA_CELL_COUNT);
  private readonly nextPhase = new Float32Array(LAVA_CELL_COUNT);
  private readonly scratchSmooth = new Float32Array(LAVA_CELL_COUNT);
  private readonly bedElevation = new Float32Array(LAVA_CELL_COUNT);

  /** Cached summary telemetry updated every step */
  activeCellCount = 0;
  totalVolume = 0;
  avgCrustTemp = 0;
  avgCoreTemp = 0;
  quenchedFraction = 0;
  crestCoverage = 0;
  faceDripCoverage = 0;

  constructor() {
    const tmp: LavaManifoldSample = {
      zone: 'top',
      restX: 0,
      restY: 0,
      restZ: 0,
      nx: 0,
      ny: 1,
      nz: 0,
      gravS: 0,
    };

    for (let s = 0; s < LAVA_NS; s++) {
      for (let u = 0; u < LAVA_NU; u++) {
        const idx = s * LAVA_NU + u;
        evalManifoldRestCoord(u, s, tmp);
        this.restX[idx] = tmp.restX;
        this.restY[idx] = tmp.restY;
        this.restZ[idx] = tmp.restZ;
        this.gravS[idx] = tmp.gravS;

        // Multi-scale irregular basalt micro-topography so descending lava tongues naturally meander,
        // bulge into bulbous teardrop snouts, and split into asymmetric pahoehoe toes (never flat ribbons!)
        const isFace = s <= BACK_END_ROW || s >= FRONT_START_ROW;
        const n1 = smoothNoise2D(tmp.restX * 4.8 + 3.1, s * 0.22 + 1.7) - 0.5;
        const n2 = smoothNoise2D(tmp.restX * 11.2 + 9.3, s * 0.48 + 5.2) - 0.5;
        const n3 = smoothNoise2D(tmp.restX * 2.5 + 6.1, s * 0.13 + 2.8) - 0.5;
        let topo = isFace
          ? n3 * 0.032 + n1 * 0.022 + n2 * 0.009
          : n1 * 0.020 + n2 * 0.008;

        // Clear generous dry-basalt collar around both brass overburden heave-follower feet (x=±0.25, z=+0.28)
        // so viscous lava physically parts and flows around the brass feet rather than burying them!
        let obs = 0;
        if (s >= TOP_START_ROW - 2 && s <= TOP_END_ROW + 2) {
          const dLeftFoot = Math.hypot(tmp.restX + 0.25, tmp.restZ - 0.28);
          const dRightFoot = Math.hypot(tmp.restX - 0.25, tmp.restZ - 0.28);
          const minD = Math.min(dLeftFoot, dRightFoot);
          if (minD < 0.125) {
            topo += smoothstep(0.125, 0.055, minD) * 0.028;
          }
          if (minD < 0.092) {
            obs = smoothstep(0.092, 0.054, minD);
          }
        }
        this.microTopo[idx] = topo;

        // Soft containment inside outer platen margins so lava piles cleanly inside steel jaws
        if (u <= 1 || u >= LAVA_NU - 2) {
          obs = 1.0;
        }
        this.obstacleMask[idx] = obs;

        // Bedding-plane micro-ledges on front/back faces (y ~ 0.07 & y ~ 0.36) slow downward tongues
        // so viscous lava naturally plumps into bulbous overhanging pahoehoe brow-lips on strata shelves!
        let catchFactor = 0;
        if (s <= BACK_END_ROW || s >= FRONT_START_ROW) {
          const dBed0 = Math.abs(tmp.restY - 0.07);
          const dBed1 = Math.abs(tmp.restY - 0.36);
          catchFactor =
            Math.exp(-(dBed0 * dBed0) / 0.0020) * 0.56 + Math.exp(-(dBed1 * dBed1) / 0.0020) * 0.56;
        }
        this.ledgeCatch[idx] = catchFactor;
      }
    }
  }

  /**
   * Clears or rapidly quenches the entire extruded lava mantle.
   * When `clearAll === false`, solidifies existing lava tongues in place toward dark obsidian!
   */
  quench(clearAll = false): void {
    for (let i = 0; i < LAVA_CELL_COUNT; i++) {
      if (clearAll) {
        this.thickness[i] = 0;
        this.smoothThickness[i] = 0;
        this.coreTemp[i] = 0;
        this.crustTemp[i] = 0;
        this.strainTear[i] = 0;
        this.crustThickness[i] = 0;
        this.flowPhase[i] = 0;
        this.velU[i] = 0;
        this.velS[i] = 0;
        this.inflateOffset[i] = 0;
        this.inflateVel[i] = 0;
      } else if (this.thickness[i] > 0.0005) {
        this.crustTemp[i] = Math.min(this.crustTemp[i], 0.070);
        this.coreTemp[i] = Math.min(this.coreTemp[i], 0.22);
        this.strainTear[i] *= 0.10;
        this.crustThickness[i] = Math.max(this.crustThickness[i], 0.90);
        this.velU[i] *= 0.08;
        this.velS[i] *= 0.08;
        this.inflateVel[i] *= 0.12;
      }
    }
    this.updateSmoothFields();
    this.recomputeMetrics();
  }

  /**
   * Fractures cooled / solidified obsidian crust open with blazing incandescent re-cracks
   * when fresh hydraulic cauldron pressure or inward clamp squeeze surges underneath.
   */
  reCrackCooledCrust(intensity: number): void {
    const drive = clamp(intensity, 0, 1.2);
    if (drive < 0.02) return;

    for (let i = 0; i < LAVA_CELL_COUNT; i++) {
      const h = this.thickness[i];
      if (h < 0.0022) continue;

      const skin = this.crustThickness[i];
      if (skin < 0.16 && this.crustTemp[i] > 0.55) continue;

      const thickWeight = smoothstep(0.0025, 0.026, h);
      const crackBoost = drive * (0.36 + 0.64 * thickWeight);

      this.strainTear[i] = clamp(this.strainTear[i] + crackBoost * 0.68, 0, 1);
      this.coreTemp[i] = clamp(this.coreTemp[i] + crackBoost * 0.48, 0, 0.96);
      this.crustTemp[i] = clamp(this.crustTemp[i] + crackBoost * 0.16, 0, 0.74);
      this.crustThickness[i] = clamp(this.crustThickness[i] - crackBoost * 0.22, 0.12, 1);
      this.inflateVel[i] = clamp(this.inflateVel[i] + crackBoost * 0.095, -0.22, 0.26);
    }
  }

  /**
   * Applies a direct tactile viscoplastic squish / poke impulse at a world point on the rock core.
   * Soft hot lava (T_core > 0.25) visibly indents under the pointer, pushes a plump volume-conserving
   * rim bulge around it, and tears its cooling silvery skin to reveal glowing amber beneath!
   */
  applySquishPoke(
    worldX: number,
    worldY: number,
    worldZ: number,
    strength: number,
    radius = 0.18
  ): void {
    const r2Max = radius * radius;
    const invR2 = 1 / Math.max(1e-5, r2Max);

    for (let i = 0; i < LAVA_CELL_COUNT; i++) {
      const h = this.thickness[i];
      if (h < 0.0022) continue;

      const dx = this.restX[i] - worldX;
      const dy = this.restY[i] - worldY;
      const dz = this.restZ[i] - worldZ;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > r2Max) continue;

      const softness = smoothstep(0.18, 0.70, this.coreTemp[i]) * (1 - 0.65 * this.crustThickness[i]);
      if (softness < 0.02) continue;

      const rNorm = Math.sqrt(d2 * invR2);
      const centerDip = Math.exp(-rNorm * rNorm * 6.0);
      const collarBulge = Math.exp(-Math.pow((rNorm - 0.62) / 0.27, 2)) * 0.64;
      const impulse = (collarBulge - centerDip) * strength * softness * 1.25;

      this.inflateVel[i] = clamp(this.inflateVel[i] + impulse, -0.25, 0.28);

      const stretchZone = Math.exp(-Math.pow((rNorm - 0.44) / 0.32, 2));
      const tearBoost = stretchZone * Math.abs(strength) * softness * 0.62;
      this.strainTear[i] = clamp(this.strainTear[i] + tearBoost, 0, 1);
      this.crustTemp[i] = clamp(
        this.crustTemp[i] + tearBoost * Math.max(0, this.coreTemp[i] - this.crustTemp[i]) * 0.46,
        0,
        1
      );
    }
  }

  /**
   * Advances the continuous viscoplastic lava mantle by `dt` seconds.
   */
  step(dt: number, params: LavaInjectionParams): void {
    const {
      chamberPressure: P,
      pressureSurge,
      compressionRate,
      sillFraction,
      simTimeSec,
      dikeHeights,
      dikeApertures,
      dikeTemps,
      dikeBreached,
      sillHalfWidths,
      sillThicknesses,
      sillTemps,
      evalColumnSeamX,
      evalBeddingPlaneY,
      evalCrestRockY,
    } = params;

    // -----------------------------------------------------------------------
    // 1. Sample Live Rock Dome Elevation on Top Crest & Inject Vent Magma Flux
    // -----------------------------------------------------------------------
    for (let s = TOP_START_ROW - LAVA_RIM_ROWS; s <= TOP_END_ROW + LAVA_RIM_ROWS; s++) {
      for (let u = 0; u < LAVA_NU; u++) {
        const idx = s * LAVA_NU + u;
        this.bedElevation[idx] = evalCrestRockY(this.restX[idx], this.restZ[idx]) + this.microTopo[idx];
      }
    }

    const clampSqueezeDrive = clamp(compressionRate * 1.15, 0, 1.35);
    const extensionalWeight = clamp(1.0 - smoothstep(0.32, 0.76, sillFraction), 0, 1);

    // 1A. Vertical Dike Crest Spillovers (Hero central skylight + asymmetric flank breakouts)
    for (let dIdx = 0; dIdx < 3; dIdx++) {
      const breached = dikeBreached[dIdx];
      const ap = dikeApertures[dIdx];
      const temp = dikeTemps[dIdx];
      const hDike = dikeHeights[dIdx];
      const colBoundaryIdx = dIdx === 0 ? 2 : dIdx === 1 ? 1 : 3;

      if (breached && P > 0.26 && temp > 0.28 && (extensionalWeight > 0.08 || clampSqueezeDrive > 0.14)) {
        const overP = clamp((P - 0.26) / 0.74, 0, 1);
        const squeezeBypass = Math.max(extensionalWeight, clampSqueezeDrive * 0.65);
        const baseFeed =
          (dIdx === 0 ? 0.088 : 0.030) *
          squeezeBypass *
          (0.35 + 0.65 * overP) *
          clamp(ap / 0.052, 0.25, 1.40) *
          (1 + clampSqueezeDrive * 1.35 + pressureSurge * 1.35);

        // Asymmetric vent Z-focal points so crest pahoehoe forms distinct bulbous lobes & drapes over the front lip
        const ventZFocus = dIdx === 0 ? 0.20 : dIdx === 1 ? -0.08 : 0.25;
        const ventZSpread = dIdx === 0 ? 0.29 : 0.18;

        for (let s = TOP_START_ROW + 1; s <= TOP_END_ROW - 1; s++) {
          const z = this.restZ[s * LAVA_NU];
          const seamX = evalColumnSeamX(colBoundaryIdx, LAVA_FACE_MAX_Y, z);
          const zBias = Math.exp(-Math.pow((z - ventZFocus) / ventZSpread, 2));
          const pulse = 0.56 + 0.44 * Math.sin(z * 6.2 - simTimeSec * 0.58 + dIdx * 2.3);
          const localRate = baseFeed * (0.14 + 0.94 * zBias) * pulse * dt;

          const uCenter = Math.round(((seamX / LAVA_HALF_W) * 0.5 + 0.5) * (LAVA_NU - 1));
          for (let du = -4; du <= 4; du++) {
            const u = uCenter + du;
            if (u <= 1 || u >= LAVA_NU - 2) continue;
            const idx = s * LAVA_NU + u;
            if (this.obstacleMask[idx] > 0.45) continue;
            const backpressure = 1 - smoothstep(0.022, 0.066, this.thickness[idx]);
            if (backpressure < 0.02) continue;
            const distX = Math.abs(this.restX[idx] - seamX);
            const w = Math.exp(-(distX * distX) / 0.0036);
            const addH = localRate * w * backpressure;
            if (addH < 1e-6) continue;
            this.injectCell(
              idx,
              addH,
              clamp(0.90 + 0.10 * P, 0.84, 0.99),
              clamp(0.62 + 0.24 * P, 0.54, 0.86),
              0.68 + pressureSurge * 0.34
            );
          }
        }
      }

      // 1B. Focused En-Echelon Bedding-Jog Breakout Mouths on Front & Back Rock Faces
      // Instead of pasting a wide vertical sheet across the whole seam (hiding the fractured rock cleft!),
      // magma oozes from compact en-echelon bedding-step pockets (y ~ 0.365 & y ~ 0.075) into bulbous
      // teardrop pahoehoe drips while leaving the jagged parted dike throat legible above & below!
      if (
        hDike > 0.30 &&
        (ap > 0.015 || clampSqueezeDrive > 0.12) &&
        temp > 0.30 &&
        P > 0.28 &&
        (extensionalWeight > 0.12 || clampSqueezeDrive > 0.14)
      ) {
        const overP = clamp((P - 0.28) / 0.72, 0, 1);
        const faceDriveWeight = Math.max(extensionalWeight, clampSqueezeDrive * 0.90);
        const faceFeedBase =
          (dIdx === 0 ? 0.044 : 0.022) *
          faceDriveWeight *
          overP *
          (0.55 + clampSqueezeDrive * 1.95 + pressureSurge * 1.25);

        const ventY0 = dIdx === 0 ? 0.37 : dIdx === 1 ? 0.09 : 0.36;
        const ventY1 = dIdx === 0 ? 0.08 : dIdx === 1 ? 0.39 : 0.06;

        for (let faceSide = 0; faceSide < 2; faceSide++) {
          const isFront = faceSide === 0;
          const sStart = isFront ? FRONT_START_ROW + 2 : 2;
          const sEnd = isFront ? FRONT_END_ROW - 2 : BACK_END_ROW - 2;
          const zSign = isFront ? 1 : -1;
          const sideGain = isFront ? 1.0 : 0.65;

          for (let s = sStart; s <= sEnd; s++) {
            const y = this.restY[s * LAVA_NU];
            const yAboveRoof = y - (-0.22);
            if (yAboveRoof > hDike - 0.04 || yAboveRoof < 0.16) continue;

            const v0 = Math.exp(-Math.pow((y - ventY0) / 0.048, 2));
            const v1 = Math.exp(-Math.pow((y - ventY1) / 0.044, 2)) * (dIdx === 0 ? 0.72 : 0.42);
            const ventMask = Math.max(v0, v1);
            if (ventMask < 0.16) continue;

            const seamX = evalColumnSeamX(colBoundaryIdx, y, zSign * LAVA_HALF_D);
            const pulse = 0.62 + 0.38 * Math.sin(y * 8.4 - simTimeSec * 0.62 + dIdx * 2.1 + faceSide * 2.4);
            const localRate = faceFeedBase * sideGain * ventMask * pulse * dt;

            const uCenter = Math.round(((seamX / LAVA_HALF_W) * 0.5 + 0.5) * (LAVA_NU - 1));
            for (let du = -2; du <= 2; du++) {
              const u = uCenter + du;
              if (u <= 2 || u >= LAVA_NU - 3) continue;
              const idx = s * LAVA_NU + u;
              const backpressure = 1 - smoothstep(0.016, 0.048, this.thickness[idx]);
              if (backpressure < 0.02) continue;
              const distX = Math.abs(this.restX[idx] - seamX);
              const w = Math.exp(-(distX * distX) / 0.0016);
              const addH = localRate * w * backpressure;
              if (addH < 1e-6) continue;
              this.injectCell(
                idx,
                addH,
                clamp(0.88 + 0.12 * P, 0.80, 0.99),
                clamp(0.58 + 0.24 * P, 0.50, 0.84),
                0.68 + clampSqueezeDrive * 0.36
              );
            }
          }
        }
      }
    }

    // 1C. Horizontal Compressional Sill Bedding-Plane Overhang Extrusion (sagging pahoehoe festoons!)
    const sillDominance = smoothstep(0.32, 0.78, sillFraction);
    for (let sIdx = 0; sIdx < 2; sIdx++) {
      const hw = sillHalfWidths[sIdx];
      const thick = sillThicknesses[sIdx];
      const temp = sillTemps[sIdx];
      if (hw > 0.20 && thick > 0.016 && temp > 0.28 && P > 0.24 && sillDominance > 0.08) {
        const overP = clamp((P - 0.24) / 0.76, 0, 1);
        const sillRate =
          (sIdx === 0 ? 0.024 : 0.018) *
          sillDominance *
          overP *
          clamp(thick / 0.062, 0.32, 1.35) *
          (0.60 + sillFraction * 0.65 + clampSqueezeDrive * 0.85 + pressureSurge * 0.85);

        for (let faceSide = 0; faceSide < 2; faceSide++) {
          const isFront = faceSide === 0;
          const sStart = isFront ? FRONT_START_ROW + 2 : 2;
          const sEnd = isFront ? FRONT_END_ROW - 2 : BACK_END_ROW - 2;
          const zSign = isFront ? 1 : -1;
          const sideGain = isFront ? 1.0 : 0.65;

          for (let u = 3; u < LAVA_NU - 3; u++) {
            const x = this.restX[u];
            const absX = Math.abs(x);
            if (absX > hw * 0.86) continue;

            const bedY = evalBeddingPlaneY(sIdx + 1, x, zSign * LAVA_HALF_D);
            const lateralFade = Math.cos((absX / Math.max(0.1, hw)) * Math.PI * 0.48);
            const rawWave =
              0.5 + 0.5 * Math.sin(x * 7.8 + sIdx * 2.7 + faceSide * 1.9 + Math.sin(x * 3.1) * 1.1);
            // Localize sill surface breakout into 2-3 discrete weeping pahoehoe pockets
            // so the horizontal laccolith sill lenses & banded ochre-tuff strata stay clearly readable
            const pocket = smoothstep(0.62, 0.94, rawWave);
            if (pocket < 0.02) continue;

            for (let s = sStart; s <= sEnd; s++) {
              const idx = s * LAVA_NU + u;
              const dy = Math.abs(this.restY[idx] - bedY);
              if (dy > 0.044) continue;
              const backpressure = 1 - smoothstep(0.010, 0.028, this.thickness[idx]);
              if (backpressure < 0.02) continue;
              const wY = Math.exp(-(dy * dy) / 0.00065);
              const addH = sillRate * sideGain * lateralFade * pocket * wY * backpressure * dt;
              if (addH < 1e-6) continue;
              this.injectCell(
                idx,
                addH,
                clamp(0.88 + 0.12 * P, 0.80, 0.99),
                clamp(0.58 + 0.22 * P, 0.50, 0.84),
                0.68 + pressureSurge * 0.32
              );
            }
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // 2. Conservative 2D Viscoplastic Bingham-Fluid + Arrhenian Flux Step
    // -----------------------------------------------------------------------
    const hArr = this.thickness;
    const coreArr = this.coreTemp;
    const crustArr = this.crustTemp;
    const skinArr = this.crustThickness;
    const phaseArr = this.flowPhase;
    const infArr = this.inflateOffset;
    const nextH = this.nextH;
    const nextCoreT = this.nextCoreT;
    const nextCrustT = this.nextCrustT;
    const nextPhase = this.nextPhase;

    for (let i = 0; i < LAVA_CELL_COUNT; i++) {
      const h = hArr[i];
      nextH[i] = h;
      nextCoreT[i] = h * coreArr[i];
      nextCrustT[i] = h * crustArr[i];
      nextPhase[i] = h * phaseArr[i];
      this.velU[i] *= 0.82;
      this.velS[i] *= 0.82;
    }

    const dxU = (2 * LAVA_HALF_W) / (LAVA_NU - 1); // ~0.0145 m
    const dsStep = 0.022;

    // 2A. Horizontal (U) flux across all internal columns
    for (let s = 1; s < LAVA_NS - 1; s++) {
      const isFace = s <= BACK_END_ROW || s >= FRONT_START_ROW;
      const rowOff = s * LAVA_NU;
      for (let u = 1; u < LAVA_NU - 2; u++) {
        const iL = rowOff + u;
        const iR = iL + 1;
        const hL = hArr[iL];
        const hR = hArr[iR];
        if (hL < 0.0004 && hR < 0.0004) continue;
        if (this.obstacleMask[iL] > 0.65 || this.obstacleMask[iR] > 0.65) continue;

        const headL = (isFace ? this.microTopo[iL] * 1.15 : this.bedElevation[iL]) + hL + infArr[iL] * 0.42;
        const headR = (isFace ? this.microTopo[iR] * 1.15 : this.bedElevation[iR]) + hR + infArr[iR] * 0.42;
        const dHead = headL - headR;

        const donor = dHead >= 0 ? iL : iR;
        const hDonor = hArr[donor];
        if (hDonor < 0.0008) continue;

        const tEff = 0.68 * coreArr[donor] + 0.32 * crustArr[donor];
        const invEta = Math.exp(-4.8 * (1 - tEff));
        const yieldHead = 0.0034 + 0.038 * skinArr[donor] * skinArr[donor];
        const excessGrad = Math.max(0, Math.abs(dHead) - yieldHead * (isFace ? 1.55 : 1.0));
        if (excessGrad <= 1e-6) continue;

        const latMobility = isFace ? 1.05 : 5.4;
        const hFactor = hDonor * (0.55 + 22.0 * hDonor);
        let flux = Math.sign(dHead) * excessGrad * hFactor * invEta * latMobility * (dt / dxU);
        const recip = dHead >= 0 ? iR : iL;
        const room = Math.max(0, MAX_LAVA_THICKNESS - nextH[recip]);
        const maxFlux = Math.min(hDonor * 0.22, room);
        flux = clamp(flux, -maxFlux, maxFlux);

        nextH[iL] -= flux;
        nextH[iR] += flux;
        nextCoreT[iL] -= flux * coreArr[donor];
        nextCoreT[iR] += flux * coreArr[donor];
        nextCrustT[iL] -= flux * crustArr[donor];
        nextCrustT[iR] += flux * crustArr[donor];
        nextPhase[iL] -= flux * phaseArr[donor];
        nextPhase[iR] += flux * phaseArr[donor];

        const vEst = flux / Math.max(0.004, hDonor * dt);
        this.velU[iL] += vEst * 0.25;
        this.velU[iR] += vEst * 0.25;
      }
    }

    // 2B. Longitudinal / Gravity-Cascade (S) flux (Crest -> Rounded Lip -> Down Front/Back Rock Face!)
    for (let s = 1; s < LAVA_NS - 2; s++) {
      const rowA = s * LAVA_NU;
      const rowB = (s + 1) * LAVA_NU;
      const gSlope = 0.5 * (this.gravS[rowA] + this.gravS[rowB]);
      const isSteep = Math.abs(gSlope) > 0.35;

      for (let u = 1; u < LAVA_NU - 1; u++) {
        const iA = rowA + u;
        const iB = rowB + u;
        const hA = hArr[iA];
        const hB = hArr[iB];
        if (hA < 0.0004 && hB < 0.0004) continue;
        if (this.obstacleMask[iA] > 0.65 || this.obstacleMask[iB] > 0.65) continue;

        // Soft Bingham deceleration near bottom chamber lintel so hanging tongues form rounded snouts (never flat chops!)
        const bottomProximity =
          s <= 3 ? (4 - s) * 0.35 : s >= LAVA_NS - 5 ? (s - (LAVA_NS - 6)) * 0.35 : 0;

        const headA = (isSteep ? this.microTopo[iA] * 0.38 : this.bedElevation[iA]) + hA + infArr[iA] * 0.42;
        const headB = (isSteep ? this.microTopo[iB] * 0.38 : this.bedElevation[iB]) + hB + infArr[iB] * 0.42;
        const hAvg = 0.5 * (hA + hB);
        const gravDrive = gSlope * (0.040 + 0.82 * hAvg) * Math.max(0.18, 1 - bottomProximity * 0.45);
        const dDrive = headA - headB + gravDrive;

        const donor = dDrive >= 0 ? iA : iB;
        const hDonor = hArr[donor];
        if (hDonor < 0.0008) continue;

        const tEff = 0.68 * coreArr[donor] + 0.32 * crustArr[donor];
        const invEta = Math.exp(-4.8 * (1 - tEff));
        const ledgeBrake = 1.0 + this.ledgeCatch[donor] * 1.55 + bottomProximity;
        const yieldHead = (0.0035 + 0.038 * skinArr[donor] * skinArr[donor]) * ledgeBrake;
        const excessDrive = Math.max(0, Math.abs(dDrive) - yieldHead);
        if (excessDrive <= 1e-6) continue;

        const sMobility = isSteep ? 4.1 : 6.0;
        const hFactor = hDonor * (0.55 + 22.0 * hDonor);
        let flux = Math.sign(dDrive) * excessDrive * hFactor * invEta * sMobility * (dt / dsStep);
        const recip = dDrive >= 0 ? iB : iA;
        const room = Math.max(0, MAX_LAVA_THICKNESS - nextH[recip]);
        const maxFlux = Math.min(hDonor * 0.22, room);
        flux = clamp(flux, -maxFlux, maxFlux);

        nextH[iA] -= flux;
        nextH[iB] += flux;
        nextCoreT[iA] -= flux * coreArr[donor];
        nextCoreT[iB] += flux * coreArr[donor];
        nextCrustT[iA] -= flux * crustArr[donor];
        nextCrustT[iB] += flux * crustArr[donor];
        nextPhase[iA] -= flux * phaseArr[donor];
        nextPhase[iB] += flux * phaseArr[donor];

        const vEst = flux / Math.max(0.004, hDonor * dt);
        this.velS[iA] += vEst * 0.25;
        this.velS[iB] += vEst * 0.25;
      }
    }

    // -----------------------------------------------------------------------
    // 3. Finalize Advection, Two-Layer Volcanic Cooling, Skin Tearing & Squish
    // -----------------------------------------------------------------------
    const hydraulicSquishImpulse = pressureSurge * 0.16 + clampSqueezeDrive * 0.12;

    for (let i = 0; i < LAVA_CELL_COUNT; i++) {
      const hNew = clamp(nextH[i], 0, MAX_LAVA_THICKNESS);
      hArr[i] = hNew;

      if (hNew < 0.00004) {
        hArr[i] = 0;
        coreArr[i] = 0;
        crustArr[i] = 0;
        skinArr[i] = 0;
        phaseArr[i] = 0;
        this.strainTear[i] = 0;
        this.inflateOffset[i] *= Math.exp(-dt * 6.0);
        this.inflateVel[i] = 0;
        continue;
      }

      const invH = 1 / hNew;
      let tc = clamp(nextCoreT[i] * invH, 0, 1);
      let ts = clamp(nextCrustT[i] * invH, 0, 1);
      // Bounded coherent viscoplastic skin phase (prevents runaway lateral shear stripes!)
      phaseArr[i] = clamp(nextPhase[i] * invH, 0, 3.2);

      const speed = Math.hypot(this.velU[i], this.velS[i]);
      phaseArr[i] = clamp(phaseArr[i] + Math.min(0.22, speed) * dt * 0.85, 0, 3.2);

      // Viscoplastic Kelvin-Voigt squishy inflation & recoil
      const softness = smoothstep(0.16, 0.72, tc) * (1 - 0.62 * skinArr[i]);
      const targetBulge = softness * (P * 0.0085 + hydraulicSquishImpulse * 0.055) * smoothstep(0.004, 0.032, hNew);
      if (softness > 0.02) {
        const kSpring = 24.0;
        const cDamp = 7.4;
        const acc = (targetBulge - this.inflateOffset[i]) * kSpring - this.inflateVel[i] * cDamp;
        this.inflateVel[i] += (acc + hydraulicSquishImpulse * softness * 1.45) * dt;
        this.inflateOffset[i] = clamp(this.inflateOffset[i] + this.inflateVel[i] * dt, -0.016, 0.026);
      } else {
        this.inflateVel[i] *= Math.exp(-dt * 12.0);
      }

      // Live mechanical skin strain tearing from active oozing flow, inflation heave, or pressure surges
      const inflateStrain = Math.max(0, this.inflateVel[i]) * 4.8 + pressureSurge * softness * 1.25;
      const flowStrain = smoothstep(0.012, 0.14, speed) * (0.45 + 0.55 * tc);
      const tearDrive = clamp(flowStrain * 0.85 + inflateStrain, 0, 1.3);

      if (tearDrive > this.strainTear[i]) {
        this.strainTear[i] = clamp(
          this.strainTear[i] + (tearDrive - this.strainTear[i]) * (1 - Math.exp(-dt * 5.2)),
          0,
          1
        );
      } else {
        this.strainTear[i] *= Math.exp(-dt * (0.34 + 0.35 * (1 - P)));
      }

      // --- Authentic Two-Layer Volcanic Cooling (Insulating Basalt-Glass Stefan Law) ---
      // Thin flow margins (h < 1.2 cm) chill cleanly into dark obsidian levees while thick
      // central pillows retain glowing crimson-to-amber thermal cores!
      const thicknessInsulation = 0.42 + smoothstep(0.006, 0.055, hNew) * 1.28;
      const skinInsulation = 1.0 - 0.80 * skinArr[i];

      const t4 = ts * ts * ts * ts;
      const radCool = (1.14 * t4 + 0.40 * ts) / Math.max(0.58, Math.sqrt(thicknessInsulation));
      const condFromCore =
        Math.max(0, tc - ts) * ((0.068 * skinInsulation) / thicknessInsulation + this.strainTear[i] * 0.78);
      ts = clamp(ts + (condFromCore - radCool) * dt, 0.0, 1.0);

      const coreCoolRate =
        ((0.045 * tc * tc + 0.020 * tc) / thicknessInsulation) * (1.0 - 0.35 * P) * (0.45 + 0.55 * skinInsulation);
      tc = clamp(tc - coreCoolRate * dt, 0.0, 1.0);

      const chillGrowth = smoothstep(0.82, 0.14, ts) * (0.42 / Math.sqrt(thicknessInsulation));
      const tearReduction = this.strainTear[i] * 0.80 * smoothstep(0.30, 0.74, tc);
      skinArr[i] = clamp(skinArr[i] + (chillGrowth - tearReduction) * dt, 0, 1);

      coreArr[i] = tc;
      crustArr[i] = ts;
    }

    this.updateSmoothFields();
    this.recomputeMetrics();
  }

  /**
   * 1. Diffuses viscoplastic `flowPhase` laterally across occupied lobe columns so transverse
   *    pahoehoe ropes form smooth U-shaped festoons instead of vertical shear stripes.
   * 2. Computes 2-pass C2-smoothed `smoothThickness` so 3D lobe margins curve organically
   *    without rectangular grid-cell sawtooth triangles.
   */
  private updateSmoothFields(): void {
    const hArr = this.thickness;
    const phaseArr = this.flowPhase;
    const scratch = this.scratchSmooth;
    const outH = this.smoothThickness;

    // Lateral viscoplastic coupling on flowPhase across occupied cells
    for (let s = 1; s < LAVA_NS - 1; s++) {
      const rowOff = s * LAVA_NU;
      for (let u = 1; u < LAVA_NU - 1; u++) {
        const i = rowOff + u;
        if (hArr[i] < 0.001) {
          scratch[i] = 0;
          continue;
        }
        let sumP = phaseArr[i] * 2.0;
        let wSum = 2.0;
        if (hArr[i - 1] > 0.001) {
          sumP += phaseArr[i - 1];
          wSum += 1.0;
        }
        if (hArr[i + 1] > 0.001) {
          sumP += phaseArr[i + 1];
          wSum += 1.0;
        }
        if (hArr[i - LAVA_NU] > 0.001) {
          sumP += phaseArr[i - LAVA_NU] * 0.5;
          wSum += 0.5;
        }
        if (hArr[i + LAVA_NU] > 0.001) {
          sumP += phaseArr[i + LAVA_NU] * 0.5;
          wSum += 0.5;
        }
        scratch[i] = sumP / wSum;
      }
    }
    for (let s = 1; s < LAVA_NS - 1; s++) {
      const rowOff = s * LAVA_NU;
      for (let u = 1; u < LAVA_NU - 1; u++) {
        const i = rowOff + u;
        if (hArr[i] >= 0.001) phaseArr[i] = scratch[i];
      }
    }

    // Pass 1: 9-tap isotropic Gaussian fillet hArr -> scratch
    for (let s = 0; s < LAVA_NS; s++) {
      const s0 = s > 0 ? s - 1 : 0;
      const s2 = s < LAVA_NS - 1 ? s + 1 : LAVA_NS - 1;
      const r0 = s0 * LAVA_NU;
      const r1 = s * LAVA_NU;
      const r2 = s2 * LAVA_NU;
      for (let u = 0; u < LAVA_NU; u++) {
        const u0 = u > 0 ? u - 1 : 0;
        const u2 = u < LAVA_NU - 1 ? u + 1 : LAVA_NU - 1;
        scratch[r1 + u] =
          (hArr[r1 + u] * 4 +
            (hArr[r1 + u0] + hArr[r1 + u2] + hArr[r0 + u] + hArr[r2 + u]) * 2 +
            (hArr[r0 + u0] + hArr[r0 + u2] + hArr[r2 + u0] + hArr[r2 + u2])) *
          0.0625;
      }
    }

    // Pass 2: scratch -> outH (C2-smooth rounded lobe shorelines, zero grid sawtooths!)
    for (let s = 0; s < LAVA_NS; s++) {
      const s0 = s > 0 ? s - 1 : 0;
      const s2 = s < LAVA_NS - 1 ? s + 1 : LAVA_NS - 1;
      const r0 = s0 * LAVA_NU;
      const r1 = s * LAVA_NU;
      const r2 = s2 * LAVA_NU;
      for (let u = 0; u < LAVA_NU; u++) {
        const u0 = u > 0 ? u - 1 : 0;
        const u2 = u < LAVA_NU - 1 ? u + 1 : LAVA_NU - 1;
        outH[r1 + u] =
          (scratch[r1 + u] * 4 +
            (scratch[r1 + u0] + scratch[r1 + u2] + scratch[r0 + u] + scratch[r2 + u]) * 2 +
            (scratch[r0 + u0] + scratch[r0 + u2] + scratch[r2 + u0] + scratch[r2 + u2])) *
          0.0625;
      }
    }
  }

  private injectCell(
    idx: number,
    addH: number,
    inCoreT: number,
    inCrustT: number,
    inTear: number
  ): void {
    const oldH = this.thickness[idx];
    const newH = clamp(oldH + addH, 0, MAX_LAVA_THICKNESS);
    const added = newH - oldH;
    if (added <= 1e-7) {
      this.coreTemp[idx] = Math.max(this.coreTemp[idx], inCoreT * 0.94);
      this.crustTemp[idx] = clamp(this.crustTemp[idx] + (inCrustT - this.crustTemp[idx]) * 0.08, 0, 1);
      this.strainTear[idx] = clamp(Math.max(this.strainTear[idx], inTear * 0.65), 0, 1);
      this.inflateVel[idx] = clamp(this.inflateVel[idx] + addH * 6.5, -0.2, 0.22);
      return;
    }

    const mixNew = added / Math.max(1e-6, newH);
    this.thickness[idx] = newH;
    this.coreTemp[idx] = this.coreTemp[idx] * (1 - mixNew) + inCoreT * mixNew;
    this.crustTemp[idx] = this.crustTemp[idx] * (1 - mixNew) + inCrustT * mixNew;
    this.strainTear[idx] = clamp(Math.max(this.strainTear[idx], inTear * Math.min(1, mixNew * 3.5)), 0, 1);
    this.crustThickness[idx] = clamp(this.crustThickness[idx] * (1 - mixNew * 1.4), 0, 1);
    this.inflateVel[idx] = clamp(this.inflateVel[idx] + added * 4.2, -0.2, 0.22);
  }

  private recomputeMetrics(): void {
    let active = 0;
    let vol = 0;
    let sumCrust = 0;
    let sumCore = 0;
    let quenched = 0;
    let crestActive = 0;
    let faceActive = 0;

    for (let s = 0; s < LAVA_NS; s++) {
      const isTop = s >= TOP_START_ROW - 1 && s <= TOP_END_ROW + 1;
      const isFace = s <= BACK_END_ROW || s >= FRONT_START_ROW;
      const rowOff = s * LAVA_NU;
      for (let u = 0; u < LAVA_NU; u++) {
        const i = rowOff + u;
        const h = this.thickness[i];
        if (h > 0.0005) {
          vol += h;
        }
        if (h > 0.003) {
          active++;
          sumCrust += this.crustTemp[i];
          sumCore += this.coreTemp[i];
          if (this.crustTemp[i] < 0.22) quenched++;
          if (isTop) crestActive++;
          if (isFace) faceActive++;
        }
      }
    }

    this.activeCellCount = active;
    this.totalVolume = vol;
    this.avgCrustTemp = active > 0 ? sumCrust / active : 0;
    this.avgCoreTemp = active > 0 ? sumCore / active : 0;
    this.quenchedFraction = active > 0 ? quenched / active : 0;
    this.crestCoverage = crestActive / (LAVA_NU * (LAVA_TOP_ROWS + 2));
    this.faceDripCoverage = faceActive / (LAVA_NU * (LAVA_BACK_ROWS + LAVA_FRONT_ROWS));
  }
}
