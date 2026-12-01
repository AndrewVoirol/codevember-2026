import {
  Break,
  Fn,
  If,
  Loop,
  abs,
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
import {
  BRIDGE_SPAN,
  FALL_LOWER_ARC_DX,
  FALL_LOWER_BOT_Y,
  FALL_LOWER_LIP_X,
  FALL_LOWER_TOP_Y,
  FALL_LOWER_WEIR_HALF_Z,
  FALL_LOWER_Z,
  FALL_UPPER_ARC_DX,
  FALL_UPPER_BOT_Y,
  FALL_UPPER_IMPACT_X,
  FALL_UPPER_LIP_X,
  FALL_UPPER_TOP_Y,
  FALL_UPPER_Z,
  PLANK_PITCH,
  SANCTUARY_DOOR_Z,
  TWO_PI,
  WEST_ARCH_Z,
  WEST_BRAZIER_X,
  WEST_BRAZIER_Y,
  WEST_BRAZIER_Z,
  WEST_BRIDGE_Z0,
  WEST_GORGE_WATER_Y,
  WEST_POOL_INNER_R,
  WEST_POOL_WATER_Y,
  WEST_POOL_X,
  WEST_POOL_Z,
  WEST_SANCTUARY_FACE_Z,
  WEST_STANCHION_FAR_Z,
  WEST_STANCHION_NEAR_Z,
  bellTsl,
  evalCanyonCurveXTsl,
  invSmoothstep,
  type TslNode,
  type WestCanyonSdfApi,
  type WestShadeContext,
} from './westCanyonConfig';

// ---------------------------------------------------------------------------
// Unified Mineral-Gamut Filmic Tone Mapping & Shared Analytical PBR Helpers
// ---------------------------------------------------------------------------

/**
 * Unified mineral-gamut filmic highlight shoulder matching North, East & South portal worlds.
 */
export const toneMapMineral = Fn(([raw_in]: [TslNode]) => {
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
 * Energy-conserving Cook-Torrance GGX specular lobe (Trowbridge-Reitz D + Smith Schlick-GGX G + Schlick F).
 * Uses pure algebraic squaring (zero negative-base `pow()` hazards on WGSL / Apple Silicon Metal).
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
    const cGrazing = mix(vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear), vec3(1.0), float(0.3));
    const F = mix(F0, cGrazing, pow5);

    const specTerm = D.mul(G).div(max(NdotV.mul(NdotL).mul(4.0), float(0.004)));
    return F.mul(specTerm.mul(NdotL));
  }
);

/**
 * Dual irrational-angle interference caustic network (modeled on South Cistern's gold-standard caustics).
 * Zero Voronoi polka-dots, zero `sin*cos` plaid grids, pure algebraic 4th-power sharp filament ridges.
 */
const evalWestCaustic = Fn(([xz_in, t_in]: [TslNode, TslNode]) => {
  const xz = vec2(xz_in);
  const t = float(t_in);
  const w1 = sin(xz.x.mul(5.3).add(xz.y.mul(3.1)).add(t.mul(1.85)));
  const w2 = cos(xz.x.mul(-3.7).add(xz.y.mul(5.9)).sub(t.mul(1.48)));
  const w3 = sin(xz.x.mul(8.4).sub(xz.y.mul(7.1)).add(t.mul(2.35)));
  const ridgeA = float(1.0).sub(abs(w1.add(w2).mul(0.5)));
  const ridgeB = float(1.0).sub(abs(w2.sub(w3).mul(0.5)));
  const rA2 = ridgeA.mul(ridgeA);
  const rB2 = ridgeB.mul(ridgeB);
  return clamp(rA2.mul(rA2).mul(0.72).add(rB2.mul(rB2).mul(0.56)), float(0.0), float(1.0));
});

// ---------------------------------------------------------------------------
// 1. Deep Cerulean-Cobalt Desert Sky & High-Contrast Slot-Canyon IBL
// ---------------------------------------------------------------------------

/**
 * Deep Southwest cerulean-cobalt desert sky with warm arid horizon dust glow,
 * delicate high-altitude sheared cirrus streaks, and golden solar corona.
 * Strictly natural pigments from `MINERAL_PALETTE`.
 */
export const evalWestDesertSky = Fn(([rd_in, sunDir_in]: [TslNode, TslNode]) => {
  const d = normalize(vec3(rd_in));
  const sunD = normalize(vec3(sunDir_in));

  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
  const cLapis = vec3(...MINERAL_PALETTE.lapisUltramarine.rInfLinear);

  const skyElev = clamp(d.y.mul(2.85).add(0.12), float(0.0), float(1.0));

  // Warm arid desert horizon glow rising into crisp clear cerulean & deep high-desert cobalt zenith
  const horizonGlow = mix(
    mix(cBoneCalcite.mul(0.92), cWarmKaolin.mul(0.88), float(0.35)),
    mix(cYellowOchre.mul(0.95), cRealgarAmber.mul(0.65), float(0.28)),
    float(0.32)
  );
  const ceruleanMid = mix(cAzurite.mul(2.05), cLapis.mul(1.38), float(0.34))
    .add(cCeladon.mul(0.1))
    .add(cBoneCalcite.mul(0.09));
  const cobaltZenith = mix(cLapis.mul(1.24), cAzurite.mul(1.42), float(0.46));

  const lowerGrad = mix(horizonGlow, ceruleanMid, smoothstep(float(0.0), float(0.38), skyElev));
  const baseSky = mix(lowerGrad, cobaltZenith, smoothstep(float(0.3), float(0.92), skyElev));

  // Delicate high-altitude sheared cirrus streaks (0 FBM, zero periodic rings, pure sky-plane perspective)
  const skyProj = d.xz.div(max(float(0.16), d.y.add(0.14)));
  const cWarp = sin(skyProj.x.mul(1.15).sub(skyProj.y.mul(0.62))).mul(0.55);
  const cirrusA = sin(skyProj.x.mul(1.65).add(skyProj.y.mul(3.4)).add(cWarp));
  const cirrusB = cos(skyProj.x.mul(3.1).sub(skyProj.y.mul(5.8)).sub(cWarp.mul(1.2)));
  const cirrusMask = smoothstep(float(0.34), float(0.88), cirrusA.mul(0.58).add(cirrusB.mul(0.42)))
    .mul(smoothstep(float(0.06), float(0.28), d.y))
    .mul(invSmoothstep(0.62, 0.94, d.y));
  const cirrusCol = mix(cBoneCalcite.mul(0.94), cWarmKaolin.mul(0.98), float(0.42));
  const skyWithCirrus = mix(baseSky, cirrusCol, cirrusMask.mul(0.22));

  // Golden desert solar scatter corona (algebraic pow-8 + pow-64 — zero negative-base pow)
  const sunCos = max(float(0.0), dot(d, sunD));
  const s2 = sunCos.mul(sunCos);
  const s4 = s2.mul(s2);
  const s8 = s4.mul(s4);
  const s16 = s8.mul(s8);
  const s64 = s16.mul(s16).mul(s16).mul(s16);
  const sunHalo = mix(cRealgarAmber, cSporeSulfur, float(0.46))
    .mul(s8.mul(0.42))
    .add(cBoneCalcite.mul(s64.mul(0.95)));

  // Belt-and-suspenders sub-horizon guard: keep bright horizon glow strictly above d.y >= -0.02,
  // transitioning downward rays (d.y < -0.04) into deep shaded canyon-chasm shadow so grazing
  // downward misses can NEVER flash bright cream-white!
  const subHorizon = float(invSmoothstep(-0.14, -0.02, d.y));
  const deepChasmShadow = mix(cRawUmber.mul(0.18), cAzurite.mul(0.16), float(0.42));
  const aboveHorizonCol = skyWithCirrus.add(sunHalo.mul(float(1.0).sub(subHorizon)));
  return mix(aboveHorizonCol, deepChasmShadow, subHorizon);
});

/**
 * High-contrast 360° slot-canyon reflection environment calibrated for hand-forged wrought iron,
 * burnished bronze hardware, wet splash varnish, and deep gorge river reflections:
 * - Narrow overhead desert sky-slit bounded by dark negative-fill canyon overhangs
 * - Asymmetric sunlit terracotta-rose cliff bounce vs. deep cool azurite-umber shaded chasm wall
 * - Restrained shadowy-chasm nadir bounce (strictly zero neon mint-green cast on iron or bronze!)
 * - Crisp golden-hour solar glint + warm portal doorway bounce from behind viewer (-Z)
 */
export const evalCanyonEnv = Fn(([reflDir_in, rough_in, sunDir_in]: [TslNode, TslNode, TslNode]) => {
  const R = normalize(vec3(reflDir_in));
  const rough = clamp(float(rough_in), float(0.05), float(0.95));
  const sunD = normalize(vec3(sunDir_in));

  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cBurntSienna = vec3(...MINERAL_PALETTE.burntSienna.rInfLinear);
  const cHematiteRust = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);

  // Narrow overhead desert sky-slit (tight slot framing gives iron/bronze crisp specular bands!)
  const slotWidth = float(0.34).add(rough.mul(0.32));
  const inSkySlit = float(1.0).sub(smoothstep(slotWidth.mul(0.45), slotWidth.add(0.3), abs(R.x)));
  const skyMask = smoothstep(float(0.22).sub(rough.mul(0.12)), float(0.72), R.y).mul(
    mix(inSkySlit, float(1.0), smoothstep(float(0.62), float(0.94), R.y))
  );
  const skyCol = evalWestDesertSky(R, sunD).mul(float(1.18).sub(rough.mul(0.42)));

  // High-contrast striated canyon walls: sunlit warm rose-sienna side vs deep shaded azurite-umber gorge
  const strataBand = sin(R.y.mul(14.0).add(R.z.mul(2.1))).mul(0.5).add(0.5);
  const sunlitWall = mix(
    mix(cBurntSienna.mul(0.44), cHematiteRust.mul(0.36), float(0.36)),
    mix(cYellowOchre.mul(0.42), cBurntSienna.mul(0.48), float(0.46)),
    smoothstep(float(0.22), float(0.8), strataBand)
  );
  const shadedWall = mix(cAzurite.mul(0.09), cRawUmber.mul(0.11), strataBand.mul(0.5));
  const wallSunSide = clamp(dot(R.xz, sunD.xz.negate()).mul(0.55).add(0.46), float(0.0), float(1.0));
  const wallRefl = mix(shadedWall, sunlitWall, smoothstep(float(0.18), float(0.82), wallSunSide));

  // Restrained deep-chasm nadir bounce (muted shadowy sandstone + whisper of spring water — zero mint-green cast!)
  const nadirMask = invSmoothstep(-0.92, -0.24, R.y);
  const nadirTint = mix(
    mix(cRawUmber.mul(0.22), cBurntSienna.mul(0.18), float(0.35)),
    mix(cVerdigris.mul(0.22), cCeladon.mul(0.2), float(0.42)),
    float(0.28)
  );
  const nadirPool = nadirTint.mul(nadirMask).mul(float(0.85).sub(rough.mul(0.3)));

  // Crisp golden-hour sun catchlight (smooth blend from pow-32 mirror glint to pow-4 satin sheen)
  const sunAlign = max(float(0.0), dot(R, sunD));
  const sa2 = sunAlign.mul(sunAlign);
  const sa4 = sa2.mul(sa2);
  const sa8 = sa4.mul(sa4);
  const sa16 = sa8.mul(sa8);
  const sa32 = sa16.mul(sa16);
  const sunSpecCurve = mix(sa32, sa4, clamp(rough.mul(1.15), float(0.0), float(1.0)));
  const sunGlint = mix(cBoneCalcite, cSporeSulfur, float(0.3))
    .mul(sunSpecCurve)
    .mul(float(2.05).sub(rough.mul(0.95)));

  // Portal doorway warm-calcite studio bounce from behind viewer (-Z) so foreground capstans & iron read clearly
  const doorDir = max(float(0.0), R.z.negate());
  const d2 = doorDir.mul(doorDir);
  const doorBounce = mix(cBoneCalcite, cWarmKaolin, float(0.28))
    .mul(d2.mul(d2))
    .mul(invSmoothstep(0.08, 0.62, abs(R.y)))
    .mul(float(1.12).sub(rough.mul(0.42)));

  return mix(wallRefl.add(nadirPool), skyCol, skyMask).add(sunGlint).add(doorBounce);
});

// ---------------------------------------------------------------------------
// 2. Primary 6-Material Solid, Emissive Brazier & South-Caliber Water Shading
// ---------------------------------------------------------------------------

/**
 * Evaluates full West Canyon solid surface, glowing sanctuary brazier, crystalline Havasu
 * travertine plunge pool (Snell refraction, Beer-Lambert optics, dual-interference caustics
 * & 8-step reflected raymarch), organic `-6.4 m` gorge river rapids around the 4 river boulders,
 * slot-canyon chiaroscuro lighting, and depth-layered canyon aerial perspective.
 *
 * Performance & Register-Pressure Discipline (<= 14 ms close-up on 2x Retina Metal):
 * - Mutually exclusive `If(isPoolWater > 0.5).Else(...)` branch skips 100% of solid ALU on water.
 * - Lazily guards `ctx.accents` strictly to bridge/capstan, travertine grotto, and Petra sanctuary
 *   bounding zones — skipping 100% of `westCanyonAccents` calls on canyon cliffs, arch & water!
 * - Lean `10`-step shadow march (`sh < 0.04 || ts > 9.5`) and `8`-step upper-pool reflection march.
 * - Strictly <= 1 `mineralToothFbm` tap on primary solid dielectric hits (`0` on waterfall, metal & water).
 * - Crisp horizontal Navajo bedding-ledge micro-normals + high-frequency quartz-sandstone grit
 *   (`freq 55-108 rad/m`) from analytical irrational-angle spatial gradients (`0` `pow()` calls).
 *
 * Returns `litAndFoggedRgb` (`vec3`).
 */
export function evalWestSolidAndWater(ctx: WestShadeContext): TslNode {
  const { mineralToothFbm, sdf } = ctx;

  // Strongly typed TSL node coercions (NOTE: `ctx.accents` is NOT coerced eagerly here so TSL
  // emits the `westCanyonAccents(...)` call lazily inside the spatial `If(needsAccents)` guard!)
  const pHit = vec3(ctx.pHit);
  const rd = vec3(ctx.rd);
  const t = float(ctx.t);
  const swayAmp = float(ctx.swayAmp);
  const parts = vec4(ctx.parts);
  const nGeom = vec3(ctx.nGeom);
  const sunDir = normalize(vec3(ctx.sunDir));
  const uTime = float(ctx.uTime);
  const hoverW = float(ctx.hoverW);
  const ptr = vec3(ctx.ptr);

  // Strictly natural pigments from MINERAL_PALETTE (zero synthetic neons)
  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cBurntSienna = vec3(...MINERAL_PALETTE.burntSienna.rInfLinear);
  const cHematiteRust = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear);
  const cCinnabar = vec3(...MINERAL_PALETTE.cinnabarVermilion.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
  const cLapis = vec3(...MINERAL_PALETTE.lapisUltramarine.rInfLinear);
  const cMoss = vec3(...MINERAL_PALETTE.mossUmbrous.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

  const V = rd.negate();
  const dTotal = parts.x;

  // -------------------------------------------------------------------------
  // Water & Basin Geometric Queries + Lean 10-Step Shadow March
  // -------------------------------------------------------------------------
  const waterInfo = vec2(sdf.evalWestWaterSdfTsl(pHit));
  const dWaterPart = waterInfo.x;
  const isUpperBasin = waterInfo.y;
  const rPoolCheck = float(sdf.evalWestBasinRadiusTsl(pHit));

  // Signed `dWaterPart - dTotal` works both when `dTotal` includes water and on analytical plane hits
  const isPoolWater = float(
    invSmoothstep(0.002, 0.009, dWaterPart.sub(dTotal)).mul(
      smoothstep(float(0.68), float(0.92), nGeom.y)
    )
  );

  // Lean 10-Step Geometrically Consistent Shadow March (Zero Self-Shadow Banding!)
  // Starts strictly at `pHit + nGeom * max(0.028, t * 0.003)` with initial `ts = 0.06`
  // and exits aggressively at `sh < 0.04` or `ts > 9.5` on the ultra-lean `westCanyonShadowSdf`.
  const sh = float(1.0).toVar();
  const needsShadowMarch = isPoolWater.lessThanEqual(0.5).or(isUpperBasin.greaterThan(0.5));
  If(needsShadowMarch, () => {
    const shOrigin = pHit.add(nGeom.mul(max(float(0.028), t.mul(0.003))));
    const ts = float(0.06).toVar();
    Loop(10, () => {
      const hs = float(sdf.westCanyonShadowSdf(shOrigin.add(sunDir.mul(ts)), swayAmp));
      sh.assign(min(sh, clamp(hs.mul(10.5).div(ts), float(0.0), float(1.0))));
      ts.addAssign(clamp(hs, float(0.048), float(1.25)));
      If(sh.lessThan(0.04).or(ts.greaterThan(9.5)), () => {
        Break();
      });
    });
  });

  const sunRadiance = mix(
    cBoneCalcite,
    mix(cSporeSulfur, cRealgarAmber, float(0.4)),
    float(0.32)
  ).mul(3.18);

  const litSurface = vec3(0.0).toVar();
  const fogReduce = float(0.0).toVar();

  // =========================================================================
  // BRANCH A: South-Caliber Water Optics (Havasu Travertine Pool + Gorge Rapids)
  // Zero solid material / micro-grain / 3-tap AO / accent SDF overhead on water!
  // =========================================================================
  If(isPoolWater.greaterThan(0.5), () => {
    const pWx = pHit.x;
    const pWz = pHit.z;

    If(isUpperBasin.greaterThan(0.5), () => {
      // --- A1. Sparkling Crystalline Havasu Travertine Plunge Pool (0 FBM calls!) ---
      const dImpVec = vec2(pWx.sub(FALL_UPPER_IMPACT_X), pWz.sub(FALL_UPPER_Z));
      const rImpact = length(dImpVec);
      const impDir = dImpVec.div(max(float(0.05), rImpact));

      // Dispersive concentric impact ripples radiating outward from plunge point
      const impEnv = float(bellTsl(rImpact.div(0.74)));
      const ripSlope = cos(rImpact.mul(30.0).sub(uTime.mul(7.8)))
        .mul(0.6)
        .add(cos(rImpact.mul(48.0).sub(uTime.mul(11.8))).mul(0.4))
        .mul(impEnv)
        .mul(0.046);

      // Directional outflow micro-swell drifting toward lower weir notch + hover ripple
      const flowX = sin(pWx.mul(12.2).sub(uTime.mul(2.5)).add(pWz.mul(5.8)))
        .mul(0.015)
        .add(cos(pWx.mul(21.4).add(pWz.mul(16.2)).sub(uTime.mul(3.9))).mul(0.011));
      const flowZ = cos(pWz.mul(13.1).sub(pWx.mul(7.2)).add(uTime.mul(2.2)))
        .mul(0.015)
        .add(sin(pWx.mul(18.2).sub(pWz.mul(20.4)).add(uTime.mul(3.6))).mul(0.011));

      const hoverDist = length(
        vec2(pWx.sub(WEST_POOL_X).sub(ptr.x.mul(0.28)), pWz.sub(WEST_POOL_Z).sub(ptr.y.mul(0.24)))
      );
      const hoverRip = cos(hoverDist.mul(22.0).sub(uTime.mul(6.2)))
        .mul(exp(hoverDist.mul(-2.2)))
        .mul(hoverW)
        .mul(0.02);

      const dWx = impDir.x.mul(ripSlope).add(flowX).add(hoverRip);
      const dWz = impDir.y.mul(ripSlope).add(flowZ).add(hoverRip.mul(0.75));
      const nWater = normalize(vec3(dWx.negate(), float(1.0), dWz.negate()));

      // Exact Snell refraction into 2-step terraced travertine bowl floor (n_air/n_water = 0.75)
      const cosI = clamp(dot(nWater, V), float(0.02), float(1.0));
      const sinT2 = max(float(0.0), float(1.0).sub(cosI.mul(cosI))).mul(0.5625);
      const cosT = sqrt(max(float(0.06), float(1.0).sub(sinT2)));
      const rdRefr = normalize(rd.mul(0.75).add(nWater.mul(float(0.75).mul(cosI).sub(cosT))));

      // Concave 2-tier terraced travertine submerged floor (shallow calcite step -> deep turquoise plunge bowl)
      const normR = clamp(rPoolCheck.div(WEST_POOL_INNER_R + 0.02), float(0.0), float(1.0));
      const outerShelfStep = smoothstep(float(0.64), float(0.76), normR);
      const geomDepth = mix(
        float(0.54).sub(normR.mul(normR).mul(0.24)),
        float(0.14).add(float(1.0).sub(normR).mul(0.11)),
        outerShelfStep
      );
      const invNegRy = float(1.0).div(max(float(0.22), rdRefr.y.negate()));
      const opticalPath = geomDepth.mul(min(invNegRy, float(2.6)));
      const pSub = pHit.add(rdRefr.mul(opticalPath));

      // Submerged banded travertine terraces + crisp sinter step rim highlight
      const subBand = sin(
        length(vec2(pSub.x.sub(WEST_POOL_X), pSub.z.sub(WEST_POOL_Z)))
          .mul(20.0)
          .add(pSub.y.mul(10.0))
      )
        .mul(0.5)
        .add(0.5);
      const stepLipLift = float(bellTsl(normR.sub(0.7).div(0.052))).mul(0.28);
      const subFloorAlbedo = mix(
        mix(cWarmKaolin.mul(0.86), cYellowOchre.mul(0.76), float(0.26).add(subBand.mul(0.22))),
        cBoneCalcite.mul(1.04),
        outerShelfStep.mul(0.36).add(stepLipLift)
      );

      // Vivid sunlit & shadowed (`sunRadiance * sh`) submerged terraces + sharp golden-aqua dual-interference caustics!
      const subCaustic = float(evalWestCaustic(vec2(pSub.x.mul(1.65), pSub.z.mul(1.65)), uTime));
      const causticTint = mix(cCeladon.mul(1.15), mix(cBoneCalcite, cSporeSulfur, float(0.32)), float(0.55));
      const subSunLight = sunRadiance
        .mul(sh)
        .mul(float(0.34).add(subCaustic.mul(1.42)))
        .add(causticTint.mul(subCaustic.mul(sh.mul(0.52).add(0.18))))
        .add(mix(cAzurite.mul(0.26), cVerdigris.mul(0.54), float(0.62)).mul(0.42));
      const subRadiant = subFloorAlbedo.mul(subSunLight);

      // Rich crystalline Havasu turquoise-emerald Beer-Lambert extinction (deepens aqua clarity, kills milky sage!)
      const poolExtinction = vec3(2.45, 0.44, 0.34);
      const poolTrans = exp(poolExtinction.mul(opticalPath.negate()));
      const havasuScatter = mix(cVerdigris.mul(0.46), mix(cAzurite.mul(0.36), cCeladon.mul(0.42), float(0.56)), float(0.32));
      const poolScatterLit = havasuScatter.mul(mix(vec3(0.34, 0.56, 0.62), sunRadiance.mul(0.36), sh));
      const refractedPool = subRadiant.mul(poolTrans).add(poolScatterLit.mul(vec3(1.0).sub(poolTrans)));

      // Delicate cellular aerated foam lace around plunge impact + faint weir drift streaks (0 FBM!)
      const foamW1 = sin(pWx.mul(36.0).add(pWz.mul(24.0)).sub(uTime.mul(5.6)));
      const foamW2 = cos(pWx.mul(-28.0).add(pWz.mul(38.0)).add(uTime.mul(4.8)));
      const foamW3 = sin(rImpact.mul(26.0).sub(uTime.mul(7.2)).add(foamW1.mul(1.45)));
      const foamCell = smoothstep(
        float(0.24),
        float(0.76),
        foamW1.mul(0.42).add(foamW2.mul(0.38)).add(foamW3.mul(0.2))
      );
      const plungeFoamLace = float(bellTsl(rImpact.div(0.27)))
        .mul(foamCell)
        .add(float(bellTsl(rImpact.div(0.12))).mul(0.86));
      const weirFoamStreak = float(bellTsl(pWz.sub(FALL_LOWER_Z).div(0.13)))
        .mul(smoothstep(float(FALL_UPPER_IMPACT_X), float(FALL_LOWER_LIP_X), pWx))
        .mul(smoothstep(float(0.5), float(0.86), foamW1.mul(0.5).add(foamW2.mul(0.5))))
        .mul(0.42);
      const foamMask = clamp(plungeFoamLace.add(weirFoamStreak), float(0.0), float(0.92));
      const foamLitCol = mix(cCeladon.mul(0.66), cBoneCalcite.mul(1.22), float(0.48).add(sh.mul(0.52)));

      const poolBody = mix(refractedPool, foamLitCol, foamMask);

      // Lean 8-Step Reflected Raymarch against `sdf.westCanyonShadowSdf` (sunlit red cliff + arch + cobalt sky!)
      const rdRefl = normalize(reflect(rd, nWater));
      const tR = float(0.06).toVar();
      const hitR = float(0.0).toVar();
      const dHitR = float(0.0).toVar();

      Loop(8, () => {
        const pR = pHit.add(rdRefl.mul(tR));
        const dR = float(sdf.westCanyonShadowSdf(pR, swayAmp));
        const epsR = max(float(0.016), tR.mul(0.004));
        If(dR.lessThan(epsR), () => {
          hitR.assign(1.0);
          dHitR.assign(dR);
          Break();
        });
        tR.addAssign(max(epsR, dR.mul(0.96)));
        If(tR.greaterThan(12.5), () => {
          Break();
        });
      });

      const reflCol = vec3(evalWestDesertSky(rdRefl, sunDir)).toVar();
      If(hitR.greaterThan(0.5), () => {
        const pR = pHit.add(rdRefl.mul(tR));
        const eR = max(float(0.016), tR.mul(0.005));
        const nR = normalize(
          vec3(
            float(sdf.westCanyonShadowSdf(pR.add(vec3(eR, 0.0, 0.0)), swayAmp)).sub(dHitR),
            float(sdf.westCanyonShadowSdf(pR.add(vec3(0.0, eR, 0.0)), swayAmp)).sub(dHitR),
            float(sdf.westCanyonShadowSdf(pR.add(vec3(0.0, 0.0, eR)), swayAmp)).sub(dHitR)
          )
        );
        const rStrat = sin(pR.y.mul(8.5).add(pR.z.mul(0.55))).mul(0.5).add(0.5);
        const rCliffCol = mix(
          mix(cHematiteRust.mul(0.76), cBurntSienna.mul(0.88), rStrat),
          cYellowOchre.mul(0.68),
          rStrat.mul(0.32)
        );
        const nearRimR = invSmoothstep(0.72, 0.94, float(sdf.evalWestBasinRadiusTsl(pR))).mul(
          invSmoothstep(WEST_POOL_WATER_Y + 0.14, WEST_POOL_WATER_Y + 0.3, pR.y)
        );
        const rAlb = mix(rCliffCol, cWarmKaolin.mul(0.86), nearRimR);

        const rNdotL = max(float(0.0), dot(nR, sunDir));
        const rSunLit = smoothstep(float(-2.15), float(0.55), pR.y).mul(0.64).add(0.36);
        const rLit = rAlb.mul(
          sunRadiance
            .mul(rNdotL.mul(rSunLit).mul(0.78))
            .add(cAzurite.mul(0.22))
            .add(cBurntSienna.mul(0.15))
        );
        const reflFallGlow = float(bellTsl(pR.z.sub(FALL_UPPER_Z).div(0.32)))
          .mul(float(bellTsl(pR.x.sub(FALL_UPPER_LIP_X + 0.16).div(0.35))))
          .mul(smoothstep(float(WEST_POOL_WATER_Y), float(FALL_UPPER_TOP_Y), pR.y));
        const rWithFall = mix(
          rLit,
          mix(cCeladon.mul(0.95), cBoneCalcite.mul(1.28), float(0.64)),
          reflFallGlow.mul(0.6)
        );

        const rFog = clamp(float(1.0).sub(exp(tR.mul(-0.045))), float(0.0), float(0.52));
        const rFogCol = mix(cWarmKaolin.mul(0.52), cAzurite.mul(0.46), float(0.48));
        reflCol.assign(mix(rWithFall, rFogCol, rFog));
      });

      // Physical dielectric Schlick Fresnel (F0 = 0.024, ceiling up to 0.88 — suppressed cleanly on foam!)
      const omW = float(1.0).sub(cosI);
      const omW2 = omW.mul(omW);
      const rawFresW = float(0.024).add(float(0.956).mul(omW2.mul(omW2).mul(omW)));
      const fresW = clamp(rawFresW.mul(1.14), float(0.05), float(0.88)).mul(
        float(1.0).sub(foamMask.mul(0.88))
      );

      // Crisp algebraic pow-256 golden desert sun sparkles on sunlit ripple facets!
      const hW = normalize(sunDir.add(V));
      const nh = max(float(0.0), dot(nWater, hW));
      const nh2 = nh.mul(nh);
      const nh4 = nh2.mul(nh2);
      const nh8 = nh4.mul(nh4);
      const nh16 = nh8.mul(nh8);
      const nh64 = nh16.mul(nh16).mul(nh16).mul(nh16);
      const nh256 = nh64.mul(nh64).mul(nh64).mul(nh64);
      const sunSparkle = mix(cBoneCalcite, cSporeSulfur, float(0.3))
        .mul(nh256.mul(3.45).add(nh16.mul(0.22)))
        .mul(sh)
        .mul(float(1.0).sub(foamMask.mul(0.75)));

      litSurface.assign(mix(poolBody, reflCol, fresW).add(sunSparkle));
    }).Else(() => {
      // --- A2. Organic `-6.4 m` Deep Gorge River Rapids (ZERO Parallel Zebra Stripes!) ---
      const riverCenterX = float(evalCanyonCurveXTsl(pWz));
      const rxRiv = pWx.sub(riverCenterX);

      // Multi-octave domain-warped organic river turbulence (non-parallel irrational flow vectors!)
      const flowAdv = pWz.sub(uTime.mul(2.25));
      const warpA = sin(pWx.mul(1.85).sub(pWz.mul(1.28)).add(uTime.mul(1.1))).mul(1.35);
      const warpB = cos(pWx.mul(1.42).add(pWz.mul(1.94)).sub(uTime.mul(1.35))).mul(1.35);

      const tW1 = sin(pWx.mul(3.1).add(flowAdv.mul(2.15)).add(warpA));
      const tW2 = cos(pWx.mul(-4.7).add(flowAdv.mul(3.65)).add(warpB));
      const tW3 = sin(pWx.mul(8.6).sub(flowAdv.mul(5.8)).add(tW1.mul(1.85)));
      const tW4 = cos(pWx.mul(-13.4).add(flowAdv.mul(9.6)).add(tW2.mul(1.75)));
      const tW5 = sin(pWx.mul(21.5).add(flowAdv.mul(14.8)).sub(tW3.mul(1.4)));

      // Choppier multi-scale turbulent wave normals breaking up flat specular teal planes!
      const dRx = tW1.mul(0.055).add(tW2.mul(0.048)).add(tW3.mul(0.038)).add(tW4.mul(0.026)).add(tW5.mul(0.016));
      const dRz = tW2.mul(0.052).sub(tW1.mul(0.042)).add(tW4.mul(0.036)).sub(tW3.mul(0.024)).add(tW5.mul(0.015));
      const nRiver = normalize(vec3(dRx.negate(), float(1.0), dRz.negate()));

      // Crisp cellular organic froth mask (isotropic warped bubbles/lace — zero straight lines!)
      const cellA = float(1.0).sub(abs(tW2.add(tW3).mul(0.5)));
      const cellB = float(1.0).sub(abs(tW3.sub(tW4).mul(0.5)));
      const cellFroth = smoothstep(float(0.46), float(0.92), cellA.mul(cellA).mul(0.58).add(cellB.mul(cellB).mul(0.52)));
      const fineFroth = smoothstep(float(0.18), float(0.82), tW4.mul(0.55).add(tW5.mul(0.45)).mul(0.5).add(0.5));

      // 1. Lower-waterfall plunge boil at `(FALL_LOWER_LIP_X + FALL_LOWER_ARC_DX, FALL_LOWER_Z)` + downstream eddy wake
      const lowerImpactX = float(FALL_LOWER_LIP_X + FALL_LOWER_ARC_DX);
      const qLow = vec2(pWx.sub(lowerImpactX), pWz.sub(FALL_LOWER_Z));
      const dLowPlunge = length(qLow);
      const dLowTrail = length(vec2(qLow.x.mul(1.85), max(float(0.0), qLow.y).mul(0.52).add(min(float(0.0), qLow.y).mul(2.4))));
      const lowerPlungeFoam = float(bellTsl(dLowPlunge.div(0.42)))
        .mul(fineFroth.mul(0.65).add(0.35))
        .add(float(bellTsl(dLowTrail.div(0.68))).mul(cellFroth).mul(0.75));

      // 2. Organic bow-wave collars & turbulent V-wake tails anchored to all 4 sculpted SDF river boulders!
      const evalBoulderWake = (bx: number, bz: number, rad: number) => {
        const dxB = pWx.sub(bx);
        const dzB = pWz.sub(bz);
        const rB = length(vec2(dxB, dzB));
        const collar = float(bellTsl(rB.sub(rad).div(0.18))).mul(fineFroth.mul(0.68).add(0.32));
        // Downstream V-wake fanning gently behind each boulder along +Z
        const wakeZ = smoothstep(float(-0.12), float(0.28), dzB).mul(invSmoothstep(0.65, 1.85, dzB));
        const wakeSpread = float(rad * 0.72).add(max(float(0.0), dzB).mul(0.28));
        const wakeX = float(bellTsl(dxB.div(wakeSpread)));
        return clamp(collar.mul(0.85).add(wakeZ.mul(wakeX).mul(cellFroth).mul(0.78)), float(0.0), float(1.0));
      };
      const boulderWakes = max(
        max(evalBoulderWake(-0.92, 3.65, 0.36), evalBoulderWake(-1.24, 5.45, 0.42)),
        max(evalBoulderWake(0.36, 6.75, 0.44), evalBoulderWake(-0.44, 8.85, 0.48))
      );

      // 3. Irregular canyon-bank eddy froth + sparse organic mid-stream whitecaps (never striped bars!)
      const bankEddy = smoothstep(float(1.12), float(1.78), abs(rxRiv).add(warpA.mul(0.16))).mul(cellFroth).mul(0.68);
      const midRapidPatch = smoothstep(float(0.55), float(0.92), tW1.mul(0.5).add(0.5))
        .mul(cellFroth)
        .mul(fineFroth)
        .mul(0.34);

      const rapidsFoam = clamp(
        max(lowerPlungeFoam.mul(0.92), max(boulderWakes.mul(0.88), max(bankEddy, midRapidPatch))),
        float(0.0),
        float(0.88)
      );

      // Rich canyon river depth: deep azurite-malachite channel shoaling into warm ochre-sienna rocky banks
      const shallowEdge = smoothstep(float(0.9), float(1.72), abs(rxRiv).add(warpB.mul(0.12)));
      const riverDeep = mix(cAzurite.mul(0.26), cVerdigris.mul(0.38), float(0.58).add(tW1.mul(0.12)));
      const riverShoal = mix(cVerdigris.mul(0.42), cYellowOchre.mul(0.32), float(0.42));
      const riverBase = mix(riverDeep, riverShoal, shallowEdge.mul(0.62));

      // Golden slot-canyon sun-slit slicing down onto river center & lower plunge zone
      const sunSlitCenter = riverCenterX.add(sunDir.x.mul(1.45));
      const inRiverSunSlit = float(bellTsl(pWx.sub(sunSlitCenter).div(1.28))).mul(
        smoothstep(float(1.4), float(3.8), pWz)
      );
      const riverFoamCol = mix(
        mix(cCeladon.mul(0.56), cBoneCalcite.mul(0.74), float(0.56)),
        cBoneCalcite.mul(1.14),
        inRiverSunSlit.mul(0.72)
      );
      const riverBody = mix(
        riverBase.mul(float(0.78).add(inRiverSunSlit.mul(0.58))),
        riverFoamCol,
        rapidsFoam
      );

      // Richer stratified canyon-wall & narrow cobalt sky-slit Fresnel reflections (up to 0.78!)
      const cosIRiv = clamp(dot(nRiver, V), float(0.02), float(1.0));
      const omR = float(1.0).sub(cosIRiv);
      const omR2 = omR.mul(omR);
      const fresRiv = clamp(
        float(0.04).add(float(0.92).mul(omR2.mul(omR2).mul(omR))).mul(1.08),
        float(0.14),
        float(0.78)
      ).mul(float(1.0).sub(rapidsFoam.mul(0.84)));

      const rdReflRiv = normalize(reflect(rd, nRiver));
      const rivEnvRefl = vec3(evalCanyonEnv(rdReflRiv, float(0.14), sunDir));
      const rivWallBounce = mix(cHematiteRust.mul(0.32), cBurntSienna.mul(0.44), clamp(rdReflRiv.y.mul(1.8), float(0.0), float(1.0)));
      const skyRibbonRefl = vec3(evalWestDesertSky(rdReflRiv, sunDir))
        .mul(smoothstep(float(0.3), float(0.72), rdReflRiv.y))
        .mul(invSmoothstep(0.16, 0.52, abs(rdReflRiv.x)));
      const rivReflFinal = mix(rivEnvRefl.mul(0.85).add(rivWallBounce.mul(0.32)), skyRibbonRefl.mul(1.12), float(0.36));

      // Crisp golden slot-canyon sun-slit glints sparkling on choppy river riffles!
      const hRiv = normalize(sunDir.add(V));
      const nhR = max(float(0.0), dot(nRiver, hRiv));
      const nhR2 = nhR.mul(nhR);
      const nhR4 = nhR2.mul(nhR2);
      const nhR8 = nhR4.mul(nhR4);
      const nhR16 = nhR8.mul(nhR8);
      const nhR64 = nhR16.mul(nhR16).mul(nhR16).mul(nhR16);
      const nhR256 = nhR64.mul(nhR64).mul(nhR64).mul(nhR64);
      const rivSunGlints = mix(cBoneCalcite, cSporeSulfur, float(0.34))
        .mul(nhR256.mul(2.8).add(nhR16.mul(0.24)))
        .mul(float(0.28).add(inRiverSunSlit.mul(0.95)))
        .mul(float(1.0).sub(rapidsFoam.mul(0.68)));

      litSurface.assign(mix(riverBody, rivReflFinal, fresRiv).add(rivSunGlints));
    });
  }).Else(() => {
    // =========================================================================
    // BRANCH B: 6-Material Solid Surface Craft + Emissive Sanctuary Braziers
    // =========================================================================
    const dTimberPart = parts.y;
    const dIronPart = parts.z;
    const dLimePart = parts.w;
    const absXHit = abs(pHit.x);

    // Lazily guard `ctx.accents` strictly to bridge/capstan, travertine grotto, and Petra sanctuary zones!
    // Skips 100% of `westCanyonAccents` SDF calls across open canyon cliffs, rock arch & upper rear cliff (~70% of hits)!
    const nearCapstanBronze = pHit.z
      .lessThan(1.38)
      .and(absXHit.lessThan(1.42))
      .and(pHit.y.greaterThan(-2.05))
      .and(pHit.y.lessThan(-0.4));
    const nearBridgeBronze = absXHit
      .lessThan(1.18)
      .and(pHit.z.greaterThan(0.7))
      .and(pHit.z.lessThan(11.6))
      .and(pHit.y.greaterThan(-2.55))
      .and(pHit.y.lessThan(-0.35));
    const nearTravertine = pHit.x
      .lessThan(-1.05)
      .and(pHit.z.greaterThan(2.5))
      .and(pHit.z.lessThan(5.85))
      .and(pHit.y.greaterThan(-3.7))
      .and(pHit.y.lessThan(-1.3));
    const nearSanctuaryOrFarAnchor = pHit.z
      .greaterThan(10.75)
      .and(absXHit.lessThan(2.35))
      .and(pHit.y.greaterThan(-2.1))
      .and(pHit.y.lessThan(1.05));
    const needsAccents = nearCapstanBronze
      .or(nearBridgeBronze)
      .or(nearTravertine)
      .or(nearSanctuaryOrFarAnchor);

    const accentsVec = vec4(1e4, 1e4, 1e4, 1e4).toVar();
    If(needsAccents, () => {
      accentsVec.assign(vec4(ctx.accents));
    });

    const dBronzePart = accentsVec.x;
    const dTravPart = accentsVec.y;
    const dSanctPart = accentsVec.z;
    const dBrazierPart = accentsVec.w;

    // Sanctuary braziers: upper bowl/flame (>= WEST_BRAZIER_Y - 0.055) glows as live embers,
    // while any lower tripod/pedestal stem inside `dBrazierPart` routes into burnished bronze!
    const isBrazierRaw = float(invSmoothstep(0.002, 0.008, dBrazierPart.sub(dTotal)));
    const isEmberCore = isBrazierRaw.mul(
      smoothstep(float(WEST_BRAZIER_Y - 0.062), float(WEST_BRAZIER_Y - 0.018), pHit.y)
    );
    const isBrazierMetal = isBrazierRaw.mul(float(1.0).sub(isEmberCore));

    // Bronze takes priority over Iron so collars/turnbuckles/rivets win even if unioned in `dIron`
    const isBronzeRaw = max(float(invSmoothstep(0.0015, 0.006, dBronzePart.sub(dTotal))), isBrazierMetal);
    const isBronze = isBronzeRaw.mul(float(1.0).sub(isEmberCore));

    const mAfterBronze = max(isEmberCore, isBronze);
    const isIron = float(invSmoothstep(0.0015, 0.006, dIronPart.sub(dTotal))).mul(
      float(1.0).sub(mAfterBronze)
    );

    const mAfterIron = max(mAfterBronze, isIron);
    const isTimber = float(invSmoothstep(0.0015, 0.006, dTimberPart.sub(dTotal))).mul(
      float(1.0).sub(mAfterIron)
    );

    const mAfterTimber = max(mAfterIron, isTimber);
    // Travertine & Sanctuary take priority over generic Limestone (dressed rim flagstone)
    const isTravertine = float(invSmoothstep(0.0018, 0.0065, dTravPart.sub(dTotal))).mul(
      float(1.0).sub(mAfterTimber)
    );
    const mAfterTrav = max(mAfterTimber, isTravertine);
    const isSanctuary = float(invSmoothstep(0.0018, 0.0065, dSanctPart.sub(dTotal))).mul(
      float(1.0).sub(mAfterTrav)
    );
    const mAfterSanct = max(mAfterTrav, isSanctuary);
    const isFlagstone = float(invSmoothstep(0.0018, 0.0065, dLimePart.sub(dTotal))).mul(
      float(1.0).sub(mAfterSanct)
    );
    const isSandstone = clamp(
      float(1.0).sub(max(mAfterSanct, isFlagstone)),
      float(0.0),
      float(1.0)
    );
    const isAnyMetal = clamp(max(isIron, isBronze), float(0.0), float(1.0));

    // Single Primary 3D FBM Tap (skipped on pure iron/bronze/embers for maximum Metal FPS!)
    const macroGrain = float(0.5).toVar();
    If(isAnyMetal.lessThan(0.92).and(isEmberCore.lessThan(0.92)), () => {
      macroGrain.assign(mineralToothFbm(pHit, float(2.8)));
    });

    // Multi-scale irrational-angle 3D micro-grain + fine quartz-sandstone grit (`freq 55-108 rad/m`)
    // Exact analytical 3D spatial gradients guarantee razor-sharp relief on ±X walls, ±Y decks & ±Z facades!
    const ph1 = dot(pHit, vec3(19.31, 14.73, 17.11)).add(macroGrain.mul(2.1));
    const ph2 = dot(pHit, vec3(-16.79, 23.47, 13.83)).sub(macroGrain.mul(1.8));
    const ph3 = dot(pHit, vec3(13.43, -18.17, 25.63)).add(macroGrain.mul(1.6));
    const mg1 = sin(ph1);
    const mg2 = cos(ph2);
    const mg3 = sin(ph3);

    // High-frequency crisp sandstone quartz tooth (`freq 57-105 rad/m`) domain-warped by mg1..3
    const ph4 = dot(pHit, vec3(57.3, -43.1, 51.7)).add(mg1.mul(1.25));
    const ph5 = dot(pHit, vec3(-79.4, 94.6, -68.2)).add(mg2.mul(1.25));
    const ph6 = dot(pHit, vec3(103.5, 81.2, -91.8)).add(mg3.mul(1.15));
    const mg4 = sin(ph4);
    const mg5 = cos(ph5);
    const mg6 = sin(ph6);

    const microField = clamp(
      mg1
        .mul(0.2)
        .add(mg2.mul(0.18))
        .add(mg3.mul(0.16))
        .add(mg4.mul(0.2))
        .add(mg5.mul(0.15))
        .add(mg6.mul(0.11))
        .mul(0.5)
        .add(0.5),
      float(0.0),
      float(1.0)
    );

    const distDamp = exp(t.mul(-0.075));
    const fineDistDamp = exp(t.mul(-0.145));

    // Normalized 3D spatial gradient combining medium mineral grain + crisp close-up quartz grit
    const medGrad3D = vec3(0.65, 0.49, 0.57)
      .mul(cos(ph1))
      .sub(vec3(-0.52, 0.73, 0.43).mul(sin(ph2)))
      .add(vec3(0.39, -0.53, 0.75).mul(cos(ph3)));
    const fineGritGrad3D = vec3(0.65, -0.49, 0.58)
      .mul(cos(ph4))
      .sub(vec3(-0.56, 0.67, -0.48).mul(sin(ph5)).mul(0.82))
      .add(vec3(0.64, 0.5, -0.57).mul(cos(ph6)).mul(0.68))
      .mul(fineDistDamp);
    const microGrad3D = medGrad3D.mul(0.52).add(fineGritGrad3D.mul(0.92));

    // -----------------------------------------------------------------------
    // Material 1: Razor-Crisp Stratified Navajo / Petra Sandstone + Wet Grotto Splash Varnish
    // (Eliminates blurry cream-and-brown cow-spot clouds & right-wall wood-grain rings!)
    // -----------------------------------------------------------------------
    // Gentle geological tectonic dip ONLY (<= 6 cm macroGrain warp — 7.6x tighter than before!)
    const strataDip = sin(pHit.z.mul(0.22).add(pHit.x.mul(0.17)))
      .mul(0.13)
      .add(macroGrain.sub(0.5).mul(0.06));
    const yStrat = pHit.y.add(strataDip);

    // Crisp multi-frequency horizontal sedimentary bedding (6-18 sharp sub-layers per meter!)
    const bedBroad = sin(yStrat.mul(5.4)).mul(0.5).add(0.5);
    const bedMedPhase = yStrat.mul(16.8).add(sin(yStrat.mul(5.4)).mul(0.52));
    const bedMed = sin(bedMedPhase).mul(0.5).add(0.5);
    const bedFinePhase = yStrat.mul(41.0).add(pHit.z.mul(1.2)).add(macroGrain.mul(0.68));
    const bedFine = sin(bedFinePhase).mul(0.5).add(0.5);
    const bedMicroPhase = yStrat.mul(86.0).add(pHit.x.mul(1.6)).add(pHit.z.mul(1.5));
    const bedMicro = sin(bedMicroPhase).mul(0.5).add(0.5);

    // Stepped horizontal sedimentary bedding-plane ledges (sharp micro-recess creases!)
    const shelfFrac1 = fract(yStrat.mul(3.4).add(1024.0));
    const shelfCrease1 = smoothstep(float(0.88), float(0.988), shelfFrac1);
    const shelfFrac2 = fract(yStrat.mul(11.2).add(1024.0));
    const shelfCrease2 = smoothstep(float(0.84), float(0.982), shelfFrac2);
    const shelfEdgeSlope = shelfCrease1.mul(0.17).add(shelfCrease2.mul(0.095));

    // Clean subtle vertical rock cleavage fracture joints (broken organically, zero wallpaper stripes)
    const jointA = pHit.z
      .mul(1.65)
      .add(pHit.x.mul(0.68))
      .add(macroGrain.mul(0.55))
      .add(sin(pHit.y.mul(0.6)).mul(0.12));
    const jointB = pHit.x
      .mul(2.1)
      .sub(pHit.z.mul(0.82))
      .add(macroGrain.mul(0.5))
      .sub(cos(pHit.y.mul(0.7)).mul(0.1));
    const fracSinA = abs(sin(jointA));
    const fracSinB = abs(sin(jointB));
    const vertFracture = clamp(
      exp(fracSinA.mul(fracSinA).mul(-190.0))
        .mul(smoothstep(float(0.46), float(0.82), macroGrain))
        .add(
          exp(fracSinB.mul(fracSinB).mul(-210.0)).mul(
            smoothstep(float(0.5), float(0.86), float(1.0).sub(macroGrain))
          )
        ),
      float(0.0),
      float(1.0)
    );

    // Restrained narrow vertical manganese desert-varnish seepage streaks (zero cloudy blobs!)
    const steepWallMask = float(invSmoothstep(0.28, 0.64, abs(nGeom.y)));
    const inArchZone = float(bellTsl(pHit.z.sub(WEST_ARCH_Z).div(0.95))).mul(
      smoothstep(float(-0.25), float(0.35), pHit.y)
    );
    const varnishStreak = smoothstep(
      float(0.68),
      float(0.94),
      sin(pHit.z.mul(3.4).add(pHit.x.mul(3.8)).add(macroGrain.mul(1.8)))
        .mul(0.5)
        .add(0.5)
        .mul(cos(pHit.z.mul(6.2).sub(pHit.x.mul(4.9)).add(pHit.y.mul(0.18))).mul(0.5).add(0.5))
    );
    const dryDesertVarnish = varnishStreak
      .mul(steepWallMask)
      .mul(float(1.0).sub(inArchZone.mul(0.75)))
      .mul(smoothstep(float(0.42), float(0.82), macroGrain));

    // Glossy dark wet splash varnish on the grotto rock wall directly behind the upper waterfall & lower weir!
    const upperSplashZ = float(bellTsl(pHit.z.sub(FALL_UPPER_Z).div(0.68)));
    const upperSplashX = float(invSmoothstep(-2.45, -1.55, pHit.x));
    const upperSplashY = smoothstep(
      float(WEST_POOL_WATER_Y - 0.45),
      float(WEST_POOL_WATER_Y + 0.05),
      pHit.y
    ).mul(invSmoothstep(FALL_UPPER_TOP_Y - 0.08, FALL_UPPER_TOP_Y + 0.34, pHit.y));
    const upperSplashZone = upperSplashZ.mul(upperSplashX).mul(upperSplashY);

    const lowerSplashZ = float(bellTsl(pHit.z.sub(FALL_LOWER_Z).div(0.46)));
    const lowerSplashX = smoothstep(float(-2.35), float(-1.72), pHit.x).mul(
      invSmoothstep(-1.42, -1.05, pHit.x)
    );
    const lowerSplashY = float(invSmoothstep(WEST_POOL_WATER_Y - 0.05, WEST_POOL_WATER_Y + 0.12, pHit.y));
    const lowerSplashZone = lowerSplashZ.mul(lowerSplashX).mul(lowerSplashY);

    const wetCliffSplash = clamp(
      max(upperSplashZone, lowerSplashZone.mul(0.88)).mul(float(0.78).add(macroGrain.mul(0.28))),
      float(0.0),
      float(1.0)
    );
    const grottoMoss = smoothstep(float(0.22), float(0.56), wetCliffSplash)
      .mul(invSmoothstep(0.64, 0.94, wetCliffSplash))
      .mul(smoothstep(float(0.48), float(0.84), macroGrain.mul(0.6).add(microField.mul(0.4))));

    // Cohesive, tight Navajo/Petra red-rock mineral gamut (burnt sienna, terracotta rose, warm sandstone ochre, hematite rust — ZERO bright cream clouds!)
    const bedHematite = mix(cHematiteRust.mul(0.78), cRawUmber.mul(0.58), float(0.26));
    const bedSienna = mix(cBurntSienna.mul(0.94), cHematiteRust.mul(0.82), float(0.22));
    const bedRose = mix(
      mix(cBurntSienna.mul(0.86), cCinnabar.mul(0.58), float(0.24)),
      cWarmKaolin.mul(0.56),
      float(0.14)
    );
    const bedSandOchre = mix(cBurntSienna.mul(0.78), cYellowOchre.mul(0.66), float(0.44));

    const strataCore = mix(bedSienna, bedRose, smoothstep(float(0.24), float(0.76), bedBroad));
    const strataBanded = mix(
      mix(bedHematite, strataCore, smoothstep(float(0.18), float(0.72), bedMed)),
      bedSandOchre,
      smoothstep(float(0.54), float(0.9), bedMed).mul(0.58)
    );
    const strataLaminated = mix(
      strataBanded,
      mix(bedSandOchre.mul(1.06), bedHematite.mul(0.92), bedMicro),
      bedFine.mul(0.24).add(bedMicro.mul(0.14))
    )
      .mul(float(1.0).sub(shelfCrease1.mul(0.26)).sub(shelfCrease2.mul(0.14)))
      .mul(float(1.0).sub(vertFracture.mul(0.36)))
      .add(cWarmKaolin.mul(microField.sub(0.5).mul(0.068)));

    const manganeseCol = mix(cRawUmber.mul(0.22), cAzurite.mul(0.2), float(0.28));
    const varnishedStone = mix(strataLaminated, manganeseCol, dryDesertVarnish.mul(0.32));
    const mossedStone = mix(
      varnishedStone,
      mix(cMoss.mul(0.38), cRawUmber.mul(0.3), float(0.38)),
      grottoMoss.mul(0.4)
    );
    // Physical wet-stone index matching: darkens reflectance AND deepens iron-oxide chroma behind waterfall
    const wetStoneDeep = mossedStone.mul(mossedStone.mul(0.62).add(vec3(0.36, 0.29, 0.26)));
    const sandstoneAlbedo = mix(mossedStone, wetStoneDeep, wetCliffSplash.mul(0.76));

    // -----------------------------------------------------------------------
    // Material 2: Calcified Pamukkale / Havasu Travertine Rimstone (`isTravertine`)
    // -----------------------------------------------------------------------
    const sinterBandA = sin(pHit.y.mul(32.0).add(macroGrain.mul(1.8)).add(rPoolCheck.mul(5.8)))
      .mul(0.5)
      .add(0.5);
    const sinterBandB = cos(pHit.y.mul(68.0).sub(rPoolCheck.mul(12.0)).add(microField.mul(2.2)))
      .mul(0.5)
      .add(0.5);
    const sinterPore = smoothstep(float(0.64), float(0.92), float(1.0).sub(microField));

    const travCream = mix(cWarmKaolin.mul(0.94), cBoneCalcite.mul(1.04), sinterBandA.mul(0.62).add(0.2));
    const travOchreLayer = mix(cYellowOchre.mul(0.72), cBurntSienna.mul(0.52), float(0.28));
    const travDryBase = mix(
      travCream,
      travOchreLayer,
      smoothstep(float(0.52), float(0.92), sinterBandB).mul(0.32)
    ).mul(float(1.0).sub(sinterPore.mul(0.18)));

    // FIXED Capillary `wetRimMask` straddling `WEST_POOL_WATER_Y` (-0.02..+0.045 m) — NOT 1.0 everywhere!
    // Plus glossy dark wet spillway runoff streak below the recessed weir notch (FALL_LOWER_LIP_X, FALL_LOWER_Z)!
    const innerRimProximity = float(
      invSmoothstep(WEST_POOL_INNER_R - 0.02, WEST_POOL_INNER_R + 0.11, rPoolCheck)
    );
    const capillaryBand = float(invSmoothstep(WEST_POOL_WATER_Y + 0.005, WEST_POOL_WATER_Y + 0.045, pHit.y));
    const innerWaterlineWet = innerRimProximity.mul(capillaryBand);

    const weirRunoffWet = float(bellTsl(pHit.z.sub(FALL_LOWER_Z).div(FALL_LOWER_WEIR_HALF_Z * 1.55)))
      .mul(smoothstep(float(FALL_LOWER_LIP_X - 0.28), float(FALL_LOWER_LIP_X - 0.03), pHit.x))
      .mul(invSmoothstep(WEST_POOL_WATER_Y + 0.014, WEST_POOL_WATER_Y + 0.052, pHit.y));

    const backSplashWet = float(
      bellTsl(length(vec2(pHit.x.sub(FALL_UPPER_IMPACT_X), pHit.z.sub(FALL_UPPER_Z))).div(0.55))
    ).mul(invSmoothstep(WEST_POOL_WATER_Y + 0.04, WEST_POOL_WATER_Y + 0.14, pHit.y));

    const travWetMask = clamp(
      max(innerWaterlineWet, max(weirRunoffWet, backSplashWet.mul(0.72))),
      float(0.0),
      float(1.0)
    );

    // Crisp dry white calcite mineral tide-line efflorescence right above waterline (+0.022..+0.054 m)
    const calciteTideLine = float(bellTsl(pHit.y.sub(WEST_POOL_WATER_Y + 0.036).div(0.016)))
      .mul(max(innerRimProximity, weirRunoffWet.mul(0.85)))
      .mul(smoothstep(float(0.28), float(0.78), microField));

    const travWithTide = mix(travDryBase, cBoneCalcite.mul(1.12), calciteTideLine.mul(0.65));
    const travWetTone = mix(
      travWithTide.mul(0.52),
      mix(cRawUmber.mul(0.46), cCeladon.mul(0.44), float(0.42)),
      float(0.32)
    );
    const travertineAlbedo = mix(travWithTide, travWetTone, travWetMask.mul(0.78));

    // -----------------------------------------------------------------------
    // Material 3: Carved Rose-Sandstone Petra Sanctuary (`isSanctuary`) & Rim Flagstone (`isFlagstone`)
    // -----------------------------------------------------------------------
    const alongStone = abs(nGeom.z).greaterThan(abs(nGeom.x)).select(pHit.x, pHit.z);
    const blkU = alongStone.mul(1.28).add(1024.0);
    const blkV = abs(nGeom.y).greaterThan(0.75).select(pHit.z, pHit.y).mul(1.92).add(1024.0);
    const blkRowShift = fract(floor(blkV).mul(0.5).add(1024.0));
    const uBlk = fract(blkU.add(blkRowShift).add(1024.0));
    const vBlk = fract(blkV);
    const blkTint = fract(abs(sin(floor(blkU).mul(19.7).add(floor(blkV).mul(53.3))).mul(43758.5453)));

    const jointU = smoothstep(float(0.474), float(0.496), abs(uBlk.sub(0.5)));
    const jointV = smoothstep(float(0.468), float(0.495), abs(vBlk.sub(0.5)));
    const ashlarJoint = max(jointU, jointV);

    // Hand-dressed diagonal drove-chisel tooling striations across rose-sandstone Petra blocks
    const chiselPhase = alongStone.mul(44.0).add(pHit.y.mul(28.0)).add(blkTint.mul(6.28));
    const chiselTooth = sin(chiselPhase).mul(0.5).add(0.5);

    // Suppress block mortar on curved fluted Petra columns & sculpted pediment/urn moldings
    const isColumnZone = isSanctuary
      .mul(smoothstep(float(-1.3), float(-1.22), pHit.y))
      .mul(invSmoothstep(-0.34, -0.26, pHit.y))
      .mul(invSmoothstep(WEST_SANCTUARY_FACE_Z + 0.08, WEST_SANCTUARY_FACE_Z + 0.22, pHit.z));
    const sanctJoint = ashlarJoint.mul(float(1.0).sub(isColumnZone.mul(0.92)));

    // Authentic Wadi Musa rose-sandstone mineral bands flowing continuously from the surrounding cliff
    const petraVein = sin(pHit.y.mul(6.2).add(pHit.x.mul(0.45)).add(macroGrain.mul(0.55)))
      .mul(0.5)
      .add(0.5);
    const petraRoseWarm = mix(
      mix(cWarmKaolin.mul(0.86), cYellowOchre.mul(0.76), float(0.28).add(blkTint.mul(0.1))),
      mix(cBurntSienna.mul(0.82), cCinnabar.mul(0.56), float(0.24)),
      float(0.32).add(petraVein.mul(0.14))
    );
    const petraChiseled = mix(
      petraRoseWarm,
      cBoneCalcite.mul(0.94),
      chiselTooth.mul(0.14).add(microField.mul(0.08))
    );

    // Dentil shadow accent along Petra entablature cornice
    const inDentilBand = isSanctuary
      .mul(smoothstep(float(-0.22), float(-0.2), pHit.y))
      .mul(invSmoothstep(-0.15, -0.135, pHit.y))
      .mul(invSmoothstep(1.68, 1.76, absXHit));
    const dentilTooth = smoothstep(float(0.35), float(0.75), sin(pHit.x.mul(36.0)).mul(0.5).add(0.5));
    const sanctuaryAlbedo = mix(petraChiseled, cRawUmber.mul(0.28), sanctJoint.mul(0.48)).mul(
      float(1.0).sub(inDentilBand.mul(dentilTooth).mul(0.45))
    );

    // Foreground cliffhead & bridge-abutment dressed desert flagstone slabs
    const flagBase = mix(
      mix(cWarmKaolin.mul(0.88), cYellowOchre.mul(0.76), float(0.24).add(blkTint.mul(0.14))),
      cBoneCalcite.mul(0.96),
      clamp(
        float(0.38).add(microField.sub(0.5).mul(0.22)).add(chiselTooth.mul(0.12)),
        float(0.14),
        float(0.78)
      )
    );
    const flagstoneAlbedo = mix(flagBase, cRawUmber.mul(0.28), ashlarJoint.mul(0.54));

    // -----------------------------------------------------------------------
    // Material 4: Weathered Split-Grain Desert-Cedar Bridge Planks (`isTimber`)
    // -----------------------------------------------------------------------
    const sSpanHit = clamp(pHit.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
    const bxHit = pHit.x.sub(sin(sSpanHit.mul(Math.PI)).mul(swayAmp));
    const plankCoord = pHit.z.sub(WEST_BRIDGE_Z0).div(PLANK_PITCH).add(1024.5);
    const plankIdx = floor(plankCoord);
    const plankFracZ = fract(plankCoord).sub(0.5);
    const plankVar = fract(abs(sin(plankIdx.mul(37.19)).mul(43758.5453)));
    const plankWarm = fract(abs(sin(plankIdx.mul(91.73).add(7.1)).mul(43758.5453)));

    const grainPhaseX = bxHit
      .mul(5.8)
      .add(plankFracZ.mul(22.0))
      .add(macroGrain.mul(1.4))
      .add(plankVar.mul(6.28));
    const woodRing = sin(
      grainPhaseX.mul(3.4).add(sin(bxHit.mul(2.1).add(plankWarm.mul(4.0))).mul(2.2))
    )
      .mul(0.5)
      .add(0.5);
    const woodSplinter = sin(plankFracZ.mul(96.0).add(bxHit.mul(6.5)).add(mg1.mul(1.4)))
      .mul(0.5)
      .add(0.5);

    const footWear = float(invSmoothstep(0.16, 0.52, abs(bxHit)));
    const isPlankTop = smoothstep(float(0.55), float(0.85), nGeom.y);
    const plankBevelCrevice = smoothstep(float(0.39), float(0.49), abs(plankFracZ));
    const ironBoltStain = smoothstep(float(0.46), float(0.62), abs(bxHit));

    const cedarHeart = mix(cRawUmber.mul(0.44), cBurntSienna.mul(0.36), plankWarm.mul(0.45));
    const cedarBleached = mix(
      cWarmKaolin.mul(0.74),
      cBoneCalcite.mul(0.82),
      plankVar.mul(0.52).add(0.25)
    );
    const cedarTop = mix(
      cedarHeart,
      cedarBleached,
      clamp(
        float(0.24).add(footWear.mul(0.44)).add(woodRing.mul(0.18)).add(plankVar.mul(0.16)),
        float(0.0),
        float(0.92)
      )
    );
    const cedarSide = mix(cRawUmber.mul(0.24), cedarHeart.mul(0.82), woodRing.mul(0.45));
    const timberAlbedo = mix(
      mix(cedarSide, cedarTop, isPlankTop).mul(float(1.0).sub(woodSplinter.mul(0.1))),
      cRawUmber.mul(0.14),
      clamp(plankBevelCrevice.mul(0.58).add(ironBoltStain.mul(0.32)), float(0.0), float(0.78))
    );

    const dielAlbedo = mix(
      mix(
        mix(mix(sandstoneAlbedo, flagstoneAlbedo, isFlagstone), sanctuaryAlbedo, isSanctuary),
        travertineAlbedo,
        isTravertine
      ),
      timberAlbedo,
      isTimber
    );

    // -----------------------------------------------------------------------
    // True 3D Tangent-Projected Micro-Normals Across ALL 6 Solid Materials
    // (Sharp horizontal Navajo bedding-step ridges + fine quartz grit + chisel/wood/peen!)
    // -----------------------------------------------------------------------
    const sandstoneLedgeY = cos(bedMedPhase)
      .mul(0.068)
      .add(cos(bedFinePhase).mul(0.088))
      .add(cos(bedMicroPhase).mul(0.048).mul(fineDistDamp))
      .add(shelfEdgeSlope);
    const sandstoneBump = microGrad3D
      .mul(0.095)
      .add(
        vec3(
          cos(jointA).mul(vertFracture).mul(0.13),
          sandstoneLedgeY,
          sin(jointB).mul(vertFracture).mul(0.13)
        )
      )
      .mul(float(1.0).sub(wetCliffSplash.mul(0.52)))
      .mul(isSandstone);

    const travertineBump = microGrad3D
      .mul(0.068)
      .add(vec3(float(0.0), cos(pHit.y.mul(32.0).add(macroGrain.mul(1.8))).mul(0.052), float(0.0)))
      .mul(float(1.0).sub(travWetMask.mul(0.58)))
      .mul(isTravertine);

    const stoneCarveBump = microGrad3D
      .mul(0.032)
      .add(
        vec3(
          cos(chiselPhase).mul(0.034),
          sin(vBlk.mul(TWO_PI)).mul(jointV).mul(0.16),
          cos(chiselPhase).mul(0.034)
        )
      )
      .mul(max(isSanctuary, isFlagstone));

    const timberBump = vec3(
      mg1.mul(0.016),
      float(0.0),
      cos(grainPhaseX.mul(3.4))
        .mul(0.052)
        .add(cos(plankFracZ.mul(96.0).add(bxHit.mul(6.5))).mul(0.028))
        .add(plankFracZ.mul(plankBevelCrevice).mul(0.28))
    ).mul(isTimber);

    const onCableSpan = smoothstep(
      float(WEST_STANCHION_NEAR_Z + 0.08),
      float(WEST_STANCHION_NEAR_Z + 0.2),
      pHit.z
    )
      .mul(invSmoothstep(WEST_STANCHION_FAR_Z - 0.2, WEST_STANCHION_FAR_Z - 0.08, pHit.z))
      .mul(isIron);
    const ropeHelix = cos(pHit.z.mul(86.0).add(pHit.y.mul(42.0))).mul(0.024).mul(onCableSpan);
    const ironPeenBump = microGrad3D
      .mul(0.024)
      .add(vec3(float(0.0), ropeHelix, ropeHelix.mul(0.65)))
      .mul(isIron);

    const bronzeBrush = cos(pHit.y.mul(128.0).add(mg1.mul(2.8))).mul(0.014);
    const bronzeBump = microGrad3D
      .mul(0.012)
      .add(vec3(mg3.mul(0.008), bronzeBrush, mg2.mul(0.008)))
      .mul(isBronze);

    const rawBump = sandstoneBump
      .add(travertineBump)
      .add(stoneCarveBump)
      .add(timberBump)
      .add(ironPeenBump)
      .add(bronzeBump)
      .mul(distDamp);
    const tanBump = rawBump.sub(nGeom.mul(dot(rawBump, nGeom)));
    const n = normalize(nGeom.sub(tanBump));

    // -----------------------------------------------------------------------
    // Hybrid 3-Tap Crevice AO (aoTap1 @ 0.03 full SDF + 2 outer lean Shadow-SDF taps)
    // -----------------------------------------------------------------------
    const aoTap1 = clamp(
      float(sdf.westCanyonSdf(pHit.add(nGeom.mul(0.03)), swayAmp)).div(0.03),
      float(0.0),
      float(1.0)
    );
    const aoTap2 = clamp(
      float(sdf.westCanyonShadowSdf(pHit.add(nGeom.mul(0.15)), swayAmp)).div(0.15),
      float(0.0),
      float(1.0)
    );
    const aoTap3 = clamp(
      float(sdf.westCanyonShadowSdf(pHit.add(nGeom.mul(0.48)), swayAmp)).div(0.48),
      float(0.0),
      float(1.0)
    );
    const ao = clamp(aoTap1.mul(0.32).add(aoTap2.mul(0.38)).add(aoTap3.mul(0.3)), float(0.15), float(1.0));
    const crevicePatina = float(invSmoothstep(0.16, 0.78, aoTap1));
    const metalCrestMask = smoothstep(float(0.46), float(0.88), aoTap1);

    // -----------------------------------------------------------------------
    // Material 5 & 6: Authentic Hand-Forged Charcoal Wrought Iron (`isIron`)
    //                 + Warm Brushed Architectural Bronze (`isBronze`)
    // (Calibrated to South Cistern's forged iron — ZERO cobalt-blue or mint-green chrome tint!)
    // -----------------------------------------------------------------------
    const ironBodyF0 = vec3(0.105, 0.112, 0.122); // authentic blackened hand-forged charcoal iron
    const ironEdgeWearF0 = mix(vec3(0.24, 0.25, 0.265), cBoneCalcite.mul(0.32), float(0.2)); // neutral gunmetal-pewter crest wear
    const ironCreviceF0 = mix(cRawUmber.mul(0.1), vec3(0.045, 0.048, 0.054), float(0.55));
    const ironF0 = mix(
      mix(ironBodyF0, ironEdgeWearF0, metalCrestMask.mul(0.62)),
      ironCreviceF0,
      crevicePatina.mul(0.55)
    );

    // Burnished antique bronze echoing the cube's brass bezel (darker aged iron-bronze on temple braziers!)
    const isBrazierVessel = smoothstep(float(12.5), float(12.9), pHit.z).mul(isBronze);
    const bronzeCrownF0 = mix(cSporeSulfur, cYellowOchre, float(0.38))
      .mul(1.18)
      .add(cBoneCalcite.mul(0.12));
    const bronzeBodyF0 = mix(cYellowOchre.mul(0.8), cRawUmber.mul(0.66), float(0.44));
    const bronzeTarnishF0 = mix(cRawUmber.mul(0.38), cHematiteRust.mul(0.32), float(0.34));
    const bronzeBaseF0 = mix(
      mix(bronzeBodyF0, bronzeCrownF0, metalCrestMask.mul(0.74)),
      bronzeTarnishF0,
      crevicePatina.mul(0.56)
    );
    // Dark aged temple iron-bronze on the twin tripod brazier vessels so fiery embers pop cleanly!
    const brazierBronzeF0 = mix(vec3(0.15, 0.125, 0.095), bronzeBodyF0.mul(0.56), metalCrestMask.mul(0.65));
    const bronzeF0 = mix(bronzeBaseF0, brazierBronzeF0, isBrazierVessel);

    // Physical material roughnesses
    const stoneRough = clamp(
      mix(mix(float(0.86), float(0.46), dryDesertVarnish), float(0.14), wetCliffSplash).add(
        microField.sub(0.5).mul(0.08)
      ),
      float(0.13),
      float(0.92)
    );
    const travRough = clamp(
      mix(float(0.76), float(0.16), travWetMask).add(sinterPore.mul(0.1)),
      float(0.15),
      float(0.88)
    );
    const sanctRough = clamp(
      float(0.64).add(sanctJoint.mul(0.2)).sub(chiselTooth.mul(0.05)),
      float(0.46),
      float(0.88)
    );
    const flagRough = clamp(
      float(0.68).add(ashlarJoint.mul(0.18)).add(microField.sub(0.5).mul(0.08)),
      float(0.48),
      float(0.88)
    );
    const timberRough = clamp(
      mix(float(0.78), float(0.52), footWear).add(plankBevelCrevice.mul(0.14)),
      float(0.46),
      float(0.9)
    );
    const ironRough = clamp(
      float(0.38)
        .add(microField.sub(0.5).mul(0.11))
        .sub(metalCrestMask.mul(0.1))
        .add(crevicePatina.mul(0.17)),
      float(0.26),
      float(0.56)
    );
    const bronzeRough = clamp(
      float(0.24)
        .add(isBrazierVessel.mul(0.12))
        .add(microField.sub(0.5).mul(0.08))
        .sub(metalCrestMask.mul(0.07))
        .add(crevicePatina.mul(0.16)),
      float(0.17),
      float(0.48)
    );

    const dielRough = mix(
      mix(mix(mix(stoneRough, flagRough, isFlagstone), sanctRough, isSanctuary), travRough, isTravertine),
      timberRough,
      isTimber
    );
    const matRough = mix(mix(dielRough, ironRough, isIron), bronzeRough, isBronze);

    const wetBoost = max(wetCliffSplash.mul(isSandstone), travWetMask.mul(isTravertine));
    const dielF0 = mix(vec3(0.038), vec3(0.062), wetBoost);
    const matF0 = mix(mix(dielF0, ironF0, isIron), bronzeF0, isBronze);

    // -----------------------------------------------------------------------
    // High-Contrast Slot-Canyon Chiaroscuro Lighting + Upward Turquoise Grotto Caustics
    // + Localized Twin Sanctuary Brazier Firelight & Deep Shadowed Rock-Cut Doorway
    // -----------------------------------------------------------------------
    const nDotL = max(float(0.0), dot(n, sunDir));

    // Deeply shadowed rock-cut Petra sanctuary doorway interior (`z > 13.75`) — ZERO flat orange Post-It!
    const inDeepDoorChamber = smoothstep(float(WEST_SANCTUARY_FACE_Z + 0.14), float(SANCTUARY_DOOR_Z - 0.16), pHit.z)
      .mul(invSmoothstep(0.38, 0.56, absXHit))
      .mul(invSmoothstep(-0.48, -0.32, pHit.y));
    const chamberShadow = float(1.0).sub(inDeepDoorChamber.mul(0.88));

    // Disciplined cool azurite-indigo canyon shadow pocket fill (preserves razor-crisp chiaroscuro!)
    const skyHemi = clamp(n.y.mul(0.5).add(0.5), float(0.0), float(1.0));
    const coolAzuriteShade = mix(cAzurite.mul(0.84), cLapis.mul(0.72), float(0.38))
      .mul(float(0.1).add(skyHemi.mul(0.23)))
      .mul(float(1.0).sub(sh.mul(0.28)))
      .mul(ao)
      .mul(chamberShadow);

    // Warm canyon-wall radiosity bounce (illuminates red-rock slot alcoves without flattening shadows)
    const warmWallFacing = clamp(dot(n.xz, sunDir.xz.negate()).mul(0.5).add(0.5), float(0.0), float(1.0));
    const warmCanyonBounce = mix(cBurntSienna.mul(0.88), cYellowOchre.mul(0.78), float(0.4))
      .mul(float(0.075).add(warmWallFacing.mul(0.135)).add(max(float(0.0), n.y.negate()).mul(0.1)))
      .mul(ao)
      .mul(chamberShadow);

    // Upward dancing turquoise caustics bouncing from the upper travertine pool onto the shaded grotto overhang!
    const distToPool = length(
      vec3(
        pHit.x.sub(WEST_POOL_X),
        pHit.y.sub(WEST_POOL_WATER_Y + 0.35).mul(0.72),
        pHit.z.sub(WEST_POOL_Z)
      )
    );
    const grottoOverhangProx = float(bellTsl(distToPool.div(1.95))).mul(
      smoothstep(float(WEST_POOL_WATER_Y - 0.1), float(WEST_POOL_WATER_Y + 0.12), pHit.y)
    );
    const grottoCausticNet = float(
      evalWestCaustic(vec2(pHit.x.mul(1.18).add(pHit.y.mul(0.32)), pHit.z.mul(1.18)), uTime)
    );
    const grottoDownFace = max(float(0.0), n.y.negate().mul(0.72).add(0.28));
    const turquoiseCausticBounce = mix(
      cVerdigris.mul(0.72),
      cCeladon.mul(1.24),
      grottoCausticNet.mul(0.72).add(0.18)
    )
      .mul(grottoOverhangProx)
      .mul(grottoDownFace)
      .mul(float(0.24).add(grottoCausticNet.mul(0.64)).add(hoverW.mul(0.18)))
      .mul(ao);

    // Intimate Warm Realgar-Amber Firelight from Twin Tripod Braziers (guarded strictly to z > 11.4!)
    // Softly kisses doorway jambs, threshold step & inner column bases while leaving deep interior dark!
    const brazierDiff = vec3(0.0).toVar();
    const brazierSpec = vec3(0.0).toVar();
    const brazFlicker = float(1.0)
      .add(sin(uTime.mul(7.4)).mul(0.075))
      .add(cos(uTime.mul(13.9)).mul(0.036));

    If(pHit.z.greaterThan(11.4), () => {
      const sanctZone = smoothstep(float(11.4), float(12.3), pHit.z);
      const jambFade = float(invSmoothstep(WEST_SANCTUARY_FACE_Z + 0.25, SANCTUARY_DOOR_Z - 0.22, pHit.z));
      const fireCol = mix(cRealgarAmber.mul(1.38), cCinnabar.mul(1.12), float(0.24)).mul(brazFlicker);

      const bPosL = vec3(float(-WEST_BRAZIER_X), float(WEST_BRAZIER_Y + 0.05), float(WEST_BRAZIER_Z));
      const bPosR = vec3(float(WEST_BRAZIER_X), float(WEST_BRAZIER_Y + 0.05), float(WEST_BRAZIER_Z));

      const toBL = bPosL.sub(pHit);
      const dSqL = max(float(0.035), dot(toBL, toBL));
      const dirBL = normalize(toBL);
      const attenL = sanctZone.mul(jambFade).mul(0.92).div(float(0.18).add(dSqL.mul(1.75)));
      const nlL = max(float(0.0), dot(n, dirBL).mul(0.84).add(0.16));

      const toBR = bPosR.sub(pHit);
      const dSqR = max(float(0.035), dot(toBR, toBR));
      const dirBR = normalize(toBR);
      const attenR = sanctZone.mul(jambFade).mul(0.92).div(float(0.18).add(dSqR.mul(1.75)));
      const nlR = max(float(0.0), dot(n, dirBR).mul(0.84).add(0.16));

      brazierDiff.assign(fireCol.mul(nlL.mul(attenL).add(nlR.mul(attenR))));

      const nearBrazDir = dSqL.lessThan(dSqR).select(dirBL, dirBR);
      const nearBrazAtten = dSqL.lessThan(dSqR).select(attenL, attenR);
      brazierSpec.assign(vec3(evalGgxSpec(n, V, nearBrazDir, matRough, matF0)).mul(fireCol).mul(nearBrazAtten));
    });

    // Direct Sun GGX Specular + High-Contrast Canyon Reflection IBL
    const specSun = vec3(evalGgxSpec(n, V, sunDir, matRough, matF0))
      .mul(sunRadiance)
      .mul(sh)
      .mul(chamberShadow);
    const reflDir = reflect(rd, n);
    const rawEnvCol = vec3(evalCanyonEnv(reflDir, matRough, sunDir));

    // Strongly desaturate/neutralize sky cobalt-blue & nadir tint on hand-forged charcoal wrought iron!
    const envLum = dot(rawEnvCol, vec3(0.2126, 0.7152, 0.0722));
    const neutralCharcoalEnv = mix(
      vec3(0.88, 0.9, 0.92),
      cBoneCalcite,
      float(0.24)
    ).mul(envLum.mul(0.84));
    const ironEnvCol = mix(rawEnvCol, neutralCharcoalEnv, float(0.84));
    // Also remove sky/green tint from dark aged iron-bronze brazier vessels
    const brazierEnvCol = mix(rawEnvCol, cWarmKaolin.mul(envLum.mul(0.65)), float(0.75));
    const metalEnvCol = mix(mix(rawEnvCol, brazierEnvCol, isBrazierVessel), ironEnvCol, isIron);

    const nDotV = clamp(dot(n, V), float(0.0), float(1.0));
    const omnv = float(1.0).sub(nDotV);
    const omnv2 = omnv.mul(omnv);
    const fresnel5 = omnv2.mul(omnv2).mul(omnv);
    const specAo = clamp(ao.mul(ao).mul(0.55).add(ao.mul(0.45)), float(0.14), float(1.0));

    const cGrazingIron = mix(vec3(0.52, 0.54, 0.57), cBoneCalcite.mul(0.58), float(0.28));
    const cGrazingBronze = mix(cBoneCalcite.mul(0.86), cSporeSulfur.mul(0.78), float(0.44));
    const cGrazingMetal = mix(cGrazingIron, cGrazingBronze, isBronze);
    const envFresnelMetal = mix(matF0, cGrazingMetal, fresnel5.mul(float(1.0).sub(matRough.mul(0.48))));
    const metalEnvRefl = metalEnvCol
      .mul(envFresnelMetal)
      .mul(specAo)
      .mul(mix(float(0.96), float(1.16), isBronze));

    const dielEnvWeight = clamp(
      float(0.12)
        .add(dryDesertVarnish.mul(isSandstone).mul(0.14))
        .add(wetBoost.mul(0.72)),
      float(0.0),
      float(0.92)
    );
    const envFresnelDiel = mix(dielF0, cBoneCalcite.mul(0.7), fresnel5);
    const dielEnvRefl = rawEnvCol.mul(envFresnelDiel).mul(dielEnvWeight).mul(specAo).mul(chamberShadow);

    const totalDiffIrrad = sunRadiance
      .mul(nDotL.mul(sh).mul(chamberShadow))
      .add(coolAzuriteShade)
      .add(warmCanyonBounce)
      .add(turquoiseCausticBounce)
      .add(brazierDiff);

    const dielLit = dielAlbedo.mul(totalDiffIrrad).add(dielEnvRefl);
    const ironDiffCol = mix(ironCreviceF0, ironBodyF0.mul(0.32), float(0.38));
    const bronzeDiffCol = mix(bronzeTarnishF0, bronzeBodyF0.mul(0.26), float(0.32));
    const metalCreviceDiff = mix(ironDiffCol, bronzeDiffCol, isBronze)
      .mul(totalDiffIrrad)
      .mul(float(0.07).add(crevicePatina.mul(0.08)));
    const metalLit = metalCreviceDiff.add(metalEnvRefl);

    const litBase = mix(dielLit, metalLit, isAnyMetal).add(specSun).add(brazierSpec);

    // Vivid Fiery Amber-Orange / Cinnabar Brazier Ember Bed (ZERO flat white cap — stays richly saturated!)
    const coalA = sin(pHit.x.mul(58.0).add(pHit.z.mul(44.0)).add(uTime.mul(4.6)));
    const coalB = cos(pHit.z.mul(62.0).sub(pHit.x.mul(38.0)).sub(uTime.mul(5.8)));
    const emberNoise = clamp(coalA.mul(0.55).add(coalB.mul(0.45)).mul(0.5).add(0.5), float(0.0), float(1.0));
    const brazLocalR = length(vec2(absXHit.sub(WEST_BRAZIER_X), pHit.z.sub(WEST_BRAZIER_Z)));
    const emberCenter = float(invSmoothstep(0.01, 0.085, brazLocalR));
    const charEdge = mix(cRawUmber.mul(0.26), cHematiteRust.mul(0.92), emberNoise);
    const cinnabarGlow = mix(cCinnabar.mul(1.75), cRealgarAmber.mul(2.15), emberNoise.mul(0.6).add(0.25));
    const flameCore = mix(cRealgarAmber.mul(2.35), cSporeSulfur.mul(2.25), emberCenter.mul(emberNoise));
    const emberGlowCol = mix(
      charEdge,
      mix(cinnabarGlow, flameCore, clamp(emberCenter.mul(0.75).add(emberNoise.mul(0.25)), float(0.0), float(1.0))),
      smoothstep(float(0.08), float(0.72), emberCenter.mul(0.68).add(emberNoise.mul(0.48)))
    ).mul(brazFlicker);

    litSurface.assign(mix(litBase, emberGlowCol, isEmberCore));
    fogReduce.assign(max(isAnyMetal.mul(0.62), max(isEmberCore.mul(0.9), inDeepDoorChamber.mul(0.86))));
  });

  // -------------------------------------------------------------------------
  // Hydrostatically Capped Depth-Layered Canyon Atmosphere & Chasm Mist
  // (Warm sunlit upper desert haze -> cool luminous valley mist anchored above
  //  `WEST_GORGE_WATER_Y`; preserves crisp iron, shadowed Petra interior & rapids!)
  // -------------------------------------------------------------------------
  const upperDistFog = clamp(float(1.0).sub(exp(t.mul(-0.011))), float(0.0), float(0.26));
  const valleyDepthMask = float(invSmoothstep(WEST_GORGE_WATER_Y + 0.6, -2.5, pHit.y)).mul(
    smoothstep(float(4.8), float(12.5), t)
  );
  const chasmFogFactor = clamp(upperDistFog.add(valleyDepthMask.mul(0.28)), float(0.0), float(0.42));

  const warmUpperVeil = mix(
    mix(cWarmKaolin.mul(0.82), cYellowOchre.mul(0.74), float(0.34)),
    cAzurite.mul(0.86),
    float(0.34)
  );
  const coolDeepMist = mix(
    mix(cAzurite.mul(0.34), cCeladon.mul(0.32), float(0.42)),
    cWarmKaolin.mul(0.26),
    float(0.22)
  );
  const aerialCol = mix(warmUpperVeil, coolDeepMist, invSmoothstep(-4.8, -1.9, pHit.y));

  const hazeMask = chasmFogFactor.mul(float(1.0).sub(fogReduce));
  return mix(litSurface, aerialCol, hazeMask);
}

// ---------------------------------------------------------------------------
// 3. Crisp Filamentary Backlit Waterfall Curtain & Frothy Plunge Spray
// ---------------------------------------------------------------------------

/**
 * Analytical 3D Curved Parabolic Filamentary Waterfall Curtain & Breaking Plunge Spray:
 * - Uses 2-step exact closest-approach ray-to-parabola intersection so the falling sheet retains
 *   crisp 3D thickness and backlit rim highlights from EVERY viewing angle (hero, close-up & oblique).
 * - High-frequency multi-filament aerated water strands + falling droplet pearl break-up + crisp
 *   golden desert-sun specular glints (`nh^16` + `nh^64`) + frothy leaping spray crown at impact!
 * - Tight lower cascade off the recessed travertine weir notch (`FALL_LOWER_LIP_X = -1.46`,
 *   `FALL_LOWER_Z = 4.34`) clearing the bridge cable by >= 0.43 m all the way down to `-6.4 m`.
 *
 * Returns premultiplied `vec4(rgb, alpha)` composited in front of `tScene`.
 */
export function evalWestWaterfallAndMist(
  ro: TslNode,
  rd: TslNode,
  tScene: TslNode,
  sunDir: TslNode,
  uTime: TslNode,
  _mineralToothFbm: (p: TslNode, scale: TslNode) => TslNode
): TslNode {
  const roV = vec3(ro);
  const rdV = vec3(rd);
  const tMax = float(tScene);
  const sunD = normalize(vec3(sunDir));
  const tSec = float(uTime);

  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);

  const accumCol = vec3(0.0).toVar();
  const accumAlpha = float(0.0).toVar();

  // Fast frustum early-out: waterfall & plunge strictly inhabit left grotto (`x < -0.95` around `z ~ 4.25`)
  const rdXZSq = max(float(1e-4), rdV.x.mul(rdV.x).add(rdV.z.mul(rdV.z)));
  const tGate = float(-2.0)
    .sub(roV.x)
    .mul(rdV.x)
    .add(float(FALL_UPPER_Z).sub(roV.z).mul(rdV.z))
    .div(rdXZSq);
  const pGate = roV.add(rdV.mul(max(float(0.05), tGate)));
  const gateDistXZ = length(vec2(pGate.x.sub(-1.95), pGate.z.sub(FALL_UPPER_Z + 0.08)));

  If(tGate.greaterThan(0.05).and(gateDistXZ.lessThan(1.38)), () => {
    const backSunDot = max(float(0.0), dot(rdV, sunD));
    const backSun2 = backSunDot.mul(backSunDot);

    // -----------------------------------------------------------------------
    // A. Upper Filamentary Backlit Waterfall Sheet (`+0.62 m -> -2.06 m`)
    //    2-step closest-approach ray-to-parabola + 2 tight 3D depth shells
    // -----------------------------------------------------------------------
    const tU0 = float(FALL_UPPER_LIP_X + 0.18)
      .sub(roV.x)
      .mul(rdV.x)
      .add(float(FALL_UPPER_Z).sub(roV.z).mul(rdV.z))
      .div(rdXZSq);
    const pU0 = roV.add(rdV.mul(clamp(tU0, float(0.05), tMax)));
    const dropU0 = clamp(
      float(FALL_UPPER_TOP_Y).sub(pU0.y).div(FALL_UPPER_TOP_Y - FALL_UPPER_BOT_Y),
      float(0.0),
      float(1.0)
    );
    const xU0 = float(FALL_UPPER_LIP_X).add(sqrt(dropU0.add(0.014)).mul(FALL_UPPER_ARC_DX));
    const tU1 = xU0
      .sub(roV.x)
      .mul(rdV.x)
      .add(float(FALL_UPPER_Z).sub(roV.z).mul(rdV.z))
      .div(rdXZSq);

    // Sample outer sunlit spray veil (`tU1 - 0.034`) and denser glassy core (`tU1 + 0.016`)
    for (let shell = 0; shell < 2; shell++) {
      const tS = shell === 0 ? tU1.sub(0.034) : tU1.add(0.016);
      If(tS.greaterThan(0.1).and(tS.lessThan(tMax)), () => {
        const pS = roV.add(rdV.mul(tS));
        const yMask = smoothstep(float(FALL_UPPER_BOT_Y - 0.06), float(FALL_UPPER_BOT_Y + 0.08), pS.y).mul(
          invSmoothstep(FALL_UPPER_TOP_Y - 0.05, FALL_UPPER_TOP_Y + 0.04, pS.y)
        );
        If(yMask.greaterThan(0.005), () => {
          const dropFrac = clamp(
            float(FALL_UPPER_TOP_Y).sub(pS.y).div(FALL_UPPER_TOP_Y - FALL_UPPER_BOT_Y),
            float(0.0),
            float(1.0)
          );
          const xSpine = float(FALL_UPPER_LIP_X).add(sqrt(dropFrac.add(0.014)).mul(FALL_UPPER_ARC_DX));
          const halfWX = float(0.07).add(dropFrac.mul(0.11));
          const halfWZ = float(0.105).add(dropFrac.mul(0.068));
          const dxN = pS.x.sub(xSpine).div(halfWX);
          const dzN = pS.z.sub(FALL_UPPER_Z).div(halfWZ);
          const dRib = length(vec2(dxN, dzN));

          If(dRib.lessThan(1.08), () => {
            // Pure 3-frequency irrational-angle analytical sheared warp (0 3D FBM hash taps in waterfall!)
            const fallTau = sqrt(dropFrac.add(0.022))
              .mul(16.2)
              .sub(tSec.mul(shell === 0 ? 7.6 : 6.4));
            const uSheet = pS.x.sub(xSpine).mul(0.82).add(pS.z.sub(FALL_UPPER_Z).mul(0.58));
            const shellPhase = float(shell * 2.17);
            const wFil1 = sin(uSheet.mul(19.7).add(fallTau.mul(0.84)).add(pS.z.mul(5.3)).add(shellPhase));
            const wFil2 = cos(
              uSheet.mul(-33.1).add(fallTau.mul(1.58)).sub(pS.x.mul(6.7)).add(wFil1.mul(1.35))
            );
            const wFil3 = sin(uSheet.mul(51.4).sub(fallTau.mul(2.36)).add(wFil2.mul(1.2)));
            const shearWarp = clamp(
              wFil1.mul(0.42).add(wFil2.mul(0.36)).add(wFil3.mul(0.22)).mul(0.5).add(0.5),
              float(0.0),
              float(1.0)
            );

            // High-frequency aerated filaments + falling droplet pearl break-up!
            const braidPrimary = sin(uSheet.mul(48.0).add(shearWarp.mul(3.6)).add(fallTau.mul(0.6)))
              .mul(0.5)
              .add(0.5);
            const threadFine = sin(uSheet.mul(96.0).sub(shearWarp.mul(4.5)).add(fallTau.mul(1.3)))
              .mul(0.5)
              .add(0.5);
            const microSpray = sin(uSheet.mul(142.0).add(shearWarp.mul(3.2)).sub(fallTau.mul(2.1)))
              .mul(0.5)
              .add(0.5);
            const dropletPearls = smoothstep(
              float(0.44),
              float(0.9),
              cos(fallTau.mul(4.6).add(uSheet.mul(46.0)).add(shearWarp.mul(3.2)))
                .mul(0.5)
                .add(0.5)
                .mul(microSpray)
            );

            // Continuous glassy sheet near lip shredding into crisp aerated spray threads & sparkling droplets
            const strandRaw = braidPrimary
              .mul(0.38)
              .add(threadFine.mul(0.32))
              .add(microSpray.mul(0.18))
              .add(dropletPearls.mul(0.34).mul(float(0.35).add(dropFrac.mul(0.65))))
              .mul(float(0.64).add(shearWarp.mul(0.56)));
            const sharpStrands = smoothstep(
              float(0.24).add(dropFrac.mul(0.15)),
              float(0.76),
              strandRaw
            );

            const edgeFade = float(1.0).sub(
              smoothstep(float(0.36), float(1.02), dRib.add(shearWarp.sub(0.5).mul(0.28)))
            );
            const coreOpacity = shell === 0 ? float(0.72) : float(0.58);
            const sheetAlpha = clamp(
              yMask
                .mul(edgeFade)
                .mul(
                  sharpStrands
                    .mul(0.84)
                    .add(dropletPearls.mul(0.24))
                    .add(float(invSmoothstep(0.0, 0.3, dropFrac)).mul(0.26))
                )
                .mul(coreOpacity),
              float(0.0),
              float(0.84)
            );

            // True 3D curved water-sheet normal perturbed by aerated filaments for sparkling sun speculars!
            const nSheet = normalize(
              vec3(
                dxN.add(braidPrimary.sub(0.5).mul(0.52)).add(microSpray.sub(0.5).mul(0.32)),
                float(0.24).add(dropletPearls.mul(0.22)),
                dzN.add(threadFine.sub(0.5).mul(0.52))
              )
            );
            const hFall = normalize(sunD.sub(rdV));
            const nhF = max(float(0.0), dot(nSheet, hFall));
            const nhF2 = nhF.mul(nhF);
            const nhF4 = nhF2.mul(nhF2);
            const nhF16 = nhF4.mul(nhF4).mul(nhF4).mul(nhF4);
            const nhF64 = nhF16.mul(nhF16).mul(nhF16).mul(nhF16);

            const fallSunAccess = smoothstep(float(-1.45), float(0.35), pS.y).mul(0.64).add(0.36);
            const glassyCore = mix(
              cVerdigris.mul(0.52),
              cCeladon.mul(0.88),
              float(0.52).add(fallSunAccess.mul(0.24))
            );
            const aeratedCrest = mix(
              cBoneCalcite.mul(1.24),
              cSporeSulfur.mul(1.18),
              float(0.18).add(backSun2.mul(0.24))
            );
            // Crisp backlit golden sun-specular glints flashing off falling droplet pearls!
            const sunRimGlint = mix(cBoneCalcite, mix(cSporeSulfur, cRealgarAmber, float(0.32)), float(0.32))
              .mul(nhF16.mul(1.75).add(nhF64.mul(2.85)).add(backSun2.mul(0.42)))
              .mul(fallSunAccess)
              .mul(sharpStrands.mul(0.65).add(dropletPearls.mul(0.55)));

            const sheetCol = mix(
              glassyCore.mul(float(0.72).add(fallSunAccess.mul(0.42))),
              aeratedCrest.mul(float(0.84).add(fallSunAccess.mul(0.38))),
              smoothstep(float(0.2), float(0.76), sharpStrands.add(dropletPearls.mul(0.22)))
            ).add(sunRimGlint);

            const rem = float(1.0).sub(accumAlpha);
            accumCol.addAssign(sheetCol.mul(sheetAlpha.mul(rem)));
            accumAlpha.addAssign(sheetAlpha.mul(rem));
          });
        });
      });
    }

    // -----------------------------------------------------------------------
    // B. Lively Frothy Plunge Spray Crown + Tight Sunlit Impact Mist
    //    Strictly hugging `(FALL_UPPER_IMPACT_X, WEST_POOL_WATER_Y + 0.10, FALL_UPPER_Z)`
    // -----------------------------------------------------------------------
    const crownCenter = vec3(
      float(FALL_UPPER_IMPACT_X),
      float(WEST_POOL_WATER_Y + 0.1),
      float(FALL_UPPER_Z)
    );
    const tCrownRaw = dot(crownCenter.sub(roV), rdV);
    If(tCrownRaw.greaterThan(0.1).and(tCrownRaw.lessThan(tMax.add(0.18))), () => {
      const tCrown = min(tCrownRaw, tMax.sub(0.01));
      const pCrown = roV.add(rdV.mul(tCrown));
      const qCrown = pCrown.sub(crownCenter);
      const dCrownEllip = length(vec3(qCrown.x, qCrown.y.mul(1.42), qCrown.z));

      If(dCrownEllip.lessThan(0.38), () => {
        // Multi-frequency leaping aerated splash plumes & sparkling droplets (0 extra FBM!)
        const spWaveA = sin(qCrown.x.mul(38.0).add(qCrown.z.mul(30.0)).sub(tSec.mul(9.2)));
        const spWaveB = cos(qCrown.y.mul(48.0).sub(tSec.mul(10.6)).add(spWaveA.mul(1.35)));
        const spDroplets = smoothstep(
          float(0.38),
          float(0.88),
          sin(qCrown.x.mul(76.0).sub(qCrown.y.mul(64.0)).sub(tSec.mul(12.4))).mul(0.5).add(0.5)
        );
        const sprayBreak = smoothstep(
          float(0.1),
          float(0.76),
          spWaveA.mul(0.45).add(spWaveB.mul(0.45)).mul(0.5).add(0.5).add(spDroplets.mul(0.24))
        );

        const crownCore = float(invSmoothstep(0.03, 0.24, dCrownEllip)).mul(
          sprayBreak.mul(0.78).add(0.22)
        );
        const tightMist = float(invSmoothstep(0.08, 0.38, dCrownEllip))
          .mul(sprayBreak.mul(0.5).add(0.5))
          .mul(0.22);
        const sprayAlpha = clamp(crownCore.mul(0.62).add(tightMist), float(0.0), float(0.68));

        const sprayCol = mix(
          mix(cCeladon.mul(0.92), cBoneCalcite.mul(1.24), float(0.66).add(spDroplets.mul(0.2))),
          cSporeSulfur.mul(1.22),
          backSun2.mul(0.32).add(spDroplets.mul(0.16))
        );
        const remC = float(1.0).sub(accumAlpha);
        accumCol.addAssign(sprayCol.mul(sprayAlpha.mul(remC)));
        accumAlpha.addAssign(sprayAlpha.mul(remC));
      });
    });

    // -----------------------------------------------------------------------
    // C. Tight Lower Spillover Cascade from Recessed Travertine Weir Notch
    //    `(FALL_LOWER_LIP_X = -1.46, y = -2.07 -> -6.40, z = 4.34)`
    //    Rightmost plume edge <= -1.177 m (>= 0.43 m clear of bridge cables!)
    // -----------------------------------------------------------------------
    const tL0 = float(FALL_LOWER_LIP_X + 0.09)
      .sub(roV.x)
      .mul(rdV.x)
      .add(float(FALL_LOWER_Z).sub(roV.z).mul(rdV.z))
      .div(rdXZSq);
    const pL0 = roV.add(rdV.mul(clamp(tL0, float(0.05), tMax)));
    const dropL0 = clamp(
      float(FALL_LOWER_TOP_Y).sub(pL0.y).div(FALL_LOWER_TOP_Y - FALL_LOWER_BOT_Y),
      float(0.0),
      float(1.0)
    );
    const xL0 = float(FALL_LOWER_LIP_X).add(sqrt(dropL0.add(0.015)).mul(FALL_LOWER_ARC_DX));
    const tL1 = xL0
      .sub(roV.x)
      .mul(rdV.x)
      .add(float(FALL_LOWER_Z).sub(roV.z).mul(rdV.z))
      .div(rdXZSq);

    If(tL1.greaterThan(0.1).and(tL1.lessThan(tMax)), () => {
      const pL = roV.add(rdV.mul(tL1));
      const yMaskL = smoothstep(float(FALL_LOWER_BOT_Y - 0.05), float(FALL_LOWER_BOT_Y + 0.32), pL.y).mul(
        invSmoothstep(FALL_LOWER_TOP_Y - 0.09, FALL_LOWER_TOP_Y + 0.03, pL.y)
      );
      If(yMaskL.greaterThan(0.005), () => {
        const dropL = clamp(
          float(FALL_LOWER_TOP_Y).sub(pL.y).div(FALL_LOWER_TOP_Y - FALL_LOWER_BOT_Y),
          float(0.0),
          float(1.0)
        );
        const xCurveL = float(FALL_LOWER_LIP_X).add(sqrt(dropL.add(0.015)).mul(FALL_LOWER_ARC_DX));
        // Strictly bounded half-width <= 0.102 m at gorge floor -> rightmost edge <= -1.177 m!
        const halfWLX = float(0.044).add(dropL.mul(0.058));
        const halfWLZ = float(0.09).add(dropL.mul(0.038));
        const dRibL = length(vec2(pL.x.sub(xCurveL).div(halfWLX), pL.z.sub(FALL_LOWER_Z).div(halfWLZ)));

        If(dRibL.lessThan(1.04), () => {
          // Pure analytical filamentary cascade threads (0 FBM!)
          const tauL = sqrt(dropL.add(0.02)).mul(18.0).sub(tSec.mul(7.8));
          const uLow = pL.x.sub(xCurveL).mul(0.75).add(pL.z.sub(FALL_LOWER_Z).mul(0.66));
          const sL1 = sin(uLow.mul(54.0).add(tauL.mul(0.75))).mul(0.5).add(0.5);
          const sL2 = cos(uLow.mul(98.0).sub(tauL.mul(1.55)).add(sL1.mul(1.85))).mul(0.5).add(0.5);
          const sL3 = sin(tauL.mul(3.4).add(uLow.mul(42.0))).mul(0.5).add(0.5);
          const strandL = smoothstep(
            float(0.24),
            float(0.78),
            sL1.mul(0.44).add(sL2.mul(0.36)).add(sL3.mul(0.2))
          );

          const edgeL = float(1.0).sub(smoothstep(float(0.32), float(1.0), dRibL));
          const alphaL = clamp(
            yMaskL.mul(edgeL).mul(strandL.mul(0.8).add(0.18)).mul(0.68),
            float(0.0),
            float(0.74)
          );

          const depthShadeL = smoothstep(float(FALL_LOWER_BOT_Y + 0.6), float(FALL_LOWER_TOP_Y - 0.35), pL.y);
          const colL = mix(
            mix(cAzurite.mul(0.44), cCeladon.mul(0.8), float(0.56).add(strandL.mul(0.32))),
            cBoneCalcite.mul(1.16),
            depthShadeL.mul(0.64).mul(strandL).add(0.14)
          );
          const remL = float(1.0).sub(accumAlpha);
          accumCol.addAssign(colL.mul(alphaL.mul(remL)));
          accumAlpha.addAssign(alphaL.mul(remL));
        });
      });
    });
  });

  return vec4(accumCol, accumAlpha);
}

// ---------------------------------------------------------------------------
// 4. Lean 4-Tap Hash-Jittered Crepuscular Slot-Canyon Sunbeams
// ---------------------------------------------------------------------------

/**
 * Lean 4-tap hash-jittered volumetric crepuscular desert sunbeams slicing diagonally under the
 * natural sandstone arch (`z = 5.42 m`) and igniting the grotto waterfall mist (`z = 4.18 m`).
 * Matches East Stairwell's lean 4-tap volumetric budget while sampling lean `sdf.westCanyonShadowSdf` (0 FBM!).
 *
 * Returns additive RGB radiance.
 */
export function evalWestSunbeams(
  ro: TslNode,
  rd: TslNode,
  tScene: TslNode,
  sunDir: TslNode,
  hoverW: TslNode,
  ptr: TslNode,
  sdf: WestCanyonSdfApi
): TslNode {
  const roV = vec3(ro);
  const rdV = vec3(rd);
  const tMax = float(tScene);
  const sunD = normalize(vec3(sunDir));
  const hW = float(hoverW);
  const ptrV = vec3(ptr);

  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

  const beamAccum = float(0.0).toVar();
  const mistBeamBoost = float(0.0).toVar();

  // Deterministic per-ray jitter in [0, 1) (strictly positive `abs()` arg for Apple Silicon Metal `fract()` safety)
  const rayHash = fract(abs(sin(dot(rdV, vec3(127.1, 311.7, 74.7))).mul(43758.5453)));

  const tStart = float(2.55);
  const tEnd = min(tMax, float(15.6));

  If(tEnd.greaterThan(tStart.add(0.15)), () => {
    const spanT = tEnd.sub(tStart);
    const stepFrac = float(1.0 / 4.0);

    // Real WGSL Loop(4) matching East Stairwell's volumetric budget (single shadow-SDF call site!)
    Loop(4, ({ i }: { i: TslNode }) => {
      const fS = float(i).add(rayHash).mul(stepFrac);
      const tSample = tStart.add(spanT.mul(fS));
      const pB = roV.add(rdV.mul(tSample));

      // Geometric shadow-SDF visibility test along sun ray (carves crisp arch & canyon-rim light shafts!)
      const dSunClear = float(sdf.westCanyonShadowSdf(pB.add(sunD.mul(1.78)), float(0.0)));
      const sunVis = smoothstep(float(0.08), float(0.62), dSunClear);

      // Primary diagonal slot-canyon shaft slicing under the sandstone arch & across mid-span chasm
      const diagCoord = pB.y
        .sub(pB.x.mul(0.86))
        .add(0.58)
        .sub(ptrV.y.mul(hW).mul(0.24));
      const archShaft = float(bellTsl(diagCoord.div(0.92)))
        .mul(smoothstep(float(3.0), float(5.2), pB.z))
        .mul(invSmoothstep(12.2, 14.6, pB.z))
        .mul(smoothstep(float(-4.4), float(-1.6), pB.y));

      // Waterfall mist sun-catching halo (golden sunbeams igniting airborne spray near the travertine grotto!)
      const dFallMist = length(
        vec3(
          pB.x.sub(FALL_UPPER_IMPACT_X + 0.15),
          pB.y.sub(WEST_POOL_WATER_Y + 0.72).mul(0.7),
          pB.z.sub(FALL_UPPER_Z)
        )
      );
      const inWaterfallMist = float(bellTsl(dFallMist.div(1.25)));

      const sampleWeight = spanT.mul(stepFrac).mul(0.0115);
      beamAccum.addAssign(archShaft.mul(sunVis).mul(sampleWeight));
      mistBeamBoost.addAssign(inWaterfallMist.mul(sunVis).mul(sampleWeight).mul(1.45));
    });
  });

  // Physical forward-scattering Mie lift when glancing toward the desert sun
  const fwdCos = max(float(0.0), dot(rdV, sunD));
  const miePhase = float(0.68).add(fwdCos.mul(fwdCos).mul(0.62));
  const hoverGain = float(1.0).add(hW.mul(0.3));

  const desertShaftCol = mix(
    cRealgarAmber,
    mix(cYellowOchre, cBoneCalcite, float(0.58)),
    float(0.62)
  );
  const mistGoldCol = mix(cSporeSulfur, cBoneCalcite, float(0.56));

  return desertShaftCol
    .mul(beamAccum)
    .add(mistGoldCol.mul(mistBeamBoost))
    .mul(miePhase)
    .mul(hoverGain);
}
