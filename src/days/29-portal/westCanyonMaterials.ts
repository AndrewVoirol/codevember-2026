import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  cos,
  cross,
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
  BRIDGE_CABLE_SPAN,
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
  HANGER_PITCH,
  HANGER_Z0,
  HANGER_Z1,
  LANDING_TOP_Y,
  PLANK_PITCH,
  SANCTUARY_DOOR_Z,
  TWO_PI,
  WEST_ARCH_Z,
  WEST_BRAZIER_X,
  WEST_BRAZIER_Y,
  WEST_BRAZIER_Z,
  WEST_BRIDGE_TOWER_X,
  WEST_BRIDGE_Z0,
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
  WEST_POOL_WATER_Y,
  WEST_POOL_X,
  WEST_POOL_Z,
  WEST_ROPE_CABLE_LAY_K,
  WEST_ROPE_MID_LAY_K,
  WEST_ROPE_STRANDS,
  WEST_SANCTUARY_FACE_Z,
  WEST_STANCHION_FAR_Z,
  WEST_STANCHION_NEAR_Z,
  bellTsl,
  evalBridgeCableXTsl,
  evalBridgeCableYTsl,
  evalBridgeDeckHalfWTsl,
  evalBridgeDeckYTsl,
  evalCanyonCurveXTsl,
  evalMidWireXTsl,
  evalMidWireYTsl,
  invSmoothstep,
  safeAtan2,
  type TslNode,
  type WestCanyonSdfApi,
  type WestShadeContext,
} from './westCanyonConfig';

// ---------------------------------------------------------------------------
// Module-Scoped Outlined WGSL Functions (Zero Inlining Bloat, Low VGPRs!)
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
}).setLayout({
  name: 'westToneMapMineral',
  type: 'vec3',
  inputs: [{ name: 'rawCol', type: 'vec3' }],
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
).setLayout({
  name: 'westEvalGgxSpec',
  type: 'vec3',
  inputs: [
    { name: 'nVec', type: 'vec3' },
    { name: 'vVec', type: 'vec3' },
    { name: 'lVec', type: 'vec3' },
    { name: 'roughVal', type: 'float' },
    { name: 'f0Vec', type: 'vec3' },
  ],
});

/**
 * Dual irrational-angle interference caustic network (sharp dancing golden-aqua filaments).
 * Zero Voronoi polka-dots, zero `sin*cos` plaid grids, pure algebraic 4th-power filament ridges.
 */
const evalWestCaustic = Fn(([xz_in, t_in]: [TslNode, TslNode]) => {
  const xz = vec2(xz_in);
  const t = float(t_in);
  const w1 = sin(xz.x.mul(5.3).add(xz.y.mul(3.1)).add(t.mul(1.85)));
  const w2 = cos(xz.x.mul(-3.7).add(xz.y.mul(5.9)).sub(t.mul(1.48)));
  const w3 = sin(xz.x.mul(8.4).sub(xz.y.mul(7.1)).add(t.mul(2.35)));
  const w4 = cos(xz.x.mul(11.7).add(xz.y.mul(9.3)).sub(t.mul(2.9)));
  const ridgeA = float(1.0).sub(abs(w1.add(w2).mul(0.5)));
  const ridgeB = float(1.0).sub(abs(w2.sub(w3).mul(0.5)));
  const ridgeC = float(1.0).sub(abs(w3.add(w4).mul(0.5)));
  const rA2 = ridgeA.mul(ridgeA);
  const rB2 = ridgeB.mul(ridgeB);
  const rC2 = ridgeC.mul(ridgeC);
  return clamp(
    rA2.mul(rA2).mul(0.68).add(rB2.mul(rB2).mul(0.52)).add(rC2.mul(rC2).mul(0.32)),
    float(0.0),
    float(1.0)
  );
}).setLayout({
  name: 'westEvalCaustic',
  type: 'float',
  inputs: [
    { name: 'xzPos', type: 'vec2' },
    { name: 'timeSec', type: 'float' },
  ],
});

// ---------------------------------------------------------------------------
// 1. Deep Cerulean-Cobalt Desert Sky, Slot-Canyon IBL & Canyon Aerial Fog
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

  const skyProj = d.xz.div(max(float(0.16), d.y.add(0.14)));
  const cWarp = sin(skyProj.x.mul(1.15).sub(skyProj.y.mul(0.62))).mul(0.55);
  const cirrusA = sin(skyProj.x.mul(1.65).add(skyProj.y.mul(3.4)).add(cWarp));
  const cirrusB = cos(skyProj.x.mul(3.1).sub(skyProj.y.mul(5.8)).sub(cWarp.mul(1.2)));
  const cirrusMask = smoothstep(float(0.34), float(0.88), cirrusA.mul(0.58).add(cirrusB.mul(0.42)))
    .mul(smoothstep(float(0.06), float(0.28), d.y))
    .mul(invSmoothstep(0.62, 0.94, d.y));
  const cirrusCol = mix(cBoneCalcite.mul(0.94), cWarmKaolin.mul(0.98), float(0.42));
  const skyWithCirrus = mix(baseSky, cirrusCol, cirrusMask.mul(0.22));

  const sunCos = max(float(0.0), dot(d, sunD));
  const s2 = sunCos.mul(sunCos);
  const s4 = s2.mul(s2);
  const s8 = s4.mul(s4);
  const s16 = s8.mul(s8);
  const s64 = s16.mul(s16).mul(s16).mul(s16);
  const sunHalo = mix(cRealgarAmber, cSporeSulfur, float(0.46))
    .mul(s8.mul(0.42))
    .add(cBoneCalcite.mul(s64.mul(0.95)));

  const subHorizon = float(invSmoothstep(-0.14, -0.02, d.y));
  const deepChasmShadow = mix(cRawUmber.mul(0.18), cAzurite.mul(0.16), float(0.42));
  const aboveHorizonCol = skyWithCirrus.add(sunHalo.mul(float(1.0).sub(subHorizon)));
  return mix(aboveHorizonCol, deepChasmShadow, subHorizon);
}).setLayout({
  name: 'westEvalDesertSky',
  type: 'vec3',
  inputs: [
    { name: 'rayDir', type: 'vec3' },
    { name: 'sunDir', type: 'vec3' },
  ],
});

/**
 * High-contrast 360° slot-canyon reflection environment calibrated for hand-forged wrought iron,
 * burnished bronze hardware, wet splash varnish, and deep gorge river reflections.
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

  const slotWidth = float(0.34).add(rough.mul(0.32));
  const inSkySlit = float(1.0).sub(smoothstep(slotWidth.mul(0.45), slotWidth.add(0.3), abs(R.x)));
  const skyMask = smoothstep(float(0.22).sub(rough.mul(0.12)), float(0.72), R.y).mul(
    mix(inSkySlit, float(1.0), smoothstep(float(0.62), float(0.94), R.y))
  );
  const skyCol = evalWestDesertSky(R, sunD).mul(float(1.18).sub(rough.mul(0.42)));

  const strataBand = sin(R.y.mul(14.0).add(R.z.mul(2.1))).mul(0.5).add(0.5);
  const sunlitWall = mix(
    mix(cBurntSienna.mul(0.44), cHematiteRust.mul(0.36), float(0.36)),
    mix(cYellowOchre.mul(0.42), cBurntSienna.mul(0.48), float(0.46)),
    smoothstep(float(0.22), float(0.8), strataBand)
  );
  const shadedWall = mix(cAzurite.mul(0.09), cRawUmber.mul(0.11), strataBand.mul(0.5));
  const wallSunSide = clamp(dot(R.xz, sunD.xz.negate()).mul(0.55).add(0.46), float(0.0), float(1.0));
  const wallRefl = mix(shadedWall, sunlitWall, smoothstep(float(0.18), float(0.82), wallSunSide));

  const nadirMask = invSmoothstep(-0.92, -0.24, R.y);
  const nadirTint = mix(
    mix(cRawUmber.mul(0.22), cBurntSienna.mul(0.18), float(0.35)),
    mix(cVerdigris.mul(0.22), cCeladon.mul(0.2), float(0.42)),
    float(0.28)
  );
  const nadirPool = nadirTint.mul(nadirMask).mul(float(0.85).sub(rough.mul(0.3)));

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

  const doorDir = max(float(0.0), R.z.negate());
  const d2 = doorDir.mul(doorDir);
  const doorBounce = mix(cBoneCalcite, cWarmKaolin, float(0.28))
    .mul(d2.mul(d2))
    .mul(invSmoothstep(0.08, 0.62, abs(R.y)))
    .mul(float(1.12).sub(rough.mul(0.42)));

  return mix(wallRefl.add(nadirPool), skyCol, skyMask).add(sunGlint).add(doorBounce);
}).setLayout({
  name: 'westEvalCanyonEnv',
  type: 'vec3',
  inputs: [
    { name: 'reflDir', type: 'vec3' },
    { name: 'roughVal', type: 'float' },
    { name: 'sunDir', type: 'vec3' },
  ],
});

/**
 * Hydrostatically capped depth-layered canyon aerial perspective & deep chasm mist.
 * Shared outlined WGSL function invoked by both `westShadeWater` and `westShadeSolid`.
 */
const applyWestCanyonFog = Fn(
  ([litRgb_in, pHit_in, hitDist_in, fogReduce_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const litRgb = vec3(litRgb_in);
    const pHit = vec3(pHit_in);
    const t = float(hitDist_in);
    const fogReduce = float(fogReduce_in);

    const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
    const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
    const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
    const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);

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
    return mix(litRgb, aerialCol, hazeMask);
  }
).setLayout({
  name: 'westApplyCanyonFog',
  type: 'vec3',
  inputs: [
    { name: 'litRgb', type: 'vec3' },
    { name: 'pHit', type: 'vec3' },
    { name: 'hitDist', type: 'float' },
    { name: 'fogReduce', type: 'float' },
  ],
});

// ---------------------------------------------------------------------------
// 2. Outlined Deep Gorge River Rapids (`y = -6.4 m`, Zero Solid/Pool Register Overlap)
// ---------------------------------------------------------------------------

/**
 * Glacial-turquoise `-6.4 m` gorge river rapids with multi-scale capillary & turbulent wave normals,
 * organic foam bow-wakes around all 4 submerged boulders, lower-weir plunge boil, canyon reflection,
 * and crisp golden slot-canyon sun-slit glints.
 */
const shadeWestGorgeRiverFn = Fn(
  ([pHit_in, rayDir_in, hitDist_in, sunDir_in, timeSec_in]: [
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
  ]) => {
    const pHit = vec3(pHit_in);
    const rd = vec3(rayDir_in);
    const t = float(hitDist_in);
    const sunDir = normalize(vec3(sunDir_in));
    const uTime = float(timeSec_in);
    const V = rd.negate();

    const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
    const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
    const cBurntSienna = vec3(...MINERAL_PALETTE.burntSienna.rInfLinear);
    const cHematiteRust = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear);
    const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
    const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
    const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
    const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

    const pWx = pHit.x;
    const pWz = pHit.z;
    const riverCenterX = float(evalCanyonCurveXTsl(pWz));
    const rxRiv = pWx.sub(riverCenterX);

    // Multi-octave domain-warped organic river turbulence + choppy capillary wavelets
    const flowAdv = pWz.sub(uTime.mul(2.35));
    const warpA = sin(pWx.mul(1.92).sub(pWz.mul(1.31)).add(uTime.mul(1.15))).mul(1.42);
    const warpB = cos(pWx.mul(1.48).add(pWz.mul(1.98)).sub(uTime.mul(1.4))).mul(1.42);

    const tW1 = sin(pWx.mul(3.15).add(flowAdv.mul(2.22)).add(warpA));
    const tW2 = cos(pWx.mul(-4.85).add(flowAdv.mul(3.75)).add(warpB));
    const tW3 = sin(pWx.mul(8.9).sub(flowAdv.mul(6.1)).add(tW1.mul(1.9)));
    const tW4 = cos(pWx.mul(-14.2).add(flowAdv.mul(10.2)).add(tW2.mul(1.8)));
    const tW5 = sin(pWx.mul(23.6).add(flowAdv.mul(16.4)).sub(tW3.mul(1.5)));
    const tW6 = cos(pWx.mul(-37.4).sub(flowAdv.mul(25.8)).add(tW4.mul(1.25)));

    // Crisp multi-scale choppy wave normals shattering specular sky & sun-slit glints
    const dRx = tW1
      .mul(0.062)
      .add(tW2.mul(0.056))
      .add(tW3.mul(0.046))
      .add(tW4.mul(0.032))
      .add(tW5.mul(0.022))
      .add(tW6.mul(0.013));
    const dRz = tW2
      .mul(0.058)
      .sub(tW1.mul(0.048))
      .add(tW4.mul(0.042))
      .sub(tW3.mul(0.028))
      .add(tW5.mul(0.02))
      .sub(tW6.mul(0.012));
    const nRiver = normalize(vec3(dRx.negate(), float(1.0), dRz.negate()));

    // Crisp cellular churning whitewater froth (tighter foam lace crests — zero soft painterly strokes!)
    const cellA = float(1.0).sub(abs(tW2.add(tW3).mul(0.5)));
    const cellB = float(1.0).sub(abs(tW3.sub(tW4).mul(0.5)));
    const cellA2 = cellA.mul(cellA);
    const cellB2 = cellB.mul(cellB);
    const cellRaw = cellA2.mul(cellA2).mul(0.6).add(cellB2.mul(cellB2).mul(0.56));
    const fineFroth = smoothstep(
      float(0.32),
      float(0.84),
      tW4.mul(0.46).add(tW5.mul(0.34)).add(tW6.mul(0.2)).mul(0.5).add(0.5)
    );
    const cellFroth = smoothstep(float(0.34), float(0.82), cellRaw.mul(0.68).add(fineFroth.mul(0.46)));

    // 1. Lower-waterfall plunge boil & aerated downstream tail
    const lowerImpactX = float(FALL_LOWER_LIP_X + FALL_LOWER_ARC_DX);
    const qLow = vec2(pWx.sub(lowerImpactX), pWz.sub(FALL_LOWER_Z));
    const dLowPlunge = length(qLow);
    const dLowTrail = length(
      vec2(qLow.x.mul(1.8), max(float(0.0), qLow.y).mul(0.48).add(min(float(0.0), qLow.y).mul(2.4)))
    );
    const lowerPlungeFoam = float(bellTsl(dLowPlunge.div(0.45)))
      .mul(fineFroth.mul(0.66).add(0.34))
      .add(float(bellTsl(dLowTrail.div(0.76))).mul(cellFroth).mul(0.86));

    // 2. Organic bow-wave collars & turbulent V-wake tails around all 4 SDF river boulders
    const evalBoulderWake = (bx: number, bz: number, rad: number) => {
      const dxB = pWx.sub(bx);
      const dzB = pWz.sub(bz);
      const rB = length(vec2(dxB, dzB));
      // Upstream bow surge + crisp frothy boulder collar
      const bowCollar = float(bellTsl(rB.sub(rad).div(0.17))).mul(fineFroth.mul(0.72).add(0.28));
      const wakeZ = smoothstep(float(-0.14), float(0.28), dzB).mul(invSmoothstep(0.68, 2.05, dzB));
      const wakeSpread = float(rad * 0.72).add(max(float(0.0), dzB).mul(0.3));
      const wakeX = float(bellTsl(dxB.div(wakeSpread)));
      const vEdges = float(bellTsl(abs(dxB).sub(wakeSpread.mul(0.58)).div(0.16))).mul(0.42);
      return clamp(
        bowCollar.mul(0.94).add(wakeZ.mul(max(wakeX, vEdges)).mul(cellFroth).mul(0.9)),
        float(0.0),
        float(1.0)
      );
    };
    const boulderWakes = max(
      max(evalBoulderWake(-0.92, 3.65, 0.36), evalBoulderWake(-1.24, 5.45, 0.42)),
      max(evalBoulderWake(0.36, 6.75, 0.44), evalBoulderWake(-0.44, 8.85, 0.48))
    );

    // 3. Canyon-bank eddy froth + crisp churning mid-stream whitewater riffles
    const bankEddy = smoothstep(float(1.12), float(1.78), abs(rxRiv).add(warpA.mul(0.16)))
      .mul(cellFroth)
      .mul(0.78);
    const midRapidPatch = smoothstep(float(0.56), float(0.92), tW1.mul(0.5).add(0.5))
      .mul(cellFroth)
      .mul(fineFroth)
      .mul(0.52);

    const rapidsFoam = clamp(
      max(lowerPlungeFoam.mul(0.95), max(boulderWakes.mul(0.94), max(bankEddy, midRapidPatch))),
      float(0.0),
      float(0.94)
    );

    // Rich glacial-turquoise canyon river depth shoaling into amber-sienna stony banks
    const shallowEdge = smoothstep(float(0.88), float(1.74), abs(rxRiv).add(warpB.mul(0.12)));
    const glacialDeep = mix(
      mix(cAzurite.mul(0.19), cVerdigris.mul(0.39), float(0.58).add(tW1.mul(0.12))),
      cCeladon.mul(0.32),
      float(0.14).add(tW2.mul(0.07))
    );
    const riverShoal = mix(cVerdigris.mul(0.38), cYellowOchre.mul(0.32), float(0.44));
    const riverBase = mix(glacialDeep, riverShoal, shallowEdge.mul(0.56));

    const sunSlitCenter = riverCenterX.add(sunDir.x.mul(1.45));
    const inRiverSunSlit = float(bellTsl(pWx.sub(sunSlitCenter).div(1.32))).mul(
      smoothstep(float(1.4), float(3.8), pWz)
    );
    const riverFoamCol = mix(
      mix(cCeladon.mul(0.68), cBoneCalcite.mul(0.9), float(0.64)),
      cBoneCalcite.mul(1.26),
      inRiverSunSlit.mul(0.76)
    );
    const riverBody = mix(
      riverBase.mul(float(0.76).add(inRiverSunSlit.mul(0.66))),
      riverFoamCol,
      rapidsFoam
    );

    // Dielectric Schlick Fresnel reflections of striated cliffs & overhead cobalt sky ribbon
    const cosIRiv = clamp(dot(nRiver, V), float(0.02), float(1.0));
    const omR = float(1.0).sub(cosIRiv);
    const omR2 = omR.mul(omR);
    const fresRiv = clamp(
      float(0.04).add(float(0.92).mul(omR2.mul(omR2).mul(omR))).mul(1.1),
      float(0.14),
      float(0.8)
    ).mul(float(1.0).sub(rapidsFoam.mul(0.84)));

    const rdReflRiv = normalize(reflect(rd, nRiver));
    const rivEnvRefl = vec3(evalCanyonEnv(rdReflRiv, float(0.12), sunDir));
    const rivWallBounce = mix(
      cHematiteRust.mul(0.32),
      cBurntSienna.mul(0.44),
      clamp(rdReflRiv.y.mul(1.8), float(0.0), float(1.0))
    );
    const skyRibbonRefl = vec3(evalWestDesertSky(rdReflRiv, sunDir))
      .mul(smoothstep(float(0.3), float(0.72), rdReflRiv.y))
      .mul(invSmoothstep(0.16, 0.52, abs(rdReflRiv.x)));
    const rivReflFinal = mix(
      rivEnvRefl.mul(0.85).add(rivWallBounce.mul(0.32)),
      skyRibbonRefl.mul(1.14),
      float(0.36)
    );

    // Pinpoint golden desert sun-slit glints flashing across choppy rapids facets
    const hRiv = normalize(sunDir.add(V));
    const nhR = max(float(0.0), dot(nRiver, hRiv));
    const nhR2 = nhR.mul(nhR);
    const nhR4 = nhR2.mul(nhR2);
    const nhR8 = nhR4.mul(nhR4);
    const nhR16 = nhR8.mul(nhR8);
    const nhR64 = nhR16.mul(nhR16).mul(nhR16).mul(nhR16);
    const nhR256 = nhR64.mul(nhR64).mul(nhR64).mul(nhR64);
    const rivSunGlints = mix(cBoneCalcite, cSporeSulfur, float(0.34))
      .mul(nhR256.mul(3.4).add(nhR64.mul(0.55)).add(nhR16.mul(0.18)))
      .mul(float(0.3).add(inRiverSunSlit.mul(1.05)))
      .mul(float(1.0).sub(rapidsFoam.mul(0.7)));

    const litRiver = mix(riverBody, rivReflFinal, fresRiv).add(rivSunGlints);
    return applyWestCanyonFog(litRiver, pHit, t, float(0.0));
  }
).setLayout({
  name: 'westShadeGorgeRiver',
  type: 'vec3',
  inputs: [
    { name: 'pHit', type: 'vec3' },
    { name: 'rayDir', type: 'vec3' },
    { name: 'hitDist', type: 'float' },
    { name: 'sunDir', type: 'vec3' },
    { name: 'timeSec', type: 'float' },
  ],
});

// ---------------------------------------------------------------------------
// 3. Per-SDF Outlined Shader Bundle (`WeakMap`-Cached, Zero Duplicate WGSL!)
// ---------------------------------------------------------------------------

interface WestSdfOutlinedBundle {
  shadowSdfFn: TslNode;
  evalWestShadowAndAoFn: TslNode;
  shadeWestWaterFn: TslNode;
  evalWestSunbeamsFn: TslNode;
  solidFnByFbm: WeakMap<Function, TslNode>;
}

const westSdfBundleCache = new WeakMap<WestCanyonSdfApi, WestSdfOutlinedBundle>();

function getWestSdfBundle(sdf: WestCanyonSdfApi): WestSdfOutlinedBundle {
  const existing = westSdfBundleCache.get(sdf);
  if (existing) return existing;

  /**
   * Single outlined WGSL wrapper around `sdf.westCanyonShadowSdf`!
   * Prevents 8x full AST inlining across shadow march, AO taps, water reflection & sunbeams!
   */
  const shadowSdfFn = Fn(([pPos_in, swayAmp_in]: [TslNode, TslNode]) => {
    return float(sdf.westCanyonShadowSdf(vec3(pPos_in), float(swayAmp_in)));
  }).setLayout({
    name: 'westShadowSdfCall',
    type: 'float',
    inputs: [
      { name: 'pPos', type: 'vec3' },
      { name: 'swayAmp', type: 'float' },
    ],
  });

  /**
   * Outlined 10-step soft shadow march + optional 3-tap hybrid crevice AO.
   * Returns `vec3(sh, ao, aoTap1)` so solid shading receives both blended AO and crisp fine `aoTap1`.
   */
  const evalWestShadowAndAoFn = Fn(
    ([pHit_in, nGeom_in, sunDir_in, hitDist_in, swayAmp_in, wantAo_in]: [
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
    ]) => {
      const pHit = vec3(pHit_in);
      const nGeom = vec3(nGeom_in);
      const sunDir = vec3(sunDir_in);
      const hitDist = float(hitDist_in);
      const swayAmp = float(swayAmp_in);
      const wantAo = float(wantAo_in);

      const sh = float(1.0).toVar();
      const shOrigin = pHit.add(nGeom.mul(max(float(0.028), hitDist.mul(0.003))));
      const ts = float(0.06).toVar();
      Loop(10, () => {
        const hs = float(shadowSdfFn(shOrigin.add(sunDir.mul(ts)), swayAmp));
        sh.assign(min(sh, clamp(hs.mul(10.5).div(ts), float(0.0), float(1.0))));
        ts.addAssign(clamp(hs, float(0.048), float(1.25)));
        If(sh.lessThan(0.04).or(ts.greaterThan(9.5)), () => {
          Break();
        });
      });

      // Exact 1-tap analytical ray-cylinder soft shadow for BOTH near stanchion posts & finials
      // `(±WEST_BRIDGE_TOWER_X, z = WEST_STANCHION_NEAR_Z, r = 0.038..0.056, y ∈ [-1.75, -0.50])`
      // Evaluated strictly OUTSIDE Loop(10) so thin 3.8 cm posts never stall macro cliff shadow rays!
      If(pHit.z.lessThan(2.8).and(pHit.y.lessThan(-0.55)).and(sh.greaterThan(0.04)), () => {
        const d2 = vec2(sunDir.x, sunDir.z);
        const invLen2Sq = float(1.0).div(max(float(1e-5), dot(d2, d2)));
        const evalPostShadow = (postX: number) => {
          const oc2 = vec2(float(postX).sub(pHit.x), float(WEST_STANCHION_NEAR_Z).sub(pHit.z));
          const sClose = dot(oc2, d2).mul(invLen2Sq);
          const miss2D = length(oc2.sub(d2.mul(sClose)));
          const yAt = pHit.y.add(sunDir.y.mul(sClose));
          const effR = mix(float(0.038), float(0.056), smoothstep(float(-0.62), float(-0.54), yAt));
          const penumbra = max(float(0.012), sClose.mul(0.044));
          const inFwdAndSpan = smoothstep(float(0.03), float(0.08), sClose)
            .mul(smoothstep(float(-1.78), float(-1.68), yAt))
            .mul(invSmoothstep(-0.56, -0.47, yAt));
          const cylShade = smoothstep(penumbra.mul(-0.35), penumbra, miss2D.sub(effR));
          return mix(float(1.0), cylShade, inFwdAndSpan);
        };
        const shPost = min(evalPostShadow(WEST_BRIDGE_TOWER_X), evalPostShadow(-WEST_BRIDGE_TOWER_X));
        sh.assign(min(sh, shPost));
      });

      const ao = float(1.0).toVar();
      const aoTap1 = float(1.0).toVar();
      If(wantAo.greaterThan(0.5), () => {
        aoTap1.assign(
          clamp(
            float(sdf.westCanyonSdf(pHit.add(nGeom.mul(0.03)), swayAmp)).div(0.03),
            float(0.0),
            float(1.0)
          )
        );
        const aoTap2 = clamp(
          float(shadowSdfFn(pHit.add(nGeom.mul(0.15)), swayAmp)).div(0.15),
          float(0.0),
          float(1.0)
        );
        const aoTap3 = clamp(
          float(shadowSdfFn(pHit.add(nGeom.mul(0.48)), swayAmp)).div(0.48),
          float(0.0),
          float(1.0)
        );
        ao.assign(
          clamp(aoTap1.mul(0.32).add(aoTap2.mul(0.38)).add(aoTap3.mul(0.3)), float(0.15), float(1.0))
        );
      });

      return vec3(sh, ao, aoTap1);
    }
  ).setLayout({
    name: 'westEvalShadowAndAo',
    type: 'vec3',
    inputs: [
      { name: 'pHit', type: 'vec3' },
      { name: 'nGeom', type: 'vec3' },
      { name: 'sunDir', type: 'vec3' },
      { name: 'hitDist', type: 'float' },
      { name: 'swayAmp', type: 'float' },
      { name: 'wantAo', type: 'float' },
    ],
  });

  /**
   * Outlined crystalline Havasu travertine spring pool + gorge river dispatcher.
   * Completely isolated outside `main()` so reflection & water registers never spill into solid/raymarch!
   */
  const shadeWestWaterFn = Fn(
    ([
      pHit_in,
      rayDir_in,
      hitDist_in,
      swayAmp_in,
      nGeom_in,
      sunDir_in,
      timeSec_in,
      hoverW_in,
      ptrVec_in,
      isUpperBasin_in,
      rPoolCheck_in,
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
      TslNode,
    ]) => {
      const pHit = vec3(pHit_in);
      const rd = vec3(rayDir_in);
      const t = float(hitDist_in);
      const swayAmp = float(swayAmp_in);
      const nGeom = vec3(nGeom_in);
      const sunDir = normalize(vec3(sunDir_in));
      const uTime = float(timeSec_in);
      const hoverW = float(hoverW_in);
      const ptrVec = vec3(ptrVec_in);
      const isUpperBasin = float(isUpperBasin_in);
      const rPoolCheck = float(rPoolCheck_in);

      const outCol = vec3(0.0).toVar();

      If(isUpperBasin.greaterThan(0.5), () => {
        const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
        const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
        const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
        const cBurntSienna = vec3(...MINERAL_PALETTE.burntSienna.rInfLinear);
        const cHematiteRust = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear);
        const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
        const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
        const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
        const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
        const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

        const V = rd.negate();
        const sh = vec3(evalWestShadowAndAoFn(pHit, nGeom, sunDir, t, swayAmp, float(0.0))).x;
        const sunRadiance = mix(
          cBoneCalcite,
          mix(cSporeSulfur, cRealgarAmber, float(0.4)),
          float(0.32)
        ).mul(3.18);

        const pWx = pHit.x;
        const pWz = pHit.z;

        // Multi-scale capillary interference wavelets breaking up concentric bullseye rings!
        const dImpVec = vec2(pWx.sub(FALL_UPPER_IMPACT_X), pWz.sub(FALL_UPPER_Z));
        const rImpact = length(dImpVec);
        const impDir = dImpVec.div(max(float(0.045), rImpact));

        // Cross-basin wind-capillary facet waves at irrational angles + rim-reflected interference
        const capA = sin(pWx.mul(15.8).add(pWz.mul(9.4)).sub(uTime.mul(2.9)));
        const capB = cos(pWx.mul(-11.6).add(pWz.mul(19.2)).add(uTime.mul(3.6)));
        const capC = sin(pWx.mul(29.4).sub(pWz.mul(23.7)).sub(uTime.mul(5.2)).add(capA.mul(1.15)));
        const capD = cos(pWx.mul(-41.2).sub(pWz.mul(34.6)).add(uTime.mul(6.8)).add(capB.mul(1.1)));

        // Non-axisymmetric phase-warped outward plunge ripples (shatters bullseye symmetry naturally!)
        const impWarp = capA.mul(0.82).add(capB.mul(0.68));
        const impEnv = float(bellTsl(rImpact.div(0.68)));
        const ripSlope = cos(rImpact.mul(27.5).sub(uTime.mul(7.6)).add(impWarp))
          .mul(0.54)
          .add(cos(rImpact.mul(46.0).sub(uTime.mul(11.4)).sub(impWarp.mul(0.85))).mul(0.46))
          .mul(impEnv)
          .mul(0.038);

        // Subtle rim-reflected standing meniscus wavelets near travertine edge
        const rimWave = cos(rPoolCheck.mul(34.0).add(uTime.mul(4.8)).add(capB.mul(1.1)))
          .mul(smoothstep(float(0.32), float(WEST_POOL_INNER_R), rPoolCheck))
          .mul(0.011);
        const rimDir = vec2(pWx.sub(WEST_POOL_X), pWz.sub(WEST_POOL_Z)).div(
          max(float(0.05), rPoolCheck)
        );

        // Cross-basin capillary slopes catching pinpoint specular highlights
        const capGx = capA
          .mul(0.017)
          .sub(capB.mul(0.013))
          .add(capC.mul(0.019))
          .sub(capD.mul(0.012));
        const capGz = capB
          .mul(0.017)
          .add(capA.mul(0.013))
          .sub(capC.mul(0.017))
          .add(capD.mul(0.012));

        // Interactive hover ripple
        const hoverDist = length(
          vec2(
            pWx.sub(WEST_POOL_X).sub(ptrVec.x.mul(0.28)),
            pWz.sub(WEST_POOL_Z).sub(ptrVec.y.mul(0.24))
          )
        );
        const hoverRip = cos(hoverDist.mul(22.0).sub(uTime.mul(6.2)))
          .mul(exp(hoverDist.mul(-2.2)))
          .mul(hoverW)
          .mul(0.02);

        const dWx = impDir.x.mul(ripSlope).add(rimDir.x.mul(rimWave)).add(capGx).add(hoverRip);
        const dWz = impDir.y
          .mul(ripSlope)
          .add(rimDir.y.mul(rimWave))
          .add(capGz)
          .add(hoverRip.mul(0.75));
        const nWater = normalize(vec3(dWx.negate(), float(1.0), dWz.negate()));

        // Exact Snell refraction into stepped 2-tier travertine bowl floor (n_air / n_water = 0.75)
        const cosI = clamp(dot(nWater, V), float(0.02), float(1.0));
        const sinT2 = max(float(0.0), float(1.0).sub(cosI.mul(cosI))).mul(0.5625);
        const cosT = sqrt(max(float(0.06), float(1.0).sub(sinT2)));
        const rdRefr = normalize(rd.mul(0.75).add(nWater.mul(float(0.75).mul(cosI).sub(cosT))));

        const normR = clamp(rPoolCheck.div(WEST_POOL_INNER_R + 0.02), float(0.0), float(1.0));
        const outerShelfStep = smoothstep(float(0.62), float(0.74), normR);
        const geomDepth = mix(
          float(0.62).sub(normR.mul(normR).mul(0.28)),
          float(0.12).add(float(1.0).sub(normR).mul(0.11)),
          outerShelfStep
        );
        const invNegRy = float(1.0).div(max(float(0.22), rdRefr.y.negate()));
        const opticalPath = geomDepth.mul(min(invNegRy, float(2.65)));
        const pSub = pHit.add(rdRefr.mul(opticalPath));

        // Sunlit stepped submerged travertine bowl floor (warm calcite rim shelf -> shaded deeper plunge pit)
        const subBand = sin(
          length(vec2(pSub.x.sub(WEST_POOL_X), pSub.z.sub(WEST_POOL_Z)))
            .mul(22.0)
            .add(pSub.y.mul(11.0))
        )
          .mul(0.5)
          .add(0.5);
        const stepLipLift = float(bellTsl(normR.sub(0.68).div(0.044))).mul(0.36);
        const rimBowlAo = float(1.0).sub(smoothstep(float(0.82), float(0.99), normR).mul(0.42));
        const subFloorAlbedo = mix(
          mix(cYellowOchre.mul(0.64), cWarmKaolin.mul(0.74), float(0.34).add(subBand.mul(0.26))),
          cBoneCalcite.mul(0.98),
          outerShelfStep.mul(0.46).add(stepLipLift)
        ).mul(rimBowlAo);

        // Razor-sharp dancing golden-aqua dual-interference caustics on submerged travertine bowl!
        const subCausticRaw = float(evalWestCaustic(vec2(pSub.x.mul(1.85), pSub.z.mul(1.85)), uTime));
        const subCaustic = subCausticRaw.mul(subCausticRaw);
        const causticTint = mix(
          cCeladon.mul(1.18),
          mix(cBoneCalcite, cSporeSulfur, float(0.42)),
          float(0.62)
        );
        const subSunLight = sunRadiance
          .mul(sh)
          .mul(float(0.28).add(subCaustic.mul(2.15)))
          .add(causticTint.mul(subCaustic.mul(sh.mul(0.78).add(0.22))))
          .add(mix(cAzurite.mul(0.22), cVerdigris.mul(0.46), float(0.54)).mul(0.32));
        const subRadiant = subFloorAlbedo.mul(subSunLight);

        // Crystal-clear deeper Havasu turquoise-emerald Beer-Lambert translucency (low milky turbidity!)
        const poolExtinction = vec3(3.65, 0.78, 0.56);
        const poolTrans = exp(poolExtinction.mul(opticalPath.negate()));
        const havasuScatter = mix(
          cVerdigris.mul(0.24),
          mix(cAzurite.mul(0.28), cCeladon.mul(0.2), float(0.36)),
          float(0.44)
        );
        const poolScatterLit = havasuScatter.mul(mix(vec3(0.2, 0.42, 0.48), sunRadiance.mul(0.22), sh));
        const refractedPool = subRadiant.mul(poolTrans).add(poolScatterLit.mul(vec3(1.0).sub(poolTrans)));

        // Delicate cellular aerated foam lace around waterfall impact, rim meniscus & weir drift!
        const foamW1 = sin(pWx.mul(40.0).add(pWz.mul(28.0)).sub(uTime.mul(5.8)));
        const foamW2 = cos(pWx.mul(-33.0).add(pWz.mul(43.0)).add(uTime.mul(5.0)));
        const foamW3 = sin(rImpact.mul(30.0).sub(uTime.mul(7.4)).add(foamW1.mul(1.65)));
        const foamLaceCell = smoothstep(
          float(0.34),
          float(0.8),
          foamW1.mul(0.42).add(foamW2.mul(0.38)).add(foamW3.mul(0.2))
        );
        const plungeFoamLace = float(bellTsl(rImpact.div(0.28)))
          .mul(foamLaceCell)
          .add(float(bellTsl(rImpact.div(0.11))).mul(0.9));
        const rimMeniscusFoam = smoothstep(float(0.88), float(0.985), normR)
          .mul(smoothstep(float(0.44), float(0.86), foamW1.mul(0.5).add(foamW2.mul(0.5))))
          .mul(0.4);
        const weirFoamStreak = float(bellTsl(pWz.sub(FALL_LOWER_Z).div(0.13)))
          .mul(smoothstep(float(FALL_UPPER_IMPACT_X), float(FALL_LOWER_LIP_X), pWx))
          .mul(smoothstep(float(0.52), float(0.88), foamW1.mul(0.5).add(foamW2.mul(0.5))))
          .mul(0.42);
        const foamMask = clamp(
          max(plungeFoamLace, max(rimMeniscusFoam, weirFoamStreak)),
          float(0.0),
          float(0.92)
        );
        const foamLitCol = mix(cCeladon.mul(0.62), cBoneCalcite.mul(1.28), float(0.52).add(sh.mul(0.48)));

        const poolBody = mix(refractedPool, foamLitCol, foamMask);

        // Ultra-Lean 5-Step Reflected Raymarch + Analytical Grotto-Wall Normal (`5` SDF taps vs `11`!)
        const rdRefl = normalize(reflect(rd, nWater));
        const tR = float(0.08).toVar();
        const hitR = float(0.0).toVar();

        Loop(5, () => {
          const pR = pHit.add(rdRefl.mul(tR));
          const dR = float(shadowSdfFn(pR, swayAmp));
          const epsR = max(float(0.018), tR.mul(0.005));
          If(dR.lessThan(epsR), () => {
            hitR.assign(1.0);
            Break();
          });
          tR.addAssign(max(epsR, dR.mul(1.15)));
          If(tR.greaterThan(12.5), () => {
            Break();
          });
        });

        const reflCol = vec3(evalWestDesertSky(rdRefl, sunDir)).toVar();
        If(hitR.greaterThan(0.5), () => {
          const pR = pHit.add(rdRefl.mul(tR));
          const nearRimR = invSmoothstep(0.72, 0.94, float(sdf.evalWestBasinRadiusTsl(pR))).mul(
            invSmoothstep(WEST_POOL_WATER_Y + 0.14, WEST_POOL_WATER_Y + 0.3, pR.y)
          );
          // Analytical grotto-wall & rim reflection normal (0 extra SDF gradient taps!)
          const nR = normalize(
            vec3(
              pR.x.lessThan(0.0).select(float(0.86), float(-0.86)),
              float(0.28).add(nearRimR.mul(0.68)),
              float(-0.34)
            )
          );
          const rStrat = sin(pR.y.mul(8.5).add(pR.z.mul(0.55))).mul(0.5).add(0.5);
          const rCliffCol = mix(
            mix(cHematiteRust.mul(0.76), cBurntSienna.mul(0.88), rStrat),
            cYellowOchre.mul(0.68),
            rStrat.mul(0.32)
          );
          const rAlb = mix(rCliffCol, cWarmKaolin.mul(0.84), nearRimR);

          const rNdotL = max(float(0.0), dot(nR, sunDir));
          const rSunLit = smoothstep(float(-2.15), float(0.55), pR.y).mul(0.64).add(0.36);
          const rLit = rAlb.mul(
            sunRadiance
              .mul(rNdotL.mul(rSunLit).mul(0.82))
              .add(cAzurite.mul(0.24))
              .add(cBurntSienna.mul(0.16))
          );
          const reflFallGlow = float(bellTsl(pR.z.sub(FALL_UPPER_Z).div(0.32)))
            .mul(float(bellTsl(pR.x.sub(FALL_UPPER_LIP_X + 0.16).div(0.35))))
            .mul(smoothstep(float(WEST_POOL_WATER_Y), float(FALL_UPPER_TOP_Y), pR.y));
          const rWithFall = mix(
            rLit,
            mix(cCeladon.mul(0.95), cBoneCalcite.mul(1.28), float(0.64)),
            reflFallGlow.mul(0.62)
          );

          const rFog = clamp(float(1.0).sub(exp(tR.mul(-0.045))), float(0.0), float(0.52));
          const rFogCol = mix(cWarmKaolin.mul(0.52), cAzurite.mul(0.46), float(0.48));
          reflCol.assign(mix(rWithFall, rFogCol, rFog));
        });

        // Physical dielectric Schlick Fresnel (crisp cliff/sky reflection suppressed cleanly on foam)
        const omW = float(1.0).sub(cosI);
        const omW2 = omW.mul(omW);
        const rawFresW = float(0.026).add(float(0.954).mul(omW2.mul(omW2).mul(omW)));
        const fresW = clamp(rawFresW.mul(1.22), float(0.05), float(0.92)).mul(
          float(1.0).sub(foamMask.mul(0.88))
        );

        // Pinpoint bright golden desert sun-glint sparkles flashing across capillary facets!
        const hW = normalize(sunDir.add(V));
        const nh = max(float(0.0), dot(nWater, hW));
        const nh2 = nh.mul(nh);
        const nh4 = nh2.mul(nh2);
        const nh8 = nh4.mul(nh4);
        const nh16 = nh8.mul(nh8);
        const nh64 = nh16.mul(nh16).mul(nh16).mul(nh16);
        const nh256 = nh64.mul(nh64).mul(nh64).mul(nh64);
        const sunSparkle = mix(cBoneCalcite, cSporeSulfur, float(0.34))
          .mul(nh256.mul(6.4).add(nh64.mul(0.95)).add(nh16.mul(0.18)))
          .mul(sh.mul(0.88).add(0.12))
          .mul(float(1.0).sub(foamMask.mul(0.72)));

        const litPool = mix(poolBody, reflCol, fresW).add(sunSparkle);
        outCol.assign(applyWestCanyonFog(litPool, pHit, t, float(0.0)));
      }).Else(() => {
        outCol.assign(shadeWestGorgeRiverFn(pHit, rd, t, sunDir, uTime));
      });

      return outCol;
    }
  ).setLayout({
    name: 'westShadeWater',
    type: 'vec3',
    inputs: [
      { name: 'pHit', type: 'vec3' },
      { name: 'rayDir', type: 'vec3' },
      { name: 'hitDist', type: 'float' },
      { name: 'swayAmp', type: 'float' },
      { name: 'nGeom', type: 'vec3' },
      { name: 'sunDir', type: 'vec3' },
      { name: 'timeSec', type: 'float' },
      { name: 'hoverW', type: 'float' },
      { name: 'ptrVec', type: 'vec3' },
      { name: 'isUpperBasin', type: 'float' },
      { name: 'rPoolCheck', type: 'float' },
    ],
  });

  /**
   * Outlined 3-tap hash-jittered crepuscular slot-canyon sunbeams (skipped completely on foreground `tScene < 2.2`).
   */
  const evalWestSunbeamsFn = Fn(
    ([rayOrig_in, rayDir_in, tScene_in, sunDir_in, hoverW_in, ptrVec_in]: [
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
      TslNode,
    ]) => {
      const roV = vec3(rayOrig_in);
      const rdV = vec3(rayDir_in);
      const tMax = float(tScene_in);
      const sunD = normalize(vec3(sunDir_in));
      const hW = float(hoverW_in);
      const ptrV = vec3(ptrVec_in);

      const outBeams = vec3(0.0).toVar();
      const tStart = float(2.55);
      const tEnd = min(tMax, float(15.6));

      // Zero cost on close-up foreground capstans, planks & travertine basin (`tScene < 2.2`)!
      If(tMax.greaterThan(2.2).and(tEnd.greaterThan(tStart.add(0.15))), () => {
        const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
        const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
        const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
        const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

        const beamAccum = float(0.0).toVar();
        const mistBeamBoost = float(0.0).toVar();
        const rayHash = fract(abs(sin(dot(rdV, vec3(127.1, 311.7, 74.7))).mul(43758.5453)));
        const spanT = tEnd.sub(tStart);
        const stepFrac = float(1.0 / 3.0);

        Loop(3, ({ i }: { i: TslNode }) => {
          const fS = float(i).add(rayHash).mul(stepFrac);
          const tSample = tStart.add(spanT.mul(fS));
          const pB = roV.add(rdV.mul(tSample));

          const dSunClear = float(shadowSdfFn(pB.add(sunD.mul(1.78)), float(0.0)));
          const sunVis = smoothstep(float(0.08), float(0.62), dSunClear);

          const diagCoord = pB.y
            .sub(pB.x.mul(0.86))
            .add(0.58)
            .sub(ptrV.y.mul(hW).mul(0.24));
          const archShaft = float(bellTsl(diagCoord.div(0.92)))
            .mul(smoothstep(float(3.0), float(5.2), pB.z))
            .mul(invSmoothstep(12.2, 14.6, pB.z))
            .mul(smoothstep(float(-4.4), float(-1.6), pB.y));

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

        const fwdCos = max(float(0.0), dot(rdV, sunD));
        const miePhase = float(0.68).add(fwdCos.mul(fwdCos).mul(0.62));
        const hoverGain = float(1.0).add(hW.mul(0.3));

        const desertShaftCol = mix(
          cRealgarAmber,
          mix(cYellowOchre, cBoneCalcite, float(0.58)),
          float(0.62)
        );
        const mistGoldCol = mix(cSporeSulfur, cBoneCalcite, float(0.56));

        outBeams.assign(
          desertShaftCol
            .mul(beamAccum)
            .add(mistGoldCol.mul(mistBeamBoost))
            .mul(miePhase)
            .mul(hoverGain)
        );
      });

      return outBeams;
    }
  ).setLayout({
    name: 'westEvalSunbeams',
    type: 'vec3',
    inputs: [
      { name: 'rayOrig', type: 'vec3' },
      { name: 'rayDir', type: 'vec3' },
      { name: 'tScene', type: 'float' },
      { name: 'sunDir', type: 'vec3' },
      { name: 'hoverW', type: 'float' },
      { name: 'ptrVec', type: 'vec3' },
    ],
  });

  const bundle: WestSdfOutlinedBundle = {
    shadowSdfFn,
    evalWestShadowAndAoFn,
    shadeWestWaterFn,
    evalWestSunbeamsFn,
    solidFnByFbm: new WeakMap(),
  };
  westSdfBundleCache.set(sdf, bundle);
  return bundle;
}

// ---------------------------------------------------------------------------
// 4. Outlined 7-Material Solid Surface Craft (Rope, Cedar, Stone, Travertine, Iron, Bronze, Embers)
// ---------------------------------------------------------------------------

function getWestSolidShadeFn(
  sdf: WestCanyonSdfApi,
  mineralToothFbm: (p: TslNode, scale: TslNode) => TslNode
): TslNode {
  const bundle = getWestSdfBundle(sdf);
  const existing = bundle.solidFnByFbm.get(mineralToothFbm);
  if (existing) return existing;

  const { evalWestShadowAndAoFn } = bundle;

  /** Outlined single-call 3D FBM wrapper keeping value-noise hash temps off `westShadeSolid`'s VGPR frame. */
  const westMineralFbmFn = Fn(([pPos_in, scVal_in]: [TslNode, TslNode]) => {
    return float(mineralToothFbm(vec3(pPos_in), float(scVal_in)));
  }).setLayout({
    name: 'westMineralToothFbm',
    type: 'float',
    inputs: [
      { name: 'pPos', type: 'vec3' },
      { name: 'scVal', type: 'float' },
    ],
  });

  const shadeWestSolidFn = Fn(
    ([
      pHit_in,
      rayDir_in,
      hitDist_in,
      swayAmp_in,
      partsVec_in,
      nGeom_in,
      sunDir_in,
      timeSec_in,
      hoverW_in,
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
    ]) => {
      const pHit = vec3(pHit_in);
      const rd = vec3(rayDir_in);
      const t = float(hitDist_in);
      const swayAmp = float(swayAmp_in);
      const parts = vec4(partsVec_in);
      const nGeom = vec3(nGeom_in);
      const sunDir = normalize(vec3(sunDir_in));
      const uTime = float(timeSec_in);
      const hoverW = float(hoverW_in);

      // Strictly natural pigments from MINERAL_PALETTE (zero digital neons)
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
      const dLimePart = parts.w;
      const absXHit = abs(pHit.x);

      // ---------------------------------------------------------------------
      // Tight Spatially Isolated Hardware & Accent Classification
      // - `westCanyonBridgeParts` runs ONLY inside `inBridgeOrCapstan`
      // - `westCanyonAccents` runs ONLY inside non-bridge `inTravOrPetra`
      // Zero wasted accent SDF evaluations on bare canyon cliffs or bridge hits!
      // ---------------------------------------------------------------------
      const dTimberPart = parts.y.toVar();
      const dIronPart = parts.z.toVar();
      const dRopePart = float(1e4).toVar();
      const dBronzePart = float(1e4).toVar();
      const dTravPart = float(1e4).toVar();
      const dSanctPart = float(1e4).toVar();
      const dBrazierPart = float(1e4).toVar();

      const nearCapstan = pHit.z
        .lessThan(1.38)
        .and(absXHit.lessThan(1.42))
        .and(pHit.y.greaterThan(-2.05))
        .and(pHit.y.lessThan(-0.4));
      const nearBridge = absXHit
        .lessThan(1.18)
        .and(pHit.z.greaterThan(0.7))
        .and(pHit.z.lessThan(11.6))
        .and(pHit.y.greaterThan(-2.58))
        .and(pHit.y.lessThan(-0.36));
      const nearFarAnchor = absXHit
        .lessThan(1.38)
        .and(pHit.z.greaterThan(10.8))
        .and(pHit.z.lessThan(12.45))
        .and(pHit.y.greaterThan(-2.05))
        .and(pHit.y.lessThan(-0.75));
      const inBridgeOrCapstan = nearCapstan.or(nearBridge).or(nearFarAnchor);

      // Gate `westCanyonBridgeParts` on `parts.z - dTotal < 0.012` (hardware hit proximity)!
      // Since `parts.z` already equals `min(dIron, dRope, dBronze)` from `westCanyonParts`, this skips
      // 100% of duplicate `westCanyonBridgeParts` calls on wooden planks, flagstones, piers & rock!
      If(inBridgeOrCapstan.and(parts.z.sub(dTotal).lessThan(0.012)), () => {
        if (sdf.westCanyonBridgeParts) {
          const bp = vec4(sdf.westCanyonBridgeParts(pHit, swayAmp));
          dTimberPart.assign(bp.x);
          dIronPart.assign(bp.y);
          dRopePart.assign(bp.z);
          dBronzePart.assign(min(dBronzePart, bp.w));
        } else {
          const acBridgeFallback = vec4(sdf.westCanyonAccents(pHit, swayAmp));
          dBronzePart.assign(min(dBronzePart, acBridgeFallback.x));
        }
      });

      // Skip `westCanyonAccents` on bare red sandstone inside the travertine & Petra bounding zones!
      const nearTravertine = pHit.x
        .lessThan(-1.05)
        .and(pHit.z.greaterThan(2.5))
        .and(pHit.z.lessThan(5.85))
        .and(pHit.y.greaterThan(-3.7))
        .and(pHit.y.lessThan(-1.3));
      const nearPetraSanctuary = pHit.z
        .greaterThan(12.2)
        .and(absXHit.lessThan(2.35))
        .and(pHit.y.greaterThan(-2.05))
        .and(pHit.y.lessThan(1.05));
      const nearBrazier = abs(absXHit.sub(WEST_BRAZIER_X))
        .lessThan(0.24)
        .and(abs(pHit.z.sub(WEST_BRAZIER_Z)).lessThan(0.24));
      const isLimestoneHit = dLimePart.sub(dTotal).lessThan(0.012);
      const inTravOrPetra = nearTravertine
        .and(isLimestoneHit)
        .or(nearPetraSanctuary.and(isLimestoneHit.or(nearBrazier)));

      If(inTravOrPetra, () => {
        const ac = vec4(sdf.westCanyonAccents(pHit, swayAmp));
        dBronzePart.assign(min(dBronzePart, ac.x));
        dTravPart.assign(ac.y);
        dSanctPart.assign(ac.z);
        dBrazierPart.assign(ac.w);
      });

      // Exact partition-of-unity material classification (Bronze > Rope > Iron; Embers > All)
      const isBrazierRaw = float(invSmoothstep(0.002, 0.008, dBrazierPart.sub(dTotal)));
      const isEmberCore = isBrazierRaw.mul(
        smoothstep(float(WEST_BRAZIER_Y - 0.062), float(WEST_BRAZIER_Y - 0.018), pHit.y)
      );
      const isBrazierMetal = isBrazierRaw.mul(float(1.0).sub(isEmberCore));

      const isBronze = max(
        float(invSmoothstep(0.0015, 0.006, dBronzePart.sub(dTotal))),
        isBrazierMetal
      ).mul(float(1.0).sub(isEmberCore));

      // Normalized dielectric weights (sum identically to 1.0 so per-material If branches blend seamlessly!)
      const wRope = float(invSmoothstep(0.0015, 0.006, dRopePart.sub(dTotal)));
      const r1 = float(1.0).sub(wRope);
      const wTimber = float(invSmoothstep(0.0015, 0.006, dTimberPart.sub(dTotal))).mul(r1);
      const r2 = r1.sub(wTimber);
      const wTrav = float(invSmoothstep(0.0018, 0.0065, dTravPart.sub(dTotal))).mul(r2);
      const r3 = r2.sub(wTrav);
      const wSanct = float(invSmoothstep(0.0018, 0.0065, dSanctPart.sub(dTotal))).mul(r3);
      const r4 = r3.sub(wSanct);
      const wFlag = float(invSmoothstep(0.0018, 0.0065, dLimePart.sub(dTotal))).mul(r4);
      const wSand = clamp(r4.sub(wFlag), float(0.0), float(1.0));

      const isIron = float(invSmoothstep(0.0015, 0.006, dIronPart.sub(dTotal)))
        .mul(float(1.0).sub(max(isEmberCore, isBronze)))
        .mul(float(1.0).sub(wRope));
      const isAnyMetal = clamp(isBronze.add(isIron), float(0.0), float(1.0));
      const isRopeActive = wRope.mul(float(1.0).sub(max(isEmberCore, isAnyMetal)));

      // ---------------------------------------------------------------------
      // Outlined 10-Step Shadow + 3-Tap Hybrid AO (Called BEFORE Material Blocks!)
      // Computing shadow+AO up front frees shadow/AO registers before material ALU!
      // ---------------------------------------------------------------------
      const shAo = vec3(evalWestShadowAndAoFn(pHit, nGeom, sunDir, t, swayAmp, float(1.0)));
      const sh = shAo.x;
      const ao = shAo.y;
      const aoTap1 = shAo.z;
      const crevicePatina = float(invSmoothstep(0.16, 0.78, aoTap1));
      const metalCrestMask = smoothstep(float(0.46), float(0.88), aoTap1);

      // Single primary 3D FBM tap (skipped on iron, bronze, embers & pure rope for maximum Metal FPS!)
      const macroGrain = float(0.5).toVar();
      If(isAnyMetal.lessThan(0.92).and(isEmberCore.lessThan(0.92)).and(wRope.lessThan(0.92)), () => {
        macroGrain.assign(westMineralFbmFn(pHit, float(2.8)));
      });

      // Base medium 3D grain (3 trig taps shared cleanly across materials); high-freq quartz-sand grit
      // (`ph4..ph6`, 68-128 rad/m) is gated STRICTLY to stone/travertine/flagstone/Petra hits!
      const distDamp = exp(t.mul(-0.072));
      const fineDistDamp = exp(t.mul(-0.155));

      const ph1 = dot(pHit, vec3(19.31, 14.73, 17.11)).add(macroGrain.mul(2.1));
      const ph2 = dot(pHit, vec3(-16.79, 23.47, 13.83)).sub(macroGrain.mul(1.8));
      const ph3 = dot(pHit, vec3(13.43, -18.17, 25.63)).add(macroGrain.mul(1.6));
      const mg1 = sin(ph1);
      const mg2 = cos(ph2);
      const mg3 = sin(ph3);

      const medField = clamp(
        mg1.mul(0.38).add(mg2.mul(0.34)).add(mg3.mul(0.28)).mul(0.5).add(0.5),
        float(0.0),
        float(1.0)
      );
      const medGrad3D = vec3(0.65, 0.49, 0.57)
        .mul(cos(ph1))
        .sub(vec3(-0.52, 0.73, 0.43).mul(sin(ph2)))
        .add(vec3(0.39, -0.53, 0.75).mul(cos(ph3)));

      // Stone-only quartz sand tooth (`ph4..ph6` skipped 100% on timber, rope, iron, bronze, embers!)
      const microField = medField.toVar();
      const microGrad3D = medGrad3D.mul(0.48).toVar();
      const crystalSpark = float(0.5).toVar();
      const needsStoneGrit = isAnyMetal
        .lessThan(0.995)
        .and(isEmberCore.lessThan(0.995))
        .and(wSand.add(wTrav).add(wSanct).add(wFlag).greaterThan(0.005));
      If(needsStoneGrit, () => {
        const ph4 = dot(pHit, vec3(68.4, -54.2, 62.7)).add(mg1.mul(1.3));
        const ph5 = dot(pHit, vec3(-96.2, 108.5, -84.3)).add(mg2.mul(1.25));
        const ph6 = dot(pHit, vec3(124.8, 98.6, -112.4)).add(mg3.mul(1.15));
        const mg4 = sin(ph4);
        const mg5 = cos(ph5);
        const mg6 = sin(ph6);

        microField.assign(
          clamp(
            mg1
              .mul(0.2)
              .add(mg2.mul(0.18))
              .add(mg3.mul(0.15))
              .add(mg4.mul(0.21))
              .add(mg5.mul(0.15))
              .add(mg6.mul(0.11))
              .mul(0.5)
              .add(0.5),
            float(0.0),
            float(1.0)
          )
        );
        crystalSpark.assign(mg5.mul(0.5).add(0.5));
        const fineGritGrad3D = vec3(0.64, -0.5, 0.58)
          .mul(cos(ph4))
          .sub(vec3(-0.57, 0.65, -0.5).mul(sin(ph5)).mul(0.84))
          .add(vec3(0.64, 0.51, -0.58).mul(cos(ph6)).mul(0.72))
          .mul(fineDistDamp);
        microGrad3D.assign(medGrad3D.mul(0.48).add(fineGritGrad3D.mul(1.04)));
      });

      // Shared per-material accumulators (prevents cross-material VGPR live-range overlap!)
      const dielAlbedo = vec3(0.0).toVar();
      const dielRough = float(0.0).toVar();
      const rawBump = vec3(0.0).toVar();
      const wetBoost = float(0.0).toVar();
      const varnishBoost = float(0.0).toVar();
      const ropeFuzzMask = float(0.0).toVar();

      // =====================================================================
      // DIELECTRIC MATERIAL BLOCKS (Skipped 100% on pure metal / ember hits!)
      // =====================================================================
      If(isAnyMetal.lessThan(0.995).and(isEmberCore.lessThan(0.995)), () => {
        // -------------------------------------------------------------------
        // Material 1: Crisp Stratified Navajo Sandstone + Wet Grotto Varnish & Crevice Moss
        // -------------------------------------------------------------------
        If(wSand.greaterThan(0.005), () => {
          const strataDip = sin(pHit.z.mul(0.22).add(pHit.x.mul(0.17)))
            .mul(0.13)
            .add(macroGrain.sub(0.5).mul(0.06));
          const yStrat = pHit.y.add(strataDip);

          const bedBroad = sin(yStrat.mul(5.4)).mul(0.5).add(0.5);
          const bedMedPhase = yStrat.mul(16.8).add(sin(yStrat.mul(5.4)).mul(0.52));
          const bedMed = sin(bedMedPhase).mul(0.5).add(0.5);
          const bedFinePhase = yStrat.mul(41.0).add(pHit.z.mul(1.2)).add(macroGrain.mul(0.68));
          const bedFine = sin(bedFinePhase).mul(0.5).add(0.5);
          const bedMicroPhase = yStrat.mul(92.0).add(pHit.x.mul(1.6)).add(pHit.z.mul(1.5));
          const bedMicro = sin(bedMicroPhase).mul(0.5).add(0.5);

          // Crisp horizontal sedimentary bedding-plane ledges
          const shelfFrac1 = fract(yStrat.mul(3.4).add(1024.0));
          const shelfCrease1 = smoothstep(float(0.875), float(0.988), shelfFrac1);
          const shelfFrac2 = fract(yStrat.mul(11.2).add(1024.0));
          const shelfCrease2 = smoothstep(float(0.84), float(0.984), shelfFrac2);
          const shelfEdgeSlope = shelfCrease1.mul(0.195).add(shelfCrease2.mul(0.11));

          // Clean vertical cleavage joint fissures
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
            exp(fracSinA.mul(fracSinA).mul(-205.0))
              .mul(smoothstep(float(0.45), float(0.82), macroGrain))
              .add(
                exp(fracSinB.mul(fracSinB).mul(-225.0)).mul(
                  smoothstep(float(0.48), float(0.86), float(1.0).sub(macroGrain))
                )
              ),
            float(0.0),
            float(1.0)
          );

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
              .mul(
                cos(pHit.z.mul(6.2).sub(pHit.x.mul(4.9)).add(pHit.y.mul(0.18))).mul(0.5).add(0.5)
              )
          );
          const dryDesertVarnish = varnishStreak
            .mul(steepWallMask)
            .mul(float(1.0).sub(inArchZone.mul(0.75)))
            .mul(smoothstep(float(0.42), float(0.82), macroGrain));

          // Glossy dark wet splash varnish directly behind upper waterfall & lower weir
          const upperSplashZ = float(bellTsl(pHit.z.sub(FALL_UPPER_Z).div(0.72)));
          const upperSplashX = float(invSmoothstep(-2.45, -1.52, pHit.x));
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
          const lowerSplashY = float(
            invSmoothstep(WEST_POOL_WATER_Y - 0.05, WEST_POOL_WATER_Y + 0.12, pHit.y)
          );
          const lowerSplashZone = lowerSplashZ.mul(lowerSplashX).mul(lowerSplashY);

          const wetCliffSplash = clamp(
            max(upperSplashZone, lowerSplashZone.mul(0.88)).mul(
              float(0.78).add(macroGrain.mul(0.28))
            ),
            float(0.0),
            float(1.0)
          );

          // Damp mossUmbrous cushion accents tucked STRICTLY into shaded wet grotto crevices beside waterfall!
          const grottoShadedCrevice = smoothstep(float(0.18), float(0.72), crevicePatina.add(float(1.0).sub(sh).mul(0.42)));
          const grottoMossCushion = smoothstep(float(0.2), float(0.52), wetCliffSplash)
            .mul(invSmoothstep(0.68, 0.96, wetCliffSplash))
            .mul(grottoShadedCrevice)
            .mul(smoothstep(float(0.42), float(0.78), macroGrain.mul(0.55).add(microField.mul(0.45))));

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
            bedFine.mul(0.25).add(bedMicro.mul(0.15))
          )
            .mul(float(1.0).sub(shelfCrease1.mul(0.28)).sub(shelfCrease2.mul(0.15)))
            .mul(float(1.0).sub(vertFracture.mul(0.38)))
            .add(cWarmKaolin.mul(microField.sub(0.5).mul(0.082).mul(float(0.5).add(fineDistDamp.mul(0.5)))));

          const manganeseCol = mix(cRawUmber.mul(0.22), cAzurite.mul(0.2), float(0.28));
          const varnishedStone = mix(strataLaminated, manganeseCol, dryDesertVarnish.mul(0.32));
          const mossedStone = mix(
            varnishedStone,
            mix(cMoss.mul(0.46), cRawUmber.mul(0.26), float(0.28)),
            grottoMossCushion.mul(0.62)
          );
          const wetStoneDeep = mossedStone.mul(mossedStone.mul(0.58).add(vec3(0.33, 0.27, 0.24)));
          const sandAlb = mix(mossedStone, wetStoneDeep, wetCliffSplash.mul(0.8));

          const sandRough = clamp(
            mix(mix(float(0.86), float(0.45), dryDesertVarnish), float(0.12), wetCliffSplash)
              .add(grottoMossCushion.mul(0.28))
              .add(microField.sub(0.5).mul(0.085)),
            float(0.12),
            float(0.93)
          );

          const sandstoneLedgeY = cos(bedMedPhase)
            .mul(0.072)
            .add(cos(bedFinePhase).mul(0.095))
            .add(cos(bedMicroPhase).mul(0.056).mul(fineDistDamp))
            .add(shelfEdgeSlope);
          const sandBump = microGrad3D
            .mul(float(0.105).add(grottoMossCushion.mul(0.08)))
            .add(
              vec3(
                cos(jointA).mul(vertFracture).mul(0.145),
                sandstoneLedgeY,
                sin(jointB).mul(vertFracture).mul(0.145)
              )
            )
            .mul(float(1.0).sub(wetCliffSplash.mul(0.55)));

          dielAlbedo.addAssign(sandAlb.mul(wSand));
          dielRough.addAssign(sandRough.mul(wSand));
          rawBump.addAssign(sandBump.mul(wSand));
          wetBoost.addAssign(wetCliffSplash.mul(wSand));
          varnishBoost.addAssign(dryDesertVarnish.mul(wSand));
        });

        // -------------------------------------------------------------------
        // Material 2: Pamukkale Travertine Basin (Organic Sinter Laminae, Non-Periodic Vugs, Wet Rim & Runoff)
        // -------------------------------------------------------------------
        If(wTrav.greaterThan(0.005), () => {
          const rPoolHit = float(sdf.evalWestBasinRadiusTsl(pHit));
          // Organic contour-hugging travertine sinter growth bands (FBM-warped, zero periodic waffle lattice!)
          const travWarp = macroGrain.sub(0.5).mul(2.85).add(mg1.mul(0.32));
          const sinterPhaseA = pHit.y.mul(32.0).add(rPoolHit.mul(16.5)).add(travWarp.mul(2.1));
          const sinterBandA = sin(sinterPhaseA).mul(0.5).add(0.5);
          const sinterPhaseB = pHit.y
            .mul(68.0)
            .sub(rPoolHit.mul(29.0))
            .add(travWarp.mul(3.4))
            .add(mg2.mul(0.65));
          const sinterBandB = cos(sinterPhaseB).mul(0.5).add(0.5);

          // Non-periodic cascaded domain-warped travertine vugs & irregular bedding fissures (0 waffle grid!)
          const wTravP = pHit.add(
            vec3(macroGrain.mul(0.15), macroGrain.mul(0.06), macroGrain.mul(-0.14))
          );
          const vugPh1 = dot(wTravP, vec3(31.7, 94.3, -24.1)).add(mg1.mul(2.4));
          const vug1 = sin(vugPh1);
          const vugPh2 = dot(wTravP, vec3(-47.3, 127.6, 53.9)).add(vug1.mul(1.95));
          const vug2 = cos(vugPh2);
          const vugPh3 = dot(wTravP, vec3(79.1, -63.4, 88.7)).sub(vug2.mul(1.75));
          const vug3 = sin(vugPh3);
          const vugCluster = smoothstep(float(0.42), float(0.84), macroGrain);
          const sinterVug = smoothstep(
            float(0.62),
            float(0.92),
            vug1.mul(0.34).add(vug2.mul(0.36)).add(vug3.mul(0.3)).mul(0.5).add(0.5)
          ).mul(vugCluster);
          const vugGrad3D = vec3(0.52, 0.78, -0.36)
            .mul(cos(vugPh1))
            .sub(vec3(-0.48, 0.72, 0.5).mul(sin(vugPh2)))
            .add(vec3(0.58, -0.46, 0.66).mul(cos(vugPh3)).mul(0.65))
            .mul(sinterVug)
            .mul(float(0.38).add(fineDistDamp.mul(0.62)));

          const travCream = mix(
            cWarmKaolin.mul(0.91),
            cBoneCalcite.mul(1.03),
            sinterBandA.mul(0.62).add(0.2)
          );
          const travOchreLayer = mix(cYellowOchre.mul(0.72), cBurntSienna.mul(0.52), float(0.28));
          const travDryBase = mix(
            travCream,
            travOchreLayer,
            smoothstep(float(0.48), float(0.88), sinterBandB).mul(0.3)
          ).mul(float(1.0).sub(sinterVug.mul(0.22)));

          // Glossy dark wet rim band straddling WEST_POOL_WATER_Y
          const innerRimProximity = float(
            invSmoothstep(WEST_POOL_INNER_R - 0.02, WEST_POOL_INNER_R + 0.12, rPoolHit)
          );
          const capillaryBand = float(
            invSmoothstep(WEST_POOL_WATER_Y + 0.006, WEST_POOL_WATER_Y + 0.048, pHit.y)
          );
          const innerWaterlineWet = innerRimProximity.mul(capillaryBand);

          // Wet runoff streaks down scalloped flutes below the rim & weir notch
          const fluteAngle = safeAtan2(pHit.z.sub(WEST_POOL_Z), pHit.x.sub(WEST_POOL_X));
          const fluteRunoffChannels = smoothstep(
            float(0.52),
            float(0.9),
            sin(fluteAngle.mul(13.0).add(macroGrain.mul(1.4)))
              .mul(0.5)
              .add(0.5)
              .mul(cos(fluteAngle.mul(23.0).sub(pHit.y.mul(1.4))).mul(0.5).add(0.5))
          );
          const outerApronWetStreaks = fluteRunoffChannels
            .mul(smoothstep(float(-2.78), float(-2.12), pHit.y))
            .mul(invSmoothstep(WEST_POOL_WATER_Y - 0.01, WEST_POOL_WATER_Y + 0.025, pHit.y))
            .mul(smoothstep(float(WEST_POOL_INNER_R - 0.04), float(WEST_POOL_INNER_R + 0.09), rPoolHit))
            .mul(0.78);

          const weirRunoffWet = float(
            bellTsl(pHit.z.sub(FALL_LOWER_Z).div(FALL_LOWER_WEIR_HALF_Z * 1.65))
          )
            .mul(smoothstep(float(FALL_LOWER_LIP_X - 0.3), float(FALL_LOWER_LIP_X - 0.02), pHit.x))
            .mul(invSmoothstep(WEST_POOL_WATER_Y + 0.014, WEST_POOL_WATER_Y + 0.052, pHit.y));

          const backSplashWet = float(
            bellTsl(length(vec2(pHit.x.sub(FALL_UPPER_IMPACT_X), pHit.z.sub(FALL_UPPER_Z))).div(0.58))
          ).mul(invSmoothstep(WEST_POOL_WATER_Y + 0.04, WEST_POOL_WATER_Y + 0.15, pHit.y));

          const travWetMask = clamp(
            max(
              max(innerWaterlineWet, weirRunoffWet),
              max(outerApronWetStreaks, backSplashWet.mul(0.75))
            ),
            float(0.0),
            float(1.0)
          );

          // Crisp dry white crystalline calcite mineral tide-line efflorescence crust right above waterline!
          const crystalGlint = smoothstep(float(0.56), float(0.92), crystalSpark);
          const calciteTideLine = float(bellTsl(pHit.y.sub(WEST_POOL_WATER_Y + 0.036).div(0.017)))
            .mul(max(innerRimProximity, max(weirRunoffWet.mul(0.85), outerApronWetStreaks.mul(0.5))))
            .mul(smoothstep(float(0.24), float(0.78), microField));

          const travWithTide = mix(
            travDryBase,
            cBoneCalcite.mul(float(1.12).add(crystalGlint.mul(0.12))),
            calciteTideLine.mul(0.76)
          );
          const travWetTone = mix(
            travWithTide.mul(0.48),
            mix(cRawUmber.mul(0.42), cCeladon.mul(0.44), float(0.44)),
            float(0.32)
          );
          const travAlb = mix(travWithTide, travWetTone, travWetMask.mul(0.8));

          const travRough = clamp(
            mix(float(0.78), float(0.14), travWetMask)
              .add(sinterVug.mul(0.12))
              .sub(calciteTideLine.mul(crystalGlint).mul(0.16)),
            float(0.13),
            float(0.9)
          );

          const travBump = microGrad3D
            .mul(0.058)
            .add(vugGrad3D.mul(0.072))
            .add(
              vec3(
                cos(sinterPhaseA).mul(0.022),
                cos(sinterPhaseA).mul(0.052).add(sin(sinterPhaseB).mul(0.03)),
                sin(sinterPhaseB).mul(0.022)
              )
            )
            .mul(float(1.0).sub(travWetMask.mul(0.54)));

          dielAlbedo.addAssign(travAlb.mul(wTrav));
          dielRough.addAssign(travRough.mul(wTrav));
          rawBump.addAssign(travBump.mul(wTrav));
          wetBoost.addAssign(travWetMask.mul(wTrav));
        });

        // -------------------------------------------------------------------
        // Material 3: Threshold Flagstones (`wFlag`) & Petra Rose-Sandstone (`wSanct`)
        // (Crisp Drove-Chisel Mason Tool Marks, Mortar-Joint Bevels & Fine Mineral Grain!)
        // -------------------------------------------------------------------
        const wCarvedStone = wSanct.add(wFlag);
        If(wCarvedStone.greaterThan(0.005), () => {
          const isTopFace = abs(nGeom.y).greaterThan(0.72);
          const isZFace = abs(nGeom.z).greaterThan(abs(nGeom.x));
          const alongStone = isZFace.select(pHit.x, pHit.z);
          const crossStone = isTopFace.select(pHit.z, pHit.y);

          const blkU = alongStone.mul(1.28).add(1024.0);
          const blkV = crossStone.mul(1.92).add(1024.0);
          const blkRowShift = fract(floor(blkV).mul(0.5).add(1024.0));
          const uBlk = fract(blkU.add(blkRowShift).add(1024.0));
          const vBlk = fract(blkV);
          const blkIdU = floor(blkU.add(blkRowShift));
          const blkIdV = floor(blkV);
          const blkTint = fract(abs(sin(blkIdU.mul(19.7).add(blkIdV.mul(53.3))).mul(43758.5453)));
          const chiselDirSign = blkTint.greaterThan(0.5).select(float(1.0), float(-1.0));

          // Crisp mortar-joint grooves + true beveled block-edge chamfers
          const dEdgeU = abs(uBlk.sub(0.5));
          const dEdgeV = abs(vBlk.sub(0.5));
          const jointU = smoothstep(float(0.474), float(0.496), dEdgeU);
          const jointV = smoothstep(float(0.468), float(0.495), dEdgeV);
          const bevelU = smoothstep(float(0.445), float(0.482), dEdgeU).mul(float(1.0).sub(jointU));
          const bevelV = smoothstep(float(0.435), float(0.478), dEdgeV).mul(float(1.0).sub(jointV));
          const signEdgeU = uBlk.sub(0.5).lessThan(0.0).select(float(-1.0), float(1.0));
          const signEdgeV = vBlk.sub(0.5).lessThan(0.0).select(float(-1.0), float(1.0));
          const ashlarJoint = max(jointU, jointV);

          // Hand-dressed diagonal drove-chisel mason tool marks (per-block chisel strike direction!)
          const chiselCoord = alongStone
            .mul(56.0)
            .add(crossStone.mul(36.0).mul(chiselDirSign))
            .add(blkTint.mul(6.28))
            .add(mg1.mul(0.55));
          const chiselFine = alongStone
            .mul(104.0)
            .add(crossStone.mul(68.0).mul(chiselDirSign))
            .add(blkTint.mul(12.5));
          const chiselTooth = sin(chiselCoord).mul(0.66).add(cos(chiselFine).mul(0.34)).mul(0.5).add(0.5);
          const chiselSlope = cos(chiselCoord).mul(0.048).add(sin(chiselFine).negate().mul(0.026).mul(fineDistDamp));

          // Suppress ashlar mortar on curved fluted Petra columns & sculpted moldings
          const isColumnZone = smoothstep(float(-1.3), float(-1.22), pHit.y)
            .mul(invSmoothstep(-0.34, -0.26, pHit.y))
            .mul(invSmoothstep(WEST_SANCTUARY_FACE_Z + 0.08, WEST_SANCTUARY_FACE_Z + 0.22, pHit.z));
          const sanctJoint = ashlarJoint.mul(float(1.0).sub(isColumnZone.mul(0.92)));
          const activeJoint = mix(ashlarJoint, sanctJoint, wSanct.div(max(wCarvedStone, float(1e-4))));

          // Petra Wadi Musa rose-sandstone mineral veins + dentil shadow band
          const petraVein = sin(pHit.y.mul(6.2).add(pHit.x.mul(0.45)).add(macroGrain.mul(0.55)))
            .mul(0.5)
            .add(0.5);
          const petraRoseWarm = mix(
            mix(cWarmKaolin.mul(0.86), cYellowOchre.mul(0.76), float(0.28).add(blkTint.mul(0.12))),
            mix(cBurntSienna.mul(0.82), cCinnabar.mul(0.56), float(0.24)),
            float(0.32).add(petraVein.mul(0.15))
          );
          const petraChiseled = mix(
            petraRoseWarm,
            cBoneCalcite.mul(0.94),
            chiselTooth.mul(0.16).add(microField.mul(0.09))
          ).mul(float(1.0).add(max(bevelU, bevelV).mul(0.06).mul(float(1.0).sub(isColumnZone))));

          const inDentilBand = smoothstep(float(-0.22), float(-0.2), pHit.y)
            .mul(invSmoothstep(-0.15, -0.135, pHit.y))
            .mul(invSmoothstep(1.68, 1.76, absXHit));
          const dentilTooth = smoothstep(
            float(0.35),
            float(0.75),
            sin(pHit.x.mul(36.0)).mul(0.5).add(0.5)
          );
          const sanctAlb = mix(petraChiseled, cRawUmber.mul(0.26), sanctJoint.mul(0.52)).mul(
            float(1.0).sub(inDentilBand.mul(dentilTooth).mul(0.45))
          );

          // Foreground cliffhead & promontory dressed desert flagstone slabs
          const flagBase = mix(
            mix(cWarmKaolin.mul(0.86), cYellowOchre.mul(0.74), float(0.22).add(blkTint.mul(0.16))),
            cBoneCalcite.mul(0.96),
            clamp(
              float(0.36).add(microField.sub(0.5).mul(0.26)).add(chiselTooth.mul(0.16)),
              float(0.12),
              float(0.8)
            )
          ).mul(float(1.0).add(max(bevelU, bevelV).mul(0.055)));
          const flagAlb = mix(flagBase, cRawUmber.mul(0.25), ashlarJoint.mul(0.58));

          const sanctRough = clamp(
            float(0.64)
              .add(sanctJoint.mul(0.22))
              .sub(chiselTooth.mul(0.06))
              .add(microField.sub(0.5).mul(0.07)),
            float(0.45),
            float(0.89)
          );
          const flagRough = clamp(
            float(0.68)
              .add(ashlarJoint.mul(0.2))
              .sub(chiselTooth.mul(0.05))
              .add(microField.sub(0.5).mul(0.09)),
            float(0.46),
            float(0.9)
          );

          // Crisp mortar bevel + diagonal drove-chisel micro-normal in world axes
          const jointSuppress = mix(
            float(1.0),
            float(1.0).sub(isColumnZone.mul(0.9)),
            wSanct.div(max(wCarvedStone, float(1e-4)))
          );
          // Negative height-gradient sign tilts `n = nGeom - rawBump` outward across block chamfers into mortar grooves
          const bevUVal = signEdgeU.negate().mul(bevelU.mul(0.14).add(jointU.mul(0.18))).mul(jointSuppress);
          const bevVVal = signEdgeV.negate().mul(bevelV.mul(0.14).add(jointV.mul(0.18))).mul(jointSuppress);

          const bumpX = isZFace.select(chiselSlope.add(bevUVal), chiselSlope.mul(0.35));
          const bumpY = isTopFace.select(
            float(0.0),
            chiselSlope.mul(0.65).mul(chiselDirSign).add(bevVVal)
          );
          const bumpZ = isTopFace.select(
            chiselSlope.mul(0.65).mul(chiselDirSign).add(bevVVal),
            isZFace.select(chiselSlope.mul(0.35), chiselSlope.add(bevUVal))
          );
          const carveBump = microGrad3D
            .mul(0.048)
            .add(vec3(bumpX, bumpY, bumpZ).mul(float(0.65).add(fineDistDamp.mul(0.35))))
            .mul(float(1.0).sub(activeJoint.mul(0.2)));

          dielAlbedo.addAssign(sanctAlb.mul(wSanct).add(flagAlb.mul(wFlag)));
          dielRough.addAssign(sanctRough.mul(wSanct).add(flagRough.mul(wFlag)));
          rawBump.addAssign(carveBump.mul(wCarvedStone));
        });

        // -------------------------------------------------------------------
        // Material 4: Tactile Split-Grain Hand-Hewn Desert-Cedar Bridge Boards (`wTimber`)
        // -------------------------------------------------------------------
        If(wTimber.greaterThan(0.005), () => {
          const sSpanHit = clamp(pHit.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
          const bxHit = pHit.x.sub(sin(sSpanHit.mul(Math.PI)).mul(swayAmp));
          const absBxHit = abs(bxHit);
          const yDeckNow = evalBridgeDeckYTsl(pHit.z);
          const xDeckNow = evalBridgeDeckHalfWTsl(pHit.z);

          // Unique per-plank hashes so NO two neighboring cedar boards ever repeat!
          const plankCoord = pHit.z.sub(WEST_BRIDGE_Z0).div(PLANK_PITCH).add(1024.5);
          const plankIdx = floor(plankCoord);
          const plankFracZ = fract(plankCoord).sub(0.5);
          const dzPlank = plankFracZ.mul(PLANK_PITCH); // exact meters from plank centerline [-0.12, +0.12]

          const plankHue = fract(abs(sin(plankIdx.mul(37.19).add(1.3)).mul(43758.5453)));
          const plankVal = fract(abs(sin(plankIdx.mul(91.73).add(7.1)).mul(43758.5453)));
          const plankSeed = fract(abs(sin(plankIdx.mul(157.31).add(19.4)).mul(43758.5453)));

          // Occasional subtle dark cedar heartwood knot uniquely placed per board
          const hasKnot = smoothstep(float(0.42), float(0.58), fract(plankHue.mul(3.7).add(plankVal.mul(2.3))));
          const knotX = plankVal.sub(0.5).mul(0.84);
          const knotZ = plankSeed.sub(0.5).mul(0.105);
          const dKnot = length(vec2(bxHit.sub(knotX).mul(4.8), dzPlank.sub(knotZ).mul(23.0)));
          const knotDeflect = float(bellTsl(dKnot.div(0.95))).mul(2.1).mul(hasKnot);
          const knotCore = float(bellTsl(dKnot.div(0.32))).mul(hasKnot);
          const knotRing = float(bellTsl(dKnot.sub(0.36).div(0.16))).mul(hasKnot);

          // Anisotropic cathedral-arch & longitudinal wood-grain fibers running along plank length (X!)
          const grainDriftZ = sin(bxHit.mul(1.65).add(plankSeed.mul(6.28)))
            .mul(0.022)
            .add(cos(bxHit.mul(3.4).sub(plankHue.mul(5.1))).mul(0.009));
          const cathedralDist = length(
            vec2(
              bxHit.sub(knotX.mul(0.45)).mul(1.25),
              dzPlank.add(grainDriftZ).mul(11.5).add(plankHue.sub(0.5).mul(1.5))
            )
          );
          const ringPhase = cathedralDist
            .mul(11.8)
            .add(dzPlank.mul(38.0))
            .add(macroGrain.mul(1.15))
            .add(knotDeflect)
            .add(plankSeed.mul(6.28));
          const earlyLateRing = smoothstep(float(0.24), float(0.86), sin(ringPhase).mul(0.5).add(0.5));

          // Crisp longitudinal split-cedar wood fiber grooves + micro-splinters (running along X!)
          const fiberPhase = dzPlank
            .mul(195.0)
            .add(sin(bxHit.mul(4.2).add(plankSeed.mul(6.28))).mul(2.8))
            .add(bxHit.mul(2.4))
            .add(knotDeflect.mul(3.2));
          const fiberMicroPhase = dzPlank
            .mul(355.0)
            .sub(bxHit.mul(3.8))
            .add(sin(fiberPhase).mul(0.65));
          const woodFiber = sin(fiberPhase).mul(0.5).add(0.5);
          const woodMicroFiber = cos(fiberMicroPhase).mul(0.5).add(0.5);

          // Fine dry longitudinal sun-check hairline cracks tapering naturally into the board
          const checkZ = dzPlank
            .sub(plankSeed.sub(0.5).mul(0.1))
            .sub(sin(bxHit.mul(2.5).add(plankVal.mul(6.28))).mul(0.007));
          const checkSpan = float(bellTsl(bxHit.sub(plankHue.sub(0.5).mul(0.68)).div(0.32)));
          const sunCheck = exp(checkZ.mul(checkZ).mul(-38000.0))
            .mul(checkSpan)
            .mul(smoothstep(float(0.32), float(0.74), plankVal));

          // Center foot-traffic wear path (|x| < 0.36 lighter bleached/burnished vs richer darker oiled edges!)
          const footWear = float(invSmoothstep(0.1, 0.42, absBxHit));
          const isPlankTop = smoothstep(float(0.52), float(0.84), nGeom.y);
          const isUnderStringer = float(1.0).sub(
            smoothstep(yDeckNow.sub(0.044), yDeckNow.sub(0.024), pHit.y)
          );

          // Crisp chamfered board-edge crevice darkening (suppressed on continuous under-deck stringers)
          const plankBevelCrevice = smoothstep(float(0.078), float(0.102), abs(dzPlank)).mul(
            float(1.0).sub(isUnderStringer)
          );

          // Dark iron/tannin weathering halos right around every inset bronze carriage bolt (`|x| = xDeck - 0.13`)
          const boltDx = absBxHit.sub(xDeckNow.sub(0.13));
          const boltDist = length(vec2(boltDx.mul(0.62), dzPlank.mul(1.15)));
          const boltTanninHalo = float(bellTsl(boltDist.div(0.036)))
            .mul(isPlankTop)
            .mul(float(1.0).sub(isUnderStringer));
          const hangerEdgeWeather = smoothstep(xDeckNow.sub(0.22), xDeckNow.sub(0.02), absBxHit);

          // Three distinct weathered desert-cedar plank varieties (zero repeating neighbor boards!)
          const cedarSienna = mix(cBurntSienna.mul(0.56), cYellowOchre.mul(0.62), float(0.42));
          const cedarDriftwood = mix(cWarmKaolin.mul(0.7), cYellowOchre.mul(0.58), float(0.46));
          const cedarAgedUmber = mix(cRawUmber.mul(0.42), cBurntSienna.mul(0.38), float(0.36));

          const plankVariety = mix(
            mix(cedarAgedUmber, cedarSienna, smoothstep(float(0.0), float(0.55), plankHue)),
            cedarDriftwood,
            smoothstep(float(0.45), float(1.0), plankHue)
          );
          const latewoodDark = mix(cRawUmber.mul(0.26), cBurntSienna.mul(0.32), float(0.38));
          const earlywoodLight = mix(plankVariety.mul(1.14), cWarmKaolin.mul(0.76), plankVal.mul(0.36));
          const grainedCedar = mix(earlywoodLight, latewoodDark, earlyLateRing.mul(0.54));

          // Apply foot-traffic sun-bleaching in center path vs richer oiled edges
          const footWornTone = mix(
            cWarmKaolin.mul(0.76),
            cBoneCalcite.mul(0.84),
            plankVal.mul(0.42).add(0.28)
          );
          const cedarTop = mix(
            grainedCedar.mul(float(0.92).sub(hangerEdgeWeather.mul(0.18))),
            mix(grainedCedar, footWornTone, float(0.52)),
            footWear.mul(0.78)
          )
            .mul(float(1.0).sub(woodFiber.mul(0.12)).sub(woodMicroFiber.mul(0.06).mul(fineDistDamp)))
            .mul(float(1.0).sub(knotCore.mul(0.62)).sub(knotRing.mul(0.24)))
            .mul(float(1.0).sub(sunCheck.mul(0.72)));

          const cedarSide = mix(cRawUmber.mul(0.22), cedarAgedUmber.mul(0.84), earlyLateRing.mul(0.5));
          const baseTimberAlb = mix(cedarSide, cedarTop, isPlankTop.mul(float(1.0).sub(isUnderStringer)));

          // Tannin/iron bolt stain (cool dark umber-slate weathering ring) + board-edge bevel darkening
          const tanninCol = mix(cRawUmber.mul(0.14), cAzurite.mul(0.12), float(0.32));
          const timberAlb = mix(
            mix(baseTimberAlb, tanninCol, boltTanninHalo.mul(0.68)),
            cRawUmber.mul(0.12),
            clamp(plankBevelCrevice.mul(0.66), float(0.0), float(0.76))
          );

          const timberRough = clamp(
            mix(float(0.82), float(0.54), footWear)
              .add(earlyLateRing.mul(0.06))
              .add(plankBevelCrevice.mul(0.12))
              .add(sunCheck.mul(0.15))
              .sub(boltTanninHalo.mul(0.08)),
            float(0.48),
            float(0.92)
          );

          // Crisp tangent-space fiber groove + cathedral ring + sun-check crack + outward chamfer bevel micro-normals!
          const bevelSlopeZ = dzPlank.negate().mul(plankBevelCrevice).mul(1.85);
          const checkSlopeZ = checkZ.mul(sunCheck).mul(48.0);
          const grainSlopeZ = cos(ringPhase)
            .mul(0.062)
            .add(cos(fiberPhase).mul(0.044).mul(float(0.45).add(fineDistDamp.mul(0.55))))
            .add(sin(fiberMicroPhase).negate().mul(0.026).mul(fineDistDamp))
            .add(checkSlopeZ)
            .add(bevelSlopeZ);
          const timberBump = vec3(
            mg1.mul(0.014).add(sin(ringPhase).mul(0.016)),
            float(0.0),
            grainSlopeZ
          );

          dielAlbedo.addAssign(timberAlb.mul(wTimber));
          dielRough.addAssign(timberRough.mul(wTimber));
          rawBump.addAssign(timberBump.mul(wTimber));
        });

        // -------------------------------------------------------------------
        // Material 5: Real 3-Strand Twisted Braided Natural Hemp / Manila Rope (`wRope`)
        // 1:1 Aligned with `WEST_ROPE_STRANDS`, `WEST_ROPE_CABLE_LAY_K`, `WEST_ROPE_MID_LAY_K`,
        // and `WEST_CAPSTAN_COIL_*` across capstan coils, main hawsers, mid-railings & back-stays!
        // -------------------------------------------------------------------
        If(wRope.greaterThan(0.005), () => {
          const sSpanR = clamp(pHit.z.sub(WEST_BRIDGE_Z0).div(BRIDGE_SPAN), float(0.0), float(1.0));
          const swayXR = sin(sSpanR.mul(Math.PI)).mul(swayAmp);
          const bxR = pHit.x.sub(swayXR);
          const absBxR = abs(bxR);
          const signBxR = bxR.lessThan(0.0).select(float(-1.0), float(1.0));
          const signXR = pHit.x.lessThan(0.0).select(float(-1.0), float(1.0));

          const ropeS = float(0.0).toVar();
          const ropeTheta = float(0.0).toVar();
          const ropeLayK = float(WEST_ROPE_CABLE_LAY_K).toVar();
          const ropeAxis = vec3(0.0, 0.0, 1.0).toVar();
          const ropeMirrorSign = signXR.toVar();
          const coilCrevice = float(0.0).toVar();
          const coilCreaseSlopeY = float(0.0).toVar();
          const oilTarGrip = float(0.0).toVar();

          // Classify which physical rope assembly `pHit` sits on (1:1 parity with `westCanyonSdf.ts`!):
          // A. Foreground Capstan Drum Coiled Windings (`WEST_CAPSTAN_COIL_Y0..Y1`, R_coil = 0.0215)
          const cxCap = absXHit.sub(WEST_CAPSTAN_X);
          const czCap = pHit.z.sub(WEST_CAPSTAN_Z);
          const cRadCap = length(vec2(cxCap, czCap));
          const chCap = pHit.y.sub(LANDING_TOP_Y);
          const waistCap = chCap.sub(0.195);
          const rCoilCenter = float(0.127).add(waistCap.mul(waistCap).mul(0.2));

          // Compare distance to capstan drum coils vs near back-stay departure `(0.97, -1.49, 0.57) -> (0.88, -0.62, 0.96)`
          const baN = vec3(
            WEST_BRIDGE_TOWER_X - 0.97,
            -0.62 - -1.49,
            WEST_STANCHION_NEAR_Z - 0.57
          );
          const lenNearStay = length(baN);
          const eAxN = baN.div(lenNearStay);
          const paN = vec3(absXHit.sub(0.97), pHit.y.add(1.49), pHit.z.sub(0.57));
          const sN = clamp(dot(paN, eAxN), float(0.0), lenNearStay);
          const perpN = paN.sub(eAxN.mul(sN));
          const dNearStayApprox = length(perpN).sub(0.023);
          const dCapCoilApprox = max(
            abs(cRadCap.sub(rCoilCenter)).sub(0.024),
            max(float(WEST_CAPSTAN_COIL_Y0 - 0.026).sub(pHit.y), pHit.y.sub(WEST_CAPSTAN_COIL_Y1 + 0.026))
          );

          const onCapstanCoil = pHit.z
            .lessThan(0.76)
            .and(pHit.y.lessThan(WEST_CAPSTAN_COIL_Y1 + 0.032))
            .and(dCapCoilApprox.lessThanEqual(dNearStayApprox.add(0.002)));

          If(onCapstanCoil, () => {
            const phiCap = safeAtan2(czCap, cxCap);

            // Exact 1:1 stacked helical rope turns wrapped around capstan barrel (0 seam at ±π!)
            const phaseHelix = pHit.y
              .sub(WEST_CAPSTAN_COIL_Y0)
              .div(WEST_CAPSTAN_COIL_PITCH)
              .sub(phiCap.div(TWO_PI));
            const dyCoil = phaseHelix
              .sub(floor(phaseHelix.add(0.5)))
              .mul(WEST_CAPSTAN_COIL_PITCH);
            const drCoil = cRadCap.sub(rCoilCenter);

            ropeTheta.assign(safeAtan2(dyCoil, drCoil));
            ropeS.assign(phiCap);
            ropeLayK.assign(float(WEST_CAPSTAN_COIL_LAY_K));

            // Circumferential tangent around capstan barrel
            const invCR = float(1.0).div(max(float(0.04), cRadCap));
            ropeAxis.assign(
              normalize(vec3(czCap.negate().mul(invCR).mul(signXR), float(0.0), cxCap.mul(invCR)))
            );

            // Deep dark crease between stacked adjacent hawser turns + signed coil-lip normal slope + lower-turn tar chafe
            const normTurn = abs(dyCoil).div(WEST_CAPSTAN_COIL_PITCH * 0.5);
            const turnCrevice = smoothstep(float(0.56), float(0.98), normTurn);
            coilCrevice.assign(turnCrevice);
            coilCreaseSlopeY.assign(
              dyCoil.div(WEST_CAPSTAN_COIL_PITCH * 0.5).mul(turnCrevice).mul(-0.26)
            );
            oilTarGrip.assign(
              float(invSmoothstep(WEST_CAPSTAN_COIL_Y0 + 0.015, WEST_CAPSTAN_COIL_Y0 + 0.11, pHit.y))
                .mul(0.68)
                .add(
                  smoothstep(
                    float(WEST_CAPSTAN_COIL_Y1 - 0.045),
                    float(WEST_CAPSTAN_COIL_Y1 + 0.01),
                    pHit.y
                  ).mul(0.32)
                )
            );
          }).Else(() => {
            // B. Near Back-Stay Anchor Rope (`(0.97, -1.49, 0.57) -> (0.88, -0.62, 0.96)`, exact 1:1 frame!)
            If(pHit.z.lessThan(WEST_STANCHION_NEAR_Z + 0.02), () => {
              const eUN = normalize(cross(vec3(0.0, 1.0, 0.0), eAxN));
              const eVN = cross(eAxN, eUN);

              ropeS.assign(sN);
              ropeTheta.assign(safeAtan2(dot(perpN, eVN), dot(perpN, eUN)));
              ropeLayK.assign(float(WEST_ROPE_CABLE_LAY_K));
              ropeAxis.assign(vec3(eAxN.x.mul(signXR), eAxN.y, eAxN.z));

              // Tarred seizing near capstan exit & stanchion saddle collar
              oilTarGrip.assign(
                max(
                  float(invSmoothstep(0.04, 0.2, sN)).mul(0.62),
                  smoothstep(float(0.76), float(0.94), sN).mul(0.68)
                )
              );
            }).Else(() => {
              // C. Far Back-Stay Anchor Rope (`(0.88, -0.98, 11.20) -> (1.08, -1.52, 12.15)`, exact 1:1 frame!)
              If(pHit.z.greaterThan(WEST_STANCHION_FAR_Z - 0.02), () => {
                const baF = vec3(
                  WEST_FAR_ANCHOR_X - WEST_BRIDGE_TOWER_X,
                  WEST_FAR_ANCHOR_Y - -0.98,
                  WEST_FAR_ANCHOR_Z - WEST_STANCHION_FAR_Z
                );
                const lenFarStay = length(baF);
                const eAxF = baF.div(lenFarStay);
                const eUF = normalize(cross(vec3(0.0, 1.0, 0.0), eAxF));
                const eVF = cross(eAxF, eUF);
                const paF = vec3(
                  absXHit.sub(WEST_BRIDGE_TOWER_X),
                  pHit.y.add(0.98),
                  pHit.z.sub(WEST_STANCHION_FAR_Z)
                );
                const sF = clamp(dot(paF, eAxF), float(0.0), lenFarStay);
                const perpF = paF.sub(eAxF.mul(sF));

                ropeS.assign(sF);
                ropeTheta.assign(safeAtan2(dot(perpF, eVF), dot(perpF, eUF)));
                ropeLayK.assign(float(WEST_ROPE_CABLE_LAY_K));
                ropeAxis.assign(vec3(eAxF.x.mul(signXR), eAxF.y, eAxF.z));

                oilTarGrip.assign(
                  max(
                    float(invSmoothstep(0.04, 0.2, sF)).mul(0.62),
                    smoothstep(float(0.82), float(1.06), sF).mul(0.65)
                  )
                );
              }).Else(() => {
                // D. Main Catenary Suspension Hawsers & Mid-Railing Safety Ropes (exact 1:1 dy = p.y - yCab!)
                const scR = clamp(
                  pHit.z.sub(WEST_STANCHION_NEAR_Z).div(BRIDGE_CABLE_SPAN),
                  float(0.0),
                  float(1.0)
                );
                const yCab = evalBridgeCableYTsl(pHit.z);
                const xCab = evalBridgeCableXTsl(pHit.z);
                const yMid = evalMidWireYTsl(pHit.z);
                const xMid = evalMidWireXTsl(pHit.z);

                const cabSlopeY = float(-0.36)
                  .sub(float(1.0).sub(scR.mul(2.0)).mul(3.44))
                  .div(BRIDGE_CABLE_SPAN);
                const cabSlopeX = float(1.0).sub(scR.mul(2.0)).mul(-0.64).div(BRIDGE_CABLE_SPAN);

                const dxCab = absBxR.sub(xCab);
                const dyCab = pHit.y.sub(yCab);
                const d2Cab = dxCab.mul(dxCab).add(dyCab.mul(dyCab));

                const dxMid = absBxR.sub(xMid);
                const dyMid = pHit.y.sub(yMid);
                const d2Mid = dxMid.mul(dxMid).add(dyMid.mul(dyMid));
                const isMidRope = d2Mid.lessThan(d2Cab);

                const dxR = isMidRope.select(dxMid, dxCab);
                const dyR = isMidRope.select(dyMid, dyCab);

                ropeS.assign(pHit.z.sub(WEST_STANCHION_NEAR_Z));
                ropeTheta.assign(safeAtan2(dyR, dxR));
                ropeLayK.assign(
                  isMidRope.select(float(WEST_ROPE_MID_LAY_K), float(WEST_ROPE_CABLE_LAY_K))
                );
                ropeAxis.assign(normalize(vec3(cabSlopeX.mul(signBxR), cabSlopeY, float(1.0))));
                ropeMirrorSign.assign(signBxR);

                // Authentic pine-tar / oil seizing grip darkening right beside bronze hanger clamps & stanchion collars!
                const hIdxR = floor(pHit.z.sub(HANGER_Z0).div(HANGER_PITCH).add(0.5));
                const hZR = clamp(
                  hIdxR.mul(HANGER_PITCH).add(HANGER_Z0),
                  float(HANGER_Z0),
                  float(HANGER_Z1)
                );
                const nearClamp = float(bellTsl(pHit.z.sub(hZR).div(0.068)));
                const nearStanchion = max(
                  float(bellTsl(pHit.z.sub(WEST_STANCHION_NEAR_Z).div(0.11))),
                  float(bellTsl(pHit.z.sub(WEST_STANCHION_FAR_Z).div(0.11)))
                );
                oilTarGrip.assign(
                  clamp(max(nearClamp.mul(0.76), nearStanchion.mul(0.8)), float(0.0), float(0.85))
                );
              });
            });
          });

          // 3-Strand Helical Lay Relief (`cos(3*theta - K*s)`)
          const layPhase = ropeTheta.mul(WEST_ROPE_STRANDS).sub(ropeS.mul(ropeLayK));
          const strandCos = cos(layPhase);
          const strandProfile = strandCos.mul(0.5).add(0.5); // 1.0 on strand crest, 0.0 in valley cleft
          const invStrand = float(1.0).sub(strandProfile);
          const invS2 = invStrand.mul(invStrand);
          // Razor-crisp deep V-valley crevice between the 3 twisted strands (pure algebraic pow4!)
          const strandCrevice = clamp(invS2.mul(invS2).mul(1.25).add(coilCrevice.mul(0.85)), float(0.0), float(1.0));

          // Secondary cross-twisted hemp yarn fibers (24 oblique yarns twisted counter-helically along each strand!)
          const yarnPhase1 = ropeTheta.mul(24.0).add(ropeS.mul(ropeLayK).mul(0.58));
          const yarnPhase2 = ropeTheta.mul(38.0).add(ropeS.mul(ropeLayK).mul(0.92)).add(sin(yarnPhase1).mul(0.65));
          const yarnStriation = sin(yarnPhase1).mul(0.62).add(cos(yarnPhase2).mul(0.38)).mul(0.5).add(0.5);
          const hempFiberGrit = sin(ropeS.mul(ropeLayK).mul(4.8).add(ropeTheta.mul(15.0)).add(mg1.mul(0.9)))
            .mul(0.5)
            .add(0.5);

          // Natural weathered golden-ochre / warm-kaolin / raw-umber manila hemp tone (`MINERAL_PALETTE` only!)
          const hempCrown = mix(
            mix(cYellowOchre.mul(0.92), cWarmKaolin.mul(0.86), float(0.46)),
            cBoneCalcite.mul(0.9),
            yarnStriation.mul(0.32).add(hempFiberGrit.mul(0.14))
          );
          const hempMid = mix(cYellowOchre.mul(0.64), cRawUmber.mul(0.56), float(0.44));
          const hempValley = mix(cRawUmber.mul(0.17), cBurntSienna.mul(0.15), float(0.28));
          const ropeFreshCol = mix(
            mix(hempMid, hempCrown, smoothstep(float(0.18), float(0.88), strandProfile)),
            hempValley,
            strandCrevice.mul(0.84)
          ).mul(float(0.86).add(yarnStriation.mul(0.22)).sub(hempFiberGrit.mul(0.06)));

          // Subtle dark weathered pine-tar / oil grip darkening inside bronze rope clamps & lower capstan turns
          const tarOilCol = mix(cRawUmber.mul(0.16), cHematiteRust.mul(0.12), float(0.22));
          const ropeAlb = mix(ropeFreshCol, tarOilCol, oilTarGrip.mul(0.62));

          // Coarse organic hemp fiber micro-roughness strictly in [0.76, 0.94]
          const ropeRough = clamp(
            float(0.84)
              .add(strandCrevice.mul(0.08))
              .add(hempFiberGrit.sub(0.5).mul(0.09))
              .sub(yarnStriation.mul(0.04))
              .sub(oilTarGrip.mul(0.08)),
            float(0.76),
            float(0.94)
          );

          // High-relief 3-strand helical lay + cross-twisted yarn tangent-space micro-normal perturbation!
          // Multiply `cross(ropeAxis, nGeom)` by `ropeMirrorSign` so left (-X) and right (+X) mirrored ropes match 3D SDF twist 1:1!
          const eTheta = normalize(
            cross(ropeAxis, nGeom).mul(ropeMirrorSign).add(vec3(1e-5, 1.3e-5, 0.7e-5))
          );
          const helicalGradDir = normalize(eTheta.mul(0.84).sub(ropeAxis.mul(0.54)));
          const yarnGradDir = normalize(eTheta.mul(0.92).add(ropeAxis.mul(0.39)));

          const layBump = helicalGradDir.mul(sin(layPhase).negate().mul(0.32));
          const yarnBump = yarnGradDir
            .mul(
              cos(yarnPhase1)
                .mul(0.085)
                .sub(sin(yarnPhase2).mul(0.048).mul(fineDistDamp))
            )
            .mul(float(1.0).sub(strandCrevice.mul(0.5)));
          const turnCreaseBump = vec3(float(0.0), coilCreaseSlopeY, float(0.0));
          const ropeBump = layBump
            .add(yarnBump)
            .add(turnCreaseBump)
            .add(medGrad3D.mul(0.022));

          dielAlbedo.addAssign(ropeAlb.mul(wRope));
          dielRough.addAssign(ropeRough.mul(wRope));
          rawBump.addAssign(ropeBump.mul(wRope));
          ropeFuzzMask.addAssign(
            float(1.0).sub(strandCrevice.mul(0.55)).sub(oilTarGrip.mul(0.45)).mul(wRope)
          );
        });
      });

      // ---------------------------------------------------------------------
      // Forged Wrought Iron & Burnished Architectural Bronze Micro-Normals
      // ---------------------------------------------------------------------
      If(isAnyMetal.greaterThan(0.005), () => {
        const ironPeenBump = microGrad3D.mul(0.026).mul(isIron);
        const bronzeBrush = cos(pHit.y.mul(132.0).add(mg1.mul(2.8))).mul(0.015);
        const bronzeBump = microGrad3D
          .mul(0.013)
          .add(vec3(mg3.mul(0.009), bronzeBrush, mg2.mul(0.009)))
          .mul(isBronze);
        rawBump.addAssign(ironPeenBump.add(bronzeBump));
      });

      const scaledBump = rawBump.mul(distDamp);
      const tanBump = scaledBump.sub(nGeom.mul(dot(scaledBump, nGeom)));
      const n = normalize(nGeom.sub(tanBump));

      // ---------------------------------------------------------------------
      // Material 6 & 7: Hand-Forged Charcoal Wrought Iron (`isIron`)
      //                 + Warm Brushed Architectural Bronze (`isBronze`)
      // ---------------------------------------------------------------------
      const ironBodyF0 = vec3(0.105, 0.112, 0.122);
      const ironEdgeWearF0 = mix(vec3(0.24, 0.25, 0.265), cBoneCalcite.mul(0.32), float(0.2));
      const ironCreviceF0 = mix(cRawUmber.mul(0.1), vec3(0.045, 0.048, 0.054), float(0.55));
      const ironF0 = mix(
        mix(ironBodyF0, ironEdgeWearF0, metalCrestMask.mul(0.62)),
        ironCreviceF0,
        crevicePatina.mul(0.55)
      );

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
      const brazierBronzeF0 = mix(
        vec3(0.15, 0.125, 0.095),
        bronzeBodyF0.mul(0.56),
        metalCrestMask.mul(0.65)
      );
      const bronzeF0 = mix(bronzeBaseF0, brazierBronzeF0, isBrazierVessel);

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

      const bronzeMetalMix = isBronze.div(max(isAnyMetal, float(1e-4)));
      const metalRough = mix(ironRough, bronzeRough, bronzeMetalMix);
      const metalF0 = mix(ironF0, bronzeF0, bronzeMetalMix);

      const matRough = mix(clamp(dielRough, float(0.12), float(0.94)), metalRough, isAnyMetal);
      const dielF0 = mix(vec3(0.038), vec3(0.064), clamp(wetBoost, float(0.0), float(1.0)));
      const matF0 = mix(dielF0, metalF0, isAnyMetal);

      // ---------------------------------------------------------------------
      // High-Contrast Slot-Canyon Chiaroscuro Lighting + Grotto Caustics
      // + Sunlit Fibrous Hemp Rim Scatter + Localized Brazier Firelight
      // ---------------------------------------------------------------------
      const sunRadiance = mix(
        cBoneCalcite,
        mix(cSporeSulfur, cRealgarAmber, float(0.4)),
        float(0.32)
      ).mul(3.18);

      const nDotL = max(float(0.0), dot(n, sunDir));
      // Soft fiber wrap-diffuse strictly on natural hemp rope so fibrous strands stay warm & tactile
      const ropeWrapNdotL = clamp(dot(n, sunDir).add(0.18).div(1.18), float(0.0), float(1.0));
      const effNdotL = mix(nDotL, ropeWrapNdotL, isRopeActive.mul(0.65));

      const inDeepDoorChamber = smoothstep(
        float(WEST_SANCTUARY_FACE_Z + 0.14),
        float(SANCTUARY_DOOR_Z - 0.16),
        pHit.z
      )
        .mul(invSmoothstep(0.38, 0.56, absXHit))
        .mul(invSmoothstep(-0.48, -0.32, pHit.y));
      const chamberShadow = float(1.0).sub(inDeepDoorChamber.mul(0.88));

      const skyHemi = clamp(n.y.mul(0.5).add(0.5), float(0.0), float(1.0));
      const coolAzuriteShade = mix(cAzurite.mul(0.84), cLapis.mul(0.72), float(0.38))
        .mul(float(0.1).add(skyHemi.mul(0.23)))
        .mul(float(1.0).sub(sh.mul(0.28)))
        .mul(ao)
        .mul(chamberShadow);

      const warmWallFacing = clamp(
        dot(n.xz, sunDir.xz.negate()).mul(0.5).add(0.5),
        float(0.0),
        float(1.0)
      );
      const warmCanyonBounce = mix(cBurntSienna.mul(0.88), cYellowOchre.mul(0.78), float(0.4))
        .mul(float(0.075).add(warmWallFacing.mul(0.135)).add(max(float(0.0), n.y.negate()).mul(0.1)))
        .mul(ao)
        .mul(chamberShadow);

      // Upward turquoise caustics bouncing from the travertine pool onto the shaded grotto overhang
      const turquoiseCausticBounce = vec3(0.0).toVar();
      const distToPool = length(
        vec3(
          pHit.x.sub(WEST_POOL_X),
          pHit.y.sub(WEST_POOL_WATER_Y + 0.35).mul(0.72),
          pHit.z.sub(WEST_POOL_Z)
        )
      );
      If(distToPool.lessThan(3.4).and(pHit.y.greaterThan(WEST_POOL_WATER_Y - 0.12)), () => {
        const grottoOverhangProx = float(bellTsl(distToPool.div(1.95))).mul(
          smoothstep(float(WEST_POOL_WATER_Y - 0.1), float(WEST_POOL_WATER_Y + 0.12), pHit.y)
        );
        const grottoCausticNet = float(
          evalWestCaustic(vec2(pHit.x.mul(1.18).add(pHit.y.mul(0.32)), pHit.z.mul(1.18)), uTime)
        );
        const grottoDownFace = max(float(0.0), n.y.negate().mul(0.72).add(0.28));
        turquoiseCausticBounce.assign(
          mix(cVerdigris.mul(0.72), cCeladon.mul(1.24), grottoCausticNet.mul(0.72).add(0.18))
            .mul(grottoOverhangProx)
            .mul(grottoDownFace)
            .mul(float(0.24).add(grottoCausticNet.mul(0.64)).add(hoverW.mul(0.18)))
            .mul(ao)
        );
      });

      // Intimate warm realgar-amber firelight from twin sanctuary tripod braziers (strictly z > 11.4!)
      const brazierDiff = vec3(0.0).toVar();
      const brazierSpec = vec3(0.0).toVar();
      const brazFlicker = float(1.0)
        .add(sin(uTime.mul(7.4)).mul(0.075))
        .add(cos(uTime.mul(13.9)).mul(0.036));

      If(pHit.z.greaterThan(11.4), () => {
        const sanctZone = smoothstep(float(11.4), float(12.3), pHit.z);
        const jambFade = float(
          invSmoothstep(WEST_SANCTUARY_FACE_Z + 0.25, SANCTUARY_DOOR_Z - 0.22, pHit.z)
        );
        const fireCol = mix(cRealgarAmber.mul(1.38), cCinnabar.mul(1.12), float(0.24)).mul(
          brazFlicker
        );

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
        brazierSpec.assign(
          vec3(evalGgxSpec(n, V, nearBrazDir, matRough, matF0)).mul(fireCol).mul(nearBrazAtten)
        );
      });

      const specSun = vec3(evalGgxSpec(n, V, sunDir, matRough, matF0))
        .mul(sunRadiance)
        .mul(sh)
        .mul(chamberShadow)
        .mul(float(1.0).sub(isRopeActive.mul(0.55)));
      const reflDir = reflect(rd, n);
      const rawEnvCol = vec3(evalCanyonEnv(reflDir, matRough, sunDir));

      const envLum = dot(rawEnvCol, vec3(0.2126, 0.7152, 0.0722));
      const neutralCharcoalEnv = mix(vec3(0.88, 0.9, 0.92), cBoneCalcite, float(0.24)).mul(
        envLum.mul(0.84)
      );
      const ironEnvCol = mix(rawEnvCol, neutralCharcoalEnv, float(0.84));
      const brazierEnvCol = mix(rawEnvCol, cWarmKaolin.mul(envLum.mul(0.65)), float(0.75));
      const metalEnvCol = mix(mix(rawEnvCol, brazierEnvCol, isBrazierVessel), ironEnvCol, isIron);

      const nDotV = clamp(dot(n, V), float(0.0), float(1.0));
      const omnv = float(1.0).sub(nDotV);
      const omnv2 = omnv.mul(omnv);
      const omnv3 = omnv2.mul(omnv);
      const fresnel5 = omnv2.mul(omnv2).mul(omnv);
      const specAo = clamp(ao.mul(ao).mul(0.55).add(ao.mul(0.45)), float(0.14), float(1.0));

      const cGrazingIron = mix(vec3(0.52, 0.54, 0.57), cBoneCalcite.mul(0.58), float(0.28));
      const cGrazingBronze = mix(cBoneCalcite.mul(0.86), cSporeSulfur.mul(0.78), float(0.44));
      const cGrazingMetal = mix(cGrazingIron, cGrazingBronze, bronzeMetalMix);
      const envFresnelMetal = mix(
        metalF0,
        cGrazingMetal,
        fresnel5.mul(float(1.0).sub(metalRough.mul(0.48)))
      );
      const metalEnvRefl = metalEnvCol
        .mul(envFresnelMetal)
        .mul(specAo)
        .mul(mix(float(0.96), float(1.16), bronzeMetalMix));

      const dielEnvWeight = clamp(
        float(0.11)
          .add(varnishBoost.mul(0.15))
          .add(wetBoost.mul(0.74))
          .mul(float(1.0).sub(isRopeActive.mul(0.78))),
        float(0.0),
        float(0.92)
      );
      const envFresnelDiel = mix(dielF0, cBoneCalcite.mul(0.7), fresnel5);
      const dielEnvRefl = rawEnvCol
        .mul(envFresnelDiel)
        .mul(dielEnvWeight)
        .mul(specAo)
        .mul(chamberShadow);

      // Sunlit fibrous dry-hemp fuzz rim scatter: `(1 - NdotV)^3 * sunLit` (algebraic omnv3, 0 pow!)
      const sunLitRope = float(0.24).add(sh.mul(0.76)).mul(float(0.35).add(ropeWrapNdotL.mul(0.65)));
      const ropeFuzzCol = mix(cBoneCalcite, mix(cYellowOchre, cWarmKaolin, float(0.45)), float(0.55));
      const ropeFuzzRim = ropeFuzzCol
        .mul(sunRadiance.mul(0.36))
        .mul(omnv3)
        .mul(sunLitRope)
        .mul(clamp(ropeFuzzMask, float(0.0), float(1.0)))
        .mul(ao);

      const totalDiffIrrad = sunRadiance
        .mul(effNdotL.mul(sh).mul(chamberShadow))
        .add(coolAzuriteShade)
        .add(warmCanyonBounce)
        .add(turquoiseCausticBounce)
        .add(brazierDiff);

      const dielLit = dielAlbedo.mul(totalDiffIrrad).add(dielEnvRefl).add(ropeFuzzRim);
      const ironDiffCol = mix(ironCreviceF0, ironBodyF0.mul(0.32), float(0.38));
      const bronzeDiffCol = mix(bronzeTarnishF0, bronzeBodyF0.mul(0.26), float(0.32));
      const metalCreviceDiff = mix(ironDiffCol, bronzeDiffCol, bronzeMetalMix)
        .mul(totalDiffIrrad)
        .mul(float(0.07).add(crevicePatina.mul(0.08)));
      const metalLit = metalCreviceDiff.add(metalEnvRefl);

      const litSurface = mix(dielLit, metalLit, isAnyMetal).add(specSun).add(brazierSpec).toVar();

      // Vivid fiery amber-orange / cinnabar brazier ember bed (guarded strictly to ember pixels!)
      If(isEmberCore.greaterThan(0.005), () => {
        const coalA = sin(pHit.x.mul(58.0).add(pHit.z.mul(44.0)).add(uTime.mul(4.6)));
        const coalB = cos(pHit.z.mul(62.0).sub(pHit.x.mul(38.0)).sub(uTime.mul(5.8)));
        const emberNoise = clamp(
          coalA.mul(0.55).add(coalB.mul(0.45)).mul(0.5).add(0.5),
          float(0.0),
          float(1.0)
        );
        const brazLocalR = length(vec2(absXHit.sub(WEST_BRAZIER_X), pHit.z.sub(WEST_BRAZIER_Z)));
        const emberCenter = float(invSmoothstep(0.01, 0.085, brazLocalR));
        const charEdge = mix(cRawUmber.mul(0.26), cHematiteRust.mul(0.92), emberNoise);
        const cinnabarGlow = mix(
          cCinnabar.mul(1.75),
          cRealgarAmber.mul(2.15),
          emberNoise.mul(0.6).add(0.25)
        );
        const flameCore = mix(
          cRealgarAmber.mul(2.35),
          cSporeSulfur.mul(2.25),
          emberCenter.mul(emberNoise)
        );
        const emberGlowCol = mix(
          charEdge,
          mix(
            cinnabarGlow,
            flameCore,
            clamp(emberCenter.mul(0.75).add(emberNoise.mul(0.25)), float(0.0), float(1.0))
          ),
          smoothstep(float(0.08), float(0.72), emberCenter.mul(0.68).add(emberNoise.mul(0.48)))
        ).mul(brazFlicker);
        litSurface.assign(mix(litSurface, emberGlowCol, isEmberCore));
      });

      const fogReduce = max(
        isAnyMetal.mul(0.62),
        max(isEmberCore.mul(0.9), max(inDeepDoorChamber.mul(0.86), isRopeActive.mul(0.32)))
      );
      return applyWestCanyonFog(litSurface, pHit, t, fogReduce);
    }
  ).setLayout({
    name: 'westShadeSolid',
    type: 'vec3',
    inputs: [
      { name: 'pHit', type: 'vec3' },
      { name: 'rayDir', type: 'vec3' },
      { name: 'hitDist', type: 'float' },
      { name: 'swayAmp', type: 'float' },
      { name: 'partsVec', type: 'vec4' },
      { name: 'nGeom', type: 'vec3' },
      { name: 'sunDir', type: 'vec3' },
      { name: 'timeSec', type: 'float' },
      { name: 'hoverW', type: 'float' },
    ],
  });

  bundle.solidFnByFbm.set(mineralToothFbm, shadeWestSolidFn);
  return shadeWestSolidFn;
}

/**
 * Thin wrapper invoking outlined `westShadeWater` or `westShadeSolid` WGSL functions.
 * Preserves exact exported `WestShadeContext` contract while keeping `main()` ultra-lean for Metal VGPRs.
 */
export function evalWestSolidAndWater(ctx: WestShadeContext): TslNode {
  const { mineralToothFbm, sdf } = ctx;

  const pHit = vec3(ctx.pHit);
  const rd = vec3(ctx.rd);
  const hitDist = float(ctx.t);
  const swayAmp = float(ctx.swayAmp);
  const parts = vec4(ctx.parts);
  const nGeom = vec3(ctx.nGeom);
  const sunDir = normalize(vec3(ctx.sunDir));
  const timeSec = float(ctx.uTime);
  const hoverW = float(ctx.hoverW);
  const ptrVec = vec3(ctx.ptr);

  const waterInfo = vec2(sdf.evalWestWaterSdfTsl(pHit));
  const isPoolWater = float(
    invSmoothstep(0.002, 0.009, waterInfo.x.sub(parts.x)).mul(
      smoothstep(float(0.68), float(0.92), nGeom.y)
    )
  );

  const bundle = getWestSdfBundle(sdf);
  const shadeSolidFn = getWestSolidShadeFn(sdf, mineralToothFbm);

  const outRgb = vec3(0.0).toVar();
  If(isPoolWater.greaterThan(0.5), () => {
    const rPoolCheck = float(sdf.evalWestBasinRadiusTsl(pHit));
    outRgb.assign(
      bundle.shadeWestWaterFn(
        pHit,
        rd,
        hitDist,
        swayAmp,
        nGeom,
        sunDir,
        timeSec,
        hoverW,
        ptrVec,
        waterInfo.y,
        rPoolCheck
      )
    );
  }).Else(() => {
    outRgb.assign(
      shadeSolidFn(pHit, rd, hitDist, swayAmp, parts, nGeom, sunDir, timeSec, hoverW)
    );
  });

  return outRgb;
}

// ---------------------------------------------------------------------------
// 5. Outlined Translucent Filamentary Backlit Waterfall Curtain & Plunge Crown
// ---------------------------------------------------------------------------

/**
 * Outlined analytical 3D parabolic waterfall curtain & breaking whitewater plunge spray (`0` FBM!).
 * Combines translucent emerald-aqua water-sheet refraction, multi-frequency aerated filament threads,
 * bright backlit golden rim glints, energetic leaping plunge crown, and sparkling lower weir cascade.
 */
const evalWestWaterfallFn = Fn(
  ([rayOrig_in, rayDir_in, tScene_in, sunDir_in, timeSec_in]: [
    TslNode,
    TslNode,
    TslNode,
    TslNode,
    TslNode,
  ]) => {
    const roV = vec3(rayOrig_in);
    const rdV = vec3(rayDir_in);
    const tMax = float(tScene_in);
    const sunD = normalize(vec3(sunDir_in));
    const tSec = float(timeSec_in);

    const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
    const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);
    const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
    const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
    const cVerdigris = vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear);
    const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);

    const accumCol = vec3(0.0).toVar();
    const accumAlpha = float(0.0).toVar();

    // Fast frustum early-out: waterfall strictly inhabits left grotto (`x < -0.95` around `z ~ 4.25`)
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

      // ---------------------------------------------------------------------
      // A. Upper Translucent Filamentary Backlit Waterfall Sheet (`+0.62 m -> -2.06 m`)
      // ---------------------------------------------------------------------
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

      // 2-shell loop (outer sunlit spray veil + inner refractive glassy water-sheet core)
      Loop(2, ({ i: shellIdx }: { i: TslNode }) => {
        const isInner = float(shellIdx).greaterThan(0.5);
        const tS = isInner.select(tU1.add(0.016), tU1.sub(0.034));
        If(tS.greaterThan(0.1).and(tS.lessThan(tMax)), () => {
          const pS = roV.add(rdV.mul(tS));
          const yMask = smoothstep(
            float(FALL_UPPER_BOT_Y - 0.06),
            float(FALL_UPPER_BOT_Y + 0.08),
            pS.y
          ).mul(invSmoothstep(FALL_UPPER_TOP_Y - 0.05, FALL_UPPER_TOP_Y + 0.04, pS.y));
          If(yMask.greaterThan(0.005), () => {
            const dropFrac = clamp(
              float(FALL_UPPER_TOP_Y).sub(pS.y).div(FALL_UPPER_TOP_Y - FALL_UPPER_BOT_Y),
              float(0.0),
              float(1.0)
            );
            const xSpine = float(FALL_UPPER_LIP_X).add(
              sqrt(dropFrac.add(0.014)).mul(FALL_UPPER_ARC_DX)
            );
            const halfWX = float(0.072).add(dropFrac.mul(0.112));
            const halfWZ = float(0.105).add(dropFrac.mul(0.07));
            const dxN = pS.x.sub(xSpine).div(halfWX);
            const dzN = pS.z.sub(FALL_UPPER_Z).div(halfWZ);
            const dRib = length(vec2(dxN, dzN));

            If(dRib.lessThan(1.08), () => {
              const fallSpeed = isInner.select(float(6.4), float(7.8));
              const fallTau = sqrt(dropFrac.add(0.022)).mul(16.8).sub(tSec.mul(fallSpeed));
              const uSheet = pS.x.sub(xSpine).mul(0.82).add(pS.z.sub(FALL_UPPER_Z).mul(0.58));
              const shellPhase = float(shellIdx).mul(2.17);

              const wFil1 = sin(
                uSheet.mul(19.7).add(fallTau.mul(0.84)).add(pS.z.mul(5.3)).add(shellPhase)
              );
              const wFil2 = cos(
                uSheet.mul(-33.1).add(fallTau.mul(1.58)).sub(pS.x.mul(6.7)).add(wFil1.mul(1.35))
              );
              const wFil3 = sin(uSheet.mul(53.4).sub(fallTau.mul(2.42)).add(wFil2.mul(1.25)));
              const shearWarp = clamp(
                wFil1.mul(0.42).add(wFil2.mul(0.36)).add(wFil3.mul(0.22)).mul(0.5).add(0.5),
                float(0.0),
                float(1.0)
              );

              // Multi-frequency aerated filament threads + falling sparkling droplet pearls!
              const braidPrimary = sin(uSheet.mul(50.0).add(shearWarp.mul(3.8)).add(fallTau.mul(0.62)))
                .mul(0.5)
                .add(0.5);
              const threadFine = sin(uSheet.mul(104.0).sub(shearWarp.mul(4.6)).add(fallTau.mul(1.35)))
                .mul(0.5)
                .add(0.5);
              const microSpray = sin(uSheet.mul(156.0).add(shearWarp.mul(3.4)).sub(fallTau.mul(2.25)))
                .mul(0.5)
                .add(0.5);
              const dropletPearls = smoothstep(
                float(0.48),
                float(0.84),
                cos(fallTau.mul(5.2).add(uSheet.mul(52.0)).add(shearWarp.mul(3.4)))
                  .mul(0.5)
                  .add(0.5)
                  .mul(microSpray)
              );

              const strandRaw = braidPrimary
                .mul(0.36)
                .add(threadFine.mul(0.35))
                .add(microSpray.mul(0.22))
                .add(dropletPearls.mul(0.42).mul(float(0.35).add(dropFrac.mul(0.65))))
                .mul(float(0.68).add(shearWarp.mul(0.58)));
              // Tight liquid filament threshold for crisp falling water threads (zero fuzzy feathers!)
              const sharpStrands = smoothstep(
                float(0.32).add(dropFrac.mul(0.12)),
                float(0.64),
                strandRaw
              );

              // Continuous translucent liquid sheet near spillway lip shredding into crisp aerated filaments
              const continuousLiquid = float(invSmoothstep(0.0, 0.34, dropFrac));
              const edgeFade = float(1.0).sub(
                smoothstep(float(0.36), float(0.98), dRib.add(shearWarp.sub(0.5).mul(0.24)))
              );
              const coreOpacity = isInner.select(float(0.58), float(0.76));
              const sheetAlpha = clamp(
                yMask
                  .mul(edgeFade)
                  .mul(
                    sharpStrands
                      .mul(0.86)
                      .add(dropletPearls.mul(0.32))
                      .add(continuousLiquid.mul(0.32))
                  )
                  .mul(coreOpacity),
                float(0.0),
                float(0.88)
              );

              // True 3D curved sheet normal for Fresnel refraction sheen & bright crisp backlit rim glints!
              const nSheet = normalize(
                vec3(
                  dxN.add(braidPrimary.sub(0.5).mul(0.62)).add(microSpray.sub(0.5).mul(0.42)),
                  float(0.2).add(dropletPearls.mul(0.28)),
                  dzN.add(threadFine.sub(0.5).mul(0.62))
                )
              );
              const nvSheet = clamp(dot(nSheet, rdV.negate()), float(0.0), float(1.0));
              const omSheet = float(1.0).sub(nvSheet);
              const rimFresnel = omSheet.mul(omSheet).mul(omSheet);

              const hFall = normalize(sunD.sub(rdV));
              const nhF = max(float(0.0), dot(nSheet, hFall));
              const nhF2 = nhF.mul(nhF);
              const nhF4 = nhF2.mul(nhF2);
              const nhF16 = nhF4.mul(nhF4).mul(nhF4).mul(nhF4);
              const nhF64 = nhF16.mul(nhF16).mul(nhF16).mul(nhF16);

              const fallSunAccess = smoothstep(float(-1.45), float(0.35), pS.y).mul(0.64).add(0.36);
              // Cooler translucent aqua-emerald liquid core contrasting against bright sparkling whitewater crests
              const refrEnvTint = mix(
                mix(cVerdigris.mul(0.42), cAzurite.mul(0.38), float(0.36)),
                cCeladon.mul(0.78),
                float(0.42).add(fallSunAccess.mul(0.28))
              );
              const aeratedCrest = mix(
                cBoneCalcite.mul(1.32),
                cSporeSulfur.mul(1.24),
                float(0.18).add(backSun2.mul(0.28))
              );
              // Crisp backlit water-edge glints + pinpoint droplet pearl flashes!
              const sunRimGlint = mix(
                cBoneCalcite,
                mix(cSporeSulfur, cRealgarAmber, float(0.32)),
                float(0.34)
              )
                .mul(
                  nhF16
                    .mul(2.15)
                    .add(nhF64.mul(4.8))
                    .add(rimFresnel.mul(1.45))
                    .add(backSun2.mul(0.5))
                )
                .mul(fallSunAccess)
                .mul(sharpStrands.mul(0.68).add(dropletPearls.mul(0.68)).add(rimFresnel.mul(0.42)));

              const sheetCol = mix(
                refrEnvTint.mul(float(0.74).add(fallSunAccess.mul(0.44))),
                aeratedCrest.mul(float(0.88).add(fallSunAccess.mul(0.38))),
                smoothstep(
                  float(0.24),
                  float(0.68),
                  sharpStrands.add(dropletPearls.mul(0.3)).sub(continuousLiquid.mul(0.2))
                )
              ).add(sunRimGlint);

              const rem = float(1.0).sub(accumAlpha);
              accumCol.addAssign(sheetCol.mul(sheetAlpha.mul(rem)));
              accumAlpha.addAssign(sheetAlpha.mul(rem));
            });
          });
        });
      });

      // ---------------------------------------------------------------------
      // B. Crisp Sparkling Whitewater Plunge Crown & Energetic Impact Splash Froth
      // ---------------------------------------------------------------------
      const crownCenter = vec3(
        float(FALL_UPPER_IMPACT_X),
        float(WEST_POOL_WATER_Y + 0.085),
        float(FALL_UPPER_Z)
      );
      const tCrownRaw = dot(crownCenter.sub(roV), rdV);
      If(tCrownRaw.greaterThan(0.1).and(tCrownRaw.lessThan(tMax.add(0.18))), () => {
        const tCrown = min(tCrownRaw, tMax.sub(0.01));
        const pCrown = roV.add(rdV.mul(tCrown));
        const qCrown = pCrown.sub(crownCenter);
        const dCrownEllip = length(vec3(qCrown.x, qCrown.y.mul(1.48), qCrown.z));

        If(dCrownEllip.lessThan(0.36), () => {
          const spWaveA = sin(qCrown.x.mul(46.0).add(qCrown.z.mul(36.0)).sub(tSec.mul(10.4)));
          const spWaveB = cos(qCrown.y.mul(62.0).sub(tSec.mul(12.2)).add(spWaveA.mul(1.55)));
          const spDroplets = smoothstep(
            float(0.46),
            float(0.84),
            sin(qCrown.x.mul(92.0).sub(qCrown.y.mul(78.0)).sub(tSec.mul(14.0))).mul(0.5).add(0.5)
          );
          const sprayBreak = smoothstep(
            float(0.26),
            float(0.7),
            spWaveA.mul(0.44).add(spWaveB.mul(0.44)).mul(0.5).add(0.5).add(spDroplets.mul(0.34))
          );

          const crownCore = float(invSmoothstep(0.03, 0.23, dCrownEllip)).mul(
            sprayBreak.mul(0.86).add(0.14)
          );
          const tightMist = float(invSmoothstep(0.08, 0.36, dCrownEllip))
            .mul(sprayBreak.mul(0.55).add(0.45))
            .mul(0.12);
          const sprayAlpha = clamp(crownCore.mul(0.74).add(tightMist), float(0.0), float(0.8));

          const sprayCol = mix(
            mix(cCeladon.mul(0.86), cBoneCalcite.mul(1.34), float(0.74).add(spDroplets.mul(0.24))),
            cSporeSulfur.mul(1.3),
            backSun2.mul(0.38).add(spDroplets.mul(0.24))
          );
          const remC = float(1.0).sub(accumAlpha);
          accumCol.addAssign(sprayCol.mul(sprayAlpha.mul(remC)));
          accumAlpha.addAssign(sprayAlpha.mul(remC));
        });
      });

      // ---------------------------------------------------------------------
      // C. Clean Sparkling Lower Spillover Cascade from Recessed Travertine Weir Notch
      // ---------------------------------------------------------------------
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
        const yMaskL = smoothstep(
          float(FALL_LOWER_BOT_Y - 0.05),
          float(FALL_LOWER_BOT_Y + 0.32),
          pL.y
        ).mul(invSmoothstep(FALL_LOWER_TOP_Y - 0.09, FALL_LOWER_TOP_Y + 0.03, pL.y));
        If(yMaskL.greaterThan(0.005), () => {
          const dropL = clamp(
            float(FALL_LOWER_TOP_Y).sub(pL.y).div(FALL_LOWER_TOP_Y - FALL_LOWER_BOT_Y),
            float(0.0),
            float(1.0)
          );
          const xCurveL = float(FALL_LOWER_LIP_X).add(
            sqrt(dropL.add(0.015)).mul(FALL_LOWER_ARC_DX)
          );
          const halfWLX = float(0.044).add(dropL.mul(0.058));
          const halfWLZ = float(0.09).add(dropL.mul(0.038));
          const dRibL = length(
            vec2(pL.x.sub(xCurveL).div(halfWLX), pL.z.sub(FALL_LOWER_Z).div(halfWLZ))
          );

          If(dRibL.lessThan(1.04), () => {
            const tauL = sqrt(dropL.add(0.02)).mul(18.6).sub(tSec.mul(8.2));
            const uLow = pL.x.sub(xCurveL).mul(0.75).add(pL.z.sub(FALL_LOWER_Z).mul(0.66));
            const sL1 = sin(uLow.mul(58.0).add(tauL.mul(0.78))).mul(0.5).add(0.5);
            const sL2 = cos(uLow.mul(106.0).sub(tauL.mul(1.62)).add(sL1.mul(1.9))).mul(0.5).add(0.5);
            const sL3 = sin(tauL.mul(3.8).add(uLow.mul(46.0))).mul(0.5).add(0.5);
            const strandL = smoothstep(
              float(0.22),
              float(0.76),
              sL1.mul(0.42).add(sL2.mul(0.38)).add(sL3.mul(0.2))
            );
            const lowerSparkle = smoothstep(float(0.62), float(0.96), sL2.mul(sL3));

            const edgeL = float(1.0).sub(smoothstep(float(0.32), float(1.0), dRibL));
            const alphaL = clamp(
              yMaskL.mul(edgeL).mul(strandL.mul(0.82).add(0.18)).mul(0.72),
              float(0.0),
              float(0.78)
            );

            const depthShadeL = smoothstep(
              float(FALL_LOWER_BOT_Y + 0.6),
              float(FALL_LOWER_TOP_Y - 0.35),
              pL.y
            );
            const colL = mix(
              mix(cAzurite.mul(0.44), cCeladon.mul(0.84), float(0.56).add(strandL.mul(0.34))),
              cBoneCalcite.mul(1.22),
              depthShadeL.mul(0.66).mul(strandL).add(0.14)
            ).add(mix(cBoneCalcite, cSporeSulfur, float(0.3)).mul(lowerSparkle.mul(0.68).mul(depthShadeL)));

            const remL = float(1.0).sub(accumAlpha);
            accumCol.addAssign(colL.mul(alphaL.mul(remL)));
            accumAlpha.addAssign(alphaL.mul(remL));
          });
        });
      });
    });

    return vec4(accumCol, accumAlpha);
  }
).setLayout({
  name: 'westEvalWaterfall',
  type: 'vec4',
  inputs: [
    { name: 'rayOrig', type: 'vec3' },
    { name: 'rayDir', type: 'vec3' },
    { name: 'tScene', type: 'float' },
    { name: 'sunDir', type: 'vec3' },
    { name: 'timeSec', type: 'float' },
  ],
});

/**
 * Thin wrapper invoking outlined `westEvalWaterfall` WGSL function (preserves exact exported signature).
 */
export function evalWestWaterfallAndMist(
  ro: TslNode,
  rd: TslNode,
  tScene: TslNode,
  sunDir: TslNode,
  uTime: TslNode,
  _mineralToothFbm: (p: TslNode, scale: TslNode) => TslNode
): TslNode {
  return evalWestWaterfallFn(vec3(ro), vec3(rd), float(tScene), vec3(sunDir), float(uTime));
}

// ---------------------------------------------------------------------------
// 6. Thin Wrapper for Outlined 4-Tap Crepuscular Slot-Canyon Sunbeams
// ---------------------------------------------------------------------------

/**
 * Thin wrapper invoking per-`sdf` `WeakMap`-cached outlined `westEvalSunbeams` WGSL function.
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
  const bundle = getWestSdfBundle(sdf);
  return bundle.evalWestSunbeamsFn(
    vec3(ro),
    vec3(rd),
    float(tScene),
    vec3(sunDir),
    float(hoverW),
    vec3(ptr)
  );
}
