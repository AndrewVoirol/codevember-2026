import * as THREE from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  cos,
  exp,
  float,
  max,
  min,
  mix,
  normalize,
  sin,
  smoothstep,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  SANCTUARY_CLIFF_RIM_Y,
  WEST_GORGE_WATER_Y,
  bellTsl,
  evalCanyonCurveXTsl,
  type TslNode,
  type WestPortalSharedHelpers,
} from './westCanyonConfig';
import {
  WEST_CANYON_SDF,
  evalWestCanyonEnvelopeCpu,
  evalWestCanyonSdfCpu,
  evalWestCanyonShadowCpu,
} from './westCanyonSdf';
import {
  evalWestDesertSky,
  evalWestSolidAndWater,
  evalWestSunbeams,
  evalWestWaterfallAndMist,
  toneMapMineral,
} from './westCanyonMaterials';

// ---------------------------------------------------------------------------
// Public Re-Exports (100% Backwards-Compatible Contract for portalWorlds, materials & tests)
// ---------------------------------------------------------------------------

export {
  WEST_GORGE_WATER_Y,
  WEST_POOL_X,
  WEST_POOL_Z,
  WEST_POOL_WATER_Y,
  WEST_POOL_OUTER_R,
  WEST_POOL_INNER_R,
  WEST_POOL_X_SCALE,
  WEST_POOL_Z_SCALE,
  FALL_UPPER_LIP_X,
  FALL_UPPER_Z,
  FALL_UPPER_TOP_Y,
  FALL_UPPER_BOT_Y,
  FALL_UPPER_ARC_DX,
  FALL_UPPER_CHANNEL_FLOOR_Y,
  FALL_UPPER_IMPACT_X,
  FALL_LOWER_LIP_X,
  FALL_LOWER_Z,
  FALL_LOWER_TOP_Y,
  FALL_LOWER_BOT_Y,
  FALL_LOWER_ARC_DX,
  FALL_LOWER_WEIR_HALF_Z,
  WEST_CAPSTAN_X,
  WEST_CAPSTAN_Z,
  LANDING_TOP_Y,
  WEST_BRIDGE_Z0,
  WEST_BRIDGE_Z1,
  WEST_BRIDGE_TOWER_X,
  WEST_STANCHION_NEAR_Z,
  WEST_STANCHION_FAR_Z,
  WEST_FAR_ANCHOR_X,
  WEST_FAR_ANCHOR_Y,
  WEST_FAR_ANCHOR_Z,
  WEST_ARCH_Z,
  WEST_ARCH_BOUND_Y_MIN,
  WEST_SANCTUARY_FACE_Z,
  TERRACE_TOP_Y,
  SANCTUARY_DOOR_Z,
  SANCTUARY_CLIFF_RIM_Y,
  WEST_BRAZIER_X,
  WEST_BRAZIER_Y,
  WEST_BRAZIER_Z,
  WEST_BRAZIER_BASE_Y,
  evalBridgeDeckYCpu,
  evalBridgeCableYCpu,
  evalBridgeCableXCpu,
  evalBridgeDeckHalfWCpu,
  evalMidWireXCpu,
  evalMidWireYCpu,
  evalCanyonCurveXCpu,
  evalArchSpineYCpu,
  evalBasinRadiusCpu,
  type WestPortalSharedHelpers,
  type WestCanyonSdfApi,
  type WestShadeContext,
} from './westCanyonConfig';

export {
  WEST_CANYON_SDF,
  evalWestCanyonSdfCpu,
  evalWestCanyonEnvelopeCpu,
  evalWestCanyonShadowCpu,
};

// ---------------------------------------------------------------------------
// Outlined 2-Stage Canyon Raymarcher (Local VGPR Scoping, Zero Loop Hoist Leaks)
// ---------------------------------------------------------------------------

/**
 * Outlined 2-stage sphere tracer `(ro, rd, swayAmp) => vec2(t, hit)`.
 * Hoists `ro`, `rd`, `swayAmp`, `tRiver`, `hitsRiver`, and `maxDist` strictly once outside
 * both loops (eliminating 16× ray-setup/division and 64× `sin`/`cos` sway recomputation)
 * and scopes all raymarch temporaries to local registers freed before shading/volumetrics.
 */
const westRaymarchCanyonFn = Fn(([ro_in, rd_in, swayAmp_in]: [TslNode, TslNode, TslNode]) => {
  const ro = vec3(ro_in);
  const rd = vec3(rd_in);
  const swayAmp = float(swayAmp_in);

  // Analytical gorge-river plane guard at y = -6.40 m (hoisted once before both loops)
  const riverY = float(WEST_GORGE_WATER_Y);
  const tRiverRaw = riverY.sub(ro.y).div(rd.y.lessThan(-1e-4).select(rd.y, float(-1.0)));
  const hitsRiverPlane = rd.y
    .lessThan(-1e-4)
    .and(tRiverRaw.greaterThan(0.02))
    .and(tRiverRaw.lessThan(28.5));
  const hitsRiverFlag = hitsRiverPlane.select(float(1.0), float(0.0)).toVar();
  const tRiver = hitsRiverPlane.select(tRiverRaw, float(100.0)).toVar();
  const maxDist = min(float(28.5), tRiver.add(0.02)).toVar();

  // Stage 1: Strictly conservative coarse-envelope empty-space sphere tracing (16 steps)
  const t = float(0.02).toVar();
  const hit = float(0.0).toVar();
  const dLast = float(1e4).toVar();

  Loop(16, () => {
    const p = ro.add(rd.mul(t));
    const dEnv = float(WEST_CANYON_SDF.westCanyonEnvelopeSdf(p));
    If(dEnv.lessThan(0.025).or(t.greaterThan(maxDist)), () => {
      Break();
    });
    t.addAssign(dEnv.mul(0.95));
  });

  // Stage 2: Lean scalar exact detail sphere tracing (52 steps, tightened hitEps for Metal speed)
  If(t.lessThanEqual(maxDist), () => {
    Loop(52, () => {
      const p = ro.add(rd.mul(t));
      const d = float(WEST_CANYON_SDF.westCanyonSdf(p, swayAmp));
      dLast.assign(d);
      const hitEps = max(float(0.0018), t.mul(0.00145));
      If(d.lessThan(hitEps), () => {
        hit.assign(1.0);
        Break();
      });
      const stepFactor = d.greaterThan(0.06).select(float(0.95), float(0.92));
      t.addAssign(max(hitEps, d.mul(stepFactor)));
      If(t.greaterThan(maxDist), () => {
        Break();
      });
    });
  });

  // Exhausted-ray completion guards (runs ONLY on non-converged rays; zero cost on converged hits)
  If(hit.lessThan(0.5), () => {
    const pLast = ro.add(rd.mul(t));
    const lastHalfW = WEST_CANYON_SDF.evalWestCanyonWallHalfWTsl
      ? float(WEST_CANYON_SDF.evalWestCanyonWallHalfWTsl(pLast.y, pLast.z))
      : float(1.55).add(smoothstep(float(6.4), float(11.0), pLast.z).mul(2.5));
    const notCliffStalled = dLast
      .greaterThanEqual(0.15)
      .and(abs(pLast.x.sub(evalCanyonCurveXTsl(pLast.z))).lessThanEqual(lastHalfW.sub(0.12)))
      .select(float(1.0), float(0.0))
      .toVar();

    // Clean analytical gorge-river completion if a grazing downward ray approaches the -6.4 m river plane
    // (never snaps rays stalled tightly against a cliff silhouette past the cliff edge).
    If(
      hitsRiverFlag
        .greaterThan(0.5)
        .and(notCliffStalled.greaterThan(0.5))
        .and(t.greaterThan(tRiver.sub(0.55))),
      () => {
        t.assign(tRiver);
        hit.assign(1.0);
      }
    );

    // Zero 1-px sky halos on ultra-grazing silhouettes while strictly preserving the open V-slot sky saddles
    // (`y >= 1.46 m` flanking the central Petra sandstone brow) via exact C^1 smooth rear-rim envelope.
    // Guarded by `t < 14.8` so open-sky rays exhausted past the rear cliff never clamp upward into rock.
    If(hit.lessThan(0.5).and(t.lessThan(min(float(14.8), maxDist.sub(0.5)))), () => {
      const tRearEst = clamp(float(13.86).sub(ro.z).div(max(float(0.08), rd.z)), t, maxDist);
      const pRearEst = ro.add(rd.mul(tRearEst));
      const absRearX = abs(pRearEst.x);
      const rearRimSafeY = float(1.4)
        .add(bellTsl(absRearX.div(0.92)).mul(0.98))
        .add(smoothstep(float(2.65), float(4.45), absRearX).mul(SANCTUARY_CLIFF_RIM_Y - 1.46));
      If(
        pRearEst.y
          .lessThan(rearRimSafeY)
          .and(pRearEst.y.greaterThan(WEST_GORGE_WATER_Y + 0.05)),
        () => {
          t.assign(tRearEst);
          hit.assign(1.0);
        }
      );
    });

    // Zero bright sky tears below the horizon: any remaining exhausted downward ray (`rd.y < -0.02`)
    // resolves cleanly to the `-6.4 m` gorge river ONLY when clear of cliff overhangs (`notCliffStalled`),
    // otherwise stays cleanly on the shaded cliff surface at `min(t, maxDist)` (zero right-cliff river slits).
    If(hit.lessThan(0.5).and(rd.y.lessThan(-0.02)), () => {
      const pRiver = ro.add(rd.mul(tRiver));
      const riverHalfW = WEST_CANYON_SDF.evalWestCanyonWallHalfWTsl
        ? float(WEST_CANYON_SDF.evalWestCanyonWallHalfWTsl(riverY, pRiver.z))
        : float(1.55).add(smoothstep(float(6.4), float(11.0), pRiver.z).mul(2.5));
      const inRiverChasm = hitsRiverFlag
        .greaterThan(0.5)
        .and(notCliffStalled.greaterThan(0.5))
        .and(tRiver.greaterThan(t.mul(0.5)))
        .and(abs(pRiver.x.sub(evalCanyonCurveXTsl(pRiver.z))).lessThan(riverHalfW));
      t.assign(inRiverChasm.select(tRiver, min(t, maxDist)));
      hit.assign(1.0);
    });
  });

  return vec2(t, hit);
}).setLayout({
  name: 'westRaymarchCanyon',
  type: 'vec2',
  inputs: [
    { name: 'ro', type: 'vec3' },
    { name: 'rd', type: 'vec3' },
    { name: 'swayAmp', type: 'float' },
  ],
});

// ---------------------------------------------------------------------------
// West (-X) Canyon Portal Material Orchestrator
// ---------------------------------------------------------------------------

/**
 * Creates the West (-X) Canyon Portal Material:
 * Stratified Navajo Sandstone Slot Canyon, Cliff-Embedded Spillway & Pamukkale Travertine
 * Rimstone Terrace, Filamentary Backlit Waterfall Curtain, Watertight Catenary Timber-Iron-Bronze
 * Suspension Bridge, Sculpted Natural Rock Arch, and Towering Nabataean Petra Cliff Sanctuary.
 *
 * Uses an outlined 2-stage sphere tracer (16 conservative envelope steps + 52 scalar detail steps)
 * paired with an analytical `-6.4 m` gorge-river plane guard and outlined per-material shading.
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

  const portalWest = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
  portalWest.colorNode = Fn(() => {
    const { ro, rd, edgeAo } = buildPortalLocalRayNodes('west', uCamLocal);
    const hoverW = float(uHoverWest);
    const ptr = vec3(uPointerWest);

    const swayAmp = sin(uTime.mul(1.12))
      .mul(0.016)
      .add(ptr.x.mul(hoverW).mul(0.075).mul(cos(uTime.mul(1.65))))
      .toVar();

    const marchHit = vec2(westRaymarchCanyonFn(ro, rd, swayAmp));
    const t = marchHit.x;
    const hit = marchHit.y;

    const sunShiftX = ptr.x.mul(hoverW).mul(0.2).add(sin(uTime.mul(0.24)).mul(0.02));
    const sunShiftY = ptr.y.mul(hoverW).mul(0.11);
    const sunDir = normalize(
      vec3(float(0.46).add(sunShiftX), float(0.77).add(sunShiftY), float(-0.44))
    ).toVar();

    const finalCol = vec3(0.0).toVar();
    const tScene = hit.greaterThan(0.5).select(t, float(28.5)).toVar();

    If(hit.greaterThan(0.5), () => {
      const pHit = ro.add(rd.mul(t));
      const parts = vec4(WEST_CANYON_SDF.westCanyonParts(pHit, swayAmp));
      // `westShadeSolid` evaluates `westCanyonAccents` strictly inside its spatial `If(inTravOrPetra)`
      // guard and `westCanyonBridgeParts` strictly inside `If(inBridgeOrCapstan)` (0 calls in `main()`).
      const accents = vec4(1e4);
      const normEps = max(float(0.0014), t.mul(0.00055));
      const nGeom = vec3(WEST_CANYON_SDF.westCanyonNormal(pHit, swayAmp, parts.x, normEps));

      finalCol.assign(
        evalWestSolidAndWater({
          pHit,
          ro,
          rd,
          t,
          swayAmp,
          parts,
          accents,
          nGeom,
          sunDir,
          uTime,
          hoverW,
          ptr,
          mineralToothFbm,
          sdf: WEST_CANYON_SDF,
        })
      );
    }).Else(() => {
      finalCol.assign(evalWestDesertSky(rd, sunDir));
    });

    // Composite Translucent Filamentary Backlit Waterfall Curtain & Breaking Plunge Mist in front of `tScene`
    const fallRgba = vec4(
      evalWestWaterfallAndMist(ro, rd, tScene, sunDir, uTime, mineralToothFbm)
    );
    finalCol.assign(finalCol.mul(float(1.0).sub(fallRgba.w)).add(fallRgba.xyz));

    // Add 7-Tap Hash-Jittered Crepuscular Slot-Canyon Sunbeams
    const sunBeamRadiance = vec3(
      evalWestSunbeams(ro, rd, tScene, sunDir, hoverW, ptr, WEST_CANYON_SDF)
    );

    const nearFrameAo = mix(float(1.0), edgeAo, exp(tScene.mul(-0.85)));
    return toneMapMineral(finalCol.add(sunBeamRadiance).mul(nearFrameAo));
  })();

  return portalWest;
}
