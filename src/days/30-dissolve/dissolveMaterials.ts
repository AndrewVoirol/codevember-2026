import * as THREE from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  cameraPosition,
  clamp,
  cross,
  dot,
  exp,
  float,
  length,
  max,
  mix,
  normalLocal,
  normalView,
  normalWorld,
  normalize,
  positionGeometry,
  positionLocal,
  positionViewDirection,
  positionWorld,
  screenUV,
  select,
  smoothstep,
  texture,
  transformNormalToView,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  viewportSharedTexture,
} from 'three/tsl';
import { MINERAL_PALETTE, type PigmentKey } from '../../core/palette';
import {
  beerLambertTransmittance,
  kubelkaMunkGlaze,
  mineralToothFbm,
  valueNoise3DTsl,
} from '../../core/tslMaterials';
import {
  BEAKER_INNER_FLOOR_Y,
  MAX_ACTIVE_CUBES,
  WATER_RADIUS,
  WATER_REST_Y,
  type BeakerDissolveSim,
} from './dissolveSim';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

export interface StudioGlassEnvironmentHandle {
  texture: THREE.Texture;
  dispose: () => void;
}

/**
 * Generates a high-contrast dark-field glass-photography strip softbox texture
 * with crisp scrim borders and subtle center-gradient falloff so curved borosilicate
 * glass walls carry razor-clean vertical reflection ribbons instead of hazy grey fog.
 */
function createStudioStripTexture(
  r: number,
  g: number,
  b: number,
  sharpEdges: boolean
): THREE.DataTexture {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ny = ((y + 0.5) / size) * 2 - 1;
    for (let x = 0; x < size; x++) {
      const nx = ((x + 0.5) / size) * 2 - 1;
      let val: number;
      if (sharpEdges) {
        // Classic glassware photographer's asymmetric feathered scrim:
        // razor-crisp outer silhouette edge (-1.0) that tapers smoothly inward so curved glass flanks
        // carry a thin luminous edge catch instead of thick opaque white bars across the middle!
        const outerSharp = Math.max(0, Math.min(1, (nx + 0.96) / 0.08));
        const innerTaper = Math.pow(Math.max(0, (0.86 - nx) / 1.82), 1.85);
        const wy = Math.max(0, Math.min(1, (1.0 - Math.abs(ny)) / 0.16));
        const sy = wy * wy * (3 - 2 * wy);
        val = outerSharp * innerTaper * sy;
      } else {
        const d = Math.hypot(nx, ny);
        const f = Math.max(0, 1.0 - d * d);
        val = f * f;
      }
      const idx = (y * size + x) * 4;
      data[idx] = Math.min(255, Math.round(r * val * 255));
      data[idx + 1] = Math.min(255, Math.round(g * val * 255));
      data[idx + 2] = Math.min(255, Math.round(b * val * 255));
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds a high-contrast dark-field glass-lab studio PMREM cubemap with deep charcoal-black
 * negative fill and feathered flank rim scrims so borosilicate glassware, flared pouring spout,
 * stirring rod, and silver micro-bubbles read as true crystal-clear glass without center glare bars.
 */
export function createBeakerStudioEnvironment(
  renderer: THREE.WebGPURenderer
): StudioGlassEnvironmentHandle {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x030507);

  const disposables: Array<{ dispose: () => void }> = [];

  const addPanel = (
    w: number,
    h: number,
    pos: [number, number, number],
    r: number,
    g: number,
    b: number,
    gain: number,
    sharpEdges = true
  ) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const tex = createStudioStripTexture(r, g, b, sharpEdges);
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      color: new THREE.Color().setRGB(gain, gain, gain),
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.lookAt(0, 0, 0);
    envScene.add(mesh);
    disposables.push(geo, tex, mat);
  };

  // 1. Flank-positioned warm Eggshell feathered glass scrim (hugs left outer rim, leaves graduations crystal-clear)
  addPanel(1.25, 13.6, [-7.2, 1.1, 2.8], 1.0, 0.97, 0.92, 1.58, true);

  // 2. Subtle right flank cool-calcite rim scrim
  addPanel(1.05, 13.0, [7.4, 0.9, 2.1], 0.94, 0.98, 1.0, 1.34, true);

  // 3. Soft overhead laboratory diffuser (illuminates meniscus ripples without stamping dots onto cubes)
  addPanel(5.2, 2.2, [0.3, 8.6, 1.5], 1.0, 0.96, 0.91, 1.28, false);

  // 4. Crisp rear-top rim strip (catches rolled pouring rim & rising silver bubble streams)
  addPanel(7.8, 1.6, [-0.4, 4.5, -6.8], 0.92, 0.96, 1.0, 1.55, false);

  // 5. Subtle rear-left rim kicker for 360-deg orbit continuity
  addPanel(0.95, 11.2, [-6.0, 0.4, -5.4], 0.88, 0.95, 1.0, 1.18, true);

  const renderTarget = pmrem.fromScene(envScene, 0.012);
  for (const item of disposables) item.dispose();
  pmrem.dispose();

  return {
    texture: renderTarget.texture,
    dispose: () => {
      renderTarget.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// Per-Cube Single Watertight High-Res 3D Eroding Crystalline Solid Handle:
//   Dry pressed mineral crystal in air -> wet water-glossed crystal once submerged!
// ---------------------------------------------------------------------------
export interface CrystalCubeMaterialHandle {
  /** Single watertight FrontSide 3D eroding mineral crystal material (maskNode === null) */
  crustMaterial: THREE.MeshPhysicalNodeMaterial;
  /** x = halfExtent, y = coreHalf, z = filletRadius, w = pitAmp */
  uShapeParams: { value: THREE.Vector4 };
  /** x = scaleXZ, y = scaleY, z = seed, w = progress */
  uAspectSeed: { value: THREE.Vector4 };
  /** x = submergeFraction [0..1], y = localSurfY, z = dissolveRate, w = mass */
  uSubmergeMeta: { value: THREE.Vector4 };
  uPigmentRInf: { value: THREE.Vector3 };
  uPigmentK: { value: THREE.Vector3 };
  uPigmentS: { value: THREE.Vector3 };
  uPigmentExt: { value: THREE.Vector3 };
  setPigment: (key: PigmentKey) => void;
  dispose: () => void;
}

/**
 * Projects any non-zero 3D vector radially onto the unit cube boundary `[-1, 1]^3`.
 */
const projectToCubeTsl = Fn(([v_in]: [TslNode]) => {
  const v = vec3(v_in);
  const av = abs(v);
  const mAbs = max(max(av.x, av.y), max(av.z, float(1e-6)));
  return v.div(mAbs);
});

/**
 * Evaluates the exact 3-scale watertight 3D crystal local position (xyz) AND normalized
 * cavity dissolution depth (w in [0..1]) in exact analytical lockstep with `evalCrystalSurfacePoint()`
 * in `dissolveSim.ts`.
 */
const evalCrystalMorphPack = Fn(
  ([u_in, shapeParams_in, aspectSeed_in]: [TslNode, TslNode, TslNode]) => {
    const u = vec3(u_in);
    const halfExtent = vec4(shapeParams_in).x;
    const coreHalf = vec4(shapeParams_in).y;
    const filletRadius = vec4(shapeParams_in).z;

    const scaleXZ = vec4(aspectSeed_in).x;
    const scaleY = vec4(aspectSeed_in).y;
    const seed = vec4(aspectSeed_in).z;
    const progress = clamp(vec4(aspectSeed_in).w, 0.0, 1.0);

    // Base volume-conserving rounded box
    const p = u.mul(halfExtent);
    const q = clamp(p, vec3(coreHalf.negate()), vec3(coreHalf));
    const d = p.sub(q);
    const dLen = length(d);
    const rPos = select(
      dLen.greaterThan(1e-5),
      q.add(d.mul(filletRadius.div(max(dLen, float(1e-5))))),
      p
    );
    const baseR = length(rPos);
    const radDir = rPos.div(max(baseR, float(1e-6)));

    // Curvature exposure [0 at face center -> 1 at 90-deg corner]
    const curvExp = clamp(length(u).sub(1.0).div(0.7320508), 0.0, 1.0);
    const edgeCornerMask = smoothstep(0.22, 0.92, curvExp);

    const shiftA = vec3(seed.mul(4.7), seed.mul(2.3), seed.mul(6.1));
    const shiftB = vec3(seed.mul(7.9).add(11.3), seed.mul(3.7).sub(5.1), seed.mul(5.3).add(8.7));
    const shiftC = vec3(seed.mul(2.9).sub(4.2), seed.mul(6.7).add(9.4), seed.mul(8.1).sub(3.6));

    // (a) Smooth asymmetric convective corner & edge softening (exact lockstep with dissolveSim.ts)
    const spallEnv = smoothstep(0.03, 0.18, progress).mul(
      float(1.0).sub(smoothstep(0.50, 0.92, progress).mul(0.58))
    );
    const spallFbm = mineralToothFbm(u.mul(1.85).add(shiftA), float(1.0));
    const smoothBite = smoothstep(0.28, 0.76, spallFbm);
    const spallDepth = halfExtent
      .mul(0.085)
      .mul(spallEnv)
      .mul(edgeCornerMask)
      .mul(float(0.35).add(smoothBite.mul(0.65)));
    const spallNorm = spallEnv.mul(edgeCornerMask).mul(float(0.30).add(smoothBite.mul(0.70)));

    // (b) Smooth crystallographic hopper face concavity + delicate flow-washed dissolution dimples
    const pitEnv = smoothstep(0.05, 0.22, progress).mul(
      float(1.0).sub(smoothstep(0.80, 0.98, progress).mul(0.52))
    );
    const faceGateBase = smoothstep(0.06, 0.26, progress);
    const facePitGate = mix(faceGateBase, float(1.0), smoothstep(0.15, 0.65, curvExp));
    const fMacro = mineralToothFbm(u.mul(2.35).add(shiftB), float(1.0));
    const pitThresh = float(0.50).sub(smoothstep(0.08, 0.72, progress).mul(0.06));
    const eMacro = clamp(fMacro.sub(pitThresh).div(0.34), 0.0, 1.0);
    const craterMacro = smoothstep(0.0, 1.0, eMacro);

    const fMid = valueNoise3DTsl(u.mul(4.4).add(shiftC));
    const eMid = clamp(fMid.sub(0.54).div(0.34), 0.0, 1.0);
    const craterMid = smoothstep(0.0, 1.0, eMid);

    const faceCenterMask = float(1.0).sub(smoothstep(0.06, 0.62, curvExp));
    const hopperBowl = faceCenterMask.mul(pitEnv).mul(0.052).mul(float(0.76).add(spallFbm.mul(0.24)));

    const pitCurvWeight = float(0.74).add(curvExp.mul(0.26));
    const pitCarve = halfExtent.mul(
      hopperBowl.add(
        pitEnv
          .mul(facePitGate)
          .mul(pitCurvWeight)
          .mul(craterMacro.mul(0.074).add(craterMid.mul(0.022)))
      )
    );
    const cavityDepth = clamp(
      pitEnv
        .mul(facePitGate)
        .mul(craterMacro.mul(0.68).add(craterMid.mul(0.24)))
        .add(spallNorm.mul(0.28))
        .add(hopperBowl.mul(3.6)),
      0.0,
      1.0
    );

    // (c) Gentle underside convective boundary-layer wash
    const underBias = float(1.0)
      .sub(smoothstep(-0.85, 0.20, u.y))
      .mul(smoothstep(0.08, 0.36, progress))
      .mul(0.032)
      .mul(float(0.65).add(fMacro.mul(0.35)));
    const cleavageDepth = halfExtent.mul(underBias);

    // Strict star-shaped radial floor guarantees zero self-intersection & minRadius > 0.36 * halfExtent
    const totalCarve = spallDepth.add(pitCarve).add(cleavageDepth);
    const minSafeR = halfExtent.mul(0.38);
    const finalR = max(minSafeR, baseR.sub(totalCarve));
    const eroded = radDir.mul(finalR);

    return vec4(eroded.x.mul(scaleXZ), eroded.y.mul(scaleY), eroded.z.mul(scaleXZ), cavityDepth);
  }
);

/**
 * Convenience wrapper returning morphed 3D local crystal position (`vec3`).
 */
const evalCrystalMorphLocal = Fn(
  ([u_in, shapeParams_in, aspectSeed_in]: [TslNode, TslNode, TslNode]) => {
    return evalCrystalMorphPack(u_in, shapeParams_in, aspectSeed_in).xyz;
  }
);

/**
 * Evaluates exact 3D crystal view-space geometric normals via 4-tap tetrahedral finite
 * differences of `evalCrystalMorphLocal`, paired with subtle pressed-mineral tooth micro-normals.
 */
const evalCrystalNormalView = Fn(
  ([u_in, shapeParams_in, aspectSeed_in]: [TslNode, TslNode, TslNode]) => {
    const u = vec3(u_in);
    const seed = vec4(aspectSeed_in).z;
    const progress = clamp(vec4(aspectSeed_in).w, 0.0, 1.0);

    const eps = float(0.022);
    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);

    const p1 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k1.mul(eps))), shapeParams_in, aspectSeed_in);
    const p2 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k2.mul(eps))), shapeParams_in, aspectSeed_in);
    const p3 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k3.mul(eps))), shapeParams_in, aspectSeed_in);
    const p4 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k4.mul(eps))), shapeParams_in, aspectSeed_in);

    const nR = normalize(u);
    const refAxis = select(abs(nR.y).lessThan(0.9), vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
    const t1 = normalize(cross(refAxis, nR));
    const t2 = cross(nR, t1);

    const dPdt1 = p1
      .mul(dot(k1, t1))
      .add(p2.mul(dot(k2, t1)))
      .add(p3.mul(dot(k3, t1)))
      .add(p4.mul(dot(k4, t1)));
    const dPdt2 = p1
      .mul(dot(k1, t2))
      .add(p2.mul(dot(k2, t2)))
      .add(p3.mul(dot(k3, t2)))
      .add(p4.mul(dot(k4, t2)));

    const rawN = cross(dPdt1, dPdt2);
    const geomN = select(length(rawN).greaterThan(1e-7), normalize(rawN), nR);

    // Subtle fine-pressed mineral salt grain micro-normals (kept gentle so faces never look like orange peel)
    const epsSpark = float(0.015);
    const seedShift = vec3(seed.mul(4.7), seed.mul(2.3), seed.mul(6.1));
    const s1 = valueNoise3DTsl(u.add(k1.mul(epsSpark)).mul(18.0).add(seedShift));
    const s2 = valueNoise3DTsl(u.add(k2.mul(epsSpark)).mul(18.0).add(seedShift));
    const s3 = valueNoise3DTsl(u.add(k3.mul(epsSpark)).mul(18.0).add(seedShift));
    const s4 = valueNoise3DTsl(u.add(k4.mul(epsSpark)).mul(18.0).add(seedShift));
    const sparkGrad = k1
      .mul(s1)
      .add(k2.mul(s2))
      .add(k3.mul(s3))
      .add(k4.mul(s4))
      .div(epsSpark.mul(4.0));
    const tanSpark = sparkGrad.sub(geomN.mul(dot(sparkGrad, geomN)));

    const sparkWeight = float(0.0065).add(progress.mul(0.010));
    return transformNormalToView(normalize(geomN.add(tanSpark.mul(sparkWeight))));
  }
);

/**
 * Shared intra-bath Beer-Lambert + stratified solute immersion from any submerged point inside
 * the cylindrical water column toward the front viewing wall.
 */
const evalSubmergedBathAtten = Fn(
  ([worldPos_in, bathExt_in, bathZones_in]: [TslNode, TslNode, TslNode]) => {
    const wp = vec3(worldPos_in);
    const zones = vec3(bathZones_in);
    const submergeMask = float(1.0).sub(
      smoothstep(float(WATER_REST_Y - 0.016), float(WATER_REST_Y + 0.016), wp.y)
    );
    const hFrac = clamp(
      wp.y.sub(BEAKER_INNER_FLOOR_Y).div(WATER_REST_Y - BEAKER_INNER_FLOOR_Y),
      0.0,
      1.0
    );
    const localConc = mix(
      mix(zones.x, zones.y, smoothstep(0.0, 0.52, hFrac)),
      zones.z,
      smoothstep(0.48, 1.0, hFrac)
    );
    const toCamXZ = vec2(cameraPosition.x.sub(wp.x), cameraPosition.z.sub(wp.z));
    const viewXZ = normalize(toCamXZ.add(vec2(1e-5, 0.0)));
    const projFront = dot(wp.xz, viewXZ);
    const chord = clamp(float(WATER_RADIUS).sub(projFront).mul(0.84), float(0.04), float(1.36)).mul(
      submergeMask
    );
    const concMix = float(1.0).sub(exp(max(float(0.0), localConc).negate().mul(0.85)));
    return mix(vec3(1.0), beerLambertTransmittance(bathExt_in, chord), concMix.mul(0.54));
  }
);

function createDissolvingCrystalMaterial(
  initialPigment: PigmentKey,
  uBathExtinction: TslNode,
  uBathZones: TslNode,
  uBathScatter: TslNode
): CrystalCubeMaterialHandle {
  const pal = MINERAL_PALETTE[initialPigment];
  const calcite = MINERAL_PALETTE.boneCalcite;

  const uShapeParams = uniform(new THREE.Vector4(0.138, 0.130, 0.008, 0.0));
  const uAspectSeed = uniform(new THREE.Vector4(1.0, 1.0, 2.4, 0.0));
  const uSubmergeMeta = uniform(new THREE.Vector4(1.0, WATER_REST_Y, 0.045, 1.0));
  const uPigmentRInf = uniform(new THREE.Vector3(...pal.rInfLinear));
  const uPigmentK = uniform(new THREE.Vector3(...pal.absorptionK));
  const uPigmentS = uniform(new THREE.Vector3(...pal.scatteringS));
  const uPigmentExt = uniform(new THREE.Vector3(...pal.extinctionRgb));

  const colCalcite = vec3(...calcite.rInfLinear);

  // =========================================================================
  // Single Watertight FrontSide 3D Mineral Crystal (ZERO maskNode):
  //   Dry matte crystalline mineral salt in air -> wet translucent salt underwater!
  //   Explicitly binds `clearcoatNormalNode = crystalNormalView` so Three.js r187
  //   NEVER falls back to spherical vertex normals (`( • )` phantom bubble fix!).
  // =========================================================================
  const crustMaterial = new THREE.MeshPhysicalNodeMaterial({
    side: THREE.FrontSide,
    metalness: 0.01,
    ior: 1.52,
    clearcoat: 0.0,
    clearcoatRoughness: 0.22,
    envMapIntensity: 0.72,
  });

  const vUnitPos = positionGeometry.toVarying();
  const vertexMorphPack = evalCrystalMorphPack(positionGeometry, uShapeParams, uAspectSeed);
  crustMaterial.positionNode = vertexMorphPack.xyz;

  const fragMorphPack = evalCrystalMorphPack(vUnitPos, uShapeParams, uAspectSeed);
  const cavityDepth = fragMorphPack.w;

  const crystalNormalView = evalCrystalNormalView(vUnitPos, uShapeParams, uAspectSeed);
  crustMaterial.normalNode = crystalNormalView;
  crustMaterial.clearcoatNormalNode = crystalNormalView;

  const seedC = uAspectSeed.z;
  const progC = clamp(uAspectSeed.w, 0.0, 1.0);
  const shiftA = vec3(seedC.mul(4.7), seedC.mul(2.3), seedC.mul(6.1));
  const shiftB = vec3(seedC.mul(7.9).add(11.3), seedC.mul(3.7).sub(5.1), seedC.mul(5.3).add(8.7));

  // Per-fragment dry-vs-submerged wetting mask: strictly 0.0 in mid-air before plopping into beaker!
  const belowLocalMeniscus = float(1.0).sub(
    smoothstep(uSubmergeMeta.y.sub(0.010), uSubmergeMeta.y.add(0.012), positionWorld.y)
  );
  const wetMask = belowLocalMeniscus.mul(smoothstep(0.0, 0.06, uSubmergeMeta.x));

  const curvExpC = clamp(length(vUnitPos).sub(1.0).div(0.7320508), 0.0, 1.0);
  const mineralStrat = mineralToothFbm(vUnitPos.mul(2.8).add(shiftB), float(1.0));
  const fineSparkleC = valueNoise3DTsl(vUnitPos.mul(20.0).add(shiftA));

  // Kubelka-Munk pressed-mineral body: slightly chalkier dry calcite tooth in air,
  // darkening & deepening richly by optical index-matching the instant water wets its skin!
  const wetPitMask = clamp(cavityDepth.mul(1.15), 0.0, 1.0);
  const filmThickC = mix(float(1.25), float(2.35), wetPitMask).mul(
    float(0.92).add(mineralStrat.mul(0.16))
  );
  const dryBacking = mix(uPigmentRInf, colCalcite, float(0.24));
  const wetFaceBacking = mix(uPigmentRInf.mul(0.84), colCalcite.mul(0.92), float(0.10));
  const wetCoreBacking = uPigmentRInf.mul(0.48);
  const activeBacking = mix(dryBacking, mix(wetFaceBacking, wetCoreBacking, wetPitMask), wetMask);
  const kmColor = kubelkaMunkGlaze(uPigmentK, uPigmentS, filmThickC, activeBacking);

  const cavityAO = mix(float(1.0), float(0.72), cavityDepth.mul(0.85));
  const mineralBody = kmColor.mul(cavityAO);

  // Subtle pressed-salt crystalline bevel catch + active effervescent boundary-layer froth sheen underwater
  const bevelLuster = smoothstep(0.32, 0.88, curvExpC).mul(float(1.0).sub(wetPitMask.mul(0.65)));
  const fizzBoundaryRim = wetMask
    .mul(smoothstep(0.02, 0.35, progC))
    .mul(float(0.25).add(fineSparkleC.mul(0.75)));

  const rimTerm = float(1.0).sub(
    clamp(abs(dot(normalize(crystalNormalView), normalize(positionViewDirection))), 0.0, 1.0)
  );
  const rimPow = rimTerm.mul(rimTerm);
  const thinChord = clamp(
    uShapeParams.x.mul(2.6).mul(float(1.0).sub(rimTerm.mul(0.58))),
    0.04,
    0.85
  );
  const trans = beerLambertTransmittance(uPigmentExt, thinChord);
  const bathAtten = evalSubmergedBathAtten(positionWorld, uBathExtinction, uBathZones);

  // Late-stage soft dissolving blend into surrounding tinted solution so tiny remnants melt away seamlessly
  const lateSoftBlend = smoothstep(0.76, 0.99, progC).mul(wetMask);
  const surfaceBase = mix(
    mineralBody,
    mix(uPigmentRInf.mul(1.12), colCalcite, float(0.46)),
    clamp(bevelLuster.mul(0.14).add(fizzBoundaryRim.mul(rimPow).mul(0.16)), 0.0, 0.24)
  );
  const blendedWithBath = mix(surfaceBase.mul(bathAtten), uBathScatter.mul(1.15), lateSoftBlend.mul(0.45));

  crustMaterial.colorNode = blendedWithBath;
  crustMaterial.emissiveNode = uPigmentRInf
    .mul(trans)
    .mul(
      mix(float(0.05), float(0.16), wetMask)
        .add(rimPow.mul(mix(float(0.12), float(0.44), wetMask)))
        .add(progC.mul(wetMask).mul(0.20))
    )
    .mul(mix(float(1.0), float(0.75), cavityDepth))
    .mul(bathAtten);

  // Dry mineral salt in air: matte crystalline roughness (~0.64) & ZERO clearcoat!
  // Submerged in water: smooth water-wetted sheen (roughness ~0.28, gentle clearcoat ~0.26)!
  const dryRough = float(0.62).add(fineSparkleC.mul(0.10));
  const wetRough = mix(float(0.32).add(fineSparkleC.mul(0.06)), float(0.18), wetPitMask);
  crustMaterial.roughnessNode = clamp(mix(dryRough, wetRough, wetMask), 0.16, 0.74);
  crustMaterial.clearcoatNode = wetMask.mul(0.26);
  crustMaterial.clearcoatRoughnessNode = clamp(mix(float(0.24), float(0.14), wetPitMask), 0.12, 0.30);

  const setPigment = (key: PigmentKey) => {
    const p = MINERAL_PALETTE[key];
    uPigmentRInf.value.set(p.rInfLinear[0], p.rInfLinear[1], p.rInfLinear[2]);
    uPigmentK.value.set(p.absorptionK[0], p.absorptionK[1], p.absorptionK[2]);
    uPigmentS.value.set(p.scatteringS[0], p.scatteringS[1], p.scatteringS[2]);
    uPigmentExt.value.set(p.extinctionRgb[0], p.extinctionRgb[1], p.extinctionRgb[2]);
  };

  return {
    crustMaterial,
    uShapeParams,
    uAspectSeed,
    uSubmergeMeta,
    uPigmentRInf,
    uPigmentK,
    uPigmentS,
    uPigmentExt,
    setPigment,
    dispose: () => {
      crustMaterial.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// Complete Day 30 Material Suite
// ---------------------------------------------------------------------------
export interface DissolveMaterialSuite {
  beakerBackOuterMat: THREE.MeshBasicNodeMaterial;
  beakerBackInnerMat: THREE.MeshBasicNodeMaterial;
  beakerNearInnerMat: THREE.MeshBasicNodeMaterial;
  beakerFrontMat: THREE.MeshPhysicalNodeMaterial;
  waterMat: THREE.MeshPhysicalNodeMaterial;
  bubbleMat: THREE.MeshPhysicalNodeMaterial;
  crumbMat: THREE.MeshPhysicalNodeMaterial;
  rodMat: THREE.MeshPhysicalNodeMaterial;
  markingsMat: THREE.MeshBasicNodeMaterial;
  causticDiscMat: THREE.MeshBasicNodeMaterial;
  cubeHandles: CrystalCubeMaterialHandle[];
  uBathExtinction: { value: THREE.Vector3 };
  uBathTint: { value: THREE.Vector3 };
  uBathScatter: { value: THREE.Vector3 };
  uBathZones: { value: THREE.Vector3 };
  uBathKM_K: { value: THREE.Vector3 };
  uBathKM_S: { value: THREE.Vector3 };
  uBathConcentration: { value: number };
  uSwirlOmega: { value: number };
  uRodOpacity: { value: number };
  uTime: { value: number };
  syncFromSim: (sim: BeakerDissolveSim) => void;
  dispose: () => void;
}

export function createDissolveMaterials(
  sim: BeakerDissolveSim,
  markingsTexture: THREE.DataTexture
): DissolveMaterialSuite {
  const calciteCol = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const celadonCol = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);

  const uBathExtinction = uniform(new THREE.Vector3(0.068, 0.044, 0.038));
  const uBathTint = uniform(new THREE.Vector3(0.68, 0.78, 0.80));
  const uBathScatter = uniform(new THREE.Vector3(0.10, 0.14, 0.15));
  const uBathZones = uniform(new THREE.Vector3(0.0, 0.0, 0.0)); // x=bottom, y=mid, z=top
  const uBathKM_K = uniform(new THREE.Vector3(0.02, 0.02, 0.02));
  const uBathKM_S = uniform(new THREE.Vector3(0.05, 0.05, 0.05));
  const uBathConcentration = uniform(0.0);
  const uSwirlOmega = uniform(0.0);
  const uRodOpacity = uniform(0.0);
  const uTime = uniform(0.0);

  const uKeyDir = uniform(new THREE.Vector3(2.8, 4.4, 3.3).normalize());
  const uRimDir = uniform(new THREE.Vector3(-1.5, 3.2, -3.6).normalize());
  const uLeftStripDir = uniform(new THREE.Vector3(-0.92, 0.15, 0.36).normalize());

  // -------------------------------------------------------------------------
  // 1. Crystal-Clear Dark-Field Optical Borosilicate Glassware (Split Far/Near Passes)
  //    Zero milky collar/floor washout; true air-vs-water-vs-base Snell refraction,
  //    subtle green-calcite Boro 3.3 edge chord tint & razor-crisp grazing rim lines.
  // -------------------------------------------------------------------------
  const aGlassMeta = attribute('aGlassMeta', 'vec4'); // x=isExt, y=rimBead, z=basePuck, w=thicknessNorm
  const boroEdgeTint = mix(celadonCol, calciteCol, float(0.66));

  // 1A. Far Exterior Glass Wall (`BackSide`, `isExt > 0.45`, rendered BEHIND liquid at renderOrder=2)
  const beakerBackOuterMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
  });
  beakerBackOuterMat.maskNode = aGlassMeta.x.greaterThan(0.45);
  {
    const bView = normalize(cameraPosition.sub(positionWorld));
    const bNorm = normalize(normalWorld);
    const bNdotV = clamp(abs(dot(bNorm, bView)), 0.0, 1.0);
    const bEdge = float(1.0).sub(bNdotV);
    const bEdge2 = bEdge.mul(bEdge);
    const bFresnel = bEdge2.mul(bEdge2).mul(bEdge);
    const bRefl = normalize(bView.negate().sub(bNorm.mul(dot(bView.negate(), bNorm).mul(2.0))));
    const backLipSpec = aGlassMeta.y.mul(
      smoothstep(0.86, 0.995, dot(bRefl, uRimDir))
        .mul(0.36)
        .add(smoothstep(0.88, 0.996, dot(bRefl, uKeyDir)).mul(0.28))
        .add(bEdge2.mul(bEdge).mul(0.16))
    );
    const backHeelRim = aGlassMeta.z.mul(bFresnel).mul(0.18);
    beakerBackOuterMat.colorNode = mix(
      boroEdgeTint.mul(0.85),
      calciteCol,
      clamp(bFresnel.mul(0.80).add(backLipSpec), 0.0, 1.0)
    );
    beakerBackOuterMat.opacityNode = clamp(
      bFresnel.mul(0.24).add(backLipSpec).add(backHeelRim),
      0.0,
      0.42
    );
  }

  // 1B. Far Inner Glass Wall (`FrontSide`, `isExt <= 0.45`, rendered BEHIND liquid at renderOrder=2)
  //     Strictly grazing-only (ZERO flat collar or floor haze!).
  const beakerBackInnerMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });
  beakerBackInnerMat.maskNode = aGlassMeta.x.lessThanEqual(0.45);
  {
    const biView = normalize(cameraPosition.sub(positionWorld));
    const biNdotV = clamp(abs(dot(normalize(normalWorld), biView)), 0.0, 1.0);
    const biEdge = float(1.0).sub(biNdotV);
    const biEdge2 = biEdge.mul(biEdge);
    const biRim = biEdge2.mul(biEdge2).mul(biEdge2); // 6th power -> razor-thin inner wall tangent ONLY!
    // Air-glass above waterline has strong refractive step; water-glass (1.474 vs 1.333) nearly vanishes!
    const aboveWaterBI = smoothstep(
      float(WATER_REST_Y - 0.010),
      float(WATER_REST_Y + 0.014),
      positionLocal.y
    );
    const innerLipCrest = aGlassMeta.y.mul(biEdge2.mul(biEdge)).mul(0.14);
    beakerBackInnerMat.colorNode = mix(boroEdgeTint.mul(0.88), calciteCol, biRim.mul(0.8));
    beakerBackInnerMat.opacityNode = clamp(
      biRim.mul(mix(float(0.04), float(0.28), aboveWaterBI)).add(innerLipCrest),
      0.0,
      0.34
    );
  }

  // 1C. Near Inner Glass Wall Interface (`BackSide`, `isExt <= 0.45`, rendered IN FRONT of water at renderOrder=8)
  //     Crisp double-wall borosilicate thickness line in dry air zone above water, vanishing cleanly into
  //     index-matched water column below (eliminating the artificial grey shelf at 100 mL!).
  const beakerNearInnerMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
  });
  beakerNearInnerMat.maskNode = aGlassMeta.x.lessThanEqual(0.45);
  {
    const niView = normalize(cameraPosition.sub(positionWorld));
    const niNdotV = clamp(abs(dot(normalize(normalWorld), niView)), 0.0, 1.0);
    const niEdge = float(1.0).sub(niNdotV);
    const niEdge2 = niEdge.mul(niEdge);
    const niTangent = niEdge2.mul(niEdge2).mul(niEdge2);
    const aboveWaterNI = smoothstep(
      float(WATER_REST_Y - 0.008),
      float(WATER_REST_Y + 0.014),
      positionLocal.y
    );
    const meniscusContact = smoothstep(float(WATER_REST_Y - 0.008), float(WATER_REST_Y + 0.001), positionLocal.y)
      .mul(float(1.0).sub(smoothstep(float(WATER_REST_Y + 0.001), float(WATER_REST_Y + 0.011), positionLocal.y)));
    beakerNearInnerMat.colorNode = mix(
      boroEdgeTint,
      calciteCol,
      clamp(niTangent.mul(0.82).add(meniscusContact.mul(0.88)), 0.0, 1.0)
    );
    beakerNearInnerMat.opacityNode = clamp(
      niTangent
        .mul(mix(float(0.05), float(0.38), aboveWaterNI))
        .add(meniscusContact.mul(0.18).mul(niEdge))
        .add(aGlassMeta.y.mul(niEdge2.mul(niEdge)).mul(0.16)),
      0.0,
      0.44
    );
  }

  // 1D. Hero Front-Face Refractive Borosilicate Glass Shell (`FrontSide`, `isExt > 0.45`, renderOrder=9)
  //     Exact 3-zone Snell refraction:
  //       (1) Dry air cylinder above WATER_REST_Y (double-wall thickness visible, zero center warp)
  //       (2) Water-filled cylindrical lens in [BEAKER_INNER_FLOOR_Y .. WATER_REST_Y] (liquid fills cleanly to outer wall)
  //       (3) Solid clear Boro 3.3 glass base puck below BEAKER_INNER_FLOOR_Y (crisp optical punt, zero cloudy fog!)
  const beakerFrontMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.0,
    roughness: 0.018,
    ior: 1.474,
    clearcoat: 1.0,
    clearcoatRoughness: 0.020,
    envMapIntensity: 1.16,
  });
  beakerFrontMat.maskNode = aGlassMeta.x.greaterThan(0.45);

  const gView = normalize(cameraPosition.sub(positionWorld));
  const gNorm = normalize(normalWorld);
  const gNdotV = clamp(abs(dot(gNorm, gView)), 0.0, 1.0);
  const gEdge = float(1.0).sub(gNdotV);
  const gEdge2 = gEdge.mul(gEdge);
  const gFresnel = float(0.0367).add(float(0.9633).mul(gEdge2.mul(gEdge2).mul(gEdge)));

  // Exact 3-zone vertical gate so solid glass base below BEAKER_INNER_FLOOR_Y is NEVER treated as water!
  const belowMeniscus = float(1.0).sub(
    smoothstep(float(WATER_REST_Y - 0.012), float(WATER_REST_Y + 0.014), positionLocal.y)
  );
  const aboveInnerFloor = smoothstep(
    float(BEAKER_INNER_FLOOR_Y - 0.008),
    float(BEAKER_INNER_FLOOR_Y + 0.014),
    positionLocal.y
  );
  const inWaterColumn = belowMeniscus.mul(aboveInnerFloor);
  const inSolidBase = float(1.0).sub(aboveInnerFloor);

  const atMeniscusBand = smoothstep(float(WATER_REST_Y - 0.016), float(WATER_REST_Y), positionLocal.y)
    .mul(float(1.0).sub(smoothstep(float(WATER_REST_Y), float(WATER_REST_Y + 0.016), positionLocal.y)));

  const nViewG = normalize(normalView);
  const baseHeelMask = aGlassMeta.z.mul(smoothstep(0.24, 0.96, gEdge));

  // Zone 1: Thin-walled air cylinder above water (distortion restricted strictly to outer curved wall)
  const airAmp = gEdge2.mul(gEdge).mul(0.018).add(aGlassMeta.y.mul(0.012));
  const refractOffAir = vec2(nViewG.x.negate(), nViewG.y).mul(airAmp);

  // Zone 2: Cylindrical water lens — gentle lateral magnification stretches interior liquid cleanly toward outer wall
  // without pulling dark exterior #212529 background pixels inside the silhouette!
  const outerSilhouetteGuard = float(1.0).sub(smoothstep(0.84, 0.985, gEdge));
  const waterLensHoriz = float(0.015).add(gEdge2.mul(0.014)).mul(outerSilhouetteGuard);
  const waterLensVert = float(0.004).add(gEdge2.mul(0.008));
  const refractOffWater = vec2(
    nViewG.x.negate().mul(waterLensHoriz),
    nViewG.y.mul(waterLensVert).add(atMeniscusBand.mul(0.008))
  );

  // Zone 3: Solid clear borosilicate base puck below inner floor (gentle upward refraction without dragging floor plumes into bottom rim!)
  const refractOffBase = vec2(
    nViewG.x.negate().mul(float(0.007).add(gEdge2.mul(0.012))).mul(outerSilhouetteGuard),
    float(0.006).add(gEdge2.mul(0.010))
  );

  const refractOff = mix(
    mix(refractOffAir, refractOffBase, inSolidBase),
    refractOffWater,
    inWaterColumn
  );

  // Subtle borosilicate chromatic dispersion along thick grazing curves & solid base heel
  const dispScale = gEdge2.mul(0.00048).add(baseHeelMask.mul(0.00052));
  const dispDir = vec2(nViewG.x.negate(), nViewG.y);

  const uvR = clamp(screenUV.add(refractOff).add(dispDir.mul(dispScale)), vec2(0.003), vec2(0.997));
  const uvG = clamp(screenUV.add(refractOff), vec2(0.003), vec2(0.997));
  const uvB = clamp(screenUV.add(refractOff).sub(dispDir.mul(dispScale)), vec2(0.003), vec2(0.997));

  const refractedBg = vec3(
    viewportSharedTexture(uvR).r,
    viewportSharedTexture(uvG).g,
    viewportSharedTexture(uvB).b
  );

  // Pure low-iron Borosilicate 3.3 optical chord absorption (crystal-clear face, faint seafoam-calcite grazing edge)
  const glassOpticalChord = float(0.012)
    .add(gEdge2.mul(gEdge).mul(0.62))
    .add(aGlassMeta.z.mul(0.22).mul(gEdge2))
    .add(aGlassMeta.y.mul(0.20));
  const boroAtten = exp(vec3(0.18, 0.062, 0.088).negate().mul(glassOpticalChord));

  // Classic dark-field laboratory glassware TIR dark rim line right inside outer tangent edge
  const innerDarkBand = smoothstep(0.66, 0.84, gEdge).mul(float(1.0).sub(smoothstep(0.88, 0.97, gEdge)));
  const glassTransmission = refractedBg
    .mul(boroAtten)
    .mul(float(1.0).sub(gFresnel.mul(0.56)))
    .mul(float(1.0).sub(innerDarkBand.mul(0.34)));

  // Razor-crisp fire-polished lip & extreme grazing silhouette catch ONLY (zero painted vertical bars!)
  const gRefl = normalize(gView.negate().sub(gNorm.mul(dot(gView.negate(), gNorm).mul(2.0))));
  const keySpark = smoothstep(0.972, 0.999, dot(gRefl, uKeyDir)).mul(0.68);
  const rimWire = smoothstep(0.945, 0.997, dot(gRefl, uRimDir)).mul(0.48);

  const sharpEdgeSilhouette = smoothstep(0.84, 0.992, gEdge).mul(gEdge2);
  const lipHighlight = aGlassMeta.y.mul(keySpark.add(rimWire).add(gEdge2.mul(gEdge).mul(0.18)));
  const bathConcMix = float(1.0).sub(exp(uBathConcentration.negate().mul(0.95)));
  const heelBathReflect = inSolidBase
    .mul(smoothstep(0.58, 0.96, gEdge))
    .mul(gEdge2.mul(0.22))
    .mul(mix(boroEdgeTint, uBathScatter.mul(1.25), bathConcMix.mul(0.75)));

  beakerFrontMat.colorNode = vec3(0.0);
  beakerFrontMat.backdropNode = glassTransmission;
  beakerFrontMat.backdropAlphaNode = float(1.0);
  beakerFrontMat.opacityNode = float(1.0);
  beakerFrontMat.emissiveNode = calciteCol
    .mul(lipHighlight.mul(0.42).add(sharpEdgeSilhouette.mul(0.22)))
    .add(heelBathReflect);

  // -------------------------------------------------------------------------
  // 2. Stratified Luminous Kubelka-Munk / Beer-Lambert Water Volume
  //    - Top meniscus (`isTop = 1`): crisp air-water specular + wave normal clearcoat
  //    - Wetted side wall (`isTop = 0`): ZERO air-water clearcoat ghost bar; smooth 3-zone
  //      vertical pigment stratification (pooling at bottom -> homogenizing when swirled!)
  // -------------------------------------------------------------------------
  const aWaterMeta = attribute('aWaterMeta', 'vec4'); // x=isTop, y=radialFrac, z=heightFrac, w=capillaryRim

  const waterMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.0,
    roughness: 0.024,
    ior: 1.333,
    clearcoat: 0.0,
    clearcoatRoughness: 0.024,
    envMapIntensity: 0.95,
  });

  // Unconditional uniform-control-flow sample of live 48x48 gravity-capillary wave PDE texture
  const waveUv = clamp(
    vec2(
      positionLocal.x.div(WATER_RADIUS * 2.0).add(0.5),
      positionLocal.z.div(WATER_RADIUS * 2.0).add(0.5)
    ),
    0.02,
    0.98
  );
  const waveSamp = texture(sim.waveTexture, waveUv).level(float(0.0));

  // Perturb BOTH base normal AND clearcoat normal on top meniscus so wave ripples steer studio reflections!
  const waterWaveSlopeX = waveSamp.g.mul(aWaterMeta.x).mul(1.25);
  const waterWaveSlopeZ = waveSamp.b.mul(aWaterMeta.x).mul(1.25);
  const waterLocalPerturbed = normalize(
    normalLocal.add(vec3(waterWaveSlopeX.negate(), float(0.0), waterWaveSlopeZ.negate()))
  );
  const waterViewNorm = transformNormalToView(waterLocalPerturbed);
  waterMat.normalNode = waterViewNorm;
  waterMat.clearcoatNormalNode = waterViewNorm;
  // Clearcoat active ONLY on top air-water interface (glass-wetted vertical side wall has R_0 = 0.0025 -> zero ghost bar!)
  waterMat.clearcoatNode = aWaterMeta.x.mul(0.92);
  waterMat.roughnessNode = mix(float(0.72), float(0.022), aWaterMeta.x);

  const wView = normalize(cameraPosition.sub(positionWorld));
  const wNorm = normalize(
    normalWorld.add(vec3(waterWaveSlopeX.negate(), float(0.0), waterWaveSlopeZ.negate()))
  );
  const wNdotV = clamp(abs(dot(wNorm, wView)), 0.0, 1.0);
  const wOneMinus = float(1.0).sub(wNdotV);
  const wFresnel = float(0.02).add(
    float(0.98).mul(wOneMinus.mul(wOneMinus).mul(wOneMinus).mul(wOneMinus))
  );

  // Smoothly interpolate 3-zone vertical solute concentration across heightFrac (0 = floor .. 1 = meniscus)
  const hFracW = clamp(aWaterMeta.z, 0.0, 1.0);
  const zoneConcSide = mix(
    mix(uBathZones.x, uBathZones.y, smoothstep(0.0, 0.50, hFracW)),
    uBathZones.z,
    smoothstep(0.46, 1.0, hFracW)
  );
  const activeZoneConc = max(float(0.0), select(aWaterMeta.x.greaterThan(0.5), uBathZones.z, zoneConcSide));
  const localSoluteStrength = float(1.0).sub(exp(activeZoneConc.negate().mul(0.82)));

  // Cylindrical optical path chord (thickest through beaker center, tapering toward curved outer glass edges)
  const opticalChord = mix(float(0.48), float(1.38), wNdotV);
  const kmSolutionGlaze = kubelkaMunkGlaze(
    uBathKM_K,
    uBathKM_S,
    activeZoneConc.mul(opticalChord).mul(0.42),
    mix(vec3(0.18, 0.22, 0.24), uBathTint, clamp(localSoluteStrength.mul(0.92), 0.0, 0.92))
  );

  // Studio overhead + rear-rim forward/internal colloidal scatter keeps blended multi-pigments jewel-clear (never brown mud!)
  const keyForward = clamp(dot(wNorm, uKeyDir).mul(0.5).add(0.5), 0.0, 1.0);
  const rimThrough = clamp(dot(wView.negate(), uRimDir).mul(0.5).add(0.5), 0.0, 1.0);
  const litSolutionCol = mix(kmSolutionGlaze, uBathScatter.mul(1.22), float(0.46)).mul(
    float(0.68).add(keyForward.mul(0.36)).add(rimThrough.mul(0.28))
  );

  const wRefl = normalize(wView.negate().sub(wNorm.mul(dot(wView.negate(), wNorm).mul(2.0))));
  const topSoftbox = smoothstep(0.82, 0.988, dot(wRefl, uKeyDir)).mul(aWaterMeta.x);
  const topRimBand = smoothstep(0.85, 0.988, dot(wRefl, uRimDir)).mul(aWaterMeta.x).mul(0.60);

  const rippleSlopeMag = length(vec2(waveSamp.g, waveSamp.b));
  const rippleSlopeCue = clamp(waveSamp.g.mul(0.52).sub(waveSamp.b.mul(0.40)), -0.32, 0.32)
    .mul(aWaterMeta.x);
  const boilSparkle = smoothstep(0.05, 0.34, rippleSlopeMag).mul(aWaterMeta.x);

  // Authentic double-band concave capillary meniscus right where water wets the inner borosilicate wall
  const meniscusCrest = smoothstep(0.64, 0.985, aWaterMeta.w);
  const meniscusTrough = smoothstep(0.22, 0.58, aWaterMeta.w).mul(float(1.0).sub(meniscusCrest));

  const clearWaterHue = vec3(0.08, 0.12, 0.14);
  const tintedBathColor = mix(clearWaterHue, litSolutionCol, clamp(localSoluteStrength.mul(1.15), 0.0, 0.96));
  const topMeniscusTint = mix(clearWaterHue, litSolutionCol, clamp(localSoluteStrength.mul(0.55), 0.0, 0.72));
  const sideOrTopBase = mix(tintedBathColor, topMeniscusTint, aWaterMeta.x);

  const waterSurfaceCol = mix(
    sideOrTopBase.mul(float(1.0).sub(meniscusTrough.mul(0.55))),
    calciteCol,
    clamp(
      wFresnel
        .mul(aWaterMeta.x.mul(0.42).add(0.06))
        .add(meniscusCrest.mul(0.82))
        .add(topSoftbox.mul(0.68))
        .add(boilSparkle.mul(0.26)),
      0.0,
      0.94
    )
  ).add(calciteCol.mul(rippleSlopeCue.mul(0.20)));

  waterMat.colorNode = waterSurfaceCol;
  waterMat.emissiveNode = calciteCol
    .mul(
      meniscusCrest
        .mul(0.32)
        .add(topSoftbox.mul(0.28))
        .add(topRimBand.mul(0.18))
        .add(boilSparkle.mul(0.18))
    )
    .add(
      litSolutionCol.mul(
        float(1.0)
          .sub(aWaterMeta.x.mul(0.55))
          .mul(localSoluteStrength.mul(0.22).mul(float(0.65).add(rimThrough.mul(0.55))))
      )
    );

  // Translucent mineral tincture: crystal-clear distilled water at conc=0 (alpha ~ 0.006 on sides),
  // smoothly building translucent jewel-like solution tint up to ~0.38 alpha so submerged crystals,
  // swirling dye ribbons, and silver bubbles ALWAYS stay crisp & legible through the colored bath!
  const sideSoluteAlpha = float(1.0)
    .sub(aWaterMeta.x)
    .mul(localSoluteStrength.mul(0.32).mul(float(0.55).add(wNdotV.mul(0.45))));
  const topSoluteAlpha = aWaterMeta.x.mul(localSoluteStrength.mul(0.14));
  waterMat.opacityNode = clamp(
    float(0.006)
      .add(sideSoluteAlpha)
      .add(topSoluteAlpha)
      .add(wFresnel.mul(0.22).mul(aWaterMeta.x))
      .add(meniscusCrest.mul(0.46))
      .add(meniscusTrough.mul(0.20))
      .add(aWaterMeta.x.mul(0.018).add(topSoftbox.mul(0.26)).add(boilSparkle.mul(0.14))),
    0.006,
    0.54
  );

  // -------------------------------------------------------------------------
  // 3. Rising Effervescent Silver Micro-Bubbles (High-Contrast TIR Dielectric Rim)
  // -------------------------------------------------------------------------
  const bubbleMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.08,
    roughness: 0.022,
    ior: 1.333,
    clearcoat: 1.0,
    clearcoatRoughness: 0.018,
    envMapIntensity: 1.65,
  });

  const bView = normalize(cameraPosition.sub(positionWorld));
  const bNorm = normalize(normalWorld);
  const bNdotV = clamp(abs(dot(bNorm, bView)), 0.0, 1.0);
  const bRim = float(1.0).sub(bNdotV);
  // Underwater air bubble (n_water=1.333 -> n_air=1.0) undergoes Total Internal Reflection past sin(theta)=0.75!
  const bSilverRim = smoothstep(0.34, 0.88, bRim);
  const bRefl = normalize(bView.negate().sub(bNorm.mul(dot(bView.negate(), bNorm).mul(2.0))));
  const bKeySpec = smoothstep(0.88, 0.992, dot(bRefl, uKeyDir));
  const bLeftSpec = smoothstep(0.88, 0.990, dot(bRefl, uLeftStripDir)).mul(0.75);

  const bBathAtten = evalSubmergedBathAtten(positionWorld, uBathExtinction, uBathZones);
  const bubbleTint = mix(calciteCol, uBathTint, clamp(uBathConcentration.mul(0.26), 0.0, 0.42));
  bubbleMat.colorNode = mix(bubbleTint, calciteCol, clamp(bSilverRim.add(bKeySpec), 0.0, 1.0)).mul(bBathAtten);
  bubbleMat.emissiveNode = calciteCol
    .mul(bSilverRim.mul(0.58).add(bKeySpec.mul(0.92)).add(bLeftSpec.mul(0.44)))
    .mul(mix(vec3(1.0), bBathAtten, float(0.55)));
  bubbleMat.opacityNode = clamp(
    float(0.06).add(bSilverRim.mul(0.84)).add(bKeySpec.mul(0.72)).add(bLeftSpec.mul(0.32)),
    0.06,
    0.95
  );

  // -------------------------------------------------------------------------
  // 4. Fine Crystalline Settling Mineral Salt Grains (Per-Instance Pigment + Wet Immersion)
  // -------------------------------------------------------------------------
  const aCrumbColor = attribute('aCrumbColor', 'vec3');
  const crumbMat = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.01,
    roughness: 0.28,
    ior: 1.52,
    clearcoat: 0.28,
    clearcoatRoughness: 0.16,
    envMapIntensity: 0.85,
  });

  const vCrumbLocal = positionGeometry.toVarying();
  const crSeedShift = aCrumbColor.mul(9.7);
  const crGrain = mineralToothFbm(vCrumbLocal.mul(4.2).add(crSeedShift), float(1.0));
  const crSlope1 = valueNoise3DTsl(vCrumbLocal.mul(8.5).add(crSeedShift)).sub(0.5);
  const crSlope2 = valueNoise3DTsl(
    vCrumbLocal.mul(8.5).add(crSeedShift).add(vec3(13.7, 5.1, 9.3))
  ).sub(0.5);

  const crBaseNV = normalize(normalView);
  const crRefV = select(abs(crBaseNV.y).lessThan(0.9), vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
  const crTanV = normalize(cross(crRefV, crBaseNV));
  const crBitanV = cross(crBaseNV, crTanV);
  const crMicroNV = normalize(
    crBaseNV.add(crTanV.mul(crSlope1.mul(0.16))).add(crBitanV.mul(crSlope2.mul(0.16)))
  );
  crumbMat.normalNode = crMicroNV;
  crumbMat.clearcoatNormalNode = crMicroNV;

  const crNdotV = clamp(abs(dot(crMicroNV, normalize(positionViewDirection))), 0.0, 1.0);
  const crRim = float(1.0).sub(crNdotV);
  const crWet = smoothstep(0.35, 0.78, crGrain);
  const crBathAtten = evalSubmergedBathAtten(positionWorld, uBathExtinction, uBathZones);

  const crDeepCol = aCrumbColor.mul(mix(float(0.88), float(0.62), crWet));
  crumbMat.colorNode = mix(crDeepCol, calciteCol, clamp(crRim.mul(crRim).mul(0.14), 0.0, 0.18)).mul(
    crBathAtten
  );
  crumbMat.emissiveNode = aCrumbColor
    .mul(float(0.12).add(crRim.mul(crRim).mul(0.28)))
    .mul(crBathAtten);
  crumbMat.roughnessNode = clamp(mix(float(0.34), float(0.18), crWet), 0.16, 0.42);
  crumbMat.clearcoatRoughnessNode = clamp(mix(float(0.22), float(0.12), crWet), 0.10, 0.28);

  // -------------------------------------------------------------------------
  // 5. Slender Tactile Borosilicate Glass Stirring Rod Material
  // -------------------------------------------------------------------------
  const rodMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.02,
    roughness: 0.020,
    ior: 1.474,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    envMapIntensity: 1.55,
  });

  const rView = normalize(cameraPosition.sub(positionWorld));
  const rNorm = normalize(normalWorld);
  const rNdotV = clamp(abs(dot(rNorm, rView)), 0.0, 1.0);
  const rEdge = float(1.0).sub(rNdotV);
  const rFresnel = float(0.05).add(float(0.95).mul(rEdge.mul(rEdge).mul(rEdge)));
  const rRefl = normalize(rView.negate().sub(rNorm.mul(dot(rView.negate(), rNorm).mul(2.0))));
  const rHighlight = smoothstep(0.88, 0.992, dot(rRefl, uKeyDir))
    .add(smoothstep(0.88, 0.992, dot(rRefl, uLeftStripDir)).mul(0.76));

  rodMat.colorNode = mix(boroEdgeTint, calciteCol, clamp(rFresnel.add(rHighlight), 0.0, 1.0));
  rodMat.emissiveNode = calciteCol.mul(rFresnel.mul(0.18).add(rHighlight.mul(0.48)));
  rodMat.opacityNode = clamp(
    float(0.06).add(rFresnel.mul(0.64)).add(rHighlight.mul(0.36)),
    0.0,
    0.90
  ).mul(uRodOpacity);

  // -------------------------------------------------------------------------
  // 6. High-Resolution Fired-Enamel Volumetric Markings Material (Curved-Glass Seated)
  // -------------------------------------------------------------------------
  const markingsMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const markSamp = texture(markingsTexture, uv());
  const mView = normalize(cameraPosition.sub(positionWorld));
  const mNorm = normalize(normalWorld);
  const mNdotV = clamp(abs(dot(mNorm, mView)), 0.0, 1.0);
  const mLightShade = float(0.78).add(clamp(dot(mNorm, uKeyDir), 0.0, 1.0).mul(0.24));
  const mAngleSeat = smoothstep(0.16, 0.50, mNdotV);
  markingsMat.colorNode = calciteCol.mul(mLightShade);
  markingsMat.opacityNode = markSamp.a.mul(0.88).mul(mAngleSeat);

  // -------------------------------------------------------------------------
  // 7. Focused Wave-Driven Floor Caustic Filaments (ZERO Static Floor Fog!)
  // -------------------------------------------------------------------------
  const causticDiscMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });

  const cUv = clamp(
    vec2(
      positionLocal.x.div(WATER_RADIUS * 2.0).add(0.5),
      positionLocal.z.div(WATER_RADIUS * 2.0).add(0.5)
    ),
    0.02,
    0.98
  );
  const cWave = texture(sim.waveTexture, cUv).level(float(0.0));
  const cRad = length(positionLocal.xz).div(WATER_RADIUS);
  const cSlopeMag = length(vec2(cWave.g, cWave.b));
  const cCausticNoise = mineralToothFbm(
    vec3(
      positionLocal.x.mul(4.2).add(cWave.g.mul(3.2)),
      uTime.mul(0.30),
      positionLocal.z.mul(4.2).add(cWave.b.mul(3.2))
    ),
    float(1.7)
  );
  // Delicate glass-heel focal ring + dynamic surface-wave caustic shimmer ONLY (zero milky floor disc!)
  const wallCausticRing = smoothstep(0.88, 0.968, cRad).mul(smoothstep(1.0, 0.968, cRad));
  const causticFilaments = smoothstep(0.68, 0.92, cCausticNoise).mul(cSlopeMag.mul(3.4));
  const causticEnergy = causticFilaments.add(wallCausticRing.mul(0.38));
  const floorEdgeFade = float(1.0).sub(smoothstep(0.96, 1.0, cRad));

  const floorTint = mix(calciteCol, uBathScatter.mul(1.25), clamp(uBathZones.x.mul(0.65), 0.0, 0.85));
  causticDiscMat.colorNode = mix(floorTint, calciteCol, clamp(causticEnergy.mul(0.65), 0.0, 0.90));
  causticDiscMat.opacityNode = clamp(causticEnergy.mul(0.18), 0.0, 0.24).mul(floorEdgeFade);

  // -------------------------------------------------------------------------
  // 8. Four Single Watertight 3D Eroding Crystalline Mineral Cube Materials
  // -------------------------------------------------------------------------
  const cubeHandles: CrystalCubeMaterialHandle[] = [];
  for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
    cubeHandles.push(
      createDissolvingCrystalMaterial(
        'celadonGlauconite',
        uBathExtinction,
        uBathZones,
        uBathScatter
      )
    );
  }

  const syncFromSim = (s: BeakerDissolveSim) => {
    uBathExtinction.value.copy(s.bathExtinctionRgb);
    uBathTint.value.copy(s.bathTintRgb);
    uBathScatter.value.copy(s.bathScatterRgb);
    uBathZones.value.set(s.bathBottomConc, s.bathMidConc, s.bathTopConc);
    uBathKM_K.value.copy(s.bathKM_K);
    uBathKM_S.value.copy(s.bathKM_S);
    uBathConcentration.value = s.bathSoluteMass;
    uSwirlOmega.value = s.swirlAngularVel;
    uRodOpacity.value = Math.min(1.0, s.rod.dip * 1.45);
    uTime.value = s.simTime;
  };

  const dispose = () => {
    beakerBackOuterMat.dispose();
    beakerBackInnerMat.dispose();
    beakerNearInnerMat.dispose();
    beakerFrontMat.dispose();
    waterMat.dispose();
    bubbleMat.dispose();
    crumbMat.dispose();
    rodMat.dispose();
    markingsMat.dispose();
    causticDiscMat.dispose();
    for (let i = 0; i < cubeHandles.length; i++) {
      cubeHandles[i].dispose();
    }
  };

  return {
    beakerBackOuterMat,
    beakerBackInnerMat,
    beakerNearInnerMat,
    beakerFrontMat,
    waterMat,
    bubbleMat,
    crumbMat,
    rodMat,
    markingsMat,
    causticDiscMat,
    cubeHandles,
    uBathExtinction,
    uBathTint,
    uBathScatter,
    uBathZones,
    uBathKM_K,
    uBathKM_S,
    uBathConcentration,
    uSwirlOmega,
    uRodOpacity,
    uTime,
    syncFromSim,
    dispose,
  };
}

// Reference BEAKER_INNER_FLOOR_Y cleanly so unused import lints never fire
export const _materialsFloorRef = BEAKER_INNER_FLOOR_Y;
