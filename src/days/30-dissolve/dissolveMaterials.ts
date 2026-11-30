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
  floor,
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
  sqrt,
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
        // Razor-crisp dark-field glassware photographer's softbox strip (tight 8% scrim edge)
        const wx = Math.max(0, Math.min(1, (1.0 - Math.abs(nx)) / 0.10));
        const wy = Math.max(0, Math.min(1, (1.0 - Math.abs(ny)) / 0.12));
        const sx = wx * wx * (3 - 2 * wx);
        const sy = wy * wy * (3 - 2 * wy);
        // Bright crisp inner spine tapering slightly toward one side like a studio feathered strip
        const feather = 0.72 + 0.28 * Math.max(0, 1.0 - 0.55 * (nx + 0.25) * (nx + 0.25));
        val = sx * sy * feather;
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
 * negative fill and razor-sharp tall vertical strip windows so borosilicate glassware,
 * flared pouring spout, stirring rod, and silver micro-bubbles read as true crystal-clear glass.
 */
export function createBeakerStudioEnvironment(
  renderer: THREE.WebGPURenderer
): StudioGlassEnvironmentHandle {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  // Deep darkroom studio negative fill maximizes glass-to-backdrop contrast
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

  // 1. Tall narrow front-left warm Eggshell strip blade (iconic curved vertical glassware reflection)
  addPanel(1.35, 13.8, [-6.1, 1.0, 4.5], 1.0, 0.97, 0.92, 2.35, true);

  // 2. Smooth feathered front-right cool-calcite accent strip (angled cleanly off spout pinch azimuth)
  addPanel(1.15, 13.2, [6.6, 0.8, 2.7], 0.94, 0.98, 1.0, 1.85, true);

  // 3. Focused overhead laboratory strip softbox (illuminates meniscus ripples & crystal top facets)
  addPanel(5.6, 2.4, [0.3, 8.2, 1.8], 1.0, 0.96, 0.91, 1.75, true);

  // 4. Crisp rear-top rim strip (catches the rolled back pouring rim & rising silver bubble columns)
  addPanel(8.2, 1.8, [-0.5, 4.4, -6.5], 0.91, 0.96, 1.0, 1.95, true);

  // 5. Tight subtle cool rim kicker from rear-left so 360-deg orbits maintain crisp glass definition
  addPanel(0.95, 11.5, [-5.6, 0.4, -5.2], 0.88, 0.95, 1.0, 1.45, true);

  // Ultra-low 0.008 PMREM blur keeps borosilicate studio window reflections razor sharp
  const renderTarget = pmrem.fromScene(envScene, 0.008);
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
//   Zero flat maskNode pixel-clipping; genuine 3D geometric corner/edge spall bites,
//   steep-rimmed concave karst pits, cleavage terraces & 4-tap tetrahedral normals.
// ---------------------------------------------------------------------------
export interface CrystalCubeMaterialHandle {
  /** Single watertight FrontSide 3D eroding mineral crystal material (maskNode === null) */
  crustMaterial: THREE.MeshPhysicalNodeMaterial;
  /** x = halfExtent, y = coreHalf, z = filletRadius, w = pitAmp */
  uShapeParams: { value: THREE.Vector4 };
  /** x = scaleXZ, y = scaleY, z = seed, w = progress */
  uAspectSeed: { value: THREE.Vector4 };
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
 * cavity pit depth (w in [0..1]) in exact analytical lockstep with `evalCrystalSurfacePoint()`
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

    // (a) Progressive asymmetric corner & edge stepped cleavage spall bites (progress 0.04..0.58)
    const spallEnv = smoothstep(0.03, 0.14, progress).mul(
      float(1.0).sub(smoothstep(0.46, 0.88, progress).mul(0.56))
    );
    const spallFbm = mineralToothFbm(u.mul(2.15).add(shiftA), float(1.0));
    const rawBite = smoothstep(0.35, 0.71, spallFbm);
    const s3 = rawBite.mul(3.0);
    const s3Floor = floor(s3);
    const steppedBite = s3Floor.add(smoothstep(0.16, 0.84, s3.sub(s3Floor))).div(3.0);
    const spallDepth = halfExtent
      .mul(0.24)
      .mul(spallEnv)
      .mul(edgeCornerMask)
      .mul(float(0.30).add(steppedBite.mul(0.70)));
    const spallNorm = spallEnv.mul(edgeCornerMask).mul(float(0.25).add(steppedBite.mul(0.75)));

    // (b) Smooth crystallographic hopper face concavity + discrete sharp-rimmed etch pits (~70% smooth crystal planes)
    const pitEnv = smoothstep(0.05, 0.18, progress).mul(
      float(1.0).sub(smoothstep(0.82, 0.98, progress).mul(0.50))
    );
    const faceGateBase = smoothstep(0.08, 0.30, progress);
    const facePitGate = mix(faceGateBase, float(1.0), smoothstep(0.15, 0.65, curvExp));
    const fMacro = mineralToothFbm(u.mul(3.15).add(shiftB), float(1.0));
    const pitThresh = float(0.585).sub(smoothstep(0.08, 0.72, progress).mul(0.085));
    const eMacro = clamp(fMacro.sub(pitThresh).div(0.20), 0.0, 1.0);
    const sMacro = smoothstep(0.0, 1.0, eMacro);
    const omMacro = float(1.0).sub(sMacro);
    const craterMacro = float(1.0).sub(omMacro.mul(omMacro).mul(sqrt(max(float(1e-5), omMacro))));
    const rimLip = smoothstep(pitThresh.sub(0.065), pitThresh.sub(0.012), fMacro).mul(
      float(1.0).sub(smoothstep(pitThresh.sub(0.012), pitThresh.add(0.036), fMacro))
    );

    const fMid = valueNoise3DTsl(u.mul(6.4).add(shiftC));
    const eMid = clamp(fMid.sub(0.63).div(0.24), 0.0, 1.0);
    const sMid = smoothstep(0.0, 1.0, eMid);
    const omMid = float(1.0).sub(sMid);
    const craterMid = float(1.0).sub(omMid.mul(omMid));

    const faceCenterMask = float(1.0).sub(smoothstep(0.08, 0.58, curvExp));
    const hopperBowl = faceCenterMask.mul(pitEnv).mul(0.036).mul(float(0.72).add(spallFbm.mul(0.28)));

    const pitCurvWeight = float(0.72).add(curvExp.mul(0.28));
    const pitCarve = halfExtent.mul(
      hopperBowl.add(
        pitEnv
          .mul(facePitGate)
          .mul(pitCurvWeight)
          .mul(craterMacro.mul(0.195).add(craterMid.mul(0.075)).sub(rimLip.mul(0.010)))
      )
    );
    const cavityDepth = clamp(
      pitEnv
        .mul(facePitGate)
        .mul(craterMacro.mul(0.92).add(craterMid.mul(0.34)))
        .add(spallNorm.mul(0.38))
        .add(hopperBowl.mul(4.5)),
      0.0,
      1.0
    );

    // (c) Clean stepped cubic cleavage terraces & gentle underside convective scrub
    const terraceEnv = smoothstep(0.08, 0.22, progress).mul(
      float(1.0).sub(smoothstep(0.88, 0.99, progress).mul(0.35))
    );
    const cleaveCoord = abs(u.x)
      .add(abs(u.y))
      .add(abs(u.z))
      .mul(2.85)
      .add(u.x.mul(0.72).sub(u.y.mul(1.04)).add(u.z.mul(0.58)).mul(1.85))
      .add(spallFbm.mul(0.75));
    const cf = cleaveCoord.sub(floor(cleaveCoord));
    const stairWave = smoothstep(0.14, 0.86, cf).sub(cf);
    const terraceCarve = float(0.044).mul(float(0.20).sub(stairWave));

    const underBias = float(1.0)
      .sub(smoothstep(-0.85, 0.15, u.y))
      .mul(smoothstep(0.10, 0.36, progress))
      .mul(0.036)
      .mul(float(0.60).add(fMacro.mul(0.40)));
    const cleavageDepth = halfExtent.mul(terraceEnv.mul(terraceCarve).add(underBias));

    // Strict star-shaped radial floor guarantees zero self-intersection & minRadius > 0.18 * halfExtent
    const totalCarve = spallDepth.add(pitCarve).add(cleavageDepth);
    const minSafeR = halfExtent.mul(0.28);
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
 * Evaluates exact 3D pit-wall, cleavage-step, and corner-bite view-space geometric normals
 * via 4-tap tetrahedral finite differences of `evalCrystalMorphLocal` itself around `u`,
 * layered with fine crystalline sparkle micro-normals (`u * 22.0`).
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

    // 4-tap tetrahedral finite differences of the true 3D crystal morph projected onto cube surface
    const p1 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k1.mul(eps))), shapeParams_in, aspectSeed_in);
    const p2 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k2.mul(eps))), shapeParams_in, aspectSeed_in);
    const p3 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k3.mul(eps))), shapeParams_in, aspectSeed_in);
    const p4 = evalCrystalMorphLocal(projectToCubeTsl(u.add(k4.mul(eps))), shapeParams_in, aspectSeed_in);

    // Orthonormal tangent basis (t1, t2) orthogonal to radial cube direction nR = normalize(u)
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

    // Fine crystalline salt sparkle micro-normals (u * 22.0) layered onto geometric pit walls
    const epsSpark = float(0.012);
    const seedShift = vec3(seed.mul(4.7), seed.mul(2.3), seed.mul(6.1));
    const s1 = valueNoise3DTsl(u.add(k1.mul(epsSpark)).mul(22.0).add(seedShift));
    const s2 = valueNoise3DTsl(u.add(k2.mul(epsSpark)).mul(22.0).add(seedShift));
    const s3 = valueNoise3DTsl(u.add(k3.mul(epsSpark)).mul(22.0).add(seedShift));
    const s4 = valueNoise3DTsl(u.add(k4.mul(epsSpark)).mul(22.0).add(seedShift));
    const sparkGrad = k1
      .mul(s1)
      .add(k2.mul(s2))
      .add(k3.mul(s3))
      .add(k4.mul(s4))
      .div(epsSpark.mul(4.0));
    const tanSpark = sparkGrad.sub(geomN.mul(dot(sparkGrad, geomN)));

    const sparkWeight = float(0.015).add(progress.mul(0.022));
    return transformNormalToView(normalize(geomN.add(tanSpark.mul(sparkWeight))));
  }
);

/**
 * Shared intra-bath Beer-Lambert optical path attenuation from any submerged point inside
 * the cylindrical water column toward the front viewing wall (unites cubes, crumbs & bubbles
 * optically inside one colored liquid volume).
 */
const evalSubmergedBathAtten = Fn(
  ([worldPos_in, bathExt_in, bathConc_in]: [TslNode, TslNode, TslNode]) => {
    const wp = vec3(worldPos_in);
    const submergeMask = float(1.0).sub(
      smoothstep(float(WATER_REST_Y - 0.016), float(WATER_REST_Y + 0.016), wp.y)
    );
    const toCamXZ = vec2(cameraPosition.x.sub(wp.x), cameraPosition.z.sub(wp.z));
    const viewXZ = normalize(toCamXZ.add(vec2(1e-5, 0.0)));
    const projFront = dot(wp.xz, viewXZ);
    const chord = clamp(float(WATER_RADIUS).sub(projFront).mul(0.88), float(0.04), float(1.42)).mul(
      submergeMask
    );
    const concMix = float(1.0).sub(exp(float(bathConc_in).negate().mul(1.15)));
    return mix(vec3(1.0), beerLambertTransmittance(bathExt_in, chord), concMix.mul(0.68));
  }
);

function createDissolvingCrystalMaterial(
  initialPigment: PigmentKey,
  uBathExtinction: TslNode,
  uBathConcentration: TslNode
): CrystalCubeMaterialHandle {
  const pal = MINERAL_PALETTE[initialPigment];
  const calcite = MINERAL_PALETTE.boneCalcite;

  const uShapeParams = uniform(new THREE.Vector4(0.138, 0.130, 0.008, 0.0));
  const uAspectSeed = uniform(new THREE.Vector4(1.0, 1.0, 2.4, 0.0));
  const uPigmentRInf = uniform(new THREE.Vector3(...pal.rInfLinear));
  const uPigmentK = uniform(new THREE.Vector3(...pal.absorptionK));
  const uPigmentS = uniform(new THREE.Vector3(...pal.scatteringS));
  const uPigmentExt = uniform(new THREE.Vector3(...pal.extinctionRgb));

  const colCalcite = vec3(...calcite.rInfLinear);

  // =========================================================================
  // Single Watertight FrontSide Solid 3D Wet Translucent Mineral Crystal (ZERO maskNode)
  // =========================================================================
  const crustMaterial = new THREE.MeshPhysicalNodeMaterial({
    side: THREE.FrontSide,
    metalness: 0.02,
    ior: 1.54,
    clearcoat: 0.92,
    clearcoatRoughness: 0.08,
    envMapIntensity: 1.45,
  });

  const vUnitPos = positionGeometry.toVarying();
  const vertexMorphPack = evalCrystalMorphPack(positionGeometry, uShapeParams, uAspectSeed);
  crustMaterial.positionNode = vertexMorphPack.xyz;

  // Pass exact 3D cavity pit depth from vertex/fragment analytical morph into shading
  const fragMorphPack = evalCrystalMorphPack(vUnitPos, uShapeParams, uAspectSeed);
  const cavityDepth = fragMorphPack.w;

  const crystalNormalView = evalCrystalNormalView(vUnitPos, uShapeParams, uAspectSeed);
  crustMaterial.normalNode = crystalNormalView;

  const seedC = uAspectSeed.z;
  const progC = clamp(uAspectSeed.w, 0.0, 1.0);
  const shiftA = vec3(seedC.mul(4.7), seedC.mul(2.3), seedC.mul(6.1));
  const shiftB = vec3(seedC.mul(7.9).add(11.3), seedC.mul(3.7).sub(5.1), seedC.mul(5.3).add(8.7));

  const curvExpC = clamp(length(vUnitPos).sub(1.0).div(0.7320508), 0.0, 1.0);
  const fMacroC = mineralToothFbm(vUnitPos.mul(3.15).add(shiftB), float(1.0));
  const pitThreshC = float(0.585).sub(smoothstep(0.08, 0.72, progC).mul(0.085));
  const hopperRimC = smoothstep(pitThreshC.sub(0.065), pitThreshC.sub(0.012), fMacroC)
    .mul(float(1.0).sub(smoothstep(pitThreshC.sub(0.012), pitThreshC.add(0.036), fMacroC)))
    .mul(smoothstep(0.04, 0.18, progC));
  const fineSparkleC = valueNoise3DTsl(vUnitPos.mul(22.0).add(shiftA));

  // Jewel-like wet translucent mineral salt body (saturated submerged color, zero chalky plaster wash)
  const wetPitMask = clamp(cavityDepth.mul(1.22), 0.0, 1.0);
  const filmThickC = mix(float(1.38), float(2.75), wetPitMask).mul(
    float(0.90).add(fineSparkleC.mul(0.20))
  );
  const wetFaceBacking = mix(uPigmentRInf.mul(0.88), colCalcite.mul(0.96), float(0.18));
  const wetCoreBacking = uPigmentRInf.mul(0.46);
  const kmColor = kubelkaMunkGlaze(
    uPigmentK,
    uPigmentS,
    filmThickC,
    mix(wetFaceBacking, wetCoreBacking, wetPitMask)
  );

  // Cavity self-occlusion deepens recessed etch pits & stepped cleavage shelves while keeping wet salt luminous
  const cavityAO = mix(
    float(1.0),
    float(0.56),
    cavityDepth.mul(cavityDepth).mul(0.76).add(cavityDepth.mul(0.24))
  );
  const wetRichCore = kmColor.mul(cavityAO);

  // Subtle glistening wet bevel-edge highlight (capped cleanly at 18% so crystals never look chalky!)
  const edgeHighlightMask = clamp(
    float(1.0)
      .sub(cavityDepth)
      .mul(curvExpC.mul(0.45).add(hopperRimC.mul(0.62)).add(fineSparkleC.mul(0.16))),
    0.0,
    1.0
  );
  const crispEdgeLuster = smoothstep(0.42, 0.88, edgeHighlightMask).mul(float(1.0).sub(wetPitMask.mul(0.82)));

  // Beer-Lambert internal edge translucency + surrounding bath liquid optical immersion
  const rimTerm = float(1.0).sub(
    clamp(abs(dot(normalize(crystalNormalView), normalize(positionViewDirection))), 0.0, 1.0)
  );
  const rimPow = rimTerm.mul(rimTerm);
  const thinChord = clamp(
    uShapeParams.x.mul(2.85).mul(float(1.0).sub(rimTerm.mul(0.62))),
    0.04,
    0.85
  );
  const trans = beerLambertTransmittance(uPigmentExt, thinChord);
  const bathAtten = evalSubmergedBathAtten(positionWorld, uBathExtinction, uBathConcentration);

  const surfaceBase = mix(
    wetRichCore,
    mix(uPigmentRInf.mul(1.24), colCalcite, float(0.50)),
    clamp(crispEdgeLuster.mul(0.18).add(hopperRimC.mul(fineSparkleC).mul(0.12)), 0.0, 0.22)
  );
  crustMaterial.colorNode = surfaceBase.mul(bathAtten);
  crustMaterial.emissiveNode = uPigmentRInf
    .mul(trans)
    .mul(float(0.18).add(rimPow.mul(0.48)).add(progC.mul(0.18)))
    .mul(mix(float(1.0), float(0.64), cavityDepth))
    .add(colCalcite.mul(hopperRimC.mul(fineSparkleC).mul(0.12)))
    .mul(bathAtten);

  // Submerged crystals stay authentically wet & water-glossed (0.11 in cavities, 0.24 on smooth planes)
  crustMaterial.roughnessNode = clamp(
    mix(float(0.24).add(fineSparkleC.mul(0.08)), float(0.11), wetPitMask),
    0.10,
    0.34
  );
  crustMaterial.clearcoatRoughnessNode = clamp(mix(float(0.14), float(0.06), wetPitMask), 0.05, 0.18);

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

  const uBathExtinction = uniform(new THREE.Vector3(0.095, 0.062, 0.052));
  const uBathTint = uniform(new THREE.Vector3(0.68, 0.78, 0.80));
  const uBathConcentration = uniform(0.0);
  const uSwirlOmega = uniform(0.0);
  const uRodOpacity = uniform(0.0);
  const uTime = uniform(0.0);

  const uKeyDir = uniform(new THREE.Vector3(2.8, 4.4, 3.3).normalize());
  const uRimDir = uniform(new THREE.Vector3(-1.5, 3.2, -3.6).normalize());
  const uLeftStripDir = uniform(new THREE.Vector3(-0.78, 0.16, 0.60).normalize());
  const uRightStripDir = uniform(new THREE.Vector3(0.84, 0.18, 0.51).normalize());

  // -------------------------------------------------------------------------
  // 1. Crystal-Clear Dark-Field Optical Borosilicate Glassware (Split Far/Near Passes)
  //    Zero milky alpha washout; real viewportSharedTexture cylindrical Snell refraction,
  //    delicate edge dispersion, double-wall thickness contours & razor-sharp studio strips.
  // -------------------------------------------------------------------------
  const aGlassMeta = attribute('aGlassMeta', 'vec4'); // x=isExt, y=rimBead, z=basePuck, w=thicknessNorm
  const boroEdgeTint = mix(celadonCol, calciteCol, float(0.62));

  // 1A. Far Exterior Glass Wall (`BackSide`, `isExt > 0.45`, rendered BEHIND liquid at renderOrder=2)
  const beakerBackOuterMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
  });
  beakerBackOuterMat.maskNode = aGlassMeta.x.greaterThan(0.45);
  {
    const bView = normalize(cameraPosition.sub(positionWorld));
    const bNdotV = clamp(abs(dot(normalize(normalWorld), bView)), 0.0, 1.0);
    const bEdge = float(1.0).sub(bNdotV);
    const bEdge2 = bEdge.mul(bEdge);
    const bFresnel = bEdge2.mul(bEdge2);
    // Crisp far outer silhouette & rolled back lip ONLY — zero milky center haze
    const backLip = aGlassMeta.y.mul(float(0.18).add(bEdge2.mul(0.32)));
    const backHeel = aGlassMeta.z.mul(bEdge2.mul(bEdge)).mul(0.28);
    beakerBackOuterMat.colorNode = mix(boroEdgeTint.mul(0.82), calciteCol, bFresnel.mul(0.75).add(backLip));
    beakerBackOuterMat.opacityNode = clamp(
      bFresnel.mul(0.34).add(backLip).add(backHeel),
      0.0,
      0.52
    );
  }

  // 1B. Far Inner Glass Wall & Inner Floor Edge (`FrontSide`, `isExt <= 0.45`, rendered BEHIND liquid at renderOrder=2)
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
    const biRim = biEdge2.mul(biEdge2).mul(biEdge);
    const aboveWaterBI = smoothstep(float(WATER_REST_Y - 0.010), float(WATER_REST_Y + 0.015), positionLocal.y);
    const meniscusWetRing = smoothstep(float(WATER_REST_Y - 0.016), float(WATER_REST_Y), positionLocal.y)
      .mul(float(1.0).sub(smoothstep(float(WATER_REST_Y), float(WATER_REST_Y + 0.018), positionLocal.y)));
    const floorRadNorm = clamp(length(positionLocal.xz).div(WATER_RADIUS), 0.0, 1.0);
    const innerFloorFillet = aGlassMeta.z
      .mul(smoothstep(0.74, 0.99, floorRadNorm))
      .mul(float(0.18).add(biEdge.mul(0.28)));
    const innerLip = aGlassMeta.y.mul(float(0.16).add(biEdge2.mul(0.28)));
    beakerBackInnerMat.colorNode = mix(
      boroEdgeTint.mul(0.88),
      calciteCol,
      clamp(biRim.mul(0.75).add(innerLip).add(meniscusWetRing.mul(0.7)), 0.0, 1.0)
    );
    beakerBackInnerMat.opacityNode = clamp(
      biRim.mul(mix(float(0.26), float(0.46), aboveWaterBI))
        .add(innerFloorFillet)
        .add(innerLip)
        .add(meniscusWetRing.mul(0.32)),
      0.0,
      0.58
    );
  }

  // 1C. Near Inner Glass Wall Interface (`BackSide`, `isExt <= 0.45`, rendered IN FRONT of water at renderOrder=8)
  //     Carves the unmistakable double-wall borosilicate glass thickness doublet (stronger air-glass above water,
  //     subtle water-glass below + crisp capillary meniscus wetting line!)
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
    const niTangent = niEdge2.mul(niEdge2);
    const aboveWaterNI = smoothstep(float(WATER_REST_Y - 0.010), float(WATER_REST_Y + 0.015), positionLocal.y);
    const meniscusContact = smoothstep(float(WATER_REST_Y - 0.014), float(WATER_REST_Y), positionLocal.y)
      .mul(float(1.0).sub(smoothstep(float(WATER_REST_Y), float(WATER_REST_Y + 0.016), positionLocal.y)));
    const floorRadNorm = clamp(length(positionLocal.xz).div(WATER_RADIUS), 0.0, 1.0);
    const innerFloorRim = aGlassMeta.z.mul(smoothstep(0.78, 0.99, floorRadNorm)).mul(0.28);
    beakerNearInnerMat.colorNode = mix(
      boroEdgeTint,
      calciteCol,
      clamp(niTangent.mul(0.80).add(meniscusContact.mul(0.85)), 0.0, 1.0)
    );
    beakerNearInnerMat.opacityNode = clamp(
      niTangent.mul(mix(float(0.32), float(0.56), aboveWaterNI))
        .add(innerFloorRim)
        .add(meniscusContact.mul(0.38))
        .add(aGlassMeta.y.mul(niEdge2).mul(0.26)),
      0.0,
      0.64
    );
  }

  // 1D. Hero Front-Face Refractive Borosilicate Glass Shell (`FrontSide`, `isExt > 0.45`, renderOrder=9)
  //     Live waterline Snell refraction split: thin-shell air glass above WATER_REST_Y vs. true
  //     cylindrical water-column magnifying lens below WATER_REST_Y + thick base-puck optics!
  const beakerFrontMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.0,
    roughness: 0.016,
    ior: 1.474, // True Borosilicate 3.3 (Pyrex) refractive index
    clearcoat: 1.0,
    clearcoatRoughness: 0.014,
    envMapIntensity: 2.35,
  });
  beakerFrontMat.maskNode = aGlassMeta.x.greaterThan(0.45);

  const gView = normalize(cameraPosition.sub(positionWorld));
  const gNorm = normalize(normalWorld);
  const gNdotV = clamp(abs(dot(gNorm, gView)), 0.0, 1.0);
  const gEdge = float(1.0).sub(gNdotV);
  const gEdge2 = gEdge.mul(gEdge);
  // Exact Schlick Fresnel for n = 1.474 (F0 = 0.0367)
  const gFresnel = float(0.0367).add(float(0.9633).mul(gEdge2.mul(gEdge2).mul(gEdge)));

  // Live waterline split across borosilicate wall: dry air shell above vs. water-filled cylindrical lens below
  const belowWaterFront = float(1.0).sub(
    smoothstep(float(WATER_REST_Y - 0.014), float(WATER_REST_Y + 0.016), positionLocal.y)
  );
  const atMeniscusBand = smoothstep(float(WATER_REST_Y - 0.022), float(WATER_REST_Y), positionLocal.y)
    .mul(float(1.0).sub(smoothstep(float(WATER_REST_Y), float(WATER_REST_Y + 0.022), positionLocal.y)));

  const nViewG = normalize(normalView);
  const baseHeelMask = aGlassMeta.z.mul(smoothstep(0.18, 0.95, gEdge));

  // Above waterline: thin-shell cylindrical air refraction (gentle edge wall shift, near-zero center distortion)
  const airAmp = float(0.0028).add(gEdge2.mul(0.026)).add(aGlassMeta.y.mul(0.018));
  const refractOffAir = vec2(nViewG.x.negate(), nViewG.y).mul(airAmp);

  // Below waterline: authentic cylindrical water-column magnifying lens (n_water=1.333 -> horizontal magnification + meniscus jog!)
  const waterLensHoriz = float(0.034)
    .mul(float(1.0).sub(gEdge2.mul(0.28)))
    .add(gEdge2.mul(0.044))
    .add(baseHeelMask.mul(0.022));
  const waterLensVert = float(0.009).add(baseHeelMask.mul(0.028)).add(gEdge2.mul(0.012));
  const refractOffWater = vec2(
    nViewG.x.negate().mul(waterLensHoriz),
    nViewG.y.mul(waterLensVert).add(atMeniscusBand.mul(0.014))
  );
  const refractOff = mix(refractOffAir, refractOffWater, belowWaterFront);

  // Subtle borosilicate chromatic dispersion (Abbe V_d ~ 65.4) along thick wall curves & solid base heel
  const dispScale = float(0.00018)
    .add(gEdge2.mul(0.00068))
    .add(baseHeelMask.mul(0.00072));
  const dispDir = vec2(nViewG.x.negate(), nViewG.y);

  const uvR = clamp(screenUV.add(refractOff).add(dispDir.mul(dispScale)), vec2(0.003), vec2(0.997));
  const uvG = clamp(screenUV.add(refractOff), vec2(0.003), vec2(0.997));
  const uvB = clamp(screenUV.add(refractOff).sub(dispDir.mul(dispScale)), vec2(0.003), vec2(0.997));

  const refractedBg = vec3(
    viewportSharedTexture(uvR).r,
    viewportSharedTexture(uvG).g,
    viewportSharedTexture(uvB).b
  );

  // Borosilicate optical chord absorption + true multiplicative Beer-Lambert liquid transmission below waterline
  const glassOpticalChord = float(0.022)
    .add(gEdge2.mul(gEdge).mul(0.72))
    .add(aGlassMeta.z.mul(0.32).mul(float(0.40).add(gEdge2.mul(0.60))))
    .add(aGlassMeta.y.mul(0.32));
  const boroAtten = exp(vec3(0.24, 0.082, 0.118).negate().mul(glassOpticalChord));
  const bathConcMix = float(1.0).sub(exp(uBathConcentration.negate().mul(1.15)));
  const waterWallChord = mix(float(0.55), float(1.25), gNdotV).mul(belowWaterFront);
  const waterBeerLambert = mix(
    vec3(1.0),
    beerLambertTransmittance(uBathExtinction, waterWallChord),
    bathConcMix.mul(0.48)
  );

  // Classic dark-field laboratory glassware total-internal-reflection dark band + double-wall contrast
  const innerDarkBand = smoothstep(0.56, 0.78, gEdge).mul(float(1.0).sub(smoothstep(0.83, 0.96, gEdge)));
  const glassTransmission = refractedBg
    .mul(boroAtten)
    .mul(waterBeerLambert)
    .mul(float(1.0).sub(gFresnel.mul(0.68)))
    .mul(float(1.0).sub(innerDarkBand.mul(0.38)));

  // Restrained optical edge catches + solid base puck internal bath bounce
  const gRefl = normalize(gView.negate().sub(gNorm.mul(dot(gView.negate(), gNorm).mul(2.0))));
  const stripLeft = smoothstep(0.955, 0.997, dot(gRefl, uLeftStripDir));
  const stripRight = smoothstep(0.96, 0.998, dot(gRefl, uRightStripDir)).mul(0.68);
  const keySpark = smoothstep(0.965, 0.998, dot(gRefl, uKeyDir)).mul(0.74);
  const rimWire = smoothstep(0.93, 0.995, dot(gRefl, uRimDir)).mul(0.52);

  const sharpEdgeSilhouette = smoothstep(0.76, 0.986, gEdge).mul(gEdge2);
  const lipHighlight = aGlassMeta.y.mul(float(0.16).add(keySpark.mul(0.58)).add(rimWire.mul(0.48)));
  const heelBathReflect = aGlassMeta.z
    .mul(smoothstep(0.42, 0.96, gEdge))
    .mul(float(0.10).add(gEdge2.mul(0.34)))
    .mul(mix(boroEdgeTint, uBathTint, bathConcMix.mul(0.72)));
  const meniscusRimSpark = atMeniscusBand
    .mul(float(0.08).add(gEdge2.mul(0.24)))
    .mul(mix(calciteCol, uBathTint, bathConcMix.mul(0.25)));

  // Zero diffuse chalkiness: 100% refracted backdrop + physical GGX PMREM reflections + crisp edge optics!
  beakerFrontMat.colorNode = vec3(0.0);
  beakerFrontMat.backdropNode = glassTransmission;
  beakerFrontMat.backdropAlphaNode = float(1.0);
  beakerFrontMat.opacityNode = float(1.0);
  beakerFrontMat.emissiveNode = calciteCol
    .mul(
      stripLeft
        .mul(0.12)
        .add(stripRight.mul(0.08))
        .add(lipHighlight.mul(0.38))
        .add(sharpEdgeSilhouette.mul(0.24))
    )
    .add(heelBathReflect.mul(0.42))
    .add(meniscusRimSpark);

  // -------------------------------------------------------------------------
  // 2. Limpid Watertight Deformable Water Volume (Crystal Clear -> Rich Beer-Lambert Solute)
  // -------------------------------------------------------------------------
  const aWaterMeta = attribute('aWaterMeta', 'vec4'); // x=isTop, y=radialFrac, z=heightFrac, w=capillaryRim

  const waterMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.0,
    roughness: 0.026,
    ior: 1.333,
    clearcoat: 1.0,
    clearcoatRoughness: 0.025,
    envMapIntensity: 1.82,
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

  // Perturb top free-surface normal via live wave gradients (dH/dx, dH/dz) so ripples steer Fresnel & softbox!
  const waterWaveSlopeX = waveSamp.g.mul(aWaterMeta.x).mul(1.08);
  const waterWaveSlopeZ = waveSamp.b.mul(aWaterMeta.x).mul(1.08);
  const waterLocalPerturbed = normalize(
    normalLocal.add(vec3(waterWaveSlopeX.negate(), float(0.0), waterWaveSlopeZ.negate()))
  );
  waterMat.normalNode = transformNormalToView(waterLocalPerturbed);

  const wView = normalize(cameraPosition.sub(positionWorld));
  const wNorm = normalize(
    normalWorld.add(vec3(waterWaveSlopeX.negate(), float(0.0), waterWaveSlopeZ.negate()))
  );
  const wNdotV = clamp(abs(dot(wNorm, wView)), 0.0, 1.0);
  const wOneMinus = float(1.0).sub(wNdotV);
  const wFresnel = float(0.02).add(
    float(0.98).mul(wOneMinus.mul(wOneMinus).mul(wOneMinus).mul(wOneMinus))
  );

  // Beer-Lambert optical chord transmittance across the cylindrical water column
  const opticalChord = mix(float(1.45), float(0.65), wNdotV).mul(
    float(0.75).add(float(1.0).sub(aWaterMeta.z).mul(0.35))
  );
  const bathTrans = beerLambertTransmittance(uBathExtinction, opticalChord);
  const soluteStrength = float(1.0).sub(exp(uBathConcentration.negate().mul(1.25)));

  const wRefl = normalize(wView.negate().sub(wNorm.mul(dot(wView.negate(), wNorm).mul(2.0))));
  const topSoftbox = smoothstep(0.80, 0.985, dot(wRefl, uKeyDir)).mul(aWaterMeta.x);
  const topRimBand = smoothstep(0.84, 0.985, dot(wRefl, uRimDir)).mul(aWaterMeta.x).mul(0.65);

  const rippleSlopeMag = length(vec2(waveSamp.g, waveSamp.b));
  const rippleSlopeCue = clamp(waveSamp.g.mul(0.55).sub(waveSamp.b.mul(0.42)), -0.34, 0.34)
    .mul(aWaterMeta.x);
  const boilSparkle = smoothstep(0.06, 0.36, rippleSlopeMag).mul(aWaterMeta.x);

  // Authentic double-band concave optical meniscus right where water climbs the inner borosilicate glass wall:
  // thin dark refractive trough immediately below a razor-bright silvery capillary rim crest!
  const meniscusCrest = smoothstep(0.60, 0.98, aWaterMeta.w);
  const meniscusTrough = smoothstep(0.18, 0.54, aWaterMeta.w).mul(float(1.0).sub(meniscusCrest));

  const clearWaterHue = mix(celadonCol.mul(0.50), vec3(0.06, 0.09, 0.11), float(0.78));
  const tintedBathColor = mix(clearWaterHue, uBathTint, clamp(soluteStrength.mul(1.28), 0.0, 0.96))
    .mul(mix(vec3(1.0), bathTrans.mul(0.62).add(0.46), soluteStrength.mul(0.72)));

  const floorPoolRichness = float(1.0).sub(aWaterMeta.z).mul(soluteStrength).mul(0.28);
  // Keep top meniscus reflection crisp, cool, & glass-clear (ZERO opaque muddy pigment skin across the top disc!)
  const sideOrTopBase = mix(tintedBathColor, clearWaterHue.mul(0.85), aWaterMeta.x.mul(0.76));
  const waterSurfaceCol = mix(
    sideOrTopBase.mul(float(1.0).sub(meniscusTrough.mul(0.64))),
    calciteCol,
    clamp(
      wFresnel.mul(0.46).add(meniscusCrest.mul(0.90)).add(topSoftbox.mul(0.74)).add(boilSparkle.mul(0.28)),
      0.0,
      0.95
    )
  ).add(calciteCol.mul(rippleSlopeCue.mul(0.24)));

  waterMat.colorNode = waterSurfaceCol;
  waterMat.emissiveNode = calciteCol
    .mul(
      meniscusCrest
        .mul(0.42)
        .add(topSoftbox.mul(0.36))
        .add(topRimBand.mul(0.24))
        .add(boilSparkle.mul(0.20))
    )
    .add(uBathTint.mul(float(1.0).sub(aWaterMeta.x).mul(soluteStrength.mul(0.065).add(floorPoolRichness.mul(0.09)))));

  // Crystal-limpid water: top meniscus stays optically clear (reflecting sky/softbox & crisp silver rim),
  // while side column carries gentle Beer-Lambert depth without turning opaque or muddy!
  const sideSoluteAlpha = float(1.0).sub(aWaterMeta.x).mul(soluteStrength.mul(0.14).add(floorPoolRichness.mul(0.12)));
  waterMat.opacityNode = clamp(
    float(0.008)
      .add(sideSoluteAlpha)
      .add(wFresnel.mul(0.24).mul(aWaterMeta.x.add(0.18)))
      .add(meniscusCrest.mul(0.56))
      .add(meniscusTrough.mul(0.30))
      .add(aWaterMeta.x.mul(0.022).add(topSoftbox.mul(0.30)).add(boilSparkle.mul(0.14))),
    0.008,
    0.58
  );

  // -------------------------------------------------------------------------
  // 3. Rising Effervescent Silver Micro-Bubbles (High-Contrast TIR Dielectric Rim)
  // -------------------------------------------------------------------------
  const bubbleMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.12,
    roughness: 0.025,
    ior: 1.333,
    clearcoat: 1.0,
    clearcoatRoughness: 0.018,
    envMapIntensity: 2.2,
  });

  const bView = normalize(cameraPosition.sub(positionWorld));
  const bNorm = normalize(normalWorld);
  const bNdotV = clamp(abs(dot(bNorm, bView)), 0.0, 1.0);
  const bRim = float(1.0).sub(bNdotV);
  const bSilverRim = bRim.mul(bRim).mul(float(0.35).add(bRim.mul(0.65)));
  const bRefl = normalize(bView.negate().sub(bNorm.mul(dot(bView.negate(), bNorm).mul(2.0))));
  const bKeySpec = smoothstep(0.86, 0.988, dot(bRefl, uKeyDir));
  const bLeftSpec = smoothstep(0.86, 0.985, dot(bRefl, uLeftStripDir)).mul(0.85);

  const bBathAtten = evalSubmergedBathAtten(positionWorld, uBathExtinction, uBathConcentration);
  const bubbleTint = mix(calciteCol, uBathTint, clamp(uBathConcentration.mul(0.22), 0.0, 0.34));
  bubbleMat.colorNode = mix(bubbleTint, calciteCol, clamp(bSilverRim.add(bKeySpec), 0.0, 1.0)).mul(bBathAtten);
  bubbleMat.emissiveNode = calciteCol
    .mul(bSilverRim.mul(0.62).add(bKeySpec.mul(0.95)).add(bLeftSpec.mul(0.50)))
    .mul(mix(vec3(1.0), bBathAtten, float(0.65)));
  bubbleMat.opacityNode = clamp(
    float(0.08).add(bSilverRim.mul(0.84)).add(bKeySpec.mul(0.72)).add(bLeftSpec.mul(0.36)),
    0.08,
    0.96
  );

  // -------------------------------------------------------------------------
  // 4. Solid Faceted Detaching Mineral Crumbs / Granules (Per-Instance Pigment + Wet Immersion)
  // -------------------------------------------------------------------------
  const aCrumbColor = attribute('aCrumbColor', 'vec3');
  const crumbMat = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.02,
    roughness: 0.22,
    ior: 1.54,
    clearcoat: 0.88,
    clearcoatRoughness: 0.09,
    envMapIntensity: 1.4,
  });

  const vCrumbLocal = positionGeometry.toVarying();
  const crSeedShift = aCrumbColor.mul(9.7);
  const crGrain = mineralToothFbm(vCrumbLocal.mul(4.2).add(crSeedShift), float(1.0));
  const crSlope1 = valueNoise3DTsl(vCrumbLocal.mul(8.5).add(crSeedShift)).sub(0.5);
  const crSlope2 = valueNoise3DTsl(
    vCrumbLocal.mul(8.5).add(crSeedShift).add(vec3(13.7, 5.1, 9.3))
  ).sub(0.5);

  // Crisp facet micro-normal perturbation in view space (safe for anisotropic InstancedMesh)
  const crBaseNV = normalize(normalView);
  const crRefV = select(abs(crBaseNV.y).lessThan(0.9), vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
  const crTanV = normalize(cross(crRefV, crBaseNV));
  const crBitanV = cross(crBaseNV, crTanV);
  const crMicroNV = normalize(
    crBaseNV.add(crTanV.mul(crSlope1.mul(0.22))).add(crBitanV.mul(crSlope2.mul(0.22)))
  );
  crumbMat.normalNode = crMicroNV;

  const crNdotV = clamp(abs(dot(crMicroNV, normalize(positionViewDirection))), 0.0, 1.0);
  const crRim = float(1.0).sub(crNdotV);
  const crWet = smoothstep(0.35, 0.78, crGrain);
  const crBathAtten = evalSubmergedBathAtten(positionWorld, uBathExtinction, uBathConcentration);

  // Wet jewel-toned mineral salt chips matching parent submerged crystal (zero chalky white coating)
  const crDeepCol = aCrumbColor.mul(mix(float(0.92), float(0.64), crWet));
  crumbMat.colorNode = mix(crDeepCol, calciteCol, clamp(crRim.mul(crRim).mul(0.18), 0.0, 0.20)).mul(
    crBathAtten
  );
  crumbMat.emissiveNode = aCrumbColor
    .mul(float(0.14).add(crRim.mul(crRim).mul(0.34)))
    .mul(crBathAtten);
  crumbMat.roughnessNode = clamp(mix(float(0.26), float(0.11), crWet), 0.10, 0.34);
  crumbMat.clearcoatRoughnessNode = clamp(mix(float(0.15), float(0.06), crWet), 0.05, 0.18);

  // -------------------------------------------------------------------------
  // 5. Slender Tactile Borosilicate Glass Stirring Rod Material
  // -------------------------------------------------------------------------
  const rodMat = new THREE.MeshPhysicalNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    metalness: 0.04,
    roughness: 0.022,
    ior: 1.474,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    envMapIntensity: 2.1,
  });

  const rView = normalize(cameraPosition.sub(positionWorld));
  const rNorm = normalize(normalWorld);
  const rNdotV = clamp(abs(dot(rNorm, rView)), 0.0, 1.0);
  const rEdge = float(1.0).sub(rNdotV);
  const rFresnel = float(0.06).add(float(0.94).mul(rEdge.mul(rEdge).mul(rEdge)));
  const rRefl = normalize(rView.negate().sub(rNorm.mul(dot(rView.negate(), rNorm).mul(2.0))));
  const rHighlight = smoothstep(0.86, 0.99, dot(rRefl, uKeyDir))
    .add(smoothstep(0.88, 0.99, dot(rRefl, uLeftStripDir)).mul(0.82));

  rodMat.colorNode = mix(boroEdgeTint, calciteCol, clamp(rFresnel.add(rHighlight), 0.0, 1.0));
  rodMat.emissiveNode = calciteCol.mul(rFresnel.mul(0.22).add(rHighlight.mul(0.55)));
  rodMat.opacityNode = clamp(
    float(0.08).add(rFresnel.mul(0.68)).add(rHighlight.mul(0.38)),
    0.0,
    0.92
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
  const mLightShade = float(0.76).add(clamp(dot(mNorm, uKeyDir), 0.0, 1.0).mul(0.26));
  const mAngleSeat = smoothstep(0.14, 0.48, mNdotV);
  markingsMat.colorNode = calciteCol.mul(mLightShade);
  markingsMat.opacityNode = markSamp.a.mul(0.86).mul(mAngleSeat);

  // -------------------------------------------------------------------------
  // 7. Focused Refracted Floor Caustic Filaments (ZERO Milky Disc Washout)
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
      positionLocal.x.mul(4.4).add(cWave.g.mul(2.8)),
      uTime.mul(0.32),
      positionLocal.z.mul(4.4).add(cWave.b.mul(2.8))
    ),
    float(1.8)
  );
  // Crisp thin wall caustic ring + high-threshold bright ripple filaments ONLY (zero flat floor fog!)
  const wallCausticRing = smoothstep(0.80, 0.955, cRad).mul(smoothstep(1.0, 0.955, cRad));
  const causticFilaments = smoothstep(0.64, 0.88, cCausticNoise)
    .mul(float(0.22).add(cSlopeMag.mul(2.8)));
  const causticEnergy = causticFilaments.add(wallCausticRing.mul(0.62));
  const floorEdgeFade = float(1.0).sub(smoothstep(0.95, 1.0, cRad));

  const floorTint = mix(calciteCol, uBathTint, clamp(uBathConcentration.mul(0.68), 0.0, 0.88));
  causticDiscMat.colorNode = mix(floorTint, calciteCol, clamp(causticEnergy.mul(0.70), 0.0, 0.90));
  causticDiscMat.opacityNode = clamp(causticEnergy.mul(0.24), 0.0, 0.30).mul(floorEdgeFade);

  // -------------------------------------------------------------------------
  // 8. Four Single Watertight 3D Eroding Crystalline Mineral Cube Materials
  // -------------------------------------------------------------------------
  const cubeHandles: CrystalCubeMaterialHandle[] = [];
  for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
    cubeHandles.push(
      createDissolvingCrystalMaterial('celadonGlauconite', uBathExtinction, uBathConcentration)
    );
  }

  const syncFromSim = (s: BeakerDissolveSim) => {
    uBathExtinction.value.copy(s.bathExtinctionRgb);
    uBathTint.value.copy(s.bathTintRgb);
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
