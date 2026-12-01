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
  normalLocal,
  normalize,
  positionLocal,
  pow,
  reflect,
  sin,
  smoothstep,
  transformNormalToView,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { MINERAL_PALETTE } from '../../core/palette';
import { mineralToothFbm } from '../../core/tslMaterials';
import {
  APERTURE_PLANE_OFFSET,
  ARCH_HALF_WIDTH,
  ARCH_RADIUS,
  ARCH_SILL_Y,
  ARCH_SPRING_Y,
  CUBE_HALF,
  PORTAL_FACES,
  PORTAL_WORLD_SCALE,
  type PortalFaceId,
} from './portalWorlds';
import { type PortalMaterialsContract } from './geometry';
import { createEastPortalMaterial } from './eastStairwell';
import { createSouthPortalMaterial } from './southCistern';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

export interface StudioEnvironmentHandle {
  texture: THREE.Texture;
  dispose: () => void;
}

export interface PortalMaterials extends PortalMaterialsContract {
  matteBasalt: THREE.MeshPhysicalNodeMaterial;
  basaltAccent: THREE.MeshPhysicalNodeMaterial;
  satinBrass: THREE.MeshPhysicalNodeMaterial;
  darkBrassFastener: THREE.MeshPhysicalNodeMaterial;
  portalMaterials: Record<PortalFaceId, THREE.MeshBasicNodeMaterial>;
  uCamLocal: { value: THREE.Vector3 };
  uTime: { value: number };
  uHoverWeights: Record<PortalFaceId, { value: number }>;
  /** Per-face hovered aperture local UV in [-1, 1] x [-1, 1] + impulse in .z */
  uPointerLocal: Record<PortalFaceId, { value: THREE.Vector3 }>;
  dispose: () => void;
}

/**
 * Generates a soft-edged architectural strip-scrim luminance map (feathered superellipse borders +
 * gentle core luminance falloff) so curved satin-brass arch bezels, vertical barrel hinges,
 * cam-latches, and honed basalt chamfers sweep razor-clean horological studio reflections
 * bounded by crisp dark negative-fill bands.
 */
function createStudioStripTexture(r: number, g: number, b: number): THREE.DataTexture {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  const smoothEdge = (t: number): number => {
    const x = Math.max(0, Math.min(1, t));
    return x * x * (3 - 2 * x);
  };
  for (let y = 0; y < size; y++) {
    const ny = ((y + 0.5) / size) * 2 - 1;
    const ay = Math.abs(ny);
    const edgeY = smoothEdge((1.0 - ay) / 0.24);
    for (let x = 0; x < size; x++) {
      const nx = ((x + 0.5) / size) * 2 - 1;
      const ax = Math.abs(nx);
      const edgeX = smoothEdge((1.0 - ax) / 0.24);
      // Slight rounded corner softening + subtle gallery softbox diffusion dome
      const corner = smoothEdge((1.36 - Math.hypot(ax, ay)) / 0.34);
      const dome = 0.82 + 0.18 * Math.max(0, 1 - 0.5 * (nx * nx + ny * ny));
      const soft = edgeX * edgeY * corner * dome;
      const idx = (y * size + x) * 4;
      data[idx] = Math.min(255, Math.round(r * soft * 255));
      data[idx + 1] = Math.min(255, Math.round(g * soft * 255));
      data[idx + 2] = Math.min(255, Math.round(b * soft * 255));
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
 * Builds a 360° high-contrast museum-gallery studio softbox PMREM environment cubemap calibrated
 * for honed volcanic obsidian-basalt stonework, brushed satin-brass, and oil-rubbed architectural
 * dark-bronze hardware against #212529 Chalky Slate.
 *
 * Deliberately pairs crisp elongated studio strip-scrims across all 6 cardinal directions, 45°
 * corners, upward soffit (-34°), and downward plunge (+48°) reflection vectors with dark negative-fill
 * studio gaps so curved bezels, vertical barrel hinges, and 45° bevels gleam with real horological contrast.
 */
export function createPortalStudioEnvironment(
  renderer: THREE.WebGPURenderer
): StudioEnvironmentHandle {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  // Deep museum negative-fill studio walls so bright strip reflections pop with true metallic contrast
  envScene.background = new THREE.Color(0x080b10);

  const disposables: Array<{ dispose: () => void }> = [];

  const addStripScrim = (
    w: number,
    h: number,
    pos: [number, number, number],
    r: number,
    g: number,
    b: number,
    gain: number
  ) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const tex = createStudioStripTexture(r, g, b);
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

  // --- A. Upper Three-Quarter Key & Rim Softboxes (Warm Calcite vs. Cool Mineral Slate) ---
  // Primary upper-ENE warm calcite studio softbox (models East +X & North +Z bezels, arch crowns & NE corner)
  addStripScrim(6.8, 5.8, [4.8, 5.4, 4.4], 1.0, 0.96, 0.9, 1.85);
  // Secondary upper-NW neutral-calcite softbox (models North +Z & West -X facades cleanly)
  addStripScrim(7.0, 6.0, [-5.2, 5.0, 4.8], 0.98, 0.96, 0.92, 1.72);
  // East (+X) upper soffit & plunge accent ribbon (slim sculptural bar so -34° soffit gleams without white stone glare)
  addStripScrim(3.6, 2.6, [7.2, 4.9, 0.2], 1.0, 0.96, 0.91, 1.62);
  // Rear-top South-West cool mineral rim strip (carves dark basalt silhouette cleanly off #212529)
  addStripScrim(8.4, 3.4, [-1.6, 5.3, -6.5], 0.88, 0.94, 1.0, 1.78);

  // --- B. Tall 360° Vertical Architectural Strip Scrims (Horological Barrel-Hinge & Bezel Ribbons) ---
  // Narrow crisp strips separated by wide dark negative-fill bands so brass bevels & hinge barrels gleam with contrast!
  // ENE razor-crisp tall strip (sweeps gleaming gold ribbon across East left barrel hinges & NE brackets)
  addStripScrim(2.3, 11.2, [7.4, 1.2, 3.8], 1.0, 0.97, 0.91, 2.28);
  // ESE warm gallery tall strip (eliminates East shadow-side & macro right-jamb dead spots, lights cam-latch!)
  addStripScrim(2.6, 11.0, [7.2, 0.7, -3.9], 0.99, 0.95, 0.88, 2.15);
  // SE-South tall sculpting strip (models South -Z bezel & SE corner brackets at az=132° with crisp contrast)
  addStripScrim(2.8, 10.6, [2.8, 1.3, -7.4], 0.99, 0.94, 0.87, 2.02);
  // SW cool-mineral tall vertical strip (models South -Z flat faces, West -X hinges & SW brackets)
  addStripScrim(2.9, 10.6, [-6.6, 1.1, -4.6], 0.88, 0.94, 1.0, 1.82);
  // WSW warm ochre-calcite vertical strip (models West -X canyon portal arch bezel & cam-latch)
  addStripScrim(2.6, 10.4, [-7.4, 1.6, 1.6], 0.99, 0.94, 0.86, 1.78);
  // NNW crisp vertical strip (models North +Z colonnade left barrel hinges & arch bevels)
  addStripScrim(2.6, 10.8, [-3.5, 1.3, 7.4], 0.99, 0.96, 0.92, 1.92);

  // --- C. Twin Offset Overhead Gallery Light-Bars (Dark Center Baffle Prevents Top-Basalt Washout!) ---
  addStripScrim(2.6, 7.4, [2.8, 7.8, -1.9], 0.99, 0.96, 0.91, 1.28);
  addStripScrim(2.4, 7.0, [-3.0, 7.8, 2.3], 0.94, 0.96, 0.98, 1.12);

  // --- D. Lower Museum Pedestal Bounce Strips (Vital for +16°..+48° Plunge Reflections on Vertical Bezels!) ---
  // East-lower warm bounce bar (directly reflects off East bezel, keystone & sill at el=+48° plunge & +8° front)
  addStripScrim(4.8, 2.8, [5.4, -4.6, 0.0], 0.98, 0.93, 0.85, 1.05);
  addStripScrim(4.6, 2.8, [0.0, -4.6, 5.4], 0.96, 0.93, 0.88, 0.88);
  addStripScrim(4.6, 2.8, [0.0, -4.6, -5.4], 0.95, 0.93, 0.89, 0.92);
  addStripScrim(4.6, 2.8, [-5.4, -4.6, 0.0], 0.96, 0.92, 0.86, 0.86);
  // Subtle nadir gallery floor scrim (illuminates underside -Y compass-rose inlay during -34° soffit views)
  addStripScrim(6.2, 6.2, [0.0, -7.6, 0.0], 0.95, 0.91, 0.85, 0.64);

  // Crisp sigma (0.036) preserves architectural strip definition on burnished brass chamfers without aliasing
  const renderTarget = pmrem.fromScene(envScene, 0.036);
  for (const item of disposables) item.dispose();
  pmrem.dispose();

  return {
    texture: renderTarget.texture,
    dispose: () => {
      renderTarget.dispose();
    },
  };
}

/**
 * Scale-normalized 4-tap tetrahedral 3D FBM micro-normal perturbation in object space.
 * Produces crisp honed stone grain without macro waviness.
 */
const perturbNormal3DFbm = Fn(
  ([baseNorm_in, pos_in, scale_in, strength_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const n = normalize(vec3(baseNorm_in));
    const p = vec3(pos_in);
    const sc = float(scale_in);
    const eps = float(0.16).div(max(float(1.0), sc));

    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);

    const f1 = mineralToothFbm(p.add(k1.mul(eps)), sc);
    const f2 = mineralToothFbm(p.add(k2.mul(eps)), sc);
    const f3 = mineralToothFbm(p.add(k3.mul(eps)), sc);
    const f4 = mineralToothFbm(p.add(k4.mul(eps)), sc);

    const grad = k1.mul(f1).add(k2.mul(f2)).add(k3.mul(f3)).add(k4.mul(f4)).mul(1.5625);
    const tanGrad = grad.sub(n.mul(dot(grad, n)));
    return transformNormalToView(normalize(n.sub(tanGrad.mul(float(strength_in)))));
  }
);

/**
 * Chain-rule-accurate anisotropic 4-tap tetrahedral brushed micro-normal in object space.
 * Preserves directional brushed satin grain ratio across machined brass & oil-rubbed bronze surfaces.
 */
const perturbNormalAniso3DFbm = Fn(
  ([baseNorm_in, pos_in, freqVec_in, strength_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const n = normalize(vec3(baseNorm_in));
    const freq = vec3(freqVec_in);
    const q = vec3(pos_in).mul(freq);
    const eps = float(0.16);

    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);

    const f1 = mineralToothFbm(q.add(k1.mul(eps)), float(1.0));
    const f2 = mineralToothFbm(q.add(k2.mul(eps)), float(1.0));
    const f3 = mineralToothFbm(q.add(k3.mul(eps)), float(1.0));
    const f4 = mineralToothFbm(q.add(k4.mul(eps)), float(1.0));

    // Scale noise-space gradient by normalized frequency ratios so micro-ridges align cleanly with brush axis
    const freqDir = normalize(max(freq, vec3(1.0)));
    const grad = k1
      .mul(f1)
      .add(k2.mul(f2))
      .add(k3.mul(f3))
      .add(k4.mul(f4))
      .mul(1.5625)
      .mul(freqDir);
    const tanGrad = grad.sub(n.mul(dot(grad, n)));
    return transformNormalToView(normalize(n.sub(tanGrad.mul(float(strength_in)))));
  }
);

/**
 * Physically grounded portal-world bounce light kissing each face's inner chamfered satin-brass
 * bezel cheeks, recessed dark-bronze shadow-rabbet lip, sill bar, and obsidian jamb/arch intrados.
 * Uses exact arch-contour aperture-facing occlusion so outer cube facades stay strictly clean (0 bleed).
 */
const computeRecessedPortalSpill = Fn(([p_in, n_in, uTime_in, gain_in]: [TslNode, TslNode, TslNode, TslNode]) => {
  const p = vec3(p_in);
  const n = normalize(vec3(n_in));
  const t = float(uTime_in);

  // Strict MINERAL_PALETTE linear bounce hues calibrated to each interior world's real radiance
  const cNorthBounce = mix(
    vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear),
    vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear),
    float(0.16)
  );

  // East (+X) Lapis Spiral Stairwell: luminous deep royal ultramarine lapis vault glow across arch & jambs
  // transitioning to a warm gilded ochre-amber sconce kiss along the lower threshold sill & spiral inner lip!
  const cEastLapis = vec3(...MINERAL_PALETTE.lapisUltramarine.rInfLinear)
    .mul(2.95)
    .add(vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear).mul(0.45));
  const eastShimmer = float(1.0).add(sin(t.mul(2.2).add(p.y.mul(4.0))).mul(0.05));
  const cEastGoldKiss = mix(
    vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear),
    vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear),
    float(0.24)
  ).mul(1.08);
  // Keep upper arch & vertical jamb cheeks unmistakably royal lapis while warm sconce gold kisses lower sill
  const eastGoldBlend = clamp(
    float(1.0)
      .sub(smoothstep(float(ARCH_SILL_Y + 0.01), float(ARCH_SILL_Y + 0.34), p.y))
      .mul(0.56)
      .add(smoothstep(float(0.1), float(0.44), p.z.negate()).mul(0.14)),
    float(0.04),
    float(0.6)
  );
  const cEastBounce = mix(cEastLapis, cEastGoldKiss, eastGoldBlend).mul(eastShimmer);

  // South (-Z) Moonlit Cistern: cool rippling emerald-celadon water caustic spill + subtle pale candle-ivory upper arch bounce (ZERO orange clash!)
  const flameFlicker = float(1.0).add(sin(t.mul(6.4)).mul(0.05)).add(cos(t.mul(11.3)).mul(0.03));
  const southCausticRipple = sin(p.x.mul(14.0).add(t.mul(2.4))).mul(cos(p.x.mul(9.5).sub(t.mul(1.7)))).mul(0.5).add(0.5);
  const cSouthIvory = mix(
    vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear).mul(0.85),
    vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear).mul(1.15),
    float(0.42)
  ).mul(flameFlicker);
  const cSouthCaustic = mix(
    vec3(...MINERAL_PALETTE.verdigrisMalachite.rInfLinear).mul(1.28),
    vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear).mul(1.22),
    southCausticRipple.mul(0.58)
  );
  const southWaterMask = float(1.0).sub(smoothstep(float(ARCH_SILL_Y + 0.015), float(ARCH_SILL_Y + 0.36), p.y));
  const cSouthBounce = mix(cSouthIvory, cSouthCaustic, southWaterMask.mul(0.72));

  // West (-X) Warm Ochre Desert Slot-Canyon Arch: sunlit burnt-sienna & ochre bounce
  const cWestBounce = mix(
    vec3(...MINERAL_PALETTE.burntSienna.rInfLinear),
    vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear),
    float(0.48)
  ).add(vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear).mul(0.18));

  // Exact arch-contour aperture-facing weight strictly inside each face's window reveal
  const evalFaceWeight = (
    depthCoord: TslNode,
    uCoord: TslNode,
    vCoord: TslNode,
    faceNorm: TslNode,
    faceRight: TslNode,
    faceUp: TslNode
  ) => {
    // Physical inverse-falloff along reveal depth: peak right at portal aperture & rabbet (0.642..0.705),
    // tapering cleanly to 0 before the outer basalt facade plane (CUBE_HALF = 0.76)
    const depthEnter = smoothstep(
      float(APERTURE_PLANE_OFFSET - 0.018),
      float(APERTURE_PLANE_OFFSET + 0.004),
      depthCoord
    );
    const depthFalloff = float(1.0).sub(
      smoothstep(float(APERTURE_PLANE_OFFSET + 0.012), float(CUBE_HALF - 0.004), depthCoord)
    );
    const depthCore = float(1.0).sub(
      smoothstep(float(APERTURE_PLANE_OFFSET + 0.008), float(APERTURE_PLANE_OFFSET + 0.068), depthCoord)
    );
    const inDepth = depthEnter.mul(depthFalloff.mul(0.68).add(depthCore.mul(0.52)));

    // Semicircular arch perimeter containment (full radiance across brass bezel, dark-bronze rabbet & basalt reveal, 0 outside pier!)
    const dvArch = max(float(0.0), vCoord.sub(float(ARCH_SPRING_Y)));
    const radDist = length(vec2(uCoord, dvArch));
    const inArchRing = float(1.0).sub(
      smoothstep(float(ARCH_RADIUS + 0.018), float(ARCH_RADIUS + 0.068), radDist)
    );
    const aboveSill = smoothstep(float(ARCH_SILL_Y - 0.025), float(ARCH_SILL_Y + 0.012), vCoord);

    // True aperture-facing cosine: inner bore walls (1.0) & inner 45° chamfer cheeks (~0.71) catch rich bounce;
    // outer-facing bevels and flat exterior facade (dot(n, faceNorm) > 0.94) get strictly ZERO bleed!
    const invRad = float(1.0).div(max(float(0.05), radDist));
    const toApertureDir = faceRight
      .mul(uCoord.negate().mul(invRad))
      .add(faceUp.mul(dvArch.negate().mul(invRad)));
    const inwardDot = max(float(0.0), dot(n, toApertureDir));
    const sillMask = float(1.0).sub(smoothstep(float(ARCH_SILL_Y + 0.012), float(ARCH_SILL_Y + 0.065), vCoord));
    const sillDot = max(float(0.0), dot(n, faceUp)).mul(sillMask);
    const facingAperture = clamp(max(inwardDot, sillDot), float(0.0), float(1.0));
    // Softly allow inner 45° front-bevel rim to catch grazing portal kiss while suppressing flat outer face
    const notOuterFace = float(1.0).sub(smoothstep(float(0.76), float(0.95), dot(n, faceNorm)));
    const directionalMask = smoothstep(float(0.12), float(0.72), facingAperture).mul(notOuterFace);

    return inDepth.mul(inArchRing).mul(aboveSill).mul(directionalMask);
  };

  const wNorth = evalFaceWeight(p.z, p.x, p.y, vec3(0, 0, 1), vec3(1, 0, 0), vec3(0, 1, 0));
  const wEast = evalFaceWeight(p.x, p.z.negate(), p.y, vec3(1, 0, 0), vec3(0, 0, -1), vec3(0, 1, 0));
  const wSouth = evalFaceWeight(p.z.negate(), p.x.negate(), p.y, vec3(0, 0, -1), vec3(-1, 0, 0), vec3(0, 1, 0));
  const wWest = evalFaceWeight(p.x.negate(), p.z, p.y, vec3(-1, 0, 0), vec3(0, 0, 1), vec3(0, 1, 0));

  return cNorthBounce
    .mul(wNorth.mul(0.96))
    .add(cEastBounce.mul(wEast.mul(1.75)))
    .add(cSouthBounce.mul(wSouth.mul(1.48)))
    .add(cWestBounce.mul(wWest.mul(1.22)))
    .mul(float(gain_in));
});

// ---------------------------------------------------------------------------
// Shared Pure Analytical TSL SDF Helpers (Zero Textures / Zero Derivatives)
// ---------------------------------------------------------------------------

const sdBox3Tsl = Fn(([p_in, b_in]: [TslNode, TslNode]) => {
  const q = abs(vec3(p_in)).sub(vec3(b_in));
  return length(max(q, vec3(0.0))).add(min(max(q.x, max(q.y, q.z)), float(0.0)));
});

const sminTsl = Fn(([a_in, b_in, k_in]: [TslNode, TslNode, TslNode]) => {
  const a = float(a_in);
  const b = float(b_in);
  const k = float(k_in);
  const h = max(k.sub(abs(a.sub(b))), float(0.0)).div(k);
  return min(a, b).sub(h.mul(h).mul(k).mul(0.25));
});

/** Safe atan2 avoiding atan(0, 0) singularity on Apple Silicon / Dawn fast-math. */
const safeAtan2 = Fn(([y_in, x_in]: [TslNode, TslNode]) => {
  const y = float(y_in);
  const x = float(x_in);
  const safeX = x.add(x.lessThan(0.0).select(float(-1e-5), float(1e-5)));
  return atan(y, safeX);
});

/**
 * WGSL-safe descending smoothstep: returns 1 when x <= lo, 0 when x >= hi.
 * Strictly enforces lo < hi because WGSL smoothstep(low, high, x) rejects low >= high.
 */
function invSmoothstep(lo: number, hi: number, x: TslNode) {
  return float(1.0).sub(smoothstep(float(lo), float(hi), x));
}

/**
 * Subtle architectural reveal shadow right at the perimeter lip of the arched window aperture.
 * Weighted by near-threshold proximity in each portal shader so distant sky stays razor-clean.
 */
const computeArchApertureEdgeAo = Fn(([u_in, v_in]: [TslNode, TslNode]) => {
  const u = float(u_in);
  const v = float(v_in);
  const dSide = float(ARCH_HALF_WIDTH).sub(abs(u));
  const dSill = v.sub(float(ARCH_SILL_Y));
  const dv = max(float(0.0), v.sub(float(ARCH_SPRING_Y)));
  const dCrown = float(ARCH_RADIUS).sub(length(vec2(u, dv)));
  const dEdge = min(dSide, min(dSill, dCrown));
  return float(0.80).add(smoothstep(float(0.0), float(0.042), dEdge).mul(0.20));
});

/** Unified mineral-gamut filmic highlight shoulder keeping HDR shafts, skies & lanterns natural without midtone washout or clipping. */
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
 * Projects cube-local fragment position & camera into the chosen cardinal portal's
 * canonical world coordinates (`x = right`, `y = up`, `z = inward depth >= 0`).
 */
function buildPortalLocalRayNodes(faceId: PortalFaceId, uCamLocal: TslNode) {
  const spec = PORTAL_FACES[faceId];
  const fRight = vec3(spec.right[0], spec.right[1], spec.right[2]);
  const fUp = vec3(spec.up[0], spec.up[1], spec.up[2]);
  const fNormal = vec3(spec.normal[0], spec.normal[1], spec.normal[2]);
  const fInward = vec3(spec.inward[0], spec.inward[1], spec.inward[2]);

  const pFrag = vec3(positionLocal);
  const rdCube = normalize(pFrag.sub(uCamLocal));

  const uAper = dot(pFrag, fRight);
  const vAper = dot(pFrag, fUp);
  const wAper = float(APERTURE_PLANE_OFFSET).sub(dot(pFrag, fNormal));

  const ro = vec3(uAper, vAper, wAper).mul(float(PORTAL_WORLD_SCALE));
  const rd = normalize(vec3(dot(rdCube, fRight), dot(rdCube, fUp), dot(rdCube, fInward)));
  const edgeAo = computeArchApertureEdgeAo(uAper, vAper);

  return { ro, rd, uAper, vAper, edgeAo };
}

/**
 * Lightweight 4-tap tetrahedral bump normal in portal-local space (used once at raymarch hit point).
 */
const applyPortalMicroNormal = Fn(
  ([n_in, p_in, scale_in, strength_in]: [TslNode, TslNode, TslNode, TslNode]) => {
    const n = normalize(vec3(n_in));
    const p = vec3(p_in);
    const sc = float(scale_in);
    const eps = float(0.14).div(max(float(1.0), sc));

    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);

    const f1 = mineralToothFbm(p.add(k1.mul(eps)), sc);
    const f2 = mineralToothFbm(p.add(k2.mul(eps)), sc);
    const f3 = mineralToothFbm(p.add(k3.mul(eps)), sc);
    const f4 = mineralToothFbm(p.add(k4.mul(eps)), sc);

    const grad = k1.mul(f1).add(k2.mul(f2)).add(k3.mul(f3)).add(k4.mul(f4)).mul(1.5625);
    const tanGrad = grad.sub(n.mul(dot(grad, n)));
    return normalize(n.sub(tanGrad.mul(float(strength_in))));
  }
);

// ---------------------------------------------------------------------------
// World 0 — North (`+Z`): Polished Veined White Marble & Chisel-Sculpted Bleached Sandstone Colonnade
// ---------------------------------------------------------------------------

/**
 * Exact 1:1 mirror of `evalNorthColonnadeSdfCpu`.
 * Returns `vec4(dTotal, dPolishedMarble, dSculptedSandstone, dFloor)` for crisp material separation.
 */
const northColonnadeParts = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const dFloor = p.y.add(1.76);
  const dThresholdStep = sdBox3Tsl(vec3(p.x, p.y.add(1.77), p.z.sub(0.26)), vec3(1.52, 0.024, 0.17)).sub(0.006);

  // Repeating 16-flute polished white marble columns along x = ±1.76, every 2.70 m along +z
  const colSpacing = float(2.7);
  const colIdx = floor(p.z.sub(1.85).div(colSpacing).add(0.5));
  const colZ = clamp(colIdx.mul(colSpacing).add(1.85), float(1.85), float(20.75));
  const lx = abs(p.x).sub(1.76);
  const lz = p.z.sub(colZ);

  const phi = safeAtan2(lz, lx);
  // 16 crisp concave classical flutes with sharp stone arrises
  const flute = abs(sin(phi.mul(8.0))).mul(0.0135);
  const rad = length(vec2(lx, lz));
  const shaftT = clamp(p.y.sub(0.04).div(1.54), float(-1.0), float(1.0));
  const shaftR = float(0.278).sub(shaftT.mul(0.5).add(0.5).mul(0.024)).sub(flute);
  const dShaftCyl = max(rad.sub(shaftR).mul(0.88), abs(p.y.sub(0.04)).sub(1.52));

  // Refined Attic column base (square plinth + lower torus + scotia waist + upper torus)
  const dPlinth = sdBox3Tsl(vec3(lx, p.y.add(1.62), lz), vec3(0.375, 0.14, 0.375)).sub(0.01);
  const dBaseTorusLow = length(vec2(rad.sub(0.326), p.y.add(1.445))).sub(0.048);
  const dBaseTorusHigh = length(vec2(rad.sub(0.296), p.y.add(1.355))).sub(0.036);

  // Classical chiseled Doric/Ionic capital (astragal necking + flared echinus + stepped abacus)
  const dNeckRing = length(vec2(rad.sub(0.274), p.y.sub(1.505))).sub(0.030);
  const dEchinus = length(vec2(rad.sub(0.328), p.y.sub(1.595))).sub(0.068);
  const dAbacus = sdBox3Tsl(vec3(lx, p.y.sub(1.715), lz), vec3(0.405, 0.082, 0.405)).sub(0.01);
  const dColumn = min(
    dShaftCyl,
    min(
      dPlinth,
      min(dBaseTorusLow, min(dBaseTorusHigh, min(dNeckRing, min(dEchinus, dAbacus))))
    )
  );

  // Side colonnade arcade spandrels with profiled carved archivolt moldings & proud keystones
  const bayIdx = floor(p.z.sub(3.2).div(colSpacing).add(0.5));
  const bayZ = clamp(bayIdx.mul(colSpacing).add(3.2), float(3.2), float(19.4));
  const bLz = p.z.sub(bayZ);
  const dArcadeWall = sdBox3Tsl(vec3(abs(p.x).sub(1.76), p.y.sub(2.12), p.z.sub(11.4)), vec3(0.30, 0.44, 11.4));
  const archBayR = length(vec2(bLz, max(float(0.0), p.y.sub(1.48))));
  const dArcadeCut = archBayR.sub(0.96);
  const dSideArcadeBase = max(dArcadeWall, dArcadeCut.negate());
  const dArchivoltRim = max(
    abs(abs(p.x).sub(1.76)).sub(0.34),
    max(abs(archBayR.sub(0.99)).sub(0.055), float(1.46).sub(p.y))
  ).sub(0.008);
  const dArcadeKeystone = sdBox3Tsl(vec3(abs(p.x).sub(1.76), p.y.sub(2.45), bLz), vec3(0.36, 0.135, 0.12)).sub(0.009);

  // Molded cornice ledge & transverse coffered overhead stone beams with stepped coffer trim
  const dCornice = sdBox3Tsl(vec3(abs(p.x).sub(1.76), p.y.sub(2.58), p.z.sub(11.4)), vec3(0.43, 0.082, 11.55)).sub(0.01);
  const dCrossBeam = sdBox3Tsl(vec3(p.x, p.y.sub(2.34), lz), vec3(1.88, 0.22, 0.24)).sub(0.01);
  const dCofferLip = sdBox3Tsl(vec3(p.x, p.y.sub(2.49), lz), vec3(1.84, 0.055, 0.31)).sub(0.008);

  // Left classical gallery wall with recessed vertical wall niches aligned with bays
  const dLeftWallRaw = p.x.add(4.35);
  const dNicheCut = sdBox3Tsl(vec3(p.x.add(4.35), p.y.sub(0.05), bLz), vec3(0.38, 1.25, 0.72));
  const dLeftWall = max(dLeftWallRaw, dNicheCut.negate());

  // Low sunlit right stone parapet with molded marble coping rail opening to bright Mediterranean sky
  const dRightParapetBody = sdBox3Tsl(vec3(p.x.sub(2.95), p.y.add(1.28), p.z.sub(11.4)), vec3(0.16, 0.48, 11.2)).sub(0.012);
  const dRightParapetCap = sdBox3Tsl(vec3(p.x.sub(2.95), p.y.add(0.78), p.z.sub(11.4)), vec3(0.22, 0.055, 11.24)).sub(0.01);

  // Monumental triumphal arch terminus at z = 22.8 with profiled archivolt
  const dBackSlab = sdBox3Tsl(vec3(p.x, p.y.sub(0.48), p.z.sub(22.8)), vec3(4.3, 3.05, 0.50));
  const backArchR = length(vec2(p.x, max(float(0.0), p.y.sub(0.26))));
  const dArchHole = backArchR.sub(1.38);
  const dBackArchBase = max(dBackSlab, dArchHole.negate());
  const dBackArchivolt = max(
    abs(p.z.sub(22.34)).sub(0.14),
    max(abs(backArchR.sub(1.44)).sub(0.09), float(0.24).sub(p.y))
  ).sub(0.01);

  // Inviting sunlit terrace steps & freestanding classical rotunda pavilion visible THROUGH the triumphal arch
  const dTerraceStep1 = sdBox3Tsl(vec3(p.x, p.y.add(1.56), p.z.sub(26.2)), vec3(5.5, 0.20, 2.2));
  const dTerraceStep2 = sdBox3Tsl(vec3(p.x, p.y.add(1.32), p.z.sub(28.4)), vec3(5.5, 0.20, 2.0));
  const dRotundaDome = length(vec3(p.x, p.y.sub(0.68), p.z.sub(30.2))).sub(1.05);
  const dRotundaDrum = max(length(vec2(p.x, p.z.sub(30.2))).sub(0.96), abs(p.y.add(0.16)).sub(0.88));
  const dVista = min(dTerraceStep1, min(dTerraceStep2, min(dRotundaDome, dRotundaDrum)));

  const dMarble = min(dColumn, min(dThresholdStep, min(dRightParapetCap, min(dArchivoltRim, dBackArchivolt))));
  const dSandstone = min(
    dSideArcadeBase,
    min(
      dArcadeKeystone,
      min(
        dCornice,
        min(dCrossBeam, min(dCofferLip, min(dLeftWall, min(dRightParapetBody, min(dBackArchBase, dVista)))))
      )
    )
  );
  const dTotal = min(dFloor, min(dMarble, dSandstone));

  return vec4(dTotal, dMarble, dSandstone, dFloor);
});

const northColonnadeSdf = Fn(([p_in]: [TslNode]) => {
  return northColonnadeParts(p_in).x;
});

const northColonnadeNormal = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const e = float(0.0030);
  const k1 = vec3(1.0, -1.0, -1.0);
  const k2 = vec3(-1.0, -1.0, 1.0);
  const k3 = vec3(-1.0, 1.0, -1.0);
  const k4 = vec3(1.0, 1.0, 1.0);
  return normalize(
    k1
      .mul(northColonnadeSdf(p.add(k1.mul(e))))
      .add(k2.mul(northColonnadeSdf(p.add(k2.mul(e)))))
      .add(k3.mul(northColonnadeSdf(p.add(k3.mul(e)))))
      .add(k4.mul(northColonnadeSdf(p.add(k4.mul(e)))))
  );
});

// ---------------------------------------------------------------------------
// World 1 — East (`+X`): Delegated to `./eastStairwell.ts`
// World 2 — South (`-Z`): Delegated to `./southCistern.ts`
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// World 3 — West (`-X`): Stratified Rose-Sandstone Canyon, Natural Bridge & Rock-Hewn Desert Sun-Sanctuary
// ---------------------------------------------------------------------------

/**
 * Exact 1:1 mirror of `evalWestCanyonSdfCpu`.
 * Returns `vec4(dTotal, dSandFloor, dTempleAndCauseway, dMesas)` for crisp material discrimination.
 */
const westCanyonParts = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const depthRamp = smoothstep(float(0.0), float(2.0), p.z);

  // Wind-rippled desert sand floor strictly below portal sill at z = 0
  const floorH = float(-1.78).add(
    depthRamp.mul(
      sin(p.z.mul(0.34)).mul(0.075).add(cos(p.x.mul(0.78).sub(p.z.mul(0.18))).mul(0.045))
    )
  );
  const dFloor = p.y.sub(floorH).mul(0.94);

  // Carved rose-sandstone stepped processional causeway flagstones leading straight toward the sunlit desert temple
  const dCauseway = sdBox3Tsl(vec3(p.x, p.y.add(1.72), p.z.sub(6.0)), vec3(0.76, 0.068, 5.5)).sub(0.014);

  // Crisp stratified tabular rose-sandstone canyon walls (horizontal stepped sedimentary shelves)
  const centerLineX = depthRamp.mul(sin(p.z.mul(0.22).sub(0.25)).mul(0.28));
  const relX = p.x.sub(centerLineX);
  const strataShelf = sin(p.y.mul(4.2).add(sin(p.z.mul(0.35)).mul(0.22)))
    .mul(0.048)
    .add(sin(p.y.mul(8.4)).mul(0.018));
  const sweepWave = depthRamp.mul(
    cos(p.z.mul(0.26)).mul(0.22).add(sin(p.y.mul(0.62).add(p.z.mul(0.18))).mul(0.14))
  );

  // Crisp sculpted canyon-wall buttresses at z = 2.86 / 3.22 framing 45° corners cleanly
  const sideR = smoothstep(float(-0.2), float(0.6), relX);
  const sideL = smoothstep(float(-0.2), float(0.6), relX.negate());
  const zR = p.z.sub(3.22).div(1.12);
  const zL = p.z.sub(2.86).div(1.08);
  const finPinch = sideR
    .mul(0.44)
    .mul(exp(zR.mul(zR).negate()))
    .mul(float(0.82).add(sin(p.y.mul(1.4).add(0.4)).mul(0.18)))
    .add(
      sideL
        .mul(0.42)
        .mul(exp(zL.mul(zL).negate()))
        .mul(float(0.82).add(cos(p.y.mul(1.4).sub(0.3)).mul(0.18)))
    );
  const mouthOpen = exp(max(float(0.0), p.z).mul(-0.52)).mul(0.72);
  const rimT = max(float(0.0), p.y.sub(1.30));
  const skyFlare = rimT.mul(0.56).add(rimT.mul(rimT).mul(0.26));
  const basinOpen = smoothstep(float(7.4), float(12.6), p.z).mul(3.45);
  const canyonHalfW = float(1.74)
    .add(mouthOpen)
    .add(sweepWave)
    .add(strataShelf)
    .add(skyFlare)
    .add(basinOpen)
    .sub(finPinch);
  const dWalls = canyonHalfW.sub(abs(relX)).mul(0.80);

  // High sculpted natural sandstone bridge spanning cleanly over the canyon at z = 5.85 (soffit at y ~ +0.44)
  const ax = p.x.sub(0.04);
  const az = p.z.sub(5.85);
  const archCrownY = float(0.86).sub(ax.mul(ax).mul(0.22)).add(sin(ax.mul(2.2)).mul(0.025));
  const archHalfThickY = float(0.16).add(cos(ax.mul(1.4)).mul(0.045));
  const archHalfThickZ = float(0.24).add(cos(ax.mul(1.2)).mul(0.04));
  const dArchCore = sdBox3Tsl(
    vec3(ax, p.y.sub(archCrownY), az),
    vec3(3.65, archHalfThickY, archHalfThickZ)
  ).sub(0.26);
  const dArch = dArchCore.mul(0.84);

  // Monumental Sunlit Rock-Hewn Desert Sun-Sanctuary Facade framed squarely beneath the natural bridge (z = 11.4..14.6)
  const dStair1 = sdBox3Tsl(vec3(p.x, p.y.add(1.62), p.z.sub(11.6)), vec3(1.55, 0.16, 0.95)).sub(0.015);
  const dStair2 = sdBox3Tsl(vec3(p.x, p.y.add(1.38), p.z.sub(12.3)), vec3(1.28, 0.16, 0.72)).sub(0.015);
  const dStair3 = sdBox3Tsl(vec3(p.x, p.y.add(1.14), p.z.sub(12.9)), vec3(1.02, 0.16, 0.52)).sub(0.015);
  const dSanctuaryStairs = min(dStair1, min(dStair2, dStair3));

  // Twin chiseled rose-sandstone temple pylon towers + overhanging cavetto cornice + carved dark sanctuary portal
  const pyTowerX = abs(p.x).sub(1.32);
  const dPylons = sdBox3Tsl(vec3(pyTowerX, p.y.add(0.02), p.z.sub(14.0)), vec3(0.68, 1.78, 0.68)).sub(0.04);
  const dLintelMain = sdBox3Tsl(vec3(p.x, p.y.sub(0.98), p.z.sub(13.95)), vec3(2.08, 0.24, 0.74)).sub(0.03);
  const dCorniceTop = sdBox3Tsl(vec3(p.x, p.y.sub(1.34), p.z.sub(13.86)), vec3(2.24, 0.14, 0.86)).sub(0.025);
  const dTempleBack = sdBox3Tsl(vec3(p.x, p.y.add(0.05), p.z.sub(14.62)), vec3(1.45, 1.72, 0.42)).sub(0.02);
  const dPortalCut = sdBox3Tsl(vec3(p.x, p.y.add(0.42), p.z.sub(14.22)), vec3(0.64, 1.12, 0.56));
  const dTempleWall = max(dTempleBack, dPortalCut.negate());
  const dStele = sdBox3Tsl(vec3(p.x, p.y.sub(1.88), p.z.sub(14.1)), vec3(0.34, 0.46, 0.34)).sub(0.03);
  const dTemple = min(
    dSanctuaryStairs,
    min(dPylons, min(dLintelMain, min(dCorniceTop, min(dTempleWall, dStele))))
  );

  // Crisp flat-topped Monument-Valley stratified red-rock mesas framing the sunset horizon beyond the sanctuary
  const butteLeft = sdBox3Tsl(vec3(p.x.add(3.85), p.y.sub(0.35), p.z.sub(18.2)), vec3(1.55, 2.35, 1.55)).sub(0.14);
  const butteRight = sdBox3Tsl(vec3(p.x.sub(4.15), p.y.sub(0.55), p.z.sub(19.6)), vec3(1.65, 2.65, 1.65)).sub(0.14);
  const dMesaBack = sdBox3Tsl(vec3(p.x, p.y.sub(0.45), p.z.sub(23.6)), vec3(12.0, 2.45, 1.6)).sub(0.18);
  const dMesas = min(dMesaBack, min(butteLeft, butteRight));

  const dRock = sminTsl(dWalls, dArch, float(0.08));
  const dTempleAndCauseway = min(dCauseway, dTemple);
  const dTotal = min(dFloor, min(dRock, min(dTempleAndCauseway, dMesas)));

  return vec4(dTotal, dFloor, dTempleAndCauseway, dMesas);
});

const westCanyonSdf = Fn(([p_in]: [TslNode]) => {
  return westCanyonParts(p_in).x;
});

const westCanyonNormal = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const e = float(0.0038);
  const k1 = vec3(1.0, -1.0, -1.0);
  const k2 = vec3(-1.0, -1.0, 1.0);
  const k3 = vec3(-1.0, 1.0, -1.0);
  const k4 = vec3(1.0, 1.0, 1.0);
  return normalize(
    k1
      .mul(westCanyonSdf(p.add(k1.mul(e))))
      .add(k2.mul(westCanyonSdf(p.add(k2.mul(e)))))
      .add(k3.mul(westCanyonSdf(p.add(k3.mul(e)))))
      .add(k4.mul(westCanyonSdf(p.add(k4.mul(e)))))
  );
});

// ---------------------------------------------------------------------------
// Public Material Factory
// ---------------------------------------------------------------------------

export function createPortalMaterials(): PortalMaterials {
  const uCamLocal = uniform(new THREE.Vector3(2.45, 1.12, 2.72));
  const uTime = uniform(0);

  const uHoverWeights = {
    north: uniform(0),
    east: uniform(0),
    south: uniform(0),
    west: uniform(0),
  };

  const uPointerLocal = {
    north: uniform(new THREE.Vector3(0, 0, 0)),
    east: uniform(new THREE.Vector3(0, 0, 0)),
    south: uniform(new THREE.Vector3(0, 0, 0)),
    west: uniform(new THREE.Vector3(0, 0, 0)),
  };

  // Canonical Mineral Pigment Linear RGB Constants (strictly zero digital neons)
  const cBoneCalcite = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear);
  const cWarmKaolin = vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear);
  const cYellowOchre = vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear);
  const cRawUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear);
  const cBurntSienna = vec3(...MINERAL_PALETTE.burntSienna.rInfLinear);
  const cHematiteRust = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear);
  const cCinnabar = vec3(...MINERAL_PALETTE.cinnabarVermilion.rInfLinear);
  const cRealgarAmber = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear);
  const cCeladon = vec3(...MINERAL_PALETTE.celadonGlauconite.rInfLinear);
  const cAzurite = vec3(...MINERAL_PALETTE.azuritePrussian.rInfLinear);
  const cLapis = vec3(...MINERAL_PALETTE.lapisUltramarine.rInfLinear);
  const cSporeSulfur = vec3(...MINERAL_PALETTE.sporeSulfur.rInfLinear);

  // ---------------------------------------------------------------------------
  // 1. Honed Dark Volcanic Basalt / Obsidian Exterior Stone
  //    (Deep Honed Body + Monotonic Broken Calcite Hairlines + Crystal Glints + Crisp Chamfer Catch)
  // ---------------------------------------------------------------------------
  const matteBasalt = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.04,
    roughness: 0.42,
    clearcoat: 0.22,
    clearcoatRoughness: 0.24,
    ior: 1.54,
    envMapIntensity: 0.68,
  });
  {
    const veinWarp = mineralToothFbm(positionLocal.add(vec3(6.2, 2.8, 4.5)), float(2.2));
    const fineGrain = mineralToothFbm(positionLocal, float(62.0));
    const crystalFleck = mineralToothFbm(positionLocal.add(vec3(3.1, 5.7, 2.4)), float(185.0));
    const veinGateField = mineralToothFbm(positionLocal.add(vec3(11.4, 4.2, 7.9)), float(2.9));

    // Strictly monotonic low-frequency tectonic warp (|warpGrad| < 0.42 * |k|) so broken calcite
    // hairline veins NEVER fold back into pale closed topographic contour rings or amoeba blotches!
    const veinGateA = smoothstep(float(0.5), float(0.84), veinGateField);
    const veinGateB = smoothstep(float(0.58), float(0.88), float(1.0).sub(veinGateField));

    const veinPhaseA = positionLocal.x
      .mul(3.6)
      .add(positionLocal.y.mul(5.2))
      .sub(positionLocal.z.mul(3.1))
      .add(veinWarp.mul(1.38))
      .add(fineGrain.mul(0.025));
    const veinPhaseB = positionLocal.x
      .mul(-2.9)
      .add(positionLocal.y.mul(3.8))
      .add(positionLocal.z.mul(4.5))
      .sub(veinWarp.mul(1.18))
      .add(fineGrain.mul(0.02));

    const sinA = abs(sin(veinPhaseA));
    const sinB = abs(sin(veinPhaseB));
    const hairlineA = exp(sinA.mul(sinA).mul(-175.0)).mul(veinGateA);
    const hairlineB = exp(sinB.mul(sinB).mul(-240.0)).mul(veinGateB);
    const veinMask = clamp(hairlineA.mul(0.78).add(hairlineB.mul(0.48)), float(0.0), float(1.0));

    // Crisp 45° chamfer specular edge catch where block bevel normals tilt off cardinal cube axes
    const nAbs = abs(normalize(normalLocal));
    const maxAxis = max(nAbs.x, max(nAbs.y, nAbs.z));
    const chamferPolish = smoothstep(float(0.045), float(0.32), float(1.0).sub(maxAxis));

    // Organic ashlar-seam contact darkening localized strictly to actual physical block joints
    // (corner pier courses at y = -0.514 + k*0.260 & cornice/plinth reveal collars at |y| = 0.642)
    const inPierCorner = smoothstep(float(0.415), float(0.455), abs(positionLocal.x))
      .mul(smoothstep(float(0.415), float(0.455), abs(positionLocal.z)))
      .mul(smoothstep(float(-0.54), float(-0.5), positionLocal.y))
      .mul(float(1.0).sub(smoothstep(float(0.51), float(0.55), positionLocal.y)));
    // Positive shift (+4.5) prevents Metal fast-math negative fract() sign traps
    const courseCoord = positionLocal.y.sub(float(-0.514)).div(float(0.26));
    const pierJointDist = abs(fract(courseCoord.add(4.5)).sub(0.5)).mul(float(0.26));
    const pierSeam = float(1.0)
      .sub(smoothstep(float(0.004), float(0.022), pierJointDist))
      .mul(inPierCorner);
    const capSeam = float(1.0).sub(
      smoothstep(float(0.005), float(0.026), abs(abs(positionLocal.y).sub(float(0.642))))
    );
    const seamAo = clamp(
      max(pierSeam, capSeam.mul(0.85)).mul(fineGrain.mul(0.45).add(0.55)),
      float(0.0),
      float(1.0)
    );

    // Rich dark honed volcanic obsidian-basalt base (stays deep charcoal-slate, never chalky grey)
    const obsidianDeep = mix(vec3(0.011, 0.013, 0.017), cAzurite.mul(0.09), float(0.16));
    const obsidianHoned = mix(
      vec3(0.024, 0.028, 0.034),
      mix(cCeladon.mul(0.1), cRawUmber.mul(0.12), float(0.45)),
      float(0.14)
    );
    const micaGlint = smoothstep(float(0.81), float(0.95), crystalFleck).mul(0.032);

    const stoneTone = mix(
      obsidianDeep,
      obsidianHoned,
      smoothstep(float(0.22), float(0.8), veinWarp.mul(0.52).add(fineGrain.mul(0.48)))
    )
      .mul(float(1.0).sub(seamAo.mul(0.48)))
      .add(vec3(0.016, 0.018, 0.022).mul(chamferPolish));

    const veinCol = mix(cWarmKaolin.mul(0.34), cBoneCalcite.mul(0.5), chamferPolish.mul(0.35).add(0.35));
    matteBasalt.colorNode = mix(stoneTone, veinCol, veinMask.mul(0.38)).add(cBoneCalcite.mul(micaGlint));
    matteBasalt.normalNode = perturbNormal3DFbm(
      normalLocal,
      positionLocal,
      float(92.0),
      mix(float(0.022), float(0.0055), chamferPolish)
    );
    matteBasalt.roughnessNode = clamp(
      float(0.43)
        .add(fineGrain.sub(0.5).mul(0.1))
        .sub(chamferPolish.mul(0.25))
        .sub(micaGlint.mul(4.0))
        .add(seamAo.mul(0.16))
        .add(veinMask.mul(0.05)),
      0.14,
      0.56
    );
    matteBasalt.clearcoatRoughnessNode = clamp(
      float(0.25)
        .sub(chamferPolish.mul(0.185))
        .add(seamAo.mul(0.09))
        .add(fineGrain.sub(0.5).mul(0.035)),
      0.055,
      0.34
    );
    // Seamless portal bounce kissing the recessed basalt arch spandrel intrados & stone sill lip
    matteBasalt.emissiveNode = computeRecessedPortalSpill(positionLocal, normalLocal, uTime, float(0.165));
  }

  // ---------------------------------------------------------------------------
  // 2. Mirror-Honed Dark Obsidian Accent Reveals (Recessed Jambs + Compass Bed + Portal Spill)
  // ---------------------------------------------------------------------------
  const basaltAccent = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.06,
    roughness: 0.28,
    clearcoat: 0.34,
    clearcoatRoughness: 0.14,
    ior: 1.56,
    envMapIntensity: 0.82,
  });
  {
    const grain = mineralToothFbm(positionLocal, float(94.0));
    const crystalFleck = mineralToothFbm(positionLocal.add(vec3(5.3, 2.9, 7.1)), float(190.0));
    const veinWarp = mineralToothFbm(positionLocal.add(vec3(2.4, 7.1, 3.8)), float(2.2));
    const veinGate = smoothstep(
      float(0.54),
      float(0.86),
      mineralToothFbm(positionLocal.add(vec3(9.6, 3.1, 6.4)), float(2.9))
    );
    const veinSin = abs(
      sin(positionLocal.x.mul(3.8).add(positionLocal.z.mul(4.2)).sub(positionLocal.y.mul(2.4)).add(veinWarp.mul(1.3)))
    );
    const vein = exp(veinSin.mul(veinSin).mul(-210.0)).mul(veinGate);

    const nAbs = abs(normalize(normalLocal));
    const chamferPolish = smoothstep(float(0.05), float(0.32), float(1.0).sub(max(nAbs.x, max(nAbs.y, nAbs.z))));
    const micaGlint = smoothstep(float(0.83), float(0.96), crystalFleck).mul(0.024);

    const darkObsidian = mix(
      vec3(0.009, 0.011, 0.015),
      vec3(0.02, 0.024, 0.03),
      smoothstep(float(0.24), float(0.78), grain)
    ).add(vec3(0.013, 0.015, 0.019).mul(chamferPolish));

    basaltAccent.colorNode = mix(darkObsidian, cWarmKaolin.mul(0.32), vein.mul(0.26)).add(cBoneCalcite.mul(micaGlint));
    basaltAccent.normalNode = perturbNormal3DFbm(
      normalLocal,
      positionLocal,
      float(104.0),
      mix(float(0.013), float(0.004), chamferPolish)
    );
    basaltAccent.roughnessNode = clamp(
      float(0.29).add(grain.sub(0.5).mul(0.07)).sub(chamferPolish.mul(0.13)).sub(micaGlint.mul(3.2)),
      0.13,
      0.38
    );
    basaltAccent.clearcoatRoughnessNode = clamp(float(0.15).sub(chamferPolish.mul(0.09)), 0.05, 0.22);
    // Physically-grounded portal-world bounce light kissing the honed recessed stone window cheeks
    basaltAccent.emissiveNode = computeRecessedPortalSpill(positionLocal, normalLocal, uTime, float(0.21));
  }

  // ---------------------------------------------------------------------------
  // 3. Horological Machined Satin-Brass & Hand-Burnished Champagne-Gold Chamfers
  //    (Directional Brushed Grain + Gleaming Bevel Highlights + Restrained Warm Antique Seam Pockets)
  // ---------------------------------------------------------------------------
  const satinBrass = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.96,
    roughness: 0.21,
    clearcoat: 0.08,
    clearcoatRoughness: 0.2,
    envMapIntensity: 1.24,
  });
  {
    const nAbs = abs(normalize(normalLocal));
    const maxAxis = max(nAbs.x, max(nAbs.y, nAbs.z));
    // Proud 45° chamfers, semicircular arch moldings, barrel hinges & compass rings
    const bevelEdge = smoothstep(float(0.035), float(0.3), float(1.0).sub(maxAxis));

    // High-anisotropy horological satin-brushed grain (~18:1 streak ratio across flat plates & dials,
    // eliminating mid-frequency dappled mottling while preserving silky directional machined sheen)
    const isHorizontalCap = smoothstep(float(0.55), float(0.86), nAbs.y);
    const brushVert = mineralToothFbm(
      vec3(positionLocal.x.mul(520.0), positionLocal.y.mul(26.0), positionLocal.z.mul(520.0)),
      float(1.0)
    );
    const brushHoriz = mineralToothFbm(
      vec3(positionLocal.x.mul(460.0), positionLocal.y.mul(460.0), positionLocal.z.mul(28.0)),
      float(1.0)
    );
    const fineBrush = mix(brushVert, brushHoriz, isHorizontalCap);
    const microSatin = mineralToothFbm(positionLocal.add(vec3(4.3, 2.1, 6.7)), float(380.0));
    const patinaField = mineralToothFbm(positionLocal.add(vec3(9.1, 3.7, 2.3)), float(14.0));

    // Restrained warm antique-bronze oxidation tucked tightly into outer corner & cap seam pockets
    // (zero blotchy mottling across flat hinge leaves, escutcheons, or corner clasp plates!)
    const nearCornerSeam = smoothstep(float(0.725), float(0.772), abs(positionLocal.x)).mul(
      smoothstep(float(0.725), float(0.772), abs(positionLocal.z))
    );
    const nearTopOrBotCap = smoothstep(float(0.742), float(0.774), abs(positionLocal.y));
    const seamPocket = max(nearCornerSeam, nearTopOrBotCap.mul(0.4)).mul(
      float(1.0).sub(bevelEdge.mul(0.92))
    );
    const oxidationMask = smoothstep(float(0.52), float(0.9), patinaField).mul(seamPocket).mul(0.22);

    // Narrow, cohesive horological satin-brass metallic F0 (~50% tighter contrast across flat brushed plates,
    // keeping proud burnished champagne-gold chamfers & oil-rubbed dark-bronze hardware contrast unchanged)
    const satinBrassLow = mix(cYellowOchre.mul(0.75), cRawUmber.mul(0.92), float(0.11));
    const satinBrassHigh = mix(
      mix(cYellowOchre.mul(0.87), cSporeSulfur.mul(0.76), float(0.16)),
      cBoneCalcite.mul(0.84),
      float(0.15)
    );
    const burnishedChampagne = mix(cYellowOchre.mul(1.02), cBoneCalcite.mul(0.94), float(0.38));
    const antiqueBronzePocket = mix(cRawUmber.mul(0.45), cYellowOchre.mul(0.38), float(0.4));

    const brushMix = smoothstep(float(0.26), float(0.74), fineBrush.mul(0.84).add(microSatin.mul(0.16)));
    const brushedSurface = mix(satinBrassLow, satinBrassHigh, brushMix);
    const withBurnish = mix(brushedSurface, burnishedChampagne, bevelEdge.mul(0.76));

    const brushFreq = mix(vec3(520.0, 26.0, 520.0), vec3(460.0, 460.0, 28.0), isHorizontalCap);
    satinBrass.colorNode = mix(withBurnish, antiqueBronzePocket, oxidationMask);
    satinBrass.metalnessNode = mix(float(0.96), float(0.84), oxidationMask);
    satinBrass.normalNode = perturbNormalAniso3DFbm(
      normalLocal,
      positionLocal,
      brushFreq,
      mix(float(0.0042), float(0.0014), bevelEdge)
    );
    satinBrass.roughnessNode = clamp(
      float(0.225)
        .add(fineBrush.sub(0.5).mul(0.036))
        .sub(bevelEdge.mul(0.105))
        .add(oxidationMask.mul(0.14)),
      0.105,
      0.36
    );
    // Rich physically-grounded portal bounce kissing inner brass bezel cheeks & threshold sill bar
    satinBrass.emissiveNode = computeRecessedPortalSpill(positionLocal, normalLocal, uTime, float(0.22));
  }

  // ---------------------------------------------------------------------------
  // 4. Oil-Rubbed Architectural Bronze Hardware
  //    (Stepped Inner Bezel Rabbets, Alternating Barrel Hinge Knuckles, Latch Bolts & Slotted Screws)
  // ---------------------------------------------------------------------------
  const darkBrassFastener = new THREE.MeshPhysicalNodeMaterial({
    metalness: 0.92,
    roughness: 0.24,
    clearcoat: 0.1,
    clearcoatRoughness: 0.18,
    envMapIntensity: 1.32,
  });
  {
    const nAbs = abs(normalize(normalLocal));
    const maxAxis = max(nAbs.x, max(nAbs.y, nAbs.z));
    // Gleaming hand-rubbed bronze chamfer wear on rabbet edges, hinge knuckle bevels & screw crowns
    const crownWear = smoothstep(float(0.045), float(0.34), float(1.0).sub(maxAxis));

    const fineGrain = mineralToothFbm(
      vec3(positionLocal.x.mul(145.0), positionLocal.y.mul(52.0), positionLocal.z.mul(145.0)),
      float(1.0)
    );
    const microTooth = mineralToothFbm(positionLocal.add(vec3(7.2, 1.9, 5.4)), float(150.0));

    // Deep sculptural oil-rubbed architectural bronze (unmistakable value contrast vs satinBrass, zero green spots)
    const oilBronzeDeep = mix(cRawUmber.mul(0.2), cHematiteRust.mul(0.14), float(0.22));
    const oilBronzeMid = mix(cRawUmber.mul(0.4), cBurntSienna.mul(0.28), float(0.25));
    const burnishedCrown = mix(cYellowOchre.mul(0.92), cBoneCalcite.mul(0.84), float(0.24));

    const bronzeBody = mix(
      oilBronzeDeep,
      oilBronzeMid,
      smoothstep(float(0.24), float(0.78), fineGrain.mul(0.55).add(microTooth.mul(0.45)))
    );

    darkBrassFastener.colorNode = mix(bronzeBody, burnishedCrown, crownWear.mul(0.68));
    darkBrassFastener.metalnessNode = mix(float(0.9), float(0.96), crownWear);
    darkBrassFastener.normalNode = perturbNormalAniso3DFbm(
      normalLocal,
      positionLocal,
      vec3(145.0, 52.0, 145.0),
      mix(float(0.006), float(0.002), crownWear)
    );
    darkBrassFastener.roughnessNode = clamp(
      float(0.26).sub(crownWear.mul(0.13)).add(fineGrain.sub(0.5).mul(0.045)),
      0.115,
      0.34
    );
    // Stepped inner dark-bronze bezel rabbet catches crisp colored bounce from each adjacent portal world
    darkBrassFastener.emissiveNode = computeRecessedPortalSpill(positionLocal, normalLocal, uTime, float(0.26));
  }

  // ===========================================================================
  // PORTAL WORLD 0 — NORTH (+Z): POLISHED WHITE MARBLE & CHISEL-SCULPTED BLEACHED SANDSTONE COLONNADE
  // ===========================================================================
  const portalNorth = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
  portalNorth.colorNode = Fn(() => {
    const { ro, rd, edgeAo } = buildPortalLocalRayNodes('north', uCamLocal);
    const hoverW = uHoverWeights.north;
    const ptr = uPointerLocal.north;

    // Crisp bright Mediterranean morning sun slanting cleanly from upper-right across the arcade
    const sunShiftX = ptr.x.mul(hoverW).mul(0.24).add(sin(uTime.mul(0.24)).mul(0.025));
    const sunShiftY = ptr.y.mul(hoverW).mul(0.12);
    const sunDir = normalize(vec3(float(0.68).add(sunShiftX), float(0.64).add(sunShiftY), float(-0.30)));

    // Analytical floor plane guard prevents grazing-ray step exhaustion across deep inlaid colonnade floor
    const floorY = float(-1.76);
    const tFloorRaw = floorY.sub(ro.y).div(rd.y.lessThan(-1e-4).select(rd.y, float(-1.0)));
    const hitsFloorPlane = rd.y
      .lessThan(-1e-4)
      .and(tFloorRaw.greaterThan(0.01))
      .and(tFloorRaw.lessThan(34.0));
    const tFloor = hitsFloorPlane.select(tFloorRaw, float(100.0));

    const t = float(0.02).toVar();
    const hit = float(0.0).toVar();
    const maxDist = min(float(34.0), tFloor.add(0.02));

    Loop(80, () => {
      const p = ro.add(rd.mul(t));
      const d = northColonnadeSdf(p);
      const hitEps = max(float(0.004), t.mul(0.0011));
      If(d.lessThan(hitEps), () => {
        hit.assign(1.0);
        Break();
      });
      t.addAssign(max(hitEps, d.mul(0.88)));
      If(t.greaterThan(maxDist), () => {
        Break();
      });
    });

    If(hit.lessThan(0.5).and(hitsFloorPlane).and(t.greaterThan(tFloor.sub(0.35))), () => {
      t.assign(tFloor);
      hit.assign(1.0);
    });

    // Crisp Mediterranean morning sky: radiant ivory-white horizon rising to airy cerulean zenith
    const evalNorthSky = (dir: TslNode) => {
      const skyElev = clamp(dir.y.mul(1.25).add(0.18), 0.0, 1.0);
      const sunAlign = max(float(0.0), dot(dir, sunDir));
      const paleCerulean = mix(cBoneCalcite.mul(0.86), cAzurite.mul(2.28), float(0.54));
      const horizonBright = mix(cBoneCalcite.mul(1.20), cWarmKaolin.mul(1.04), float(0.12));
      return mix(horizonBright, paleCerulean, pow(skyElev, 0.72))
        .add(cBoneCalcite.mul(pow(sunAlign, 12.0).mul(0.75)));
    };

    const paleCerulean = mix(cBoneCalcite.mul(0.86), cAzurite.mul(2.28), float(0.54));
    const horizonBright = mix(cBoneCalcite.mul(1.20), cWarmKaolin.mul(1.04), float(0.12));
    const finalCol = evalNorthSky(rd).toVar();

    If(hit.greaterThan(0.5), () => {
      const pHit = ro.add(rd.mul(t));
      const nGeom = northColonnadeNormal(pHit);
      const parts = northColonnadeParts(pHit);

      const grain = mineralToothFbm(pHit, float(3.4));
      const finePore = mineralToothFbm(pHit.add(vec3(4.1, 7.3, 2.2)), float(14.0));

      const isFloor = invSmoothstep(-1.752, -1.70, pHit.y).mul(
        smoothstep(float(0.72), float(0.95), nGeom.y)
      );
      const isPolishedMarbleElem = invSmoothstep(0.010, 0.026, parts.y)
        .mul(parts.y.lessThan(parts.z.add(0.006)).select(float(1.0), float(0.0)))
        .mul(float(1.0).sub(isFloor));

      // 1. Mirror-Polished Veined White Carrara Marble (columns, capitals, archivolts, threshold & inlaid floor)
      const marbleWarp = mineralToothFbm(pHit.mul(1.15).add(vec3(2.3, 5.1, 1.7)), float(2.2));
      const veinFieldA = sin(
        pHit.x.mul(3.6).add(pHit.y.mul(2.5)).add(pHit.z.mul(1.8)).add(marbleWarp.mul(5.2))
      );
      const veinFieldB = sin(
        pHit.z.mul(4.2).sub(pHit.y.mul(3.1)).add(pHit.x.mul(2.2)).add(grain.mul(4.0))
      );
      const carraraVein = clamp(
        pow(max(float(0.0), float(1.0).sub(abs(veinFieldA))), 12.0).mul(0.85)
          .add(pow(max(float(0.0), float(1.0).sub(abs(veinFieldB))), 18.0).mul(0.55)),
        float(0.0),
        float(1.0)
      );
      const goldWhisperVein = pow(max(float(0.0), float(1.0).sub(abs(veinFieldB))), 26.0);
      const coolVeinCol = mix(cAzurite.mul(0.58), cRawUmber.mul(0.52), float(0.46));
      const carraraBase = mix(cBoneCalcite.mul(1.10), cWarmKaolin.mul(1.02), grain.mul(0.22));
      const veinedCarrara = mix(
        mix(carraraBase, coolVeinCol, carraraVein.mul(0.32)),
        cYellowOchre.mul(0.98),
        goldWhisperVein.mul(0.18)
      );

      // Inlaid Mirror-Polished Carrara Marble Courtyard Floor (wide veined slabs + dark runner + gold-ochre diamond cabochons)
      const absX = abs(pHit.x);
      const borderBand = smoothstep(float(1.10), float(1.14), absX).mul(
        invSmoothstep(1.24, 1.28, absX)
      );
      const tileScale = float(0.74);
      const uT = fract(pHit.x.mul(tileScale).add(1024.0));
      const vT = fract(pHit.z.mul(tileScale).add(1024.0));
      const tileU = floor(pHit.x.mul(tileScale).add(1024.0));
      const tileV = floor(pHit.z.mul(tileScale).add(1024.0));
      const checker = fract(tileU.add(tileV).mul(0.5).add(1024.0)).mul(2.0);
      const fU = abs(uT.sub(0.5));
      const fV = abs(vT.sub(0.5));
      const grout = smoothstep(float(0.474), float(0.496), max(fU, fV));
      const cornerDist = length(vec2(float(0.5).sub(fU), float(0.5).sub(fV)));
      const diamondInlay = invSmoothstep(0.085, 0.115, cornerDist);

      const ivoryTile = mix(veinedCarrara.mul(0.94), cWarmKaolin.mul(0.98), float(0.28));
      const slabBase = mix(veinedCarrara, ivoryTile, smoothstep(float(0.3), float(0.7), checker));
      const withDiamond = mix(slabBase, cYellowOchre.mul(0.92), diamondInlay.mul(0.84));
      const withRunner = mix(withDiamond, mix(cAzurite.mul(0.26), cRawUmber.mul(0.24), float(0.52)), borderBand.mul(0.88));
      const floorAlbedo = mix(withRunner, cRawUmber.mul(0.24), grout.mul(0.86));

      // 2. Fresh Chisel-Sculpted Bleached Sandstone Masonry (spandrels, coffers, cornice, gallery wall, triumphal arch)
      const alongWall = abs(nGeom.z).greaterThan(abs(nGeom.x)).select(pHit.x, pHit.z);
      const ashU = alongWall.mul(0.95).add(1024.0);
      const ashV = pHit.y.mul(1.85).add(1024.0);
      const ashShift = fract(floor(ashV).mul(0.5).add(1024.0));
      const uAsh = fract(ashU.add(ashShift).add(1024.0));
      const vAsh = fract(ashV);
      const ashMortarU = smoothstep(float(0.468), float(0.495), abs(uAsh.sub(0.5)));
      const ashMortarV = smoothstep(float(0.462), float(0.494), abs(vAsh.sub(0.5)));
      const ashJoint = max(ashMortarU, ashMortarV);
      const blockTint = fract(abs(sin(floor(ashU).mul(17.13).add(floor(ashV).mul(61.71))).mul(43758.5453)));

      // Diagonal mason's drove-chisel tooling striations carved cleanly across fresh bleached sandstone blocks
      const chiselPhase = alongWall.mul(42.0).add(pHit.y.mul(26.0)).add(blockTint.mul(6.28));
      const chiselMark = sin(chiselPhase).mul(0.5).add(0.5);
      const bleachedSand = mix(
        mix(cWarmKaolin.mul(0.94), cYellowOchre.mul(0.88), float(0.18).add(blockTint.mul(0.14))),
        cBoneCalcite.mul(1.06),
        finePore.mul(0.42).add(chiselMark.mul(0.24))
      );
      const sandstoneAlbedo = mix(bleachedSand, cRawUmber.mul(0.36), ashJoint.mul(0.54));

      const albedo = mix(mix(sandstoneAlbedo, veinedCarrara, isPolishedMarbleElem), floorAlbedo, isFloor);

      // Surface micro-normals: mirror-smooth marble vs crisp drove-chisel & V-cut ashlar sandstone relief
      const isAnyMarble = max(isFloor, isPolishedMarbleElem);
      const microStrength = mix(float(0.072), float(0.012), isAnyMarble);
      const nMicro = applyPortalMicroNormal(nGeom, pHit, mix(float(8.5), float(6.0), isAnyMarble), microStrength);
      const chiselBump = vec3(
        cos(chiselPhase).mul(0.055),
        sin(vAsh.mul(float(Math.PI * 2.0))).mul(ashMortarV).mul(0.24),
        cos(chiselPhase).mul(0.055)
      ).mul(float(1.0).sub(isAnyMarble));
      const groutSlope = vec3(
        sin(uT.mul(float(Math.PI * 2.0))).mul(smoothstep(float(0.45), float(0.496), fU)).mul(0.18),
        float(0.0),
        sin(vT.mul(float(Math.PI * 2.0))).mul(smoothstep(float(0.45), float(0.496), fV)).mul(0.18)
      ).mul(isFloor);
      const n = normalize(nMicro.add(chiselBump).add(groutSlope));

      // 18-step crisp geometric soft shadows from Mediterranean morning sun through sculpted arcade bays
      const sh = float(1.0).toVar();
      const ts = float(0.05).toVar();
      Loop(18, () => {
        const hs = northColonnadeSdf(pHit.add(nGeom.mul(0.014)).add(sunDir.mul(ts)));
        sh.assign(min(sh, clamp(hs.mul(10.5).div(ts), float(0.0), float(1.0))));
        ts.addAssign(clamp(hs, float(0.055), float(0.75)));
        If(sh.lessThan(0.012).or(ts.greaterThan(13.0)), () => {
          Break();
        });
      });

      // 2-tap analytical ambient occlusion carving crisp 16-flute column grooves, archivolts & coffer seams
      const ao = clamp(
        northColonnadeSdf(pHit.add(nGeom.mul(0.14)))
          .div(0.14)
          .mul(0.58)
          .add(northColonnadeSdf(pHit.add(nGeom.mul(0.46))).div(0.46).mul(0.42)),
        0.22,
        1.0
      );

      const nDotL = max(float(0.0), dot(n, sunDir));
      const sunCol = mix(cBoneCalcite, cYellowOchre, float(0.12)).mul(2.58);

      // Airy Mediterranean cool-cerulean sky fill + sunlit marble floor up-bounce
      const coolSkyFill = mix(cBoneCalcite.mul(0.48), cAzurite.mul(1.02), float(0.56))
        .mul(float(0.20).add(max(float(0.0), n.y.mul(0.5).add(0.5)).mul(0.20)));
      const warmMarbleBounce = mix(cBoneCalcite, cYellowOchre, float(0.24))
        .mul(float(0.13).add(max(float(0.0), n.y.negate()).mul(0.16)));

      // Crisp specular polish: mirror-honed marble (pow 92) vs fresh chiseled matte sandstone (pow 22)
      const halfV = normalize(sunDir.sub(rd));
      const specExp = mix(float(22.0), float(92.0), isAnyMarble);
      const specGain = mix(float(0.05), float(0.56).mul(float(1.0).sub(grout.mul(0.85))), isAnyMarble);
      const spec = pow(max(float(0.0), dot(n, halfV)), specExp).mul(specGain).mul(sh);

      // Marble Fresnel sky-sheen on polished fluted columns & moldings
      const ndotv = clamp(dot(n, rd.negate()), float(0.0), float(1.0));
      const marbleFresnel = pow(float(1.0).sub(ndotv), 4.0);
      const colSheen = evalNorthSky(reflect(rd, n))
        .mul(marbleFresnel.mul(0.24).mul(isPolishedMarbleElem));

      const litBase = albedo
        .mul(sunCol.mul(nDotL.mul(sh)).add(coolSkyFill.add(warmMarbleBounce).mul(ao)))
        .add(cBoneCalcite.mul(spec))
        .add(colSheen)
        .toVar();

      // Real 20-step reflected raymarch across the mirror-polished inlaid marble floor!
      If(isFloor.greaterThan(0.5), () => {
        const rdRefl = normalize(reflect(rd, n));
        const tR = float(0.06).toVar();
        const hitR = float(0.0).toVar();
        Loop(20, () => {
          const pR = pHit.add(rdRefl.mul(tR));
          const dR = northColonnadeSdf(pR);
          const epsR = max(float(0.012), tR.mul(0.0045));
          If(dR.lessThan(epsR), () => {
            hitR.assign(1.0);
            Break();
          });
          tR.addAssign(max(epsR, dR.mul(0.95)));
          If(tR.greaterThan(18.0), () => {
            Break();
          });
        });

        const reflCol = evalNorthSky(rdRefl).toVar();
        If(hitR.greaterThan(0.5), () => {
          const pR = pHit.add(rdRefl.mul(tR));
          const nR = northColonnadeNormal(pR);
          const nDotLR = max(float(0.0), dot(nR, sunDir));
          const reflStone = mix(cWarmKaolin.mul(0.94), cBoneCalcite.mul(1.06), float(0.55));
          const reflLit = reflStone.mul(
            sunCol.mul(nDotLR.mul(0.72)).add(coolSkyFill.mul(0.85)).add(warmMarbleBounce.mul(0.80))
          );
          const fogR = float(1.0).sub(exp(tR.mul(-0.045)));
          reflCol.assign(mix(reflLit, horizonBright.mul(0.95), clamp(fogR, 0.0, 0.72)));
        });

        const floorReflMix = clamp(float(0.08).add(marbleFresnel.mul(0.32)), 0.08, 0.38)
          .mul(float(1.0).sub(grout.mul(0.92)))
          .mul(float(1.0).sub(borderBand.mul(0.28)));
        litBase.assign(mix(litBase, reflCol, floorReflMix));
      });

      // Light, luminous airy Mediterranean perspective haze
      const fogT = float(1.0).sub(exp(t.mul(-0.024)));
      const hazeCol = mix(horizonBright.mul(0.94), paleCerulean.mul(0.96), float(0.38));
      finalCol.assign(mix(litBase, hazeCol, clamp(fogT, 0.0, 0.70)));
    });

    // 6-tap volumetric morning sunbeams slanting cleanly through the sculpted arcade arches
    const shaftAccum = float(0.0).toVar();
    const maxShaftT = min(t, float(18.0));
    for (let s = 0; s < 6; s++) {
      const fracS = (s + 0.42) / 6.0;
      const pBeam = ro.add(rd.mul(maxShaftT.mul(fracS)));
      const zProj = pBeam.z.sub(pBeam.x.mul(sunDir.z.div(max(float(0.18), sunDir.x))));
      const bayWave = sin(zProj.sub(0.5).mul(float((Math.PI * 2) / 2.7))).mul(0.5).add(0.5);
      const inGallery = invSmoothstep(0.35, 2.35, abs(pBeam.x)).mul(
        smoothstep(float(-1.75), float(0.6), pBeam.y)
      );
      const sunClear = smoothstep(
        float(0.16),
        float(0.72),
        northColonnadeSdf(pBeam.add(sunDir.mul(1.85)))
      );
      const moteNoise = mineralToothFbm(
        pBeam.add(vec3(0.0, uTime.mul(-0.08), uTime.mul(0.04))),
        float(2.4)
      );
      const moteLift = float(0.85).add(smoothstep(float(0.62), float(0.92), moteNoise).mul(0.55));
      shaftAccum.addAssign(bayWave.mul(inGallery).mul(sunClear).mul(moteLift).mul(0.032));
    }
    const shaftWarmth = mix(cBoneCalcite, cYellowOchre, float(0.30)).mul(
      shaftAccum.mul(float(1.0).add(hoverW.mul(0.28)))
    );

    const nearFrameAo = mix(float(1.0), edgeAo, exp(t.mul(-0.85)));
    return toneMapMineral(finalCol.add(shaftWarmth).mul(nearFrameAo));
  })();

  // ===========================================================================
  // PORTAL WORLD 1 — EAST (+X): POLISHED LAPIS LAZULI, TURNED GOLD SPIRAL STAIRCASE & CARVED IVORY STEPS
  // ===========================================================================
  const portalEast = createEastPortalMaterial({
    uCamLocal,
    uTime,
    uHoverEast: uHoverWeights.east,
    uPointerEast: uPointerLocal.east,
    buildPortalLocalRayNodes,
    mineralToothFbm,
    applyPortalMicroNormal,
  });

  // ===========================================================================
  // PORTAL WORLD 2 — SOUTH (-Z): IMPERIAL NEPHRITE-JADE SANCTUARY, CLOISONNÉ-BRONZE LAMPS & REFRACTIVE WATER
  // ===========================================================================
  const portalSouth = createSouthPortalMaterial({
    uCamLocal,
    uTime,
    uHoverSouth: uHoverWeights.south,
    uPointerSouth: uPointerLocal.south,
    buildPortalLocalRayNodes,
    mineralToothFbm,
  });

  // ===========================================================================
  // PORTAL WORLD 3 — WEST (-X): STRATIFIED ROSE-SANDSTONE CANYON, NATURAL BRIDGE & ROCK-HEWN DESERT SUN-SANCTUARY
  // ===========================================================================
  const portalWest = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
  portalWest.colorNode = Fn(() => {
    const { ro, rd, edgeAo } = buildPortalLocalRayNodes('west', uCamLocal);
    const hoverW = uHoverWeights.west;
    const ptr = uPointerLocal.west;

    // Dramatic low golden-hour desert sun raking across the natural bridge, rock-hewn temple pylons & sand dunes
    const sunShiftX = ptr.x.mul(hoverW).mul(0.24).add(sin(uTime.mul(0.22)).mul(0.025));
    const sunShiftY = ptr.y.mul(hoverW).mul(0.10);
    const sunDir = normalize(vec3(float(-0.42).add(sunShiftX), float(0.72).add(sunShiftY), float(0.55)));

    const t = float(0.02).toVar();
    const hit = float(0.0).toVar();
    const maxDist = float(30.0);

    Loop(96, () => {
      const p = ro.add(rd.mul(t));
      const d = westCanyonSdf(p);
      const hitEps = max(float(0.004), t.mul(0.0018));
      If(d.lessThan(hitEps), () => {
        hit.assign(1.0);
        Break();
      });
      t.addAssign(max(hitEps, d.mul(0.92)));
      If(t.greaterThan(maxDist), () => {
        Break();
      });
    });

    // Dramatic Golden-Hour / Desert Sunset Sky: blazing amber-ochre horizon rising into deep twilight azurite
    const skyT = clamp(rd.y.mul(2.15).add(0.06), 0.0, 1.0);
    const sunAlign = max(float(0.0), dot(rd, sunDir));
    const sunsetHorizon = mix(cRealgarAmber.mul(1.22), cYellowOchre.mul(1.22), float(0.48));
    const sunsetMid = mix(cCinnabar.mul(0.80), cWarmKaolin.mul(0.84), float(0.36));
    const twilightZenith = mix(cAzurite.mul(0.76), cLapis.mul(0.68), float(0.48));
    const lowerSky = mix(sunsetHorizon, sunsetMid, smoothstep(float(0.0), float(0.40), skyT));
    const desertSky = mix(lowerSky, twilightZenith, smoothstep(float(0.28), float(0.84), skyT))
      .add(mix(cSporeSulfur, cBoneCalcite, float(0.58)).mul(pow(sunAlign, 12.0).mul(0.94)));

    const finalCol = desertSky.toVar();

    If(hit.greaterThan(0.5), () => {
      const pHit = ro.add(rd.mul(t));
      const nGeom = westCanyonNormal(pHit);
      const parts = westCanyonParts(pHit);
      const grain = mineralToothFbm(pHit, float(2.8));
      const fineSand = mineralToothFbm(pHit.add(vec3(5.2, 1.7, 8.4)), float(13.5));

      const isTempleStone = invSmoothstep(0.010, 0.028, parts.z);
      const isDesertSand = invSmoothstep(0.012, 0.032, parts.y)
        .mul(smoothstep(float(0.62), float(0.88), nGeom.y))
        .mul(float(1.0).sub(isTempleStone));

      // 1. Crisp Cross-Bedded Navajo / Monument-Valley Sandstone Strata (canyon walls, bridge & flat-topped mesas)
      const strataCoord = pHit.y
        .mul(4.6)
        .add(sin(pHit.z.mul(0.38).add(pHit.x.mul(0.32))).mul(0.52))
        .add(grain.mul(0.68));
      const layerA = sin(strataCoord).mul(0.5).add(0.5);
      const layerB = cos(strataCoord.mul(2.25).add(1.1)).mul(0.5).add(0.5);
      const sharpBed = smoothstep(float(0.74), float(0.95), sin(strataCoord.mul(5.6)).mul(0.5).add(0.5));
      const varnishNoise = mineralToothFbm(vec3(pHit.x.mul(2.4), pHit.y.mul(0.35), pHit.z.mul(2.4)), float(1.0));
      const desertVarnish = smoothstep(float(0.64), float(0.88), varnishNoise).mul(
        float(1.0).sub(smoothstep(float(0.45), float(0.80), abs(nGeom.y)))
      );

      const rockBase = mix(cBurntSienna.mul(0.96), cCinnabar.mul(0.86), layerA.mul(0.64));
      const rockOchre = mix(rockBase, cYellowOchre.mul(0.96), layerB.mul(0.44));
      const rockIron = mix(rockOchre, cHematiteRust.mul(0.64), sharpBed.mul(0.64));
      const rockStrata = mix(
        rockIron.add(cWarmKaolin.mul(fineSand.mul(0.07))),
        cRawUmber.mul(0.26),
        desertVarnish.mul(0.54)
      );

      // 2. Freshly Chiseled Nabataean Rose-Sandstone Sun-Temple & Stepped Processional Causeway
      const isCausewayTop = smoothstep(float(0.72), float(0.94), nGeom.y).mul(invSmoothstep(10.8, 11.4, pHit.z));
      const blockU = abs(nGeom.z).greaterThan(abs(nGeom.x)).select(pHit.x, pHit.z).mul(1.25).add(1024.0);
      const blockV = pHit.y.mul(2.25).add(1024.0);
      const tRowShift = fract(floor(blockV).mul(0.5).add(1024.0));
      const uTBlk = fract(blockU.add(tRowShift).add(1024.0));
      const vTBlk = fract(blockV);
      const templeJoint = max(
        smoothstep(float(0.465), float(0.494), abs(uTBlk.sub(0.5))),
        smoothstep(float(0.458), float(0.492), abs(vTBlk.sub(0.5)))
      );
      // Flagstone slab courses on the processional causeway
      const flagU = fract(pHit.x.mul(1.32).add(1024.0));
      const flagV = fract(pHit.z.mul(0.95).add(1024.0));
      const flagJoint = max(
        smoothstep(float(0.468), float(0.495), abs(flagU.sub(0.5))),
        smoothstep(float(0.468), float(0.495), abs(flagV.sub(0.5)))
      );
      const masonryJoint = mix(templeJoint, flagJoint, isCausewayTop);
      const tBlkVar = fract(abs(sin(floor(blockU).mul(23.17).add(floor(blockV).mul(59.41))).mul(43758.5453)));
      // Carved geometric recessed triglyph frieze across temple lintel (y in 0.82..1.16, z > 13.0)
      const inLintelFrieze = smoothstep(float(0.80), float(0.84), pHit.y)
        .mul(invSmoothstep(1.12, 1.18, pHit.y))
        .mul(smoothstep(float(12.9), float(13.2), pHit.z));
      const friezeFlute = smoothstep(float(0.35), float(0.85), sin(pHit.x.mul(16.0)).mul(0.5).add(0.5));
      // Deep shadowed inner portal recess inside the sanctuary doorway for instant figure-ground readability
      const inDarkPortal = invSmoothstep(0.62, 0.72, abs(pHit.x))
        .mul(invSmoothstep(0.62, 0.78, pHit.y))
        .mul(smoothstep(float(14.12), float(14.32), pHit.z));

      const carvedRoseStone = mix(
        mix(cBurntSienna.mul(0.86), cYellowOchre.mul(1.14), float(0.52).add(tBlkVar.mul(0.24))),
        cBoneCalcite.mul(1.08),
        float(0.24).add(fineSand.mul(0.16))
      );
      const withFrieze = mix(carvedRoseStone, cHematiteRust.mul(0.42), inLintelFrieze.mul(friezeFlute).mul(0.68));
      const withJoints = mix(withFrieze, cRawUmber.mul(0.18), masonryJoint.mul(0.76));
      const templeAlbedo = withJoints.mul(float(1.0).sub(inDarkPortal.mul(0.84)));

      // 3. Sharp Asymmetric Wind-Sculpted Bagnold Sand-Dune Ripples + Quartz Sun Sparkle
      const ripPhase = pHit.z.mul(11.5).add(sin(pHit.x.mul(2.1)).mul(1.1)).add(grain.mul(1.4));
      const sandCrest = pow(sin(ripPhase).mul(0.5).add(0.5), 2.2);
      const sandAlbedo = mix(
        cBurntSienna.mul(0.70),
        mix(cYellowOchre.mul(1.02), cWarmKaolin.mul(0.96), float(0.42)),
        sandCrest.mul(0.52).add(0.24)
      );

      const albedo = mix(mix(rockStrata, templeAlbedo, isTempleStone), sandAlbedo, isDesertSand);

      // High-definition normal relief: crisp horizontal sandstone ledges, chiseled ashlar courses & sharp Bagnold sand crests
      const nMicro = applyPortalMicroNormal(
        nGeom,
        pHit,
        mix(float(6.4), float(10.0), isTempleStone),
        mix(float(0.085), float(0.042), isTempleStone)
      );
      const strataSlope = vec3(float(0.0), cos(strataCoord.mul(2.25)).mul(0.24), float(0.0));
      const templeSlope = vec3(
        sin(pHit.x.mul(16.0)).mul(float(inLintelFrieze)).mul(0.22),
        sin(vTBlk.mul(float(Math.PI * 2.0))).mul(templeJoint).mul(0.24),
        float(0.0)
      );
      const sandSlope = vec3(float(0.0), float(0.0), cos(ripPhase).mul(0.34));
      const detailSlope = mix(mix(strataSlope, templeSlope, isTempleStone), sandSlope, isDesertSand);
      const n = normalize(nMicro.add(detailSlope));

      // 22-step crisp golden-hour shadow march (carves unmistakable bridge, pylon & stair cast shadows!)
      const sh = float(1.0).toVar();
      const ts = float(0.055).toVar();
      Loop(22, () => {
        const hs = westCanyonSdf(pHit.add(nGeom.mul(0.018)).add(sunDir.mul(ts)));
        sh.assign(min(sh, clamp(hs.mul(10.5).div(ts), float(0.0), float(1.0))));
        ts.addAssign(clamp(hs, float(0.065), float(0.80)));
        If(sh.lessThan(0.012).or(ts.greaterThan(16.0)), () => {
          Break();
        });
      });

      const ao = clamp(
        westCanyonSdf(pHit.add(nGeom.mul(0.20)))
          .div(0.20)
          .mul(0.56)
          .add(westCanyonSdf(pHit.add(nGeom.mul(0.62))).div(0.62).mul(0.44)),
        0.18,
        1.0
      );

      const nDotL = max(float(0.0), dot(n, sunDir));
      const goldenSunCol = mix(cRealgarAmber, cBoneCalcite, float(0.46)).mul(3.05);

      // Warm terracotta canyon bounce on vertical walls & bridge soffit + vivid cool twilight shadow contrast
      const wallRadiosityMask = float(1.0).sub(isDesertSand.mul(0.68));
      const canyonBounce = mix(cBurntSienna, cRealgarAmber, float(0.50))
        .mul(float(0.13).add(abs(n.x).mul(0.30)).add(max(float(0.0), n.y.negate()).mul(0.24)))
        .mul(wallRadiosityMask)
        .mul(ao);
      const shadowCreviceBoost = float(1.0).sub(sh.mul(0.40));
      const twilightFill = mix(cAzurite.mul(0.95), cLapis.mul(0.64), float(0.28))
        .mul(float(0.16).add(max(float(0.0), n.y.mul(0.5).add(0.5)).mul(0.34)))
        .mul(shadowCreviceBoost)
        .mul(ao);

      const halfSun = normalize(sunDir.sub(rd));
      const quartzSparkle = smoothstep(float(0.82), float(0.97), fineSand).mul(isDesertSand).mul(0.45);
      const sandGlint = pow(max(float(0.0), dot(n, halfSun)), float(52.0))
        .mul(isDesertSand.mul(0.28).add(isTempleStone.mul(0.12)).add(0.04).add(quartzSparkle))
        .mul(sh);

      const lit = albedo
        .mul(goldenSunCol.mul(nDotL.mul(sh)).add(canyonBounce).add(twilightFill))
        .add(mix(cRealgarAmber, cBoneCalcite, float(0.62)).mul(sandGlint));

      // Restrained golden-hour desert dust perspective haze (keeps the sunlit rock-hewn temple & mesas razor-legible!)
      const fogT = float(1.0).sub(exp(t.mul(-0.017)));
      const hazeCol = mix(sunsetHorizon.mul(0.80), sunsetMid.mul(0.86), float(0.42));
      finalCol.assign(mix(lit, hazeCol, clamp(fogT, 0.0, 0.54)));
    });

    // Subtle 4-tap golden-hour canyon sun-shafts slanting beneath the natural bridge toward the temple staircase
    const dustShaft = float(0.0).toVar();
    const maxDustT = min(t, float(15.5));
    for (let s = 0; s < 4; s++) {
      const fS = (s + 0.45) / 4.0;
      const pD = ro.add(rd.mul(maxDustT.mul(fS)));
      const sunClear = smoothstep(
        float(0.18),
        float(0.82),
        westCanyonSdf(pD.add(sunDir.mul(2.1)))
      );
      const inCanyon = smoothstep(float(1.2), float(6.5), pD.z).mul(
        smoothstep(float(-1.7), float(0.9), pD.y)
      );
      dustShaft.addAssign(sunClear.mul(inCanyon).mul(0.028));
    }
    const canyonGlow = mix(cRealgarAmber, cYellowOchre, float(0.45)).mul(
      dustShaft.mul(float(1.0).add(hoverW.mul(0.30)))
    );

    const nearFrameAo = mix(float(1.0), edgeAo, exp(t.mul(-0.85)));
    return toneMapMineral(finalCol.add(canyonGlow).mul(nearFrameAo));
  })();

  const portalMaterials: Record<PortalFaceId, THREE.MeshBasicNodeMaterial> = {
    north: portalNorth,
    east: portalEast,
    south: portalSouth,
    west: portalWest,
  };

  return {
    matteBasalt,
    basaltAccent,
    satinBrass,
    darkBrassFastener,
    portalMaterials,
    uCamLocal,
    uTime,
    uHoverWeights,
    uPointerLocal,
    dispose: () => {
      matteBasalt.dispose();
      basaltAccent.dispose();
      satinBrass.dispose();
      darkBrassFastener.dispose();
      portalNorth.dispose();
      portalEast.dispose();
      portalSouth.dispose();
      portalWest.dispose();
    },
  };
}
