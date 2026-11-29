import * as THREE from 'three/webgpu';
import {
  Fn,
  abs,
  atan,
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  exp,
  float,
  fract,
  max,
  min,
  mix,
  normalLocal,
  normalWorld,
  normalize,
  positionGeometry,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  sqrt,
  transformNormalToView,
  uniform,
  vec3,
} from 'three/tsl';
import { MINERAL_PALETTE } from '../../core/palette';
import {
  createPigmentUniforms,
  kubelkaMunkGlaze,
  mineralToothFbm,
  valueNoise3DTsl,
} from '../../core/tslMaterials';
import {
  CHAMBER_ROOF_Y,
  DIKE_SEAM_X,
  OVERBURDEN_BOTTOM_Y,
  SILL_BED_Y,
} from './tectonicSolver';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

export interface MagmaMaterials {
  forgedPressIron: THREE.MeshStandardNodeMaterial;
  machinedThreadSteel: THREE.MeshStandardNodeMaterial;
  satinBrass: THREE.MeshStandardNodeMaterial;
  gaugeDial: THREE.MeshStandardNodeMaterial;
  quartzGlass: THREE.MeshStandardNodeMaterial;
  stratifiedRockCore: THREE.MeshStandardNodeMaterial;
  xenolithBasalt: THREE.MeshStandardNodeMaterial;
  chamberMagma: THREE.MeshStandardNodeMaterial;
  dikeMagma: THREE.MeshStandardNodeMaterial;
  sillMagma: THREE.MeshStandardNodeMaterial;
  pahoehoeLobe: THREE.MeshStandardNodeMaterial;
  rockChip: THREE.MeshStandardNodeMaterial;
  emberSpark: THREE.MeshBasicNodeMaterial;
  volcanicFume: THREE.MeshBasicNodeMaterial;
  // Shared live uniforms (mutated in-place inside onTick, zero per-frame allocations)
  uTime: { value: number };
  uChamberState: { value: THREE.Vector4 }; // x=pressure, y=compression, z=maxHeat, w=surge
  uDikeHeights: { value: THREE.Vector4 }; // x=h0, y=h1, z=h2, w=dikeTemp
  uDikeThermal: { value: THREE.Vector4 }; // x=coreTemp, y=skinTemp, z=reCrack, w=quenched
  uSillState: { value: THREE.Vector4 }; // x=hw0, y=hw1, z=sillTemp, w=reCrack
  uFractureState: { value: THREE.Vector4 }; // x=hairlineOpen, y=hairlineHeat, z=dikeApNorm, w=sillThickNorm
  uHoverState: { value: THREE.Vector4 }; // x=pistonHover, y=leftClampHover, z=rightClampHover, w=coreHover
  dispose: () => void;
}

/**
 * Irrational-angle 3D orthonormal rotation (eliminates axis-aligned lattice artifacts in 3D value noise).
 */
const rotateIrrational3D = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  return vec3(
    p.x.mul(0.80).add(p.y.mul(-0.48)).add(p.z.mul(0.36)),
    p.x.mul(0.36).add(p.y.mul(0.80)).add(p.z.mul(0.48)),
    p.x.mul(-0.48).add(p.y.mul(-0.36)).add(p.z.mul(0.80))
  );
});

/**
 * Analytical 4-tap tetrahedral 3D FBM micro-normal perturbation in object space.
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
 * Dual-scale rock micro-normal perturbation combining mineral cleavage facets with porous vesicles.
 */
const perturbRockNormalDual = Fn(
  ([
    baseNorm_in,
    pos_in,
    scaleCoarse_in,
    strCoarse_in,
    scaleFine_in,
    strFine_in,
  ]: [TslNode, TslNode, TslNode, TslNode, TslNode, TslNode]) => {
    const n = normalize(vec3(baseNorm_in));
    const p = vec3(pos_in);

    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);

    const sc1 = float(scaleCoarse_in);
    const e1 = float(0.16).div(max(float(1.0), sc1));
    const c1 = mineralToothFbm(p.add(k1.mul(e1)), sc1);
    const c2 = mineralToothFbm(p.add(k2.mul(e1)), sc1);
    const c3 = mineralToothFbm(p.add(k3.mul(e1)), sc1);
    const c4 = mineralToothFbm(p.add(k4.mul(e1)), sc1);
    const g1 = k1.mul(c1).add(k2.mul(c2)).add(k3.mul(c3)).add(k4.mul(c4)).mul(1.5625);

    const sc2 = float(scaleFine_in);
    const e2 = float(0.16).div(max(float(1.0), sc2));
    const pFine = p.add(vec3(4.1, 7.3, 2.9));
    const f1 = mineralToothFbm(pFine.add(k1.mul(e2)), sc2);
    const f2 = mineralToothFbm(pFine.add(k2.mul(e2)), sc2);
    const f3 = mineralToothFbm(pFine.add(k3.mul(e2)), sc2);
    const f4 = mineralToothFbm(pFine.add(k4.mul(e2)), sc2);
    const s1 = smoothstep(float(0.54), float(0.86), f1);
    const s2 = smoothstep(float(0.54), float(0.86), f2);
    const s3 = smoothstep(float(0.54), float(0.86), f3);
    const s4 = smoothstep(float(0.54), float(0.86), f4);
    const g2 = k1.mul(s1).add(k2.mul(s2)).add(k3.mul(s3)).add(k4.mul(s4)).mul(1.5625);

    const totalGrad = g1.mul(float(strCoarse_in)).add(g2.mul(float(strFine_in)));
    const tanGrad = totalGrad.sub(n.mul(dot(totalGrad, n)));
    return transformNormalToView(normalize(n.sub(tanGrad)));
  }
);

/**
 * Sharp, strictly uniform-control-flow 3D angular polyhedral brittle rock fracture field.
 * Uses rotated coordinates so conjugate shear planes never align with axis lattice seams.
 */
const evalBranchingCrackFieldTsl = Fn(([p_in]: [TslNode]) => {
  const p = vec3(p_in);
  const pr = rotateIrrational3D(p.mul(16.0));
  const kRawX = valueNoise3DTsl(pr.add(vec3(1.2, 4.7, 2.3))).sub(0.5);
  const kRawY = valueNoise3DTsl(pr.add(vec3(6.8, 1.9, 5.4))).sub(0.5);
  const kRawZ = valueNoise3DTsl(pr.add(vec3(3.1, 8.2, 9.1))).sub(0.5);
  const pw = p.add(vec3(kRawX, kRawY, kRawZ).mul(0.026));

  // Conjugate brittle fracture Family A (+28 deg steep tectonic shear/tension fractures)
  const uAlongA = pw.x.mul(0.469).add(pw.y.mul(0.883)).mul(2.2);
  const uAcrossA = pw.x.mul(-0.883).add(pw.y.mul(0.469)).mul(11.4);
  const cA = valueNoise3DTsl(vec3(uAlongA, uAcrossA, pw.z.mul(3.1).add(1.7)));
  const rA = float(1.0).sub(abs(cA.mul(2.0).sub(1.0)));

  // Conjugate brittle fracture Family B (-32 deg opposing shear fractures)
  const uAlongB = pw.x.mul(0.530).sub(pw.y.mul(0.848)).mul(2.3).add(7.3);
  const uAcrossB = pw.x.mul(0.848).add(pw.y.mul(0.530)).mul(11.0).add(3.1);
  const cB = valueNoise3DTsl(vec3(uAlongB, uAcrossB, pw.z.mul(2.9).add(5.2)));
  const rB = float(1.0).sub(abs(cB.mul(2.0).sub(1.0)));

  // Sub-horizontal bedding-splinter fractures propagating along strata shelves
  const cC = valueNoise3DTsl(vec3(pw.x.mul(2.8).add(11.4), pw.y.mul(17.5).add(2.9), pw.z.mul(3.2).add(8.1)));
  const rC = float(1.0).sub(abs(cC.mul(2.0).sub(1.0)));

  const primary = max(max(rA, rB), rC.mul(0.90));

  // Fine brittle micro-splinter cracks branching off primary fault kinks
  const cTwig = valueNoise3DTsl(rotateIrrational3D(pw.mul(15.0)).add(vec3(4.3, 11.7, 7.1)));
  const rTwig = float(1.0).sub(abs(cTwig.mul(2.0).sub(1.0)));
  const splinter = rTwig.mul(smoothstep(float(0.88), float(0.985), primary));

  return clamp(max(primary, splinter.mul(0.95)), 0.0, 1.0);
});

/**
 * Physical magma blackbody mineral color ramp in TSL (matching evalMagmaBlackbody in tectonicSolver.ts).
 * Smooth 5-stage thermal curve:
 *   0.00 -> jet-black volcanic obsidian
 *   0.22 -> deep dark garnet / hematite ember crust (rich cherry undertone, never muddy grey!)
 *   0.48 -> glowing cinnabar vermilion
 *   0.76 -> luminous realgar amber
 *   1.00 -> incandescent pale-gold core
 */
const evalBlackbodyAlbedoTsl = Fn(([temp_in]: [TslNode]) => {
  const t = clamp(float(temp_in), 0.0, 1.0);

  const cObsidian = vec3(0.011, 0.012, 0.015);
  const cHematite = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear).mul(vec3(0.58, 0.24, 0.18));
  const cCinnabar = vec3(...MINERAL_PALETTE.cinnabarVermilion.rInfLinear).mul(vec3(1.12, 0.68, 0.22));
  const cRealgar = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear).mul(vec3(1.26, 1.04, 0.38));
  const cPaleGold = mix(
    vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear),
    vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear),
    float(0.52)
  ).mul(vec3(1.30, 1.22, 0.98));

  const s1 = smoothstep(float(0.0), float(0.22), t);
  const s2 = smoothstep(float(0.22), float(0.48), t);
  const s3 = smoothstep(float(0.48), float(0.76), t);
  const s4 = smoothstep(float(0.76), float(1.0), t);

  const m1 = mix(cObsidian, cHematite, s1);
  const m2 = mix(m1, cCinnabar, s2);
  const m3 = mix(m2, cRealgar, s3);
  return mix(m3, cPaleGold, s4);
});

/**
 * Physical obsidian-to-blister-to-melt roughness curve.
 */
const evalMagmaRoughnessTsl = Fn(([temp_in]: [TslNode]) => {
  const t = clamp(float(temp_in), 0.0, 1.0);
  const d = t.sub(0.26).div(0.14);
  const blisterBump = exp(d.mul(d).negate()).mul(0.38);
  const meltLift = smoothstep(float(0.45), float(0.95), t).mul(0.10);
  return clamp(float(0.135).add(blisterBump).add(meltLift), 0.125, 0.58);
});

/**
 * Physical Stefan-Boltzmann-inspired thermal emission radiance (strictly 0 on obsidian).
 */
const evalBlackbodyEmissiveTsl = Fn(([temp_in, boost_in]: [TslNode, TslNode]) => {
  const t = clamp(float(temp_in), 0.0, 1.0);
  const ramp = smoothstep(float(0.06), float(1.0), t);
  const gain = pow(max(float(0.0001), ramp), float(2.25)).mul(float(boost_in));
  return evalBlackbodyAlbedoTsl(t).mul(gain);
});

export function createMagmaMaterials(): MagmaMaterials {
  const uTime = uniform(0);
  const uChamberState = uniform(new THREE.Vector4(0.56, -0.32, 0.72, 0.0));
  const uDikeHeights = uniform(new THREE.Vector4(0.55, 0.18, 0.18, 0.72));
  const uDikeThermal = uniform(new THREE.Vector4(0.84, 0.62, 0.15, 0.10));
  const uSillState = uniform(new THREE.Vector4(0.24, 0.08, 0.56, 0.08));
  const uFractureState = uniform(new THREE.Vector4(0.45, 0.55, 0.40, 0.10));
  const uHoverState = uniform(new THREE.Vector4(0, 0, 0, 0));

  const pOchre = createPigmentUniforms('yellowOchre');
  const pSienna = createPigmentUniforms('burntSienna');
  const pUmber = createPigmentUniforms('rawUmber');
  const pKaolin = createPigmentUniforms('warmKaolin');
  const pCalcite = createPigmentUniforms('boneCalcite');

  // -------------------------------------------------------------------------
  // 1. Oil-Blackened Forged & Milled Gunmetal Steel Geology Press Frame
  // -------------------------------------------------------------------------
  const forgedPressIron = new THREE.MeshStandardNodeMaterial({
    metalness: 0.80,
    roughness: 0.36,
    envMapIntensity: 1.44,
  });
  {
    const macroScale = mineralToothFbm(positionLocal, float(7.5));
    const milledBrush = mineralToothFbm(positionLocal.mul(vec3(2.8, 30.0, 26.0)), float(7.2));
    const crossTool = mineralToothFbm(positionLocal.mul(vec3(26.0, 4.2, 22.0)).add(vec3(4.1, 1.3, 6.2)), float(6.0));
    const microPeen = mineralToothFbm(positionLocal.add(vec3(3.1, 7.4, 2.2)), float(44.0));

    const nAbs = abs(normalize(normalLocal));
    const chamferEdge = clamp(
      nAbs.x.mul(nAbs.y).add(nAbs.y.mul(nAbs.z)).add(nAbs.x.mul(nAbs.z)).mul(2.15),
      0.0,
      1.0
    );
    const burnishMask = smoothstep(float(0.32), float(0.84), chamferEdge).mul(
      float(0.68).add(microPeen.mul(0.32))
    );

    const ironDeep = vec3(0.044, 0.048, 0.056);
    const ironMid = vec3(0.072, 0.078, 0.089);
    const ironMachined = vec3(0.118, 0.126, 0.140);
    const ironBurnished = vec3(0.195, 0.205, 0.220);

    const brushMix = milledBrush.mul(0.58).add(crossTool.mul(0.18)).add(microPeen.mul(0.24));
    const baseIron = mix(
      mix(ironDeep, ironMid, smoothstep(float(0.24), float(0.76), macroScale)),
      ironMachined,
      smoothstep(float(0.40), float(0.84), brushMix).mul(0.42)
    );
    const edgeRubbed = mix(baseIron, ironBurnished, burnishMask.mul(0.48));
    const topPolish = smoothstep(float(0.65), float(0.95), nAbs.y).mul(0.012);

    const dyChamber = positionWorld.y.add(0.42);
    const chamberProximity = exp(dyChamber.mul(dyChamber).mul(-12.0)).mul(
      exp(positionWorld.x.mul(positionWorld.x).mul(-1.4))
    );
    const magmaBounce = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear)
      .mul(chamberProximity)
      .mul(float(0.024).add(uChamberState.x.mul(0.038)));

    forgedPressIron.colorNode = edgeRubbed.add(vec3(topPolish)).add(magmaBounce);
    forgedPressIron.normalNode = perturbNormal3DFbm(
      normalLocal,
      positionLocal.mul(vec3(0.85, 2.4, 1.9)),
      float(36.0),
      mix(float(0.030), float(0.014), burnishMask)
    );
    forgedPressIron.roughnessNode = clamp(
      float(0.36)
        .add(macroScale.mul(0.10))
        .sub(milledBrush.mul(0.065))
        .sub(topPolish.mul(2.0))
        .sub(burnishMask.mul(0.12)),
      0.20,
      0.50
    );
  }

  // -------------------------------------------------------------------------
  // 2. Machined Gunmetal Steel (Tie-Rods, Helical ACME Screw Threads, Piston Rod)
  // -------------------------------------------------------------------------
  const machinedThreadSteel = new THREE.MeshStandardNodeMaterial({
    metalness: 0.90,
    roughness: 0.24,
    envMapIntensity: 1.40,
  });
  {
    const latheGrain = mineralToothFbm(positionLocal.mul(vec3(2.4, 22.0, 2.4)), float(9.0));
    const fineGrain = mineralToothFbm(positionLocal.add(vec3(1.4, 5.8, 3.3)), float(52.0));

    const steelDark = vec3(0.155, 0.166, 0.184);
    const steelBright = vec3(0.255, 0.268, 0.288);
    const hoverBoost = max(uHoverState.x, max(uHoverState.y, uHoverState.z)).mul(0.05);

    machinedThreadSteel.colorNode = mix(
      steelDark,
      steelBright,
      smoothstep(float(0.26), float(0.76), latheGrain.mul(0.65).add(fineGrain.mul(0.35)))
    ).add(vec3(hoverBoost));
    machinedThreadSteel.normalNode = perturbNormal3DFbm(
      normalLocal,
      positionLocal.mul(vec3(1.0, 2.5, 1.0)),
      float(46.0),
      float(0.011)
    );
    machinedThreadSteel.roughnessNode = clamp(
      float(0.20).add(latheGrain.mul(0.07)).add(fineGrain.sub(0.5).mul(0.03)),
      0.16,
      0.31
    );
  }

  // -------------------------------------------------------------------------
  // 3. Turned Satin Brass (Hydraulic Collars, Bourdon Gauge Bezel, Handwheel Grips)
  // -------------------------------------------------------------------------
  const satinBrass = new THREE.MeshStandardNodeMaterial({
    metalness: 0.89,
    roughness: 0.22,
    envMapIntensity: 1.38,
  });
  {
    const brush = mineralToothFbm(positionLocal, float(28.0));
    const fine = mineralToothFbm(positionLocal.add(vec3(4.1, 2.3, 6.7)), float(66.0));

    const brassAged = vec3(0.56, 0.43, 0.20);
    const brassBright = vec3(0.74, 0.59, 0.29);
    const hoverLift = max(uHoverState.x, max(uHoverState.y, uHoverState.z)).mul(0.085);

    satinBrass.colorNode = mix(
      brassAged,
      brassBright,
      smoothstep(float(0.24), float(0.76), brush.mul(0.60).add(fine.mul(0.40)))
    ).add(brassBright.mul(hoverLift));
    satinBrass.normalNode = perturbNormal3DFbm(normalLocal, positionLocal, float(42.0), float(0.007));
    satinBrass.roughnessNode = clamp(
      float(0.19).add(brush.mul(0.06)).add(fine.sub(0.5).mul(0.02)),
      0.15,
      0.30
    );
  }

  // -------------------------------------------------------------------------
  // 3b. Diegetic Bourdon Pressure Gauge Enamel Dial Face
  // -------------------------------------------------------------------------
  const gaugeDial = new THREE.MeshStandardNodeMaterial({
    metalness: 0.04,
    roughness: 0.46,
    envMapIntensity: 0.85,
  });
  {
    const r = sqrt(positionLocal.x.mul(positionLocal.x).add(positionLocal.z.mul(positionLocal.z)));
    const rNorm = clamp(r.div(0.072), 0.0, 1.0);
    const ang = atan(positionLocal.z, positionLocal.x);
    const tooth = mineralToothFbm(positionLocal, float(85.0));

    const enamelPaper = mix(
      vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear),
      vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear),
      float(0.55).add(tooth.sub(0.5).mul(0.18))
    );
    const inkDark = vec3(0.032, 0.030, 0.028);
    const cinnabarRed = vec3(...MINERAL_PALETTE.cinnabarVermilion.rInfLinear);

    const tickBand = smoothstep(float(0.66), float(0.70), rNorm).mul(smoothstep(float(0.92), float(0.88), rNorm));
    const majorBand = smoothstep(float(0.58), float(0.62), rNorm).mul(smoothstep(float(0.92), float(0.88), rNorm));
    const ringLine = smoothstep(float(0.88), float(0.91), rNorm).mul(smoothstep(float(0.95), float(0.92), rNorm));
    const inScaleArc = smoothstep(float(0.58), float(0.48), positionLocal.z.div(max(float(0.001), r)));

    const minorTick = smoothstep(float(0.84), float(0.96), cos(ang.mul(24.0))).mul(tickBand).mul(inScaleArc);
    const majorTick = smoothstep(float(0.94), float(0.99), cos(ang.mul(6.0))).mul(majorBand).mul(inScaleArc);
    const tickMask = clamp(max(max(minorTick, majorTick), ringLine.mul(0.75)), 0.0, 1.0);

    const redSector = smoothstep(float(0.18), float(0.32), positionLocal.x.div(max(float(0.001), r)))
      .mul(smoothstep(float(-0.45), float(-0.20), positionLocal.z.div(max(float(0.001), r))))
      .mul(inScaleArc)
      .mul(smoothstep(float(0.74), float(0.78), rNorm))
      .mul(smoothstep(float(0.89), float(0.85), rNorm));

    const rimShade = float(1.0).sub(smoothstep(float(0.82), float(1.0), rNorm).mul(0.38));
    const withRed = mix(enamelPaper, cinnabarRed, redSector.mul(0.88));
    gaugeDial.colorNode = mix(withRed, inkDark, tickMask.mul(0.85)).mul(rimShade);
  }

  // -------------------------------------------------------------------------
  // 4. Beveled Fused-Silica / Borosilicate Quartz Cutaway Window Glass
  // -------------------------------------------------------------------------
  const quartzGlass = new THREE.MeshStandardNodeMaterial({
    transparent: true,
    depthWrite: false,
    metalness: 0.04,
    roughness: 0.05,
    envMapIntensity: 1.12,
  });
  {
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nW = normalize(normalWorld);
    const nDotV = clamp(abs(dot(nW, viewDir)), 0.0, 1.0);
    const fresnel = pow(max(float(0.0001), float(1.0).sub(nDotV)), float(3.5));

    const parallaxCoord = positionLocal.x.mul(1.65).add(positionLocal.y.mul(2.35)).add(viewDir.x.mul(0.65));
    const glareSubtle = exp(
      pow(max(float(0.0001), abs(sin(parallaxCoord.mul(1.20)).sub(0.68))), float(2.0)).mul(-46.0)
    );

    const edgeX = smoothstep(float(0.615), float(0.688), abs(positionLocal.x));
    const edgeY = smoothstep(float(0.116), float(0.145), abs(positionLocal.y));
    const edgeCatch = clamp(max(edgeX, edgeY), 0.0, 1.0);

    // Subtle volcanic mineral condensate along upper rabbet seal & corners
    const sootWisp = mineralToothFbm(positionLocal.mul(vec3(5.5, 11.0, 4.0)).add(vec3(2.1, 0.4, 1.7)), float(2.2));
    const upperSootBand = smoothstep(float(0.082), float(0.144), positionLocal.y);
    const cornerSoot = smoothstep(float(0.52), float(0.685), abs(positionLocal.x)).mul(
      smoothstep(float(0.065), float(0.142), abs(positionLocal.y))
    );
    const sootMask = clamp(
      max(upperSootBand.mul(0.68), cornerSoot.mul(0.62)).mul(float(0.50).add(sootWisp.mul(0.55))),
      0.0,
      0.72
    );

    const borosilicateTint = vec3(0.46, 0.56, 0.59);
    const warmRim = vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear).mul(0.45);
    const sootColor = vec3(0.015, 0.012, 0.011);

    const glassTint = mix(borosilicateTint, warmRim, edgeCatch.mul(0.36)).add(
      vec3(0.22, 0.24, 0.26).mul(glareSubtle.mul(0.34))
    );
    quartzGlass.colorNode = mix(glassTint, sootColor, sootMask.mul(0.80));
    quartzGlass.opacityNode = clamp(
      float(0.048)
        .add(fresnel.mul(0.22))
        .add(glareSubtle.mul(0.065))
        .add(edgeCatch.mul(0.22))
        .add(sootMask.mul(0.22)),
      0.048,
      0.44
    );
  }

  // -------------------------------------------------------------------------
  // 5. 3D Object-Space Stratified Vesicular Basalt & Welded Ignimbrite Ochre Tuff
  //    - Irrational-rotated 3D petrography (zero lattice grid marks!)
  //    - Welded volcanic tuff with dark glassy *fiamme* lenses, kaolin pumice & cross-bedding
  //    - Deep recessed brittle conjugate fractures (zero embossed tan worm halos!)
  //    - Intense contact-metamorphic incandescent wall glow inside parted fracture throats
  // -------------------------------------------------------------------------
  const stratifiedRockCore = new THREE.MeshStandardNodeMaterial({
    metalness: 0.04,
    roughness: 0.86,
    envMapIntensity: 0.92,
  });
  {
    const aRestPos = attribute('aRestPos', 'vec3');
    const aStratum = attribute('aStratum', 'float');
    const aFractureMask = attribute('aFractureMask', 'float');
    const aSlipMask = attribute('aSlipMask', 'float');
    const aSlabIdx = attribute('aSlabIdx', 'float');

    const rotPos = rotateIrrational3D(aRestPos);
    const coarseRock = mineralToothFbm(aRestPos.add(vec3(aSlabIdx.mul(0.11), 1.3, 4.1)), float(7.5));
    const medGrain = mineralToothFbm(rotPos.add(vec3(9.1, 2.7, 5.4)), float(26.0));
    const fineGrain = mineralToothFbm(rotPos.add(vec3(2.3, 6.9, 8.1)), float(64.0));

    // Angular basalt columnar-jointing prismatic facet shading
    const colRaw = valueNoise3DTsl(rotateIrrational3D(vec3(aRestPos.x.mul(13.0), aRestPos.y.mul(4.0), aRestPos.z.mul(13.0))));
    const colFacet = smoothstep(float(0.28), float(0.72), colRaw);
    const colEdgeLine = smoothstep(float(0.85), float(0.97), float(1.0).sub(abs(colRaw.mul(2.0).sub(1.0))));

    // Multi-scale vesicular basalt gas-bubble pits
    const vesMed = mineralToothFbm(rotPos.add(vec3(3.7, 8.2, 1.9)), float(36.0));
    const vesFine = mineralToothFbm(rotPos.add(vec3(11.4, 2.1, 6.8)), float(86.0));
    const pitMed = smoothstep(float(0.62), float(0.80), vesMed);
    const pitFine = smoothstep(float(0.64), float(0.82), vesFine);
    const pitMask = clamp(pitMed.mul(0.76).add(pitFine.mul(0.48)), 0.0, 1.0);

    const mineralFleck = smoothstep(float(0.76), float(0.89), fineGrain).mul(0.24);
    const darkClastBasalt = smoothstep(float(0.72), float(0.84), medGrain).mul(0.32);

    // Horizon 0 & 2: Dark Charcoal-Slate Vesicular Columnar Basalt
    const basaltDeep = vec3(0.025, 0.026, 0.030);
    const basaltMid = vec3(0.066, 0.063, 0.063);
    const basaltFacetHi = vec3(0.094, 0.090, 0.089);
    const basaltUmber = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear).mul(0.46);
    const basaltHematite = vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear).mul(0.38);
    const basaltPlag = vec3(...MINERAL_PALETTE.boneCalcite.rInfLinear).mul(0.35);

    const basaltFaceted = mix(
      mix(basaltDeep, basaltMid, smoothstep(float(0.22), float(0.78), coarseRock)),
      basaltFacetHi,
      colFacet.mul(0.32)
    );
    const basaltBody = mix(
      basaltFaceted,
      basaltUmber,
      smoothstep(float(0.44), float(0.84), medGrain).mul(0.24)
    )
      .mul(float(1.0).sub(darkClastBasalt.mul(0.45)))
      .mul(float(1.0).sub(colEdgeLine.mul(0.26)))
      .add(basaltPlag.mul(mineralFleck));

    const crownWeather = smoothstep(float(0.45), float(0.88), normalLocal.y).mul(
      smoothstep(float(1.4), float(1.8), aStratum)
    );
    const basaltFinal = mix(basaltBody, basaltHematite, crownWeather.mul(0.24)).mul(
      float(1.0).sub(pitMask.mul(0.62))
    );

    // Horizon 1: Welded Pyroclastic Yellow-Ochre Ignimbrite & Tuff Strata
    // Features domain-warped ash laminae + flattened dark obsidian *fiamme* lenses + kaolin pumice clasts
    const bedWarpCoarse = mineralToothFbm(aRestPos.mul(vec3(1.6, 2.8, 1.6)), float(2.2));
    const bedWarpFine = mineralToothFbm(aRestPos.mul(vec3(4.5, 6.2, 4.5)), float(3.4));
    const yBed = aRestPos.y
      .add(bedWarpCoarse.sub(0.5).mul(0.044))
      .add(bedWarpFine.sub(0.5).mul(0.013))
      .add(aRestPos.x.mul(0.024));

    const bedBroad = mineralToothFbm(vec3(aRestPos.x.mul(0.45), yBed.mul(15.5), aRestPos.z.mul(0.45)), float(2.3));
    const bedFine = mineralToothFbm(vec3(aRestPos.x.mul(0.65), yBed.mul(48.0).add(3.7), aRestPos.z.mul(0.65)), float(2.1));
    const bedMicro = mineralToothFbm(vec3(aRestPos.x.mul(0.80), yBed.mul(98.0).add(7.1), aRestPos.z.mul(0.80)), float(1.9));

    const ironParting = smoothstep(float(0.67), float(0.83), bedFine).mul(
      smoothstep(float(0.30), float(0.76), bedBroad)
    );
    const fineSiltStreak = smoothstep(float(0.62), float(0.81), bedMicro);
    const kaolinHorizon = smoothstep(float(0.58), float(0.82), float(1.0).sub(bedBroad));

    // Horizontally compacted glassy volcanic *fiamme* lenses (6:1 aspect ratio, rotated to avoid lattice squares!)
    const fiammeCoord = rotateIrrational3D(vec3(aRestPos.x.mul(9.5), yBed.mul(54.0), aRestPos.z.mul(9.5)));
    const fiammeNoise = mineralToothFbm(fiammeCoord.add(vec3(3.2, 7.8, 1.5)), float(1.8));
    const fiammeMask = smoothstep(float(0.72), float(0.84), fiammeNoise);

    // Angular volcanic basalt lapilli & pale kaolin pumice clasts (rotated -> zero grid marks!)
    const lapilliFine = mineralToothFbm(rotPos.add(vec3(5.3, 1.7, 8.9)), float(48.0));
    const lapilliMask = clamp(fiammeMask.mul(0.78).add(smoothstep(float(0.74), float(0.86), lapilliFine).mul(0.55)), 0.0, 1.0);
    const pumiceClast = smoothstep(float(0.76), float(0.88), mineralToothFbm(rotPos.add(vec3(9.2, 3.1, 1.4)), float(38.0)));
    const tuffPoreMask = smoothstep(float(0.68), float(0.85), vesFine);

    // Physical 2-flux Kubelka-Munk mineral glazes for compacted volcanic ignimbrite
    const umberBacking = vec3(...MINERAL_PALETTE.rawUmber.rInfLinear).mul(0.44);
    const ochreThickness = float(0.36).add(bedBroad.mul(0.46)).add(fineGrain.mul(0.18));
    const ochreTuff = kubelkaMunkGlaze(pOchre.K, pOchre.S, ochreThickness, umberBacking);
    const kaolinAsh = kubelkaMunkGlaze(
      pKaolin.K,
      pKaolin.S,
      float(0.36).add(kaolinHorizon.mul(0.46)),
      umberBacking.mul(1.15)
    );
    const siennaSeam = kubelkaMunkGlaze(
      pSienna.K,
      pSienna.S,
      float(0.44).add(ironParting.mul(0.66)),
      umberBacking.mul(0.64)
    );
    const umberSeam = kubelkaMunkGlaze(
      pUmber.K,
      pUmber.S,
      float(0.62).add(fineSiltStreak.mul(0.56)),
      basaltDeep
    );

    const tuffMatrix = mix(umberSeam.mul(0.86), ochreTuff.mul(0.68), float(0.44).add(bedBroad.mul(0.38)));
    const tuffBase = mix(tuffMatrix, kaolinAsh.mul(0.62), kaolinHorizon.mul(0.50));
    const tuffBanded = mix(tuffBase, siennaSeam.mul(0.62), ironParting.mul(0.56));
    const tuffMicroLaminated = mix(tuffBanded, umberSeam.mul(0.50), fineSiltStreak.mul(0.44));
    const tuffWithPumice = mix(
      tuffMicroLaminated,
      vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear).mul(0.50),
      pumiceClast.mul(0.42)
    );
    const distToTuffContact = min(
      abs(aRestPos.y.sub(float(SILL_BED_Y[0]))),
      abs(aRestPos.y.sub(float(SILL_BED_Y[1])))
    );
    const contactBake = smoothstep(float(0.042), float(0.002), distToTuffContact);
    const tuffLaminated = mix(tuffWithPumice, basaltDeep.mul(1.08), lapilliMask.mul(0.76))
      .mul(float(0.84).add(coarseRock.mul(0.26)))
      .mul(float(1.0).sub(tuffPoreMask.mul(0.40)))
      .mul(float(1.0).sub(contactBake.mul(0.38)));

    const isTuffTier = float(1.0).sub(clamp(abs(aStratum.sub(1.0)).mul(2.0), 0.0, 1.0));
    const rockAlbedo = mix(basaltFinal, tuffLaminated, isTuffTier);

    // Fault-slickenside mineral striations strictly on parted vertical fault walls
    const slickWave = sin(aRestPos.z.mul(185.0).add(medGrain.mul(4.5))).mul(0.5).add(0.5);
    const slickGroove = mineralToothFbm(vec3(aRestPos.x.mul(8.0), aRestPos.y.mul(4.5), aRestPos.z.mul(64.0)), float(1.5));
    const slickBand = slickWave.mul(0.55).add(slickGroove.mul(0.45));
    const slickSheen = smoothstep(float(0.55), float(0.90), slickBand).mul(aSlipMask);
    const slickFlour = smoothstep(float(0.45), float(0.12), slickBand).mul(aSlipMask);
    const rockWithSlick = mix(
      rockAlbedo.add(vec3(0.022, 0.020, 0.019).mul(slickSheen)),
      vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear).mul(0.28),
      slickFlour.mul(0.20)
    );

    // -----------------------------------------------------------------------
    // Real-Time Tectonic Fracture Network, Recessed Cleavage Cracks & Wall Glow
    // -----------------------------------------------------------------------
    const yAboveRoof = max(float(0.0), aRestPos.y.sub(float(OVERBURDEN_BOTTOM_Y)));
    const d0Dist = abs(aRestPos.x.sub(float(DIKE_SEAM_X[0])));
    const d1Dist = abs(aRestPos.x.sub(float(DIKE_SEAM_X[1])));
    const d2Dist = abs(aRestPos.x.sub(float(DIKE_SEAM_X[2])));

    const dikeCharGain = clamp(max(uDikeHeights.w, uDikeThermal.w.mul(0.88)), 0.0, 1.0);
    const reach0 = smoothstep(uDikeHeights.x.add(0.07), uDikeHeights.x.sub(0.14), yAboveRoof);
    const reach1 = smoothstep(uDikeHeights.y.add(0.07), uDikeHeights.y.sub(0.14), yAboveRoof);
    const reach2 = smoothstep(uDikeHeights.z.add(0.07), uDikeHeights.z.sub(0.14), yAboveRoof);

    const preReach0 = smoothstep(uDikeHeights.x.add(0.26), uDikeHeights.x.sub(0.04), yAboveRoof).mul(
      smoothstep(float(0.04), float(0.20), uDikeHeights.x)
    );
    const preReach1 = smoothstep(uDikeHeights.y.add(0.22), uDikeHeights.y.sub(0.04), yAboveRoof).mul(
      smoothstep(float(0.04), float(0.20), uDikeHeights.y)
    );
    const preReach2 = smoothstep(uDikeHeights.z.add(0.22), uDikeHeights.z.sub(0.04), yAboveRoof).mul(
      smoothstep(float(0.04), float(0.20), uDikeHeights.z)
    );

    const nearD0 = smoothstep(float(0.125), float(0.0), d0Dist).mul(reach0);
    const nearD1 = smoothstep(float(0.100), float(0.0), d1Dist).mul(reach1);
    const nearD2 = smoothstep(float(0.100), float(0.0), d2Dist).mul(reach2);
    const dikeGeoProx = clamp(max(nearD0, max(nearD1, nearD2)), 0.0, 1.0);
    const dikeProx = dikeGeoProx.mul(uDikeHeights.w);

    const nearS0 = smoothstep(float(0.086), float(0.0), abs(aRestPos.y.sub(float(SILL_BED_Y[0])))).mul(
      smoothstep(uSillState.x.add(0.08), max(float(0.01), uSillState.x.sub(0.10)), abs(aRestPos.x))
    );
    const nearS1 = smoothstep(float(0.086), float(0.0), abs(aRestPos.y.sub(float(SILL_BED_Y[1])))).mul(
      smoothstep(uSillState.y.add(0.08), max(float(0.01), uSillState.y.sub(0.10)), abs(aRestPos.x))
    );
    const sillGeoProx = clamp(max(nearS0, nearS1), 0.0, 1.0);
    const sillProx = sillGeoProx.mul(uSillState.z);

    const dikeBranch0 = smoothstep(float(0.155), float(0.008), d0Dist).mul(preReach0);
    const dikeBranch1 = smoothstep(float(0.125), float(0.008), d1Dist).mul(preReach1);
    const dikeBranch2 = smoothstep(float(0.125), float(0.008), d2Dist).mul(preReach2);
    const dikeBranchEnv = clamp(max(dikeBranch0, max(dikeBranch1, dikeBranch2)), 0.0, 1.0);

    const sillBranch0 = smoothstep(float(0.125), float(0.008), abs(aRestPos.y.sub(float(SILL_BED_Y[0]))))
      .mul(smoothstep(uSillState.x.add(0.11), max(float(0.02), uSillState.x.sub(0.05)), abs(aRestPos.x)))
      .mul(smoothstep(float(0.08), float(0.24), uSillState.x));
    const sillBranch1 = smoothstep(float(0.125), float(0.008), abs(aRestPos.y.sub(float(SILL_BED_Y[1]))))
      .mul(smoothstep(uSillState.y.add(0.11), max(float(0.02), uSillState.y.sub(0.05)), abs(aRestPos.x)))
      .mul(smoothstep(float(0.08), float(0.24), uSillState.y));
    const sillBranchEnv = clamp(max(sillBranch0, sillBranch1), 0.0, 1.0);

    const onCrownSurface = smoothstep(float(0.35), float(0.80), normalLocal.y).mul(
      smoothstep(float(1.4), float(1.8), aStratum)
    );
    const crownCenterWeight = smoothstep(float(0.68), float(0.05), abs(aRestPos.x));
    const crownBranchEnv = onCrownSurface
      .mul(crownCenterWeight)
      .mul(clamp(uFractureState.x.mul(0.75).add(uFractureState.w.mul(0.60)), 0.0, 1.0));

    const branchEnv = clamp(max(max(dikeBranchEnv, sillBranchEnv), crownBranchEnv), 0.0, 1.0);

    const crackOpen = uFractureState.x;
    const crackHeatDrive = uFractureState.y;
    const crackVal0 = evalBranchingCrackFieldTsl(aRestPos);
    const cEps = float(0.0022);
    const crackValX = evalBranchingCrackFieldTsl(aRestPos.add(vec3(cEps, 0.0, 0.0)));
    const crackValY = evalBranchingCrackFieldTsl(aRestPos.add(vec3(0.0, cEps, 0.0)));
    const crackValZ = evalBranchingCrackFieldTsl(aRestPos.add(vec3(0.0, 0.0, cEps)));

    // Crisp recessed dark cleavage crevices (zero painted bright-tan double outlines!)
    const grooveThresh = clamp(
      float(0.974).sub(branchEnv.mul(float(0.024).add(crackOpen.mul(0.028)))),
      0.920,
      0.982
    );
    const envGate = smoothstep(float(0.06), float(0.24), branchEnv);
    const crackGroove = smoothstep(grooveThresh, float(0.992), crackVal0).mul(envGate);
    const coreThresh = clamp(grooveThresh.add(float(0.022).sub(crackOpen.mul(0.005))), 0.948, 0.996);
    const crackCore = smoothstep(coreThresh, float(0.999), crackVal0).mul(envGate);

    const rootProx = pow(max(float(0.0001), branchEnv), float(2.15));
    const hairlineLocalTemp = clamp(
      crackCore.mul(rootProx).mul(float(0.28).add(crackHeatDrive.mul(0.76)).add(uChamberState.w.mul(0.24))),
      0.0,
      0.86
    );

    const hairlineScorch = smoothstep(grooveThresh.sub(0.028), grooveThresh.add(0.006), crackVal0)
      .mul(branchEnv)
      .mul(clamp(max(crackHeatDrive, uDikeThermal.w.mul(0.85)).add(0.22), 0.0, 1.0));

    const roofProx = smoothstep(float(CHAMBER_ROOF_Y + 0.12), float(CHAMBER_ROOF_Y), aRestPos.y).mul(
      float(0.34).add(uChamberState.x.mul(0.66))
    );

    const charBand = clamp(
      max(
        max(dikeGeoProx.mul(dikeCharGain), sillGeoProx.mul(max(uSillState.z, uDikeThermal.w.mul(0.55)))),
        hairlineScorch.mul(0.88)
      ).mul(float(0.72).add(medGrain.mul(0.42))),
      0.0,
      1.0
    );
    const innerChar = smoothstep(float(0.32), float(0.78), charBand);
    const bakedRustRim = smoothstep(float(0.10), float(0.42), charBand).mul(float(1.0).sub(innerChar));

    const fractureDarken = float(1.0).sub(aFractureMask.mul(0.28));
    const rustBakedAlbedo = mix(
      rockWithSlick,
      vec3(...MINERAL_PALETTE.hematiteRust.rInfLinear).mul(0.32),
      bakedRustRim.mul(0.22).mul(isTuffTier.mul(0.75).add(0.25))
    );
    const scorchedAlbedo = mix(rustBakedAlbedo, vec3(0.012, 0.010, 0.010), innerChar.mul(0.72));

    // Deep recessed dark crevice shadow (normal-map bevel catches light naturally — no painted tan outline!)
    const crackedAlbedo = scorchedAlbedo.mul(float(1.0).sub(crackGroove.mul(0.92)));

    const finalRockAlbedo = mix(
      crackedAlbedo.mul(fractureDarken),
      evalBlackbodyAlbedoTsl(hairlineLocalTemp),
      crackCore.mul(smoothstep(float(0.12), float(0.46), hairlineLocalTemp))
    );

    // Rich incandescent furnace glow inside parted primary fracture throats & active seam lips!
    const wallHeat = clamp(
      max(max(dikeProx, sillProx), roofProx.mul(0.68)).mul(aFractureMask.mul(1.16)),
      0.0,
      1.0
    );
    const wallEmissive = evalBlackbodyEmissiveTsl(clamp(wallHeat.mul(0.84), 0.0, 0.88), float(0.95)).mul(
      float(0.65).add(fineGrain.mul(0.35))
    );
    const hairlineEmissive = evalBlackbodyEmissiveTsl(hairlineLocalTemp, float(1.45)).mul(crackCore);

    stratifiedRockCore.colorNode = finalRockAlbedo;
    stratifiedRockCore.emissiveNode = wallEmissive.add(hairlineEmissive);

    // Combined 3D Micro-Normal: Dual-Scale Rock/Vesicles + Tuff Bedding + Slickensides + Beveled Crack Lips
    const rockNormalPos = mix(
      rotPos,
      vec3(aRestPos.x.mul(0.85), yBed.mul(2.4), aRestPos.z.mul(0.85)),
      isTuffTier
    );
    const nBase = normalize(normalLocal);
    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);

    const sc1 = mix(float(24.0), float(30.0), isTuffTier);
    const e1 = float(0.16).div(sc1);
    const c1 = mineralToothFbm(rockNormalPos.add(k1.mul(e1)), sc1);
    const c2 = mineralToothFbm(rockNormalPos.add(k2.mul(e1)), sc1);
    const c3 = mineralToothFbm(rockNormalPos.add(k3.mul(e1)), sc1);
    const c4 = mineralToothFbm(rockNormalPos.add(k4.mul(e1)), sc1);
    const g1 = k1.mul(c1).add(k2.mul(c2)).add(k3.mul(c3)).add(k4.mul(c4)).mul(1.5625);

    const sc2 = mix(float(86.0), float(78.0), isTuffTier);
    const e2 = float(0.16).div(sc2);
    const pFine = rockNormalPos.add(vec3(4.1, 7.3, 2.9));
    const f1 = mineralToothFbm(pFine.add(k1.mul(e2)), sc2);
    const f2 = mineralToothFbm(pFine.add(k2.mul(e2)), sc2);
    const f3 = mineralToothFbm(pFine.add(k3.mul(e2)), sc2);
    const f4 = mineralToothFbm(pFine.add(k4.mul(e2)), sc2);
    const s1 = smoothstep(float(0.48), float(0.80), f1);
    const s2 = smoothstep(float(0.48), float(0.80), f2);
    const s3 = smoothstep(float(0.48), float(0.80), f3);
    const s4 = smoothstep(float(0.48), float(0.80), f4);
    const g2 = k1.mul(s1).add(k2.mul(s2)).add(k3.mul(s3)).add(k4.mul(s4)).mul(1.5625);

    const gCrackRaw = vec3(
      crackValX.sub(crackVal0),
      crackValY.sub(crackVal0),
      crackValZ.sub(crackVal0)
    ).div(cEps);
    const crackBevelMask = smoothstep(grooveThresh.sub(0.020), grooveThresh.add(0.022), crackVal0).mul(envGate);
    const gCrack = gCrackRaw.mul(crackBevelMask).mul(float(0.11).add(crackOpen.mul(0.09)));

    const slickSlopeZ = cos(aRestPos.z.mul(185.0).add(medGrain.mul(4.5))).mul(0.32).mul(aSlipMask);
    const bedLedgeY = bedFine.sub(0.5).mul(0.36).mul(isTuffTier);

    const rockGrad = g1
      .mul(mix(float(0.52), float(0.36), isTuffTier))
      .add(g2.mul(mix(float(0.50), float(0.34), isTuffTier)))
      .add(vec3(float(0.0), bedLedgeY, slickSlopeZ))
      .sub(gCrack);
    const tanRockGrad = rockGrad.sub(nBase.mul(dot(rockGrad, nBase)));
    stratifiedRockCore.normalNode = transformNormalToView(normalize(nBase.sub(tanRockGrad)));

    stratifiedRockCore.roughnessNode = clamp(
      mix(float(0.87), float(0.79), isTuffTier)
        .add(pitMask.mul(0.10).mul(float(1.0).sub(isTuffTier)))
        .sub(coarseRock.mul(0.07))
        .sub(innerChar.mul(0.20))
        .sub(fiammeMask.mul(0.32).mul(isTuffTier))
        .sub(slickSheen.mul(0.16))
        .sub(mineralFleck.mul(0.38).mul(float(1.0).sub(isTuffTier))),
      0.38,
      0.96
    );
  }

  // -------------------------------------------------------------------------
  // 5b. Roof-Stoped Dark Vesicular Basalt Xenoliths Immersed in Molten Bath
  //     Dark angular vesicular basalt clasts with a tight cherry-amber molten
  //     meniscus strictly along their submerged bottom rim & fine thermal cracks!
  // -------------------------------------------------------------------------
  const xenolithBasalt = new THREE.MeshStandardNodeMaterial({
    metalness: 0.06,
    roughness: 0.76,
    envMapIntensity: 0.92,
  });
  {
    const rotP = rotateIrrational3D(positionLocal);
    const grain = mineralToothFbm(rotP, float(22.0));
    const ves = smoothstep(float(0.62), float(0.84), mineralToothFbm(rotP.add(vec3(2.1, 5.4, 3.3)), float(52.0)));
    const xenoCrack = smoothstep(float(0.955), float(0.995), evalBranchingCrackFieldTsl(positionLocal.mul(2.4)));

    // Strictly dark basalt body on camera-facing facets; glowing melt meniscus ONLY on underside & micro-cracks!
    const nW = normalize(normalWorld);
    const undersideRim = smoothstep(float(-0.15), float(-0.78), nW.y);
    const rimWet = clamp(
      undersideRim.mul(0.56).add(xenoCrack.mul(0.54)).mul(float(0.55).add(uChamberState.x.mul(0.45))),
      0.0,
      0.66
    );

    const rockBase = mix(
      vec3(0.018, 0.017, 0.019),
      vec3(...MINERAL_PALETTE.rawUmber.rInfLinear).mul(0.30),
      grain
    ).mul(float(1.0).sub(ves.mul(0.50)));

    xenolithBasalt.colorNode = mix(
      rockBase,
      evalBlackbodyAlbedoTsl(rimWet),
      smoothstep(float(0.28), float(0.64), rimWet).mul(0.55)
    );
    xenolithBasalt.emissiveNode = evalBlackbodyEmissiveTsl(rimWet, float(0.92));
    xenolithBasalt.roughnessNode = mix(float(0.80), float(0.24), smoothstep(float(0.32), float(0.65), rimWet));
    xenolithBasalt.normalNode = perturbRockNormalDual(
      normalLocal,
      rotP,
      float(18.0),
      float(0.46),
      float(48.0),
      float(0.36)
    );
  }

  // -------------------------------------------------------------------------
  // 6. Heavy Dark-Crusted Silicate Lava-Lake Crucible (Visible Through Quartz)
  //    Modeled after real Halema'uma'u / Erta Ale basaltic magma reservoirs:
  //    ~65% heavy dark charcoal-garnet crust plates slowly overturning & parting
  //    along crisp branching incandescent triple-junction rifts (cinnabar -> realgar
  //    -> golden core strictly inside open seams — ZERO vertical fireplace flames!).
  // -------------------------------------------------------------------------
  const chamberMagma = new THREE.MeshStandardNodeMaterial({
    metalness: 0.12,
    roughness: 0.26,
    envMapIntensity: 1.35,
  });
  {
    const wx = positionWorld.x;
    const wyNorm = clamp(positionWorld.y.add(0.58).div(0.36), 0.0, 1.0);
    const wz = positionWorld.z;

    // Slow, heavy isotropic overturning drift (zero high-frequency vertical cosine curtains!)
    const convRate = float(0.032).add(uChamberState.x.mul(0.038)).add(uChamberState.w.mul(0.030));
    const vxRoll = sin(positionWorld.y.mul(5.2)).mul(0.18).add(wx.mul(wyNorm.sub(0.45)).mul(0.16));
    const vyRoll = cos(wx.mul(4.4)).mul(0.12).mul(float(1.0).sub(abs(wyNorm.mul(2.0).sub(1.0)).mul(0.5)));
    const flowVel = vec3(vxRoll, vyRoll, cos(wx.mul(5.0)).mul(0.08));

    const cycle = uTime.mul(convRate);
    const phA = fract(cycle);
    const phB = fract(cycle.add(0.5));
    const blendB = float(1.0).sub(abs(phA.mul(2.0).sub(1.0)));

    // Isotropic 3D coordinates (slightly broader horizontally like heavy floating lava-lake plates!)
    const baseP = rotateIrrational3D(vec3(wx.mul(1.35), positionWorld.y.mul(1.55), wz.mul(1.45)));
    const pAdvA = baseP.sub(flowVel.mul(phA));
    const pAdvB = baseP.sub(flowVel.mul(phB)).add(vec3(4.37, 2.91, 7.13));

    const macroA = mineralToothFbm(pAdvA, float(3.4));
    const macroB = mineralToothFbm(pAdvB, float(3.4));
    const cellMacro = mix(macroA, macroB, blendB);

    const warpA = pAdvA.add(vec3(macroA.mul(0.34), macroA.mul(0.28).add(1.9), 3.1));
    const warpB = pAdvB.add(vec3(macroB.mul(0.34), macroB.mul(0.28).add(1.9), 3.1));
    const medA = mineralToothFbm(warpA, float(6.8));
    const medB = mineralToothFbm(warpB, float(6.8));
    const cellMed = mix(medA, medB, blendB);

    const fineGrain = mineralToothFbm(baseP.add(vec3(cellMed.mul(0.28), 2.1, 5.4)), float(18.0));

    // Heavy 3D viscous pillow heave behind the quartz pane (bounded +/-10mm)
    const onGlassFace = smoothstep(float(0.36), float(0.49), abs(positionLocal.z));
    const innerWindow = smoothstep(float(0.71), float(0.56), abs(positionLocal.x)).mul(
      smoothstep(float(0.20), float(0.09), abs(positionLocal.y))
    );
    const billowWave = cellMacro.sub(0.5).mul(0.014);
    chamberMagma.positionNode = positionLocal.add(
      normalize(normalLocal).mul(billowWave.mul(onGlassFace).mul(innerWindow))
    );

    // Variance-normalized polygonal lava-lake rift network:
    // Because 3-octave trilinear FBM clusters in [0.35, 0.65] around 0.50, scaling |fbm - 0.5| * 5.8
    // maps plate interiors cleanly to 0.0 (broad dark basaltic slag rafts!) and zero-crossing divergent
    // seams to 1.0 (crisp glowing magma channels!).
    const ridgePrimary = clamp(float(1.0).sub(abs(cellMacro.sub(0.5)).mul(5.6)), 0.0, 1.0);
    const ridgeSecondary = clamp(float(1.0).sub(abs(cellMed.sub(0.5)).mul(6.2)), 0.0, 1.0);
    const riftNetwork = clamp(
      max(ridgePrimary, ridgeSecondary.mul(0.76)).add(fineGrain.sub(0.5).mul(0.14)),
      0.0,
      1.0
    );

    // Subtle feeder-throat glow right under the 3 dikes (x = 0, ±0.35 near chamber ceiling) & piston squeeze rim
    const d0Feed = exp(wx.mul(wx).mul(-28.0));
    const d1Feed = exp(wx.add(0.35).mul(wx.add(0.35)).mul(-36.0));
    const d2Feed = exp(wx.sub(0.35).mul(wx.sub(0.35)).mul(-36.0));
    const throatUpwell = max(d0Feed, max(d1Feed, d2Feed).mul(0.75)).mul(smoothstep(float(0.62), float(1.0), wyNorm));
    const pistonSqueezeRim = smoothstep(float(0.16), float(0.0), wyNorm).mul(
      float(0.22).add(uChamberState.x.mul(0.28)).add(uChamberState.w.mul(0.26))
    );
    const wallChill = smoothstep(float(0.52), float(0.71), abs(wx));

    // ~65% heavy dark obsidian-garnet crust plates parted by branching crimson-to-amber magma channels!
    const openDrive = uChamberState.x.mul(0.14).add(uChamberState.w.mul(0.18)).add(throatUpwell.mul(0.16)).sub(wallChill.mul(0.16));
    const riftThresh = clamp(float(0.74).sub(openDrive), 0.48, 0.84);

    const garnetAureole = smoothstep(riftThresh.sub(0.22), riftThresh.add(0.02), riftNetwork);
    const moltenSeam = smoothstep(riftThresh.sub(0.02), riftThresh.add(0.16), riftNetwork);
    const whiteHotHeart = smoothstep(riftThresh.add(0.14), float(0.98), riftNetwork);

    // 1. Heavy dark charcoal-obsidian & pewter slag plates (~60-70% of chamber window!)
    const plateTemp = clamp(
      float(0.04)
        .add(uChamberState.x.mul(0.05))
        .add(pistonSqueezeRim.mul(0.38))
        .add(fineGrain.sub(0.5).mul(0.05))
        .sub(wallChill.mul(0.05)),
      0.015,
      0.22
    );
    // 2. Deep cherry-crimson conduction halo along subducting plate edges
    const aureoleTemp = clamp(
      float(0.28).add(uChamberState.x.mul(0.16)).add(pistonSqueezeRim.mul(0.30)),
      0.20,
      0.48
    );
    // 3. Viscous cinnabar-to-realgar-to-gold silicate melt inside parted seams
    const seamTemp = clamp(
      float(0.54)
        .add(uChamberState.x.mul(0.22))
        .add(uChamberState.w.mul(0.14))
        .add(whiteHotHeart.mul(0.22))
        .add(throatUpwell.mul(0.14))
        .add(pistonSqueezeRim.mul(0.20))
        .sub(wallChill.mul(0.12)),
      0.42,
      0.92
    );

    const withAureole = mix(plateTemp, aureoleTemp, clamp(max(garnetAureole, pistonSqueezeRim.mul(0.85)), 0.0, 1.0));
    const cellHeat = mix(withAureole, seamTemp, moltenSeam);

    // Subtle silvery-pewter sheen on dark lava-lake crust rafts catching studio softbox light through quartz!
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nDotV = clamp(abs(dot(normalize(normalWorld), viewDir)), 0.0, 1.0);
    const raftFresnel = pow(max(float(0.0001), float(1.0).sub(nDotV)), float(2.4));
    const raftSheenMask = float(1.0).sub(moltenSeam).mul(smoothstep(float(0.28), float(0.05), cellHeat));
    const raftPewter = vec3(0.048, 0.050, 0.058).mul(float(0.65).add(raftFresnel.mul(0.85)));

    chamberMagma.colorNode = mix(evalBlackbodyAlbedoTsl(cellHeat), raftPewter, raftSheenMask.mul(0.55));
    chamberMagma.emissiveNode = evalBlackbodyEmissiveTsl(cellHeat, float(1.28));
    chamberMagma.roughnessNode = clamp(
      mix(float(0.34), evalMagmaRoughnessTsl(cellHeat), moltenSeam),
      0.16,
      0.54
    );
    chamberMagma.normalNode = perturbNormal3DFbm(
      normalLocal,
      warpA.add(vec3(riftNetwork.mul(0.35), 0.0, 0.0)),
      float(8.5),
      mix(float(0.46), float(0.20), moltenSeam)
    );
  }

  // -------------------------------------------------------------------------
  // 7. Dynamic Magma Intrusion Material Factory (Vertical Dikes & Horizontal Sills)
  //    Poiseuille channel-to-wall thermal profile (`aMarginCoord`) with dark chilled
  //    glassy selvage margins against cold rock walls & incandescent core rifts!
  // -------------------------------------------------------------------------
  function createIntrusionMaterial(isSill: boolean): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial({
      metalness: 0.14,
      roughness: 0.22,
      envMapIntensity: 1.68,
    });

    const aMarginCoord = attribute('aMarginCoord', 'float'); // 0 = hot centerline, 1 = cold rock wall
    const coreTempNode = isSill ? uSillState.z : uDikeThermal.x;
    const skinTempNode = isSill ? uSillState.z.mul(0.84) : uDikeThermal.y;
    const reCrackNode = isSill ? uSillState.w : uDikeThermal.z;
    const quenchedNode = uDikeThermal.w;

    const flowCrawl = uTime.mul(float(0.045).add(skinTempNode.mul(0.18)));
    const poiseuilleLag = aMarginCoord.mul(aMarginCoord).mul(0.060);
    const flowOffset = isSill
      ? vec3(abs(positionWorld.x).sub(flowCrawl).add(poiseuilleLag), positionWorld.y.mul(1.1), positionWorld.z)
      : vec3(positionWorld.x.mul(1.1), positionWorld.y.sub(flowCrawl).add(poiseuilleLag), positionWorld.z);

    const rotFlow = rotateIrrational3D(flowOffset);
    const fbmMacro = mineralToothFbm(rotFlow, float(4.0));
    const warpPos = rotFlow.add(vec3(fbmMacro.mul(0.38), fbmMacro.mul(0.32).add(3.2), 5.1));
    const fbmMed = mineralToothFbm(warpPos, float(6.8));
    const fbmCrisp = mineralToothFbm(warpPos.add(vec3(2.7, 5.1, 1.9)), float(18.0));

    const raftField = fbmMacro.mul(0.50).add(fbmMed.mul(0.36)).add(fbmCrisp.mul(0.14));
    const quenchRidge = float(1.0).sub(abs(fbmMed.mul(2.0).sub(1.0)));

    // Strong glassy chilled selvage margin right where magma contacts cold basalt/tuff walls!
    const wallChill = pow(clamp(aMarginCoord, 0.0, 1.0), float(1.25)).mul(0.56);
    const mouthAirChill = smoothstep(float(0.34), float(0.55), abs(positionWorld.z)).mul(0.18);
    const centerHotCore = float(1.0).sub(aMarginCoord.mul(0.80));

    const tearDrive = clamp(
      skinTempNode
        .mul(0.56)
        .add(reCrackNode.mul(0.62))
        .add(uChamberState.w.mul(0.42))
        .add(centerHotCore.mul(0.24).mul(skinTempNode))
        .sub(quenchedNode.mul(0.68)),
      0.0,
      1.0
    );
    // Smooth thermal conduction transition across crust islands (no binary stencil!)
    const riftThresh = clamp(float(0.70).sub(tearDrive.mul(0.38)), 0.30, 0.78);
    const liquidRiftMask = smoothstep(riftThresh.sub(0.10), riftThresh.add(0.14), raftField);

    const reCrackVein = smoothstep(
      float(0.80).sub(reCrackNode.mul(0.20)),
      float(0.95).sub(reCrackNode.mul(0.10)),
      quenchRidge
    ).mul(smoothstep(float(0.04), float(0.28), max(coreTempNode, reCrackNode)));

    const crustIslandTemp = clamp(
      skinTempNode
        .mul(0.28)
        .sub(wallChill)
        .sub(mouthAirChill)
        .sub(quenchedNode.mul(0.20))
        .add(fbmCrisp.sub(0.5).mul(0.08)),
      0.0,
      0.28
    );
    const channelTemp = clamp(
      max(coreTempNode.mul(0.90), max(skinTempNode.add(0.18), reCrackNode.mul(0.96)))
        .sub(wallChill.mul(0.55))
        .add(fbmMed.sub(0.5).mul(0.20))
        .add(fbmCrisp.sub(0.5).mul(0.08)),
      0.0,
      0.96
    );
    const riftStrength = clamp(
      max(
        liquidRiftMask.mul(float(0.55).add(tearDrive.mul(0.45))),
        reCrackVein.mul(float(0.80).add(reCrackNode.mul(0.20)))
      ),
      0.0,
      1.0
    );
    const finalTemp = mix(crustIslandTemp, channelTemp, riftStrength);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nDotV = clamp(abs(dot(normalize(normalWorld), viewDir)), 0.0, 1.0);
    const grazeFresnel = pow(max(float(0.0001), float(1.0).sub(nDotV)), float(2.5));
    const silveryWindow = smoothstep(float(0.04), float(0.24), finalTemp)
      .mul(smoothstep(float(0.50), float(0.22), finalTemp))
      .mul(float(1.0).sub(riftStrength.mul(0.75)));
    const pewterSheen = vec3(0.056, 0.060, 0.070).mul(float(0.68).add(grazeFresnel.mul(0.85)));

    const baseAlbedo = evalBlackbodyAlbedoTsl(finalTemp);
    const baseRough = evalMagmaRoughnessTsl(finalTemp);
    const obsidianRaftBoost = smoothstep(float(0.26), float(0.04), finalTemp).mul(float(1.0).sub(riftStrength));
    const finalRough = clamp(
      mix(baseRough, float(0.145), obsidianRaftBoost).sub(silveryWindow.mul(0.07)),
      0.13,
      0.54
    );

    mat.colorNode = mix(baseAlbedo, pewterSheen, silveryWindow.mul(0.60));
    mat.emissiveNode = evalBlackbodyEmissiveTsl(finalTemp, float(1.42));
    mat.roughnessNode = finalRough;
    mat.normalNode = perturbNormal3DFbm(
      normalLocal,
      rotFlow,
      float(10.5),
      mix(float(0.32), float(0.18), obsidianRaftBoost)
    );

    return mat;
  }

  const dikeMagma = createIntrusionMaterial(false);
  const sillMagma = createIntrusionMaterial(true);

  // -------------------------------------------------------------------------
  // 8. Continuous Wrap-Around Viscoplastic Pahoehoe Lava Mantle Material
  //    - True transverse U-shaped arcuate pahoehoe rope festoons (ZERO vertical woodgrain stripes!)
  //    - Continuous 5-zone volcanic cooling gradient:
  //        Incandescent pale-gold rift core -> realgar amber -> cinnabar vermilion ->
  //        deep cherry-garnet thermal conduction aureole -> satin silvery-pewter & dark obsidian crust!
  //    - Chilled obsidian levee rims grounding every lobe cleanly onto the cold stone!
  // -------------------------------------------------------------------------
  const pahoehoeLobe = new THREE.MeshStandardNodeMaterial({
    metalness: 0.22,
    roughness: 0.22,
    envMapIntensity: 1.82,
  });
  {
    const aLavaThermal = attribute('aLavaThermal', 'vec4'); // (coreTemp, crustTemp, strainTear, crustThickness)
    const aLavaKinematics = attribute('aLavaKinematics', 'vec4'); // (velU, velS, flowPhase, thickness)
    const aLavaRest = attribute('aLavaRest', 'vec3');

    const coreTemp = clamp(aLavaThermal.x, 0.0, 1.0);
    const crustTemp = clamp(aLavaThermal.y, 0.0, 1.0);
    const strainTear = clamp(aLavaThermal.z, 0.0, 1.0);
    const crustSkin = clamp(aLavaThermal.w, 0.0, 1.0);
    const flowPhase = clamp(aLavaKinematics.z, 0.0, 3.2);
    const thickness = clamp(aLavaKinematics.w, 0.0, 0.09);

    // Tight chilled contact levee rim (< 9 mm) so tongues stay crisp & rich rather than wide blurry black borders!
    const leveeWarmth = smoothstep(float(0.0014), float(0.0092), thickness);
    const centerBell = smoothstep(float(0.005), float(0.036), thickness);

    const rotLavaPos = rotateIrrational3D(aLavaRest);
    const macroWarp = mineralToothFbm(rotLavaPos.mul(1.15), float(4.2));
    const microWarp = mineralToothFbm(rotLavaPos.add(vec3(macroWarp.mul(0.26), 3.1, 5.7)), float(15.5));
    const fineCrustDetail = mineralToothFbm(rotLavaPos.add(vec3(7.4, 2.2, 9.1)), float(42.0));

    // Transverse U-shaped convex-downstream arcuate pahoehoe ropes:
    // Center of each thick tongue bows ~1.7 rad downstream ahead of its chilled levees
    const ropeFormStrength = clamp(
      float(0.46).add(crustSkin.mul(0.42)).add(float(1.0).sub(crustTemp).mul(0.28)),
      0.38,
      1.0
    );
    const isCrestSurf = smoothstep(float(0.42), float(0.82), abs(normalLocal.y));

    const distNearestSeam = min(abs(aLavaRest.x), abs(abs(aLavaRest.x).sub(0.35)));
    const crestArcCoord = distNearestSeam.mul(26.0).add(abs(aLavaRest.z.sub(0.16)).mul(24.0));
    const faceArcCoord = aLavaRest.y.negate().mul(38.0).sub(centerBell.mul(1.85));

    const downstreamCoord = mix(faceArcCoord, crestArcCoord, isCrestSurf);
    const cordPhase = downstreamCoord
      .sub(flowPhase.mul(1.25))
      .add(macroWarp.mul(2.2))
      .add(microWarp.mul(0.70));

    const ropyRidge = sin(cordPhase).mul(0.5).add(0.5);
    // Sharpened stretched crease between ropy folds so U-shaped rope grooves glow crisply!
    const ropyTrough = pow(max(float(0.0001), float(1.0).sub(ropyRidge)), float(1.65));
    const microCord = sin(cordPhase.mul(2.3).add(microWarp.mul(2.2))).mul(0.5).add(0.5);

    const crazeCoord = rotLavaPos.mul(1.32).add(vec3(macroWarp.mul(0.24), microWarp.mul(0.12), 2.3));
    const plateFieldA = mineralToothFbm(crazeCoord, float(6.8));
    const plateFieldB = mineralToothFbm(crazeCoord.mul(1.60).add(vec3(4.7, 2.1, 8.3)), float(13.5));
    // Variance-normalized polygonal crust-plate seams so plate interiors stay genuinely dark & sculptural!
    const crackLineA = clamp(float(1.0).sub(abs(plateFieldA.sub(0.5)).mul(5.4)), 0.0, 1.0);
    const crackLineB = clamp(float(1.0).sub(abs(plateFieldB.sub(0.5)).mul(5.8)), 0.0, 1.0);
    const polyCrack = clamp(
      max(crackLineA, crackLineB.mul(0.84)).add(fineCrustDetail.sub(0.5).mul(0.16)),
      0.0,
      1.0
    );

    // Crisp-yet-thermally-haloed crust tearing + glowing U-shaped ropy pahoehoe creases!
    const tearSignal = polyCrack
      .mul(0.56)
      .add(ropyTrough.mul(0.36))
      .add(microWarp.mul(0.12))
      .mul(float(0.38).add(leveeWarmth.mul(0.62)));

    const tearCenter = clamp(
      float(0.66).sub(strainTear.mul(0.26)).sub(crustTemp.mul(0.18)).add(crustSkin.mul(0.12)),
      0.30,
      0.82
    );
    const thermalAureole = smoothstep(tearCenter.sub(0.12), tearCenter.add(0.03), tearSignal).mul(
      smoothstep(float(0.03), float(0.18), max(coreTemp, strainTear))
    );
    const moltenRiftCore = smoothstep(tearCenter.add(0.01), tearCenter.add(0.11), tearSignal).mul(
      smoothstep(float(0.05), float(0.22), max(strainTear, crustTemp))
    );

    const crazeLo = clamp(float(0.84).sub(strainTear.mul(0.14)), 0.70, 0.90);
    const coolingCraze = smoothstep(crazeLo, crazeLo.add(0.068), polyCrack)
      .mul(smoothstep(float(0.08), float(0.36), crustSkin))
      .mul(smoothstep(float(0.06), float(0.28), max(coreTemp, strainTear)))
      .mul(leveeWarmth);

    const aureoleWeight = clamp(max(thermalAureole, coolingCraze.mul(0.90)), 0.0, 1.0);
    const coreWeight = clamp(max(moltenRiftCore, coolingCraze.mul(0.62)), 0.0, 1.0);

    // 1. Solidifying outer crust plate temperature (dark pewter/obsidian rope crowns vs cherry rope troughs!)
    const cordCrownChill = ropyRidge.mul(0.80).add(microCord.mul(0.20)).mul(ropeFormStrength).mul(0.42);
    const solidSkinDrop = smoothstep(float(0.16), float(0.72), crustSkin).mul(0.26);
    const plateTemp = clamp(
      crustTemp
        .mul(float(0.20).add(leveeWarmth.mul(0.44)))
        .sub(cordCrownChill)
        .sub(solidSkinDrop)
        .add(ropyTrough.mul(max(crustTemp, coreTemp.mul(0.65))).mul(0.34).mul(leveeWarmth))
        .add(fineCrustDetail.sub(0.5).mul(0.06)),
      0.0,
      0.46
    );

    // 2. Crisp cherry-crimson / dark garnet conduction rim hugging torn crust-plate edges
    const rimConductionTemp = clamp(
      max(coreTemp.mul(0.58), crustTemp.mul(0.74))
        .add(strainTear.mul(0.22))
        .mul(float(0.50).add(leveeWarmth.mul(0.50))),
      0.22,
      0.66
    );

    // 3. Blazing fluid realgar-to-pale-gold magma inside open rifts & U-shaped rope creases
    const moltenConvection = macroWarp.mul(0.48).add(microWarp.mul(0.34)).add(ropyTrough.mul(0.18));
    const hotFilamentBoost = smoothstep(float(0.52), float(0.86), moltenConvection).mul(0.22);
    const innerCoreTemp = clamp(
      max(coreTemp.mul(0.92), max(plateTemp.add(0.34), strainTear.mul(0.94)))
        .mul(float(0.68).add(strainTear.mul(0.28)))
        .add(hotFilamentBoost)
        .sub(ropyRidge.mul(0.10)),
      0.28,
      0.99
    );

    const withAureole = mix(plateTemp, rimConductionTemp, aureoleWeight);
    const finalTemp = mix(withAureole, innerCoreTemp, coreWeight).mul(float(0.34).add(leveeWarmth.mul(0.66)));

    // --- SATIN SILVERY-PEWTER BASALTIC GLASS PELLICLE ON COOLED ROPE CROWNS ---
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nDotV = clamp(abs(dot(normalize(normalWorld), viewDir)), 0.0, 1.0);
    const grazeFresnel = pow(max(float(0.0001), float(1.0).sub(nDotV)), float(2.2));

    const pellicleMask = smoothstep(float(0.06), float(0.36), crustSkin.add(float(1.0).sub(crustTemp).mul(0.38)))
      .mul(smoothstep(float(0.46), float(0.14), finalTemp))
      .mul(float(1.0).sub(coreWeight.mul(0.92)))
      .mul(float(0.42).add(ropyRidge.mul(0.58)));

    const pewterSilver = vec3(0.072, 0.076, 0.088);
    const bronzeIridescence = vec3(0.088, 0.070, 0.056);
    const glassSheenAlbedo = mix(pewterSilver, bronzeIridescence, smoothstep(float(0.25), float(0.75), microWarp)).mul(
      float(0.72).add(grazeFresnel.mul(1.02))
    );

    const baseBlackbody = evalBlackbodyAlbedoTsl(finalTemp);
    const darkObsidian = vec3(0.014, 0.016, 0.020);
    const withPellicle = mix(baseBlackbody, glassSheenAlbedo, pellicleMask.mul(0.76));
    const cooledDeepen = smoothstep(float(0.74), float(0.98), crustSkin)
      .mul(smoothstep(float(0.12), float(0.02), finalTemp))
      .mul(float(1.0).sub(grazeFresnel.mul(0.65)))
      .mul(float(1.0).sub(ropyRidge.mul(0.35)));
    pahoehoeLobe.colorNode = mix(withPellicle, darkObsidian, cooledDeepen.mul(0.48)).mul(
      float(0.76).add(leveeWarmth.mul(0.24))
    );

    pahoehoeLobe.emissiveNode = evalBlackbodyEmissiveTsl(finalTemp, float(1.78));

    const baseRough = evalMagmaRoughnessTsl(finalTemp);
    const glassCordGloss = smoothstep(float(0.36), float(0.05), finalTemp)
      .mul(float(1.0).sub(coreWeight))
      .mul(ropyRidge);
    const clinkerRough = ropyTrough
      .mul(crustSkin)
      .mul(0.20)
      .add(fineCrustDetail.mul(0.10).mul(float(1.0).sub(coreWeight)));
    pahoehoeLobe.roughnessNode = clamp(
      mix(baseRough, float(0.14), glassCordGloss.mul(0.85)).add(clinkerRough),
      0.13,
      0.58
    );
    pahoehoeLobe.metalnessNode = clamp(
      float(0.06).add(pellicleMask.mul(0.28)).add(glassCordGloss.mul(0.12)),
      0.06,
      0.38
    );

    // Crisp transverse pahoehoe rope fold normals + crust-plate tear bevels
    const nBase = normalize(normalLocal);
    const cordSlope = cos(cordPhase).mul(ropeFormStrength).mul(float(0.48).add(crustSkin.mul(0.26)));
    const microSlope = cos(cordPhase.mul(2.3).add(microWarp.mul(2.2))).mul(ropeFormStrength).mul(0.18);

    const k1 = vec3(1.0, -1.0, -1.0);
    const k2 = vec3(-1.0, -1.0, 1.0);
    const k3 = vec3(-1.0, 1.0, -1.0);
    const k4 = vec3(1.0, 1.0, 1.0);
    const scR = float(28.0);
    const eR = float(0.16).div(scR);
    const gTex = k1
      .mul(mineralToothFbm(rotLavaPos.add(k1.mul(eR)), scR))
      .add(k2.mul(mineralToothFbm(rotLavaPos.add(k2.mul(eR)), scR)))
      .add(k3.mul(mineralToothFbm(rotLavaPos.add(k3.mul(eR)), scR)))
      .add(k4.mul(mineralToothFbm(rotLavaPos.add(k4.mul(eR)), scR)))
      .mul(1.5625)
      .mul(mix(float(0.18), float(0.42), float(1.0).sub(coreWeight)));

    const cordGrad = vec3(
      macroWarp.sub(0.5).mul(cordSlope).mul(0.55),
      mix(cordSlope.add(microSlope).mul(0.82), float(0.0), isCrestSurf),
      mix(float(0.0), cordSlope.add(microSlope).mul(0.82), isCrestSurf)
    );
    const totalLavaGrad = gTex.add(cordGrad);
    const tanLavaGrad = totalLavaGrad.sub(nBase.mul(dot(totalLavaGrad, nBase)));
    pahoehoeLobe.normalNode = transformNormalToView(normalize(nBase.sub(tanLavaGrad)));
  }

  // -------------------------------------------------------------------------
  // 8b. Dislodged Angular Basalt & Yellow-Ochre Tuff Spall Chips (1 Draw Call)
  // -------------------------------------------------------------------------
  const rockChip = new THREE.MeshStandardNodeMaterial({
    metalness: 0.04,
    roughness: 0.86,
    envMapIntensity: 0.85,
  });
  {
    const aChipTone = attribute('aChipTone', 'float');
    const grain = mineralToothFbm(positionGeometry, float(6.5));
    const basaltChipCol = mix(
      vec3(0.032, 0.032, 0.035),
      vec3(...MINERAL_PALETTE.rawUmber.rInfLinear).mul(0.45),
      grain
    );
    const tuffChipCol = mix(
      vec3(...MINERAL_PALETTE.yellowOchre.rInfLinear).mul(0.68),
      vec3(...MINERAL_PALETTE.burntSienna.rInfLinear).mul(0.55),
      grain
    );
    rockChip.colorNode = mix(basaltChipCol, tuffChipCol, clamp(aChipTone, 0.0, 1.0));
  }

  // -------------------------------------------------------------------------
  // 9. Ballistic Molten Spatter Droplets & Cooling Cinders (1 Draw Call)
  //    Smooth rounded droplets with white-gold incandescent core -> cherry -> dark cinder
  // -------------------------------------------------------------------------
  const emberSpark = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
  });
  {
    const aEmberHeat = attribute('aEmberHeat', 'float');
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nDotV = clamp(abs(dot(normalize(normalWorld), viewDir)), 0.0, 1.0);
    // Hot core at center of droplet, cooling slightly faster at grazing droplet skin!
    const localT = clamp(aEmberHeat.mul(float(0.68).add(nDotV.mul(0.38))), 0.0, 1.0);
    const c = evalBlackbodyAlbedoTsl(localT).add(evalBlackbodyEmissiveTsl(localT, float(1.95)));
    emberSpark.colorNode = c;
    emberSpark.opacityNode = smoothstep(float(0.015), float(0.16), aEmberHeat).mul(
      smoothstep(float(0.05), float(0.42), nDotV)
    );
  }

  // -------------------------------------------------------------------------
  // 10. Subtle Backlit Volcanic Mineral-Vapor / Heat-Shimmer Plumes (1 Draw Call)
  //     Restrained gossamer mineral fume (max opacity ~0.042) catching warm realgar
  //     under-illumination right above active molten fissures, fading softly upward.
  // -------------------------------------------------------------------------
  const volcanicFume = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
  });
  {
    const aFumeMeta = attribute('aFumeMeta', 'vec2'); // x = densityEnv, y = underlitHeat
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nW = normalize(normalWorld);
    const nDotV = clamp(abs(dot(nW, viewDir)), 0.0, 1.0);

    // Grazing-faded soft 3D volumetric wisp (zero hard sphere edges from any 360° angle!)
    const limbSoft = pow(max(float(0.0001), nDotV), float(2.35));
    const wispNoise = mineralToothFbm(
      rotateIrrational3D(positionWorld.mul(5.8)).sub(vec3(0.0, uTime.mul(0.45), 0.0)),
      float(2.4)
    );
    const wispFilaments = smoothstep(float(0.32), float(0.78), wispNoise);

    // Bottom-lit by the glowing lava fissure below, cooling into faint warm kaolin-slate vapor above
    const bottomGlow = smoothstep(float(0.55), float(-0.65), nW.y).mul(clamp(aFumeMeta.y, 0.0, 1.0));
    const mineralVapor = mix(
      vec3(...MINERAL_PALETTE.rawUmber.rInfLinear).mul(0.42),
      vec3(...MINERAL_PALETTE.warmKaolin.rInfLinear).mul(0.38),
      wispFilaments
    );
    const warmUnderlight = mix(
      vec3(...MINERAL_PALETTE.cinnabarVermilion.rInfLinear),
      vec3(...MINERAL_PALETTE.realgarAmber.rInfLinear),
      float(0.55)
    ).mul(1.25);

    volcanicFume.colorNode = mix(mineralVapor, warmUnderlight, bottomGlow.mul(0.78));
    volcanicFume.opacityNode = clamp(
      aFumeMeta.x.mul(limbSoft).mul(float(0.42).add(wispFilaments.mul(0.58))).mul(0.044),
      0.0,
      0.048
    );
  }

  void pCalcite;

  return {
    forgedPressIron,
    machinedThreadSteel,
    satinBrass,
    gaugeDial,
    quartzGlass,
    stratifiedRockCore,
    xenolithBasalt,
    chamberMagma,
    dikeMagma,
    sillMagma,
    pahoehoeLobe,
    rockChip,
    emberSpark,
    volcanicFume,
    uTime,
    uChamberState,
    uDikeHeights,
    uDikeThermal,
    uSillState,
    uFractureState,
    uHoverState,
    dispose: () => {
      forgedPressIron.dispose();
      machinedThreadSteel.dispose();
      satinBrass.dispose();
      gaugeDial.dispose();
      quartzGlass.dispose();
      stratifiedRockCore.dispose();
      xenolithBasalt.dispose();
      chamberMagma.dispose();
      dikeMagma.dispose();
      sillMagma.dispose();
      pahoehoeLobe.dispose();
      rockChip.dispose();
      emberSpark.dispose();
      volcanicFume.dispose();
    },
  };
}
