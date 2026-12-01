import { describe, expect, it } from 'vitest';
import * as THREE from 'three/webgpu';
import {
  BEAKER_INNER_FLOOR_Y,
  BEAKER_OUTER_RADIUS,
  BEAKER_TOP_Y,
  CUBE_UNIT_MASS,
  DISSOLVE_PIGMENT_CYCLE,
  MAX_ACTIVE_CUBES,
  MAX_CRUMB_EMITTERS,
  MAX_SWIRL_OMEGA,
  WATER_RADIUS,
  WATER_REST_Y,
  BeakerDissolveSim,
  evalCrystalErosionMetrics,
  evalCrystalPitActivity,
  evalCrystalSurfacePoint,
} from '../src/days/30-dissolve/dissolveSim';
import { createDissolveMaterials } from '../src/days/30-dissolve/dissolveMaterials';
import {
  DeformableWaterCylinder,
  buildBaseCausticDiscGeometry,
  buildBorosilicateBeakerGeometry,
  buildGraduatedMarkingsGeometry,
  buildMineralCrumbGeometry,
  buildStirringRodGeometry,
  buildSubdividedUnitCubeGeometry,
  createGraduatedMarkingsTexture,
} from '../src/days/30-dissolve/beakerGeometry';

function computeSignedVolume(geom: THREE.BufferGeometry): number {
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const idx = geom.index;
  const triCount = idx ? idx.count / 3 : pos.count / 3;
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  const cross = new THREE.Vector3();
  let vol = 0;
  for (let t = 0; t < triCount; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3;
    const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    a.fromBufferAttribute(pos, i0);
    b.fromBufferAttribute(pos, i1);
    c.fromBufferAttribute(pos, i2);
    cross.crossVectors(b, c);
    vol += a.dot(cross) / 6.0;
  }
  return vol;
}

function countInwardTrianglesConvex(geom: THREE.BufferGeometry, center: THREE.Vector3): number {
  const pos = geom.attributes.position as THREE.BufferAttribute;
  const idx = geom.index;
  const triCount = idx ? idx.count / 3 : pos.count / 3;
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  const ab = new THREE.Vector3();
  const ac = new THREE.Vector3();
  const n = new THREE.Vector3();
  const centroid = new THREE.Vector3();
  let inward = 0;

  for (let t = 0; t < triCount; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3;
    const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    a.fromBufferAttribute(pos, i0);
    b.fromBufferAttribute(pos, i1);
    c.fromBufferAttribute(pos, i2);
    ab.subVectors(b, a);
    ac.subVectors(c, a);
    n.crossVectors(ab, ac);
    if (n.lengthSq() < 1e-12) continue;
    centroid.copy(a).add(b).add(c).multiplyScalar(1 / 3).sub(center);
    if (n.dot(centroid) < 0) inward++;
  }
  return inward;
}

function countOpenBoundaryEdges(geom: THREE.BufferGeometry): number {
  const idx = geom.index;
  if (!idx) throw new Error('Expected indexed geometry for manifold edge audit');
  const directedEdges = new Map<string, number>();
  const triCount = idx.count / 3;

  const addEdge = (u: number, v: number) => {
    const key = `${u}->${v}`;
    directedEdges.set(key, (directedEdges.get(key) ?? 0) + 1);
  };

  for (let t = 0; t < triCount; t++) {
    const i0 = idx.getX(t * 3);
    const i1 = idx.getX(t * 3 + 1);
    const i2 = idx.getX(t * 3 + 2);
    addEdge(i0, i1);
    addEdge(i1, i2);
    addEdge(i2, i0);
  }

  let unmatched = 0;
  for (const [edge, count] of directedEdges.entries()) {
    const [uStr, vStr] = edge.split('->');
    const twinCount = directedEdges.get(`${vStr}->${uStr}`) ?? 0;
    if (count !== 1 || twinCount !== 1) {
      unmatched++;
    }
  }
  return unmatched;
}

describe('Day 30 - Dissolve: Effervescent Mineral Cubes in a Borosilicate Glass Beaker', () => {
  it('1. Curvature-Weighted Corner Rounding: corners erode strictly faster than flat face centers as mass decreases', () => {
    const masses = [1.0, 0.85, 0.65, 0.45, 0.25, 0.08];
    let prevRatio = Infinity;
    let prevCornerFrac = -1;
    let prevFaceFrac = -1;

    const pFace0 = new THREE.Vector3();
    const pCorner0 = new THREE.Vector3();
    evalCrystalSurfacePoint(1, 0, 0, 1.0, 2.5, pFace0);
    evalCrystalSurfacePoint(1, 1, 1, 1.0, 2.5, pCorner0);
    const initFaceLen = pFace0.length();
    const initCornerLen = pCorner0.length();

    const pFace = new THREE.Vector3();
    const pCorner = new THREE.Vector3();

    for (const m of masses) {
      const metrics = evalCrystalErosionMetrics(m);
      expect(metrics.cornerToFaceRatio).toBeLessThanOrEqual(prevRatio);
      if (m < 1.0) {
        // Strict curvature weighting: both absolute AND fractional corner erosion outpace flat face centers
        expect(metrics.cornerErosion).toBeGreaterThan(metrics.faceErosion);
        expect(metrics.cornerErosionFraction).toBeGreaterThan(metrics.faceErosionFraction);
        expect(metrics.cornerToFaceRatio).toBeLessThan(prevRatio);
        expect(metrics.cornerErosionFraction).toBeGreaterThan(prevCornerFrac);
        expect(metrics.faceErosionFraction).toBeGreaterThan(prevFaceFrac);

        // Also verify actual 3D deformed crystal surface points (including pitting & rounding)
        evalCrystalSurfacePoint(1, 0, 0, m, 2.5, pFace);
        evalCrystalSurfacePoint(1, 1, 1, m, 2.5, pCorner);
        const surfFaceFrac = (initFaceLen - pFace.length()) / initFaceLen;
        const surfCornerFrac = (initCornerLen - pCorner.length()) / initCornerLen;
        expect(surfCornerFrac).toBeGreaterThan(surfFaceFrac);
      }

      prevRatio = metrics.cornerToFaceRatio;
      prevCornerFrac = metrics.cornerErosionFraction;
      prevFaceFrac = metrics.faceErosionFraction;
    }

    // Crisp start (~1.69 corner/face ratio) rounds cleanly down toward spherical pebble (< 1.08)
    expect(evalCrystalErosionMetrics(1.0).cornerToFaceRatio).toBeGreaterThan(1.64);
    expect(evalCrystalErosionMetrics(0.08).cornerToFaceRatio).toBeLessThan(1.08);
    expect(evalCrystalErosionMetrics(0.0).halfExtent).toBe(0);
  });

  it('2. Solute Mass Conservation: lost solid crystal mass transfers monotonically into dissolved bath concentration until mass === 0', () => {
    const sim = new BeakerDissolveSim(true);
    const starter = sim.cubes[0];
    expect(starter.active).toBe(true);
    expect(starter.mass).toBeCloseTo(CUBE_UNIT_MASS, 8);
    expect(sim.getBathConcentration()).toBe(0);

    let prevSolid = sim.getTotalSolidMass();
    let prevBath = sim.getBathConcentration();

    // Run until the starter crystal completely dissolves (mass === 0)
    const maxSteps = 2600; // ~43 seconds at 60 Hz (rest dissolution completes around ~25-30s)
    let completed = false;
    for (let step = 0; step < maxSteps; step++) {
      sim.step(1 / 60);
      const solid = sim.getTotalSolidMass();
      const bath = sim.getBathConcentration();
      const deltaSolid = solid - prevSolid;
      const deltaBath = bath - prevBath;

      // Exact per-step conservation: deltaSolid + deltaBath === 0
      expect(deltaSolid + deltaBath).toBeCloseTo(0, 9);
      expect(solid).toBeLessThanOrEqual(prevSolid + 1e-12);
      expect(bath).toBeGreaterThanOrEqual(prevBath - 1e-12);
      expect(solid + bath).toBeCloseTo(sim.totalInjectedMass, 9);

      prevSolid = solid;
      prevBath = bath;

      if (!starter.active && starter.mass === 0) {
        completed = true;
        break;
      }
    }

    expect(completed).toBe(true);
    expect(starter.mass).toBe(0);
    expect(sim.getTotalSolidMass()).toBe(0);
    expect(sim.getBathConcentration()).toBeCloseTo(CUBE_UNIT_MASS, 8);
    expect(sim.totalDissolvedCount).toBe(1);

    // Multi-cube pigment cycling & concurrent mass conservation (4 cubes)
    const droppedPigments = new Set<string>();
    for (let k = 0; k < MAX_ACTIVE_CUBES; k++) {
      const c = sim.dropCube();
      expect(c).not.toBeNull();
      if (c) droppedPigments.add(c.pigmentKey);
    }
    expect(droppedPigments.size).toBe(MAX_ACTIVE_CUBES);
    for (const p of droppedPigments) {
      expect(DISSOLVE_PIGMENT_CYCLE).toContain(p);
    }

    for (let s = 0; s < 300; s++) {
      sim.step(1 / 60);
      expect(sim.getTotalSolidMass() + sim.getBathConcentration()).toBeCloseTo(
        sim.totalInjectedMass,
        8
      );
    }

    // Flush beaker resets bath cleanly and drops one crisp starter cube
    sim.flushBeaker(true);
    expect(sim.getBathConcentration()).toBe(0);
    expect(sim.getTotalSolidMass()).toBeCloseTo(CUBE_UNIT_MASS, 8);
    expect(sim.getTelemetry().activeCubeCount).toBe(1);

    sim.dispose();
  });

  it('3. Swirl Vortex & Splash Coupling: stirring imparts bounded swirl velocity that decays smoothly with zero NaN over 600 steps', () => {
    const sim = new BeakerDissolveSim(true);

    // Drop a second cube from above the rim and verify meniscus splash excitation on crossing
    const dropped = sim.dropCube(0.18, -0.14);
    expect(dropped).not.toBeNull();
    expect(dropped!.submerged).toBe(false);

    let splashDetected = false;
    for (let i = 0; i < 120; i++) {
      sim.step(1 / 60);
      if (dropped!.submerged) {
        let waveEnergy = 0;
        for (let w = 0; w < sim.waveCurr.length; w++) {
          waveEnergy += Math.abs(sim.waveCurr[w]);
        }
        if (waveEnergy > 0.01) splashDetected = true;
        break;
      }
    }
    expect(dropped!.submerged).toBe(true);
    expect(splashDetected).toBe(true);

    // Circularly stir the glass rod inside the beaker to spin up a lively vortex
    sim.swirlAngularVel = 0;
    const stirR = 0.36;
    for (let i = 0; i < 90; i++) {
      const ang = i * 0.14;
      const rx = Math.cos(ang) * stirR;
      const rz = Math.sin(ang) * stirR;
      sim.setStirringRodTarget(true, rx, rz, 1 / 60);
      sim.step(1 / 60);
    }

    const peakOmega = Math.abs(sim.swirlAngularVel);
    expect(peakOmega).toBeGreaterThan(1.0);
    expect(peakOmega).toBeLessThanOrEqual(MAX_SWIRL_OMEGA);

    // Release stirring rod and step 600 frames (~10 s): verify smooth monotonic viscous decay & zero NaN
    sim.setStirringRodTarget(false, 0, 0, 1 / 60);
    let prevAbsOmega = Math.abs(sim.swirlAngularVel);
    let maxBubblesSeen = 0;

    for (let i = 0; i < 600; i++) {
      sim.step(1 / 60);
      const curAbsOmega = Math.abs(sim.swirlAngularVel);
      expect(Number.isFinite(curAbsOmega)).toBe(true);
      expect(curAbsOmega).toBeLessThanOrEqual(prevAbsOmega + 1e-9);
      expect(curAbsOmega).toBeLessThanOrEqual(MAX_SWIRL_OMEGA);
      prevAbsOmega = curAbsOmega;

      const tele = sim.getTelemetry();
      expect(Number.isFinite(tele.meanCubeMass)).toBe(true);
      expect(Number.isFinite(tele.bathConcentration)).toBe(true);
      expect(Number.isFinite(tele.swirlAngularVel)).toBe(true);
      if (tele.activeBubbles > maxBubblesSeen) maxBubblesSeen = tele.activeBubbles;

      for (const c of sim.cubes) {
        if (!c.active) continue;
        expect(Number.isFinite(c.pos.x)).toBe(true);
        expect(Number.isFinite(c.pos.y)).toBe(true);
        expect(Number.isFinite(c.pos.z)).toBe(true);
        expect(Math.hypot(c.pos.x, c.pos.z)).toBeLessThan(WATER_RADIUS + 0.02);
        expect(c.pos.y).toBeGreaterThanOrEqual(BEAKER_INNER_FLOOR_Y - 0.01);
        expect(c.pos.y).toBeLessThan(BEAKER_TOP_Y + 0.5);
      }
    }

    // Swirl velocity decayed smoothly under viscosity while effervescent bubbles nucleated actively
    expect(Math.abs(sim.swirlAngularVel)).toBeLessThan(peakOmega * 0.25);
    expect(maxBubblesSeen).toBeGreaterThan(150);

    sim.dispose();
  });

  it('4. Outward Winding & Watertight Manifold Integrity: beaker lathe, water cylinder, crystal cube, rod & markings', () => {
    // A. Thick-walled Borosilicate Beaker Lathe (with flared pouring spout lip)
    const beakerGeom = buildBorosilicateBeakerGeometry(96);
    const beakerVol = computeSignedVolume(beakerGeom);
    // Solid thick-walled glass shell has strictly positive physical volume (> 0.35 cubic units)
    expect(beakerVol).toBeGreaterThan(0.35);

    // Audit every exterior cylindrical wall & underside base triangle: 0 inward-facing exterior triangles
    const bPos = beakerGeom.attributes.position as THREE.BufferAttribute;
    const bMeta = beakerGeom.attributes.aGlassMeta as THREE.BufferAttribute;
    const bIdx = beakerGeom.index!;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    const c = new THREE.Vector3();
    const ab = new THREE.Vector3();
    const ac = new THREE.Vector3();
    const triN = new THREE.Vector3();
    const outDir = new THREE.Vector3();

    let exteriorWallTrisChecked = 0;
    let exteriorInwardTris = 0;
    for (let t = 0; t < bIdx.count / 3; t++) {
      const i0 = bIdx.getX(t * 3);
      const i1 = bIdx.getX(t * 3 + 1);
      const i2 = bIdx.getX(t * 3 + 2);
      const isExt =
        bMeta.getX(i0) > 0.5 && bMeta.getX(i1) > 0.5 && bMeta.getX(i2) > 0.5;
      if (!isExt) continue;

      a.fromBufferAttribute(bPos, i0);
      b.fromBufferAttribute(bPos, i1);
      c.fromBufferAttribute(bPos, i2);
      ab.subVectors(b, a);
      ac.subVectors(c, a);
      triN.crossVectors(ab, ac);
      if (triN.lengthSq() < 1e-12) continue;

      const cy = (a.y + b.y + c.y) / 3;
      const cx = (a.x + b.x + c.x) / 3;
      const cz = (a.z + b.z + c.z) / 3;
      const rXZ = Math.hypot(cx, cz);

      // Exterior cylindrical side wall & heel/base checks
      if (cy < BEAKER_TOP_Y - 0.14 && cy > BEAKER_INNER_FLOOR_Y && rXZ > BEAKER_OUTER_RADIUS * 0.92) {
        outDir.set(cx, 0, cz).normalize();
        exteriorWallTrisChecked++;
        if (triN.dot(outDir) <= 0) exteriorInwardTris++;
      } else if (cy < BEAKER_INNER_FLOOR_Y - 0.08 && rXZ < BEAKER_OUTER_RADIUS * 0.65) {
        outDir.set(0, -1, 0);
        exteriorWallTrisChecked++;
        if (triN.dot(outDir) <= 0) exteriorInwardTris++;
      }
    }
    expect(exteriorWallTrisChecked).toBeGreaterThan(2000);
    expect(exteriorInwardTris).toBe(0);
    beakerGeom.dispose();

    // B. Watertight Deformable Cylindrical Water Volume (shared perimeter waterline vertices!)
    const dummyMat = new THREE.MeshBasicMaterial();
    const waterCyl = new DeformableWaterCylinder(dummyMat);
    const sim = new BeakerDissolveSim(true);
    sim.applyStirImpulse(0.35, 0, 0, -2.5, 0.25);
    sim.injectSplash(0.15, -0.1, -0.035, 0.22);
    sim.step(1 / 60);
    waterCyl.updateFromSim(sim);

    const waterVol = computeSignedVolume(waterCyl.geometry);
    const expectedCylVol = Math.PI * WATER_RADIUS * WATER_RADIUS * 1.26;
    expect(waterVol).toBeGreaterThan(expectedCylVol * 0.85);
    expect(waterVol).toBeLessThan(expectedCylVol * 1.15);

    const waterBox = new THREE.Box3().setFromBufferAttribute(
      waterCyl.geometry.attributes.position as THREE.BufferAttribute
    );
    const waterCenter = waterBox.getCenter(new THREE.Vector3());
    expect(countInwardTrianglesConvex(waterCyl.geometry, waterCenter)).toBe(0);
    // Exact topological manifold guarantee: ZERO open boundary edges (top meniscus & side wall share perimeter indices!)
    expect(countOpenBoundaryEdges(waterCyl.geometry)).toBe(0);
    waterCyl.dispose();
    sim.dispose();

    // C. Welded High-Subdivision Unit Crystal Cube
    const cubeGeom = buildSubdividedUnitCubeGeometry(18);
    expect(computeSignedVolume(cubeGeom)).toBeCloseTo(8.0, 4);
    expect(countInwardTrianglesConvex(cubeGeom, new THREE.Vector3(0, 0, 0))).toBe(0);
    expect(countOpenBoundaryEdges(cubeGeom)).toBe(0);
    cubeGeom.dispose();

    // D. Borosilicate Stirring Rod
    const rodGeom = buildStirringRodGeometry(0.024, 1.92);
    expect(computeSignedVolume(rodGeom)).toBeGreaterThan(0.0025);
    expect(countInwardTrianglesConvex(rodGeom, new THREE.Vector3(0, 0.96, 0))).toBe(0);
    rodGeom.dispose();

    // E. Graduated Etched Volumetric Markings Strip & Texture + Base Caustic Disc
    const markGeom = buildGraduatedMarkingsGeometry();
    expect(countInwardTrianglesConvex(markGeom, new THREE.Vector3(0, 0.1, 0))).toBe(0);
    markGeom.dispose();

    const markTex = createGraduatedMarkingsTexture();
    const texBytes = markTex.image.data as Uint8Array;
    let etchedPixels = 0;
    for (let i = 3; i < texBytes.length; i += 4) {
      if (texBytes[i] > 100) etchedPixels++;
    }
    expect(etchedPixels).toBeGreaterThan(1500);
    markTex.dispose();

    const causticGeom = buildBaseCausticDiscGeometry();
    const cNorm = causticGeom.attributes.normal as THREE.BufferAttribute;
    expect(cNorm.getY(0)).toBeGreaterThan(0.99);
    causticGeom.dispose();

    // F. Faceted Cleaved Mineral Crumb Geometry (Outward Winding & Positive Volume)
    const crumbGeom = buildMineralCrumbGeometry();
    expect(computeSignedVolume(crumbGeom)).toBeGreaterThan(1.2);
    expect(countInwardTrianglesConvex(crumbGeom, new THREE.Vector3(0, 0, 0))).toBe(0);
    crumbGeom.dispose();

    dummyMat.dispose();
  });

  it('5. Detaching Mineral Crumbs: flakes spawn off active eroding cubes, stay inside the beaker, and dissolve monotonically', () => {
    const sim = new BeakerDissolveSim(true);
    expect(sim.activeCrumbCount).toBeGreaterThan(20);
    expect(sim.getTelemetry().activeCrumbs).toBe(sim.activeCrumbCount);

    let maxCrumbs = sim.activeCrumbCount;
    for (let s = 0; s < 180; s++) {
      sim.step(1 / 60);
      if (sim.activeCrumbCount > maxCrumbs) maxCrumbs = sim.activeCrumbCount;
      for (let i = 0; i < sim.crumbAlive.length; i++) {
        if (sim.crumbAlive[i] === 0) continue;
        expect(Number.isFinite(sim.crumbPosX[i])).toBe(true);
        expect(Number.isFinite(sim.crumbPosY[i])).toBe(true);
        expect(Number.isFinite(sim.crumbPosZ[i])).toBe(true);
        expect(Math.hypot(sim.crumbPosX[i], sim.crumbPosZ[i])).toBeLessThan(WATER_RADIUS);
        expect(sim.crumbPosY[i]).toBeGreaterThanOrEqual(BEAKER_INNER_FLOOR_Y - 0.005);
        expect(sim.crumbScale[i]).toBeGreaterThan(0);
      }
    }
    expect(maxCrumbs).toBeGreaterThan(50);

    // Flush clears crumbs & re-seeds starter crumbs cleanly
    sim.flushBeaker(false);
    expect(sim.activeCrumbCount).toBe(0);
    sim.dispose();
  });

  it('6. Single Watertight Crystal Material: zero fragment pixel-clipping (crustMaterial.maskNode is null/undefined, FrontSide solid)', () => {
    const sim = new BeakerDissolveSim(true);
    const markTex = createGraduatedMarkingsTexture();
    const mats = createDissolveMaterials(sim, markTex);

    expect(mats.cubeHandles.length).toBe(MAX_ACTIVE_CUBES);
    for (const handle of mats.cubeHandles) {
      expect(handle.crustMaterial.maskNode == null).toBe(true);
      expect(handle.crustMaterial.side).toBe(THREE.FrontSide);
      expect(handle.crustMaterial.positionNode).toBeTruthy();
      expect(handle.crustMaterial.normalNode).toBeTruthy();
      expect('coreMaterial' in handle).toBe(false);
    }

    mats.dispose();
    markTex.dispose();
    sim.dispose();
  });

  it('7. High-Res 3D Eroding Crystal Manifold: watertight outward-wound solid at mass = 1.0, 0.65, 0.35, 0.12 with measurable 3D pit radial variance', () => {
    // High-resolution production unit cube (segs = 56 -> 18,818 welded vertices, 0 open edges, V === 8.0)
    const highResCube = buildSubdividedUnitCubeGeometry(56);
    expect(highResCube.attributes.position.count).toBe(18818);
    expect(countOpenBoundaryEdges(highResCube)).toBe(0);
    expect(computeSignedVolume(highResCube)).toBeCloseTo(8.0, 4);

    const basePos = highResCube.attributes.position as THREE.BufferAttribute;
    const masses = [1.0, 0.65, 0.35, 0.12];
    const seed = 2.417;
    const p = new THREE.Vector3();
    const n = new THREE.Vector3();

    for (const mass of masses) {
      const deformed = highResCube.clone();
      const dPos = deformed.attributes.position as THREE.BufferAttribute;
      const metrics = evalCrystalErosionMetrics(mass);

      let minR = Infinity;
      const faceRadii: number[] = [];

      for (let i = 0; i < basePos.count; i++) {
        const ux = basePos.getX(i);
        const uy = basePos.getY(i);
        const uz = basePos.getZ(i);
        evalCrystalSurfacePoint(ux, uy, uz, mass, seed, p, i % 64 === 0 ? n : undefined);

        expect(Number.isFinite(p.x)).toBe(true);
        expect(Number.isFinite(p.y)).toBe(true);
        expect(Number.isFinite(p.z)).toBe(true);
        if (i % 64 === 0) {
          expect(Number.isFinite(n.x)).toBe(true);
          expect(n.length()).toBeCloseTo(1.0, 3);
        }

        const r = p.length();
        if (r < minR) minR = r;

        // Collect interior points on the +X face to measure genuine 3D pit relief variance
        if (ux > 0.999 && Math.abs(uy) < 0.70 && Math.abs(uz) < 0.70) {
          faceRadii.push(Math.abs(p.x));
        }

        dPos.setXYZ(i, p.x, p.y, p.z);
      }
      dPos.needsUpdate = true;

      // Watertight outward-wound solid with bounded minimum radius > 0.18 * halfExtent (zero self-intersection)
      expect(computeSignedVolume(deformed)).toBeGreaterThan(0);
      expect(countOpenBoundaryEdges(deformed)).toBe(0);
      expect(minR).toBeGreaterThan(0.18 * metrics.halfExtent);

      // Compute 3D pit radial variance across face interior
      expect(faceRadii.length).toBeGreaterThan(200);
      let sum = 0;
      let minFaceX = Infinity;
      let maxFaceX = -Infinity;
      for (const rx of faceRadii) {
        sum += rx;
        if (rx < minFaceX) minFaceX = rx;
        if (rx > maxFaceX) maxFaceX = rx;
      }
      const mean = sum / faceRadii.length;
      let varSum = 0;
      for (const rx of faceRadii) {
        const diff = rx - mean;
        varSum += diff * diff;
      }
      const stdDev = Math.sqrt(varSum / faceRadii.length);

      if (mass === 1.0) {
        // Fresh crisp cube starts unpitted with clean flat faces
        expect(stdDev).toBeLessThan(1e-5);
      } else {
        // Genuine 3D karst dissolution craters & cleavage steps create measurable radial relief
        expect(stdDev).toBeGreaterThan(0.012 * metrics.halfExtent);
        expect(maxFaceX - minFaceX).toBeGreaterThan(0.055 * metrics.halfExtent);
      }

      deformed.dispose();
    }

    highResCube.dispose();
  });

  it('8. Coupled Crumb Spalling -> High-Activity Corners/Pits -> Bubble Nucleation -> Active Schlieren Emitters & Exact Mass Conservation', () => {
    const seed = 3.14159;
    const progress = 0.35;

    // A. evalCrystalPitActivity peaks strongly on corners/edges relative to flat face interiors
    const cornerSites: ReadonlyArray<[number, number, number]> = [
      [1, 1, 1],
      [-1, 1, 1],
      [1, -1, 1],
      [1, 1, -1],
      [-1, -1, 1],
      [-1, 1, -1],
      [1, -1, -1],
      [-1, -1, -1],
    ];
    const faceCenters: ReadonlyArray<[number, number, number]> = [
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
      [0, 0, 1],
      [0, 0, -1],
    ];
    const meanCornerAct =
      cornerSites.reduce((acc, [x, y, z]) => acc + evalCrystalPitActivity(x, y, z, progress, seed), 0) /
      cornerSites.length;
    const meanFaceAct =
      faceCenters.reduce((acc, [x, y, z]) => acc + evalCrystalPitActivity(x, y, z, progress, seed), 0) /
      faceCenters.length;
    expect(meanCornerAct).toBeGreaterThan(meanFaceAct + 0.25);

    // B. Step active dissolution and verify site-locked spalling, bubble nucleation, crumb schlieren emitters & conservation
    const sim = new BeakerDissolveSim(true);
    const emitterPos = Array.from({ length: MAX_CRUMB_EMITTERS }, () => new THREE.Vector4());
    const emitterCol = Array.from({ length: MAX_CRUMB_EMITTERS }, () => new THREE.Vector3());

    let maxEmitters = 0;
    for (let s = 0; s < 300; s++) {
      sim.step(1 / 60);
      expect(sim.getTotalSolidMass() + sim.getBathConcentration()).toBeCloseTo(
        sim.totalInjectedMass,
        9
      );
      if (s % 25 === 0) {
        const count = sim.collectActiveCrumbEmitters(emitterPos, emitterCol, MAX_CRUMB_EMITTERS);
        if (count > maxEmitters) maxEmitters = count;
        for (let j = 0; j < count; j++) {
          expect(emitterPos[j].w).toBeGreaterThan(0.0048);
          expect(Math.hypot(emitterPos[j].x, emitterPos[j].z)).toBeLessThan(WATER_RADIUS);
          expect(emitterPos[j].y).toBeGreaterThanOrEqual(BEAKER_INNER_FLOOR_Y);
          expect(emitterCol[j].x + emitterCol[j].y + emitterCol[j].z).toBeGreaterThan(0.05);
        }
      }
    }

    // Spalling locked onto high-activity corners/pits, nucleated fracture bubbles, and filled crumb schlieren emitters
    expect(sim.lastSpallActivityMean).toBeGreaterThan(0.45);
    expect(sim.crumbNucleatedBubbleCount).toBeGreaterThan(50);
    expect(sim.floorCrumbBubbleCount).toBeGreaterThan(5);
    expect(maxEmitters).toBe(MAX_CRUMB_EMITTERS);

    // C. Verify isolated floor-resting crumbs (crumbScale > 0.0055) shed pinpoint micro-bubbles (r in [0.0028, 0.0055])
    sim.flushBeaker(false);
    sim.crumbAlive[0] = 1;
    sim.crumbPosX[0] = 0.08;
    sim.crumbPosY[0] = BEAKER_INNER_FLOOR_Y + 0.012;
    sim.crumbPosZ[0] = -0.05;
    sim.crumbInitScale[0] = 0.016;
    sim.crumbScale[0] = 0.015;
    sim.crumbLife[0] = 0.95;
    sim.crumbMaxLife[0] = 4.0;
    sim.crumbPigmentIndex[0] = 0;

    let observedPinpointRadius = false;
    for (let s = 0; s < 150; s++) {
      sim.step(1 / 60);
      for (let b = 0; b < sim.bubbleAlive.length; b++) {
        if (sim.bubbleAlive[b] === 1) {
          const r = sim.bubbleRadius[b];
          expect(r).toBeGreaterThanOrEqual(0.0027);
          expect(r).toBeLessThanOrEqual(0.0056);
          observedPinpointRadius = true;
        }
      }
    }
    expect(sim.floorCrumbBubbleCount).toBeGreaterThan(0);
    expect(observedPinpointRadius).toBe(true);

    sim.dispose();
  });

  it('9. Meniscus-Riding Surface Bubble Crown: rising bubbles linger flush on the curved meniscus film before popping cleanly', () => {
    const sim = new BeakerDissolveSim(true);
    let peakSurfaceBubbles = sim.surfaceBubbleCount;

    for (let s = 0; s < 240; s++) {
      sim.step(1 / 60);
      if (sim.surfaceBubbleCount > peakSurfaceBubbles) {
        peakSurfaceBubbles = sim.surfaceBubbleCount;
      }

      if (s % 20 === 0) {
        let verifiedSurface = 0;
        for (let i = 0; i < sim.bubbleAlive.length; i++) {
          if (sim.bubbleAlive[i] === 1 && sim.bubbleState[i] === 2) {
            const x = sim.bubblePosX[i];
            const y = sim.bubblePosY[i];
            const z = sim.bubblePosZ[i];
            const expectedY = WATER_REST_Y + sim.sampleMeniscusOffsetY(x, z) - sim.bubbleRadius[i] * 0.32;
            expect(Math.abs(y - expectedY)).toBeLessThan(0.012);
            expect(Math.hypot(x, z)).toBeLessThan(WATER_RADIUS);
            expect(sim.bubbleSurfTimer[i]).toBeGreaterThan(0);
            verifiedSurface++;
          }
        }
        expect(verifiedSurface).toBe(sim.surfaceBubbleCount);
      }
    }

    // Active dissolution continuously feeds a sparkling meniscus-riding effervescent bubble crown
    expect(peakSurfaceBubbles).toBeGreaterThan(25);
    expect(sim.getTelemetry().surfaceBubbles).toBe(sim.surfaceBubbleCount);

    // Multi-cube load (3 concurrent cubes) must NEVER starve meniscus-riding surface bubbles!
    sim.dropCube(-0.18, 0.14);
    sim.dropCube(0.16, -0.18);
    for (let s = 0; s < 360; s++) {
      sim.step(1 / 60);
    }
    expect(sim.surfaceBubbleCount).toBeGreaterThan(35);

    // Flush clears meniscus bubble state cleanly
    sim.flushBeaker(false);
    expect(sim.surfaceBubbleCount).toBe(0);
    sim.dispose();
  });

  it('10. Dry Aerial Cube & Clearcoat Normal Guard: zero bubbles/crumbs above meniscus before plunge and explicit clearcoatNormalNode binding', () => {
    const sim = new BeakerDissolveSim(false);
    const markTex = createGraduatedMarkingsTexture();
    const mats = createDissolveMaterials(sim, markTex);

    // Every MeshPhysicalNodeMaterial with custom normalNode MUST bind clearcoatNormalNode so Three.js r187
    // never renders a spherical vertex-normal clearcoat bubble over flat crystal faces!
    for (const handle of mats.cubeHandles) {
      expect(handle.crustMaterial.clearcoatNormalNode).toBe(handle.crustMaterial.normalNode);
    }
    expect(mats.waterMat.clearcoatNormalNode).toBe(mats.waterMat.normalNode);
    expect(mats.crumbMat.clearcoatNormalNode).toBe(mats.crumbMat.normalNode);

    // Drop two cubes above the rim into clean empty water and step while still in mid-air above meniscus
    const c1 = sim.dropCube(-0.18, 0.06, 'realgarAmber')!;
    const c2 = sim.dropCube(0.18, -0.06, 'azuritePrussian')!;
    expect(c1.submerged).toBe(false);
    expect(c1.submergeFraction).toBe(0);

    for (let s = 0; s < 12; s++) {
      sim.step(1 / 60);
      if (!c1.submerged && !c2.submerged) {
        expect(sim.activeBubbleCount).toBe(0);
        expect(sim.activeCrumbCount).toBe(0);
        expect(c1.submergeFraction).toBe(0);
        expect(c2.submergeFraction).toBe(0);
      }
    }

    // Step across waterline entry and verify zero live bubbles or crumbs EVER appear above localSurfY
    for (let s = 0; s < 90; s++) {
      sim.step(1 / 60);
      for (let b = 0; b < sim.bubbleAlive.length; b++) {
        if (sim.bubbleAlive[b] === 1) {
          const surfY = WATER_REST_Y + sim.sampleMeniscusOffsetY(sim.bubblePosX[b], sim.bubblePosZ[b]);
          expect(sim.bubblePosY[b]).toBeLessThanOrEqual(surfY + 0.008);
        }
      }
      for (let g = 0; g < sim.crumbAlive.length; g++) {
        if (sim.crumbAlive[g] === 1) {
          const surfY = WATER_REST_Y + sim.sampleMeniscusOffsetY(sim.crumbPosX[g], sim.crumbPosZ[g]);
          expect(sim.crumbPosY[g]).toBeLessThanOrEqual(surfY);
        }
      }
    }
    expect(sim.adheredBubbleCount).toBeGreaterThan(0);

    mats.dispose();
    markTex.dispose();
    sim.dispose();
  });

  it('11. Hydrodynamic Bubble Advection & Stratified Kubelka-Munk Blending: center/circular stirring carries bubbles and homogenizes multi-pigment bath without mud', () => {
    const sim = new BeakerDissolveSim(true);

    // 1. Quiet dissolution builds bottom-heavy vertical stratification (bathBottomConc > bathTopConc)
    sim.swirlAngularVel = 0;
    for (let s = 0; s < 120; s++) {
      sim.step(1 / 60);
    }
    expect(sim.bathBottomConc).toBeGreaterThan(sim.bathTopConc * 1.35);

    // 2. Straight center-crossing rod stroke (rx=0, rz=0 -> r x v == 0) STILL sweeps bubbles laterally via confined dipole slosh!
    for (let s = 0; s < 18; s++) {
      const rx = -0.25 + (s / 18) * 0.50;
      sim.setStirringRodTarget(true, rx, 0.0, 1 / 60);
      sim.step(1 / 60);
    }
    let meanBubbleVx = 0;
    let risingCount = 0;
    for (let b = 0; b < sim.bubbleAlive.length; b++) {
      if (sim.bubbleAlive[b] === 1 && sim.bubbleState[b] === 1) {
        meanBubbleVx += sim.bubbleVelX[b];
        risingCount++;
      }
    }
    expect(risingCount).toBeGreaterThan(50);
    expect(meanBubbleVx / risingCount).toBeGreaterThan(0.12);

    // 3. Multi-pigment blend (Celadon + Realgar Amber + Azurite) + circular swirl homogenizes vertical zones & keeps luminous chroma
    sim.dropCube(-0.20, 0.12, 'realgarAmber');
    sim.dropCube(0.20, -0.12, 'azuritePrussian');
    for (let s = 0; s < 240; s++) {
      const ang = s * 0.14;
      sim.setStirringRodTarget(true, Math.cos(ang) * 0.36, Math.sin(ang) * 0.36, 1 / 60);
      sim.step(1 / 60);
    }

    // Swirl homogenized vertical zones tightly around bathSoluteMass
    const zoneSpread = Math.abs(sim.bathBottomConc - sim.bathTopConc);
    expect(zoneSpread).toBeLessThan(sim.bathSoluteMass * 0.35);

    // Rising bubbles actively orbit in the direction of the vortex (angular velocity matches swirl sign)
    let signedAngSum = 0;
    let orbitSamples = 0;
    for (let b = 0; b < sim.bubbleAlive.length; b++) {
      if (sim.bubbleAlive[b] === 1 && sim.bubbleState[b] === 1) {
        const dx = sim.bubblePosX[b] - sim.vortexCenterX;
        const dz = sim.bubblePosZ[b] - sim.vortexCenterZ;
        const rSq = dx * dx + dz * dz;
        if (rSq > 0.002) {
          // Right-handed +Y omega_est = (z * vx - x * vz) / r^2
          signedAngSum += (dz * sim.bubbleVelX[b] - dx * sim.bubbleVelZ[b]) / rSq;
          orbitSamples++;
        }
      }
    }
    expect(orbitSamples).toBeGreaterThan(40);
    expect(Math.sign(signedAngSum / orbitSamples)).toBe(Math.sign(sim.swirlAngularVel));
    expect(Math.abs(signedAngSum / orbitSamples)).toBeGreaterThan(1.0);

    // Blended 3-pigment mineral tincture retains luminous non-muddy Viridian/Sea-Teal reflectance (green window > red & blue)
    const luma =
      0.2126 * sim.bathTintRgb.x + 0.7152 * sim.bathTintRgb.y + 0.0722 * sim.bathTintRgb.z;
    expect(luma).toBeGreaterThan(0.14);
    expect(sim.bathTintRgb.y).toBeGreaterThan(sim.bathTintRgb.x);
    expect(sim.bathTintRgb.y).toBeGreaterThan(sim.bathTintRgb.z);

    // Pure complementary pair (Realgar Amber + Azurite Prussian) also mixes subtractively to green-teal rather than brown
    sim.flushBeaker(false);
    expect(sim.pigmentCursor).toBe(0);
    sim.dropCube(-0.14, 0.08, 'realgarAmber');
    sim.dropCube(0.14, -0.08, 'azuritePrussian');
    for (let s = 0; s < 300; s++) {
      sim.step(1 / 60);
    }
    expect(sim.bathTintRgb.y).toBeGreaterThan(sim.bathTintRgb.x);
    expect(sim.bathTintRgb.y).toBeGreaterThan(sim.bathTintRgb.z);

    sim.dispose();
  });
});
