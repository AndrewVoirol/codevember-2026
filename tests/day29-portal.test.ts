import { describe, expect, it } from 'vitest';
import * as THREE from 'three/webgpu';
import {
  APERTURE_PLANE_OFFSET,
  ARCH_HALF_WIDTH,
  ARCH_SILL_Y,
  ARCH_SPRING_Y,
  CUBE_BOUNDING_RADIUS,
  CUBE_HALF,
  DEFAULT_CAMERA_DISTANCE,
  INITIAL_ORBIT_AZIMUTH_DEG,
  INITIAL_ORBIT_ELEVATION_DEG,
  MAX_CAMERA_DISTANCE,
  MIN_CAMERA_DISTANCE,
  PORTAL_FACES,
  PORTAL_FACE_ORDER,
  PORTAL_WORLD_SCALE,
  ZOOM_CAMERA_DISTANCE,
  apertureUvToCubeLocal,
  clampCameraDistance,
  classifyPortalView,
  computeFaceZoomGoal,
  computeNextQuarterTurnAzimuth,
  evalEastStairwellSdfCpu,
  evalPortalWorldSdfCpu,
  evalSouthCisternSdfCpu,
  evalWestCanyonSdfCpu,
  isPointInsideArchAperture,
  raymarchPortalWorldCpu,
  sphericalOrbitToPosition,
  transformCameraRayToPortalLocal,
  type PortalFaceId,
} from '../src/days/29-portal/portalWorlds';
import {
  buildPortalCubeAssembly,
  createChamferedBasaltBlockGeometry,
} from '../src/days/29-portal/geometry';
import { createPortalMaterials } from '../src/days/29-portal/materials';
import {
  FALL_LOWER_ARC_DX,
  FALL_LOWER_BOT_Y,
  FALL_LOWER_LIP_X,
  FALL_LOWER_TOP_Y,
  FALL_LOWER_Z,
  FALL_UPPER_CHANNEL_FLOOR_Y,
  FALL_UPPER_LIP_X,
  FALL_UPPER_TOP_Y,
  FALL_UPPER_Z,
  WEST_BRAZIER_X,
  WEST_BRAZIER_Y,
  WEST_BRAZIER_Z,
  WEST_BRIDGE_TOWER_X,
  WEST_BRIDGE_Z0,
  WEST_CAPSTAN_X,
  WEST_CAPSTAN_Z,
  WEST_FAR_ANCHOR_X,
  WEST_FAR_ANCHOR_Y,
  WEST_FAR_ANCHOR_Z,
  WEST_GORGE_WATER_Y,
  WEST_POOL_WATER_Y,
  WEST_POOL_X,
  WEST_POOL_Z,
  WEST_STANCHION_FAR_Z,
  WEST_STANCHION_NEAR_Z,
  evalBridgeCableXCpu,
  evalBridgeCableYCpu,
  evalBridgeDeckHalfWCpu,
  evalBridgeDeckYCpu,
  evalMidWireXCpu,
  evalMidWireYCpu,
  evalWestCanyonEnvelopeCpu,
  evalWestCanyonShadowCpu,
} from '../src/days/29-portal/westCanyon';

describe('Day 29 - Portal (Four-World Non-Euclidean Architectural Cube)', () => {
  it('defines orthonormal right-handed cardinal bases and exact 3D camera-parallax ray transforms', () => {
    for (const faceId of PORTAL_FACE_ORDER) {
      const f = PORTAL_FACES[faceId];
      const n = new THREE.Vector3(...f.normal);
      const r = new THREE.Vector3(...f.right);
      const u = new THREE.Vector3(...f.up);
      const inward = new THREE.Vector3(...f.inward);

      expect(n.length()).toBeCloseTo(1, 6);
      expect(r.length()).toBeCloseTo(1, 6);
      expect(u.length()).toBeCloseTo(1, 6);
      expect(inward.dot(n)).toBeCloseTo(-1, 6);
      expect(r.dot(u)).toBeCloseTo(0, 6);
      expect(r.dot(n)).toBeCloseTo(0, 6);
      expect(u.dot(n)).toBeCloseTo(0, 6);

      // Right-handed frame: right x up == outward normal
      const rxu = r.clone().cross(u);
      expect(rxu.distanceTo(n)).toBeLessThan(1e-6);

      // Camera parallax invariance:
      // Place a virtual 3D landmark deep inside the portal world at (0, 0, depthM = 6.0 m).
      // Shifting the exterior camera laterally along +right shifts the aperture intersection
      // along +u and the transformed portal-local ray passes straight through (0, 0, 6.0 m)!
      const depthCube = 6.0 / PORTAL_WORLD_SCALE;
      const camOffsetNormal = APERTURE_PLANE_OFFSET + 2.4;
      const lateralShift = 0.72;
      const camPos = n
        .clone()
        .multiplyScalar(camOffsetNormal)
        .addScaledVector(r, lateralShift);

      // Exact cube-local point of deep landmark behind the aperture plane
      const landmarkCube = n.clone().multiplyScalar(APERTURE_PLANE_OFFSET - depthCube);
      const tPlane =
        (APERTURE_PLANE_OFFSET - camPos.dot(n)) / (landmarkCube.dot(n) - camPos.dot(n));
      const fragOnPlane = camPos.clone().lerp(landmarkCube, tPlane);
      const uHit = fragOnPlane.dot(r);
      expect(uHit).toBeGreaterThan(0.1); // Lateral camera shift moves image across aperture

      const localRay = transformCameraRayToPortalLocal(
        faceId,
        [fragOnPlane.x, fragOnPlane.y, fragOnPlane.z],
        [camPos.x, camPos.y, camPos.z]
      );

      // Entry point lies on z = 0 threshold, ray points strictly inward (rd.z > 0)
      expect(Math.abs(localRay.ro[2])).toBeLessThan(1e-5);
      expect(localRay.rd[2]).toBeGreaterThan(0.5);

      // Advancing ray to z = 6.0 m converges exactly onto (0, 0, 6.0)!
      const s = 6.0 / localRay.rd[2];
      const hitX = localRay.ro[0] + localRay.rd[0] * s;
      const hitY = localRay.ro[1] + localRay.rd[1] * s;
      expect(Math.abs(hitX)).toBeLessThan(1e-4);
      expect(Math.abs(hitY)).toBeLessThan(1e-4);
    }
  });

  it('evaluates finite, non-degenerate SDF intersections across all 4 cardinal worlds with clear portal thresholds', () => {
    // 1. Every point inside the arched portal aperture at z = 0 must be strictly open air (d > 0.01)
    //    so zero near-plane solid clipping occurs on any of the 4 worlds.
    const uSamples = [-0.38, -0.2, 0, 0.2, 0.38];
    const vSamples = [-0.46, -0.2, 0.08, 0.3, 0.45];

    for (const faceId of PORTAL_FACE_ORDER) {
      let apertureHits = 0;
      let testedRays = 0;

      const camGoal = computeFaceZoomGoal(faceId).position;

      for (const u of uSamples) {
        for (const v of vSamples) {
          if (!isPointInsideArchAperture(u, v, -0.02)) continue;
          const frag = apertureUvToCubeLocal(faceId, u, v);
          const ray = transformCameraRayToPortalLocal(faceId, frag, camGoal);

          const sdfAtThreshold = evalPortalWorldSdfCpu(
            faceId,
            ray.ro[0],
            ray.ro[1],
            ray.ro[2],
            0.5
          );
          expect(Number.isFinite(sdfAtThreshold), `${faceId} threshold SDF finite`).toBe(true);
          expect(
            sdfAtThreshold,
            `${faceId} threshold clear at u=${u}, v=${v}`
          ).toBeGreaterThan(0.01);

          const res = raymarchPortalWorldCpu(faceId, ray.ro, ray.rd, 0.5);
          expect(Number.isFinite(res.distance)).toBe(true);
          expect(res.distance).toBeGreaterThan(0.05);
          testedRays++;
          if (res.hit) apertureHits++;
        }
      }

      expect(testedRays).toBeGreaterThanOrEqual(15);
      // Every world must produce rich architectural intersections across its aperture
      expect(apertureHits, `${faceId} hit count`).toBeGreaterThanOrEqual(Math.floor(testedRays * 0.6));
    }

    // 2. Verify world-specific monumental non-Euclidean spatial signatures:
    // North (+Z) Colonnade: deep center aisle stretches > 12 m into sunlit distance
    // (floor ray intersects deep checkered travertine past 15 m; upper arch ray hits triumphal arch past 21 m)
    const northDeepFloor = raymarchPortalWorldCpu('north', [0, 0.1, 0], [0, -0.11, 0.9939]);
    expect(northDeepFloor.hit).toBe(true);
    expect(northDeepFloor.distance).toBeGreaterThan(15.0);
    expect(northDeepFloor.hitPos[1]).toBeCloseTo(-1.76, 1);
    const northTriumphalArch = raymarchPortalWorldCpu('north', [0.0, 0.95, 0], [0, 0.032, 0.9995]);
    expect(northTriumphalArch.hit).toBe(true);
    expect(northTriumphalArch.distance).toBeGreaterThan(21.5);
    // Flanking ray strikes fluted classical columns cleanly
    const northCol = raymarchPortalWorldCpu('north', [1.2, 0.0, 0], [0.22, 0.0, 0.975]);
    expect(northCol.hit).toBe(true);
    expect(northCol.distance).toBeLessThan(8.0);

    // East (+X) Plunging Lapis Spiral Stairwell:
    // Downward gaze hits lower cantilevered spiral treads well below cube floor (-1.73 m),
    // and steeper overhead gaze plunges deep down the open central oculus (< -6 m)!
    const eastPlunge = raymarchPortalWorldCpu(
      'east',
      [0, 0.35, 0],
      [0.05, -0.78, 0.6237]
    );
    expect(eastPlunge.hit).toBe(true);
    expect(eastPlunge.hitPos[1]).toBeLessThan(-3.5);

    const eastDeepAbyss = raymarchPortalWorldCpu(
      'east',
      [0, 0.9, 0],
      [0, -0.84, 0.5426]
    );
    expect(eastDeepAbyss.hit).toBe(true);
    expect(eastDeepAbyss.hitPos[1]).toBeLessThan(-5.5);

    // South (-Z) Amber Lantern Over Dark Still Water:
    // Lower ray meets calm dark cistern water surface (~y = -1.76) and center ray hits suspended lantern
    const southWater = raymarchPortalWorldCpu('south', [0, -0.75, 0], [0, -0.32, 0.947]);
    expect(southWater.hit).toBe(true);
    expect(southWater.hitPos[1]).toBeCloseTo(-1.76, 1);
    const southLantern = raymarchPortalWorldCpu('south', [0, 0.22, 0], [0, 0, 1], 0);
    expect(southLantern.hit).toBe(true);
    expect(southLantern.distance).toBeGreaterThan(2.9);
    expect(southLantern.distance).toBeLessThan(3.6);

    // West (-X) Warm Ochre Desert Slot-Canyon Arch:
    // Upper-center ray hits the monumental natural rock arch bridge around z ~ 5.5..7.2 m
    const westArch = raymarchPortalWorldCpu('west', [0.06, 0.65, 0], [0, 0.11, 0.994]);
    expect(westArch.hit).toBe(true);
    expect(westArch.hitPos[2]).toBeGreaterThan(5.0);
    expect(westArch.hitPos[2]).toBeLessThan(7.6);

    // 3. Dense West Canyon raymarch convergence guard: across a 21x21 zoomed aperture grid,
    //    zero rays may stall near solid geometry (d < 0.12) by exhausting the step budget early.
    const westGoal = computeFaceZoomGoal('west').position;
    let westExhaustedNearSurface = 0;
    let westSampled = 0;
    for (let iu = -10; iu <= 10; iu++) {
      for (let iv = -10; iv <= 10; iv++) {
        const u = (iu / 10) * (ARCH_HALF_WIDTH - 0.02);
        const v = ARCH_SILL_Y + 0.02 + ((iv + 10) / 20) * (ARCH_SPRING_Y + ARCH_HALF_WIDTH - ARCH_SILL_Y - 0.04);
        if (!isPointInsideArchAperture(u, v, -0.015)) continue;
        westSampled++;
        const frag = apertureUvToCubeLocal('west', u, v);
        const ray = transformCameraRayToPortalLocal('west', frag, westGoal);
        const res = raymarchPortalWorldCpu('west', ray.ro, ray.rd, 0, 96, 28);
        if (!res.hit && res.distance < 27.5 && res.minSdf < 0.08) {
          westExhaustedNearSurface++;
        }
      }
    }
    expect(westSampled).toBeGreaterThan(250);
    expect(westExhaustedNearSurface, 'West canyon step-exhaustion silhouette holes').toBe(0);
  });

  it('reports exactly 2 simultaneously visible distinct worlds from every 45° corner and 1 from each cardinal face', () => {
    const cornerCases: Array<{ az: number; expected: [PortalFaceId, PortalFaceId] }> = [
      { az: 45, expected: ['north', 'east'] },
      { az: 135, expected: ['east', 'south'] },
      { az: 225, expected: ['south', 'west'] },
      { az: 315, expected: ['west', 'north'] },
    ];

    for (const c of cornerCases) {
      const pos = sphericalOrbitToPosition(c.az, 16, DEFAULT_CAMERA_DISTANCE);
      const view = classifyPortalView([pos.x, pos.y, pos.z]);
      expect(view.visibleFaces.length, `corner ${c.az}° visible count`).toBe(2);
      expect(new Set(view.visibleFaces).size).toBe(2);
      expect(view.visibleFaces).toContain(c.expected[0]);
      expect(view.visibleFaces).toContain(c.expected[1]);
      expect(c.expected).toContain(view.dominantFace);
    }

    // Boot view (~42° NE corner) immediately showcases 2 impossible worlds side-by-side
    const bootPos = sphericalOrbitToPosition(
      INITIAL_ORBIT_AZIMUTH_DEG,
      INITIAL_ORBIT_ELEVATION_DEG,
      DEFAULT_CAMERA_DISTANCE
    );
    const bootView = classifyPortalView([bootPos.x, bootPos.y, bootPos.z]);
    expect(bootView.visibleFaces.length).toBe(2);
    expect(bootView.visibleFaces).toContain('north');
    expect(bootView.visibleFaces).toContain('east');

    // Pure cardinal viewpoints report exactly 1 visible face matching dominantFace
    for (const faceId of PORTAL_FACE_ORDER) {
      const spec = PORTAL_FACES[faceId];
      const pos = sphericalOrbitToPosition(spec.azimuthDeg, 10, DEFAULT_CAMERA_DISTANCE);
      const view = classifyPortalView([pos.x, pos.y, pos.z]);
      expect(view.dominantFace).toBe(faceId);
      expect(view.visibleFaces).toEqual([faceId]);
    }

    // Quarter-turn stepping preserves 45° corner track AND cardinal track cleanly
    expect(computeNextQuarterTurnAzimuth(42)).toBe(135);
    expect(computeNextQuarterTurnAzimuth(135)).toBe(225);
    expect(computeNextQuarterTurnAzimuth(225)).toBe(315);
    expect(computeNextQuarterTurnAzimuth(315)).toBe(45);
    expect(computeNextQuarterTurnAzimuth(0)).toBe(90);
    expect(computeNextQuarterTurnAzimuth(270)).toBe(0);
  });

  it('enforces safe face-zoom dolly bounds that never clip behind any portal aperture or cube face', () => {
    expect(MIN_CAMERA_DISTANCE).toBeGreaterThan(CUBE_BOUNDING_RADIUS + 0.25);
    expect(MIN_CAMERA_DISTANCE).toBeGreaterThan(APERTURE_PLANE_OFFSET + 0.9);
    expect(ZOOM_CAMERA_DISTANCE).toBeGreaterThanOrEqual(MIN_CAMERA_DISTANCE);
    expect(ZOOM_CAMERA_DISTANCE).toBeLessThan(DEFAULT_CAMERA_DISTANCE);
    expect(DEFAULT_CAMERA_DISTANCE).toBeLessThan(MAX_CAMERA_DISTANCE);

    expect(clampCameraDistance(0.2)).toBe(MIN_CAMERA_DISTANCE);
    expect(clampCameraDistance(-5.0)).toBe(MIN_CAMERA_DISTANCE);
    expect(clampCameraDistance(25.0)).toBe(MAX_CAMERA_DISTANCE);
    expect(clampCameraDistance(ZOOM_CAMERA_DISTANCE)).toBe(ZOOM_CAMERA_DISTANCE);

    for (const faceId of PORTAL_FACE_ORDER) {
      const f = PORTAL_FACES[faceId];
      const goal = computeFaceZoomGoal(faceId);

      expect(goal.distance).toBe(ZOOM_CAMERA_DISTANCE);
      // Camera normal projection must stay well in front of outer basalt wall AND recessed aperture
      const normalDist =
        goal.position[0] * f.normal[0] +
        goal.position[1] * f.normal[1] +
        goal.position[2] * f.normal[2];
      expect(normalDist, `${faceId} clears outer basalt face`).toBeGreaterThan(CUBE_HALF + 0.95);
      expect(normalDist, `${faceId} clears aperture plane`).toBeGreaterThan(
        APERTURE_PLANE_OFFSET + 1.05
      );

      const view = classifyPortalView(goal.position);
      expect(view.dominantFace).toBe(faceId);
      expect(view.visibleFaces).toContain(faceId);
    }
  });

  it('enforces strictly outward triangle winding across all basalt/brass solids and outward portal aperture planes', () => {
    const dummyMat = new THREE.MeshBasicMaterial();
    const assembly = buildPortalCubeAssembly({
      matteBasalt: dummyMat,
      basaltAccent: dummyMat,
      satinBrass: dummyMat,
      darkBrassFastener: dummyMat,
      portalMaterials: {
        north: dummyMat,
        east: dummyMat,
        south: dummyMat,
        west: dummyMat,
      },
    });

    const assertClosedSolidOutward = (label: string, geo: THREE.BufferGeometry) => {
      const pos = geo.attributes.position as THREE.BufferAttribute;
      const idx = geo.index;
      const triCount = idx ? idx.count / 3 : pos.count / 3;
      expect(triCount, `${label} triCount`).toBeGreaterThan(0);

      let signedVol = 0;
      let outwardDot = 0;
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      const c = new THREE.Vector3();
      const ab = new THREE.Vector3();
      const ac = new THREE.Vector3();
      const n = new THREE.Vector3();
      const cen = new THREE.Vector3();
      geo.computeBoundingBox();
      const boxCenter = new THREE.Vector3();
      geo.boundingBox!.getCenter(boxCenter);

      for (let t = 0; t < triCount; t++) {
        const i0 = idx ? idx.getX(t * 3) : t * 3;
        const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
        a.fromBufferAttribute(pos, i0);
        b.fromBufferAttribute(pos, i1);
        c.fromBufferAttribute(pos, i2);
        expect(Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(a.z)).toBe(true);
        signedVol += a.dot(b.clone().cross(c)) / 6;
        ab.subVectors(b, a);
        ac.subVectors(c, a);
        n.crossVectors(ab, ac);
        cen.copy(a).add(b).add(c).multiplyScalar(1 / 3).sub(boxCenter);
        outwardDot += n.dot(cen);
      }

      expect(signedVol, `${label} signedVol`).toBeGreaterThan(0);
      expect(outwardDot, `${label} outwardDot`).toBeGreaterThan(0);
    };

    // Standalone chamfered block check
    const blockGeo = createChamferedBasaltBlockGeometry(0.4, 0.5, 0.4, 0.02);
    assertClosedSolidOutward('StandaloneChamferedBasaltBlock', blockGeo);
    blockGeo.dispose();

    // Every closed solid mesh in the architectural cube assembly must have signedVol > 0 & outwardDot > 0
    expect(assembly.solidMeshes.length).toBeGreaterThanOrEqual(6);
    for (const mesh of assembly.solidMeshes) {
      assertClosedSolidOutward(mesh.name, mesh.geometry);
    }

    // All 4 recessed arched portal aperture planes must wind strictly outward along face.normal
    // and seat flush at APERTURE_PLANE_OFFSET without intersecting adjacent portal planes
    for (const faceId of PORTAL_FACE_ORDER) {
      const mesh = assembly.portalMeshes[faceId];
      expect(mesh).toBeDefined();
      expect(mesh.userData.portalFace).toBe(faceId);
      const f = PORTAL_FACES[faceId];
      const expectedN = new THREE.Vector3(...f.normal);

      const pos = mesh.geometry.attributes.position as THREE.BufferAttribute;
      const triCount = pos.count / 3;
      expect(triCount).toBeGreaterThanOrEqual(32);

      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      const c = new THREE.Vector3();
      const ab = new THREE.Vector3();
      const ac = new THREE.Vector3();
      const triN = new THREE.Vector3();

      for (let t = 0; t < triCount; t++) {
        a.fromBufferAttribute(pos, t * 3);
        b.fromBufferAttribute(pos, t * 3 + 1);
        c.fromBufferAttribute(pos, t * 3 + 2);

        // Every vertex sits on the recessed aperture plane and stays clear of adjacent face planes
        for (const v of [a, b, c]) {
          expect(v.dot(expectedN)).toBeCloseTo(APERTURE_PLANE_OFFSET, 5);
          const uCoord = Math.abs(v.x * f.right[0] + v.y * f.right[1] + v.z * f.right[2]);
          expect(uCoord).toBeLessThan(APERTURE_PLANE_OFFSET - 0.15);
          expect(uCoord).toBeLessThanOrEqual(ARCH_HALF_WIDTH + 0.01);
          expect(v.y).toBeGreaterThanOrEqual(ARCH_SILL_Y - 0.01);
          expect(v.y).toBeLessThanOrEqual(ARCH_SPRING_Y + ARCH_HALF_WIDTH + 0.01);
        }

        ab.subVectors(b, a);
        ac.subVectors(c, a);
        triN.crossVectors(ab, ac).normalize();
        expect(triN.dot(expectedN), `${faceId} tri ${t} outward winding`).toBeGreaterThan(0.999);
      }
    }

    assembly.dispose();
    dummyMat.dispose();
  });

  it('instantiates all exterior PBR materials and 4 dedicated TSL portal raymarch shaders cleanly', () => {
    const mats = createPortalMaterials();
    expect(mats.matteBasalt.colorNode).toBeTruthy();
    expect(mats.basaltAccent.colorNode).toBeTruthy();
    expect(mats.satinBrass.colorNode).toBeTruthy();
    expect(mats.darkBrassFastener.colorNode).toBeTruthy();

    for (const faceId of PORTAL_FACE_ORDER) {
      expect(mats.portalMaterials[faceId].colorNode).toBeTruthy();
      expect(mats.uHoverWeights[faceId].value).toBe(0);
      expect(mats.uPointerLocal[faceId].value).toBeInstanceOf(THREE.Vector3);
    }

    mats.dispose();
  });

  it('keeps all 8 brass cube corners inside viewport across default orbits and frames all 4 zoomed arched thresholds cleanly', () => {
    const cam = new THREE.PerspectiveCamera(35, 16 / 9, 0.08, 100);
    const pt = new THREE.Vector3();

    // 1. Default suspended framing: all 8 outer brass corner brackets (±0.774) clear top & bottom borders
    const outerCorner = CUBE_HALF + 0.014;
    const testAzimuths = [INITIAL_ORBIT_AZIMUTH_DEG, 45, 135, 225, 315, 0, 90];
    const testElevations = [-45, 0, INITIAL_ORBIT_ELEVATION_DEG, 45, 65];

    for (const az of testAzimuths) {
      for (const el of testElevations) {
        sphericalOrbitToPosition(az, el, DEFAULT_CAMERA_DISTANCE, cam.position);
        cam.lookAt(0, 0, 0);
        cam.updateMatrixWorld();

        for (const sx of [-1, 1]) {
          for (const sy of [-1, 1]) {
            for (const sz of [-1, 1]) {
              pt.set(sx * outerCorner, sy * outerCorner, sz * outerCorner).project(cam);
              expect(
                Math.abs(pt.y),
                `default corner (${sx},${sy},${sz}) at az=${az} el=${el}`
              ).toBeLessThanOrEqual(0.92);
              expect(Math.abs(pt.x)).toBeLessThanOrEqual(0.92);
            }
          }
        }
      }
    }

    // 2. Zoomed cardinal views: full arched portal crown, sill, and springlines stay cleanly inside frame
    for (const faceId of PORTAL_FACE_ORDER) {
      const goal = computeFaceZoomGoal(faceId);
      cam.position.set(goal.position[0], goal.position[1], goal.position[2]);
      cam.lookAt(0, 0, 0);
      cam.updateMatrixWorld();

      const keyPoints: Array<[string, number, number]> = [
        ['crown', 0, ARCH_SPRING_Y + ARCH_HALF_WIDTH],
        ['sill', 0, ARCH_SILL_Y],
        ['leftSpring', -ARCH_HALF_WIDTH, ARCH_SPRING_Y],
        ['rightSpring', ARCH_HALF_WIDTH, ARCH_SPRING_Y],
      ];

      for (const [label, u, v] of keyPoints) {
        const cPos = apertureUvToCubeLocal(faceId, u, v);
        pt.set(cPos[0], cPos[1], cPos[2]).project(cam);
        expect(pt.y, `${faceId} zoomed ${label} top`).toBeLessThanOrEqual(0.92);
        expect(pt.y, `${faceId} zoomed ${label} bottom`).toBeGreaterThanOrEqual(-0.95);
        expect(Math.abs(pt.x), `${faceId} zoomed ${label} horiz`).toBeLessThanOrEqual(0.85);
      }
    }
  });

  it('guarantees zero raymarch step exhaustion across 21x21 aperture grids on all 4 worlds from zoomed goals and all 45° corners', () => {
    const gpuBudgets: Record<PortalFaceId, { steps: number; maxDist: number }> = {
      north: { steps: 80, maxDist: 34 },
      east: { steps: 78, maxDist: 32 },
      south: { steps: 80, maxDist: 27 },
      west: { steps: 96, maxDist: 28 },
    };

    const cornerAzimuths = [45, 135, 225, 315];

    for (const faceId of PORTAL_FACE_ORDER) {
      const budget = gpuBudgets[faceId];
      const viewpoints: Array<{ label: string; pos: [number, number, number] }> = [
        { label: 'zoomed', pos: computeFaceZoomGoal(faceId).position },
      ];

      for (const az of cornerAzimuths) {
        const cornerVec = sphericalOrbitToPosition(az, 16, DEFAULT_CAMERA_DISTANCE);
        const cornerPos: [number, number, number] = [cornerVec.x, cornerVec.y, cornerVec.z];
        if (classifyPortalView(cornerPos).visibleFaces.includes(faceId)) {
          viewpoints.push({ label: `corner-${az}deg`, pos: cornerPos });
        }
      }

      // Every cardinal portal must be audited from its zoomed threshold AND both flanking 45° corners
      expect(viewpoints.length, `${faceId} viewpoint count`).toBe(3);

      for (const vp of viewpoints) {
        let sampled = 0;
        let exhaustedNearSurface = 0;

        for (let iu = -10; iu <= 10; iu++) {
          for (let iv = -10; iv <= 10; iv++) {
            const u = (iu / 10) * (ARCH_HALF_WIDTH - 0.02);
            const v =
              ARCH_SILL_Y +
              0.02 +
              ((iv + 10) / 20) * (ARCH_SPRING_Y + ARCH_HALF_WIDTH - ARCH_SILL_Y - 0.04);
            if (!isPointInsideArchAperture(u, v, -0.015)) continue;

            sampled++;
            const frag = apertureUvToCubeLocal(faceId, u, v);
            const ray = transformCameraRayToPortalLocal(faceId, frag, vp.pos);
            const res = raymarchPortalWorldCpu(
              faceId,
              ray.ro,
              ray.rd,
              0,
              budget.steps,
              budget.maxDist
            );

            if (!res.hit && res.distance < budget.maxDist - 0.5 && res.minSdf < 0.08) {
              exhaustedNearSurface++;
            }
          }
        }

        expect(sampled, `${faceId} [${vp.label}] sampled count`).toBeGreaterThan(250);
        expect(
          exhaustedNearSurface,
          `${faceId} [${vp.label}] step-exhaustion near surface`
        ).toBe(0);
      }
    }

    // Verify East zoomed elevation upgrade (14°) and helical handrail Lipschitz normalization (|grad d| <= 1.05)
    expect(PORTAL_FACES.east.zoomElevationDeg).toBe(14);
    const eps = 0.002;
    for (let k = 0; k < 8; k++) {
      const th = (k / 8) * Math.PI * 2;
      const rTest = 1.16 + 0.06;
      const px = Math.cos(th) * rTest;
      const pz = 2.4 + Math.sin(th) * rTest;
      const py = -1.72 - ((th + Math.PI * 0.5) / (Math.PI * 2)) * 4.8 + 0.78 + 0.04;
      const gx = (evalEastStairwellSdfCpu(px + eps, py, pz) - evalEastStairwellSdfCpu(px - eps, py, pz)) / (2 * eps);
      const gy = (evalEastStairwellSdfCpu(px, py + eps, pz) - evalEastStairwellSdfCpu(px, py - eps, pz)) / (2 * eps);
      const gz = (evalEastStairwellSdfCpu(px, py, pz + eps) - evalEastStairwellSdfCpu(px, py, pz - eps)) / (2 * eps);
      expect(Math.hypot(gx, gy, gz), `East rail grad at step ${k}`).toBeLessThanOrEqual(1.06);
    }
  });

  it('frames the West sandstone arch & sculpted ribs across elevated/corner views and carves the South vaulted sanctuary apse', () => {
    // 1. West threshold remains strictly open air (d > 0.05) across the full arched opening at z = 0
    for (let iu = -6; iu <= 6; iu++) {
      for (let iv = -6; iv <= 6; iv++) {
        const u = (iu / 6) * (ARCH_HALF_WIDTH - 0.015);
        const v =
          ARCH_SILL_Y +
          0.015 +
          ((iv + 6) / 12) * (ARCH_SPRING_Y + ARCH_HALF_WIDTH - ARCH_SILL_Y - 0.03);
        if (!isPointInsideArchAperture(u, v, -0.01)) continue;
        const d0 = evalWestCanyonSdfCpu(u * PORTAL_WORLD_SCALE, v * PORTAL_WORLD_SCALE, 0);
        expect(d0, `West threshold open air at u=${u.toFixed(2)},v=${v.toFixed(2)}`).toBeGreaterThan(0.05);
      }
    }

    // 2. West natural rock arch is cleanly hit from zoomed (4°), elevated cardinal (17°),
    //    and dual-world oblique corner sightlines (245° SW & 295° NW at 16°), while 45° corners
    //    (225° SW & 315° NW at 17°) cleanly frame the sculpted foreground/midground sandstone ribs (z ~ 2.2..4.0)
    const countWestHitsInBand = (
      az: number,
      el: number,
      dist: number,
      zMin: number,
      zMax: number,
      yMin: number
    ) => {
      const camVec = sphericalOrbitToPosition(az, el, dist);
      const camPos: [number, number, number] = [camVec.x, camVec.y, camVec.z];
      let count = 0;
      for (let iu = -10; iu <= 10; iu++) {
        for (let iv = -10; iv <= 10; iv++) {
          const u = (iu / 10) * (ARCH_HALF_WIDTH - 0.02);
          const v =
            ARCH_SILL_Y +
            0.02 +
            ((iv + 10) / 20) * (ARCH_SPRING_Y + ARCH_HALF_WIDTH - ARCH_SILL_Y - 0.04);
          if (!isPointInsideArchAperture(u, v, -0.015)) continue;
          const frag = apertureUvToCubeLocal('west', u, v);
          const ray = transformCameraRayToPortalLocal('west', frag, camPos);
          const res = raymarchPortalWorldCpu('west', ray.ro, ray.rd, 0, 96, 28);
          if (res.hit && res.hitPos[2] >= zMin && res.hitPos[2] <= zMax && res.hitPos[1] >= yMin) {
            count++;
          }
        }
      }
      return count;
    };

    expect(
      countWestHitsInBand(270, 4, ZOOM_CAMERA_DISTANCE, 5.0, 6.7, 0.35),
      'West zoomed rock arch hits'
    ).toBeGreaterThanOrEqual(30);
    expect(
      countWestHitsInBand(270, 17, DEFAULT_CAMERA_DISTANCE, 5.0, 6.7, 0.0),
      'West elevated 17° arch soffit hits'
    ).toBeGreaterThanOrEqual(2);
    expect(
      countWestHitsInBand(245, 16, DEFAULT_CAMERA_DISTANCE, 5.0, 6.7, -0.2),
      'West oblique SW dual-corner arch hits'
    ).toBeGreaterThanOrEqual(2);
    expect(
      countWestHitsInBand(225, 17, DEFAULT_CAMERA_DISTANCE, 2.2, 4.0, -0.8),
      'West 225° SW 45° corner midground sandstone rib hits'
    ).toBeGreaterThanOrEqual(15);
    expect(
      countWestHitsInBand(315, 17, DEFAULT_CAMERA_DISTANCE, 2.2, 4.0, -0.8),
      'West 315° NW 45° corner midground sandstone rib hits'
    ).toBeGreaterThanOrEqual(15);

    // 3. South vaulted Romanesque sanctuary apse recess (r = 1.45), stepped altar plinth & recessed high oculus
    //    Interior of curved apse recess behind z = 23.0 is open air (unlike old flat dBackWall = 23 - pz)
    expect(evalSouthCisternSdfCpu(0, 0.25, 23.75)).toBeGreaterThan(0.5);
    expect(evalSouthCisternSdfCpu(0, 0.25, 24.55)).toBeLessThan(0);

    // Stepped altar plinth rises cleanly inside the apse with open air above the altar mensa
    expect(evalSouthCisternSdfCpu(0, -1.60, 23.42)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0, -0.62, 23.62)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0, -0.35, 23.62)).toBeGreaterThan(0.1);

    // Recessed high sanctuary oculus carves into the apse conch and terminates on its backplate
    expect(evalSouthCisternSdfCpu(0, 1.22, 24.42)).toBeGreaterThan(0.05);
    expect(evalSouthCisternSdfCpu(0, 1.22, 24.72)).toBeLessThan(0);

    // Nave rays passing clear of the 3 staggered lanterns reach deep into the carved sanctuary apse (z > 23.1 m)
    const southApseRay = raymarchPortalWorldCpu('south', [0.62, 0.25, 0], [0.0, 0.0, 1.0], 0, 80, 27);
    expect(southApseRay.hit).toBe(true);
    expect(southApseRay.hitPos[2]).toBeGreaterThan(23.1);
    expect(southApseRay.hitPos[2]).toBeLessThan(24.6);

    // Center nave ray below the lanterns strikes the stepped sanctuary altar plinth inside the apse
    const southAltarRay = raymarchPortalWorldCpu('south', [0.0, -0.78, 0], [0.0, 0.0, 1.0], 0, 80, 27);
    expect(southAltarRay.hit).toBe(true);
    expect(southAltarRay.hitPos[2]).toBeGreaterThan(23.0);
    expect(southAltarRay.hitPos[2]).toBeLessThan(23.5);

    // 4. South upgraded architectural craft invariants:
    //    - Flanking threshold mooring bollards solid at (±1.24, -1.50, 0.56) while keeping center quay clear
    expect(evalSouthCisternSdfCpu(1.24, -1.5, 0.56)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(-1.24, -1.5, 0.56)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0.0, -1.45, 0.56)).toBeGreaterThan(0.25);

    //    - Flush ceiling boss rosette below longitudinal crown spine at (0, 2.86, 3.42)
    expect(evalSouthCisternSdfCpu(0.0, 2.86, 3.42)).toBeLessThan(0);

    //    - Pierced rose oculus bronze hub ring solid at r = 0.145 while keeping center eye strictly open
    expect(evalSouthCisternSdfCpu(0.145, 1.22, 24.36)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0.0, 1.22, 24.36)).toBeGreaterThan(0.08);

    //    - Twin forged-iron altar braziers solid at (±0.43, -0.365, 23.58) while keeping mensa center open
    expect(evalSouthCisternSdfCpu(0.43, -0.365, 23.58)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(-0.43, -0.365, 23.58)).toBeLessThan(0);

    //    - Byzantine longitudinal, transverse & cross-nave forged-iron cistern tie-rods + turnbuckles
    expect(evalSouthCisternSdfCpu(1.88, 0.88, 3.45)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(-1.88, 0.88, 3.45)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(2.25, 0.88, 1.85)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0.0, 0.96, 1.85)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0.85, 0.96, 1.85)).toBeLessThan(0);
    expect(evalSouthCisternSdfCpu(0.0, 0.96, 8.25)).toBeLessThan(0);

    //    - Lipschitz safety check (|grad d| <= 1.08) around foreground blackened-iron lantern, ogee cupola & bollard
    const epsS = 0.002;
    const southGradPoints: ReadonlyArray<[number, number, number]> = [
      [0.24, 0.19, 3.42],
      [0.18, 0.56, 3.42],
      [0.09, -0.27, 3.42],
      [1.12, -1.32, 0.56],
    ];
    for (const [px, py, pz] of southGradPoints) {
      const gx = (evalSouthCisternSdfCpu(px + epsS, py, pz) - evalSouthCisternSdfCpu(px - epsS, py, pz)) / (2 * epsS);
      const gy = (evalSouthCisternSdfCpu(px, py + epsS, pz) - evalSouthCisternSdfCpu(px, py - epsS, pz)) / (2 * epsS);
      const gz = (evalSouthCisternSdfCpu(px, py, pz + epsS) - evalSouthCisternSdfCpu(px, py, pz - epsS)) / (2 * epsS);
      expect(Math.hypot(gx, gy, gz), `South SDF grad at (${px},${py},${pz})`).toBeLessThanOrEqual(1.08);
    }
  });

  it('crafts the West catenary suspension bridge, iron capstans, waterfall travertine pool, deep gorge river, and Petra cliff sanctuary', () => {
    // 1. Twin foreground forged-iron cable capstans & seated bridge stanchion piers (zero floating towers!)
    expect(evalWestCanyonSdfCpu(WEST_CAPSTAN_X, -1.55, WEST_CAPSTAN_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(-WEST_CAPSTAN_X, -1.55, WEST_CAPSTAN_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(0.0, -1.5, WEST_CAPSTAN_Z)).toBeGreaterThan(0.2);

    // Near & far stanchion posts sit squarely on solid stone piers (never hovering past cliff edges)
    expect(evalWestCanyonSdfCpu(WEST_BRIDGE_TOWER_X, -1.7, WEST_STANCHION_NEAR_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(-WEST_BRIDGE_TOWER_X, -1.7, WEST_STANCHION_NEAR_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(WEST_BRIDGE_TOWER_X, -1.61, WEST_STANCHION_FAR_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(-WEST_BRIDGE_TOWER_X, -1.61, WEST_STANCHION_FAR_Z)).toBeLessThan(0);

    // 2. True gravitational catenary sag & Roebling inward cable cradle across the gorge span
    const yNear = evalBridgeDeckYCpu(1.15);
    const yMid = evalBridgeDeckYCpu(5.8);
    const yFar = evalBridgeDeckYCpu(11.0);
    expect(yMid).toBeLessThan(yNear - 0.15);
    expect(yMid).toBeLessThan(yFar - 0.35);
    expect(evalBridgeCableXCpu(6.08)).toBeLessThan(evalBridgeCableXCpu(WEST_STANCHION_NEAR_Z) - 0.12);

    // Solid weathered cedar plank at plank center vs open physical air gap between slats!
    const zPlank12 = WEST_BRIDGE_Z0 + 12 * 0.24; // 3.98 m
    const yPlank12 = evalBridgeDeckYCpu(zPlank12);
    expect(evalWestCanyonSdfCpu(0.0, yPlank12, zPlank12)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(0.0, yPlank12, zPlank12 + 0.12)).toBeGreaterThan(0.008);

    // 3. Recessed left-cliff travertine catch-basin & strict chasm clearance from suspension bridge!
    expect(evalWestCanyonSdfCpu(WEST_POOL_X + 0.25, WEST_POOL_WATER_Y - 0.05, WEST_POOL_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(WEST_POOL_X + 0.25, WEST_POOL_WATER_Y + 0.12, WEST_POOL_Z)).toBeGreaterThan(0.08);
    // Open chasm air gap between travertine rimstone shelf (x <= -1.25 m) and left bridge cables (x >= -0.80 m)
    expect(evalWestCanyonSdfCpu(-1.02, WEST_POOL_WATER_Y, WEST_POOL_Z)).toBeGreaterThan(0.14);

    // Steep downward gaze past the suspension bridge plunges all the way to the -6.4 m gorge river
    const deepGorgeRay = raymarchPortalWorldCpu(
      'west',
      [0.98, -1.1, 1.35],
      [0.02, -0.82, 0.572],
      0,
      96,
      28
    );
    expect(deepGorgeRay.hit).toBe(true);
    expect(deepGorgeRay.hitPos[1]).toBeCloseTo(WEST_GORGE_WATER_Y, 1);

    // 4. Sunlit Petra rock-cut cliff sanctuary: fluted columns solid, central doorway deep (> 14.5 m),
    //    and zero rectangular back-wall sticking up above the sloping triangular pediment!
    expect(evalWestCanyonSdfCpu(0.68, -0.86, 13.38)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(-0.68, -0.86, 13.38)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(0.0, 0.08, 13.42)).toBeLessThan(0); // Triangular pediment tympanum
    expect(evalWestCanyonSdfCpu(1.45, 0.12, 13.58)).toBeGreaterThan(0.05); // Clipped above sloping raking cornice!
    const doorwayRay = raymarchPortalWorldCpu('west', [0.0, -0.98, 11.5], [0, 0, 1], 0, 96, 28);
    expect(doorwayRay.hit).toBe(true);
    expect(doorwayRay.hitPos[2]).toBeGreaterThan(14.5);

    // 5. Lipschitz gradient safety (|grad d| <= 1.08) across iron capstan, catenary cable, bridge plank, arch & cliff column
    const epsW = 0.002;
    const westGradPoints: ReadonlyArray<[number, number, number]> = [
      [WEST_CAPSTAN_X + 0.16, -1.55, WEST_CAPSTAN_Z],
      [evalBridgeCableXCpu(4.5) + 0.05, evalBridgeCableYCpu(4.5) + 0.04, 4.5],
      [0.2, yPlank12 + 0.06, zPlank12],
      [0.0, 0.48, 5.42],
      [0.68, -0.86, 13.22],
    ];
    for (const [px, py, pz] of westGradPoints) {
      const gx = (evalWestCanyonSdfCpu(px + epsW, py, pz) - evalWestCanyonSdfCpu(px - epsW, py, pz)) / (2 * epsW);
      const gy = (evalWestCanyonSdfCpu(px, py + epsW, pz) - evalWestCanyonSdfCpu(px, py - epsW, pz)) / (2 * epsW);
      const gz = (evalWestCanyonSdfCpu(px, py, pz + epsW) - evalWestCanyonSdfCpu(px, py, pz - epsW)) / (2 * epsW);
      expect(Math.hypot(gx, gy, gz), `West SDF grad at (${px},${py},${pz})`).toBeLessThanOrEqual(1.08);
    }
  });

  it('enforces West Canyon mathematical invariants: conservative envelope, global Lipschitz <= 1.12, zero guard discontinuities, zero self-shadow mismatch, and cliff-embedded clearances', () => {
    // 1. Stage-1 Envelope Conservatism Gate: dEnv <= dExact + 0.015 across 3D canyon grid (z in [0.2, 24])
    let envViolations = 0;
    let maxEnvExcess = 0;
    for (let pz = 0.2; pz <= 24.0; pz += 0.85) {
      for (let py = -6.4; py <= 3.6; py += 0.7) {
        for (let px = -4.2; px <= 4.2; px += 0.7) {
          const dEnv = evalWestCanyonEnvelopeCpu(px, py, pz);
          const dExact = evalWestCanyonSdfCpu(px, py, pz, 0);
          const excess = dEnv - dExact;
          if (excess > maxEnvExcess) maxEnvExcess = excess;
          if (excess > 0.015 && dEnv > 0.015) envViolations++;
        }
      }
    }
    expect(envViolations, `West envelope overestimation count (maxExcess=${maxEnvExcess.toFixed(4)})`).toBe(0);

    // 2. Global Near-Surface Lipschitz Gate: |grad d| <= 1.12 across grotto, spillway, arch, capstans, bridge & sanctuary
    const epsL = 0.002;
    let maxGrad = 0;
    let lipViolations = 0;
    for (let pz = 0.3; pz <= 15.0; pz += 0.45) {
      for (let py = -4.2; py <= 2.4; py += 0.35) {
        for (let px = -3.8; px <= 3.2; px += 0.35) {
          const d = evalWestCanyonSdfCpu(px, py, pz, 0);
          if (Math.abs(d) > 0.14) continue;
          const gx = (evalWestCanyonSdfCpu(px + epsL, py, pz) - evalWestCanyonSdfCpu(px - epsL, py, pz)) / (2 * epsL);
          const gy = (evalWestCanyonSdfCpu(px, py + epsL, pz) - evalWestCanyonSdfCpu(px, py - epsL, pz)) / (2 * epsL);
          const gz = (evalWestCanyonSdfCpu(px, py, pz + epsL) - evalWestCanyonSdfCpu(px, py, pz - epsL)) / (2 * epsL);
          const mag = Math.hypot(gx, gy, gz);
          if (mag > maxGrad) maxGrad = mag;
          if (mag > 1.12) lipViolations++;
        }
      }
    }
    expect(lipViolations, `West near-surface Lipschitz violations (maxGrad=${maxGrad.toFixed(4)})`).toBe(0);

    // 3. Zero Guard-Clip Discontinuity Gate: |d(p + 0.01) - d(p)| <= 0.025 across all historical guard planes
    //    (arch y = -0.75 & -2.25, capstan y = -1.13, temple y = 0.75, pool zone z = 2.53 / 5.83)
    const stepH = 0.01;
    let maxJump = 0;
    const assertNoJump = (x: number, y: number, z: number, axis: 'x' | 'y' | 'z') => {
      const d0 = evalWestCanyonSdfCpu(x, y, z, 0);
      const d1 = evalWestCanyonSdfCpu(
        x + (axis === 'x' ? stepH : 0),
        y + (axis === 'y' ? stepH : 0),
        z + (axis === 'z' ? stepH : 0),
        0
      );
      const jump = Math.abs(d1 - d0);
      if (jump > maxJump) maxJump = jump;
      expect(jump, `Guard discontinuity at (${x},${y},${z}) along ${axis}`).toBeLessThanOrEqual(0.025);
    };
    for (const x of [-3.0, -2.5, -2.0, -1.2, 0.0, 1.0]) {
      assertNoJump(x, -0.755, 5.2, 'y');
      assertNoJump(x, -2.255, 5.42, 'y');
      assertNoJump(x, 0.745, 13.0, 'y');
    }
    for (const x of [-WEST_CAPSTAN_X, WEST_CAPSTAN_X]) {
      assertNoJump(x, -1.135, WEST_CAPSTAN_Z, 'y');
      assertNoJump(x, -1.125, WEST_CAPSTAN_Z, 'y');
    }
    for (const y of [-2.06, -0.5, 0.45]) {
      assertNoJump(-2.2, y, 2.525, 'z');
      assertNoJump(-2.2, y, 5.825, 'z');
    }
    expect(maxJump).toBeLessThanOrEqual(0.025);

    // 4. Zero Self-Shadow Mismatch Gate: shadow SDF never falsely self-occludes sunlit exterior surfaces
    const sunLen = Math.hypot(0.46, 0.77, -0.44);
    const sunDir: [number, number, number] = [0.46 / sunLen, 0.77 / sunLen, -0.44 / sunLen];
    let shadowTested = 0;
    let selfShadowMismatches = 0;
    for (let pz = 0.8; pz <= 14.0; pz += 0.4) {
      for (let py = -3.6; py <= 1.8; py += 0.28) {
        for (let px = -3.6; px <= 2.6; px += 0.28) {
          const d = evalWestCanyonSdfCpu(px, py, pz, 0);
          if (Math.abs(d) > 0.025) continue;
          const gx = (evalWestCanyonSdfCpu(px + epsL, py, pz) - evalWestCanyonSdfCpu(px - epsL, py, pz)) / (2 * epsL);
          const gy = (evalWestCanyonSdfCpu(px, py + epsL, pz) - evalWestCanyonSdfCpu(px, py - epsL, pz)) / (2 * epsL);
          const gz = (evalWestCanyonSdfCpu(px, py, pz + epsL) - evalWestCanyonSdfCpu(px, py, pz - epsL)) / (2 * epsL);
          const gl = Math.hypot(gx, gy, gz) || 1;
          const nx = gx / gl;
          const ny = gy / gl;
          const nz = gz / gl;
          const ndl = nx * sunDir[0] + ny * sunDir[1] + nz * sunDir[2];
          if (ndl <= 0.25) continue;

          // Only test genuinely unoccluded points (exact SDF is open air at shadow start offset)
          const sx = px + nx * 0.028 + sunDir[0] * 0.06;
          const sy = py + ny * 0.028 + sunDir[1] * 0.06;
          const sz = pz + nz * 0.028 + sunDir[2] * 0.06;
          if (evalWestCanyonSdfCpu(sx, sy, sz, 0) <= 0.01) continue;

          shadowTested++;
          const dSh = evalWestCanyonShadowCpu(sx, sy, sz, 0);
          if (dSh <= -0.005) selfShadowMismatches++;
        }
      }
    }
    expect(shadowTested).toBeGreaterThan(80);
    expect(selfShadowMismatches, 'West self-shadow mismatch count').toBe(0);

    // 5. Architectural Embedment, Clearances, Exact Mid-Wire, Far Back-Stays, Petra Alcove & Braziers
    // (a) Travertine terrace rear continuously embedded into left cliff wall (zero floating gap behind basin)
    for (const x of [-3.4, -3.2, -3.05, -2.95]) {
      expect(evalWestCanyonSdfCpu(x, -2.18, WEST_POOL_Z), `Basin rear embedded at x=${x}`).toBeLessThan(0);
    }
    // (b) Upper spillway shelf solidly embedded into left cliff (zero sky gap behind) & waterfall launch clear
    for (const x of [-3.8, -3.4, -3.0, -2.75]) {
      expect(evalWestCanyonSdfCpu(x, 0.45, FALL_UPPER_Z), `Spillway embedded at x=${x}`).toBeLessThan(0);
    }
    expect(evalWestCanyonSdfCpu(FALL_UPPER_LIP_X, FALL_UPPER_TOP_Y, FALL_UPPER_Z)).toBeGreaterThanOrEqual(0.04);
    expect(evalWestCanyonSdfCpu(FALL_UPPER_LIP_X - 0.18, FALL_UPPER_CHANNEL_FLOOR_Y - 0.04, FALL_UPPER_Z)).toBeLessThan(0);
    // (c) Lower cascade clear of rock apron & >= 0.40 m clear of left bridge cable all the way to -6.4 m
    const cableLeftAtWeir = -evalBridgeCableXCpu(FALL_LOWER_Z);
    for (const y of [-2.18, -2.6, -3.8, -5.8]) {
      const dropL = Math.max(0, Math.min(1, (FALL_LOWER_TOP_Y - y) / (FALL_LOWER_TOP_Y - FALL_LOWER_BOT_Y)));
      const xPlume = FALL_LOWER_LIP_X + Math.sqrt(dropL + 0.015) * FALL_LOWER_ARC_DX;
      expect(evalWestCanyonSdfCpu(xPlume, y, FALL_LOWER_Z), `Lower fall rock clearance at y=${y}`).toBeGreaterThan(0.01);
      expect(cableLeftAtWeir - (xPlume + 0.11), `Lower fall cable clearance at y=${y}`).toBeGreaterThanOrEqual(0.4);
    }
    // (d) Exact mid-wire attachment across all 15 hangers & solid far back-stay anchor tie-rods
    for (let hIdx = 0; hIdx <= 14; hIdx++) {
      const hZ = Math.min(10.54, 1.58 + hIdx * 0.64);
      const xC = evalBridgeCableXCpu(hZ);
      const yC = evalBridgeCableYCpu(hZ);
      const xD = evalBridgeDeckHalfWCpu(hZ);
      const yD = evalBridgeDeckYCpu(hZ);
      expect(Math.abs(evalMidWireXCpu(hZ) - 0.5 * (xC + xD))).toBeLessThan(1e-5);
      expect(Math.abs(evalMidWireYCpu(hZ) - 0.5 * (yC + yD))).toBeLessThan(1e-5);
    }
    const farStayMidX = 0.5 * (WEST_BRIDGE_TOWER_X + WEST_FAR_ANCHOR_X);
    const farStayMidY = 0.5 * (-0.98 + WEST_FAR_ANCHOR_Y);
    const farStayMidZ = 0.5 * (WEST_STANCHION_FAR_Z + WEST_FAR_ANCHOR_Z);
    expect(evalWestCanyonSdfCpu(farStayMidX, farStayMidY, farStayMidZ)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(-farStayMidX, farStayMidY, farStayMidZ)).toBeLessThan(0);
    // (e) Towering rear Petra cliff solid high above temple, carved arched alcove open, twin braziers solid
    expect(evalWestCanyonSdfCpu(0.0, 2.4, 14.8)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(1.2, -0.5, 13.85)).toBeGreaterThan(0.05);
    expect(evalWestCanyonSdfCpu(-1.2, -0.5, 13.85)).toBeGreaterThan(0.05);
    expect(evalWestCanyonSdfCpu(WEST_BRAZIER_X, WEST_BRAZIER_Y, WEST_BRAZIER_Z)).toBeLessThan(0);
    expect(evalWestCanyonSdfCpu(-WEST_BRAZIER_X, WEST_BRAZIER_Y, WEST_BRAZIER_Z)).toBeLessThan(0);
  });
});
