import * as THREE from 'three/webgpu';
import { getDayByNumber } from '../../core/manifest';
import { MINERAL_PALETTE, type PigmentKey } from '../../core/palette';
import { SpecimenStage } from '../../core/stage/SpecimenStage';
import {
  DeformableWaterCylinder,
  buildBaseCausticDiscGeometry,
  buildBorosilicateBeakerGeometry,
  buildGraduatedMarkingsGeometry,
  buildMineralCrumbGeometry,
  buildStirringRodGeometry,
  buildSubdividedUnitCubeGeometry,
  createGraduatedMarkingsTexture,
} from './beakerGeometry';
import {
  createBeakerStudioEnvironment,
  createDissolveMaterials,
} from './dissolveMaterials';
import { createDissolvePlumesSystem } from './dissolvePlumesCompute';
import {
  BEAKER_BOTTOM_OUTER_Y,
  BEAKER_INNER_FLOOR_Y,
  BEAKER_OUTER_RADIUS,
  BEAKER_TOP_Y,
  BUBBLE_COUNT,
  CRUMB_COUNT,
  DISSOLVE_PIGMENT_CYCLE,
  MAX_ACTIVE_CUBES,
  WATER_RADIUS,
  WATER_REST_Y,
  BeakerDissolveSim,
  evalCrystalErosionMetrics,
  type Day30TelemetryState,
} from './dissolveSim';

declare global {
  interface Window {
    __DAY30__?: {
      getState: () => Day30TelemetryState;
      setCameraPose?: (
        pos: readonly [number, number, number],
        target: readonly [number, number, number],
        fov?: number
      ) => void;
      driveDemo?: {
        flush: (dropStarter?: boolean) => void;
        dropCube: (worldX?: number, worldZ?: number, pigment?: PigmentKey) => void;
        setStirRod: (active: boolean, x?: number, z?: number, dtSec?: number) => void;
        prewarmSteps: (steps: number, dtSec?: number) => void;
      };
    };
  }
}

// Pre-allocated module-scope scratch objects (strictly zero per-frame GC allocations)
const _raycaster = new THREE.Raycaster();
const _ndc = new THREE.Vector2();
const _stirPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.05);
const _meniscusPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -WATER_REST_Y);
const _planeHit = new THREE.Vector3();
const _localHit = new THREE.Vector3();
const _instMat = new THREE.Matrix4();
const _instPos = new THREE.Vector3();
const _instScale = new THREE.Vector3();
const _instQuat = new THREE.Quaternion();
const _instEuler = new THREE.Euler();
const _upVec = new THREE.Vector3(0, 1, 0);
const _velDir = new THREE.Vector3(0, 1, 0);

// Pre-baked linear RGB table for fast zero-allocation crumb color sync
const PIGMENT_LINEAR_RGB: ReadonlyArray<readonly [number, number, number]> =
  DISSOLVE_PIGMENT_CYCLE.map((key) => MINERAL_PALETTE[key].rInfLinear);

// Deterministic per-instance crystalline salt grain aspect ratios (compact cubic/rhombohedral salt grains; zero rice-sprinkle needles!)
const CRUMB_ASPECT_X = new Float32Array(CRUMB_COUNT);
const CRUMB_ASPECT_Y = new Float32Array(CRUMB_COUNT);
const CRUMB_ASPECT_Z = new Float32Array(CRUMB_COUNT);
{
  const detHash = (n: number): number => {
    let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b);
    x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
    return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < CRUMB_COUNT; i++) {
    const hHabit = detHash(i * 3 + 11);
    const hA = detHash(i * 7 + 29);
    const hB = detHash(i * 13 + 47);
    const hC = detHash(i * 19 + 73);
    let ax: number;
    let ay: number;
    let az: number;
    if (hHabit < 0.45) {
      // Cubic / tabular halite-like mineral crystal grain
      ax = 1.05 + hA * 0.20;
      ay = 0.68 + hB * 0.18;
      az = 0.96 + hC * 0.20;
    } else if (hHabit < 0.82) {
      // Rhombohedral calcite-like mineral grain
      ax = 0.98 + hA * 0.22;
      ay = 0.84 + hB * 0.20;
      az = 0.90 + hC * 0.20;
    } else {
      // Slightly cleaved mineral chip
      ax = 1.16 + hA * 0.22;
      ay = 0.72 + hB * 0.18;
      az = 0.82 + hC * 0.18;
    }
    const norm = Math.cbrt(ax * ay * az);
    CRUMB_ASPECT_X[i] = ax / norm;
    CRUMB_ASPECT_Y[i] = ay / norm;
    CRUMB_ASPECT_Z[i] = az / norm;
  }
}

/**
 * Day 30 — Dissolve:
 * "Effervescent Mineral Cubes in a Borosilicate Glass Beaker"
 *
 * Interactive Contract:
 *  - Click over the beaker (or tap Space): Drops a fresh crisp crystalline mineral cube
 *    (cycling celadonGlauconite -> realgarAmber -> azuritePrussian -> cinnabarVermilion -> yellowOchre,
 *    up to 4 concurrent dissolving cubes mixing colors in the bath) with an immediate splash ripple.
 *  - Drag inside the beaker: Smoothly dips and sweeps the slender borosilicate glass stirring rod
 *    to whip up a central vortex swirling cubes, detaching crumbs, silver bubbles, and marbled dye ribbons.
 *  - Drag empty space outside the beaker: Smooth 360-degree 3D orbit around the suspended specimen.
 *  - Double-click empty space: Flushes the beaker clean with clear water and drops one crisp starter cube.
 */
export async function bootDay30Dissolve(): Promise<SpecimenStage> {
  const dayEntry = getDayByNumber(30);
  const stage = await SpecimenStage.create({
    day: dayEntry,
    cameraPosition: [0.0, 0.72, 4.38],
    fov: 34,
    enableOrbit: true,
    enableShadows: true,
  });

  stage.controls.target.set(0.0, 0.02, 0.0);
  stage.controls.minDistance = 2.05;
  stage.controls.maxDistance = 7.6;
  stage.controls.minPolarAngle = 0.16;
  stage.controls.maxPolarAngle = Math.PI * 0.88;
  stage.controls.rotateSpeed = 0.62;
  stage.controls.update();

  // High-contrast dark-field glass-lab PMREM studio softbox reflections
  const studioEnv = createBeakerStudioEnvironment(stage.renderer);
  stage.scene.environment = studioEnv.texture;
  stage.scene.environmentIntensity = 1.24;

  // Harmonize key/rim shadows tightly around the suspended laboratory beaker
  let dirIdx = 0;
  for (const child of stage.scene.children) {
    if (child instanceof THREE.DirectionalLight) {
      if (dirIdx === 0) {
        child.position.set(2.8, 4.4, 3.3);
        child.intensity = 2.55;
        child.shadow.mapSize.set(1024, 1024);
        const d = 1.5;
        child.shadow.camera.left = -d;
        child.shadow.camera.right = d;
        child.shadow.camera.top = d;
        child.shadow.camera.bottom = -d;
        child.shadow.camera.near = 1.0;
        child.shadow.camera.far = 11.5;
        child.shadow.bias = -0.00035;
        child.shadow.camera.updateProjectionMatrix();
      } else if (dirIdx === 1) {
        child.intensity = 0.90;
      } else if (dirIdx === 2) {
        child.intensity = 1.72;
      }
      dirIdx++;
    }
  }

  // Subtle warm studio uplift beneath the thick solid borosilicate base heel (kept low so it never hotspots the heel wall)
  const baseBounce = new THREE.PointLight(0xeae3d2, 0.42, 5.4, 2.0);
  baseBounce.position.set(0.18, -2.25, 0.35);
  stage.specimenGroup.add(baseBounce);

  // -------------------------------------------------------------------------
  // Core Physical Simulation, Procedural Watertight Meshes & Studio Materials
  // -------------------------------------------------------------------------
  const sim = new BeakerDissolveSim(true);
  const markingsTex = createGraduatedMarkingsTexture();
  markingsTex.anisotropy = Math.min(16, stage.renderer.getMaxAnisotropy());
  const mats = createDissolveMaterials(sim, markingsTex);

  const beakerGroup = new THREE.Group();
  beakerGroup.name = 'BorosilicateDissolveApparatus';
  stage.specimenGroup.add(beakerGroup);

  // 1. Four Pre-Allocated Single Watertight High-Res 3D Eroding Mineral Cube Slots (`segs = 56`, 18,818 welded verts, `renderOrder = 1`)
  const unitCubeGeom = buildSubdividedUnitCubeGeometry(56);
  const crustMeshes: THREE.Mesh[] = [];
  const lastSlotPigment: Array<string> = new Array(MAX_ACTIVE_CUBES).fill('');

  for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
    const crustMesh = new THREE.Mesh(unitCubeGeom, mats.cubeHandles[i].crustMaterial);
    crustMesh.name = `DissolvingMineralCrystal_${i}`;
    crustMesh.castShadow = true;
    crustMesh.receiveShadow = true;
    crustMesh.renderOrder = 1;
    crustMesh.frustumCulled = false;
    crustMesh.visible = false;
    beakerGroup.add(crustMesh);
    crustMeshes.push(crustMesh);
  }

  // 1B. 512-Instance Solid Detaching Faceted Mineral Crumbs (`renderOrder = 1`, opaque with per-instance pigment)
  const crumbGeom = buildMineralCrumbGeometry();
  const crumbColors = new Float32Array(CRUMB_COUNT * 3);
  const crumbColorAttr = new THREE.InstancedBufferAttribute(crumbColors, 3);
  crumbGeom.setAttribute('aCrumbColor', crumbColorAttr);

  const crumbInstancedMesh = new THREE.InstancedMesh(crumbGeom, mats.crumbMat, CRUMB_COUNT);
  crumbInstancedMesh.name = 'DetachingMineralCrumbs';
  crumbInstancedMesh.renderOrder = 1;
  crumbInstancedMesh.frustumCulled = false;
  beakerGroup.add(crumbInstancedMesh);

  // 2. Far Back Borosilicate Glass Walls (`renderOrder = 2`, strictly behind water/plumes/bubbles!)
  const beakerGeom = buildBorosilicateBeakerGeometry(96);

  const beakerBackOuterMesh = new THREE.Mesh(beakerGeom, mats.beakerBackOuterMat);
  beakerBackOuterMesh.name = 'BorosilicateBeakerBackOuterShell';
  beakerBackOuterMesh.renderOrder = 2;
  beakerGroup.add(beakerBackOuterMesh);

  const beakerBackInnerMesh = new THREE.Mesh(beakerGeom, mats.beakerBackInnerMat);
  beakerBackInnerMesh.name = 'BorosilicateBeakerBackInnerShell';
  beakerBackInnerMesh.renderOrder = 2;
  beakerGroup.add(beakerBackInnerMesh);

  // 2B. Focused Floor Caustic Filaments & Rim Ring (`renderOrder = 2`, seated on inner glass floor BEHIND plumes/water!)
  const causticDiscGeom = buildBaseCausticDiscGeometry();
  const causticDiscMesh = new THREE.Mesh(causticDiscGeom, mats.causticDiscMat);
  causticDiscMesh.name = 'BeakerBaseCausticDisc';
  causticDiscMesh.renderOrder = 2;
  beakerGroup.add(causticDiscMesh);

  // 3. 16,384-Particle WebGPU TSL-Compute Descending Schlieren & Marbled Pigment Plumes (`renderOrder = 3`)
  const plumes = createDissolvePlumesSystem();
  beakerGroup.add(plumes.sprite);
  plumes.runInit(stage.renderer);

  // 4. 2,000-Instance Rising Effervescent Silver Micro-Bubble Streams (`renderOrder = 4`)
  const bubbleSphereGeom = new THREE.SphereGeometry(1.0, 10, 8);
  const bubbleInstancedMesh = new THREE.InstancedMesh(
    bubbleSphereGeom,
    mats.bubbleMat,
    BUBBLE_COUNT
  );
  bubbleInstancedMesh.name = 'EffervescentSilverBubbles';
  bubbleInstancedMesh.renderOrder = 4;
  bubbleInstancedMesh.frustumCulled = false;
  beakerGroup.add(bubbleInstancedMesh);

  // 5. Slender Tactile Borosilicate Glass Stirring Rod (`renderOrder = 5`)
  const rodGeom = buildStirringRodGeometry(0.024, 1.92);
  const rodMesh = new THREE.Mesh(rodGeom, mats.rodMat);
  rodMesh.name = 'BorosilicateStirringRod';
  rodMesh.renderOrder = 5;
  rodMesh.visible = false;
  beakerGroup.add(rodMesh);

  // 6. Watertight Deformable Water Volume (Shared Perimeter Vertices, `renderOrder = 6`)
  const waterCylinder = new DeformableWaterCylinder(mats.waterMat);
  waterCylinder.mesh.renderOrder = 6;
  waterCylinder.updateFromSim(sim);
  beakerGroup.add(waterCylinder.mesh);

  // 8. Near Inner Glass Wall Interface (`renderOrder = 8`, double-wall thickness line)
  const beakerNearInnerMesh = new THREE.Mesh(beakerGeom, mats.beakerNearInnerMat);
  beakerNearInnerMesh.name = 'BorosilicateBeakerNearInnerShell';
  beakerNearInnerMesh.renderOrder = 8;
  beakerGroup.add(beakerNearInnerMesh);

  // 9. Hero Front-Face Refractive Borosilicate Glass Wall (`renderOrder = 9`, samples viewportSharedTexture!)
  const beakerFrontMesh = new THREE.Mesh(beakerGeom, mats.beakerFrontMat);
  beakerFrontMesh.name = 'BorosilicateBeakerFrontShell';
  beakerFrontMesh.renderOrder = 9;
  beakerGroup.add(beakerFrontMesh);

  // 10. Crisp High-Resolution Fired-Enamel Volumetric Markings (`renderOrder = 10`)
  const markingsGeom = buildGraduatedMarkingsGeometry();
  const markingsMesh = new THREE.Mesh(markingsGeom, mats.markingsMat);
  markingsMesh.name = 'GraduatedVolumetricMarkings';
  markingsMesh.renderOrder = 10;
  beakerGroup.add(markingsMesh);

  // 11. Invisible Cylinder Collider exclusively for crisp Pointer Raycasting over the Beaker
  const hitHeight = BEAKER_TOP_Y - BEAKER_BOTTOM_OUTER_Y + 0.16;
  const hitCylGeom = new THREE.CylinderGeometry(
    BEAKER_OUTER_RADIUS + 0.07,
    BEAKER_OUTER_RADIUS + 0.07,
    hitHeight,
    32
  );
  const hitMat = new THREE.MeshBasicMaterial({ visible: false });
  const beakerHitMesh = new THREE.Mesh(hitCylGeom, hitMat);
  beakerHitMesh.position.y = (BEAKER_TOP_Y + BEAKER_BOTTOM_OUTER_Y) * 0.5 + 0.06;
  beakerGroup.add(beakerHitMesh);

  // -------------------------------------------------------------------------
  // Tactile Interaction: Click to Drop Cube | Drag Inside to Stir | Orbit Outside | DblClick to Flush
  // -------------------------------------------------------------------------
  const canvas = stage.shell.canvas;
  let isPointerDownOnBeaker = false;
  let isStirring = false;
  let activePointerId: number | null = null;
  let downClientX = 0;
  let downClientY = 0;
  let downTimeMs = 0;
  let stirTargetX = 0.24;
  let stirTargetZ = 0.14;
  let dropTargetX = 0;
  let dropTargetZ = 0;

  const updateNdc = (clientX: number, clientY: number): boolean => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    _ndc.set(
      ((clientX - rect.left) / rect.width) * 2.0 - 1.0,
      -((clientY - rect.top) / rect.height) * 2.0 + 1.0
    );
    return true;
  };

  const raycastBeaker = (clientX: number, clientY: number): boolean => {
    if (!updateNdc(clientX, clientY)) return false;
    _raycaster.setFromCamera(_ndc, stage.camera);
    const hits = _raycaster.intersectObject(beakerHitMesh, false);
    return hits.length > 0;
  };

  const projectPointerToBeakerXZ = (
    clientX: number,
    clientY: number,
    useMeniscusPlane: boolean,
    outTarget: { x: number; z: number }
  ): boolean => {
    if (!updateNdc(clientX, clientY)) return false;
    _raycaster.setFromCamera(_ndc, stage.camera);
    const plane = useMeniscusPlane ? _meniscusPlane : _stirPlane;
    if (_raycaster.ray.intersectPlane(plane, _planeHit) !== null) {
      _localHit.copy(_planeHit);
      beakerGroup.worldToLocal(_localHit);
      const maxR = WATER_RADIUS - 0.06;
      const r = Math.hypot(_localHit.x, _localHit.z);
      if (r > maxR && r > 1e-4) {
        outTarget.x = (_localHit.x / r) * maxR;
        outTarget.z = (_localHit.z / r) * maxR;
      } else {
        outTarget.x = _localHit.x;
        outTarget.z = _localHit.z;
      }
      return true;
    }
    return false;
  };

  const _projScratch = { x: 0, z: 0 };

  const onPointerDown = (ev: PointerEvent) => {
    if (ev.button !== 0) return;
    downClientX = ev.clientX;
    downClientY = ev.clientY;
    downTimeMs = performance.now();

    if (raycastBeaker(ev.clientX, ev.clientY)) {
      isPointerDownOnBeaker = true;
      isStirring = false;
      activePointerId = ev.pointerId;
      stage.controls.enabled = false;

      if (projectPointerToBeakerXZ(ev.clientX, ev.clientY, true, _projScratch)) {
        dropTargetX = _projScratch.x;
        dropTargetZ = _projScratch.z;
      }
      if (projectPointerToBeakerXZ(ev.clientX, ev.clientY, false, _projScratch)) {
        stirTargetX = _projScratch.x;
        stirTargetZ = _projScratch.z;
        sim.rod.x = stirTargetX;
        sim.rod.z = stirTargetZ;
      }

      try {
        canvas.setPointerCapture(ev.pointerId);
      } catch {
        // Synthetic Playwright events may not carry pointer capture handles
      }
    }
  };

  let lastHoverX = 0;
  let lastHoverZ = 0;
  let lastHoverTimeMs = 0;

  const onPointerMove = (ev: PointerEvent) => {
    if (isPointerDownOnBeaker) {
      const movedPx = Math.hypot(ev.clientX - downClientX, ev.clientY - downClientY);
      if (!isStirring && movedPx >= 6) {
        isStirring = true;
        canvas.style.cursor = 'grabbing';
      }
      if (isStirring && projectPointerToBeakerXZ(ev.clientX, ev.clientY, false, _projScratch)) {
        stirTargetX = _projScratch.x;
        stirTargetZ = _projScratch.z;
      }
      return;
    }

    if (ev.buttons !== 0) return;
    const overBeaker = raycastBeaker(ev.clientX, ev.clientY);
    canvas.style.cursor = overBeaker ? 'pointer' : 'grab';

    // Gentle hover breeze across the open beaker meniscus (subtle ripple & surface-bubble drift without lowering rod)
    if (overBeaker && projectPointerToBeakerXZ(ev.clientX, ev.clientY, true, _projScratch)) {
      const now = performance.now();
      const dtH = (now - lastHoverTimeMs) * 0.001;
      if (dtH > 0.004 && dtH < 0.12) {
        const hvx = (_projScratch.x - lastHoverX) / dtH;
        const hvz = (_projScratch.z - lastHoverZ) / dtH;
        sim.applyHoverBreeze(_projScratch.x, _projScratch.z, hvx, hvz, dtH);
      }
      lastHoverX = _projScratch.x;
      lastHoverZ = _projScratch.z;
      lastHoverTimeMs = now;
    } else {
      lastHoverTimeMs = 0;
    }
  };

  const finishBeakerPointer = (ev: PointerEvent, allowDropClick: boolean) => {
    if (!isPointerDownOnBeaker) return;
    if (activePointerId !== null && ev.pointerId !== activePointerId) return;

    const movedPx = Math.hypot(ev.clientX - downClientX, ev.clientY - downClientY);
    const heldMs = performance.now() - downTimeMs;
    const wasCleanClick = allowDropClick && !isStirring && movedPx < 8 && heldMs < 480;

    isPointerDownOnBeaker = false;
    isStirring = false;
    activePointerId = null;
    stage.controls.enabled = true;
    sim.rod.active = false;

    try {
      if (canvas.hasPointerCapture(ev.pointerId)) {
        canvas.releasePointerCapture(ev.pointerId);
      }
    } catch {
      // Ignore capture release errors on synthetic events
    }

    if (wasCleanClick) {
      sim.dropCube(dropTargetX * 0.72, dropTargetZ * 0.72);
    }

    const overBeaker = raycastBeaker(ev.clientX, ev.clientY);
    canvas.style.cursor = overBeaker ? 'pointer' : 'grab';
  };

  const onPointerUp = (ev: PointerEvent) => finishBeakerPointer(ev, true);
  const onPointerCancel = (ev: PointerEvent) => finishBeakerPointer(ev, false);

  const onDoubleClick = (ev: MouseEvent) => {
    // Double-click empty space outside the beaker -> flush clean & drop one crisp starter crystal
    if (!raycastBeaker(ev.clientX, ev.clientY)) {
      sim.flushBeaker(true);
      const starter = sim.cubes[0];
      const starterRgb = MINERAL_PALETTE[starter.pigmentKey].rInfLinear;
      plumes.reset(stage.renderer, starterRgb, true);
    }
  };

  const onKeyDown = (ev: KeyboardEvent) => {
    if (ev.code === 'Space') {
      ev.preventDefault();
      sim.dropCube();
    }
  };

  canvas.addEventListener('pointerdown', onPointerDown, true);
  window.addEventListener('pointermove', onPointerMove, { passive: true });
  window.addEventListener('pointerup', onPointerUp, { passive: true });
  window.addEventListener('pointercancel', onPointerCancel, { passive: true });
  canvas.addEventListener('dblclick', onDoubleClick);
  window.addEventListener('keydown', onKeyDown);

  // Sync single watertight 3D dissolving mineral cubes (zero allocations)
  const syncCubeMeshes = () => {
    for (let i = 0; i < MAX_ACTIVE_CUBES; i++) {
      const c = sim.cubes[i];
      const crustMesh = crustMeshes[i];
      const handle = mats.cubeHandles[i];

      if (!c.active || c.mass <= 1e-5) {
        crustMesh.visible = false;
        continue;
      }

      crustMesh.visible = true;
      crustMesh.position.copy(c.pos);
      crustMesh.quaternion.copy(c.quat);

      if (lastSlotPigment[i] !== c.pigmentKey) {
        lastSlotPigment[i] = c.pigmentKey;
        handle.setPigment(c.pigmentKey);
      }

      const m = evalCrystalErosionMetrics(c.mass);
      handle.uShapeParams.value.set(m.halfExtent, m.coreHalf, m.filletRadius, m.pitAmp);
      handle.uAspectSeed.value.set(m.scaleXZ, m.scaleY, c.seed, m.progress);
      handle.uSubmergeMeta.value.set(
        c.submergeFraction,
        c.localSurfY,
        c.lastDissolveRate,
        c.mass
      );
    }
  };

  // Sync tactile borosilicate glass stirring rod immersion & tilt
  const syncRodMesh = () => {
    if (sim.rod.dip > 0.015) {
      rodMesh.visible = true;
      const rodBottomY =
        BEAKER_TOP_Y + 0.35 - sim.rod.dip * (BEAKER_TOP_Y - BEAKER_INNER_FLOOR_Y + 0.24);
      rodMesh.position.set(sim.rod.x, rodBottomY, sim.rod.z);
      rodMesh.rotation.set(sim.rod.tiltX, 0, sim.rod.tiltZ);
    } else {
      rodMesh.visible = false;
    }
  };

  // Sync all 2,400 crystal-skin, rising/swirling & meniscus-riding effervescent bubble instances (zero GC)
  const syncBubbleInstances = () => {
    for (let i = 0; i < BUBBLE_COUNT; i++) {
      if (sim.bubbleAlive[i] === 0) {
        _instPos.set(0, -10, 0);
        _instScale.set(0, 0, 0);
        _instQuat.identity();
      } else {
        const state = sim.bubbleState[i];
        const r = sim.bubbleRadius[i] * sim.bubbleVisualGrowth[i];
        _instPos.set(sim.bubblePosX[i], sim.bubblePosY[i], sim.bubblePosZ[i]);

        if (state === 2) {
          // Hemispherical meniscus-riding surface bubble nestled flush in the surface film
          _instQuat.identity();
          _instScale.set(r * 1.18, r * 0.58, r * 1.18);
        } else if (state === 3) {
          // Growing hemispherical/spherical silver pearl nucleating on submerged crystal skin
          _instQuat.identity();
          _instScale.set(r, r * 0.94, r);
        } else {
          // Rising/swirling oblate bubble banking naturally along its 3D fluid streamline!
          const vx = sim.bubbleVelX[i];
          const vy = Math.max(0.08, sim.bubbleVelY[i]);
          const vz = sim.bubbleVelZ[i];
          _velDir.set(vx * 0.42, vy, vz * 0.42).normalize();
          _instQuat.setFromUnitVectors(_upVec, _velDir);
          const speed = Math.hypot(vx, vy, vz);
          const oblate = 1.0 - Math.min(0.24, r * 13.0 + speed * 0.03);
          const widen = 1.0 / Math.sqrt(Math.max(0.65, oblate));
          _instScale.set(r * widen, r * oblate, r * widen);
        }
      }
      _instMat.compose(_instPos, _instQuat, _instScale);
      bubbleInstancedMesh.setMatrixAt(i, _instMat);
    }
    bubbleInstancedMesh.instanceMatrix.needsUpdate = true;
  };

  // Sync all 384 fine crystalline settling mineral salt grains
  const syncCrumbInstances = () => {
    for (let i = 0; i < CRUMB_COUNT; i++) {
      if (sim.crumbAlive[i] === 0 || sim.crumbScale[i] <= 1e-5) {
        _instPos.set(0, -10, 0);
        _instScale.set(0, 0, 0);
        _instQuat.identity();
      } else {
        const sc = sim.crumbScale[i];
        _instPos.set(sim.crumbPosX[i], sim.crumbPosY[i], sim.crumbPosZ[i]);
        _instEuler.set(sim.crumbRotX[i], sim.crumbRotY[i], sim.crumbRotZ[i]);
        _instQuat.setFromEuler(_instEuler);
        _instScale.set(
          sc * CRUMB_ASPECT_X[i],
          sc * CRUMB_ASPECT_Y[i],
          sc * CRUMB_ASPECT_Z[i]
        );

        const rgb = PIGMENT_LINEAR_RGB[sim.crumbPigmentIndex[i]] ?? PIGMENT_LINEAR_RGB[0];
        const base = i * 3;
        crumbColors[base] = rgb[0];
        crumbColors[base + 1] = rgb[1];
        crumbColors[base + 2] = rgb[2];
      }
      _instMat.compose(_instPos, _instQuat, _instScale);
      crumbInstancedMesh.setMatrixAt(i, _instMat);
    }
    crumbInstancedMesh.instanceMatrix.needsUpdate = true;
    crumbColorAttr.needsUpdate = true;
  };

  const syncAllVisuals = () => {
    syncCubeMeshes();
    syncRodMesh();
    waterCylinder.updateFromSim(sim);
    syncBubbleInstances();
    syncCrumbInstances();
    mats.syncFromSim(sim);
  };

  // Expose read-only verification telemetry + optional showcase camera & demo driver (`window.__DAY30__`)
  window.__DAY30__ = {
    getState: () => sim.getTelemetry(),
    setCameraPose: (pos, target, fov) => {
      stage.controls.enableDamping = false;
      stage.controls.target.set(target[0], target[1], target[2]);
      stage.camera.position.set(pos[0], pos[1], pos[2]);
      if (fov !== undefined && Number.isFinite(fov)) {
        stage.camera.fov = fov;
        stage.camera.updateProjectionMatrix();
      }
      stage.controls.update();
      stage.camera.lookAt(target[0], target[1], target[2]);
    },
    driveDemo: {
      flush: (dropStarter = true) => {
        sim.flushBeaker(dropStarter);
        const starterRgb = dropStarter
          ? MINERAL_PALETTE[sim.cubes[0].pigmentKey].rInfLinear
          : MINERAL_PALETTE[DISSOLVE_PIGMENT_CYCLE[0]].rInfLinear;
        plumes.reset(stage.renderer, starterRgb, dropStarter);
        syncAllVisuals();
      },
      dropCube: (worldX, worldZ, pigment) => {
        sim.dropCube(worldX, worldZ, pigment);
        syncAllVisuals();
      },
      setStirRod: (active, x = stirTargetX, z = stirTargetZ, dtSec = 1 / 60) => {
        isStirring = active;
        stirTargetX = x;
        stirTargetZ = z;
        sim.setStirringRodTarget(active, x, z, dtSec);
        syncRodMesh();
      },
      prewarmSteps: (steps, dtSec = 1 / 60) => {
        const count = Math.max(0, Math.min(2400, Math.round(steps)));
        const dt = Math.min(0.04, Math.max(0.001, dtSec));
        stage.camera.updateMatrixWorld();
        for (let s = 0; s < count; s++) {
          sim.setStirringRodTarget(isStirring, stirTargetX, stirTargetZ, dt);
          sim.step(dt);
          plumes.update(stage.renderer, sim, dt, stage.camera);
        }
        syncAllVisuals();
      },
    },
  };

  // -------------------------------------------------------------------------
  // Main Animation Tick (Zero Per-Frame Allocations)
  // -------------------------------------------------------------------------
  stage.onTick(({ dtSec, elapsedSec, renderer, camera }) => {
    const dt = Math.min(0.04, Math.max(0.001, dtSec));

    // Gentle laboratory buoyancy hover on the suspended beaker plinth
    beakerGroup.position.y = Math.sin(elapsedSec * 0.72) * 0.012;

    // 1. Update stirring rod interaction & advance pure physical dissolution simulation
    sim.setStirringRodTarget(isStirring, stirTargetX, stirTargetZ, dt);
    sim.step(dt);

    // 2. Sync single watertight 3D dissolving cubes, stirring rod, water volume, bubbles, crumbs & shared optics
    syncAllVisuals();

    // 3. Dispatch 16,384-particle WebGPU TSL-Compute descending schlieren & swirling pigment plumes
    plumes.update(renderer, sim, dt, camera);
  });

  // Full resource cleanup on page unload / dispose
  stage.shell.registerDispose(() => {
    canvas.style.cursor = '';
    canvas.removeEventListener('pointerdown', onPointerDown, true);
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp);
    window.removeEventListener('pointercancel', onPointerCancel);
    canvas.removeEventListener('dblclick', onDoubleClick);
    window.removeEventListener('keydown', onKeyDown);

    stage.scene.environment = null;
    studioEnv.dispose();
    plumes.dispose();
    sim.dispose();
    mats.dispose();
    markingsTex.dispose();
    unitCubeGeom.dispose();
    crumbGeom.dispose();
    beakerGeom.dispose();
    bubbleSphereGeom.dispose();
    rodGeom.dispose();
    waterCylinder.dispose();
    causticDiscGeom.dispose();
    markingsGeom.dispose();
    hitCylGeom.dispose();
    hitMat.dispose();
    delete window.__DAY30__;
  });

  return stage;
}

if (typeof document !== 'undefined' && document.getElementById('app')) {
  void bootDay30Dissolve();
}
