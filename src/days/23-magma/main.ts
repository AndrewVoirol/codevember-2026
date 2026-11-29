import * as THREE from 'three/webgpu';
import { SpecimenStage } from '../../core/stage/SpecimenStage';
import {
  CHAMBER_BOTTOM_Y,
  CHAMBER_ROOF_Y,
  EMBER_COUNT,
  FUME_WISP_COUNT,
  ROCK_CHIP_COUNT,
  SLAB_COLUMNS,
  STRATA_TIERS,
  TectonicMagmaSolver,
  evalBeddingPlaneY,
  type Day23Telemetry,
} from './tectonicSolver';
import { createMagmaStudioEnvironment } from './studioEnv';
import { createMagmaMaterials } from './materials';
import {
  buildHydraulicPistonAssembly,
  buildLateralClampAssemblies,
  buildMagmaSystemAssembly,
  buildPressFrameAssembly,
  buildRockCoreAssembly,
  updateDikeGeometry,
  updateLavaMantleGeometry,
  updateSillGeometry,
} from './geometry';

declare global {
  interface Window {
    __DAY23__?: {
      getState: () => Day23Telemetry;
      setCameraPose?: (
        pos: readonly [number, number, number],
        target: readonly [number, number, number]
      ) => void;
      driveShowcase?: {
        setTargetPressure: (p: number) => void;
        nudgePressure: (dp: number) => void;
        setTargetCompression: (c: number) => void;
        quench: () => void;
        squish: (x: number, y: number, z: number, strength?: number, radius?: number) => void;
      };
    };
  }
}

type HitKind = 'none' | 'piston' | 'chamber' | 'core' | 'leftClamp' | 'rightClamp';

// Pre-allocated scratch math objects (strictly zero per-frame allocations inside onTick)
const _raycaster = new THREE.Raycaster();
const _ndc = new THREE.Vector2();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _mat4 = new THREE.Matrix4();
const _worldOriginNdc = new THREE.Vector3();
const _worldPlusXNdc = new THREE.Vector3();
const _upAxis = new THREE.Vector3(0, 1, 0);
const _velDir = new THREE.Vector3();

// 6 roof-stoped dark vesicular basalt xenoliths foundering asymmetrically in downwelling chamber troughs
const XENOLITH_BASE: ReadonlyArray<readonly [number, number, number, number]> = [
  [-0.50, -0.34, 0.456, 0.7],
  [0.19, -0.45, 0.458, 1.9],
  [0.53, -0.33, 0.454, 3.1],
  [-0.46, -0.36, -0.456, 4.4],
  [0.15, -0.44, -0.458, 5.2],
  [0.50, -0.34, -0.454, 2.5],
];

async function mountDay23Magma(): Promise<void> {
  const stage = await SpecimenStage.create({
    day: 23,
    cameraPosition: [2.16, 1.30, 4.74],
    fov: 35,
    enableOrbit: true,
    enableShadows: true,
  });

  stage.controls.target.set(0, -0.14, 0);
  stage.controls.minDistance = 1.65;
  stage.controls.maxDistance = 9.0;
  stage.controls.minPolarAngle = 0.20;
  stage.controls.maxPolarAngle = Math.PI * 0.86;
  stage.controls.update();

  // Photographer's studio softbox PMREM IBL for dark machined steel, satin brass, quartz & obsidian
  const studioEnv = createMagmaStudioEnvironment(stage.renderer);
  stage.scene.environment = studioEnv.texture;
  stage.scene.environmentIntensity = 1.24;

  // Harmonize SpecimenStage's 3-point studio rig + tight 2048x2048 shadow frustum
  let dirIdx = 0;
  for (const child of stage.scene.children) {
    if (child instanceof THREE.DirectionalLight) {
      if (dirIdx === 0) {
        child.position.set(-2.6, 5.0, 3.6);
        child.intensity = 1.48;
        child.shadow.mapSize.set(2048, 2048);
        const d = 2.45;
        child.shadow.camera.left = -d;
        child.shadow.camera.right = d;
        child.shadow.camera.top = d;
        child.shadow.camera.bottom = -d;
        child.shadow.camera.near = 0.8;
        child.shadow.camera.far = 13.0;
        child.shadow.bias = -0.00024;
        child.shadow.normalBias = 0.012;
        child.shadow.camera.updateProjectionMatrix();
      } else if (dirIdx === 1) {
        child.position.set(3.4, 1.8, 2.4);
        child.intensity = 0.56;
      } else if (dirIdx === 2) {
        child.position.set(-1.2, 3.6, -4.0);
        child.intensity = 1.42;
      }
      dirIdx++;
    } else if (child instanceof THREE.HemisphereLight) {
      child.intensity = 0.46;
    }
  }

  // Two restrained warm volcanic point lights (tucked inside chamber behind quartz so glass never gets a glare flare!)
  const chamberGlowLight = new THREE.PointLight(0xe06d2b, 0.85, 3.0, 2.0);
  chamberGlowLight.position.set(0, -0.40, 0.42);
  stage.specimenGroup.add(chamberGlowLight);

  const crestGlowLight = new THREE.PointLight(0xc93b2b, 0.72, 2.8, 2.0);
  crestGlowLight.position.set(0, 0.48, 0.45);
  stage.specimenGroup.add(crestGlowLight);

  // Core geomechanics solver & GPU scene assemblies
  // Boot pressurized in extensional rifting so angular en-echelon fractures, rising dikes,
  // and heavy crusting-and-cracking pahoehoe lava flows over the basalt rim are alive on Frame 0!
  const sim = new TectonicMagmaSolver({
    initialPressure: 0.80,
    initialCompression: -0.58,
    preWarmSec: 4.8,
  });
  const materials = createMagmaMaterials();

  const pressFrame = buildPressFrameAssembly(materials);
  const piston = buildHydraulicPistonAssembly(materials);
  const lateralClamps = buildLateralClampAssemblies(materials);
  const rockCore = buildRockCoreAssembly(materials);
  const magmaSystem = buildMagmaSystemAssembly(materials);

  stage.specimenGroup.add(pressFrame.group);
  stage.specimenGroup.add(piston.group);
  stage.specimenGroup.add(lateralClamps.group);
  stage.specimenGroup.add(rockCore.group);
  stage.specimenGroup.add(magmaSystem.group);

  // -------------------------------------------------------------------------
  // Tactile Pointer & Keyboard Interaction Controller
  // -------------------------------------------------------------------------
  const canvas = stage.shell.canvas;
  let activeDrag: HitKind = 'none';
  let hoveredPart: HitKind = 'none';
  let downClientX = 0;
  let downClientY = 0;
  let prevClientX = 0;
  let prevClientY = 0;
  let hasDraggedBeyondDeadzone = false;
  let lastClickUpMs = 0;
  let lastClickX = 0;
  let lastClickY = 0;
  let lastClickWasClean = false;
  let holdPumpTimerId: number | null = null;

  const hitTargets: Array<{ mesh: THREE.Object3D; kind: HitKind }> = [
    { mesh: piston.hitMesh, kind: 'piston' },
    { mesh: lateralClamps.leftHitMesh, kind: 'leftClamp' },
    { mesh: lateralClamps.rightHitMesh, kind: 'rightClamp' },
    { mesh: pressFrame.chamberHitMesh, kind: 'chamber' },
    { mesh: rockCore.coreHitMesh, kind: 'core' },
  ];

  function updateNdc(clientX: number, clientY: number): void {
    const rect = canvas.getBoundingClientRect();
    _ndc.x = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    _ndc.y = -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
  }

  function raycastSpecimen(clientX: number, clientY: number): HitKind {
    updateNdc(clientX, clientY);
    _raycaster.setFromCamera(_ndc, stage.camera);

    let bestDist = Infinity;
    let bestKind: HitKind = 'none';

    for (let i = 0; i < hitTargets.length; i++) {
      const target = hitTargets[i];
      const hits = _raycaster.intersectObject(target.mesh, false);
      if (hits.length > 0 && hits[0].distance < bestDist) {
        bestDist = hits[0].distance;
        bestKind = target.kind;
      }
    }
    return bestKind;
  }

  /**
   * Projects screen drag `(dx, dy)` onto the camera-space projection of world `+X`
   * so dragging either lateral screw-clamp inward toward the rock core ALWAYS increases
   * compression smoothly from any 360° or oblique camera angle.
   */
  function projectDragAlongWorldX(dx: number, dy: number): number {
    _worldOriginNdc.set(0, 0.2, 0).project(stage.camera);
    _worldPlusXNdc.set(1, 0.2, 0).project(stage.camera);
    const sx = _worldPlusXNdc.x - _worldOriginNdc.x;
    const sy = -(_worldPlusXNdc.y - _worldOriginNdc.y); // invert NDC Y to client Y
    const len = Math.hypot(sx, sy);
    if (len < 1e-4) return dx;
    return (dx * sx + dy * sy) / len;
  }

  function clearHoldTimer(): void {
    if (holdPumpTimerId !== null) {
      window.clearTimeout(holdPumpTimerId);
      holdPumpTimerId = null;
    }
  }

  function releasePointerCaptureSafe(pointerId: number): void {
    try {
      canvas.releasePointerCapture(pointerId);
    } catch {
      // Ignore if already released
    }
  }

  const onPointerDown = (ev: PointerEvent) => {
    if (ev.button !== 0) return;

    const nowMs = performance.now();
    // Only trigger double-click quench when two stationary clicks land close together
    // (never accidentally quench during rapid back-to-back clamp or piston drags!)
    const clickDist = Math.hypot(ev.clientX - lastClickX, ev.clientY - lastClickY);
    const isDoubleClick = lastClickWasClean && nowMs - lastClickUpMs < 340 && clickDist < 24;

    if (isDoubleClick) {
      ev.stopImmediatePropagation();
      lastClickWasClean = false;
      clearHoldTimer();
      sim.quenchAndReset(false);
      return;
    }

    const hit = raycastSpecimen(ev.clientX, ev.clientY);
    activeDrag = hit;
    downClientX = ev.clientX;
    downClientY = ev.clientY;
    prevClientX = ev.clientX;
    prevClientY = ev.clientY;
    hasDraggedBeyondDeadzone = false;

    if (hit !== 'none') {
      ev.stopImmediatePropagation();
      stage.controls.enabled = false;
      canvas.setPointerCapture(ev.pointerId);

      if (hit === 'piston' || hit === 'chamber' || hit === 'core') {
        canvas.style.cursor = 'grabbing';
        // Holding click on the chamber/piston pumps hydraulic magma pressure upward
        clearHoldTimer();
        holdPumpTimerId = window.setTimeout(() => {
          if (
            !hasDraggedBeyondDeadzone &&
            (activeDrag === 'piston' || activeDrag === 'chamber' || activeDrag === 'core')
          ) {
            sim.setHoldPump(true, 0.50);
          }
        }, 115);
      } else {
        canvas.style.cursor = 'ew-resize';
      }
    }
  };

  const onPointerMove = (ev: PointerEvent) => {
    if (activeDrag !== 'none') {
      const dx = ev.clientX - prevClientX;
      const dy = ev.clientY - prevClientY;
      prevClientX = ev.clientX;
      prevClientY = ev.clientY;

      const totalMove = Math.hypot(ev.clientX - downClientX, ev.clientY - downClientY);
      if (!hasDraggedBeyondDeadzone && totalMove >= 7) {
        hasDraggedBeyondDeadzone = true;
        clearHoldTimer();
        sim.setHoldPump(false);
      }

      if (activeDrag === 'piston' || activeDrag === 'chamber' || activeDrag === 'core') {
        // Dragging vertically upward pumps hydraulic magma pressure upward; downward relieves
        sim.nudgePressure(-dy / 190);
        // If dragging directly across the rock core / hot extruded lava, apply tactile viscoplastic squish!
        if (activeDrag === 'core') {
          updateNdc(ev.clientX, ev.clientY);
          _raycaster.setFromCamera(_ndc, stage.camera);
          const lavaHits = _raycaster.intersectObject(rockCore.coreHitMesh, false);
          if (lavaHits.length > 0) {
            const pt = lavaHits[0].point;
            const speedGain = Math.min(1.0, Math.hypot(dx, dy) / 26);
            sim.applySquishPoke(pt.x, pt.y, pt.z, 0.22 + speedGain * 0.24, 0.19);
          }
        }
      } else if (activeDrag === 'leftClamp' || activeDrag === 'rightClamp') {
        // Dragging inward toward the center increases compression; outward opens extensional tension
        const projAlongWorldX = projectDragAlongWorldX(dx, dy);
        const sideSign = activeDrag === 'leftClamp' ? 1 : -1;
        const deltaCompression = (projAlongWorldX * sideSign) / 145;
        sim.nudgeCompression(deltaCompression);
      }
      return;
    }

    if (ev.buttons !== 0) return;

    const hit = raycastSpecimen(ev.clientX, ev.clientY);
    hoveredPart = hit;
    if (hit === 'core') {
      // Gentle compliant squish & silvery-skin wake when cursor glides across soft hot lava!
      const lavaHits = _raycaster.intersectObject(rockCore.coreHitMesh, false);
      if (lavaHits.length > 0) {
        const pt = lavaHits[0].point;
        sim.applySquishPoke(pt.x, pt.y, pt.z, 0.08, 0.16);
      }
    }
    if (hit === 'piston' || hit === 'chamber' || hit === 'core') {
      canvas.style.cursor = 'ns-resize';
    } else if (hit === 'leftClamp' || hit === 'rightClamp') {
      canvas.style.cursor = 'ew-resize';
    } else {
      canvas.style.cursor = 'grab';
    }
  };

  const finishDrag = (ev: PointerEvent) => {
    clearHoldTimer();
    sim.setHoldPump(false);
    const totalMove = Math.hypot(ev.clientX - downClientX, ev.clientY - downClientY);
    if (!hasDraggedBeyondDeadzone && totalMove < 7) {
      lastClickWasClean = true;
      lastClickUpMs = performance.now();
      lastClickX = ev.clientX;
      lastClickY = ev.clientY;
    } else {
      lastClickWasClean = false;
    }
    if (activeDrag !== 'none') {
      releasePointerCaptureSafe(ev.pointerId);
      stage.controls.enabled = true;
      activeDrag = 'none';
      canvas.style.cursor = 'grab';
    }
  };

  const onKeyDown = (ev: KeyboardEvent) => {
    if (ev.code === 'Space') {
      ev.preventDefault();
      sim.quenchAndReset(false);
    }
  };

  canvas.addEventListener('pointerdown', onPointerDown, { capture: true });
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', finishDrag);
  canvas.addEventListener('pointercancel', finishDrag);
  window.addEventListener('keydown', onKeyDown);

  // Read-only QA & verification telemetry hook + deterministic showcase camera/solver driver
  window.__DAY23__ = {
    getState: () => sim.getState(),
    setCameraPose: (pos, target) => {
      stage.controls.enableDamping = false;
      stage.controls.target.set(target[0], target[1], target[2]);
      stage.camera.position.set(pos[0], pos[1], pos[2]);
      stage.controls.update();
    },
    driveShowcase: {
      setTargetPressure: (p: number) => sim.setTargetPressure(p),
      nudgePressure: (dp: number) => sim.nudgePressure(dp),
      setTargetCompression: (c: number) => sim.setTargetCompression(c),
      quench: () => sim.quenchAndReset(false),
      squish: (x: number, y: number, z: number, strength = 0.25, radius = 0.18) =>
        sim.applySquishPoke(x, y, z, strength, radius),
    },
  };

  // Dispose everything cleanly on route navigation / pagehide
  stage.shell.registerDispose(() => {
    clearHoldTimer();
    canvas.removeEventListener('pointerdown', onPointerDown, { capture: true });
    canvas.removeEventListener('pointermove', onPointerMove);
    canvas.removeEventListener('pointerup', finishDrag);
    canvas.removeEventListener('pointercancel', finishDrag);
    window.removeEventListener('keydown', onKeyDown);
    stage.scene.environment = null;
    studioEnv.dispose();
    pressFrame.dispose();
    piston.dispose();
    lateralClamps.dispose();
    rockCore.dispose();
    magmaSystem.dispose();
    materials.dispose();
    delete window.__DAY23__;
  });

  // -------------------------------------------------------------------------
  // Main Real-Time Simulation & GPU Sync Loop (Strictly Zero Allocations)
  // -------------------------------------------------------------------------
  stage.onTick(({ dtSec, elapsedSec }) => {
    sim.step(dtSec);

    // 1. Update Full-Skirted Hydraulic Piston Vertical Stroke & Deep Cauldron Melt Volume
    piston.ramGroup.position.y = sim.pistonTravel;

    const plungerTopY = CHAMBER_BOTTOM_Y + 0.024 + sim.pistonTravel;
    const meltBottomY = Math.min(CHAMBER_ROOF_Y - 0.13, plungerTopY - 0.012);
    const meltHeight = Math.max(0.13, CHAMBER_ROOF_Y - meltBottomY);
    const baseMeltH = CHAMBER_ROOF_Y - CHAMBER_BOTTOM_Y - 0.025;
    magmaSystem.chamberMeltMesh.scale.y = meltHeight / baseMeltH;
    magmaSystem.chamberMeltMesh.position.y = meltBottomY + meltHeight * 0.5;

    // 2. Update 6 Roof-Stoped Dark Basalt Xenoliths Foundering in the Convective Melt
    for (let i = 0; i < magmaSystem.xenolithMeshes.length; i++) {
      const xm = magmaSystem.xenolithMeshes[i];
      const base = XENOLITH_BASE[i];
      const phase = base[3];
      const bob = Math.sin(elapsedSec * (0.28 + 0.07 * i) + phase) * 0.012;
      const driftX = Math.cos(elapsedSec * 0.14 + phase) * 0.022;
      const minY = plungerTopY + 0.042;
      const maxY = CHAMBER_ROOF_Y - 0.076;
      const targetY = base[1] + sim.pistonTravel * 0.35 + bob;
      const clampedY = Math.max(minY, Math.min(maxY, targetY));
      xm.position.set(base[0] + driftX, clampedY, base[2]);
      xm.rotation.set(
        elapsedSec * 0.06 + phase,
        elapsedSec * 0.08 + phase * 1.3,
        elapsedSec * 0.05
      );
    }

    // 3. Update Left & Right Lateral Helical ACME Screw-Clamps & Capstan Handwheels
    lateralClamps.leftPlatenGroup.position.x = -sim.platenOffset;
    lateralClamps.leftScrewWheelGroup.position.x = -sim.platenOffset;
    lateralClamps.leftScrewWheelGroup.rotation.x = -sim.clampScrewAngle;

    lateralClamps.rightPlatenGroup.position.x = sim.platenOffset;
    lateralClamps.rightScrewWheelGroup.position.x = sim.platenOffset;
    lateralClamps.rightScrewWheelGroup.rotation.x = sim.clampScrewAngle;

    // 4. Update Expressive Diegetic Bourdon Pressure Gauge Needle (spring inertia + hydraulic surge flutter)
    pressFrame.gaugeNeedleGroup.rotation.z = sim.gaugeNeedleAngle;

    // 5. Update 12 Interlocking Stratified Basalt & Ochre-Tuff Rock Slabs
    let tier0AvgDy = 0;
    for (let i = 0; i < sim.slabs.length; i++) {
      const slab = sim.slabs[i];
      const mesh = rockCore.slabMeshes[i];
      mesh.position.set(
        slab.restCenterX + slab.dx,
        slab.restCenterY + slab.dy,
        slab.dz
      );
      mesh.rotation.set(slab.rotX, 0, slab.rotZ);
      if (slab.tier === 0) tier0AvgDy += slab.dy;
    }
    tier0AvgDy /= SLAB_COLUMNS;

    // Bridge basal chamber feeder melt cleanly up to Tier 0 base so pressure lift never leaves a dark air gap
    magmaSystem.chamberFeederMesh.position.y = CHAMBER_ROOF_Y - 0.025 + Math.min(0.036, tier0AvgDy * 0.92);

    // 5b. Sync Mechanical Overburden Heave Follower Contact Feet Directly onto Upper Basalt Crown Slabs!
    for (let i = 0; i < pressFrame.heaveGaugeRods.length; i++) {
      const sx = i === 0 ? -1 : 1;
      const gx = sx * 0.25;
      const gz = 0.28;
      const crownSlab = sim.slabs[2 * SLAB_COLUMNS + (sx < 0 ? 1 : 2)];
      const baseTopY = evalBeddingPlaneY(STRATA_TIERS, gx, gz);
      const slopeY = Math.sin(crownSlab.rotZ) * (gx - (crownSlab.restCenterX + crownSlab.dx));
      pressFrame.heaveGaugeRods[i].position.y = baseTopY + crownSlab.dy + slopeY + 0.002;
    }

    // 6. Update 3 Seam-Conforming Vertical Magma Dikes (en-echelon fracture fit + squishy convex meniscus!)
    for (let i = 0; i < sim.dikes.length; i++) {
      const d = sim.dikes[i];
      const mesh = magmaSystem.dikeMeshes[i];
      const visibleH = d.height;
      const veinThickness = Math.max(d.aperture * 1.18, d.quenchedObsidian * 0.017);
      const oozeBulge = Math.max(
        0,
        Math.min(1.25, sim.chamberPressure * (0.45 + 0.55 * d.temperature) + Math.max(0, sim.chamberSquish) * 0.35)
      );

      if (visibleH > 0.018 && veinThickness > 0.004) {
        mesh.visible = true;
        updateDikeGeometry(mesh.geometry, i, visibleH, veinThickness, sim.slabs, oozeBulge, elapsedSec);
      } else {
        mesh.visible = false;
      }
    }

    // 7. Update 2 Arched Horizontal Laccolith Sill Lenses (persists as cooled obsidian vein when quenched!)
    const maxDikeAperture = Math.max(sim.dikes[0].aperture, sim.dikes[1].aperture, sim.dikes[2].aperture);
    for (let i = 0; i < sim.sills.length; i++) {
      const s = sim.sills[i];
      const mesh = magmaSystem.sillMeshes[i];
      const sillThick = Math.max(s.thickness * 1.15, s.quenchedObsidian * 0.014);
      const hasOpenBedding = s.thickness > 0.014;
      const hasQuenchedCompressionalSill =
        s.quenchedObsidian > 0.30 && s.halfWidth > 0.22 && maxDikeAperture < 0.022;
      const sillActive = s.halfWidth > 0.06 && (hasOpenBedding || hasQuenchedCompressionalSill);
      const sillBulge = Math.max(
        0,
        Math.min(1.25, sim.chamberPressure * (0.45 + 0.55 * s.temperature) + Math.max(0, sim.chamberSquish) * 0.35)
      );

      if (sillActive) {
        mesh.visible = true;
        updateSillGeometry(mesh.geometry, i, s.halfWidth, sillThick, sim.slabs, sillBulge, elapsedSec);
      } else {
        mesh.visible = false;
      }
    }

    // 8. Update Single Watertight Continuous Wrap-Around Viscoplastic Pahoehoe Lava Mantle (1 draw call, zero alloc!)
    updateLavaMantleGeometry(
      magmaSystem.lavaMantleMesh.geometry,
      sim.lavaFlow,
      sim.slabs,
      sim.platenOffset
    );

    // 8b. Sync ROCK_CHIP_COUNT Dislodged Angular Basalt & Yellow-Ochre Tuff Spall Chips (1 draw call, zero alloc)
    const chipToneArr = magmaSystem.rockChipToneAttr.array as Float32Array;
    for (let i = 0; i < ROCK_CHIP_COUNT; i++) {
      const chip = sim.rockChips[i];
      if (chip.active) {
        const u = chip.age / Math.max(0.05, chip.life);
        const fadeScale = u > 0.78 ? Math.max(0, 1 - (u - 0.78) / 0.22) : 1;
        const sc = chip.scale * fadeScale;
        _pos.set(chip.x, chip.y, chip.z);
        _euler.set(chip.rotX, chip.rotY, chip.rotZ, 'YXZ');
        _quat.setFromEuler(_euler);
        _scale.set(sc, sc, sc);
        _mat4.compose(_pos, _quat, _scale);
        magmaSystem.rockChipInstancedMesh.setMatrixAt(i, _mat4);
        chipToneArr[i] = chip.stratumTone;
      } else {
        _pos.set(0, -10, 0);
        _quat.identity();
        _scale.set(0, 0, 0);
        _mat4.compose(_pos, _quat, _scale);
        magmaSystem.rockChipInstancedMesh.setMatrixAt(i, _mat4);
        chipToneArr[i] = 0;
      }
    }
    magmaSystem.rockChipInstancedMesh.instanceMatrix.needsUpdate = true;
    magmaSystem.rockChipToneAttr.needsUpdate = true;

    // 9. Sync EMBER_COUNT Velocity-Stretched Ballistic Spatter Droplets & Micro-Cinders (1 draw call, zero alloc)
    const emberHeatArr = magmaSystem.emberHeatAttr.array as Float32Array;
    for (let i = 0; i < EMBER_COUNT; i++) {
      const ep = sim.embers[i];
      if (ep.active) {
        const u = ep.age / Math.max(0.05, ep.life);
        const curHeat = ep.heat * Math.max(0, 1 - u * 0.92);
        const sc = ep.scale * (1 - u * 0.42);
        _pos.set(ep.x, ep.y, ep.z);
        const speed = Math.hypot(ep.vx, ep.vy, ep.vz);
        if (speed > 1e-3) {
          _velDir.set(ep.vx / speed, ep.vy / speed, ep.vz / speed);
          _quat.setFromUnitVectors(_upAxis, _velDir);
        } else {
          _quat.identity();
        }
        const stretch = ep.ballistic ? 1.0 + Math.min(1.65, speed * 1.85) : 1.15;
        _scale.set(sc, sc * stretch, sc);
        _mat4.compose(_pos, _quat, _scale);
        magmaSystem.emberInstancedMesh.setMatrixAt(i, _mat4);
        emberHeatArr[i] = curHeat;
      } else {
        _pos.set(0, -10, 0);
        _quat.identity();
        _scale.set(0, 0, 0);
        _mat4.compose(_pos, _quat, _scale);
        magmaSystem.emberInstancedMesh.setMatrixAt(i, _mat4);
        emberHeatArr[i] = 0;
      }
    }
    magmaSystem.emberInstancedMesh.instanceMatrix.needsUpdate = true;
    magmaSystem.emberHeatAttr.needsUpdate = true;

    // 9b. Sync FUME_WISP_COUNT Subtle Backlit Volcanic Mineral-Vapor / Heat-Shimmer Plumes (1 draw call, zero alloc)
    const fumeMetaArr = magmaSystem.fumeMetaAttr.array as Float32Array;
    for (let i = 0; i < FUME_WISP_COUNT; i++) {
      const fw = sim.fumeWisps[i];
      if (fw.active) {
        const u = Math.min(1, fw.age / Math.max(0.05, fw.life));
        const fadeIn = Math.min(1, u / 0.24);
        const fadeOut = Math.max(0, 1 - Math.max(0, u - 0.24) / 0.76);
        const env = fadeIn * fadeOut * fadeOut * fw.density;
        _pos.set(fw.x, fw.y, fw.z);
        _euler.set(0, fw.yaw, 0, 'YXZ');
        _quat.setFromEuler(_euler);
        _scale.set(fw.scaleXZ, fw.scaleY, fw.scaleXZ);
        _mat4.compose(_pos, _quat, _scale);
        magmaSystem.fumeInstancedMesh.setMatrixAt(i, _mat4);
        fumeMetaArr[i * 2] = env;
        fumeMetaArr[i * 2 + 1] = fw.underlitHeat;
      } else {
        _pos.set(0, -10, 0);
        _quat.identity();
        _scale.set(0, 0, 0);
        _mat4.compose(_pos, _quat, _scale);
        magmaSystem.fumeInstancedMesh.setMatrixAt(i, _mat4);
        fumeMetaArr[i * 2] = 0;
        fumeMetaArr[i * 2 + 1] = 0;
      }
    }
    magmaSystem.fumeInstancedMesh.instanceMatrix.needsUpdate = true;
    magmaSystem.fumeMetaAttr.needsUpdate = true;

    // 10. Sync Shared TSL Uniforms & Volcanic Point Lights
    const d0 = sim.dikes[0];
    const d1 = sim.dikes[1];
    const d2 = sim.dikes[2];
    const s0 = sim.sills[0];
    const s1 = sim.sills[1];

    const maxDikeTemp = Math.max(d0.temperature, d1.temperature, d2.temperature);
    const maxSillTemp = Math.max(s0.temperature, s1.temperature);
    const maxHeat = Math.max(maxDikeTemp, maxSillTemp, sim.chamberPressure * 0.72);
    const maxSillThick = Math.max(s0.thickness, s1.thickness);

    materials.uTime.value = elapsedSec;
    materials.uChamberState.value.set(
      sim.chamberPressure,
      sim.tectonicCompression,
      maxHeat,
      Math.max(sim.pressureSurge, Math.abs(sim.chamberSquish))
    );
    materials.uDikeHeights.value.set(d0.height, d1.height, d2.height, maxDikeTemp);
    materials.uDikeThermal.value.set(
      Math.max(d0.coreTemp, d1.coreTemp, d2.coreTemp),
      maxDikeTemp,
      Math.max(d0.reCrackPulse, d1.reCrackPulse, d2.reCrackPulse),
      Math.max(d0.quenchedObsidian, d1.quenchedObsidian, d2.quenchedObsidian)
    );
    materials.uSillState.value.set(
      s0.halfWidth,
      s1.halfWidth,
      maxSillTemp,
      Math.max(s0.reCrackPulse, s1.reCrackPulse)
    );
    materials.uFractureState.value.set(
      sim.hairlineCrackOpenness,
      sim.hairlineCrackHeat,
      Math.min(1, maxDikeAperture / 0.085),
      Math.min(1, maxSillThick / 0.115)
    );

    const hAlpha = Math.min(1, dtSec * 14);
    const pistonHoverGoal = hoveredPart === 'piston' || activeDrag === 'piston' ? 1 : 0;
    const leftHoverGoal = hoveredPart === 'leftClamp' || activeDrag === 'leftClamp' ? 1 : 0;
    const rightHoverGoal = hoveredPart === 'rightClamp' || activeDrag === 'rightClamp' ? 1 : 0;
    const coreHoverGoal = hoveredPart === 'core' || hoveredPart === 'chamber' ? 1 : 0;

    materials.uHoverState.value.x += (pistonHoverGoal - materials.uHoverState.value.x) * hAlpha;
    materials.uHoverState.value.y += (leftHoverGoal - materials.uHoverState.value.y) * hAlpha;
    materials.uHoverState.value.z += (rightHoverGoal - materials.uHoverState.value.z) * hAlpha;
    materials.uHoverState.value.w += (coreHoverGoal - materials.uHoverState.value.w) * hAlpha;

    chamberGlowLight.intensity = 0.48 + sim.chamberPressure * 0.82;
    crestGlowLight.position.y = Math.min(0.88, CHAMBER_ROOF_Y + sim.activeDikeHeight * 0.85 + 0.14);
    crestGlowLight.intensity = 0.22 + maxHeat * 1.15;
  });
}

mountDay23Magma().catch((err) => {
  console.error('[Day 23 - Magma] Failed to initialize WebGPU specimen:', err);
});
