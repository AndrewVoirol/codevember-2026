import * as THREE from 'three/webgpu';
import { SpecimenStage } from '../../core/stage/SpecimenStage';
import {
  ARCH_HALF_WIDTH,
  ARCH_SILL_Y,
  ARCH_CROWN_Y,
  DEFAULT_CAMERA_DISTANCE,
  INITIAL_ORBIT_AZIMUTH_DEG,
  INITIAL_ORBIT_ELEVATION_DEG,
  MAX_CAMERA_DISTANCE,
  MAX_ELEVATION_DEG,
  MIN_CAMERA_DISTANCE,
  MIN_ELEVATION_DEG,
  PORTAL_FACES,
  PORTAL_FACE_ORDER,
  clampCameraDistance,
  classifyPortalView,
  computeFaceZoomGoal,
  computeNextQuarterTurnAzimuth,
  shortestAngleDeltaDeg,
  sphericalOrbitToPosition,
  type PortalFaceId,
} from './portalWorlds';
import { buildPortalCubeAssembly } from './geometry';
import { createPortalMaterials, createPortalStudioEnvironment } from './materials';

export interface Day29DiagnosticsState {
  dominantFace: PortalFaceId;
  visibleFaces: PortalFaceId[];
  cameraDistance: number;
  zoomedFace: PortalFaceId | null;
  orbitAzimuthDeg: number;
  orbitElevationDeg: number;
}

declare global {
  interface Window {
    __DAY29__?: {
      getState: () => Day29DiagnosticsState;
      setOrbit: (azDeg: number, elDeg: number, dist: number) => Day29DiagnosticsState;
      setCameraPose: (
        pos: readonly [number, number, number],
        target: readonly [number, number, number],
        fov?: number
      ) => Day29DiagnosticsState;
      zoomToFace: (faceId: PortalFaceId | null, instant?: boolean) => Day29DiagnosticsState;
      setHoverFace: (
        faceId: PortalFaceId | null,
        uNorm?: number,
        vNorm?: number
      ) => Day29DiagnosticsState;
    };
  }
}

// Pre-allocated scratch math objects (strictly zero per-frame heap allocations)
const _raycaster = new THREE.Raycaster();
const _ndc = new THREE.Vector2();
const _invCubeMatrix = new THREE.Matrix4();
const _localCam = new THREE.Vector3();
const _localHit = new THREE.Vector3();
const _animPos = new THREE.Vector3();
const _animStartTarget = new THREE.Vector3();
const _camTuple: [number, number, number] = [0, 0, 0];

/** Closest permitted macro inspection distance for off-center bezel/hinge close-ups via `setCameraPose`. */
const MACRO_INSPECTION_MIN_DISTANCE = 0.95;

interface CameraTransitionState {
  active: boolean;
  elapsedSec: number;
  durationSec: number;
  startAzDeg: number;
  deltaAzDeg: number;
  startElDeg: number;
  targetElDeg: number;
  startDist: number;
  targetDist: number;
}

function smoothCubicInOut(t: number): number {
  const x = Math.max(0, Math.min(1, t));
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) * 0.5;
}

async function mountDay29Portal(): Promise<void> {
  const initCam = sphericalOrbitToPosition(
    INITIAL_ORBIT_AZIMUTH_DEG,
    INITIAL_ORBIT_ELEVATION_DEG,
    DEFAULT_CAMERA_DISTANCE
  );

  const stage = await SpecimenStage.create({
    day: 29,
    cameraPosition: [initCam.x, initCam.y, initCam.z],
    fov: 35,
    enableOrbit: true,
    enableShadows: true,
  });

  // Tighten near plane cleanly so zoomed thresholds & close-up bezel macro poses never clip hardware
  stage.camera.near = 0.05;
  stage.camera.updateProjectionMatrix();

  stage.controls.target.set(0, 0, 0);
  stage.controls.minDistance = MIN_CAMERA_DISTANCE;
  stage.controls.maxDistance = MAX_CAMERA_DISTANCE;
  stage.controls.minPolarAngle = ((90 - MAX_ELEVATION_DEG) * Math.PI) / 180;
  stage.controls.maxPolarAngle = ((90 - MIN_ELEVATION_DEG) * Math.PI) / 180;
  stage.controls.dampingFactor = 0.065;
  stage.controls.rotateSpeed = 0.64;
  stage.controls.zoomSpeed = 0.82;
  stage.controls.update();

  // 360° High-Contrast Museum Softbox PMREM Environment for honed obsidian-basalt, satin-brass & oil-rubbed bronze
  const studioEnv = createPortalStudioEnvironment(stage.renderer);
  stage.scene.environment = studioEnv.texture;
  stage.scene.environmentIntensity = 1.06;

  // Calibrated 3-point museum studio rig: dimensional three-quarter modeling across East (+X), NE, SE & all 360°
  // plus ultra-tight 2048x2048 micro-shadow frustum eliminating acne & peter-panning on small hinges and bezels
  let dirIdx = 0;
  for (const child of stage.scene.children) {
    if (child instanceof THREE.DirectionalLight) {
      if (dirIdx === 0) {
        // Warm calcite 3/4 ENE hero key light: rakes cleanly across East (+X) barrel hinges, arch bezels & North (+Z) pier
        child.color.setHex(0xf7f0e2);
        child.position.set(3.45, 4.15, 2.45);
        child.intensity = 1.32;
        child.shadow.mapSize.set(2048, 2048);
        // Tight frustum (±1.15 horiz, ±1.34 vert clearing all 8 outer corner brackets at ~1.31) -> ~1.2 mm texels
        child.shadow.camera.left = -1.15;
        child.shadow.camera.right = 1.15;
        child.shadow.camera.top = 1.34;
        child.shadow.camera.bottom = -1.34;
        child.shadow.camera.near = 3.8;
        child.shadow.camera.far = 8.2;
        child.shadow.bias = -0.00018;
        child.shadow.normalBias = 0.0032;
        child.shadow.radius = 1.5;
        child.shadow.camera.updateProjectionMatrix();
      } else if (dirIdx === 1) {
        // Crisp cool-mineral WNW cross-fill: models West (-X) & gives subtle warm/cool contrast across North (+Z)
        child.color.setHex(0xc8d6e0);
        child.position.set(-3.85, 1.85, 2.65);
        child.intensity = 0.86;
      } else if (dirIdx === 2) {
        // Warm calcite SSE grazing rim & kicker: lights South (-Z) bezel + kicks East (+X) cam-latch & SE corner
        child.color.setHex(0xf2e9da);
        child.position.set(1.55, 2.65, -4.35);
        child.intensity = 1.12;
      }
      dirIdx++;
    } else if (child instanceof THREE.HemisphereLight) {
      child.color.setHex(0xf3efe6);
      child.groundColor.setHex(0x32373d);
      child.intensity = 0.42;
    }
  }

  const materials = createPortalMaterials();
  const assembly = buildPortalCubeAssembly(materials);
  stage.specimenGroup.add(assembly.group);

  // Interactive camera rig & aperture hover state
  const canvas = stage.shell.canvas;
  let hoveredFace: PortalFaceId | null = null;
  let zoomedFace: PortalFaceId | null = null;
  let pointerDownX = 0;
  let pointerDownY = 0;
  let pointerDownTime = 0;
  let lastClickTime = 0;
  let isUserInteracting = false;

  const hoverTargetUv: Record<PortalFaceId, [number, number]> = {
    north: [0, 0],
    east: [0, 0],
    south: [0, 0],
    west: [0, 0],
  };

  const cameraAnim: CameraTransitionState = {
    active: false,
    elapsedSec: 0,
    durationSec: 0.85,
    startAzDeg: INITIAL_ORBIT_AZIMUTH_DEG,
    deltaAzDeg: 0,
    startElDeg: INITIAL_ORBIT_ELEVATION_DEG,
    targetElDeg: INITIAL_ORBIT_ELEVATION_DEG,
    startDist: DEFAULT_CAMERA_DISTANCE,
    targetDist: DEFAULT_CAMERA_DISTANCE,
  };

  function startCameraTransition(
    targetAzDeg: number,
    targetElDeg: number,
    targetDist: number,
    durationSec = 0.82
  ): void {
    const pos = stage.camera.position;
    _camTuple[0] = pos.x;
    _camTuple[1] = pos.y;
    _camTuple[2] = pos.z;
    const cur = classifyPortalView(_camTuple);

    // Restore standard safe centered-cube minDistance whenever smoothly transitioning back to orbital framing
    stage.controls.minDistance = MIN_CAMERA_DISTANCE;
    _animStartTarget.copy(stage.controls.target);

    cameraAnim.active = true;
    cameraAnim.elapsedSec = 0;
    cameraAnim.durationSec = durationSec;
    cameraAnim.startAzDeg = cur.orbitAzimuthDeg;
    cameraAnim.deltaAzDeg = shortestAngleDeltaDeg(cur.orbitAzimuthDeg, targetAzDeg);
    cameraAnim.startElDeg = cur.orbitElevationDeg;
    cameraAnim.targetElDeg = Math.max(MIN_ELEVATION_DEG, Math.min(MAX_ELEVATION_DEG, targetElDeg));
    cameraAnim.startDist = cur.cameraDistance;
    cameraAnim.targetDist = clampCameraDistance(targetDist);
  }

  function triggerQuarterTurnShowcase(): void {
    const pos = stage.camera.position;
    _camTuple[0] = pos.x;
    _camTuple[1] = pos.y;
    _camTuple[2] = pos.z;
    const cur = classifyPortalView(_camTuple);
    const nextAz = computeNextQuarterTurnAzimuth(cur.orbitAzimuthDeg);

    if (zoomedFace !== null) {
      // Advance directly to the next cardinal world while keeping threshold zoom!
      const idx = PORTAL_FACE_ORDER.indexOf(zoomedFace);
      const nextFace = PORTAL_FACE_ORDER[(idx + 1) % PORTAL_FACE_ORDER.length];
      zoomedFace = nextFace;
      const goal = computeFaceZoomGoal(nextFace);
      startCameraTransition(goal.azimuthDeg, goal.elevationDeg, goal.distance, 0.92);
      return;
    }

    // Step 90° around the cube (preserving crisp 45° split-corner dual-world viewpoints!)
    const targetEl = Math.max(-8, Math.min(28, cur.orbitElevationDeg < 4 ? 16 : cur.orbitElevationDeg));
    const targetDist = cur.cameraDistance < 3.4 ? DEFAULT_CAMERA_DISTANCE : cur.cameraDistance;
    startCameraTransition(nextAz, targetEl, targetDist, 0.88);
  }

  function updateNdc(clientX: number, clientY: number): void {
    const rect = canvas.getBoundingClientRect();
    _ndc.x = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    _ndc.y = -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
  }

  function raycastPortalAperture(
    clientX: number,
    clientY: number
  ): { face: PortalFaceId | null; uNorm: number; vNorm: number } {
    updateNdc(clientX, clientY);
    _raycaster.setFromCamera(_ndc, stage.camera);

    const portalHits = _raycaster.intersectObjects(assembly.portalHitMeshes, false);
    if (portalHits.length === 0) {
      return { face: null, uNorm: 0, vNorm: 0 };
    }

    const nearestPortal = portalHits[0];
    const solidHits = _raycaster.intersectObjects(assembly.exteriorHitMeshes, false);
    if (solidHits.length > 0 && solidHits[0].distance < nearestPortal.distance - 0.002) {
      return { face: null, uNorm: 0, vNorm: 0 };
    }

    const face = (nearestPortal.object.userData.portalFace as PortalFaceId | undefined) ?? null;
    if (!face) return { face: null, uNorm: 0, vNorm: 0 };

    assembly.group.updateMatrixWorld();
    _invCubeMatrix.copy(assembly.group.matrixWorld).invert();
    _localHit.copy(nearestPortal.point).applyMatrix4(_invCubeMatrix);

    const spec = PORTAL_FACES[face];
    const u =
      _localHit.x * spec.right[0] + _localHit.y * spec.right[1] + _localHit.z * spec.right[2];
    const v = _localHit.x * spec.up[0] + _localHit.y * spec.up[1] + _localHit.z * spec.up[2];

    const uNorm = Math.max(-1, Math.min(1, u / ARCH_HALF_WIDTH));
    const vMid = (ARCH_SILL_Y + ARCH_CROWN_Y) * 0.5;
    const vHalf = (ARCH_CROWN_Y - ARCH_SILL_Y) * 0.5;
    const vNorm = Math.max(-1, Math.min(1, (v - vMid) / vHalf));

    return { face, uNorm, vNorm };
  }

  const onControlsStart = () => {
    isUserInteracting = true;
    cameraAnim.active = false;
  };
  const onControlsEnd = () => {
    isUserInteracting = false;
  };
  stage.controls.addEventListener('start', onControlsStart);
  stage.controls.addEventListener('end', onControlsEnd);

  const onPointerDown = (ev: PointerEvent) => {
    if (ev.button !== 0) return;
    pointerDownX = ev.clientX;
    pointerDownY = ev.clientY;
    pointerDownTime = performance.now();
  };

  const onPointerMove = (ev: PointerEvent) => {
    if (ev.buttons !== 0) {
      canvas.style.cursor = 'grabbing';
      return;
    }

    const hit = raycastPortalAperture(ev.clientX, ev.clientY);
    hoveredFace = hit.face;
    if (hit.face) {
      hoverTargetUv[hit.face][0] = hit.uNorm;
      hoverTargetUv[hit.face][1] = hit.vNorm;
      canvas.style.cursor = 'pointer';
    } else {
      canvas.style.cursor = 'grab';
    }
  };

  const onPointerUp = (ev: PointerEvent) => {
    if (ev.button !== 0) return;
    const moveDist = Math.hypot(ev.clientX - pointerDownX, ev.clientY - pointerDownY);
    const heldMs = performance.now() - pointerDownTime;
    const isCleanClick = moveDist < 7 && heldMs < 380;

    if (isCleanClick) {
      const now = performance.now();
      const isDoubleClick = now - lastClickTime < 320;
      lastClickTime = now;

      if (isDoubleClick) {
        triggerQuarterTurnShowcase();
      } else {
        const hit = raycastPortalAperture(ev.clientX, ev.clientY);
        if (hit.face) {
          if (zoomedFace === hit.face) {
            // Clicking the zoomed portal again pulls smoothly back to the suspended cube
            zoomedFace = null;
            const spec = PORTAL_FACES[hit.face];
            startCameraTransition(spec.azimuthDeg + 42, INITIAL_ORBIT_ELEVATION_DEG, DEFAULT_CAMERA_DISTANCE, 0.85);
          } else {
            // Dolly right up to the chosen arched stone threshold
            zoomedFace = hit.face;
            const goal = computeFaceZoomGoal(hit.face);
            startCameraTransition(goal.azimuthDeg, goal.elevationDeg, goal.distance, 0.85);
          }
        } else if (zoomedFace !== null) {
          // Clicking empty slate space pulls cleanly back to the suspended cube
          const prevSpec = PORTAL_FACES[zoomedFace];
          zoomedFace = null;
          startCameraTransition(prevSpec.azimuthDeg + 42, INITIAL_ORBIT_ELEVATION_DEG, DEFAULT_CAMERA_DISTANCE, 0.85);
        }
      }
    }

    canvas.style.cursor = hoveredFace ? 'pointer' : 'grab';
  };

  const onPointerLeave = () => {
    hoveredFace = null;
    canvas.style.cursor = 'default';
  };

  const onKeyDown = (ev: KeyboardEvent) => {
    if (ev.code === 'Space') {
      ev.preventDefault();
      triggerQuarterTurnShowcase();
    }
  };

  canvas.style.cursor = 'grab';
  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('pointerleave', onPointerLeave);
  window.addEventListener('keydown', onKeyDown);

  stage.shell.registerDispose(() => {
    stage.controls.removeEventListener('start', onControlsStart);
    stage.controls.removeEventListener('end', onControlsEnd);
    canvas.removeEventListener('pointerdown', onPointerDown);
    canvas.removeEventListener('pointermove', onPointerMove);
    canvas.removeEventListener('pointerup', onPointerUp);
    canvas.removeEventListener('pointerleave', onPointerLeave);
    window.removeEventListener('keydown', onKeyDown);

    stage.scene.environment = null;
    studioEnv.dispose();
    assembly.dispose();
    materials.dispose();
    window.__DAY29__ = undefined;
  });

  function syncLocalCameraUniform(): void {
    assembly.group.updateMatrixWorld();
    _invCubeMatrix.copy(assembly.group.matrixWorld).invert();
    _localCam.copy(stage.camera.position).applyMatrix4(_invCubeMatrix);
    materials.uCamLocal.value.copy(_localCam);
  }

  function snapCameraPose(
    posX: number,
    posY: number,
    posZ: number,
    targetX: number,
    targetY: number,
    targetZ: number,
    fov?: number,
    allowMacroCloseUp = false
  ): void {
    cameraAnim.active = false;
    const prevDamp = stage.controls.enableDamping;
    stage.controls.enableDamping = false;
    const reqDist = Math.hypot(posX - targetX, posY - targetY, posZ - targetZ);
    // Honor exact requested close-up macro distance down to 0.95 during off-center bezel/hinge inspection
    // without OrbitControls pushing the camera back, while keeping normal centered orbit safely clamped
    stage.controls.minDistance =
      allowMacroCloseUp && reqDist < MIN_CAMERA_DISTANCE
        ? Math.max(MACRO_INSPECTION_MIN_DISTANCE, reqDist - 1e-3)
        : MIN_CAMERA_DISTANCE;
    stage.camera.position.set(posX, posY, posZ);
    stage.controls.target.set(targetX, targetY, targetZ);
    if (fov !== undefined && Number.isFinite(fov)) {
      stage.camera.fov = fov;
      stage.camera.updateProjectionMatrix();
    }
    stage.controls.update();
    stage.controls.enableDamping = prevDamp;
    syncLocalCameraUniform();
  }

  function readDiagnosticsState(): Day29DiagnosticsState {
    const pos = stage.camera.position;
    _camTuple[0] = pos.x;
    _camTuple[1] = pos.y;
    _camTuple[2] = pos.z;
    const view = classifyPortalView(_camTuple);
    return {
      dominantFace: view.dominantFace,
      visibleFaces: view.visibleFaces,
      cameraDistance: Number(view.cameraDistance.toFixed(4)),
      zoomedFace,
      orbitAzimuthDeg: Number(view.orbitAzimuthDeg.toFixed(2)),
      orbitElevationDeg: Number(view.orbitElevationDeg.toFixed(2)),
    };
  }

  // Interactive verification & showcase camera control hook
  window.__DAY29__ = {
    getState: readDiagnosticsState,
    setOrbit: (azDeg: number, elDeg: number, dist: number) => {
      zoomedFace = null;
      sphericalOrbitToPosition(azDeg, elDeg, dist, _animPos);
      snapCameraPose(_animPos.x, _animPos.y, _animPos.z, 0, 0, 0);
      return readDiagnosticsState();
    },
    setCameraPose: (
      pos: readonly [number, number, number],
      target: readonly [number, number, number],
      fov?: number
    ) => {
      zoomedFace = null;
      snapCameraPose(pos[0], pos[1], pos[2], target[0], target[1], target[2], fov, true);
      return readDiagnosticsState();
    },
    zoomToFace: (faceId: PortalFaceId | null, instant = false) => {
      if (faceId === null) {
        const prevFace = zoomedFace;
        zoomedFace = null;
        const targetAz = prevFace
          ? PORTAL_FACES[prevFace].azimuthDeg + 42
          : INITIAL_ORBIT_AZIMUTH_DEG;
        if (instant) {
          sphericalOrbitToPosition(
            targetAz,
            INITIAL_ORBIT_ELEVATION_DEG,
            DEFAULT_CAMERA_DISTANCE,
            _animPos
          );
          snapCameraPose(_animPos.x, _animPos.y, _animPos.z, 0, 0, 0);
        } else {
          startCameraTransition(
            targetAz,
            INITIAL_ORBIT_ELEVATION_DEG,
            DEFAULT_CAMERA_DISTANCE,
            0.85
          );
        }
        return readDiagnosticsState();
      }

      zoomedFace = faceId;
      const goal = computeFaceZoomGoal(faceId);
      if (instant) {
        snapCameraPose(goal.position[0], goal.position[1], goal.position[2], 0, 0, 0);
      } else {
        startCameraTransition(goal.azimuthDeg, goal.elevationDeg, goal.distance, 0.85);
      }
      return readDiagnosticsState();
    },
    setHoverFace: (faceId: PortalFaceId | null, uNorm = 0, vNorm = 0) => {
      hoveredFace = faceId;
      const uClamped = Math.max(-1, Math.min(1, uNorm));
      const vClamped = Math.max(-1, Math.min(1, vNorm));
      for (let i = 0; i < PORTAL_FACE_ORDER.length; i++) {
        const f = PORTAL_FACE_ORDER[i];
        if (f === faceId) {
          hoverTargetUv[f][0] = uClamped;
          hoverTargetUv[f][1] = vClamped;
          materials.uHoverWeights[f].value = 1;
          materials.uPointerLocal[f].value.set(uClamped, vClamped, 0);
        } else {
          hoverTargetUv[f][0] = 0;
          hoverTargetUv[f][1] = 0;
          materials.uHoverWeights[f].value = 0;
          materials.uPointerLocal[f].value.set(0, 0, 0);
        }
      }
      canvas.style.cursor = faceId ? 'pointer' : 'grab';
      return readDiagnosticsState();
    },
  };

  // Main animation tick (strictly zero per-frame allocations)
  stage.onTick(({ dtSec, elapsedSec, camera }) => {
    // 1. Advance smooth camera transition when active (cancelled immediately on manual orbit/scroll)
    if (cameraAnim.active && !isUserInteracting) {
      cameraAnim.elapsedSec += dtSec;
      const u = Math.min(1, cameraAnim.elapsedSec / Math.max(0.05, cameraAnim.durationSec));
      const ease = smoothCubicInOut(u);
      const curAz = cameraAnim.startAzDeg + cameraAnim.deltaAzDeg * ease;
      const curEl = cameraAnim.startElDeg + (cameraAnim.targetElDeg - cameraAnim.startElDeg) * ease;
      const curDist = cameraAnim.startDist + (cameraAnim.targetDist - cameraAnim.startDist) * ease;

      sphericalOrbitToPosition(curAz, curEl, curDist, _animPos);
      stage.controls.target.copy(_animStartTarget).multiplyScalar(1 - ease);
      camera.position.copy(_animPos);
      camera.lookAt(stage.controls.target);

      if (u >= 1) {
        stage.controls.target.set(0, 0, 0);
        cameraAnim.active = false;
      }
    }

    // 2. If user manually scrolled back out from a zoomed threshold, clear zoomedFace cleanly
    if (zoomedFace !== null && !cameraAnim.active) {
      const dist = camera.position.length();
      if (dist > 3.35) {
        zoomedFace = null;
      }
    }

    // 3. Transform active camera into cube-local coordinates for exact 4-face raymarching
    syncLocalCameraUniform();
    materials.uTime.value = elapsedSec;

    // 4. Smoothly interpolate per-face hover weight & aperture pointer coordinates (zero allocations)
    const hoverLerp = Math.min(1, dtSec * 10);
    const uvLerp = Math.min(1, dtSec * 12);
    for (let i = 0; i < PORTAL_FACE_ORDER.length; i++) {
      const f = PORTAL_FACE_ORDER[i];
      const goalW = hoveredFace === f ? 1 : 0;
      materials.uHoverWeights[f].value += (goalW - materials.uHoverWeights[f].value) * hoverLerp;

      const ptrU = materials.uPointerLocal[f].value;
      const targetX = hoveredFace === f ? hoverTargetUv[f][0] : 0;
      const targetY = hoveredFace === f ? hoverTargetUv[f][1] : 0;
      ptrU.x += (targetX - ptrU.x) * uvLerp;
      ptrU.y += (targetY - ptrU.y) * uvLerp;
      ptrU.z = stage.pointer.impulse;
    }
  });
}

mountDay29Portal().catch((err) => {
  console.error('[Day 29 - Portal] Failed to initialize WebGPU specimen:', err);
});
