import * as THREE from 'three/webgpu';

/**
 * Day 29 - Portal — Non-Euclidean Four-World Architectural Math & Reference SDFs
 *
 * Pure, testable module defining:
 * - Architectural cube & recessed arched portal aperture dimensions
 * - Orthonormal cardinal face bases (+Z North, +X East, -Z South, -X West)
 * - Exact camera-parallax ray transforms from cube-local space into each portal world
 * - Visible-face & dominant-face classification (including 45° split-corner dual-world detection)
 * - Safe face-zoom dolly bounds & smooth orbit/zoom camera rig state machine
 * - CPU reference SDF evaluators & sphere-tracers mirroring all 4 GPU TSL worlds
 */

export type PortalFaceId = 'north' | 'east' | 'south' | 'west';

export const PORTAL_FACE_ORDER: readonly PortalFaceId[] = [
  'north',
  'east',
  'south',
  'west',
] as const;

// ---------------------------------------------------------------------------
// Architectural Cube & Recessed Arched Portal Geometry Constants
// ---------------------------------------------------------------------------

/** Outer half-width of the suspended basalt & brass architectural cube (~1.52 units wide). */
export const CUBE_HALF = 0.76;

/** Depth of the recessed chamfered stone & brass arched window reveal. */
export const APERTURE_REVEAL_DEPTH = 0.115;

/** Distance from cube center to each recessed arched portal aperture plane. */
export const APERTURE_PLANE_OFFSET = CUBE_HALF - APERTURE_REVEAL_DEPTH; // 0.645

/** Half-width of the clear arched portal window opening. */
export const ARCH_HALF_WIDTH = 0.435;

/** Bottom stone threshold sill height (cube-local Y). */
export const ARCH_SILL_Y = -0.51;

/** Semicircular arch springline height (cube-local Y). */
export const ARCH_SPRING_Y = 0.085;

/** Radius of the semicircular arch crown (matches ARCH_HALF_WIDTH -> crown at Y = +0.52). */
export const ARCH_RADIUS = ARCH_HALF_WIDTH;

/** Crown height of the arched opening (+0.52). */
export const ARCH_CROWN_Y = ARCH_SPRING_Y + ARCH_RADIUS;

/**
 * Uniform architectural scale factor mapping the ~0.87-unit cube aperture
 * into a monumental ~2.96 m wide portal threshold inside each non-Euclidean world.
 */
export const PORTAL_WORLD_SCALE = 3.4;

// ---------------------------------------------------------------------------
// Camera Orbit & Face-Zoom Dolly Bounds
// ---------------------------------------------------------------------------

/** Outer corner radius of the cube (~1.316). */
export const CUBE_BOUNDING_RADIUS = Math.hypot(CUBE_HALF, CUBE_HALF, CUBE_HALF);

/**
 * Minimum allowed camera distance from cube center.
 * Strictly outside the outer cube corner radius (1.316) + near plane (0.08)
 * and > 1.0 unit clear of every recessed aperture plane (0.645).
 */
export const MIN_CAMERA_DISTANCE = 1.65;

/** Default suspended-cube framing distance (leaves generous #212529 Chalky Slate margin around all 8 corners across 360° orbits). */
export const DEFAULT_CAMERA_DISTANCE = 4.92;

/** Face-zoom dolly target distance (frames full arched stone & brass threshold cleanly inside viewport across all 4 faces including 14° East plunge). */
export const ZOOM_CAMERA_DISTANCE = 2.7;

/** Maximum allowed camera distance. */
export const MAX_CAMERA_DISTANCE = 8.4;

/** Boot camera spherical orientation: crisp ~42° NE corner showing North + East simultaneously. */
export const INITIAL_ORBIT_AZIMUTH_DEG = 42;
export const INITIAL_ORBIT_ELEVATION_DEG = 17;

/** Maximum zoom elevation / orbit polar limits (allowing steep views down stairwell or up vaults). */
export const MIN_ELEVATION_DEG = -72;
export const MAX_ELEVATION_DEG = 74;

// ---------------------------------------------------------------------------
// Cardinal Face Basis Descriptors
// ---------------------------------------------------------------------------

export interface PortalFaceSpec {
  readonly id: PortalFaceId;
  readonly label: string;
  readonly worldTitle: string;
  readonly normal: readonly [number, number, number];
  readonly inward: readonly [number, number, number];
  readonly right: readonly [number, number, number];
  readonly up: readonly [number, number, number];
  /** Cardinal azimuth angle in degrees (0°=+Z North, 90°=+X East, 180°=-Z South, 270°=-X West). */
  readonly azimuthDeg: number;
  /** Ideal elevation angle when zooming into this portal face. */
  readonly zoomElevationDeg: number;
}

export const PORTAL_FACES: Readonly<Record<PortalFaceId, PortalFaceSpec>> = {
  north: {
    id: 'north',
    label: 'North (+Z)',
    worldTitle: 'Sunlit Travertine Colonnade',
    normal: [0, 0, 1],
    inward: [0, 0, -1],
    right: [1, 0, 0],
    up: [0, 1, 0],
    azimuthDeg: 0,
    zoomElevationDeg: 4,
  },
  east: {
    id: 'east',
    label: 'East (+X)',
    worldTitle: 'Plunging Lapis Spiral Stairwell',
    normal: [1, 0, 0],
    inward: [-1, 0, 0],
    right: [0, 0, -1],
    up: [0, 1, 0],
    azimuthDeg: 90,
    zoomElevationDeg: 14,
  },
  south: {
    id: 'south',
    label: 'South (-Z)',
    worldTitle: 'Amber Lantern Over Dark Still Water',
    normal: [0, 0, -1],
    inward: [0, 0, 1],
    right: [-1, 0, 0],
    up: [0, 1, 0],
    azimuthDeg: 180,
    zoomElevationDeg: 6,
  },
  west: {
    id: 'west',
    label: 'West (-X)',
    worldTitle: 'Warm Ochre Desert Slot-Canyon Arch',
    normal: [-1, 0, 0],
    inward: [1, 0, 0],
    right: [0, 0, 1],
    up: [0, 1, 0],
    azimuthDeg: 270,
    zoomElevationDeg: 4,
  },
};

// ---------------------------------------------------------------------------
// Portal Ray Transform & Visibility Classification
// ---------------------------------------------------------------------------

export interface PortalLocalRay {
  /** Entry point in portal-local meters (z = 0 at threshold, +z goes deep into world). */
  ro: [number, number, number];
  /** Normalized ray direction in portal-local coordinates (rd[2] > 0 looking inward). */
  rd: [number, number, number];
}

/**
 * Tests whether a 2D point `(u, v)` on a face lies inside the arched portal aperture.
 */
export function isPointInsideArchAperture(u: number, v: number, margin = 0): boolean {
  const hw = ARCH_HALF_WIDTH + margin;
  const sill = ARCH_SILL_Y - margin;
  if (Math.abs(u) > hw || v < sill) return false;
  if (v <= ARCH_SPRING_Y) return true;
  const dv = v - ARCH_SPRING_Y;
  return u * u + dv * dv <= hw * hw;
}

/**
 * Maps a 2D aperture coordinate `(u, v)` on a cardinal face into cube-local 3D position
 * on that face's recessed aperture plane (`APERTURE_PLANE_OFFSET`).
 */
export function apertureUvToCubeLocal(
  faceId: PortalFaceId,
  u: number,
  v: number,
  planeOffset = APERTURE_PLANE_OFFSET
): [number, number, number] {
  const f = PORTAL_FACES[faceId];
  return [
    f.normal[0] * planeOffset + f.right[0] * u + f.up[0] * v,
    f.normal[1] * planeOffset + f.right[1] * u + f.up[1] * v,
    f.normal[2] * planeOffset + f.right[2] * u + f.up[2] * v,
  ];
}

/**
 * Exact camera-parallax ray transform from cube-local fragment & camera positions
 * into a portal face's canonical local world frame (`+x = right`, `+y = up`, `+z = inward depth`).
 */
export function transformCameraRayToPortalLocal(
  faceId: PortalFaceId,
  fragCubeLocal: readonly [number, number, number],
  camCubeLocal: readonly [number, number, number]
): PortalLocalRay {
  const f = PORTAL_FACES[faceId];

  const dx = fragCubeLocal[0] - camCubeLocal[0];
  const dy = fragCubeLocal[1] - camCubeLocal[1];
  const dz = fragCubeLocal[2] - camCubeLocal[2];
  const invLen = 1 / Math.max(1e-8, Math.hypot(dx, dy, dz));
  const rx = dx * invLen;
  const ry = dy * invLen;
  const rz = dz * invLen;

  const u = fragCubeLocal[0] * f.right[0] + fragCubeLocal[1] * f.right[1] + fragCubeLocal[2] * f.right[2];
  const v = fragCubeLocal[0] * f.up[0] + fragCubeLocal[1] * f.up[1] + fragCubeLocal[2] * f.up[2];
  const nCoord =
    fragCubeLocal[0] * f.normal[0] + fragCubeLocal[1] * f.normal[1] + fragCubeLocal[2] * f.normal[2];
  const w = APERTURE_PLANE_OFFSET - nCoord;

  const rdU = rx * f.right[0] + ry * f.right[1] + rz * f.right[2];
  const rdV = rx * f.up[0] + ry * f.up[1] + rz * f.up[2];
  const rdW = rx * f.inward[0] + ry * f.inward[1] + rz * f.inward[2];

  return {
    ro: [u * PORTAL_WORLD_SCALE, v * PORTAL_WORLD_SCALE, w * PORTAL_WORLD_SCALE],
    rd: [rdU, rdV, rdW],
  };
}

export interface PortalViewClassification {
  dominantFace: PortalFaceId;
  visibleFaces: PortalFaceId[];
  cameraDistance: number;
  orbitAzimuthDeg: number;
  orbitElevationDeg: number;
}

/**
 * Classifies which cardinal portal apertures are visible from `camPos` (relative to cube center),
 * which face is dominant, and spherical orbit azimuth/elevation angles in degrees.
 *
 * A face's recessed aperture is considered visible when the camera is strictly in front of the
 * recessed plane and clears the `0.115`-deep stone reveal grazing angle (`dotNorm > 0.14`).
 */
export function classifyPortalView(
  camPos: readonly [number, number, number]
): PortalViewClassification {
  const [cx, cy, cz] = camPos;
  const cameraDistance = Math.hypot(cx, cy, cz);
  const horiz = Math.hypot(cx, cz);

  let azDeg = (Math.atan2(cx, cz) * 180) / Math.PI;
  if (azDeg < 0) azDeg += 360;
  const elDeg = (Math.atan2(cy, Math.max(1e-8, horiz)) * 180) / Math.PI;

  const invDist = 1 / Math.max(1e-8, cameraDistance);
  const nx = cx * invDist;
  const ny = cy * invDist;
  const nz = cz * invDist;

  let dominantFace: PortalFaceId = 'north';
  let bestDot = -Infinity;
  const visibleScored: Array<{ id: PortalFaceId; score: number }> = [];

  for (let i = 0; i < PORTAL_FACE_ORDER.length; i++) {
    const id = PORTAL_FACE_ORDER[i];
    const f = PORTAL_FACES[id];
    const planeDot = cx * f.normal[0] + cy * f.normal[1] + cz * f.normal[2];
    const dirDot = nx * f.normal[0] + ny * f.normal[1] + nz * f.normal[2];

    if (planeDot > bestDot) {
      bestDot = planeDot;
      dominantFace = id;
    }

    // Must clear the recessed aperture plane + stone jamb reveal grazing angle (~8°)
    if (planeDot > APERTURE_PLANE_OFFSET + 0.04 && dirDot > 0.14) {
      visibleScored.push({ id, score: dirDot });
    }
  }

  // Sort visible faces most-prominent first for stable diagnostic reporting
  visibleScored.sort((a, b) => b.score - a.score);
  const visibleFaces = visibleScored.map((s) => s.id);

  return {
    dominantFace,
    visibleFaces,
    cameraDistance,
    orbitAzimuthDeg: azDeg,
    orbitElevationDeg: elDeg,
  };
}

/**
 * Clamps a camera distance strictly within safe non-clipping bounds.
 */
export function clampCameraDistance(dist: number): number {
  return Math.max(MIN_CAMERA_DISTANCE, Math.min(MAX_CAMERA_DISTANCE, dist));
}

/**
 * Converts spherical orbit coordinates (`azimuthDeg`, `elevationDeg`, `distance`)
 * to a 3D Cartesian camera position around the cube origin.
 */
export function sphericalOrbitToPosition(
  azimuthDeg: number,
  elevationDeg: number,
  distance: number,
  out?: THREE.Vector3
): THREE.Vector3 {
  const d = clampCameraDistance(distance);
  const az = (azimuthDeg * Math.PI) / 180;
  const el =
    (Math.max(MIN_ELEVATION_DEG, Math.min(MAX_ELEVATION_DEG, elevationDeg)) * Math.PI) / 180;
  const cosEl = Math.cos(el);
  const x = d * cosEl * Math.sin(az);
  const y = d * Math.sin(el);
  const z = d * cosEl * Math.cos(az);
  if (out) return out.set(x, y, z);
  return new THREE.Vector3(x, y, z);
}

/**
 * Computes the safe face-zoom camera goal for a chosen portal face,
 * guaranteeing the camera stays well in front of both the outer basalt face (0.76)
 * and the recessed aperture plane (0.645).
 */
export function computeFaceZoomGoal(faceId: PortalFaceId): {
  azimuthDeg: number;
  elevationDeg: number;
  distance: number;
  position: [number, number, number];
} {
  const spec = PORTAL_FACES[faceId];
  const distance = clampCameraDistance(ZOOM_CAMERA_DISTANCE);
  const pos = sphericalOrbitToPosition(spec.azimuthDeg, spec.zoomElevationDeg, distance);
  return {
    azimuthDeg: spec.azimuthDeg,
    elevationDeg: spec.zoomElevationDeg,
    distance,
    position: [pos.x, pos.y, pos.z],
  };
}

/**
 * Shortest signed angular delta in degrees wrapped to `(-180, 180]`.
 */
export function shortestAngleDeltaDeg(fromDeg: number, toDeg: number): number {
  let d = ((toDeg - fromDeg) % 360 + 540) % 360 - 180;
  if (d <= -180) d += 360;
  return d;
}

/**
 * Computes the next 90° stepped orbit azimuth from the current azimuth.
 * Preserves whether the viewer is inspecting cardinal faces (0/90/180/270)
 * or 45° split-corner dual-world views (45/135/225/315), snapping cleanly to the nearest track.
 */
export function computeNextQuarterTurnAzimuth(currentAzimuthDeg: number): number {
  const norm = ((currentAzimuthDeg % 360) + 360) % 360;
  // Determine whether we are closer to a cardinal (0/90/180/270) or 45° split corner
  const mod90 = norm % 90;
  const distToCorner = Math.abs(mod90 - 45);
  const distToCardinal = Math.min(mod90, 90 - mod90);
  if (distToCorner <= distToCardinal) {
    const cornerIndex = Math.floor(norm / 90);
    return ((cornerIndex + 1) % 4) * 90 + 45;
  }
  const cardinalIndex = Math.round(norm / 90) % 4;
  return ((cardinalIndex + 1) % 4) * 90;
}

// ---------------------------------------------------------------------------
// CPU Reference SDF Evaluators (Exact Mathematical Counterparts to TSL Worlds)
// ---------------------------------------------------------------------------

function sdBox3(
  px: number,
  py: number,
  pz: number,
  bx: number,
  by: number,
  bz: number
): number {
  const qx = Math.abs(px) - bx;
  const qy = Math.abs(py) - by;
  const qz = Math.abs(pz) - bz;
  const outLen = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
  const inDist = Math.min(Math.max(qx, Math.max(qy, qz)), 0);
  return outLen + inDist;
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

function smoothstepCpu(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * World 0 — North (`+Z`): Mirror-Polished Veined White Marble & Chisel-Sculpted Bleached Sandstone Colonnade.
 * 16-flute classical columns with refined Attic bases & chiseled capitals, profiled arcade archivolts + keystones,
 * coffered overhead beams, low sunlit courtyard parapet, triumphal arch with carved archivolt, and sunlit rotunda.
 */
export function evalNorthColonnadeSdfCpu(
  px: number,
  py: number,
  pz: number
): number {
  const dFloor = py + 1.76;
  const dThresholdStep = sdBox3(px, py + 1.77, pz - 0.26, 1.52, 0.024, 0.17) - 0.006;

  // Repeating 16-flute polished white marble columns along x = ±1.76, every 2.70 m along +z
  const colSpacing = 2.7;
  const colIdx = Math.round((pz - 1.85) / colSpacing);
  const colZ = Math.max(1.85, Math.min(20.75, colIdx * colSpacing + 1.85));
  const lx = Math.abs(px) - 1.76;
  const lz = pz - colZ;
  const phi = Math.atan2(lz, lx === 0 && lz === 0 ? 1e-5 : lx);
  // 16 crisp concave classical flutes with sharp stone arrises
  const flute = 0.0135 * Math.abs(Math.sin(8.0 * phi));
  const rad = Math.hypot(lx, lz);
  const shaftT = Math.max(-1, Math.min(1, (py - 0.04) / 1.54));
  const shaftR = 0.278 - 0.024 * (shaftT * 0.5 + 0.5) - flute;
  const dShaftCyl = Math.max((rad - shaftR) * 0.88, Math.abs(py - 0.04) - 1.52);

  // Refined Attic column base (square plinth + lower torus + scotia waist + upper torus)
  const dPlinth = sdBox3(lx, py + 1.62, lz, 0.375, 0.14, 0.375) - 0.01;
  const dBaseTorusLow = Math.hypot(rad - 0.326, py + 1.445) - 0.048;
  const dBaseTorusHigh = Math.hypot(rad - 0.296, py + 1.355) - 0.036;

  // Classical chiseled Doric/Ionic capital (astragal necking + flared echinus + stepped abacus)
  const dNeckRing = Math.hypot(rad - 0.274, py - 1.505) - 0.030;
  const dEchinus = Math.hypot(rad - 0.328, py - 1.595) - 0.068;
  const dAbacus = sdBox3(lx, py - 1.715, lz, 0.405, 0.082, 0.405) - 0.01;
  const dColumn = Math.min(
    dShaftCyl,
    Math.min(
      dPlinth,
      Math.min(
        dBaseTorusLow,
        Math.min(dBaseTorusHigh, Math.min(dNeckRing, Math.min(dEchinus, dAbacus)))
      )
    )
  );

  // Side colonnade arcade spandrels with profiled carved archivolt moldings & proud keystones
  const bayCenterZ = Math.max(
    3.2,
    Math.min(19.4, Math.round((pz - 3.2) / colSpacing) * colSpacing + 3.2)
  );
  const bLz = pz - bayCenterZ;
  const dArcadeWall = sdBox3(Math.abs(px) - 1.76, py - 2.12, pz - 11.4, 0.30, 0.44, 11.4);
  const archBayR = Math.hypot(bLz, Math.max(0, py - 1.48));
  const dArcadeCut = archBayR - 0.96;
  const dSideArcadeBase = Math.max(dArcadeWall, -dArcadeCut);
  const dArchivoltRim = Math.max(
    Math.abs(Math.abs(px) - 1.76) - 0.34,
    Math.max(Math.abs(archBayR - 0.99) - 0.055, 1.46 - py)
  ) - 0.008;
  const dArcadeKeystone = sdBox3(Math.abs(px) - 1.76, py - 2.45, bLz, 0.36, 0.135, 0.12) - 0.009;
  const dSideArcade = Math.min(dSideArcadeBase, Math.min(dArchivoltRim, dArcadeKeystone));

  // Molded cornice ledge & transverse coffered overhead stone beams with stepped coffer trim
  const dCornice = sdBox3(Math.abs(px) - 1.76, py - 2.58, pz - 11.4, 0.43, 0.082, 11.55) - 0.01;
  const dCrossBeam = sdBox3(px, py - 2.34, lz, 1.88, 0.22, 0.24) - 0.01;
  const dCofferLip = sdBox3(px, py - 2.49, lz, 1.84, 0.055, 0.31) - 0.008;

  // Left classical gallery wall with recessed vertical wall niches & pedestal sills
  const dLeftWallRaw = px + 4.35;
  const dNicheCut = sdBox3(px + 4.35, py - 0.05, bLz, 0.38, 1.25, 0.72);
  const dLeftWall = Math.max(dLeftWallRaw, -dNicheCut);

  // Low sunlit right stone balustrade parapet with molded coping rail opening to bright Mediterranean sky
  const dRightParapetBody = sdBox3(px - 2.95, py + 1.28, pz - 11.4, 0.16, 0.48, 11.2) - 0.012;
  const dRightParapetCap = sdBox3(px - 2.95, py + 0.78, pz - 11.4, 0.22, 0.055, 11.24) - 0.01;
  const dRightParapet = Math.min(dRightParapetBody, dRightParapetCap);

  // Distant monumental triumphal arch terminus at z = 22.8 with profiled archivolt & keystone
  const dBackSlab = sdBox3(px, py - 0.48, pz - 22.8, 4.3, 3.05, 0.50);
  const backArchR = Math.hypot(px, Math.max(0, py - 0.26));
  const dArchHole = backArchR - 1.38;
  const dBackArchBase = Math.max(dBackSlab, -dArchHole);
  const dBackArchivolt = Math.max(
    Math.abs(pz - 22.34) - 0.14,
    Math.max(Math.abs(backArchR - 1.44) - 0.09, 0.24 - py)
  ) - 0.01;
  const dBackArch = Math.min(dBackArchBase, dBackArchivolt);

  // Inviting sunlit terrace steps & freestanding classical rotunda pavilion visible THROUGH the triumphal arch
  const dTerraceStep1 = sdBox3(px, py + 1.56, pz - 26.2, 5.5, 0.20, 2.2);
  const dTerraceStep2 = sdBox3(px, py + 1.32, pz - 28.4, 5.5, 0.20, 2.0);
  const dRotundaDome = Math.hypot(px, py - 0.68, pz - 30.2) - 1.05;
  const dRotundaDrum = Math.max(Math.hypot(px, pz - 30.2) - 0.96, Math.abs(py + 0.16) - 0.88);
  const dVista = Math.min(dTerraceStep1, Math.min(dTerraceStep2, Math.min(dRotundaDome, dRotundaDrum)));

  return Math.min(
    dFloor,
    Math.min(
      dThresholdStep,
      Math.min(
        dColumn,
        Math.min(
          dSideArcade,
          Math.min(
            dCornice,
            Math.min(
              dCrossBeam,
              Math.min(dCofferLip, Math.min(dLeftWall, Math.min(dRightParapet, Math.min(dBackArch, dVista))))
            )
          )
        )
      )
    )
  );
}

/**
 * World 1 — East (`+X`): Polished Lapis Lazuli Stonework, Immaculate Gold Spiral Staircase & Carved Ivory Steps.
 * Cylindrical polished lapis shaft with fluted pilasters & gilded cornice rings, cantilevered carved ivory treads,
 * helical golden structural carriage stringer, collared ornate golden balusters, double helical gold handrails,
 * and threshold balcony landing.
 */
export function evalEastStairwellSdfCpu(
  px: number,
  py: number,
  pz: number
): number {
  const shaftCz = 2.4;
  const shaftR = 2.34;
  const qx = px;
  const qz = pz - shaftCz;
  const r = Math.hypot(qx, qz);
  const theta = Math.atan2(qz, qx === 0 && qz === 0 ? 1e-5 : qx);

  // Outer cylindrical polished lapis shaft wall with 8 vertical architectural pilasters
  const pilasterSector = (Math.PI * 2) / 8;
  const pilAng = theta - Math.round(theta / pilasterSector) * pilasterSector;
  const pilArc = Math.abs(pilAng) * r;
  const dPilaster = Math.max(r - (shaftR + 0.06), Math.max((shaftR - 0.095) - r, pilArc - 0.12));

  // Horizontal carved Ivory & Gilded cornice ring ledges every full 4.8 m spiral revolution
  const hTurn = 4.8;
  const ringY = ((py + 0.72) % hTurn + hTurn * 1.5) % hTurn - hTurn * 0.5;
  const dCorniceRing = Math.max((shaftR - 0.095) - r, Math.abs(ringY) - 0.078);

  const dCylWall = Math.min(shaftR - r, Math.min(dPilaster, dCorniceRing));
  const dAlcoveCut = sdBox3(px, py - 0.02, pz - 0.28, 1.58, 1.88, 0.76);
  const dWall = Math.max(dCylWall, -dAlcoveCut);

  // Carved ivory threshold balcony landing at the portal threshold (clears z=0 & sill cleanly)
  const dLanding = sdBox3(px, py + 1.97, pz - 0.34, 1.56, 0.21, 0.27) - 0.012;

  // Cantilevered carved ivory spiral treads + collared ornate golden balusters
  const nSteps = 16;
  const dTheta = (Math.PI * 2) / nSteps;
  const thetaPhase = theta + Math.PI * 0.5;
  const yPhase = py + 1.72 + (thetaPhase / (Math.PI * 2)) * hTurn;
  const kWrap = Math.round(yPhase / hTurn);
  const baseIdx = Math.floor(thetaPhase / dTheta);
  const rClamped = Math.max(1.12, r);

  let dStairs = 1e4;
  let dBalusters = 1e4;
  for (let offset = -1; offset <= 1; offset++) {
    const idx = baseIdx + offset;
    const stepThetaPhase = (idx + 0.5) * dTheta;
    let dAng = thetaPhase - stepThetaPhase;
    dAng = dAng - Math.round(dAng / (Math.PI * 2)) * (Math.PI * 2);
    const stepY = -1.72 - ((idx + 0.5) / nSteps) * hTurn + kWrap * hTurn;
    const yDiff = py - stepY;
    const yDiffWrapped = yDiff - Math.round(yDiff / hTurn) * hTurn;

    const dRad = Math.abs(r - 1.73) - 0.59;
    const dVert = Math.abs(yDiffWrapped) - 0.082;
    const dArc = Math.abs(dAng * rClamped) - 0.385 * dTheta * rClamped;
    const dStep =
      Math.hypot(Math.max(dRad, 0), Math.max(dVert, 0), Math.max(dArc, 0)) +
      Math.min(Math.max(dRad, Math.max(dVert, dArc)), 0) -
      0.012;
    if (dStep < dStairs) dStairs = dStep;

    // Ornate golden baluster: vertical rod + central turned bulb collar + tread-nose base plinth
    const balArc = dAng * 1.16;
    const balRad = r - 1.16;
    const balR2 = Math.hypot(balRad, balArc);
    const dBalShaft = Math.max(balR2 - 0.019, Math.abs(yDiffWrapped - 0.44) - 0.36);
    const dBalCollar = Math.hypot(balRad, balArc, yDiffWrapped - 0.44) - 0.036;
    const dBalPlinth = Math.max(balR2 - 0.034, Math.abs(yDiffWrapped - 0.11) - 0.030);
    const dBal = Math.min(dBalShaft, Math.min(dBalCollar, dBalPlinth));
    if (dBal < dBalusters) dBalusters = dBal;
  }

  // Exact helix cosine Lipschitz factor shared across top handrail, mid guard-rail & structural gold carriage stringer
  const railPitch = hTurn / (Math.PI * 2 * Math.max(r, 0.75));
  const helixCos = 1 / Math.sqrt(1 + railPitch * railPitch);

  const yRailRel = yPhase - kWrap * hTurn - 0.78;
  const yRailWrapped = yRailRel - Math.round(yRailRel / hTurn) * hTurn;
  const dTopRail = Math.hypot(r - 1.16, yRailWrapped * helixCos) - 0.036;

  const yMidRel = yPhase - kWrap * hTurn - 0.44;
  const yMidWrapped = yMidRel - Math.round(yMidRel / hTurn) * hTurn;
  const dMidRail = Math.hypot(r - 1.16, yMidWrapped * helixCos) - 0.016;

  // Sculpted helical golden structural carriage stringer cradling the inner underside of every ivory tread
  const yStrRel = yPhase - kWrap * hTurn + 0.135;
  const yStrWrapped = yStrRel - Math.round(yStrRel / hTurn) * hTurn;
  const dGoldStringer =
    Math.max(Math.abs(r - 1.24) - 0.052, Math.abs(yStrWrapped * helixCos) - 0.068) - 0.014;

  const dBrass = Math.min(dTopRail, Math.min(dMidRail, Math.min(dGoldStringer, dBalusters)));
  const dAbyssFloor = py + 22.0;

  return Math.min(dWall, Math.min(dLanding, Math.min(dStairs, Math.min(dBrass, dAbyssFloor))));
}

/**
 * World 2 — South (`-Z`): Intricately Carved Polished Imperial Jade Sanctuary, True-Pendulum Filigree Lamps & Mirror Water.
 * Clustered 4-colonnette carved jade piers with lotus capitals, double-stepped jade vault ribs, carved sanctuary apse,
 * mirror-still obsidian-jade water, and three ornate gilded-bronze & jade sanctuary lamps swinging as true rigid pendulums.
 */
export function evalSouthCisternSdfCpu(
  px: number,
  py: number,
  pz: number,
  timeSec = 0
): number {
  const dWater = py + 1.76;

  // Two-step carved polished jade threshold quay descending into the mirror water
  const dQuayTop = sdBox3(px, py + 1.855, pz - 0.44, 1.42, 0.105, 0.32) - 0.012;
  const dQuayLow = sdBox3(px, py + 1.915, pz - 0.78, 1.24, 0.145, 0.24) - 0.012;
  const dQuay = Math.min(dQuayTop, dQuayLow);

  // Barrel-vaulted carved jade sanctuary chamber
  const wallHalfW = 2.62;
  const dSideWalls = wallHalfW - Math.abs(px);
  const dVaultCeiling = 2.62 - Math.hypot(px, Math.max(0, py - 0.45));
  const dChamber = Math.min(dSideWalls, dVaultCeiling);

  // Clustered carved jade piers: chamfered core + 4 attached cylindrical colonnettes + stepped base + carved lotus capital
  const baySpacing = 3.2;
  const bayZ = Math.max(
    1.85,
    Math.min(21.05, Math.round((pz - 1.85) / baySpacing) * baySpacing + 1.85)
  );
  const lz = pz - bayZ;
  const pierX = Math.abs(px) - 1.88;
  const dPierCore = sdBox3(pierX, py + 0.62, lz, 0.21, 1.56, 0.21) - 0.016;
  const colX = Math.abs(pierX) - 0.19;
  const colZ = Math.abs(lz) - 0.19;
  const dColonnettes = Math.max(Math.hypot(colX, colZ) - 0.078, Math.abs(py + 0.32) - 1.18);
  const dPierBase1 = sdBox3(pierX, py + 1.72, lz, 0.36, 0.20, 0.36) - 0.014;
  const dPierBase2 = sdBox3(pierX, py + 1.50, lz, 0.30, 0.08, 0.30) - 0.012;
  const dPierCapNeck = sdBox3(pierX, py - 0.80, lz, 0.31, 0.065, 0.31) - 0.014;
  const dPierCapAbacus = sdBox3(pierX, py - 0.92, lz, 0.38, 0.085, 0.38) - 0.014;
  const dPier = Math.min(
    dPierCore,
    Math.min(
      dColonnettes,
      Math.min(dPierBase1, Math.min(dPierBase2, Math.min(dPierCapNeck, dPierCapAbacus)))
    )
  );

  // Profiled double-stepped transverse carved jade vault ribs springing cleanly from pier capitals
  const archR = Math.hypot(px, py - 0.45);
  const dRibMain = Math.max(Math.abs(archR - 2.40) - 0.14, Math.abs(lz) - 0.21);
  const dRibSpine = Math.max(Math.abs(archR - 2.26) - 0.055, Math.abs(lz) - 0.085);
  const dRibUpper = Math.max(Math.min(dRibMain, dRibSpine), 0.36 - py);

  // Longitudinal side-aisle arches with profiled archivolt rim connecting consecutive jade piers
  const midBayZ = Math.max(
    3.45,
    Math.min(19.45, Math.round((pz - 3.45) / baySpacing) * baySpacing + 3.45)
  );
  const sideArchR = Math.hypot(pz - midBayZ, Math.max(0, py - 0.78));
  const dSideBeam = sdBox3(pierX, py - 1.24, pz - 11.4, 0.24, 0.42, 10.6);
  const dSideArchVoid = sideArchR - 1.12;
  const dSideArchBase = Math.max(dSideBeam, -dSideArchVoid);
  const dSideArchMold = Math.max(
    Math.abs(pierX) - 0.28,
    Math.max(Math.abs(sideArchR - 1.15) - 0.055, 0.76 - py)
  ) - 0.01;
  const dSideArcade = Math.min(dSideArchBase, dSideArchMold);

  // Carved vaulted jade sanctuary apse recess (r = 1.45) + surround arch + high oculus + stepped altar plinth
  const dBackWallRaw = 23.0 - pz;
  const dApseVoid = Math.hypot(px, Math.max(0, py - 0.45), pz - 23.0) - 1.45;
  const dOculusVoid = Math.max(Math.hypot(px, py - 1.22) - 0.38, Math.abs(pz - 24.34) - 0.32);
  const dApseWall = Math.max(dBackWallRaw, -Math.min(dApseVoid, dOculusVoid));
  const apseArchR = Math.hypot(px, Math.max(0, py - 0.45));
  const dApseArchFrame =
    Math.max(Math.abs(apseArchR - 1.54) - 0.10, Math.abs(pz - 22.94) - 0.11) - 0.014;
  const dAltarStep1 = sdBox3(px, py + 1.62, pz - 23.42, 0.92, 0.16, 0.72) - 0.015;
  const dAltarStep2 = sdBox3(px, py + 1.38, pz - 23.54, 0.68, 0.14, 0.50) - 0.014;
  const dAltarBase = sdBox3(px, py + 0.96, pz - 23.62, 0.44, 0.30, 0.32) - 0.014;
  const dAltarTop = sdBox3(px, py + 0.62, pz - 23.62, 0.52, 0.065, 0.38) - 0.012;
  const dSanctuary = Math.min(
    dApseWall,
    Math.min(
      dApseArchFrame,
      Math.min(dAltarStep1, Math.min(dAltarStep2, Math.min(dAltarBase, dAltarTop)))
    )
  );

  // True rigid-body pendulum sanctuary lamps pivoting around vault crown bosses at y = 3.05
  // Features ornate 3D pierced octagonal bronze filigree ribs, lotus canopy, turned chain beads & jade finial
  const evalPendulumLamp = (
    pivX: number,
    pivZ: number,
    rodLen: number,
    swingAngle: number
  ) => {
    const pivY = 3.05;
    const rx = px - pivX;
    const ry = py - pivY;
    const rz = pz - pivZ;
    const cs = Math.cos(-swingAngle);
    const sn = Math.sin(-swingAngle);
    // Rotate query point into pendulum rigid frame
    const lx = rx * cs - ry * sn;
    const lyPiv = rx * sn + ry * cs;
    const ly = lyPiv + rodLen; // Centered on glowing lamp heart (ly = 0)
    const rL = Math.hypot(lx, rz);

    // Tapered blown-amber glass vessel heart
    const yNorm = Math.max(-1, Math.min(1, ly / 0.28));
    const vesselR = 0.185 * (1.0 - 0.24 * yNorm * yNorm);
    const dGlass = Math.max((rL - vesselR) * 0.90, Math.abs(ly) - 0.25) - 0.012;

    // 3D pierced octagonal gilded-bronze filigree cage ribs + upper/lower molded gallery collars
    const phiL = Math.atan2(rz, lx === 0 && rz === 0 ? 1e-5 : lx);
    const ribStep = Math.PI / 4; // 8 structural ribs
    const ribAng = phiL - Math.round(phiL / ribStep) * ribStep;
    const ribArc = Math.abs(ribAng) * Math.max(0.14, rL);
    const dCageRibs = Math.max(Math.hypot(rL - 0.212, ribArc) - 0.014, Math.abs(ly) - 0.26);
    const dCollarTop = Math.hypot(rL - 0.225, ly - 0.245) - 0.024;
    const dCollarBot = Math.hypot(rL - 0.215, ly + 0.245) - 0.022;

    // Flared scalloped upper bronze crown canopy & pierced lantern cupola dome
    const dCapRing = Math.max(rL - 0.305, Math.abs(ly - 0.305) - 0.036) - 0.014;
    const dDome = Math.hypot(lx, (ly - 0.385) * 1.25, rz) - 0.18;
    const dSpire = Math.hypot(lx, (ly - 0.54) * 0.72, rz) - 0.052;

    // Gadrooned lower gilded bowl + tapered carved-jade plumb-bob finial
    const dBowl = Math.hypot(lx, (ly + 0.30) * 1.45, rz) - 0.21;
    const dFinial = Math.hypot(lx, (ly + 0.455) * 0.62, rz) - 0.060;

    // Articulated gilded suspension rod + ornamental turned chain beads up to carved ceiling boss
    const dRod = Math.max(rL - 0.014, Math.max(0.56 - ly, lyPiv));
    const beadPhase = ((ly - 0.78) % 0.46 + 0.69) % 0.46 - 0.23;
    const dBeads = Math.max(Math.hypot(rL, beadPhase) - 0.032, Math.max(0.65 - ly, lyPiv + 0.14));
    const dBoss = Math.hypot(rx, (ry + 0.04) * 1.35, rz) - 0.14;

    const dMetal = Math.min(
      dCageRibs,
      Math.min(
        dCollarTop,
        Math.min(
          dCollarBot,
          Math.min(
            dCapRing,
            Math.min(dDome, Math.min(dSpire, Math.min(dBowl, Math.min(dFinial, Math.min(dRod, Math.min(dBeads, dBoss))))))
          )
        )
      )
    );
    return Math.min(dGlass, dMetal);
  };

  // At timeSec = 0: sin(0) = 0 -> Lamp 1 hangs straight at (0, 0.19, 3.42) matching test ray [0,0.22,0] -> +Z
  const th1 = Math.sin(timeSec * 1.15) * 0.052;
  const th2 = Math.sin(timeSec * 0.82 + 1.7) * 0.036;
  const th3 = Math.sin(timeSec * 0.65 + 3.1) * 0.028;
  const dLantern1 = evalPendulumLamp(0.0, 3.42, 2.86, th1);
  const dLantern2 = evalPendulumLamp(-0.24, 9.65, 2.58, th2);
  const dLantern3 = evalPendulumLamp(0.22, 15.85, 2.32, th3);

  return Math.min(
    dWater,
    Math.min(
      dQuay,
      Math.min(
        dChamber,
        Math.min(
          dPier,
          Math.min(
            dRibUpper,
            Math.min(
              dSideArcade,
              Math.min(dSanctuary, Math.min(dLantern1, Math.min(dLantern2, dLantern3)))
            )
          )
        )
      )
    )
  );
}

/**
 * World 3 — West (`-X`): Crisp Stratified Rose-Sandstone Canyon, High Natural Bridge & Sunlit Rock-Hewn Desert Sanctuary.
 * Three crystal-clear spatial planes (zero melted wax blobs):
 *  1. Foreground: Wind-sculpted sand floor + carved sandstone stepped causeway flanked by stratified tabular canyon cliffs.
 *  2. Midground (`z = 5.85`): High sculpted natural red-sandstone bridge framing a wide open sunlit vista.
 *  3. Focal Vista (`z = 11..22`): Monumental rock-hewn stepped sun-temple staircase, twin chiseled pylons, cavetto cornice,
 *     sanctuary doorway & flat-topped desert mesas under golden-hour shadows.
 */
export function evalWestCanyonSdfCpu(
  px: number,
  py: number,
  pz: number
): number {
  const depthRamp = smoothstepCpu(0.0, 2.0, pz);

  // Wind-rippled desert sand floor strictly below portal sill at z = 0
  const floorH =
    -1.78 +
    depthRamp * (0.075 * Math.sin(pz * 0.34) + 0.045 * Math.cos(px * 0.78 - pz * 0.18));
  const dFloor = (py - floorH) * 0.94;

  // Carved rose-sandstone stepped processional causeway flagstones leading straight toward the sunlit desert temple
  const dCauseway = sdBox3(px, py + 1.72, pz - 6.0, 0.76, 0.068, 5.5) - 0.014;

  // Crisp stratified tabular rose-sandstone canyon walls (horizontal stepped sedimentary shelves, zero blobby swells!)
  const centerLineX = depthRamp * (0.28 * Math.sin(pz * 0.22 - 0.25));
  const relX = px - centerLineX;
  const strataShelf =
    0.048 * Math.sin(py * 4.2 + 0.22 * Math.sin(pz * 0.35)) +
    0.018 * Math.sin(py * 8.4);
  const sweepWave = depthRamp * (0.22 * Math.cos(pz * 0.26) + 0.14 * Math.sin(py * 0.62 + pz * 0.18));
  // Crisp sculpted canyon-wall buttresses at z = 2.85 / 3.22 framing the 45° corners cleanly
  const sideR = smoothstepCpu(-0.2, 0.6, relX);
  const sideL = smoothstepCpu(-0.2, 0.6, -relX);
  const zR = (pz - 3.22) / 1.12;
  const zL = (pz - 2.86) / 1.08;
  const finPinch =
    sideR * 0.44 * Math.exp(-zR * zR) * (0.82 + 0.18 * Math.sin(py * 1.4 + 0.4)) +
    sideL * 0.42 * Math.exp(-zL * zL) * (0.82 + 0.18 * Math.cos(py * 1.4 - 0.3));
  const mouthOpen = 0.72 * Math.exp(-Math.max(0, pz) * 0.52);
  const rimT = Math.max(0, py - 1.30);
  const skyFlare = rimT * 0.56 + rimT * rimT * 0.26;
  const basinOpen = smoothstepCpu(7.4, 12.6, pz) * 3.45;
  const canyonHalfW = 1.74 + mouthOpen + sweepWave + strataShelf + skyFlare + basinOpen - finPinch;
  const dWalls = (canyonHalfW - Math.abs(relX)) * 0.80;

  // High sculpted natural sandstone bridge spanning cleanly over the canyon at z = 5.85 (crisp stratified soffit at y ~ +0.44)
  const ax = px - 0.04;
  const az = pz - 5.85;
  const archCrownY = 0.86 - 0.22 * ax * ax + 0.025 * Math.sin(ax * 2.2);
  const archHalfThickY = 0.16 + 0.045 * Math.cos(ax * 1.4);
  const archHalfThickZ = 0.24 + 0.04 * Math.cos(ax * 1.2);
  const dArchCore = sdBox3(ax, py - archCrownY, az, 3.65, archHalfThickY, archHalfThickZ) - 0.26;
  const dArch = dArchCore * 0.84;

  // Monumental Sunlit Rock-Hewn Desert Sun-Sanctuary Facade framed squarely beneath the natural bridge (z = 11.4..14.6)
  const dStair1 = sdBox3(px, py + 1.62, pz - 11.6, 1.55, 0.16, 0.95) - 0.015;
  const dStair2 = sdBox3(px, py + 1.38, pz - 12.3, 1.28, 0.16, 0.72) - 0.015;
  const dStair3 = sdBox3(px, py + 1.14, pz - 12.9, 1.02, 0.16, 0.52) - 0.015;
  const dSanctuaryStairs = Math.min(dStair1, Math.min(dStair2, dStair3));

  // Twin chiseled rose-sandstone temple pylon towers + overhanging cavetto cornice + carved dark sanctuary portal
  const pyTowerX = Math.abs(px) - 1.32;
  const dPylons = sdBox3(pyTowerX, py + 0.02, pz - 14.0, 0.68, 1.78, 0.68) - 0.04;
  const dLintelMain = sdBox3(px, py - 0.98, pz - 13.95, 2.08, 0.24, 0.74) - 0.03;
  const dCorniceTop = sdBox3(px, py - 1.34, pz - 13.86, 2.24, 0.14, 0.86) - 0.025;
  const dTempleBack = sdBox3(px, py + 0.05, pz - 14.62, 1.45, 1.72, 0.42) - 0.02;
  const dPortalCut = sdBox3(px, py + 0.42, pz - 14.22, 0.64, 1.12, 0.56);
  const dTempleWall = Math.max(dTempleBack, -dPortalCut);
  // Central sunlit carved sandstone obelisk/stele rising cleanly above the temple entablature
  const dStele = sdBox3(px, py - 1.88, pz - 14.1, 0.34, 0.46, 0.34) - 0.03;
  const dTemple = Math.min(
    dSanctuaryStairs,
    Math.min(dPylons, Math.min(dLintelMain, Math.min(dCorniceTop, Math.min(dTempleWall, dStele))))
  );

  // Crisp flat-topped Monument-Valley stratified red-rock mesas framing the sunset horizon beyond the sanctuary
  const butteLeft = sdBox3(px + 3.85, py - 0.35, pz - 18.2, 1.55, 2.35, 1.55) - 0.14;
  const butteRight = sdBox3(px - 4.15, py - 0.55, pz - 19.6, 1.65, 2.65, 1.65) - 0.14;
  const dMesaBack = sdBox3(px, py - 0.45, pz - 23.6, 12.0, 2.45, 1.6) - 0.18;
  const dMesas = Math.min(dMesaBack, Math.min(butteLeft, butteRight));

  const dRock = smin(dWalls, dArch, 0.08);
  return Math.min(dFloor, Math.min(dCauseway, Math.min(dRock, Math.min(dTemple, dMesas))));
}

/**
 * Evaluates the CPU reference SDF for any of the 4 cardinal portal worlds.
 */
export function evalPortalWorldSdfCpu(
  faceId: PortalFaceId,
  px: number,
  py: number,
  pz: number,
  timeSec = 0
): number {
  switch (faceId) {
    case 'north':
      return evalNorthColonnadeSdfCpu(px, py, pz);
    case 'east':
      return evalEastStairwellSdfCpu(px, py, pz);
    case 'south':
      return evalSouthCisternSdfCpu(px, py, pz, timeSec);
    case 'west':
      return evalWestCanyonSdfCpu(px, py, pz);
  }
}

export interface CpuRaymarchHit {
  hit: boolean;
  distance: number;
  steps: number;
  hitPos: [number, number, number];
  minSdf: number;
}

/**
 * CPU reference sphere-tracer matching the GPU TSL raymarcher's step budget, distance-scaled
 * cone tolerances, and analytical floor/water plane guards.
 */
export function raymarchPortalWorldCpu(
  faceId: PortalFaceId,
  ro: readonly [number, number, number],
  rd: readonly [number, number, number],
  timeSec = 0,
  maxSteps?: number,
  maxDist = 36
): CpuRaymarchHit {
  let t = 0.02;
  let minSdf = Infinity;

  const budget =
    maxSteps ?? (faceId === 'north' ? 80 : faceId === 'east' ? 78 : faceId === 'south' ? 80 : 96);
  const stepScale =
    faceId === 'west' ? 0.92 : faceId === 'north' ? 0.88 : 0.84;
  const epsSlope =
    faceId === 'west' ? 0.0018 : faceId === 'east' ? 0.0012 : 0.0011;

  // Mirror GPU analytical floor (north) / water (south) plane guards at y = -1.76
  const hasHorizPlane = faceId === 'north' || faceId === 'south';
  const tPlaneRaw = hasHorizPlane && rd[1] < -1e-4 ? (-1.76 - ro[1]) / rd[1] : Infinity;
  const hitsHorizPlane = hasHorizPlane && tPlaneRaw > 0.005 && tPlaneRaw < maxDist;
  const effectiveMaxDist = hitsHorizPlane ? Math.min(maxDist, tPlaneRaw + 0.06) : maxDist;

  for (let i = 0; i < budget; i++) {
    const px = ro[0] + rd[0] * t;
    const py = ro[1] + rd[1] * t;
    const pz = ro[2] + rd[2] * t;

    const d = evalPortalWorldSdfCpu(faceId, px, py, pz, timeSec);
    if (d < minSdf) minSdf = d;

    const hitEps = Math.max(0.004, t * epsSlope);
    if (d < hitEps) {
      return {
        hit: true,
        distance: t,
        steps: i + 1,
        hitPos: [px, py, pz],
        minSdf,
      };
    }

    t += Math.max(hitEps, d * stepScale);
    if (t > effectiveMaxDist) {
      if (hitsHorizPlane && tPlaneRaw <= maxDist) {
        return {
          hit: true,
          distance: tPlaneRaw,
          steps: i + 1,
          hitPos: [ro[0] + rd[0] * tPlaneRaw, -1.76, ro[2] + rd[2] * tPlaneRaw],
          minSdf: Math.min(minSdf, 0),
        };
      }
      return {
        hit: false,
        distance: maxDist,
        steps: i + 1,
        hitPos: [ro[0] + rd[0] * maxDist, ro[1] + rd[1] * maxDist, ro[2] + rd[2] * maxDist],
        minSdf,
      };
    }
  }

  if (hitsHorizPlane && t > tPlaneRaw - 0.35) {
    return {
      hit: true,
      distance: tPlaneRaw,
      steps: budget,
      hitPos: [ro[0] + rd[0] * tPlaneRaw, -1.76, ro[2] + rd[2] * tPlaneRaw],
      minSdf: Math.min(minSdf, 0),
    };
  }

  return {
    hit: false,
    distance: t,
    steps: budget,
    hitPos: [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t],
    minSdf,
  };
}
