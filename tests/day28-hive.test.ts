import { describe, expect, it } from 'vitest';
import {
  CELL_INRADIUS,
  HEX_RADIUS,
  MagneticDipoleLattice,
  NEEDLE_PIVOT_Y,
  WALL_HALF_THICKNESS,
  buildHexLatticeLayout,
  wrapAngle,
} from '../src/days/28-hive/magneticLattice';
import {
  BEZEL_INNER_CIRCUM_R,
  HONEYCOMB_WALL_TOP_Y,
  NEEDLE_HALF_LENGTH,
  NEEDLE_HUB_OUTER_R,
  PIVOT_PIN_TOP_Y,
  buildBezelBoltGeometry,
  buildBrassInnerTrimGeometry,
  buildBronzeBezelGeometry,
  buildHoneycombMatrixGeometry,
  buildLimestoneSlabGeometry,
  buildLodestoneStylusGeometries,
  buildNeedleHalfGeometry,
  buildNeedleHubGeometry,
  buildPivotJewelGeometry,
  buildPivotPinGeometry,
  buildUndersideMedallionGeometry,
  computeSignedVolume,
} from '../src/days/28-hive/hiveGeometry';
import { createHiveMaterials } from '../src/days/28-hive/hiveMaterials';

describe('Day 28 - Hive: Coupled 91-Cell Magnetic Dipole Honeycomb Lattice', () => {
  const layout = buildHexLatticeLayout(HEX_RADIUS);

  it('1. Lattice Geometry, Clearances, Outward CCW Winding & TSL Material Construction', () => {
    // Radius-5 axial hex grid contains exactly 1 + 3*5*6 = 91 cells (6-fold symmetry)
    expect(layout.cellCount).toBe(91);

    // Every needle half-length must maintain >= 10% radial clearance inside the brass cell walls
    const innerCellInradius = CELL_INRADIUS - WALL_HALF_THICKNESS;
    expect(NEEDLE_HALF_LENGTH).toBeLessThan(innerCellInradius * 0.90);
    expect(innerCellInradius - NEEDLE_HALF_LENGTH).toBeGreaterThan(0.011);

    // Entire 91-cell honeycomb must sit cleanly inside the dark-bronze bezel perimeter
    const bezelInnerInradius = BEZEL_INNER_CIRCUM_R * (Math.sqrt(3) * 0.5);
    expect(layout.maxFlatExtent + WALL_HALF_THICKNESS).toBeLessThan(bezelInnerInradius - 0.04);

    // Verify exact neighbor reciprocity across all 91 cells
    let interiorCount = 0;
    for (const c of layout.cells) {
      let deg = 0;
      for (let d = 0; d < 6; d++) {
        const nbId = c.neighborByDir[d];
        if (nbId >= 0) {
          deg++;
          const opp = (d + 3) % 6;
          expect(layout.cells[nbId].neighborByDir[opp]).toBe(c.id);
        }
      }
      expect(deg).toBeGreaterThanOrEqual(3);
      expect(deg).toBeLessThanOrEqual(6);
      if (deg === 6) interiorCount++;
    }
    // R=5 has R=4 interior = 61 cells with 6 neighbors
    expect(interiorCount).toBe(61);

    // Every watertight closed solid geometry must have strictly positive signed volume (outward CCW)
    const limestoneGeo = buildLimestoneSlabGeometry();
    const bezelGeo = buildBronzeBezelGeometry();
    const trimGeo = buildBrassInnerTrimGeometry();
    const boltGeo = buildBezelBoltGeometry();
    const honeycombGeo = buildHoneycombMatrixGeometry(layout);
    const pivotGeo = buildPivotPinGeometry();
    const hubGeo = buildNeedleHubGeometry();
    const jewelGeo = buildPivotJewelGeometry();
    const northGeo = buildNeedleHalfGeometry(1);
    const southGeo = buildNeedleHalfGeometry(-1);
    const underside = buildUndersideMedallionGeometry();
    const stylus = buildLodestoneStylusGeometries();

    expect(computeSignedVolume(limestoneGeo)).toBeGreaterThan(0.5);
    expect(computeSignedVolume(bezelGeo)).toBeGreaterThan(0.05);
    expect(computeSignedVolume(trimGeo)).toBeGreaterThan(0.005);
    expect(computeSignedVolume(boltGeo)).toBeGreaterThan(0.00005);
    expect(computeSignedVolume(honeycombGeo)).toBeGreaterThan(0.05);
    expect(computeSignedVolume(pivotGeo)).toBeGreaterThan(0.00001);
    expect(computeSignedVolume(hubGeo)).toBeGreaterThan(0.00001);
    expect(computeSignedVolume(jewelGeo)).toBeGreaterThan(0.000001);
    expect(computeSignedVolume(northGeo)).toBeGreaterThan(0.00001);
    expect(computeSignedVolume(southGeo)).toBeGreaterThan(0.00001);
    expect(computeSignedVolume(underside.bronzePlate)).toBeGreaterThan(0.005);
    expect(computeSignedVolume(underside.brassRing)).toBeGreaterThan(0.001);
    expect(computeSignedVolume(stylus.lodestoneTip)).toBeGreaterThan(0.0001);
    expect(computeSignedVolume(stylus.polarityBand)).toBeGreaterThan(0.00005);
    expect(computeSignedVolume(stylus.brassBody)).toBeGreaterThan(0.0005);
    expect(computeSignedVolume(stylus.darkGrip)).toBeGreaterThan(0.0005);
    expect(computeSignedVolume(stylus.brassPommel)).toBeGreaterThan(0.0001);

    // North & South needle halves must have identical mirrored volume
    expect(computeSignedVolume(northGeo)).toBeCloseTo(computeSignedVolume(southGeo), 8);

    // Verify vertical pivot seating & wall-top clearance (including worst-case +-0.11 rad nutation)
    pivotGeo.computeBoundingBox();
    hubGeo.computeBoundingBox();
    jewelGeo.computeBoundingBox();
    northGeo.computeBoundingBox();
    const pivotBox = pivotGeo.boundingBox!;
    const hubBox = hubGeo.boundingBox!;
    const jewelBox = jewelGeo.boundingBox!;
    const northBox = northGeo.boundingBox!;

    // Stationary spindle terminates cleanly inside the underside of the needle hub (zero upper-cap clip)
    expect(pivotBox.max.y).toBeLessThanOrEqual(PIVOT_PIN_TOP_Y + 1e-5);
    expect(pivotBox.max.y).toBeLessThan(NEEDLE_PIVOT_Y);
    expect(pivotBox.max.y).toBeGreaterThan(NEEDLE_PIVOT_Y + hubBox.min.y);
    expect(pivotBox.max.y).toBeLessThan(NEEDLE_PIVOT_Y + hubBox.min.y + 0.005);

    // Needle, collet hub, and ruby jewel stay strictly below HONEYCOMB_WALL_TOP_Y even at max nutation
    const maxWobbleTilt = Math.sin(0.11 * Math.SQRT2);
    expect(NEEDLE_PIVOT_Y + hubBox.max.y + hubBox.max.x * maxWobbleTilt).toBeLessThan(HONEYCOMB_WALL_TOP_Y);
    expect(NEEDLE_PIVOT_Y + jewelBox.max.y + jewelBox.max.x * maxWobbleTilt).toBeLessThan(HONEYCOMB_WALL_TOP_Y);
    expect(NEEDLE_PIVOT_Y + northBox.max.y + NEEDLE_HALF_LENGTH * Math.sin(0.11)).toBeLessThan(HONEYCOMB_WALL_TOP_Y);

    limestoneGeo.dispose();
    bezelGeo.dispose();
    trimGeo.dispose();
    boltGeo.dispose();
    honeycombGeo.dispose();
    pivotGeo.dispose();
    hubGeo.dispose();
    jewelGeo.dispose();
    northGeo.dispose();
    southGeo.dispose();
    underside.bronzePlate.dispose();
    underside.brassRing.dispose();
    stylus.dispose();

    // TSL mineral/metal materials construct & dispose cleanly
    const mats = createHiveMaterials();
    expect(mats.limestone.colorNode).toBeDefined();
    expect(mats.limestone.normalNode).toBeDefined();
    expect(mats.darkBronze.colorNode).toBeDefined();
    expect(mats.satinBrass.colorNode).toBeDefined();
    expect(mats.pivotJewel.colorNode).toBeDefined();
    expect(mats.pivotJewel.roughnessNode).toBeDefined();
    expect(mats.needleNorthCinnabar.colorNode).toBeDefined();
    expect(mats.needleSouthPrussian.colorNode).toBeDefined();
    expect(mats.lodestone.colorNode).toBeDefined();
    expect(mats.polarityBand.colorNode).toBeDefined();
    expect(mats.darkGrip.colorNode).toBeDefined();
    mats.dispose();
  });

  it('2. Emergent Dipole-Dipole Coupling: local perturbation propagates spin waves to distant cells', () => {
    const sim = new MagneticDipoleLattice(layout, 202628);
    sim.stylus.active = false;

    // Settle completely into twin-vortex flux closure first
    for (let f = 0; f < 180; f++) {
      sim.step(1 / 60);
    }
    const baseTelem = sim.getTelemetry();
    // Twin-vortex flux closure exhibits non-trivial local coherence & low net ferromagnetic moment
    expect(baseTelem.vortexCount).toBeGreaterThanOrEqual(1);
    expect(baseTelem.settledCount).toBeGreaterThan(75);
    expect(baseTelem.dipoleEnergy).toBeLessThan(-50);

    // Snapshot distant right-flank needle angles before perturbing ONLY the far-left cell
    const farLeft = sim.findNearestCell(-1.05, 0.0, 0.3);
    const farRight = sim.findNearestCell(1.05, 0.0, 0.3);
    expect(farLeft).toBeGreaterThanOrEqual(0);
    expect(farRight).toBeGreaterThanOrEqual(0);

    const beforeMidAngles = new Float32Array(sim.angles);
    // Perturb ONLY the single far-left needle (zero external stylus, zero shock pulse)
    sim.angles[farLeft] += Math.PI * 0.85;
    sim.omegas[farLeft] = 18.0;
    sim.locked[farLeft] = 0;

    let maxMidCellMotion = 0;
    for (let f = 0; f < 60; f++) {
      sim.step(1 / 60);
      for (let i = 0; i < sim.count; i++) {
        if (i === farLeft) continue;
        const c = layout.cells[i];
        if (Math.hypot(c.x - layout.cells[farLeft].x, c.z - layout.cells[farLeft].z) > 0.35) {
          const delta = Math.abs(sim.angles[i] - beforeMidAngles[i]);
          if (delta > maxMidCellMotion) maxMidCellMotion = delta;
        }
      }
    }
    // Pure dipole-dipole coupling must cascade measurable motion to non-adjacent cells (> 0.35 units away)
    expect(maxMidCellMotion).toBeGreaterThan(0.05);
  });

  it('3. Stylus Polarity, Thermal Self-Organization & Coulomb Static-Friction Settling', () => {
    const sim = new MagneticDipoleLattice(layout, 202628);

    // A. Thermal agitation scatters all needles; real dipole coupling lowers energy & self-organizes
    sim.stylus.active = false;
    sim.triggerThermalScatter(1.0);
    for (let f = 0; f < 6; f++) sim.step(1 / 60);
    const hotTelem = sim.getTelemetry();
    expect(hotTelem.meanSpeed).toBeGreaterThan(3.5);

    // Step 4.5 s to verify passive relaxation lowers dipole energy dramatically,
    // increases emergent local neighbor coherence, and cools angular speed
    for (let f = 0; f < 270; f++) {
      sim.step(1 / 60);
    }
    const coolTelem = sim.getTelemetry();
    expect(coolTelem.dipoleEnergy).toBeLessThan(hotTelem.dipoleEnergy - 45);
    expect(coolTelem.localCoherence).toBeGreaterThan(hotTelem.localCoherence + 0.25);
    expect(coolTelem.meanSpeed).toBeLessThan(0.20);
    expect(coolTelem.settledCount).toBeGreaterThanOrEqual(45);

    // B. External stylus attracts North (Cinnabar) tips toward wand when polarity = +1
    //    and flips cleanly away when polarity = -1
    const probeCell = sim.findNearestCell(0.0, 0.0, 0.2);
    expect(probeCell).toBeGreaterThanOrEqual(0);

    sim.stylus.active = true;
    sim.stylus.x = 0.25;
    sim.stylus.z = 0.0;
    sim.stylus.height = 0.14;
    sim.stylus.strength = 2.8;
    sim.stylus.polarity = 1;
    sim.stylus.vx = 0;
    sim.stylus.vz = 0;

    for (let f = 0; f < 90; f++) sim.step(1 / 60);
    // Needle at origin should point roughly toward +X (cos(theta) > 0.65)
    expect(Math.cos(sim.angles[probeCell])).toBeGreaterThan(0.65);

    // Flip polarity -> needle at origin should reverse toward -X (cos(theta) < -0.65)
    expect(sim.flipStylusPolarity()).toBe(-1);
    for (let f = 0; f < 120; f++) sim.step(1 / 60);
    expect(Math.cos(sim.angles[probeCell])).toBeLessThan(-0.65);
  });

  it('4. Hover-Only Stylus Sweep launches multi-ring spin waves (|z| > 0.38) and settles cleanly', () => {
    const sim = new MagneticDipoleLattice(layout, 202628);
    sim.stylus.active = false;

    // Settle completely into static twin-vortex equilibrium within 180 steps
    for (let f = 0; f < 180; f++) {
      sim.step(1 / 60);
    }
    expect(sim.getTelemetry().settledCount).toBeGreaterThan(75);

    const beforeAngles = new Float32Array(sim.angles);

    // Sweep hovering stylus (no click/drag) across z = 0 using tuned hover elevation, strength & velocity feed
    const dt = 1 / 60;
    const sweepFrames = 36;
    const xStart = -0.75;
    const xEnd = 0.75;
    const sweepSpeedX = (xEnd - xStart) / (sweepFrames * dt);

    sim.stylus.active = true;
    sim.stylus.polarity = 1;
    sim.stylus.height = 0.185 - NEEDLE_PIVOT_Y;
    sim.stylus.strength = 1.55;
    sim.stylus.z = 0;
    sim.stylus.vx = sweepSpeedX * 1.05;
    sim.stylus.vz = 0;

    let maxDistantRingDeflection = 0;
    let peakNutation = 0;

    for (let f = 0; f < sweepFrames; f++) {
      const t = f / Math.max(1, sweepFrames - 1);
      sim.stylus.x = xStart + (xEnd - xStart) * t;
      sim.step(dt);

      for (let i = 0; i < sim.count; i++) {
        const wob = Math.max(Math.abs(sim.wobblePitch[i]), Math.abs(sim.wobbleRoll[i]));
        if (wob > peakNutation) peakNutation = wob;
        if (Math.abs(layout.cells[i].z) > 0.38) {
          const delta = Math.abs(wrapAngle(sim.angles[i] - beforeAngles[i]));
          if (delta > maxDistantRingDeflection) maxDistantRingDeflection = delta;
        }
      }
    }

    // Return stylus to idle park (matching main.ts) and let multi-ring spin waves relax to static equilibrium
    sim.stylus.x = 0.78;
    sim.stylus.z = -0.68;
    sim.stylus.height = 0.21 - NEEDLE_PIVOT_Y;
    sim.stylus.strength = 0.34;
    sim.stylus.vx = 0;
    sim.stylus.vz = 0;

    for (let f = 0; f < 300; f++) {
      sim.step(dt);
      if (f < 25) {
        for (let i = 0; i < sim.count; i++) {
          if (Math.abs(layout.cells[i].z) > 0.38) {
            const delta = Math.abs(wrapAngle(sim.angles[i] - beforeAngles[i]));
            if (delta > maxDistantRingDeflection) maxDistantRingDeflection = delta;
          }
        }
      }
    }

    const postTelem = sim.getTelemetry();
    expect(maxDistantRingDeflection).toBeGreaterThan(0.22);
    expect(peakNutation).toBeGreaterThan(0.004);
    expect(peakNutation).toBeLessThanOrEqual(0.11 + 1e-6);
    expect(postTelem.settledCount).toBeGreaterThan(75);
    expect(postTelem.meanSpeed).toBeLessThan(0.05);
  });

  it('5. Jeweler-Loupe Manufacturing Invariants: needle tang stays inside brass hub, zero lathe seam normals, uniform notch walls', () => {
    // A. Needle tang vertices inside |x| <= 0.0155 stay strictly inside brass collet barrel radius (zero side clipping!)
    for (const side of [1, -1] as const) {
      const geo = buildNeedleHalfGeometry(side);
      const pos = geo.attributes.position;
      let checkedRootVerts = 0;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        if (Math.abs(x) <= 0.0165) {
          checkedRootVerts++;
          const rXZ = Math.hypot(x, z);
          expect(rXZ, `side=${side} root vertex inside hub barrel`).toBeLessThan(NEEDLE_HUB_OUTER_R - 0.002);
        }
        // No vertex on exact x = 0 plane (zero coplanar red/blue z-fighting)
        expect(Math.abs(x)).toBeGreaterThanOrEqual(0.0003);
      }
      expect(checkedRootVerts).toBeGreaterThan(8);
      geo.dispose();
    }

    // B. Exact phi = 0 / 2*PI normal continuity across all machined lathe geometries (zero vertical seam line)
    const assertWeldedLatheNormals = (label: string, geo: ReturnType<typeof buildPivotPinGeometry>) => {
      const pos = geo.attributes.position;
      const norm = geo.attributes.normal;
      // Group vertices lying on the phi=0 seam (|x| < 1e-6, z > 1e-5) by (y, z, face-side) and confirm
      // exact duplicate seam vertices (phi=0 and phi=2*PI) share bit-identical normals
      const buckets = new Map<string, Array<[number, number, number]>>();
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        if (Math.abs(x) < 1e-6 && z > 1e-5) {
          const ny = norm.getY(i);
          const key = `${Math.round(y * 1e5)},${Math.round(z * 1e5)},${Math.round(ny * 100)}`;
          const arr = buckets.get(key) ?? [];
          arr.push([norm.getX(i), ny, norm.getZ(i)]);
          buckets.set(key, arr);
        }
      }
      expect(buckets.size, `${label} seam rings found`).toBeGreaterThan(0);
      for (const [key, list] of buckets.entries()) {
        expect(list.length, `${label} seam pair at ${key}`).toBeGreaterThanOrEqual(2);
        const [nx0, ny0, nz0] = list[0];
        for (let k = 1; k < list.length; k++) {
          expect(Math.hypot(list[k][0] - nx0, list[k][1] - ny0, list[k][2] - nz0)).toBeLessThan(1e-5);
        }
      }
      geo.dispose();
    };

    assertWeldedLatheNormals('PivotPin', buildPivotPinGeometry());
    assertWeldedLatheNormals('NeedleHub', buildNeedleHubGeometry());
    assertWeldedLatheNormals('PivotJewel', buildPivotJewelGeometry());
    const stylus = buildLodestoneStylusGeometries();
    assertWeldedLatheNormals('StylusBrass', stylus.brassBody);
    stylus.dispose();

    // C. Uniform 2 * WALL_HALF_THICKNESS exterior honeycomb walls across concave perimeter notches
    //    Check a known outer-ring cell with both exterior and interior adjacent edges (q = 5, r = -1)
    const honeycombGeo = buildHoneycombMatrixGeometry(layout);
    const hPos = honeycombGeo.attributes.position;
    const targetCell = layout.cells.find((c) => c.q === 5 && c.r === -1)!;
    expect(targetCell).toBeDefined();
    // Edge d = 5 (+X outward normal (1, 0)) is exterior; its adjacent edge d = 0 (60°) is exterior or interior?
    // Find any exterior edge of targetCell that meets an interior edge at one endpoint (concave notch!)
    let notchEdgeChecked = false;
    for (let d = 0; d < 6; d++) {
      if (targetCell.neighborByDir[d] >= 0) continue;
      const adjAInt = targetCell.neighborByDir[(d + 1) % 6] >= 0;
      const adjBInt = targetCell.neighborByDir[(d + 5) % 6] >= 0;
      if (!adjAInt && !adjBInt) continue;
      const outAng = (d + 1) * (Math.PI / 3); // edge d outward normal angle: d=0 -> 60°, d=5 -> 360°=0°
      const nx = Math.cos(outAng);
      const nz = Math.sin(outAng);
      // Measure perpendicular distance along (nx, nz) from cell center to all exterior-wall vertices at y = HONEYCOMB_BEVEL_Y
      let maxOutProj = -Infinity;
      let minOutProj = Infinity;
      for (let i = 0; i < hPos.count; i++) {
        const y = hPos.getY(i);
        if (Math.abs(y - 0.088) > 1e-4) continue;
        const dx = hPos.getX(i) - targetCell.x;
        const dz = hPos.getZ(i) - targetCell.z;
        const rad = Math.hypot(dx, dz);
        if (rad > layout.cellCircumradius * 1.25) continue;
        const proj = dx * nx + dz * nz;
        if (proj > CELL_INRADIUS + WALL_HALF_THICKNESS * 0.5) {
          if (proj > maxOutProj) maxOutProj = proj;
          if (proj < minOutProj) minOutProj = proj;
        }
      }
      expect(maxOutProj).toBeCloseTo(CELL_INRADIUS + WALL_HALF_THICKNESS, 4);
      expect(minOutProj).toBeCloseTo(CELL_INRADIUS + WALL_HALF_THICKNESS, 4);
      notchEdgeChecked = true;
    }
    expect(notchEdgeChecked).toBe(true);
    honeycombGeo.dispose();
  });
});
