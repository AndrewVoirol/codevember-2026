import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  atan,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  floor,
  hash,
  instanceIndex,
  instancedArray,
  length,
  max,
  mix,
  mod,
  normalize,
  select,
  sin,
  smoothstep,
  sqrt,
  uint,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { MINERAL_PALETTE } from '../../core/palette';
import { valueNoise3DTsl } from '../../core/tslMaterials';
import {
  BEAKER_INNER_FLOOR_Y,
  DISSOLVE_PIGMENT_CYCLE,
  MAX_ACTIVE_CUBES,
  MAX_CRUMB_EMITTERS,
  WATER_RADIUS,
  WATER_REST_Y,
  evalCrystalErosionMetrics,
  type BeakerDissolveSim,
} from './dissolveSim';

// Exact multiple of 64 for Apple Silicon Metal SIMD occupancy (> 12,000+ requirement)
export const PLUME_PARTICLE_COUNT = 16384;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

/**
 * Rotates a 3D vector by unit quaternion `q = (qx, qy, qz, qw)` in TSL.
 */
const rotateVecByQuat = Fn(([v_in, q_in]: [TslNode, TslNode]) => {
  const v = vec3(v_in);
  const q = vec4(q_in);
  const qv = q.xyz;
  const t = cross(qv, v).mul(2.0);
  return v.add(t.mul(q.w)).add(cross(qv, t));
});

/**
 * Divergence-free 3D curl-noise velocity field for convective mineral marbling inside the beaker.
 */
const sampleBeakerCurl3D = Fn(([pos_in, time_in]: [TslNode, TslNode]) => {
  const p = vec3(pos_in).mul(3.1).add(vec3(0.0, float(time_in).mul(-0.18), float(time_in).mul(0.09)));
  const e = float(0.055);

  const py1 = valueNoise3DTsl(p.add(vec3(0.0, e, 0.0)));
  const py0 = valueNoise3DTsl(p.sub(vec3(0.0, e, 0.0)));
  const pz1 = valueNoise3DTsl(p.add(vec3(0.0, 0.0, e)));
  const pz0 = valueNoise3DTsl(p.sub(vec3(0.0, 0.0, e)));

  const q = p.add(vec3(17.3, 31.7, 11.9));
  const qx1 = valueNoise3DTsl(q.add(vec3(e, 0.0, 0.0)));
  const qx0 = valueNoise3DTsl(q.sub(vec3(e, 0.0, 0.0)));
  const qz1 = valueNoise3DTsl(q.add(vec3(0.0, 0.0, e)));
  const qz0 = valueNoise3DTsl(q.sub(vec3(0.0, 0.0, e)));

  const r = p.add(vec3(41.1, 13.7, 29.3));
  const rx1 = valueNoise3DTsl(r.add(vec3(e, 0.0, 0.0)));
  const rx0 = valueNoise3DTsl(r.sub(vec3(e, 0.0, 0.0)));
  const ry1 = valueNoise3DTsl(r.add(vec3(0.0, e, 0.0)));
  const ry0 = valueNoise3DTsl(r.sub(vec3(0.0, e, 0.0)));

  const inv2e = float(1.0).div(e.mul(2.0));
  return vec3(
    ry1.sub(ry0).sub(qz1.sub(qz0)).mul(inv2e),
    pz1.sub(pz0).sub(rx1.sub(rx0)).mul(inv2e),
    qx1.sub(qx0).sub(py1.sub(py0)).mul(inv2e)
  );
});

export interface DissolvePlumesSystem {
  sprite: THREE.Sprite;
  particleCount: number;
  runInit: (renderer: THREE.WebGPURenderer) => void;
  reset: (
    renderer: THREE.WebGPURenderer,
    starterPigmentRgb: readonly [number, number, number],
    seedStarter?: boolean
  ) => void;
  update: (
    renderer: THREE.WebGPURenderer,
    sim: BeakerDissolveSim,
    dtSec: number,
    camera?: THREE.Camera
  ) => void;
  dispose: () => void;
}

/**
 * 16,384-particle WebGPU TSL-Compute descending refractive schlieren & swirling
 * marbled pigment plume system contained strictly inside the borosilicate water column.
 */
export function createDissolvePlumesSystem(): DissolvePlumesSystem {
  const N = PLUME_PARTICLE_COUNT;
  const fN = float(N);

  const posLifeBuf = instancedArray(N, 'vec4');
  const velAgeBuf = instancedArray(N, 'vec4');
  const colorSeedBuf = instancedArray(N, 'vec4');

  const uDt = uniform(0.016);
  const uTime = uniform(0);
  const uInitSeedCount = uniform(3200.0);
  const uSwirlMeta = uniform(new THREE.Vector4(0, 0, 0, 1)); // x=omega, y=ekman, z=conc, w=activeCount
  const uFlowDipole = uniform(new THREE.Vector4(0, 0, 0, 0)); // x=sloshVx, y=sloshVz, z=vortexCenterX, w=vortexCenterZ
  const uCamRight = uniform(new THREE.Vector3(1, 0, 0));
  const uCamUp = uniform(new THREE.Vector3(0, 1, 0));
  const uRodPosDip = uniform(new THREE.Vector4(0.24, WATER_REST_Y, 0.14, 0));
  const uRodVel = uniform(new THREE.Vector3(0, 0, 0));
  const uSpawnWindow = uniform(new THREE.Vector4(0, 0, 0, 0)); // x=cursor, y=count, z=rateScale, w=frameSeed
  const uStarterColor = uniform(
    new THREE.Vector3(...MINERAL_PALETTE[DISSOLVE_PIGMENT_CYCLE[0]].rInfLinear)
  );

  // Per-cube emitter uniform slots (4 concurrent dissolving mineral cubes + exact 3D orientation/shape)
  const uCubePosRad = Array.from({ length: MAX_ACTIVE_CUBES }, () =>
    uniform(new THREE.Vector4(0, BEAKER_INNER_FLOOR_Y + 0.2, 0, 0))
  );
  const uCubeColorRate = Array.from({ length: MAX_ACTIVE_CUBES }, () =>
    uniform(new THREE.Vector4(0.5, 0.6, 0.55, 0))
  );
  const uCubeQuat = Array.from({ length: MAX_ACTIVE_CUBES }, () =>
    uniform(new THREE.Vector4(0, 0, 0, 1))
  );
  const uCubeShape = Array.from({ length: MAX_ACTIVE_CUBES }, () =>
    uniform(new THREE.Vector4(0.16, 0.01, 1.0, 1.0)) // x=coreHalf, y=filletRadius, z=scaleXZ, w=scaleY
  );

  // Zero-GC pool of 8 active heavy sinking/floor-dissolving crumb schlieren emitters
  const uCrumbPosScale = Array.from({ length: MAX_CRUMB_EMITTERS }, () =>
    uniform(new THREE.Vector4(0, BEAKER_INNER_FLOOR_Y, 0, 0))
  );
  const uCrumbColor = Array.from({ length: MAX_CRUMB_EMITTERS }, () =>
    uniform(new THREE.Vector3(0, 0, 0))
  );
  const uCrumbEmitterCount = uniform(0);
  const crumbPosScratch = uCrumbPosScale.map((u) => u.value);
  const crumbColScratch = uCrumbColor.map((u) => u.value);

  const FLOOR_LIMIT = BEAKER_INNER_FLOOR_Y + 0.016;
  const TOP_LIMIT = WATER_REST_Y - 0.022;
  const RAD_LIMIT = WATER_RADIUS - 0.022;

  // -------------------------------------------------------------------------
  // 1. Boot & Flush Initialization Compute Pass
  //    Seeds delicate descending schlieren streams & pooled bottom wisps around
  //    the freshly dropped starter crystal so Frame 1 reads immediately.
  // -------------------------------------------------------------------------
  const initCompute = Fn(() => {
    const idx = instanceIndex;
    const fIdx = float(idx);

    const h0 = hash(idx.add(17));
    const h1 = hash(idx.add(311));
    const h2 = hash(idx.add(907));
    const h3 = hash(idx.add(2029));
    const h4 = hash(idx.add(4099));

    const pos = vec3(0.0, FLOOR_LIMIT + 0.05, 0.0).toVar();
    const vel = vec3(0.0, 0.0, 0.0).toVar();
    const life = float(0.0).toVar();
    const age = float(0.0).toVar();

    // Seed initial solute streamers peeling straight off the plunging starter crystal (or 0 when flushed clear)
    If(fIdx.lessThan(uInitSeedCount), () => {
      const azim = h0.mul(6.2831853);
      const isFloorPool = h1.lessThan(0.42);

      const descFrac = h2;
      const poolR = float(0.05).add(sqrt(h3).mul(0.32));
      const streamR = float(0.04).add(h3.mul(0.14)).add(descFrac.mul(0.08));
      const r = select(isFloorPool, poolR, streamR);

      const yPool = float(FLOOR_LIMIT).add(h2.mul(h2).mul(0.11));
      const yStream = float(BEAKER_INNER_FLOOR_Y + 0.42).sub(descFrac.mul(0.38));
      const y = clamp(select(isFloorPool, yPool, yStream), float(FLOOR_LIMIT), float(TOP_LIMIT));

      const swirlShift = sin(y.mul(9.5).add(azim)).mul(0.028);
      pos.assign(
        vec3(
          cos(azim).mul(r).add(0.04).add(swirlShift),
          y,
          sin(azim).mul(r).add(0.03).sub(swirlShift)
        )
      );

      vel.assign(
        vec3(
          cos(azim).mul(0.045).add(sin(azim).mul(0.075)),
          select(isFloorPool, float(0.010), float(-0.14)),
          sin(azim).mul(0.045).sub(cos(azim).mul(0.075))
        )
      );

      age.assign(select(isFloorPool, float(1.4).add(h4.mul(2.8)), h2.mul(1.4)));
      life.assign(clamp(float(0.95).sub(h4.mul(0.40)), 0.36, 0.96));
    });

    posLifeBuf.element(idx).assign(vec4(pos, life));
    velAgeBuf.element(idx).assign(vec4(vel, age));
    colorSeedBuf.element(idx).assign(vec4(uStarterColor, h4));
  })().compute(N);

  // -------------------------------------------------------------------------
  // 2. Per-Frame Heavy Solute Descent, Floor Pooling, Stirring & Spiral Marbling
  // -------------------------------------------------------------------------
  const updateCompute = Fn(() => {
    const idx = instanceIndex;
    const fIdx = float(idx);

    const pNode = posLifeBuf.element(idx);
    const vNode = velAgeBuf.element(idx);
    const cNode = colorSeedBuf.element(idx);

    const pos = pNode.xyz.toVar();
    const life = pNode.w.toVar();
    const vel = vNode.xyz.toVar();
    const age = vNode.w.toVar();
    const pigment = cNode.xyz.toVar();
    const seed = cNode.w.toVar();

    // A. Continuous Solute Peeling Spawn Window from Rotated 3D Cubes + Heavy Sinking Crumbs
    const spawnDist = mod(fIdx.sub(uSpawnWindow.x).add(fN), fN);
    const hasAnyEmitter = uSwirlMeta.w.greaterThan(0.5).or(uCrumbEmitterCount.greaterThan(0.5));
    const inSpawn = uSpawnWindow.y
      .greaterThan(0.5)
      .and(spawnDist.lessThan(uSpawnWindow.y))
      .and(hasAnyEmitter);

    If(inSpawn, () => {
      const fSeedU = uint(abs(uSpawnWindow.w).mul(9973.0));
      const h0 = hash(idx.add(fSeedU));
      const h1 = hash(idx.add(fSeedU.mul(3)).add(37));
      const h2 = hash(idx.add(fSeedU.mul(7)).add(101));
      const h3 = hash(idx.add(fSeedU.mul(13)).add(223));
      const h4 = hash(idx.add(fSeedU.mul(17)).add(389));
      const hRoute = hash(idx.add(fSeedU.mul(19)).add(547));

      // Route ~22% of spawned solute particles (or 100% if only floor crumbs remain)
      // to trail directly behind heavy falling/floor-dissolving mineral crumbs!
      const useCrumb = uCrumbEmitterCount
        .greaterThan(0.5)
        .and(uSwirlMeta.w.lessThan(0.5).or(hRoute.lessThan(0.22)));

      If(useCrumb, () => {
        const activeCrumbs = max(float(1.0), uCrumbEmitterCount);
        const crumbRank = mod(floor(spawnDist), activeCrumbs);

        const chosenCrumbPS = vec4(uCrumbPosScale[0]).toVar();
        const chosenCrumbCol = vec3(uCrumbColor[0]).toVar();

        for (let j = 0; j < MAX_CRUMB_EMITTERS; j++) {
          const isMatch = abs(float(j).sub(crumbRank)).lessThan(0.5);
          If(isMatch, () => {
            chosenCrumbPS.assign(uCrumbPosScale[j]);
            chosenCrumbCol.assign(uCrumbColor[j]);
          });
        }

        // Delicate refractive schlieren tendril trailing directly behind the sinking/dissolving crumb
        const crAzim = h0.mul(6.2831853);
        const crRad = chosenCrumbPS.w.mul(float(0.45).add(h1.mul(0.95)));
        const crWakeY = chosenCrumbPS.w.mul(float(0.20).add(h2.mul(1.25)));
        pos.assign(
          chosenCrumbPS.xyz.add(vec3(cos(crAzim).mul(crRad), crWakeY, sin(crAzim).mul(crRad)))
        );
        pos.y.assign(clamp(pos.y, float(FLOOR_LIMIT), float(TOP_LIMIT)));

        const trailSink = float(0.065).add(h2.mul(0.095));
        const trailOut = float(0.022).add(h4.mul(0.024));
        vel.assign(vec3(cos(crAzim).mul(trailOut), trailSink.negate(), sin(crAzim).mul(trailOut)));

        pigment.assign(chosenCrumbCol);
        // Keep seed < 0.74 so crumb trails always render as silky refractive schlieren wisps
        seed.assign(h3.mul(0.72));
        age.assign(float(0.0));
        life.assign(float(0.76).add(h4.mul(0.22)));
      }).Else(() => {
        // Distribute cube-peeled solute ribbons evenly across active dissolving cubes
        const activeCount = max(float(1.0), uSwirlMeta.w);
        const pickRank = mod(floor(spawnDist), activeCount);

        const chosenPosRad = vec4(uCubePosRad[0]).toVar();
        const chosenColRate = vec4(uCubeColorRate[0]).toVar();
        const chosenQuat = vec4(uCubeQuat[0]).toVar();
        const chosenShape = vec4(uCubeShape[0]).toVar();
        const seenActive = float(0.0).toVar();

        for (let k = 0; k < MAX_ACTIVE_CUBES; k++) {
          const cPos = uCubePosRad[k];
          const cCol = uCubeColorRate[k];
          const isLive = cCol.w.greaterThan(0.001).and(cPos.w.greaterThan(0.004));
          If(isLive, () => {
            const isMatch = abs(seenActive.sub(pickRank)).lessThan(0.5);
            If(isMatch, () => {
              chosenPosRad.assign(cPos);
              chosenColRate.assign(cCol);
              chosenQuat.assign(uCubeQuat[k]);
              chosenShape.assign(uCubeShape[k]);
            });
            seenActive.addAssign(1.0);
          });
        }

        // Sample directly on the rotated 3D crystal's corners, edges & lower boundary layer
        const faceIdx = floor(h0.mul(6.0));
        const s1 = h1.mul(2.0).sub(1.0);
        const s2 = h2.mul(2.0).sub(1.0);
        // sqrt(|s|) strongly concentrates spawn sites along the 12 edges & 8 corners (zero pow hazard)
        const u1 = select(s1.greaterThanEqual(0.0), float(1.0), float(-1.0)).mul(
          sqrt(max(float(1e-6), abs(s1)))
        );
        const u2 = select(s2.greaterThanEqual(0.0), float(1.0), float(-1.0)).mul(
          sqrt(max(float(1e-6), abs(s2)))
        );

        const uLocal = select(
          faceIdx.lessThan(0.5),
          vec3(1.0, u1, u2),
          select(
            faceIdx.lessThan(1.5),
            vec3(-1.0, u1, u2),
            select(
              faceIdx.lessThan(2.5),
              vec3(u1, 1.0, u2),
              select(
                faceIdx.lessThan(3.5),
                vec3(u1, -1.0, u2),
                select(faceIdx.lessThan(4.5), vec3(u1, u2, 1.0), vec3(u1, u2, -1.0))
              )
            )
          )
        );

        // Project onto exact rounded crystal manifold (coreHalf, filletRadius, scaleXZ, scaleY)
        const pLoc = uLocal.mul(chosenPosRad.w);
        const qLoc = clamp(pLoc, vec3(chosenShape.x.negate()), vec3(chosenShape.x));
        const dLoc = pLoc.sub(qLoc);
        const dLen = length(dLoc);
        const rLoc = select(
          dLen.greaterThan(1e-5),
          qLoc.add(dLoc.mul(chosenShape.y.div(max(dLen, float(1e-5))))),
          pLoc
        );
        const shellScale = float(0.94).add(h4.mul(0.09));
        const scaledLoc = vec3(
          rLoc.x.mul(chosenShape.z),
          rLoc.y.mul(chosenShape.w),
          rLoc.z.mul(chosenShape.z)
        ).mul(shellScale);
        const nLoc = normalize(scaledLoc.add(vec3(1e-5, 0.0, 0.0)));

        // Rotate into live 3D crystal world orientation:
        // ~16% of freshly dissolved dye rises gently inside the buoyant bubble column,
        // while ~84% peels off as heavy descending brine curtains toward the glass floor!
        const wOffRaw = rotateVecByQuat(scaledLoc, chosenQuat);
        const wNormRaw = rotateVecByQuat(nLoc, chosenQuat);
        const isUpdraftEntrained = h3.lessThan(0.16);
        const flipToLower = isUpdraftEntrained.not().and(wOffRaw.y.greaterThan(0.0)).and(h3.lessThan(0.64));
        const flipToUpper = isUpdraftEntrained.and(wOffRaw.y.lessThan(0.0));
        const wOff = select(flipToLower.or(flipToUpper), wOffRaw.negate(), wOffRaw);
        const wNorm = select(flipToLower.or(flipToUpper), wNormRaw.negate(), wNormRaw);

        pos.assign(chosenPosRad.xyz.add(wOff));
        pos.y.assign(clamp(pos.y, float(FLOOR_LIMIT), float(TOP_LIMIT)));

        const sinkSpeed = float(0.14).add(h2.mul(0.15)).add(chosenColRate.w.mul(0.85));
        const riseSpeed = float(0.11).add(h2.mul(0.11)).add(chosenColRate.w.mul(0.40));
        const peelOut = float(0.042).add(h3.mul(0.050));
        vel.assign(
          vec3(
            wNorm.x.mul(peelOut),
            select(isUpdraftEntrained, riseSpeed, sinkSpeed.negate().add(wNorm.y.mul(0.030))),
            wNorm.z.mul(peelOut)
          )
        );

        pigment.assign(chosenColRate.xyz);
        // Pack updraft flag into low seed range (< 0.28) while keeping 94% silky liquid filaments (< 0.94)
        seed.assign(h3);
        age.assign(float(0.0));
        life.assign(float(1.0));
      });
    });

    // B. Advect Live Solute Ribbons (Vortex Core + Dipole Slosh + Gravity Current + Ekman + Curl + Rod Wake)
    If(life.greaterThan(0.001), () => {
      const dt = uDt;
      const omega = uSwirlMeta.x;
      const ekman = uSwirlMeta.y;

      const rHoriz = length(pos.xz);
      const rNorm = clamp(rHoriz.div(WATER_RADIUS), 0.0, 1.0);
      const r2 = rNorm.mul(rNorm);
      const wallNoSlip = max(float(0.0), float(1.0).sub(r2.mul(r2).mul(rNorm)));
      const omegaLocal = omega.mul(float(0.24).add(wallNoSlip.mul(0.82)));

      // 1. Right-handed +Y vortex tangential velocity around live precessing vortex core (uFlowDipole.zw)
      const relVortexXZ = pos.xz.sub(uFlowDipole.zw);
      const swirlVel = vec3(
        omegaLocal.mul(relVortexXZ.y),
        float(0.0),
        omegaLocal.mul(relVortexXZ.x).negate()
      );

      // 2. Confined-cylinder dipole slosh cell matching BeakerDissolveSim.evalFluidVelocityXZ!
      const sloshVec = uFlowDipole.xy;
      const radDirWall = pos.xz.div(max(rHoriz, float(1e-4)));
      const sDotR = dot(sloshVec, radDirWall);
      const sTan = sloshVec.sub(radDirWall.mul(sDotR));
      const dipoleRad = radDirWall.mul(sDotR.mul(float(1.0).sub(r2.mul(1.25))));
      const dipoleTan = sTan.mul(float(1.0).sub(r2.mul(0.25)).mul(max(float(0.0), float(1.0).sub(r2.mul(r2)))));
      const dipoleXZ = select(rHoriz.greaterThan(1e-4), dipoleRad.add(dipoleTan), sloshVec).mul(0.88);
      const dipoleVel = vec3(dipoleXZ.x, float(0.0), dipoleXZ.y);

      // Height above borosilicate glass floor & proximity to top meniscus
      const heightAboveFloor = max(float(0.0), pos.y.sub(FLOOR_LIMIT));
      const floorLayer = exp(heightAboveFloor.negate().mul(11.0));
      const distBelowTop = max(float(0.0), float(TOP_LIMIT).sub(pos.y));
      const topLayer = exp(distBelowTop.negate().mul(10.0));

      // Coupled convective cell:
      //  - Bubble-entrained filaments (seed < 0.22) rise inside the bubble updraft, fan out under the meniscus, then overturn
      //  - Heavy brine curtains (seed >= 0.22) sink smoothly to the glass floor, pool in a gravity current, & lift into Ekman spirals
      const isUpdraft = seed.lessThan(0.22);
      const updraftRise = float(0.16)
        .mul(exp(age.negate().mul(0.68)))
        .mul(float(1.0).sub(topLayer.mul(0.92)));
      const wallOverturnSink = smoothstep(0.52, 0.94, rNorm).mul(float(-0.10));
      const heavySink = float(-0.19)
        .mul(exp(age.negate().mul(0.58)))
        .mul(float(1.0).sub(floorLayer.mul(0.86)));
      const convectiveLift = smoothstep(1.2, 5.2, age).mul(float(0.044).add(seed.mul(0.036)));
      const verticalBuoyancy = select(
        isUpdraft,
        updraftRise.add(wallOverturnSink),
        heavySink.add(convectiveLift)
      );

      // Radial outflow under meniscus + bottom gravity-current spread
      const radDirVortex = relVortexXZ.div(max(length(relVortexXZ), float(1e-4)));
      const topFountainSpread = radDirWall.mul(topLayer.mul(select(isUpdraft, float(0.22), float(0.05))));
      const gravitySpread = radDirWall.mul(floorLayer.mul(exp(age.negate().mul(0.45))).mul(0.15)).add(topFountainSpread);

      // Secondary Ekman tea-leaf spiral circulation around live vortex core
      const rV2 = clamp(dot(relVortexXZ, relVortexXZ).div(WATER_RADIUS * WATER_RADIUS), 0.0, 1.5);
      const ekmanInward = radDirVortex.mul(floorLayer.mul(ekman).mul(-0.36));
      const ekmanUpCore = exp(rV2.negate().mul(5.2)).mul(ekman).mul(0.32);
      const ekmanDownWall = smoothstep(0.55, 0.96, rNorm).mul(ekman).mul(-0.14);

      // 3D divergence-free convective curl marbling
      const curlGain = mix(float(0.048), float(0.16), smoothstep(0.5, 4.4, age)).add(ekman.mul(0.09));
      const curlVel = sampleBeakerCurl3D(pos, uTime).mul(curlGain);

      // Direct local hydrodynamic shear wake around the dipped borosilicate glass stirring rod
      const rodForce = vec3(0.0, 0.0, 0.0).toVar();
      If(uRodPosDip.w.greaterThan(0.08), () => {
        const dRodXZ = pos.xz.sub(uRodPosDip.xz);
        const dRodSq = dot(dRodXZ, dRodXZ);
        const rodImmersedMask = smoothstep(uRodPosDip.y.sub(0.08), uRodPosDip.y.add(0.06), pos.y);
        const rodFalloff = exp(dRodSq.negate().mul(24.0)).mul(uRodPosDip.w).mul(rodImmersedMask);
        const shedVortex = vec3(dRodXZ.y.negate(), float(0.0), dRodXZ.x).mul(length(uRodVel).mul(1.5));
        rodForce.assign(uRodVel.mul(1.05).add(shedVortex).mul(rodFalloff));
      });

      const targetVel = swirlVel
        .add(dipoleVel)
        .add(curlVel)
        .add(
          vec3(
            gravitySpread.x.add(ekmanInward.x),
            verticalBuoyancy.add(ekmanUpCore).add(ekmanDownWall),
            gravitySpread.y.add(ekmanInward.y)
          )
        )
        .add(rodForce);

      const dragRate = float(3.6).add(seed.mul(1.4));
      const relax = float(1.0).sub(exp(dt.negate().mul(dragRate)));
      vel.assign(mix(vel, targetVel, relax));

      const spd = length(vel);
      const maxSpd = float(3.2);
      If(spd.greaterThan(maxSpd), () => {
        vel.assign(vel.mul(maxSpd.div(spd)));
      });

      pos.addAssign(vel.mul(dt));

      // Soft boundary-layer turn near outer cylinder wall & bottom heel so centrifuged plumes
      // recirculate upward/inward instead of accumulating into a bright perimeter ring!
      const newR = length(pos.xz);
      const nXZ = pos.xz.div(max(newR, float(1e-4)));
      const wallProx = smoothstep(float(RAD_LIMIT * 0.86), float(RAD_LIMIT), newR);
      const floorProx = float(1.0).sub(smoothstep(float(FLOOR_LIMIT), float(FLOOR_LIMIT + 0.07), pos.y));
      vel.x.subAssign(nXZ.x.mul(wallProx.mul(0.45).mul(dt)));
      vel.z.subAssign(nXZ.y.mul(wallProx.mul(0.45).mul(dt)));
      vel.y.addAssign(wallProx.mul(floorProx).mul(0.42).mul(dt));

      If(newR.greaterThan(RAD_LIMIT), () => {
        pos.x.assign(nXZ.x.mul(RAD_LIMIT));
        pos.z.assign(nXZ.y.mul(RAD_LIMIT));
        const vRad = dot(vel.xz, nXZ);
        If(vRad.greaterThan(0.0), () => {
          vel.x.subAssign(nXZ.x.mul(vRad));
          vel.z.subAssign(nXZ.y.mul(vRad));
        });
      });

      If(pos.y.lessThan(FLOOR_LIMIT), () => {
        pos.y.assign(FLOOR_LIMIT);
        If(vel.y.lessThan(0.0), () => {
          vel.y.mulAssign(-0.12);
        });
      });

      const vortexTopCeil = float(TOP_LIMIT).add(
        minScalar(float(0.045), omega.mul(omega).mul(0.0012)).mul(rV2.mul(2.0).sub(1.0))
      );
      If(pos.y.greaterThan(vortexTopCeil), () => {
        pos.y.assign(vortexTopCeil);
        If(vel.y.greaterThan(0.0), () => {
          vel.y.mulAssign(-0.18);
        });
      });

      age.addAssign(dt);
      const maxLife = float(8.5).add(seed.mul(6.5));
      life.assign(max(float(0.0), life.sub(dt.div(maxLife))));
    });

    posLifeBuf.element(idx).assign(vec4(pos, life));
    velAgeBuf.element(idx).assign(vec4(vel, age));
    colorSeedBuf.element(idx).assign(vec4(pigment, seed));
  })().compute(N);

  // -------------------------------------------------------------------------
  // 3. Continuous Overlapping Silky Liquid Solute Veils (Zero Tiger-Stripe Dashes!)
  // -------------------------------------------------------------------------
  const plumeMaterial = new THREE.SpriteNodeMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.NormalBlending,
  });

  const posLifeAttr = posLifeBuf.toAttribute();
  const velAgeAttr = velAgeBuf.toAttribute();
  const colorSeedAttr = colorSeedBuf.toAttribute();

  const pWorld = posLifeAttr.xyz;
  const pLife = posLifeAttr.w;
  const pVel = velAgeAttr.xyz;
  const pAge = velAgeAttr.w;
  const pPigment = colorSeedAttr.xyz;
  const pSeed = colorSeedAttr.w;

  const vLife = pLife.toVarying();
  const vAge = pAge.toVarying();
  const vPigment = pPigment.toVarying();
  const vSeed = pSeed.toVarying();
  const vWorldPos = pWorld.toVarying();

  const aliveGate = smoothstep(0.003, 0.020, pLife);
  const spawnRamp = smoothstep(0.0, 0.28, pAge);

  // Broad, overlapping watercolor/solute silk veils:
  // starts tight (~0.046) right on the dissolving block's boundary layer and diffuses smoothly
  // up to ~0.20 as it shears & mixes into the liquid bath (eliminating discrete horizontal dashes!).
  const wispSize = mix(float(0.046), float(0.205), smoothstep(0.0, 5.2, pAge))
    .mul(float(0.82).add(fractSimple(pSeed.mul(7.31)).mul(0.38)));
  const vScreenX = dot(pVel, uCamRight);
  const vScreenY = dot(pVel, uCamUp);
  const projSpeed = sqrt(vScreenX.mul(vScreenX).add(vScreenY.mul(vScreenY)).add(1e-6));
  const stretchFactor = clamp(float(1.06).add(projSpeed.mul(0.42)), 1.06, 1.48);

  const scaleEnv = aliveGate.mul(float(0.52).add(spawnRamp.mul(0.48)));
  const scaleX = wispSize.mul(stretchFactor).mul(scaleEnv);
  const scaleY = wispSize.div(sqrt(stretchFactor)).mul(scaleEnv);

  plumeMaterial.positionNode = pWorld;
  plumeMaterial.scaleNode = vec2(scaleX, scaleY);
  // Orient stretched solute ribbons along TRUE camera-projected 3D streamline tangent!
  plumeMaterial.rotationNode = atan(vScreenY, vScreenX.add(1e-5)).add(pSeed.sub(0.5).mul(0.22));

  // Fragment shading: smooth Gaussian watercolor solute silk (zero speckles or hard sprite rims!)
  const quadUv = uv().sub(0.5).mul(2.0);
  const r2 = dot(quadUv, quadUv);
  const rDist = sqrt(max(r2, float(1e-6)));

  const wispDetail = valueNoise3DTsl(vec3(quadUv.mul(1.65), vSeed.mul(19.0).add(vAge.mul(0.14))));
  const softBell = exp(r2.negate().mul(2.45))
    .mul(float(1.0).sub(smoothstep(0.32, 0.98, rDist)))
    .mul(float(0.82).add(wispDetail.mul(0.30)));

  // Studio 3-point softbox illumination across the cylindrical water column
  const keyDir = normalize(vec3(2.8, 4.2, 3.2));
  const rimDir = normalize(vec3(-1.5, 3.2, -3.6));
  const macroNorm = normalize(
    vec3(vWorldPos.x.mul(1.2), vWorldPos.y.add(0.15).mul(0.85), vWorldPos.z.mul(1.2))
      .add(vec3(quadUv.x.mul(0.18), quadUv.y.mul(0.18), 0.25))
  );
  const keyLit = clamp(dot(macroNorm, keyDir).mul(0.5).add(0.5), 0.0, 1.0);
  const rimLit = clamp(dot(macroNorm, rimDir).mul(0.5).add(0.5), 0.0, 1.0);

  const viewDir = normalize(cameraPosition.sub(vWorldPos));
  const backScatter = clamp(dot(viewDir.negate(), rimDir).mul(0.5).add(0.5), 0.0, 1.0);

  // Rich luminous mineral dye curtains (naturally brightening under rear/key studio light)
  const freshRichness = float(1.0).sub(smoothstep(0.1, 3.8, vAge));
  const corePigment = mix(vPigment, vPigment.mul(0.92).add(0.06), freshRichness.mul(0.35));
  const shadedPigment = corePigment.mul(
    float(0.68).add(keyLit.mul(0.56)).add(backScatter.mul(0.36)).add(rimLit.mul(0.16))
  );

  const fadeIn = smoothstep(0.0, 0.22, vAge);
  const fadeOut = smoothstep(0.0, 0.42, vLife);
  // Low per-sprite Gaussian opacity integrates 16,384 overlapping veils into seamless continuous silk plumes!
  const concentrationAlpha = mix(float(0.052), float(0.0085), smoothstep(0.25, 5.2, vAge));
  const rWallFrac = length(vWorldPos.xz).div(RAD_LIMIT);
  const wallFeather = float(1.0).sub(smoothstep(0.84, 1.005, rWallFrac));
  const floorCornerFeather = float(1.0).sub(
    smoothstep(0.74, 0.98, rWallFrac)
      .mul(float(1.0).sub(smoothstep(float(FLOOR_LIMIT), float(FLOOR_LIMIT + 0.08), vWorldPos.y)))
      .mul(0.68)
  );
  const wispAlpha = softBell.mul(concentrationAlpha).mul(wallFeather).mul(floorCornerFeather);

  plumeMaterial.colorNode = shadedPigment;
  plumeMaterial.opacityNode = clamp(wispAlpha.mul(fadeIn).mul(fadeOut), 0.0, 0.34);

  const sprite = new THREE.Sprite(plumeMaterial);
  sprite.name = 'SchlierenPigmentPlumes';
  sprite.count = N;
  sprite.frustumCulled = false;
  sprite.renderOrder = 3;

  let spawnCursor = 3200;
  let spawnAccum = 0;
  let initialized = false;

  const runInit = (renderer: THREE.WebGPURenderer) => {
    if (initialized) return;
    initialized = true;
    uInitSeedCount.value = 3200.0;
    renderer.compute(initCompute);
  };

  const reset = (
    renderer: THREE.WebGPURenderer,
    starterPigmentRgb: readonly [number, number, number],
    seedStarter = true
  ) => {
    uStarterColor.value.set(starterPigmentRgb[0], starterPigmentRgb[1], starterPigmentRgb[2]);
    uInitSeedCount.value = seedStarter ? 3200.0 : 0.0;
    spawnCursor = seedStarter ? 3200 : 0;
    spawnAccum = 0;
    initialized = true;
    renderer.compute(initCompute);
  };

  const update = (
    renderer: THREE.WebGPURenderer,
    sim: BeakerDissolveSim,
    dtSec: number,
    camera?: THREE.Camera
  ) => {
    if (!initialized) {
      runInit(renderer);
    }

    if (camera) {
      const e = camera.matrixWorld.elements;
      uCamRight.value.set(e[0], e[1], e[2]).normalize();
      uCamUp.value.set(e[4], e[5], e[6]).normalize();
    }

    const dt = Math.min(0.04, Math.max(0.001, dtSec));
    uDt.value = dt;
    uTime.value = sim.simTime;

    let activeSubmerged = 0;
    let totalDissolveRate = 0;

    for (let k = 0; k < MAX_ACTIVE_CUBES; k++) {
      const c = sim.cubes[k];
      if (c.active && c.submerged && c.submergeFraction > 0.08 && c.mass > 0.002) {
        const metrics = evalCrystalErosionMetrics(c.mass);
        const pal = MINERAL_PALETTE[c.pigmentKey];
        // Anchor emitter center slightly toward submerged portion when crossing waterline
        const emitY = Math.min(c.pos.y, c.localSurfY - metrics.halfExtent * 0.55 - 0.015);
        uCubePosRad[k].value.set(c.pos.x, emitY, c.pos.z, metrics.halfExtent);
        uCubeColorRate[k].value.set(
          pal.rInfLinear[0],
          pal.rInfLinear[1],
          pal.rInfLinear[2],
          Math.max(0.01, c.lastDissolveRate)
        );
        uCubeQuat[k].value.set(c.quat.x, c.quat.y, c.quat.z, c.quat.w);
        uCubeShape[k].value.set(
          metrics.coreHalf,
          metrics.filletRadius,
          metrics.scaleXZ,
          metrics.scaleY
        );
        activeSubmerged++;
        totalDissolveRate += Math.max(0.01, c.lastDissolveRate);
      } else {
        uCubePosRad[k].value.set(0, BEAKER_INNER_FLOOR_Y, 0, 0);
        uCubeColorRate[k].value.set(0, 0, 0, 0);
        uCubeQuat[k].value.set(0, 0, 0, 1);
        uCubeShape[k].value.set(0, 0, 1, 1);
      }
    }

    // Zero-GC update of up to 8 active settling/floor-dissolving grain schlieren emitters
    const activeCrumbEmitters = sim.collectActiveCrumbEmitters(
      crumbPosScratch,
      crumbColScratch,
      MAX_CRUMB_EMITTERS
    );
    uCrumbEmitterCount.value = activeCrumbEmitters;

    uSwirlMeta.value.set(
      sim.swirlAngularVel,
      sim.ekmanStrength,
      sim.bathSoluteMass,
      activeSubmerged
    );
    uFlowDipole.value.set(
      sim.sloshVx,
      sim.sloshVz,
      sim.vortexCenterX,
      sim.vortexCenterZ
    );

    const rodBottomY =
      WATER_REST_Y + 0.45 - sim.rod.dip * (WATER_REST_Y - BEAKER_INNER_FLOOR_Y + 0.30);
    uRodPosDip.value.set(sim.rod.x, rodBottomY, sim.rod.z, sim.rod.dip);
    uRodVel.value.set(sim.rod.vx, 0, sim.rod.vz);

    if (activeSubmerged > 0 || activeCrumbEmitters > 0) {
      const emitPerSec =
        activeSubmerged > 0
          ? 1650.0 + totalDissolveRate * 24000.0 + activeCrumbEmitters * 28.0
          : activeCrumbEmitters * 36.0;
      spawnAccum += emitPerSec * dt;
      const count = Math.min(360, Math.floor(spawnAccum));
      spawnAccum -= count;
      uSpawnWindow.value.set(spawnCursor, count, totalDissolveRate, sim.simTime * 1.37 + 0.51);
      spawnCursor = (spawnCursor + count) % N;
    } else {
      uSpawnWindow.value.set(0, 0, 0, 0);
    }

    renderer.compute(updateCompute);
  };

  const dispose = () => {
    plumeMaterial.dispose();
  };

  return {
    sprite,
    particleCount: N,
    runInit,
    reset,
    update,
    dispose,
  };
}

function minScalar(a: TslNode, b: TslNode): TslNode {
  return select(a.lessThan(b), a, b);
}

function fractSimple(x: TslNode): TslNode {
  return x.sub(x.floor());
}
