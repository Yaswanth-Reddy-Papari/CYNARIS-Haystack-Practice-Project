"use client";

import React, { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { usePreferences } from "@/providers/preferences-provider";

function AestheticKnowledgeCore({
  accent,
  secondary,
  isLight,
  animate,
}: {
  accent: string;
  secondary: string;
  isLight: boolean;
  animate: boolean;
}) {
  const coreGroupRef = useRef<THREE.Group>(null);
  const outerShellRef = useRef<THREE.Mesh>(null);
  const ringARef = useRef<THREE.Mesh>(null);
  const ringBRef = useRef<THREE.Mesh>(null);
  const particlesRef = useRef<THREE.Group>(null);

  // Soft luminous tones so Obsidian Luxe & Crimson Noir never look heavy/opaque
  const glowColor = useMemo(() => {
    const c = new THREE.Color(accent);
    if (!isLight) {
      c.lerp(new THREE.Color("#ffffff"), 0.22);
    }
    return c;
  }, [accent, isLight]);

  const secondaryGlow = useMemo(() => {
    const c = new THREE.Color(secondary);
    if (!isLight) {
      c.lerp(new THREE.Color("#e2e8f0"), 0.28);
    }
    return c;
  }, [secondary, isLight]);

  const particleCoords = useMemo<[number, number, number, number][]>(() => {
    const pts: [number, number, number, number][] = [];
    const count = 18;
    for (let i = 0; i < count; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / count);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = 2.05 + (i % 3) * 0.28;
      pts.push([
        r * Math.sin(phi) * Math.cos(theta),
        r * Math.cos(phi) * 0.85,
        r * Math.sin(phi) * Math.sin(theta),
        i % 3 === 0 ? 0.055 : 0.036,
      ]);
    }
    return pts;
  }, []);

  useFrame((state, delta) => {
    if (!animate) return;
    const d = Math.min(delta, 0.05);
    const px = state.pointer.x * 0.18;
    const py = state.pointer.y * 0.14;

    if (coreGroupRef.current) {
      coreGroupRef.current.rotation.y += d * 0.22;
      coreGroupRef.current.rotation.x = THREE.MathUtils.lerp(
        coreGroupRef.current.rotation.x,
        -py,
        0.04
      );
      coreGroupRef.current.rotation.z = THREE.MathUtils.lerp(
        coreGroupRef.current.rotation.z,
        px * 0.6,
        0.04
      );
    }
    if (outerShellRef.current) {
      outerShellRef.current.rotation.y -= d * 0.14;
      outerShellRef.current.rotation.x += d * 0.06;
    }
    if (ringARef.current) {
      ringARef.current.rotation.z += d * 0.18;
    }
    if (ringBRef.current) {
      ringBRef.current.rotation.y -= d * 0.16;
      ringBRef.current.rotation.z -= d * 0.08;
    }
    if (particlesRef.current) {
      particlesRef.current.rotation.y += d * 0.09;
    }
  });

  return (
    <>
      <ambientLight intensity={isLight ? 1.0 : 0.8} />
      <directionalLight position={[5, 6, 5]} intensity={1.35} color="#ffffff" />
      <pointLight position={[-4, 2, 4]} intensity={1.4} color={glowColor} />
      <pointLight position={[4, -3, -2]} intensity={1.1} color={secondaryGlow} />

      <group ref={coreGroupRef}>
        <Float speed={animate ? 1.6 : 0} rotationIntensity={0.2} floatIntensity={0.35}>
          {/* Inner glowing luminous core */}
          <mesh>
            <icosahedronGeometry args={[0.62, 2]} />
            <meshStandardMaterial
              color={glowColor}
              emissive={glowColor}
              emissiveIntensity={isLight ? 0.45 : 0.85}
              roughness={0.18}
              metalness={0.2}
              transparent
              opacity={0.78}
            />
          </mesh>

          {/* Translucent glass-like faceted crystal shell */}
          <mesh>
            <icosahedronGeometry args={[1.08, 0]} />
            <meshPhysicalMaterial
              color={isLight ? "#ffffff" : secondaryGlow}
              transparent
              opacity={isLight ? 0.36 : 0.22}
              roughness={0.08}
              metalness={0.1}
              clearcoat={1}
              clearcoatRoughness={0.06}
              ior={1.45}
            />
          </mesh>

          {/* Refined geodesic wireframe halo */}
          <mesh ref={outerShellRef}>
            <icosahedronGeometry args={[1.28, 1]} />
            <meshBasicMaterial
              color={glowColor}
              wireframe
              transparent
              opacity={isLight ? 0.34 : 0.42}
            />
          </mesh>
        </Float>

        {/* Two elegant tilted orbital rings */}
        <mesh ref={ringARef} rotation={[Math.PI / 2.6, 0.32, 0]}>
          <torusGeometry args={[1.95, 0.016, 16, 110]} />
          <meshStandardMaterial
            color={glowColor}
            emissive={glowColor}
            emissiveIntensity={0.6}
            metalness={0.4}
            roughness={0.2}
            transparent
            opacity={0.75}
          />
        </mesh>

        <mesh ref={ringBRef} rotation={[Math.PI / 1.75, -0.45, 0.4]}>
          <torusGeometry args={[2.32, 0.011, 14, 110]} />
          <meshStandardMaterial
            color={secondaryGlow}
            emissive={secondaryGlow}
            emissiveIntensity={0.45}
            transparent
            opacity={0.55}
          />
        </mesh>

        {/* Subtle floating geometric knowledge nodes */}
        <group ref={particlesRef}>
          {particleCoords.map(([x, y, z, r], i) => (
            <mesh key={i} position={[x, y, z]} rotation={[i * 0.5, i * 0.9, 0]}>
              <octahedronGeometry args={[r * 1.45, 0]} />
              <meshStandardMaterial
                color={i % 2 === 0 ? glowColor : secondaryGlow}
                emissive={i % 2 === 0 ? glowColor : secondaryGlow}
                emissiveIntensity={0.8}
                transparent
                opacity={0.88}
              />
            </mesh>
          ))}
        </group>
      </group>

      <OrbitControls enableZoom={false} enablePan={false} enableDamping dampingFactor={0.06} />
    </>
  );
}

export function KnowledgeCore3D() {
  const { themeMeta, animationsEnabled, advanced3DEnabled } = usePreferences();

  if (!advanced3DEnabled) {
    return (
      <div className="flex h-[320px] w-full items-center justify-center sm:h-[400px]">
        <svg width="210" height="210" viewBox="0 0 210 210" fill="none" aria-hidden="true">
          <circle cx="105" cy="105" r="78" stroke={themeMeta.accent} strokeOpacity="0.35" strokeWidth="1.5" />
          <ellipse cx="105" cy="105" rx="92" ry="30" transform="rotate(-24 105 105)" stroke={themeMeta.accent} strokeOpacity="0.65" strokeWidth="1.5" />
          <ellipse cx="105" cy="105" rx="88" ry="26" transform="rotate(32 105 105)" stroke={themeMeta.accentSecondary} strokeOpacity="0.55" strokeWidth="1.2" />
          <polygon points="105,54 146,78 146,132 105,156 64,132 64,78" fill={themeMeta.accent} fillOpacity="0.16" stroke={themeMeta.accent} strokeWidth="1.5" />
          <circle cx="105" cy="105" r="18" fill={themeMeta.accent} fillOpacity="0.85" />
        </svg>
      </div>
    );
  }

  return (
    <div
      className="relative h-[320px] w-full sm:h-[420px]"
      aria-label="Interactive 3D Haystack geometric knowledge core"
    >
      <Canvas
        dpr={[1, 1.5]}
        camera={{ position: [0, 0.85, 5.9], fov: 40 }}
        gl={{ antialias: true, alpha: true, powerPreference: "default" }}
      >
        <AestheticKnowledgeCore
          accent={themeMeta.accent}
          secondary={themeMeta.accentSecondary}
          isLight={themeMeta.isLight}
          animate={animationsEnabled}
        />
      </Canvas>
      <span className="pointer-events-none absolute bottom-3 right-4 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-glass)] px-3 py-1 font-mono text-[10px] text-[var(--text-muted)] backdrop-blur-md">
        Drag to orbit
      </span>
    </div>
  );
}
