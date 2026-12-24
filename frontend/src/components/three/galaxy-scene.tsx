"use client";

import React, { useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { KnowledgeGraphNode, KnowledgeGraphResponse } from "@/types/api";

function GalaxyInner({
  graph,
  palette,
  accent,
  activeCategory,
  highlightIds,
  selectedId,
  onSelect,
  animate,
  controlsRef,
}: {
  graph: KnowledgeGraphResponse;
  palette: string[];
  accent: string;
  activeCategory: string;
  highlightIds: Set<string>;
  selectedId: string | null;
  onSelect: (node: KnowledgeGraphNode) => void;
  animate: boolean;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
}) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const catColors = useMemo(() => {
    const map: Record<string, string> = {};
    graph.categories.forEach((c, idx) => {
      map[c.name] = palette[idx % palette.length];
    });
    return map;
  }, [graph.categories, palette]);

  const nodeMap = useMemo(() => {
    const m = new Map<string, KnowledgeGraphNode>();
    graph.nodes.forEach((n) => m.set(n.id, n));
    return m;
  }, [graph.nodes]);

  const groupRef = useRef<{ rotation: { y: number } }>(null);
  useFrame((_, delta) => {
    if (animate && groupRef.current && !selectedId && !hoveredId) {
      groupRef.current.rotation.y += Math.min(delta, 0.05) * 0.045;
    }
  });

  return (
    <>
      <ambientLight intensity={0.85} />
      <pointLight position={[14, 12, 12]} intensity={1.35} color="#ffffff" />
      <pointLight position={[-12, -8, -10]} intensity={0.9} color={accent} />

      <group ref={groupRef as never}>
        {/* Keyword overlap edges */}
        {graph.edges.map((edge, idx) => {
          const a = nodeMap.get(edge.source);
          const b = nodeMap.get(edge.target);
          if (!a || !b) return null;
          const visible =
            activeCategory === "All categories" ||
            a.category === activeCategory ||
            b.category === activeCategory;
          if (!visible) return null;
          const isHot =
            (selectedId && (a.id === selectedId || b.id === selectedId)) ||
            (hoveredId && (a.id === hoveredId || b.id === hoveredId)) ||
            (highlightIds.size > 0 && (highlightIds.has(a.id) || highlightIds.has(b.id)));
          return (
            <Line
              key={idx}
              points={[a.position, b.position]}
              color={isHot ? accent : "#94a3b8"}
              lineWidth={isHot ? 1.85 : 0.6}
              transparent
              opacity={isHot ? 0.78 : activeCategory === "All categories" ? 0.14 : 0.25}
            />
          );
        })}

        {/* Document nodes */}
        {graph.nodes.map((node) => {
          const inCat = activeCategory === "All categories" || node.category === activeCategory;
          const isSelected = selectedId === node.id;
          const isHovered = hoveredId === node.id;
          const isHighlighted = highlightIds.has(node.id);
          const color = catColors[node.category] || accent;
          const radius = isSelected ? 0.46 : isHovered ? 0.39 : isHighlighted ? 0.34 : 0.24;
          const opacity = inCat
            ? highlightIds.size > 0 && !isHighlighted && !isSelected
              ? 0.28
              : 0.96
            : 0.1;

          return (
            <mesh
              key={node.id}
              position={node.position}
              onPointerOver={(e) => {
                e.stopPropagation();
                setHoveredId(node.id);
                document.body.style.cursor = "pointer";
              }}
              onPointerOut={() => {
                setHoveredId((cur) => (cur === node.id ? null : cur));
                document.body.style.cursor = "auto";
              }}
              onClick={(e) => {
                e.stopPropagation();
                onSelect(node);
              }}
            >
              <sphereGeometry args={[radius, 16, 16]} />
              <meshStandardMaterial
                color={isSelected ? "#ffffff" : color}
                emissive={isSelected || isHovered || isHighlighted ? color : "#000000"}
                emissiveIntensity={isSelected ? 1.25 : isHovered ? 0.95 : isHighlighted ? 0.7 : 0.25}
                transparent
                opacity={opacity}
                roughness={0.22}
                metalness={0.3}
              />
            </mesh>
          );
        })}
      </group>

      <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.07} />
    </>
  );
}

export function GalaxyScene({
  graph,
  palette,
  accent,
  activeCategory,
  highlightIds,
  selectedId,
  onSelect,
  animate,
  resetSignal,
}: {
  graph: KnowledgeGraphResponse;
  palette: string[];
  accent: string;
  activeCategory: string;
  highlightIds: Set<string>;
  selectedId: string | null;
  onSelect: (node: KnowledgeGraphNode) => void;
  animate: boolean;
  resetSignal: number;
}) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  React.useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.reset();
    }
    return () => {
      document.body.style.cursor = "auto";
    };
  }, [resetSignal]);

  return (
    <Canvas
      dpr={[1, 1.5]}
      camera={{ position: [0, 7, 23], fov: 46 }}
      gl={{ antialias: true, alpha: true }}
    >
      <GalaxyInner
        graph={graph}
        palette={palette}
        accent={accent}
        activeCategory={activeCategory}
        highlightIds={highlightIds}
        selectedId={selectedId}
        onSelect={onSelect}
        animate={animate}
        controlsRef={controlsRef}
      />
    </Canvas>
  );
}
