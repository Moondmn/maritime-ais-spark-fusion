<script setup lang="ts">
// Visual diagram: Curved Earth at 37.9°N (Saronic Gulf) + Compass wrap-around 359° -> 1°
</script>

<template>
  <figure class="math-fig">
    <svg
      viewBox="0 0 640 318"
      role="img"
      aria-label="Diagram showing Earth meridian convergence at 37.9 degrees North where 1 degree longitude shrinks from 111.3 km at the equator to 87.8 km, plus the 359 to 1 degree compass wrap-around trap."
    >
      <!-- Panel A: Globe / meridian convergence -->
      <rect x="4" y="4" width="356" height="310" rx="12" class="box" />
      <text x="24" y="34" class="p-title">A · Curved Earth: why 1° lon shrinks</text>

      <!-- Globe sphere -->
      <circle cx="148" cy="176" r="106" class="globe" />
      <!-- Equator -->
      <ellipse cx="148" cy="176" rx="106" ry="22" class="eq" />
      <!-- 37.9°N parallel -->
      <ellipse cx="148" cy="112" rx="83.6" ry="16" class="lat37" />
      <!-- Meridians -->
      <path d="M148 70 C 102 120, 102 232, 148 282" class="merid" />
      <path d="M148 70 C 194 120, 194 232, 148 282" class="merid" />
      <line x1="148" y1="70" x2="148" y2="282" class="merid-c" />

      <!-- Highlighted 1-deg box at equator vs 37.9N -->
      <line x1="120" y1="196" x2="176" y2="196" class="seg-eq" />
      <circle cx="120" cy="196" r="3.5" class="dot-eq" />
      <circle cx="176" cy="196" r="3.5" class="dot-eq" />
      <text x="260" y="182" class="lbl-dim">Equator (0°)</text>
      <text x="260" y="200" class="lbl-num-dim">1° = 111.3 km</text>
      <line x1="180" y1="196" x2="253" y2="196" class="leader-dim" />

      <line x1="128" y1="127" x2="168" y2="127" class="seg-p" />
      <circle cx="128" cy="127" r="4" class="dot-p" />
      <circle cx="168" cy="127" r="4" class="dot-p" />
      <text x="234" y="102" class="lbl-acc">Piraeus (~37.9°N)</text>
      <text x="234" y="121" class="lbl-num-acc">1° lon = 87.8 km</text>
      <text x="234" y="138" class="lbl-warn">−21% narrower!</text>
      <line x1="172" y1="126" x2="228" y2="118" class="leader-acc" />

      <!-- Note at bottom of panel A -->
      <text x="24" y="298" class="note">Scale Δlon by cos(37.9°) ≈ 0.789 · Haversine (R = 6,371 km).</text>

      <!-- Panel B: Compass wrap-around -->
      <rect x="376" y="4" width="260" height="310" rx="12" class="box" />
      <text x="396" y="34" class="p-title">B · Compass wrap trap</text>

      <circle cx="506" cy="166" r="82" class="compass" />
      <text x="506" y="74" text-anchor="middle" class="c-dir-n">0° / 360° N</text>
      <text x="598" y="171" text-anchor="start" class="c-dir">90° E</text>
      <text x="506" y="268" text-anchor="middle" class="c-dir-s">180° S</text>
      <text x="414" y="171" text-anchor="end" class="c-dir">270° W</text>

      <!-- 359 deg and 1 deg dots -->
      <line x1="506" y1="166" x2="494" y2="85" class="vec-a" />
      <line x1="506" y1="166" x2="518" y2="85" class="vec-a" />
      <circle cx="494" cy="85" r="5" class="dot-p" />
      <circle cx="518" cy="85" r="5" class="dot-p" />
      <text x="478" y="92" text-anchor="end" class="lbl-small">359°</text>
      <text x="534" y="92" text-anchor="start" class="lbl-small">1°</text>

      <!-- Wrong naive average (south!) -->
      <line x1="506" y1="166" x2="506" y2="246" class="vec-bad" stroke-dasharray="5 4" />
      <circle cx="506" cy="246" r="5" class="dot-bad" />
      <text x="506" y="220" text-anchor="middle" class="lbl-warn-bg">naive avg = 180°!</text>

      <!-- Right circular average (north!) -->
      <line x1="506" y1="166" x2="506" y2="88" class="vec-good" />
      <text x="506" y="298" text-anchor="middle" class="note">Fix: interpolate in (sin θ, cos θ) space.</text>
    </svg>
  </figure>
</template>

<style scoped>
.math-fig { margin: 0; }
svg { width: 100%; height: auto; display: block; }
.box { fill: var(--surface); stroke: var(--line); stroke-width: 1.2; }
.p-title { font-size: 14.5px; font-weight: 700; fill: var(--text); }
.globe { fill: rgba(94, 200, 242, 0.05); stroke: var(--line-strong); stroke-width: 1.6; }
.eq { fill: none; stroke: var(--faint); stroke-width: 1.3; stroke-dasharray: 4 4; }
.lat37 { fill: rgba(94, 200, 242, 0.08); stroke: var(--accent); stroke-width: 1.8; }
.merid { fill: none; stroke: var(--line-strong); stroke-width: 1.2; }
.merid-c { stroke: var(--line-strong); stroke-width: 1; opacity: 0.7; }
.seg-eq { stroke: var(--muted); stroke-width: 3.5; stroke-linecap: round; }
.dot-eq { fill: var(--muted); }
.seg-p { stroke: var(--accent); stroke-width: 4; stroke-linecap: round; }
.dot-p { fill: var(--accent); stroke: var(--bg); stroke-width: 1.5; }
.dot-bad { fill: var(--warn); stroke: var(--bg); stroke-width: 1.5; }
.leader-dim { stroke: var(--faint); stroke-width: 1; stroke-dasharray: 3 3; }
.leader-acc { stroke: var(--accent); stroke-width: 1.2; }
.lbl-dim { font-size: 11.5px; fill: var(--faint); }
.lbl-num-dim { font-size: 12.5px; fill: var(--muted); font-weight: 600; }
.lbl-acc { font-size: 12px; fill: var(--accent); font-weight: 700; }
.lbl-num-acc { font-size: 13px; fill: var(--text); font-weight: 700; }
.lbl-warn { font-size: 12px; fill: var(--warn); font-weight: 700; }
.compass { fill: rgba(133, 144, 255, 0.04); stroke: var(--line-strong); stroke-width: 1.5; }
.c-dir { font-size: 11.5px; fill: var(--faint); }
.c-dir-n { font-size: 12px; fill: var(--good); font-weight: 700; }
.c-dir-s { font-size: 12px; fill: var(--warn); font-weight: 700; }
.vec-a { stroke: var(--accent); stroke-width: 2; opacity: 0.7; }
.vec-good { stroke: var(--good); stroke-width: 3.5; stroke-linecap: round; }
.vec-bad { stroke: var(--warn); stroke-width: 2.5; }
.lbl-small { font-size: 11.5px; fill: var(--text); font-weight: 650; }
.lbl-warn-bg { font-size: 11.5px; fill: var(--warn); font-weight: 700; }
.note { font-size: 11.5px; fill: var(--muted); }
</style>
