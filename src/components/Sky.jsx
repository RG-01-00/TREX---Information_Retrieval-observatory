import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

const VERTEX_SHADER = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Procedural atmospheric sky:
// - Day mode: warm paper horizon blending into muted sky blue (#6B8FA8) with slow drifting FBM clouds
// - Night mode: deep ink-blue (#0B1B2B) with twinkling star field, subtle moon halo, and crescent disc
// - Ambient atmospheric cycle lasts 75 seconds (>= 60s requirement)
const FRAGMENT_SHADER = `
  precision highp float;

  uniform float uTime;
  uniform float uNight;
  uniform vec2 uResolution;

  varying vec2 vUv;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbm(vec2 p) {
    float value = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; i++) {
      value += amp * valueNoise(p);
      p = rot * p * 2.04 + vec2(17.1, 31.7);
      amp *= 0.5;
    }
    return value;
  }

  void main() {
    vec2 uv = vUv;
    float aspect = uResolution.x / max(uResolution.y, 1.0);

    // 75-second slow continuous atmospheric breathing cycle
    float cyclePhase = uTime * (6.2831853 / 75.0);
    float breath = 0.5 + 0.5 * sin(cyclePhase);

    // Strict four-color observatory palette in RGB [0..1]
    vec3 colPaper  = vec3(0.957, 0.937, 0.902); // #F4EFE6
    vec3 colInk    = vec3(0.043, 0.106, 0.169); // #0B1B2B
    vec3 colSky    = vec3(0.420, 0.561, 0.659); // #6B8FA8
    vec3 colSignal = vec3(0.910, 0.349, 0.047); // #E8590C

    // --- DAY ATMOSPHERE ---
    vec3 dayZenith = mix(colSky, mix(colSky, colPaper, 0.22), breath * 0.4);
    vec3 dayHorizon = mix(colPaper, mix(colPaper, colSignal, 0.05), breath);
    vec3 dayBase = mix(dayHorizon, dayZenith, smoothstep(0.0, 0.92, uv.y));

    // Slow stratified clouds drifting eastward
    vec2 cloudCoord = vec2(uv.x * aspect * 0.55 - uTime * 0.011, uv.y * 2.4);
    float c1 = fbm(cloudCoord);
    float c2 = fbm(cloudCoord * 1.8 + vec2(uTime * 0.004, 4.2));
    float cloudMask = smoothstep(0.46, 0.78, c1 * 0.68 + c2 * 0.32);
    // Keep upper sky slightly clearer and horizon softer
    cloudMask *= smoothstep(0.04, 0.38, uv.y) * smoothstep(1.0, 0.62, uv.y);
    vec3 dayColor = mix(dayBase, colPaper, cloudMask * 0.62);

    // --- NIGHT ATMOSPHERE ---
    vec3 nightZenith = colInk;
    vec3 nightHorizon = mix(colInk, colSky, 0.18 + 0.06 * breath);
    vec3 nightBase = mix(nightHorizon, nightZenith, smoothstep(0.0, 0.88, uv.y));

    // Subtle high-altitude night veil
    float nightVeil = smoothstep(0.55, 0.85, c1) * 0.07 * smoothstep(0.05, 0.4, uv.y);
    vec3 nightColor = mix(nightBase, colSky, nightVeil);

    // Star field (aspect-corrected grid cells)
    vec2 starGrid = vec2(uv.x * aspect * 28.0, uv.y * 28.0);
    vec2 cellId = floor(starGrid);
    vec2 cellUv = fract(starGrid) - 0.5;
    float rnd = hash21(cellId);
    if (rnd > 0.88 && uv.y > 0.18) {
      vec2 offset = vec2(hash21(cellId + 9.3) - 0.5, hash21(cellId + 21.7) - 0.5) * 0.6;
      float d = length(cellUv - offset);
      float twinkle = 0.65 + 0.35 * sin(uTime * 1.1 + rnd * 62.0);
      float starRadius = mix(0.025, 0.065, fract(rnd * 17.3));
      float star = smoothstep(starRadius, 0.0, d) * twinkle;
      nightColor = mix(nightColor, colPaper, clamp(star * 0.88, 0.0, 0.92));
    }

    // Observatory Moon (right third of sky band, subtle slow vertical arc)
    vec2 moonCenter = vec2(aspect * 0.82, 0.58 + 0.04 * sin(cyclePhase));
    vec2 p = vec2(uv.x * aspect, uv.y);
    float distMoon = length(p - moonCenter);
    float moonRadius = 0.16;
    float moonDisc = smoothstep(moonRadius + 0.012, moonRadius - 0.008, distMoon);

    // Waxing crescent shadow offset
    float shadowDist = length(p - (moonCenter + vec2(0.055, 0.022)));
    float shadowMask = smoothstep(moonRadius * 0.92, moonRadius * 0.82, shadowDist);
    float crescent = clamp(moonDisc - shadowMask * 0.82, 0.0, 1.0);

    // Delicate atmospheric moon halo
    float halo = exp(-distMoon * 4.5) * 0.16;
    nightColor += colSky * halo;
    nightColor = mix(nightColor, colPaper, crescent * 0.92);

    // Blend day & night smoothly
    vec3 finalColor = mix(dayColor, nightColor, uNight);

    // Seamless edge blend into page surface at very bottom of sky band
    float bottomFeather = smoothstep(0.0, 0.14, uv.y);
    vec3 pageSurface = mix(colPaper, colInk, uNight);
    finalColor = mix(pageSurface, finalColor, bottomFeather);

    gl_FragColor = vec4(finalColor, 1.0);
  }
`;

function detectWebGLSupport() {
  try {
    const probeCanvas = document.createElement('canvas');
    const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    if (!gl) {
      return { supported: false, isSoftwareGl: false };
    }
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    const isSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    return { supported: true, isSoftwareGl };
  } catch {
    return { supported: false, isSoftwareGl: false };
  }
}

function StaticSkyFallback({ theme }) {
  const isNight = theme === 'dark';
  return (
    <svg
      viewBox="0 0 1440 132"
      preserveAspectRatio="none"
      className="h-full w-full block"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="nimbus-fallback-sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={isNight ? '#0B1B2B' : '#6B8FA8'} stopOpacity={isNight ? 1 : 0.72} />
          <stop offset="100%" stopColor={isNight ? '#0B1B2B' : '#F4EFE6'} stopOpacity="1" />
        </linearGradient>
      </defs>
      <rect width="1440" height="132" fill="url(#nimbus-fallback-sky)" />

      {isNight ? (
        <g>
          {/* Minimal observatory star field */}
          {[
            [140, 26, 1.2],
            [285, 42, 0.9],
            [420, 20, 1.3],
            [590, 36, 1.0],
            [740, 18, 1.4],
            [895, 48, 0.9],
            [1020, 24, 1.2],
            [1280, 34, 1.0],
            [1365, 22, 1.3],
          ].map(([cx, cy, r], i) => (
            <circle key={i} cx={cx} cy={cy} r={r} fill="#F4EFE6" opacity="0.8" />
          ))}
          {/* Crescent moon */}
          <circle cx="1180" cy="46" r="14" fill="#F4EFE6" opacity="0.92" />
          <circle cx="1186" cy="43" r="12.5" fill="#0B1B2B" />
        </g>
      ) : (
        <g stroke="#F4EFE6" fill="none" opacity="0.65">
          {/* Archival stratus cloud contours */}
          <path d="M 90 66 Q 190 48 295 62 T 510 58" strokeWidth="1.5" />
          <path d="M 640 46 Q 760 32 885 48 T 1120 44" strokeWidth="1.25" />
          <path d="M 980 78 Q 1100 66 1230 74 T 1390 70" strokeWidth="1.25" />
        </g>
      )}

      {/* Minimal meteorological observatory horizon silhouette */}
      <g
        stroke={isNight ? '#6B8FA8' : '#0B1B2B'}
        strokeOpacity={isNight ? 0.35 : 0.22}
        strokeWidth="1"
        fill="none"
      >
        <line x1="0" y1="116" x2="1440" y2="116" />
        {/* Observatory dome & anemometer mast */}
        <path d="M 1188 116 A 22 22 0 0 1 1232 116" />
        <line x1="1210" y1="94" x2="1210" y2="85" />
        <line x1="1254" y1="116" x2="1254" y2="90" />
        <line x1="1248" y1="94" x2="1260" y2="94" />
        {/* Altitude reference ticks along skyline */}
        {[120, 360, 600, 840, 1080, 1320].map((x) => (
          <line key={x} x1={x} y1="116" x2={x} y2="121" />
        ))}
      </g>
    </svg>
  );
}

export default function Sky({ theme }) {
  const mountRef = useRef(null);
  const targetNightRef = useRef(theme === 'dark' ? 1 : 0);
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  useEffect(() => {
    targetNightRef.current = theme === 'dark' ? 1 : 0;
  }, [theme]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return undefined;

    const { supported, isSoftwareGl } = detectWebGLSupport();
    if (!supported) {
      setWebglUnavailable(true);
      return undefined;
    }

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        alpha: false,
        powerPreference: 'low-power',
      });
    } catch {
      setWebglUnavailable(true);
      return undefined;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));

    const width = container.clientWidth || window.innerWidth || 1200;
    const height = container.clientHeight || 120;
    renderer.setSize(width, height, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    renderer.domElement.setAttribute('aria-hidden', 'true');
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    const uniforms = {
      uTime: { value: 0 },
      uNight: { value: targetNightRef.current },
      uResolution: { value: new THREE.Vector2(width, height) },
    };

    const geometry = new THREE.PlaneGeometry(2, 2);
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms,
      depthTest: false,
      depthWrite: false,
    });

    const quad = new THREE.Mesh(geometry, material);
    scene.add(quad);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    let disposed = false;
    let frameId = 0;
    let lastTimestamp = performance.now();
    let elapsed = 0;

    function afterDraw(cb) {
      const gl = renderer.getContext();
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 90);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const status = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (status === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 8);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 85);
        }
      };
      frameId = window.setTimeout(poll, 8);
    }

    function renderFrame(now) {
      if (disposed) return;
      const dt = Math.min((now - lastTimestamp) / 1000, 0.15);
      lastTimestamp = now;

      if (!reducedMotion) {
        elapsed += dt;
      }

      const targetNight = targetNightRef.current;
      if (reducedMotion) {
        uniforms.uNight.value = targetNight;
      } else {
        // Smooth exponential damping when toggling day/night dial
        uniforms.uNight.value = THREE.MathUtils.damp(
          uniforms.uNight.value,
          targetNight,
          2.8,
          dt
        );
      }

      uniforms.uTime.value = elapsed;
      renderer.render(scene, camera);

      if (reducedMotion && Math.abs(uniforms.uNight.value - targetNight) < 0.001) {
        // Wait quietly; theme toggle triggers re-render via observer interval
        frameId = window.setTimeout(() => renderFrame(performance.now()), 250);
        return;
      }

      if (isSoftwareGl) {
        afterDraw(() => renderFrame(performance.now()));
      } else {
        frameId = window.requestAnimationFrame(renderFrame);
      }
    }

    const resizeObserver = new ResizeObserver((entries) => {
      if (disposed) return;
      for (const entry of entries) {
        const w = Math.max(1, Math.round(entry.contentRect.width));
        const h = Math.max(1, Math.round(entry.contentRect.height));
        renderer.setSize(w, h, false);
        uniforms.uResolution.value.set(w, h);
        renderer.render(scene, camera);
      }
    });
    resizeObserver.observe(container);

    renderFrame(performance.now());

    return () => {
      disposed = true;
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(frameId);
      resizeObserver.disconnect();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div
      className="relative w-full h-[104px] obs:h-[124px] overflow-hidden border-b border-[var(--rule)]"
      role="presentation"
    >
      {webglUnavailable ? (
        <StaticSkyFallback theme={theme} />
      ) : (
        <div ref={mountRef} className="w-full h-full" />
      )}
      {/* Subtle archival altitude horizon line */}
      <svg
        viewBox="0 0 1200 16"
        preserveAspectRatio="none"
        className="pointer-events-none absolute inset-x-0 bottom-0 h-4 w-full"
        aria-hidden="true"
      >
        <g stroke="var(--foreground)" strokeOpacity="0.22" strokeWidth="1">
          {[60, 180, 300, 420, 540, 660, 780, 900, 1020, 1140].map((x) => (
            <line key={x} x1={x} y1="16" x2={x} y2={x % 240 === 60 ? '8' : '12'} />
          ))}
        </g>
      </svg>
    </div>
  );
}
