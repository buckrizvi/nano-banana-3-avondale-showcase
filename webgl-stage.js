/* Zero-Mesh WebGL2 Photographic Relighting, 3D Spotlight & NB3 Split-Reveal Engine
   Drives natural-realism directional Niagara sunlight, bilateral-depth 2.5D parallax
   (clamped <= 0.0085 to eliminate edge tearing), focused interactive 3D spotlight cones
   on real storefront hotspots, and an optional Pitch-Studio 1:1 NB3 Normal/Depth split curtain. */

window.AvondaleRelightCanvas = class AvondaleRelightCanvas {
  constructor(canvas, { platePath, focalX = 0.50, relightStrength = 0.56, parallaxAmt = 0.0082 } = {}) {
    this.canvas = canvas;
    this.platePath = platePath;
    this.focalX = focalX;
    this.relightStrength = relightStrength;
    this.parallaxAmt = parallaxAmt;
    this.ready = false;
    this.failed = false;
    this._drawnOnce = false;

    this.state = {
      pointerX: 0,
      pointerY: 0,
      azDeg: 36,
      elevDeg: 32,
      lightColor: [1.0, 0.91, 0.78],
      intensity: 1.22,
      ambient: 0.52,
      tint: [1.0, 1.0, 1.0],
      spotUv: [0.45, 0.45],
      spotStrength: 0.0,
      splitNormals: 0.0, // 0 = pure photorealistic; 0..1 = split curtain revealing NB3 1:1 normals on right
      nightAmt: 0.0,     // 0 = daylight; 1 = true Niagara twilight with 3D streetlamp & shop window point lights
      goldenAmt: 0.0,    // 0..1 = warm Niagara golden-hour sunset sky & raking glow
      dolly: 1.0,
      time: 0,
    };

    this.gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });

    if (!this.gl) {
      this.failed = true;
      this.fallbackImg();
      return;
    }

    this.initPipeline();
  }

  fallbackImg() {
    const img = document.createElement('img');
    img.src = `${this.platePath}/albedo.jpg`;
    img.alt = '';
    img.className = 'webgl-fallback-img';
    this.canvas.replaceWith(img);
    this.ready = true;
  }

  initPipeline() {
    const gl = this.gl;
    const vsSrc = `#version 300 es
      in vec2 aPos;
      out vec2 vUv;
      void main() {
        vUv = aPos * 0.5 + 0.5;
        vUv.y = 1.0 - vUv.y;
        gl_Position = vec4(aPos, 0.0, 1.0);
      }`;

    const fsSrc = `#version 300 es
      precision highp float;
      in vec2 vUv;
      out vec4 fragColor;

      uniform sampler2D uAlbedo;
      uniform sampler2D uNormal;
      uniform sampler2D uDepth;

      uniform vec2  uCanvasSize;
      uniform float uFocalX;
      uniform vec2  uPointer;
      uniform float uParallaxAmt;
      uniform float uDolly;
      uniform vec3  uLightDir;
      uniform vec3  uLightColor;
      uniform float uLightIntensity;
      uniform float uAmbient;
      uniform vec3  uTint;
      uniform float uRelightStrength;
      uniform vec2  uSpotUv;
      uniform float uSpotStrength;
      uniform float uSplitNormals;
      uniform float uNightAmt;
      uniform float uGoldenAmt;

      // Aspect-fill coverUv with portrait-mobile focal framing & subtle dolly zoom
      vec2 coverUv(vec2 uv) {
        float imgAspect = 16.0 / 9.0;
        float canAspect = max(0.25, uCanvasSize.x / max(1.0, uCanvasSize.y));
        vec2 outUv = uv;
        if (canAspect > imgAspect) {
          float scale = imgAspect / canAspect;
          outUv.y = (uv.y - 0.5) * scale + 0.5;
        } else {
          float scale = canAspect / imgAspect;
          float pivot = mix(0.5, uFocalX, smoothstep(1.35, 0.65, canAspect));
          outUv.x = (uv.x - 0.5) * scale + pivot;
        }
        outUv = (outUv - 0.5) / max(1.0, uDolly) + 0.5;
        return clamp(outUv, 0.002, 0.998);
      }

      // Clamped Parallax Occlusion Mapping (zero foreground seam tearing)
      vec2 parallaxUv(vec2 uv, vec2 shift) {
        const int STEPS = 6;
        float layerD = 1.0 / float(STEPS);
        float curL = 0.0;
        vec2 dUv = shift / float(STEPS);
        vec2 cUv = uv;
        float h = 1.0 - texture(uDepth, clamp(cUv, 0.004, 0.996)).r;
        for (int i = 0; i < STEPS; i++) {
          if (curL >= h) break;
          cUv -= dUv;
          h = 1.0 - texture(uDepth, clamp(cUv, 0.004, 0.996)).r;
          curL += layerD;
        }
        vec2 pUv = cUv + dUv;
        float afterD = h - curL;
        float beforeD = (1.0 - texture(uDepth, clamp(pUv, 0.004, 0.996)).r) - (curL - layerD);
        float w = clamp(afterD / max(afterD - beforeD, 0.0001), 0.0, 1.0);
        return clamp(mix(cUv, pUv, w), 0.004, 0.996);
      }

      // Soft screen-space depth shadow ray-march
      float depthShadow(vec2 uv, float h0, vec3 lDir) {
        float occ = 0.0;
        vec2 stepUv = lDir.xy * 0.0036;
        for (int i = 1; i <= 10; i++) {
          vec2 sUv = uv + stepUv * float(i);
          if (sUv.x < 0.004 || sUv.x > 0.996 || sUv.y < 0.004 || sUv.y > 0.996) break;
          float hs = texture(uDepth, sUv).r;
          float rayH = h0 + lDir.z * float(i) * 0.022;
          float diff = hs - rayH;
          if (diff > 0.018 && diff < 0.22) {
            occ = max(occ, smoothstep(0.018, 0.09, diff) * (1.0 - float(i) / 12.0));
          }
        }
        return 1.0 - occ * 0.42;
      }

      void main() {
        vec2 baseUv = coverUv(vUv);
        vec2 shift = vec2(-uPointer.x, uPointer.y) * uParallaxAmt;
        vec2 uv = parallaxUv(baseUv, shift);

        vec3 albedo = texture(uAlbedo, uv).rgb;
        vec3 nTex = texture(uNormal, uv).rgb;
        vec3 N = normalize(nTex * 2.0 - 1.0);
        float h = texture(uDepth, uv).r;

        vec3 L = normalize(uLightDir);
        vec3 V = normalize(vec3(-uPointer.x * 0.22, uPointer.y * 0.22, 1.0));
        vec3 H = normalize(L + V);

        float NdotL = max(dot(N, L), 0.0);
        float shadow = depthShadow(uv, h, L);

        // Localized warm architectural 3D spotlight cone when a storefront hotspot is active
        vec2 aspectDelta = (uv - uSpotUv) * vec2(16.0 / 9.0, 1.0);
        float dist = length(aspectDelta);
        float spotCone = exp(-dist * dist * 13.5);
        vec3 spotDir = normalize(vec3((uSpotUv.x - uv.x) * 2.2, (uv.y - uSpotUv.y) * 2.2, 0.65));
        float spotNdotL = max(dot(N, spotDir), 0.0);
        float spotSpec = pow(max(dot(N, normalize(spotDir + V)), 0.0), 42.0);

        float luma = dot(albedo, vec3(0.299, 0.587, 0.114));
        float specMask = smoothstep(0.14, 0.80, luma);
        float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.30 * specMask * shadow;
        float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.14 * NdotL;

        vec3 relit = albedo * (uAmbient + NdotL * uLightIntensity * shadow * uLightColor)
                   + (spec + rim) * uLightColor;

        // Apply subtle warm spotlight boost around active beacon
        if (uSpotStrength > 0.01) {
          float focusDim = mix(1.0, 0.78 + 0.34 * spotCone, uSpotStrength);
          vec3 spotGlow = (albedo * spotNdotL * 0.40 + vec3(1.0, 0.94, 0.82) * spotSpec * 0.30) * spotCone * uSpotStrength;
          relit = relit * focusDim + spotGlow;
        }

        vec3 natural = mix(albedo * uTint, relit, uRelightStrength);

        // Detect bright upper sky regions so twilight & golden hour transform the real sky convincingly
        float blueBias = smoothstep(-0.04, 0.14, albedo.b - albedo.r * 0.92);
        float upperZone = smoothstep(0.46, 0.14, uv.y);
        float skyMask = smoothstep(0.68, 0.88, luma) * upperZone * clamp(blueBias + smoothstep(0.90, 0.98, luma), 0.0, 1.0);

        // Golden-hour warm sunset sky wash
        if (uGoldenAmt > 0.01) {
          vec3 sunsetSky = mix(vec3(0.46, 0.58, 0.78), vec3(0.98, 0.76, 0.52), smoothstep(0.0, 0.34, uv.y));
          natural = mix(natural, sunsetSky, skyMask * uGoldenAmt * 0.55);
        }

        // True Niagara Twilight / Night 3D Relighting (deep navy sky + 3D normal-mapped streetlamp & shop window spill!)
        if (uNightAmt > 0.01) {
          // Cool twilight ambient darkening on exterior surfaces & trees
          vec3 nightBase = natural * vec3(0.28, 0.35, 0.52);

          // 3D Point Light 1: Real Vintage Streetlamp at (0.87, 0.27) raking clapboard & M&M/LCBO normals
          vec2 lampPos = vec2(0.87, 0.27);
          vec2 dLamp = (uv - lampPos) * vec2(16.0 / 9.0, 1.0);
          float lampAtten = exp(-dot(dLamp, dLamp) * 3.8);
          vec3 lampDir = normalize(vec3((lampPos.x - uv.x) * 2.4, (uv.y - lampPos.y) * 2.4, 0.42));
          float lampDiff = max(dot(N, lampDir), 0.18);
          float lampSpec = pow(max(dot(N, normalize(lampDir + V)), 0.0), 26.0) * specMask;
          vec3 lampCol = vec3(1.0, 0.76, 0.40);
          vec3 lampLight = (albedo * lampDiff * 1.15 + lampSpec * 0.55) * lampCol * lampAtten;

          // 3D Point Light 2: Warm Illuminated Avondale Storefront Window & Glass Entrance (0.43, 0.67)
          vec2 shopPos = vec2(0.43, 0.67);
          vec2 dShop = (uv - shopPos) * vec2(16.0 / 9.0, 1.0);
          float shopAtten = exp(-dot(dShop, dShop) * 4.4);
          vec3 shopDir = normalize(vec3((shopPos.x - uv.x) * 2.0, (uv.y - shopPos.y) * 2.0, 0.45));
          float shopDiff = max(dot(N, shopDir), 0.22);
          vec3 shopCol = vec3(1.0, 0.78, 0.46);
          vec3 shopLight = albedo * shopDiff * 1.05 * shopCol * shopAtten;

          // Subtle illuminated Avondale sign box glow at night (uv.x 0.21..0.55, uv.y 0.32..0.46)
          float signMask = smoothstep(0.19, 0.23, uv.x) * smoothstep(0.57, 0.53, uv.x)
                         * smoothstep(0.30, 0.35, uv.y) * smoothstep(0.48, 0.44, uv.y);
          vec3 signGlow = albedo * vec3(1.05, 0.96, 0.86) * signMask * 0.58;

          // Suppress bright daytime reflections on the glass entrance doors in night mode
          float doorGlass = smoothstep(0.38, 0.40, uv.x) * smoothstep(0.56, 0.54, uv.x)
                          * smoothstep(0.54, 0.57, uv.y) * smoothstep(0.92, 0.89, uv.y);
          vec3 warmDoorGlass = mix(nightBase, albedo * vec3(0.28, 0.22, 0.17) + vec3(0.20, 0.13, 0.05), 0.84);

          vec3 nightScene = mix(nightBase, warmDoorGlass, doorGlass) + lampLight + shopLight + signGlow;

          // Deep Niagara twilight indigo sky
          vec3 twilightSky = mix(vec3(0.04, 0.07, 0.18), vec3(0.11, 0.16, 0.30), smoothstep(0.0, 0.40, uv.y));
          nightScene = mix(nightScene, twilightSky, skyMask);

          natural = mix(natural, nightScene, uNightAmt);
        }

        natural = natural / (1.0 + max(vec3(0.0), natural - 0.94) * 0.42);
        vec3 finalCol = clamp(natural, 0.0, 1.0);

        // Optional Pitch-Studio 1:1 Nano Banana 3 Normal/Depth split reveal curtain (off by default)
        if (uSplitNormals > 0.005) {
          float splitX = 1.0 - uSplitNormals;
          if (vUv.x > splitX) {
            // Subtle sculptural normal-map + depth-contour visualization
            vec3 nVis = mix(nTex, vec3(h * 0.88 + 0.12), 0.18);
            finalCol = mix(finalCol, nVis, smoothstep(splitX, splitX + 0.006, vUv.x));
          }
          // Crisp architectural hairline divider
          float line = 1.0 - smoothstep(0.0, 0.0028, abs(vUv.x - splitX));
          finalCol = mix(finalCol, vec3(1.0, 0.82, 0.32), line * 0.95);
        }

        fragColor = vec4(finalCol, 1.0);
      }`;

    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };

    try {
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      this.prog = prog;
      gl.useProgram(prog);

      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, 'aPos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

      this.u = {
        albedo: gl.getUniformLocation(prog, 'uAlbedo'),
        normal: gl.getUniformLocation(prog, 'uNormal'),
        depth: gl.getUniformLocation(prog, 'uDepth'),
        canvasSize: gl.getUniformLocation(prog, 'uCanvasSize'),
        focalX: gl.getUniformLocation(prog, 'uFocalX'),
        pointer: gl.getUniformLocation(prog, 'uPointer'),
        parallaxAmt: gl.getUniformLocation(prog, 'uParallaxAmt'),
        dolly: gl.getUniformLocation(prog, 'uDolly'),
        lightDir: gl.getUniformLocation(prog, 'uLightDir'),
        lightColor: gl.getUniformLocation(prog, 'uLightColor'),
        lightIntensity: gl.getUniformLocation(prog, 'uLightIntensity'),
        ambient: gl.getUniformLocation(prog, 'uAmbient'),
        tint: gl.getUniformLocation(prog, 'uTint'),
        relightStrength: gl.getUniformLocation(prog, 'uRelightStrength'),
        spotUv: gl.getUniformLocation(prog, 'uSpotUv'),
        spotStrength: gl.getUniformLocation(prog, 'uSpotStrength'),
        splitNormals: gl.getUniformLocation(prog, 'uSplitNormals'),
        nightAmt: gl.getUniformLocation(prog, 'uNightAmt'),
        goldenAmt: gl.getUniformLocation(prog, 'uGoldenAmt'),
      };
      gl.uniform1i(this.u.albedo, 0);
      gl.uniform1i(this.u.normal, 1);
      gl.uniform1i(this.u.depth, 2);
    } catch (err) {
      console.warn('WebGL2 init fallback:', err);
      this.failed = true;
      this.fallbackImg();
    }
  }

  async loadPlate(platePath) {
    this.platePath = platePath;
    if (this.failed) return;
    const gl = this.gl;

    const loadTex = (url, unit) =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => {
          gl.activeTexture(gl.TEXTURE0 + unit);
          const tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
          resolve(tex);
        };
        img.onerror = reject;
        img.src = url;
      });

    try {
      const [t0, t1, t2] = await Promise.all([
        loadTex(`${platePath}/albedo.jpg`, 0),
        loadTex(`${platePath}/normals.webp`, 1),
        loadTex(`${platePath}/depth.webp`, 2),
      ]);
      this.textures = [t0, t1, t2];
      this.ready = true;
      this.render();
    } catch (err) {
      console.warn('Texture load fallback:', err);
      this.failed = true;
      this.fallbackImg();
    }
  }

  setState(patch) {
    Object.assign(this.state, patch);
    if (this.ready && !this.failed) this.render();
  }

  render() {
    if (!this.ready || this.failed || !this.gl) return;
    const gl = this.gl;
    const isCapture = new URLSearchParams(location.search).get('screenshot') === '1';
    const maxW = isCapture ? 1280 : 1440;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    if (this._drawnOnce && (rect.width < 2 || rect.height < 2 || rect.bottom < -160 || rect.top > window.innerHeight + 160)) {
      return;
    }
    this._drawnOnce = true;
    const cssW = Math.max(1, rect.width || this.canvas.clientWidth || 1280);
    const cssH = Math.max(1, rect.height || this.canvas.clientHeight || 720);
    const scale = Math.min(dpr, maxW / cssW);
    const w = Math.max(2, Math.round(cssW * scale));
    const h = Math.max(2, Math.round(cssH * scale));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(this.prog);

    const az = (this.state.azDeg * Math.PI) / 180;
    const el = (this.state.elevDeg * Math.PI) / 180;
    const lx = Math.cos(el) * Math.cos(az);
    const ly = Math.cos(el) * Math.sin(az);
    const lz = Math.sin(el);

    gl.uniform2f(this.u.canvasSize, w, h);
    gl.uniform1f(this.u.focalX, this.focalX);
    gl.uniform2f(this.u.pointer, this.state.pointerX, this.state.pointerY);
    gl.uniform1f(this.u.parallaxAmt, this.parallaxAmt);
    gl.uniform1f(this.u.dolly, this.state.dolly || 1.0);
    gl.uniform3f(this.u.lightDir, lx, ly, lz);
    gl.uniform3fv(this.u.lightColor, this.state.lightColor);
    gl.uniform1f(this.u.lightIntensity, this.state.intensity);
    gl.uniform1f(this.u.ambient, this.state.ambient);
    gl.uniform3fv(this.u.tint, this.state.tint);
    gl.uniform1f(this.u.relightStrength, this.relightStrength);
    gl.uniform2fv(this.u.spotUv, this.state.spotUv);
    gl.uniform1f(this.u.spotStrength, this.state.spotStrength);
    gl.uniform1f(this.u.splitNormals, this.state.splitNormals);
    gl.uniform1f(this.u.nightAmt, this.state.nightAmt || 0.0);
    gl.uniform1f(this.u.goldenAmt, this.state.goldenAmt || 0.0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
};
