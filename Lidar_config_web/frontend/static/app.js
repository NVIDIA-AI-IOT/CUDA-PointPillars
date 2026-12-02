/* Lidar Config Web — viewer + config editors + 1 FPS playback */
(() => {
  "use strict";

  const DEG = Math.PI / 180;
  const FPS_MS = 1000;

  const state = {
    config: null,
    frames: [],
    currentId: null,
    standardId: null,
    playing: false,
    playTimer: null,
    prefetch: null,
    originalPositions: null,
    pointCloud: null,
    roiHelper: null,
    roiFill: null,
    defaultBoxHelper: null,
    lineHelpers: [],
  };

  // 与 web_show/index.html addDefaultBox 一致：固定参考框，不入配置、不可改
  const DEFAULT_REF_BOX = {
    x: 34.56,
    y: 0,
    z: -3,
    w: 69.12,
    l: 79.36,
    h: 4,
    rt: 0,
  };

  let scene, camera, renderer, controls, grid;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => [...document.querySelectorAll(sel)];

  function setStatus(msg, kind = "") {
    const el = $("#status");
    if (el) {
      el.textContent = msg || "";
      el.className = "status" + (kind ? " " + kind : "");
    }
    const elFrames = $("#statusFrames");
    if (elFrames) {
      elFrames.textContent = msg || "";
      elFrames.className = "status" + (kind ? " " + kind : "");
    }
    $("#footerMeta").textContent = msg || "就绪";
  }

  function showSeedNotice(msg) {
    const el = $("#seedNotice");
    if (!el) return;
    el.textContent = msg || "";
    el.hidden = !msg;
    if (msg) setStatus(msg, "err");
  }

  function updateStandardStatus() {
    const el = $("#standardStatus");
    const banner = $("#configBannerText");
    if (state.standardId == null) {
      if (el) el.textContent = "尚未选定";
      if (banner) banner.textContent = "尚未选定标准帧 · 请先返回选帧页";
    } else {
      if (el) el.textContent = `已锁定 · #${state.standardId}`;
      if (banner) banner.textContent = `标准帧 #${state.standardId} · 青=检测ROI · 绿=默认参考框（只读）`;
    }
    updateFrameStats();
    updateMeter();
  }

  function updateFrameStats() {
    const n = state.frames.length;
    const cur = state.frames.find((f) => f.id === state.currentId);
    const pts = cur ? cur.points : (state.frames[0] && state.frames[0].points);
    const sf = $("#statFrames");
    const sp = $("#statPoints");
    const ss = $("#statStd");
    if (sf) sf.textContent = n ? String(n) : "—";
    if (sp) sp.textContent = pts != null ? String(pts) : "—";
    if (ss) ss.textContent = state.standardId == null ? "—" : `#${state.standardId}`;
  }

  function getTheme() {
    const t = document.documentElement.getAttribute("data-theme");
    return t === "day" ? "day" : "night";
  }

  function getViewerBgHex() {
    return getTheme() === "day" ? 0x1a2230 : 0x0e141c;
  }

  function applyTheme(theme) {
    const next = theme === "day" ? "day" : "night";
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("lidar-theme", next);
    } catch (e) {}
    const label = $("#themeLabel");
    if (label) label.textContent = next === "day" ? "白天" : "黑夜";
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", next === "day" ? "#e8eef6" : "#121820");
    }
    if (scene) {
      scene.background = new THREE.Color(getViewerBgHex());
    }
  }

  function toggleTheme() {
    applyTheme(getTheme() === "night" ? "day" : "night");
  }

  function buildMeterBars() {
    const host = $("#meterBars");
    if (!host) return;
    host.innerHTML = "";
  }

  function updateMeter() {
    const left = $("#meterLeft");
    const right = $("#meterRight");
    const mode = $("#sourceMode") ? $("#sourceMode").value : "live";
    const modeLabel = mode === "live" ? "在线雷达" : "本地文件";
    const n = state.frames.length;
    if (left) {
      left.textContent = n
        ? `数据源 · ${modeLabel} · ${n} 帧`
        : `数据源 · ${modeLabel} · 空闲`;
    }
    if (right) {
      const cur = state.currentId == null ? "—" : `#${state.currentId}`;
      right.textContent = `当前 · ${cur} · 1 FPS`;
    }
  }

  async function switchPage(page) {
    const app = $("#app");
    app.dataset.page = page;
    $$(".tab").forEach((t) => {
      t.setAttribute("aria-selected", String(t.getAttribute("data-page") === page));
    });

    if (page === "config") {
      pausePlay();
      clearHelpers();
      if (state.standardId == null) {
        setStatus("请先在「选帧播放」页设定标准帧", "err");
      } else {
        try {
          if (state.currentId !== state.standardId || !state.pointCloud) {
            await showFrame(state.standardId, { fit: true });
          } else {
            applyExtrinsic();
            updateHelpers();
            fitConfigView();
          }
          setStatus(`正在配置 · 标准帧 #${state.standardId}`, "ok");
        } catch (e) {
          setStatus(String(e.message || e), "err");
        }
      }
      updateStandardStatus();
      requestAnimationFrame(() => requestAnimationFrame(() => onResize()));
      scheduleRestoreView();
    } else if (page === "frames") {
      clearHelpers();
      updateStandardStatus();
      requestAnimationFrame(() => requestAnimationFrame(() => onResize()));
    }
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      cache: "no-store",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail || JSON.stringify(j);
      } catch (_) {}
      throw new Error(detail);
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      const data = await res.json();
      // Attach response headers for callers that need provenance (e.g. local config path).
      if (data && typeof data === "object" && !Array.isArray(data)) {
        const src = res.headers.get("X-Config-Path");
        if (src) data.__source_path = src;
      }
      return data;
    }
    return res;
  }

  function stripMeta(cfg) {
    if (!cfg || typeof cfg !== "object") return cfg;
    const { __source_path, ...rest } = cfg;
    return rest;
  }

  function getByPath(obj, path) {
    return path.split(".").reduce((o, k) => (o == null ? o : o[k]), obj);
  }

  function setByPath(obj, path, value) {
    const keys = path.split(".");
    let cur = obj;
    for (let i = 0; i < keys.length - 1; i++) {
      if (cur[keys[i]] == null || typeof cur[keys[i]] !== "object") cur[keys[i]] = {};
      cur = cur[keys[i]];
    }
    cur[keys[keys.length - 1]] = value;
  }

  function bindLineFields() {
    const host = $("#lineFields");
    host.innerHTML = "";
    const specs = [
      ["speed_line", "测速线"],
      ["line1", "车道线1"],
      ["line2", "车道线2"],
    ];
    const comps = [
      ["start_x", "起点X"],
      ["start_y", "起点Y"],
      ["start_z", "起点Z"],
      ["end_x", "终点X"],
      ["end_y", "终点Y"],
      ["end_z", "终点Z"],
    ];
    for (const [key, label] of specs) {
      for (const [c, cLabel] of comps) {
        const wrap = document.createElement("div");
        wrap.className = "field";
        wrap.innerHTML = `<label>${label} · ${cLabel}</label><input data-path="${key}.${c}" type="number" step="0.1" />`;
        host.appendChild(wrap);
      }
    }
  }

  function fillFormFromConfig() {
    $$("[data-path]").forEach((el) => {
      const path = el.getAttribute("data-path");
      const v = getByPath(state.config, path);
      if (el.tagName === "SELECT") {
        el.value = String(v);
      } else if (typeof v === "boolean") {
        el.value = String(v);
      } else if (v != null && v !== "") {
        el.value = v;
      } else if (el.type === "number") {
        el.value = "";
      }
    });
  }

  function readFormIntoConfig() {
    $$("[data-path]").forEach((el) => {
      const path = el.getAttribute("data-path");
      let v = el.value;
      if (el.tagName === "SELECT" && (v === "true" || v === "false")) {
        v = v === "true";
      } else if (el.type === "number") {
        v = v === "" ? 0 : Number(v);
      }
      setByPath(state.config, path, v);
    });
  }

  function initViewer() {
    const host = $("#viewer");
    const w = host.clientWidth || 800;
    const h = host.clientHeight || 480;
    scene = new THREE.Scene();
    scene.background = new THREE.Color(getViewerBgHex());

    const aspect = w / h;
    const view = 36;
    camera = new THREE.OrthographicCamera(-view * aspect, view * aspect, view, -view, 0.1, 5000);
    camera.position.set(28, 28, 24);
    camera.up.set(0, 0, 1);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    host.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.3;

    grid = new THREE.GridHelper(120, 24, 0x4a5a70, 0x2e3a4a);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
    const axes = new THREE.AxesHelper(5);
    scene.add(axes);

    window.addEventListener("resize", onResize);
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => onResize());
      ro.observe(host);
    }
    requestAnimationFrame(() => onResize());
    animate();
  }

  function onResize() {
    const host = $("#viewer");
    if (!renderer || !camera || !host) return;
    const w = Math.max(host.clientWidth || 0, 2);
    const h = Math.max(host.clientHeight || 0, 2);
    const aspect = w / h;
    // 保持当前有效视野：视锥半高已含滚轮 zoom 的烘焙结果，勿重置 camera.zoom
    const halfH = Math.abs(camera.top - camera.bottom) / 2 || 60;
    camera.left = -halfH * aspect;
    camera.right = halfH * aspect;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  function animate() {
    requestAnimationFrame(animate);
    if (controls) controls.update();
    if (renderer && scene && camera) renderer.render(scene, camera);
  }

  function disposePoints() {
    if (state.pointCloud) {
      scene.remove(state.pointCloud);
      state.pointCloud.geometry.dispose();
      state.pointCloud.material.dispose();
      state.pointCloud = null;
    }
    state.originalPositions = null;
  }

  function intensityColor(i) {
    const t = Math.max(0, Math.min(1, i / 255));
    return new THREE.Color().setHSL(0.66 * (1 - t), 0.85, 0.45 + 0.2 * t);
  }

  function parseBin(buffer) {
    const f32 = new Float32Array(buffer);
    const n = Math.floor(f32.length / 4);
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      positions[i * 3] = f32[o];
      positions[i * 3 + 1] = f32[o + 1];
      positions[i * 3 + 2] = f32[o + 2];
      const c = intensityColor(f32[o + 3]);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    return { positions, colors, count: n };
  }

  function fitCamera(box) {
    if (!box) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 1);
    const aspect = renderer.domElement.clientWidth / renderer.domElement.clientHeight || 1;
    // tighter frustum → larger point cloud in viewport (was 1.4)
    const viewSize = maxDim * 0.72;
    camera.zoom = 1;
    camera.left = -viewSize * aspect;
    camera.right = viewSize * aspect;
    camera.top = viewSize;
    camera.bottom = -viewSize;
    camera.near = 0.1;
    camera.far = Math.max(2000, maxDim * 20);
    camera.updateProjectionMatrix();
    const dist = maxDim * 0.85;
    camera.position.set(center.x + dist, center.y + dist, center.z + dist * 0.75);
    controls.target.copy(center);
    controls.update();
  }

  function getRoiBoundingBox() {
    if (!state.config) return null;
    const cx = Number(state.config.center_x) || 0;
    const cy = Number(state.config.center_y) || 0;
    const cz = Number(state.config.center_z) || 0;
    const rx = Math.max(Number(state.config.range_x) || 1, 0.1);
    const ry = Math.max(Number(state.config.range_y) || 1, 0.1);
    const rz = Math.max(Number(state.config.range_z) || 1, 0.1);
    const yaw = (Number(state.config.ry) || 0) * DEG;
    const cos = Math.cos(yaw);
    const sin = Math.sin(yaw);
    const corners = [];
    for (const sx of [-rx, rx]) {
      for (const sy of [-ry, ry]) {
        for (const sz of [-rz/2, rz/2]) {
          const x = cx + cos * sx - sin * sy;
          const y = cy + sin * sx + cos * sy;
          const z = cz + sz;
          corners.push(new THREE.Vector3(x, y, z));
        }
      }
    }
    return new THREE.Box3().setFromPoints(corners);
  }

  function getDefaultRefBoxBounds() {
    const { x, y, z, w, l, h, rt } = DEFAULT_REF_BOX;
    const hw = w * 0.5;
    const hl = l * 0.5;
    const yaw = rt * DEG;
    const cos = Math.cos(yaw);
    const sin = Math.sin(yaw);
    const corners = [];
    for (const sx of [-hw, hw]) {
      for (const sy of [-hl, hl]) {
        for (const sz of [0, h]) {
          corners.push(new THREE.Vector3(
            x + cos * sx - sin * sy,
            y + sin * sx + cos * sy,
            z + sz
          ));
        }
      }
    }
    return new THREE.Box3().setFromPoints(corners);
  }

  function fitConfigView({ force = false } = {}) {
    if (!force && restoreSavedView()) return;
    const box = new THREE.Box3();
    let has = false;
    if (state.pointCloud) {
      state.pointCloud.geometry.computeBoundingBox();
      if (state.pointCloud.geometry.boundingBox) {
        box.copy(state.pointCloud.geometry.boundingBox);
        has = true;
      }
    }
    const roiBox = getRoiBoundingBox();
    if (roiBox && !roiBox.isEmpty()) {
      if (has) box.union(roiBox);
      else {
        box.copy(roiBox);
        has = true;
      }
    }
    const refBox = getDefaultRefBoxBounds();
    if (refBox && !refBox.isEmpty()) {
      if (has) box.union(refBox);
      else {
        box.copy(refBox);
        has = true;
      }
    }
    if (has) fitCamera(box);
  }

  const VIEW_STORAGE_KEY = "lidar-config-view";

  function readSavedView() {
    try {
      const raw = localStorage.getItem(VIEW_STORAGE_KEY);
      if (!raw) return null;
      const v = JSON.parse(raw);
      if (!v || typeof v.halfH !== "number" || !Number.isFinite(v.halfH)) return null;
      if (typeof v.px !== "number" || typeof v.tx !== "number") return null;
      return v;
    } catch (e) {
      return null;
    }
  }

  function saveCurrentView() {
    if (!camera || !controls) return false;
    const frustumHalfH = Math.abs(camera.top - camera.bottom) / 2;
    const zoom = Number(camera.zoom);
    const z = Number.isFinite(zoom) && zoom > 1e-6 ? zoom : 1;
    // 滚轮缩放改的是 camera.zoom：存「有效视野」并统一成 zoom=1，避免恢复后被默认 zoom 冲掉
    const halfH = frustumHalfH / z;
    if (!Number.isFinite(halfH) || halfH <= 0) return false;
    const payload = {
      px: camera.position.x,
      py: camera.position.y,
      pz: camera.position.z,
      tx: controls.target.x,
      ty: controls.target.y,
      tz: controls.target.z,
      halfH,
      zoom: 1,
      near: camera.near,
      far: camera.far,
      up: [camera.up.x, camera.up.y, camera.up.z],
      // 兼容排查：同时记下原始 zoom
      _rawZoom: z,
      _rawHalfH: frustumHalfH,
    };
    try {
      localStorage.setItem(VIEW_STORAGE_KEY, JSON.stringify(payload));
      return true;
    } catch (e) {
      return false;
    }
  }

  function restoreSavedView() {
    const v = readSavedView();
    if (!v || !camera || !controls) return false;
    const host = $("#viewer");
    let aspect = 1;
    if (host && host.clientWidth > 1 && host.clientHeight > 1) {
      aspect = host.clientWidth / host.clientHeight;
    } else if (renderer && renderer.domElement) {
      const w = renderer.domElement.clientWidth;
      const h = renderer.domElement.clientHeight;
      if (w > 1 && h > 1) aspect = w / h;
    }

    // 旧存档：halfH=视锥半高 + zoom；新存档：halfH 已是有效视野、zoom=1
    let halfH = v.halfH;
    let zoom = Number.isFinite(v.zoom) && v.zoom > 1e-6 ? v.zoom : 1;
    if (zoom !== 1) {
      halfH = halfH / zoom;
      zoom = 1;
    }
    halfH = Math.max(halfH, 0.05);

    camera.position.set(v.px, v.py, v.pz);
    if (Array.isArray(v.up) && v.up.length === 3) {
      camera.up.set(v.up[0], v.up[1], v.up[2]);
    } else {
      camera.up.set(0, 0, 1);
    }
    controls.target.set(v.tx, v.ty, v.tz);
    camera.zoom = 1;
    camera.left = -halfH * aspect;
    camera.right = halfH * aspect;
    camera.top = halfH;
    camera.bottom = -halfH;
    camera.near = v.near || 0.1;
    camera.far = v.far || 5000;
    camera.updateProjectionMatrix();
    controls.update();
    return true;
  }

  function clearSavedView() {
    try {
      localStorage.removeItem(VIEW_STORAGE_KEY);
    } catch (e) {}
  }

  /** 布局稳定后再恢复（正交相机依赖 zoom，且需等视口有尺寸） */
  function scheduleRestoreView() {
    if (!readSavedView()) return;
    const apply = () => {
      if ($("#app") && $("#app").dataset.page === "config") restoreSavedView();
    };
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        apply();
        setTimeout(apply, 50);
        setTimeout(apply, 200);
      });
    });
  }

  function applyExtrinsic() {
    if (!state.pointCloud || !state.originalPositions) return;
    const L = state.config.lidar || {};
    const roll = (Number(L.roll) || 0) * DEG;
    const pitch = (Number(L.pitch) || 0) * DEG;
    const yaw = (Number(L.yaw) || 0) * DEG;
    const tx = Number(L.x) || 0;
    const ty = Number(L.y) || 0;
    const tz = Number(L.z) || 0;

    const cx = Math.cos(roll), sx = Math.sin(roll);
    const cy = Math.cos(pitch), sy = Math.sin(pitch);
    const cz = Math.cos(yaw), sz = Math.sin(yaw);
    // R = Rz * Ry * Rx
    const r00 = cz * cy;
    const r01 = cz * sy * sx - sz * cx;
    const r02 = cz * sy * cx + sz * sx;
    const r10 = sz * cy;
    const r11 = sz * sy * sx + cz * cx;
    const r12 = sz * sy * cx - cz * sx;
    const r20 = -sy;
    const r21 = cy * sx;
    const r22 = cy * cx;

    const src = state.originalPositions;
    const dst = state.pointCloud.geometry.attributes.position.array;
    const n = src.length / 3;
    for (let i = 0; i < n; i++) {
      const x = src[i * 3], y = src[i * 3 + 1], z = src[i * 3 + 2];
      dst[i * 3] = r00 * x + r01 * y + r02 * z + tx;
      dst[i * 3 + 1] = r10 * x + r11 * y + r12 * z + ty;
      dst[i * 3 + 2] = r20 * x + r21 * y + r22 * z + tz;
    }
    state.pointCloud.geometry.attributes.position.needsUpdate = true;
    state.pointCloud.geometry.computeBoundingBox();
  }

  function clearHelpers() {
    if (state.roiHelper) {
      scene.remove(state.roiHelper);
      state.roiHelper.geometry.dispose();
      state.roiHelper.material.dispose();
      state.roiHelper = null;
    }
    if (state.roiFill) {
      scene.remove(state.roiFill);
      state.roiFill.geometry.dispose();
      state.roiFill.material.dispose();
      state.roiFill = null;
    }
    if (state.defaultBoxHelper) {
      scene.remove(state.defaultBoxHelper);
      state.defaultBoxHelper.geometry.dispose();
      state.defaultBoxHelper.material.dispose();
      state.defaultBoxHelper = null;
    }
    for (const h of state.lineHelpers) {
      scene.remove(h);
      h.geometry.dispose();
      h.material.dispose();
    }
    state.lineHelpers = [];
  }

  /** 与 web_show createBoxMesh 一致：x,y,z 为底面中心，w/l/h 为全尺寸，rt 为度 */
  function createDefaultRefBoxMesh() {
    const { x, y, z, w, l, h, rt } = DEFAULT_REF_BOX;
    const hw = w * 0.5;
    const hl = l * 0.5;
    const yaw = rt * DEG;
    const cosr = Math.cos(yaw);
    const sinr = Math.sin(yaw);
    const rot = (px, py) => ({
      x: px * cosr - py * sinr,
      y: px * sinr + py * cosr,
    });
    const p0 = rot(-hw, -hl);
    const p1 = rot(hw, -hl);
    const p2 = rot(hw, hl);
    const p3 = rot(-hw, hl);
    const z0 = z;
    const z1 = z + h;
    const corners = [
      [x + p0.x, y + p0.y, z0],
      [x + p1.x, y + p1.y, z0],
      [x + p2.x, y + p2.y, z0],
      [x + p3.x, y + p3.y, z0],
      [x + p0.x, y + p0.y, z1],
      [x + p1.x, y + p1.y, z1],
      [x + p2.x, y + p2.y, z1],
      [x + p3.x, y + p3.y, z1],
    ];
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const vertices = [];
    for (const [a, b] of edges) {
      vertices.push(...corners[a], ...corners[b]);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
    const material = new THREE.LineBasicMaterial({
      color: 0x00ff66,
      transparent: true,
      opacity: 0.85,
      depthTest: false,
    });
    const mesh = new THREE.LineSegments(geometry, material);
    mesh.renderOrder = 8;
    return mesh;
  }

  function updateHelpers() {
    clearHelpers();
    if (!state.config || !scene) return;
    if ($("#app") && $("#app").dataset.page !== "config") return;

    // 固定参考框（web_show 默认框体）— 仅展示
    state.defaultBoxHelper = createDefaultRefBoxMesh();
    scene.add(state.defaultBoxHelper);

    const cx = Number(state.config.center_x) || 0;
    const cy = Number(state.config.center_y) || 0;
    const cz = Number(state.config.center_z) || 0;
    const rx = Math.max(Number(state.config.range_x) || 1, 0.05);
    const ry = Math.max(Number(state.config.range_y) || 1, 0.05);
    const rz = Math.max(Number(state.config.range_z) || 1, 0.05);
    const yaw = (Number(state.config.ry) || 0) * DEG;
    // center_z 为框几何中心Z；框范围 [center_z - range_z/2, center_z + range_z/2]
    const geo = new THREE.BoxGeometry(rx * 2, ry * 2, rz);
    const edges = new THREE.EdgesGeometry(geo);
    geo.dispose();
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x5ee0ff,
      depthTest: false,
      transparent: true,
      opacity: 0.95,
    });
    state.roiHelper = new THREE.LineSegments(edges, edgeMat);
    state.roiHelper.position.set(cx, cy, cz);
    state.roiHelper.rotation.z = yaw;
    state.roiHelper.renderOrder = 10;
    scene.add(state.roiHelper);

    const fillGeo = new THREE.BoxGeometry(rx * 2, ry * 2, rz);
    const fillMat = new THREE.MeshBasicMaterial({
      color: 0x5ee0ff,
      transparent: true,
      opacity: 0.12,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    state.roiFill = new THREE.Mesh(fillGeo, fillMat);
    state.roiFill.position.copy(state.roiHelper.position);
    state.roiFill.rotation.copy(state.roiHelper.rotation);
    state.roiFill.renderOrder = 9;
    scene.add(state.roiFill);

    // lane dividers inside ROI (XY plane, along range_y)
    const lanes = Math.max(1, Math.floor(Number(state.config.lane_count) || 1));
    if (lanes > 1) {
      const laneMat = new THREE.LineBasicMaterial({
        color: 0xf0c674,
        depthTest: false,
        transparent: true,
        opacity: 0.85,
      });
      for (let i = 1; i < lanes; i++) {
        const lx = -rx + (2 * rx * i) / lanes;
        const pts = new Float32Array([
          lx, -ry, 0.05,
          lx, ry, 0.05,
        ]);
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(pts, 3));
        const line = new THREE.Line(g, laneMat.clone());
        line.position.set(cx, cy, cz - rz / 2);
        line.rotation.z = yaw;
        line.renderOrder = 11;
        scene.add(line);
        state.lineHelpers.push(line);
      }
    }

    const lineDefs = [
      ["speed_line", 0xff8a4a],
      ["line1", 0x7ec8ff],
      ["line2", 0x6bcf8e],
    ];
    for (const [key, color] of lineDefs) {
      const L = state.config[key];
      if (!L) continue;
      const pts = new Float32Array([
        Number(L.start_x) || 0, Number(L.start_y) || 0, Number(L.start_z) || 0,
        Number(L.end_x) || 0, Number(L.end_y) || 0, Number(L.end_z) || 0,
      ]);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pts, 3));
      const m = new THREE.LineBasicMaterial({
        color,
        depthTest: false,
        transparent: true,
        opacity: 0.95,
      });
      const line = new THREE.Line(g, m);
      line.renderOrder = 12;
      scene.add(line);
      state.lineHelpers.push(line);
    }
  }

  async function loadFrame(id, { fit = false } = {}) {
    const res = await fetch(`/api/frames/${id}/points`);
    if (!res.ok) throw new Error(`load frame ${id} failed`);
    const buf = await res.arrayBuffer();
    const data = parseBin(buf);
    disposePoints();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(data.positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(data.colors, 3));
    geometry.computeBoundingBox();
    const material = new THREE.PointsMaterial({
      size: 0.12,
      vertexColors: true,
      sizeAttenuation: true,
    });
    state.pointCloud = new THREE.Points(geometry, material);
    state.originalPositions = new Float32Array(data.positions);
    scene.add(state.pointCloud);
    state.currentId = id;
    applyExtrinsic();
    if ($("#app").dataset.page === "config") {
      updateHelpers();
      if (fit) fitConfigView();
    } else {
      clearHelpers();
      if (fit) fitCamera(geometry.boundingBox);
    }
    updatePlayMeta();
    renderFrameStrip();
  }

  async function prefetchNext(id) {
    const idx = state.frames.findIndex((f) => f.id === id);
    if (idx < 0 || idx >= state.frames.length - 1) {
      state.prefetch = null;
      return;
    }
    const nextId = state.frames[idx + 1].id;
    try {
      const res = await fetch(`/api/frames/${nextId}/points`);
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      state.prefetch = { id: nextId, buffer: buf };
    } catch (_) {
      state.prefetch = null;
    }
  }

  async function showFrame(id, { fit = false } = {}) {
    if (state.prefetch && state.prefetch.id === id) {
      const data = parseBin(state.prefetch.buffer);
      state.prefetch = null;
      disposePoints();
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(data.positions, 3));
      geometry.setAttribute("color", new THREE.BufferAttribute(data.colors, 3));
      geometry.computeBoundingBox();
      const material = new THREE.PointsMaterial({
        size: 0.12,
        vertexColors: true,
        sizeAttenuation: true,
      });
      state.pointCloud = new THREE.Points(geometry, material);
      state.originalPositions = new Float32Array(data.positions);
      scene.add(state.pointCloud);
      state.currentId = id;
      applyExtrinsic();
      if ($("#app").dataset.page === "config") {
        updateHelpers();
        if (fit) fitConfigView();
      } else {
        clearHelpers();
        if (fit) fitCamera(geometry.boundingBox);
      }
      updatePlayMeta();
      renderFrameStrip();
      prefetchNext(id);
      return;
    }
    await loadFrame(id, { fit });
    prefetchNext(id);
  }

  function updatePlayMeta() {
    const total = state.frames.length;
    const cur = state.currentId == null ? "—" : state.currentId;
    const std = state.standardId == null ? "—" : state.standardId;
    $("#playMeta").textContent = `帧 ${cur} / ${Math.max(total - 1, 0)} · 标准 ${std} · 1 FPS`;
    updateStandardStatus();
  }

  function renderFrameStrip() {
    const strip = $("#frameStrip");
    strip.innerHTML = "";
    for (const f of state.frames) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "frame-chip";
      b.textContent = `帧 #${f.id} · ${f.points} 点`;
      if (f.id === state.currentId) b.setAttribute("aria-current", "true");
      if (f.id === state.standardId) b.classList.add("is-standard");
      b.addEventListener("click", async () => {
        pausePlay();
        try {
          await showFrame(f.id, { fit: false });
        } catch (e) {
          setStatus(String(e.message || e), "err");
        }
      });
      strip.appendChild(b);
    }
  }

  function pausePlay() {
    state.playing = false;
    if (state.playTimer) {
      clearTimeout(state.playTimer);
      state.playTimer = null;
    }
  }

  function stopPlay() {
    pausePlay();
    if (state.frames.length) {
      showFrame(state.frames[0].id, { fit: false }).catch(() => {});
    }
  }

  async function tickPlay() {
    if (!state.playing) return;
    const idx = state.frames.findIndex((f) => f.id === state.currentId);
    let next = idx + 1;
    if (next >= state.frames.length) {
      if ($("#loopPlay").checked) next = 0;
      else {
        pausePlay();
        return;
      }
    }
    try {
      await showFrame(state.frames[next].id);
    } catch (e) {
      setStatus(String(e.message || e), "err");
      pausePlay();
      return;
    }
    state.playTimer = setTimeout(tickPlay, FPS_MS);
  }

  function startPlay() {
    if (!state.frames.length) {
      setStatus("请先抽帧", "err");
      return;
    }
    pausePlay();
    state.playing = true;
    state.playTimer = setTimeout(tickPlay, FPS_MS);
  }

  function estimateGroundPlane() {
    if (!state.pointCloud) {
      setStatus("无点云", "err");
      return;
    }
    const pos = state.pointCloud.geometry.attributes.position.array;
    const n = pos.length / 3;
    if (n < 100) {
      setStatus("点数过少", "err");
      return;
    }
    const sample = Math.min(n, 8000);
    const pts = [];
    for (let i = 0; i < sample; i++) {
      const j = Math.floor((i / sample) * n);
      pts.push([pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]]);
    }
    let best = null;
    let bestIn = -1;
    const thr = Number(state.config.ground_distance_threshold) || 0.2;
    for (let t = 0; t < 80; t++) {
      const i0 = Math.floor(Math.random() * pts.length);
      let i1 = Math.floor(Math.random() * pts.length);
      let i2 = Math.floor(Math.random() * pts.length);
      if (i0 === i1 || i0 === i2 || i1 === i2) continue;
      const [x1, y1, z1] = pts[i0];
      const [x2, y2, z2] = pts[i1];
      const [x3, y3, z3] = pts[i2];
      const a = (y2 - y1) * (z3 - z1) - (z2 - z1) * (y3 - y1);
      const b = (z2 - z1) * (x3 - x1) - (x2 - x1) * (z3 - z1);
      const c = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1);
      const norm = Math.hypot(a, b, c);
      if (norm < 1e-6) continue;
      const A = a / norm, B = b / norm, C = c / norm;
      const D = -(A * x1 + B * y1 + C * z1);
      let inn = 0;
      for (const p of pts) {
        if (Math.abs(A * p[0] + B * p[1] + C * p[2] + D) < thr) inn++;
      }
      if (inn > bestIn) {
        bestIn = inn;
        best = { a: A, b: B, c: C, d: D };
      }
    }
    if (!best) {
      setStatus("地平面估计失败", "err");
      return;
    }
    // prefer upward normal
    if (best.c < 0) {
      best.a = -best.a; best.b = -best.b; best.c = -best.c; best.d = -best.d;
    }
    state.config.ground_plane = best;
    fillFormFromConfig();
    setStatus(`地平面已估 · 内点 ${bestIn}/${pts.length}`, "ok");
  }

  function syncSourceUi() {
    const mode = $("#sourceMode").value;
    $("#pathField").hidden = mode !== "file";
    $("#ipField").hidden = mode !== "live";
  }

  async function loadInitial() {
    bindLineFields();
    // 初始配置（线上配置 / 草稿）缺失时只提示，不阻断页面
    const seed = await api("/api/config/inno/status");
    if (seed && seed.ready === false) {
      state.config = {};
      showSeedNotice(seed.message);
    } else {
      // 进入配置页默认载入现网本地配置（非网页草稿）
      const cfg = await api("/api/config/inno/local");
      state.config = stripMeta(cfg);
    }
    fillFormFromConfig();

    const src = await api("/api/source");
    $("#sourceMode").value = src.mode || "live";
    $("#sourcePath").value = src.path || src.default_file || "";
    $("#sourceIp").value = src.ip || "10.168.1.62";
    $("#frameCount").value = src.frame_count || 10;
    syncSourceUi();

    if (src.frames && src.frames.length) {
      state.frames = src.frames;
      state.standardId = src.selected_id;
      renderFrameStrip();
      const id = src.selected_id != null ? src.selected_id : src.frames[0].id;
      // 初始加载不强制框选；进配置页时由 fitConfigView / 已存视角接管
      await showFrame(id, { fit: false });
    }
    await refreshBackups();
  }

  async function refreshBackups() {
    const data = await api("/api/backup/list");
    const sel = $("#backupSelect");
    sel.innerHTML = "";
    for (const b of data.backups || []) {
      const opt = document.createElement("option");
      opt.value = b.name;
      opt.textContent = b.label || b.name;
      sel.appendChild(opt);
    }
  }

  function wireEvents() {
    $$(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const page = btn.getAttribute("data-page");
        if (!page) return;
        switchPage(page).catch((e) => setStatus(String(e.message || e), "err"));
      });
    });

    const themeBtn = $("#btnTheme");
    if (themeBtn) themeBtn.addEventListener("click", toggleTheme);

    $("#btnGotoConfig").addEventListener("click", () => {
      switchPage("config").catch((e) => setStatus(String(e.message || e), "err"));
    });
    $("#btnBackFrames").addEventListener("click", () => {
      switchPage("frames").catch((e) => setStatus(String(e.message || e), "err"));
    });

    $("#btnSaveView").addEventListener("click", () => {
      if (saveCurrentView()) setStatus("视角已保存（含滚轮缩放）· 下次打开自动恢复", "ok");
      else setStatus("视角保存失败（请检查浏览器是否禁用本地存储）", "err");
    });
    $("#btnResetView").addEventListener("click", () => {
      clearSavedView();
      fitConfigView({ force: true });
      setStatus("已重置视角", "ok");
    });

    $("#sourceMode").addEventListener("change", syncSourceUi);

    $("#btnApplySource").addEventListener("click", async () => {
      try {
        await api("/api/source", {
          method: "POST",
          body: JSON.stringify({
            mode: $("#sourceMode").value,
            path: $("#sourcePath").value,
            ip: $("#sourceIp").value,
            frame_count: Number($("#frameCount").value) || 10,
          }),
        });
        setStatus("数据源已应用", "ok");
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });

    $("#btnCapture").addEventListener("click", async () => {
      pausePlay();
      setStatus("抽帧中…");
      try {
        await api("/api/source", {
          method: "POST",
          body: JSON.stringify({
            mode: $("#sourceMode").value,
            path: $("#sourcePath").value,
            ip: $("#sourceIp").value,
            frame_count: Number($("#frameCount").value) || 10,
          }),
        });
        const out = await api("/api/frames/capture", {
          method: "POST",
          body: JSON.stringify({ frame_count: Number($("#frameCount").value) || 10 }),
        });
        state.frames = out.frames || [];
        state.standardId = null;
        renderFrameStrip();
        updateStandardStatus();
        if (state.frames.length) {
          await showFrame(state.frames[0].id, { fit: true });
        }
        setStatus(`抽帧完成 · ${state.frames.length} 帧`, "ok");
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });

    $("#btnPlay").addEventListener("click", startPlay);
    $("#btnPause").addEventListener("click", pausePlay);
    $("#btnStop").addEventListener("click", stopPlay);

    $("#btnSelectStandard").addEventListener("click", async () => {
      if (state.currentId == null) return;
      pausePlay();
      try {
        await api(`/api/frames/${state.currentId}/select`, { method: "POST", body: "{}" });
        state.standardId = state.currentId;
        updatePlayMeta();
        renderFrameStrip();
        setStatus(`标准帧 = #${state.standardId}`, "ok");
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });

    document.addEventListener("change", (ev) => {
      const el = ev.target;
      if (!(el instanceof HTMLElement) || !el.hasAttribute("data-path")) return;
      readFormIntoConfig();
      applyExtrinsic();
      updateHelpers();
    });
    document.addEventListener("input", (ev) => {
      const el = ev.target;
      if (!(el instanceof HTMLInputElement) || !el.hasAttribute("data-path")) return;
      const path = el.getAttribute("data-path") || "";
      if (
        path.startsWith("lidar.") ||
        path.startsWith("center_") ||
        path.startsWith("range_") ||
        path === "ry" ||
        path === "lane_count" ||
        path.includes("line")
      ) {
        readFormIntoConfig();
        applyExtrinsic();
        updateHelpers();
      }
    });

    $("#btnGround").addEventListener("click", () => {
      pausePlay();
      readFormIntoConfig();
      estimateGroundPlane();
    });

    $("#btnSaveDraft").addEventListener("click", async () => {
      try {
        readFormIntoConfig();
        await api("/api/config/inno", {
          method: "PUT",
          body: JSON.stringify({ config: state.config }),
        });
        showSeedNotice("");
        setStatus("草稿已保存", "ok");
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });

    $("#btnReload").addEventListener("click", async () => {
      try {
        const cfg = await api("/api/config/inno/local");
        const src = cfg.__source_path || "/home/nvidia/zser/point_cloud_detect/config/config-inno.json";
        state.config = stripMeta(cfg);
        fillFormFromConfig();
        applyExtrinsic();
        updateHelpers();
        const cx = state.config.center_x;
        setStatus(`已载入本地配置 · center_x=${cx} · ${src}`, "ok");
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });

    $("#btnDeploy").addEventListener("click", () => {
      $("#deployPassword").value = "";
      $("#deployModal").classList.add("open");
      $("#deployPassword").focus();
    });
    $("#btnCancelDeploy").addEventListener("click", () => {
      $("#deployModal").classList.remove("open");
    });
    $("#btnConfirmDeploy").addEventListener("click", async () => {
      try {
        readFormIntoConfig();
        const password = $("#deployPassword").value;
        const out = await api("/api/deploy/inno", {
          method: "POST",
          body: JSON.stringify({ password, config: state.config }),
        });
        $("#deployModal").classList.remove("open");
        setStatus(`已下发 · 备份 ${out.backup || "无旧文件"}`, "ok");
        await refreshBackups();
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });

    $("#btnListBackups").addEventListener("click", () => {
      refreshBackups().then(() => setStatus("备份列表已刷新", "ok")).catch((e) => setStatus(String(e.message || e), "err"));
    });
    $("#btnRestoreBackup").addEventListener("click", async () => {
      const name = $("#backupSelect").value;
      if (!name) return;
      try {
        state.config = await api("/api/backup/restore", {
          method: "POST",
          body: JSON.stringify({ name }),
        });
        fillFormFromConfig();
        applyExtrinsic();
        updateHelpers();
        setStatus(`已载入 ${name === "__draft__" ? "当前草稿" : name}`, "ok");
      } catch (e) {
        setStatus(String(e.message || e), "err");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    applyTheme(getTheme());
    buildMeterBars();
    initViewer();
    wireEvents();
    try {
      await loadInitial();
      updateStandardStatus();
      await switchPage("config");
      setStatus("就绪", "ok");
    } catch (e) {
      setStatus(String(e.message || e), "err");
    }
  });
})();
