/**
 * Motor de Simulação em Tempo Real (Álgebra Max-Plus) e Renderização SVG/Canvas
 * Projeto: tp_sseds — Grafos de Eventos Temporizados (GET) Incertos
 *
 * Dinâmica da Planta (idêntica a simulation/plant.py):
 *   x1(k) = max(4 + u(k), z1(k - 1))
 *   z1(k) = T1(k) + x1(k)
 *   x2(k) = max(5 + z1(k), z2(k - 1))
 *   z2(k) = T2(k) + x2(k)
 *   W(k)  = x2(k) - z1(k)
 *
 * Topologia GET Dinâmica do Controlador:
 *   - open_loop:     sem realimentação
 *   - z1_feedback:   place-ctrl-z1 (τ=1, m0=2) => m(t) = 2 + N_z1(t) - N_u(t)
 *   - z1z2_causal:   place-ctrl-z1 (τ=8, m0=4), place-ctrl-z2 (τ=0, m0=4)
 *   - dynamic_z2_m4: place-ctrl-u  (τ=4, m0=1), place-ctrl-z2 (τ=4, m0=4)
 *   - dynamic_z2_m5: place-ctrl-u  (τ=4, m0=1), place-ctrl-z2 (τ=4, m0=5)
 */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const TRANSPORT_1 = 4.0;
  const TRANSPORT_2 = 5.0;
  const T1_HALF_WIDTH = 0.4; // [2.6, 3.4] para média 3.0
  const T2_HALF_WIDTH = 0.3; // [3.7, 4.3] nominal; [3.9, 4.5] perturbado
  const LOOKAHEAD_HORIZON = 30.0;
  const FIRE_FLASH_MS = 220;
  const MAX_CHART_POINTS = 260;

  // Configuração dos 4 cenários oficiais + Bônus 4b (com especificação do GET do controlador)
  const SCENARIOS = {
    open_loop: {
      id: "open_loop",
      subtitle: "Cenário 1 · Malha Aberta: u(k) = 0",
      zoneClass: "zone-open-loop",
      bonusHighlightZ2: false,
      ctrlPlaces: {
        u: null,
        z1: null,
        z2: null,
      },
      computeU: () => 0.0,
    },
    z1_feedback: {
      id: "z1_feedback",
      subtitle: "Cenário 2 · u(k) = 1 ⊗ z₁(k − 2)",
      zoneClass: "",
      bonusHighlightZ2: false,
      ctrlPlaces: {
        u: null,
        z1: { tau: 1, m0: 2, label: "τ = 1 · m₀ = 2" },
        z2: null,
      },
      computeU: (k, z1) => (k < 2 ? 1.0 : 1.0 + z1[k - 2]),
    },
    z1z2_causal: {
      id: "z1z2_causal",
      subtitle: "Cenário 3 · u(k) = 8 ⊗ z₁(k − 4) ⊕ z₂(k − 4)",
      zoneClass: "",
      bonusHighlightZ2: false,
      ctrlPlaces: {
        u: null,
        z1: { tau: 8, m0: 4, label: "τ = 8 · m₀ = 4" },
        z2: { tau: 0, m0: 4, label: "τ = 0 · m₀ = 4" },
      },
      computeU: (k, z1, z2) =>
        k < 4 ? 8.0 : Math.max(8.0 + z1[k - 4], z2[k - 4]),
    },
    dynamic_z2_m4: {
      id: "dynamic_z2_m4",
      subtitle: "Cenário 4 · u(k) = 4 ⊗ u(k − 1) ⊕ 4 ⊗ z₂(k − 4)",
      zoneClass: "",
      bonusHighlightZ2: false,
      ctrlPlaces: {
        u: { tau: 4, m0: 1, label: "τ = 4 · m₀ = 1  (cadenciador)" },
        z1: null,
        z2: { tau: 4, m0: 4, label: "τ = 4 · m₀ = 4" },
      },
      computeU: (k, _z1, z2, u) => {
        if (k === 0) return 0.0;
        if (k < 4) return 4.0 + u[k - 1];
        return 4.0 + Math.max(u[k - 1], z2[k - 4]);
      },
    },
    dynamic_z2_m5: {
      id: "dynamic_z2_m5",
      subtitle: "Bônus 4b · u(k) = 4 ⊗ u(k − 1) ⊕ 4 ⊗ z₂(k − 5)  [+1 ficha]",
      zoneClass: "zone-bonus",
      bonusHighlightZ2: true,
      ctrlPlaces: {
        u: { tau: 4, m0: 1, label: "τ = 4 · m₀ = 1  (cadenciador)" },
        z1: null,
        z2: { tau: 4, m0: 5, label: "τ = 4 · m₀ = 5  (+1 ficha)" },
      },
      computeU: (k, _z1, z2, u) => {
        if (k === 0) return 0.0;
        if (k < 5) return 4.0 + u[k - 1];
        return 4.0 + Math.max(u[k - 1], z2[k - 5]);
      },
    },
  };

  // Disposição simétrica para 1..6 fichas dentro de um lugar
  const TOKEN_OFFSETS = {
    1: [[0, 0]],
    2: [[-0.36, 0], [0.36, 0]],
    3: [[0, -0.36], [-0.36, 0.28], [0.36, 0.28]],
    4: [[-0.34, -0.34], [0.34, -0.34], [-0.34, 0.34], [0.34, 0.34]],
    5: [[-0.38, -0.36], [0.38, -0.36], [0, 0], [-0.38, 0.36], [0.38, 0.36]],
    6: [
      [-0.4, -0.34], [0, -0.34], [0.4, -0.34],
      [-0.4, 0.34], [0, 0.34], [0.4, 0.34],
    ],
  };

  // Estado da simulação
  const state = {
    scenarioKey: "z1_feedback",
    meanT1: 3.0,
    meanT2: 4.0,
    stochastic: true,
    speed: 6.0,
    running: true,
    chartMetric: "wait",
    t: 0.0,
    lastFrameTs: null,
    rafId: null,

    u: [],
    x1: [],
    z1: [],
    x2: [],
    z2: [],
    W: [],

    prevCounts: { u: 0, x1: 0, z1: 0, x2: 0, z2: 0 },
    flashUntil: { u: 0, x1: 0, z1: 0, x2: 0, z2: 0 },

    tokenHistory: [],
    lastTokenSampleT: -1,
  };

  const dom = {};

  function getSafeSpeed() {
    if (dom.sliderSpeed) {
      const parsed = parseFloat(dom.sliderSpeed.value);
      if (Number.isFinite(parsed) && parsed > 0) {
        state.speed = parsed;
        return parsed;
      }
    }
    if (!Number.isFinite(state.speed) || state.speed <= 0) {
      state.speed = 6.0;
    }
    return state.speed;
  }

  function syncParametersFromDOM() {
    if (dom.sliderT1) {
      const v1 = parseFloat(dom.sliderT1.value);
      if (Number.isFinite(v1) && v1 > 0) state.meanT1 = v1;
    }
    if (dom.sliderT2) {
      const v2 = parseFloat(dom.sliderT2.value);
      if (Number.isFinite(v2) && v2 > 0) state.meanT2 = v2;
    }
    if (dom.chkStochastic) {
      state.stochastic = Boolean(dom.chkStochastic.checked);
    }
    getSafeSpeed();
  }

  function syncPlayPauseButton() {
    if (!dom.btnPlayPause) return;
    dom.btnPlayPause.textContent = state.running ? "Pausar" : "Continuar";
    dom.btnPlayPause.setAttribute("aria-pressed", String(state.running));
  }

  function startLoop() {
    if (!state.running || state.rafId !== null) return;
    state.lastFrameTs = null;
    state.rafId = window.requestAnimationFrame(tick);
  }

  function stopLoop() {
    if (state.rafId !== null) {
      window.cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    state.lastFrameTs = null;
  }

  function setRunning(running) {
    state.running = Boolean(running);
    syncPlayPauseButton();
    if (state.running) {
      startLoop();
    } else {
      stopLoop();
      render(performance.now());
    }
  }

  function fmtNum(val, decimals) {
    return val.toFixed(decimals).replace(".", ",");
  }

  /**
   * Busca binária O(log K): número de índices k >= 0 tais que arr[k] <= target.
   */
  function upperBound(arr, target) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] <= target + 1e-9) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  function sampleProcessingTime(mean, halfWidth) {
    if (!state.stochastic) return mean;
    const delta = (Math.random() * 2.0 - 1.0) * halfWidth;
    return Math.max(0.1, mean + delta);
  }

  function generateNextEvent() {
    const k = state.x1.length;
    const scenario = SCENARIOS[state.scenarioKey];
    const uk = scenario.computeU(k, state.z1, state.z2, state.u);

    const t1k = sampleProcessingTime(state.meanT1, T1_HALF_WIDTH);
    const t2k = sampleProcessingTime(state.meanT2, T2_HALF_WIDTH);

    const z1Prev = k === 0 ? 0.0 : state.z1[k - 1];
    const z2Prev = k === 0 ? 0.0 : state.z2[k - 1];

    const x1k = Math.max(TRANSPORT_1 + uk, z1Prev);
    const z1k = t1k + x1k;
    const x2k = Math.max(TRANSPORT_2 + z1k, z2Prev);
    const z2k = t2k + x2k;
    const wk = x2k - z1k;

    state.u.push(uk);
    state.x1.push(x1k);
    state.z1.push(z1k);
    state.x2.push(x2k);
    state.z2.push(z2k);
    state.W.push(wk);
  }

  /**
   * Geração sob demanda condicionada em x1[last] < t + 30 (segura em Malha Aberta).
   */
  function ensureEventsAhead() {
    const targetHorizon = state.t + LOOKAHEAD_HORIZON;
    let guard = 0;
    while (
      (state.x1.length === 0 || state.x1[state.x1.length - 1] < targetHorizon) &&
      guard < 500
    ) {
      generateNextEvent();
      guard += 1;
    }
  }

  /**
   * Recalcula apenas eventos futuros ainda não iniciados ao mudar T1/T2 ao vivo.
   */
  function invalidateFutureEvents() {
    const keepCount =
      state.scenarioKey === "open_loop"
        ? upperBound(state.x1, state.t)
        : Math.max(upperBound(state.u, state.t), upperBound(state.x1, state.t));

    if (keepCount < state.x1.length) {
      state.u.length = keepCount;
      state.x1.length = keepCount;
      state.z1.length = keepCount;
      state.x2.length = keepCount;
      state.z2.length = keepCount;
      state.W.length = keepCount;
    }
    ensureEventsAhead();
  }

  function resetSimulation() {
    state.t = 0.0;
    state.lastFrameTs = null;
    state.u = [];
    state.x1 = [];
    state.z1 = [];
    state.x2 = [];
    state.z2 = [];
    state.W = [];
    state.prevCounts = { u: 0, x1: 0, z1: 0, x2: 0, z2: 0 };
    state.flashUntil = { u: 0, x1: 0, z1: 0, x2: 0, z2: 0 };
    state.tokenHistory = [{ t: 0, m: 0 }];
    state.lastTokenSampleT = 0;

    ensureEventsAhead();
    updateControllerTopology();
    render(performance.now());
    syncPlayPauseButton();
    if (state.running) {
      startLoop();
    }
  }

  function stepToNextEvent() {
    ensureEventsAhead();
    const arrays =
      state.scenarioKey === "open_loop"
        ? [state.x1, state.z1, state.x2, state.z2]
        : [state.u, state.x1, state.z1, state.x2, state.z2];

    let nextTime = Infinity;
    for (const arr of arrays) {
      const idx = upperBound(arr, state.t);
      if (idx < arr.length && arr[idx] < nextTime) {
        nextTime = arr[idx];
      }
    }
    if (Number.isFinite(nextTime)) {
      state.t = nextTime + 1e-6;
      ensureEventsAhead();
      recordTokenHistory();
      render(performance.now());
      window.setTimeout(() => {
        if (!state.running) render(performance.now());
      }, FIRE_FLASH_MS + 25);
    }
  }

  function computeCountsAt(t) {
    return {
      u: upperBound(state.u, t),
      x1: upperBound(state.x1, t),
      z1: upperBound(state.z1, t),
      x2: upperBound(state.x2, t),
      z2: upperBound(state.z2, t),
    };
  }

  function recordTokenHistory() {
    if (state.t - state.lastTokenSampleT >= 0.4 || state.tokenHistory.length === 0) {
      const c = computeCountsAt(state.t);
      const mBuf2 = Math.max(0, c.z1 - c.x2);
      state.tokenHistory.push({ t: state.t, m: mBuf2 });
      if (state.tokenHistory.length > MAX_CHART_POINTS) {
        state.tokenHistory.shift();
      }
      state.lastTokenSampleT = state.t;
    }
  }

  /**
   * Lê (cx, cy, r) do elemento SVG de lugar (compatível com Inkscape <circle>/<ellipse>/<path>).
   */
  function getPlaceGeometry(placeEl) {
    if (!placeEl) return { cx: 0, cy: 0, r: 24 };
    if (placeEl.tagName.toLowerCase() === "circle") {
      return {
        cx: parseFloat(placeEl.getAttribute("cx")) || 0,
        cy: parseFloat(placeEl.getAttribute("cy")) || 0,
        r: parseFloat(placeEl.getAttribute("r")) || 24,
      };
    }
    const box = placeEl.getBBox();
    return {
      cx: box.x + box.width / 2,
      cy: box.y + box.height / 2,
      r: Math.min(box.width, box.height) / 2,
    };
  }

  function renderTokens(placeEl, tokensGroupEl, count, options) {
    if (!tokensGroupEl || !placeEl) return;
    const opts = options || {};
    const { cx, cy, r } = getPlaceGeometry(placeEl);

    while (tokensGroupEl.firstChild) {
      tokensGroupEl.removeChild(tokensGroupEl.firstChild);
    }

    if (opts.infinity) {
      const txt = document.createElementNS(SVG_NS, "text");
      txt.setAttribute("x", cx);
      txt.setAttribute("y", cy);
      txt.setAttribute("class", "token-infinity");
      txt.textContent = "∞";
      tokensGroupEl.appendChild(txt);
      return;
    }

    if (count <= 0) return;

    if (count <= 6) {
      const offsets = TOKEN_OFFSETS[count];
      const dotRadius = Math.max(4.0, Math.min(6.0, r * (count <= 2 ? 0.22 : 0.17)));
      const dotClass = opts.isController ? "token-dot token-dot-ctrl" : "token-dot";
      for (const [dx, dy] of offsets) {
        const dot = document.createElementNS(SVG_NS, "circle");
        dot.setAttribute("cx", (cx + dx * r).toFixed(1));
        dot.setAttribute("cy", (cy + dy * r).toFixed(1));
        dot.setAttribute("r", dotRadius.toFixed(1));
        dot.setAttribute("class", dotClass);
        tokensGroupEl.appendChild(dot);
      }
    } else {
      const txt = document.createElementNS(SVG_NS, "text");
      txt.setAttribute("x", cx);
      txt.setAttribute("y", cy);
      let cls = "token-count";
      if (opts.isController) cls += " count-ctrl";
      if (opts.severity === "crit") cls += " count-crit";
      else if (opts.severity === "warn") cls += " count-warn";
      txt.setAttribute("class", cls);
      txt.textContent = String(count);
      tokensGroupEl.appendChild(txt);
    }
  }

  function setGroupVisibility(el, visible) {
    if (!el) return;
    el.classList.toggle("ctrl-visible", visible);
    el.classList.toggle("ctrl-hidden", !visible);
  }

  /**
   * Alterna instantaneamente a topologia do GET do controlador conforme o cenário ativo,
   * exibindo os ramos corretos e atualizando rótulos de atraso τ e marcação inicial m₀.
   */
  function updateControllerTopology() {
    const scenario = SCENARIOS[state.scenarioKey];
    const isOpenLoop = state.scenarioKey === "open_loop";

    if (dom.controllerZone) {
      dom.controllerZone.classList.remove("zone-open-loop", "zone-bonus");
      if (scenario.zoneClass) {
        dom.controllerZone.classList.add(scenario.zoneClass);
      }
    }

    if (dom.controllerSubtitle) {
      dom.controllerSubtitle.textContent = scenario.subtitle;
    }

    setGroupVisibility(dom.ctrlOpenLoopMsg, isOpenLoop);

    const cfgU = scenario.ctrlPlaces.u;
    const cfgZ1 = scenario.ctrlPlaces.z1;
    const cfgZ2 = scenario.ctrlPlaces.z2;

    setGroupVisibility(dom.ctrlBranches.u, Boolean(cfgU));
    setGroupVisibility(dom.ctrlBranches.z1, Boolean(cfgZ1));
    setGroupVisibility(dom.ctrlBranches.z2, Boolean(cfgZ2));

    if (cfgU && dom.ctrlLabels.u) {
      dom.ctrlLabels.u.textContent = cfgU.label;
    }
    if (cfgZ1 && dom.ctrlLabels.z1) {
      dom.ctrlLabels.z1.textContent = cfgZ1.label;
    }
    if (cfgZ2 && dom.ctrlLabels.z2) {
      dom.ctrlLabels.z2.textContent = cfgZ2.label;
    }

    if (dom.ctrlBranches.z2) {
      dom.ctrlBranches.z2.classList.toggle("branch-bonus", Boolean(scenario.bonusHighlightZ2));
    }
  }

  function updateParameterLabels() {
    const t1Low = Math.max(0.1, state.meanT1 - T1_HALF_WIDTH);
    const t1High = state.meanT1 + T1_HALF_WIDTH;
    const t2Low = Math.max(0.1, state.meanT2 - T2_HALF_WIDTH);
    const t2High = state.meanT2 + T2_HALF_WIDTH;

    if (dom.valT1) dom.valT1.textContent = `${fmtNum(state.meanT1, 2)} u.t.`;
    if (dom.valT2) dom.valT2.textContent = `${fmtNum(state.meanT2, 2)} u.t.`;
    if (dom.valSpeed) dom.valSpeed.textContent = `${fmtNum(getSafeSpeed(), 1)}× u.t./s`;

    if (state.stochastic) {
      if (dom.rangeT1) dom.rangeT1.textContent = `Intervalo uniforme: [${fmtNum(t1Low, 2)}; ${fmtNum(t1High, 2)}]`;
      if (dom.rangeT2) dom.rangeT2.textContent = `Intervalo uniforme: [${fmtNum(t2Low, 2)}; ${fmtNum(t2High, 2)}]`;
      if (dom.labelT1) dom.labelT1.textContent = `M₁ (T₁≈${fmtNum(state.meanT1, 1)})`;
      if (dom.labelT2) dom.labelT2.textContent = `M₂ (T₂≈${fmtNum(state.meanT2, 1)})`;
    } else {
      if (dom.rangeT1) dom.rangeT1.textContent = "Modo determinístico (Surrogate fixo)";
      if (dom.rangeT2) dom.rangeT2.textContent = "Modo determinístico (Surrogate fixo)";
      if (dom.labelT1) dom.labelT1.textContent = `M₁ (T₁=${fmtNum(state.meanT1, 1)})`;
      if (dom.labelT2) dom.labelT2.textContent = `M₂ (T₂=${fmtNum(state.meanT2, 1)})`;
    }

    const rhoRef = 1.0 / Math.max(state.meanT1, state.meanT2);
    if (dom.kpiRhoRef) dom.kpiRhoRef.textContent = `Ref. gargalo: ${fmtNum(rhoRef, 4)}/u.t.`;

    const isNominal = Math.abs(state.meanT1 - 3.0) < 1e-6 && Math.abs(state.meanT2 - 4.0) < 1e-6;
    const isPerturbed = Math.abs(state.meanT1 - 3.0) < 1e-6 && Math.abs(state.meanT2 - 4.2) < 1e-6;

    if (dom.btnNominal) dom.btnNominal.classList.toggle("active", isNominal);
    if (dom.btnPerturbed) dom.btnPerturbed.classList.toggle("active-perturbed", isPerturbed);

    if (dom.regimeBadge) {
      if (isNominal) {
        dom.regimeBadge.textContent = "Regime: Nominal (E[T₂]=4,0)";
        dom.regimeBadge.className = "badge badge-nominal";
      } else if (isPerturbed) {
        dom.regimeBadge.textContent = "Regime: Perturbado (E[T₂]=4,2)";
        dom.regimeBadge.className = "badge badge-perturbed";
      } else {
        dom.regimeBadge.textContent = `Regime: Personalizado (E[T₂]=${fmtNum(state.meanT2, 1)})`;
        dom.regimeBadge.className = "badge badge-perturbed";
      }
    }
  }

  function drawLiveChart(counts) {
    const canvas = dom.liveChart;
    if (!canvas) return;

    const dpr = window.devicePixelRatio || 1;
    const cssWidth = canvas.clientWidth || 800;
    const cssHeight = canvas.clientHeight || 185;
    if (canvas.width !== Math.round(cssWidth * dpr) || canvas.height !== Math.round(cssHeight * dpr)) {
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(cssHeight * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    const pad = { top: 16, right: 20, bottom: 28, left: 56 };
    const plotW = Math.max(10, cssWidth - pad.left - pad.right);
    const plotH = Math.max(10, cssHeight - pad.top - pad.bottom);

    let points = [];
    let xLabel = "";
    let yLabel = "";
    let refLine = null;
    let lineColor = "#0284c7";

    if (state.chartMetric === "wait") {
      const completedX2 = counts.x2;
      const startK = Math.max(0, completedX2 - MAX_CHART_POINTS);
      for (let k = startK; k < completedX2; k++) {
        points.push({ x: k, y: state.W[k] });
      }
      xLabel = "Peça (k)";
      yLabel = "W(k) [u.t.]";
      refLine = { y: TRANSPORT_2, label: "Mínimo físico τ₂ = 5,0", color: "#0f766e" };
    } else {
      points = state.tokenHistory.map((pt) => ({ x: pt.t, y: pt.m }));
      xLabel = "Tempo t [u.t.]";
      yLabel = "Fichas m(p_buf2)";
      refLine = { y: 5, label: "Limiar alerta (5 fichas)", color: "#d97706" };
    }

    let yMin = 0;
    let yMax = state.chartMetric === "wait" ? 12 : 10;
    if (points.length > 0) {
      let maxVal = 0;
      for (const p of points) {
        if (p.y > maxVal) maxVal = p.y;
      }
      yMax = Math.max(yMax, maxVal * 1.15);
      if (state.chartMetric === "wait") {
        yMin = Math.min(4.5, maxVal);
        if (yMax > 25) yMin = 0;
      }
      const lastY = points[points.length - 1].y;
      if (state.chartMetric === "tokens") {
        if (lastY > 15) lineColor = "#dc2626";
        else if (lastY > 5) lineColor = "#d97706";
      } else if (lastY > 30) {
        lineColor = "#dc2626";
      } else if (lastY > 12) {
        lineColor = "#d97706";
      }
    }

    const xMin = points.length > 0 ? points[0].x : 0;
    const xMax = points.length > 1 ? points[points.length - 1].x : xMin + 10;
    const xSpan = Math.max(1e-6, xMax - xMin);
    const ySpan = Math.max(1e-6, yMax - yMin);

    const toX = (x) => pad.left + ((x - xMin) / xSpan) * plotW;
    const toY = (y) => pad.top + plotH - ((y - yMin) / ySpan) * plotH;

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "600 11px Consolas, monospace";
    ctx.fillStyle = "#475569";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + (i / yTicks) * ySpan;
      const py = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
      ctx.fillText(val >= 100 ? val.toFixed(0) : fmtNum(val, 1), pad.left - 8, py);
    }

    if (refLine && refLine.y >= yMin && refLine.y <= yMax) {
      const ry = toY(refLine.y);
      ctx.save();
      ctx.strokeStyle = refLine.color;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, ry);
      ctx.lineTo(pad.left + plotW, ry);
      ctx.stroke();
      ctx.fillStyle = refLine.color;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.font = "700 11px Segoe UI, sans-serif";
      ctx.fillText(refLine.label, pad.left + plotW - 4, ry - 3);
      ctx.restore();
    }

    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    if (points.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(toX(points[0].x), toY(points[0].y));
      for (let i = 1; i < points.length; i++) {
        ctx.lineTo(toX(points[i].x), toY(points[i].y));
      }
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 2.4;
      ctx.lineJoin = "round";
      ctx.stroke();

      ctx.lineTo(toX(points[points.length - 1].x), pad.top + plotH);
      ctx.lineTo(toX(points[0].x), pad.top + plotH);
      ctx.closePath();
      ctx.fillStyle =
        lineColor === "#dc2626"
          ? "rgba(220, 38, 38, 0.12)"
          : lineColor === "#d97706"
          ? "rgba(217, 119, 6, 0.12)"
          : "rgba(2, 132, 199, 0.10)";
      ctx.fill();
    } else if (points.length === 1) {
      ctx.fillStyle = lineColor;
      ctx.beginPath();
      ctx.arc(toX(points[0].x), toY(points[0].y), 3.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "600 13px Segoe UI, sans-serif";
      ctx.fillText(
        "Aguardando primeiras peças chegarem ao 2º buffer...",
        pad.left + plotW / 2,
        pad.top + plotH / 2
      );
    }

    ctx.fillStyle = "#334155";
    ctx.font = "700 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(
      `${xLabel}  [${Math.floor(xMin)} .. ${Math.floor(xMax)}]`,
      pad.left + plotW / 2,
      cssHeight - 3
    );

    ctx.save();
    ctx.translate(13, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    ctx.restore();
  }

  function render(nowMs) {
    const counts = computeCountsAt(state.t);
    const scenario = SCENARIOS[state.scenarioKey];
    const isOpenLoop = state.scenarioKey === "open_loop";

    // Flashes de disparo nas transições
    const transKeys = ["u", "x1", "z1", "x2", "z2"];
    for (const key of transKeys) {
      const fired =
        key === "u" && isOpenLoop
          ? false
          : counts[key] > state.prevCounts[key];
      if (fired) {
        state.flashUntil[key] = nowMs + FIRE_FLASH_MS;
      }
      state.prevCounts[key] = counts[key];

      const transEl = dom.transitions[key];
      if (transEl) {
        transEl.classList.toggle("firing", nowMs < state.flashUntil[key]);
      }
    }

    // Marcações exatas da Planta
    const mBuf1 = isOpenLoop ? Infinity : Math.max(0, counts.u - counts.x1);
    const mM1Busy = Math.max(0, Math.min(1, counts.x1 - counts.z1));
    const mM1Idle = 1 - mM1Busy;
    const mBuf2 = Math.max(0, counts.z1 - counts.x2);
    const mM2Busy = Math.max(0, Math.min(1, counts.x2 - counts.z2));
    const mM2Idle = 1 - mM2Busy;

    const buf2Severity = mBuf2 > 15 ? "crit" : mBuf2 > 5 ? "warn" : "normal";
    if (dom.places.buf2) {
      dom.places.buf2.classList.toggle("buf-warn", buf2Severity === "warn");
      dom.places.buf2.classList.toggle("buf-crit", buf2Severity === "crit");
    }

    renderTokens(dom.places.buf1, dom.tokens.buf1, mBuf1, { infinity: isOpenLoop });
    renderTokens(dom.places.m1Busy, dom.tokens.m1Busy, mM1Busy);
    renderTokens(dom.places.m1Idle, dom.tokens.m1Idle, mM1Idle);
    renderTokens(dom.places.buf2, dom.tokens.buf2, mBuf2, { severity: buf2Severity });
    renderTokens(dom.places.m2Busy, dom.tokens.m2Busy, mM2Busy);
    renderTokens(dom.places.m2Idle, dom.tokens.m2Idle, mM2Idle);

    // Marcações dinâmicas exatas dos lugares do GET do Controlador
    const cfgU = scenario.ctrlPlaces.u;
    const cfgZ1 = scenario.ctrlPlaces.z1;
    const cfgZ2 = scenario.ctrlPlaces.z2;

    if (cfgU) {
      // Auto-laço u -> u: m(t) = m0 + N_u(t) - N_u(t) = 1
      renderTokens(dom.ctrlPlaces.u, dom.ctrlTokens.u, cfgU.m0, { isController: true });
    }
    if (cfgZ1) {
      // Ramo z1 -> u: m(t) = m0 + N_z1(t) - N_u(t)
      const mCtrlZ1 = Math.max(0, cfgZ1.m0 + counts.z1 - counts.u);
      renderTokens(dom.ctrlPlaces.z1, dom.ctrlTokens.z1, mCtrlZ1, { isController: true });
    }
    if (cfgZ2) {
      // Ramo z2 -> u: m(t) = m0 + N_z2(t) - N_u(t)
      const mCtrlZ2 = Math.max(0, cfgZ2.m0 + counts.z2 - counts.u);
      renderTokens(dom.ctrlPlaces.z2, dom.ctrlTokens.z2, mCtrlZ2, { isController: true });
    }

    // Telemetria KPIs
    if (dom.kpiTime) dom.kpiTime.textContent = `${fmtNum(state.t, 1)} u.t.`;
    if (dom.kpiPieces) dom.kpiPieces.textContent = `Concluídas (z₂): ${counts.z2} peças`;

    if (dom.kpiBuf2) dom.kpiBuf2.textContent = `${mBuf2} ${mBuf2 === 1 ? "ficha" : "fichas"}`;
    if (dom.kpiCardBuf2) {
      dom.kpiCardBuf2.classList.toggle("kpi-warn", buf2Severity === "warn");
      dom.kpiCardBuf2.classList.toggle("kpi-crit", buf2Severity === "crit");
    }

    if (buf2Severity === "crit") {
      if (dom.kpiBuf2Status) dom.kpiBuf2Status.textContent = "ALERTA: Explosão de estoque (>15)";
      if (dom.stabilityBadge) {
        dom.stabilityBadge.textContent = "2º Buffer: Explosão";
        dom.stabilityBadge.className = "badge badge-crit";
      }
    } else if (buf2Severity === "warn") {
      if (dom.kpiBuf2Status) dom.kpiBuf2Status.textContent = "Atenção: Acúmulo elevado (>5)";
      if (dom.stabilityBadge) {
        dom.stabilityBadge.textContent = "2º Buffer: Alerta";
        dom.stabilityBadge.className = "badge badge-warn";
      }
    } else {
      if (dom.kpiBuf2Status) {
        dom.kpiBuf2Status.textContent = `M₁: ${mM1Busy ? "Ocupada" : "Livre"} · M₂: ${mM2Busy ? "Ocupada" : "Livre"}`;
      }
      if (dom.stabilityBadge) {
        dom.stabilityBadge.textContent = "2º Buffer: Estável";
        dom.stabilityBadge.className = "badge badge-stable";
      }
    }

    if (counts.x2 > 0) {
      const lastW = state.W[counts.x2 - 1];
      const winStart = Math.max(0, counts.x2 - 30);
      let sumW = 0;
      for (let k = winStart; k < counts.x2; k++) sumW += state.W[k];
      const avgW = sumW / (counts.x2 - winStart);
      if (dom.kpiWait) dom.kpiWait.textContent = `${fmtNum(lastW, 2)} u.t.`;
      if (dom.kpiWaitAvg) dom.kpiWaitAvg.textContent = `Média (últ. ${counts.x2 - winStart}): ${fmtNum(avgW, 2)} u.t.`;
    } else {
      if (dom.kpiWait) dom.kpiWait.textContent = "—";
      if (dom.kpiWaitAvg) dom.kpiWaitAvg.textContent = "Aguardando 1ª peça em M₂";
    }

    if (counts.z2 >= 2) {
      const kEnd = counts.z2 - 1;
      const kStart = Math.max(0, kEnd - 30);
      const dt = state.z2[kEnd] - state.z2[kStart];
      if (dt > 1e-9 && dom.kpiRho) {
        const rho = (kEnd - kStart) / dt;
        dom.kpiRho.textContent = `${fmtNum(rho, 4)}/u.t.`;
      }
    } else if (dom.kpiRho) {
      dom.kpiRho.textContent = "—";
    }

    drawLiveChart(counts);
  }

  function tick(nowMs) {
    state.rafId = null;

    const ts =
      typeof nowMs === "number" && Number.isFinite(nowMs)
        ? nowMs
        : performance.now();

    if (state.running) {
      if (state.lastFrameTs !== null) {
        const rawDt = (ts - state.lastFrameTs) / 1000.0;
        const dtRealSec =
          Number.isFinite(rawDt) && rawDt > 0 ? Math.min(0.1, rawDt) : 0.0;
        const speed = getSafeSpeed();
        if (dtRealSec > 0 && speed > 0) {
          state.t += dtRealSec * speed;
          ensureEventsAhead();
          recordTokenHistory();
        }
      }
      state.lastFrameTs = ts;
    } else {
      state.lastFrameTs = null;
    }

    try {
      render(ts);
    } finally {
      if (state.running && state.rafId === null) {
        state.rafId = window.requestAnimationFrame(tick);
      }
    }
  }

  function bindDOM() {
    dom.regimeBadge = document.getElementById("regime-badge");
    dom.stabilityBadge = document.getElementById("stability-badge");

    dom.scenarioButtons = Array.from(document.querySelectorAll(".scenario-btn"));
    dom.btnNominal = document.getElementById("btn-preset-nominal");
    dom.btnPerturbed = document.getElementById("btn-preset-perturbed");
    dom.sliderT1 = document.getElementById("slider-t1");
    dom.sliderT2 = document.getElementById("slider-t2");
    dom.sliderSpeed = document.getElementById("slider-speed");
    dom.valT1 = document.getElementById("val-t1");
    dom.valT2 = document.getElementById("val-t2");
    dom.valSpeed = document.getElementById("val-speed");
    dom.rangeT1 = document.getElementById("range-t1");
    dom.rangeT2 = document.getElementById("range-t2");
    dom.chkStochastic = document.getElementById("chk-stochastic");

    dom.btnPlayPause = document.getElementById("btn-play-pause");
    dom.btnStep = document.getElementById("btn-step");
    dom.btnReset = document.getElementById("btn-reset");

    dom.kpiTime = document.getElementById("kpi-time");
    dom.kpiPieces = document.getElementById("kpi-pieces");
    dom.kpiCardBuf2 = document.getElementById("kpi-card-buf2");
    dom.kpiBuf2 = document.getElementById("kpi-buf2");
    dom.kpiBuf2Status = document.getElementById("kpi-buf2-status");
    dom.kpiWait = document.getElementById("kpi-wait");
    dom.kpiWaitAvg = document.getElementById("kpi-wait-avg");
    dom.kpiRho = document.getElementById("kpi-rho");
    dom.kpiRhoRef = document.getElementById("kpi-rho-ref");

    // Contrato de IDs da Planta (ver web/SVG_CONTRACT.md)
    dom.transitions = {
      u: document.getElementById("trans-u"),
      x1: document.getElementById("trans-x1"),
      z1: document.getElementById("trans-z1"),
      x2: document.getElementById("trans-x2"),
      z2: document.getElementById("trans-z2"),
    };
    dom.places = {
      buf1: document.getElementById("place-buf1"),
      m1Busy: document.getElementById("place-m1-busy"),
      m1Idle: document.getElementById("place-m1-idle"),
      buf2: document.getElementById("place-buf2"),
      m2Busy: document.getElementById("place-m2-busy"),
      m2Idle: document.getElementById("place-m2-idle"),
    };
    dom.tokens = {
      buf1: document.getElementById("tokens-buf1"),
      m1Busy: document.getElementById("tokens-m1-busy"),
      m1Idle: document.getElementById("tokens-m1-idle"),
      buf2: document.getElementById("tokens-buf2"),
      m2Busy: document.getElementById("tokens-m2-busy"),
      m2Idle: document.getElementById("tokens-m2-idle"),
    };
    dom.labelT1 = document.getElementById("label-t1");
    dom.labelT2 = document.getElementById("label-t2");

    // Contrato de IDs do Controlador (GET Dinâmico)
    dom.controllerZone = document.getElementById("controller-zone");
    dom.controllerSubtitle = document.getElementById("controller-subtitle");
    dom.ctrlOpenLoopMsg = document.getElementById("ctrl-open-loop-msg");
    dom.ctrlBranches = {
      u: document.getElementById("ctrl-branch-u"),
      z1: document.getElementById("ctrl-branch-z1"),
      z2: document.getElementById("ctrl-branch-z2"),
    };
    dom.ctrlPlaces = {
      u: document.getElementById("place-ctrl-u"),
      z1: document.getElementById("place-ctrl-z1"),
      z2: document.getElementById("place-ctrl-z2"),
    };
    dom.ctrlTokens = {
      u: document.getElementById("tokens-ctrl-u"),
      z1: document.getElementById("tokens-ctrl-z1"),
      z2: document.getElementById("tokens-ctrl-z2"),
    };
    dom.ctrlLabels = {
      u: document.getElementById("label-ctrl-u"),
      z1: document.getElementById("label-ctrl-z1"),
      z2: document.getElementById("label-ctrl-z2"),
    };

    dom.liveChart = document.getElementById("live-chart");
    dom.chartTabs = Array.from(document.querySelectorAll(".chart-tab"));
  }

  function bindEvents() {
    for (const btn of dom.scenarioButtons) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.scenario;
        if (!SCENARIOS[key]) return;
        state.scenarioKey = key;
        for (const b of dom.scenarioButtons) {
          b.classList.toggle("active", b === btn);
        }
        resetSimulation();
      });
    }

    dom.btnNominal.addEventListener("click", () => {
      state.meanT1 = 3.0;
      state.meanT2 = 4.0;
      dom.sliderT1.value = "3.0";
      dom.sliderT2.value = "4.0";
      updateParameterLabels();
      invalidateFutureEvents();
    });

    dom.btnPerturbed.addEventListener("click", () => {
      state.meanT1 = 3.0;
      state.meanT2 = 4.2;
      dom.sliderT1.value = "3.0";
      dom.sliderT2.value = "4.2";
      updateParameterLabels();
      invalidateFutureEvents();
    });

    dom.sliderT1.addEventListener("input", () => {
      const parsed = parseFloat(dom.sliderT1.value);
      if (!Number.isFinite(parsed) || parsed <= 0) return;
      state.meanT1 = parsed;
      updateParameterLabels();
      invalidateFutureEvents();
    });

    dom.sliderT2.addEventListener("input", () => {
      const parsed = parseFloat(dom.sliderT2.value);
      if (!Number.isFinite(parsed) || parsed <= 0) return;
      state.meanT2 = parsed;
      updateParameterLabels();
      invalidateFutureEvents();
    });

    dom.chkStochastic.addEventListener("change", () => {
      state.stochastic = dom.chkStochastic.checked;
      updateParameterLabels();
      invalidateFutureEvents();
    });

    dom.sliderSpeed.addEventListener("input", () => {
      const parsed = parseFloat(dom.sliderSpeed.value);
      if (Number.isFinite(parsed) && parsed > 0) {
        state.speed = parsed;
      }
      updateParameterLabels();
    });

    dom.btnPlayPause.addEventListener("click", () => {
      setRunning(!state.running);
    });

    dom.btnStep.addEventListener("click", () => {
      if (state.running) {
        setRunning(false);
      }
      stepToNextEvent();
    });

    dom.btnReset.addEventListener("click", () => {
      resetSimulation();
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        state.lastFrameTs = null;
      } else if (state.running) {
        state.lastFrameTs = null;
        startLoop();
      }
    });

    for (const tab of dom.chartTabs) {
      tab.addEventListener("click", () => {
        state.chartMetric = tab.dataset.metric;
        for (const t of dom.chartTabs) {
          t.classList.toggle("active", t === tab);
        }
        render(performance.now());
      });
    }

    window.addEventListener("keydown", (ev) => {
      if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
      if (ev.code === "Space") {
        ev.preventDefault();
        dom.btnPlayPause.click();
      } else if (ev.key === "s" || ev.key === "S") {
        dom.btnStep.click();
      } else if (ev.key === "r" || ev.key === "R") {
        dom.btnReset.click();
      }
    });
  }

  function init() {
    bindDOM();
    syncParametersFromDOM();
    bindEvents();
    updateParameterLabels();
    resetSimulation();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
