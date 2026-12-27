"use strict";

/**
 * WortzeitMotion — Original vanilla JS Material 3 Expressive physics engine.
 * Zero external dependencies. Implements damped harmonic springs (Spatial & Effects),
 * shared-element gliding pill indicators, Material state-layer ripples, geometric
 * celebration micro-particles, animated counters, and reversible 2.5D scroll parallax.
 */
(function initWortzeitMotion(globalScope) {
  const PRESETS = Object.freeze({
    // Material 3 Expressive Spatial springs (underdamped — lively physical overshoot)
    fastSpatial: Object.freeze({stiffness: 760, dampingRatio: 0.78, mass: 1}),
    defaultSpatial: Object.freeze({stiffness: 420, dampingRatio: 0.74, mass: 1}),
    slowSpatial: Object.freeze({stiffness: 220, dampingRatio: 0.80, mass: 1}),
    // Material 3 Expressive Effects springs (critically damped — zero overshoot)
    fastEffects: Object.freeze({stiffness: 900, dampingRatio: 1.0, mass: 1}),
    defaultEffects: Object.freeze({stiffness: 500, dampingRatio: 1.0, mass: 1}),
  });

  function reducedMotion() {
    return typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  /**
   * Damped harmonic oscillator: m*x'' + c*x' + k*(x - target) = 0
   * where c = 2 * dampingRatio * sqrt(k * m). Sub-stepped for frame-rate stability.
   */
  function spring({
    from = 0,
    to = 1,
    velocity = 0,
    preset = "defaultSpatial",
    stiffness,
    dampingRatio,
    mass = 1,
    precision = 0.002,
    onUpdate,
    onComplete,
  }) {
    if (reducedMotion() || typeof requestAnimationFrame !== "function") {
      if (onUpdate) onUpdate(to, 0);
      if (onComplete) onComplete();
      return () => {};
    }
    const base = PRESETS[preset] || PRESETS.defaultSpatial;
    const k = stiffness ?? base.stiffness;
    const zeta = dampingRatio ?? base.dampingRatio;
    const m = mass ?? base.mass;
    const c = 2 * zeta * Math.sqrt(k * m);

    let x = from;
    let v = velocity;
    let lastTime = performance.now();
    let rafId = 0;
    let cancelled = false;

    function tick(now) {
      if (cancelled) return;
      const frameDt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      // Sub-step at <= 1/240s for rock-solid spring integration
      const subSteps = Math.max(1, Math.ceil(frameDt / (1 / 240)));
      const dt = frameDt / subSteps;
      for (let i = 0; i < subSteps; i++) {
        const force = -k * (x - to) - c * v;
        const accel = force / m;
        v += accel * dt;
        x += v * dt;
      }

      const settled = Math.abs(x - to) < precision && Math.abs(v) < precision * 10;
      if (settled) {
        if (onUpdate) onUpdate(to, 0);
        if (onComplete) onComplete();
        return;
      }
      if (onUpdate) onUpdate(x, v);
      rafId = requestAnimationFrame(tick);
    }

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
    };
  }

  /** Material 3 coordinate-origin ripple state layer (zero DOM leaks). */
  function attachRipples(root, selector) {
    if (!root) return;
    root.addEventListener("pointerdown", event => {
      if (reducedMotion() || event.button !== 0) return;
      const target = event.target.closest(selector);
      if (!target || target.disabled) return;
      const rect = target.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const size = Math.max(rect.width, rect.height) * 1.9;
      const x = event.clientX ? event.clientX - rect.left : rect.width / 2;
      const y = event.clientY ? event.clientY - rect.top : rect.height / 2;
      const wave = document.createElement("span");
      wave.className = "m3-ripple";
      wave.setAttribute("aria-hidden", "true");
      wave.style.width = size.toFixed(0) + "px";
      wave.style.height = size.toFixed(0) + "px";
      wave.style.left = (x - size / 2).toFixed(1) + "px";
      wave.style.top = (y - size / 2).toFixed(1) + "px";
      target.append(wave);
      const cleanup = () => wave.remove();
      wave.addEventListener("animationend", cleanup, {once: true});
      setTimeout(cleanup, 650);
    }, {passive: true});
  }

  /**
   * Shared-element spring-gliding indicator pill for segmented controls & nav bars.
   * Dynamically measures active item geometry and springs with elastic stretch.
   */
  function createSlidingIndicator(container, sliderEl, getActiveEl) {
    if (!container || !sliderEl) return {update() {}};
    let currentX = null;
    let currentW = null;
    let stopX = null;
    let stopW = null;

    function measure() {
      const active = getActiveEl();
      if (!active) return null;
      const cRect = container.getBoundingClientRect();
      const aRect = active.getBoundingClientRect();
      if (!cRect.width || !aRect.width) return null;
      return {
        x: aRect.left - cRect.left,
        y: aRect.top - cRect.top,
        w: aRect.width,
        h: aRect.height,
      };
    }

    function apply(x, y, w, h, velocityX = 0) {
      const stretch = Math.min(0.08, Math.abs(velocityX) / 6500);
      sliderEl.style.width = Math.max(0, w).toFixed(1) + "px";
      sliderEl.style.height = Math.max(0, h).toFixed(1) + "px";
      sliderEl.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scaleX(${(1 + stretch).toFixed(3)})`;
      sliderEl.style.opacity = "1";
    }

    function update(animate = true) {
      const target = measure();
      if (!target) return;
      if (stopX) stopX();
      if (stopW) stopW();

      if (!animate || currentX === null || reducedMotion()) {
        currentX = target.x;
        currentW = target.w;
        apply(target.x, target.y, target.w, target.h, 0);
        return;
      }

      const startX = currentX;
      const startW = currentW;
      const targetY = target.y;
      const targetH = target.h;

      stopX = spring({
        from: startX,
        to: target.x,
        preset: "fastSpatial",
        precision: 0.15,
        onUpdate(val, vel) {
          currentX = val;
          apply(currentX, targetY, currentW, targetH, vel);
        },
        onComplete() {
          currentX = target.x;
          apply(currentX, targetY, currentW, targetH, 0);
        },
      });
      stopW = spring({
        from: startW,
        to: target.w,
        preset: "fastSpatial",
        precision: 0.15,
        onUpdate(val) {
          currentW = val;
          apply(currentX, targetY, currentW, targetH, 0);
        },
      });
    }

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => update(false));
      ro.observe(container);
    }
    window.addEventListener("resize", () => update(false), {passive: true});
    return {update};
  }

  /** Spring-animated numeric counter (tabular-nums friendly). */
  const activeCounters = new WeakMap();
  function animateNumber(el, to, formatFn, fallbackFrom = 0) {
    if (!el) return;
    const prev = activeCounters.get(el);
    if (prev?.cancel) prev.cancel();
    const from = Number.isFinite(prev?.value) ? prev.value : fallbackFrom;
    if (reducedMotion() || !Number.isFinite(to) || Math.abs(to - from) < 0.0005) {
      el.textContent = formatFn(to);
      activeCounters.set(el, {value: to, cancel: null});
      return;
    }
    const cancel = spring({
      from,
      to,
      preset: "defaultEffects",
      precision: Math.max(0.001, Math.abs(to - from) * 0.004),
      onUpdate(val) {
        el.textContent = formatFn(val);
        activeCounters.set(el, {value: val, cancel});
      },
      onComplete() {
        el.textContent = formatFn(to);
        activeCounters.set(el, {value: to, cancel: null});
      },
    });
    activeCounters.set(el, {value: from, cancel});
  }

  /** Material 3 Expressive geometric celebration burst (clover/pill/diamond/circle). */
  function burstShapes(anchorEl, colors = ["#0B57D0", "#5B38B5", "#146C2E", "#E37400"]) {
    if (reducedMotion() || !anchorEl || typeof document === "undefined") return;
    const rect = anchorEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const layer = document.createElement("div");
    layer.className = "m3-burst-layer";
    layer.setAttribute("aria-hidden", "true");
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;

    const shapes = ["pill", "diamond", "circle", "clover"];
    const count = 14;
    for (let i = 0; i < count; i++) {
      const piece = document.createElement("span");
      const kind = shapes[i % shapes.length];
      piece.className = "m3-particle is-" + kind;
      const angle = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.35;
      const dist = 46 + Math.random() * 68;
      const dx = Math.cos(angle) * dist;
      const dy = Math.sin(angle) * dist - 22;
      const rot = (Math.random() * 260 - 130).toFixed(0) + "deg";
      piece.style.left = cx.toFixed(1) + "px";
      piece.style.top = cy.toFixed(1) + "px";
      piece.style.backgroundColor = colors[i % colors.length];
      piece.style.setProperty("--dx", dx.toFixed(1) + "px");
      piece.style.setProperty("--dy", dy.toFixed(1) + "px");
      piece.style.setProperty("--rot", rot);
      piece.style.animationDelay = (i * 12) + "ms";
      layer.append(piece);
    }
    document.body.append(layer);
    setTimeout(() => layer.remove(), 820);
  }

  /**
   * Reversible 2.5D multi-plane scroll & fine-pointer parallax controller
   * (inspired by DemoLab nano-banana-parallax). Pure GPU translate3d.
   */
  function initParallaxBand(bandEl) {
    if (!bandEl) return;
    const layers = Array.from(bandEl.querySelectorAll("[data-depth]")).map(el => ({
      el,
      depth: parseFloat(el.dataset.depth) || 0,
    }));
    if (!layers.length) return;

    let pointerX = 0;
    let pointerY = 0;
    let ticking = false;
    let inView = true;

    if (typeof IntersectionObserver === "function") {
      const io = new IntersectionObserver(entries => {
        inView = entries.some(e => e.isIntersecting);
        if (inView) schedule();
      }, {rootMargin: "120px 0px"});
      io.observe(bandEl);
    }

    function render() {
      ticking = false;
      if (reducedMotion()) {
        for (const {el} of layers) el.style.transform = "";
        return;
      }
      if (!inView) return;
      const rect = bandEl.getBoundingClientRect();
      const vh = window.innerHeight || 900;
      // Normalized progress p in [-1, 1] as section travels through viewport
      const center = rect.top + rect.height / 2;
      const p = Math.max(-1.2, Math.min(1.2, (vh / 2 - center) / (vh * 0.85)));
      for (const {el, depth} of layers) {
        const ty = p * depth * 34;
        const tx = pointerX * depth * 14;
        const py = pointerY * depth * 10;
        el.style.transform = `translate3d(${tx.toFixed(1)}px, ${(ty + py).toFixed(1)}px, 0)`;
      }
    }

    function schedule() {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(render);
      }
    }

    window.addEventListener("scroll", schedule, {passive: true});
    window.addEventListener("resize", schedule, {passive: true});
    if (window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      bandEl.addEventListener("pointermove", event => {
        const rect = bandEl.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        pointerX = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
        pointerY = ((event.clientY - rect.top) / rect.height - 0.5) * 2;
        schedule();
      }, {passive: true});
      bandEl.addEventListener("pointerleave", () => {
        pointerX = 0;
        pointerY = 0;
        schedule();
      }, {passive: true});
    }
    schedule();
  }

  globalScope.WortzeitMotion = Object.freeze({
    PRESETS,
    reducedMotion,
    spring,
    attachRipples,
    createSlidingIndicator,
    animateNumber,
    burstShapes,
    initParallaxBand,
  });
})(globalThis);
