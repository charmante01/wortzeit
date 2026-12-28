"use strict";

(() => {
  const THEME_KEY = "wortzeit:theme";
  const LOG_MIN = Math.log(60);
  const LOG_MAX = Math.log(30 * 86400);

  const FLAG_LABELS = Object.freeze({
    no_review_history: "нет истории повторений (холодный старт)",
    history_outside_training: "повторений больше максимума обучающей выборки",
    limited_history_support: "менее 3 повторений или выше 99-го процентиля",
    interval_outside_training: "интервал за пределами обучающих данных",
    limited_interval_support: "редкий интервал (менее 96 с или более 218 дн.)",
    uncommon_part_of_speech: "редкая часть речи в обучающих данных",
    uncommon_word_length: "нетипичная длина слова (менее 2 или более 13 симв.)",
  });

  const PRESETS = Object.freeze({
    fresh: { seen: 0, correct: 0, deltaDays: 1, length: 6, pos: "n" },
    fragile: { seen: 4, correct: 2, deltaDays: 7, length: 11, pos: "n" },
    steady: { seen: 11, correct: 10, deltaDays: 3, length: 6, pos: "vblex" },
    rare: { seen: 2, correct: 2, deltaDays: 1, length: 5, pos: "ord" },
  });

  /* Material 3 Expressive ripples via shared WortzeitMotion */
  globalThis.WortzeitMotion?.attachRipples(
    document,
    ".btn-primary, .btn-secondary, .corner-cta, .corner-theme, .header-links a"
  );

  /* Theme sync with index.html via localStorage "wortzeit:theme" */
  function applyTheme(theme) {
    const dark = theme === "dark";
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", dark ? "#0D1017" : "#0B57D0");
    const btn = document.getElementById("showcase-theme-toggle");
    const icon = document.getElementById("showcase-theme-icon");
    const label = document.getElementById("showcase-theme-label");
    if (btn) {
      btn.setAttribute("aria-pressed", String(dark));
      btn.setAttribute("aria-label", dark ? "Включить светлую тему" : "Переключить тёмную тему");
    }
    if (icon) icon.textContent = dark ? "☀" : "☾";
    if (label) label.textContent = dark ? "Светлая" : "Ночная";
  }

  try {
    applyTheme(localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light");
  } catch {
    applyTheme("light");
  }

  const themeToggle = document.getElementById("showcase-theme-toggle");
  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore private-mode quota */ }
    });
  }

  window.addEventListener("storage", event => {
    if (event.key === THEME_KEY) {
      applyTheme(event.newValue === "dark" ? "dark" : "light");
    }
  });

  /* Interactive Hero Demo Flashcard (zero-lag instant flip) */
  const demoCard = document.getElementById("hero-demo-card");
  if (demoCard) {
    let demoRevealed = false;
    const genderChip = document.getElementById("demo-gender-chip");
    const sideEl = document.getElementById("demo-side");
    const promptEl = document.getElementById("demo-prompt");
    const wordEl = document.getElementById("demo-word");
    const detailEl = document.getElementById("demo-detail");
    const exampleEl = document.getElementById("demo-example");
    const cueEl = document.getElementById("demo-cue");

    demoCard.addEventListener("click", () => {
      demoRevealed = !demoRevealed;
      demoCard.setAttribute("aria-pressed", String(demoRevealed));
      if (genderChip) genderChip.hidden = !demoRevealed;
      if (sideEl) sideEl.textContent = demoRevealed ? "Ответ · DE" : "Вопрос · RU";
      if (promptEl) promptEl.textContent = demoRevealed ? "квартира" : "";
      if (wordEl) {
        if (demoRevealed) {
          const art = document.createElement("span");
          art.className = "art-die";
          art.textContent = "die";
          wordEl.lang = "de";
          wordEl.replaceChildren(art, document.createTextNode(" Wohnung"));
        } else {
          wordEl.lang = "ru";
          wordEl.textContent = "квартира";
        }
      }
      if (detailEl) detailEl.textContent = demoRevealed ? "die Wohnungen" : "";
      if (exampleEl) exampleEl.textContent = demoRevealed ? "Wir suchen eine kleine Wohnung." : "";
      if (cueEl) cueEl.textContent = demoRevealed ? "Нажми, чтобы вернуться к вопросу" : "Нажми, чтобы перевернуть карточку";
    });
  }

  /* One-shot IntersectionObserver reveals (zero ongoing scroll listeners = locked 60/120fps) */
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!reduceMotion && "IntersectionObserver" in window) {
    const sections = document.querySelectorAll(".reveal-section");
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.remove("is-pending");
          observer.unobserve(entry.target);
        }
      }
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });

    for (const sec of sections) {
      const rect = sec.getBoundingClientRect();
      if (rect.top > window.innerHeight * 0.92) {
        sec.classList.add("is-pending");
        observer.observe(sec);
      }
    }
  }

  /* Interactive Study.explain() Recall-Curve Playground */
  const seenInput = document.getElementById("pg-seen");
  const seenVal = document.getElementById("pg-seen-val");
  const correctInput = document.getElementById("pg-correct");
  const correctVal = document.getElementById("pg-correct-val");
  const deltaInput = document.getElementById("pg-delta");
  const deltaVal = document.getElementById("pg-delta-val");
  const lengthInput = document.getElementById("pg-length");
  const lengthVal = document.getElementById("pg-length-val");
  const posSelect = document.getElementById("pg-pos");
  const presetRadios = Array.from(document.querySelectorAll('input[name="pg-preset"]'));

  const statusTextEl = document.getElementById("pg-status-text");
  const probValueEl = document.getElementById("pg-prob-value");
  const flagsLineEl = document.getElementById("pg-flags-line");
  const curveSvgEl = document.getElementById("pg-curve-svg");
  const logitReadoutEl = document.getElementById("pg-logit-readout");
  const contributionsEl = document.getElementById("pg-contributions");

  function sliderToDays(sliderVal) {
    const t = Math.max(0, Math.min(1000, Number(sliderVal))) / 1000;
    return Math.exp(LOG_MIN + t * (LOG_MAX - LOG_MIN)) / 86400;
  }

  function daysToSlider(days) {
    const sec = Math.max(60, Math.min(30 * 86400, days * 86400));
    return Math.round(((Math.log(sec) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 1000);
  }

  function formatDuration(days) {
    if (days < 1 / 24) return Math.max(1, Math.round(days * 1440)) + " мин";
    if (days < 1) return Math.max(1, Math.round(days * 24)) + " ч";
    if (days < 10) return days.toFixed(1).replace(/\.0$/, "") + " дн.";
    return Math.round(days) + " дн.";
  }

  function renderPlaygroundCurve(svg, explanation) {
    if (!svg) return;
    const ns = "http://www.w3.org/2000/svg";
    const el = (tag, attrs = {}, text = null) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      if (text !== null) node.textContent = text;
      return node;
    };

    const W = 420;
    const H = 190;
    const padL = 48;
    const padR = 20;
    const padT = 24;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const curve = explanation.curve || [];
    const titleNode = el("title", { id: "pg-curve-title" }, "Кривая вероятности вспоминания");
    const firstPt = curve[0];
    const lastPt = curve[curve.length - 1];
    const descStr = explanation.curveIllustrative
      ? `Иллюстративная кривая при 1 ответе: от ${Math.round(firstPt.probability * 100)}% до ${Math.round(lastPt.probability * 100)}%.`
      : `Статус ${explanation.status}. Текущий прогноз ${Math.round(explanation.rawProbability * 100)}%.`;
    const descNode = el("desc", { id: "pg-curve-desc" }, descStr);

    const minP = Math.min(...curve.map(pt => pt.probability));
    const yMin = Math.max(0, Math.min(0.5, Math.floor((minP - 0.08) * 10) / 10));
    const yMax = 1.0;

    const xScale = days => {
      const sec = Math.max(60, Math.min(30 * 86400, days * 86400));
      return padL + ((Math.log(sec) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * plotW;
    };
    const yScale = prob => padT + ((yMax - prob) / Math.max(0.1, yMax - yMin)) * plotH;

    const visual = el("g", { "aria-hidden": "true" });

    if (yMin < 0.9) {
      const bandTop = yScale(0.9);
      const bandBot = yScale(Math.max(yMin, 0.8));
      visual.append(el("rect", {
        x: padL,
        y: bandTop.toFixed(1),
        width: plotW,
        height: Math.max(0, bandBot - bandTop).toFixed(1),
        fill: "var(--chart-zone)",
      }));
      visual.append(el("text", {
        x: (W - padR - 4).toFixed(1),
        y: (bandTop + 14).toFixed(1),
        "text-anchor": "end",
        fill: "var(--muted)",
        "font-size": 12,
        "font-weight": 600,
      }, "80-90%"));
    }

    const yTicks = [yMin, yMin + (yMax - yMin) / 2, yMax];
    for (const t of yTicks) {
      const y = yScale(t);
      visual.append(el("line", {
        x1: padL, x2: W - padR, y1: y.toFixed(1), y2: y.toFixed(1),
        stroke: "var(--chart-grid)", "stroke-dasharray": "3 3", "stroke-width": 1,
      }));
      visual.append(el("text", {
        x: padL - 8, y: (y + 4).toFixed(1), "text-anchor": "end",
        fill: "var(--muted)", "font-size": 12,
      }, Math.round(t * 100) + "%"));
    }

    const xTicks = [
      [1 / 1440, "1м", "start"],
      [1 / 24, "1ч", "middle"],
      [1, "1д", "middle"],
      [7, "7д", "middle"],
      [30, "30д", "end"],
    ];
    for (const [d, lbl, anchor] of xTicks) {
      visual.append(el("text", {
        x: xScale(d).toFixed(1), y: H - 10, "text-anchor": anchor,
        fill: "var(--muted)", "font-size": 12,
      }, lbl));
    }

    const pts = curve.map(pt => [xScale(pt.days), yScale(pt.probability)]);
    const lineD = pts.map(([x, y], i) => (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1)).join(" ");
    const areaD = `${lineD} L${pts.at(-1)[0].toFixed(1)} ${(padT + plotH).toFixed(1)} L${pts[0][0].toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;
    const strokeDash = explanation.curveIllustrative ? "3 5" : explanation.status === "limited_support" ? "7 4" : null;
    const strokeColor = explanation.curveIllustrative ? "var(--muted)" : "var(--accent-ink)";

    visual.append(el("path", { d: areaD, fill: "var(--chart-area)", opacity: explanation.curveIllustrative ? 0.35 : 0.78 }));
    visual.append(el("path", {
      d: lineD, fill: "none", stroke: strokeColor, "stroke-width": 2.6,
      "stroke-linecap": "round", "stroke-linejoin": "round",
      ...(strokeDash ? { "stroke-dasharray": strokeDash } : {}),
    }));

    if (explanation.curveIllustrative) {
      visual.append(el("text", {
        x: (padL + plotW / 2).toFixed(1), y: (padT + plotH - 14).toFixed(1),
        "text-anchor": "middle", fill: "var(--muted)", "font-size": 12, "font-weight": 600,
      }, "Иллюстративная кривая (seen = 0)"));
    } else if (explanation.rawProbability !== undefined) {
      const cx = xScale(explanation.input.deltaDays);
      const cy = yScale(explanation.rawProbability);
      const isLimited = explanation.status === "limited_support";
      visual.append(el("line", {
        x1: cx.toFixed(1), x2: cx.toFixed(1), y1: padT, y2: (padT + plotH).toFixed(1),
        stroke: "var(--neg)", "stroke-dasharray": "3 3", "stroke-width": 1.4,
      }));
      visual.append(el("circle", {
        cx: cx.toFixed(1), cy: cy.toFixed(1), r: 5.5,
        fill: isLimited ? "var(--paper)" : "var(--neg)",
        stroke: isLimited ? "var(--neg)" : "var(--paper)",
        "stroke-width": 2,
      }));
      const flipLeft = cx > padL + plotW * 0.58;
      const pillText = `${formatDuration(explanation.input.deltaDays)} · ${Math.round(explanation.rawProbability * 100)}%`;
      const pillW = Math.max(92, pillText.length * 7.5 + 14);
      const pillX = flipLeft ? Math.max(padL + 2, cx - pillW - 10) : Math.min(W - padR - pillW, cx + 10);
      const pillY = Math.max(padT + 2, Math.min(padT + plotH - 24, cy - 28));
      visual.append(el("rect", {
        x: pillX.toFixed(1), y: pillY.toFixed(1), width: pillW.toFixed(1), height: 22, rx: 9,
        fill: "var(--paper)", stroke: "var(--neg)", "stroke-width": 1,
      }));
      visual.append(el("text", {
        x: (pillX + pillW / 2).toFixed(1), y: (pillY + 15).toFixed(1),
        "text-anchor": "middle", fill: "var(--ink)", "font-size": 12, "font-weight": 700,
      }, pillText));
    }

    svg.replaceChildren(titleNode, descNode, visual);
  }

  function updatePlayground() {
    if (typeof Study === "undefined" || typeof MODEL_PARAMETERS === "undefined") return;

    const seen = Math.max(0, Math.min(50, Number(seenInput.value)));
    correctInput.max = String(seen);
    const correct = Math.max(0, Math.min(seen, Number(correctInput.value)));
    if (Number(correctInput.value) !== correct) correctInput.value = String(correct);
    const deltaDays = sliderToDays(deltaInput.value);
    const length = Math.max(2, Math.min(15, Number(lengthInput.value)));
    const pos = posSelect.value || "n";

    if (seenVal) seenVal.textContent = String(seen);
    if (correctVal) correctVal.textContent = String(correct);
    if (deltaVal) deltaVal.textContent = formatDuration(deltaDays);
    if (lengthVal) lengthVal.textContent = String(length);

    const exp = Study.explain({ deltaDays, seen, correct, length, pos }, MODEL_PARAMETERS);

    if (probValueEl) {
      probValueEl.textContent = exp.probability === null ? "—" : Math.round(exp.probability * 100) + "%";
    }
    if (statusTextEl) {
      statusTextEl.classList.remove("is-ok", "is-limited");
      if (exp.status === "in_range") {
        statusTextEl.textContent = "Модель активна (in_range)";
        statusTextEl.classList.add("is-ok");
      } else if (exp.status === "limited_support") {
        statusTextEl.textContent = "Мало данных: приоритет по дате (limited_support)";
        statusTextEl.classList.add("is-limited");
      } else {
        statusTextEl.textContent = "Вне диапазона обучения: приоритет по дате (outside_training)";
      }
    }
    if (flagsLineEl) {
      if (exp.flags && exp.flags.length) {
        flagsLineEl.textContent = "Флаги применимости: " + exp.flags.map(f => FLAG_LABELS[f] || f).join("; ");
        flagsLineEl.hidden = false;
      } else {
        flagsLineEl.textContent = "";
        flagsLineEl.hidden = true;
      }
    }

    renderPlaygroundCurve(curveSvgEl, exp);

    if (logitReadoutEl && contributionsEl) {
      if (!exp.contributions || !exp.contributions.length || exp.logit === null) {
        logitReadoutEl.textContent = "seen = 0";
        const note = document.createElement("p");
        note.className = "pg-flags-line";
        note.textContent = "При seen = 0 вероятность не оценивается; график показывает иллюстративный профиль после 1-го верного ответа.";
        contributionsEl.replaceChildren(note);
      } else {
        logitReadoutEl.textContent = `prior ${exp.intercept.toFixed(2)}, итог z = ${exp.logit.toFixed(2)}`;
        const maxAbs = Math.max(0.5, ...exp.contributions.map(c => Math.abs(c.contribution)));
        const rows = exp.contributions.map(item => {
          const row = document.createElement("div");
          row.className = "pg-contrib-row";
          const name = document.createElement("span");
          name.className = "pg-contrib-name";
          name.textContent = `${item.label} (${item.displayValue})`;
          const track = document.createElement("div");
          track.className = "pg-contrib-bar-wrap";
          const bar = document.createElement("div");
          const isPos = item.contribution >= 0;
          bar.className = "pg-contrib-bar " + (isPos ? "is-pos" : "is-neg");
          const pct = Math.min(50, (Math.abs(item.contribution) / maxAbs) * 50);
          bar.style.width = pct.toFixed(1) + "%";
          track.append(bar);
          const delta = document.createElement("span");
          delta.className = "pg-contrib-delta " + (isPos ? "is-pos" : "is-neg");
          delta.textContent = (isPos ? "+" : "") + item.contribution.toFixed(2);
          row.append(name, track, delta);
          return row;
        });
        contributionsEl.replaceChildren(...rows);
      }
    }
  }

  function applyPreset(key) {
    const preset = PRESETS[key];
    if (!preset) return;
    seenInput.value = String(preset.seen);
    correctInput.max = String(preset.seen);
    correctInput.value = String(preset.correct);
    deltaInput.value = String(daysToSlider(preset.deltaDays));
    lengthInput.value = String(preset.length);
    posSelect.value = preset.pos;
    updatePlayground();
  }

  for (const radio of presetRadios) {
    radio.addEventListener("change", () => {
      if (radio.checked) applyPreset(radio.value);
    });
  }
  function clearPresetSelection() {
    for (const radio of presetRadios) radio.checked = false;
  }
  for (const input of [seenInput, correctInput, deltaInput, lengthInput, posSelect]) {
    if (!input) continue;
    input.addEventListener("input", () => { clearPresetSelection(); updatePlayground(); });
    input.addEventListener("change", () => { clearPresetSelection(); updatePlayground(); });
  }

  /* Native Specification Dialog */
  const specDialog = document.getElementById("model-spec-dialog");
  const openSpecBtn = document.getElementById("open-model-spec");
  const closeSpecBtn = document.getElementById("close-model-spec");
  if (specDialog && openSpecBtn && closeSpecBtn) {
    openSpecBtn.addEventListener("click", () => specDialog.showModal());
    closeSpecBtn.addEventListener("click", () => { specDialog.close(); openSpecBtn.focus(); });
    specDialog.addEventListener("click", event => {
      if (event.target === specDialog) { specDialog.close(); openSpecBtn.focus(); }
    });
  }

  applyPreset("fragile");
})();
