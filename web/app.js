"use strict";

const $ = id => document.getElementById(id);
const KEY = "wortzeit:v1";
const THEME_KEY = "wortzeit:theme";
const LOCAL_MIGRATION_KEY = "wortzeit:local-storage-migration";
const MAX_BACKUP_BYTES = 4 * 1024 * 1024;
const POS = new Set(["", "n", "vblex", "adj", "adv"]);
const PAGES = ["today", "deck", "progress"];
const BUILTIN_CARDS = [...STARTER_CARDS, ...LEVEL_CARDS];
const BUILTIN_IDS = new Set(BUILTIN_CARDS.map(card => card.id));
const CARD_FIELDS = ["de", "ru", "pos", "detail", "example"];
const LEVELS = ["A1", "A2", "B1"];
const dateFormat = new Intl.DateTimeFormat("ru", {day: "numeric", month: "long"});
const dates = new Intl.DateTimeFormat("ru", {weekday: "long", day: "numeric", month: "long"});
const percent = new Intl.NumberFormat("ru", {style: "percent"});
const percentOne = new Intl.NumberFormat("ru", {style: "percent", maximumFractionDigits: 1});
const statuses = ["in_range", "limited_support", "outside_training"];
const STATUS_LABELS = Object.freeze({
  in_range: "● Модель активна",
  limited_support: "◐ Мало данных — по дате",
  outside_training: "○ Вне диапазона обучения",
});
const GENDER_META = Object.freeze({
  der: {cls: "is-der", tag: "der · муж.", artCls: "art-der"},
  die: {cls: "is-die", tag: "die · жен.", artCls: "art-die"},
  das: {cls: "is-das", tag: "das · ср.", artCls: "art-das"},
  pl: {cls: "is-pl", tag: "die · мн.", artCls: "art-pl"},
});
const FLAG_LABELS = Object.freeze({
  no_review_history: "нет истории ответов (холодный старт)",
  history_outside_training: "число повторений выше максимума обучающей выборки",
  limited_history_support: "менее 3 повторений (либо больше 99-го процентиля train)",
  interval_outside_training: "интервал за пределами обучающих данных",
  limited_interval_support: "редкий интервал (короче 96 с или длиннее 218 дн.)",
  uncommon_part_of_speech: "редкая или неуказанная часть речи",
  uncommon_word_length: "нетипичная длина слова (< 2 или > 13 символов)",
});
const clean = value => value.trim().normalize("NFC");

const emptyState = ProfileState.empty;
let state = emptyState();
let previousGuest = null;
let current = null;
let currentDay = null;
let revealed = false;
let articleAnswer = null;
let lastQueueComparison = null;
let page = "today";

function message(text) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

function readCardFields(card) {
  if (!card || !POS.has(card.pos)) throw new Error("В копии есть повреждённая карточка.");
  const fields = {pos: card.pos};
  for (const [key, limit] of [["de", 96], ["ru", 120], ["detail", 140], ["example", 180]]) {
    if (typeof card[key] !== "string" || card[key].length > limit) throw new Error("В копии есть повреждённая карточка.");
    fields[key] = clean(card[key]);
  }
  if (!fields.de || !fields.ru) throw new Error("В копии есть карточка без слова или перевода.");
  return fields;
}

function validLimits(limits) {
  return limits && Number.isInteger(limits.total) && limits.total >= 1 && limits.total <= 100 &&
    Number.isInteger(limits.fresh) && limits.fresh >= 0 && limits.fresh <= limits.total;
}

function readBackup(value) {
  if (value?.version !== 1 || !Array.isArray(value.customCards) || !Array.isArray(value.reviews) ||
      value.customCards.length > 2000 || value.reviews.length > 100_000) {
    throw new Error("Формат копии не распознан.");
  }
  const ids = new Set(BUILTIN_IDS);
  const customCards = value.customCards.map(card => {
    if (!card || typeof card.id !== "string" || !/^custom-[a-z0-9-]{8,80}$/.test(card.id) ||
        ids.has(card.id)) throw new Error("В копии есть повреждённая карточка.");
    ids.add(card.id);
    return {id: card.id, ...readCardFields(card), topic: "Мои слова"};
  });
  const inputEdits = value.edits ?? [];
  const edited = new Set();
  if (!Array.isArray(inputEdits) || inputEdits.length > BUILTIN_IDS.size) throw new Error("В копии есть повреждённые правки карточек.");
  const edits = inputEdits.map(card => {
    if (!BUILTIN_IDS.has(card?.id) || edited.has(card.id)) throw new Error("В копии есть повреждённые правки карточек.");
    edited.add(card.id);
    return {id: card.id, ...readCardFields(card)};
  });
  const answered = new Set();
  const validDay = date => {
    if (typeof date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return false;
    const parsed = new Date(date + "T12:00:00Z");
    return Number.isFinite(+parsed) && parsed.toISOString().slice(0, 10) === date;
  };
  const reviews = value.reviews.map(event => {
    if (!event) throw new Error("В копии есть повреждённый ответ.");
    const {cardId, at, day, correct, streak, due, modelStatus, forecast} = event;
    const direction = Study.directionOf(event);
    if (!ids.has(cardId) || !Number.isSafeInteger(at) || at < 0 || at > 253402300799999 ||
        !Study.DIRECTIONS.includes(direction) ||
        !validDay(day) || typeof correct !== "boolean" ||
        !Number.isInteger(streak) || streak < 0 || streak > 5 ||
        !validDay(due) || due <= day ||
        !statuses.includes(modelStatus) ||
        (modelStatus === "in_range" ? (!Number.isFinite(forecast) || forecast < 0 || forecast > 1) : forecast !== null)) {
      throw new Error("В копии есть повреждённый ответ.");
    }
    const key = Study.cardKey(cardId, direction) + ":" + day;
    if (answered.has(key)) throw new Error("В копии есть повторяющиеся ответы.");
    answered.add(key);
    const retryAt = event.retryAt;
    if (retryAt !== undefined && (correct || !Number.isSafeInteger(retryAt) || retryAt < at || retryAt > 253402300799999)) {
      throw new Error("В копии повреждена повторная попытка.");
    }
    return {cardId, direction, at, day, correct, streak, due, modelStatus, forecast,
      ...(retryAt === undefined ? {} : {retryAt})};
  }).sort((a, b) => a.at - b.at);
  const excludedIds = value.excludedIds ?? [];
  if (!Array.isArray(excludedIds) || !excludedIds.every(id => ids.has(id))) {
    throw new Error("В копии повреждён список скрытых карточек.");
  }
  const inputCollections = value.collections ?? [];
  if (!Array.isArray(inputCollections) || inputCollections.length > 100) {
    throw new Error("В копии повреждён список сборников.");
  }
  const collectionIds = new Set();
  const collections = inputCollections.map(collection => {
    if (!collection || typeof collection.id !== "string" || !/^pack-[a-z0-9-]{8,80}$/.test(collection.id) ||
        collectionIds.has(collection.id) || typeof collection.name !== "string" ||
        collection.name.length > 60 || !clean(collection.name) ||
        !Array.isArray(collection.cardIds) || !collection.cardIds.every(id => ids.has(id))) {
      throw new Error("В копии повреждён сборник.");
    }
    collectionIds.add(collection.id);
    return {id: collection.id, name: clean(collection.name), cardIds: [...new Set(collection.cardIds)].sort()};
  });
  const choices = ["all", "starter", "custom", ...LEVELS, ...collectionIds];
  const activePack = choices.includes(value.activePack) ? value.activePack : "all";
  const direction = Study.DIRECTIONS.includes(value.direction) ? value.direction : Study.DEFAULT_DIRECTION;
  const limits = validLimits(value.limits)
    ? {total: value.limits.total, fresh: value.limits.fresh} : {...Study.DEFAULT_LIMITS};
  const articleMode = Boolean(value.articleMode);
  return {version: 1, customCards, edits, reviews, excludedIds: [...new Set(excludedIds)].sort(),
    collections, activePack, direction, limits, articleMode};
}

function save(next) {
  state = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
    return true;
  } catch {
    message("Браузер не сохранил изменения. Скачай копию во вкладке «Прогресс», прежде чем закрыть страницу.");
    return false;
  }
}

function readSaved(key) {
  const raw = localStorage.getItem(key);
  return raw === null ? null : readBackup(JSON.parse(raw));
}

function readLegacy(key) {
  try { return readSaved(key); }
  catch { return null; } // Leave an unreadable old record untouched.
}

function migratePreviousStorage() {
  const marker = localStorage.getItem(LOCAL_MIGRATION_KEY);
  const guest = readLegacy("wortzeit:account:demo-guest");
  if (ProfileState.hasData(guest ?? emptyState()) && marker !== "guest") previousGuest = guest;
  if (marker) return;

  const personal = readLegacy("wortzeit:account:demo-personal");
  const source = ProfileState.hasData(personal ?? emptyState()) ? "personal"
    : previousGuest && !ProfileState.hasData(state) ? "guest" : null;
  if (!source) {
    if (previousGuest) localStorage.setItem(LOCAL_MIGRATION_KEY, "separate");
    return;
  }
  const next = source === "personal" ? ProfileState.mergeLegacy(state, personal) : guest;
  if (save(readBackup(next))) {
    localStorage.setItem(LOCAL_MIGRATION_KEY, source);
    if (source === "guest") previousGuest = null;
    message("Прежняя история добавлена в прогресс этого браузера.");
  }
}

let currentStorageReadable = false;
try {
  state = readSaved(KEY) ?? emptyState();
  currentStorageReadable = true;
} catch {
  message("Историю из этого браузера не удалось открыть. Если у тебя есть копия, её можно загрузить во вкладке «Прогресс».");
}
try {
  if (currentStorageReadable) migratePreviousStorage();
} catch {
  // A bad or unavailable legacy profile must not block the current collection.
}

function cards() {
  const edits = new Map(state.edits.map(card => [card.id, card]));
  return [...BUILTIN_CARDS.map(card => edits.has(card.id) ? {...card, ...edits.get(card.id)} : card), ...state.customCards];
}

function inPack(card, pack) {
  if (pack === "all") return true;
  if (pack === "starter" || pack === "custom") return card.id.startsWith(pack + "-");
  if (LEVELS.includes(pack)) return card.level === pack;
  return state.collections.find(collection => collection.id === pack)?.cardIds.includes(card.id) || false;
}

function packOptions(select, selected) {
  const entries = [["Все карточки", "all"], ["Стартовая колода", "starter"], ...LEVELS.map(level => [level, level]),
    ["Добавленные мной", "custom"], ...state.collections.map(collection => [collection.name, collection.id])];
  select.replaceChildren(...entries.map(([name, id]) => new Option(name, id)));
  if (entries.some(([, id]) => id === selected)) select.value = selected;
}

function usePack(id) {
  save({...state, activePack: id});
  if (page === "today") renderToday();
  else location.hash = "today";
}

function renderMissedToday(activeCards) {
  const byId = new Map(activeCards.map(card => [card.id, card]));
  const missed = state.reviews.filter(event => event.day === currentDay && !event.correct &&
    Study.directionOf(event) === state.direction && byId.has(event.cardId));
  const panel = $("missed-today");
  panel.hidden = missed.length === 0;
  if (panel.hidden) panel.open = false;
  $("missed-count").textContent = missed.length;
  const germanFirst = state.direction === "de-ru";
  $("missed-words").replaceChildren(...missed.reverse().map(event => {
    const card = byId.get(event.cardId);
    const item = document.createElement("details");
    const prompt = document.createElement("summary");
    const answer = document.createElement("p");
    prompt.lang = germanFirst ? "de" : "ru";
    prompt.textContent = germanFirst ? card.de : card.ru;
    answer.lang = germanFirst ? "ru" : "de";
    answer.textContent = germanFirst ? card.ru : card.de;
    item.append(prompt, answer);
    return item;
  }));
}

function applyTheme(theme) {
  const dark = theme === "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", dark ? "#0D1017" : "#0B57D0");
  const btn = $("theme-toggle");
  if (btn) {
    btn.setAttribute("aria-pressed", String(dark));
    btn.setAttribute("aria-label", dark ? "Включить светлую тему" : "Переключить тёмную тему");
    $("theme-icon").textContent = dark ? "☀" : "☾";
    $("theme-label").textContent = dark ? "Светлая" : "Ночная";
  }
}

function initTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    applyTheme(saved === "dark" ? "dark" : "light");
  } catch {
    applyTheme("light");
  }
}

function announce(text) {
  const sr = $("sr-status");
  if (!sr) return;
  sr.textContent = "";
  if (text) requestAnimationFrame(() => { sr.textContent = text; });
}

function genderKeyFor(card) {
  const parsed = Study.parseArticle(card.de, card.pos, card.detail);
  if (!parsed) return null;
  return parsed.isPlural ? "pl" : parsed.article;
}

function renderGermanLemma(container, card, {maskArticle = false, showGender = false} = {}) {
  const parsed = Study.parseArticle(card.de, card.pos, card.detail);
  if (parsed && maskArticle) {
    container.textContent = "___ " + parsed.stem;
    return null;
  }
  if (parsed && showGender) {
    const key = parsed.isPlural ? "pl" : parsed.article;
    const meta = GENDER_META[key];
    const artSpan = document.createElement("span");
    artSpan.className = "gender-article " + meta.cls;
    artSpan.textContent = parsed.article;
    container.replaceChildren(artSpan, document.createTextNode(" " + parsed.stem));
    return key;
  }
  container.textContent = card.de;
  return null;
}

function formatDurationShort(days) {
  if (days < 1 / 24) return Math.max(1, Math.round(days * 1440)) + "м";
  if (days < 1) return Math.max(1, Math.round(days * 24)) + "ч";
  if (days < 10) return days.toFixed(1).replace(/\.0$/, "") + "д";
  return Math.round(days) + "д";
}

const CURVE_DEFAULT_HINT = "Наведи курсор на график, чтобы проверить прогноз на любой будущий день (1м → 30д).";
let curveState = null;

function renderForgettingCurveSvg(svg, explanation) {
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, text = null) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text !== null) node.textContent = text;
    return node;
  };
  const W = 340;
  const H = 184;
  const padL = 40;
  const padR = 16;
  const padT = 24;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const curve = explanation.curve || [];
  const titleNode = el("title", {id: "ml-curve-svg-title"}, "Кривая прогнозируемой вероятности вспоминания");
  const hintEl = $("curve-scrub-hint");
  if (hintEl) hintEl.textContent = CURVE_DEFAULT_HINT;
  if (!curve.length) {
    curveState = null;
    const descNode = el("desc", {id: "ml-curve-svg-desc"}, "Нет активной карточки для построения кривой.");
    svg.replaceChildren(titleNode, descNode);
    return;
  }

  const firstPt = curve[0];
  const lastPt = curve[curve.length - 1];
  const descText = explanation.curveIllustrative
    ? `Иллюстративная кривая после 1-го верного ответа: от ${percentOne.format(firstPt.probability)} через 1 минуту до ${percentOne.format(lastPt.probability)} через 30 дней.`
    : `Статус ${explanation.status}. Текущий интервал ${formatDurationShort(explanation.input.deltaDays)}, прогноз ${percentOne.format(explanation.rawProbability)}. От ${percentOne.format(firstPt.probability)} (1м) до ${percentOne.format(lastPt.probability)} (30д).`;
  const descNode = el("desc", {id: "ml-curve-svg-desc"}, descText);

  const minP = Math.min(...curve.map(p => p.probability));
  const yMin = Math.max(0, Math.min(0.5, Math.floor((minP - 0.08) * 10) / 10));
  const yMax = 1.0;

  // True logarithmic time axis from 60s (1m) to 2,592,000s (30d)
  const logMin = Math.log(60);
  const logMax = Math.log(30 * 86400);
  const xScale = days => {
    const sec = Math.max(60, Math.min(30 * 86400, days * 86400));
    return padL + ((Math.log(sec) - logMin) / (logMax - logMin)) * plotW;
  };
  const yScale = p => padT + ((yMax - p) / Math.max(0.1, yMax - yMin)) * plotH;

  const nodes = [titleNode, descNode];
  const visual = el("g", {"aria-hidden": "true"});

  // Target retention reference zone (80%-90%, FSRS interpretive anchor)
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
      y: (bandTop + 11).toFixed(1),
      "text-anchor": "end",
      fill: "var(--muted)",
      "font-size": 9,
      "font-weight": 600,
    }, "80–90%"));
  }

  // Horizontal grid lines and Y labels
  const yTicks = [yMin, yMin + (yMax - yMin) / 2, yMax];
  for (const t of yTicks) {
    const y = yScale(t);
    visual.append(el("line", {
      x1: padL, x2: W - padR, y1: y.toFixed(1), y2: y.toFixed(1),
      stroke: "var(--chart-grid)", "stroke-dasharray": "3 3", "stroke-width": 1,
    }));
    visual.append(el("text", {
      x: padL - 7, y: (y + 3.5).toFixed(1), "text-anchor": "end",
      fill: "var(--muted)", "font-size": 10,
    }, Math.round(t * 100) + "%"));
  }

  // Evenly spaced log-time ticks: 1m, 1h, 1d, 7d, 30d
  const xTicks = [
    [1 / 1440, "1м", "start"],
    [1 / 24, "1ч", "middle"],
    [1, "1д", "middle"],
    [7, "7д", "middle"],
    [30, "30д", "end"],
  ];
  for (const [d, label, anchor] of xTicks) {
    const x = xScale(d);
    visual.append(el("text", {
      x: x.toFixed(1), y: H - 9, "text-anchor": anchor,
      fill: "var(--muted)", "font-size": 10,
    }, label));
  }

  // Curve stroke & area encoding: solid (in_range) / dashed (limited_support) / dotted (illustrative)
  const pts = curve.map(pt => [xScale(pt.days), yScale(pt.probability)]);
  const lineD = pts.map(([x, y], i) => (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1)).join(" ");
  const areaD = lineD + ` L${pts.at(-1)[0].toFixed(1)} ${(padT + plotH).toFixed(1)} L${pts[0][0].toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;
  const strokeDash = explanation.curveIllustrative ? "2 4" : explanation.status === "limited_support" ? "6 4" : null;
  const strokeColor = explanation.curveIllustrative ? "var(--muted)" : "var(--accent-ink)";

  visual.append(el("path", {d: areaD, fill: "var(--chart-area)", opacity: explanation.curveIllustrative ? 0.35 : 0.78}));
  visual.append(el("path", {
    d: lineD, fill: "none", stroke: strokeColor, "stroke-width": 2.5,
    "stroke-linecap": "round", "stroke-linejoin": "round",
    class: strokeDash ? "" : "curve-path-live",
    ...(strokeDash ? {"stroke-dasharray": strokeDash} : {}),
  }));

  // Direct endpoint percentage labels (1m & 30d)
  const startLabelY = Math.max(padT + 10, pts[0][1] - 7);
  const endLabelY = Math.max(padT + 10, pts.at(-1)[1] - 7);
  visual.append(el("text", {
    x: (pts[0][0] + 2).toFixed(1), y: startLabelY.toFixed(1),
    "text-anchor": "start", fill: "var(--ink-secondary)", "font-size": 9.5, "font-weight": 650,
  }, Math.round(firstPt.probability * 100) + "%"));
  visual.append(el("text", {
    x: (pts.at(-1)[0] - 2).toFixed(1), y: endLabelY.toFixed(1),
    "text-anchor": "end", fill: "var(--ink-secondary)", "font-size": 9.5, "font-weight": 650,
  }, Math.round(lastPt.probability * 100) + "%"));

  let nowCallout = null;
  if (explanation.curveIllustrative) {
    visual.append(el("text", {
      x: (padL + plotW / 2).toFixed(1),
      y: (padT + plotH - 12).toFixed(1),
      "text-anchor": "middle",
      fill: "var(--muted)",
      "font-size": 10,
      "font-weight": 600,
    }, "Иллюстративный профиль — нужен 1 ответ"));
  } else if (explanation.rawProbability !== undefined) {
    const cx = xScale(explanation.input.deltaDays);
    const cy = yScale(explanation.rawProbability);
    const isLimited = explanation.status === "limited_support";
    visual.append(el("line", {
      x1: cx.toFixed(1), x2: cx.toFixed(1), y1: padT, y2: (padT + plotH).toFixed(1),
      stroke: "var(--neg)", "stroke-dasharray": "2 2", "stroke-width": 1.3,
    }));
    visual.append(el("circle", {
      cx: cx.toFixed(1), cy: cy.toFixed(1), r: 5,
      class: "curve-now-dot",
      fill: isLimited ? "var(--paper)" : "var(--neg)",
      stroke: isLimited ? "var(--neg)" : "var(--paper)",
      "stroke-width": 2,
    }));
    // Collision-aware callout pill (fades out while interactive scrubber is active)
    const flipLeft = cx > padL + plotW * 0.62;
    const calloutText = `Сейчас · ${formatDurationShort(explanation.input.deltaDays)} · ${Math.round(explanation.rawProbability * 100)}%`;
    const pillW = Math.max(96, calloutText.length * 5.7 + 12);
    const pillX = flipLeft ? Math.max(padL + 2, cx - pillW - 8) : Math.min(W - padR - pillW, cx + 8);
    const pillY = Math.max(padT + 2, Math.min(padT + plotH - 22, cy - 26));
    nowCallout = el("g", {class: "curve-now-callout"});
    nowCallout.append(el("rect", {
      x: pillX.toFixed(1), y: pillY.toFixed(1), width: pillW.toFixed(1), height: 18, rx: 9,
      fill: "var(--paper)", stroke: "var(--neg)", "stroke-width": 1,
    }));
    nowCallout.append(el("text", {
      x: (pillX + pillW / 2).toFixed(1), y: (pillY + 12.2).toFixed(1),
      "text-anchor": "middle", fill: "var(--ink)", "font-size": 9.5, "font-weight": 700,
    }, calloutText));
    visual.append(nowCallout);
  }

  // Interactive Gemini-Iris scrubber overlay (updated by persistent SVG listener — zero listener leaks)
  const scrubGroup = el("g", {class: "curve-scrub-group", style: "display:none"});
  const scrubLine = el("line", {y1: padT, y2: (padT + plotH).toFixed(1), stroke: "var(--iris)", "stroke-width": 1.5, "stroke-dasharray": "3 2"});
  const scrubHalo = el("circle", {r: 9, fill: "var(--iris)", opacity: 0.22});
  const scrubDot = el("circle", {r: 4.5, fill: "var(--iris)", stroke: "var(--paper)", "stroke-width": 2});
  const scrubPill = el("rect", {height: 19, rx: 9.5, fill: "var(--paper)", stroke: "var(--iris)", "stroke-width": 1.25});
  const scrubText = el("text", {"text-anchor": "middle", fill: "var(--ink)", "font-size": 9.5, "font-weight": 720});
  scrubGroup.append(scrubLine, scrubHalo, scrubDot, scrubPill, scrubText);
  visual.append(scrubGroup);

  nodes.push(visual);
  svg.replaceChildren(...nodes);

  curveState = {
    W, H, padL, padR, padT, padB, plotW, plotH, logMin, logMax, xScale, yScale,
    baseInput: explanation.curveIllustrative ? {...explanation.input, seen: 1, correct: 1} : explanation.input,
    illustrative: Boolean(explanation.curveIllustrative),
    nowCallout,
    scrubGroup, scrubLine, scrubHalo, scrubDot, scrubPill, scrubText,
  };
}

function updateCurveScrub(clientX) {
  if (!curveState) return;
  const svg = $("forgetting-curve-svg");
  const rect = svg.getBoundingClientRect();
  if (!rect.width) return;
  const svgX = ((clientX - rect.left) / rect.width) * curveState.W;
  const clampedX = Math.max(curveState.padL, Math.min(curveState.padL + curveState.plotW, svgX));
  const t = (clampedX - curveState.padL) / curveState.plotW;
  const sec = Math.exp(curveState.logMin + t * (curveState.logMax - curveState.logMin));
  const days = sec / 86400;
  const assessed = Study.assess({...curveState.baseInput, deltaDays: days}, MODEL_PARAMETERS);
  const prob = assessed.probability;
  if (prob === null) return;

  const cx = curveState.xScale(days);
  const cy = curveState.yScale(prob);
  const label = `${formatDurationShort(days)} · ${percentOne.format(prob)}`;
  const pillW = Math.max(76, label.length * 5.8 + 14);
  const flipLeft = cx > curveState.padL + curveState.plotW * 0.58;
  const pillX = flipLeft
    ? Math.max(curveState.padL + 2, cx - pillW - 8)
    : Math.min(curveState.W - curveState.padR - pillW, cx + 8);
  const pillY = Math.max(curveState.padT + 2, Math.min(curveState.padT + curveState.plotH - 22, cy - 26));

  if (curveState.nowCallout) curveState.nowCallout.style.display = "none";
  curveState.scrubLine.setAttribute("x1", cx.toFixed(1));
  curveState.scrubLine.setAttribute("x2", cx.toFixed(1));
  curveState.scrubHalo.setAttribute("cx", cx.toFixed(1));
  curveState.scrubHalo.setAttribute("cy", cy.toFixed(1));
  curveState.scrubDot.setAttribute("cx", cx.toFixed(1));
  curveState.scrubDot.setAttribute("cy", cy.toFixed(1));
  curveState.scrubPill.setAttribute("x", pillX.toFixed(1));
  curveState.scrubPill.setAttribute("y", pillY.toFixed(1));
  curveState.scrubPill.setAttribute("width", pillW.toFixed(1));
  curveState.scrubText.setAttribute("x", (pillX + pillW / 2).toFixed(1));
  curveState.scrubText.setAttribute("y", (pillY + 12.8).toFixed(1));
  curveState.scrubText.textContent = label;
  curveState.scrubGroup.style.display = "";

  const hintEl = $("curve-scrub-hint");
  if (hintEl) {
    const prefix = curveState.illustrative ? "Иллюстративный прогноз" : "Прогноз";
    hintEl.textContent = `${prefix} через ${formatDurationShort(days)}: p(recall) = ${percentOne.format(prob)}`;
  }
}

function clearCurveScrub() {
  if (curveState?.nowCallout) curveState.nowCallout.style.display = "";
  if (curveState?.scrubGroup) curveState.scrubGroup.style.display = "none";
  const hintEl = $("curve-scrub-hint");
  if (hintEl) hintEl.textContent = CURVE_DEFAULT_HINT;
}

function updateProbRing(probability, status) {
  const ring = $("ml-prob-ring");
  const arc = $("ml-prob-arc");
  if (!ring || !arc) return;
  const circ = 2 * Math.PI * 22;
  if (probability === null || status === "outside_training") {
    ring.classList.add("is-empty");
    arc.style.strokeDashoffset = "0";
    arc.style.stroke = "";
    return;
  }
  ring.classList.remove("is-empty");
  const clamped = Math.max(0, Math.min(1, probability));
  arc.style.strokeDashoffset = (circ * (1 - clamped)).toFixed(2);
  arc.style.stroke = status === "limited_support" ? "var(--pl-accent)"
    : clamped < 0.75 ? "var(--neg)" : "var(--accent-ink)";
}

function renderMlInspector(cardItem, now, queueComp) {
  if (!cardItem) {
    $("ml-summary-prob").textContent = "";
    $("ml-summary-status").textContent = "○ Нет активной карточки";
    $("ml-summary-status").dataset.status = "outside_training";
    $("ml-prob-value").textContent = "—";
    updateProbRing(null, "outside_training");
    $("ml-score-sub").textContent = "";
    $("ml-status-code").textContent = "outside_training";
    $("ml-flags").hidden = true;
    $("ml-contrib-empty").hidden = false;
    $("ml-contrib-empty").textContent = "Когда в очереди появится карточка, здесь отобразится разбор модели.";
    $("ml-contrib-start").hidden = true;
    $("ml-contrib-end").hidden = true;
    $("ml-collinear-note").hidden = true;
    $("ml-contributions").replaceChildren();
    $("ml-logit-summary").textContent = "";
    $("ml-curve-caption").textContent = "";
    renderForgettingCurveSvg($("forgetting-curve-svg"), {curve: []});
    renderQueuePreview(queueComp, null);
    return;
  }

  const past = state.reviews.filter(event => event.cardId === cardItem.card.id &&
    Study.directionOf(event) === state.direction);
  const input = Study.modelInput(cardItem.card, past, now);
  const exp = Study.explain(input, MODEL_PARAMETERS);
  const displayProb = exp.probability !== null ? percentOne.format(exp.probability) : "—";

  $("ml-summary-prob").textContent = exp.probability !== null ? "p = " + percent.format(exp.probability) : "Новое слово";
  $("ml-summary-status").textContent = STATUS_LABELS[exp.status] || exp.status;
  $("ml-summary-status").dataset.status = exp.status;
  if (exp.probability !== null && globalThis.WortzeitMotion && $("ml-inspector").open) {
    $("ml-prob-value").textContent = displayProb;
    globalThis.WortzeitMotion.animateNumber(
      $("ml-prob-value"),
      exp.probability,
      v => percentOne.format(Math.max(0, Math.min(1, v))),
      Math.max(0, exp.probability - 0.14)
    );
  } else {
    $("ml-prob-value").textContent = displayProb;
  }
  updateProbRing(exp.probability, exp.status);
  $("ml-score-sub").textContent = exp.status === "in_range"
    ? "Участвует в ML-ранжировании"
    : exp.status === "limited_support"
    ? "Оценка справочная · очередь по дате"
    : "Оценка не выдаётся (нужно 3 ответа)";
  $("ml-status-code").textContent = exp.status;

  const flagsEl = $("ml-flags");
  if (exp.flags.length) {
    flagsEl.hidden = false;
    flagsEl.replaceChildren(...exp.flags.map(flag => {
      const li = document.createElement("li");
      li.textContent = (FLAG_LABELS[flag] || flag) + " (" + flag + ")";
      return li;
    }));
  } else {
    flagsEl.hidden = true;
    flagsEl.replaceChildren();
  }

  // Contributions breakdown (SHAP waterfall bookends + 2-row stacked diverging bars)
  const contribWrap = $("ml-contributions");
  const contribEmpty = $("ml-contrib-empty");
  const startBookend = $("ml-contrib-start");
  const endBookend = $("ml-contrib-end");
  const collinearNote = $("ml-collinear-note");
  const baselineProb = 1 / (1 + Math.exp(-exp.intercept));
  if (!exp.contributions.length) {
    contribEmpty.hidden = false;
    contribEmpty.textContent = "У этой карточки ещё нет истории ответов (холодный старт). Модель начнёт рассчитывать вклад признаков и p(recall) после первых повторений.";
    startBookend.hidden = true;
    endBookend.hidden = true;
    collinearNote.hidden = true;
    contribWrap.replaceChildren();
    $("ml-logit-summary").textContent = `prior = +${exp.intercept.toFixed(2)} (${percent.format(baselineProb)})`;
  } else {
    contribEmpty.hidden = true;
    $("ml-logit-summary").textContent = `z = ${exp.logit >= 0 ? "+" : ""}${exp.logit.toFixed(2)}`;
    startBookend.hidden = false;
    startBookend.replaceChildren(
      Object.assign(document.createElement("span"), {textContent: "Базовый prior (intercept)"}),
      Object.assign(document.createElement("span"), {textContent: `+${exp.intercept.toFixed(2)} (${percent.format(baselineProb)})`})
    );
    endBookend.hidden = false;
    endBookend.replaceChildren(
      Object.assign(document.createElement("span"), {textContent: "Итог (z → σ(z))"}),
      Object.assign(document.createElement("span"), {textContent: `${exp.logit >= 0 ? "+" : ""}${exp.logit.toFixed(2)} → ${displayProb}`})
    );
    collinearNote.hidden = !exp.contributions.some(item => item.key === "log1p_history_seen");

    const maxAbs = Math.max(0.25, ...exp.contributions.map(item => Math.abs(item.contribution)));
    const rows = exp.contributions.slice().sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).map((item, idx) => {
      const row = document.createElement("div");
      row.className = "ml-contrib-row";

      const top = document.createElement("div");
      top.className = "ml-contrib-top";
      const name = document.createElement("span");
      name.className = "ml-contrib-name";
      name.textContent = item.label;
      const valTag = document.createElement("small");
      valTag.textContent = item.displayValue;
      name.append(valTag);

      const num = document.createElement("span");
      const cls = Math.abs(item.contribution) < 0.005 ? "is-neutral" : item.contribution > 0 ? "is-pos" : "is-neg";
      num.className = "ml-contrib-val " + cls;
      num.textContent = (item.contribution >= 0 ? "+" : "") + item.contribution.toFixed(2);
      top.append(name, num);

      const track = document.createElement("span");
      track.className = "ml-bar-track";
      track.setAttribute("aria-hidden", "true");
      const zero = document.createElement("span");
      zero.className = "ml-bar-zero";
      const fill = document.createElement("span");
      const widthPct = Math.min(50, (Math.abs(item.contribution) / maxAbs) * 50);
      fill.className = "ml-bar-fill " + (item.contribution >= 0 ? "is-pos" : "is-neg");
      fill.style.width = widthPct.toFixed(1) + "%";
      fill.style.animationDelay = (idx * 35) + "ms";
      track.append(zero, fill);

      row.append(top, track);
      return row;
    });
    contribWrap.replaceChildren(...rows);
  }

  $("ml-curve-caption").textContent = exp.curveIllustrative
    ? "Пример после 1-го верного ответа"
    : `Интервал: ${formatDurationShort(input.deltaDays)}`;
  renderForgettingCurveSvg($("forgetting-curve-svg"), exp);
  renderQueuePreview(queueComp, cardItem.card.id);
}

function renderSlopegraph(queueComp, activeCardId) {
  const wrap = $("ml-slope-wrap");
  const svg = $("ml-slope-svg");
  if (!wrap || !svg) return;
  if (!queueComp || queueComp.dueCount < 2) {
    wrap.hidden = true;
    svg.replaceChildren();
    return;
  }
  const items = queueComp.items.slice(0, 6);
  const n = items.length;
  const dueSorted = items.slice().sort((a, b) => a.dueRank - b.dueRank);
  const dueSlotById = new Map(dueSorted.map((it, idx) => [it.card.id, idx]));

  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, text = null) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text !== null) node.textContent = text;
    return node;
  };
  const W = 340;
  const rowH = 22;
  const padY = 12;
  const H = padY * 2 + Math.max(1, n - 1) * rowH;
  const xL = 104;
  const xR = 236;
  const midX = (xL + xR) / 2;

  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const nodes = [];
  const trimWord = s => (s.length > 13 ? s.slice(0, 12) + "…" : s);

  // Draw curves first (non-active underneath, active on top)
  const orderedDraw = items.slice().sort((a, b) => Number(a.card.id === activeCardId) - Number(b.card.id === activeCardId));
  for (const item of orderedDraw) {
    const iL = dueSlotById.get(item.card.id);
    const iR = items.indexOf(item);
    const yL = padY + iL * rowH;
    const yR = padY + iR * rowH;
    const isActive = item.card.id === activeCardId;
    const stroke = isActive ? "var(--iris)"
      : item.rankDelta > 0 ? "var(--pos)"
      : item.rankDelta < 0 ? "var(--neg)"
      : "var(--border-control)";
    const width = isActive ? 2.8 : item.rankDelta !== 0 ? 1.9 : 1.35;
    const opacity = isActive ? 1 : item.rankDelta !== 0 ? 0.88 : 0.65;

    nodes.push(el("path", {
      d: `M ${xL} ${yL} C ${midX} ${yL}, ${midX} ${yR}, ${xR} ${yR}`,
      fill: "none", stroke, "stroke-width": width, "stroke-linecap": "round", opacity,
    }));
    nodes.push(el("circle", {cx: xL, cy: yL, r: isActive ? 4.2 : 3, fill: stroke}));
    nodes.push(el("circle", {cx: xR, cy: yR, r: isActive ? 4.2 : 3, fill: stroke}));

    nodes.push(el("text", {
      x: xL - 8, y: yL + 3.5, "text-anchor": "end",
      fill: isActive ? "var(--ink)" : "var(--ink-secondary)",
      "font-size": 10, "font-weight": isActive ? 740 : 560,
    }, `#${item.dueRank} ${trimWord(item.card.de)}`));

    const probStr = item.probability !== null ? percent.format(item.probability) : "Дата";
    nodes.push(el("text", {
      x: xR + 8, y: yR + 3.5, "text-anchor": "start",
      fill: isActive ? "var(--ink)" : "var(--ink-secondary)",
      "font-size": 10, "font-weight": isActive ? 740 : 560,
    }, `#${item.mlRank} · ${probStr}`));
  }

  svg.replaceChildren(...nodes);
  wrap.hidden = false;
}

function renderQueuePreview(queueComp, activeCardId) {
  const counts = $("ml-queue-counts");
  const emptyEl = $("ml-queue-empty");
  const interleaveNote = $("ml-queue-interleave-note");
  const wrap = $("ml-queue-table-wrap");
  const body = $("ml-queue-body");
  renderSlopegraph(queueComp, activeCardId);
  if (!queueComp || !queueComp.dueCount) {
    counts.textContent = "Просроченных: 0";
    interleaveNote.hidden = true;
    emptyEl.hidden = false;
    emptyEl.textContent = "Сейчас нет карточек на повторение — когда слова дойдут до плановой даты, здесь появится сравнение порядка ML-модели и сортировки по дате.";
    wrap.hidden = true;
    body.replaceChildren();
    return;
  }
  counts.textContent = `К повторению: ${queueComp.dueCount} · ML: ${queueComp.modelRankedCount} · дата: ${queueComp.scheduleCount}`;
  interleaveNote.hidden = !(queueComp.modelRankedCount > 0 && queueComp.scheduleCount > 0);
  emptyEl.hidden = true;
  wrap.hidden = false;
  const rows = queueComp.items.slice(0, 8).map(item => {
    const tr = document.createElement("tr");
    if (item.card.id === activeCardId) tr.className = "is-current";
    const deltaText = item.rankDelta > 0 ? "↑ +" + item.rankDelta : item.rankDelta < 0 ? "↓ " + item.rankDelta : "• 0";
    const deltaClass = item.rankDelta > 0 ? "rank-up" : item.rankDelta < 0 ? "rank-down" : "rank-same";

    const tdRank = document.createElement("td");
    tdRank.textContent = "#" + item.mlRank;

    const tdWord = document.createElement("td");
    tdWord.lang = "de";
    tdWord.textContent = item.card.de;

    const tdDue = document.createElement("td");
    tdDue.textContent = "#" + item.dueRank + " (" + item.due.slice(5) + ")";

    const tdDelta = document.createElement("td");
    tdDelta.className = deltaClass;
    tdDelta.textContent = deltaText;

    const tdProb = document.createElement("td");
    if (item.probability !== null) {
      const wrapProb = document.createElement("span");
      wrapProb.className = "prob-cell";
      const text = document.createElement("span");
      text.textContent = percentOne.format(item.probability);
      const track = document.createElement("span");
      track.className = "prob-mini-track";
      track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.className = "prob-mini-fill";
      fill.style.width = Math.round(item.probability * 100) + "%";
      track.append(fill);
      wrapProb.append(text, track);
      tdProb.append(wrapProb);
    } else {
      tdProb.textContent = "—";
    }

    const tdMode = document.createElement("td");
    const modeTag = document.createElement("span");
    modeTag.className = "mode-tag " + (item.reason === "model" ? "is-ml" : "is-schedule");
    modeTag.textContent = item.reason === "model" ? "ML" : "Дата";
    tdMode.append(modeTag);

    tr.append(tdRank, tdWord, tdDue, tdDelta, tdProb, tdMode);
    return tr;
  });
  body.replaceChildren(...rows);
}

function renderArticleDrill() {
  const drill = $("article-drill");
  const feedback = $("article-feedback");
  if (!current || !state.articleMode) {
    drill.hidden = true;
    return;
  }
  const parsed = Study.parseArticle(current.card.de, current.card.pos, current.card.detail);
  if (!parsed) {
    drill.hidden = true;
    return;
  }
  drill.hidden = false;
  const gKey = parsed.isPlural ? "pl" : parsed.article;
  const gMeta = GENDER_META[gKey];
  $("article-drill-label").textContent = parsed.isPlural ? "Выбери артикль (мн. число)" : "Выбери артикль";
  for (const btn of drill.querySelectorAll("[data-article]")) {
    const art = btn.dataset.article;
    btn.classList.remove("is-correct", "is-wrong", "art-der", "art-die", "art-das", "art-pl");
    btn.disabled = articleAnswer !== null;
    if (articleAnswer !== null) {
      if (art === parsed.article) {
        btn.classList.add("is-correct");
        if (gMeta) btn.classList.add(gMeta.artCls);
      } else if (art === articleAnswer) {
        btn.classList.add("is-wrong");
      }
    }
  }
  if (articleAnswer === null) {
    feedback.hidden = true;
    feedback.textContent = "";
    feedback.className = "article-feedback";
  } else {
    const ok = articleAnswer === parsed.article;
    feedback.hidden = false;
    feedback.className = "article-feedback " + (ok ? "is-correct" : "is-wrong");
    feedback.textContent = ok
      ? "✓ Верно: " + current.card.de
      : "✗ Правильный артикль: " + current.card.de;
  }
}

function renderToday(preferredCardId = null) {
  resetSwipe();
  Pronunciation.stop();
  const now = Date.now();
  const excluded = new Set(state.excludedIds);
  const activeCards = cards().filter(card => !excluded.has(card.id) && inPack(card, state.activePack));
  packOptions($("study-pack"), state.activePack);
  const result = Study.session(activeCards, state.reviews, now, MODEL_PARAMETERS, state.direction, state.limits);
  lastQueueComparison = Study.queueComparison(activeCards, state.reviews, now, MODEL_PARAMETERS, state.direction, state.limits);
  currentDay = Study.dayKey(now);
  renderMissedToday(activeCards);
  const activeById = new Map(activeCards.map(card => [card.id, card]));
  const today = state.reviews.filter(event => event.day === currentDay && Study.directionOf(event) === state.direction);
  const retries = [];
  today.forEach((event, index) => {
    if (!event.correct && event.retryAt === undefined && activeById.has(event.cardId)) {
      retries.push({card: activeById.get(event.cardId), reason: "retry", review: event,
        ready: today.length - index - 1 >= 2});
    }
  });
  const nextRetry = retries.find(item => item.ready) || (!result.queue.length && retries[0]);
  current = [...result.queue, ...retries].find(item => item.card.id === preferredCardId) ||
    nextRetry || result.queue[0] || null;
  $("retry-count").textContent = retries.length;
  $("retry-summary").hidden = !retries.length;
  revealed = false;
  articleAnswer = null;
  for (const button of document.querySelectorAll("[data-direction]")) {
    button.setAttribute("aria-pressed", String(button.dataset.direction === state.direction));
  }
  dirSlider.update(hasRenderedTodayOnce);
  hasRenderedTodayOnce = true;
  $("article-mode-toggle").setAttribute("aria-checked", String(Boolean(state.articleMode)));
  $("undo-review").disabled = lastReviewIndex() < 0;
  $("study-limits").elements.namedItem("total").value = state.limits.total;
  $("study-limits").elements.namedItem("fresh").value = state.limits.fresh;
  $("today-date").textContent = dates.format(now);
  const totalToday = Math.max(1, result.done + result.queue.length);
  $("session-count").textContent = " из " + (result.done + result.queue.length);
  $("session-progress").max = totalToday;
  $("session-progress").value = result.done;
  const progBar = $("session-progress-bar");
  if (progBar) progBar.style.width = Math.max(0, Math.min(100, (result.done / totalToday) * 100)).toFixed(1) + "%";
  $("review-count").textContent = result.reviewCount;
  $("new-count").textContent = result.newCount;
  $("done-count").textContent = result.done;
  $("card-area").hidden = !current;
  $("session-end").hidden = Boolean(current);
  if (!current) {
    $("done-text").textContent = !activeCards.length ? "В этой колоде пока нет активных карточек. Выбери другую колоду или добавь слова."
      : result.extra
      ? "Ты закончил сегодняшнюю порцию карточек. Очередь обновится завтра."
      : "К повторению пока ничего нет. Можно посмотреть прогресс или пополнить колоду.";
    $("queue-explanation").textContent = "Когда придёт день повторения, карточки появятся здесь.";
    renderMlInspector(null, now, lastQueueComparison);
    return;
  }
  const explanations = {
    new: "Это новое слово. После первого ответа карточка появится в очереди на следующее занятие.",
    retry: "Это вторая попытка после ошибки. Следующее плановое повторение — завтра.",
    schedule: "Подошёл день повторения. Для этой карточки пока используем обычное расписание.",
    model: "Подошёл день повторения. Модель поднимает в очереди слова, которые легче забыть.",
  };
  $("queue-explanation").textContent = explanations[current.reason];
  renderFace();
  renderMlInspector(current, now, lastQueueComparison);
}

function renderFace() {
  if (!current) return;
  const {card, reason} = current;
  const reversed = state.direction === "de-ru";
  const germanFace = reversed !== revealed;
  const parsedArt = Study.parseArticle(card.de, card.pos, card.detail);
  const hideArticle = Boolean(state.articleMode && parsedArt && !revealed && articleAnswer === null);
  const showGenderCue = Boolean(parsedArt && (revealed || articleAnswer !== null));

  const cardEl = $("flashcard");
  cardEl.setAttribute("aria-pressed", String(revealed));
  const genderKey = showGenderCue ? (parsedArt.isPlural ? "pl" : parsedArt.article) : null;
  if (genderKey) cardEl.dataset.gender = genderKey;
  else cardEl.removeAttribute("data-gender");

  const genderTag = $("card-gender");
  if (genderKey && GENDER_META[genderKey]) {
    genderTag.hidden = false;
    genderTag.className = "gender-tag " + GENDER_META[genderKey].cls;
    genderTag.textContent = GENDER_META[genderKey].tag;
  } else {
    genderTag.hidden = true;
    genderTag.textContent = "";
  }

  $("card-topic").textContent = reason === "retry" ? "Ещё раз после ошибки" : reason === "new" ? "Новое слово" : card.topic;
  $("card-side").textContent = (revealed ? "Ответ" : "Вопрос") + " · " + (germanFace ? "DE" : "RU");
  $("card-prompt").lang = reversed ? "de" : "ru";
  $("card-prompt").textContent = revealed ? (reversed ? card.de : card.ru) : "";
  const mainEl = $("card-main");
  mainEl.lang = germanFace ? "de" : "ru";
  if (germanFace) {
    renderGermanLemma(mainEl, card, {maskArticle: hideArticle, showGender: showGenderCue});
  } else {
    mainEl.textContent = card.ru;
  }
  mainEl.classList.toggle("is-long", (mainEl.textContent || "").length > 18);
  $("card-detail").textContent = revealed ? card.detail : "";
  $("card-detail").lang = "de";
  $("card-example").textContent = revealed ? card.example : "";
  $("card-cue").textContent = revealed ? "Нажми, чтобы вернуться к вопросу"
    : "Нажми на карточку, чтобы открыть ответ";
  $("already-known").hidden = reason !== "new";
  $("pronunciation").hidden = !revealed && !reversed;
  $("speak-example").hidden = !revealed || !card.example;
  $("sound-hint").hidden = Pronunciation.hasRecording(card, "word");
  const last = state.reviews.findLast(event => event.cardId === card.id && Study.directionOf(event) === state.direction);
  $("forgot-when").textContent = reason === "retry" ? "Завтра" : "Ещё раз сегодня";
  const {due} = Study.reviewSchedule(currentDay, last?.streak || 0, true);
  const wait = Math.round((Date.parse(due) - Date.parse(currentDay)) / 86_400_000);
  $("remembered-when").textContent = wait === 1 ? "Завтра" : "Через " + wait + " дн.";
  renderArticleDrill();
}

function triggerCardAnim(cls) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const el = $("flashcard");
  if (!el) return;
  el.classList.remove("is-flipping", "is-entering");
  void el.offsetWidth;
  el.classList.add(cls);
}

function flip() {
  if (!current) return;
  const focusWillHide = revealed && (document.activeElement === $("speak-example") ||
    (state.direction === "ru-de" && document.activeElement === $("speak-word")));
  revealed = !revealed;
  if (!revealed) Pronunciation.stop();
  renderFace();
  triggerCardAnim("is-flipping");
  announce(revealed ? "Ответ: " + (state.direction === "de-ru" ? current.card.ru : current.card.de) : "Показан вопрос");
  if (focusWillHide) $("flashcard").focus();
}

function animateSwipeExit(correct, fromSwipe = false) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
      typeof flashcard.animate !== "function") return false;

  const bounds = flashcard.getBoundingClientRect();
  const start = fromSwipe ? getComputedStyle(flashcard).transform : "translateX(0px) rotate(0deg) scale(1)";
  const copy = flashcard.cloneNode(true);
  copy.removeAttribute("id");
  for (const element of copy.querySelectorAll("[id]")) element.removeAttribute("id");
  copy.classList.remove("is-dragging", "is-flipping", "is-entering");
  copy.classList.add("swipe-exit-card");
  Object.assign(copy.style, {left: bounds.left + "px", top: bounds.top + "px",
    width: bounds.width + "px", height: bounds.height + "px"});

  const layer = document.createElement("div");
  layer.className = "swipe-exit-layer";
  layer.setAttribute("aria-hidden", "true");
  layer.inert = true;
  layer.append(copy);
  document.body.append(layer);

  const distance = fromSwipe
    ? (correct ? window.innerWidth - bounds.left + 40 : -bounds.right - 40)
    : (correct ? 140 : -140);
  const angle = fromSwipe ? (correct ? 14 : -14) : (correct ? 5 : -5);
  const endTransform = fromSwipe
    ? `translateX(${distance}px) rotate(${angle}deg)`
    : `translateX(${distance}px) translateY(-10px) rotate(${angle}deg) scale(0.95)`;
  const exit = copy.animate([
    {transform: start, opacity: 1},
    {transform: endTransform, opacity: 0},
  ], {duration: fromSwipe ? 260 : 240, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards"});
  const remove = () => layer.remove();
  exit.finished.then(remove, remove);
  return true;
}

function grade(correct, fromSwipe = false) {
  if (!current) return;
  const now = Date.now();
  if (currentDay !== Study.dayKey(now)) {
    renderToday();
    return;
  }
  let reviews;
  if (current.reason === "retry") {
    reviews = state.reviews.map(event => event === current.review ? {...event, retryAt: now} : event);
  } else {
    const event = Study.reviewEvent(current.card, state.reviews, now, correct, MODEL_PARAMETERS, state.direction);
    if (!event) {
      renderToday();
      return;
    }
    reviews = [...state.reviews, event];
  }
  const animate = animateSwipeExit(correct, fromSwipe);
  const saved = save({...state, reviews});
  if (saved) message("");
  if (fromSwipe) flashcard.classList.add("swipe-reset");
  renderToday();
  if (fromSwipe) {
    void flashcard.offsetWidth;
    flashcard.classList.remove("swipe-reset");
  }
  const next = current ? flashcard : $("session-end");
  if (animate && current) triggerCardAnim("is-entering");
  else if (animate) {
    next.animate([{opacity: 0, transform: "translateY(14px) scale(0.97)"}, {opacity: 1, transform: "translateY(0) scale(1)"}], {duration: 340, easing: "cubic-bezier(0.22, 1, 0.36, 1)"});
    globalThis.WortzeitMotion?.burstShapes(next);
  }
  if (current) flashcard.focus({preventScroll: true});
  else next.querySelector("a").focus({preventScroll: true});
}

function lastReviewIndex() {
  const today = Study.dayKey(Date.now());
  let last = -1;
  let latest = -1;
  state.reviews.forEach((event, index) => {
    const time = event.retryAt ?? event.at;
    if (event.day === today && time >= latest) {
      last = index;
      latest = time;
    }
  });
  return last;
}

function undoReview() {
  const index = lastReviewIndex();
  if (index < 0) return;
  const event = state.reviews[index];
  const card = cards().find(item => item.id === event.cardId);
  const activePack = card && inPack(card, state.activePack) ? state.activePack : "all";
  const reviews = state.reviews.slice();
  if (event.retryAt === undefined) reviews.splice(index, 1);
  else {
    const {retryAt, ...original} = event;
    reviews[index] = original;
  }
  const saved = save({...state, direction: Study.directionOf(event), activePack, reviews});
  renderToday(event.cardId);
  if (current) $("flashcard").focus();
  if (saved) message("Последний ответ отменён.");
}

function toggleExcluded(id) {
  const before = state.excludedIds.includes(id);
  const excludedIds = before ? state.excludedIds.filter(item => item !== id) : [...state.excludedIds, id];
  const saved = save({...state, excludedIds});
  navigate();
  if (saved) message(before ? "Карточка возвращена в занятия." : "Карточка убрана из очереди. Её можно вернуть в «Моих словах».");
}

function wordRow(card, label, isHistory = false) {
  const li = document.createElement("li");
  const text = document.createElement("div");
  const term = document.createElement("strong");
  const sub = document.createElement("small");
  const badge = document.createElement("span");
  term.lang = "de";
  renderGermanLemma(term, card, {maskArticle: false, showGender: true});
  sub.textContent = isHistory ? card.ru : [card.ru, card.level, card.topic].filter(Boolean).join(" · ");
  badge.className = "word-status";
  badge.textContent = label;
  text.append(term, sub);
  li.append(text, badge);
  return li;
}

function renderDeck() {
  const all = cards();
  const topics = [...new Set(all.map(card => card.topic))];
  const filter = $("topic-filter");
  const selected = filter.value;
  filter.replaceChildren(new Option("Все темы", ""), ...topics.map(topic => new Option(topic, topic)));
  if (topics.includes(selected)) filter.value = selected;
  packOptions($("deck-filter"), $("deck-filter").value || "all");
  const query = clean($("search").value).toLocaleLowerCase();
  const words = all.filter(card => inPack(card, $("deck-filter").value) && (!filter.value || card.topic === filter.value) &&
    (card.de + " " + card.ru).toLocaleLowerCase().includes(query));
  const past = Study.pastByCard(state.reviews.filter(event => Study.directionOf(event) === state.direction));
  const today = Study.dayKey(Date.now());
  const excluded = new Set(state.excludedIds);
  $("deck-caption").textContent = "Карточек в библиотеке: " + all.length;
  $("level-packs").replaceChildren(...LEVELS.map(level => packCard(level, all.filter(card => card.level === level).length, level, false)));
  $("word-list").replaceChildren(...words.map(card => {
    const last = past.get(card.id)?.at(-1);
    const label = last ? (last.due <= today ? "К повторению" : "С " + dateFormat.format(new Date(last.due + "T12:00:00"))) : "Новое";
    const hidden = excluded.has(card.id);
    const row = wordRow(card, hidden ? "Скрыто" : label);
    const controls = document.createElement("div");
    controls.className = "word-tools";
    controls.append(row.lastElementChild);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "text-button";
    button.textContent = hidden ? "Вернуть" : "Скрыть";
    button.setAttribute("aria-label", button.textContent + ": " + card.de);
    button.addEventListener("click", () => toggleExcluded(card.id));
    const collect = document.createElement("button");
    collect.type = "button";
    collect.className = "text-button";
    collect.textContent = "В сборник";
    collect.setAttribute("aria-label", "В сборник: " + card.de);
    collect.addEventListener("click", () => editCollections(card));
    const edit = document.createElement("button");
    edit.type = "button";
    edit.className = "text-button";
    edit.textContent = "Править";
    edit.setAttribute("aria-label", "Редактировать: " + card.de);
    edit.addEventListener("click", () => openWordEditor(card));
    controls.append(edit, collect, button);
    row.append(controls);
    return row;
  }));
  $("empty-search").hidden = words.length > 0;
}

function renderProgress() {
  const {reviews} = state;
  $("total-reviews").textContent = reviews.length;
  $("accuracy").textContent = reviews.length
    ? percent.format(reviews.filter(event => event.correct).length / reviews.length) : "—";
  $("learned-count").textContent = new Set(reviews.map(event => event.cardId)).size;
  const deck = new Map(cards().map(card => [card.id, card]));
  $("empty-history").hidden = reviews.length > 0;
  $("recent-reviews").replaceChildren(...reviews.slice(-8).reverse().map(event =>
    wordRow(deck.get(event.cardId), event.correct ? "Вспомнил" : "Не вспомнил", true)));
  renderStudyHistory();
  $("export-old-guest").hidden = previousGuest === null;
}

function packCard(name, count, id, personal) {
  const panel = document.createElement("article");
  panel.className = "panel pack-card";
  const title = document.createElement("h2");
  title.textContent = name;
  const text = document.createElement("p");
  text.textContent = "Карточек: " + count;
  const actions = document.createElement("div");
  actions.className = "pack-actions";
  const study = document.createElement("button");
  study.className = "button primary";
  study.type = "button";
  study.textContent = "Учить";
  study.setAttribute("aria-label", "Учить " + name);
  study.disabled = count === 0;
  study.addEventListener("click", () => usePack(id));
  const browse = document.createElement("button");
  browse.className = "button secondary";
  browse.type = "button";
  browse.textContent = personal ? "Открыть" : "Слова";
  browse.setAttribute("aria-label", "Слова " + name);
  browse.addEventListener("click", () => {
    $("search").value = "";
    $("topic-filter").value = "";
    packOptions($("deck-filter"), id);
    if (page === "deck") renderDeck();
    else location.hash = "deck";
  });
  actions.append(study, browse);
  panel.append(title, text, actions);
  return panel;
}

let pendingCollectionCard = null;
let collectionCardId = null;

function createCollection(card = null) {
  pendingCollectionCard = card;
  $("collection-name").value = "";
  $("collection-error").hidden = true;
  $("collection-dialog").showModal();
}

function editCollections(card) {
  if (!state.collections.length) {
    createCollection(card);
    return;
  }
  collectionCardId = card.id;
  $("card-collections-term").textContent = card.de;
  $("card-collection-options").replaceChildren(...state.collections.map(collection => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.name = "collection";
    box.value = collection.id;
    box.checked = collection.cardIds.includes(card.id);
    label.append(box, document.createTextNode(collection.name));
    return label;
  }));
  $("card-collections-dialog").showModal();
}

function renderStudyHistory() {
  $("personal-packs").replaceChildren(...state.collections.map(collection =>
    packCard(collection.name, collection.cardIds.length, collection.id, true)));
  $("empty-collections").hidden = Boolean(state.collections.length);
  const latest = new Map(state.reviews.map(event => [Study.cardKey(event.cardId, Study.directionOf(event)), event]));
  const learned = cards().filter(card => Study.DIRECTIONS.some(direction =>
    (latest.get(Study.cardKey(card.id, direction))?.streak || 0) >= 3));
  $("known-count").textContent = learned.length;
  $("empty-known").hidden = Boolean(learned.length);
  $("known-details").hidden = !learned.length;
  $("known-words").replaceChildren(...learned.map(card => wordRow(card, "Изучено")));
}

let hasNavigatedOnce = false;
let hasRenderedTodayOnce = false;
function navigate() {
  resetSwipe();
  Pronunciation.stop();
  const requested = location.hash.slice(1);
  const nextPage = PAGES.includes(requested) ? requested : requested === "account" ? "progress" : "today";
  const changed = hasNavigatedOnce && nextPage !== page;
  page = nextPage;
  hasNavigatedOnce = true;
  for (const name of PAGES) {
    const sec = $(name);
    sec.hidden = name !== page;
    sec.classList.remove("is-page-entering");
    if (changed && name === page) {
      void sec.offsetWidth;
      sec.classList.add("is-page-entering");
    }
    const nav = document.querySelector('nav a[data-page="' + name + '"]');
    if (name === page) nav.setAttribute("aria-current", "page");
    else nav.removeAttribute("aria-current");
  }
  navSlider.update(changed);
  if (page === "today") renderToday();
  if (page === "deck") renderDeck();
  if (page === "progress") renderProgress();
}

/* Umlaut character helper */
function insertAtCursor(input, char) {
  if (!input) return;
  const start = typeof input.selectionStart === "number" ? input.selectionStart : input.value.length;
  const end = typeof input.selectionEnd === "number" ? input.selectionEnd : input.value.length;
  const max = input.maxLength > 0 ? input.maxLength : Infinity;
  const next = input.value.slice(0, start) + char + input.value.slice(end);
  if (next.length > max) return;
  input.value = next;
  const pos = start + char.length;
  input.focus();
  if (typeof input.setSelectionRange === "function") input.setSelectionRange(pos, pos);
  input.dispatchEvent(new Event("input", {bubbles: true}));
}

let activeWordInput = null;
for (const name of ["de", "detail", "example"]) {
  const input = $("word-form").elements.namedItem(name);
  input.addEventListener("focus", () => { activeWordInput = input; });
}
$("search-umlauts").addEventListener("click", event => {
  const btn = event.target.closest("[data-char]");
  if (!btn) return;
  insertAtCursor($("search"), btn.dataset.char);
});
$("word-umlauts").addEventListener("click", event => {
  const btn = event.target.closest("[data-char]");
  if (!btn) return;
  insertAtCursor(activeWordInput || $("word-form").elements.namedItem("de"), btn.dataset.char);
});

/* Article mode & drill listeners */
$("article-mode-toggle").addEventListener("click", () => {
  const nextMode = !state.articleMode;
  save({...state, articleMode: nextMode});
  articleAnswer = null;
  $("article-mode-toggle").setAttribute("aria-checked", String(nextMode));
  renderFace();
});
$("article-drill").addEventListener("click", event => {
  const btn = event.target.closest("[data-article]");
  if (!btn || !current || articleAnswer !== null) return;
  articleAnswer = btn.dataset.article;
  const parsed = Study.parseArticle(current.card.de, current.card.pos, current.card.detail);
  renderFace();
  if (parsed && articleAnswer === parsed.article) {
    globalThis.WortzeitMotion?.burstShapes(btn);
  }
});

const flashcard = $("flashcard");
let gesture = null;
let ignoreCardClick = false;
let cancelSwipeSpring = null;

function resetSwipe() {
  if (cancelSwipeSpring) {
    cancelSwipeSpring();
    cancelSwipeSpring = null;
  }
  gesture = null;
  flashcard.classList.remove("is-dragging");
  flashcard.removeAttribute("data-swipe");
  flashcard.style.removeProperty("--swipe-x");
  flashcard.style.removeProperty("--swipe-angle");
  $("swipe-label").textContent = "";
}

/* Subtle fine-pointer 3D tilt & studio light sheen on flashcard */
if (window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
  flashcard.addEventListener("pointermove", event => {
    if (gesture?.dragging || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const rect = flashcard.getBoundingClientRect();
    const px = (event.clientX - rect.left) / rect.width;
    const py = (event.clientY - rect.top) / rect.height;
    flashcard.style.setProperty("--mx", (px * 100).toFixed(1) + "%");
    flashcard.style.setProperty("--my", (py * 100).toFixed(1) + "%");
    flashcard.style.setProperty("--tilt-x", ((0.5 - py) * 3.2).toFixed(2) + "deg");
    flashcard.style.setProperty("--tilt-y", ((px - 0.5) * 3.8).toFixed(2) + "deg");
  });
  flashcard.addEventListener("pointerleave", () => {
    flashcard.style.removeProperty("--tilt-x");
    flashcard.style.removeProperty("--tilt-y");
  });
}

flashcard.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0 || !current) return;
  if (cancelSwipeSpring) {
    cancelSwipeSpring();
    cancelSwipeSpring = null;
  }
  ignoreCardClick = false;
  gesture = {
    id: event.pointerId,
    x: event.clientX,
    y: event.clientY,
    lastX: event.clientX,
    lastT: performance.now(),
    vx: 0,
    distance: 0,
    dragging: false,
  };
});
flashcard.addEventListener("pointermove", event => {
  if (gesture?.id !== event.pointerId) return;
  const dx = event.clientX - gesture.x;
  const dy = event.clientY - gesture.y;
  const now = performance.now();
  const dt = Math.max(4, now - gesture.lastT);
  gesture.vx = ((event.clientX - gesture.lastX) / dt) * 1000;
  gesture.lastX = event.clientX;
  gesture.lastT = now;

  if (!gesture.dragging) {
    if (Math.abs(dy) > 12 && Math.abs(dy) > Math.abs(dx)) {
      resetSwipe();
      return;
    }
    if (Math.abs(dx) < 12 || Math.abs(dx) < Math.abs(dy) * 1.25) return;
    gesture.dragging = true;
    ignoreCardClick = true;
    if (event.pointerType === "mouse") flashcard.setPointerCapture(event.pointerId);
    flashcard.classList.add("is-dragging");
  }
  const distance = Math.max(-145, Math.min(145, dx * .68));
  gesture.distance = distance;
  flashcard.style.setProperty("--swipe-x", distance.toFixed(1) + "px");
  flashcard.style.setProperty("--swipe-angle", (distance / 26).toFixed(2) + "deg");
  flashcard.dataset.swipe = dx > 0 ? "right" : "left";
  $("swipe-label").textContent = dx > 0 ? "Вспомнил" : "Не вспомнил";
});
flashcard.addEventListener("pointerup", event => {
  if (gesture?.id !== event.pointerId) return;
  const dx = event.clientX - gesture.x;
  const dy = event.clientY - gesture.y;
  const threshold = Math.min(96, Math.max(48, flashcard.clientWidth * .2));
  const fastFlick = gesture.dragging && Math.abs(gesture.vx) > 620 && Math.abs(dx) >= 34 && Math.sign(gesture.vx) === Math.sign(dx);
  const shouldGrade = gesture.dragging && (fastFlick || Math.abs(dx) >= threshold) && Math.abs(dx) >= Math.abs(dy) * 1.2;
  const touched = event.pointerType === "touch" || event.pointerType === "pen";
  const shouldFlip = touched && !gesture.dragging && Math.abs(dx) <= 10 && Math.abs(dy) <= 10;
  if (shouldGrade) {
    grade(dx > 0, true);
    return;
  }
  if (gesture.dragging && Math.abs(gesture.distance) > 2 && globalThis.WortzeitMotion && !globalThis.WortzeitMotion.reducedMotion()) {
    const startDist = gesture.distance;
    const startVel = gesture.vx * 0.35;
    gesture = null;
    flashcard.removeAttribute("data-swipe");
    $("swipe-label").textContent = "";
    cancelSwipeSpring = globalThis.WortzeitMotion.spring({
      from: startDist,
      to: 0,
      velocity: startVel,
      preset: "defaultSpatial",
      precision: 0.25,
      onUpdate(val) {
        flashcard.style.setProperty("--swipe-x", val.toFixed(1) + "px");
        flashcard.style.setProperty("--swipe-angle", (val / 26).toFixed(2) + "deg");
      },
      onComplete() {
        cancelSwipeSpring = null;
        resetSwipe();
      },
    });
    return;
  }
  resetSwipe();
  if (shouldFlip) {
    ignoreCardClick = true;
    flip();
  }
});
flashcard.addEventListener("pointercancel", resetSwipe);
flashcard.addEventListener("lostpointercapture", resetSwipe);
flashcard.addEventListener("click", event => {
  if (ignoreCardClick && (event.detail !== 0 || event.pointerType === "touch" || event.pointerType === "pen")) {
    ignoreCardClick = false;
    return;
  }
  flip();
});
$("forgot").addEventListener("click", () => grade(false));
$("remembered").addEventListener("click", () => grade(true));
$("speak-word").addEventListener("click", event => {
  if (current && (revealed || state.direction === "de-ru")) Pronunciation.play(current.card, "word", event.currentTarget);
});
$("speak-example").addEventListener("click", event => {
  if (current && revealed) Pronunciation.play(current.card, "example", event.currentTarget);
});
$("already-known").addEventListener("click", () => {
  if (current?.reason !== "new") return;
  toggleExcluded(current.card.id);
  if (current) $("flashcard").focus();
});
$("search").addEventListener("input", renderDeck);
$("topic-filter").addEventListener("change", renderDeck);
$("deck-filter").addEventListener("change", renderDeck);
$("study-pack").addEventListener("change", event => usePack(event.currentTarget.value));
for (const button of document.querySelectorAll("[data-direction]")) {
  button.addEventListener("click", () => {
    if (state.direction === button.dataset.direction) return;
    save({...state, direction: button.dataset.direction});
    renderToday();
  });
}
$("undo-review").addEventListener("click", undoReview);
$("study-limits").addEventListener("submit", event => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const limits = {total: Number(form.get("total")), fresh: Number(form.get("fresh"))};
  $("limit-error").hidden = validLimits(limits);
  if (!validLimits(limits)) {
    $("limit-error").textContent = "Лимит новых карточек должен быть не больше общего лимита.";
    return;
  }
  const saved = save({...state, limits});
  renderToday();
  if (saved) message("Лимиты занятия обновлены.");
});

$("new-collection").addEventListener("click", () => createCollection());
$("close-collection").addEventListener("click", () => $("collection-dialog").close());
$("close-card-collections").addEventListener("click", () => $("card-collections-dialog").close());
$("collection-form").addEventListener("submit", event => {
  event.preventDefault();
  const name = clean($("collection-name").value);
  if (!name || state.collections.some(collection => collection.name.toLocaleLowerCase() === name.toLocaleLowerCase()) ||
      state.collections.length >= 100) {
    $("collection-error").textContent = "Нужно уникальное название. Можно хранить до 100 сборников.";
    $("collection-error").hidden = false;
    return;
  }
  const id = "pack-" + makeId();
  const cardIds = pendingCollectionCard ? [pendingCollectionCard.id] : [];
  const saved = save({...state, collections: [...state.collections, {id, name, cardIds}]});
  $("collection-dialog").close();
  navigate();
  if (saved) message(cardIds.length ? "Сборник создан. Карточка добавлена." : "Сборник создан.");
});
$("card-collections-form").addEventListener("submit", event => {
  event.preventDefault();
  const selected = new Set(new FormData(event.currentTarget).getAll("collection"));
  const collections = state.collections.map(collection => {
    const cardIds = collection.cardIds.filter(id => id !== collectionCardId);
    if (selected.has(collection.id)) cardIds.push(collectionCardId);
    return {...collection, cardIds: cardIds.sort()};
  });
  const saved = save({...state, collections});
  $("card-collections-dialog").close();
  if (saved) message("Подборки карточки обновлены.");
});

let editingCard = null;
function openWordEditor(card = null) {
  editingCard = card;
  activeWordInput = null;
  const form = $("word-form");
  form.reset();
  if (card) {
    for (const key of CARD_FIELDS) form.elements.namedItem(key).value = card[key];
  }
  $("form-title").textContent = card ? "Редактировать карточку" : "Добавить слово";
  $("save-word").textContent = card ? "Сохранить изменения" : "Сохранить карточку";
  $("form-error").hidden = true;
  $("word-dialog").showModal();
}
$("add-word").addEventListener("click", () => openWordEditor());
$("edit-current").addEventListener("click", () => { if (current) openWordEditor(current.card); });
$("close-word").addEventListener("click", () => $("word-dialog").close());

function makeId() {
  return globalThis.crypto?.randomUUID?.() || Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
}

$("word-form").addEventListener("submit", event => {
  event.preventDefault();
  const entries = new FormData(event.currentTarget);
  const fields = Object.fromEntries(CARD_FIELDS.map(key => [key, clean(entries.get(key))]));
  const card = {id: editingCard?.id ?? "custom-" + makeId(), ...fields, topic: "Мои слова"};
  const same = cards().some(item => item.id !== card.id && item.de.toLocaleLowerCase() === card.de.toLocaleLowerCase() &&
    item.ru.toLocaleLowerCase() === card.ru.toLocaleLowerCase());
  if (!card.de || !card.ru || same || (!editingCard && state.customCards.length >= 2000)) {
    $("form-error").textContent = same ? "Такая карточка уже есть." :
      (!card.de || !card.ru ? "Введи слово и перевод." : "В этой колоде достигнут лимит своих карточек.");
    $("form-error").hidden = false;
    return;
  }
  const update = Boolean(editingCard);
  let next;
  if (BUILTIN_IDS.has(card.id)) {
    next = {...state, edits: [...state.edits.filter(item => item.id !== card.id), {id: card.id, ...fields}]};
  } else {
    const customCards = update ? state.customCards.map(item => item.id === card.id ? card : item) : [...state.customCards, card];
    next = {...state, customCards};
  }
  const saved = save(next);
  event.currentTarget.reset();
  $("word-dialog").close();
  if (page === "today") {
    const wasRevealed = revealed;
    renderToday(card.id);
    if (current?.card.id === card.id && wasRevealed) {
      revealed = true;
      renderFace();
    }
    if (current) flashcard.focus();
  } else if (page === "deck") {
    $("search").value = card.de;
    $("topic-filter").value = "";
    if (!update) $("deck-filter").value = "custom";
    renderDeck();
  }
  if (saved) message(update ? "Карточка обновлена." : "Карточка добавлена.");
});

/* Bulk CSV / TSV import */
let pendingCsvResult = null;
function updateCsvPreview() {
  const raw = $("csv-text").value;
  $("csv-error").hidden = true;
  if (!raw.trim()) {
    pendingCsvResult = null;
    $("csv-preview-summary").hidden = true;
    $("csv-preview-list").hidden = true;
    $("confirm-csv-import").disabled = true;
    return;
  }
  try {
    const parsed = ProfileState.parseDelimitedCards(raw, cards());
    pendingCsvResult = parsed;
    const capacity = Math.max(0, 2000 - state.customCards.length);
    const importable = Math.min(parsed.cards.length, capacity);
    const parts = [`Готово к импорту: ${importable}`];
    if (parsed.skippedDuplicates) parts.push(`дублей пропущено: ${parsed.skippedDuplicates}`);
    if (parsed.errors.length) parts.push(`пропущено с ошибками: ${parsed.errors.length}`);
    if (parsed.cards.length > capacity) parts.push(`лимит своих карточек: 2000`);
    $("csv-preview-summary").textContent = parts.join(" · ");
    $("csv-preview-summary").hidden = false;
    const list = $("csv-preview-list");
    if (importable > 0) {
      list.hidden = false;
      list.replaceChildren(...parsed.cards.slice(0, 5).map(item => {
        const li = document.createElement("li");
        const term = document.createElement("strong");
        term.lang = "de";
        term.textContent = item.de;
        const tr = document.createElement("span");
        tr.textContent = item.ru;
        li.append(term, tr);
        return li;
      }));
    } else {
      list.hidden = true;
      list.replaceChildren();
    }
    $("confirm-csv-import").disabled = importable === 0;
  } catch (error) {
    pendingCsvResult = null;
    $("csv-preview-summary").hidden = true;
    $("csv-preview-list").hidden = true;
    $("csv-error").textContent = error.message;
    $("csv-error").hidden = false;
    $("confirm-csv-import").disabled = true;
  }
}

function openCsvDialog() {
  $("csv-text").value = "";
  $("csv-file").value = "";
  $("csv-file-name").textContent = "или вставь строки ниже";
  updateCsvPreview();
  $("csv-dialog").showModal();
}

$("open-csv-import").addEventListener("click", openCsvDialog);
$("open-csv-import-deck").addEventListener("click", openCsvDialog);
$("close-csv").addEventListener("click", () => $("csv-dialog").close());
$("csv-choose-file").addEventListener("click", () => $("csv-file").click());
$("csv-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  if (file.size > MAX_BACKUP_BYTES) {
    $("csv-error").textContent = "Файл слишком большой. Максимум 4 МБ.";
    $("csv-error").hidden = false;
    return;
  }
  $("csv-file-name").textContent = file.name;
  $("csv-text").value = await file.text();
  updateCsvPreview();
});
$("csv-text").addEventListener("input", updateCsvPreview);
$("csv-form").addEventListener("submit", event => {
  event.preventDefault();
  if (!pendingCsvResult || !pendingCsvResult.cards.length) return;
  const capacity = Math.max(0, 2000 - state.customCards.length);
  const toAdd = pendingCsvResult.cards.slice(0, capacity).map(fields => ({
    id: "custom-" + makeId(),
    ...fields,
    topic: "Мои слова",
  }));
  if (!toAdd.length) {
    $("csv-error").textContent = "Достигнут лимит 2000 своих карточек.";
    $("csv-error").hidden = false;
    return;
  }
  const saved = save({...state, customCards: [...state.customCards, ...toAdd]});
  const skipped = pendingCsvResult.skippedDuplicates;
  $("csv-dialog").close();
  if (page === "deck") {
    $("deck-filter").value = "custom";
    renderDeck();
  } else {
    navigate();
  }
  if (saved) {
    const suffix = skipped ? ` (дублей пропущено: ${skipped})` : "";
    message(`Импортировано карточек: ${toAdd.length}${suffix}.`);
  }
});

function downloadBackup(data, prefix) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
  const a = document.createElement("a");
  a.href = url;
  a.download = prefix + "-" + Study.dayKey(Date.now()) + ".json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
$("export").addEventListener("click", () => downloadBackup(state, "wortzeit"));
$("export-old-guest").addEventListener("click", () => {
  if (previousGuest) downloadBackup(previousGuest, "wortzeit-guest");
});
$("import").addEventListener("click", () => $("backup-file").click());
$("backup-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    if (file.size > MAX_BACKUP_BYTES) throw new Error("Копия слишком большая. Максимум 4 МБ.");
    const next = readBackup(JSON.parse(await file.text()));
    if (ProfileState.hasData(state) &&
        !window.confirm("Заменить текущие карточки и историю данными из копии?")) return;
    const saved = save(next);
    navigate();
    if (saved) message("Карточки и история восстановлены.");
  } catch (error) {
    message(error instanceof SyntaxError ? "Не удалось прочитать копию Wortzeit." : error.message);
  }
});

document.addEventListener("keydown", event => {
  if (page !== "today" || event.repeat || $("word-dialog").open || $("csv-dialog").open ||
      $("collection-dialog").open || $("card-collections-dialog").open ||
      event.target.closest("input, select, textarea, summary, [contenteditable]")) return;
  if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.code === "KeyZ") {
    if (lastReviewIndex() < 0) return;
    event.preventDefault();
    undoReview();
    return;
  }
  if (!current || event.ctrlKey || event.altKey || event.metaKey) return;
  if (event.key === " " && (!event.target.closest("button, a") || event.target === $("flashcard"))) {
    event.preventDefault();
    flip();
  } else if (["1", "2", "ArrowLeft", "ArrowRight"].includes(event.key)) {
    event.preventDefault();
    grade(event.key === "2" || event.key === "ArrowRight");
  } else if ((event.key === "r" || event.key === "R") && (revealed || state.direction === "de-ru")) {
    event.preventDefault();
    Pronunciation.play(current.card, "word", $("speak-word"));
  } else if (event.key === "i" || event.key === "I") {
    event.preventDefault();
    const insp = $("ml-inspector");
    insp.open = !insp.open;
  }
});

/* Theme toggle & native <dialog> backdrop dismissal + focus return */
initTheme();
$("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore private-mode quota */ }
});
const openMlBtn = $("open-ml-from-card");
if (openMlBtn) {
  openMlBtn.addEventListener("click", () => {
    const insp = $("ml-inspector");
    insp.open = true;
    insp.querySelector("summary")?.focus();
  });
}

for (const dlg of document.querySelectorAll("dialog")) {
  dlg.addEventListener("click", event => {
    if (event.target === dlg) dlg.close();
  });
}

/* Offline status indicator & PWA Service Worker registration */
function updateConnectionBadge() {
  const note = $("connection-badge") || document.querySelector(".sidebar-note");
  const mode = $("storage-mode");
  if (!note || !mode) return;
  const offline = navigator.onLine === false;
  note.classList.toggle("is-offline", offline);
  mode.textContent = offline ? "Офлайн · локально" : "Локально в браузере";
}
window.addEventListener("online", updateConnectionBadge);
window.addEventListener("offline", updateConnectionBadge);
updateConnectionBadge();

if ("serviceWorker" in navigator && (location.protocol === "https:" || location.protocol === "http:")) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {
      // Service Worker registration failure must not block app usage.
    });
  });
}

/* Material 3 Expressive motion wiring (zero external libs, zero listener leaks) */
const Motion = globalThis.WortzeitMotion;
Motion?.attachRipples(
  document,
  ".button, .main-nav a, .direction-toggle button, .article-choices button, .umlaut-key, .mode-switch, .theme-toggle"
);
const navSlider = Motion
  ? Motion.createSlidingIndicator($("main-nav"), $("nav-slider"), () => document.querySelector('#main-nav a[aria-current="page"]'))
  : {update() {}};
const dirSlider = Motion
  ? Motion.createSlidingIndicator($("direction-toggle"), $("direction-slider"), () => document.querySelector('#direction-toggle [aria-pressed="true"]'))
  : {update() {}};
Motion?.initParallaxBand($("ml-story-band"));

/* Persistent single-registration scrubber listeners on the forgetting curve SVG */
const curveSvg = $("forgetting-curve-svg");
if (curveSvg) {
  curveSvg.addEventListener("pointermove", event => updateCurveScrub(event.clientX), {passive: true});
  curveSvg.addEventListener("pointerdown", event => updateCurveScrub(event.clientX), {passive: true});
  curveSvg.addEventListener("pointerleave", clearCurveScrub, {passive: true});
  curveSvg.addEventListener("pointercancel", clearCurveScrub, {passive: true});
}

/* Re-run spring probability counter when ML Inspector opens */
$("ml-inspector").addEventListener("toggle", () => {
  if ($("ml-inspector").open && current) {
    renderMlInspector(current, Date.now(), lastQueueComparison);
  }
});

if (document.fonts?.ready) {
  document.fonts.ready.then(() => {
    navSlider.update(false);
    dirSlider.update(false);
  });
}

window.addEventListener("hashchange", navigate);
window.addEventListener("storage", event => {
  if (event.key !== KEY && event.key !== null) return;
  try {
    state = event.newValue ? readBackup(JSON.parse(event.newValue)) : emptyState();
    navigate();
  } catch {
    message("Не удалось обновить историю из другой вкладки.");
  }
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && page === "today" && currentDay !== Study.dayKey(Date.now())) renderToday();
});
navigate();
