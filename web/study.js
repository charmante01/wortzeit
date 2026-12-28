"use strict";

const Study = (() => {
  const DAY_MS = 86_400_000;
  const DEFAULT_LIMITS = Object.freeze({total: 10, fresh: 6});
  const INTERVALS = [1, 3, 7, 14, 30];
  const DEFAULT_DIRECTION = "ru-de";
  const DIRECTIONS = [DEFAULT_DIRECTION, "de-ru"];
  const CURVE_POINTS = Object.freeze([
    {days: 0, label: "0д"},
    {days: 1 / 24, label: "1ч"},
    {days: 1, label: "1д"},
    {days: 3, label: "3д"},
    {days: 7, label: "7д"},
    {days: 14, label: "14д"},
    {days: 30, label: "30д"},
  ]);
  const ORIGINAL_FEATURE_META = Object.freeze([
    {key: "log1p_delta_seconds", label: "Прошло времени"},
    {key: "log1p_history_correct", label: "Верных ответов"},
    {key: "log1p_history_wrong", label: "Ошибок в истории"},
    {key: "history_accuracy_smoothed", label: "Сглаженная точность"},
    {key: "log1p_history_seen", label: "Всего повторений"},
    {key: "word_length", label: "Длина слова"},
  ]);

  function directionOf(event) {
    return event.direction ?? DEFAULT_DIRECTION;
  }

  function cardKey(cardId, direction) {
    return cardId + ":" + direction;
  }

  function dayKey(at) {
    const date = new Date(at);
    return [date.getFullYear(), date.getMonth() + 1, date.getDate()]
      .map(part => String(part).padStart(2, "0")).join("-");
  }

  function reviewSchedule(day, previousStreak, correct) {
    const streak = correct ? Math.min(previousStreak + 1, INTERVALS.length) : 0;
    const interval = streak ? INTERVALS[streak - 1] : 1;
    const date = new Date(day + "T12:00:00Z");
    date.setUTCDate(date.getUTCDate() + interval);
    return {streak, due: date.toISOString().slice(0, 10)};
  }

  function parseArticle(de, pos = "", detail = "") {
    if (typeof de !== "string") return null;
    const trimmed = de.trim();
    const match = /^(der|die|das)\s+(.+)$/i.exec(trimmed);
    if (!match) return null;
    const article = match[1].toLowerCase();
    const stem = match[2].trim();
    if (!stem) return null;
    const isNoun = pos === "n" || (!pos && /^[A-ZÄÖÜ]/.test(stem));
    if (!isNoun) return null;
    const isPlural = /мн\.\s*числ|plural|\bpl\b/i.test(detail || "");
    return {article, stem, isPlural};
  }

  function modelInput(card, past, now) {
    const word = card.de.replace(/^(?:der|die|das)\s+/i, "");
    return {
      deltaDays: past.length ? Math.max(0, now - past.at(-1).at) / DAY_MS : 0,
      seen: past.length,
      correct: past.reduce((n, event) => n + Number(event.correct), 0),
      length: [...word].length,
      pos: card.pos,
    };
  }

  function pwlSegments(value, edges) {
    const out = [];
    for (let i = 0; i < edges.length - 1; i++) {
      const start = edges[i];
      const stop = edges[i + 1];
      out.push(Math.min(Math.max(value - start, 0), stop - start));
    }
    return out;
  }

  function numericVector(input, model) {
    const {deltaDays, seen, correct, length, pos} = input;
    const seconds = deltaDays * 86400;
    const logTime = Number.isFinite(seconds) ? Math.log1p(seconds) : Math.log(deltaDays) + Math.log(86400);
    const wrong = seen - correct;
    const logCorrect = Math.log1p(correct);
    const logWrong = Math.log1p(wrong);
    const logSeen = Math.log1p(seen);
    const accSm = (correct + 1) / (seen + 2);
    const recipe = model.feature_recipe || "original";
    if (recipe === "original") {
      return [logTime, logCorrect, logWrong, accSm, logSeen, length];
    }
    if (recipe !== "pwl_interactions_v3" && recipe !== "mono_interactions_v3") {
      throw new Error("Unsupported model feature_recipe: " + recipe);
    }
    const tKnots = model.elapsed_time_knots_seconds.map(k => Math.log1p(k));
    const tEdges = model.time_start_at_first_knot === false
      ? [0, ...tKnots, Infinity]
      : [...tKnots, Infinity];
    const tSeg = pwlSegments(logTime, tEdges);
    const errSm = 1 - accSm;
    const accRaw = seen > 0 ? correct / seen : 0;
    const zeroW = wrong === 0 ? 1 : 0;
    const seenSeg = pwlSegments(logSeen, [0, ...model.history_seen_knots.map(k => Math.log1p(k)), Infinity]);
    const wrongSeg = pwlSegments(logWrong, [0, ...model.history_wrong_knots.map(k => Math.log1p(k)), Infinity]);
    const wlSeg = pwlSegments(length, [0, ...model.word_length_knots, Infinity]);
    const mp = model.major_pos_vocabulary.map(tag => Number(tag === pos));
    const shortWl = length <= 3 ? 1 : 0;
    const longWl = length >= 7 ? 1 : 0;
    return [
      ...tSeg.map(s => s * accSm),
      ...tSeg.map(s => s * errSm),
      logCorrect,
      accRaw,
      accSm,
      zeroW,
      logWrong * logWrong,
      logSeen * accSm,
      logWrong * accSm,
      ...seenSeg,
      ...wrongSeg,
      ...wlSeg,
      ...mp.map(m => m * length),
      ...mp.map(m => m * shortWl),
      ...mp.map(m => m * longWl),
      ...mp.map(m => m * accSm),
      ...mp.map(m => m * logSeen),
    ];
  }

  function evaluateLinear(input, model) {
    const numeric = numericVector(input, model);
    const standardized = numeric.map((value, i) => (value - model.numeric_means[i]) / model.numeric_scales[i]);
    const posFlags = model.part_of_speech_vocabulary.map(tag => Number(tag === input.pos));
    const features = [...standardized, ...posFlags];
    const z = model.intercept + features.reduce((sum, value, i) => sum + value * model.coefficients[i], 0);
    const sigmoid = z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
    const probability = Math.max(model.prediction_clip, Math.min(sigmoid, 1 - model.prediction_clip));
    return {numeric, standardized, posFlags, features, z, probability};
  }

  function coverageFlags(input, model) {
    const {deltaDays, seen, length, pos} = input;
    const c = model.coverage;
    const outside = [];
    const sparse = [];
    if (!seen) outside.push("no_review_history");
    else if (seen > c.observed_history_seen_max) outside.push("history_outside_training");
    else if (seen < 3 || seen > c.typical_history_seen_max) sparse.push("limited_history_support");

    if (deltaDays < c.observed_delta_days_min || deltaDays > c.observed_delta_days_max) {
      outside.push("interval_outside_training");
    } else if (deltaDays < c.typical_delta_days_min || deltaDays > c.typical_delta_days_max) {
      sparse.push("limited_interval_support");
    }
    const posCount = Object.hasOwn(c.pos_train_counts, pos) ? c.pos_train_counts[pos] : 0;
    if (posCount < c.minimum_pos_train_rows) sparse.push("uncommon_part_of_speech");
    if (length < c.typical_word_length_min || length > c.typical_word_length_max) sparse.push("uncommon_word_length");
    return {outside, sparse};
  }

  function assess(input, model) {
    const {outside, sparse} = coverageFlags(input, model);
    const flags = [...outside, ...sparse];
    if (outside.length) return {status: "outside_training", probability: null, flags};
    const {probability} = evaluateLinear(input, model);
    return {status: sparse.length ? "limited_support" : "in_range", probability, flags};
  }

  function formatDeltaShort(days) {
    if (days < 1 / 24) return Math.max(1, Math.round(days * 1440)) + " мин";
    if (days < 1) return Math.round(days * 24) + " ч";
    return (days >= 10 ? Math.round(days) : Number(days.toFixed(1))) + " дн.";
  }

  function buildContributions(input, model, evalResult) {
    const recipe = model.feature_recipe || "original";
    const numCount = model.numeric_means.length;
    const posIndex = model.part_of_speech_vocabulary.indexOf(input.pos);
    const posWeight = posIndex >= 0 ? model.coefficients[numCount + posIndex] : 0;

    if (recipe === "original") {
      const wrong = input.seen - input.correct;
      const rawDisplay = [
        formatDeltaShort(input.deltaDays),
        String(input.correct),
        String(wrong),
        Math.round(((input.correct + 1) / (input.seen + 2)) * 100) + "%",
        String(input.seen),
        input.length + " симв.",
      ];
      const items = ORIGINAL_FEATURE_META.map((meta, i) => ({
        key: meta.key,
        label: meta.label,
        displayValue: rawDisplay[i],
        standardized: evalResult.standardized[i],
        weight: model.coefficients[i],
        contribution: evalResult.standardized[i] * model.coefficients[i],
      }));
      items.push({
        key: "part_of_speech",
        label: "Часть речи",
        displayValue: input.pos || "не указана",
        standardized: posIndex >= 0 ? 1 : 0,
        weight: posWeight,
        contribution: posWeight,
      });
      return items;
    }

    // Grouped log-odds breakdown for piecewise-linear v3 recipes (exact sum preserved)
    const nTime = (model.time_start_at_first_knot === false
      ? model.elapsed_time_knots_seconds.length + 1 : model.elapsed_time_knots_seconds.length) * 2;
    const nSeen = model.history_seen_knots.length + 1;
    const nWrong = model.history_wrong_knots.length + 1;
    const nWl = model.word_length_knots.length + 1;
    const sumRange = (start, end) => {
      let total = 0;
      for (let i = start; i < end; i++) total += evalResult.standardized[i] * model.coefficients[i];
      return total;
    };
    const histStart = nTime;
    const wlStart = histStart + 7 + nSeen + nWrong;
    const posInterStart = wlStart + nWl;
    return [
      {key: "elapsed_time", label: "Прошло времени", displayValue: formatDeltaShort(input.deltaDays),
        contribution: sumRange(0, nTime)},
      {key: "history", label: "История ответов", displayValue: input.correct + "/" + input.seen,
        contribution: sumRange(histStart, wlStart)},
      {key: "word_length", label: "Длина слова", displayValue: input.length + " симв.",
        contribution: sumRange(wlStart, posInterStart)},
      {key: "part_of_speech", label: "Часть речи и взаимодействия", displayValue: input.pos || "не указана",
        contribution: sumRange(posInterStart, numCount) + posWeight},
    ];
  }

  function explain(input, model) {
    const assessment = assess(input, model);
    const hasHistory = input.seen > 0;
    const curveBase = hasHistory ? input : {...input, seen: 1, correct: 1};
    const curve = CURVE_POINTS.map(point => ({
      days: point.days,
      label: point.label,
      probability: evaluateLinear({...curveBase, deltaDays: point.days}, model).probability,
    }));
    if (!hasHistory) {
      return {
        status: assessment.status,
        probability: null,
        flags: assessment.flags,
        intercept: model.intercept,
        logit: null,
        contributions: [],
        curve,
        curveIllustrative: true,
        input,
      };
    }
    const evaluated = evaluateLinear(input, model);
    return {
      status: assessment.status,
      probability: assessment.probability,
      rawProbability: evaluated.probability,
      flags: assessment.flags,
      intercept: model.intercept,
      logit: evaluated.z,
      contributions: buildContributions(input, model, evaluated),
      curve,
      curveIllustrative: false,
      input,
    };
  }

  function pastByCard(reviews) {
    const past = new Map();
    for (const event of reviews) {
      if (!past.has(event.cardId)) past.set(event.cardId, []);
      past.get(event.cardId).push(event);
    }
    return past;
  }

  function buildDueAndFresh(cards, reviews, now, model, direction) {
    const today = dayKey(now);
    const past = pastByCard(reviews.filter(event => directionOf(event) === direction));
    const answeredToday = reviews.filter(event => event.day === today);
    const seenToday = new Set(answeredToday.filter(event => directionOf(event) === direction).map(event => event.cardId));
    const due = [];
    const fresh = [];
    for (const card of cards) {
      if (seenToday.has(card.id)) continue;
      const history = past.get(card.id) || [];
      if (!history.length) {
        fresh.push({card, reason: "new"});
      } else {
        const last = history.at(-1);
        if (last.due <= today && last.at <= now) {
          const input = modelInput(card, history, now);
          const forecast = assess(input, model);
          const reason = forecast.status === "in_range" ? "model" : "schedule";
          due.push({card, reason, forecast, input, due: last.due});
        }
      }
    }
    return {due, fresh, answeredToday, today};
  }

  function orderDueCards(due) {
    const sortByDate = (a, b) => a.due.localeCompare(b.due);
    const ranked = due.filter(item => item.reason === "model")
      .sort((a, b) => a.forecast.probability - b.forecast.probability || sortByDate(a, b));
    const fixed = due.filter(item => item.reason === "schedule").sort(sortByDate);
    // Alternate queues so cards with sparse data still receive review slots.
    const ordered = [];
    for (let i = 0; i < Math.max(fixed.length, ranked.length); i++) {
      if (ranked[i]) ordered.push(ranked[i]);
      if (fixed[i]) ordered.push(fixed[i]);
    }
    return {ordered, ranked, fixed};
  }

  function queueComparison(cards, reviews, now, model, direction = DEFAULT_DIRECTION, limits = DEFAULT_LIMITS) {
    const {due, fresh, answeredToday} = buildDueAndFresh(cards, reviews, now, model, direction);
    const {ordered, ranked, fixed} = orderDueCards(due);
    const dueOrder = due.slice().sort((a, b) => a.due.localeCompare(b.due) || a.card.id.localeCompare(b.card.id));
    const dueRankById = new Map(dueOrder.map((item, idx) => [item.card.id, idx + 1]));
    const remaining = Math.max(0, limits.total - answeredToday.length);
    const items = ordered.map((item, idx) => {
      const mlRank = idx + 1;
      const dueRank = dueRankById.get(item.card.id);
      return {
        card: item.card,
        mlRank,
        dueRank,
        rankDelta: dueRank - mlRank,
        reason: item.reason,
        status: item.forecast.status,
        probability: item.forecast.probability,
        due: item.due,
        deltaDays: item.input.deltaDays,
        seen: item.input.seen,
        correct: item.input.correct,
        inTodayBudget: mlRank <= remaining,
      };
    });
    return {
      dueCount: due.length,
      modelRankedCount: ranked.length,
      scheduleCount: fixed.length,
      freshAvailable: fresh.length,
      remainingBudget: remaining,
      items,
    };
  }

  function session(cards, reviews, now, model, direction = DEFAULT_DIRECTION, limits = DEFAULT_LIMITS) {
    const today = dayKey(now);
    const {due, fresh, answeredToday} = buildDueAndFresh(cards, reviews, now, model, direction);
    const first = new Set();
    let newDone = 0;
    for (const event of reviews) {
      const key = cardKey(event.cardId, directionOf(event));
      if (first.has(key)) continue;
      first.add(key);
      if (event.day === today) newDone++;
    }
    const {ordered} = orderDueCards(due);
    const remaining = Math.max(0, limits.total - answeredToday.length);
    const review = ordered.slice(0, remaining);
    const newCards = fresh.slice(0, Math.min(remaining - review.length, Math.max(0, limits.fresh - newDone)));
    return {queue: [...review, ...newCards], reviewCount: review.length, newCount: newCards.length,
      done: answeredToday.length, extra: due.length > review.length || fresh.length > newCards.length};
  }

  function reviewEvent(card, reviews, now, correct, model, direction = DEFAULT_DIRECTION) {
    const past = reviews.filter(event => event.cardId === card.id && directionOf(event) === direction);
    if (past.some(event => event.day === dayKey(now))) return null;
    const previous = past.at(-1);
    const day = dayKey(now);
    const forecast = assess(modelInput(card, past, now), model);
    return {cardId: card.id, direction, at: now, day, correct, ...reviewSchedule(day, previous?.streak || 0, correct),
      modelStatus: forecast.status, forecast: forecast.status === "in_range" ? forecast.probability : null};
  }

  return {dayKey, modelInput, parseArticle, assess, explain, queueComparison, pastByCard, session, reviewEvent,
    reviewSchedule, directionOf, cardKey, DEFAULT_DIRECTION, DIRECTIONS, DEFAULT_LIMITS, CURVE_POINTS};
})();
