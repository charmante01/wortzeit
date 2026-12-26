"use strict";

const Study = (() => {
  const DAY_MS = 86_400_000;
  const DEFAULT_LIMITS = Object.freeze({total: 10, fresh: 6});
  const INTERVALS = [1, 3, 7, 14, 30];
  const DEFAULT_DIRECTION = "ru-de";
  const DIRECTIONS = [DEFAULT_DIRECTION, "de-ru"];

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

  function numericFeatures(input, model) {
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

  function assess(input, model) {
    const {deltaDays, seen, correct, length, pos} = input;
    const c = model.coverage;
    const outside = !seen || seen > c.observed_history_seen_max ||
      deltaDays < c.observed_delta_days_min || deltaDays > c.observed_delta_days_max;
    if (outside) return {status: "outside_training", probability: null};
    const sparse = seen < 3 || seen > c.typical_history_seen_max ||
      deltaDays < c.typical_delta_days_min || deltaDays > c.typical_delta_days_max ||
      length < c.typical_word_length_min || length > c.typical_word_length_max ||
      (Object.hasOwn(c.pos_train_counts, pos) ? c.pos_train_counts[pos] : 0) < c.minimum_pos_train_rows;
    const numeric = numericFeatures(input, model);
    const features = numeric.map((value, i) => (value - model.numeric_means[i]) / model.numeric_scales[i]);
    features.push(...model.part_of_speech_vocabulary.map(tag => Number(tag === pos)));
    const z = model.intercept + features.reduce((sum, value, i) => sum + value * model.coefficients[i], 0);
    const sigmoid = z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
    const probability = Math.max(model.prediction_clip, Math.min(sigmoid, 1 - model.prediction_clip));
    return {status: sparse ? "limited_support" : "in_range", probability};
  }

  function pastByCard(reviews) {
    const past = new Map();
    for (const event of reviews) {
      if (!past.has(event.cardId)) past.set(event.cardId, []);
      past.get(event.cardId).push(event);
    }
    return past;
  }

  function session(cards, reviews, now, model, direction = DEFAULT_DIRECTION, limits = DEFAULT_LIMITS) {
    const today = dayKey(now);
    const past = pastByCard(reviews.filter(event => directionOf(event) === direction));
    const answeredToday = reviews.filter(event => event.day === today);
    const seenToday = new Set(answeredToday.filter(event => directionOf(event) === direction).map(event => event.cardId));
    const first = new Set();
    let newDone = 0;
    for (const event of reviews) {
      const key = cardKey(event.cardId, directionOf(event));
      if (first.has(key)) continue;
      first.add(key);
      if (event.day === today) newDone++;
    }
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
          const forecast = assess(modelInput(card, history, now), model);
          const reason = forecast.status === "in_range" ? "model" : "schedule";
          due.push({card, reason, forecast, due: last.due});
        }
      }
    }
    const sortByDate = (a, b) => a.due.localeCompare(b.due);
    const ranked = due.filter(item => item.reason === "model")
      .sort((a, b) => a.forecast.probability - b.forecast.probability || sortByDate(a, b));
    const fixed = due.filter(item => item.reason === "schedule").sort(sortByDate);
    // Alternate queues so the cards with sparse data still receive review slots.
    const ordered = [];
    for (let i = 0; i < Math.max(fixed.length, ranked.length); i++) {
      if (ranked[i]) ordered.push(ranked[i]);
      if (fixed[i]) ordered.push(fixed[i]);
    }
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

  return {dayKey, modelInput, assess, pastByCard, session, reviewEvent, reviewSchedule, directionOf, cardKey,
    DEFAULT_DIRECTION, DIRECTIONS, DEFAULT_LIMITS};
})();
