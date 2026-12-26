import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import vm from 'node:vm';

const root = resolve(import.meta.dirname, '..');
const webDir = join(root, 'web');

function loadWebCore() {
  const context = vm.createContext({
    console,
    Math,
    Date,
    Object,
    Array,
    Map,
    Set,
    Number,
    String,
    Boolean,
  });
  context.globalThis = context;
  for (const file of ['model-parameters.js', 'cards.js', 'level-cards.js', 'study.js', 'profile-state.js']) {
    const code = readFileSync(join(webDir, file), 'utf8');
    vm.runInContext(code, context, { filename: `web/${file}` });
  }
  return context;
}

function pwlSegmentsRef(value, edges) {
  const out = [];
  for (let i = 0; i < edges.length - 1; i++) {
    out.push(Math.min(Math.max(value - edges[i], 0), edges[i + 1] - edges[i]));
  }
  return out;
}

function expectedProbability(input, modelJson) {
  const { deltaDays, seen, correct, length, pos } = input;
  const seconds = deltaDays * 86400;
  const logTime = Math.log1p(seconds);
  const wrong = seen - correct;
  const logCorrect = Math.log1p(correct);
  const logWrong = Math.log1p(wrong);
  const logSeen = Math.log1p(seen);
  const accSm = (correct + 1) / (seen + 2);
  const recipe = modelJson.feature_recipe || 'original';

  let numeric;
  if (recipe === 'original') {
    numeric = [logTime, logCorrect, logWrong, accSm, logSeen, length];
  } else {
    const tKnots = modelJson.elapsed_time_knots_seconds.map((k) => Math.log1p(k));
    const tEdges = modelJson.time_start_at_first_knot === false ? [0, ...tKnots, Infinity] : [...tKnots, Infinity];
    const tSeg = pwlSegmentsRef(logTime, tEdges);
    const errSm = 1 - accSm;
    const accRaw = seen > 0 ? correct / seen : 0;
    const zeroW = wrong === 0 ? 1 : 0;
    const seenSeg = pwlSegmentsRef(logSeen, [0, ...modelJson.history_seen_knots.map((k) => Math.log1p(k)), Infinity]);
    const wrongSeg = pwlSegmentsRef(logWrong, [0, ...modelJson.history_wrong_knots.map((k) => Math.log1p(k)), Infinity]);
    const wlSeg = pwlSegmentsRef(length, [0, ...modelJson.word_length_knots, Infinity]);
    const mp = modelJson.major_pos_vocabulary.map((t) => Number(t === pos));
    const shortWl = length <= 3 ? 1 : 0;
    const longWl = length >= 7 ? 1 : 0;
    numeric = [
      ...tSeg.map((s) => s * accSm),
      ...tSeg.map((s) => s * errSm),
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
      ...mp.map((m) => m * length),
      ...mp.map((m) => m * shortWl),
      ...mp.map((m) => m * longWl),
      ...mp.map((m) => m * accSm),
      ...mp.map((m) => m * logSeen),
    ];
  }
  const feats = numeric.map((v, i) => (v - modelJson.numeric_means[i]) / modelJson.numeric_scales[i]);
  feats.push(...modelJson.part_of_speech_vocabulary.map((t) => Number(t === pos)));
  const z = modelJson.intercept + feats.reduce((s, v, i) => s + v * modelJson.coefficients[i], 0);
  const sig = z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  return Math.max(modelJson.prediction_clip, Math.min(sig, 1 - modelJson.prediction_clip));
}

test('all web JavaScript files pass node --check syntax validation', () => {
  const files = [
    'app.js',
    'cards.js',
    'dictionary-audio.js',
    'level-cards.js',
    'model-parameters.js',
    'profile-state.js',
    'pronunciation.js',
    'study.js',
  ];
  for (const file of files) {
    execFileSync(process.execPath, ['--check', join(webDir, file)], { stdio: 'inherit' });
  }
});

test('bundled decks contain 40 starter cards and 120 level cards (160 total)', () => {
  const ctx = loadWebCore();
  const starter = ctx.STARTER_CARDS;
  const levelCards = ctx.LEVEL_CARDS;

  assert.equal(starter.length, 40);
  assert.equal(levelCards.length, 120);
  assert.equal(starter.length + levelCards.length, 160);

  const byLevel = { A1: 0, A2: 0, B1: 0 };
  for (const card of levelCards) {
    assert.ok(card.id && card.de && card.ru);
    byLevel[card.level] = (byLevel[card.level] || 0) + 1;
  }
  assert.deepEqual(byLevel, { A1: 40, A2: 40, B1: 40 });
});

test('Study.assess matches model.json formula (v3 and backward-compatible v1) and coverage boundaries', () => {
  const ctx = loadWebCore();
  const modelJson = JSON.parse(readFileSync(join(root, 'model.json'), 'utf8'));
  const v1Json = JSON.parse(readFileSync(join(root, 'hlr-comparison', 'reference', 'logistic_model.json'), 'utf8'));
  const Study = vm.runInContext('Study', ctx);
  const params = ctx.MODEL_PARAMETERS;

  // Verify model-parameters.js mirrors model.json
  assert.equal(params.intercept, modelJson.intercept);
  assert.deepEqual(Array.from(params.coefficients), modelJson.coefficients);
  assert.equal(params.feature_recipe, modelJson.feature_recipe);

  // Representative in-range case (same as demo.py: Schule, 10 seen, 8 correct, 2 days)
  const sample = { deltaDays: 2, seen: 10, correct: 8, length: 6, pos: 'n' };
  const inRange = Study.assess(sample, params);
  assert.equal(inRange.status, 'in_range');
  assert.ok(inRange.probability > 0 && inRange.probability < 1);
  assert.ok(Math.abs(inRange.probability - expectedProbability(sample, modelJson)) < 1e-12);

  // Monotonicity check for delta >= monotonic_from_seconds (180s = 3 min)
  const monoDays = [180 / 86400, 1 / 24, 1, 2, 7, 30, 180];
  const monoProbs = monoDays.map((d) => Study.assess({ ...sample, deltaDays: d }, params).probability);
  for (let i = 1; i < monoProbs.length; i++) {
    assert.ok(monoProbs[i] <= monoProbs[i - 1] + 1e-12);
  }

  // Backward compatibility: legacy v1 parameters (feature_recipe absent -> "original")
  const legacyParams = { ...v1Json, coverage: modelJson.coverage };
  const legacyRes = Study.assess(sample, legacyParams);
  assert.equal(legacyRes.status, 'in_range');
  assert.ok(Math.abs(legacyRes.probability - expectedProbability(sample, v1Json)) < 1e-12);

  // Cold start -> outside_training
  const cold = Study.assess({ deltaDays: 0, seen: 0, correct: 0, length: 6, pos: 'n' }, params);
  assert.equal(cold.status, 'outside_training');
  assert.equal(cold.probability, null);

  // Sparse history -> limited_support
  const sparse = Study.assess({ deltaDays: 2, seen: 2, correct: 2, length: 6, pos: 'n' }, params);
  assert.equal(sparse.status, 'limited_support');
  assert.ok(sparse.probability > 0 && sparse.probability < 1);
});

test('Study.reviewSchedule, session ordering, reviewEvent, and ProfileState.mergeLegacy work', () => {
  const ctx = loadWebCore();
  const Study = vm.runInContext('Study', ctx);
  const ProfileState = vm.runInContext('ProfileState', ctx);
  const params = ctx.MODEL_PARAMETERS;

  // Fixed intervals: 1, 3, 7, 14, 30, capped at 30; miss resets to 1 day
  assert.deepEqual({ ...Study.reviewSchedule('2026-01-01', 0, true) }, { streak: 1, due: '2026-01-02' });
  assert.deepEqual({ ...Study.reviewSchedule('2026-01-01', 1, true) }, { streak: 2, due: '2026-01-04' });
  assert.deepEqual({ ...Study.reviewSchedule('2026-01-01', 4, true) }, { streak: 5, due: '2026-01-31' });
  assert.deepEqual({ ...Study.reviewSchedule('2026-01-01', 3, false) }, { streak: 0, due: '2026-01-02' });

  const cards = [
    { id: 'c1', de: 'die Schule', ru: 'школа', pos: 'n' },
    { id: 'c2', de: 'der Tisch', ru: 'стол', pos: 'n' },
    { id: 'c3', de: 'das Buch', ru: 'книга', pos: 'n' },
  ];
  const now = Date.parse('2026-03-10T12:00:00Z');
  const dayMs = 86_400_000;
  // c1 has 4 reviews with low accuracy (should get lower predicted recall than c2)
  const reviews = [
    { cardId: 'c1', direction: 'ru-de', at: now - 10 * dayMs, day: '2026-02-28', correct: false, streak: 0, due: '2026-03-01' },
    { cardId: 'c1', direction: 'ru-de', at: now - 8 * dayMs, day: '2026-03-02', correct: false, streak: 0, due: '2026-03-03' },
    { cardId: 'c1', direction: 'ru-de', at: now - 6 * dayMs, day: '2026-03-04', correct: true, streak: 1, due: '2026-03-05' },
    { cardId: 'c1', direction: 'ru-de', at: now - 4 * dayMs, day: '2026-03-06', correct: false, streak: 0, due: '2026-03-07' },
    { cardId: 'c2', direction: 'ru-de', at: now - 10 * dayMs, day: '2026-02-28', correct: true, streak: 1, due: '2026-03-01' },
    { cardId: 'c2', direction: 'ru-de', at: now - 8 * dayMs, day: '2026-03-02', correct: true, streak: 2, due: '2026-03-05' },
    { cardId: 'c2', direction: 'ru-de', at: now - 4 * dayMs, day: '2026-03-06', correct: true, streak: 3, due: '2026-03-09' },
  ];

  const sess = Study.session(cards, reviews, now, params, 'ru-de', { total: 5, fresh: 2 });
  assert.equal(sess.reviewCount, 2);
  assert.equal(sess.newCount, 1);
  // Lower-recall c1 must be queued before stronger c2
  assert.equal(sess.queue[0].card.id, 'c1');
  assert.equal(sess.queue[1].card.id, 'c2');
  assert.equal(sess.queue[2].card.id, 'c3');

  // Opposite direction de-ru has no history yet -> all 3 cards are fresh (capped by fresh=2)
  const reverseSess = Study.session(cards, reviews, now, params, 'de-ru', { total: 5, fresh: 2 });
  assert.equal(reverseSess.reviewCount, 0);
  assert.equal(reverseSess.newCount, 2);

  // reviewEvent records first attempt and prevents duplicate same-day review
  const ev = Study.reviewEvent(cards[0], reviews, now, true, params, 'ru-de');
  assert.equal(ev.cardId, 'c1');
  assert.equal(ev.streak, 1);
  assert.equal(Study.reviewEvent(cards[0], [...reviews, ev], now + 1000, false, params, 'ru-de'), null);

  // ProfileState merge deduplicates same-day events and preserves state
  const empty = ProfileState.empty();
  assert.equal(ProfileState.hasData(empty), false);
  const merged = ProfileState.mergeLegacy({ ...empty, reviews: [ev] }, { ...empty, reviews: [ev] });
  assert.equal(merged.reviews.length, 1);
  assert.equal(ProfileState.hasData(merged), true);
});
