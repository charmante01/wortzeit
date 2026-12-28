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
    RegExp,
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

test('all web JavaScript files including Service Worker pass node --check syntax validation', () => {
  const files = [
    'app.js',
    'cards.js',
    'dictionary-audio.js',
    'level-cards.js',
    'model-parameters.js',
    'motion.js',
    'profile-state.js',
    'pronunciation.js',
    'showcase.js',
    'study.js',
    'sw.js',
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

test('Study.assess matches model.json formula (v3 and backward-compatible v1), coverage flags, and boundaries', () => {
  const ctx = loadWebCore();
  const modelJson = JSON.parse(readFileSync(join(root, 'model.json'), 'utf8'));
  const v1Json = JSON.parse(readFileSync(join(root, 'hlr-comparison', 'reference', 'logistic_model.json'), 'utf8'));
  const Study = vm.runInContext('Study', ctx);
  const params = ctx.MODEL_PARAMETERS;

  assert.equal(params.intercept, modelJson.intercept);
  assert.deepEqual(Array.from(params.coefficients), modelJson.coefficients);
  assert.equal(params.feature_recipe, modelJson.feature_recipe);

  // Representative in-range case (same as demo.py: Schule, 10 seen, 8 correct, 2 days)
  const sample = { deltaDays: 2, seen: 10, correct: 8, length: 6, pos: 'n' };
  const inRange = Study.assess(sample, params);
  assert.equal(inRange.status, 'in_range');
  assert.deepEqual(Array.from(inRange.flags), []);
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

  const cold = Study.assess({ deltaDays: 0, seen: 0, correct: 0, length: 6, pos: 'n' }, params);
  assert.equal(cold.status, 'outside_training');
  assert.equal(cold.probability, null);
  assert.ok(cold.flags.includes('no_review_history'));

  const sparse = Study.assess({ deltaDays: 2, seen: 2, correct: 2, length: 6, pos: 'n' }, params);
  assert.equal(sparse.status, 'limited_support');
  assert.ok(sparse.flags.includes('limited_history_support'));
  assert.ok(sparse.probability > 0 && sparse.probability < 1);
});

test('Study.explain computes exact additive log-odds breakdown and monotonic forgetting curve', () => {
  const ctx = loadWebCore();
  const Study = vm.runInContext('Study', ctx);
  const params = ctx.MODEL_PARAMETERS;

  const exp = Study.explain({ deltaDays: 3, seen: 10, correct: 7, length: 6, pos: 'n' }, params);
  assert.equal(exp.status, 'in_range');
  assert.equal(exp.curveIllustrative, false);
  const expectedContribCount = (params.feature_recipe || 'original') === 'original' ? 7 : 4;
  assert.equal(exp.contributions.length, expectedContribCount);

  // Exact additivity: intercept + sum(contributions) === logit, sigmoid(logit) === probability
  const sumContrib = exp.contributions.reduce((acc, item) => acc + item.contribution, 0);
  assert.ok(Math.abs(exp.intercept + sumContrib - exp.logit) < 1e-12);
  const probFromLogit = 1 / (1 + Math.exp(-exp.logit));
  assert.ok(Math.abs(probFromLogit - exp.probability) < 1e-12);

  // Forgetting curve must be non-increasing for all spaced-repetition intervals (>= 180s / 3 min)
  assert.equal(exp.curve.length, 7);
  const monoCurve = exp.curve.filter((pt) => pt.days * 86400 >= (params.monotonic_from_seconds || 0));
  for (let i = 1; i < monoCurve.length; i++) {
    assert.ok(monoCurve[i].probability <= monoCurve[i - 1].probability + 1e-12);
  }

  // Cold start stays honest (null probability, empty contributions, illustrative curve flagged)
  const coldExp = Study.explain({ deltaDays: 0, seen: 0, correct: 0, length: 6, pos: 'n' }, params);
  assert.equal(coldExp.status, 'outside_training');
  assert.equal(coldExp.probability, null);
  assert.equal(coldExp.contributions.length, 0);
  assert.equal(coldExp.curveIllustrative, true);
  assert.equal(coldExp.curve.length, 7);
});

test('Study.queueComparison surfaces ML priority reordering vs due-date order', () => {
  const ctx = loadWebCore();
  const Study = vm.runInContext('Study', ctx);
  const params = ctx.MODEL_PARAMETERS;

  const cards = [
    { id: 'c1', de: 'die Wohnung', ru: 'квартира', pos: 'n' },
    { id: 'c2', de: 'der Tisch', ru: 'стол', pos: 'n' },
    { id: 'c3', de: 'die Verspätung', ru: 'опоздание', pos: 'n' },
  ];
  const now = Date.parse('2026-03-15T12:00:00Z');
  const dayMs = 86_400_000;
  // c1 is due earliest (2026-03-05) with 100% accuracy (strong)
  // c2 is due second (2026-03-08) with 75% accuracy (medium)
  // c3 is due latest (2026-03-12) with 25% accuracy (highest forgetting risk -> ML promotes to #1!)
  const reviews = [
    { cardId: 'c1', direction: 'ru-de', at: now - 16 * dayMs, day: '2026-02-27', correct: true, streak: 1, due: '2026-02-28' },
    { cardId: 'c1', direction: 'ru-de', at: now - 14 * dayMs, day: '2026-03-01', correct: true, streak: 2, due: '2026-03-04' },
    { cardId: 'c1', direction: 'ru-de', at: now - 12 * dayMs, day: '2026-03-03', correct: true, streak: 3, due: '2026-03-05' },
    { cardId: 'c1', direction: 'ru-de', at: now - 11 * dayMs, day: '2026-03-04', correct: true, streak: 4, due: '2026-03-05' },

    { cardId: 'c2', direction: 'ru-de', at: now - 14 * dayMs, day: '2026-03-01', correct: true, streak: 1, due: '2026-03-02' },
    { cardId: 'c2', direction: 'ru-de', at: now - 12 * dayMs, day: '2026-03-03', correct: false, streak: 0, due: '2026-03-04' },
    { cardId: 'c2', direction: 'ru-de', at: now - 10 * dayMs, day: '2026-03-05', correct: true, streak: 1, due: '2026-03-06' },
    { cardId: 'c2', direction: 'ru-de', at: now - 8 * dayMs, day: '2026-03-07', correct: true, streak: 2, due: '2026-03-08' },

    { cardId: 'c3', direction: 'ru-de', at: now - 10 * dayMs, day: '2026-03-05', correct: false, streak: 0, due: '2026-03-06' },
    { cardId: 'c3', direction: 'ru-de', at: now - 8 * dayMs, day: '2026-03-07', correct: false, streak: 0, due: '2026-03-08' },
    { cardId: 'c3', direction: 'ru-de', at: now - 6 * dayMs, day: '2026-03-09', correct: false, streak: 0, due: '2026-03-10' },
    { cardId: 'c3', direction: 'ru-de', at: now - 4 * dayMs, day: '2026-03-11', correct: true, streak: 1, due: '2026-03-12' },
  ];

  const comp = Study.queueComparison(cards, reviews, now, params, 'ru-de', { total: 10, fresh: 6 });
  assert.equal(comp.dueCount, 3);
  assert.equal(comp.modelRankedCount, 3);
  // c3 was #3 by due date but promoted to #1 by ML (+2 rank lift)
  assert.equal(comp.items[0].card.id, 'c3');
  assert.equal(comp.items[0].mlRank, 1);
  assert.equal(comp.items[0].dueRank, 3);
  assert.equal(comp.items[0].rankDelta, 2);
  assert.ok(comp.items[0].probability < comp.items[2].probability);
});

test('Study.parseArticle accurately extracts der/die/das across all 160 bundled cards and custom inputs', () => {
  const ctx = loadWebCore();
  const Study = vm.runInContext('Study', ctx);
  const all = [...ctx.STARTER_CARDS, ...ctx.LEVEL_CARDS];

  let nounCount = 0;
  for (const card of all) {
    const parsed = Study.parseArticle(card.de, card.pos, card.detail);
    if (card.pos === 'n') {
      nounCount++;
      assert.ok(parsed !== null, `Expected article for noun ${card.de}`);
      assert.ok(['der', 'die', 'das'].includes(parsed.article));
      assert.ok(parsed.stem.length > 0);
    } else {
      assert.equal(parsed, null, `Non-noun ${card.de} should not parse as article noun`);
    }
  }
  assert.equal(nounCount, 96);

  assert.deepEqual({ ...Study.parseArticle('die Eltern', 'n', 'мн. число') }, {
    article: 'die',
    stem: 'Eltern',
    isPlural: true,
  });
  assert.deepEqual({ ...Study.parseArticle('das Haus', '') }, {
    article: 'das',
    stem: 'Haus',
    isPlural: false,
  });
  assert.equal(Study.parseArticle('putzen', 'vblex'), null);
});

test('ProfileState.parseDelimitedCards handles CSV, semicolon CSV, TSV, BOM, quotes, POS aliases, and deduplication', () => {
  const ctx = loadWebCore();
  const ProfileState = vm.runInContext('ProfileState', ctx);

  // 1. Comma CSV with header and quoted comma
  const csvText = '\uFEFFde,ru,pos,detail,example\n' +
    '"der Zug","поезд, состав",noun,die Züge,"Der Zug kommt pünktlich."\n' +
    'die Brücke,мост,сущ.,die Brücken,\n' +
    'der Termin,назначенная встреча / приём,n,,\n' + // duplicate of starter-1
    'bad_row_without_translation\n';
  const r1 = ProfileState.parseDelimitedCards(csvText, ctx.STARTER_CARDS);
  assert.equal(r1.delimiter, ',');
  assert.equal(r1.cards.length, 2);
  assert.equal(r1.skippedDuplicates, 1);
  assert.equal(r1.errors.length, 1);
  assert.equal(r1.cards[0].de, 'der Zug');
  assert.equal(r1.cards[0].ru, 'поезд, состав');
  assert.equal(r1.cards[0].pos, 'n');
  assert.equal(r1.cards[1].pos, 'n');

  // 2. Semicolon CSV without header
  const semiText = 'reisen;путешествовать;глагол;;Wir reisen gern.\nfröhlich;весёлый;прил.;;';
  const r2 = ProfileState.parseDelimitedCards(semiText, []);
  assert.equal(r2.delimiter, ';');
  assert.equal(r2.cards.length, 2);
  assert.equal(r2.cards[0].pos, 'vblex');
  assert.equal(r2.cards[1].pos, 'adj');

  // 3. TSV (Quizlet/Anki paste) with duplicate inside batch
  const tsvText = 'das Meer\tморе\tn\tdie Meere\t\ndas Meer\tморе\tn\t\t';
  const r3 = ProfileState.parseDelimitedCards(tsvText, []);
  assert.equal(r3.delimiter, '\t');
  assert.equal(r3.cards.length, 1);
  assert.equal(r3.skippedDuplicates, 1);
});

test('Study.reviewSchedule, session ordering, reviewEvent, and ProfileState legacy backward compatibility work', () => {
  const ctx = loadWebCore();
  const Study = vm.runInContext('Study', ctx);
  const ProfileState = vm.runInContext('ProfileState', ctx);
  const params = ctx.MODEL_PARAMETERS;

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
  assert.equal(sess.queue[0].card.id, 'c1');
  assert.equal(sess.queue[1].card.id, 'c2');
  assert.equal(sess.queue[2].card.id, 'c3');

  const reverseSess = Study.session(cards, reviews, now, params, 'de-ru', { total: 5, fresh: 2 });
  assert.equal(reverseSess.reviewCount, 0);
  assert.equal(reverseSess.newCount, 2);

  const ev = Study.reviewEvent(cards[0], reviews, now, true, params, 'ru-de');
  assert.equal(ev.cardId, 'c1');
  assert.equal(ev.streak, 1);
  assert.equal(Study.reviewEvent(cards[0], [...reviews, ev], now + 1000, false, params, 'ru-de'), null);

  // Legacy v1 state without articleMode still merges cleanly
  const legacyState = {
    version: 1, customCards: [], edits: [], reviews: [ev], excludedIds: [],
    collections: [], activePack: 'all', direction: 'ru-de', limits: { total: 10, fresh: 6 },
  };
  const empty = ProfileState.empty();
  assert.equal(ProfileState.hasData(empty), false);
  const merged = ProfileState.mergeLegacy(legacyState, { ...empty, reviews: [ev] });
  assert.equal(merged.reviews.length, 1);
  assert.equal(merged.articleMode, false);
  assert.equal(ProfileState.hasData(merged), true);
});

test('WortzeitMotion exposes Material 3 Expressive spring presets and reduced-motion settlement', () => {
  const ctx = vm.createContext({
    console,
    Math,
    Object,
    Array,
    WeakMap,
    Number,
    performance: { now: () => 0 },
  });
  ctx.globalThis = ctx;
  vm.runInContext(readFileSync(join(webDir, 'motion.js'), 'utf8'), ctx, { filename: 'web/motion.js' });
  const Motion = ctx.WortzeitMotion;
  assert.ok(Motion);
  assert.ok(Motion.PRESETS.defaultSpatial.dampingRatio < 1);
  assert.equal(Motion.PRESETS.defaultEffects.dampingRatio, 1);

  let settledVal = null;
  let completed = false;
  Motion.spring({
    from: 0,
    to: 42,
    onUpdate: (v) => { settledVal = v; },
    onComplete: () => { completed = true; },
  });
  assert.equal(settledVal, 42);
  assert.equal(completed, true);
});
