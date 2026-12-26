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

test('Study.assess matches model.json formula and coverage boundaries', () => {
  const ctx = loadWebCore();
  const modelJson = JSON.parse(readFileSync(join(root, 'model.json'), 'utf8'));
  const Study = vm.runInContext('Study', ctx);
  const params = ctx.MODEL_PARAMETERS;

  // Verify model-parameters.js mirrors model.json
  assert.equal(params.intercept, modelJson.intercept);
  assert.deepEqual(Array.from(params.coefficients), modelJson.coefficients);

  // Representative in-range case (same as demo.py: Schule, 10 seen, 8 correct, 2 days)
  const inRange = Study.assess({ deltaDays: 2, seen: 10, correct: 8, length: 6, pos: 'n' }, params);
  assert.equal(inRange.status, 'in_range');
  assert.ok(inRange.probability > 0 && inRange.probability < 1);

  // Check exact sigmoid formula against model.json
  const numeric = [Math.log1p(2 * 86400), Math.log1p(8), Math.log1p(2), 9 / 12, Math.log1p(10), 6];
  const feats = numeric.map((v, i) => (v - modelJson.numeric_means[i]) / modelJson.numeric_scales[i]);
  feats.push(...modelJson.part_of_speech_vocabulary.map((t) => Number(t === 'n')));
  const z = modelJson.intercept + feats.reduce((s, v, i) => s + v * modelJson.coefficients[i], 0);
  const expected = 1 / (1 + Math.exp(-z));
  assert.ok(Math.abs(inRange.probability - expected) < 1e-12);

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
