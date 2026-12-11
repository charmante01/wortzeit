"use strict";

const ProfileState = (() => {
  function empty() {
    return {version: 1, customCards: [], edits: [], reviews: [], excludedIds: [], collections: [], activePack: "all",
      direction: Study.DEFAULT_DIRECTION, limits: {...Study.DEFAULT_LIMITS}};
  }

  function hasData(state) {
    return Boolean(state.reviews.length || state.customCards.length || state.edits?.length || state.excludedIds.length ||
      state.collections.length || state.activePack !== "all" || (state.direction && state.direction !== Study.DEFAULT_DIRECTION) ||
      (state.limits && (state.limits.total !== Study.DEFAULT_LIMITS.total || state.limits.fresh !== Study.DEFAULT_LIMITS.fresh)));
  }

  function mergeReviews(stored, previous) {
    const first = new Map();
    for (const event of [...stored, ...previous]) {
      const key = Study.cardKey(event.cardId, Study.directionOf(event)) + ":" + event.day;
      if (!first.has(key) || first.get(key).at > event.at) first.set(key, event);
    }
    const ordered = [...first.values()].sort((a, b) => a.at - b.at || a.cardId.localeCompare(b.cardId));
    const streaks = new Map();
    return ordered.map(event => {
      const key = Study.cardKey(event.cardId, Study.directionOf(event));
      const schedule = Study.reviewSchedule(event.day, streaks.get(key) || 0, event.correct);
      streaks.set(key, schedule.streak);
      return {...event, ...schedule};
    });
  }

  function mergeLegacy(stored, previous) {
    const customCards = new Map([...stored.customCards, ...previous.customCards].map(card => [card.id, card]));
    const collections = new Map(stored.collections.map(collection => [collection.id, collection]));
    for (const collection of previous.collections) {
      const old = collections.get(collection.id);
      collections.set(collection.id, {...collection, cardIds: [...new Set([
        ...(old?.cardIds || []), ...collection.cardIds,
      ])].sort()});
    }
    return {
      version: 1,
      customCards: [...customCards.values()],
      edits: [...new Map([...stored.edits, ...previous.edits].map(edit => [edit.id, edit])).values()],
      reviews: mergeReviews(stored.reviews, previous.reviews),
      excludedIds: [...new Set([...stored.excludedIds, ...previous.excludedIds])].sort(),
      collections: [...collections.values()],
      activePack: previous.activePack !== "all" ? previous.activePack : stored.activePack,
      direction: previous.direction !== Study.DEFAULT_DIRECTION ? previous.direction : stored.direction,
      limits: previous.limits.total !== Study.DEFAULT_LIMITS.total || previous.limits.fresh !== Study.DEFAULT_LIMITS.fresh
        ? previous.limits : stored.limits,
    };
  }

  return {empty, hasData, mergeLegacy};
})();
