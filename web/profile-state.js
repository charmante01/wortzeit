"use strict";

const ProfileState = (() => {
  const POS_ALIASES = Object.freeze({
    "": "",
    "n": "n",
    "noun": "n",
    "сущ": "n",
    "сущ.": "n",
    "существительное": "n",
    "v": "vblex",
    "vb": "vblex",
    "verb": "vblex",
    "vblex": "vblex",
    "гл": "vblex",
    "гл.": "vblex",
    "глагол": "vblex",
    "adj": "adj",
    "adjective": "adj",
    "прил": "adj",
    "прил.": "adj",
    "прилагательное": "adj",
    "adv": "adv",
    "adverb": "adv",
    "нар": "adv",
    "нар.": "adv",
    "наречие": "adv",
  });

  function empty() {
    return {version: 1, customCards: [], edits: [], reviews: [], excludedIds: [], collections: [], activePack: "all",
      direction: Study.DEFAULT_DIRECTION, limits: {...Study.DEFAULT_LIMITS}, articleMode: false};
  }

  function hasData(state) {
    return Boolean(state.reviews.length || state.customCards.length || state.edits?.length || state.excludedIds.length ||
      state.collections.length || state.activePack !== "all" || (state.direction && state.direction !== Study.DEFAULT_DIRECTION) ||
      Boolean(state.articleMode) ||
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
      articleMode: Boolean(stored.articleMode || previous.articleMode),
    };
  }

  function detectDelimiter(text) {
    const firstLine = text.split(/\r?\n/).find(line => line.trim().length > 0) || "";
    const countUnquoted = sep => {
      let count = 0;
      let inQuotes = false;
      for (let i = 0; i < firstLine.length; i++) {
        const ch = firstLine[i];
        if (ch === '"') inQuotes = !inQuotes;
        else if (!inQuotes && ch === sep) count++;
      }
      return count;
    };
    const tabs = countUnquoted("\t");
    const semis = countUnquoted(";");
    const commas = countUnquoted(",");
    if (tabs > 0 && tabs >= semis && tabs >= commas) return "\t";
    if (semis > 0 && semis >= commas) return ";";
    return ",";
  }

  function parseRows(text, delimiter) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (inQuotes) {
        if (ch === '"') {
          if (text[i + 1] === '"') {
            field += '"';
            i++;
          } else {
            inQuotes = false;
          }
        } else {
          field += ch;
        }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === delimiter) {
        row.push(field);
        field = "";
      } else if (ch === "\r" || ch === "\n") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
      } else {
        field += ch;
      }
    }
    if (field.length > 0 || row.length > 0) {
      row.push(field);
      rows.push(row);
    }
    return rows.filter(cells => cells.some(cell => cell.trim().length > 0));
  }

  function normalizeHeader(cell) {
    const key = cell.trim().toLowerCase().replace(/[\s_-]+/g, "");
    if (["de", "german", "deutsch", "word", "term", "слово", "немецкий", "немецкоеслово"].includes(key)) return "de";
    if (["ru", "russian", "translation", "meaning", "перевод", "русский"].includes(key)) return "ru";
    if (["pos", "partofspeech", "type", "частьречи"].includes(key)) return "pos";
    if (["detail", "details", "forms", "plural", "note", "формы", "примечание"].includes(key)) return "detail";
    if (["example", "sentence", "пример"].includes(key)) return "example";
    return null;
  }

  function parseDelimitedCards(rawText, existingCards = []) {
    if (typeof rawText !== "string") throw new Error("Не удалось прочитать текст CSV/TSV.");
    const text = rawText.replace(/^\uFEFF/, "");
    const delimiter = detectDelimiter(text);
    const rows = parseRows(text, delimiter);
    if (!rows.length) return {cards: [], skippedDuplicates: 0, errors: [], delimiter};

    const headerMap = rows[0].map(normalizeHeader);
    const hasHeader = headerMap.includes("de") && headerMap.includes("ru");
    const colIndex = hasHeader
      ? {
          de: headerMap.indexOf("de"),
          ru: headerMap.indexOf("ru"),
          pos: headerMap.indexOf("pos"),
          detail: headerMap.indexOf("detail"),
          example: headerMap.indexOf("example"),
        }
      : {de: 0, ru: 1, pos: 2, detail: 3, example: 4};

    const seenPairs = new Set(
      existingCards.map(c => c.de.trim().normalize("NFC").toLocaleLowerCase() + "\0" + c.ru.trim().normalize("NFC").toLocaleLowerCase())
    );
    const cleanCell = value => (value ?? "").trim().normalize("NFC");
    const cards = [];
    const errors = [];
    let skippedDuplicates = 0;

    const startRow = hasHeader ? 1 : 0;
    for (let r = startRow; r < rows.length; r++) {
      const cells = rows[r];
      const lineNo = r + 1;
      const de = cleanCell(cells[colIndex.de]);
      const ru = cleanCell(cells[colIndex.ru]);
      const rawPos = colIndex.pos >= 0 ? cleanCell(cells[colIndex.pos]).toLowerCase() : "";
      const pos = Object.hasOwn(POS_ALIASES, rawPos) ? POS_ALIASES[rawPos] : "";
      const detail = colIndex.detail >= 0 ? cleanCell(cells[colIndex.detail]) : "";
      const example = colIndex.example >= 0 ? cleanCell(cells[colIndex.example]) : "";

      if (!de || !ru) {
        errors.push({line: lineNo, reason: "Нужны немецкое слово и перевод."});
        continue;
      }
      if (de.length > 96 || ru.length > 120 || detail.length > 140 || example.length > 180) {
        errors.push({line: lineNo, reason: "Превышена максимальная длина поля."});
        continue;
      }
      const pairKey = de.toLocaleLowerCase() + "\0" + ru.toLocaleLowerCase();
      if (seenPairs.has(pairKey)) {
        skippedDuplicates++;
        continue;
      }
      seenPairs.add(pairKey);
      cards.push({de, ru, pos, detail, example});
    }
    return {cards, skippedDuplicates, errors, delimiter};
  }

  return {empty, hasData, mergeLegacy, parseDelimitedCards, detectDelimiter};
})();
