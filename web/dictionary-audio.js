"use strict";

// The German Wiktionary links pronunciation recordings to their Commons files.
const DictionaryAudio = (() => {
  const entries = new Map();
  const audioTypes = {ogg: "audio/ogg", oga: "audio/ogg", opus: "audio/ogg; codecs=opus",
    wav: "audio/wav", mp3: "audio/mpeg", m4a: "audio/mp4", flac: "audio/flac"};

  function lookupTitle(term) {
    // Keep phrases whole. For single nouns, the dictionary title has no article.
    return term.trim().normalize("NFC").replace(/^(?:der|die|das)\s+(?=\S+$)/i, "");
  }

  function filenames(wikitext) {
    if (typeof wikitext !== "string") return [];
    const german = wikitext.split(/^==(?!=).*?==[ \t]*\r?$/m);
    const topHeadings = [...wikitext.matchAll(/^==(?![=])(.+?)==[ \t]*\r?$/gm)];
    const names = new Set();
    topHeadings.forEach((heading, i) => {
      if (!/\{\{\s*Sprache\s*\|\s*Deutsch\s*\}\}/i.test(heading[1])) return;
      // Use native pronunciation templates on the Hörbeispiele line only.
      for (const line of german[i + 1].split(/\r?\n/)) {
        if (!/\{\{\s*Hörbeispiele\s*\}\}/i.test(line)) continue;
        for (const match of line.matchAll(/\{\{\s*Audio\s*\|\s*([^|{}]+?\.(?:ogg|oga|opus|wav|mp3|m4a|flac))\s*(?=\||\}\})/gi)) {
          names.add(match[1].trim());
        }
      }
    });
    const list = [...names];
    // Prefer the commonly used de-DE naming convention over regional recordings.
    const rank = name => /^de-(?:at|ch)[- ]/i.test(name) ? 2 : /^de-/i.test(name) ? 0 : 1;
    return list.sort((a, b) => rank(a) - rank(b));
  }

  async function api(host, params, signal) {
    const endpoint = new URL("https://" + host + "/w/api.php");
    endpoint.search = new URLSearchParams({origin: "*", format: "json", formatversion: "2", ...params});
    const result = await fetch(endpoint, {signal, credentials: "omit", referrerPolicy: "no-referrer"});
    if (!result.ok) throw new Error("Pronunciation lookup unavailable");
    return result.json();
  }

  function plainText(html) {
    const template = document.createElement("template");
    template.innerHTML = html || "";
    return template.content.textContent.replace(/\s+/g, " ").trim();
  }

  function clipFrom(info) {
    if (!info?.url || !info.descriptionurl) return null;
    try {
      const src = new URL(info.url);
      const source = new URL(info.descriptionurl);
      if (src.origin !== "https://upload.wikimedia.org" || source.origin !== "https://commons.wikimedia.org") return null;
      src.search = "";
      const author = plainText(info.extmetadata?.Artist?.value);
      const license = plainText(info.extmetadata?.LicenseShortName?.value);
      if (!license || (!author && !/^(?:CC0|public domain)/i.test(license))) return null;
      return {src: src.href, source: source.href, author, license};
    } catch {
      return null;
    }
  }

  async function find(term, signal) {
    const title = lookupTitle(term);
    if (entries.has(title)) return entries.get(title);
    const parsed = await api("de.wiktionary.org", {action: "parse", page: title, prop: "wikitext", redirects: "1"}, signal);
    if (parsed.error && parsed.error.code !== "missingtitle") throw new Error("Dictionary unavailable");
    const probe = document.createElement("audio");
    const files = filenames(parsed.parse?.wikitext).filter(file => probe.canPlayType(audioTypes[file.split(".").at(-1).toLowerCase()])).slice(0, 8);
    if (!files.length) {
      entries.set(title, null);
      return null;
    }
    const commons = await api("commons.wikimedia.org", {action: "query", prop: "imageinfo",
      iiprop: "url|extmetadata", iiextmetadatafilter: "Artist|LicenseShortName", redirects: "1",
      titles: files.map(file => "File:" + file).join("|")}, signal);
    if (commons.error) throw new Error("Pronunciation file unavailable");
    const normalize = name => name.replaceAll("_", " ").normalize("NFC");
    const available = new Map((commons.query?.pages || []).map(page => [normalize(page.title), page.imageinfo?.[0]]));
    const redirects = new Map((commons.query?.redirects || []).map(row => [normalize(row.from), normalize(row.to)]));
    for (const file of files) {
      const titleKey = normalize("File:" + file);
      const clip = clipFrom(available.get(redirects.get(titleKey) || titleKey));
      if (clip) {
        entries.set(title, clip);
        return clip;
      }
    }
    entries.set(title, null);
    return null;
  }

  return {find};
})();
