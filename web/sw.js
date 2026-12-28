"use strict";

const CACHE_NAME = "wortzeit-google-v3";
const CORE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./showcase.html",
  "./showcase.css",
  "./showcase.js",
  "./manifest.webmanifest",
  "./icons/icon.svg",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./assets/studio-accent.webp",
  "./assets/session-complete.webp",
  "./model-parameters.js",
  "./cards.js",
  "./level-cards.js",
  "./study.js",
  "./dictionary-audio.js",
  "./pronunciation.js",
  "./profile-state.js",
  "./motion.js",
  "./app.js",
];

const AUDIO_ASSETS = [];
for (let i = 1; i <= 40; i++) {
  AUDIO_ASSETS.push(`./audio/starter-${i}-word.wav`);
  AUDIO_ASSETS.push(`./audio/starter-${i}-example.wav`);
}

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async cache => {
      await cache.addAll(CORE_ASSETS);
      // Precache bundled starter audio resiliently so offline playback works out of the box.
      await Promise.allSettled(AUDIO_ASSETS.map(url => cache.add(url)));
    })
  );
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(key => key !== CACHE_NAME).map(key => caches.delete(key)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  // Let external requests (e.g. Wiktionary / Wikimedia pronunciation lookups) pass through directly.
  if (url.origin !== self.location.origin) return;

  if (request.mode === "navigate") {
    const navTarget = url.pathname.endsWith("/showcase.html") ? "./showcase.html" : "./index.html";
    event.respondWith(
      caches.match(navTarget).then(cached =>
        fetch(request)
          .then(response => {
            if (response && response.ok) {
              const copy = response.clone();
              caches.open(CACHE_NAME).then(cache => cache.put(navTarget, copy));
            }
            return response;
          })
          .catch(() => cached)
      )
    );
    return;
  }

  // Network-first for app shell code/styles so updates apply immediately online and still work offline.
  if (/\.(?:html|css|js|webmanifest)$/i.test(url.pathname)) {
    event.respondWith(
      fetch(request)
        .then(response => {
          if (response && response.ok && response.type === "basic") {
            const copy = response.clone();
            caches.open(CACHE_NAME).then(cache => cache.put(request, copy));
          }
          return response;
        })
        .catch(() => caches.match(request))
    );
    return;
  }

  event.respondWith(
    caches.match(request).then(cached => {
      if (cached) return cached;
      return fetch(request).then(response => {
        if (response && response.ok && response.type === "basic") {
          const copy = response.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(request, copy));
        }
        return response;
      });
    })
  );
});
