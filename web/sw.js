const CACHE_NAME = "xworlds-shell-v3";
const SHELL_ASSETS = [
  "/",
  "/index.html",
  "/app.js",
  "/manifest.json",
  "/icon.svg"
];

self.addEventListener("install", function(event) {
  event.waitUntil(
    caches.open(CACHE_NAME).then(function(cache) {
      return cache.addAll(SHELL_ASSETS);
    }).then(function() {
      return self.skipWaiting();
    })
  );
});

self.addEventListener("activate", function(event) {
  event.waitUntil(
    caches.keys().then(function(keys) {
      return Promise.all(
        keys.filter(function(key) {
          return key !== CACHE_NAME;
        }).map(function(key) {
          return caches.delete(key);
        })
      );
    }).then(function() {
      return self.clients.claim();
    })
  );
});

self.addEventListener("fetch", function(event) {
  if (event.request.method !== "GET") {
    return;
  }
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) {
    return;
  }
  if (url.pathname.startsWith("/api/")) {
    return;
  }
  if (SHELL_ASSETS.indexOf(url.pathname) === -1) {
    return;
  }
  event.respondWith(
    fetch(event.request).then(function(response) {
      if (response && response.ok) {
        const isHtml = (url.pathname === "/" || url.pathname === "/index.html");
        const contentLen = parseInt(response.headers.get("content-length") || "0", 10);
        if (!isHtml || contentLen === 0 || contentLen > 1024) {
          const clone = response.clone();
          caches.open(CACHE_NAME).then(function(cache) {
            cache.put(event.request, clone);
          });
        }
      }
      return response;
    }).catch(function() {
      return caches.match(event.request);
    })
  );
});
