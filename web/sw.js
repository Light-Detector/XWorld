const CACHE_NAME = "xworlds-shell-v6";
const SHELL_ASSETS = [
  "/",
  "/index.html",
  "/app.js",
  "/manifest.json",
  "/icon.svg"
];

function isHtmlPath(pathname) {
  return pathname === "/" || pathname === "/index.html";
}

function validateAndCache(cache, requestOrPath, response, pathname) {
  if (!response || !response.ok) {
    return Promise.resolve(false);
  }
  if (!isHtmlPath(pathname)) {
    return cache.put(requestOrPath, response.clone()).then(function() {
      return true;
    });
  }
  const contentLen = parseInt(response.headers.get("content-length") || "0", 10);
  if (contentLen > 0 && contentLen <= 1024) {
    return Promise.resolve(false);
  }
  if (contentLen > 1024) {
    return cache.put(requestOrPath, response.clone()).then(function() {
      return true;
    });
  }
  const sizeClone = response.clone();
  const cacheClone = response.clone();
  return sizeClone.text().then(function(txt) {
    if (txt && txt.length > 1024) {
      return cache.put(requestOrPath, cacheClone).then(function() {
        return true;
      });
    }
    return false;
  }).catch(function() {
    return false;
  });
}

function matchCachedOrOffline(request, pathname) {
  return caches.match(request).then(function(cached) {
    if (cached) {
      return cached;
    }
    if (isHtmlPath(pathname)) {
      return caches.match("/index.html").then(function(idxCached) {
        if (idxCached) {
          return idxCached;
        }
        return new Response(
          "<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1.0'><title>XWorlds Offline</title></head><body style='background:#0d1117;color:#c9d1d9;font-family:sans-serif;padding:16px'><h2>XWorlds server is offline</h2><p>Start the server with <code>exo</code> or <code>exos</code>, then reload.</p></body></html>",
          { status: 503, headers: { "Content-Type": "text/html; charset=utf-8" } }
        );
      });
    }
    return new Response("", { status: 503, statusText: "Offline" });
  });
}

self.addEventListener("install", function(event) {
  event.waitUntil(
    caches.open(CACHE_NAME).then(function(cache) {
      return Promise.all(
        SHELL_ASSETS.map(function(asset) {
          return fetch(new Request(asset, { cache: "reload" })).then(function(res) {
            return validateAndCache(cache, asset, res, asset);
          }).catch(function() {
            return false;
          });
        })
      );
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
        const contentLen = parseInt(response.headers.get("content-length") || "0", 10);
        if (isHtmlPath(url.pathname) && contentLen > 0 && contentLen <= 1024) {
          return caches.match(event.request).then(function(cached) {
            return cached || response;
          });
        }
        caches.open(CACHE_NAME).then(function(cache) {
          validateAndCache(cache, event.request, response.clone(), url.pathname);
        });
      }
      return response;
    }).catch(function() {
      return matchCachedOrOffline(event.request, url.pathname);
    })
  );
});
