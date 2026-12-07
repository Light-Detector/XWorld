/* XWorlds Dashboard Runtime: persistence, foreground recovery, polling, wake lock */
(function() {
  var FORM_STORAGE_PREFIX = "xworlds_form_";
  var POLL_INTERVAL_MS = 4000;
  var RECOVERY_COOLDOWN_MS = 400;
  var pollTimerId = null;
  var wakeLockSentinel = null;
  var lastKnownWorkerStatus = "idle";
  var lastRecoveryTimestampMs = 0;
  var copyResetTimerId = null;

  var PERSIST_FIELDS = [
    { id: "scan-mode", type: "value" },
    { id: "datasetSelect", type: "value" },
    { id: "scan-offset", type: "value" },
    { id: "scan-targets", type: "value" },
    { id: "scan-order", type: "value" },
    { id: "scan-offline", type: "checked" },
    { id: "scan-skip-scanned", type: "checked" }
  ];

  function storageKey(fieldId) {
    return FORM_STORAGE_PREFIX + fieldId;
  }

  function safeStorageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (err) {
      return null;
    }
  }

  function safeStorageSet(key, val) {
    try {
      window.localStorage.setItem(key, String(val));
    } catch (err) {}
  }

  function saveScanFormToStorage() {
    for (var i = 0; i < PERSIST_FIELDS.length; i++) {
      var spec = PERSIST_FIELDS[i];
      var el = document.getElementById(spec.id);
      if (!el) {
        continue;
      }
      if (spec.type === "checked") {
        safeStorageSet(storageKey(spec.id), el.checked ? "true" : "false");
      } else {
        safeStorageSet(storageKey(spec.id), el.value);
      }
    }
  }
  window.saveScanFormToStorage = saveScanFormToStorage;

  function restoreScanFormFromStorage() {
    var restoredAny = false;
    var restoredOffset = false;

    var savedMode = safeStorageGet(storageKey("scan-mode"));
    var modeEl = document.getElementById("scan-mode");
    if (savedMode !== null && modeEl) {
      for (var m = 0; m < modeEl.options.length; m++) {
        if (modeEl.options[m].value === savedMode) {
          modeEl.value = savedMode;
          restoredAny = true;
          break;
        }
      }
    }

    var savedDs = safeStorageGet(storageKey("datasetSelect"));
    if (savedDs !== null && savedDs !== "") {
      window._pendingDatasetIdRestore = savedDs;
      var dsEl = document.getElementById("datasetSelect");
      if (dsEl) {
        for (var d = 0; d < dsEl.options.length; d++) {
          if (dsEl.options[d].value === savedDs) {
            dsEl.value = savedDs;
            break;
          }
        }
      }
      restoredAny = true;
    }

    var savedOrder = safeStorageGet(storageKey("scan-order"));
    var orderEl = document.getElementById("scan-order");
    if (savedOrder !== null && orderEl) {
      orderEl.value = (savedOrder === "forward") ? "forward" : "reverse";
      restoredAny = true;
    }

    var savedSkip = safeStorageGet(storageKey("scan-skip-scanned"));
    var skipEl = document.getElementById("scan-skip-scanned");
    if (savedSkip !== null && skipEl) {
      skipEl.checked = (savedSkip === "true");
      restoredAny = true;
    }

    var savedOffline = safeStorageGet(storageKey("scan-offline"));
    var offCheckEl = document.getElementById("scan-offline");
    if (savedOffline !== null && offCheckEl) {
      offCheckEl.checked = (savedOffline === "true");
      restoredAny = true;
    }

    var savedTargets = safeStorageGet(storageKey("scan-targets"));
    var tgtEl = document.getElementById("scan-targets");
    if (savedTargets !== null && savedTargets !== "" && tgtEl) {
      tgtEl.value = savedTargets;
      restoredAny = true;
    }

    var savedOffset = safeStorageGet(storageKey("scan-offset"));
    var offsetEl = document.getElementById("scan-offset");
    if (savedOffset !== null && savedOffset !== "" && offsetEl) {
      offsetEl.value = savedOffset;
      restoredOffset = true;
      restoredAny = true;
    }

    if (restoredAny) {
      window._localFormRestored = true;
      window._suppressInitialOffsetSync = restoredOffset;
      try {
        formSyncedOnce = true;
        userChangedMode = true;
        userChangedDataset = true;
      } catch (err) {}
    }
  }

  function attachFormPersistenceListeners() {
    for (var i = 0; i < PERSIST_FIELDS.length; i++) {
      var spec = PERSIST_FIELDS[i];
      var el = document.getElementById(spec.id);
      if (!el) {
        continue;
      }
      el.addEventListener("change", saveScanFormToStorage);
      if (spec.id === "scan-offset" || spec.id === "scan-targets") {
        el.addEventListener("input", saveScanFormToStorage);
      }
    }
  }

  function fetchStatus() {
    if (typeof refreshState === "function") {
      return refreshState();
    }
    return Promise.resolve();
  }

  function fetchLog() {
    if (typeof refreshLogs === "function") {
      return refreshLogs();
    }
    return Promise.resolve();
  }

  function fetchCandidates() {
    if (typeof refreshCandidates === "function") {
      return refreshCandidates();
    }
    return Promise.resolve();
  }

  var didInitialSync = false;

  function runPollCycle() {
    fetchStatus();
    var isActive = (
      lastKnownWorkerStatus === "running" ||
      lastKnownWorkerStatus === "starting" ||
      lastKnownWorkerStatus === "stopping"
    );
    if (!didInitialSync || isActive) {
      didInitialSync = true;
      fetchLog();
      fetchCandidates();
    }
  }

  function restartPolling() {
    if (pollTimerId !== null) {
      clearInterval(pollTimerId);
      pollTimerId = null;
    }
    pollTimerId = setInterval(runPollCycle, POLL_INTERVAL_MS);
  }

  function syncWakeLockForStatus(statusText) {
    var prevStatus = lastKnownWorkerStatus;
    var normStatus = String(statusText || "idle").toLowerCase();
    lastKnownWorkerStatus = normStatus;
    if (prevStatus && prevStatus !== normStatus) {
      fetchLog();
      fetchCandidates();
    }
    if (!("wakeLock" in navigator) || !navigator.wakeLock || typeof navigator.wakeLock.request !== "function") {
      return;
    }
    if (normStatus === "running") {
      if (!wakeLockSentinel && document.visibilityState !== "hidden") {
        try {
          navigator.wakeLock.request("screen")
            .then(function(sentinel) {
              wakeLockSentinel = sentinel;
              if (wakeLockSentinel && typeof wakeLockSentinel.addEventListener === "function") {
                wakeLockSentinel.addEventListener("release", function() {
                  wakeLockSentinel = null;
                });
              }
            })
            .catch(function() {});
        } catch (err) {}
      }
    } else if (wakeLockSentinel) {
      try {
        wakeLockSentinel.release().catch(function() {});
      } catch (err) {}
      wakeLockSentinel = null;
    }
  }

  function handleForegroundRecovery() {
    if (document.visibilityState === "hidden") {
      return;
    }
    var nowMs = Date.now();
    if ((nowMs - lastRecoveryTimestampMs) < RECOVERY_COOLDOWN_MS) {
      return;
    }
    lastRecoveryTimestampMs = nowMs;
    fetchStatus();
    fetchLog();
    fetchCandidates();
    restartPolling();
    if (lastKnownWorkerStatus === "running") {
      syncWakeLockForStatus("running");
    }
  }

  document.addEventListener("visibilitychange", function() {
    if (document.visibilityState === "visible") {
      handleForegroundRecovery();
    }
  });

  window.addEventListener("focus", function() {
    handleForegroundRecovery();
  });

  window.syncWakeLockForStatus = syncWakeLockForStatus;
  window.onWorkerStatusUpdated = function(st) {
    if (!st) {
      return;
    }
    var urlBar = document.getElementById("active-mast-url");
    if (urlBar) {
      var srcText = st.active_url ? st.active_url : "Ready";
      urlBar.textContent = "Active Source URL: " + srcText;
    }
    if (st.status) {
      syncWakeLockForStatus(st.status);
    }
  };
  function readOnScreenLogText() {
    var logEl = document.getElementById("worker-log");
    if (logEl && typeof logEl.textContent === "string") {
      return logEl.textContent;
    }
    return "";
  }

  function fetchExportLogText() {
    if (typeof fetch !== "function") {
      return Promise.resolve(readOnScreenLogText());
    }
    try {
      return fetch("/api/export_log")
        .then(function(res) {
          if (!res || !res.ok) {
            throw new Error("HTTP " + (res ? res.status : 0));
          }
          return res.text();
        })
        .then(function(txt) {
          if (typeof txt === "string") {
            return txt;
          }
          return readOnScreenLogText();
        })
        .catch(function() {
          return readOnScreenLogText();
        });
    } catch (err) {
      return Promise.resolve(readOnScreenLogText());
    }
  }

  function copyViaTextareaFallback(textVal) {
    try {
      if (!document || typeof document.createElement !== "function" || typeof document.execCommand !== "function") {
        return false;
      }
      var area = document.createElement("textarea");
      if (!area) {
        return false;
      }
      area.value = String(textVal);
      if (typeof area.setAttribute === "function") {
        area.setAttribute("readonly", "");
      }
      if (area.style) {
        area.style.position = "fixed";
        area.style.top = "-9999px";
        area.style.left = "-9999px";
        area.style.opacity = "0";
      }
      var parentEl = document.body || document.documentElement;
      if (!parentEl || typeof parentEl.appendChild !== "function") {
        return false;
      }
      parentEl.appendChild(area);
      if (typeof area.focus === "function") {
        area.focus();
      }
      if (typeof area.select === "function") {
        area.select();
      }
      if (typeof area.setSelectionRange === "function") {
        area.setSelectionRange(0, area.value.length);
      }
      var copied = false;
      try {
        copied = Boolean(document.execCommand("copy"));
      } finally {
        if (typeof parentEl.removeChild === "function") {
          parentEl.removeChild(area);
        }
      }
      return copied;
    } catch (err) {
      return false;
    }
  }

  function writeClipboardText(textVal) {
    var payload = String(textVal);
    if (navigator && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        return Promise.resolve(navigator.clipboard.writeText(payload))
          .then(function() {
            return true;
          })
          .catch(function() {
            return copyViaTextareaFallback(payload);
          });
      } catch (err) {
        return Promise.resolve(copyViaTextareaFallback(payload));
      }
    }
    return Promise.resolve(copyViaTextareaFallback(payload));
  }

  function showCopyButtonFeedback(copyBtn, ok) {
    if (!copyBtn) {
      return;
    }
    if (copyResetTimerId !== null) {
      clearTimeout(copyResetTimerId);
      copyResetTimerId = null;
    }
    copyBtn.textContent = ok ? "Copied!" : "Copy Failed";
    copyResetTimerId = setTimeout(function() {
      copyResetTimerId = null;
      copyBtn.textContent = "Copy Log";
    }, 2000);
  }

  function handleCopyLogClick() {
    var copyBtn = document.getElementById("copy-log-btn");
    return fetchExportLogText()
      .then(function(logText) {
        return writeClipboardText(logText);
      })
      .then(function(ok) {
        showCopyButtonFeedback(copyBtn, Boolean(ok));
        return ok;
      })
      .catch(function() {
        showCopyButtonFeedback(copyBtn, false);
        return false;
      });
  }

  function attachCopyLogListener() {
    var copyBtn = document.getElementById("copy-log-btn");
    if (!copyBtn || typeof copyBtn.addEventListener !== "function") {
      return;
    }
    copyBtn.addEventListener("click", handleCopyLogClick);
  }

  function extractExportBasename(pathVal) {
    var clean = String(pathVal === undefined || pathVal === null ? "" : pathVal).trim();
    if (!clean) {
      return "";
    }
    var parts = clean.split("/");
    return parts[parts.length - 1].toLowerCase();
  }

  function hasValidExportImagePath(imagePath) {
    var base = extractExportBasename(imagePath);
    return base !== "" && base !== "none.png";
  }

  function hasValidExportFitsPath(fitsPath) {
    var base = extractExportBasename(fitsPath);
    return base !== "" && base !== "none.fits";
  }

  function buildExportAssetUrl(rawPath) {
    var clean = String(rawPath === undefined || rawPath === null ? "" : rawPath).trim().replace(/\\/g, "/");
    while (clean.charAt(0) === "/") {
      clean = clean.slice(1);
    }
    if (clean.indexOf("exports/") === 0) {
      clean = clean.slice("exports/".length);
    }
    if (!clean) {
      return "";
    }
    var parts = clean.split("/");
    var encoded = [];
    for (var i = 0; i < parts.length; i++) {
      var seg = parts[i];
      if (!seg || seg === "." || seg === "..") {
        continue;
      }
      encoded.push(encodeURIComponent(seg));
    }
    if (encoded.length === 0) {
      return "";
    }
    return "/exports/" + encoded.join("/");
  }

  window.fetchStatus = fetchStatus;
  window.fetchLog = fetchLog;
  window.fetchCandidates = fetchCandidates;
  window.hasValidExportImagePath = hasValidExportImagePath;
  window.hasValidExportFitsPath = hasValidExportFitsPath;
  window.buildExportAssetUrl = buildExportAssetUrl;

  restoreScanFormFromStorage();
  attachFormPersistenceListeners();
  attachCopyLogListener();
  if (typeof loadCatalogOptions === "function") {
    loadCatalogOptions(false);
  }
  runPollCycle();
  restartPolling();
})();
