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
    { id: "candidate-type", type: "value" },
    { id: "ml-sampler", type: "value" },
    { id: "target-filter", type: "value" },
    { id: "datasetSelect", type: "value" },
    { id: "scan-offset", type: "value" },
    { id: "scan-targets", type: "value" },
    { id: "scan-order", type: "value" },
    { id: "scan-offline", type: "checked" },
    { id: "scan-skip-scanned", type: "checked" },
    { id: "roman-ra", type: "value" },
    { id: "roman-dec", type: "value" },
    { id: "roman-radius-arcmin", type: "value" },
    { id: "roman-filters", type: "value" },
    { id: "roman-max-mb", type: "value" },
    { id: "roman-cache-dir", type: "value" },
    { id: "roman-download", type: "checked" }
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

    var savedSampler = safeStorageGet(storageKey("ml-sampler"));
    var samplerEl = document.getElementById("ml-sampler");
    if (savedSampler !== null && samplerEl) {
      samplerEl.value = (savedSampler === "nested") ? "nested" : "emcee";
      restoredAny = true;
    }

    var savedCtype = safeStorageGet(storageKey("candidate-type"));
    var ctypeEl = document.getElementById("candidate-type");
    if (savedCtype !== null && ctypeEl) {
      var cleanCtype = String(savedCtype).trim().toLowerCase();
      if (cleanCtype === "ogle" || cleanCtype === "tess" || cleanCtype === "simulated") {
        ctypeEl.value = cleanCtype;
        restoredAny = true;
      }
    }

    var savedFilter = safeStorageGet(storageKey("target-filter"));
    var filterEl = document.getElementById("target-filter");
    if (savedFilter !== null && filterEl) {
      filterEl.value = savedFilter;
      restoredAny = true;
    }

    var romanTextIds = ["roman-ra", "roman-dec", "roman-radius-arcmin", "roman-filters", "roman-max-mb", "roman-cache-dir"];
    for (var ri = 0; ri < romanTextIds.length; ri++) {
      var rId = romanTextIds[ri];
      var rSaved = safeStorageGet(storageKey(rId));
      var rEl = document.getElementById(rId);
      if (rSaved !== null && rSaved !== "" && rEl) {
        rEl.value = rSaved;
        restoredAny = true;
      }
    }
    var savedRomanDl = safeStorageGet(storageKey("roman-download"));
    var romanDlEl = document.getElementById("roman-download");
    if (savedRomanDl !== null && romanDlEl) {
      romanDlEl.checked = (savedRomanDl === "true");
      restoredAny = true;
    }

    if (typeof window.syncModeDependentFields === "function") {
      window.syncModeDependentFields();
    }
    if (typeof window.syncScanModePickerUI === "function") {
      window.syncScanModePickerUI();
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
      if (spec.id === "scan-offset" || spec.id === "scan-targets" || spec.id === "target-filter" || spec.id.indexOf("roman-") === 0) {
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
      var srcText = st.active_source_url ? st.active_source_url : (st.active_url ? st.active_url : "Ready");
      urlBar.textContent = "Last Active Run URL: " + srcText;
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

  function buildScanPayload(baseObj) {
    var payload = {};
    if (baseObj && typeof baseObj === "object") {
      for (var k in baseObj) {
        if (Object.prototype.hasOwnProperty.call(baseObj, k)) {
          payload[k] = baseObj[k];
        }
      }
    }
    var samplerEl = document.getElementById("ml-sampler");
    var ctypeEl = document.getElementById("candidate-type");
    var filterEl = document.getElementById("target-filter");
    var rawSampler = samplerEl ? String(samplerEl.value || "emcee").trim().toLowerCase() : "emcee";
    var rawCtype = ctypeEl ? String(ctypeEl.value || "ogle").trim().toLowerCase() : "ogle";
    if (rawCtype !== "ogle" && rawCtype !== "tess" && rawCtype !== "simulated") {
      rawCtype = "ogle";
    }
    payload.ml_sampler = (rawSampler === "nested") ? "nested" : "emcee";
    payload.candidate_type = rawCtype;
    payload.target_filter = filterEl ? String(filterEl.value || "").trim() : "";
    var payloadModeLow = String(payload.mode || "").trim().toLowerCase();
    if (payloadModeLow === "roman_mast" || payloadModeLow === "roman_transit") {
      if (payload.ra === undefined) {
        var rRa = document.getElementById("roman-ra");
        var raNum = rRa ? parseFloat(rRa.value) : NaN;
        payload.ra = isNaN(raNum) ? 266.4168 : raNum;
      }
      if (payload.dec === undefined) {
        var rDec = document.getElementById("roman-dec");
        var decNum = rDec ? parseFloat(rDec.value) : NaN;
        payload.dec = isNaN(decNum) ? -29.0078 : decNum;
      }
      if (payload.radius_arcmin === undefined) {
        var rRad = document.getElementById("roman-radius-arcmin");
        var radNum = rRad ? parseFloat(rRad.value) : NaN;
        payload.radius_arcmin = isNaN(radNum) ? 30.0 : radNum;
      }
      if (payload.filters === undefined) {
        var rFilt = document.getElementById("roman-filters");
        payload.filters = rFilt ? (String(rFilt.value || "").trim() || "F146") : "F146";
      }
      if (payload.roman_max_mb === undefined) {
        var rMax = document.getElementById("roman-max-mb");
        var maxNum = rMax ? parseFloat(rMax.value) : NaN;
        payload.roman_max_mb = isNaN(maxNum) ? 130.0 : maxNum;
      }
      if (payload.roman_cache_dir === undefined) {
        var rCache = document.getElementById("roman-cache-dir");
        payload.roman_cache_dir = rCache ? (String(rCache.value || "").trim() || "/tmp/roman_live_15/roman_cache") : "/tmp/roman_live_15/roman_cache";
      }
      if (payload.download_roman === undefined) {
        var rDl = document.getElementById("roman-download");
        payload.download_roman = rDl ? Boolean(rDl.checked) : true;
      }
    }
    return payload;
  }

  function escapeCardHtml(text) {
    if (typeof window.escapeHtml === "function") {
      return window.escapeHtml(text);
    }
    return String(text === undefined || text === null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function classifyCandidateCardKind(item) {
    var rec = item || {};
    var scanMode = String(rec.scan_mode || "").trim().toLowerCase();
    var hlsp = String(rec.hlsp_source || "").trim().toUpperCase();
    var dec = String(rec.decision || "").trim().toLowerCase();
    if (scanMode === "roman_transit") {
      return "transit";
    }
    if (scanMode === "ogle" || scanMode === "microlensing" || scanMode === "roman_mast") {
      return "microlensing";
    }
    if (hlsp === "OGLE" || hlsp === "ROMAN") {
      return "microlensing";
    }
    if (dec.indexOf("microlensing") >= 0 || dec.indexOf("ffp") >= 0 || dec.indexOf("pspl") >= 0 || dec === "single_lens_like") {
      return "microlensing";
    }
    if (dec.indexOf("anomaly") >= 0 && scanMode !== "sibling" && scanMode !== "sector" && scanMode !== "faint") {
      return "microlensing";
    }
    return "transit";
  }

  function isSimulatedCandidateRecord(item) {
    var rec = item || {};
    if (rec.is_simulated === true) {
      return true;
    }
    var tid = String(rec.target || "").trim().toUpperCase();
    if (tid.indexOf("ROMAN_SIM_") === 0 || tid.indexOf("SIM_") === 0 || tid.indexOf("SYNTH_") === 0 || tid.indexOf("_SIM_") >= 0) {
      return true;
    }
    if (tid === "TIC_987654321" || tid.indexOf("TIC_987654321_") === 0) {
      return true;
    }
    var imgPath = String(rec.image_path || "").trim().toLowerCase().replace(/\\/g, "/");
    var fitsPath = String(rec.fits_path || "").trim().toLowerCase().replace(/\\/g, "/");
    if (imgPath.indexOf("permanent/simulated/") >= 0 || fitsPath.indexOf("permanent/simulated/") >= 0) {
      return true;
    }
    var hlsp = String(rec.hlsp_source || "").trim().toUpperCase();
    var scanMode = String(rec.scan_mode || "").trim().toLowerCase();
    if (hlsp === "ROMAN_SIM") {
      return true;
    }
    if (scanMode === "offline") {
      return true;
    }
    if (rec.is_simulated === false) {
      return false;
    }
    if (scanMode === "roman_mast" || scanMode === "roman_transit") {
      return false;
    }
    if (hlsp === "ROMAN") {
      return true;
    }
    return false;
  }

  function isRomanMastCandidateRecord(item) {
    var rec = item || {};
    if (isSimulatedCandidateRecord(rec)) {
      return false;
    }
    var scanMode = String(rec.scan_mode || "").trim().toLowerCase();
    if (scanMode === "roman_mast" || scanMode === "roman_transit") {
      return true;
    }
    var imgPath = String(rec.image_path || "").trim().toLowerCase().replace(/\\/g, "/");
    var fitsPath = String(rec.fits_path || "").trim().toLowerCase().replace(/\\/g, "/");
    if (imgPath.indexOf("permanent/roman/") >= 0 || fitsPath.indexOf("permanent/roman/") >= 0) {
      return true;
    }
    return false;
  }

  function buildCandidateCardHtml(item, bucket) {
    var dec = item.decision || "";
    var scanMode = item.scan_mode || "";
    var cardClass = "card";
    var tagClass = "tag";
    if (dec.indexOf("planet") >= 0 || dec.indexOf("sibling") >= 0 || dec.indexOf("monotransit") >= 0 || dec.indexOf("ctoi") >= 0 || dec.indexOf("ffp") >= 0) {
      cardClass += " card-planet";
      tagClass += " tag-planet";
    } else if (dec.indexOf("anomaly") >= 0 || dec.indexOf("microlensing") >= 0) {
      cardClass += " card-anomaly";
      tagClass += " tag-anomaly";
    } else if (bucket === "unsure") {
      cardClass += " card-unsure";
      tagClass += " tag-unsure";
    } else if (bucket === "known") {
      cardClass += " card-known";
      tagClass += " tag-known";
    } else if (dec.indexOf("rejected") >= 0) {
      cardClass += " card-rejected";
      tagClass += " tag-rejected";
    }

    var isMicro = (classifyCandidateCardKind(item) === "microlensing");
    var ampFloat = parseFloat(item.depth);
    var durFloat = parseFloat(item.duration_days);
    var depthDisplay = "";
    var durDisplay = "";
    var lblPeriod = "Period (d)";
    var lblDepth = "Transit Depth";
    var lblDur = "Duration";
    var lblSig = "BLS SDE";
    var sigDisplay = escapeCardHtml(item.sde);

    if (isMicro) {
      lblPeriod = "Timescale tE (d)";
      lblDepth = "Magnification Peak";
      lblDur = "Anomaly Duration";
      lblSig = "Peak Deviation";
      if (!isNaN(ampFloat)) {
        var peakMag = (1.0 + ampFloat).toFixed(2);
        depthDisplay = peakMag + "x Peak (+" + ampFloat.toFixed(2) + "x Amp)";
      } else {
        depthDisplay = escapeCardHtml(item.depth);
      }
      durDisplay = !isNaN(durFloat) ? ((durFloat * 24.0).toFixed(2) + " h") : escapeCardHtml(item.duration_days);
      sigDisplay = escapeCardHtml(item.sde) + " sigma";
    } else {
      if (!isNaN(ampFloat)) {
        depthDisplay = (ampFloat * 100.0).toFixed(3) + "% (" + Math.round(ampFloat * 1000000.0) + " ppm)";
      } else {
        depthDisplay = escapeCardHtml(item.depth);
      }
      durDisplay = !isNaN(durFloat) ? ((durFloat * 24.0).toFixed(2) + " h") : escapeCardHtml(item.duration_days);
    }

    var isBench = String(item.target || "").trim().toUpperCase().indexOf("ROMAN_SIM_") === 0;
    var isSim = isSimulatedCandidateRecord(item);
    var isRomanLive = isRomanMastCandidateRecord(item);
    var benchTag = isBench ? "<span class='tag tag-benchmark'>Benchmark</span>" : "";
    var simTag = isSim ? "<span class='tag tag-simulated'>SIMULATED</span>" : "";
    var romanTag = isRomanLive ? "<span class='tag tag-roman'>ROMAN MAST</span>" : "";

    var htmlOut = "";
    htmlOut += "<div class='" + cardClass + "' data-bucket='" + escapeCardHtml(bucket) + "' data-card-kind='" + (isMicro ? "microlensing" : "transit") + "'>";
    htmlOut += "  <div class='card-header'>";
    htmlOut += "    <div class='card-title'>" + escapeCardHtml(item.target) + "</div>";
    htmlOut += "    <div class='tag-group'>" + benchTag + romanTag + simTag + "<span class='" + tagClass + "'>" + escapeCardHtml(dec) + "</span></div>";
    htmlOut += "  </div>";
    htmlOut += "  <div class='metrics-grid'>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>" + lblPeriod + "</span><span class='metric-val'>" + escapeCardHtml(item.period_days) + "</span></div>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>Epoch t0 (d)</span><span class='metric-val'>" + escapeCardHtml(item.t0_days) + "</span></div>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>" + lblDepth + "</span><span class='metric-val'>" + depthDisplay + "</span></div>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>" + lblDur + "</span><span class='metric-val'>" + durDisplay + "</span></div>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>" + lblSig + "</span><span class='metric-val'>" + sigDisplay + "</span></div>";

    var srcVal = (item.hlsp_source && item.hlsp_source !== "") ? item.hlsp_source : "none";
    var teffNum = parseFloat(item.teff_k);
    var teffVal = (!isNaN(teffNum) && teffNum > 0.0) ? String(item.teff_k) : "N/A";
    if (!isMicro) {
      htmlOut += "    <div class='metric-item'><span class='metric-label'>O/E Ratio | Sharp</span><span class='metric-val'>" + escapeCardHtml(item.oe_ratio) + " | " + escapeCardHtml(item.box_sharpness) + "</span></div>";
      var rCompRaw = (item.r_comp_rjup !== undefined && item.r_comp_rjup !== "") ? item.r_comp_rjup : "0.0";
      var rCompNum = parseFloat(rCompRaw);
      var rCompVal = (!isNaN(rCompNum) && rCompNum > 0.0) ? String(rCompRaw) : "N/A";
      var simbadVal = (item.simbad_type && item.simbad_type !== "") ? item.simbad_type : "none";
      var vsxVal = (item.vsx_type && item.vsx_type !== "") ? item.vsx_type : "none";
      var exoFopVal = (item.exofop_status && item.exofop_status !== "") ? item.exofop_status : "none";
      var msecVal = (item.multisector_status && item.multisector_status !== "") ? item.multisector_status : "none";
      var xSecNum = parseInt(item.extra_sectors_checked || "0", 10);
      var msecDisplay = (xSecNum > 0) ? (msecVal + " (" + xSecNum + ")") : msecVal;
      htmlOut += "    <div class='metric-item'><span class='metric-label'>R_comp (Rjup)</span><span class='metric-val'>" + escapeCardHtml(rCompVal) + "</span></div>";
      htmlOut += "    <div class='metric-item'><span class='metric-label'>SIMBAD / VSX</span><span class='metric-val'>" + escapeCardHtml(simbadVal + " / " + vsxVal) + "</span></div>";
      htmlOut += "    <div class='metric-item'><span class='metric-label'>ExoFOP</span><span class='metric-val'>" + escapeCardHtml(exoFopVal) + "</span></div>";
      htmlOut += "    <div class='metric-item'><span class='metric-label'>Multi-Sector</span><span class='metric-val'>" + escapeCardHtml(msecDisplay) + "</span></div>";
    } else {
      var sampRaw = (item.sampler_used && item.sampler_used !== "") ? String(item.sampler_used).trim() : "";
      if (sampRaw) {
        var sampLabel = (sampRaw === "nested") ? "dynesty Nested" : "emcee MCMC";
        htmlOut += "    <div class='metric-item'><span class='metric-label'>Sampler</span><span class='metric-val'>" + escapeCardHtml(sampLabel) + "</span></div>";
      }
      var lnzRaw = (item.logz !== undefined && item.logz !== null) ? String(item.logz).trim() : "";
      var lnzErrRaw = (item.logz_err !== undefined && item.logz_err !== null) ? String(item.logz_err).trim() : "";
      if (lnzRaw !== "") {
        var lnzDisplay = lnzErrRaw !== "" ? (lnzRaw + " ± " + lnzErrRaw) : lnzRaw;
        htmlOut += "    <div class='metric-item'><span class='metric-label'>ln(Z)</span><span class='metric-val'>" + escapeCardHtml(lnzDisplay) + "</span></div>";
      }
      var rchi2Raw = (item.reduced_chi2 !== undefined && item.reduced_chi2 !== null) ? String(item.reduced_chi2).trim() : "";
      if (rchi2Raw !== "") {
        htmlOut += "    <div class='metric-item'><span class='metric-label'>Chi2 / dof</span><span class='metric-val'>" + escapeCardHtml(rchi2Raw) + "</span></div>";
      }
      var dchi2PieRaw = (item.dchi2_pie !== undefined && item.dchi2_pie !== null) ? String(item.dchi2_pie).trim() : "";
      if (dchi2PieRaw !== "" && parseFloat(dchi2PieRaw) >= 25.0) {
        var pienRaw = (item.pien !== undefined && item.pien !== null) ? String(item.pien).trim() : "0";
        var pieeRaw = (item.piee !== undefined && item.piee !== null) ? String(item.piee).trim() : "0";
        htmlOut += "    <div class='metric-item'><span class='metric-label'>Parallax piE | dChi2</span><span class='metric-val'>" + escapeCardHtml("(" + pienRaw + ", " + pieeRaw + ") | " + dchi2PieRaw) + "</span></div>";
      }
      var topoRaw = (item.binary_topology !== undefined && item.binary_topology !== null) ? String(item.binary_topology).trim() : "";
      if (topoRaw !== "") {
        var topoParts = [topoRaw];
        if (item.u_c) { topoParts.push("uc=" + item.u_c); }
        if (item.s_mirror) { topoParts.push("1/s=" + item.s_mirror); }
        if (item.s_w) { topoParts.push("sw=" + item.s_w); }
        if (item.blend_warning === true) { topoParts.push("blend warn"); }
        htmlOut += "    <div class='metric-item'><span class='metric-label'>Topology / Mirrors</span><span class='metric-val'>" + escapeCardHtml(topoParts.join(" | ")) + "</span></div>";
      }
      if ((item.M_Msun && String(item.M_Msun).trim() !== "") || (item.D_l_kpc && String(item.D_l_kpc).trim() !== "")) {
        var physParts = [];
        if (item.M_Msun) { physParts.push("M=" + item.M_Msun + "Msun"); }
        if (item.D_l_kpc) { physParts.push("Dl=" + item.D_l_kpc + "kpc"); }
        if (item.r_E_AU) { physParts.push("rE=" + item.r_E_AU + "AU"); }
        if (item.M_p_Mearth) { physParts.push("Mp=" + item.M_p_Mearth + "Me"); }
        htmlOut += "    <div class='metric-item'><span class='metric-label'>Physical Weighing</span><span class='metric-val'>" + escapeCardHtml(physParts.join(" | ")) + "</span></div>";
      }
      if (item.bs_1l2s_fp === true || item.bs_1l2s_fp === false) {
        var bsText = item.bs_1l2s_fp ? "FP flagged" : "clear";
        if (item.bs_1l2s_delta_chi2) { bsText += " (dChi2=" + item.bs_1l2s_delta_chi2 + ")"; }
        htmlOut += "    <div class='metric-item'><span class='metric-label'>1L2S Veto</span><span class='metric-val'>" + escapeCardHtml(bsText) + "</span></div>";
      }
      if (item.short_ffp_decision && String(item.short_ffp_decision).trim() !== "") {
        var ffpText = String(item.short_ffp_decision).trim();
        if (item.short_ffp_rho) { ffpText += " (rho=" + item.short_ffp_rho + ")"; }
        htmlOut += "    <div class='metric-item'><span class='metric-label'>Short FFP</span><span class='metric-val'>" + escapeCardHtml(ffpText) + "</span></div>";
      }
    }
    htmlOut += "    <div class='metric-item'><span class='metric-label'>Source</span><span class='metric-val'>" + escapeCardHtml(srcVal) + "</span></div>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>RA / Dec (deg)</span><span class='metric-val'>" + escapeCardHtml(item.ra) + ", " + escapeCardHtml(item.dec) + "</span></div>";
    htmlOut += "    <div class='metric-item'><span class='metric-label'>Mode | Teff (K)</span><span class='metric-val'>" + escapeCardHtml(scanMode) + " | " + escapeCardHtml(teffVal) + "</span></div>";
    htmlOut += "  </div>";

    var rawImgPath = (item.image_path !== undefined && item.image_path !== null) ? String(item.image_path).trim() : "";
    var rawFitsPath = (item.fits_path !== undefined && item.fits_path !== null) ? String(item.fits_path).trim() : "";
    var rawCornerPath = (item.corner_path !== undefined && item.corner_path !== null) ? String(item.corner_path).trim() : "";
    var showImg = hasValidExportImagePath(rawImgPath);
    var showFits = hasValidExportFitsPath(rawFitsPath);
    var showCorner = isMicro && hasValidExportImagePath(rawCornerPath);
    var imgUrl = showImg ? buildExportAssetUrl(rawImgPath) : "";
    var fitsUrl = showFits ? buildExportAssetUrl(rawFitsPath) : "";
    var cornerUrl = showCorner ? buildExportAssetUrl(rawCornerPath) : "";

    if (showImg && imgUrl && showCorner && cornerUrl) {
      htmlOut += "  <div class='plot-toggle-bar'>";
      htmlOut += "    <button type='button' class='plot-toggle-btn' data-view='lightcurve' data-lc-url='" + escapeCardHtml(imgUrl) + "' data-corner-url='" + escapeCardHtml(cornerUrl) + "' onclick='if (typeof window.toggleCardPlotView === \"function\") { window.toggleCardPlotView(this); }'>Lightcurve | Corner</button>";
      htmlOut += "  </div>";
    }

    if (showImg && imgUrl) {
      htmlOut += "  <a class='plot-link' href='" + escapeCardHtml(imgUrl) + "' target='_blank'>";
      htmlOut += "    <img class='plot-img' src='" + escapeCardHtml(imgUrl) + "' alt='Diagnostic Plot' loading='lazy'>";
      htmlOut += "  </a>";
    }

    if ((showImg && imgUrl) || (showFits && fitsUrl) || (showCorner && cornerUrl)) {
      htmlOut += "  <div class='card-links'>";
      if (showImg && imgUrl) {
        htmlOut += "    <a class='file-link view-plot-link' href='" + escapeCardHtml(imgUrl) + "' target='_blank'>View Plot</a>";
      }
      if (showCorner && cornerUrl) {
        htmlOut += "    <a class='file-link' href='" + escapeCardHtml(cornerUrl) + "' target='_blank'>View Corner</a>";
      }
      if (showFits && fitsUrl) {
        htmlOut += "    <a class='file-link' href='" + escapeCardHtml(fitsUrl) + "'>Download FITS</a>";
      }
      htmlOut += "  </div>";
    }
    htmlOut += "</div>";
    return htmlOut;
  }

  function startScanWithPayload(baseObj, endpointUrl) {
    var url = endpointUrl || "/api/start";
    var payload = buildScanPayload(baseObj);
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
  }

  function toggleCardPlotView(btnEl) {
    if (!btnEl || typeof btnEl.getAttribute !== "function") {
      return "";
    }
    var cardEl = (typeof btnEl.closest === "function") ? btnEl.closest(".card") : btnEl.parentNode;
    while (cardEl && cardEl.className && String(cardEl.className).indexOf("card") < 0 && cardEl.parentNode) {
      cardEl = cardEl.parentNode;
    }
    if (!cardEl || typeof cardEl.querySelector !== "function") {
      return "";
    }
    var curView = String(btnEl.getAttribute("data-view") || "lightcurve").toLowerCase();
    var lcUrl = String(btnEl.getAttribute("data-lc-url") || "");
    var cornerUrl = String(btnEl.getAttribute("data-corner-url") || "");
    if (!lcUrl || !cornerUrl) {
      return curView;
    }
    var nextView = (curView === "corner") ? "lightcurve" : "corner";
    var nextUrl = (nextView === "corner") ? cornerUrl : lcUrl;
    var nextAlt = (nextView === "corner") ? "Posterior Corner Plot" : "Diagnostic Plot";
    btnEl.setAttribute("data-view", nextView);
    btnEl.textContent = (nextView === "corner") ? "Lightcurve | Corner (Corner)" : "Lightcurve | Corner";

    var imgEl = cardEl.querySelector(".plot-img");
    if (imgEl) {
      imgEl.src = nextUrl;
      imgEl.alt = nextAlt;
    }
    var plotLinkEl = cardEl.querySelector(".plot-link");
    if (plotLinkEl) {
      plotLinkEl.href = nextUrl;
    }
    var viewPlotEl = cardEl.querySelector(".view-plot-link");
    if (viewPlotEl) {
      viewPlotEl.href = nextUrl;
      viewPlotEl.textContent = (nextView === "corner") ? "View Active Plot (Corner)" : "View Plot";
    }
    return nextView;
  }

  var fitsCatalogData = null;
  var activeFitsInspection = null;
  var activeFitsMetaItem = null;
  var activeFitsTab = "plot";
  var fitsZoomRange = { xMin: null, xMax: null };
  var fitsDragState = { active: false, startPx: 0, curPx: 0, width: 0 };
  var fitsPlotBounds = { padL: 48, padR: 12, xLo: 0, xHi: 1, plotW: 280 };

  function findFitsItemByRelPath(relPath) {
    if (!fitsCatalogData || !fitsCatalogData.items) {
      return null;
    }
    for (var i = 0; i < fitsCatalogData.items.length; i++) {
      if (fitsCatalogData.items[i].rel_path === relPath) {
        return fitsCatalogData.items[i];
      }
    }
    return null;
  }

  function populateFitsFileSelect() {
    var catEl = document.getElementById("fits-category-select");
    var fileEl = document.getElementById("fits-file-select");
    var totalEl = document.getElementById("fits-total-count");
    if (!fileEl) {
      return;
    }
    var items = (fitsCatalogData && fitsCatalogData.items) ? fitsCatalogData.items : [];
    if (totalEl) {
      totalEl.textContent = String(items.length);
    }
    var catFilter = catEl ? String(catEl.value || "all").toLowerCase() : "all";
    var filtered = [];
    for (var i = 0; i < items.length; i++) {
      if (catFilter === "all" || items[i].category === catFilter) {
        filtered.push(items[i]);
      }
    }
    var prevVal = fileEl.value;
    fileEl.innerHTML = "";
    if (filtered.length === 0) {
      var optEmpty = document.createElement("option");
      optEmpty.value = "";
      optEmpty.textContent = "No saved FITS files";
      fileEl.appendChild(optEmpty);
      activeFitsInspection = null;
      activeFitsMetaItem = null;
      renderFitsInspectorViews();
      return;
    }
    var matchedPrev = false;
    for (var j = 0; j < filtered.length; j++) {
      var it = filtered[j];
      var opt = document.createElement("option");
      opt.value = it.rel_path;
      opt.textContent = "[" + it.category + "] " + it.filename + " (" + it.size_kb + " KB)";
      fileEl.appendChild(opt);
      if (it.rel_path === prevVal) {
        matchedPrev = true;
      }
    }
    fileEl.value = matchedPrev ? prevVal : filtered[0].rel_path;
    inspectFitsFile(fileEl.value);
  }

  function loadFitsList() {
    if (typeof fetch !== "function") {
      return Promise.resolve();
    }
    return fetch("/api/fits/list")
      .then(function(r) { return r.json(); })
      .then(function(data) {
        fitsCatalogData = data || { items: [] };
        populateFitsFileSelect();
      })
      .catch(function() {});
  }

  function inspectFitsFile(relPath) {
    var dlEl = document.getElementById("fits-download-link");
    var stEl = document.getElementById("fits-status-text");
    if (!relPath) {
      activeFitsInspection = null;
      activeFitsMetaItem = null;
      if (dlEl) { dlEl.style.display = "none"; }
      renderFitsInspectorViews();
      return Promise.resolve();
    }
    activeFitsMetaItem = findFitsItemByRelPath(relPath);
    if (stEl) {
      stEl.textContent = "Loading " + relPath + "...";
    }
    return fetch("/api/fits/inspect?path=" + encodeURIComponent(relPath))
      .then(function(r) {
        if (!r.ok) {
          throw new Error("HTTP " + r.status);
        }
        return r.json();
      })
      .then(function(data) {
        activeFitsInspection = data;
        fitsZoomRange = { xMin: null, xMax: null };
        if (dlEl) {
          var dlUrl = buildExportAssetUrl(data.download_path || ("permanent/" + relPath));
          if (dlUrl) {
            dlEl.href = dlUrl;
            dlEl.style.display = "inline-flex";
          } else {
            dlEl.style.display = "none";
          }
        }
        if (stEl) {
          var nPts = (data.series && data.series.time) ? data.series.time.length : 0;
          stEl.textContent = data.filename + " | Rows: " + data.row_count + " (Plotted: " + nPts + ")";
        }
        renderFitsInspectorViews();
      })
      .catch(function() {
        if (stEl) {
          stEl.textContent = "Failed to inspect FITS file.";
        }
      });
  }

  function setFitsInspectorTab(tabKey, btnEl) {
    activeFitsTab = tabKey || "plot";
    var btns = document.querySelectorAll("#fits-view-tabs .tab-btn");
    for (var i = 0; i < btns.length; i++) {
      btns[i].classList.remove("active");
    }
    if (btnEl) {
      btnEl.classList.add("active");
    }
    var panes = {
      plot: document.getElementById("fits-plot-pane"),
      images: document.getElementById("fits-images-pane"),
      headers: document.getElementById("fits-headers-pane"),
      table: document.getElementById("fits-table-pane")
    };
    for (var k in panes) {
      if (panes[k]) {
        panes[k].style.display = (k === activeFitsTab) ? "" : "none";
      }
    }
    if (activeFitsTab === "plot") {
      drawFitsPlotCanvas();
    }
  }

  function resetFitsZoom() {
    fitsZoomRange = { xMin: null, xMax: null };
    drawFitsPlotCanvas();
  }

  function drawFitsPlotCanvas() {
    var canvas = document.getElementById("fits-canvas");
    if (!canvas || typeof canvas.getContext !== "function") {
      return;
    }
    var ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }
    var dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? window.devicePixelRatio : 1;
    var cssW = Math.max(260, canvas.clientWidth || 340);
    var cssH = Math.max(180, canvas.clientHeight || 240);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#010409";
    ctx.fillRect(0, 0, cssW, cssH);

    var ser = (activeFitsInspection && activeFitsInspection.series) ? activeFitsInspection.series : null;
    var times = (ser && ser.time) ? ser.time : [];
    var fluxes = (ser && ser.flux) ? ser.flux : [];
    var errs = (ser && ser.err) ? ser.err : [];
    var models = (ser && ser.model) ? ser.model : [];

    var pts = [];
    for (var i = 0; i < times.length && i < fluxes.length; i++) {
      var tx = times[i];
      var fy = fluxes[i];
      if (tx === null || fy === null || isNaN(tx) || isNaN(fy)) {
        continue;
      }
      var ey = (i < errs.length && errs[i] !== null && !isNaN(errs[i])) ? Number(errs[i]) : 0.0;
      var my = (i < models.length && models[i] !== null && !isNaN(models[i])) ? Number(models[i]) : null;
      pts.push({ x: Number(tx), y: Number(fy), e: ey, m: my });
    }

    if (pts.length === 0) {
      ctx.fillStyle = "#8b949e";
      ctx.font = "12px sans-serif";
      ctx.fillText("No photometric series in FITS file.", 16, cssH / 2);
      return;
    }

    var fullXLo = pts[0].x;
    var fullXHi = pts[0].x;
    for (var k = 1; k < pts.length; k++) {
      if (pts[k].x < fullXLo) { fullXLo = pts[k].x; }
      if (pts[k].x > fullXHi) { fullXHi = pts[k].x; }
    }
    var xLo = (fitsZoomRange.xMin !== null) ? fitsZoomRange.xMin : fullXLo;
    var xHi = (fitsZoomRange.xMax !== null) ? fitsZoomRange.xMax : fullXHi;
    if (xHi <= xLo) {
      xLo = fullXLo;
      xHi = fullXHi + 1e-6;
    }

    var visPts = [];
    for (var v = 0; v < pts.length; v++) {
      if (pts[v].x >= xLo && pts[v].x <= xHi) {
        visPts.push(pts[v]);
      }
    }
    if (visPts.length === 0) {
      visPts = pts;
      xLo = fullXLo;
      xHi = fullXHi;
    }

    var yLo = visPts[0].y;
    var yHi = visPts[0].y;
    for (var u = 0; u < visPts.length; u++) {
      if (visPts[u].y < yLo) { yLo = visPts[u].y; }
      if (visPts[u].y > yHi) { yHi = visPts[u].y; }
      if (visPts[u].m !== null) {
        if (visPts[u].m < yLo) { yLo = visPts[u].m; }
        if (visPts[u].m > yHi) { yHi = visPts[u].m; }
      }
    }
    var yPad = Math.max(0.005, 0.12 * (yHi - yLo));
    yLo -= yPad;
    yHi += yPad;

    var padL = 48;
    var padR = 12;
    var padT = 16;
    var padB = 30;
    var plotW = Math.max(40, cssW - padL - padR);
    var plotH = Math.max(40, cssH - padT - padB);
    fitsPlotBounds = { padL: padL, padR: padR, xLo: xLo, xHi: xHi, plotW: plotW };

    function mapX(xv) {
      return padL + ((xv - xLo) / (xHi - xLo)) * plotW;
    }
    function mapY(yv) {
      return padT + (1.0 - ((yv - yLo) / (yHi - yLo))) * plotH;
    }

    ctx.strokeStyle = "#21262d";
    ctx.lineWidth = 1;
    for (var g = 0; g <= 4; g++) {
      var gy = padT + (g / 4.0) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
      var yValTick = yHi - (g / 4.0) * (yHi - yLo);
      ctx.fillStyle = "#8b949e";
      ctx.font = "10px monospace";
      ctx.fillText(yValTick.toFixed(3), 4, gy + 3);
    }

    ctx.strokeStyle = "#30363d";
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Error bars and points
    ctx.strokeStyle = "#484f58";
    ctx.lineWidth = 1;
    for (var p = 0; p < visPts.length; p++) {
      var px = mapX(visPts[p].x);
      var py = mapY(visPts[p].y);
      if (visPts[p].e > 0) {
        var py1 = mapY(visPts[p].y - visPts[p].e);
        var py2 = mapY(visPts[p].y + visPts[p].e);
        ctx.beginPath();
        ctx.moveTo(px, Math.min(padT + plotH, Math.max(padT, py1)));
        ctx.lineTo(px, Math.min(padT + plotH, Math.max(padT, py2)));
        ctx.stroke();
      }
      ctx.fillStyle = "#c9d1d9";
      ctx.beginPath();
      ctx.arc(px, py, 2.0, 0, 2 * Math.PI);
      ctx.fill();
    }

    // Model curve overlay
    var startedModel = false;
    ctx.strokeStyle = "#39c5cf";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (var m = 0; m < visPts.length; m++) {
      if (visPts[m].m === null) {
        startedModel = false;
        continue;
      }
      var mx = mapX(visPts[m].x);
      var myPos = mapY(visPts[m].m);
      if (!startedModel) {
        ctx.moveTo(mx, myPos);
        startedModel = true;
      } else {
        ctx.lineTo(mx, myPos);
      }
    }
    ctx.stroke();

    // Axis captions
    ctx.fillStyle = "#8b949e";
    ctx.font = "10px monospace";
    ctx.fillText(xLo.toFixed(2), padL, cssH - 8);
    ctx.fillText(xHi.toFixed(2), padL + plotW - 44, cssH - 8);
    var axisLbl = (ser.time_col || "Time") + " | " + (ser.flux_col || "Flux");
    ctx.fillStyle = "#58a6ff";
    ctx.fillText(axisLbl + " (drag to zoom)", padL + 4, padT + 11);

    if (fitsDragState.active) {
      var dLeft = Math.max(padL, Math.min(fitsDragState.startPx, fitsDragState.curPx));
      var dRight = Math.min(padL + plotW, Math.max(fitsDragState.startPx, fitsDragState.curPx));
      ctx.fillStyle = "rgba(88, 166, 255, 0.22)";
      ctx.fillRect(dLeft, padT, Math.max(2, dRight - dLeft), plotH);
    }
  }

  function renderFitsInspectorViews() {
    var imgPane = document.getElementById("fits-images-pane");
    var hdrPane = document.getElementById("fits-headers-pane");
    var tblPane = document.getElementById("fits-table-pane");

    if (imgPane) {
      var imgRel = activeFitsMetaItem ? activeFitsMetaItem.image_path : "";
      var corRel = activeFitsMetaItem ? activeFitsMetaItem.corner_path : "";
      var imgUrl = imgRel ? buildExportAssetUrl(imgRel) : "";
      var corUrl = corRel ? buildExportAssetUrl(corRel) : "";
      if (!imgUrl && !corUrl) {
        imgPane.innerHTML = "<p class='subtitle'>No saved PNG or corner plot found for this FITS file.</p>";
      } else {
        var imgOut = "";
        if (imgUrl) {
          imgOut += "<p class='log-title'>Saved Diagnostic PNG</p>";
          imgOut += "<a class='plot-link' href='" + escapeCardHtml(imgUrl) + "' target='_blank'><img class='plot-img' src='" + escapeCardHtml(imgUrl) + "' alt='Saved Diagnostic Plot'></a>";
        }
        if (corUrl) {
          imgOut += "<p class='log-title'>Posterior Corner Plot</p>";
          imgOut += "<a class='plot-link' href='" + escapeCardHtml(corUrl) + "' target='_blank'><img class='plot-img' src='" + escapeCardHtml(corUrl) + "' alt='Saved Corner Plot'></a>";
        }
        imgPane.innerHTML = imgOut;
      }
    }

    if (hdrPane) {
      if (!activeFitsInspection || !activeFitsInspection.headers) {
        hdrPane.innerHTML = "<p class='subtitle'>No FITS headers loaded.</p>";
      } else {
        var hdrHtml = "<div class='fits-headers-grid'>";
        var groups = [
          { title: "Primary", map: activeFitsInspection.headers.primary || {} },
          { title: "Table", map: activeFitsInspection.headers.table || {} }
        ];
        for (var g = 0; g < groups.length; g++) {
          var grp = groups[g];
          for (var key in grp.map) {
            if (!Object.prototype.hasOwnProperty.call(grp.map, key)) {
              continue;
            }
            hdrHtml += "<div class='metric-item'><span class='metric-label'>" + escapeCardHtml(grp.title + ": " + key) + "</span><span class='metric-val'>" + escapeCardHtml(grp.map[key]) + "</span></div>";
          }
        }
        hdrHtml += "</div>";
        hdrPane.innerHTML = hdrHtml;
      }
    }

    if (tblPane) {
      if (!activeFitsInspection || !activeFitsInspection.columns || activeFitsInspection.columns.length === 0) {
        tblPane.innerHTML = "<p class='subtitle'>No table rows loaded.</p>";
      } else {
        var cols = activeFitsInspection.columns;
        var rows = activeFitsInspection.preview_rows || [];
        var tHtml = "<div class='fits-table-wrap'><table class='fits-table'><thead><tr>";
        for (var c = 0; c < cols.length; c++) {
          tHtml += "<th>" + escapeCardHtml(cols[c]) + "</th>";
        }
        tHtml += "</tr></thead><tbody>";
        for (var r = 0; r < rows.length; r++) {
          tHtml += "<tr>";
          for (var c2 = 0; c2 < cols.length; c2++) {
            var val = rows[r][c2];
            var cellTxt = (typeof val === "number") ? Number(val).toPrecision(6) : String(val === null || val === undefined ? "" : val);
            tHtml += "<td>" + escapeCardHtml(cellTxt) + "</td>";
          }
          tHtml += "</tr>";
        }
        tHtml += "</tbody></table></div>";
        tblPane.innerHTML = tHtml;
      }
    }

    drawFitsPlotCanvas();
  }

  function attachFitsInspectorListeners() {
    var catEl = document.getElementById("fits-category-select");
    var fileEl = document.getElementById("fits-file-select");
    var canvas = document.getElementById("fits-canvas");
    if (catEl && typeof catEl.addEventListener === "function") {
      catEl.addEventListener("change", populateFitsFileSelect);
    }
    if (fileEl && typeof fileEl.addEventListener === "function") {
      fileEl.addEventListener("change", function() {
        inspectFitsFile(fileEl.value);
      });
    }
    if (canvas && typeof canvas.addEventListener === "function") {
      function clientXToCanvasX(clientX) {
        var rect = (typeof canvas.getBoundingClientRect === "function") ? canvas.getBoundingClientRect() : { left: 0 };
        return clientX - rect.left;
      }
      function startDrag(clientX) {
        fitsDragState.active = true;
        fitsDragState.startPx = clientXToCanvasX(clientX);
        fitsDragState.curPx = fitsDragState.startPx;
        drawFitsPlotCanvas();
      }
      function moveDrag(clientX) {
        if (!fitsDragState.active) { return; }
        fitsDragState.curPx = clientXToCanvasX(clientX);
        drawFitsPlotCanvas();
      }
      function endDrag() {
        if (!fitsDragState.active) { return; }
        fitsDragState.active = false;
        var dx = Math.abs(fitsDragState.curPx - fitsDragState.startPx);
        if (dx >= 12 && fitsPlotBounds.plotW > 0) {
          var pxLo = Math.max(fitsPlotBounds.padL, Math.min(fitsDragState.startPx, fitsDragState.curPx));
          var pxHi = Math.min(fitsPlotBounds.padL + fitsPlotBounds.plotW, Math.max(fitsDragState.startPx, fitsDragState.curPx));
          if (pxHi > pxLo + 4) {
            var span = fitsPlotBounds.xHi - fitsPlotBounds.xLo;
            var newMin = fitsPlotBounds.xLo + ((pxLo - fitsPlotBounds.padL) / fitsPlotBounds.plotW) * span;
            var newMax = fitsPlotBounds.xLo + ((pxHi - fitsPlotBounds.padL) / fitsPlotBounds.plotW) * span;
            fitsZoomRange = { xMin: newMin, xMax: newMax };
          }
        }
        drawFitsPlotCanvas();
      }
      canvas.addEventListener("mousedown", function(e) { startDrag(e.clientX); });
      canvas.addEventListener("mousemove", function(e) { moveDrag(e.clientX); });
      canvas.addEventListener("mouseup", function() { endDrag(); });
      canvas.addEventListener("touchstart", function(e) {
        if (e.touches && e.touches.length > 0) {
          e.preventDefault();
          startDrag(e.touches[0].clientX);
        }
      });
      canvas.addEventListener("touchmove", function(e) {
        if (e.touches && e.touches.length > 0) {
          e.preventDefault();
          moveDrag(e.touches[0].clientX);
        }
      });
      canvas.addEventListener("touchend", function() { endDrag(); });
      canvas.addEventListener("dblclick", resetFitsZoom);
    }
  }

  var SCAN_MODE_META = {
    roman_mast: {
      title: "Roman WFI Microlensing",
      sub: "Roman WFI \u2022 MAST Microlensing",
      pillText: "LIVE",
      pillClass: "mode-pill mode-pill-live"
    },
    roman_transit: {
      title: "Roman WFI Transits",
      sub: "Roman WFI \u2022 MAST Transits",
      pillText: "LIVE",
      pillClass: "mode-pill mode-pill-live"
    },
    ogle: {
      title: "OGLE Bulge Microlensing",
      sub: "OGLE EWS \u2022 Bulge Microlensing",
      pillText: "LIVE",
      pillClass: "mode-pill mode-pill-live"
    },
    sibling: {
      title: "TESS TOI Sibling Hunter",
      sub: "TESS TOIs \u2022 Sibling Hunter",
      pillText: "LIVE",
      pillClass: "mode-pill mode-pill-live"
    },
    sector: {
      title: "TESS Sector Manifest",
      sub: "TESS Sectors \u2022 Manifest Slicer",
      pillText: "LIVE",
      pillClass: "mode-pill mode-pill-live"
    },
    faint: {
      title: "TESS Faint HLSP",
      sub: "QLP / TGLC \u2022 1D Light Curves",
      pillText: "LIVE",
      pillClass: "mode-pill mode-pill-live"
    },
    microlensing: {
      title: "Roman VBBL Benchmark",
      sub: "Local Synthetic \u2022 VBBL Lensing",
      pillText: "OFFLINE",
      pillClass: "mode-pill mode-pill-offline"
    },
    candidates: {
      title: "Saved Candidates Archive",
      sub: "Local Re-Vet \u2022 Permanent Exports",
      pillText: "OFFLINE",
      pillClass: "mode-pill mode-pill-offline"
    }
  };

  function getScanModeOptionNodes() {
    var sheetEl = document.getElementById("scan-mode-sheet");
    if (sheetEl && typeof sheetEl.querySelectorAll === "function") {
      return sheetEl.querySelectorAll(".mode-option");
    }
    if (typeof document.querySelectorAll === "function") {
      return document.querySelectorAll(".mode-option");
    }
    return [];
  }

  function setElClassActive(el, className, active) {
    if (!el) {
      return;
    }
    if (el.classList && typeof el.classList.add === "function" && typeof el.classList.remove === "function") {
      if (active) {
        el.classList.add(className);
      } else {
        el.classList.remove(className);
      }
      return;
    }
    var cur = String(el.className || "").trim();
    var parts = cur ? cur.split(/\s+/) : [];
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      if (parts[i] && parts[i] !== className) {
        out.push(parts[i]);
      }
    }
    if (active) {
      out.push(className);
    }
    el.className = out.join(" ");
  }

  function syncScanModePickerUI() {
    var modeEl = document.getElementById("scan-mode");
    var rawVal = modeEl ? String(modeEl.value || "").trim() : "roman_mast";
    if (!rawVal || !Object.prototype.hasOwnProperty.call(SCAN_MODE_META, rawVal)) {
      rawVal = "roman_mast";
    }
    var meta = SCAN_MODE_META[rawVal];
    var titleEl = document.getElementById("scan-mode-trigger-title");
    var subEl = document.getElementById("scan-mode-trigger-sub");
    var pillEl = document.getElementById("scan-mode-trigger-pill");
    if (titleEl) {
      titleEl.textContent = meta.title;
    }
    if (subEl) {
      subEl.textContent = meta.sub;
    }
    if (pillEl) {
      pillEl.textContent = meta.pillText;
      pillEl.className = meta.pillClass;
    }

    var opts = getScanModeOptionNodes();
    for (var i = 0; i < opts.length; i++) {
      var optEl = opts[i];
      if (!optEl) {
        continue;
      }
      var optVal = "";
      if (typeof optEl.getAttribute === "function") {
        optVal = String(optEl.getAttribute("data-mode-value") || "").trim();
      } else if (optEl.dataset && optEl.dataset.modeValue) {
        optVal = String(optEl.dataset.modeValue).trim();
      }
      var isActive = (optVal === rawVal);
      setElClassActive(optEl, "is-active", isActive);
      if (typeof optEl.setAttribute === "function") {
        optEl.setAttribute("aria-selected", isActive ? "true" : "false");
      }
    }
  }

  function isScanModeSheetOpen() {
    var sheetEl = document.getElementById("scan-mode-sheet");
    if (!sheetEl) {
      return false;
    }
    if (sheetEl.hidden === false && sheetEl.style && sheetEl.style.display !== "none") {
      return true;
    }
    if (sheetEl.classList && typeof sheetEl.classList.contains === "function") {
      return sheetEl.classList.contains("is-open");
    }
    return String(sheetEl.className || "").indexOf("is-open") >= 0;
  }

  function openScanModeSheet() {
    var sheetEl = document.getElementById("scan-mode-sheet");
    var triggerEl = document.getElementById("scan-mode-trigger");
    if (!sheetEl) {
      return;
    }
    syncScanModePickerUI();
    sheetEl.hidden = false;
    if (typeof sheetEl.removeAttribute === "function") {
      sheetEl.removeAttribute("hidden");
    }
    if (sheetEl.style) {
      sheetEl.style.display = "block";
    }
    setElClassActive(sheetEl, "is-open", true);
    if (triggerEl && typeof triggerEl.setAttribute === "function") {
      triggerEl.setAttribute("aria-expanded", "true");
    }
    var opts = getScanModeOptionNodes();
    var modeEl = document.getElementById("scan-mode");
    var activeVal = modeEl ? String(modeEl.value || "") : "";
    for (var i = 0; i < opts.length; i++) {
      var o = opts[i];
      if (!o || typeof o.getAttribute !== "function") {
        continue;
      }
      if (String(o.getAttribute("data-mode-value") || "") === activeVal) {
        if (typeof o.focus === "function") {
          try {
            o.focus({ preventScroll: true });
          } catch (err) {
            try {
              o.focus();
            } catch (err2) {}
          }
        }
        break;
      }
    }
  }

  function closeScanModeSheet(restoreFocus) {
    var sheetEl = document.getElementById("scan-mode-sheet");
    var triggerEl = document.getElementById("scan-mode-trigger");
    if (sheetEl) {
      setElClassActive(sheetEl, "is-open", false);
      sheetEl.hidden = true;
      if (typeof sheetEl.setAttribute === "function") {
        sheetEl.setAttribute("hidden", "");
      }
      if (sheetEl.style) {
        sheetEl.style.display = "none";
      }
    }
    if (triggerEl && typeof triggerEl.setAttribute === "function") {
      triggerEl.setAttribute("aria-expanded", "false");
    }
    if (restoreFocus && triggerEl && typeof triggerEl.focus === "function") {
      try {
        triggerEl.focus({ preventScroll: true });
      } catch (err) {
        try {
          triggerEl.focus();
        } catch (err2) {}
      }
    }
  }

  function dispatchModeChangeEvent(modeEl) {
    if (!modeEl) {
      return;
    }
    if (typeof modeEl.dispatchEvent === "function") {
      var ev = null;
      if (typeof Event === "function") {
        try {
          ev = new Event("change", { bubbles: true });
        } catch (err) {
          ev = null;
        }
      }
      if (!ev && document && typeof document.createEvent === "function") {
        try {
          ev = document.createEvent("Event");
          ev.initEvent("change", true, false);
        } catch (err) {
          ev = null;
        }
      }
      if (ev) {
        modeEl.dispatchEvent(ev);
        return;
      }
    }
    if (typeof modeEl.trigger === "function") {
      modeEl.trigger("change");
    }
  }

  function selectScanModeFromPicker(modeVal) {
    var modeEl = document.getElementById("scan-mode");
    var cleanVal = String(modeVal || "").trim();
    if (!cleanVal || !Object.prototype.hasOwnProperty.call(SCAN_MODE_META, cleanVal)) {
      return;
    }
    if (modeEl) {
      modeEl.value = cleanVal;
      dispatchModeChangeEvent(modeEl);
    }
    syncScanModePickerUI();
    closeScanModeSheet(true);
  }

  function attachScanModeValueObserver(modeEl) {
    if (!modeEl || modeEl._xworldsValueObserved) {
      return;
    }
    try {
      var ownDesc = Object.getOwnPropertyDescriptor(modeEl, "value");
      var proto = (typeof Object.getPrototypeOf === "function") ? Object.getPrototypeOf(modeEl) : null;
      var protoDesc = null;
      while (proto && !protoDesc) {
        protoDesc = Object.getOwnPropertyDescriptor(proto, "value");
        proto = (typeof Object.getPrototypeOf === "function") ? Object.getPrototypeOf(proto) : null;
      }
      var targetDesc = (ownDesc && (ownDesc.get || ownDesc.set)) ? ownDesc : protoDesc;
      if (targetDesc && typeof targetDesc.get === "function" && typeof targetDesc.set === "function" && targetDesc.configurable !== false) {
        Object.defineProperty(modeEl, "value", {
          configurable: true,
          enumerable: true,
          get: function() {
            return targetDesc.get.call(this);
          },
          set: function(nextVal) {
            targetDesc.set.call(this, nextVal);
            syncScanModePickerUI();
          }
        });
        modeEl._xworldsValueObserved = true;
      } else if (ownDesc && Object.prototype.hasOwnProperty.call(ownDesc, "value") && ownDesc.configurable !== false) {
        var backingVal = ownDesc.value;
        Object.defineProperty(modeEl, "value", {
          configurable: true,
          enumerable: true,
          get: function() {
            return backingVal;
          },
          set: function(nextVal) {
            backingVal = nextVal;
            syncScanModePickerUI();
          }
        });
        modeEl._xworldsValueObserved = true;
      }
    } catch (err) {}
  }

  function initScanModePicker() {
    var modeEl = document.getElementById("scan-mode");
    var triggerEl = document.getElementById("scan-mode-trigger");
    var sheetEl = document.getElementById("scan-mode-sheet");
    var backdropEl = document.getElementById("scan-mode-backdrop");
    var closeBtn = document.getElementById("scan-mode-close");
    var labelEl = document.getElementById("scan-mode-label");

    if (!modeEl || !triggerEl || !sheetEl) {
      return;
    }

    setElClassActive(modeEl, "sr-only-select", true);
    modeEl.tabIndex = -1;
    if (typeof modeEl.setAttribute === "function") {
      modeEl.setAttribute("aria-hidden", "true");
    }

    if (labelEl && typeof labelEl.addEventListener === "function") {
      labelEl.addEventListener("click", function(ev) {
        if (ev && typeof ev.preventDefault === "function") {
          ev.preventDefault();
        }
        openScanModeSheet();
      });
    }

    if (typeof triggerEl.addEventListener === "function") {
      triggerEl.addEventListener("click", function() {
        if (isScanModeSheetOpen()) {
          closeScanModeSheet(false);
        } else {
          openScanModeSheet();
        }
      });
    }

    if (closeBtn && typeof closeBtn.addEventListener === "function") {
      closeBtn.addEventListener("click", function() {
        closeScanModeSheet(true);
      });
    }

    if (backdropEl && typeof backdropEl.addEventListener === "function") {
      backdropEl.addEventListener("click", function() {
        closeScanModeSheet(true);
      });
    }

    var opts = getScanModeOptionNodes();
    for (var i = 0; i < opts.length; i++) {
      (function(optEl) {
        if (!optEl || typeof optEl.addEventListener !== "function") {
          return;
        }
        optEl.addEventListener("click", function() {
          var val = "";
          if (typeof optEl.getAttribute === "function") {
            val = String(optEl.getAttribute("data-mode-value") || "").trim();
          }
          selectScanModeFromPicker(val);
        });
      })(opts[i]);
    }

    if (typeof modeEl.addEventListener === "function") {
      modeEl.addEventListener("change", syncScanModePickerUI);
    }

    if (document && typeof document.addEventListener === "function") {
      document.addEventListener("keydown", function(ev) {
        if (ev && (ev.key === "Escape" || ev.key === "Esc") && isScanModeSheetOpen()) {
          if (typeof ev.preventDefault === "function") {
            ev.preventDefault();
          }
          closeScanModeSheet(true);
        }
      });
      document.addEventListener("click", function(ev) {
        if (!isScanModeSheetOpen()) {
          return;
        }
        var target = ev ? ev.target : null;
        if (!target) {
          return;
        }
        var fieldEl = document.getElementById("scan-mode-field");
        if (fieldEl && typeof fieldEl.contains === "function") {
          if (!fieldEl.contains(target)) {
            closeScanModeSheet(false);
          }
          return;
        }
        var inside = (target === triggerEl || target === labelEl || target === sheetEl);
        if (!inside && sheetEl && typeof sheetEl.contains === "function" && sheetEl.contains(target)) {
          inside = true;
        }
        if (!inside) {
          closeScanModeSheet(false);
        }
      });
    }

    attachScanModeValueObserver(modeEl);
    syncScanModePickerUI();
  }

  window.fetchStatus = fetchStatus;
  window.fetchLog = fetchLog;
  window.fetchCandidates = fetchCandidates;
  window.syncScanModePickerUI = syncScanModePickerUI;
  window.openScanModeSheet = openScanModeSheet;
  window.closeScanModeSheet = closeScanModeSheet;
  window.selectScanModeFromPicker = selectScanModeFromPicker;
  window.hasValidExportImagePath = hasValidExportImagePath;
  window.hasValidExportFitsPath = hasValidExportFitsPath;
  window.buildExportAssetUrl = buildExportAssetUrl;
  window.buildScanPayload = buildScanPayload;
  window.startScanWithPayload = startScanWithPayload;
  window.toggleCardPlotView = toggleCardPlotView;
  window.classifyCandidateCardKind = classifyCandidateCardKind;
  window.isSimulatedCandidateRecord = isSimulatedCandidateRecord;
  window.isRomanMastCandidateRecord = isRomanMastCandidateRecord;
  window.buildCandidateCardHtml = buildCandidateCardHtml;
  window.loadFitsList = loadFitsList;
  window.inspectFitsFile = inspectFitsFile;
  window.setFitsInspectorTab = setFitsInspectorTab;
  window.resetFitsZoom = resetFitsZoom;

  restoreScanFormFromStorage();
  initScanModePicker();
  attachFormPersistenceListeners();
  attachCopyLogListener();
  attachFitsInspectorListeners();
  if (document.getElementById("fits-file-select")) {
    loadFitsList();
  }
  if (typeof loadCatalogOptions === "function") {
    loadCatalogOptions(false);
  }
  runPollCycle();
  restartPolling();
})();
