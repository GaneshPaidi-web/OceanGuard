/**
 * app.js — Drowning Detection System Frontend
 * Drag-and-drop upload, progress tracking, alert sounds,
 * real-time alert toasts, and stream dashboard logic.
 */

'use strict';

// ============================================================
// DRAG-AND-DROP UPLOAD
// ============================================================

(function initUpload() {
  const forms = document.querySelectorAll('form.upload-form');
  if (!forms.length) return;

  forms.forEach(setupUploadForm);

  function setupUploadForm(form) {
    const zone          = form.querySelector('[data-upload-zone]');
    const fileInput     = form.querySelector('input[type="file"]');
    const banner        = form.querySelector('[data-file-banner]');
    const bannerName    = form.querySelector('[data-selected-file-name]');
    const submitBtn     = form.querySelector('[data-submit-btn]');
    const progress      = form.querySelector('[data-progress]');
    const progressFill  = form.querySelector('[data-progress-fill]');
    const progressText  = form.querySelector('[data-progress-text]');
    const progressPct   = form.querySelector('[data-progress-pct]');
    const role          = form.dataset.cameraRole || 'shore';

    if (!zone || !fileInput || !submitBtn) return;

    // A file must be selected before either upload card is submitted.
    submitBtn.disabled = true;

    // ---- Drag events ----
    ['dragenter', 'dragover'].forEach(evt =>
      zone.addEventListener(evt, e => {
        e.preventDefault();
        e.stopPropagation();
        zone.classList.add('drag-over');
      })
    );

    ['dragleave', 'drop'].forEach(evt =>
      zone.addEventListener(evt, e => {
        e.preventDefault();
        e.stopPropagation();
        zone.classList.remove('drag-over');
      })
    );

    zone.addEventListener('drop', e => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        showFileBanner(files[0]);
      }
    });

    // Keyboard access for the clickable drop zone.
    zone.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInput.click();
      }
    });

    // ---- File input change ----
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length > 0) {
        showFileBanner(fileInput.files[0]);
      } else {
        if (banner) banner.classList.remove('visible');
        submitBtn.disabled = true;
      }
    });

    function showFileBanner(file) {
      if (banner) {
        banner.classList.add('visible');
        if (bannerName) {
          bannerName.textContent =
            `${file.name} (${formatBytes(file.size)})`;
        }
      }
      submitBtn.disabled = false;
    }

    // ---- Form submit with progress simulation ----
    form.addEventListener('submit', () => {
      if (!fileInput.files.length) return;
      submitBtn.disabled = true;
      submitBtn.innerHTML = '<span class="spinner"></span> Processing…';
      if (progress) {
        progress.classList.add('visible');
        progress.setAttribute('aria-valuenow', '0');
        simulateProgress(role);
      }
    });

    // Simulate progress (actual backend processing)
    function simulateProgress(cameraRole = 'shore') {
      let pct = 0;
      const stages = cameraRole === 'pole'
        ? [
            { target: 15, label: 'Uploading file…', duration: 600 },
            { target: 35, label: 'Pre-processing footage…', duration: 700 },
            { target: 65, label: 'Running high-resolution D-FINE detection…', duration: 1200 },
            { target: 85, label: 'Confirming track crossings…', duration: 700 },
            { target: 98, label: 'Encoding output video…', duration: 500 },
          ]
        : [
            { target: 15, label: 'Uploading file…',           duration: 600 },
            { target: 30, label: 'Pre-processing footage…',   duration: 800 },
            { target: 55, label: 'Running D-FINE detection…', duration: 1200 },
            { target: 75, label: 'Analysing poses…',          duration: 900 },
            { target: 90, label: 'Classifying drowning risk…', duration: 700 },
            { target: 98, label: 'Encoding output video…',    duration: 500 },
          ];

      function runStage(idx) {
        if (idx >= stages.length) return;
        const { target, label, duration } = stages[idx];
        if (progressText) progressText.textContent = label;
        const start  = pct;
        const diff   = target - start;
        const tStart = performance.now();

        function step(now) {
          const elapsed = now - tStart;
          const t       = Math.min(elapsed / duration, 1);
          pct = start + diff * easeOut(t);
          setProgress(pct);
          if (t < 1) requestAnimationFrame(step);
          else runStage(idx + 1);
        }

        requestAnimationFrame(step);
      }

      runStage(0);
    }

    function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

    function setProgress(pct) {
      if (progressFill) progressFill.style.width = pct.toFixed(1) + '%';
      if (progressPct)  progressPct.textContent   = Math.round(pct) + '%';
      if (progress)     progress.setAttribute('aria-valuenow', String(Math.round(pct)));
    }
  }

  function formatBytes(bytes) {
    if (bytes < 1024)        return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  }
})();


// ============================================================
// ALERT TOASTS
// ============================================================

function showToast(title, description, type = 'drowning') {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  const icons = { drowning: '🚨', distress: '⚠️', geofence: '🚧' };
  toast.innerHTML = `
    <div class="toast-icon">${icons[type] || '⚠️'}</div>
    <div class="toast-body">
      <div class="toast-title">${escHtml(title)}</div>
      <div class="toast-desc">${escHtml(description)}</div>
    </div>
  `;

  container.appendChild(toast);

  // Auto-dismiss after 6s
  setTimeout(() => {
    toast.style.animation = 'toast-out 0.4s ease forwards';
    toast.addEventListener('animationend', () => toast.remove());
  }, 6000);

  // Beep sound
  playAlertBeep(type);
}

function playAlertBeep(type) {
  try {
    const ctx  = new (window.AudioContext || window.webkitAudioContext)();
    const osc  = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.connect(gain);
    gain.connect(ctx.destination);

    osc.type      = 'sine';
    osc.frequency.setValueAtTime(
      type === 'drowning' ? 880 : (type === 'geofence' ? 760 : 660),
      ctx.currentTime
    );
    gain.gain.setValueAtTime(0.3, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5);

    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + 0.5);

    if (type === 'drowning') {
      // Double beep for drowning
      const osc2 = ctx.createOscillator();
      const g2   = ctx.createGain();
      osc2.connect(g2);
      g2.connect(ctx.destination);
      osc2.type = 'sine';
      osc2.frequency.setValueAtTime(1100, ctx.currentTime + 0.6);
      g2.gain.setValueAtTime(0.3, ctx.currentTime + 0.6);
      g2.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 1.0);
      osc2.start(ctx.currentTime + 0.6);
      osc2.stop(ctx.currentTime + 1.0);
    }
  } catch (_) {
    // Audio unavailable — silent fail
  }
}

function escHtml(str) {
  const d = document.createElement('div');
  d.textContent = str;
  return d.innerHTML;
}


// ============================================================
// AUTO-SHOW TOASTS FOR DETECTED ALERTS (results page)
// ============================================================

(function initResultAlerts() {
  const alertRows = document.querySelectorAll('[data-alert-row]');
  if (!alertRows.length) return;

  // Show toasts with staggered delay
  alertRows.forEach((row, idx) => {
    const risk   = row.dataset.risk   || 'UNKNOWN';
    const tid    = row.dataset.tid    || '?';
    const ts     = row.dataset.ts     || '0';
    const reason = row.dataset.reason || '';

    if (risk === 'DROWNING' || risk === 'DISTRESS') {
      setTimeout(() => {
        showToast(
          `${risk} — Track #${tid} at ${ts}s`,
          reason || 'Risk detected',
          risk.toLowerCase()
        );
      }, idx * 800 + 400);
    }
  });
})();


// ============================================================
// LIVE STREAM CONTROLS
// ============================================================

(function initStreams() {
  const panels = document.querySelectorAll('[data-stream-panel]');
  if (!panels.length) return;

  panels.forEach(panel => {
    const role = panel.dataset.streamPanel;
    const label = panel.dataset.streamLabel || role;
    const startBtn = panel.querySelector('[data-stream-start]');
    const stopBtn = panel.querySelector('[data-stream-stop]');
    const feedImg = panel.querySelector('[data-stream-feed]');
    const statusEl = panel.querySelector('[data-stream-status]');

    if (!startBtn || !stopBtn || !feedImg) return;

    let streamInterval = null;
    let lastAlertCount = 0;

    function alertCounts() {
      return document.querySelectorAll(`[data-stream-count="${role}"]`);
    }

    function alertLog() {
      return document.querySelector(`[data-stream-log="${role}"]`);
    }

    function setAlertCount(value) {
      alertCounts().forEach(el => { el.textContent = value; });
    }

    startBtn.addEventListener('click', () => {
      // The MJPEG endpoint starts the role-specific streamer on first read.
      feedImg.src = `/video_feed/${role}?t=${Date.now()}`;
      if (statusEl) statusEl.textContent = 'CONNECTING';
      startBtn.classList.add('hidden');
      stopBtn.classList.remove('hidden');
      lastAlertCount = 0;
      setAlertCount(0);

      const tbody = alertLog();
      if (tbody) {
        tbody.innerHTML = '<tr><td colspan="4" class="table-empty">Waiting for events…</td></tr>';
      }

      fetch(`/stream_control/${role}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({action: 'start', role})
      }).catch(() => {});

      if (streamInterval) clearInterval(streamInterval);
      streamInterval = setInterval(
        () => pollStreamAlerts(role, label, statusEl),
        1500
      );
      pollStreamAlerts(role, label, statusEl);
    });

    stopBtn.addEventListener('click', () => {
      feedImg.removeAttribute('src');
      if (statusEl) statusEl.textContent = 'STOPPED';
      startBtn.classList.remove('hidden');
      stopBtn.classList.add('hidden');
      if (streamInterval) clearInterval(streamInterval);
      streamInterval = null;
      fetch(`/stream_control/${role}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({action: 'stop', role})
      }).catch(() => {});
    });

    async function pollStreamAlerts(role, label, statusEl) {
      try {
        const res = await fetch(`/stream_alerts/${role}`, {cache: 'no-store'});
        const data = await res.json();
        const alerts = data.alerts || [];
        if (statusEl && data.status) statusEl.textContent = data.status;

        if (alerts.length < lastAlertCount) lastAlertCount = 0;
        if (alerts.length !== lastAlertCount) {
          const newAlerts = alerts.slice(lastAlertCount);
          newAlerts.forEach(alert => {
            if (alert.risk_level === 'DROWNING' || alert.risk_level === 'DISTRESS'
                || alert.risk_level === 'GEOFENCE') {
              const type = alert.risk_level === 'DROWNING'
                ? 'drowning'
                : (alert.risk_level === 'GEOFENCE' ? 'geofence' : 'distress');
              showToast(
                `${label} · ${alert.risk_level} — Track #${alert.track_id}`,
                alert.reasons || 'Risk detected during live stream',
                type
              );
            }
          });
          lastAlertCount = alerts.length;
          updateStreamAlertTable(role, alerts, label);
        }
      } catch (_) {
        // Network error — silent fail
      }
    }

    function updateStreamAlertTable(role, alerts, label) {
      const tbody = document.querySelector(`[data-stream-log="${role}"]`);
      document.querySelectorAll(`[data-stream-count="${role}"]`).forEach(el => {
        el.textContent = alerts.length;
      });
      if (!tbody) return;

      if (!alerts.length) {
        tbody.innerHTML = `<tr><td colspan="4" class="table-empty">No ${escHtml(label.toLowerCase())} alerts yet.</td></tr>`;
        return;
      }

      tbody.innerHTML = alerts.slice().reverse().slice(0, 20).map(a => `
        <tr>
          <td>${a.timestamp && a.timestamp.toFixed ? a.timestamp.toFixed(1) : a.timestamp}s</td>
          <td><span class="risk-badge ${escHtml(String(a.risk_level || 'unknown').toLowerCase())}">${escHtml(a.risk_level || 'UNKNOWN')}</span></td>
          <td>#${escHtml(String(a.track_id))}</td>
          <td>${escHtml(a.reasons || '')}</td>
        </tr>
      `).join('');
    }
  });
})();


// ============================================================
// RISK COLOR LEGEND TOOLTIP
// ============================================================

(function initLegend() {
  document.querySelectorAll('[data-tooltip]').forEach(el => {
    el.setAttribute('title', el.dataset.tooltip);
  });
})();


// ============================================================
// ADVANCED MAPS — MapLibre GL (vector streets, satellite, 3D)
// ============================================================

const MAP_STREETS_STYLE = 'https://tiles.openfreemap.org/styles/liberty';
const MAP_OFFLINE_STYLE = '/static/maps/offline-style.json';

const MAP_TERRAIN_SOURCE = {
  type: 'raster-dem',
  tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'],
  encoding: 'terrarium',
  tileSize: 256,
  maxzoom: 15,
  attribution: 'Terrain: Mapzen / AWS'
};

function oceanGuardSatelliteStyle() {
  return {
    version: 8,
    sources: {
      'esri-imagery': {
        type: 'raster',
        tiles: [
          'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
        ],
        tileSize: 256,
        maxzoom: 19,
        attribution: 'Imagery © Esri'
      },
      'esri-roads': {
        type: 'raster',
        tiles: [
          'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}'
        ],
        tileSize: 256,
        maxzoom: 19,
        attribution: ''
      },
      'esri-labels': {
        type: 'raster',
        tiles: [
          'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}'
        ],
        tileSize: 256,
        maxzoom: 19,
        attribution: 'Labels © Esri'
      }
    },
    layers: [
      {
        id: 'background',
        type: 'background',
        paint: { 'background-color': '#0b1b2b' }
      },
      {
        id: 'imagery',
        type: 'raster',
        source: 'esri-imagery',
        minzoom: 0,
        maxzoom: 19
      },
      {
        id: 'roads',
        type: 'raster',
        source: 'esri-roads',
        minzoom: 0,
        maxzoom: 19,
        paint: { 'raster-opacity': 0.72 }
      },
      {
        id: 'labels',
        type: 'raster',
        source: 'esri-labels',
        minzoom: 0,
        maxzoom: 19,
        paint: { 'raster-opacity': 0.9 }
      }
    ]
  };
}

function createCameraMarkerElement(label, isResult) {
  const el = document.createElement('div');
  el.className = 'map-camera-marker' + (isResult ? ' is-result' : '');
  el.innerHTML = '<span aria-hidden="true">📷</span>';
  el.title = label;
  el.setAttribute('role', 'button');
  el.setAttribute('aria-label', `${label} camera location`);
  el.style.zIndex = isResult ? '10' : '25';
  return el;
}

function createEventMarkerElement(level) {
  const el = document.createElement('div');
  const key = String(level || 'EVENT').toLowerCase();
  el.className = `map-event-marker ${key}`;
  el.innerHTML = `<span aria-hidden="true">${key === 'geofence' ? '⚑' : '!'}</span>`;
  el.title = level;
  el.setAttribute('role', 'button');
  el.setAttribute('aria-label', `${level} event`);
  el.style.zIndex = '30';
  return el;
}

function setupMapSearch(map, input, resultsEl, shell, onSelect) {
  let controller = null;
  let searchTimer = null;

  function hideResults() {
    resultsEl.hidden = true;
    resultsEl.innerHTML = '';
  }

  function showMessage(text) {
    resultsEl.innerHTML = '';
    const item = document.createElement('p');
    item.className = 'map-search-empty';
    item.textContent = text;
    resultsEl.appendChild(item);
    resultsEl.hidden = false;
  }

  function renderResults(features) {
    resultsEl.innerHTML = '';
    if (!features.length) {
      showMessage('No places found.');
      return;
    }

    features.forEach(feature => {
      const props = feature.properties || {};
      const coords = feature.geometry && feature.geometry.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) return;
      const lng = Number(coords[0]);
      const lat = Number(coords[1]);
      if (!Number.isFinite(lng) || !Number.isFinite(lat)) return;

      const parts = [props.name, props.street, props.city, props.state, props.country]
        .filter(Boolean);
      const label = parts.join(', ') ||
        `${lat.toFixed(5)}, ${lng.toFixed(5)}`;

      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'map-search-result';
      button.textContent = label;
      button.addEventListener('click', () => {
        input.value = label;
        hideResults();
        map.flyTo({
          center: [lng, lat],
          zoom: Math.max(map.getZoom(), 15),
          pitch: map.getPitch() > 0 ? Math.max(map.getPitch(), 45) : 0,
          bearing: 0,
          duration: 1300
        });
        if (typeof onSelect === 'function') {
          onSelect({lat, lng, label});
        }
      });
      resultsEl.appendChild(button);
    });
    resultsEl.hidden = false;
  }

  async function runSearch(query) {
    if (controller) controller.abort();
    controller = new AbortController();
    showMessage('Searching…');
    try {
      const url = `https://photon.komoot.io/api/?q=${encodeURIComponent(query)}&limit=5&lang=en`;
      const response = await fetch(url, {
        signal: controller.signal,
        headers: {'Accept': 'application/json'}
      });
      if (!response.ok) throw new Error('Search failed');
      const data = await response.json();
      const features = Array.isArray(data.features) ? data.features : [];
      renderResults(features);
    } catch (err) {
      if (err.name === 'AbortError') return;
      showMessage('Place search is unavailable. Check your connection.');
    }
  }

  input.addEventListener('input', () => {
    const query = input.value.trim();
    if (searchTimer) clearTimeout(searchTimer);
    if (query.length < 3) {
      if (controller) controller.abort();
      hideResults();
      return;
    }
    searchTimer = setTimeout(() => runSearch(query), 350);
  });

  input.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      hideResults();
      input.blur();
    }
  });

  document.addEventListener('click', event => {
    if (!shell || !shell.contains(event.target)) hideResults();
  });
}

function initAdvancedMap(mapEl, options = {}) {
  if (!mapEl || typeof maplibregl === 'undefined') return null;

  const shell = mapEl.closest('.camera-map-shell, .result-map-shell') ||
    mapEl.parentElement;
  const statusEl = shell ? shell.querySelector('[data-map-load-status]') : null;
  const styleButtons = shell
    ? Array.from(shell.querySelectorAll('[data-map-style]'))
    : [];
  const threeDBtn = shell ? shell.querySelector('[data-map-3d]') : null;
  const resetBtn = shell ? shell.querySelector('[data-map-reset]') : null;
  const searchInput = shell ? shell.querySelector('[data-map-search-input]') : null;
  const searchResults = shell ? shell.querySelector('[data-map-search-results]') : null;
  const offlineBadge = shell
    ? shell.querySelector('[data-map-offline-badge]')
    : null;
  let offline = !navigator.onLine;

  let statusTimer = null;
  function setMapStatus(text, isError) {
    if (!statusEl) return;
    statusEl.textContent = text || '';
    statusEl.classList.toggle('is-error', Boolean(isError));
    statusEl.classList.toggle('is-visible', Boolean(text));
    if (statusTimer) clearTimeout(statusTimer);
    if (text && !isError) {
      statusTimer = setTimeout(() => {
        statusEl.classList.remove('is-visible');
      }, 4500);
    }
  }

  let map = null;
  try {
    map = new maplibregl.Map({
      container: mapEl,
      style: offline ? MAP_OFFLINE_STYLE : MAP_STREETS_STYLE,
      center: options.center || [0, 20],
      zoom: options.zoom == null ? 2 : options.zoom,
      pitch: options.pitch || 0,
      bearing: options.bearing || 0,
      maxZoom: 19,
      maxPitch: 75,
      antialias: true,
      cooperativeGestures: true,
      attributionControl: false,
      dragRotate: true,
      touchPitch: true
    });
  } catch (err) {
    setMapStatus('Advanced map could not start in this browser.', true);
    return null;
  }

  window.setTimeout(() => map.resize(), 150);

  map.addControl(new maplibregl.NavigationControl({
    visualizePitch: true,
    showCompass: true
  }), 'top-right');
  map.addControl(new maplibregl.GeolocateControl({
    positionOptions: {enableHighAccuracy: true},
    trackUserLocation: false,
    showAccuracyCircle: true
  }), 'top-right');
  map.addControl(new maplibregl.FullscreenControl(), 'top-right');
  map.addControl(new maplibregl.ScaleControl({
    maxWidth: 90,
    unit: 'metric'
  }), 'bottom-left');
  map.addControl(new maplibregl.AttributionControl({compact: true}), 'bottom-right');

  let terrainOn = false;
  let currentStyle = offline ? 'offline' : 'streets';
  let initialStyleTimer = null;
  let fallbackTimer = null;

  function scheduleOfflineFallback(message) {
    if (offline || currentStyle === 'offline' || fallbackTimer) return;
    fallbackTimer = window.setTimeout(() => {
      fallbackTimer = null;
      if (currentStyle !== 'offline' && !map.isStyleLoaded()) {
        applyOfflineFallback(message);
      }
    }, 2500);
  }

  function setOfflineChrome(isOffline) {
    offline = isOffline;
    if (offlineBadge) offlineBadge.hidden = !isOffline;
    if (shell) shell.classList.toggle('is-offline', isOffline);
    styleButtons.forEach(button => {
      if (button.dataset.mapStyle === 'satellite') {
        button.disabled = isOffline;
      }
    });
    if (threeDBtn) threeDBtn.disabled = isOffline;
    if (searchInput) {
      searchInput.disabled = isOffline;
      searchInput.placeholder = isOffline
        ? 'Place search needs internet'
        : 'Search a place…';
    }
    if (isOffline && searchResults) {
      searchResults.hidden = true;
      searchResults.innerHTML = '';
    }
  }

  function updateStyleButtons() {
    styleButtons.forEach(button => {
      const active = currentStyle !== 'offline' &&
        button.dataset.mapStyle === currentStyle;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function ensureTerrainSource() {
    if (!map.getSource('oc-terrain-dem')) {
      map.addSource('oc-terrain-dem', MAP_TERRAIN_SOURCE);
    }
  }

  function ensureHillshade() {
    if (map.getLayer('oc-hillshade')) return;
    ensureTerrainSource();
    const layers = map.getStyle().layers || [];
    const beforeLayer = layers.find(layer => layer.type === 'symbol') ||
      layers.find(layer => layer.id === 'labels');
    const hillshade = {
      id: 'oc-hillshade',
      type: 'hillshade',
      source: 'oc-terrain-dem',
      paint: {
        'hillshade-exaggeration': 0.28,
        'hillshade-shadow-color': 'rgba(15, 39, 64, 0.34)',
        'hillshade-highlight-color': 'rgba(255, 255, 255, 0.16)',
        'hillshade-accent-color': 'rgba(56, 189, 248, 0.16)'
      }
    };
    if (beforeLayer) map.addLayer(hillshade, beforeLayer.id);
    else map.addLayer(hillshade);
  }

  function applyTerrain(animate, force) {
    if (offline) {
      setMapStatus('3D terrain needs internet. Showing the offline map.');
      return;
    }
    if (!force && !map.isStyleLoaded()) {
      setMapStatus('Map is still loading. Try 3D again in a moment.');
      return;
    }
    try {
      if (terrainOn) {
        ensureTerrainSource();
        ensureHillshade();
        map.setTerrain({source: 'oc-terrain-dem', exaggeration: 1.22});
        if (animate) map.easeTo({pitch: 55, duration: 900});
      } else {
        map.setTerrain(null);
        if (map.getLayer('oc-hillshade')) map.removeLayer('oc-hillshade');
        if (animate) map.easeTo({pitch: 0, duration: 900});
      }
      if (threeDBtn) {
        threeDBtn.classList.toggle('is-active', terrainOn);
        threeDBtn.setAttribute('aria-pressed', terrainOn ? 'true' : 'false');
      }
      if (force) setMapStatus('');
    } catch (err) {
      setMapStatus('3D terrain could not start. Check your connection.', true);
    }
  }

  function applyOfflineFallback(message) {
    if (currentStyle === 'offline') return;
    terrainOn = false;
    try {
      if (map.getTerrain()) map.setTerrain(null);
      if (map.getLayer('oc-hillshade')) map.removeLayer('oc-hillshade');
    } catch (err) {}
    currentStyle = 'offline';
    updateStyleButtons();
    if (threeDBtn) {
      threeDBtn.classList.remove('is-active');
      threeDBtn.setAttribute('aria-pressed', 'false');
    }
    setOfflineChrome(true);
    try {
      map.setStyle(MAP_OFFLINE_STYLE, {diff: false});
      map.easeTo({pitch: 0, bearing: 0, duration: 450});
    } catch (err) {}
    setMapStatus(
      message ||
      'Offline map. Street, satellite, 3D and place search need internet.'
    );
  }

  function setBasemap(name) {
    if (name !== 'streets' && name !== 'satellite') return;
    if (!navigator.onLine) {
      setMapStatus('This basemap needs internet. Showing the offline map.');
      return;
    }
    if (offline) setOfflineChrome(false);
    currentStyle = name;
    updateStyleButtons();
    try {
      map.setStyle(
        name === 'satellite' ? oceanGuardSatelliteStyle() : MAP_STREETS_STYLE,
        {diff: false}
      );
    } catch (err) {
      setMapStatus('Could not switch the map style.', true);
    }
  }

  initialStyleTimer = window.setTimeout(() => {
    if (!offline && currentStyle !== 'offline' && !map.isStyleLoaded()) {
      applyOfflineFallback(
        'The online map did not load. Showing the offline map.'
      );
    }
  }, 10000);

  map.on('style.load', () => {
    if (terrainOn) applyTerrain(false, true);
  });

  map.on('load', () => {
    if (initialStyleTimer) {
      window.clearTimeout(initialStyleTimer);
      initialStyleTimer = null;
    }
    mapEl.classList.add('is-map-ready');
    if (offline || currentStyle === 'offline') {
      setMapStatus(
        'Offline map. Street, satellite, 3D and place search need internet.'
      );
    } else {
      setMapStatus('');
    }
    if (typeof options.onLoad === 'function') options.onLoad(map);
  });

  map.on('error', () => {
    if (!map.isStyleLoaded()) {
      setMapStatus(
        'Advanced map could not load. Check your network connection.',
        true
      );
      scheduleOfflineFallback(
        'The online map did not load. Showing the offline map.'
      );
    }
  });

  window.addEventListener('offline', () => {
    applyOfflineFallback('You are offline. Showing the local map.');
  });

  window.addEventListener('online', () => {
    if (!offline) {
      setMapStatus('Back online.');
      return;
    }
    setOfflineChrome(false);
    setMapStatus('Back online. Loading the street map…');
    setBasemap('streets');
  });

  styleButtons.forEach(button => {
    button.addEventListener('click', () => setBasemap(button.dataset.mapStyle));
  });

  if (threeDBtn) {
    threeDBtn.addEventListener('click', () => {
      if (!map.isStyleLoaded()) {
        setMapStatus('Map is still loading. Try 3D again in a moment.');
        return;
      }
      terrainOn = !terrainOn;
      applyTerrain(true, true);
    });
  }

  if (resetBtn && typeof options.onReset === 'function') {
    resetBtn.addEventListener('click', () => options.onReset(true));
  }

  if (searchInput && searchResults) {
    setupMapSearch(map, searchInput, searchResults, shell, options.onSearchSelect);
  }

  setOfflineChrome(offline);
  updateStyleButtons();

  setMapStatus(
    offline
      ? 'Offline map. Street, satellite, 3D and place search need internet.'
      : 'Loading interactive map…'
  );
  return {map, shell, setBasemap};
}


// ============================================================
// CAMERA LOCATION MAPS (Camera Map page)
// ============================================================

(function initCameraLocationMaps() {
  const cards = document.querySelectorAll('[data-camera-map]');
  if (!cards.length) return;

  const saved = window.OCEANGUARD_CAMERA_LOCATIONS || {};

  cards.forEach(card => {
    const role = card.dataset.cameraMap;
    const roleLabel = card.dataset.roleLabel || role;
    const mapEl = card.querySelector('[data-map]');
    const form = card.querySelector('[data-location-form]');
    const latInput = card.querySelector('[data-lat]');
    const lngInput = card.querySelector('[data-lng]');
    const headingInput = card.querySelector('[data-heading]');
    const fovInput = card.querySelector('[data-fov]');
    const labelInput = card.querySelector('[data-label]');
    const useLocationBtn = card.querySelector('[data-use-location]');
    const clearBtn = card.querySelector('[data-clear-location]');
    const statusEl = card.querySelector('[data-location-status]');

    if (!mapEl || !form || !latInput || !lngInput) return;

    const loc = saved[role] || {};
    const savedLat = Number(loc.lat);
    const savedLng = Number(loc.lng);
    const hasSaved = (
      loc.lat !== null && loc.lat !== undefined && loc.lat !== '' &&
      loc.lng !== null && loc.lng !== undefined && loc.lng !== '' &&
      Number.isFinite(savedLat) && Number.isFinite(savedLng)
    );
    const startLat = hasSaved ? savedLat : 20;
    const startLng = hasSaved ? savedLng : 0;
    const startZoom = hasSaved ? (Number(loc.zoom) || 15) : 2;

    function setStatus(text, isError) {
      if (!statusEl) return;
      statusEl.textContent = text || '';
      statusEl.classList.toggle('is-error', Boolean(isError));
    }

    let map = null;
    let marker = null;
    let markerEl = null;
    let suppressMarkerClick = false;
    let suppressMapClick = false;

    function updateInputs(lat, lng) {
      latInput.value = Number(lat).toFixed(7);
      lngInput.value = Number(lng).toFixed(7);
    }

    function cameraPopupHtml() {
      if (!marker) return `<strong>${escHtml(roleLabel)}</strong>`;
      const ll = marker.getLngLat();
      return `<strong>${escHtml(roleLabel)}</strong><br>` +
        `${ll.lat.toFixed(6)}, ${ll.lng.toFixed(6)}<br>` +
        `<span>Drag to move · save to keep this position</span>`;
    }

    function updateCameraPopup() {
      if (!marker) return;
      const popup = marker.getPopup();
      if (popup) popup.setHTML(cameraPopupHtml());
    }

    function attachMarkerDrag() {
      if (!markerEl || !marker || !map) return;
      let dragging = false;
      let moved = false;

      markerEl.addEventListener('pointerdown', event => {
        if (event.pointerType === 'mouse' && event.button !== 0) return;
        event.stopPropagation();
        dragging = true;
        moved = false;
        markerEl.classList.add('is-dragging');
        const popup = marker.getPopup();
        if (popup) popup.remove();
        map.dragPan.disable();
        try {
          markerEl.setPointerCapture(event.pointerId);
        } catch (err) {}
      });

      markerEl.addEventListener('pointermove', event => {
        if (!dragging || !marker || !map) return;
        event.preventDefault();
        moved = true;
        const rect = map.getCanvasContainer().getBoundingClientRect();
        const x = Math.max(0, Math.min(rect.width, event.clientX - rect.left));
        const y = Math.max(0, Math.min(rect.height, event.clientY - rect.top));
        const lngLat = map.unproject([x, y]);
        marker.setLngLat(lngLat);
        updateInputs(lngLat.lat, lngLat.lng);
        updateCameraPopup();
      });

      function finish(event) {
        if (!dragging) return;
        dragging = false;
        markerEl.classList.remove('is-dragging');
        map.dragPan.enable();
        if (event && typeof markerEl.hasPointerCapture === 'function' &&
            markerEl.hasPointerCapture(event.pointerId)) {
          try {
            markerEl.releasePointerCapture(event.pointerId);
          } catch (err) {}
        }
        if (moved && marker) {
          suppressMarkerClick = true;
          suppressMapClick = true;
          const lngLat = marker.getLngLat();
          updateInputs(lngLat.lat, lngLat.lng);
          setStatus('Marker moved. Save to keep this position.');
          window.setTimeout(() => {
            suppressMarkerClick = false;
            suppressMapClick = false;
          }, 400);
        }
      }

      markerEl.addEventListener('pointerup', finish);
      markerEl.addEventListener('pointercancel', finish);
      markerEl.addEventListener('lostpointercapture', finish);
      markerEl.addEventListener('click', event => {
        if (suppressMarkerClick) {
          suppressMarkerClick = false;
          event.preventDefault();
          event.stopPropagation();
        }
      });
    }

    function placeMarker(lat, lng, center, openPopup) {
      lat = Number(lat);
      lng = Number(lng);
      if (!Number.isFinite(lat) || !Number.isFinite(lng) || !map) return;

      if (!marker) {
        markerEl = createCameraMarkerElement(roleLabel, false);
        marker = new maplibregl.Marker({element: markerEl, anchor: 'center'})
          .setLngLat([lng, lat])
          .setPopup(new maplibregl.Popup({offset: 22, maxWidth: '280px'}).setHTML(''))
          .addTo(map);
        attachMarkerDrag();
      } else {
        marker.setLngLat([lng, lat]);
      }

      updateInputs(lat, lng);
      updateCameraPopup();

      if (center) {
        map.flyTo({
          center: [lng, lat],
          zoom: Math.max(map.getZoom(), 15),
          duration: 700
        });
      }

      if (openPopup) {
        const popup = marker.getPopup();
        if (popup && !popup.isOpen()) marker.togglePopup();
      }
    }

    function syncMarkerFromInputs() {
      const lat = Number(latInput.value);
      const lng = Number(lngInput.value);
      if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;
      if (lat < -90 || lat > 90 || lng < -180 || lng > 180) return;
      placeMarker(lat, lng, true, false);
    }

    const controller = initAdvancedMap(mapEl, {
      center: [startLng, startLat],
      zoom: startZoom,
      onLoad: loadedMap => {
        map = loadedMap;
        if (hasSaved) placeMarker(savedLat, savedLng, false, false);
      },
      onSearchSelect: () => {
        setStatus('Search result centered. Click the map to place the camera.');
      }
    });

    if (!controller) {
      setStatus('Advanced map could not load. Type coordinates below and save.', true);
      const fallback = document.createElement('div');
      fallback.className = 'map-fallback';
      fallback.textContent = 'Interactive map unavailable. Check your network connection, or enter coordinates below.';
      mapEl.appendChild(fallback);
    } else {
      map = controller.map;
      window.__ocCameraMaps = window.__ocCameraMaps || {};
      window.__ocCameraMaps[role] = map;
    }

    if (map) {
      map.on('click', event => {
        if (suppressMapClick) return;
        placeMarker(event.lngLat.lat, event.lngLat.lng, false, false);
        setStatus('Location selected. Save to keep it.');
      });
    }

    latInput.addEventListener('change', syncMarkerFromInputs);
    lngInput.addEventListener('change', syncMarkerFromInputs);

    if (useLocationBtn) {
      useLocationBtn.addEventListener('click', () => {
        if (!map) {
          setStatus('Interactive map unavailable. Enter coordinates manually.', true);
          return;
        }
        if (!navigator.geolocation) {
          setStatus('Geolocation is not available in this browser.', true);
          return;
        }
        setStatus('Requesting your location…');
        navigator.geolocation.getCurrentPosition(
          position => {
            placeMarker(
              position.coords.latitude,
              position.coords.longitude,
              true,
              false
            );
            setStatus('Location found. Save to keep it.');
          },
          () => setStatus('Could not read your location.', true),
          {enableHighAccuracy: true, timeout: 10000}
        );
      });
    }

    form.addEventListener('submit', async event => {
      event.preventDefault();
      syncMarkerFromInputs();
      const payload = {
        role,
        label: (labelInput && labelInput.value.trim()) || roleLabel,
        lat: latInput.value,
        lng: lngInput.value,
        heading: headingInput ? headingInput.value : '',
        fov: fovInput ? fovInput.value : 70,
        zoom: map ? map.getZoom() : (Number(loc.zoom) || 15)
      };
      setStatus('Saving…');
      try {
        const res = await fetch('/api/camera-locations', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          throw new Error(data.error || 'Could not save the location.');
        }
        setStatus('Saved. This camera location is active.');
        if (marker) {
          const popup = marker.getPopup();
          if (popup && !popup.isOpen()) marker.togglePopup();
        }
      } catch (err) {
        setStatus(err.message || 'Could not save the location.', true);
      }
    });

    if (clearBtn) {
      clearBtn.addEventListener('click', async () => {
        if (!window.confirm(`Clear the saved ${roleLabel} location?`)) return;
        setStatus('Clearing…');
        try {
          const res = await fetch('/api/camera-locations', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({role, clear: true})
          });
          const data = await res.json();
          if (!res.ok || !data.ok) {
            throw new Error(data.error || 'Could not clear the location.');
          }
          if (marker) {
            marker.remove();
            marker = null;
            markerEl = null;
          }
          latInput.value = '';
          lngInput.value = '';
          if (headingInput) headingInput.value = '';
          if (fovInput) fovInput.value = '70';
          if (map) {
            map.easeTo({
              center: [0, 20],
              zoom: 2,
              pitch: 0,
              bearing: 0,
              duration: 700
            });
          }
          setStatus('Location cleared.');
        } catch (err) {
          setStatus(err.message || 'Could not clear the location.', true);
        }
      });
    }
  });
})();


// ============================================================
// RESULT EVENT MAP (Results page)
// ============================================================

(function initResultMap() {
  const mapEl = document.getElementById('result-map');
  if (!mapEl) return;

  const data = window.OCEANGUARD_RESULT_MAP || {};
  const camera = data.camera || {};
  const cameraLat = Number(camera.lat);
  const cameraLng = Number(camera.lng);
  if (!Number.isFinite(cameraLat) || !Number.isFinite(cameraLng)) return;

  if (typeof maplibregl === 'undefined') {
    const fallback = document.createElement('div');
    fallback.className = 'map-fallback';
    fallback.textContent = 'Interactive map unavailable. Check your network connection.';
    mapEl.appendChild(fallback);
    return;
  }

  const events = Array.isArray(data.events) ? data.events : [];
  const initialCenter = [cameraLng, cameraLat];
  const initialZoom = Number(camera.zoom) || 15;
  const bounds = new maplibregl.LngLatBounds(
    [cameraLng, cameraLat],
    [cameraLng, cameraLat]
  );
  const uniquePoints = new Set([
    `${cameraLng.toFixed(7)},${cameraLat.toFixed(7)}`
  ]);

  events.forEach(event => {
    const lat = Number(event.lat);
    const lng = Number(event.lng);
    if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;
    bounds.extend([lng, lat]);
    uniquePoints.add(`${lng.toFixed(7)},${lat.toFixed(7)}`);
  });

  let map = null;

  function fitView(animate) {
    if (!map) return;
    if (uniquePoints.size > 1 && events.length) {
      map.fitBounds(bounds, {
        padding: {top: 64, bottom: 42, left: 42, right: 42},
        maxZoom: 19,
        pitch: map.getPitch(),
        bearing: map.getBearing(),
        duration: animate ? 900 : 0
      });
    } else {
      map.easeTo({
        center: initialCenter,
        zoom: initialZoom,
        pitch: map.getPitch(),
        bearing: map.getBearing(),
        duration: animate ? 900 : 0
      });
    }
  }

  function cameraPopupHtml() {
    return `<strong>${escHtml(camera.label || 'Camera')}</strong><br>` +
      `${cameraLat.toFixed(6)}, ${cameraLng.toFixed(6)}` +
      (camera.heading != null
        ? `<br>Heading ${escHtml(String(camera.heading))}° · FOV ${escHtml(String(camera.fov || 70))}°`
        : '<br>Heading not set; person pins stay at the camera.');
  }

  function addMarkers() {
    if (!map) return;

    const cameraEl = createCameraMarkerElement(camera.label || 'Camera', true);
    new maplibregl.Marker({element: cameraEl, anchor: 'center'})
      .setLngLat(initialCenter)
      .setPopup(
        new maplibregl.Popup({offset: 22, maxWidth: '280px'})
          .setHTML(cameraPopupHtml())
      )
      .addTo(map);

    events.forEach((event, index) => {
      const lat = Number(event.lat);
      const lng = Number(event.lng);
      if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;

      const level = String(event.risk_level || 'EVENT').toUpperCase();
      const el = createEventMarkerElement(level);
      el.style.zIndex = String(30 + index);
      const time = Number(event.timestamp || 0).toFixed(1);
      const confidence = Math.round(Number(event.confidence || 0) * 100);
      const locationLine = event.approximate
        ? `~${escHtml(String(event.distance_m))} m from camera`
        : escHtml(event.location_note || 'Camera location');
      const image = event.snapshot_url
        ? `<img src="${escHtml(event.snapshot_url)}" alt="${escHtml(level)} snapshot">`
        : '';
      const zone = event.geofence_zone
        ? `<br>Zone: ${escHtml(String(event.geofence_zone))}`
        : '';
      const popupHtml =
        `<div class="map-popup">` +
        `<strong>${escHtml(level)} · Track #${escHtml(String(event.track_id))}</strong>` +
        `<br>${time}s · ${confidence}% confidence` +
        `<br>${escHtml(event.frame_position || 'Frame position unknown')}` +
        `<br>${locationLine}${zone}` +
        (event.reasons ? `<br><span>${escHtml(event.reasons)}</span>` : '') +
        (image ? `<br>${image}` : '') +
        `</div>`;

      new maplibregl.Marker({element: el, anchor: 'center'})
        .setLngLat([lng, lat])
        .setPopup(new maplibregl.Popup({
          offset: 18,
          maxWidth: '290px',
          anchor: 'left'
        }).setHTML(popupHtml))
        .addTo(map);
    });
  }

  const controller = initAdvancedMap(mapEl, {
    center: initialCenter,
    zoom: initialZoom,
    onLoad: loadedMap => {
      map = loadedMap;
      addMarkers();
      fitView(false);
    },
    onReset: () => fitView(true)
  });

  if (!controller) {
    const fallback = document.createElement('div');
    fallback.className = 'map-fallback';
    fallback.textContent = 'Interactive map unavailable. Check your network connection.';
    mapEl.appendChild(fallback);
    return;
  }

  map = controller.map;
  window.__ocResultMap = map;
})();

// ============================================================
// GEOFENCE DRAWING (Live Stream page)
// ============================================================

(function initGeofenceEditor() {
  const canvas   = document.getElementById('geofence-canvas');
  // The geofence editor is attached to the pole camera feed only.
  const img      = document.getElementById('stream-feed-img-pole');
  const stage    = document.getElementById('geofence-stage');
  const btnSafe  = document.getElementById('btn-draw-safe');
  const btnDanger= document.getElementById('btn-draw-danger');
  const btnUndo  = document.getElementById('btn-undo-point');
  const btnClear = document.getElementById('btn-clear-geofence');
  const btnSave  = document.getElementById('btn-save-geofence');
  const enabled  = document.getElementById('geofence-enabled');
  const statusEl = document.getElementById('geofence-status');

  if (!canvas || !img || !stage) return;

  const ctx = canvas.getContext('2d');
  const COLORS = { safe: '#22c55e', danger: '#ef4444' };

  let zones = [];          // saved zones: [{name, mode, points:[[x,y],...]}]
  let draft = null;        // zone being drawn: {mode, points:[]}
  let drawingMode = null;  // 'safe' | 'danger' | null

  function setStatus(text, isError) {
    if (!statusEl) return;
    statusEl.textContent = text;
    statusEl.style.color = isError
      ? 'var(--clr-drowning)'
      : 'var(--clr-text-muted)';
  }

  function syncCanvas() {
    const w = Math.max(1, img.clientWidth || stage.clientWidth || 640);
    const h = Math.max(1, img.clientHeight || 280);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    draw();
  }

  function drawPolygon(points, mode, lineWidth, fillAlpha, closed) {
    if (!points.length) return;
    const color = COLORS[mode] || COLORS.safe;
    const pts = points.map(([x, y]) => [x * canvas.width, y * canvas.height]);

    if (pts.length >= 3 && closed) {
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = hexToRgba(color, fillAlpha);
      ctx.fill();
    }

    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    if (closed && pts.length >= 3) ctx.closePath();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.stroke();

    // Vertices
    pts.forEach(([x, y]) => {
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  }

  function hexToRgba(hex, alpha) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    zones.forEach(z => drawPolygon(z.points, z.mode, 2, 0.07, true));
    if (draft) drawPolygon(draft.points, draft.mode, 3, 0.12, false);
  }

  function pointFromEvent(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = (ev.clientX - rect.left) / Math.max(1, rect.width);
    const y = (ev.clientY - rect.top) / Math.max(1, rect.height);
    return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
  }

  canvas.addEventListener('click', ev => {
    if (!drawingMode) {
      setStatus('Choose "Draw safe zone" or "Draw danger zone" first.');
      return;
    }
    if (!draft || draft.mode !== drawingMode) {
      draft = { mode: drawingMode, points: [] };
    }
    draft.points.push(pointFromEvent(ev));
    draw();
    setStatus(`${draft.mode} zone: ${draft.points.length} point(s). ` +
              'Click more points, then Save.');
  });

  function startDrawing(mode) {
    drawingMode = mode;
    draft = { mode, points: [] };
    canvas.classList.add('drawing');
    draw();
    setStatus(`Drawing ${mode} zone — click points on the feed.`);
  }

  if (btnSafe)   btnSafe.addEventListener('click', () => startDrawing('safe'));
  if (btnDanger) btnDanger.addEventListener('click', () => startDrawing('danger'));

  if (btnUndo) {
    btnUndo.addEventListener('click', () => {
      if (draft && draft.points.length) draft.points.pop();
      draw();
    });
  }

  if (btnClear) {
    btnClear.addEventListener('click', () => {
      zones = [];
      draft = null;
      drawingMode = null;
      canvas.classList.remove('drawing');
      draw();
      setStatus('All zones cleared locally. Press Save to apply.');
    });
  }

  if (btnSave) {
    btnSave.addEventListener('click', async () => {
      let next = zones.map(z => ({
        name: z.name, mode: z.mode,
        points: z.points.map(p => [p[0], p[1]]),
      }));

      if (draft && draft.points.length >= 3) {
        // Replace the previous zone of the same mode with the new drawing.
        next = next.filter(z => z.mode !== draft.mode);
        next.push({
          name: draft.mode === 'safe' ? 'drawn-safe-zone' : 'drawn-danger-zone',
          mode: draft.mode,
          points: draft.points.map(p => [p[0], p[1]]),
        });
      }

      if (enabled && enabled.checked && !next.length) {
        setStatus('Draw at least one zone (3+ points) before enabling.', true);
        return;
      }

      setStatus('Saving geofence…');
      try {
        const res = await fetch('/geofence?role=pole', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            role: 'pole',
            enabled: !!(enabled && enabled.checked),
            zones: next,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          setStatus(data.error || 'Could not save geofence.', true);
          return;
        }
        zones = (data.geofence && data.geofence.zones) || [];
        draft = null;
        drawingMode = null;
        canvas.classList.remove('drawing');
        if (enabled) enabled.checked = !!data.geofence.enabled;
        draw();
        setStatus(`Saved: ${zones.length} zone(s), ` +
                  (data.geofence.enabled ? 'geofence ON' : 'geofence OFF') + '.');
      } catch (err) {
        setStatus('Network error while saving geofence.', true);
      }
    });
  }

  async function load() {
    try {
      const res = await fetch('/geofence?role=pole', { cache: 'no-store' });
      const data = await res.json();
      zones = data.zones || [];
      if (enabled) enabled.checked = !!data.enabled;
      draw();
      setStatus(`${zones.length} zone(s) configured, ` +
                (data.enabled ? 'enabled' : 'disabled') + '.');
    } catch (err) {
      setStatus('Could not load geofence configuration.', true);
    }
  }

  if (window.ResizeObserver) {
    new ResizeObserver(syncCanvas).observe(img);
  }
  window.addEventListener('resize', syncCanvas);
  img.addEventListener('load', syncCanvas);

  syncCanvas();
  load();
})();
