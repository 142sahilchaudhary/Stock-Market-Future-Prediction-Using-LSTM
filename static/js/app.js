/* StockPrediction — Core frontend helpers, Chart.js theme, toasts, and sidebar controls */

window.StockVision = (function () {
  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute('content') : '';
  }

  function showToast(message, category = 'info', duration = 4500) {
    let container = document.getElementById('svToastContainer');
    if (!container) {
      container = document.createElement('div');
      container.id = 'svToastContainer';
      container.className = 'sv-toast-container';
      document.body.appendChild(container);
    }
    const toast = document.createElement('div');
    const iconMap = {
      success: 'bi-check-circle-fill text-emerald',
      danger: 'bi-exclamation-triangle-fill text-rose',
      warning: 'bi-exclamation-circle-fill text-amber',
      info: 'bi-info-circle-fill text-cyan',
    };
    const cls = ['success', 'danger', 'warning', 'info'].includes(category) ? category : 'info';
    toast.className = `sv-toast ${cls}`;
    toast.innerHTML = `
      <i class="bi ${iconMap[cls]} mt-1"></i>
      <div class="flex-grow-1">${escapeHtml(message)}</div>
      <button type="button" class="btn-close btn-close-white btn-sm ms-2" aria-label="Close"></button>
    `;
    toast.querySelector('button').addEventListener('click', () => toast.remove());
    container.appendChild(toast);
    if (duration > 0) {
      setTimeout(() => {
        if (toast.parentNode) toast.remove();
      }, duration);
    }
  }

  function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = String(str ?? '');
    return div.innerHTML;
  }

  function setLoading(active, title = 'Processing…', subtitle = 'Please wait while StockPrediction completes this request.') {
    const overlay = document.getElementById('svLoader');
    if (!overlay) return;
    const t = document.getElementById('svLoaderTitle');
    const s = document.getElementById('svLoaderSub');
    if (t) t.textContent = title;
    if (s) s.textContent = subtitle;
    overlay.classList.toggle('show', Boolean(active));
  }

  function fmtCurrency(value, symbol = '$') {
    const num = Number(value);
    if (!Number.isFinite(num)) return `${symbol}0.00`;
    return `${symbol}${num.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function applyChartDefaults() {
    if (typeof Chart === 'undefined') return;
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(148, 163, 184, 0.12)';
    Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, sans-serif";
  }

  function buildForecastChart(canvasId, data) {
    const ctx = document.getElementById(canvasId);
    if (!ctx || typeof Chart === 'undefined') return null;

    const histDates = data.historical_dates || [];
    const histPrices = data.historical_close || [];
    const testDates = data.test_dates || [];
    const testPreds = data.test_predicted || [];
    const fcDates = data.forecast_dates || [];
    const fcPrices = data.forecast_prices || [];
    const cur = data.currency_symbol || '$';

    const labelSet = new Set([...histDates, ...testDates, ...fcDates]);
    const labels = Array.from(labelSet).sort();

    const histMap = new Map(histDates.map((d, i) => [d, histPrices[i]]));
    const testMap = new Map(testDates.map((d, i) => [d, testPreds[i]]));
    const fcMap = new Map(fcDates.map((d, i) => [d, fcPrices[i]]));

    // Anchor forecast line to the latest historical close for visual continuity
    const lastHistDate = histDates[histDates.length - 1];
    const lastHistPrice = histPrices[histPrices.length - 1];
    if (lastHistDate && lastHistPrice !== undefined && fcDates.length > 0) {
      fcMap.set(lastHistDate, lastHistPrice);
    }

    const histSeries = labels.map((d) => (histMap.has(d) ? histMap.get(d) : null));
    const testSeries = labels.map((d) => (testMap.has(d) ? testMap.get(d) : null));
    const fcSeries = labels.map((d) => (fcMap.has(d) ? fcMap.get(d) : null));

    const existing = Chart.getChart(canvasId);
    if (existing) existing.destroy();

    return new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Historical Close',
            data: histSeries,
            borderColor: '#38bdf8',
            backgroundColor: 'rgba(56, 189, 248, 0.08)',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.2,
            fill: true,
            spanGaps: true,
          },
          {
            label: 'LSTM Test Prediction',
            data: testSeries,
            borderColor: '#f59e0b',
            borderDash: [5, 4],
            borderWidth: 1.8,
            pointRadius: 0,
            tension: 0.2,
            spanGaps: true,
          },
          {
            label: 'Future Forecast',
            data: fcSeries,
            borderColor: '#22d3ee',
            backgroundColor: 'rgba(34, 211, 238, 0.14)',
            borderDash: [6, 3],
            borderWidth: 2.5,
            pointRadius: 3.5,
            pointBackgroundColor: '#22d3ee',
            tension: 0.25,
            fill: false,
            spanGaps: true,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { labels: { color: '#e2e8f0', boxWidth: 14, padding: 14 } },
          tooltip: {
            backgroundColor: '#0b1428',
            borderColor: 'rgba(34, 211, 238, 0.35)',
            borderWidth: 1,
            titleColor: '#f1f5f9',
            bodyColor: '#cbd5e1',
            callbacks: {
              label: (item) =>
                item.raw !== null ? `${item.dataset.label}: ${fmtCurrency(item.raw, cur)}` : null,
            },
          },
        },
        scales: {
          x: {
            ticks: { maxTicksLimit: 9, color: '#94a3b8' },
            grid: { color: 'rgba(148, 163, 184, 0.07)' },
          },
          y: {
            ticks: {
              color: '#94a3b8',
              callback: (v) => fmtCurrency(v, cur),
            },
            grid: { color: 'rgba(148, 163, 184, 0.1)' },
          },
        },
      },
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    applyChartDefaults();

    // Mobile sidebar toggle
    const sidebar = document.getElementById('svSidebar');
    const backdrop = document.getElementById('svSidebarBackdrop');
    const toggleBtn = document.getElementById('svSidebarToggle');
    if (toggleBtn && sidebar && backdrop) {
      const closeSidebar = () => {
        sidebar.classList.remove('open');
        backdrop.classList.remove('show');
      };
      toggleBtn.addEventListener('click', () => {
        sidebar.classList.toggle('open');
        backdrop.classList.toggle('show');
      });
      backdrop.addEventListener('click', closeSidebar);
    }

    // Auto-render Flask flashed messages as toasts
    document.querySelectorAll('[data-flash-msg]').forEach((el) => {
      showToast(el.getAttribute('data-flash-msg'), el.getAttribute('data-flash-cat') || 'info');
    });
  });

  return {
    getCsrfToken,
    showToast,
    setLoading,
    fmtCurrency,
    escapeHtml,
    buildForecastChart,
  };
})();
