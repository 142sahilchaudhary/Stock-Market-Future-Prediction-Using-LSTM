/* StockPrediction — LSTM Prediction Workspace JS */
document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictionForm');
  const symbolInput = document.getElementById('predSymbol');
  const placeholder = document.getElementById('predictionPlaceholder');
  const resultsWrap = document.getElementById('predictionResults');
  const submitBtn = document.getElementById('runPredictBtn');

  document.querySelectorAll('[data-ticker-chip]').forEach((btn) => {
    btn.addEventListener('click', () => {
      symbolInput.value = btn.getAttribute('data-ticker-chip');
    });
  });

  if (!form) return;

  function renderLossChart(trainLoss, valLoss) {
    const ctx = document.getElementById('trainingLossChart');
    if (!ctx) return;
    const prev = Chart.getChart('trainingLossChart');
    if (prev) prev.destroy();
    const labels = trainLoss.map((_, idx) => `Ep ${idx + 1}`);
    new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          { label: 'Training Loss', data: trainLoss, borderColor: '#22d3ee', borderWidth: 2, pointRadius: 0, tension: 0.2 },
          { label: 'Validation Loss', data: valLoss, borderColor: '#f59e0b', borderDash: [4, 3], borderWidth: 2, pointRadius: 0, tension: 0.2 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#e2e8f0', boxWidth: 12 } } },
        scales: {
          x: { ticks: { maxTicksLimit: 6 } },
          y: { ticks: { callback: (v) => Number(v).toFixed(4) } },
        },
      },
    });
  }

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const fd = new FormData(form);
    const payload = {
      symbol: (fd.get('symbol') || '').trim().toUpperCase(),
      period: fd.get('period'),
      horizon: Number(fd.get('horizon')),
      target_mode: fd.get('target_mode'),
      feature_mode: fd.get('feature_mode'),
      lookback: Number(fd.get('lookback')),
      epochs: Number(fd.get('epochs')),
      hidden_size: Number(fd.get('hidden_size')),
      batch_size: Number(fd.get('batch_size')),
      learning_rate: Number(fd.get('learning_rate')),
      num_layers: Number(fd.get('num_layers')),
    };

    if (!payload.symbol) {
      StockVision.showToast('Please enter a ticker symbol.', 'warning');
      return;
    }

    submitBtn.disabled = true;
    StockVision.setLoading(
      true,
      `Training PyTorch LSTM for ${payload.symbol}…`,
      `Fetching real market data and running ${payload.epochs} chronological epochs (${payload.horizon}D forecast).`
    );

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': StockVision.getCsrfToken(),
        },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || 'Prediction failed.');
      }

      const cur = data.currency_symbol || '$';
      const prices = data.predicted_prices || [];
      const dates = data.forecast_dates || [];
      const lastPred = prices[prices.length - 1] ?? data.current_price;

      document.getElementById('resTicker').textContent = data.ticker_symbol;
      document.getElementById('resMeta').textContent = `${data.period_label} • Latest data: ${data.latest_date} • ${data.model_name}`;
      document.getElementById('resCompany').textContent = data.company_name;
      document.getElementById('resSummaryBtn').href = data.summary_url;
      document.getElementById('resPdfBtn').href = data.pdf_url;

      document.getElementById('resCurrentPrice').textContent = StockVision.fmtCurrency(data.current_price, cur);
      document.getElementById('resProjectedPrice').textContent = StockVision.fmtCurrency(lastPred, cur);

      const chgEl = document.getElementById('resChangePct');
      const pct = Number(data.predicted_change_percent || 0);
      chgEl.textContent = `${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`;
      chgEl.className = `h5 fw-bold mb-0 mt-1 mono ${pct >= 0 ? 'text-emerald' : 'text-rose'}`;

      const m = data.metrics || {};
      const nm = data.naive_metrics || {};
      const mapeTxt = m.mape !== null && m.mape !== undefined ? `${Number(m.mape).toFixed(2)}%` : 'N/A';
      const r2Txt = m.r2_score !== null && m.r2_score !== undefined ? Number(m.r2_score).toFixed(4) : 'N/A';
      const daTxt = m.directional_accuracy !== null && m.directional_accuracy !== undefined ? `${Number(m.directional_accuracy).toFixed(1)}%` : 'N/A';
      const biasTxt = m.mean_bias !== null && m.mean_bias !== undefined ? `${Number(m.mean_bias) >= 0 ? '+' : ''}${StockVision.fmtCurrency(m.mean_bias, cur)}` : 'N/A';
      document.getElementById('resMapeR2').textContent = `${mapeTxt} / ${r2Txt}`;

      document.getElementById('metricMae').textContent = nm.mae !== undefined
        ? `${StockVision.fmtCurrency(m.mae, cur)} (${StockVision.fmtCurrency(nm.mae, cur)})`
        : StockVision.fmtCurrency(m.mae, cur);
      document.getElementById('metricRmse').textContent = StockVision.fmtCurrency(m.rmse, cur);
      document.getElementById('metricMape').textContent = mapeTxt;
      document.getElementById('metricR2').textContent = nm.r2_score !== undefined && nm.r2_score !== null
        ? `${r2Txt} (${Number(nm.r2_score).toFixed(4)})`
        : r2Txt;
      document.getElementById('metricDirAcc').textContent = daTxt;
      document.getElementById('metricBias').textContent = biasTxt;
      document.getElementById('metricSplit').textContent = `${data.training_info.train_samples} / ${data.training_info.val_samples ?? '-'} / ${data.training_info.test_samples}`;
      const stopNote = data.training_info.early_stopped ? ' (early stop)' : '';
      document.getElementById('metricBestEpoch').textContent = `Epoch ${data.training_info.best_epoch}/${data.training_info.epochs}${stopNote}`;

      document.getElementById('rangeWarningBanner').classList.toggle('d-none', !data.range_warning);
      document.getElementById('resFinalAnalysis').textContent = (data.summary && data.summary.final_analysis) || '';

      // Build comparison table (Actual vs. Predicted on unseen test set)
      const cmpBody = document.querySelector('#comparisonTable tbody');
      if (cmpBody) {
        const cmpRows = (data.comparison_table || []).slice().reverse();
        cmpBody.innerHTML = cmpRows
          .map((row) => `<tr>
            <td class="mono">${StockVision.escapeHtml(row.date)}</td>
            <td class="mono">${StockVision.fmtCurrency(row.actual, cur)}</td>
            <td class="mono text-amber">${StockVision.fmtCurrency(row.predicted, cur)}</td>
            <td class="mono">${StockVision.fmtCurrency(row.abs_error, cur)}</td>
            <td class="mono">${Number(row.pct_error).toFixed(2)}%</td>
          </tr>`)
          .join('');
      }

      // Build schedule table
      const tbody = document.querySelector('#forecastScheduleTable tbody');
      tbody.innerHTML = prices
        .map((p, i) => {
          const chg = data.current_price > 0 ? ((p - data.current_price) / data.current_price) * 100 : 0;
          const colorCls = chg >= 0 ? 'text-emerald' : 'text-rose';
          return `<tr>
            <td class="mono text-faint">Day +${i + 1}</td>
            <td>${StockVision.escapeHtml(dates[i] || `Day +${i + 1}`)}</td>
            <td class="mono fw-semibold">${StockVision.fmtCurrency(p, cur)}</td>
            <td class="mono ${colorCls}">${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%</td>
          </tr>`;
        })
        .join('');

      placeholder.classList.add('d-none');
      resultsWrap.classList.remove('d-none');

      // Render charts
      StockVision.buildForecastChart('predictionForecastChart', {
        currency_symbol: cur,
        historical_dates: (data.historical_series.dates || []).slice(-120),
        historical_close: (data.historical_series.close || []).slice(-120),
        test_dates: data.test_series.test_dates || [],
        test_predicted: data.test_series.test_predicted || [],
        forecast_dates: dates,
        forecast_prices: prices,
      });
      renderLossChart(data.training_info.training_loss || [], data.training_info.validation_loss || []);

      StockVision.showToast(`Forecast saved to MongoDB for ${data.ticker_symbol}!`, 'success');
    } catch (err) {
      StockVision.showToast(err.message || 'An error occurred.', 'danger', 6000);
    } finally {
      submitBtn.disabled = false;
      StockVision.setLoading(false);
    }
  });
});
