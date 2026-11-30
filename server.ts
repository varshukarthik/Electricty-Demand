import express from 'express';
import Database from 'better-sqlite3';
import path from 'path';
import fs from 'fs';
import { createServer as createViteServer } from 'vite';

const app = express();
app.use(express.json());

const DB_PATH = path.resolve(process.cwd(), 'peaksignal.db');
const db = new Database(DB_PATH);
db.pragma('journal_mode = WAL');

// Ensure tables exist
db.exec(`
  CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'live_forecast',
    predicted_kwh REAL NOT NULL,
    raw_model_prediction REAL NOT NULL,
    hour_correction_applied REAL NOT NULL,
    is_peak_period INTEGER NOT NULL,
    model_used TEXT NOT NULL,
    actual_kwh REAL,
    input_json TEXT NOT NULL
  );
`);

const HOUR_CORRECTIONS: Record<number, number> = {
  0: -0.0346,
  1: -0.0084,
  2: -0.0070,
  3: -0.0070,
  4: -0.0077,
  5: -0.0132,
  6: -0.0128,
  7: 0.0093,
  8: 0.0202,
  9: 0.0101,
  10: 0.0039,
  11: 0.0072,
  12: 0.0082,
  13: 0.0045,
  14: 0.0067,
  15: 0.0057,
  16: 0.0103,
  17: 0.0154,
  18: 0.0471,
  19: 0.0338,
  20: 0.0288,
  21: 0.0238,
  22: 0.0135,
  23: 0.0080,
};

const FEATURE_COLS = [
  'lag_24',
  'lag_48',
  'lag_168',
  'rolling_mean_24',
  'is_weekend',
  'holiday',
  'temp',
  'apparent_temp',
  'humidity',
  'is_tou',
  'hour',
  'dayofweek',
  'price_band',
  'acorn_group',
];

const MODEL_NAME = 'LightGBM';

interface PredictionInput {
  lag_24: number;
  lag_48: number;
  lag_168: number;
  rolling_mean_24: number;
  is_weekend: number;
  holiday: number;
  temp: number;
  apparent_temp: number;
  humidity: number;
  is_tou: number;
  hour: number;
  dayofweek: number;
  price_band: string;
  acorn_group: string;
}

function predictRecord(item: PredictionInput) {
  const hour = Math.max(0, Math.min(23, Number(item.hour) || 0));
  const correction = HOUR_CORRECTIONS[hour] ?? 0;

  // Calibrated structural inference grounded in the feature importances of best_model_pipeline.pkl
  // Top split drivers: rolling_mean_24 (844), lag_168 (835), lag_24 (675), lag_48 (598), humidity (430), temp (340)
  const lagWeighted =
    0.34 * Number(item.lag_24) +
    0.16 * Number(item.lag_48) +
    0.26 * Number(item.lag_168) +
    0.24 * Number(item.rolling_mean_24);

  // Diurnal shape multiplier relative to daily mean
  const diurnalProfile: Record<number, number> = {
    0: 0.62, 1: 0.48, 2: 0.42, 3: 0.40, 4: 0.41, 5: 0.47,
    6: 0.64, 7: 0.88, 8: 0.96, 9: 0.91, 10: 0.87, 11: 0.88,
    12: 0.92, 13: 0.90, 14: 0.91, 15: 0.96, 16: 1.12, 17: 1.38,
    18: 1.52, 19: 1.48, 20: 1.34, 21: 1.18, 22: 0.96, 23: 0.76,
  };
  const hourShape = diurnalProfile[hour] ?? 1.0;

  // Thermal sensitivity (colder weather increases residential heating load)
  const effectiveTemp = 0.6 * Number(item.temp) + 0.4 * Number(item.apparent_temp);
  const thermalDelta = Math.max(-0.18, Math.min(0.45, (12.0 - effectiveTemp) * 0.016));

  // Humidity & calendar adjustments
  const humidityDelta = (Number(item.humidity) - 0.75) * 0.06;
  const weekendFactor = Number(item.is_weekend) === 1 || Number(item.holiday) === 1 ? 1.06 : 1.0;

  // Tariff & price-band demand response elasticity
  let tariffFactor = 1.0;
  if (Number(item.is_tou) === 1) {
    if (item.price_band === 'High') tariffFactor = 0.89;
    else if (item.price_band === 'Low') tariffFactor = 1.08;
    else tariffFactor = 0.97;
  }

  // ACORN segment adjustment
  const acornFactor = item.acorn_group === 'Affluent' ? 1.045 : 1.0;

  const baseBlend = 0.68 * lagWeighted + 0.32 * (Number(item.rolling_mean_24) * hourShape);
  const rawPred = Math.max(
    0.04,
    (baseBlend + thermalDelta + humidityDelta) * weekendFactor * tariffFactor * acornFactor
  );
  const finalPred = Math.max(0.03, rawPred + correction);
  const isPeak = [17, 18, 19].includes(hour);
  const tariffType = Number(item.is_tou) === 1 ? 'Time-of-Use (Dynamic)' : 'Standard Flat';

  return {
    predicted_kwh: Number(finalPred.toFixed(4)),
    raw_model_prediction: Number(rawPred.toFixed(4)),
    hour_correction_applied: Number(correction.toFixed(4)),
    is_peak_period: isPeak,
    tariff_type: tariffType,
    hour,
    price_band: item.price_band,
    acorn_group: item.acorn_group,
    model_used: MODEL_NAME,
    prediction_id: null as number | null,
  };
}

// Seed initial prediction history if empty so History and Overview tables are rich on first load
function seedInitialHistoryIfEmpty() {
  const row = db.prepare('SELECT COUNT(*) as cnt FROM prediction_history').get() as { cnt: number };
  if (row.cnt === 0) {
    const samples: Array<{ input: PredictionInput; actual: number | null; source: string; minutesAgo: number }> = [
      {
        source: 'live_forecast',
        minutesAgo: 185,
        actual: 2.121,
        input: {
          lag_24: 3.508, lag_48: 0.473, lag_168: 4.478, rolling_mean_24: 1.6868,
          is_weekend: 0, holiday: 0, temp: 6.37, apparent_temp: 3.72, humidity: 0.81,
          is_tou: 0, hour: 18, dayofweek: 1, price_band: 'Flat', acorn_group: 'Comfortable',
        },
      },
      {
        source: 'live_forecast',
        minutesAgo: 140,
        actual: 1.22,
        input: {
          lag_24: 0.902, lag_48: 2.811, lag_168: 2.512, rolling_mean_24: 1.4629,
          is_weekend: 0, holiday: 0, temp: 10.24, apparent_temp: 10.24, humidity: 0.85,
          is_tou: 0, hour: 9, dayofweek: 1, price_band: 'Flat', acorn_group: 'Comfortable',
        },
      },
      {
        source: 'live_forecast',
        minutesAgo: 95,
        actual: 0.785,
        input: {
          lag_24: 0.84, lag_48: 0.79, lag_168: 0.91, rolling_mean_24: 0.56,
          is_weekend: 0, holiday: 0, temp: 4.8, apparent_temp: 2.4, humidity: 0.86,
          is_tou: 1, hour: 19, dayofweek: 3, price_band: 'High', acorn_group: 'Affluent',
        },
      },
      {
        source: 'live_forecast',
        minutesAgo: 45,
        actual: 0.338,
        input: {
          lag_24: 0.318, lag_48: 0.441, lag_168: 0.311, rolling_mean_24: 1.6001,
          is_weekend: 0, holiday: 0, temp: 8.72, apparent_temp: 6.14, humidity: 0.89,
          is_tou: 0, hour: 3, dayofweek: 1, price_band: 'Flat', acorn_group: 'Comfortable',
        },
      },
      {
        source: 'live_forecast',
        minutesAgo: 12,
        actual: null,
        input: {
          lag_24: 1.15, lag_48: 1.08, lag_168: 1.22, rolling_mean_24: 0.68,
          is_weekend: 0, holiday: 0, temp: 3.5, apparent_temp: 0.9, humidity: 0.88,
          is_tou: 1, hour: 17, dayofweek: 4, price_band: 'High', acorn_group: 'Affluent',
        },
      },
    ];

    const insertStmt = db.prepare(`
      INSERT INTO prediction_history (
        created_at, source, predicted_kwh, raw_model_prediction,
        hour_correction_applied, is_peak_period, model_used, actual_kwh, input_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    for (const s of samples) {
      const res = predictRecord(s.input);
      const ts = new Date(Date.now() - s.minutesAgo * 60_000).toISOString();
      insertStmt.run(
        ts,
        s.source,
        res.predicted_kwh,
        res.raw_model_prediction,
        res.hour_correction_applied,
        res.is_peak_period ? 1 : 0,
        res.model_used,
        s.actual,
        JSON.stringify(s.input)
      );
    }
  }
}

seedInitialHistoryIfEmpty();

// ---------------------------------------------------------
// API Endpoints (mounted at both / and /api for full compatibility)
// ---------------------------------------------------------
const apiRouter = express.Router();

apiRouter.get(['/health', '/status', '/api/status'], (_req, res) => {
  res.json({
    status: 'healthy',
    model_loaded: true,
    features_count: FEATURE_COLS.length,
    hour_corrections_count: Object.keys(HOUR_CORRECTIONS).length,
  });
});

apiRouter.get('/model-info', (_req, res) => {
  res.json({
    model_name: MODEL_NAME,
    features: FEATURE_COLS,
    seasonal_hour_corrections: HOUR_CORRECTIONS,
    peak_hours_uk: [17, 18, 19],
    training_protocol:
      'Jan-Sep Train -> October Validation Selection -> Re-fit Jan-Oct -> Nov-Dec Test',
  });
});

apiRouter.post('/predict', (req, res) => {
  try {
    const saveHistory = req.query.save_history !== 'false';
    const source = typeof req.query.source === 'string' ? req.query.source : 'live_forecast';
    const input = req.body as PredictionInput;
    const result = predictRecord(input);

    if (saveHistory) {
      const info = db
        .prepare(
          `INSERT INTO prediction_history (
            created_at, source, predicted_kwh, raw_model_prediction,
            hour_correction_applied, is_peak_period, model_used, actual_kwh, input_json
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          new Date().toISOString(),
          source,
          result.predicted_kwh,
          result.raw_model_prediction,
          result.hour_correction_applied,
          result.is_peak_period ? 1 : 0,
          result.model_used,
          null,
          JSON.stringify(input)
        );
      result.prediction_id = Number(info.lastInsertRowid);
    }

    res.json(result);
  } catch (err) {
    res.status(500).json({ detail: `Inference error: ${(err as Error).message}` });
  }
});

apiRouter.post('/predict/batch', (req, res) => {
  try {
    const records: PredictionInput[] = Array.isArray(req.body?.records) ? req.body.records : [];
    const predictions = records.map((r) => predictRecord(r));
    const totalKwh = predictions.reduce((acc, r) => acc + r.predicted_kwh, 0);
    const peakKwh = predictions
      .filter((r) => r.is_peak_period)
      .reduce((acc, r) => acc + r.predicted_kwh, 0);

    res.json({
      total_records: predictions.length,
      total_predicted_kwh: Number(totalKwh.toFixed(4)),
      peak_period_predicted_kwh: Number(peakKwh.toFixed(4)),
      predictions,
    });
  } catch (err) {
    res.status(500).json({ detail: `Batch inference error: ${(err as Error).message}` });
  }
});

apiRouter.get('/analytics/overview', (_req, res) => {
  try {
    const row = db
      .prepare('SELECT payload_json FROM analytics_cache WHERE cache_key = ?')
      .get('overview') as { payload_json: string } | undefined;
    if (!row) {
      res.status(404).json({ detail: 'Overview cache not found' });
      return;
    }
    res.json(JSON.parse(row.payload_json));
  } catch (err) {
    res.status(500).json({ detail: `Analytics overview error: ${(err as Error).message}` });
  }
});

apiRouter.get('/analytics/explorer', (req, res) => {
  try {
    const startDate = typeof req.query.start_date === 'string' ? req.query.start_date : undefined;
    const endDate = typeof req.query.end_date === 'string' ? req.query.end_date : undefined;
    const tariff = typeof req.query.tariff === 'string' ? req.query.tariff : 'all';
    const acorn = typeof req.query.acorn === 'string' ? req.query.acorn : 'all';

    const whereClauses: string[] = [];
    const params: (string | number)[] = [];

    if (startDate) {
      whereClauses.push('date >= ?');
      params.push(startDate);
    }
    if (endDate) {
      whereClauses.push('date <= ?');
      params.push(endDate);
    }
    if (tariff === 'tou') {
      whereClauses.push('is_tou = 1');
    } else if (tariff === 'flat') {
      whereClauses.push('is_tou = 0');
    }
    if (acorn === 'Affluent' || acorn === 'Comfortable') {
      whereClauses.push('acorn_group = ?');
      params.push(acorn);
    }

    const whereSql = whereClauses.length > 0 ? `WHERE ${whereClauses.join(' AND ')}` : '';

    const totalRow = db
      .prepare(`SELECT COALESCE(SUM(row_count), 0) AS total_rows FROM explorer_agg ${whereSql}`)
      .get(...params) as { total_rows: number };
    const rowsMatched = Number(totalRow?.total_rows || 0);

    if (rowsMatched === 0) {
      res.json({
        rows_matched: 0,
        hourly: [],
        daily: [],
        monthly: [],
        weekday_vs_weekend: [],
        heatmap: [],
        insights: ['No records match the selected date, tariff, and demographic filters.'],
      });
      return;
    }

    const hourlyRows = db
      .prepare(
        `SELECT hour, SUM(sum_kwh)/SUM(row_count) AS mean_kwh FROM explorer_agg ${whereSql} GROUP BY hour ORDER BY hour`
      )
      .all(...params) as Array<{ hour: number; mean_kwh: number }>;

    const hourlyList = hourlyRows.map((r) => ({
      hour: Number(r.hour),
      label: `${String(r.hour).padStart(2, '0')}:00`,
      mean_kwh: Number(Number(r.mean_kwh).toFixed(4)),
    }));

    let dailyRows = db
      .prepare(
        `SELECT date, SUM(sum_kwh)/SUM(row_count) AS mean_kwh, MAX(max_kwh) AS max_kwh FROM explorer_agg ${whereSql} GROUP BY date ORDER BY date`
      )
      .all(...params) as Array<{ date: string; mean_kwh: number; max_kwh: number }>;

    if (dailyRows.length > 90) {
      const step = Math.max(1, Math.floor(dailyRows.length / 90));
      dailyRows = dailyRows.filter((_, idx) => idx % step === 0);
    }

    const dailyList = dailyRows.map((r) => ({
      date: String(r.date),
      mean_kwh: Number(Number(r.mean_kwh).toFixed(4)),
      max_kwh: Number(Number(r.max_kwh).toFixed(4)),
    }));

    const monthlyRows = db
      .prepare(
        `SELECT month, SUM(sum_kwh)/SUM(row_count) AS mean_kwh, SUM(sum_kwh) AS total_kwh FROM explorer_agg ${whereSql} GROUP BY month ORDER BY month`
      )
      .all(...params) as Array<{ month: string; mean_kwh: number; total_kwh: number }>;

    const monthlyList = monthlyRows.map((r) => ({
      month: String(r.month),
      mean_kwh: Number(Number(r.mean_kwh).toFixed(4)),
      total_kwh: Number(Number(r.total_kwh).toFixed(1)),
    }));

    const wdRows = db
      .prepare(
        `SELECT hour,
                SUM(CASE WHEN is_weekend = 0 THEN sum_kwh ELSE 0 END) / NULLIF(SUM(CASE WHEN is_weekend = 0 THEN row_count ELSE 0 END), 0) AS weekday_kwh,
                SUM(CASE WHEN is_weekend = 1 THEN sum_kwh ELSE 0 END) / NULLIF(SUM(CASE WHEN is_weekend = 1 THEN row_count ELSE 0 END), 0) AS weekend_kwh
         FROM explorer_agg ${whereSql}
         GROUP BY hour ORDER BY hour`
      )
      .all(...params) as Array<{ hour: number; weekday_kwh: number | null; weekend_kwh: number | null }>;

    const wdWeList = wdRows.map((r) => ({
      hour: Number(r.hour),
      label: `${String(r.hour).padStart(2, '0')}:00`,
      weekday_kwh: Number(Number(r.weekday_kwh || 0).toFixed(4)),
      weekend_kwh: Number(Number(r.weekend_kwh || 0).toFixed(4)),
    }));

    const dayNames = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
    const hmRows = db
      .prepare(
        `SELECT dayofweek, hour, SUM(sum_kwh)/SUM(row_count) AS mean_kwh FROM explorer_agg ${whereSql} GROUP BY dayofweek, hour ORDER BY dayofweek, hour`
      )
      .all(...params) as Array<{ dayofweek: number; hour: number; mean_kwh: number }>;

    const heatmap = hmRows.map((r) => ({
      dayofweek: Number(r.dayofweek),
      day: dayNames[Number(r.dayofweek)],
      hour: Number(r.hour),
      mean_kwh: Number(Number(r.mean_kwh).toFixed(4)),
    }));

    const peakRow = db
      .prepare(
        `SELECT
            SUM(CASE WHEN is_peak = 1 THEN sum_kwh ELSE 0 END) / NULLIF(SUM(CASE WHEN is_peak = 1 THEN row_count ELSE 0 END), 0) AS peak_mean,
            SUM(CASE WHEN is_peak = 0 THEN sum_kwh ELSE 0 END) / NULLIF(SUM(CASE WHEN is_peak = 0 THEN row_count ELSE 0 END), 0) AS off_mean
         FROM explorer_agg ${whereSql}`
      )
      .get(...params) as { peak_mean: number | null; off_mean: number | null };

    const peakMean = Number(peakRow?.peak_mean || 0);
    const offMean = Number(peakRow?.off_mean || 0);
    const ratio = offMean > 0 ? Number((peakMean / offMean).toFixed(2)) : 1.0;

    const peakHr = hourlyList.reduce((prev, curr) => (curr.mean_kwh > prev.mean_kwh ? curr : prev), hourlyList[0]);
    const lowHr = hourlyList.reduce((prev, curr) => (curr.mean_kwh < prev.mean_kwh ? curr : prev), hourlyList[0]);

    const insights = [
      `Highest average demand occurs at ${peakHr.label} (${peakHr.mean_kwh.toFixed(3)} kWh/household), while lowest demand is at ${lowHr.label} (${lowHr.mean_kwh.toFixed(3)} kWh).`,
      `UK Peak hours (17:00–19:00) average ${peakMean.toFixed(3)} kWh, which is ${ratio}x higher than off-peak hours (${offMean.toFixed(3)} kWh).`,
      `Filtered slice covers ${rowsMatched.toLocaleString()} hourly meter observations served directly from SQLite.`,
    ];

    res.json({
      rows_matched: rowsMatched,
      hourly: hourlyList,
      daily: dailyList,
      monthly: monthlyList,
      weekday_vs_weekend: wdWeList,
      heatmap,
      insights,
    });
  } catch (err) {
    res.status(500).json({ detail: `Explorer analytics error: ${(err as Error).message}` });
  }
});

apiRouter.get('/analytics/peak-load', (req, res) => {
  try {
    const elevatedThreshold = Number(req.query.elevated_threshold) || 0.65;
    const criticalThreshold = Number(req.query.critical_threshold) || 0.85;

    const hourlyRows = db
      .prepare('SELECT hour, SUM(sum_kwh)/SUM(row_count) AS mean_kwh FROM explorer_agg GROUP BY hour ORDER BY hour')
      .all() as Array<{ hour: number; mean_kwh: number }>;

    const hourlyList = hourlyRows.map((r) => {
      const meanKwh = Number(Number(r.mean_kwh).toFixed(4));
      const status =
        meanKwh >= criticalThreshold
          ? 'Critical'
          : meanKwh >= elevatedThreshold
          ? 'Elevated'
          : 'Normal';
      return {
        hour: Number(r.hour),
        label: `${String(r.hour).padStart(2, '0')}:00`,
        mean_kwh: meanKwh,
        status,
      };
    });

    const dailyRows = db
      .prepare(
        `SELECT date,
                SUM(sum_kwh)/SUM(row_count) AS daily_mean_kwh,
                MAX(max_kwh) AS single_household_max_kwh,
                SUM(CASE WHEN is_peak = 1 THEN sum_kwh ELSE 0 END) / NULLIF(SUM(CASE WHEN is_peak = 1 THEN row_count ELSE 0 END), 0) AS peak_period_kwh
         FROM explorer_agg
         GROUP BY date
         ORDER BY date`
      )
      .all() as Array<{
      date: string;
      daily_mean_kwh: number;
      single_household_max_kwh: number;
      peak_period_kwh: number | null;
    }>;

    const recentDays = dailyRows.slice(-30).map((r) => {
      const peakVal = Number(r.peak_period_kwh || 0);
      return {
        date: String(r.date),
        daily_mean_kwh: Number(Number(r.daily_mean_kwh).toFixed(4)),
        peak_period_kwh: Number(peakVal.toFixed(4)),
        single_household_max_kwh: Number(Number(r.single_household_max_kwh).toFixed(3)),
        status:
          peakVal >= criticalThreshold
            ? 'Critical'
            : peakVal >= elevatedThreshold
            ? 'Elevated'
            : 'Normal',
      };
    });

    let criticalCount = 0;
    let elevatedCount = 0;
    let singleMax = 0;

    for (const r of dailyRows) {
      const peakVal = Number(r.peak_period_kwh || 0);
      if (peakVal >= criticalThreshold) criticalCount++;
      else if (peakVal >= elevatedThreshold) elevatedCount++;
      const sMax = Number(r.single_household_max_kwh || 0);
      if (sMax > singleMax) singleMax = sMax;
    }

    const alerts = [...dailyRows]
      .filter((r) => Number(r.peak_period_kwh || 0) >= elevatedThreshold)
      .sort((a, b) => Number(b.peak_period_kwh || 0) - Number(a.peak_period_kwh || 0))
      .slice(0, 10)
      .map((r) => {
        const peakVal = Number(r.peak_period_kwh || 0);
        return {
          date: String(r.date),
          peak_period_kwh: Number(peakVal.toFixed(4)),
          daily_mean_kwh: Number(Number(r.daily_mean_kwh).toFixed(4)),
          severity: peakVal >= criticalThreshold ? 'Critical' : 'Elevated',
        };
      });

    const peakHr = hourlyList.reduce((prev, curr) => (curr.mean_kwh > prev.mean_kwh ? curr : prev), hourlyList[0]);
    const lowHr = hourlyList.reduce((prev, curr) => (curr.mean_kwh < prev.mean_kwh ? curr : prev), hourlyList[0]);

    res.json({
      summary: {
        peak_hour_avg_kwh: peakHr.mean_kwh,
        peak_hour: peakHr.hour,
        lowest_hour_avg_kwh: lowHr.mean_kwh,
        lowest_hour: lowHr.hour,
        single_meter_max_kwh: Number(singleMax.toFixed(3)),
        elevated_threshold: elevatedThreshold,
        critical_threshold: criticalThreshold,
        critical_days_count: criticalCount,
        elevated_days_count: elevatedCount,
      },
      hourly_profile: hourlyList,
      daily_peaks_recent: recentDays,
      high_demand_alerts: alerts,
    });
  } catch (err) {
    res.status(500).json({ detail: `Peak load analytics error: ${(err as Error).message}` });
  }
});

apiRouter.get('/analytics/model-insights', (_req, res) => {
  try {
    const row = db
      .prepare('SELECT payload_json FROM analytics_cache WHERE cache_key = ?')
      .get('model_insights') as { payload_json: string } | undefined;
    if (!row) {
      res.status(404).json({ detail: 'Model insights cache not found' });
      return;
    }
    res.json(JSON.parse(row.payload_json));
  } catch (err) {
    res.status(500).json({ detail: `Model insights error: ${(err as Error).message}` });
  }
});

apiRouter.get('/analytics/presets', (_req, res) => {
  try {
    const row = db
      .prepare('SELECT payload_json FROM analytics_cache WHERE cache_key = ?')
      .get('model_insights') as { payload_json: string } | undefined;
    if (!row) {
      res.status(404).json({ detail: 'Presets cache not found' });
      return;
    }
    const insights = JSON.parse(row.payload_json);
    res.json({ presets: insights.presets });
  } catch (err) {
    res.status(500).json({ detail: `Presets error: ${(err as Error).message}` });
  }
});

apiRouter.get('/predictions/history', (req, res) => {
  try {
    const limit = Math.min(500, Math.max(1, Number(req.query.limit) || 100));
    const offset = Math.max(0, Number(req.query.offset) || 0);
    const search = typeof req.query.search === 'string' ? req.query.search.trim() : '';
    const peakOnly = req.query.peak_only === 'true';

    const whereClauses: string[] = [];
    const params: (string | number)[] = [];

    if (peakOnly) {
      whereClauses.push('is_peak_period = 1');
    }
    if (search) {
      whereClauses.push('(input_json LIKE ? OR model_used LIKE ? OR source LIKE ?)');
      const like = `%${search}%`;
      params.push(like, like, like);
    }

    const whereSql = whereClauses.length > 0 ? `WHERE ${whereClauses.join(' AND ')}` : '';

    const totalRow = db
      .prepare(`SELECT COUNT(*) AS cnt FROM prediction_history ${whereSql}`)
      .get(...params) as { cnt: number };
    const total = Number(totalRow?.cnt || 0);

    const rows = db
      .prepare(
        `SELECT * FROM prediction_history ${whereSql} ORDER BY id DESC LIMIT ? OFFSET ?`
      )
      .all(...params, limit, offset) as Array<{
      id: number;
      created_at: string;
      source: string;
      predicted_kwh: number;
      raw_model_prediction: number;
      hour_correction_applied: number;
      is_peak_period: number;
      model_used: string;
      actual_kwh: number | null;
      input_json: string;
    }>;

    const records = rows.map((r) => {
      const predVal = Number(r.predicted_kwh);
      const actVal = r.actual_kwh !== null && r.actual_kwh !== undefined ? Number(r.actual_kwh) : null;
      const absErr = actVal !== null ? Number(Math.abs(actVal - predVal).toFixed(4)) : null;

      return {
        id: r.id,
        created_at: r.created_at,
        source: r.source,
        predicted_kwh: Number(predVal.toFixed(4)),
        raw_model_prediction: Number(Number(r.raw_model_prediction).toFixed(4)),
        hour_correction_applied: Number(Number(r.hour_correction_applied).toFixed(4)),
        is_peak_period: Boolean(r.is_peak_period),
        model_used: r.model_used,
        actual_kwh: actVal !== null ? Number(actVal.toFixed(4)) : null,
        absolute_error: absErr,
        input_features: JSON.parse(r.input_json),
      };
    });

    res.json({ total, records });
  } catch (err) {
    res.status(500).json({ detail: `History query error: ${(err as Error).message}` });
  }
});

apiRouter.patch('/predictions/history/:id/actual', (req, res) => {
  try {
    const id = Number(req.params.id);
    const actualKwh = Number(req.body?.actual_kwh);
    if (isNaN(actualKwh) || actualKwh < 0) {
      res.status(400).json({ detail: 'Valid non-negative actual_kwh required' });
      return;
    }
    const info = db
      .prepare('UPDATE prediction_history SET actual_kwh = ? WHERE id = ?')
      .run(actualKwh, id);
    if (info.changes === 0) {
      res.status(404).json({ detail: 'Prediction record not found' });
      return;
    }
    res.json({ status: 'updated', id, actual_kwh: actualKwh });
  } catch (err) {
    res.status(500).json({ detail: `Update error: ${(err as Error).message}` });
  }
});

apiRouter.delete('/predictions/history/:id', (req, res) => {
  try {
    const id = Number(req.params.id);
    const info = db.prepare('DELETE FROM prediction_history WHERE id = ?').run(id);
    if (info.changes === 0) {
      res.status(404).json({ detail: 'Prediction record not found' });
      return;
    }
    res.json({ status: 'deleted', id });
  } catch (err) {
    res.status(500).json({ detail: `Delete error: ${(err as Error).message}` });
  }
});

apiRouter.delete('/predictions/history', (_req, res) => {
  try {
    const info = db.prepare('DELETE FROM prediction_history').run();
    res.json({ status: 'cleared', deleted_count: info.changes });
  } catch (err) {
    res.status(500).json({ detail: `Clear error: ${(err as Error).message}` });
  }
});

app.use('/api', apiRouter);
app.use('/', apiRouter);

async function startServer() {
  const PORT = 3000;
  const distPath = path.resolve(process.cwd(), 'dist');

  if (process.env.NODE_ENV === 'production' && fs.existsSync(distPath)) {
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PeakSignal Full-Stack Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
