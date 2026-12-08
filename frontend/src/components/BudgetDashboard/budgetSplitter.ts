/**
 * Classifies budget columns into chart groups for all budget types.
 *
 * - GW: Flow Components, Storage Change, Subsidence
 * - LWU: AG Volumes, AG Areas, URB Volumes, URB Areas
 * - Root Zone: AG Volumes, AG Areas, URB Volumes, URB Areas, NRV Volumes, NRV Areas
 * - Unsaturated: Flow only (storage filtered out)
 * - Stream/Diversion/Lake: All columns as a single chart
 *
 * Storage columns (BEGIN_STORAGE, END_STORAGE, BGN_STOR, END_STOR) are
 * filtered out of display charts for ALL budget types.
 */

import type { BudgetData, BudgetColumnData } from '../../api/client';

export type ChartKind = 'flow' | 'area' | 'storage' | 'cumulative_subsidence' | 'diversion_balance';

export interface ChartGroup {
  title: string;
  data: BudgetData;
  chartKind: ChartKind;
}

export interface ClassifiedBudget {
  charts: ChartGroup[];
}

// ---------------------------------------------------------------------------
// Column classification helpers
// ---------------------------------------------------------------------------

/** True if column name matches any storage pattern. */
function isStorageColumn(name: string): boolean {
  const l = name.toLowerCase();
  return (
    (l.includes('begin') && l.includes('stor')) ||
    (l.includes('bgn') && l.includes('stor')) ||
    (l.includes('end') && l.includes('stor'))
  );
}

/** True if column represents cumulative subsidence (full word or CUM abbreviation). */
function isCumulativeSubsidenceColumn(name: string): boolean {
  const l = name.toLowerCase();
  return (
    (l.includes('cumulative') && l.includes('subsidence')) ||
    (l.includes('cum') && l.includes('subsid'))
  );
}

/** True if column name ends with _AREA (case-insensitive). */
function isAreaColumn(name: string): boolean {
  return name.toLowerCase().endsWith('_area') || name.toLowerCase() === 'area';
}

/** Running sum for cumulative storage change. */
function runningSum(values: number[]): number[] {
  const result: number[] = [];
  let acc = 0;
  for (const v of values) {
    acc += v;
    result.push(acc);
  }
  return result;
}

const BEGIN_TOKENS = new Set(['begin', 'beginning', 'bgn']);
const END_TOKENS = new Set(['end', 'ending']);

function nameTokens(name: string): string[] {
  return name.toLowerCase().split(/[\s_.]+/).filter((t) => t.length > 0);
}

/**
 * Key shared by the Begin and End column of one storage pair, e.g.
 * AG_BGN_MS_STOR / AG_END_MS_STOR -> "ag ms stor". Null if the column is
 * neither a Begin nor an End storage column.
 */
function storagePairKey(name: string): { key: string; isBegin: boolean } | null {
  if (!isStorageColumn(name)) return null;
  const tokens = nameTokens(name);
  const isBegin = tokens.some((t) => BEGIN_TOKENS.has(t));
  const isEnd = tokens.some((t) => END_TOKENS.has(t));
  if (isBegin === isEnd) return null;
  const key = tokens.filter((t) => !BEGIN_TOKENS.has(t) && !END_TOKENS.has(t)).join(' ');
  return { key, isBegin };
}

/**
 * Storage Change chart columns ([change, cumulative change], the dual-axis
 * layout of the 'storage' chart kind) from any number of Begin/End storage
 * pairs. IWFM 2026 root zone budgets carry several pairs per land use
 * (soil moisture and pond storage); the change is End - Begin summed over
 * all pairs. Falls back to an explicit "change" column.
 */
export function storageChangeColumns(storageCols: BudgetColumnData[]): BudgetColumnData[] {
  if (storageCols.length === 0) return [];
  const begins: Record<string, BudgetColumnData> = {};
  const ends: Record<string, BudgetColumnData> = {};
  for (const col of storageCols) {
    const pk = storagePairKey(col.name);
    if (!pk) continue;
    if (pk.isBegin) begins[pk.key] = col;
    else ends[pk.key] = col;
  }
  const units = storageCols[0].units || '';
  const pairs = Object.keys(begins).filter((k) => ends[k] !== undefined);
  if (pairs.length > 0) {
    const n = begins[pairs[0]].values.length;
    const delta = new Array<number>(n).fill(0);
    for (const k of pairs) {
      const b = begins[k].values;
      const e = ends[k].values;
      for (let i = 0; i < n; i++) delta[i] += (e[i] ?? 0) - (b[i] ?? 0);
    }
    return [
      { name: 'Storage Change', values: delta, units },
      { name: 'Cumulative Storage Change', values: runningSum(delta), units },
    ];
  }
  const changeCol = storageCols.find((c) => c.name.toLowerCase().includes('change'));
  if (changeCol) {
    return [
      changeCol,
      { name: 'Cumulative Storage Change', values: runningSum(changeCol.values), units: changeCol.units },
    ];
  }
  return [];
}

function storageChart(
  data: BudgetData,
  storageCols: BudgetColumnData[],
  title = 'Storage Change',
): ChartGroup | null {
  const cols = storageChangeColumns(storageCols);
  if (cols.length === 0) return null;
  return {
    title,
    data: { location: data.location, times: data.times, columns: cols },
    chartKind: 'storage',
  };
}

/** Detect budget type category from the type string. */
function detectCategory(budgetType: string): string {
  const l = budgetType.toLowerCase();
  if (l.includes('groundwater') || l.startsWith('gw')) return 'gw';
  if (l.includes('land') || l === 'lwu') return 'lwu';
  if (l.includes('root') || l === 'rootzone') return 'rootzone';
  if (l.includes('unsat') || l === 'unsaturated') return 'unsaturated';
  // stream_node must come before stream to avoid false match
  if (l === 'stream_node' || l.includes('stream_node') || l.includes('stream node')) return 'stream_node';
  if (l.includes('stream')) return 'stream';
  if (l.includes('diver')) return 'diversion';
  if (l.includes('lake')) return 'lake';
  if (l === 'small_watershed' || l.includes('small_watershed') || l.includes('small watershed')) return 'small_watershed';
  return 'other';
}

// ---------------------------------------------------------------------------
// GW budget classification
// ---------------------------------------------------------------------------

function classifyGW(data: BudgetData): ClassifiedBudget {
  const storageCols: BudgetColumnData[] = [];
  const cumSubsidenceCols: BudgetColumnData[] = [];
  const flowCols: BudgetColumnData[] = [];

  for (const col of data.columns) {
    if (isStorageColumn(col.name)) {
      storageCols.push(col);
    } else if (isCumulativeSubsidenceColumn(col.name)) {
      cumSubsidenceCols.push(col);
    } else {
      // Per-timestep subsidence stays in flow — it is a budget component
      // representing permanent storage loss due to subsidence.
      flowCols.push(col);
    }
  }

  const charts: ChartGroup[] = [];

  // Flow chart (includes per-timestep subsidence)
  if (flowCols.length > 0) {
    charts.push({
      title: 'Flow Components',
      data: { location: data.location, times: data.times, columns: flowCols },
      chartKind: 'flow',
    });
  }

  // Storage Change chart (End - Begin over all storage pairs)
  const gwStorage = storageChart(data, storageCols);
  if (gwStorage) charts.push(gwStorage);

  // Cumulative Subsidence chart (volumetric, shown as line)
  if (cumSubsidenceCols.length > 0) {
    charts.push({
      title: 'Cumulative Subsidence',
      data: { location: data.location, times: data.times, columns: cumSubsidenceCols },
      chartKind: 'cumulative_subsidence',
    });
  }

  // Fallback: if we only have storage/subsidence, return all as single chart
  if (charts.length === 0) {
    charts.push({
      title: `${data.location} Budget`,
      data,
      chartKind: 'flow',
    });
  }

  return { charts };
}

// ---------------------------------------------------------------------------
// Prefix-based classification (LWU / Root Zone)
// ---------------------------------------------------------------------------

const CATEGORY_PREFIXES = ['AG_', 'URB_', 'NRV_'] as const;
const CATEGORY_LABELS: Record<string, string> = {
  AG_: 'Agricultural',
  URB_: 'Urban',
  NRV_: 'Native/Riparian',
};

function classifyByPrefix(data: BudgetData): ClassifiedBudget {
  const charts: ChartGroup[] = [];

  for (const prefix of CATEGORY_PREFIXES) {
    const prefixCols = data.columns.filter((c) =>
      c.name.toUpperCase().startsWith(prefix),
    );
    if (prefixCols.length === 0) continue;

    const label = CATEGORY_LABELS[prefix] || prefix;

    // Split into areas vs volumes; storage goes to its own change chart
    const areaCols: BudgetColumnData[] = [];
    const volumeCols: BudgetColumnData[] = [];
    const storageCols: BudgetColumnData[] = [];

    for (const col of prefixCols) {
      if (isStorageColumn(col.name)) {
        storageCols.push(col);
      } else if (isAreaColumn(col.name)) {
        areaCols.push(col);
      } else {
        volumeCols.push(col);
      }
    }

    if (volumeCols.length > 0) {
      charts.push({
        title: `${label} Volumes`,
        data: { location: data.location, times: data.times, columns: volumeCols },
        chartKind: 'flow',
      });
    }

    const prefixStorage = storageChart(data, storageCols, `${label} Storage Change`);
    if (prefixStorage) charts.push(prefixStorage);

    if (areaCols.length > 0) {
      charts.push({
        title: `${label} Areas`,
        data: { location: data.location, times: data.times, columns: areaCols },
        chartKind: 'area',
      });
    }
  }

  // Handle any columns that don't match known prefixes
  const unprefixed = data.columns.filter(
    (c) =>
      !CATEGORY_PREFIXES.some((p) => c.name.toUpperCase().startsWith(p)) &&
      !isStorageColumn(c.name),
  );
  if (unprefixed.length > 0) {
    charts.push({
      title: 'Other',
      data: { location: data.location, times: data.times, columns: unprefixed },
      chartKind: 'flow',
    });
  }

  // Fallback if no charts produced
  if (charts.length === 0) {
    charts.push({
      title: `${data.location} Budget`,
      data,
      chartKind: 'flow',
    });
  }

  return { charts };
}

// ---------------------------------------------------------------------------
// Unsaturated budget: filter storage, keep flow
// ---------------------------------------------------------------------------

function classifyUnsaturated(data: BudgetData): ClassifiedBudget {
  const flowCols = data.columns.filter((c) => !isStorageColumn(c.name));
  const charts: ChartGroup[] = [
    {
      title: `${data.location} Unsaturated Zone`,
      data: { location: data.location, times: data.times, columns: flowCols },
      chartKind: 'flow',
    },
  ];
  const stor = storageChart(data, data.columns.filter((c) => isStorageColumn(c.name)));
  if (stor) charts.push(stor);
  return { charts };
}

// ---------------------------------------------------------------------------
// Simple pass-through (Stream / Lake)
// ---------------------------------------------------------------------------

function classifySimple(data: BudgetData, label: string): ClassifiedBudget {
  // Storage columns get their own change chart (lakes); flows stay together
  const cols = data.columns.filter((c) => !isStorageColumn(c.name));
  const charts: ChartGroup[] = [
    {
      title: `${data.location} ${label}`,
      data: { location: data.location, times: data.times, columns: cols.length > 0 ? cols : data.columns },
      chartKind: 'flow',
    },
  ];
  if (cols.length > 0) {
    const stor = storageChart(data, data.columns.filter((c) => isStorageColumn(c.name)));
    if (stor) charts.push(stor);
  }
  return { charts };
}

// ---------------------------------------------------------------------------
// Diversion budget: flow chart + balance stacked bar
// ---------------------------------------------------------------------------

/** Column names that form the diversion balance equation. */
const DIVERSION_BALANCE_COLS = [
  'actual diversion',
  'delivery',
  'recoverable loss',
  'non-recoverable loss',
];

function isDiversionBalanceCol(name: string): boolean {
  return DIVERSION_BALANCE_COLS.some((pat) => name.toLowerCase().includes(pat));
}

function classifyDiversion(data: BudgetData): ClassifiedBudget {
  const charts: ChartGroup[] = [];

  // All flow columns (no storage)
  const flowCols = data.columns.filter((c) => !isStorageColumn(c.name));
  if (flowCols.length > 0) {
    charts.push({
      title: `${data.location} Diversion`,
      data: { location: data.location, times: data.times, columns: flowCols },
      chartKind: 'flow',
    });
  }

  // Diversion balance chart with the 4 balance columns
  const balanceCols = data.columns.filter((c) => isDiversionBalanceCol(c.name));
  if (balanceCols.length >= 2) {
    charts.push({
      title: 'Diversion Balance',
      data: { location: data.location, times: data.times, columns: balanceCols },
      chartKind: 'diversion_balance',
    });
  }

  if (charts.length === 0) {
    charts.push({
      title: `${data.location} Diversion`,
      data,
      chartKind: 'flow',
    });
  }

  return { charts };
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

/**
 * Classify budget data into chart groups based on budget type.
 * Handles GW, LWU, Root Zone, Unsaturated, Stream, Diversion, Lake.
 */
export function classifyColumns(data: BudgetData, budgetType: string): ClassifiedBudget {
  const category = detectCategory(budgetType);

  switch (category) {
    case 'gw':
      return classifyGW(data);
    case 'lwu':
    case 'rootzone':
      return classifyByPrefix(data);
    case 'unsaturated':
      return classifyUnsaturated(data);
    case 'stream':
      return classifySimple(data, 'Stream');
    case 'stream_node':
      return classifySimple(data, 'Stream Node');
    case 'diversion':
      return classifyDiversion(data);
    case 'lake':
      return classifySimple(data, 'Lake');
    case 'small_watershed':
      return classifySimple(data, 'Small Watershed');
    default:
      return classifySimple(data, 'Budget');
  }
}

// Legacy export for backward compatibility — deprecated, use classifyColumns instead.
export type SplitBudgetData = ClassifiedBudget;
export function splitGWBudget(data: BudgetData, budgetType: string): ClassifiedBudget {
  return classifyColumns(data, budgetType);
}
