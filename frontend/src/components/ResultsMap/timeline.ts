/**
 * One time line for every time series on the Results Map.
 *
 * Heads, subsidence, concentrations and particle paths each have their own
 * output times (heads monthly, transport yearly, ...). The map keeps a single
 * current time; each series shows its latest output at or before it.
 */

import { useMemo } from 'react';
import { useViewerStore } from '../../stores/viewerStore';

/** IWFM time stamp `MM/DD/YYYY_HH:MM` (24:00 = next day 00:00) or ISO; local time, ms. */
export function parseModelTime(s: string): number {
  const m = /^(\d{1,2})\/(\d{1,2})\/(\d{4})_(\d{1,2}):(\d{2})/.exec(s.trim());
  if (m) {
    const [, mo, d, y, h, mi] = m.map(Number);
    // Date() rolls hour 24 over to the next day
    return new Date(y, mo - 1, d, h, mi).getTime();
  }
  return new Date(s).getTime();
}

/** Same format as the head time slider: "Oct 1, 1990". */
export function formatModelTime(t: number | string): string {
  const ms = typeof t === 'number' ? t : parseModelTime(t);
  if (!Number.isFinite(ms)) return typeof t === 'string' ? t : '';
  return new Date(ms).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' });
}

/** Index of the last time at or before *t* in ascending *times*, or -1. */
export function lastAtOrBefore(times: number[], t: number): number {
  let lo = 0;
  let hi = times.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= t) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
}

export function toEpochs(times: string[]): number[] {
  return times.map(parseModelTime);
}

export interface Timeline {
  /** Ascending, unique times of every active series (ms) */
  times: number[];
  /** Current time (ms), or null when there is no time series */
  current: number | null;
  /** Slider index of the current time */
  index: number;
  headTimes: number[];
  subsidenceTimes: number[];
  concentrationTimes: number[];
  particleTimes: number[];
}

/** The map's shared time line, built from the series loaded in the store. */
export function useTimeline(): Timeline {
  const {
    headTimes, subsidenceTimes, concentrationTimes, particleTimes,
    showConcentration, showParticlePaths, timelineTime,
  } = useViewerStore();

  const head = useMemo(() => toEpochs(headTimes), [headTimes]);
  const subs = useMemo(() => toEpochs(subsidenceTimes), [subsidenceTimes]);
  const conc = useMemo(() => toEpochs(concentrationTimes), [concentrationTimes]);
  const part = useMemo(() => toEpochs(particleTimes), [particleTimes]);

  const times = useMemo(() => {
    const all = [
      ...head,
      ...subs,
      ...(showConcentration ? conc : []),
      ...(showParticlePaths ? part : []),
    ].filter(Number.isFinite);
    return Array.from(new Set(all)).sort((a, b) => a - b);
  }, [head, subs, conc, part, showConcentration, showParticlePaths]);

  const current = times.length === 0 ? null : (timelineTime ?? times[0]);
  const index = current === null ? 0 : Math.max(0, lastAtOrBefore(times, current));

  return {
    times,
    current,
    index,
    headTimes: head,
    subsidenceTimes: subs,
    concentrationTimes: conc,
    particleTimes: part,
  };
}
