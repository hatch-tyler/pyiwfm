/**
 * react-plotly.js `Plot` with a compact layout on narrow screens.
 *
 * Below the `md` breakpoint the floating mode bar is hidden (it covers the
 * title on a phone), fonts and margins shrink, and a date axis loses its
 * "Date" title (it collides with a legend below the plot). Wide screens get
 * the layout unchanged.
 */

import BasePlot from 'react-plotly.js';
import type { PlotParams } from 'react-plotly.js';
import { useIsNarrow } from './useIsNarrow';

type Layout = NonNullable<PlotParams['layout']>;
type Axis = NonNullable<Layout['xaxis']>;

const DATE_TITLES = new Set(['date', 'time', 'date/time']);

function axisTitleText(axis: Axis | undefined): string | undefined {
  const t = axis?.title;
  if (typeof t === 'string') return t;
  return t?.text;
}

function compactAxis(axis: Axis | undefined, dropDateTitle: boolean): Axis | undefined {
  if (!axis) return axis;
  const text = axisTitleText(axis);
  if (text === undefined) return { ...axis, tickfont: { size: 10, ...axis.tickfont } };
  if (dropDateTitle && DATE_TITLES.has(text.trim().toLowerCase())) {
    return { ...axis, title: { text: '' }, tickfont: { size: 10, ...axis.tickfont } };
  }
  const title = typeof axis.title === 'string' ? { text: axis.title } : axis.title;
  return {
    ...axis,
    title: { ...title, font: { size: 11, ...title?.font } },
    tickfont: { size: 10, ...axis.tickfont },
  };
}

function compactLayout(layout: Layout): Layout {
  const m = layout.margin ?? {};
  const title =
    typeof layout.title === 'string'
      ? { text: layout.title, font: { size: 12 } }
      : layout.title
        ? { ...layout.title, font: { ...layout.title.font, size: 12 } }
        : layout.title;
  const out: Layout = {
    ...layout,
    margin: {
      ...m,
      l: Math.min(m.l ?? 80, 48),
      r: Math.min(m.r ?? 80, layout.yaxis2 ? 48 : 12),
      t: Math.min(m.t ?? 100, title ? 32 : 12),
      b: Math.min(m.b ?? 80, 64),
    },
  };
  // Only touch keys the chart sets: an explicit `yaxis2: undefined` makes
  // Plotly draw an empty plot.
  if (title) out.title = title;
  if (layout.xaxis) out.xaxis = compactAxis(layout.xaxis, true);
  if (layout.yaxis) out.yaxis = compactAxis(layout.yaxis, false);
  if (layout.yaxis2) out.yaxis2 = compactAxis(layout.yaxis2, false);
  if (layout.legend) out.legend = { ...layout.legend, font: { size: 10, ...layout.legend.font } };
  return out;
}

export default function Plot(props: PlotParams) {
  const narrow = useIsNarrow();
  if (!narrow) return <BasePlot {...props} />;
  return (
    <BasePlot
      {...props}
      layout={compactLayout(props.layout ?? {})}
      config={{ ...props.config, displayModeBar: false }}
    />
  );
}
