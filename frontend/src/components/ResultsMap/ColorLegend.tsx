/**
 * Color bar legend overlay for the results map.
 * Supports both sequential (Viridis) and diverging (red-white-blue) scales.
 */

import Box from '@mui/material/Box';
import Typography from '@mui/material/Typography';
import { VIRIDIS_COLORS } from './mapStyles';

/** Diverging palette: red → white → blue */
const DIVERGING_COLORS: [number, number, number][] = [
  [178, 24, 43],
  [214, 96, 77],
  [244, 165, 130],
  [253, 219, 199],
  [247, 247, 247],
  [209, 229, 240],
  [146, 197, 222],
  [67, 147, 195],
  [33, 102, 172],
];

interface ColorLegendProps {
  min: number;
  max: number;
  label?: string;
  diverging?: boolean;
  /** Sequential palette override (default Viridis) */
  palette?: [number, number, number][];
  /** Label formatter (default: 0 decimals, 1 when diverging) */
  format?: (v: number) => string;
  /** Value shown at the middle tick (e.g. geometric mean on a log scale) */
  midValue?: number;
  /** Distance from the bottom of the map in px (to stack legends) */
  bottom?: number;
}

export function ColorLegend({
  min, max, label = 'Head (ft)', diverging = false,
  palette: paletteOverride, format, midValue, bottom = 24,
}: ColorLegendProps) {
  const palette = diverging ? DIVERGING_COLORS : (paletteOverride ?? VIRIDIS_COLORS);
  const fmt = format ?? ((v: number) => v.toFixed(diverging ? 1 : 0));

  const stops = palette.map((c, i) => {
    const pct = (i / (palette.length - 1)) * 100;
    return `rgb(${c[0]},${c[1]},${c[2]}) ${pct}%`;
  }).join(', ');

  const midLabel = diverging ? '0' : fmt(midValue ?? (min + max) / 2);

  return (
    <Box
      sx={{
        position: 'absolute',
        bottom,
        left: 24,
        width: 240,
        bgcolor: 'rgba(255,255,255,0.9)',
        borderRadius: 1,
        p: 1.5,
        boxShadow: 2,
      }}
    >
      <Typography variant="caption" sx={{ fontWeight: 600, display: 'block', mb: 0.5 }}>
        {label}
      </Typography>
      <Box
        sx={{
          height: 12,
          borderRadius: 0.5,
          background: `linear-gradient(to right, ${stops})`,
        }}
      />
      <Box sx={{ display: 'flex', justifyContent: 'space-between', mt: 0.5 }}>
        <Typography variant="caption">{fmt(min)}</Typography>
        <Typography variant="caption">{midLabel}</Typography>
        <Typography variant="caption">{fmt(max)}</Typography>
      </Box>
    </Box>
  );
}
