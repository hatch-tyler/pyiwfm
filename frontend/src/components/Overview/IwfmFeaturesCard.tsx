/**
 * Overview card: IWFM 2026.0.1848 / IWFM fork features the model uses,
 * the minimum IWFM build it needs, and compatibility warnings.
 */

import { useState, useEffect } from 'react';
import Box from '@mui/material/Box';
import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import Typography from '@mui/material/Typography';
import Chip from '@mui/material/Chip';
import Button from '@mui/material/Button';
import Alert from '@mui/material/Alert';
import Collapse from '@mui/material/Collapse';
import { fetchIwfmFeatures } from '../../api/client';
import type { IwfmFeaturesResponse } from '../../api/client';

const WARNINGS_PREVIEW = 2;

export function IwfmFeaturesCard() {
  const [data, setData] = useState<IwfmFeaturesResponse | null>(null);
  const [showUnused, setShowUnused] = useState(false);
  const [showAllWarnings, setShowAllWarnings] = useState(false);

  useEffect(() => {
    fetchIwfmFeatures().then(setData).catch(() => {}); // optional card
  }, []);

  if (!data) return null;

  const used = data.features.filter((f) => f.detected);
  const unused = data.features.filter((f) => !f.detected);
  const warnings = data.warnings;
  const shownWarnings = showAllWarnings ? warnings : warnings.slice(0, WARNINGS_PREVIEW);

  return (
    <Card variant="outlined">
      <CardContent>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.5, gap: 1 }}>
          <Typography variant="subtitle1">IWFM Version Features</Typography>
          <Chip
            label={data.minimum_iwfm ? `Needs ${data.minimum_iwfm}` : 'Any IWFM'}
            color={data.minimum_iwfm ? 'warning' : 'default'}
            size="small"
          />
        </Box>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1 }}>
          Inputs added in IWFM 2026.0.1848 or the IWFM fork. A model that uses one
          runs only with that IWFM build or later.
        </Typography>

        {used.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No IWFM 2026 or fork features detected.
          </Typography>
        ) : (
          used.map((f) => (
            <Box key={f.key} sx={{ mb: 0.75 }}>
              <Typography variant="body2">
                <strong>{f.label}</strong>
                {f.detail && (
                  <Box component="span" sx={{ color: 'text.secondary' }}>: {f.detail}</Box>
                )}
              </Typography>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                {f.where ? `${f.where} · ` : ''}needs {f.requires}
              </Typography>
            </Box>
          ))
        )}

        {unused.length > 0 && (
          <>
            <Button size="small" sx={{ px: 0, minWidth: 0 }} onClick={() => setShowUnused(!showUnused)}>
              {showUnused ? 'Hide' : 'Show'} {unused.length} other {unused.length === 1 ? 'feature' : 'features'} (not used)
            </Button>
            <Collapse in={showUnused}>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
                Checked, but not used by this model:
              </Typography>
              {unused.map((f) => (
                <Typography key={f.key} variant="caption" color="text.disabled" sx={{ display: 'block' }}>
                  {f.label} ({f.requires}{f.where ? `; ${f.where}` : ''})
                </Typography>
              ))}
            </Collapse>
          </>
        )}

        {warnings.length > 0 && (
          <Alert severity="warning" sx={{ mt: 1, py: 0, '& .MuiAlert-message': { fontSize: 12 } }}>
            {shownWarnings.map((w, i) => (
              <Box key={i} sx={{ mb: 0.5 }}>{w}</Box>
            ))}
            {warnings.length > WARNINGS_PREVIEW && (
              <Button
                size="small"
                color="inherit"
                sx={{ px: 0, minWidth: 0, fontSize: 11 }}
                onClick={() => setShowAllWarnings(!showAllWarnings)}
              >
                {showAllWarnings ? 'Show fewer' : `Show all ${warnings.length} warnings`}
              </Button>
            )}
          </Alert>
        )}
      </CardContent>
    </Card>
  );
}
