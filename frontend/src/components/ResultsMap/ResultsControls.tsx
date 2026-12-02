/**
 * Right sidebar controls for the Results Map tab.
 * Time slider, layer select, color-by dropdown, overlay toggles,
 * basemap selector, head diff mode, cross-section tool, upload button.
 */

import { useRef, useState, useCallback, useEffect } from 'react';
import Box from '@mui/material/Box';
import Paper from '@mui/material/Paper';
import Typography from '@mui/material/Typography';
import Slider from '@mui/material/Slider';
import FormControlLabel from '@mui/material/FormControlLabel';
import Checkbox from '@mui/material/Checkbox';
import Select from '@mui/material/Select';
import MenuItem from '@mui/material/MenuItem';
import InputLabel from '@mui/material/InputLabel';
import FormControl from '@mui/material/FormControl';
import IconButton from '@mui/material/IconButton';
import Button from '@mui/material/Button';
import ButtonGroup from '@mui/material/ButtonGroup';
import Divider from '@mui/material/Divider';
import Alert from '@mui/material/Alert';
import PlayArrowIcon from '@mui/icons-material/PlayArrow';
import PauseIcon from '@mui/icons-material/Pause';
import UploadFileIcon from '@mui/icons-material/UploadFile';
import DownloadIcon from '@mui/icons-material/Download';
import CompareArrowsIcon from '@mui/icons-material/CompareArrows';
import DeleteIcon from '@mui/icons-material/Delete';
import List from '@mui/material/List';
import ListItem from '@mui/material/ListItem';
import ListItemText from '@mui/material/ListItemText';
import ListIcon from '@mui/icons-material/List';
import { useViewerStore } from '../../stores/viewerStore';
import {
  fetchObservations, deleteObservation,
  getExportHeadsCsvUrl, getExportMeshGeoJsonUrl,
  fetchDrawdownRange,
} from '../../api/client';
import type { RootZoneParamQuantity, RootZoneLandUse } from '../../api/client';
import { BASEMAPS, RZ_QUANTITY_LABELS } from './mapStyles';
import { UploadWizard } from '../Observations/UploadWizard';

interface ResultsControlsProps {
  nLayers: number;
}

export function ResultsControls({ nLayers }: ResultsControlsProps) {
  const {
    headTimestep, headTimes, headLayer,
    showGWLocations, showStreamLocations, showSubsidenceLocations,
    showTileDrainLocations,
    showSubregions, showStreamsOnMap, showWells, showNodes,
    showLakes, showBoundaryConditions,
    showSmallWatersheds, showDiversions,
    mapColorProperty, properties,
    isAnimating, resultsInfo, modelInfo,
    headDiffMode, headDiffTimestepA, headDiffTimestepB,
    crossSectionMode,
    compareMode, comparedLocationIds,
    animationSpeed, observations,
    selectedBasemap,
    subsidenceTimestep, subsidenceTimes, subsidenceLayer,
    isSubsidenceAnimating,
    drawdownReferenceTimestep,
    setDrawdownReferenceTimestep, setDrawdownGlobalRange,
    setHeadTimestep, setHeadLayer,
    setAnimationSpeed,
    setShowGWLocations, setShowStreamLocations, setShowSubsidenceLocations,
    setShowTileDrainLocations,
    setShowSubregions, setShowStreamsOnMap, setShowWells, setShowNodes,
    setShowLakes, setShowBoundaryConditions,
    setShowSmallWatersheds, setShowDiversions, setDiversionListOpen,
    setMapColorProperty,
    setIsAnimating, setObservations,
    setHeadDiffMode, setHeadDiffTimestepA, setHeadDiffTimestepB,
    setCrossSectionMode, setCrossSectionPoints, setCrossSectionData,
    setCompareMode, setComparedLocationIds,
    setSelectedBasemap,
    setSubsidenceTimestep, setSubsidenceLayer,
    setIsSubsidenceAnimating,
    transportSummary, showTransportDomains, showTransportSources,
    showConcentration, showParticlePaths,
    concentrationTimeIndex, concentrationLayer, concentrationLogScale,
    concentrationTimes, concentrationNLayers,
    setShowTransportDomains, setShowTransportSources,
    setShowConcentration, setShowParticlePaths,
    setConcentrationTimeIndex, setConcentrationLayer, setConcentrationLogScale,
    rzParamQuantity, rzParamLandUse, rzParamIndex, rzParamOptions,
    setRzParamQuantity, setRzParamLandUse, setRzParamIndex,
  } = useViewerStore();
  const [showTransportWarnings, setShowTransportWarnings] = useState(false);

  const animRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const subsAnimRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [wizardOpen, setWizardOpen] = useState(false);

  const nTimesteps = headTimes.length;
  const currentTime = headTimes[headTimestep] || '';
  const hasHeads = resultsInfo ? resultsInfo.n_head_timesteps > 0 : false;
  const hasSubsidenceSurface = resultsInfo?.has_subsidence_surface ?? false;
  const nSubsTimesteps = subsidenceTimes.length;
  const currentSubsTime = subsidenceTimes[subsidenceTimestep] || '';
  const hasStreams = modelInfo?.has_streams ?? false;
  const hasLakes = (modelInfo?.n_lakes ?? 0) > 0;

  // Format datetime for display
  const formatTime = (iso: string) => {
    if (!iso) return '';
    try {
      return new Date(iso).toLocaleDateString('en-US', {
        year: 'numeric', month: 'short', day: 'numeric',
      });
    } catch {
      return iso;
    }
  };

  // Animation control
  const toggleAnimation = useCallback(() => {
    if (isAnimating) {
      if (animRef.current) clearInterval(animRef.current);
      animRef.current = null;
      setIsAnimating(false);
    } else {
      setIsAnimating(true);
      animRef.current = setInterval(() => {
        setHeadTimestep(
          useViewerStore.getState().headTimestep + 1 >= nTimesteps
            ? 0
            : useViewerStore.getState().headTimestep + 1
        );
      }, animationSpeed);
    }
  }, [isAnimating, nTimesteps, setIsAnimating, setHeadTimestep, animationSpeed]);

  // Restart animation interval when speed changes during playback
  useEffect(() => {
    if (!isAnimating) return;
    if (animRef.current) clearInterval(animRef.current);
    animRef.current = setInterval(() => {
      setHeadTimestep(
        useViewerStore.getState().headTimestep + 1 >= nTimesteps
          ? 0
          : useViewerStore.getState().headTimestep + 1
      );
    }, animationSpeed);
    return () => {
      if (animRef.current) clearInterval(animRef.current);
    };
  }, [animationSpeed, isAnimating, nTimesteps, setHeadTimestep]);

  // Subsidence animation control
  const toggleSubsAnimation = useCallback(() => {
    if (isSubsidenceAnimating) {
      if (subsAnimRef.current) clearInterval(subsAnimRef.current);
      subsAnimRef.current = null;
      setIsSubsidenceAnimating(false);
    } else {
      setIsSubsidenceAnimating(true);
      subsAnimRef.current = setInterval(() => {
        setSubsidenceTimestep(
          useViewerStore.getState().subsidenceTimestep + 1 >= nSubsTimesteps
            ? 0
            : useViewerStore.getState().subsidenceTimestep + 1
        );
      }, animationSpeed);
    }
  }, [isSubsidenceAnimating, nSubsTimesteps, setIsSubsidenceAnimating, setSubsidenceTimestep, animationSpeed]);

  // Restart subsidence animation interval when speed changes
  useEffect(() => {
    if (!isSubsidenceAnimating) return;
    if (subsAnimRef.current) clearInterval(subsAnimRef.current);
    subsAnimRef.current = setInterval(() => {
      setSubsidenceTimestep(
        useViewerStore.getState().subsidenceTimestep + 1 >= nSubsTimesteps
          ? 0
          : useViewerStore.getState().subsidenceTimestep + 1
      );
    }, animationSpeed);
    return () => {
      if (subsAnimRef.current) clearInterval(subsAnimRef.current);
    };
  }, [animationSpeed, isSubsidenceAnimating, nSubsTimesteps, setSubsidenceTimestep]);

  useEffect(() => {
    return () => {
      if (animRef.current) clearInterval(animRef.current);
      if (subsAnimRef.current) clearInterval(subsAnimRef.current);
    };
  }, []);

  const layerOptions = Array.from({ length: nLayers }, (_, i) => i + 1);

  // Build color-by options: "Head" + "Subsidence" + available properties
  const colorOptions: Array<{ id: string; label: string; disabled?: boolean }> = [
    { id: 'head', label: hasHeads ? 'Head' : 'Head (no data)', disabled: !hasHeads },
  ];
  if (hasSubsidenceSurface) {
    colorOptions.push({ id: 'subsidence', label: 'Subsidence' });
  }
  if (hasHeads) {
    colorOptions.push({ id: 'drawdown', label: 'Drawdown' });
  }
  for (const prop of properties) {
    if (prop.id !== 'layer') {
      colorOptions.push({ id: prop.id, label: prop.name });
    }
  }
  if (rzParamOptions && rzParamOptions.land_uses.length > 0) {
    colorOptions.push({ id: 'rootzone_param', label: 'Root Zone Parameter' });
  }
  const rzCategories = rzParamOptions?.categories[rzParamLandUse] ?? [];

  // Transport overlay
  const solute = transportSummary?.solute ?? null;
  const particles = transportSummary?.particle_tracking ?? null;
  const hasConcOutput = !!solute?.output?.exists;
  const hasParticleOutput = !!particles?.output?.exists;
  const transportWarnings = transportSummary?.warnings ?? [];
  const nConcTimes = concentrationTimes.length;

  // Toggle cross-section tool
  const handleCrossSectionToggle = useCallback(() => {
    if (crossSectionMode) {
      setCrossSectionMode(false);
      setCrossSectionPoints([]);
      setCrossSectionData(null);
    } else {
      setCrossSectionMode(true);
      setCrossSectionPoints([]);
      setCrossSectionData(null);
    }
  }, [crossSectionMode, setCrossSectionMode, setCrossSectionPoints, setCrossSectionData]);

  return (
    <Paper
      elevation={2}
      sx={{ width: 280, p: 2, overflowY: 'auto', flexShrink: 0 }}
    >
      <Typography variant="subtitle2" gutterBottom>
        Results Controls
      </Typography>

      {/* Basemap selector */}
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
        Basemap
      </Typography>
      <ButtonGroup size="small" fullWidth sx={{ mb: 1.5 }}>
        {Object.entries(BASEMAPS).map(([key, bm]) => (
          <Button
            key={key}
            variant={selectedBasemap === key ? 'contained' : 'outlined'}
            onClick={() => setSelectedBasemap(key)}
            sx={{ textTransform: 'none', fontSize: 11, px: 0.5 }}
          >
            {bm.name}
          </Button>
        ))}
      </ButtonGroup>

      {/* Color By dropdown */}
      <FormControl fullWidth size="small" sx={{ mb: 2 }}>
        <InputLabel>Color By</InputLabel>
        <Select
          value={headDiffMode ? 'head' : mapColorProperty}
          label="Color By"
          onChange={(e) => {
            setMapColorProperty(e.target.value as string);
            if (headDiffMode) setHeadDiffMode(false);
          }}
          disabled={headDiffMode}
        >
          {colorOptions.map((opt) => (
            <MenuItem key={opt.id} value={opt.id} disabled={opt.disabled}>
              {opt.label}
            </MenuItem>
          ))}
        </Select>
      </FormControl>

      {/* Root zone parameter selectors */}
      {mapColorProperty === 'rootzone_param' && rzParamOptions && (
        <Box sx={{ mb: 2 }}>
          <FormControl fullWidth size="small" sx={{ mb: 1 }}>
            <InputLabel>Parameter</InputLabel>
            <Select
              value={rzParamQuantity}
              label="Parameter"
              onChange={(e) => setRzParamQuantity(e.target.value as RootZoneParamQuantity)}
            >
              {Object.entries(RZ_QUANTITY_LABELS).map(([id, label]) => (
                <MenuItem key={id} value={id}>{label}</MenuItem>
              ))}
            </Select>
          </FormControl>
          <FormControl fullWidth size="small" sx={{ mb: 1 }}>
            <InputLabel>Land Use</InputLabel>
            <Select
              value={rzParamOptions.land_uses.includes(rzParamLandUse) ? rzParamLandUse : ''}
              label="Land Use"
              onChange={(e) => setRzParamLandUse(e.target.value as RootZoneLandUse)}
            >
              {rzParamOptions.land_uses.map((lu) => (
                <MenuItem key={lu} value={lu}>{lu}</MenuItem>
              ))}
            </Select>
          </FormControl>
          {rzCategories.length > 1 && (
            <FormControl fullWidth size="small">
              <InputLabel>Category</InputLabel>
              <Select
                value={rzParamIndex < rzCategories.length ? rzParamIndex : 0}
                label="Category"
                onChange={(e) => setRzParamIndex(e.target.value as number)}
              >
                {rzCategories.map((code, i) => (
                  <MenuItem key={`${code}-${i}`} value={i}>{code}</MenuItem>
                ))}
              </Select>
            </FormControl>
          )}
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.5 }}>
            Values as IWFM uses them (defaults applied); grey = not defined
          </Typography>
        </Box>
      )}

      {/* Time Slider */}
      {hasHeads && nTimesteps > 0 && mapColorProperty === 'head' && !headDiffMode && (
        <Box sx={{ mb: 2 }}>
          <Typography variant="caption" color="text.secondary">
            Timestep: {formatTime(currentTime)}
          </Typography>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <IconButton size="small" onClick={toggleAnimation}>
              {isAnimating ? <PauseIcon /> : <PlayArrowIcon />}
            </IconButton>
            <Slider
              value={headTimestep}
              min={0}
              max={Math.max(0, nTimesteps - 1)}
              step={1}
              onChange={(_, v) => setHeadTimestep(v as number)}
              size="small"
            />
          </Box>
          <Typography variant="caption" color="text.secondary">
            {headTimestep + 1} / {nTimesteps}
          </Typography>
          <Box sx={{ mt: 0.5 }}>
            <Typography variant="caption" color="text.secondary">
              Speed: {animationSpeed}ms
            </Typography>
            <Slider
              value={animationSpeed}
              min={100}
              max={2000}
              step={100}
              onChange={(_, v) => setAnimationSpeed(v as number)}
              size="small"
              track="inverted"
            />
          </Box>
        </Box>
      )}

      {/* Subsidence Time Slider */}
      {hasSubsidenceSurface && nSubsTimesteps > 0 && mapColorProperty === 'subsidence' && (
        <Box sx={{ mb: 2 }}>
          <Typography variant="caption" color="text.secondary">
            Timestep: {formatTime(currentSubsTime)}
          </Typography>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <IconButton size="small" onClick={toggleSubsAnimation}>
              {isSubsidenceAnimating ? <PauseIcon /> : <PlayArrowIcon />}
            </IconButton>
            <Slider
              value={subsidenceTimestep}
              min={0}
              max={Math.max(0, nSubsTimesteps - 1)}
              step={1}
              onChange={(_, v) => setSubsidenceTimestep(v as number)}
              size="small"
            />
          </Box>
          <Typography variant="caption" color="text.secondary">
            {subsidenceTimestep + 1} / {nSubsTimesteps}
          </Typography>
          <Box sx={{ mt: 0.5 }}>
            <Typography variant="caption" color="text.secondary">
              Speed: {animationSpeed}ms
            </Typography>
            <Slider
              value={animationSpeed}
              min={100}
              max={2000}
              step={100}
              onChange={(_, v) => setAnimationSpeed(v as number)}
              size="small"
              track="inverted"
            />
          </Box>
          {/* Subsidence layer selector */}
          <FormControl fullWidth size="small" sx={{ mt: 1 }}>
            <InputLabel>Subsidence Layer</InputLabel>
            <Select
              value={subsidenceLayer}
              label="Subsidence Layer"
              onChange={(e) => setSubsidenceLayer(e.target.value as number)}
            >
              <MenuItem value={0}>Composite (all layers)</MenuItem>
              {layerOptions.map((l) => (
                <MenuItem key={l} value={l}>Layer {l}</MenuItem>
              ))}
            </Select>
          </FormControl>
        </Box>
      )}

      {/* Drawdown Time Slider */}
      {hasHeads && nTimesteps > 0 && mapColorProperty === 'drawdown' && (
        <Box sx={{ mb: 2 }}>
          <Typography variant="caption" color="text.secondary">
            Timestep: {formatTime(currentTime)}
          </Typography>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <IconButton size="small" onClick={toggleAnimation}>
              {isAnimating ? <PauseIcon /> : <PlayArrowIcon />}
            </IconButton>
            <Slider
              value={headTimestep}
              min={0}
              max={Math.max(0, nTimesteps - 1)}
              step={1}
              onChange={(_, v) => setHeadTimestep(v as number)}
              size="small"
            />
          </Box>
          <Typography variant="caption" color="text.secondary">
            {headTimestep + 1} / {nTimesteps}
          </Typography>
          <Box sx={{ mt: 1 }}>
            <Typography variant="caption" color="text.secondary">
              Reference: {formatTime(headTimes[drawdownReferenceTimestep] || '')}
            </Typography>
            <Slider
              value={drawdownReferenceTimestep}
              min={0}
              max={Math.max(0, nTimesteps - 1)}
              step={1}
              onChange={(_, v) => {
                setDrawdownReferenceTimestep(v as number);
                fetchDrawdownRange(v as number, headLayer)
                  .then((r) => setDrawdownGlobalRange(r.min, r.max))
                  .catch(() => {});
              }}
              size="small"
            />
          </Box>
          <Box sx={{ mt: 0.5 }}>
            <Typography variant="caption" color="text.secondary">
              Speed: {animationSpeed}ms
            </Typography>
            <Slider
              value={animationSpeed}
              min={100}
              max={2000}
              step={100}
              onChange={(_, v) => setAnimationSpeed(v as number)}
              size="small"
              track="inverted"
            />
          </Box>
        </Box>
      )}

      {/* Head Difference Mode */}
      {hasHeads && nTimesteps > 1 && (
        <>
          <FormControlLabel
            control={
              <Checkbox
                size="small"
                checked={headDiffMode}
                onChange={(_, c) => {
                  setHeadDiffMode(c);
                  if (c) setMapColorProperty('head');
                }}
              />
            }
            label={<Typography variant="body2">Head Difference</Typography>}
          />
          {headDiffMode && (
            <Box sx={{ pl: 1, mb: 1 }}>
              <Typography variant="caption" color="text.secondary">
                Timestep A: {formatTime(headTimes[headDiffTimestepA] || '')}
              </Typography>
              <Slider
                value={headDiffTimestepA}
                min={0}
                max={Math.max(0, nTimesteps - 1)}
                step={1}
                onChange={(_, v) => setHeadDiffTimestepA(v as number)}
                size="small"
              />
              <Typography variant="caption" color="text.secondary">
                Timestep B: {formatTime(headTimes[headDiffTimestepB] || '')}
              </Typography>
              <Slider
                value={headDiffTimestepB}
                min={0}
                max={Math.max(0, nTimesteps - 1)}
                step={1}
                onChange={(_, v) => setHeadDiffTimestepB(v as number)}
                size="small"
              />
              <Typography variant="caption" color="text.secondary">
                Shows B - A (blue=rise, red=drawdown)
              </Typography>
            </Box>
          )}
        </>
      )}

      {/* Layer selector */}
      <FormControl fullWidth size="small" sx={{ mb: 2 }}>
        <InputLabel>Layer</InputLabel>
        <Select
          value={headLayer}
          label="Layer"
          onChange={(e) => setHeadLayer(e.target.value as number)}
        >
          {layerOptions.map((l) => (
            <MenuItem key={l} value={l}>Layer {l}</MenuItem>
          ))}
        </Select>
      </FormControl>

      <Divider sx={{ my: 1 }} />

      {/* Unified Layers section (merged Map Overlays + Show Locations) */}
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
        Layers
      </Typography>
      <FormControlLabel
        control={<Checkbox size="small" checked={showSubregions} onChange={(_, c) => setShowSubregions(c)} />}
        label={<Typography variant="body2">Subregions</Typography>}
      />
      {hasStreams && (
        <FormControlLabel
          control={<Checkbox size="small" checked={showStreamsOnMap} onChange={(_, c) => setShowStreamsOnMap(c)} />}
          label={<Typography variant="body2">Streams</Typography>}
        />
      )}
      <FormControlLabel
        control={<Checkbox size="small" checked={showWells} onChange={(_, c) => setShowWells(c)} />}
        label={<Typography variant="body2">Wells</Typography>}
      />
      {hasLakes && (
        <FormControlLabel
          control={<Checkbox size="small" checked={showLakes} onChange={(_, c) => setShowLakes(c)} />}
          label={<Typography variant="body2">Lakes</Typography>}
        />
      )}
      <FormControlLabel
        control={<Checkbox size="small" checked={showBoundaryConditions} onChange={(_, c) => setShowBoundaryConditions(c)} />}
        label={<Typography variant="body2">Boundary Conditions</Typography>}
      />
      <FormControlLabel
        control={<Checkbox size="small" checked={showSmallWatersheds} onChange={(_, c) => setShowSmallWatersheds(c)} />}
        label={<Typography variant="body2">Small Watersheds</Typography>}
      />
      {hasStreams && (
        <Box sx={{ display: 'flex', alignItems: 'center' }}>
          <FormControlLabel
            control={<Checkbox size="small" checked={showDiversions} onChange={(_, c) => setShowDiversions(c)} />}
            label={<Typography variant="body2">Diversions</Typography>}
            sx={{ flex: 1 }}
          />
          {showDiversions && (
            <IconButton
              size="small"
              onClick={() => setDiversionListOpen(true)}
              title="Open diversion list"
            >
              <ListIcon fontSize="small" />
            </IconButton>
          )}
        </Box>
      )}
      <FormControlLabel
        control={<Checkbox size="small" checked={showNodes} onChange={(_, c) => setShowNodes(c)} />}
        label={<Typography variant="body2">GW Nodes</Typography>}
      />
      <FormControlLabel
        control={<Checkbox size="small" checked={showGWLocations} onChange={(_, c) => setShowGWLocations(c)} />}
        label={<Typography variant="body2">GW Hydrograph Locations</Typography>}
      />
      <FormControlLabel
        control={<Checkbox size="small" checked={showStreamLocations} onChange={(_, c) => setShowStreamLocations(c)} />}
        label={<Typography variant="body2">Stream Gage Locations</Typography>}
      />
      <FormControlLabel
        control={<Checkbox size="small" checked={showSubsidenceLocations} onChange={(_, c) => setShowSubsidenceLocations(c)} />}
        label={<Typography variant="body2">Subsidence Locations</Typography>}
      />
      <FormControlLabel
        control={<Checkbox size="small" checked={showTileDrainLocations} onChange={(_, c) => setShowTileDrainLocations(c)} />}
        label={<Typography variant="body2">Tile Drain Locations</Typography>}
      />

      {/* Transport overlay (IWFM 2026 transport component) */}
      {transportSummary && (
        <>
          <Divider sx={{ my: 1 }} />
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
            Transport
            {transportSummary.coupled !== undefined && (
              <> ({transportSummary.coupled ? 'coupled' : 'from saved flow'})</>
            )}
          </Typography>
          {transportWarnings.length > 0 && (
            <Alert
              severity="warning"
              sx={{ mb: 1, py: 0, '& .MuiAlert-message': { fontSize: 12 } }}
              action={transportWarnings.length > 1 ? (
                <Button
                  size="small"
                  color="inherit"
                  onClick={() => setShowTransportWarnings(!showTransportWarnings)}
                  sx={{ fontSize: 11, minWidth: 0 }}
                >
                  {showTransportWarnings ? 'Less' : 'All'}
                </Button>
              ) : undefined}
            >
              {showTransportWarnings || transportWarnings.length === 1
                ? transportWarnings.map((w, i) => <Box key={i} sx={{ mb: 0.5 }}>{w}</Box>)
                : `${transportWarnings.length} input warnings`}
            </Alert>
          )}
          {(solute?.domain || particles?.domain) && (
            <FormControlLabel
              control={<Checkbox size="small" checked={showTransportDomains} onChange={(_, c) => setShowTransportDomains(c)} />}
              label={<Typography variant="body2">Domains</Typography>}
            />
          )}
          {((solute?.sources?.length ?? 0) > 0 || (particles?.sources?.length ?? 0) > 0) && (
            <FormControlLabel
              control={<Checkbox size="small" checked={showTransportSources} onChange={(_, c) => setShowTransportSources(c)} />}
              label={
                <Typography variant="body2">
                  Sources
                  <Box component="span" sx={{ color: 'text.secondary', fontSize: 11 }}>
                    {' '}
                    {[
                      solute?.sources?.length ? `${solute.sources.length} solute` : '',
                      particles?.sources?.length ? `${particles.sources.length} particle` : '',
                    ].filter(Boolean).join(', ')}
                  </Box>
                </Typography>
              }
            />
          )}
          {hasParticleOutput && (
            <FormControlLabel
              control={<Checkbox size="small" checked={showParticlePaths} onChange={(_, c) => setShowParticlePaths(c)} />}
              label={<Typography variant="body2">Particle Paths ({particles?.track_type?.toLowerCase()})</Typography>}
            />
          )}
          {hasConcOutput && (
            <FormControlLabel
              control={<Checkbox size="small" checked={showConcentration} onChange={(_, c) => setShowConcentration(c)} />}
              label={<Typography variant="body2">Concentration</Typography>}
            />
          )}
          {solute && !hasConcOutput && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
              No concentration output found{solute.output?.name ? ` (${solute.output.name})` : ''}
            </Typography>
          )}
          {particles && !hasParticleOutput && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
              No particle tracking output found{particles.output?.name ? ` (${particles.output.name})` : ''}
            </Typography>
          )}
          {showConcentration && hasConcOutput && (
            <Box sx={{ pl: 1, mb: 1 }}>
              {nConcTimes > 0 && (
                <>
                  <Typography variant="caption" color="text.secondary">
                    Time: {concentrationTimes[Math.min(concentrationTimeIndex, nConcTimes - 1)]}
                    {' '}({Math.min(concentrationTimeIndex, nConcTimes - 1) + 1} / {nConcTimes})
                  </Typography>
                  <Slider
                    value={Math.min(concentrationTimeIndex, nConcTimes - 1)}
                    min={0}
                    max={Math.max(0, nConcTimes - 1)}
                    step={1}
                    onChange={(_, v) => setConcentrationTimeIndex(v as number)}
                    size="small"
                  />
                </>
              )}
              <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
                <FormControl size="small" sx={{ flex: 1 }}>
                  <InputLabel>Layer</InputLabel>
                  <Select
                    value={concentrationLayer}
                    label="Layer"
                    onChange={(e) => setConcentrationLayer(e.target.value as number)}
                  >
                    {Array.from({ length: Math.max(1, concentrationNLayers) }, (_, i) => i + 1).map((l) => (
                      <MenuItem key={l} value={l}>Layer {l}</MenuItem>
                    ))}
                  </Select>
                </FormControl>
                <ButtonGroup size="small">
                  <Button
                    variant={concentrationLogScale ? 'outlined' : 'contained'}
                    onClick={() => setConcentrationLogScale(false)}
                    sx={{ textTransform: 'none', fontSize: 11 }}
                  >
                    Linear
                  </Button>
                  <Button
                    variant={concentrationLogScale ? 'contained' : 'outlined'}
                    onClick={() => setConcentrationLogScale(true)}
                    sx={{ textTransform: 'none', fontSize: 11 }}
                  >
                    Log
                  </Button>
                </ButtonGroup>
              </Box>
            </Box>
          )}
        </>
      )}

      <Divider sx={{ my: 1 }} />

      {/* Cross-section tool */}
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
        Tools
      </Typography>
      <Button
        variant={crossSectionMode ? 'contained' : 'outlined'}
        size="small"
        color={crossSectionMode ? 'error' : 'primary'}
        onClick={handleCrossSectionToggle}
        fullWidth
        sx={{ mb: 1 }}
      >
        {crossSectionMode ? 'Cancel Cross-Section' : 'Draw Cross-Section'}
      </Button>

      {/* Compare mode toggle */}
      <Button
        variant={compareMode ? 'contained' : 'outlined'}
        size="small"
        color={compareMode ? 'warning' : 'primary'}
        startIcon={<CompareArrowsIcon />}
        onClick={() => {
          if (compareMode) {
            setCompareMode(false);
            setComparedLocationIds([]);
          } else {
            setCompareMode(true);
            setComparedLocationIds([]);
          }
        }}
        fullWidth
        sx={{ mb: 1 }}
      >
        {compareMode
          ? `Compare (${comparedLocationIds.length} selected)`
          : 'Compare Hydrographs'}
      </Button>

      {/* Upload observations wizard */}
      <Button
        variant="outlined"
        size="small"
        startIcon={<UploadFileIcon />}
        onClick={() => setWizardOpen(true)}
        fullWidth
        sx={{ mb: 1, textTransform: 'none' }}
      >
        Upload Observations
      </Button>

      <Divider sx={{ my: 1 }} />

      {/* Export buttons */}
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
        Export
      </Typography>
      {hasHeads && (
        <Button
          variant="outlined"
          size="small"
          startIcon={<DownloadIcon />}
          component="a"
          href={getExportHeadsCsvUrl(headTimestep, headLayer)}
          download
          fullWidth
          sx={{ mb: 0.5, textTransform: 'none' }}
        >
          Heads CSV
        </Button>
      )}
      <Button
        variant="outlined"
        size="small"
        startIcon={<DownloadIcon />}
        component="a"
        href={getExportMeshGeoJsonUrl(headLayer)}
        download
        fullWidth
        sx={{ mb: 0.5, textTransform: 'none' }}
      >
        Mesh GeoJSON
      </Button>

      {/* Observation list */}
      {observations.length > 0 && (
        <Box sx={{ mt: 1 }}>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
            Uploaded Observations ({observations.length})
          </Typography>
          <List dense disablePadding>
            {observations.map((obs) => (
              <ListItem
                key={obs.id}
                disablePadding
                secondaryAction={
                  <IconButton
                    edge="end"
                    size="small"
                    onClick={async () => {
                      try {
                        await deleteObservation(obs.id);
                        const updated = await fetchObservations();
                        setObservations(updated);
                      } catch (err) {
                        console.error('Delete failed:', err);
                      }
                    }}
                  >
                    <DeleteIcon fontSize="small" />
                  </IconButton>
                }
              >
                <ListItemText
                  primary={obs.filename}
                  secondary={`${obs.n_records} records`}
                  primaryTypographyProps={{ variant: 'body2', noWrap: true }}
                  secondaryTypographyProps={{ variant: 'caption' }}
                />
              </ListItem>
            ))}
          </List>
        </Box>
      )}

      <UploadWizard open={wizardOpen} onClose={() => setWizardOpen(false)} />
    </Paper>
  );
}
