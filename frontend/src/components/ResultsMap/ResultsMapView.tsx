/**
 * Results Map tab: 2D map with head contours, clickable locations, time slider.
 * Uses deck.gl over a MapLibre GL JS basemap.
 *
 * Layers (bottom to top):
 *   1. Mesh choropleth (head values, property, or head diff)
 *   2. Lake polygons
 *   3. Subregion boundary outlines
 *   4. Stream network lines
 *   5. Boundary condition markers
 *   6. Well markers
 *   7. GW node markers
 *   8. Hydrograph location markers (GW, stream, subsidence)
 *   9. Small watershed nodes + arcs
 *  10. Diversion arcs
 *  11. Transport: model domains, sources, particle paths (concentration
 *      cells are drawn just above the mesh)
 *  12. Cross-section line (when tool is active)
 */

import { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { useTimeline, lastAtOrBefore, toEpochs, formatModelTime } from './timeline';
import Box from '@mui/material/Box';
import Typography from '@mui/material/Typography';
import CircularProgress from '@mui/material/CircularProgress';
import { Map } from 'react-map-gl/maplibre';
import DeckGL from '@deck.gl/react';
import {
  GeoJsonLayer, ScatterplotLayer, TextLayer, LineLayer, PolygonLayer, PathLayer,
} from '@deck.gl/layers';
import { PathStyleExtension } from '@deck.gl/extensions';
import type { PickingInfo, Layer } from '@deck.gl/core';
import 'maplibre-gl/dist/maplibre-gl.css';

import { useViewerStore } from '../../stores/viewerStore';
import {
  fetchMeshGeoJSON, fetchHeadsByElement, fetchHeadTimes, fetchHeadRange,
  fetchHydrographLocations, fetchHydrograph,
  fetchSubregions, fetchStreamGeoJSON, fetchWells,
  fetchPropertyMap, fetchElementDetail,
  fetchBoundaryConditions, fetchHeadDiff,
  fetchLakesGeoJSON, fetchLakeRating,
  fetchCrossSectionJSON, fetchCrossSectionHeads,
  fetchSmallWatersheds, fetchDiversions, fetchDiversionDetail,
  fetchReachProfile, fetchHydrographsMulti,
  fetchMeshNodes, fetchStreamNodeRating,
  fetchSubsidenceByElement, fetchSubsidenceTimes, fetchSubsidenceRange,
  fetchDrawdownByElement, fetchDrawdownRange,
  fetchTransportSummary, fetchTransportConcentration, fetchTransportParticles,
  fetchRootZoneParameterMap,
  fetchRootZoneParameterOptions,
} from '../../api/client';
import type {
  HydrographLocation, HydrographData, WellInfo,
  BCNodeInfo, SmallWatershedData, SmallWatershed, SmallWatershedGWNode,
  DiversionArc, MeshNodeInfo, CrossSectionHeadData,
  ConcentrationFrame, ConcentrationCell, ParticlePathsResponse, ParticlePath,
} from '../../api/client';
import {
  interpolateColor, interpolateDivergingColor,
  LAKE_FILL_COLOR, LAKE_OUTLINE_COLOR, BC_COLORS,
  DIVERSION_SOURCE_COLOR, DIVERSION_SELECTED_COLOR,
  DIVERSION_DELIVERY_FILL, DIVERSION_DELIVERY_OUTLINE,
  WATERSHED_MARKER_COLOR, WATERSHED_SELECTED_COLOR,
  WATERSHED_GW_PERC_COLOR, WATERSHED_GW_BASEFLOW_COLOR,
  WATERSHED_DEST_COLOR,
  CONCENTRATION_COLORS, interpolatePalette,
  TRANSPORT_DOMAIN_COLOR, PARTICLE_DOMAIN_COLOR,
  SOLUTE_SOURCE_COLOR, PARTICLE_SOURCE_COLOR, PARTICLE_PATH_COLOR,
  RZ_QUANTITY_LABELS, formatValue,
  getBasemapStyle,
} from './mapStyles';
import { ResultsControls } from './ResultsControls';
import { HydrographChart } from './HydrographChart';
import { ColorLegend } from './ColorLegend';
import { ElementDetailPanel } from './ElementDetailPanel';
import { CrossSectionChart } from './CrossSectionChart';
import { LakeRatingChart } from './LakeRatingChart';
import { ReachProfileChart } from './ReachProfileChart';
import { StreamNodeRatingChart } from './StreamNodeRatingChart';
import { ComparisonChart } from './ComparisonChart';
import { DiversionPanel } from './DiversionPanel';
import { WatershedDetailPanel } from './WatershedDetailPanel';
import { useObservationOverlay } from '../Observations/ObservationOverlay';

/** Root zone land uses in probing order */

/** Log-scale floor for concentrations: this many decades below the maximum */
const CONC_LOG_DECADES = 4;

interface ViewState {
  longitude: number;
  latitude: number;
  zoom: number;
  pitch: number;
  bearing: number;
}

/** A particle's position at the map's current time */
interface ParticleHead {
  id: number;
  position: [number, number];
  time: string;
  layer: number;
}

export function ResultsMapView() {
  const {
    modelInfo, resultsInfo, properties,
    headTimestep, headLayer,
    selectedLocation, selectedHydrograph,
    showGWLocations, showStreamLocations, showSubsidenceLocations, showTileDrainLocations,
    showSubregions, showStreamsOnMap, showWells, showNodes,
    showLakes, showBoundaryConditions,
    showSmallWatersheds, showDiversions,
    mapColorProperty, elementDetail,
    headDiffMode, headDiffTimestepA, headDiffTimestepB,
    crossSectionMode, crossSectionPoints, crossSectionData,
    selectedLakeRating,
    compareMode, comparedLocationIds,
    selectedReachProfile,
    selectedStreamNodeRating,
    selectedWatershedId, selectedWatershedDetail,
    selectedDiversionId, diversionDetail, diversionListOpen,
    isAnimating, isSubsidenceAnimating,
    subsidenceTimestep, subsidenceLayer,
    subsidenceGlobalMin, subsidenceGlobalMax,
    drawdownReferenceTimestep,
    drawdownGlobalMin, drawdownGlobalMax,
    selectedBasemap,
    headGlobalMin, headGlobalMax,
    setHeadGlobalRange,
    setDrawdownGlobalRange,
    setSubsidenceTimes, setSubsidenceGlobalRange,
    setHeadTimes, setSelectedLocation, setSelectedHydrograph,
    setSelectedElement, setElementDetail,
    setSelectedWatershedId, setSelectedWatershedDetail,
    setCrossSectionPoints, setCrossSectionData,
    setSelectedLakeRating,
    setSelectedReachProfile,
    setSelectedStreamNodeRating,
    setSelectedDiversionId, setDiversionDetail, setDiversionListOpen,
    addComparedLocationId,
    setMapColorProperty,
    transportSummary, showTransportDomains, showTransportSources,
    showConcentration, showParticlePaths,
    concentrationTimeIndex, concentrationLayer, concentrationLogScale,
    setTransportSummary, setConcentrationTimes,
    concentrationTimes, concentrationUnit,
    setHeadTimestep, setSubsidenceTimestep, setConcentrationTimeIndex, setParticleTimes,
    rzParamQuantity, rzParamLandUse, rzParamIndex, rzParamOptions,
    setRzParamOptions, setRzParamLandUse,
  } = useViewerStore();

  // Observation overlay data for hydrograph chart
  const observationData = useObservationOverlay();

  // One time slider for every series: each shows its latest output at or
  // before the shared time (concentrations: none before their first output).
  const {
    current: timelineNow,
    headTimes: tlHeadTimes,
    subsidenceTimes: tlSubsTimes,
    concentrationTimes: tlConcTimes,
  } = useTimeline();
  const subsAnimating = isAnimating || isSubsidenceAnimating;
  useEffect(() => {
    const t = timelineNow;
    if (t === null) return;
    const st = useViewerStore.getState();
    if (tlHeadTimes.length > 0) {
      const i = Math.max(0, lastAtOrBefore(tlHeadTimes, t));
      if (i !== st.headTimestep) setHeadTimestep(i);
    }
    if (tlSubsTimes.length > 0) {
      const i = Math.max(0, lastAtOrBefore(tlSubsTimes, t));
      if (i !== st.subsidenceTimestep) setSubsidenceTimestep(i);
    }
    if (tlConcTimes.length > 0) {
      const i = lastAtOrBefore(tlConcTimes, t);
      if (i !== st.concentrationTimeIndex) setConcentrationTimeIndex(i);
    }
  }, [timelineNow, tlHeadTimes, tlSubsTimes, tlConcTimes,
      setHeadTimestep, setSubsidenceTimestep, setConcentrationTimeIndex]);

  // Local state
  const [geojson, setGeojson] = useState<GeoJSON.FeatureCollection | null>(null);
  const [headValues, setHeadValues] = useState<number[] | null>(null);
  const [headMin, setHeadMin] = useState(0);
  const [headMax, setHeadMax] = useState(1);
  const [locations, setLocations] = useState<{
    gw: HydrographLocation[];
    stream: HydrographLocation[];
    subsidence: HydrographLocation[];
    tile_drain: HydrographLocation[];
  }>({ gw: [], stream: [], subsidence: [], tile_drain: [] });
  const [loading, setLoading] = useState(true);
  const [viewState, setViewState] = useState<ViewState>({
    longitude: -121.5, latitude: 37.5, zoom: 7, pitch: 0, bearing: 0,
  });
  const [tooltip, setTooltip] = useState<{ x: number; y: number; text: string } | null>(null);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Overlay data
  const [subregionGeoJSON, setSubregionGeoJSON] = useState<GeoJSON.FeatureCollection | null>(null);
  const [streamGeoJSON, setStreamGeoJSON] = useState<GeoJSON.FeatureCollection | null>(null);
  const [wellData, setWellData] = useState<WellInfo[]>([]);
  const [nodeData, setNodeData] = useState<MeshNodeInfo[]>([]);
  const [lakeGeoJSON, setLakeGeoJSON] = useState<GeoJSON.FeatureCollection | null>(null);
  const [bcData, setBcData] = useState<BCNodeInfo[]>([]);
  const [watershedData, setWatershedData] = useState<SmallWatershedData | null>(null);
  const [diversionData, setDiversionData] = useState<DiversionArc[]>([]);
  const [comparisonSeries, setComparisonSeries] = useState<HydrographData[]>([]);
  const [crossSectionHeadData, setCrossSectionHeadData] = useState<CrossSectionHeadData | null>(null);

  // Property map data (for non-head coloring)
  const [propertyValues, setPropertyValues] = useState<number[] | null>(null);
  const [propertyMin, setPropertyMin] = useState(0);
  const [propertyMax, setPropertyMax] = useState(1);
  const [propertyMeta, setPropertyMeta] = useState<{
    name: string; units: string; log_scale: boolean;
  } | null>(null);

  // Subsidence surface data
  const [subsidenceValues, setSubsidenceValues] = useState<number[] | null>(null);
  const [subsidenceMin, setSubsidenceMin] = useState(0);
  const [subsidenceMax, setSubsidenceMax] = useState(0);

  // Drawdown data
  const [drawdownValues, setDrawdownValues] = useState<number[] | null>(null);
  const [drawdownMin, setDrawdownMin] = useState(0);
  const [drawdownMax, setDrawdownMax] = useState(0);

  // Head difference data
  const [diffValues, setDiffValues] = useState<(number | null)[] | null>(null);
  const [diffMin, setDiffMin] = useState(0);
  const [diffMax, setDiffMax] = useState(0);

  // Root zone parameter colouring (aligned to mesh GeoJSON features)
  const [rzValues, setRzValues] = useState<number[] | null>(null);
  const [rzMin, setRzMin] = useState(0);
  const [rzMax, setRzMax] = useState(1);

  // Transport overlay data
  const [concFrame, setConcFrame] = useState<ConcentrationFrame | null>(null);
  const [particleData, setParticleData] = useState<ParticlePathsResponse | null>(null);
  const concCacheRef = useRef<Record<string, ConcentrationFrame>>({});
  const CONC_CACHE_LIMIT = 40;

  // Head data cache for animation prefetching (keyed by "timestep:layer")
  type HeadCacheEntry = { values: number[]; min: number; max: number };
  const headCacheRef = useRef<Record<string, HeadCacheEntry>>({});
  const HEAD_CACHE_LIMIT = 50;

  // Subsidence data cache
  type SubsCacheEntry = { values: number[]; min: number; max: number };
  const subsCacheRef = useRef<Record<string, SubsCacheEntry>>({});
  const SUBS_CACHE_LIMIT = 50;

  // Drawdown data cache
  type DrawdownCacheEntry = { values: number[]; min: number; max: number };
  const drawdownCacheRef = useRef<Record<string, DrawdownCacheEntry>>({});

  const nLayers = modelInfo?.n_layers ?? 1;
  const hasHeads = resultsInfo ? resultsInfo.n_head_timesteps > 0 : false;
  const hasSubsidenceSurface = resultsInfo?.has_subsidence_surface ?? false;
  const colorByHead = mapColorProperty === 'head' && !headDiffMode;
  const colorBySubsidence = mapColorProperty === 'subsidence';
  const colorByDrawdown = mapColorProperty === 'drawdown';
  const colorByDiff = headDiffMode;
  const colorByRzParam = mapColorProperty === 'rootzone_param' && !headDiffMode;
  const hasConcentrationOutput = !!transportSummary?.solute?.output?.exists;
  const hasParticleOutput = !!transportSummary?.particle_tracking?.output?.exists;

  // Basemap style (string URL for vector, object for raster)
  const mapStyle = useMemo(
    () => getBasemapStyle(selectedBasemap),
    [selectedBasemap],
  );

  // Head fallback: if no head data available and property is 'head', switch to first property
  useEffect(() => {
    if (!hasHeads && mapColorProperty === 'head' && properties.length > 0) {
      const fallback = properties.find(p => p.id !== 'layer');
      if (fallback) {
        setMapColorProperty(fallback.id);
      }
    }
  }, [hasHeads, mapColorProperty, properties, setMapColorProperty]);

  // Load mesh GeoJSON + head times + hydrograph locations on mount
  useEffect(() => {
    const load = async () => {
      setLoading(true);
      try {
        const geo = await fetchMeshGeoJSON(headLayer);
        setGeojson(geo);

        // Center the map on the model extent
        if (geo.features.length > 0) {
          let lngSum = 0, latSum = 0, count = 0;
          for (const f of geo.features) {
            const coords = (f.geometry as GeoJSON.Polygon).coordinates[0];
            for (const c of coords) {
              lngSum += c[0];
              latSum += c[1];
              count++;
            }
          }
          if (count > 0) {
            setViewState(prev => ({
              ...prev,
              longitude: lngSum / count,
              latitude: latSum / count,
              zoom: 8,
            }));
          }
        }

        // Load head times
        if (hasHeads) {
          try {
            const ht = await fetchHeadTimes();
            setHeadTimes(ht.times);
          } catch { /* no head data */ }
        }

        // Load subsidence times
        if (hasSubsidenceSurface) {
          try {
            const st = await fetchSubsidenceTimes();
            setSubsidenceTimes(st.times);
          } catch { /* no subsidence data */ }
        }

        // Load hydrograph locations
        try {
          const locs = await fetchHydrographLocations();
          setLocations(locs);
        } catch { /* no locations */ }
      } catch (err) {
        console.error('Failed to load mesh GeoJSON:', err);
      }
      setLoading(false);
    };
    load();
  }, [headLayer, hasHeads, hasSubsidenceSurface, setHeadTimes, setSubsidenceTimes]);

  // Load overlay data on mount (with error logging)
  useEffect(() => {
    fetchSubregions().then(setSubregionGeoJSON).catch(e => console.warn('Subregions fetch:', e));
    fetchStreamGeoJSON().then(setStreamGeoJSON).catch(e => console.warn('Streams fetch:', e));
    fetchWells().then(resp => setWellData(resp.wells)).catch(e => console.warn('Wells fetch:', e));
    fetchMeshNodes().then(resp => setNodeData(resp.nodes)).catch(e => console.warn('Nodes fetch:', e));
    fetchLakesGeoJSON().then(setLakeGeoJSON).catch(e => console.warn('Lakes fetch:', e));
    fetchBoundaryConditions().then(resp => setBcData(resp.nodes)).catch(e => console.warn('BCs fetch:', e));
    fetchSmallWatersheds().then(setWatershedData).catch(e => console.warn('Watersheds fetch:', e));
    fetchDiversions().then(resp => setDiversionData(resp.diversions)).catch(e => console.warn('Diversions fetch:', e));
  }, []);

  // Load comparison hydrographs when comparedLocationIds change
  useEffect(() => {
    if (!compareMode || comparedLocationIds.length === 0) {
      setComparisonSeries([]);
      return;
    }
    fetchHydrographsMulti('gw', comparedLocationIds)
      .then(resp => setComparisonSeries(resp.series))
      .catch(() => setComparisonSeries([]));
  }, [compareMode, comparedLocationIds]);

  // Clear head cache and fetch global range when layer changes
  useEffect(() => {
    headCacheRef.current = {};
    setHeadGlobalRange(null, null);
    if (hasHeads) {
      fetchHeadRange(headLayer, 50)
        .then(range => {
          setHeadGlobalRange(range.min, range.max);
        })
        .catch(() => {
          setHeadGlobalRange(null, null);
        });
    }
  }, [headLayer, hasHeads, setHeadGlobalRange]);

  // Load per-element head values when timestep changes — only when coloring by head.
  // Uses fetchHeadsByElement (vertex-averaged) so values align 1:1 with GeoJSON features.
  // Cache avoids refetching, and prefetches next timestep when animating.
  useEffect(() => {
    if (!hasHeads || !colorByHead) return;

    const cacheKey = `${headTimestep}:${headLayer}`;
    const cached = headCacheRef.current[cacheKey];

    if (cached) {
      // Use cached data immediately
      setHeadValues(cached.values);
      setHeadMin(cached.min);
      setHeadMax(cached.max);
    } else if (isAnimating) {
      // During animation: fetch immediately (no debounce) to avoid timer
      // cleanup race conditions between rapid timestep changes
      const ts = headTimestep;
      const ly = headLayer;
      fetchHeadsByElement(ts, ly).then(data => {
        const vals = data.values as number[];
        const lo = data.min;
        const hi = data.max;
        const cache = headCacheRef.current;
        const keys = Object.keys(cache);
        if (keys.length >= HEAD_CACHE_LIMIT) {
          delete cache[keys[0]];
        }
        const key = `${ts}:${ly}`;
        cache[key] = { values: vals, min: lo, max: hi };
        setHeadValues(vals);
        setHeadMin(lo);
        setHeadMax(hi);
      }).catch(() => {});
    } else {
      // Manual slider scrubbing: debounce to avoid rapid fetches
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(async () => {
        try {
          const data = await fetchHeadsByElement(headTimestep, headLayer);
          const vals = data.values as number[];

          // Use server-computed min/max (2nd–98th percentile)
          const lo = data.min;
          const hi = data.max;

          // Store in cache (evict oldest if at limit)
          const cache = headCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= HEAD_CACHE_LIMIT) {
            delete cache[keys[0]];
          }
          cache[cacheKey] = { values: vals, min: lo, max: hi };

          setHeadValues(vals);
          setHeadMin(lo);
          setHeadMax(hi);
        } catch {
          // Head data not available for this timestep
        }
      }, 200);
    }

    // Prefetch next timestep when animating
    if (isAnimating && headTimestep < (resultsInfo?.n_head_timesteps ?? 0) - 1) {
      const nextTs = headTimestep + 1;
      const nextKey = `${nextTs}:${headLayer}`;
      if (!headCacheRef.current[nextKey]) {
        fetchHeadsByElement(nextTs, headLayer).then(data => {
          const vals = data.values as number[];
          const lo = data.min;
          const hi = data.max;
          const cache = headCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= HEAD_CACHE_LIMIT) {
            delete cache[keys[0]];
          }
          cache[nextKey] = { values: vals, min: lo, max: hi };
        }).catch(() => {});
      }
    }

    return () => {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
    };
  }, [headTimestep, headLayer, hasHeads, colorByHead, isAnimating, resultsInfo]);

  // Clear subsidence cache and fetch global range when layer changes
  useEffect(() => {
    subsCacheRef.current = {};
    setSubsidenceGlobalRange(null, null);
    if (hasSubsidenceSurface) {
      fetchSubsidenceRange(subsidenceLayer, 50)
        .then(range => {
          setSubsidenceGlobalRange(range.min, range.max);
        })
        .catch(() => {
          setSubsidenceGlobalRange(null, null);
        });
    }
  }, [subsidenceLayer, hasSubsidenceSurface, setSubsidenceGlobalRange]);

  // Load per-element subsidence values when timestep changes
  useEffect(() => {
    if (!hasSubsidenceSurface || !colorBySubsidence) return;

    const cacheKey = `${subsidenceTimestep}:${subsidenceLayer}`;
    const cached = subsCacheRef.current[cacheKey];

    if (cached) {
      setSubsidenceValues(cached.values);
      setSubsidenceMin(cached.min);
      setSubsidenceMax(cached.max);
    } else if (subsAnimating) {
      const ts = subsidenceTimestep;
      const ly = subsidenceLayer;
      fetchSubsidenceByElement(ts, ly).then(data => {
        const vals = data.values as number[];
        const lo = data.min;
        const hi = data.max;
        const cache = subsCacheRef.current;
        const keys = Object.keys(cache);
        if (keys.length >= SUBS_CACHE_LIMIT) {
          delete cache[keys[0]];
        }
        cache[`${ts}:${ly}`] = { values: vals, min: lo, max: hi };
        setSubsidenceValues(vals);
        setSubsidenceMin(lo);
        setSubsidenceMax(hi);
      }).catch(() => {});
    } else {
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(async () => {
        try {
          const data = await fetchSubsidenceByElement(subsidenceTimestep, subsidenceLayer);
          const vals = data.values as number[];
          const lo = data.min;
          const hi = data.max;
          const cache = subsCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= SUBS_CACHE_LIMIT) {
            delete cache[keys[0]];
          }
          cache[cacheKey] = { values: vals, min: lo, max: hi };
          setSubsidenceValues(vals);
          setSubsidenceMin(lo);
          setSubsidenceMax(hi);
        } catch {
          // Subsidence data not available
        }
      }, 200);
    }

    // Prefetch next timestep when animating
    if (subsAnimating && subsidenceTimestep < (resultsInfo?.n_subsidence_timesteps ?? 0) - 1) {
      const nextTs = subsidenceTimestep + 1;
      const nextKey = `${nextTs}:${subsidenceLayer}`;
      if (!subsCacheRef.current[nextKey]) {
        fetchSubsidenceByElement(nextTs, subsidenceLayer).then(data => {
          const vals = data.values as number[];
          const lo = data.min;
          const hi = data.max;
          const cache = subsCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= SUBS_CACHE_LIMIT) {
            delete cache[keys[0]];
          }
          cache[nextKey] = { values: vals, min: lo, max: hi };
        }).catch(() => {});
      }
    }

    return () => {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
    };
  }, [subsidenceTimestep, subsidenceLayer, hasSubsidenceSurface, colorBySubsidence, subsAnimating, resultsInfo]);

  // Fetch drawdown global range when drawdown mode activates or reference changes
  useEffect(() => {
    if (!colorByDrawdown || !hasHeads) return;
    fetchDrawdownRange(drawdownReferenceTimestep, headLayer)
      .then((r) => setDrawdownGlobalRange(r.min, r.max))
      .catch(() => {});
  }, [colorByDrawdown, drawdownReferenceTimestep, headLayer, hasHeads, setDrawdownGlobalRange]);

  // Clear drawdown cache when reference timestep or layer changes
  useEffect(() => {
    drawdownCacheRef.current = {};
  }, [drawdownReferenceTimestep, headLayer]);

  // Load drawdown by element
  useEffect(() => {
    if (!hasHeads || !colorByDrawdown) return;

    const cacheKey = `${headTimestep}:${drawdownReferenceTimestep}:${headLayer}`;
    const cached = drawdownCacheRef.current[cacheKey];

    if (cached) {
      setDrawdownValues(cached.values);
      setDrawdownMin(cached.min);
      setDrawdownMax(cached.max);
    } else if (isAnimating) {
      const ts = headTimestep;
      const ref = drawdownReferenceTimestep;
      const ly = headLayer;
      fetchDrawdownByElement(ts, ref, ly).then(data => {
        const vals = data.values.map(v => v ?? NaN);
        const lo = data.min;
        const hi = data.max;
        const cache = drawdownCacheRef.current;
        const keys = Object.keys(cache);
        if (keys.length >= HEAD_CACHE_LIMIT) {
          delete cache[keys[0]];
        }
        cache[`${ts}:${ref}:${ly}`] = { values: vals, min: lo, max: hi };
        setDrawdownValues(vals);
        setDrawdownMin(lo);
        setDrawdownMax(hi);
      }).catch(() => {});
    } else {
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(async () => {
        try {
          const data = await fetchDrawdownByElement(headTimestep, drawdownReferenceTimestep, headLayer);
          const vals = data.values.map(v => v ?? NaN);
          const lo = data.min;
          const hi = data.max;
          const cache = drawdownCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= HEAD_CACHE_LIMIT) {
            delete cache[keys[0]];
          }
          cache[cacheKey] = { values: vals, min: lo, max: hi };
          setDrawdownValues(vals);
          setDrawdownMin(lo);
          setDrawdownMax(hi);
        } catch {
          // Drawdown data not available
        }
      }, 200);
    }

    // Prefetch next timestep when animating
    if (isAnimating && headTimestep < (resultsInfo?.n_head_timesteps ?? 0) - 1) {
      const nextTs = headTimestep + 1;
      const nextKey = `${nextTs}:${drawdownReferenceTimestep}:${headLayer}`;
      if (!drawdownCacheRef.current[nextKey]) {
        fetchDrawdownByElement(nextTs, drawdownReferenceTimestep, headLayer).then(data => {
          const vals = data.values.map(v => v ?? NaN);
          const lo = data.min;
          const hi = data.max;
          const cache = drawdownCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= HEAD_CACHE_LIMIT) {
            delete cache[keys[0]];
          }
          cache[nextKey] = { values: vals, min: lo, max: hi };
        }).catch(() => {});
      }
    }

    return () => {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
    };
  }, [headTimestep, drawdownReferenceTimestep, headLayer, hasHeads, colorByDrawdown, isAnimating, resultsInfo]);

  // Load property map when coloring by a non-head property
  useEffect(() => {
    if (colorByHead || colorByDiff || colorBySubsidence || colorByDrawdown || colorByRzParam) {
      setPropertyValues(null);
      setPropertyMeta(null);
      return;
    }

    const loadProperty = async () => {
      try {
        const resp = await fetchPropertyMap(mapColorProperty, headLayer);
        const vals = resp.features.map(
          f => (f.properties as Record<string, unknown>)?.value as number ?? NaN
        );
        setPropertyValues(vals);
        setPropertyMin(resp.metadata.min);
        setPropertyMax(resp.metadata.max);
        setPropertyMeta({
          name: resp.metadata.name,
          units: resp.metadata.units,
          log_scale: resp.metadata.log_scale,
        });
      } catch (err) {
        console.error('Failed to load property map:', err);
        setPropertyValues(null);
      }
    };
    loadProperty();
  }, [mapColorProperty, headLayer, colorByHead, colorByDiff, colorBySubsidence, colorByDrawdown, colorByRzParam]);

  // Transport summary (null when the model has no transport component)
  useEffect(() => {
    fetchTransportSummary()
      .then(s => setTransportSummary(s.available ? s : null))
      .catch(() => setTransportSummary(null));
  }, [setTransportSummary]);

  // Which root zone land uses have v4.x parameter data
  useEffect(() => {
    let cancelled = false;
    fetchRootZoneParameterOptions()
      .then((opts) => {
        if (cancelled) return;
        if (opts.land_uses.length === 0) {
          setRzParamOptions(null);
          return;
        }
        setRzParamOptions({ land_uses: opts.land_uses, categories: opts.categories });
        const current = useViewerStore.getState().rzParamLandUse;
        if (!opts.land_uses.includes(current)) setRzParamLandUse(opts.land_uses[0]);
      })
      .catch(() => { if (!cancelled) setRzParamOptions(null); });
    return () => { cancelled = true; };
  }, [setRzParamOptions, setRzParamLandUse]);

  // Load root zone parameter values when colouring by them
  useEffect(() => {
    if (!colorByRzParam || !geojson) {
      setRzValues(null);
      return;
    }
    let cancelled = false;
    fetchRootZoneParameterMap(rzParamQuantity, rzParamLandUse, rzParamIndex)
      .then(resp => {
        if (cancelled) return;
        const byId: Record<number, number> = {};
        resp.element_ids.forEach((eid, i) => {
          const v = resp.values[i];
          byId[eid] = v === null ? NaN : v;
        });
        const vals = geojson.features.map(f => {
          const eid = (f.properties as Record<string, unknown>)?.element_id as number;
          return byId[eid] ?? NaN;
        });
        setRzValues(vals);
        setRzMin(resp.min ?? 0);
        setRzMax(resp.max ?? 1);
      })
      .catch(err => {
        if (cancelled) return;
        console.warn('Root zone parameter map:', err);
        setRzValues(null);
      });
    return () => { cancelled = true; };
  }, [colorByRzParam, geojson, rzParamQuantity, rzParamLandUse, rzParamIndex]);

  // Load one concentration frame (time, layer) on demand, with a small cache
  useEffect(() => {
    if (!showConcentration || !hasConcentrationOutput) {
      setConcFrame(null);
      return;
    }
    // The output times arrive with the first frame. Until then fetch the
    // first output only to learn them; the shared time slider then picks
    // the frame (or none, before the first output).
    const timesKnown = concentrationTimes.length > 0;
    if (timesKnown && concentrationTimeIndex < 0) {
      setConcFrame(null);
      return;
    }
    const fetchIndex = timesKnown ? concentrationTimeIndex : 0;
    const key = `${fetchIndex}:${concentrationLayer}`;
    const cached = concCacheRef.current[key];
    if (cached && timesKnown) {
      setConcFrame(cached);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      fetchTransportConcentration(fetchIndex, concentrationLayer)
        .then(frame => {
          const cache = concCacheRef.current;
          const keys = Object.keys(cache);
          if (keys.length >= CONC_CACHE_LIMIT) delete cache[keys[0]];
          cache[key] = frame;
          if (cancelled) return;
          if (timesKnown) setConcFrame(frame);
          setConcentrationTimes(frame.times, frame.n_layers);
        })
        .catch(err => {
          if (!cancelled) {
            console.warn('Concentration fetch:', err);
            setConcFrame(null);
          }
        });
    }, 150);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [showConcentration, hasConcentrationOutput, concentrationTimeIndex, concentrationLayer,
      concentrationTimes.length, setConcentrationTimes]);

  // Load particle paths once when first shown
  useEffect(() => {
    if (!showParticlePaths || !hasParticleOutput || particleData) return;
    fetchTransportParticles()
      .then((data) => {
        setParticleData(data);
        setParticleTimes(data.times);
      })
      .catch(err => console.warn('Particle paths fetch:', err));
  }, [showParticlePaths, hasParticleOutput, particleData, setParticleTimes]);

  // Particle paths up to the shared time, and where each particle is then
  const particleEpochs = useMemo(
    () => (particleData ? particleData.particles.map((p) => toEpochs(p.times)) : []),
    [particleData],
  );
  const particlesNow = useMemo(() => {
    if (!particleData) return { paths: [] as ParticlePath[], heads: [] as ParticleHead[] };
    const t = timelineNow;
    const paths: ParticlePath[] = [];
    const heads: ParticleHead[] = [];
    particleData.particles.forEach((p, k) => {
      const n = t === null ? p.path.length : lastAtOrBefore(particleEpochs[k], t) + 1;
      if (n <= 0) return;
      if (n >= 2) {
        paths.push(n === p.path.length ? p : { ...p, path: p.path.slice(0, n), times: p.times.slice(0, n) });
      }
      heads.push({ id: p.id, position: p.path[n - 1], time: p.times[n - 1], layer: p.layers[n - 1] });
    });
    return { paths, heads };
  }, [particleData, particleEpochs, timelineNow]);

  // Load head difference data
  useEffect(() => {
    if (!headDiffMode || !hasHeads) {
      setDiffValues(null);
      return;
    }
    const loadDiff = async () => {
      try {
        const resp = await fetchHeadDiff(headDiffTimestepA, headDiffTimestepB, headLayer);
        setDiffValues(resp.values);
        setDiffMin(resp.min);
        setDiffMax(resp.max);
      } catch (err) {
        console.error('Failed to load head diff:', err);
        setDiffValues(null);
      }
    };
    loadDiff();
  }, [headDiffMode, headDiffTimestepA, headDiffTimestepB, headLayer, hasHeads]);

  // Re-fetch cross-section head data when timestep changes
  useEffect(() => {
    if (!crossSectionData || !hasHeads || crossSectionPoints.length < 2) {
      return;
    }
    const pts = crossSectionPoints;
    fetchCrossSectionHeads(
      pts[0].lng, pts[0].lat,
      pts[1].lng, pts[1].lat,
      headTimestep,
    )
      .then(setCrossSectionHeadData)
      .catch(() => setCrossSectionHeadData(null));
  }, [headTimestep, crossSectionData, crossSectionPoints, hasHeads]);

  // Click handler for hydrograph locations
  const handleLocationClick = useCallback(async (loc: HydrographLocation, type: string) => {
    setSelectedLocation({ id: loc.id, type: type as 'gw' | 'stream' | 'subsidence' });
    try {
      const data: HydrographData = await fetchHydrograph(type, loc.id);
      setSelectedHydrograph(data);
    } catch (err) {
      console.error('Failed to load hydrograph:', err);
      setSelectedHydrograph(null);
    }
    // For stream locations, also try to fetch rating curve
    if (type === 'stream') {
      try {
        const rating = await fetchStreamNodeRating(loc.id);
        setSelectedStreamNodeRating(rating);
      } catch {
        setSelectedStreamNodeRating(null);
      }
    } else {
      setSelectedStreamNodeRating(null);
    }
  }, [setSelectedLocation, setSelectedHydrograph, setSelectedStreamNodeRating]);

  // Click handler for mesh elements
  const handleElementClick = useCallback(async (elemId: number) => {
    setSelectedElement(elemId);
    try {
      const detail = await fetchElementDetail(elemId);
      setElementDetail(detail);
    } catch (err) {
      console.error('Failed to load element detail:', err);
      setElementDetail(null);
    }
  }, [setSelectedElement, setElementDetail]);

  // Click handler for lake features
  const handleLakeClick = useCallback(async (lakeId: number) => {
    try {
      const rating = await fetchLakeRating(lakeId);
      setSelectedLakeRating(rating);
    } catch {
      // Lake may not have a rating curve
      setSelectedLakeRating(null);
    }
  }, [setSelectedLakeRating]);

  // Click handler for stream reach profiles
  const handleReachClick = useCallback(async (reachId: number) => {
    try {
      const profile = await fetchReachProfile(reachId);
      setSelectedReachProfile(profile);
    } catch {
      setSelectedReachProfile(null);
    }
  }, [setSelectedReachProfile]);

  // Click handler for diversion dots
  const handleDiversionClick = useCallback(async (divId: number) => {
    setSelectedDiversionId(divId);
    setDiversionListOpen(true);
    try {
      const detail = await fetchDiversionDetail(divId);
      setDiversionDetail(detail);
    } catch {
      setDiversionDetail(null);
    }
  }, [setSelectedDiversionId, setDiversionListOpen, setDiversionDetail]);

  // Click handler for watershed markers
  const handleWatershedClick = useCallback((ws: SmallWatershed) => {
    setSelectedWatershedId(ws.id);
    setSelectedWatershedDetail(ws);
  }, [setSelectedWatershedId, setSelectedWatershedDetail]);

  // Map click handler for cross-section tool
  const handleMapClick = useCallback(async (info: PickingInfo) => {
    if (!crossSectionMode) return;
    if (!info.coordinate) return;

    const [lng, lat] = info.coordinate;
    const pts = [...crossSectionPoints, { lng, lat }];

    if (pts.length >= 2) {
      // We have two points — fetch cross-section geometry and head data
      setCrossSectionPoints(pts.slice(0, 2));
      try {
        const data = await fetchCrossSectionJSON(
          pts[0].lng, pts[0].lat,
          pts[1].lng, pts[1].lat,
        );
        setCrossSectionData(data);

        // Also fetch head data at current timestep
        if (hasHeads) {
          try {
            const heads = await fetchCrossSectionHeads(
              pts[0].lng, pts[0].lat,
              pts[1].lng, pts[1].lat,
              headTimestep,
            );
            setCrossSectionHeadData(heads);
          } catch {
            setCrossSectionHeadData(null);
          }
        }
      } catch (err) {
        console.error('Failed to load cross-section:', err);
        setCrossSectionData(null);
        setCrossSectionHeadData(null);
      }
    } else {
      setCrossSectionPoints(pts);
      setCrossSectionData(null);
      setCrossSectionHeadData(null);
    }
  }, [crossSectionMode, crossSectionPoints, setCrossSectionPoints, setCrossSectionData, hasHeads, headTimestep]);

  // Build deck.gl layers
  const layers = useMemo(() => {
    const result: Layer[] = [];

    // Determine which color values/range to use
    const useSubsColor = colorBySubsidence && subsidenceValues !== null;
    const useDrawdownColor = colorByDrawdown && drawdownValues !== null;
    const useRzColor = colorByRzParam && rzValues !== null;
    const usePropertyColor = !colorByHead && !colorByDiff && !useSubsColor && !useDrawdownColor && !colorByRzParam && propertyValues !== null;
    const useDiffColor = colorByDiff && diffValues !== null;
    const activeValues = useDiffColor
      ? (diffValues as number[])
      : useRzColor
        ? rzValues
      : colorByRzParam
        ? null
      : useDrawdownColor
        ? drawdownValues
        : useSubsColor
          ? subsidenceValues
          : usePropertyColor
            ? propertyValues
            : headValues;
    // Use global range when available (fixed scale across animation);
    // fall back to per-frame range.
    const activeMin = useDiffColor ? diffMin
      : useRzColor ? rzMin
      : useDrawdownColor ? (drawdownGlobalMin ?? drawdownMin)
      : useSubsColor ? (subsidenceGlobalMin ?? subsidenceMin)
      : usePropertyColor ? propertyMin
      : (headGlobalMin ?? headMin);
    const activeMax = useDiffColor ? diffMax
      : useRzColor ? rzMax
      : useDrawdownColor ? (drawdownGlobalMax ?? drawdownMax)
      : useSubsColor ? (subsidenceGlobalMax ?? subsidenceMax)
      : usePropertyColor ? propertyMax
      : (headGlobalMax ?? headMax);
    const isLogScale = usePropertyColor && propertyMeta?.log_scale;

    // Symmetric range for diverging scale
    const diffAbsMax = Math.max(Math.abs(diffMin), Math.abs(diffMax));
    const subsAbsMax = Math.max(
      Math.abs(subsidenceGlobalMin ?? subsidenceMin),
      Math.abs(subsidenceGlobalMax ?? subsidenceMax),
    );
    const drawdownAbsMax = Math.max(
      Math.abs(drawdownGlobalMin ?? drawdownMin),
      Math.abs(drawdownGlobalMax ?? drawdownMax),
    );

    // Build element_id → feature index map for value lookups.
    // GeoJSON features and per-element value arrays are both in sorted
    // element-ID order, so feature index == value array index.  We also
    // build a reverse map for tooltip hover lookups.
    const elemIdToIdx: Record<number, number> = {};
    if (geojson) {
      geojson.features.forEach((f, i) => {
        const eid = (f.properties as Record<string, unknown>)?.element_id as number;
        if (eid != null) elemIdToIdx[eid] = i;
      });
    }

    // 1. Mesh colored by head values, property, or head difference
    if (geojson) {
      result.push(new GeoJsonLayer({
        id: 'mesh-layer',
        data: geojson,
        filled: true,
        stroked: true,
        lineWidthMinPixels: 0.5,
        getLineColor: [100, 100, 100, 80],
        getFillColor: (_f: GeoJSON.Feature, { index }: { index: number }) => {
          if (!activeValues) return [200, 200, 200, 100] as [number, number, number, number];
          const idx = index;
          if (idx < 0 || idx >= activeValues.length) return [200, 200, 200, 100] as [number, number, number, number];
          const val = activeValues[idx];
          if (val === null || val === undefined || isNaN(val as number)) {
            return [200, 200, 200, 50] as [number, number, number, number];
          }
          if (!useDiffColor && !useDrawdownColor && (val as number) < -9000) {
            return [200, 200, 200, 50] as [number, number, number, number];
          }

          if (useDiffColor || useSubsColor || useDrawdownColor) {
            // Diverging scale for diff, subsidence, and drawdown
            const absMax = useDiffColor ? diffAbsMax : useDrawdownColor ? drawdownAbsMax : subsAbsMax;
            const t = absMax > 0 ? ((val as number) + absMax) / (2 * absMax) : 0.5;
            return interpolateDivergingColor(t);
          }

          let t: number;
          if (isLogScale && activeMin > 0 && activeMax > 0) {
            const logMin = Math.log10(activeMin);
            const logMax = Math.log10(activeMax);
            t = logMax > logMin ? (Math.log10(Math.max(val as number, activeMin)) - logMin) / (logMax - logMin) : 0.5;
          } else {
            t = activeMax > activeMin ? ((val as number) - activeMin) / (activeMax - activeMin) : 0.5;
          }
          return interpolateColor(t);
        },
        pickable: true,
        onHover: (info: PickingInfo) => {
          if (info.object && activeValues) {
            const props = (info.object as GeoJSON.Feature).properties as Record<string, unknown>;
            const elemId = (props?.element_id as number) ?? 0;
            const idx = elemIdToIdx[elemId] ?? -1;
            const val = idx >= 0 && idx < activeValues.length ? activeValues[idx] : null;
            const label = useDiffColor ? 'Head Diff' : useSubsColor ? 'Subsidence' : useRzColor ? (RZ_QUANTITY_LABELS[rzParamQuantity] ?? rzParamQuantity) : colorByHead ? 'Head' : (propertyMeta?.name ?? mapColorProperty);
            const units = useDiffColor ? 'ft' : useSubsColor ? 'ft' : useRzColor ? '' : colorByHead ? 'ft' : (propertyMeta?.units ?? '');
            const valText = useRzColor ? formatValue(val as number) : (val as number)?.toFixed(1);
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `Element ${elemId}${val !== null && !isNaN(val as number) ? ` | ${label}: ${valText} ${units}` : ''}`,
            });
          } else {
            setTooltip(null);
          }
        },
        onClick: (info: PickingInfo) => {
          if (crossSectionMode) return; // Let map click handler handle it
          if (info.object) {
            const props = (info.object as GeoJSON.Feature).properties as Record<string, unknown>;
            const elemId = props?.element_id as number;
            if (elemId) handleElementClick(elemId);
          }
        },
        updateTriggers: {
          getFillColor: [activeValues, activeMin, activeMax, isLogScale, useDiffColor, diffAbsMax, useSubsColor, subsAbsMax],
        },
      }));
    }

    // 1b. Transport concentration cells (non-zero cells of one layer/time)
    if (showConcentration && concFrame && concFrame.cells.length > 0) {
      const cMax = concFrame.max_value > 0 ? concFrame.max_value : 1;
      const logMax = Math.log10(cMax);
      const logMin = logMax - CONC_LOG_DECADES;
      const frameLayer = concFrame.layer;
      result.push(new PolygonLayer<ConcentrationCell>({
        id: 'transport-concentration',
        data: concFrame.cells,
        getPolygon: (d) => d.polygon,
        filled: true,
        stroked: false,
        getFillColor: (d) => {
          const t = concentrationLogScale
            ? (Math.log10(Math.max(d.value, 10 ** logMin)) - logMin) / (logMax - logMin)
            : d.value / cMax;
          return interpolatePalette(CONCENTRATION_COLORS, t, 210);
        },
        pickable: true,
        onHover: (info: PickingInfo<ConcentrationCell>) => {
          if (info.object) {
            const c = info.object;
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `Concentration ${formatValue(c.value)} | cell (${c.ix}, ${c.iy}) | layer ${frameLayer}`,
            });
          } else {
            setTooltip(null);
          }
        },
        updateTriggers: {
          getFillColor: [concentrationLogScale, cMax],
        },
      }));
    }

    // 2. Lake polygons
    if (showLakes && lakeGeoJSON && lakeGeoJSON.features.length > 0) {
      result.push(new GeoJsonLayer({
        id: 'lake-polygons',
        data: lakeGeoJSON,
        filled: true,
        stroked: true,
        lineWidthMinPixels: 2,
        getFillColor: LAKE_FILL_COLOR,
        getLineColor: LAKE_OUTLINE_COLOR,
        pickable: true,
        onHover: (info: PickingInfo) => {
          if (info.object) {
            const props = (info.object as GeoJSON.Feature).properties as Record<string, unknown>;
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `${props?.name ?? 'Lake'} (${props?.n_elements ?? '?'} elements)`,
            });
          }
        },
        onClick: (info: PickingInfo) => {
          if (info.object) {
            const props = (info.object as GeoJSON.Feature).properties as Record<string, unknown>;
            const lakeId = props?.lake_id as number;
            if (lakeId && props?.has_rating) handleLakeClick(lakeId);
          }
        },
      }));

      // Lake name labels
      const lakeLabelData = lakeGeoJSON.features
        .map(f => {
          const props = f.properties as Record<string, unknown>;
          const centroid = props?.centroid as [number, number];
          if (!centroid) return null;
          return { position: centroid, text: (props?.name as string) ?? '' };
        })
        .filter(Boolean) as Array<{ position: [number, number]; text: string }>;

      if (lakeLabelData.length > 0) {
        result.push(new TextLayer({
          id: 'lake-labels',
          data: lakeLabelData,
          getPosition: (d: { position: [number, number] }) => d.position,
          getText: (d: { text: string }) => d.text,
          getSize: 12,
          getColor: [20, 60, 140, 220],
          fontWeight: 'bold' as unknown as number,
          getTextAnchor: 'middle' as const,
          getAlignmentBaseline: 'center' as const,
          pickable: false,
        }));
      }
    }

    // 3. Subregion boundaries
    if (showSubregions && subregionGeoJSON && subregionGeoJSON.features.length > 0) {
      result.push(new GeoJsonLayer({
        id: 'subregion-boundaries',
        data: subregionGeoJSON,
        filled: false,
        stroked: true,
        lineWidthMinPixels: 3,
        getLineColor: [80, 80, 80, 200],
        getDashArray: [8, 4],
        dashJustified: true,
        extensions: [new PathStyleExtension({ dash: true })],
        pickable: false,
      }));

      // Subregion name labels
      const labelData = subregionGeoJSON.features
        .map(f => {
          const props = f.properties as Record<string, unknown>;
          const centroid = props?.centroid as [number, number];
          if (!centroid) return null;
          return { position: centroid, text: (props?.name as string) ?? '' };
        })
        .filter(Boolean) as Array<{ position: [number, number]; text: string }>;

      if (labelData.length > 0) {
        result.push(new TextLayer({
          id: 'subregion-labels',
          data: labelData,
          getPosition: (d: { position: [number, number] }) => d.position,
          getText: (d: { text: string }) => d.text,
          getSize: 14,
          getColor: [40, 40, 40, 220],
          fontWeight: 'bold' as unknown as number,
          getTextAnchor: 'middle' as const,
          getAlignmentBaseline: 'center' as const,
          pickable: false,
        }));
      }
    }

    // 4. Stream network lines
    if (showStreamsOnMap && streamGeoJSON && streamGeoJSON.features.length > 0) {
      result.push(new GeoJsonLayer({
        id: 'stream-network',
        data: streamGeoJSON,
        filled: false,
        stroked: true,
        lineWidthMinPixels: 2,
        getLineColor: [30, 100, 200, 200],
        pickable: true,
        onHover: (info: PickingInfo) => {
          if (info.object) {
            const props = (info.object as GeoJSON.Feature).properties as Record<string, unknown>;
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `${props?.name ?? 'Stream'} (Reach ${props?.reach_id ?? '?'}) — click for profile`,
            });
          }
        },
        onClick: (info: PickingInfo) => {
          if (info.object) {
            const props = (info.object as GeoJSON.Feature).properties as Record<string, unknown>;
            const reachId = props?.reach_id as number;
            if (reachId) handleReachClick(reachId);
          }
        },
      }));
    }

    // 5. Boundary condition markers
    if (showBoundaryConditions && bcData.length > 0) {
      result.push(new ScatterplotLayer<BCNodeInfo>({
        id: 'bc-markers',
        data: bcData,
        getPosition: (d) => [d.lng, d.lat],
        getRadius: 400,
        getFillColor: (d) => {
          const c = BC_COLORS[d.bc_type];
          return c ?? [150, 150, 150, 180] as [number, number, number, number];
        },
        getLineColor: [255, 255, 255, 200],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 3,
        radiusMaxPixels: 10,
        onHover: (info: PickingInfo<BCNodeInfo>) => {
          if (info.object) {
            const bc = info.object;
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `BC Node ${bc.node_id} | ${bc.bc_type.replace('_', ' ')} | Value: ${bc.value.toFixed(1)} | Layer ${bc.layer}`,
            });
          }
        },
      }));
    }

    // 6. Well markers
    if (showWells && wellData.length > 0) {
      result.push(new ScatterplotLayer<WellInfo>({
        id: 'well-markers',
        data: wellData,
        getPosition: (d) => [d.lng, d.lat],
        getRadius: (d) => Math.max(300, Math.min(2000, Math.sqrt(Math.abs(d.pump_rate)) * 10)),
        getFillColor: (d) => d.pump_rate <= 0
          ? [220, 50, 50, 180] as [number, number, number, number]   // Red = pumping (negative rate)
          : [50, 50, 220, 180] as [number, number, number, number],  // Blue = injection
        getLineColor: [255, 255, 255, 200],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 3,
        radiusMaxPixels: 15,
        onHover: (info: PickingInfo<WellInfo>) => {
          if (info.object) {
            const w = info.object;
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `${w.name} | Rate: ${w.pump_rate.toFixed(1)} | Elem: ${w.element}`,
            });
          }
        },
      }));
    }

    // 7. GW Nodes (small gray dots)
    if (showNodes && nodeData.length > 0) {
      result.push(new ScatterplotLayer<MeshNodeInfo>({
        id: 'gw-nodes',
        data: nodeData,
        getPosition: (d) => [d.lng, d.lat],
        getRadius: 150,
        getFillColor: [120, 120, 120, 140] as [number, number, number, number],
        stroked: false,
        pickable: true,
        radiusMinPixels: 2,
        radiusMaxPixels: 4,
        onHover: (info: PickingInfo<MeshNodeInfo>) => {
          if (info.object) {
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `Node ${info.object.id}`,
            });
          }
        },
      }));
    }

    // 8. GW location markers
    if (showGWLocations && locations.gw.length > 0) {
      result.push(new ScatterplotLayer({
        id: 'gw-locations',
        data: locations.gw,
        getPosition: (d: HydrographLocation) => [d.lng, d.lat],
        getRadius: 500,
        getFillColor: (d: HydrographLocation) => {
          if (compareMode && comparedLocationIds.includes(d.id)) {
            return [255, 165, 0, 255] as [number, number, number, number]; // Orange = in comparison
          }
          return selectedLocation?.id === d.id && selectedLocation?.type === 'gw'
            ? [25, 118, 210, 255] as [number, number, number, number]
            : [25, 118, 210, 180] as [number, number, number, number];
        },
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 4,
        radiusMaxPixels: 12,
        onClick: (info: PickingInfo<HydrographLocation>) => {
          if (info.object) {
            if (compareMode) {
              addComparedLocationId(info.object.id);
            } else {
              handleLocationClick(info.object, 'gw');
            }
          }
        },
        updateTriggers: {
          getFillColor: [selectedLocation, compareMode, comparedLocationIds],
        },
      }));
    }

    // Stream location markers
    if (showStreamLocations && locations.stream.length > 0) {
      result.push(new ScatterplotLayer({
        id: 'stream-locations',
        data: locations.stream,
        getPosition: (d: HydrographLocation) => [d.lng, d.lat],
        getRadius: 600,
        getFillColor: (d: HydrographLocation) =>
          selectedLocation?.id === d.id && selectedLocation?.type === 'stream'
            ? [46, 125, 50, 255]
            : [46, 125, 50, 180],
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 5,
        radiusMaxPixels: 14,
        onClick: (info: PickingInfo<HydrographLocation>) => {
          if (info.object) handleLocationClick(info.object, 'stream');
        },
      }));
    }

    // Subsidence location markers
    if (showSubsidenceLocations && locations.subsidence.length > 0) {
      result.push(new ScatterplotLayer({
        id: 'subsidence-locations',
        data: locations.subsidence,
        getPosition: (d: HydrographLocation) => [d.lng, d.lat],
        getRadius: 500,
        getFillColor: [245, 124, 0, 180] as [number, number, number, number],
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 4,
        radiusMaxPixels: 12,
        onClick: (info: PickingInfo<HydrographLocation>) => {
          if (info.object) handleLocationClick(info.object, 'subsidence');
        },
      }));
    }

    // Tile drain location markers
    if (showTileDrainLocations && locations.tile_drain.length > 0) {
      result.push(new ScatterplotLayer({
        id: 'tile-drain-locations',
        data: locations.tile_drain,
        getPosition: (d: HydrographLocation) => [d.lng, d.lat],
        getRadius: 500,
        getFillColor: [139, 69, 19, 180] as [number, number, number, number],
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 4,
        radiusMaxPixels: 12,
        onClick: (info: PickingInfo<HydrographLocation>) => {
          if (info.object) handleLocationClick(info.object, 'tile_drain');
        },
      }));
    }

    // 9. Small watershed markers + arc arrows to destination stream nodes
    if (showSmallWatersheds && watershedData && watershedData.watersheds.length > 0) {
      // Watershed marker at first GW routing node
      result.push(new ScatterplotLayer<SmallWatershed>({
        id: 'watershed-markers',
        data: watershedData.watersheds,
        getPosition: (d) => d.marker_position,
        getRadius: 600,
        getFillColor: (d) =>
          d.id === selectedWatershedId
            ? WATERSHED_SELECTED_COLOR
            : WATERSHED_MARKER_COLOR,
        getLineColor: [255, 255, 255, 200],
        lineWidthMinPixels: 1,
        stroked: true,
        pickable: true,
        radiusMinPixels: 5,
        radiusMaxPixels: 12,
        onHover: (info: PickingInfo<SmallWatershed>) => {
          if (info.object) {
            const w = info.object;
            setTooltip({
              x: info.x ?? 0,
              y: info.y ?? 0,
              text: `Watershed ${w.id} | Area: ${w.area.toFixed(0)} | CN: ${w.curve_number.toFixed(1)} | ${w.n_gw_nodes} GW nodes`,
            });
          }
        },
        onClick: (info: PickingInfo<SmallWatershed>) => {
          if (info.object) handleWatershedClick(info.object);
        },
        updateTriggers: {
          getFillColor: [selectedWatershedId],
        },
      }));

      // Selected watershed overlay: GW routing nodes + destination node
      if (selectedWatershedDetail) {
        const selWs = selectedWatershedDetail;

        // GW routing nodes colored by type
        result.push(new ScatterplotLayer<SmallWatershedGWNode>({
          id: 'watershed-gw-nodes',
          data: selWs.gw_nodes,
          getPosition: (d) => [d.lng, d.lat],
          getRadius: 400,
          getFillColor: (d) =>
            d.is_baseflow ? WATERSHED_GW_BASEFLOW_COLOR : WATERSHED_GW_PERC_COLOR,
          getLineColor: [255, 255, 255, 220],
          lineWidthMinPixels: 1,
          stroked: true,
          pickable: true,
          radiusMinPixels: 4,
          radiusMaxPixels: 10,
          onHover: (info: PickingInfo<SmallWatershedGWNode>) => {
            if (info.object) {
              const g = info.object;
              const typeLabel = g.is_baseflow ? `Baseflow Layer ${g.layer}` : 'Percolation';
              setTooltip({
                x: info.x ?? 0,
                y: info.y ?? 0,
                text: `GW Node ${g.node_id} | qmaxwb: ${g.raw_qmaxwb.toFixed(2)} | ${typeLabel}`,
              });
            }
          },
        }));

        // Destination stream node (blue marker)
        if (selWs.dest_coords) {
          result.push(new ScatterplotLayer({
            id: 'watershed-dest-node',
            data: [selWs.dest_coords],
            getPosition: (d: { lng: number; lat: number }) => [d.lng, d.lat],
            getRadius: 500,
            getFillColor: WATERSHED_DEST_COLOR,
            getLineColor: [255, 255, 255, 240],
            lineWidthMinPixels: 2,
            stroked: true,
            pickable: true,
            radiusMinPixels: 6,
            radiusMaxPixels: 12,
            onHover: (info: PickingInfo) => {
              if (info.object) {
                setTooltip({
                  x: info.x ?? 0,
                  y: info.y ?? 0,
                  text: `Dest Stream Node ${selWs.dest_stream_node}`,
                });
              }
            },
          }));
        }
      }
    }

    // 10. Diversion source dots + delivery area highlight
    if (showDiversions && diversionData.length > 0) {
      // Source dots (only in-model diversions that have coordinates)
      const inModelDiversions = diversionData.filter(d => d.source !== null);
      if (inModelDiversions.length > 0) {
        result.push(new ScatterplotLayer<DiversionArc>({
          id: 'diversion-dots',
          data: inModelDiversions,
          getPosition: (d) => [d.source!.lng, d.source!.lat],
          getRadius: 500,
          getFillColor: (d) =>
            d.id === selectedDiversionId
              ? DIVERSION_SELECTED_COLOR
              : DIVERSION_SOURCE_COLOR,
          getLineColor: [255, 255, 255, 200],
          lineWidthMinPixels: 1,
          stroked: true,
          pickable: true,
          radiusMinPixels: 4,
          radiusMaxPixels: 12,
          onHover: (info: PickingInfo<DiversionArc>) => {
            if (info.object) {
              const d = info.object;
              setTooltip({
                x: info.x ?? 0,
                y: info.y ?? 0,
                text: `${d.name} | ${d.destination_type} | Max: ${d.max_rate?.toFixed(1) ?? '?'}`,
              });
            }
          },
          onClick: (info: PickingInfo<DiversionArc>) => {
            if (info.object) {
              handleDiversionClick(info.object.id);
            }
          },
          updateTriggers: {
            getFillColor: [selectedDiversionId],
          },
        }));
      }

      // Delivery area polygons (only when a diversion is selected)
      if (diversionDetail?.delivery?.element_polygons) {
        result.push(new GeoJsonLayer({
          id: 'diversion-delivery-area',
          data: diversionDetail.delivery.element_polygons,
          filled: true,
          stroked: true,
          lineWidthMinPixels: 2,
          getFillColor: DIVERSION_DELIVERY_FILL,
          getLineColor: DIVERSION_DELIVERY_OUTLINE,
          pickable: false,
        }));
      }
    }

    // 11. Transport domains, particle paths and sources
    if (transportSummary) {
      const sol = transportSummary.solute;
      const pt = transportSummary.particle_tracking;
      type Domain = { ring: [number, number][]; kind: 'solute' | 'particle' };
      if (showTransportDomains) {
        const domains: Domain[] = [];
        if (sol?.domain) domains.push({ ring: sol.domain, kind: 'solute' });
        if (pt?.domain) domains.push({ ring: pt.domain, kind: 'particle' });
        if (domains.length > 0) {
          result.push(new PolygonLayer<Domain>({
            id: 'transport-domains',
            data: domains,
            getPolygon: (d) => d.ring,
            filled: false,
            stroked: true,
            getLineColor: (d) => d.kind === 'solute' ? TRANSPORT_DOMAIN_COLOR : PARTICLE_DOMAIN_COLOR,
            lineWidthMinPixels: 2,
            pickable: false,
          }));
        }
      }
      if (showParticlePaths && particleData && particleData.particles.length > 0) {
        result.push(new PathLayer<ParticlePath>({
          id: 'particle-paths',
          data: particlesNow.paths,
          getPath: (d) => d.path,
          getColor: PARTICLE_PATH_COLOR,
          getWidth: 2,
          widthUnits: 'pixels',
          widthMinPixels: 1.5,
          pickable: true,
          onHover: (info: PickingInfo<ParticlePath>) => {
            if (info.object) {
              const p = info.object;
              const t0 = p.times[0] ?? '';
              const t1 = p.times[p.times.length - 1] ?? '';
              setTooltip({
                x: info.x ?? 0,
                y: info.y ?? 0,
                text: `Particle ${p.id} | ${p.path.length} points | ${t0} -> ${t1}`,
              });
            } else {
              setTooltip(null);
            }
          },
        }));
      }
      if (showParticlePaths && particlesNow.heads.length > 0) {
        result.push(new ScatterplotLayer<ParticleHead>({
          id: 'particle-positions',
          data: particlesNow.heads,
          getPosition: (d) => d.position,
          getRadius: 4,
          radiusUnits: 'pixels',
          getFillColor: PARTICLE_PATH_COLOR,
          getLineColor: [255, 255, 255, 220],
          stroked: true,
          lineWidthMinPixels: 1,
          pickable: true,
          onHover: (info: PickingInfo<ParticleHead>) => {
            if (info.object) {
              const h = info.object;
              setTooltip({
                x: info.x ?? 0,
                y: info.y ?? 0,
                text: `Particle ${h.id} | layer ${h.layer} | ${formatModelTime(h.time)}`,
              });
            } else {
              setTooltip(null);
            }
          },
        }));
      }
      if (showTransportSources) {
        type SrcPoint = { position: [number, number]; kind: 'solute' | 'particle'; text: string };
        const pts: SrcPoint[] = [];
        for (const src of sol?.sources ?? []) {
          pts.push({
            position: src.position,
            kind: 'solute',
            text: `Solute source | C = ${formatValue(src.concentration)} | Q = ${formatValue(src.flow_rate)} | z = ${formatValue(src.z)} | ${src.start} -> ${src.end}`,
          });
        }
        for (const src of pt?.sources ?? []) {
          pts.push({
            position: src.position,
            kind: 'particle',
            text: `Particle source | z = ${formatValue(src.z)} | ${src.start} -> ${src.end}`,
          });
        }
        if (pts.length > 0) {
          result.push(new ScatterplotLayer<SrcPoint>({
            id: 'transport-sources',
            data: pts,
            getPosition: (d) => d.position,
            getRadius: 300,
            getFillColor: (d) => d.kind === 'solute' ? SOLUTE_SOURCE_COLOR : PARTICLE_SOURCE_COLOR,
            getLineColor: [255, 255, 255, 230],
            lineWidthMinPixels: 1,
            stroked: true,
            pickable: true,
            radiusMinPixels: 3,
            radiusMaxPixels: 8,
            onHover: (info: PickingInfo<SrcPoint>) => {
              if (info.object) {
                setTooltip({ x: info.x ?? 0, y: info.y ?? 0, text: info.object.text });
              } else {
                setTooltip(null);
              }
            },
          }));
        }
      }
    }

    // 12. Cross-section line (when tool is active)
    if (crossSectionMode && crossSectionPoints.length > 0) {
      const lineData = crossSectionPoints.length >= 2
        ? [{ sourcePosition: [crossSectionPoints[0].lng, crossSectionPoints[0].lat],
             targetPosition: [crossSectionPoints[1].lng, crossSectionPoints[1].lat] }]
        : [];

      if (lineData.length > 0) {
        result.push(new LineLayer({
          id: 'cross-section-line',
          data: lineData,
          getSourcePosition: (d: { sourcePosition: number[] }) => d.sourcePosition as [number, number],
          getTargetPosition: (d: { targetPosition: number[] }) => d.targetPosition as [number, number],
          getColor: [255, 50, 50, 220],
          getWidth: 3,
          pickable: false,
        }));
      }

      // Start/end point markers
      result.push(new ScatterplotLayer({
        id: 'cross-section-points',
        data: crossSectionPoints,
        getPosition: (d: { lng: number; lat: number }) => [d.lng, d.lat],
        getRadius: 300,
        getFillColor: [255, 50, 50, 220] as [number, number, number, number],
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 2,
        stroked: true,
        pickable: false,
        radiusMinPixels: 6,
        radiusMaxPixels: 10,
      }));
    }

    return result;
  }, [
    geojson, headValues, headMin, headMax, headGlobalMin, headGlobalMax,
    propertyValues, propertyMin, propertyMax, propertyMeta,
    colorByHead, colorByDiff, colorByDrawdown, mapColorProperty,
    diffValues, diffMin, diffMax,
    drawdownValues, drawdownMin, drawdownMax, drawdownGlobalMin, drawdownGlobalMax,
    colorBySubsidence, subsidenceValues, subsidenceMin, subsidenceMax,
    subsidenceGlobalMin, subsidenceGlobalMax,
    subregionGeoJSON, showSubregions,
    streamGeoJSON, showStreamsOnMap,
    wellData, showWells,
    nodeData, showNodes,
    lakeGeoJSON, showLakes, handleLakeClick,
    bcData, showBoundaryConditions,
    watershedData, showSmallWatersheds, selectedWatershedId, selectedWatershedDetail,
    handleWatershedClick,
    diversionData, showDiversions, selectedDiversionId, diversionDetail, handleDiversionClick,
    locations, showGWLocations, showStreamLocations, showSubsidenceLocations, showTileDrainLocations,
    selectedLocation, handleLocationClick, handleElementClick,
    handleReachClick,
    compareMode, comparedLocationIds, addComparedLocationId,
    crossSectionMode, crossSectionPoints,
    colorByRzParam, rzValues, rzMin, rzMax, rzParamQuantity,
    showConcentration, concFrame, concentrationLogScale,
    transportSummary, showTransportDomains, showTransportSources,
    showParticlePaths, particleData, particlesNow,
  ]);

  // Legend props
  const rzCategories = rzParamOptions?.categories[rzParamLandUse] ?? [];
  const rzCategory = rzCategories[rzParamIndex];
  const legendLabel = colorByDiff
    ? 'Head Difference (ft)'
    : colorByRzParam
      ? `${RZ_QUANTITY_LABELS[rzParamQuantity] ?? rzParamQuantity}: ${rzParamLandUse}${rzCategory ? ` ${rzCategory}` : ''}`
    : colorByDrawdown
      ? 'Drawdown (ft)'
      : colorBySubsidence
        ? 'Subsidence (ft)'
        : colorByHead
          ? 'Head (ft)'
          : `${propertyMeta?.name ?? mapColorProperty} ${propertyMeta?.units ? `(${propertyMeta.units})` : ''}`;
  const drawdownLegendAbsMax = drawdownGlobalMin != null && drawdownGlobalMax != null
    ? Math.max(Math.abs(drawdownGlobalMin), Math.abs(drawdownGlobalMax))
    : Math.max(Math.abs(drawdownMin), Math.abs(drawdownMax));
  const legendMin = colorByDiff ? -Math.max(Math.abs(diffMin), Math.abs(diffMax))
    : colorByDrawdown ? -drawdownLegendAbsMax
    : colorBySubsidence ? -(subsidenceGlobalMin != null && subsidenceGlobalMax != null
        ? Math.max(Math.abs(subsidenceGlobalMin), Math.abs(subsidenceGlobalMax))
        : Math.max(Math.abs(subsidenceMin), Math.abs(subsidenceMax)))
    : colorByRzParam ? rzMin
    : colorByHead ? (headGlobalMin ?? headMin)
    : propertyMin;
  const legendMax = colorByDiff ? Math.max(Math.abs(diffMin), Math.abs(diffMax))
    : colorByDrawdown ? drawdownLegendAbsMax
    : colorBySubsidence ? (subsidenceGlobalMin != null && subsidenceGlobalMax != null
        ? Math.max(Math.abs(subsidenceGlobalMin), Math.abs(subsidenceGlobalMax))
        : Math.max(Math.abs(subsidenceMin), Math.abs(subsidenceMax)))
    : colorByRzParam ? rzMax
    : colorByHead ? (headGlobalMax ?? headMax)
    : propertyMax;
  const showLegend = colorByDiff ? !!diffValues : colorByRzParam ? !!rzValues : colorByDrawdown ? !!drawdownValues : colorBySubsidence ? !!subsidenceValues : colorByHead ? !!headValues : !!propertyValues;
  const isDivergingLegend = colorByDiff || colorBySubsidence || colorByDrawdown;

  // Concentration legend (colour scale fixed per layer by max_value)
  const concMax = concFrame && concFrame.max_value > 0 ? concFrame.max_value : 1;
  const concMin = concentrationLogScale ? concMax / 10 ** CONC_LOG_DECADES : 0;
  const concMid = concentrationLogScale ? Math.sqrt(concMin * concMax) : concMax / 2;

  if (loading) {
    return (
      <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%' }}>
        <CircularProgress />
        <Typography sx={{ ml: 2 }}>Loading map data...</Typography>
      </Box>
    );
  }

  return (
    <Box sx={{ display: 'flex', height: '100%' }}>
      {/* Map area */}
      <Box sx={{ flexGrow: 1, display: 'flex', flexDirection: 'column', position: 'relative' }}>
        <Box sx={{ flexGrow: 1, position: 'relative' }}>
          <DeckGL
            viewState={viewState}
            onViewStateChange={({ viewState: vs }) => setViewState(vs as ViewState)}
            layers={layers}
            controller={true}
            onClick={crossSectionMode ? handleMapClick : undefined}
            getCursor={({ isDragging }: { isDragging: boolean }) =>
              crossSectionMode ? 'crosshair' : isDragging ? 'grabbing' : 'grab'
            }
          >
            <Map mapStyle={mapStyle as string} />
          </DeckGL>

          {/* Cross-section mode indicator */}
          {crossSectionMode && (
            <Box
              sx={{
                position: 'absolute',
                top: 12,
                left: '50%',
                transform: 'translateX(-50%)',
                bgcolor: 'rgba(255,50,50,0.85)',
                color: 'white',
                px: 2,
                py: 0.5,
                borderRadius: 1,
                fontSize: 13,
                fontWeight: 600,
                pointerEvents: 'none',
              }}
            >
              {crossSectionPoints.length === 0
                ? 'Click to set start point'
                : crossSectionPoints.length === 1
                  ? 'Click to set end point'
                  : 'Cross-section computed'}
            </Box>
          )}

          {/* Tooltip */}
          {tooltip && (
            <Box
              sx={{
                position: 'absolute',
                left: tooltip.x + 10,
                top: tooltip.y + 10,
                bgcolor: 'rgba(0,0,0,0.75)',
                color: 'white',
                px: 1,
                py: 0.5,
                borderRadius: 0.5,
                fontSize: 12,
                pointerEvents: 'none',
                whiteSpace: 'nowrap',
              }}
            >
              {tooltip.text}
            </Box>
          )}

          {/* Color legend */}
          {showLegend && (
            <ColorLegend
              min={legendMin}
              max={legendMax}
              label={legendLabel}
              diverging={isDivergingLegend}
              format={colorByRzParam ? formatValue : undefined}
            />
          )}
          {showConcentration && concFrame && (
            <ColorLegend
              min={concMin}
              max={concMax}
              midValue={concMid}
              label={`Concentration${concentrationUnit ? ` (${concentrationUnit})` : ''}, layer ${concFrame.layer}${concentrationLogScale ? ' (log)' : ''}: ${formatModelTime(concFrame.time)}${concFrame.truncated ? ' (truncated)' : ''}`}
              palette={CONCENTRATION_COLORS}
              format={formatValue}
              bottom={showLegend ? 104 : 24}
            />
          )}
        </Box>

        {/* Hydrograph chart panel */}
        {selectedHydrograph && (
          <HydrographChart
            data={selectedHydrograph}
            observation={observationData}
            onClose={() => {
              setSelectedLocation(null);
              setSelectedHydrograph(null);
            }}
          />
        )}

        {/* Cross-section chart panel */}
        {crossSectionData && crossSectionData.n_cells > 0 && (
          <CrossSectionChart
            data={crossSectionData}
            headData={crossSectionHeadData}
            onClose={() => {
              setCrossSectionData(null);
              setCrossSectionHeadData(null);
            }}
          />
        )}

        {/* Lake rating chart panel */}
        {selectedLakeRating && (
          <LakeRatingChart
            data={selectedLakeRating}
            onClose={() => setSelectedLakeRating(null)}
          />
        )}

        {/* Reach profile chart panel */}
        {selectedReachProfile && (
          <ReachProfileChart
            data={selectedReachProfile}
            onClose={() => setSelectedReachProfile(null)}
          />
        )}

        {/* Stream node rating chart panel (from map click) */}
        {selectedStreamNodeRating && (
          <StreamNodeRatingChart
            data={selectedStreamNodeRating}
            onClose={() => setSelectedStreamNodeRating(null)}
          />
        )}

        {/* Multi-hydrograph comparison chart */}
        {compareMode && comparisonSeries.length > 0 && (
          <ComparisonChart
            series={comparisonSeries}
            onClose={() => setComparisonSeries([])}
          />
        )}
      </Box>

      {/* Right sidebar controls */}
      <ResultsControls nLayers={nLayers} />

      {/* Element detail panel */}
      {elementDetail && (
        <ElementDetailPanel
          detail={elementDetail}
          onClose={() => {
            setSelectedElement(null);
            setElementDetail(null);
          }}
        />
      )}

      {/* Watershed detail panel */}
      {selectedWatershedDetail && (
        <WatershedDetailPanel
          watershed={selectedWatershedDetail}
          onClose={() => {
            setSelectedWatershedId(null);
            setSelectedWatershedDetail(null);
          }}
        />
      )}

      {/* Diversion panel */}
      {diversionListOpen && (
        <DiversionPanel
          diversions={diversionData}
          onClose={() => setDiversionListOpen(false)}
        />
      )}
    </Box>
  );
}
