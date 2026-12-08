/**
 * Main application component with tab navigation.
 */

import { useEffect, useState } from 'react';
import Box from '@mui/material/Box';
import AppBar from '@mui/material/AppBar';
import Toolbar from '@mui/material/Toolbar';
import Typography from '@mui/material/Typography';
import Alert from '@mui/material/Alert';
import Tabs from '@mui/material/Tabs';
import Tab from '@mui/material/Tab';
import IconButton from '@mui/material/IconButton';
import Drawer from '@mui/material/Drawer';
import List from '@mui/material/List';
import ListItemButton from '@mui/material/ListItemButton';
import ListItemIcon from '@mui/material/ListItemIcon';
import ListItemText from '@mui/material/ListItemText';
import Divider from '@mui/material/Divider';
import MenuIcon from '@mui/icons-material/Menu';
import DashboardIcon from '@mui/icons-material/Dashboard';
import ViewInArIcon from '@mui/icons-material/ViewInAr';
import MapIcon from '@mui/icons-material/Map';
import BarChartIcon from '@mui/icons-material/BarChart';
import PieChartIcon from '@mui/icons-material/PieChart';
import MonitorHeartIcon from '@mui/icons-material/MonitorHeart';

import { ModelOverview } from './components/Overview/ModelOverview';
import { Viewer3D } from './components/Viewer3D';
import { ControlPanel } from './components/Controls';
import { InfoPanel } from './components/InfoPanel';
import { CrossSectionPanel } from './components/CrossSection';
import { ResultsMapView } from './components/ResultsMap/ResultsMapView';
import { BudgetView } from './components/BudgetDashboard/BudgetView';
import { ZBudgetView } from './components/ZBudgetDashboard';
import { DiagnosticsView } from './components/Diagnostics';
import { ErrorBoundary } from './components/common/ErrorBoundary';
import { useIsNarrow } from './components/common/useIsNarrow';
import { useViewerStore } from './stores/viewerStore';
import { fetchModelInfo, fetchBounds, fetchResultsInfo, fetchProperties, fetchObservations } from './api/client';

// Hash ↔ tab index mapping
const TAB_HASHES: Record<string, number> = {
  '#overview': 0,
  '#3d': 1,
  '#results': 2,
  '#budgets': 3,
  '#zbudgets': 4,
  '#diagnostics': 5,
};
const HASH_FOR_TAB = ['#overview', '#3d', '#results', '#budgets', '#zbudgets', '#diagnostics'];

// Pages in tab order (the hamburger menu lists them vertically)
const PAGES = [
  { label: 'Overview', icon: <DashboardIcon /> },
  { label: '3D Mesh', icon: <ViewInArIcon /> },
  { label: 'Results Map', icon: <MapIcon /> },
  { label: 'Budgets', icon: <BarChartIcon /> },
  { label: 'Z-Budgets', icon: <PieChartIcon /> },
  { label: 'Diagnostics', icon: <MonitorHeartIcon /> },
];

export default function App() {
  const {
    modelInfo,
    error,
    activeTab,
    setModelInfo,
    setBounds,
    setLoading,
    setError,
    setActiveTab,
    setResultsInfo,
    setProperties,
    setObservations,
  } = useViewerStore();
  const narrow = useIsNarrow();
  const [menuOpen, setMenuOpen] = useState(false);
  const title = modelInfo?.name ?? 'IWFM Viewer';

  // Load model info on mount
  useEffect(() => {
    const loadModelData = async () => {
      try {
        setLoading(true);
        setError(null);

        const [info, bounds] = await Promise.all([
          fetchModelInfo(),
          fetchBounds(),
        ]);

        setModelInfo(info);
        setBounds(bounds);

        // Also load results info and properties
        try {
          const resultsInfo = await fetchResultsInfo();
          setResultsInfo(resultsInfo);
        } catch {
          // Results not available — not an error
        }

        try {
          const props = await fetchProperties();
          setProperties(props);
        } catch {
          // Properties not available — not an error
        }

        // Load uploaded observations
        fetchObservations().then(setObservations).catch(() => {});

        setLoading(false);
      } catch (err) {
        console.error('Failed to load model:', err);
        setError(err instanceof Error ? err.message : 'Failed to load model');
        setLoading(false);
      }
    };

    loadModelData();
  }, [setModelInfo, setBounds, setLoading, setError, setResultsInfo, setProperties, setObservations]);

  // Read hash on mount to set initial tab
  useEffect(() => {
    const hash = window.location.hash.toLowerCase();
    if (hash && TAB_HASHES[hash] !== undefined) {
      setActiveTab(TAB_HASHES[hash]);
    }
  }, [setActiveTab]);

  // Write hash when activeTab changes
  useEffect(() => {
    const newHash = HASH_FOR_TAB[activeTab] ?? '';
    if (newHash && window.location.hash !== newHash) {
      window.location.hash = newHash;
    }
  }, [activeTab]);

  // Listen for browser back/forward navigation
  useEffect(() => {
    const handleHashChange = () => {
      const hash = window.location.hash.toLowerCase();
      if (hash && TAB_HASHES[hash] !== undefined) {
        const target = TAB_HASHES[hash];
        if (target !== useViewerStore.getState().activeTab) {
          setActiveTab(target);
        }
      }
    };
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, [setActiveTab]);

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100dvh' }}>
      {/* Header: tabs on wide screens, a hamburger menu on narrow ones */}
      <AppBar position="static" elevation={1}>
        <Toolbar variant="dense" sx={{ minHeight: 48, px: { xs: 1, sm: 2 } }}>
          {narrow && (
            <IconButton
              color="inherit"
              edge="start"
              onClick={() => setMenuOpen(true)}
              aria-label="Open navigation menu"
              sx={{ mr: 1 }}
            >
              <MenuIcon />
            </IconButton>
          )}
          <Typography
            variant="h6"
            component="h1"
            noWrap
            title={title}
            sx={{ mr: narrow ? 1 : 4, flexShrink: narrow ? 1 : 0, maxWidth: narrow ? '45vw' : 320 }}
          >
            {title}
          </Typography>
          {narrow ? (
            <Typography variant="subtitle1" noWrap sx={{ opacity: 0.85, flexGrow: 1 }}>
              {PAGES[activeTab]?.label}
            </Typography>
          ) : (
            <Tabs
              value={activeTab}
              onChange={(_, v) => setActiveTab(v)}
              textColor="inherit"
              indicatorColor="secondary"
              variant="scrollable"
              scrollButtons="auto"
              allowScrollButtonsMobile
              sx={{ minHeight: 48, flexGrow: 1, minWidth: 0 }}
            >
              {PAGES.map((p) => (
                <Tab key={p.label} label={p.label} sx={{ minHeight: 48 }} />
              ))}
            </Tabs>
          )}
        </Toolbar>
      </AppBar>

      {/* Navigation menu (narrow screens) */}
      <Drawer anchor="left" open={narrow && menuOpen} onClose={() => setMenuOpen(false)}>
        <Box sx={{ width: 260 }} role="navigation" aria-label="Pages">
          <Typography variant="subtitle1" noWrap sx={{ px: 2, py: 1.5, fontWeight: 600 }}>
            {title}
          </Typography>
          <Divider />
          <List>
            {PAGES.map((p, i) => (
              <ListItemButton
                key={p.label}
                selected={i === activeTab}
                onClick={() => {
                  setActiveTab(i);
                  setMenuOpen(false);
                }}
              >
                <ListItemIcon>{p.icon}</ListItemIcon>
                <ListItemText primary={p.label} />
              </ListItemButton>
            ))}
          </List>
        </Box>
      </Drawer>

      {/* Error Alert */}
      {error && (
        <Alert severity="error" sx={{ borderRadius: 0 }}>
          {error}
        </Alert>
      )}

      {/* Tab Panels — each tab is wrapped in its own ErrorBoundary so a
          render-time crash (Plotly, vtk.js, deck.gl) is contained to that
          tab and the rest of the app stays usable. */}
      <Box sx={{ flexGrow: 1, overflow: 'hidden', display: 'flex' }}>
        {/* Tab 0: Overview */}
        {activeTab === 0 && (
          <Box sx={{ flexGrow: 1, overflow: 'hidden' }}>
            <ErrorBoundary scope="Overview tab">
              <ModelOverview />
            </ErrorBoundary>
          </Box>
        )}

        {/* Tab 1: 3D Mesh */}
        {activeTab === 1 && (
          <ErrorBoundary scope="3D Mesh tab">
            <Box sx={{ display: 'flex', flexGrow: 1, overflow: 'hidden' }}>
              <Box sx={{ flexGrow: 1, position: 'relative' }}>
                <Viewer3D />
                <Box
                  sx={{
                    position: 'absolute',
                    top: { xs: 8, sm: 16 },
                    left: { xs: 8, sm: 16 },
                    maxWidth: { xs: 'calc(100% - 16px)', sm: 350 },
                  }}
                >
                  <InfoPanel />
                </Box>
                <CrossSectionPanel />
              </Box>
              <ControlPanel />
            </Box>
          </ErrorBoundary>
        )}

        {/* Tab 2: Results Map */}
        {activeTab === 2 && (
          <Box sx={{ flexGrow: 1, overflow: 'hidden' }}>
            <ErrorBoundary scope="Results Map tab">
              <ResultsMapView />
            </ErrorBoundary>
          </Box>
        )}

        {/* Tab 3: Budgets */}
        {activeTab === 3 && (
          <Box sx={{ flexGrow: 1, overflow: 'hidden' }}>
            <ErrorBoundary scope="Budgets tab">
              <BudgetView />
            </ErrorBoundary>
          </Box>
        )}

        {/* Tab 4: Z-Budgets */}
        {activeTab === 4 && (
          <Box sx={{ flexGrow: 1, overflow: 'hidden' }}>
            <ErrorBoundary scope="Z-Budgets tab">
              <ZBudgetView />
            </ErrorBoundary>
          </Box>
        )}

        {/* Tab 5: Diagnostics */}
        {activeTab === 5 && (
          <Box sx={{ flexGrow: 1, overflow: 'hidden' }}>
            <ErrorBoundary scope="Diagnostics tab">
              <DiagnosticsView />
            </ErrorBoundary>
          </Box>
        )}
      </Box>
    </Box>
  );
}
