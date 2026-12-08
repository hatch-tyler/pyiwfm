/**
 * Collapsible side panel for a tab's controls.
 *
 * Wide screens: a fixed-width column with a collapse button in its header;
 * collapsed, it leaves a thin strip that opens it again. The state is kept
 * per panel in localStorage.
 * Narrow screens (below the `md` breakpoint): the panel is a bottom sheet
 * opened by a floating button, so the map or chart gets the whole screen.
 */

import { useEffect, useState, type ReactNode } from 'react';
import Box from '@mui/material/Box';
import Paper from '@mui/material/Paper';
import Typography from '@mui/material/Typography';
import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import Drawer from '@mui/material/Drawer';
import Fab from '@mui/material/Fab';
import ChevronLeftIcon from '@mui/icons-material/ChevronLeft';
import ChevronRightIcon from '@mui/icons-material/ChevronRight';
import CloseIcon from '@mui/icons-material/Close';
import TuneIcon from '@mui/icons-material/Tune';
import { useIsNarrow } from './useIsNarrow';

interface SidePanelProps {
  /** Panel title, shown in its header, on the collapsed strip and on the mobile button */
  title: string;
  /** Which side of the tab the panel sits on (wide screens) */
  side: 'left' | 'right';
  /** Width when open (wide screens) */
  width: number;
  /** localStorage key for the open/collapsed state */
  storageKey: string;
  /** Extra buttons for the header (e.g. a glossary button) */
  actions?: ReactNode;
  /** Icon of the mobile button (default: a sliders icon) */
  icon?: ReactNode;
  /** Position of the mobile button in the stack at the bottom right (0 = lowest) */
  fabIndex?: number;
  /** Padding of the content (theme spacing units) */
  padding?: number;
  children: ReactNode;
}

function readOpen(key: string): boolean {
  try {
    return window.localStorage.getItem(`pyiwfm.panel.${key}`) !== 'collapsed';
  } catch {
    return true;
  }
}

function writeOpen(key: string, open: boolean): void {
  try {
    window.localStorage.setItem(`pyiwfm.panel.${key}`, open ? 'open' : 'collapsed');
  } catch {
    // storage unavailable (private mode): keep the state for this session only
  }
}

export function SidePanel({
  title,
  side,
  width,
  storageKey,
  actions,
  icon,
  fabIndex = 0,
  padding = 2,
  children,
}: SidePanelProps) {
  const narrow = useIsNarrow();
  const [open, setOpen] = useState(() => readOpen(storageKey));
  const [sheetOpen, setSheetOpen] = useState(false);

  useEffect(() => {
    if (!narrow) setSheetOpen(false);
  }, [narrow]);

  const toggle = () => {
    setOpen((o) => {
      writeOpen(storageKey, !o);
      return !o;
    });
  };

  const header = (onClose: () => void, closeIcon: ReactNode, closeLabel: string) => (
    <Box
      sx={{
        display: 'flex',
        alignItems: 'center',
        gap: 0.5,
        px: 1.5,
        py: 0.5,
        minHeight: 40,
        borderBottom: 1,
        borderColor: 'divider',
        flexShrink: 0,
      }}
    >
      <Typography variant="subtitle2" sx={{ flexGrow: 1 }} noWrap>
        {title}
      </Typography>
      {actions}
      <Tooltip title={closeLabel}>
        <IconButton size="small" onClick={onClose} aria-label={closeLabel}>
          {closeIcon}
        </IconButton>
      </Tooltip>
    </Box>
  );

  if (narrow) {
    return (
      <>
        <Fab
          variant="extended"
          color="primary"
          size="medium"
          onClick={() => setSheetOpen(true)}
          aria-label={`Open ${title}`}
          sx={{
            position: 'fixed',
            right: 16,
            bottom: `calc(16px + ${fabIndex * 60}px + env(safe-area-inset-bottom))`,
            zIndex: (theme) => theme.zIndex.speedDial,
          }}
        >
          {icon ?? <TuneIcon sx={{ mr: 1 }} />}
          {title}
        </Fab>
        <Drawer
          anchor="bottom"
          open={sheetOpen}
          onClose={() => setSheetOpen(false)}
          ModalProps={{ keepMounted: true }}
          PaperProps={{
            sx: {
              maxHeight: '80dvh',
              borderTopLeftRadius: 12,
              borderTopRightRadius: 12,
              display: 'flex',
              flexDirection: 'column',
            },
          }}
        >
          {header(() => setSheetOpen(false), <CloseIcon fontSize="small" />, `Close ${title}`)}
          <Box sx={{ p: padding, overflowY: 'auto', pb: `calc(${padding * 8}px + env(safe-area-inset-bottom))` }}>
            {children}
          </Box>
        </Drawer>
      </>
    );
  }

  const borderSide = side === 'left' ? { borderRight: 1 } : { borderLeft: 1 };
  const collapseIcon = side === 'left' ? <ChevronLeftIcon fontSize="small" /> : <ChevronRightIcon fontSize="small" />;
  const expandIcon = side === 'left' ? <ChevronRightIcon fontSize="small" /> : <ChevronLeftIcon fontSize="small" />;

  return (
    <Paper
      elevation={2}
      square
      sx={{
        width: open ? width : 36,
        flexShrink: 0,
        height: '100%',
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
        borderColor: 'divider',
        ...borderSide,
        transition: (theme) => theme.transitions.create('width', { duration: theme.transitions.duration.shorter }),
      }}
    >
      {/* The content stays mounted while collapsed, so its state and any
          running animation carry on */}
      <Box sx={{ display: open ? 'flex' : 'none', flexDirection: 'column', flexGrow: 1, minHeight: 0 }}>
        {header(toggle, collapseIcon, `Collapse ${title}`)}
        <Box sx={{ p: padding, overflowY: 'auto', overflowX: 'hidden', flexGrow: 1 }}>
          {children}
        </Box>
      </Box>
      {!open && (
        <Tooltip title={`Show ${title}`} placement={side === 'left' ? 'right' : 'left'}>
          <Box
            component="button"
            onClick={toggle}
            aria-label={`Show ${title}`}
            sx={{
              all: 'unset',
              cursor: 'pointer',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 1,
              pt: 1,
              height: '100%',
              color: 'text.secondary',
              '&:hover': { bgcolor: 'action.hover', color: 'text.primary' },
              '&:focus-visible': { outline: '2px solid', outlineColor: 'primary.main' },
            }}
          >
            {expandIcon}
            <Typography
              variant="caption"
              sx={{ writingMode: 'vertical-rl', fontWeight: 600, letterSpacing: 0.5 }}
            >
              {title}
            </Typography>
          </Box>
        </Tooltip>
      )}
    </Paper>
  );
}
