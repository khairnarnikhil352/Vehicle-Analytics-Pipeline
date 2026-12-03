import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  STANDARD_COLORS,
  VEHICLE_CLASSES,
  fetchEvents,
  fetchHealth,
  fetchSummary,
  fetchVideoStatus,
  formatLabel,
  formatTimestamp,
  getColorSwatch,
  resetCounters,
} from './api.js';

const POLL_INTERVAL_MS = 3000;

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'events', label: 'Vehicle Events' },
  { id: 'analytics', label: 'Analytics' },
  { id: 'status', label: 'System Status' },
];

function NavIcon({ id }) {
  switch (id) {
    case 'dashboard':
      return (
        <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
          <path d="M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z" />
        </svg>
      );
    case 'events':
      return (
        <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
          <path d="M4 6h16v2H4V6zm0 5h16v2H4v-2zm0 5h16v2H4v-2z" />
        </svg>
      );
    case 'analytics':
      return (
        <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
          <path d="M5 9.2h3V19H5V9.2zM10.6 5h2.8v14h-2.8V5zm5.6 8H19v6h-2.8v-6z" />
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 24 24" className="nav-icon" aria-hidden="true">
          <path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2zm-1 14-4-4 1.4-1.4L11 13.2l5.6-5.6L18 9l-7 7z" />
        </svg>
      );
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [now, setNow] = useState(() => new Date());

  const [health, setHealth] = useState(null);
  const [videoStatus, setVideoStatus] = useState({
    active: false,
    live: false,
    frame_id: 0,
    width: 0,
    height: 0,
    in_count: 0,
    out_count: 0,
  });
  const [streamKey, setStreamKey] = useState(0);
  const [streamState, setStreamState] = useState('disconnected'); // 'disconnected' | 'connecting' | 'streaming'
  const [summary, setSummary] = useState({
    in_count: 0,
    out_count: 0,
    total_count: 0,
    by_class: {},
    by_color: {},
  });
  const [eventsData, setEventsData] = useState({
    count: 0,
    limit: 50,
    events: [],
  });

  const [filters, setFilters] = useState({
    direction: '',
    label: '',
    color: '',
    limit: 50,
  });

  const [initialLoading, setInitialLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [showResetModal, setShowResetModal] = useState(false);
  const [resetMessage, setResetMessage] = useState('');
  const [error, setError] = useState('');
  const [lastUpdated, setLastUpdated] = useState(null);

  const inFlightRef = useRef(false);
  const abortRef = useRef(null);
  const filtersRef = useRef(filters);
  filtersRef.current = filters;
  const prevLiveRef = useRef(false);

  const loadDashboardData = useCallback(async ({ force = false, customFilters = null } = {}) => {
    if (inFlightRef.current && !force) {
      return;
    }

    if (force && abortRef.current) {
      abortRef.current.abort();
    }

    const controller = new AbortController();
    abortRef.current = controller;
    inFlightRef.current = true;
    setIsRefreshing(true);

    const activeFilters = customFilters || filtersRef.current;

    try {
      const [healthRes, summaryRes, eventsRes, videoRes] = await Promise.all([
        fetchHealth(controller.signal),
        fetchSummary(controller.signal),
        fetchEvents(activeFilters, controller.signal),
        fetchVideoStatus(controller.signal).catch(() => ({ active: false, live: false, frame_id: 0 })),
      ]);

      setHealth(healthRes);
      const isLive = Boolean(videoRes?.live);
      setVideoStatus({
        active: Boolean(videoRes?.active),
        live: isLive,
        frame_id: Number(videoRes?.frame_id ?? 0),
        width: Number(videoRes?.width ?? 0),
        height: Number(videoRes?.height ?? 0),
        in_count: Number(videoRes?.in_count ?? 0),
        out_count: Number(videoRes?.out_count ?? 0),
      });

      if (isLive && !prevLiveRef.current) {
        setStreamState('connecting');
        setStreamKey(Date.now());
      } else if (!isLive) {
        setStreamState('disconnected');
      }
      prevLiveRef.current = isLive;

      setSummary({
        in_count: Number(summaryRes?.in_count ?? 0),
        out_count: Number(summaryRes?.out_count ?? 0),
        total_count: Number(summaryRes?.total_count ?? 0),
        by_class: summaryRes?.by_class ?? {},
        by_color: summaryRes?.by_color ?? {},
        reset_at: summaryRes?.reset_at ?? null,
      });
      setEventsData({
        count: Number(eventsRes?.count ?? 0),
        limit: Number(eventsRes?.limit ?? activeFilters.limit),
        events: Array.isArray(eventsRes?.events) ? eventsRes.events : [],
      });
      setError('');
      setLastUpdated(new Date());
    } catch (err) {
      if (err?.name === 'AbortError') {
        return;
      }
      setHealth({ status: 'error', database: 'disconnected' });
      setVideoStatus((prev) => ({ ...prev, active: false, live: false }));
      setStreamState('disconnected');
      prevLiveRef.current = false;
      setError(err?.message || 'Unable to reach FastAPI backend.');
    } finally {
      if (abortRef.current === controller) {
        inFlightRef.current = false;
        setIsRefreshing(false);
        setInitialLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    loadDashboardData({ force: true });

    const pollTimer = setInterval(() => {
      loadDashboardData({ force: false });
    }, POLL_INTERVAL_MS);

    const clockTimer = setInterval(() => {
      setNow(new Date());
    }, 1000);

    return () => {
      clearInterval(pollTimer);
      clearInterval(clockTimer);
      if (abortRef.current) {
        abortRef.current.abort();
      }
    };
  }, [loadDashboardData]);

  const handleFilterChange = (key, value) => {
    const nextFilters = { ...filters, [key]: value };
    setFilters(nextFilters);
    loadDashboardData({ force: true, customFilters: nextFilters });
  };

  const handleResetFilters = () => {
    const reset = { direction: '', label: '', color: '', limit: 50 };
    setFilters(reset);
    loadDashboardData({ force: true, customFilters: reset });
  };

  const handleReconnectStream = () => {
    loadDashboardData({ force: true });
    setStreamState('connecting');
    setStreamKey(Date.now());
  };

  const handleConfirmReset = async () => {
    if (isResetting) return;
    setShowResetModal(false);
    setIsResetting(true);
    setError('');
    setResetMessage('');
    try {
      const result = await resetCounters();
      setSummary({
        in_count: 0,
        out_count: 0,
        total_count: 0,
        by_class: {},
        by_color: {},
        reset_at: result?.reset_at ?? new Date().toISOString(),
      });
      setResetMessage(result?.message || 'Vehicle counters reset to 0.');
      loadDashboardData({ force: true });
    } catch (err) {
      setError(err?.message || 'Failed to reset vehicle counters.');
    } finally {
      setIsResetting(false);
    }
  };

  const classDistribution = useMemo(() => {
    const normalized = {};
    for (const [k, v] of Object.entries(summary.by_class || {})) {
      normalized[String(k).trim().toLowerCase()] = Number(v || 0);
    }
    return VEHICLE_CLASSES.map((cls) => ({
      key: cls,
      label: formatLabel(cls),
      count: normalized[cls] || 0,
    }));
  }, [summary.by_class]);

  const colorDistribution = useMemo(() => {
    return Object.entries(summary.by_color || {})
      .map(([color, count]) => ({
        color,
        count: Number(count || 0),
      }))
      .sort((a, b) => b.count - a.count || a.color.localeCompare(b.color));
  }, [summary.by_color]);

  const colorFilterOptions = useMemo(() => {
    const seen = new Set(STANDARD_COLORS.map((c) => c.toLowerCase()));
    const options = [...STANDARD_COLORS];
    for (const item of colorDistribution) {
      if (!seen.has(item.color.toLowerCase())) {
        seen.add(item.color.toLowerCase());
        options.push(item.color);
      }
    }
    return options;
  }, [colorDistribution]);

  const isDbConnected = health?.status === 'ok' && health?.database === 'connected';
  const totalForRatio = Math.max(1, summary.in_count + summary.out_count);
  const inPct = summary.total_count > 0 ? Math.round((summary.in_count / totalForRatio) * 100) : 0;
  const outPct = summary.total_count > 0 ? 100 - inPct : 0;

  const showOverview = activeTab === 'dashboard';
  const showAnalytics = activeTab === 'dashboard' || activeTab === 'analytics';
  const showEvents = activeTab === 'dashboard' || activeTab === 'events';
  const showStatus = activeTab === 'status';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-badge">VA</div>
          <div>
            <div className="brand-title">Vehicle Analytics</div>
            <div className="brand-sub">YOLO11n + ByteTrack</div>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
            >
              <NavIcon id={item.id} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-status-label">Database Connection</div>
          <div className={`status-pill ${isDbConnected ? 'online' : 'offline'}`}>
            <span className="status-dot" />
            <span>{isDbConnected ? 'PostgreSQL Connected' : 'Disconnected'}</span>
          </div>
          <div className="poll-note">Auto-refresh every 3s</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1 className="topbar-title">Real-Time Vehicle Analytics</h1>
            <p className="topbar-subtitle">
              Live line-crossing metrics from PostgreSQL <code>public.vehicle_events</code>
            </p>
          </div>

          <div className="topbar-right">
            <div className={`status-pill ${isDbConnected ? 'online' : 'offline'}`}>
              <span className="status-dot" />
              <span>
                {initialLoading && !health
                  ? 'Checking...'
                  : isDbConnected
                  ? 'System Live'
                  : 'System Offline'}
              </span>
            </div>
            <div className="clock-box">
              <div className="clock-date">
                {now.toLocaleDateString(undefined, {
                  weekday: 'short',
                  year: 'numeric',
                  month: 'short',
                  day: '2-digit',
                })}
              </div>
              <div className="clock-time">{now.toLocaleTimeString()}</div>
            </div>
          </div>
        </header>

        <main className="content">
          {error && (
            <div className="alert-banner" role="alert">
              <div>
                <strong>Connection Error:</strong> {error}
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => loadDashboardData({ force: true })}
              >
                Retry
              </button>
            </div>
          )}

          {resetMessage && (
            <div className="success-banner" role="status">
              <div>
                <strong>Success:</strong> {resetMessage}
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setResetMessage('')}
              >
                Dismiss
              </button>
            </div>
          )}

          {initialLoading ? (
            <div className="loading-panel">Loading analytics from FastAPI backend...</div>
          ) : (
            <>
              {(showOverview || activeTab === 'analytics') && (
                <section aria-label="Vehicle count summary">
                  <div className="kpi-toolbar">
                    <div className="kpi-toolbar-info">
                      <span className="kpi-toolbar-title">Live Counter Summary</span>
                      {summary.reset_at && (
                        <span className="kpi-reset-note">
                          Counting since reset at {formatTimestamp(summary.reset_at)}
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      className="btn-danger"
                      onClick={() => setShowResetModal(true)}
                      disabled={isResetting}
                    >
                      {isResetting ? 'Resetting...' : 'Reset Counters'}
                    </button>
                  </div>

                  <div className="kpi-grid">
                  <article className="kpi-card kpi-total">
                    <div className="kpi-header">
                      <span className="kpi-label">Total Vehicles</span>
                      <span className="kpi-tag">ALL</span>
                    </div>
                    <div className="kpi-value">{summary.total_count.toLocaleString()}</div>
                    <div className="kpi-meta">Total recorded line crossings</div>
                  </article>

                  <article className="kpi-card kpi-in">
                    <div className="kpi-header">
                      <span className="kpi-label">Vehicles IN</span>
                      <span className="kpi-tag tag-in">IN</span>
                    </div>
                    <div className="kpi-value">{summary.in_count.toLocaleString()}</div>
                    <div className="kpi-meta">{inPct}% of recorded flow</div>
                  </article>

                  <article className="kpi-card kpi-out">
                    <div className="kpi-header">
                      <span className="kpi-label">Vehicles OUT</span>
                      <span className="kpi-tag tag-out">OUT</span>
                    </div>
                    <div className="kpi-value">{summary.out_count.toLocaleString()}</div>
                    <div className="kpi-meta">{outPct}% of recorded flow</div>
                  </article>
                  </div>
                </section>
              )}

              {showOverview && (
                <section className="panel video-panel" aria-label="Live YOLO-processed video stream">
                  <div className="panel-header">
                    <div>
                      <h2 className="panel-title">Live YOLO-Processed Video Feed</h2>
                      <p className="panel-sub">
                        Annotated frames from YOLO11n + ByteTrack + Line Counter (MJPEG)
                      </p>
                    </div>
                    <div className="video-header-actions">
                      {videoStatus.live && videoStatus.width > 0 && (
                        <span className="panel-badge">
                          {videoStatus.width}x{videoStatus.height} · Frame #{videoStatus.frame_id}
                        </span>
                      )}
                      <span
                        className={`status-pill ${
                          streamState === 'streaming' && videoStatus.live
                            ? 'online'
                            : streamState === 'connecting' && videoStatus.live
                            ? 'connecting'
                            : 'offline'
                        }`}
                      >
                        <span className="status-dot" />
                        <span>
                          {!videoStatus.live
                            ? 'Stream Disconnected'
                            : streamState === 'streaming'
                            ? 'Live Annotated Feed'
                            : 'Connecting Stream...'}
                        </span>
                      </span>
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={handleReconnectStream}
                      >
                        Reconnect
                      </button>
                    </div>
                  </div>

                  <div className="video-stage">
                    {videoStatus.live && streamState !== 'disconnected' ? (
                      <>
                        {streamState === 'connecting' && (
                          <div className="video-overlay-msg">
                            Connecting to YOLO MJPEG stream...
                          </div>
                        )}
                        <img
                          key={streamKey}
                          src={`/api/video/stream?t=${streamKey}`}
                          alt="Live YOLO-processed traffic video feed"
                          className="video-feed-img"
                          onLoad={() => setStreamState('streaming')}
                          onError={() => {
                            setStreamState('disconnected');
                            prevLiveRef.current = false;
                          }}
                        />
                      </>
                    ) : (
                      <div className="video-disconnected">
                        <div className="video-disconnected-title">
                          Live Video Stream Inactive
                        </div>
                        <p className="video-disconnected-text">
                          Start <code>computer_vision/run_live_analytics.py</code> to view live
                          YOLO11n + ByteTrack bounding boxes, IDs, colors, and IN/OUT line-crossing
                          overlays.
                        </p>
                      </div>
                    )}
                  </div>
                </section>
              )}

              {showAnalytics && (
                <section className="analytics-grid">
                  <div className="panel">
                    <div className="panel-header">
                      <div>
                        <h2 className="panel-title">Vehicle Class Distribution</h2>
                        <p className="panel-sub">Counts grouped by detected vehicle class</p>
                      </div>
                      <span className="panel-badge">{summary.total_count} total</span>
                    </div>

                    <div className="dist-list">
                      {classDistribution.map((item) => {
                        const pct =
                          summary.total_count > 0
                            ? Math.round((item.count / summary.total_count) * 100)
                            : 0;
                        return (
                          <div key={item.key} className="dist-row">
                            <div className="dist-row-top">
                              <span className="dist-name">{item.label}</span>
                              <span className="dist-count">
                                {item.count.toLocaleString()}{' '}
                                <span className="dist-pct">({pct}%)</span>
                              </span>
                            </div>
                            <div className="progress-track">
                              <div
                                className="progress-fill class-fill"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="panel">
                    <div className="panel-header">
                      <div>
                        <h2 className="panel-title">Vehicle Color Distribution</h2>
                        <p className="panel-sub">Counts grouped by estimated body color</p>
                      </div>
                      <span className="panel-badge">{colorDistribution.length} colors</span>
                    </div>

                    {colorDistribution.length === 0 ? (
                      <div className="empty-state">
                        No vehicle color records yet. Start live analytics to populate counts.
                      </div>
                    ) : (
                      <div className="dist-list">
                        {colorDistribution.map((item) => {
                          const pct =
                            summary.total_count > 0
                              ? Math.round((item.count / summary.total_count) * 100)
                              : 0;
                          return (
                            <div key={item.color} className="dist-row">
                              <div className="dist-row-top">
                                <span className="dist-name color-label">
                                  <span
                                    className="color-swatch"
                                    style={{ backgroundColor: getColorSwatch(item.color) }}
                                  />
                                  {item.color}
                                </span>
                                <span className="dist-count">
                                  {item.count.toLocaleString()}{' '}
                                  <span className="dist-pct">({pct}%)</span>
                                </span>
                              </div>
                              <div className="progress-track">
                                <div
                                  className="progress-fill color-fill"
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </section>
              )}

              {showEvents && (
                <section className="panel">
                  <div className="panel-header events-header">
                    <div>
                      <h2 className="panel-title">Recent Vehicle Events</h2>
                      <p className="panel-sub">
                        Showing {eventsData.count} event(s) ordered by newest timestamp
                      </p>
                    </div>

                    <div className="filters-bar">
                      <label className="filter-field">
                        <span>Direction</span>
                        <select
                          value={filters.direction}
                          onChange={(e) => handleFilterChange('direction', e.target.value)}
                        >
                          <option value="">All</option>
                          <option value="IN">IN</option>
                          <option value="OUT">OUT</option>
                        </select>
                      </label>

                      <label className="filter-field">
                        <span>Vehicle Type</span>
                        <select
                          value={filters.label}
                          onChange={(e) => handleFilterChange('label', e.target.value)}
                        >
                          <option value="">All</option>
                          {VEHICLE_CLASSES.map((cls) => (
                            <option key={cls} value={cls}>
                              {formatLabel(cls)}
                            </option>
                          ))}
                        </select>
                      </label>

                      <label className="filter-field">
                        <span>Vehicle Color</span>
                        <select
                          value={filters.color}
                          onChange={(e) => handleFilterChange('color', e.target.value)}
                        >
                          <option value="">All</option>
                          {colorFilterOptions.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </label>

                      {(filters.direction || filters.label || filters.color) && (
                        <button
                          type="button"
                          className="btn-ghost"
                          onClick={handleResetFilters}
                        >
                          Clear
                        </button>
                      )}

                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => loadDashboardData({ force: true })}
                        disabled={isRefreshing}
                      >
                        {isRefreshing ? 'Refreshing...' : 'Refresh'}
                      </button>
                    </div>
                  </div>

                  {eventsData.events.length === 0 ? (
                    <div className="empty-state">
                      {filters.direction || filters.label || filters.color
                        ? 'No vehicle events match the selected filters.'
                        : 'No vehicle events in database yet. Run live analytics with --enable-db to record crossings.'}
                    </div>
                  ) : (
                    <div className="table-wrap">
                      <table className="events-table">
                        <thead>
                          <tr>
                            <th>Event ID</th>
                            <th>Vehicle ID</th>
                            <th>Vehicle Type</th>
                            <th>Color</th>
                            <th>Direction</th>
                            <th>Timestamp</th>
                          </tr>
                        </thead>
                        <tbody>
                          {eventsData.events.map((ev) => (
                            <tr key={ev.id}>
                              <td className="mono">#{ev.id}</td>
                              <td className="mono">ID:{ev.vehicle_id}</td>
                              <td>{formatLabel(ev.vehicle_label)}</td>
                              <td>
                                <span className="color-label">
                                  <span
                                    className="color-swatch"
                                    style={{ backgroundColor: getColorSwatch(ev.vehicle_color) }}
                                  />
                                  {ev.vehicle_color}
                                </span>
                              </td>
                              <td>
                                <span
                                  className={`dir-badge ${
                                    ev.direction === 'IN' ? 'dir-in' : 'dir-out'
                                  }`}
                                >
                                  {ev.direction}
                                </span>
                              </td>
                              <td className="mono" title={ev.timestamp}>
                                {formatTimestamp(ev.timestamp)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              )}

              {showStatus && (
                <section className="status-grid">
                  <div className="panel">
                    <div className="panel-header">
                      <div>
                        <h2 className="panel-title">PostgreSQL Health</h2>
                        <p className="panel-sub">Verified via GET /api/health (SELECT 1)</p>
                      </div>
                      <span className={`status-pill ${isDbConnected ? 'online' : 'offline'}`}>
                        <span className="status-dot" />
                        <span>{isDbConnected ? 'Connected' : 'Disconnected'}</span>
                      </span>
                    </div>
                    <dl className="status-details">
                      <div>
                        <dt>API Status</dt>
                        <dd>{health?.status || 'unknown'}</dd>
                      </div>
                      <div>
                        <dt>Database State</dt>
                        <dd>{health?.database || 'unknown'}</dd>
                      </div>
                      <div>
                        <dt>Target Table</dt>
                        <dd>
                          <code>public.vehicle_events</code>
                        </dd>
                      </div>
                      <div>
                        <dt>Last Successful Sync</dt>
                        <dd>{lastUpdated ? lastUpdated.toLocaleTimeString() : 'Never'}</dd>
                      </div>
                    </dl>
                  </div>

                  <div className="panel">
                    <div className="panel-header">
                      <div>
                        <h2 className="panel-title">Live Polling & Endpoints</h2>
                        <p className="panel-sub">Proxied through Vite dev server to 127.0.0.1:8000</p>
                      </div>
                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => loadDashboardData({ force: true })}
                        disabled={isRefreshing}
                      >
                        {isRefreshing ? 'Checking...' : 'Check Now'}
                      </button>
                    </div>
                    <dl className="status-details">
                      <div>
                        <dt>Polling Interval</dt>
                        <dd>Every 3 seconds (non-overlapping)</dd>
                      </div>
                      <div>
                        <dt>Health Endpoint</dt>
                        <dd>
                          <code>GET /api/health</code>
                        </dd>
                      </div>
                      <div>
                        <dt>Summary Endpoint</dt>
                        <dd>
                          <code>GET /api/summary</code>
                        </dd>
                      </div>
                      <div>
                        <dt>Events Endpoint</dt>
                        <dd>
                          <code>GET /api/events</code>
                        </dd>
                      </div>
                      <div>
                        <dt>Video Stream Endpoint</dt>
                        <dd>
                          <code>GET /api/video/stream</code> ({videoStatus.live ? 'Live' : 'Inactive'})
                        </dd>
                      </div>
                    </dl>
                  </div>
                </section>
              )}
            </>
          )}
        </main>
      </div>

      {showResetModal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="reset-dialog-title"
        >
          <div className="modal-card">
            <h3 id="reset-dialog-title" className="modal-title">
              Reset Vehicle Counters
            </h3>
            <p className="modal-body">
              Are you sure you want to reset vehicle counters?
            </p>
            <p className="modal-note">
              IN, OUT, and TOTAL counters and the live video HUD will reset to 0. Historical
              records in PostgreSQL will be preserved.
            </p>
            <div className="modal-actions">
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setShowResetModal(false)}
                disabled={isResetting}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn-danger"
                onClick={handleConfirmReset}
                disabled={isResetting}
              >
                {isResetting ? 'Resetting...' : 'Confirm Reset'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
