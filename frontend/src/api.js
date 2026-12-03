const COLOR_SWATCH_MAP = {
  white: '#f8fafc',
  black: '#1e293b',
  grey: '#64748b',
  gray: '#64748b',
  silver: '#cbd5e1',
  red: '#ef4444',
  blue: '#3b82f6',
  green: '#22c55e',
  yellow: '#eab308',
  brown: '#92400e',
  unknown: '#475569',
};

export const VEHICLE_CLASSES = ['car', 'motorcycle', 'bus', 'truck'];

export const STANDARD_COLORS = [
  'White',
  'Black',
  'Grey',
  'Silver',
  'Red',
  'Blue',
  'Green',
  'Yellow',
  'Brown',
  'Unknown',
];

async function requestJson(url, signal) {
  const response = await fetch(url, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail = payload && typeof payload.detail === 'string'
      ? payload.detail
      : `Request failed with status ${response.status}`;
    throw new Error(detail);
  }

  return payload;
}

export function fetchHealth(signal) {
  return requestJson('/api/health', signal);
}

export function fetchVideoStatus(signal) {
  return requestJson('/api/video/status', signal);
}

export function fetchSummary(signal) {
  return requestJson('/api/summary', signal);
}

export function fetchEvents({ direction = '', label = '', color = '', limit = 50 }, signal) {
  const params = new URLSearchParams();
  params.set('limit', String(limit));
  if (direction) params.set('direction', direction);
  if (label) params.set('label', label);
  if (color) params.set('color', color);
  return requestJson(`/api/events?${params.toString()}`, signal);
}

export async function resetCounters() {
  const response = await fetch('/api/counters/reset', {
    method: 'POST',
    headers: { Accept: 'application/json' },
  });

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail = payload && typeof payload.detail === 'string'
      ? payload.detail
      : `Reset failed with status ${response.status}`;
    throw new Error(detail);
  }

  return payload;
}

export function getColorSwatch(colorName) {
  if (!colorName) return COLOR_SWATCH_MAP.unknown;
  return COLOR_SWATCH_MAP[String(colorName).trim().toLowerCase()] || COLOR_SWATCH_MAP.unknown;
}

export function formatLabel(value) {
  if (!value) return 'Unknown';
  const text = String(value).trim();
  return text.charAt(0).toUpperCase() + text.slice(1).toLowerCase();
}

export function formatTimestamp(isoString) {
  if (!isoString) return '—';
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return String(isoString);
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}
