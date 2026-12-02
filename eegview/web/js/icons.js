// Inline SVG icons: 20x20 grid, 1.6 px strokes in currentColor.

const P = {
  panelLeft: '<rect x="3" y="4" width="14" height="12" rx="2"/><path d="M8 4v12"/>',
  panelRight: '<rect x="3" y="4" width="14" height="12" rx="2"/><path d="M12 4v12"/>',
  recordings: '<path d="M4 5.5h12M4 10h12M4 14.5h7"/>',
  display: '<path d="M4 6h7M14 6h2M4 14h2M9 14h7"/><circle cx="12.5" cy="6" r="1.6"/><circle cx="7.5" cy="14" r="1.6"/>',
  annotations: '<path d="M3.5 13.5h3l2-7 3 9 2-5h3"/>',
  model: '<rect x="3" y="5" width="14" height="10" rx="1.5"/><path d="M7.7 5v10M12.3 5v10"/>',
  more: '<circle cx="5" cy="10" r="1.1" fill="currentColor" stroke="none"/><circle cx="10" cy="10" r="1.1" fill="currentColor" stroke="none"/><circle cx="15" cy="10" r="1.1" fill="currentColor" stroke="none"/>',
  sun: '<circle cx="10" cy="10" r="3.2"/><path d="M10 2.8v1.6M10 15.6v1.6M2.8 10h1.6M15.6 10h1.6M4.9 4.9l1.1 1.1M14 14l1.1 1.1M4.9 15.1 6 14M14 6l1.1-1.1"/>',
  moon: '<path d="M15.5 12.2A6 6 0 0 1 7.8 4.5a6 6 0 1 0 7.7 7.7Z"/>',
  auto: '<circle cx="10" cy="10" r="6"/><path d="M10 4a6 6 0 0 1 0 12Z" fill="currentColor" stroke="none"/>',
  chevronDown: '<path d="m6 8 4 4 4-4"/>',
  chevronRight: '<path d="m8 6 4 4-4 4"/>',
  prev: '<path d="M8 5H6v10h2M14 7l-3 3 3 3"/>',
  next: '<path d="M12 5h2v10h-2M6 7l3 3-3 3"/>',
  search: '<circle cx="8.8" cy="8.8" r="4.6"/><path d="m12.3 12.3 4 4"/>',
  close: '<path d="m6 6 8 8M14 6l-8 8"/>',
  play: '<path d="M7 5.5v9l7.5-4.5Z"/>',
  fit: '<path d="M3.5 7.5v-4h4M16.5 7.5v-4h-4M3.5 12.5v4h4M16.5 12.5v4h-4"/>',
  plus: '<path d="M10 5v10M5 10h10"/>',
  minus: '<path d="M5 10h10"/>',
  anchor: '<path d="M10 3.5v13M6 7.5h8"/><path d="M6.5 13.5 10 16.5l3.5-3"/>',
  reset: '<path d="M5 8.5A5.5 5.5 0 1 1 5.6 13"/><path d="M4.5 4.5v4h4"/>',
  channels: '<path d="M3.5 6h13M3.5 10h13M3.5 14h13"/><circle cx="6" cy="6" r="0.9" fill="currentColor"/><circle cx="6" cy="10" r="0.9" fill="currentColor"/><circle cx="6" cy="14" r="0.9" fill="currentColor"/>',
  polarity: '<path d="M10 3.5v13M6.5 7 10 3.5 13.5 7M6.5 13 10 16.5l3.5-3.5"/>',
  retry: '<path d="M15.5 10A5.5 5.5 0 1 1 13.8 6"/><path d="M14.5 3v3.5H11"/>',
  check: '<path d="m5 10.5 3.2 3L15 6.5"/>',
  eye: '<path d="M2.5 10s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5-7.5-5-7.5-5Z"/><circle cx="10" cy="10" r="2.2"/>',
  eyeOff: '<path d="M2.5 10s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5-7.5-5-7.5-5Z" opacity=".45"/><path d="m4 16 12-12"/>',
};

export function icon(name, cls = '') {
  return `<svg class="ico ${cls}" viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" ` +
    `stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name] || ''}</svg>`;
}
