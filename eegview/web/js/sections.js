// Chrome: the top bar's text menus, the left panel (recordings), the right panel (Events, Model, Channels, File),
// the phone sheets, and the panel resizers. Each section is built once and moved by place().

import {
  h, iconButton, checkRow, textButton, sectionHeader, listMenu, optionRow, attachMenu, menuButton, menuRow,
  VirtualList, RecordingList, searchBox, panelResizer,
} from './ui.js';
import { icon } from './icons.js';
import { formatHMS, formatDuration, formatClock, parseClock, filterSummary, pageLabel, listedAgo, SENS_STEPS } from './util.js';
import { HP_OPTIONS, LP_OPTIONS, NOTCH_OPTIONS } from './state.js';
import { flattenItems, sortItems, colorKey, voteColor } from './annotations.js';
import { channelSide, isEegKind } from './channels.js';
import { clampPanelWidth, PANEL_LIMITS } from './layout.js';
import { sideColor } from './plot.js';
import { buildMeasures } from './measures.js';
import { buildPredict } from './predict-panel.js';
import { TREND_ROWS } from './trends.js';

const SPANS = [
  { value: 10, label: '10 s' }, { value: 30, label: '30 s' }, { value: 60, label: '1 min' },
  { value: 300, label: '5 min' }, { value: 3600, label: '1 h' }, { value: 'all', label: 'All' },
];
const hzOpt = (list) => list.map((x) => ({ value: x, label: x ? String(x) : 'Off' }));
const whereLabel = (d) => (d.where === 'local' ? 'local' : d.where);
const ROW_H = { desktop: { rec: 30, ann: 28 }, phone: { rec: 40, ann: 40 } };

// ================================================================ Colour key
// What the trace colours mean, for readers who do not know the electrode naming scheme.
/** Unit as shown: the micro sign for microvolts. */
const unitLabel = (u) => (u === 'uV' ? '\u00b5V' : (u || ''));

const COLOUR_KEY = [['left', 'Left'], ['right', 'Right'], ['mid', 'Midline'], ['other', 'Other']];
const COLOUR_NOTE = 'Blue traces come from the left side of the head, red from the right, and dark ones from the midline. '
  + 'The names say the same: odd numbers are on the left, even numbers on the right, and z is the midline (F3, F4, Fz). '
  + 'Grey rows are other signals, such as the heart.';
function colourKey({ note = true } = {}) {
  return h('div', { class: 'ckey' },
    h('div', { class: 'ckey-row' }, ...COLOUR_KEY.map(([k, label]) =>
      h('span', { class: 'ckey-item' }, h('span', { class: 'ckey-dot', style: `background: var(--c-${k})` }), h('span', { text: label })))),
    note ? h('p', { class: 'ckey-note', text: COLOUR_NOTE }) : null);
}

export function buildSections(app) {
  const ui = app.ui;
  const pop = ui.popover;
  const rowH = () => (app.compact ? ROW_H.phone : ROW_H.desktop);

  // ================================================================ menu contents (shared by bar and sheets)

  function montageMenu(close) {
    const rec = app.rec;
    if (!rec) return h('div', { class: 'menu-empty', text: 'No recording open' });
    return listMenu(rec.montages.map((m) => ({
      value: m.id, label: m.name, selected: m.id === app.montageId, disabled: !m.available,
      sub: m.available ? '' : (m.why || 'unavailable') + (m.missing && m.missing.length ? ` · missing ${m.missing.join(', ')}` : ''),
      meta: m.available ? String(m.channels.length) : '',
    })), (id) => app.setMontage(id), close);
  }
  function filtersMenu() {
    return h('div', { class: 'menu menu-filters' },
      optionRow('High-pass Hz', hzOpt(HP_OPTIONS), app.st.hp, (v) => app.setFilter('hp', v)),
      optionRow('Low-pass Hz', hzOpt(LP_OPTIONS), app.st.lp, (v) => app.setFilter('lp', v)),
      optionRow('Notch Hz', hzOpt(NOTCH_OPTIONS), app.st.n, (v) => app.setFilter('n', v)));
  }
  function sensMenu(close) {
    return listMenu(SENS_STEPS.map((s) => ({ value: s, label: `${s} µV`, selected: s === app.st.sens })), (v) => app.setSens(v), close);
  }
  function pageMenu(close) {
    const cur = app.rec ? pageLabel(app.view.target.span, app.rec.duration_s) : '';
    return listMenu(SPANS.map((s) => ({ value: s.value, label: s.label, selected: s.label === cur, meta: shortcutFor(s.value) })),
      (v) => app.setSpan(v), close);
  }
  const shortcutFor = (v) => ({ 10: '1', 30: '2', 60: '3', 300: '4', all: 'f' }[v] || '');
  function moreMenu(close) {
    const neg = checkRow('Negative up', app.st.neg, (v) => app.setPolarity(v));
    neg.setAttribute('data-item', '');
    const fit = h('button', { type: 'button', class: 'mi', 'data-item': '' }, h('span', { class: 'mi-check' }), h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: 'Fit recording' })), h('span', { class: 'mi-meta', text: 'f' }));
    fit.onclick = () => { app.fit(); close(); };
    const keys = h('button', { type: 'button', class: 'mi', 'data-item': '' }, h('span', { class: 'mi-check' }), h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: 'Colours and shortcuts' })), h('span', { class: 'mi-meta', text: '?' }));
    keys.onclick = () => { close(); showShortcuts(); };
    return h('div', { class: 'menu' },
      h('div', { class: 'menu-group' }, optionRow('Theme', [{ value: 'auto', label: 'Auto' }, { value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }], app.theme, (v) => app.setTheme(v))),
      neg, h('div', { class: 'menu-sep' }), fit, keys);
  }

  // ================================================================ top bar

  const mbMontage = menuButton('Montage', 'mb-montage');
  const mbFilters = menuButton('Filters');
  const mbSens = menuButton('Sensitivity');
  const mbPage = menuButton('Page');
  attachMenu(mbMontage, pop, montageMenu, { width: 280 });
  attachMenu(mbFilters, pop, filtersMenu);
  attachMenu(mbSens, pop, sensMenu, { width: 140 });
  attachMenu(mbPage, pop, pageMenu, { width: 160 });
  ui.menus.append(mbMontage, mbFilters, mbSens, mbPage);
  // Trend strip: on/off and one check row per strip row; disabled, with the service's reason, when unavailable.
  const mbTrends = menuButton('Trends', 'mb-trends');
  attachMenu(mbTrends, pop, trendsMenu, { width: 250 });
  ui.menus.append(mbTrends);
  function trendsMenu() {
    const av = app.trendsAvailability();
    const ch = app.trendChoice();
    const master = checkRow('Trend strip', av.ok && ch.on, (v) => { app.setTrends({ on: v }); sync(); });
    const rows = TREND_ROWS.map((r) => checkRow(r.name, av.ok && ch.rows.has(r.id), (v) => { app.setTrends({ row: r.id, value: v }); sync(); }));
    for (const el of [master, ...rows]) { el.setAttribute('data-item', ''); el.setDisabled(!av.ok); }
    rows.forEach((el, i) => { el.title = TREND_ROWS[i].tip; });
    function sync() {
      const c = app.trendChoice();
      master.set(c.on);
      rows.forEach((el, i) => { el.set(c.rows.has(TREND_ROWS[i].id)); el.classList.toggle('tr-dim', !c.on); });
    }
    if (av.ok) sync();
    // Predictions: one row per head shown (its strip row), under its own caption.
    const pr = app.pred ? app.pred.stripMenuRows() : [];
    const predRows = pr.map((r) => {
      const el = checkRow(r.name, r.on, (v) => app.pred.setStrip(r.id, v));
      el.setAttribute('data-item', '');
      return el;
    });
    return h('div', { class: 'menu menu-trends' }, master, h('div', { class: 'menu-sep' }), ...rows,
      !av.ok ? h('div', { class: 'menu-caption', text: av.why || (app.rec ? 'Trends are not available for this recording.' : 'No recording open') }) : null,
      predRows.length ? h('div', { class: 'menu-sep' }) : null, predRows.length ? h('div', { class: 'menu-caption', text: 'Predictions' }) : null, ...predRows);
  }
  function refreshTrends() {
    const av = app.trendsAvailability();
    mbTrends.setValue(av.ok ? (app.trendChoice().on ? 'On' : 'Off') : '\u2014');
    if (!av.ok) mbTrends.title = `Trends: ${av.why || 'not available for this recording'}`;
    mbTrends.classList.toggle('mb-off', !av.ok || !app.trendChoice().on);
  }
  const moreBtn = iconButton('more', 'More', null, 'tb-more');
  attachMenu(moreBtn, pop, moreMenu, { width: 240 });
  ui.toolEnd.append(ui.btnRight, moreBtn);

  function refreshDisplay() {
    const rec = app.rec;
    const m = rec && rec.montages.find((x) => x.id === app.montageId);
    const filt = filterSummary(app.st.hp, app.st.lp, app.st.n);
    mbMontage.setValue(m ? m.name : '—');
    mbFilters.setValue(filt);
    mbSens.setValue(`${app.st.sens} µV`);
    rowMontage.setValue(m ? m.name : '—');
    rowFilters.setValue(filt);
    rowSens.setValue(`${app.st.sens} µV`);
    negRow.set(app.st.neg);
    refreshTitle();
  }
  let lastPage = '';
  function setSpanActive(span, dur) {
    const label = pageLabel(span, dur);
    if (label === lastPage) return;
    lastPage = label;
    mbPage.setValue(label);
    rowPage.setValue(label);
  }

  // Keyboard shortcuts overlay.
  const kbd = h('div', { class: 'kbd', role: 'dialog', 'aria-label': 'Trace colours and keyboard shortcuts', 'aria-hidden': 'true', tabindex: '-1' });
  const kbdBack = h('div', { class: 'kbd-back' });
  kbd.append(h('div', { class: 'sec-head' }, h('span', { class: 'sh-text', text: 'Trace colours' }), h('span', { class: 'sh-right' }, iconButton('close', 'Close', () => hideShortcuts(), 'small'))),
    colourKey(),
    h('div', { class: 'sec-head' }, h('span', { class: 'sh-text', text: 'Keyboard shortcuts' })),
    ...[['← →', 'Page back and forward'], ['↑ ↓', 'Larger, smaller traces'], ['+ −', 'Zoom in, out'],
      ['1 2 3 4', '10 s, 30 s, 1 min, 5 min'], ['f', 'Fit the recording'], ['[ ]', 'Previous, next event'],
      ['Double-click', 'Zoom in at the pointer'], ['Ctrl + wheel', 'Zoom at the pointer'],
      ['Shift + drag', 'Measure a stretch: duration, frequency, peak-to-peak; drag its edges to adjust'],
      ['Trend strip', 'Click or drag to go there. Asymmetry bars below the line (blue): left alpha/delta lower; above (red): right lower'],
      ['. ,', 'next / previous marked window'], ['r', 'run the model on the view'],
      ['Esc', 'Close a menu, clear a measurement']]
      .map(([k, d]) => h('div', { class: 'kbd-row' }, h('span', { class: 'kbd-key', text: k }), h('span', { text: d }))));
  document.body.append(kbdBack, kbd);
  kbdBack.onclick = () => hideShortcuts();
  kbd.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.stopPropagation(); hideShortcuts(); } });
  let kbdReturn = null;
  function showShortcuts() {
    kbdReturn = document.activeElement;
    kbd.classList.add('visible'); kbdBack.classList.add('visible');
    void kbd.offsetHeight;
    kbd.classList.add('open'); kbdBack.classList.add('open');
    kbd.setAttribute('aria-hidden', 'false');
    kbd.focus();
  }
  function hideShortcuts() {
    kbd.classList.remove('open'); kbdBack.classList.remove('open');
    kbd.setAttribute('aria-hidden', 'true');
    setTimeout(() => { if (!kbd.classList.contains('open')) { kbd.classList.remove('visible'); kbdBack.classList.remove('visible'); } }, 160);
    if (kbdReturn && kbdReturn.focus) kbdReturn.focus({ preventScroll: true });
  }
  app.showShortcuts = showShortcuts;

  // ================================================================ recordings (left panel / sheet)

  const dsBtn = h('button', { type: 'button', class: 'ds-btn' }, h('span', { class: 'ds-name' }), h('span', { class: 'ds-where' }), h('span', { class: 'mb-chev', html: icon('chevronDown') }));
  attachMenu(dsBtn, pop, (close) => {
    const menu = listMenu(app.datasets.map((d) => ({
      value: d.id, label: d.name, selected: app.ds && app.ds.id === d.id, disabled: d.status === 'offline',
      sub: d.status === 'offline' ? `${whereLabel(d)} · offline${d.note ? ' · ' + d.note : ''}` : `${whereLabel(d)} · ${String(d.format || '').toUpperCase()}`,
    })), (id) => app.openDataset(id, { openFirst: true }), close);
    if (app.ds) {
      const r = h('button', { type: 'button', class: 'mi', 'data-item': '' }, h('span', { class: 'mi-check' }),
        h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: 'Refresh list' }), h('span', { class: 'mi-sub', text: `List ${app.ds.name} again from its files` })));
      r.onclick = () => { close(); refreshList(); };
      menu.append(h('div', { class: 'menu-sep' }), r);
    }
    return menu;
  }, { align: 'left', width: 300 });
  const recCountText = h('span', { class: 'rc-text' });
  const recAge = h('span', { class: 'rc-age' });
  const recCount = h('div', { class: 'caption num rec-count' }, recCountText, recAge);
  const recNote = h('div', { class: 'caption rec-note' });
  const recSticky = h('div', { class: 'rec-head rec-sticky', 'aria-hidden': 'true' });
  const recViewport = h('div', { class: 'vlist rec-list', role: 'list' });
  const recEmpty = h('div', { class: 'list-empty' });
  let query = '';
  const search = searchBox('Filter recordings', (q) => { query = q; resetRecordings(); });
  const recordings = h('section', { class: 'sec sec-recordings' },
    h('div', { class: 'pad rec-top' }, dsBtn, search, recCount, recNote),
    h('div', { class: 'rec-list-wrap' }, recViewport, recSticky, recEmpty));
  const recList = new RecordingList(recViewport, recSticky, {
    rowH: rowH().rec,
    fetchPage: (offset, limit, signal, refresh) => app.api.recordings(app.ds.id, query, offset, limit, signal, refresh),
    onOpen: (it) => { app.openRecording(it); if (app.compact) ui.sheet.close(); },
  });
  // A listing being made: one calm line whose elapsed time counts up locally between polls.
  let buildTimer = null;
  const showBuilding = (b) => {
    clearInterval(buildTimer);
    const tick = () => {
      if (!recList.building) { clearInterval(buildTimer); return; }
      const s = Math.round(b.elapsed + (Date.now() - b.at) / 1000);
      recCountText.textContent = `Listing recordings… ${s} s`;
    };
    tick();
    buildTimer = setInterval(tick, 250);
  };
  recList.onState = (s) => {
    recEmpty.classList.remove('on');
    recAge.textContent = ''; recNote.textContent = '';
    if (s.building) { showBuilding(s.building); return; }
    clearInterval(buildTimer);
    if (s.loading) { recCountText.textContent = 'Loading…'; return; }
    if (s.error) {
      recCountText.textContent = '';
      recEmpty.replaceChildren(h('p', { text: s.error.message }), textButton('Retry', resetRecordings));
      recEmpty.classList.add('on');
      app.showError(s.error, resetRecordings);
      return;
    }
    recCountText.textContent = s.total ? `${s.total.toLocaleString('en-US')} recording${s.total === 1 ? '' : 's'}` : '';
    const ago = s.listing ? listedAgo(s.listing.age_s) : '';
    recAge.textContent = ago ? ` · ${ago}` : '';
    recNote.textContent = (s.listing && s.listing.note) || '';
    if (!s.total) {
      recEmpty.replaceChildren(h('p', { text: query ? `No recordings match “${query}”.` : 'This dataset has no recordings.' }));
      recEmpty.classList.add('on');
    }
  };
  function resetRecordings() {
    if (!app.ds) return Promise.resolve();
    return recList.reset();
  }
  function refreshList() {
    if (!app.ds) return;
    recList.reset({ refresh: true });
  }
  recList.isVisible = () => (app.compact ? ui.sheet.isOpen && ui.sheet.name === 'recordings' : !ui.app.classList.contains('left-closed'));
  function refreshDatasets() {
    const d = app.ds;
    dsBtn.querySelector('.ds-name').textContent = d ? d.name : 'Datasets';
    dsBtn.querySelector('.ds-where').textContent = d ? `· ${whereLabel(d)}` : '';
    dsBtn.title = d ? `${d.name} · ${whereLabel(d)}` : '';
    refreshTitle();
  }

  // ================================================================ Events

  const evNotes = h('div', { class: 'notes' });
  const evTracks = h('div', { class: 'ev-tracks' });
  const evEmpty = h('div', { class: 'list-empty' });
  const prevBtn = iconButton('prev', 'Previous event ([)', () => app.stepAnnotation(-1), 'small');
  const nextBtn = iconButton('next', 'Next event (])', () => app.stepAnnotation(1), 'small');
  const allHead = sectionHeader('All events', prevBtn, nextBtn);
  const evViewport = h('div', { class: 'vlist ev-list', role: 'list' });
  const evListWrap = h('div', { class: 'ev-list-wrap' }, allHead, evViewport);
  const events = h('section', { class: 'sec sec-events' }, h('div', { class: 'ev-top' }, evTracks, evNotes), evEmpty, evListWrap);
  let evRows = [];
  let evActive = null;
  const evVL = new VirtualList(evViewport, {
    rowH: rowH().ann,
    render: (i, node) => {
      const r = evRows[i];
      node.className = 'vrow ev-row' + (r && r.item === evActive ? ' active' : '');
      if (!r) { node.replaceChildren(); return; }
      const col = r.track.kind === 'votes' ? voteColor(r.track, r.item, app.ann.colors) : app.ann.colors.get(colorKey(r.track, r.label));
      const dec = r.t1 > r.t0 && r.t1 - r.t0 < 1 ? 1 : 0;
      node.replaceChildren(
        h('span', { class: 'ev-time mono', text: formatHMS(r.t0, dec) }),
        h('i', { class: 'dot', style: `background:${col}` }),
        h('span', { class: 'ev-label', text: r.label }),
        h('span', { class: 'ev-chan', text: r.channel }));
      node.title = `${r.track.name}: ${r.label}${r.channel ? ' (' + r.channel + ')' : ''}, ${formatHMS(r.t0, 2)}${r.t1 > r.t0 ? ' – ' + formatHMS(r.t1, 2) : ''}`;
      node.tabIndex = 0;
      const go = () => { evActive = r.item; evVL.rerender(); app.frameItem(r.item); if (app.compact) ui.sheet.close(); };
      node.onclick = go;
      node.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } };
    },
  });
  function rebuildEvList() {
    const a = app.ann;
    const tracks = a.tracks.filter((t) => a.laneTracks.includes(t));
    evRows = sortItems(flattenItems(tracks).filter((r) => a.isOn(r.track, r.label)), 'time', true);
    allHead.setText(`All events · ${evRows.length.toLocaleString('en-US')}`);
    evVL.setCount(evRows.length);
  }
  function refreshAnnotations(loading = false) {
    const a = app.ann;
    evNotes.replaceChildren(...(a.notes || []).map((n) => h('p', { text: n })));
    evEmpty.classList.remove('on');
    const showList = (on) => { evListWrap.classList.toggle('hidden', !on); };
    if (loading || app.annLoading) {
      evTracks.replaceChildren(h('div', { class: 'skel-line wide' }), h('div', { class: 'skel-line' }));
      evRows = []; evVL.setCount(0); showList(false);
      return;
    }
    if (app.annError) {
      evTracks.replaceChildren();
      evEmpty.replaceChildren(h('p', { text: app.annError.message }));
      evEmpty.classList.add('on'); showList(false);
      return;
    }
    if (!a.tracks.length || a.tracks.every((t) => !t.items.length)) {
      evTracks.replaceChildren();
      evEmpty.replaceChildren(h('p', { text: app.rec ? 'No annotations for this recording' : '' }));
      evEmpty.classList.toggle('on', !!app.rec); showList(false);
      evRows = []; evVL.setCount(0);
      return;
    }
    showList(true);
    evTracks.replaceChildren(...a.tracks.filter((t) => t.items.length).map(trackBlock));
    rebuildEvList();
  }
  function trackBlock(tr) {
    const a = app.ann, st = app.st;
    const visible = a.laneTracks.includes(tr);
    const labels = [...tr.labels];
    for (const it of tr.items) if (!labels.includes(it.label)) labels.push(it.label);
    const counts = new Map();
    for (const it of tr.items) counts.set(it.label, (counts.get(it.label) || 0) + 1);
    const eye = iconButton(visible ? 'eye' : 'eyeOff', visible ? `Hide ${tr.name}` : `Show ${tr.name}`, () => {
      const s = new Set(st.lanesOff);
      if (visible) s.add(tr.id); else s.delete(tr.id);
      st.lanesOff = [...s];
      app.applyTrackVisibility(); refreshAnnotations();
    }, 'small eye' + (visible ? '' : ' off'));
    eye.setAttribute('aria-pressed', String(visible));
    const rows = labels.filter((l) => counts.get(l)).map((lab) => {
      const on = a.isOn(tr, lab);
      const b = h('button', { type: 'button', class: `legend-row${on ? '' : ' off'}`, 'aria-pressed': String(on), title: on ? `Hide ${lab}` : `Show ${lab}` },
        h('i', { class: 'dot', style: `background:${a.colors.get(colorKey(tr, lab))}` }),
        h('span', { class: 'lr-label', text: lab }),
        h('span', { class: 'lr-count num', text: String(counts.get(lab) || 0) }));
      b.onclick = () => {
        const key = `${tr.id}:${lab}`;
        const off = new Set(st.labelsOff);
        if (off.has(key)) off.delete(key); else off.add(key);
        st.labelsOff = [...off];
        app.applyTrackVisibility(); refreshAnnotations();
      };
      return b;
    });
    return h('div', { class: `track${visible ? '' : ' hidden-track'}` },
      sectionHeader(`${tr.name} · ${tr.items.length.toLocaleString('en-US')}`, eye), ...rows);
  }
  function highlightAnnotation(item) {
    evActive = item;
    const i = evRows.findIndex((r) => r.item === item);
    if (i >= 0) evVL.scrollToIndex(i, 'nearest');
    evVL.rerender();
  }

  // ================================================================ Model

  const modelBtn = h('button', { type: 'button', class: 'ds-btn model-btn' }, h('span', { class: 'ds-name' }), h('span', { class: 'mb-chev', html: icon('chevronDown') }));
  attachMenu(modelBtn, pop, (close) => listMenu(app.models.map((m) => ({
    value: m.id, label: m.name || m.id, selected: app.model && app.model.id === m.id,
    sub: `${m.window_s} s windows · ${m.tokens_per_window} tokens${m.weights ? '' : ' · no weights'}`,
  })), (id) => app.setModel(id), close), { align: 'left', width: 300 });
  const modelDesc = h('div', { class: 'desc' });
  const cWin = checkRow('Window grid', app.st.mw, (v) => app.setModelFlag('mw', v));
  const cTok = checkRow('Token boundaries', app.st.mt, (v) => app.setModelFlag('mt', v));
  const cP = checkRow('Boundary probability', app.st.mp, (v) => app.setModelFlag('mp', v));
  const runBtn = h('button', { type: 'button', class: 'obtn', text: 'Run on view', onclick: () => app.runView() });
  const cFollow = checkRow('Follow view', app.st.mf, (v) => app.setModelFlag('mf', v));
  const runStatus = h('div', { class: 'caption num' });
  const runNote = h('div', { class: 'desc' });
  const anchorBtn = textButton('Anchor grid at cursor', () => app.anchorAtCursor());
  const offsetLine = h('div', { class: 'offset-line num' });
  const rampBar = h('div', { class: 'ramp' });
  const tokNote = h('div', { class: 'desc' });
  // The lab's token overlay: the last section of the Model tab, shown only when the server lists models.
  const model = h('div', { class: 'sec-model' }, h('div', { class: 'pad' },
    modelBtn, modelDesc,
    h('div', { class: 'group' }, cWin, cTok, cP),
    h('div', { class: 'group run' }, runBtn, cFollow), runStatus, runNote,
    h('div', { class: 'group' }, anchorBtn, offsetLine),
    h('div', { class: 'group legend' }, rampBar, h('div', { class: 'ramp-ends' }, h('span', { text: 'less change' }), h('span', { text: 'more' }))),
    tokNote));
  function refreshModel() {
    syncModelTab();
    const m = app.model;
    modelBtn.querySelector('.ds-name').textContent = m ? (m.name || m.id) : (app.modelsError ? 'Models unavailable' : 'No models');
    modelBtn.disabled = !app.models.length;
    cWin.set(app.st.mw); cTok.set(app.st.mt); cP.set(app.st.mp); cFollow.set(app.st.mf);
    if (m) {
      const facts = [`${m.window_s} s windows`, `${m.tokens_per_window} tokens`];
      if (m.token_s) facts.push(`${+(+m.token_s).toFixed(3)} s each`);
      facts.push(m.cut_mode ? `${m.cut_mode} cuts` : m.chunking);
      modelDesc.replaceChildren(h('div', { class: 'num', text: facts.join(' · ') }), h('div', { text: m.note || m.channels || '' }));
      modelDesc.title = [m.channels, m.note].filter(Boolean).join('\n');
      const hasRouter = m.chunking === 'dynamic' || m.cut_mode === 'learned';
      cP.classList.toggle('hidden', !hasRouter);
      const noWeights = !m.weights;
      runBtn.disabled = noWeights || !app.rec;
      cFollow.setDisabled(noWeights);
      runNote.textContent = noWeights ? 'No weights for this model: the grid is shown, runs are unavailable.' : '';
      tokNote.textContent = m.token_edges_s ? '' : 'Token boundaries depend on the signal: run the model.';
    } else {
      modelDesc.replaceChildren(h('div', { text: app.modelsError ? app.modelsError.message : 'No models are registered.' }));
      runBtn.disabled = true; cFollow.setDisabled(true); cP.classList.add('hidden');
      runNote.textContent = ''; tokNote.textContent = '';
    }
    const off = app.st.mo || 0;
    offsetLine.replaceChildren();
    if (off) offsetLine.append(h('span', { text: `Grid offset ${off.toFixed(off < 10 ? 1 : 0)} s · ` }), textButton('Reset', () => app.resetOffset()));
    anchorBtn.disabled = !m || !app.rec;
    rampBar.style.background = `linear-gradient(90deg, ${app.rampCss(0)}, ${app.rampCss(1)})`;
    refreshModelStatus();
  }
  function refreshModelStatus() {
    let running = 0, queued = 0, failed = 0, lastErr = null;
    for (const e of app.runner.entries.values()) {
      if (e.status === 'running') running++;
      else if (e.status === 'queued') queued++;
      else if (e.status === 'error') { failed++; lastErr = e.error; }
    }
    const busy = running + queued;
    runBtn.textContent = busy ? `Running ${busy}…` : 'Run on view';
    runBtn.classList.toggle('busy', !!busy);
    const bits = [];
    if (failed) bits.push(`${failed} failed${lastErr ? ': ' + lastErr.message : ''}`);
    if (app.tooManyWindows) bits.push(`ran the 30 nearest of ${app.tooManyWindows} windows`);
    runStatus.textContent = bits.join(' · ');
  }

  // ================================================================ Measures (measures.js)

  const measures = buildMeasures(app, {
    isVisible: () => !app.compact && rightTab === 'measures' && !ui.app.classList.contains('right-closed'),
  });

  // ================================================================ Model: predictions (predict-panel.js)

  const predict = buildPredict(app, {
    isVisible: () => (app.compact ? ui.sheet.isOpen && ui.sheet.name === 'model' : rightTab === 'model' && !ui.app.classList.contains('right-closed')),
  });

  // ================================================================ Channels

  const chanList = h('div', { class: 'chan-list' });
  const chanHead = sectionHeader('Channels', textButton('All', () => app.channelsPreset('all')), h('span', { class: 'sh-dot', text: '·' }), textButton('EEG only', () => app.channelsPreset('eeg')));
  const channels = h('section', { class: 'sec sec-channels' }, h('div', { class: 'pad' }, chanHead, colourKey(), chanList));
  function refreshChannels() {
    const m = app.rec && app.rec.montages.find((x) => x.id === app.montageId);
    const chans = m ? m.channels : [];
    const hidden = new Set(app.st.hide);
    const shownN = chans.filter((c) => !hidden.has(c.name)).length;
    chanHead.setText(chans.length ? `Channels · ${shownN}/${chans.length}` : 'Channels');
    chanList.replaceChildren(...chans.map((c) => checkRow(c.name, !hidden.has(c.name), (v) => app.toggleChannel(c.name, v), {
      dot: sideColor(app.pal, channelSide(c.name), c.kind), meta: unitLabel(c.unit),
    })));
    rowChannels.setValue(chans.length ? `${shownN}/${chans.length}` : '');
    measures.refreshMontage();
  }

  // ================================================================ File

  const fileBody = h('div', { class: 'pad' });
  const file = h('section', { class: 'sec sec-file' }, fileBody);
  function refreshFile() {
    const rec = app.rec, ds = app.ds;
    if (!rec) { fileBody.replaceChildren(h('div', { class: 'list-empty on', text: app.recLoading ? 'Loading…' : 'No recording open' })); return; }
    const m = rec.montages.find((x) => x.id === app.montageId);
    const nEeg = m ? m.channels.filter((c) => isEegKind(c.kind)).length : 0;
    const clock0 = parseClock(rec.start);
    const info = rec.info || {};
    const rows = [
      ['Recording', rec.name || rec.id, false],
      ['Dataset', ds ? ds.name : '', false],
      ['Location', ds ? whereLabel(ds) : '', false],
      ['Format', info.format || (ds && ds.format ? ds.format.toUpperCase() : ''), false],
      ['Duration', formatHMS(rec.duration_s), true],
      ['Sampling rate', `${+rec.fs.toFixed(2)} Hz`, true],
      ['Channels', m ? `${m.channels.length}${nEeg !== m.channels.length ? ` (${nEeg} EEG)` : ''}` : '', true],
      ['Start', clock0 != null ? formatClock(clock0, 0) : '—', true],
      ['Equipment', info.equipment || '', false],
    ].filter((r) => r[1]);
    fileBody.replaceChildren(
      sectionHeader('Recording'),
      h('dl', { class: 'deflist' }, ...rows.flatMap(([k, v, mono]) => [h('dt', { text: k }), h('dd', { class: mono ? 'mono' : '', text: v, title: v })])),
      (info.notes && info.notes.length) ? sectionHeader('Notes') : '',
      ...(info.notes || []).map((n) => h('p', { class: 'note-p', text: n })));
  }

  // ================================================================ phone-only pieces

  const rowMontage = menuRow('Montage');
  const rowFilters = menuRow('Filters');
  const rowSens = menuRow('Sensitivity');
  const rowPage = menuRow('Page');
  const rowChannels = menuRow('Channels');
  attachMenu(rowMontage, pop, montageMenu);
  attachMenu(rowFilters, pop, filtersMenu);
  attachMenu(rowSens, pop, (close) => h('div', { class: 'menu menu-wrap' }, optionRow('', SENS_STEPS.map((s) => ({ value: s, label: String(s) })), app.st.sens, (v) => { app.setSens(v); close(); }), h('div', { class: 'menu-caption', text: 'µV per row' })));
  attachMenu(rowPage, pop, (close) => h('div', { class: 'menu menu-wrap' }, optionRow('', SPANS, SPANS.find((s) => s.label === lastPage)?.value, (v) => { app.setSpan(v); close(); })));
  attachMenu(rowChannels, pop, () => chanBlockForSheet());
  function chanBlockForSheet() {
    const wrap = h('div', { class: 'menu chan-inline' },
      h('div', { class: 'sec-head' }, h('span', { class: 'sh-text', text: '' }), h('span', { class: 'sh-right' }, textButton('All', () => { app.channelsPreset('all'); rebuildInline(); }), h('span', { class: 'sh-dot', text: '·' }), textButton('EEG only', () => { app.channelsPreset('eeg'); rebuildInline(); }))));
    wrap.append(colourKey());
    const list = h('div', {});
    const rebuildInline = () => {
      const m = app.rec && app.rec.montages.find((x) => x.id === app.montageId);
      const hidden = new Set(app.st.hide);
      list.replaceChildren(...(m ? m.channels : []).map((c) => checkRow(c.name, !hidden.has(c.name), (v) => { app.toggleChannel(c.name, v); }, { dot: sideColor(app.pal, channelSide(c.name), c.kind), meta: unitLabel(c.unit) })));
    };
    rebuildInline();
    wrap.append(list);
    return wrap;
  }
  const display = h('section', { class: 'sec sec-display' }, h('div', { class: 'pad rows' }, rowMontage, rowFilters, rowSens, rowPage, rowChannels));
  const negRow = checkRow('Negative up', app.st.neg, (v) => app.setPolarity(v));
  const themeRow = optionRow('Theme', [{ value: 'auto', label: 'Auto' }, { value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }], app.theme, (v) => app.setTheme(v));
  const fitRow = h('button', { type: 'button', class: 'menu-row', onclick: () => { app.fit(); ui.sheet.close(); } }, h('span', { class: 'mr-label', text: 'Fit recording' }), h('span', { class: 'mr-val' }), h('span', { class: 'mr-chev', html: icon('fit') }));
  const more = h('section', { class: 'sec sec-more' }, h('div', { class: 'pad rows' }, themeRow, negRow, fitRow), h('div', { class: 'more-file' }));

  function refreshTheme() {
    themeRow.set(app.theme);
    rampBar.style.background = `linear-gradient(90deg, ${app.rampCss(0)}, ${app.rampCss(1)})`;
    refreshChannels();
    measures.refreshTheme();
    predict.onShow();
  }

  // ================================================================ right-panel tabs

  const tabs = [['measures', 'Measures', measures.el], ['events', 'Events', events], ['model', 'Model', predict.el], ['channels', 'Channels', channels], ['file', 'File', file]];
  const tabBtns = {};
  for (const [id, label] of tabs) {
    const b = h('button', { type: 'button', class: 'tab', role: 'tab', text: label, 'aria-selected': 'false' });
    b.onclick = () => showTab(id);
    tabBtns[id] = b;
    ui.tabsEl.append(b);
  }
  // Every tab is offered; the Model tab's last section (the lab's token overlay) only when the server lists models.
  const offeredTabs = () => tabs.map((t) => t[0]);
  ui.tabsEl.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const ids = offeredTabs();
    const i = ids.indexOf(rightTab) + (e.key === 'ArrowRight' ? 1 : -1);
    showTab(ids[(i + ids.length) % ids.length]); tabBtns[rightTab].focus();
  });
  // wantTab: the tab last chosen (kept in storage); rightTab: the one shown, which is Events while the wanted one
  // is not offered.
  let wantTab = 'events';
  try { wantTab = localStorage.getItem('eegview-tab') || 'events'; } catch { /* ignore */ }
  if (!tabs.some((t) => t[0] === wantTab)) wantTab = 'events';
  let rightTab = wantTab;
  const shownTab = (id) => (offeredTabs().includes(id) ? id : 'events');
  function syncModelTab() {
    predict.setTokens(app.models.length > 0 ? model : null);
    if (shownTab(wantTab) !== rightTab) showTab(wantTab);
  }
  function showTab(want) {
    wantTab = want;
    const id = shownTab(want);
    rightTab = id;
    for (const [k, b] of Object.entries(tabBtns)) { b.classList.toggle('on', k === id); b.setAttribute('aria-selected', String(k === id)); b.tabIndex = k === id ? 0 : -1; }
    try { localStorage.setItem('eegview-tab', want); } catch { /* ignore */ }
    if (!app.compact) {
      ui.rightBody.replaceChildren(tabs.find((t) => t[0] === id)[2]);
      if (id === 'events') requestAnimationFrame(() => evVL.update());
      if (id === 'measures') requestAnimationFrame(() => measures.onShow());
      if (id === 'model') requestAnimationFrame(() => predict.onShow());
    }
  }

  // ================================================================ sheets (phone)

  const sheets = {
    recordings: ['Recordings', recordings, true],
    display: ['Display', display, false],
    annotations: ['Events', events, true],
    model: ['Model', predict.el, false],
    more: ['More', more, false],
  };
  function openSheet(name) {
    const [title, el, tall] = sheets[name];
    if (name === 'more') more.querySelector('.more-file').replaceChildren(file);
    if (name === 'display') refreshChannels();
    for (const [k, b] of Object.entries(ui.bottomBtns)) b.classList.toggle('on', k === name);
    ui.sheet.open(name, title, el, { tall });
    if (name === 'recordings') { requestAnimationFrame(() => recList.list.update()); recList.resume(); }
    if (name === 'annotations') requestAnimationFrame(() => evVL.update());
    if (name === 'model') predict.onShow();
  }
  ui.sheet.onClose = () => { for (const b of Object.values(ui.bottomBtns)) b.classList.remove('on'); };
  for (const [k, b] of Object.entries(ui.bottomBtns)) b.onclick = () => (ui.sheet.isOpen && ui.sheet.name === k ? ui.sheet.close() : openSheet(k));
  ui.title.onclick = () => { if (app.compact) openSheet('recordings'); };

  // ================================================================ panels: open/closed, widths, resizers

  const PANEL_KEY = 'eegview-panels';
  // Panels sit beside the plot at every desktop width. In a narrow window only one is open at a time, so the plot
  // keeps a usable width: opening one closes the other.
  const narrow = matchMedia('(max-width: 1100px)');
  let panels = { left: true, right: !narrow.matches, lw: PANEL_LIMITS.left.def, rw: PANEL_LIMITS.right.def };
  try { panels = { ...panels, ...JSON.parse(localStorage.getItem(PANEL_KEY) || '{}') }; } catch { /* ignore */ }
  // What is shown: the stored choice, except that both panels are never open together at a narrow width. The
  // stored choice itself is only changed by the buttons, so widening the window brings both panels back.
  const shown = () => ({ left: panels.left, right: panels.right && !(narrow.matches && panels.left) });
  narrow.addEventListener('change', () => applyPanels(false));
  const save = () => { try { localStorage.setItem(PANEL_KEY, JSON.stringify(panels)); } catch { /* ignore */ } };
  function othersFor(side) {
    if (narrow.matches) return 0;
    const v = shown();
    return side === 'left' ? (v.right ? panels.rw : 0) : (v.left ? panels.lw : 0);
  }
  function applyWidths() {
    panels.lw = clampPanelWidth('left', panels.lw, window.innerWidth, othersFor('left'));
    panels.rw = clampPanelWidth('right', panels.rw, window.innerWidth, othersFor('right'));
    ui.app.style.setProperty('--lw', `${panels.lw}px`);
    ui.app.style.setProperty('--rw', `${panels.rw}px`);
  }
  function applyPanels(doSave = true) {
    const v = shown();
    ui.app.classList.toggle('left-closed', !v.left);
    ui.app.classList.toggle('right-closed', !v.right);
    ui.btnLeft.setAttribute('aria-pressed', String(v.left));
    ui.btnRight.setAttribute('aria-pressed', String(v.right));
    applyWidths();
    if (doSave) save();
  }
  ui.btnLeft.onclick = () => { panels.left = !shown().left; applyPanels(); if (panels.left) recList.resume(); };
  ui.btnRight.onclick = () => {
    panels.right = !shown().right;
    if (panels.right && narrow.matches) panels.left = false;
    applyPanels();
  };
  window.addEventListener('resize', () => applyWidths());
  for (const side of ['left', 'right']) {
    const key = side === 'left' ? 'lw' : 'rw';
    const r = panelResizer(side, {
      getWidth: () => panels[key],
      setWidth: (w, { live }) => {
        panels[key] = clampPanelWidth(side, w, window.innerWidth, othersFor(side));
        ui.app.style.setProperty(side === 'left' ? '--lw' : '--rw', `${panels[key]}px`);
        r.setAttribute('aria-valuenow', String(panels[key]));
        if (!live) save();
      },
      reset: () => { panels[key] = PANEL_LIMITS[side].def; applyWidths(); save(); },
      onDrag: () => app.invalidate(),
    });
    r.setAttribute('aria-valuemin', String(PANEL_LIMITS[side].min));
    r.setAttribute('aria-valuemax', String(PANEL_LIMITS[side].max));
    ui.body.append(r);
  }
  // Keep redrawing while panels slide so the canvas follows the width smoothly.
  for (const p of [ui.left, ui.right]) p.addEventListener('transitionrun', () => {
    const until = performance.now() + 320;
    const tick = () => { app.invalidate(); if (performance.now() < until) requestAnimationFrame(tick); };
    tick();
  });
  applyPanels(false);

  function place(compact) {
    ui.sheet.close();
    pop.close();
    recList.setRowH(rowH().rec);
    evVL.setRowH(rowH().ann);
    if (compact) {
      for (const el of [recordings, display, events, channels, file, more, measures.el, predict.el]) el.remove();
      ui.rightBody.replaceChildren();
    } else {
      ui.leftInner.replaceChildren(recordings);
      showTab(wantTab);
    }
    requestAnimationFrame(() => { recList.list.update(); evVL.update(); });
  }

  // ================================================================ title

  function refreshTitle() {
    const rec = app.rec, ds = app.ds;
    const name = rec ? (rec.name || rec.id) : (app.recItem ? app.recItem.name || app.recItem.id : '');
    ui.titleName.textContent = name;
    ui.title.title = name;
    const bits = [];
    if (ds) bits.push(ds.name, whereLabel(ds));
    if (rec) {
      const m = rec.montages.find((x) => x.id === app.montageId);
      if (m) bits.push(`${m.channels.length} ch`);
      bits.push(`${+rec.fs.toFixed(1)} Hz`, formatDuration(rec.duration_s));
    }
    ui.titleMeta.textContent = bits.join(' · ');
    document.title = name ? `${name} — pEEGui` : 'pEEGui';
  }
  function setRecordingTitle() { refreshTitle(); refreshFile(); }
  function setEmpty(text) {
    ui.emptyNote.textContent = text;
    ui.emptyNote.classList.toggle('on', !!text);
  }

  return {
    refreshDatasets, resetRecordings, firstRecording: () => recList.firstItem(),
    setRecordingTitle, setActiveRecording: (id) => recList.setActive(id),
    refreshDisplay: () => { refreshDisplay(); refreshFile(); }, refreshChannels, refreshAnnotations, refreshModel, refreshModelStatus, refreshTheme,
    setSpanActive, highlightAnnotation, place, setEmpty, openSheet, refreshFile,
    measuresFrame: () => measures.frame(), refreshMeasures: () => measures.refresh(),
    predictFrame: () => predict.frame(), refreshPredict: () => predict.refresh(),
    refreshTrends,
  };
}
