// DOM: page shell, text menus and popovers, check rows, virtual lists, bottom sheets, panel resizers.
// No native <select> or checkbox anywhere: every control is a button with ARIA state.

import { icon } from './icons.js';
import { clamp, debounce, formatDuration } from './util.js';

/** Tiny element builder. props: class, text, html, attrs via plain keys, on* handlers. */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style') el.style.cssText = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function iconButton(name, label, onclick, cls = '') {
  return h('button', { class: `ibtn ${cls}`, type: 'button', title: label, 'aria-label': label, html: icon(name), onclick });
}

/** A check row: check mark at the left of a row, label, optional dot and right-hand meta. */
export function checkRow(label, checked, onchange, { meta = '', dot = null, cls = '' } = {}) {
  const metaEl = h('span', { class: 'cr-meta num', text: meta });
  const el = h('button', { type: 'button', class: `check-row ${cls}`, role: 'checkbox', 'aria-checked': String(!!checked) },
    h('span', { class: 'cr-check', html: icon('check') }),
    dot ? h('i', { class: 'dot', style: `background:${dot}` }) : '',
    h('span', { class: 'cr-label', text: label }), metaEl);
  el.addEventListener('click', () => { if (el.disabled) return; const v = el.getAttribute('aria-checked') !== 'true'; el.set(v); onchange(v); });
  el.set = (v) => el.setAttribute('aria-checked', String(!!v));
  el.setDisabled = (d) => { el.disabled = !!d; };
  el.setMeta = (m) => { metaEl.textContent = m; };
  return el;
}

/** A text button (link-like). */
export function textButton(label, onclick, cls = '') {
  return h('button', { type: 'button', class: `tbtn ${cls}`, text: label, onclick });
}

/** Section header: 11 px uppercase muted, with optional controls at the right. */
export function sectionHeader(text, ...right) {
  const t = h('span', { class: 'sh-text', text });
  const el = h('div', { class: 'sec-head' }, t, h('span', { class: 'sh-right' }, ...right));
  el.setText = (s) => { t.textContent = s; };
  return el;
}

// ---------------------------------------------------------------------------
// Menus: content builders shared by the desktop popover and the in-place expansion in phone sheets.

/**
 * A list menu. items: [{value, label, sub, selected, disabled}]. onPick(value) is called and the menu closed.
 */
export function listMenu(items, onPick, close) {
  const el = h('div', { class: 'menu', role: 'menu' });
  for (const it of items) {
    const b = h('button', {
      type: 'button', class: `mi${it.selected ? ' sel' : ''}`, role: 'menuitemradio', 'aria-checked': String(!!it.selected),
      'data-item': '', 'aria-disabled': it.disabled ? 'true' : null,
    },
    h('span', { class: 'mi-check', html: it.selected ? icon('check') : '' }),
    h('span', { class: 'mi-text' }, h('span', { class: 'mi-label', text: it.label }), it.sub ? h('span', { class: 'mi-sub', text: it.sub }) : ''),
    it.meta ? h('span', { class: 'mi-meta num', text: it.meta }) : '');
    b.addEventListener('click', () => { if (it.disabled) return; onPick(it.value); close && close(); });
    el.append(b);
  }
  return el;
}

/** A row of plain text options; the selected one is ink with an accent underline. */
export function optionRow(label, options, selected, onPick) {
  const opts = h('span', { class: 'or-opts', role: 'radiogroup', 'aria-label': label });
  const btns = options.map((o) => {
    const b = h('button', { type: 'button', class: 'or-opt num', role: 'radio', 'data-item': '', text: o.label });
    b.addEventListener('click', () => { set(o.value); onPick(o.value); });
    opts.append(b);
    return b;
  });
  const set = (v) => btns.forEach((b, i) => {
    const on = options[i].value === v;
    b.classList.toggle('sel', on); b.setAttribute('aria-checked', String(on));
  });
  set(selected);
  const el = h('div', { class: 'opt-row' }, label ? h('span', { class: 'or-label', text: label }) : '', opts);
  el.set = set;
  return el;
}

/** Arrow-key movement between [data-item] buttons inside a container; Escape calls onEscape. */
export function menuKeys(container, onEscape) {
  container.addEventListener('keydown', (e) => {
    const items = [...container.querySelectorAll('[data-item]:not([disabled]):not([aria-disabled="true"])')];
    const i = items.indexOf(document.activeElement);
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); (items[i + 1] || items[0])?.focus(); }
    else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); (items[i - 1] || items[items.length - 1])?.focus(); }
    else if (e.key === 'Home') { e.preventDefault(); items[0]?.focus(); }
    else if (e.key === 'End') { e.preventDefault(); items[items.length - 1]?.focus(); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onEscape && onEscape(); }
  });
}

function focusFirst(container) {
  const sel = container.querySelector('[data-item].sel, [data-item][aria-checked="true"]') || container.querySelector('[data-item]');
  if (sel) sel.focus({ preventScroll: true });
}

/** Popover anchored to a button; stays inside the viewport and flips up when there is no room below. */
export class Popover {
  constructor(root) {
    this.el = h('div', { class: 'popover', 'aria-hidden': 'true' });
    root.append(this.el);
    this.anchor = null;
    menuKeys(this.el, () => this.close(true));
    document.addEventListener('pointerdown', (e) => {
      if (!this.isOpen) return;
      if (this.el.contains(e.target) || (this.anchor && this.anchor.contains(e.target))) return;
      this.close();
    }, true);
    window.addEventListener('resize', () => this.close());
  }
  get isOpen() { return this.el.classList.contains('open'); }
  open(anchor, content, { align = 'right', width = null } = {}) {
    if (this.anchor && this.anchor !== anchor) this.anchor.setAttribute('aria-expanded', 'false');
    this.anchor = anchor;
    this.el.replaceChildren(content);
    this.el.style.width = width ? `${width}px` : '';
    this.el.classList.add('visible');
    this.el.classList.remove('up');
    this.el.style.left = '0px'; this.el.style.top = '0px'; this.el.style.maxHeight = '';
    const r = anchor.getBoundingClientRect();
    const vw = document.documentElement.clientWidth, vh = window.innerHeight;
    const pw = Math.min(this.el.offsetWidth, vw - 16);
    let left = align === 'left' ? r.left : r.right - pw;
    left = clamp(left, 8, vw - pw - 8);
    const below = vh - r.bottom - 12, above = r.top - 12;
    const ph = this.el.scrollHeight;
    const up = ph > below && above > below;
    const room = Math.max(120, up ? above : below);
    this.el.style.maxHeight = `${room}px`;
    this.el.style.left = `${Math.round(left)}px`;
    this.el.style.top = up ? `${Math.round(r.top - 4 - Math.min(ph, room))}px` : `${Math.round(r.bottom + 4)}px`;
    this.el.classList.toggle('up', up);
    this.el.setAttribute('aria-hidden', 'false');
    void this.el.offsetHeight;
    this.el.classList.add('open');
    anchor.setAttribute('aria-expanded', 'true');
    focusFirst(this.el);
  }
  close(returnFocus = false) {
    if (!this.isOpen) return;
    this.el.classList.remove('open');
    this.el.setAttribute('aria-hidden', 'true');
    if (this.anchor) {
      this.anchor.setAttribute('aria-expanded', 'false');
      if (returnFocus) this.anchor.focus({ preventScroll: true });
    }
    const a = this.anchor;
    setTimeout(() => { if (!this.isOpen && this.anchor === a) this.el.classList.remove('visible'); }, 140);
  }
}

/**
 * Wire a button to a menu. build(close) returns the content. On desktop it opens in the popover; inside a sheet
 * it expands in place right after `inlineAfter` (default: the button).
 */
export function attachMenu(button, popover, build, { align = 'right', width = null, inlineAfter = null } = {}) {
  button.setAttribute('aria-haspopup', 'menu');
  button.setAttribute('aria-expanded', 'false');
  let inline = null;
  const closeInline = (returnFocus) => {
    if (!inline) return;
    const el = inline; inline = null;
    el.classList.remove('open');
    button.setAttribute('aria-expanded', 'false');
    setTimeout(() => el.remove(), 200);
    if (returnFocus) button.focus({ preventScroll: true });
  };
  button.closeMenu = () => { closeInline(); if (popover.anchor === button) popover.close(); };
  button.addEventListener('click', () => {
    if (button.closest('.sheet')) {
      if (inline) { closeInline(); return; }
      const content = build(() => closeInline(true));
      inline = h('div', { class: 'menu-inline' }, content);
      menuKeys(inline, () => closeInline(true));
      (inlineAfter || button).after(inline);
      button.setAttribute('aria-expanded', 'true');
      void inline.offsetHeight;
      inline.classList.add('open');
      focusFirst(inline);
      return;
    }
    if (popover.isOpen && popover.anchor === button) { popover.close(); return; }
    popover.open(button, build(() => popover.close(true)), { align, width });
  });
}

/** Top-bar menu button: muted key, ink value, chevron. */
export function menuButton(key, cls = '') {
  const k = h('span', { class: 'mb-key', text: key });
  const v = h('span', { class: 'mb-val num' });
  const b = h('button', { type: 'button', class: `menu-btn ${cls}` }, k, v, h('span', { class: 'mb-chev', html: icon('chevronDown') }));
  b.setValue = (s) => { v.textContent = s; b.title = `${key}: ${s}`; };
  return b;
}

/** Sheet row: label … value ›, which expands its menu in place. */
export function menuRow(label) {
  const v = h('span', { class: 'mr-val num' });
  const b = h('button', { type: 'button', class: 'menu-row' }, h('span', { class: 'mr-label', text: label }), v,
    h('span', { class: 'mr-chev', html: icon('chevronRight') }));
  b.setValue = (s) => { v.textContent = s; };
  return b;
}

// ---------------------------------------------------------------------------
// Virtual list: fixed row height, recycled row nodes, absolute positioning.

export class VirtualList {
  constructor(viewport, { rowH, render, onRange = () => {}, overscan = 6, onScroll = () => {} }) {
    this.vp = viewport;
    this.rowH = rowH;
    this.render = render;
    this.onRange = onRange;
    this.onScroll = onScroll;
    this.overscan = overscan;
    this.count = 0;
    this.spacer = h('div', { class: 'vlist-spacer' });
    this.vp.append(this.spacer);
    this.nodes = new Map();   // index -> node
    this.pool = [];
    this.vp.addEventListener('scroll', () => { this.update(); this.onScroll(); }, { passive: true });
    new ResizeObserver(() => this.update()).observe(this.vp);
  }
  setRowH(px) { if (px !== this.rowH) { this.rowH = px; this.setCount(this.count); } }
  setCount(n, { keepScroll = true } = {}) {
    this.count = n;
    this.spacer.style.height = `${n * this.rowH}px`;
    if (!keepScroll) this.vp.scrollTop = 0;
    this.refresh();
  }
  refresh() {
    for (const [, node] of this.nodes) { node.remove(); this.pool.push(node); }
    this.nodes.clear();
    this.update();
  }
  update() {
    const top = this.vp.scrollTop, hgt = this.vp.clientHeight || 400;
    const i0 = clamp(Math.floor(top / this.rowH) - this.overscan, 0, Math.max(0, this.count - 1));
    const i1 = clamp(Math.ceil((top + hgt) / this.rowH) + this.overscan, 0, this.count);
    for (const [i, node] of this.nodes) {
      if (i < i0 || i >= i1) { node.remove(); this.nodes.delete(i); this.pool.push(node); }
    }
    for (let i = i0; i < i1; i++) {
      if (this.nodes.has(i)) continue;
      const node = this.pool.pop() || h('div', { class: 'vrow' });
      node.style.transform = `translateY(${i * this.rowH}px)`;
      node.style.height = `${this.rowH}px`;
      node.dataset.index = i;
      this.render(i, node);
      this.spacer.append(node);
      this.nodes.set(i, node);
    }
    this.onRange(Math.floor(top / this.rowH), Math.ceil((top + hgt) / this.rowH));
  }
  rerender() { for (const [i, node] of this.nodes) this.render(i, node); }
  scrollToIndex(i, align = 'center') {
    const hgt = this.vp.clientHeight;
    const y = i * this.rowH;
    if (align === 'nearest' && y >= this.vp.scrollTop && y + this.rowH <= this.vp.scrollTop + hgt) return;
    this.vp.scrollTop = clamp(y - (hgt - this.rowH) / 2, 0, Math.max(0, this.count * this.rowH - hgt));
  }
}

/**
 * Row model of the recordings list: group headers are rows of their own. pages: Map page -> items[] (or absent),
 * total items, pageSize. Returns [{type: 'h'|'it'|'ph', i (item index), group}]. Pure.
 */
export function buildRecRows(pages, total, pageSize) {
  const rows = [];
  const item = (i) => { const p = pages.get(Math.floor(i / pageSize)); return Array.isArray(p) ? p[i % pageSize] : null; };
  const nPages = Math.ceil(total / pageSize);
  for (let p = 0; p < nPages; p++) {
    const a = p * pageSize, b = Math.min(total, a + pageSize);
    const page = pages.get(p);
    if (!Array.isArray(page)) { for (let i = a; i < b; i++) rows.push({ type: 'ph', i }); continue; }
    for (let i = a; i < b; i++) {
      const it = item(i);
      if (!it) { rows.push({ type: 'ph', i }); continue; }
      const prev = i > 0 ? item(i - 1) : null;
      if (it.group && (!prev || prev.group !== it.group)) rows.push({ type: 'h', i, group: it.group });
      rows.push({ type: 'it', i });
    }
  }
  return rows;
}

/** Recordings list with sparse pages of 200, fetched as the user scrolls; group headers are real rows. */
export class RecordingList {
  constructor(viewport, sticky, { fetchPage, onOpen, pageSize = 200, rowH = 30 }) {
    this.fetchPage = fetchPage;
    this.onOpen = onOpen;
    this.pageSize = pageSize;
    this.pages = new Map();
    this.total = 0;
    this.gen = 0;
    this.activeId = null;
    this.controllers = new Map();
    this.rows = [];
    this.sticky = sticky;
    this.onState = () => {};
    this.isVisible = () => true;   // polling a building listing pauses while the list is not shown
    this.pollTimer = null;
    this.paused = null;
    this.building = null;
    this.listing = null;
    this.list = new VirtualList(viewport, {
      rowH,
      render: (i, node) => this.renderRow(i, node),
      onRange: (a, b) => this.ensure(a, b),
      onScroll: () => this.updateSticky(),
    });
  }
  item(i) {
    const p = this.pages.get(Math.floor(i / this.pageSize));
    return Array.isArray(p) ? p[i % this.pageSize] || null : null;
  }
  firstItem() { return this.item(0); }
  async reset({ refresh = false } = {}) {
    this.gen++;
    clearTimeout(this.pollTimer); this.paused = null; this.building = null;
    for (const c of this.controllers.values()) c.abort();
    this.controllers.clear();
    this.pages.clear();
    this.total = 0;
    this.rows = [];
    this.list.setCount(0, { keepScroll: false });
    this.updateSticky();
    this.onState({ loading: true });
    try {
      const res = await this.load(0, this.gen, refresh);
      if (res !== 'building') this.onState({ loading: false, total: this.total, listing: this.listing });
    } catch (e) {
      if (e.name !== 'AbortError') this.onState({ loading: false, error: e });
    }
  }
  /** Ask again in 1.5 s while the listing is being made; pause while the list is hidden. */
  schedulePoll(page, gen) {
    clearTimeout(this.pollTimer);
    this.pollTimer = setTimeout(() => {
      if (gen !== this.gen) return;
      if (!this.isVisible()) { this.paused = { page, gen }; return; }
      this.load(page, gen).then((res) => {
        if (res !== 'building' && gen === this.gen) this.onState({ loading: false, total: this.total, listing: this.listing });
      }, (e) => { if (e.name !== 'AbortError' && gen === this.gen) { this.building = null; this.onState({ loading: false, error: e }); } });
    }, 1500);
  }
  /** Resume a paused poll (the list became visible again). */
  resume() {
    if (!this.paused || this.paused.gen !== this.gen) return;
    const p = this.paused; this.paused = null;
    this.schedulePoll(p.page, p.gen);
  }
  /** Rebuild the row model, keeping the first visible row where it is on screen. */
  rebuild() {
    const vp = this.list.vp, rh = this.list.rowH;
    const topRow = this.rows[Math.floor(vp.scrollTop / rh)];
    const offset = vp.scrollTop % rh;
    this.rows = buildRecRows(this.pages, this.total, this.pageSize);
    this.list.count = this.rows.length;
    this.list.spacer.style.height = `${this.rows.length * rh}px`;
    if (topRow && vp.scrollTop > 0) {
      const j = this.rows.findIndex((r) => r.i === topRow.i && (r.type === 'h') === (topRow.type === 'h'));
      if (j >= 0) vp.scrollTop = j * rh + offset;
    }
    this.list.refresh();
    this.updateSticky();
  }
  async load(page, gen, refresh = false) {
    if (this.pages.has(page)) return;
    this.pages.set(page, 'loading');
    const ctl = new AbortController();
    this.controllers.set(page, ctl);
    try {
      const r = await this.fetchPage(page * this.pageSize, this.pageSize, ctl.signal, refresh);
      if (gen !== this.gen) return;
      if (r.listing && r.listing.state === 'building') {
        this.pages.delete(page);
        this.building = { elapsed: r.listing.elapsed_s || 0, at: Date.now() };
        if (page === 0) this.onState({ building: this.building });
        this.schedulePoll(page, gen);
        return 'building';
      }
      this.building = null;
      if (r.listing) this.listing = r.listing;
      this.pages.set(page, r.items || []);
      this.total = r.total;
      this.rebuild();
    } catch (e) {
      if (gen === this.gen) this.pages.delete(page);
      throw e;
    } finally {
      this.controllers.delete(page);
    }
  }
  ensure(a, b) {
    if (!this.total || !this.rows.length) return;
    const ia = (this.rows[Math.max(0, a - 20)] || this.rows[0]).i;
    const ib = (this.rows[Math.min(this.rows.length - 1, b + 20)] || this.rows[this.rows.length - 1]).i;
    const p0 = Math.floor(ia / this.pageSize), p1 = Math.floor(ib / this.pageSize);
    for (let p = p0; p <= p1; p++) if (!this.pages.has(p)) this.load(p, this.gen).catch(() => {});
    for (const [p, ctl] of this.controllers) if (p < p0 - 1 || p > p1 + 1) { ctl.abort(); this.controllers.delete(p); this.pages.delete(p); }
  }
  setActive(id) { this.activeId = id; this.list.rerender(); }
  setRowH(px) { this.list.setRowH(px); this.updateSticky(); }
  renderRow(r, node) {
    const row = this.rows[r];
    node.onclick = null;
    node.removeAttribute('aria-current');
    node.removeAttribute('title');
    if (!row) { node.className = 'vrow'; node.replaceChildren(); return; }
    if (row.type === 'h') {
      node.className = 'vrow rec-head';
      node.replaceChildren(h('span', { text: row.group }));
      return;
    }
    const it = row.type === 'it' ? this.item(row.i) : null;
    if (!it) {
      node.className = 'vrow rec-row placeholder';
      node.innerHTML = '<span class="skel-line"></span>';
      return;
    }
    const active = it.id === this.activeId;
    node.className = 'vrow rec-row' + (active ? ' active' : '');
    if (active) node.setAttribute('aria-current', 'true');
    node.replaceChildren(
      h('span', { class: 'rec-name', text: it.name || it.id }),
      h('span', { class: 'rec-meta num', text: it.duration_s != null ? formatDuration(it.duration_s) : '' }));
    node.title = it.id;
    node.tabIndex = 0;
    node.onclick = () => this.onOpen(it, row.i);
    node.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); this.onOpen(it, row.i); } };
  }
  /** The sticky copy of the current group's header: only once its real header has scrolled out, same geometry. */
  updateSticky() {
    const st = this.sticky;
    if (!st) return;
    const rh = this.list.rowH, top = this.list.vp.scrollTop;
    const r0 = Math.floor(top / rh);
    const row = this.rows[r0];
    let show = !!row && top > 0 && !(row.type === 'h' && top % rh === 0);
    let group = '';
    if (show) {
      for (let j = r0; j >= 0; j--) if (this.rows[j].type === 'h') { group = this.rows[j].group; break; }
      if (!group || (row.type === 'h' && r0 === 0 && top === 0)) show = false;
      // The real header at r0 is partly visible: it is already at the top, so no copy.
      if (row.type === 'h') show = false;
    }
    let shift = 0;
    if (show) {
      const next = this.rows[r0 + 1];
      if (next && next.type === 'h') shift = Math.min(0, (r0 + 1) * rh - top - rh);
    }
    st.textContent = group;
    st.style.height = `${rh}px`;
    st.style.width = `${this.list.vp.clientWidth}px`;   // the rows' own width: never over the scrollbar
    st.style.transform = `translateY(${shift}px)`;
    st.classList.toggle('on', show);
  }
}

// ---------------------------------------------------------------------------
// Bottom sheet (phone) with a drag handle, eased open/close and a backdrop.

export class Sheet {
  constructor(root) {
    this.backdrop = h('div', { class: 'sheet-backdrop', onclick: () => this.close() });
    this.title = h('div', { class: 'sheet-title' });
    this.body = h('div', { class: 'sheet-body' });
    this.handle = h('div', { class: 'sheet-handle', 'aria-hidden': 'true' }, h('span'));
    this.closeBtn = iconButton('close', 'Close', () => this.close(), 'sheet-close');
    this.el = h('section', { class: 'sheet', role: 'dialog', 'aria-modal': 'true', 'aria-hidden': 'true' },
      this.handle, h('header', { class: 'sheet-head' }, this.title, this.closeBtn), this.body);
    root.append(this.backdrop, this.el);
    this.current = null;
    this.onClose = () => {};
    this.bindDrag();
  }
  get isOpen() { return this.el.classList.contains('open'); }
  open(name, title, content, { tall = false } = {}) {
    if (this.current && this.current !== content && this.current.parentNode === this.body) this.body.removeChild(this.current);
    this.current = content;
    if (content.parentNode !== this.body) this.body.append(content);
    this.name = name;
    this.title.textContent = title;
    this.el.classList.toggle('tall', tall);
    this.el.style.removeProperty('--drag');
    this.el.setAttribute('aria-hidden', 'false');
    this.gen = (this.gen || 0) + 1;
    this.el.classList.add('visible');
    this.backdrop.classList.add('visible');
    void this.el.offsetHeight;
    this.el.classList.add('open'); this.backdrop.classList.add('open');
  }
  close() {
    if (!this.isOpen && !this.el.classList.contains('visible')) return;
    this.el.classList.remove('open'); this.backdrop.classList.remove('open');
    this.el.setAttribute('aria-hidden', 'true');
    this.el.style.removeProperty('--drag');
    const gen = this.gen;
    setTimeout(() => {
      if (gen === this.gen && !this.isOpen) { this.el.classList.remove('visible'); this.backdrop.classList.remove('visible'); }
    }, 400);
    const name = this.name; this.name = null;
    this.onClose(name);
  }
  bindDrag() {
    let y0 = null, last = 0, lastT = 0, vel = 0, id = null;
    const start = (e) => {
      id = e.pointerId; y0 = e.clientY; last = e.clientY; lastT = e.timeStamp; vel = 0;
      this.el.classList.add('dragging');
      e.currentTarget.setPointerCapture(id);
    };
    const move = (e) => {
      if (y0 == null || e.pointerId !== id) return;
      const dy = Math.max(0, e.clientY - y0);
      const dt = e.timeStamp - lastT;
      if (dt > 0) vel = (e.clientY - last) / dt;
      last = e.clientY; lastT = e.timeStamp;
      this.el.style.setProperty('--drag', `${dy}px`);
    };
    const end = (e) => {
      if (y0 == null || e.pointerId !== id) return;
      const dy = e.clientY - y0;
      y0 = null;
      this.el.classList.remove('dragging');
      if (dy > Math.min(140, this.el.offsetHeight * 0.3) || vel > 0.6) this.close();
      else this.el.style.removeProperty('--drag');
    };
    for (const el of [this.handle, this.el.querySelector('.sheet-head')]) {
      el.addEventListener('pointerdown', (e) => { if (e.target.closest('button')) return; start(e); });
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', end);
      el.addEventListener('pointercancel', end);
    }
  }
}

// ---------------------------------------------------------------------------
// Panel resizer: an invisible 8 px strip over the panel's inner hairline.

/**
 * side: 'left' | 'right'. getWidth() / setWidth(px, {live}) / reset() are supplied by the caller, which owns the
 * clamping. onDrag() runs every frame of the drag (to redraw the canvas).
 */
export function panelResizer(side, { getWidth, setWidth, reset, onDrag = () => {} }) {
  const el = h('div', {
    class: `resizer resizer-${side}`, role: 'separator', 'aria-orientation': 'vertical', tabindex: '0',
    'aria-label': side === 'left' ? 'Resize the recordings panel' : 'Resize the side panel',
  });
  let startX = 0, startW = 0, id = null;
  const dir = side === 'left' ? 1 : -1;
  el.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    e.preventDefault();
    id = e.pointerId; startX = e.clientX; startW = getWidth();
    el.setPointerCapture(id);
    el.classList.add('dragging');
    document.documentElement.classList.add('resizing');
  });
  el.addEventListener('pointermove', (e) => {
    if (e.pointerId !== id) return;
    setWidth(startW + dir * (e.clientX - startX), { live: true });
    onDrag();
  });
  const end = (e) => {
    if (e.pointerId !== id) return;
    id = null;
    el.classList.remove('dragging');
    document.documentElement.classList.remove('resizing');
    setWidth(getWidth(), { live: false });
    onDrag();
  };
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', end);
  el.addEventListener('dblclick', () => { reset(); onDrag(); });
  el.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    const d = (e.key === 'ArrowRight' ? 16 : -16) * dir;
    setWidth(getWidth() + d, { live: false });
    onDrag();
  });
  return el;
}

// ---------------------------------------------------------------------------
// Page shell

export function buildShell(root) {
  const canvas = h('canvas', { class: 'plot-canvas', 'aria-label': 'EEG signal view', tabindex: '0' });
  const plotWrap = h('div', { class: 'plot-wrap' }, canvas);
  const bannerText = h('div', { class: 'banner-text' });
  const bannerRetry = textButton('Retry', null, 'banner-retry');
  const bannerClose = iconButton('close', 'Dismiss', null, 'small');
  const banner = h('div', { class: 'banner', role: 'status', 'aria-hidden': 'true' }, h('span', { class: 'banner-dot' }), bannerText, bannerRetry, bannerClose);
  const emptyNote = h('div', { class: 'plot-empty', 'aria-hidden': 'true' });
  plotWrap.append(emptyNote);
  const stage = h('main', { class: 'stage' }, banner, plotWrap);

  const leftInner = h('div', { class: 'panel-inner' });
  const left = h('aside', { class: 'panel panel-left', 'aria-label': 'Recordings' }, leftInner);
  const tabsEl = h('div', { class: 'tabs', role: 'tablist' });
  const rightBody = h('div', { class: 'panel-body' });
  const rightInner = h('div', { class: 'panel-inner' }, h('div', { class: 'tabs-wrap' }, tabsEl), rightBody);
  const right = h('aside', { class: 'panel panel-right', 'aria-label': 'Events, model, channels and file' }, rightInner);

  const btnLeft = iconButton('panelLeft', 'Recordings panel', null, 'tb-left');
  const btnRight = iconButton('panelRight', 'Side panel', null, 'tb-right');
  const titleName = h('span', { class: 'title-name' });
  const titleMeta = h('span', { class: 'title-meta num' });
  const title = h('button', { type: 'button', class: 'title' }, titleName, titleMeta, h('span', { class: 'title-chev', html: icon('chevronDown') }));
  const menus = h('div', { class: 'tb-menus' });
  const toolEnd = h('div', { class: 'tb-end' });
  const toolbar = h('header', { class: 'toolbar' }, btnLeft, title, h('div', { class: 'tb-spacer' }), menus, toolEnd);

  const bottomBtns = {};
  const bottom = h('nav', { class: 'bottombar', 'aria-label': 'Controls' },
    ...[['recordings', 'Recordings', 'recordings'], ['display', 'Display', 'display'], ['annotations', 'Events', 'annotations'], ['model', 'Model', 'model'], ['more', 'More', 'more']]
      .map(([k, label, ic]) => (bottomBtns[k] = h('button', { type: 'button', class: 'bb-btn', 'aria-label': label, html: `${icon(ic)}<span>${label}</span>` }))));

  const body = h('div', { class: 'body' }, left, stage, right);
  const app = h('div', { class: 'app' }, toolbar, body, bottom);
  root.append(app);
  const sheet = new Sheet(document.body);
  const popover = new Popover(document.body);
  return {
    app, canvas, plotWrap, stage, banner, bannerText, bannerRetry, bannerClose, emptyNote,
    body, left, leftInner, right, rightInner, rightBody, tabsEl, btnLeft, btnRight,
    title, titleName, titleMeta, toolbar, menus, toolEnd, bottom, bottomBtns, sheet, popover,
  };
}

/** Search field with no box: a bottom hairline and a muted magnifier. */
export function searchBox(placeholder, onsearch, ms = 220) {
  const input = h('input', { type: 'text', class: 'search-input', placeholder, autocomplete: 'off', spellcheck: 'false', 'aria-label': placeholder, enterkeyhint: 'search' });
  const d = debounce(() => onsearch(input.value.trim()), ms);
  input.addEventListener('input', d);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { d.cancel(); onsearch(input.value.trim()); }
    if (e.key === 'Escape' && input.value) { input.value = ''; d.cancel(); onsearch(''); }
  });
  return h('label', { class: 'search' }, h('span', { class: 'search-ico', html: icon('search') }), input);
}
