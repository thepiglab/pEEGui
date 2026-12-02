// Channel-name handling: normalisation, side of the head, matching annotation channels to rows.
// Pure functions; no DOM.

// Old and new 10-20 names for the same positions.
const ALIASES = { T7: 'T3', T8: 'T4', P7: 'T5', P8: 'T6' };
// Reference suffixes that do not name a second electrode.
const REF_SUFFIX = /-(REF|LE|AR|AVG|AV|CAR|M1|M2|A1|A2|A1A2|LINKED|MEAN)$/;

/** Normalise one electrode name: uppercase, strip "EEG " prefixes, map T7->T3 etc. */
export function normElectrode(name) {
  let s = String(name).toUpperCase().trim();
  s = s.replace(/^(EEG|EOG|ECG|EKG|EMG)[\s_:]+/, '');
  s = s.replace(/\s+/g, '');
  return ALIASES[s] ?? s;
}

/** Normalise a channel name; bipolar names keep their '-' between the two electrodes. */
export function normChannel(name) {
  let s = String(name).toUpperCase().trim();
  s = s.replace(/^(EEG|EOG|ECG|EKG|EMG)[\s_:]+/, '');
  s = s.replace(/\s+/g, '');
  s = s.replace(REF_SUFFIX, '');
  return s.split('-').map((p) => ALIASES[p] ?? p).join('-');
}

/** Electrodes named by a channel ("FP1-F7" -> ["FP1","F7"], "EEG C3-REF" -> ["C3"]). */
export function electrodesOf(name) {
  return normChannel(name).split('-').filter(Boolean);
}

/** 'L' (odd), 'R' (even), 'Z' (midline) or '' for an electrode name. */
export function electrodeSide(e) {
  const m = /^([A-Z]+?)(\d+|Z)$/.exec(e);
  if (!m) return '';
  if (m[2] === 'Z') return 'Z';
  return (+m[2]) % 2 === 1 ? 'L' : 'R';
}

/** Side of a channel: all electrodes on one side -> that side; left+midline -> left; mixed -> ''. */
export function channelSide(name) {
  const sides = new Set(electrodesOf(name).map(electrodeSide));
  sides.delete('');
  if (sides.size === 0) return '';
  if (sides.has('L') && sides.has('R')) return '';
  if (sides.has('L')) return 'L';
  if (sides.has('R')) return 'R';
  return 'Z';
}

// Reference suffixes that never name an electrode (unlike A1/A2/M1/M2, which TCP derivations end in: T4-A2).
const NON_ELECTRODE_REF = /-(REF|LE|AR|AVG|AV|CAR|A1A2|LINKED|MEAN)$/;

/** A channel name as a derivation: like normChannel, but an ear electrode after the '-' is kept ("T4-A2"). */
function pairName(name) {
  let s = String(name).toUpperCase().trim();
  s = s.replace(/^(EEG|EOG|ECG|EKG|EMG)[\s_:]+/, '');
  s = s.replace(/\s+/g, '');
  s = s.replace(NON_ELECTRODE_REF, '');
  return s.split('-').map((p) => ALIASES[p] ?? p).join('-');
}

/**
 * Does a displayed channel (row name) match an annotation's `channel`?
 * A derivation ("FP1-F7", "T4-A2") must equal the row; an electrode ("F7") must be one of the row's electrodes.
 */
export function channelMatches(rowName, annChannel) {
  if (!annChannel) return true;
  const p = pairName(annChannel);
  if (p.includes('-')) return pairName(rowName) === p || normChannel(rowName) === p;
  return electrodesOf(rowName).includes(normChannel(annChannel));
}

/**
 * Indexes of the rows (by name) that an annotation channel highlights. A derivation that no row shows (a TCP
 * pair in the as-recorded or average-reference montage) falls back to the rows of its two electrodes alone
 * ("FP1-F7" -> rows FP1 and F7, "EEG FP1-REF"), never to other derivations that merely share an electrode.
 */
export function matchingRows(rowNames, annChannel) {
  const out = [];
  rowNames.forEach((n, i) => { if (channelMatches(n, annChannel)) out.push(i); });
  if (out.length || !annChannel) return out;
  const p = pairName(annChannel);
  if (!p.includes('-')) return out;
  const pair = p.split('-');
  rowNames.forEach((n, i) => {
    const el = electrodesOf(n);
    if (el.length === 1 && pair.includes(el[0])) out.push(i);
  });
  return out;
}

/**
 * Match a model-run row ("FP1") to a displayed row: exact normalised equality,
 * or a referential row whose only electrode is that one.
 */
export function modelRowMatches(rowName, modelChannel) {
  const r = normChannel(rowName), m = normChannel(modelChannel);
  return r === m;
}

const EEG_KINDS = new Set(['eeg', 'eog']);
export const isEegKind = (k) => EEG_KINDS.has(k);

/** Short label for the gutter: drops a type prefix and a reference suffix ("EEG Fp1-REF" -> "Fp1"). */
export function shortName(name) {
  const s = String(name).trim()
    .replace(/^(EEG|EOG|EMG)[\s_:]+/i, '')
    .replace(/-(REF|LE|AR|AVG|AV|CAR|LINKED|MEAN)$/i, '');
  if (!s) return String(name);
  // Polysomnography labels such as "EOG horizontal" or "Resp oro-nasal" (a type word, then a lower-case
  // description): the gutter keeps the type word.
  const m = /^([A-Za-z][A-Za-z0-9]*)\s+[a-z][a-z\s-]*$/.exec(String(name).trim());
  return m ? m[1] : s;
}
