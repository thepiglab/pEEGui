import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatTime, decimalsFor, chooseTicks, parseClock, formatClock, formatDuration, scaleBarValue,
  stepSens, SENS_STEPS, mixColors, makeRamp, hexToRgb, lowerBound, tickSteps, formatHMS, filterSummary, pageLabel, listedAgo,
} from '../../eegview/web/js/util.js';

test('formatHMS, filter summary, page label, listing age', () => {
  assert.equal(formatHMS(0), '00:00:00');
  assert.equal(formatHMS(63.46, 1), '00:01:03.5');
  assert.equal(formatHMS(59.96, 1), '00:01:00.0');
  assert.equal(formatHMS(28800), '08:00:00');
  assert.equal(filterSummary(0.5, 70, 0), '0.5–70 Hz');
  assert.equal(filterSummary(0.5, 70, 60), '0.5–70 Hz · notch 60');
  assert.equal(filterSummary(0, 0, 0), 'Off');
  assert.equal(filterSummary(1, 0, 50), '> 1 Hz · notch 50');
  assert.equal(pageLabel(10, 600), '10 s');
  assert.equal(pageLabel(600, 600), 'All');
  assert.equal(pageLabel(3600, 28800), '1 h');
  assert.equal(listedAgo(5021), '');
  assert.equal(listedAgo(86400 * 3.2), 'listed 3 days ago');
  assert.equal(listedAgo(86400), 'listed 1 day ago');
  assert.equal(listedAgo(86400 * 20), 'listed 2 weeks ago');
});

test('formatTime: m:ss, h:mm:ss, decimals, rounding carry', () => {
  assert.equal(formatTime(0), '0:00');
  assert.equal(formatTime(65), '1:05');
  assert.equal(formatTime(3599), '59:59');
  assert.equal(formatTime(3600), '1:00:00');
  assert.equal(formatTime(65, 0, true), '0:01:05');
  assert.equal(formatTime(12.5, 1), '0:12.5');
  assert.equal(formatTime(12.25, 2), '0:12.25');
  assert.equal(formatTime(59.96, 1), '1:00.0');
  assert.equal(formatTime(0.004, 3), '0:00.004');
  assert.equal(formatTime(-5), '−0:05');
});

test('decimalsFor follows the tick step', () => {
  assert.equal(decimalsFor(1), 0);
  assert.equal(decimalsFor(0.5), 1);
  assert.equal(decimalsFor(0.2), 1);
  assert.equal(decimalsFor(0.05), 2);
  assert.equal(decimalsFor(0.001), 3);
});

test('chooseTicks: spacing at least the label width, multiples of the step, inside the range', () => {
  for (const [t0, span, w] of [[0, 10, 1000], [123.4, 0.6, 1200], [0, 3600, 900], [5000, 28800, 340], [1, 1.5, 375]]) {
    const r = chooseTicks(t0, span, w, 72);
    assert.ok(tickSteps.includes(r.step));
    assert.ok(r.step * w / span >= 72 || r.step === tickSteps.at(-1), `${span}: step ${r.step}`);
    const smaller = tickSteps[tickSteps.indexOf(r.step) - 1];
    if (smaller) assert.ok(smaller * w / span < 72, 'smallest step that fits');
    for (const t of r.major) {
      assert.ok(t >= t0 - 1e-9 && t <= t0 + span + 1e-9);
      assert.ok(Math.abs(t / r.step - Math.round(t / r.step)) < 1e-6);
    }
    for (const t of r.minorTicks) assert.ok(Math.abs(t / r.minor - Math.round(t / r.minor)) < 1e-6);
  }
  const sub = chooseTicks(10, 1, 1000);
  assert.ok(sub.step < 1 && sub.dec >= 1, 'sub-second ticks when zoomed in');
  const big = chooseTicks(0, 7200, 1000);
  assert.ok([600, 900, 1800].includes(big.step), 'minute-based steps for hours');
});

test('clock time of day only, never the date', () => {
  const c = parseClock('2076-11-06T11:42:54');
  assert.equal(c, 11 * 3600 + 42 * 60 + 54);
  assert.equal(formatClock(c, 6), '11:43:00');
  assert.equal(formatClock(parseClock('2076-11-06T23:59:58'), 5), '00:00:03');
  assert.equal(formatClock(c, 0.25, 1), '11:42:54.3');
  assert.equal(parseClock(null), null);
  assert.equal(parseClock('nonsense'), null);
  assert.ok(!/2076|11-06/.test(formatClock(c, 100)));
});

test('formatDuration', () => {
  assert.equal(formatDuration(45), '45 s');
  assert.equal(formatDuration(600), '10 min');
  assert.equal(formatDuration(3600), '1 h 00 min');
  assert.equal(formatDuration(28800), '8 h 00 min');
  assert.equal(formatDuration(null), '');
});

test('sensitivity steps and scale bar', () => {
  assert.equal(SENS_STEPS[0], 1);
  assert.equal(SENS_STEPS.at(-1), 2000);
  assert.equal(stepSens(70, 1), 100);
  assert.equal(stepSens(70, -1), 50);
  assert.equal(stepSens(1, -1), 1);
  assert.equal(stepSens(2000, 1), 2000);
  assert.equal(scaleBarValue(0.5, 40), 50);     // 0.5 px/uV, 40 px -> 80 uV max -> 50
  assert.equal(scaleBarValue(2, 40), 20);
  assert.equal(scaleBarValue(0.1, 40), 200);
});

test('colour mixing and ramp', () => {
  assert.equal(mixColors(['#ff0000', '#0000ff'], [1, 0]), '#ff0000');
  assert.equal(mixColors(['#ff0000', '#0000ff'], [0, 0]), null);
  const m = hexToRgb(mixColors(['#ff0000', '#0000ff'], [1, 1]));
  assert.ok(m[0] > 150 && m[2] > 150 && m[1] < 10, 'linear-light mix is bright');
  for (const dark of [false, true]) {
    const r = makeRamp(16, 55, dark);
    assert.equal(r.length, 16);
    const lum = r.map((h) => { const [a, b, c] = hexToRgb(h); return 0.2126 * a + 0.7152 * b + 0.0722 * c; });
    for (let i = 1; i < lum.length; i++) assert.ok(dark ? lum[i] > lum[i - 1] : lum[i] < lum[i - 1], 'monotone lightness');
  }
});

test('lowerBound', () => {
  assert.equal(lowerBound([1, 3, 5], 0), 0);
  assert.equal(lowerBound([1, 3, 5], 3), 1);
  assert.equal(lowerBound([1, 3, 5], 6), 3);
});

test('autoSens: about two robust amplitudes per row, on the step grid', async () => {
  const { autoSens, SENS_DEFAULT } = await import('../../eegview/web/js/util.js');
  assert.equal(autoSens([69, 64, 76, 84, 86, 102, 125]), 200);
  assert.equal(autoSens([48, 32, 17, 15, 22, 24, 10]), 50);
  assert.equal(autoSens([]), SENS_DEFAULT);
  assert.equal(autoSens([0, NaN]), SENS_DEFAULT);
  assert.equal(autoSens([1]), 10);          // never absurdly sensitive
  assert.equal(autoSens([5000]), 500);      // nor absurdly coarse
});
