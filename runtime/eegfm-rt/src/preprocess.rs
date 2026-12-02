//! The preprocessing the encoders were trained and evaluated with (the reference Python conditioning), in float64:
//!
//! 1. notch at the mains frequency and its harmonics below sfreq / 2 - 1 Hz: `mne.filter.notch_filter` defaults
//!    (FIR band-stop, firwin design with a Hamming window, notch widths f / 200, transition bands 0.5 Hz, filter
//!    length ceil(3.3 / 0.5 * sfreq) made odd, zero phase, `reflect_limited` edge padding);
//! 2. `mne.filter.filter_data(x, sfreq, 0.3, 75)` (band-pass; high-pass only when 75 >= sfreq / 2 - 1): automatic
//!    transition bands (0.3 Hz below, min(18.75, sfreq / 2 - 75) Hz above), length ceil(3.3 / 0.3 * sfreq) made
//!    odd, same design, phase and padding;
//! 3. `scipy.signal.resample_poly` to 200 Hz with up / down from `Fraction(200 / sfreq).limit_denominator(1000)`
//!    (Kaiser window, beta 5, half length 10 * max(up, down), zero padding);
//! 4. / 100 (units of 100 uV), clip to +-20, float32.
//!
//! The filter designs follow MNE's `_firwin_design` and scipy's `firwin` step by step. MNE applies the filters with
//! overlap-add FFTs; here they are direct convolutions of the same padded signal (the same linear convolution, so
//! results differ only by float64 rounding). Direct convolution costs about 4500 multiply-adds per input sample at
//! 256 Hz: fine for windows and minutes of signal, slow for hours.

use crate::Error;

/// numpy.sinc
fn sinc(x: f64) -> f64 {
    let y = std::f64::consts::PI * if x == 0.0 { 1.0e-20 } else { x };
    y.sin() / y
}

/// numpy.linspace(start, stop, num) (endpoint included)
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num - 1) as f64;
    let mut v: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    v[num - 1] = stop;
    v
}

/// Modified Bessel function I0 (power series; |x| <= 10 here).
fn i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut term, mut sum, mut k) = (1.0f64, 1.0f64, 1.0f64);
    while term > sum * 1e-17 {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

#[derive(Clone, Copy)]
enum Window {
    Hamming,
    Kaiser(f64),
}

/// scipy.signal.get_window(window, n, fftbins=False) (symmetric)
fn window(w: Window, n: usize) -> Vec<f64> {
    match w {
        Window::Hamming => linspace(-std::f64::consts::PI, std::f64::consts::PI, n)
            .into_iter()
            .map(|f| 0.54 + 0.46 * f.cos())
            .collect(),
        Window::Kaiser(beta) => {
            if n == 1 {
                return vec![1.0];
            }
            let alpha = (n - 1) as f64 / 2.0;
            (0..n)
                .map(|i| {
                    let r = (i as f64 - alpha) / alpha;
                    i0(beta * (1.0 - r * r).sqrt()) / i0(beta)
                })
                .collect()
        }
    }
}

/// scipy.signal.firwin(numtaps, cutoff, window, pass_zero=True) with the cutoff relative to Nyquist.
fn firwin(numtaps: usize, cutoff: f64, w: Window) -> Vec<f64> {
    let alpha = 0.5 * (numtaps - 1) as f64;
    let win = window(w, numtaps);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| {
            let m = i as f64 - alpha;
            cutoff * sinc(cutoff * m) - 0.0 * sinc(0.0 * m)
        })
        .collect();
    for (v, w) in h.iter_mut().zip(&win) {
        *v *= w;
    }
    let s: f64 = h.iter().sum();
    for v in h.iter_mut() {
        *v /= s;
    }
    h
}

/// mne.filter._firwin_design (freq relative to Nyquist, gains 0 / 1).
fn firwin_design(n: usize, freq: &[f64], gain: &[f64]) -> Result<Vec<f64>, Error> {
    assert!(freq[0] == 0.0 && freq.len() == gain.len() && n % 2 == 1);
    let mut h = vec![0f64; n];
    let mut prev_freq = freq[freq.len() - 1];
    let mut prev_gain = gain[gain.len() - 1];
    if prev_gain == 1.0 {
        h[n / 2] = 1.0;
    }
    for i in (0..freq.len() - 1).rev() {
        let (this_freq, this_gain) = (freq[i], gain[i]);
        if this_gain != prev_gain {
            let transition = (prev_freq - this_freq) / 2.0;
            let mut this_n = (3.3 / transition).round_ties_even() as usize;
            this_n += 1 - this_n % 2;
            if this_n > n {
                return Err(Error::Input(format!("filter length {n} too short for a transition needing {this_n}")));
            }
            let th = firwin(this_n, (prev_freq + this_freq) / 2.0, Window::Hamming);
            let off = (n - this_n) / 2;
            for (j, v) in th.iter().enumerate() {
                if this_gain == 0.0 {
                    h[off + j] -= v;
                } else {
                    h[off + j] += v;
                }
            }
        }
        prev_gain = this_gain;
        prev_freq = this_freq;
    }
    Ok(h)
}

/// mne.filter._to_samples for filter_length="auto" with firwin: ceil(3.3 / min transition [s] * sfreq), odd.
fn auto_length(min_trans: f64, sfreq: f64) -> usize {
    let secs = 3.3 * 1.0 / min_trans;
    let mut n = ((secs * 1.0 * sfreq).ceil() as usize).max(1);
    n += (n - 1) % 2;
    n
}

/// Band-stop filter of mne.filter.notch_filter(x, sfreq, freqs) (method fir, defaults).
fn notch_design(sfreq: f64, freqs: &[f64]) -> Result<Vec<f64>, Error> {
    let tb2 = 1.0 / 2.0;
    let lows: Vec<f64> = freqs.iter().map(|&f| f - f / 200.0 / 2.0 - tb2).collect();
    let highs: Vec<f64> = freqs.iter().map(|&f| f + f / 200.0 / 2.0 + tb2).collect();
    // _triage_filter_params(..., h_freq=lows as l_freq, l_freq=highs as h_freq, trans 0.5, reverse=True)
    let (l_trans, h_trans) = (tb2, tb2);
    let f_s1: Vec<f64> = lows.iter().map(|&l| l + l_trans).collect();
    let f_p1: Vec<f64> = lows.iter().map(|&l| (l - l_trans) + l_trans).collect();
    let f_s2: Vec<f64> = highs.iter().map(|&h| h - h_trans).collect();
    let f_p2: Vec<f64> = highs.iter().map(|&h| (h + h_trans) - h_trans).collect();
    let n = auto_length(l_trans.min(h_trans), sfreq);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    pts.extend(f_p1.iter().map(|&f| (f, 1.0)));
    pts.extend(f_s1.iter().map(|&f| (f, 0.0)));
    pts.extend(f_s2.iter().map(|&f| (f, 0.0)));
    pts.extend(f_p2.iter().map(|&f| (f, 1.0)));
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    if pts[0].0 != 0.0 {
        pts.insert(0, (0.0, 1.0));
    }
    if pts[pts.len() - 1].0 != sfreq / 2.0 {
        pts.push((sfreq / 2.0, 1.0));
    }
    let freq: Vec<f64> = pts.iter().map(|p| p.0 / (sfreq / 2.0)).collect();
    let gain: Vec<f64> = pts.iter().map(|p| p.1).collect();
    firwin_design(n, &freq, &gain)
}

/// Filter of mne.filter.filter_data(x, sfreq, l_freq, h_freq) (method fir, defaults; h_freq None = high-pass).
fn bandpass_design(sfreq: f64, l_freq: f64, h_freq: Option<f64>) -> Result<Vec<f64>, Error> {
    let l_trans = (0.25 * l_freq).max(2.0).min(l_freq);
    let f_s1 = l_freq - l_trans;
    let (freq, gain, n) = match h_freq {
        Some(hf) => {
            let h_trans = (0.25 * hf).max(2.0).min(sfreq / 2.0 - hf);
            let f_s2 = hf + h_trans;
            let mut freq = vec![f_s1, l_freq, hf, f_s2];
            let mut gain = vec![0.0, 1.0, 1.0, 0.0];
            if f_s2 != sfreq / 2.0 {
                freq.push(sfreq / 2.0);
                gain.push(0.0);
            }
            if f_s1 != 0.0 {
                freq.insert(0, 0.0);
                gain.insert(0, 0.0);
            }
            (freq, gain, auto_length(h_trans.min(l_trans), sfreq))
        }
        None => {
            let mut freq = vec![f_s1, l_freq, sfreq / 2.0];
            let mut gain = vec![0.0, 1.0, 1.0];
            if f_s1 != 0.0 {
                freq.insert(0, 0.0);
                gain.insert(0, 0.0);
            }
            (freq, gain, auto_length(l_trans, sfreq))
        }
    };
    let freq: Vec<f64> = freq.iter().map(|f| f / (sfreq / 2.0)).collect();
    firwin_design(n, &freq, &gain)
}

/// mne.filter._overlap_add_filter (phase "zero", pad "reflect_limited") of one channel, as a direct convolution.
fn zero_phase_filter(x: &[f64], h: &[f64]) -> Vec<f64> {
    let nt = x.len();
    let nh = h.len();
    if nh == 1 {
        return x.iter().map(|v| v * h[0]).collect();
    }
    let ne = nh.min(nt) - 1;
    // _smart_pad reflect_limited: zeros, 2 x[0] - x[ne..1], x, 2 x[-1] - x[-2..-ne-1], zeros
    let lz = (ne + 1).saturating_sub(nt);
    let mut ext = Vec::with_capacity(nt + 2 * ne);
    ext.extend(std::iter::repeat(0.0).take(lz));
    for i in (1..=ne.min(nt - 1)).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 1..=ne.min(nt - 1) {
        ext.push(2.0 * x[nt - 1] - x[nt - 1 - i]);
    }
    ext.extend(std::iter::repeat(0.0).take(lz));
    let shift = (nh - 1) / 2 + ne;
    // out[j] = sum_k h[k] ext[j + shift - k]
    (0..nt)
        .map(|j| {
            let m = j + shift;
            let k0 = (m + 1).saturating_sub(ext.len());
            let k1 = nh.min(m + 1);
            let mut s = 0f64;
            for k in k0..k1 {
                s += h[k] * ext[m - k];
            }
            s
        })
        .collect()
}

/// Python's Fraction(v).limit_denominator(max_den) for a positive float -> (numerator, denominator).
pub fn limit_denominator(v: f64, max_den: u128) -> (u128, u128) {
    // exact rational of the float
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mant = if exp == 0 { (bits & ((1 << 52) - 1)) << 1 } else { (bits & ((1 << 52) - 1)) | (1 << 52) } as u128;
    let e = exp - 1075;
    let (mut n, mut d) = if e >= 0 { (mant << e, 1u128) } else { (mant, 1u128 << (-e).min(120)) };
    let g = gcd(n, d);
    n /= g;
    d /= g;
    if d <= max_den {
        return (n, d);
    }
    let (n_orig, d_orig) = (n, d);
    let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
    loop {
        let a = n / d;
        let q2 = q0 + a * q1;
        if q2 > max_den {
            break;
        }
        let p2 = p0 + a * p1;
        p0 = p1;
        q0 = q1;
        p1 = p2;
        q1 = q2;
        let r = n - a * d;
        n = d;
        d = r;
    }
    let k = (max_den - q0) / q1;
    // the closer of the two bounds (Python: bound2 if |bound2 - self| <= |bound1 - self| else bound1)
    let (b1n, b1d) = (p0 + k * p1, q0 + k * q1);
    let (b2n, b2d) = (p1, q1);
    let dist = |pn: u128, pd: u128| -> (u128, u128) {
        // |pn/pd - n/d| as a fraction (numerators can be large; i128 suffices for these magnitudes)
        let a = pn as i128 * d_orig as i128 - n_orig as i128 * pd as i128;
        (a.unsigned_abs(), pd * d_orig)
    };
    let (an, ad) = dist(b2n, b2d);
    let (bn, bd) = dist(b1n, b1d);
    if an * bd <= bn * ad { (b2n, b2d) } else { (b1n, b1d) }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// scipy.signal.resample_poly(x, up, down) (window ("kaiser", 5.0), padtype "constant") of one channel.
fn resample_poly(x: &[f64], up: usize, down: usize, h: &[f64], n_pre_pad: usize, n_pre_remove: usize, n_out: usize)
                 -> Vec<f64> {
    let n_in = x.len();
    let _ = n_pre_pad;
    // upfirdn: y[j] = sum_k h[k] xu[j * down - k], xu[i] = x[i / up] when i % up == 0
    (n_pre_remove..n_pre_remove + n_out)
        .map(|j| {
            let i0 = j * down;
            let mut s = 0f64;
            // k = i0 - up * q for input index q, 0 <= k < len(h), 0 <= q < n_in
            let q_hi = (i0 / up).min(n_in.saturating_sub(1));
            let q_lo = (i0 + 1).saturating_sub(h.len()).div_ceil(up);
            if n_in > 0 && q_lo <= q_hi {
                for q in q_lo..=q_hi {
                    s += h[i0 - up * q] * x[q];
                }
            }
            s
        })
        .collect()
}

/// The polyphase filter of resample_poly with scipy's padding: (h, n_pre_pad, n_pre_remove, n_out).
fn resample_design(up: usize, down: usize, n_in: usize) -> (Vec<f64>, usize, usize, usize) {
    let n_out = (n_in * up).div_ceil(down);
    let max_rate = up.max(down);
    let f_c = 1.0 / max_rate as f64;
    let half_len = 10 * max_rate;
    let mut h = firwin(2 * half_len + 1, f_c, Window::Kaiser(5.0));
    for v in h.iter_mut() {
        *v *= up as f64;
    }
    let n_pre_pad = down - half_len % down;
    let mut n_post_pad = 0;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    let out_len = |lh: usize| ((n_in - 1) * up + lh - 1) / down + 1;
    while out_len(h.len() + n_pre_pad + n_post_pad) < n_out + n_pre_remove {
        n_post_pad += 1;
    }
    let mut hp = vec![0f64; n_pre_pad];
    hp.extend_from_slice(&h);
    hp.extend(std::iter::repeat(0.0).take(n_post_pad));
    (hp, n_pre_pad, n_pre_remove, n_out)
}

/// Target sampling rate of the model.
pub const SF: f64 = 200.0;

/// The reference conditioning: raw [C * T] row-major in microvolts at `sfreq` -> ([C * T'] float32 at 200 Hz in
/// units of 100 uV clipped to +-20, T'). `notch`: mains frequency (50 or 60; 0 = no notch).
pub fn condition(x: &[f32], c: usize, t: usize, sfreq: f64, notch: f64) -> Result<(Vec<f32>, usize), Error> {
    if x.len() != c * t || t < 2 {
        return Err(Error::Input(format!("x has {} values, expected C * T = {c} * {t} (T >= 2)", x.len())));
    }
    if !(sfreq > 2.0 * 0.3) {
        return Err(Error::Input(format!("sampling rate {sfreq}")));
    }
    // numpy.arange(notch, sfreq / 2 - 1, notch)
    let mut harm = Vec::new();
    if notch > 0.0 {
        let stop = sfreq / 2.0 - 1.0;
        let n = ((stop - notch) / notch).ceil();
        for i in 0..(n.max(0.0) as usize) {
            harm.push(notch + i as f64 * notch);
        }
    }
    let h_notch = if harm.is_empty() { None } else { Some(notch_design(sfreq, &harm)?) };
    let h_bp = bandpass_design(sfreq, 0.3, if 75.0 < sfreq / 2.0 - 1.0 { Some(75.0) } else { None })?;
    let rs = if (sfreq - SF).abs() > 1e-6 {
        let (p, q) = limit_denominator(SF / sfreq, 1000);
        let g = gcd(p, q);
        let (up, down) = ((p / g) as usize, (q / g) as usize);
        if up == down { None } else { Some((up, down)) }
    } else {
        None
    };
    let design = rs.map(|(up, down)| (up, down, resample_design(up, down, t)));
    let t_out = design.as_ref().map(|d| d.2 .3).unwrap_or(t);
    let mut out = vec![0f32; c * t_out];
    for ci in 0..c {
        let mut v: Vec<f64> = x[ci * t..(ci + 1) * t].iter().map(|&s| s as f64).collect();
        if let Some(h) = &h_notch {
            v = zero_phase_filter(&v, h);
        }
        v = zero_phase_filter(&v, &h_bp);
        if let Some((up, down, (h, pre, rem, n_out))) = &design {
            v = resample_poly(&v, *up, *down, h, *pre, *rem, *n_out);
        }
        for (o, s) in out[ci * t_out..(ci + 1) * t_out].iter_mut().zip(&v) {
            *o = (s / 100.0).clamp(-20.0, 20.0) as f32;
        }
    }
    Ok((out, t_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fractions() {
        assert_eq!(limit_denominator(200.0 / 256.0, 1000), (25, 32));
        assert_eq!(limit_denominator(200.0 / 250.0, 1000), (4, 5));
        assert_eq!(limit_denominator(200.0 / 500.0, 1000), (2, 5));
        assert_eq!(limit_denominator(200.0 / 512.0, 1000), (25, 64));
        assert_eq!(limit_denominator(200.0 / 1000.0, 1000), (1, 5));
        assert_eq!(limit_denominator(200.0 / 2048.0, 1000), (25, 256));
    }
    #[test]
    fn firwin_is_normalised() {
        let h = firwin(101, 0.2, Window::Hamming);
        assert!((h.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((h[0] - h[100]).abs() < 1e-15);
    }
}
