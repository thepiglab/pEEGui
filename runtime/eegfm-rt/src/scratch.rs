//! Per-thread scratch buffers (one set per pool thread, kept for the thread's life and grown on demand): the f16 /
//! int8 panel conversion buffer, the per-channel encoder buffers and the per-head attention buffers.

use std::cell::RefCell;

#[derive(Default)]
pub struct Scratch {
    pub tmp: Vec<f32>,
    // encoder, one channel
    pub asx: Vec<f32>,
    pub fr: Vec<f32>,
    pub dwo: Vec<f32>,
    pub nrm: Vec<f32>,
    pub up: Vec<f32>,
    pub gate: Vec<f32>,
    pub ctok: Vec<f32>,
    // attention, one head
    pub kp: Vec<f32>,
    pub vp: Vec<f32>,
    pub sc: Vec<f32>,
    // V2 stem, one channel (indexed buffers)
    pub v2: Vec<Vec<f32>>,
}

/// Grow v to at least len (contents unspecified).
pub fn grow(v: &mut Vec<f32>, len: usize) {
    if v.len() < len {
        v.resize(len, 0.0);
    }
}

impl Scratch {
    pub fn bytes(&self) -> usize {
        4 * [&self.tmp, &self.asx, &self.fr, &self.dwo, &self.nrm, &self.up, &self.gate, &self.ctok, &self.kp, &self.vp,
             &self.sc]
            .iter()
            .map(|v| v.capacity())
            .sum::<usize>()
            + 4 * self.v2.iter().map(|v| v.capacity()).sum::<usize>()
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Run f with this thread's scratch (not re-entrant).
pub fn with<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|s| f(&mut s.borrow_mut()))
}
