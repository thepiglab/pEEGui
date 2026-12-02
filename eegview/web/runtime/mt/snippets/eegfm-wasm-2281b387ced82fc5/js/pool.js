// Thread pool of the multi-threaded build (bundled by wasm-bindgen as a snippet of eegfm_wasm.js).
// startWorkers spawns n workers (Web Workers in browsers, worker_threads in Node) that load this same file,
// instantiate the module on the shared memory and run worker_main, which serves eegfm_rt::par jobs and never returns.
const isNode = typeof process !== "undefined" && !!(process.versions && process.versions.node);
const MAIN = "../../../eegfm_wasm.js"; // snippets/<crate>-<hash>/js/pool.js -> the package's main file
const NAME = "eegfm-pool";

export function startWorkers(module, memory, n) {
  return (async () => {
    const ready = [];
    if (isNode) {
      const { Worker } = await import("node:worker_threads");
      for (let i = 0; i < n; i++) {
        const w = new Worker(new URL(import.meta.url), { workerData: { [NAME]: true, module, memory } });
        // keep the process alive until the worker is up; then let it exit while the pool sleeps
        ready.push(new Promise((res, rej) => { w.once("message", () => { w.unref(); res(); }); w.once("error", rej); }));
      }
    } else {
      for (let i = 0; i < n; i++) {
        const w = new Worker(new URL(import.meta.url), { type: "module", name: NAME });
        ready.push(new Promise((res, rej) => {
          w.addEventListener("message", res, { once: true });
          w.addEventListener("error", rej, { once: true });
        }));
        w.postMessage({ module, memory });
      }
    }
    await Promise.all(ready);
  })();
}

async function serve({ module, memory }, post) {
  const pkg = await import(MAIN);
  pkg.initSync({ module, memory });
  post("ready");
  pkg.worker_main(); // blocks in memory.atomic.wait between jobs; never returns
}

if (isNode) {
  const wt = await import("node:worker_threads");
  if (!wt.isMainThread && wt.workerData && wt.workerData[NAME]) serve(wt.workerData, (m) => wt.parentPort.postMessage(m));
} else if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope && self.name === NAME) {
  self.addEventListener("message", (e) => serve(e.data, (m) => self.postMessage(m)), { once: true });
}
