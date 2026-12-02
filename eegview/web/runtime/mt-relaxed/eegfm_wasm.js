import { startWorkers } from './snippets/eegfm-wasm-2281b387ced82fc5/js/pool.js';

export class Encoder {
    static __wrap(ptr) {
        ptr = ptr >>> 0;
        const obj = Object.create(Encoder.prototype);
        obj.__wbg_ptr = ptr;
        EncoderFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        EncoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_encoder_free(ptr, 0);
    }
    /**
     * "hnet" (V1) or "v2".
     * @returns {string}
     */
    get arch() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.encoder_arch(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {string[]}
     */
    channel_names() {
        const ret = wasm.encoder_channel_names(this.__wbg_ptr);
        var v1 = getArrayJsValueFromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {number}
     */
    get d_model() {
        const ret = wasm.encoder_d_model(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get depth() {
        const ret = wasm.encoder_depth(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Embeddings of one window: x [C * T] row-major, ch [C] channel ids -> [(C + 1) * d_model].
     * @param {Float32Array} x
     * @param {Int32Array} ch
     * @param {number} t
     * @returns {Float32Array}
     */
    embed(x, ch, t) {
        const ptr0 = passArrayF32ToWasm0(x, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray32ToWasm0(ch, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.encoder_embed(this.__wbg_ptr, ptr0, len0, ptr1, len1, t);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v3;
    }
    /**
     * V2 only: embeddings with explicit electrode coordinates [C * 6] instead of channel ids.
     * @param {Float32Array} x
     * @param {Float32Array} coords
     * @param {number} t
     * @returns {Float32Array}
     */
    embed_coords(x, coords, t) {
        const ptr0 = passArrayF32ToWasm0(x, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArrayF32ToWasm0(coords, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.encoder_embed_coords(this.__wbg_ptr, ptr0, len0, ptr1, len1, t);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v3 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v3;
    }
    /**
     * Floating-point operations of one window of C x T.
     * @param {number} c
     * @param {number} t
     * @returns {number}
     */
    flops(c, t) {
        const ret = wasm.encoder_flops(this.__wbg_ptr, c, t);
        return ret;
    }
    /**
     * @returns {string}
     */
    get format() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.encoder_format(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Bytes of the packed weights plus the working buffers of the last window shape.
     * @returns {number}
     */
    memory_bytes() {
        const ret = wasm.encoder_memory_bytes(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {string}
     */
    meta_json() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.encoder_meta_json(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @returns {number}
     */
    get n_params() {
        const ret = wasm.encoder_n_params(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Load a whole bundle (.npz from the exporter) of either architecture. float16 matrices stay float16.
     * @param {Uint8Array} bundle
     */
    constructor(bundle) {
        const ptr0 = passArray8ToWasm0(bundle, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.encoder_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0] >>> 0;
        EncoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {number}
     */
    weight_bytes() {
        const ret = wasm.encoder_weight_bytes(this.__wbg_ptr);
        return ret;
    }
    /**
     * As the constructor; f16_to_f32 converts float16 matrices to float32 at load (more memory, the f32 kernels).
     * @param {Uint8Array} bundle
     * @param {boolean} f16_to_f32
     * @returns {Encoder}
     */
    static with_options(bundle, f16_to_f32) {
        const ptr0 = passArray8ToWasm0(bundle, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.encoder_with_options(ptr0, len0, f16_to_f32);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Encoder.__wrap(ret[0]);
    }
    /**
     * @returns {number}
     */
    work_bytes() {
        const ret = wasm.encoder_work_bytes(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) Encoder.prototype[Symbol.dispose] = Encoder.prototype.free;

/**
 * Streamed bundle load: push the download's chunks as they arrive (each member is converted and its bytes freed
 * as soon as it is complete, so wasm memory holds about the packed weights, never archive + weights), check
 * `sha256()` against the expected digest, then `finish()` returns the Encoder.
 */
export class Loader {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        LoaderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_loader_free(ptr, 0);
    }
    /**
     * Bytes pushed so far.
     * @returns {number}
     */
    bytes() {
        const ret = wasm.loader_bytes(this.__wbg_ptr);
        return ret;
    }
    /**
     * Build the encoder (consumes the loader).
     * @returns {Encoder}
     */
    finish() {
        const ptr = this.__destroy_into_raw();
        const ret = wasm.loader_finish(ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Encoder.__wrap(ret[0]);
    }
    /**
     * @param {boolean | null} [f16_to_f32]
     */
    constructor(f16_to_f32) {
        const ret = wasm.loader_new(isLikeNone(f16_to_f32) ? 0xFFFFFF : f16_to_f32 ? 1 : 0);
        this.__wbg_ptr = ret >>> 0;
        LoaderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {Uint8Array} chunk
     */
    push(chunk) {
        const ptr0 = passArray8ToWasm0(chunk, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.loader_push(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * SHA-256 (hex) of everything pushed so far.
     * @returns {string}
     */
    sha256() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.loader_sha256(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
}
if (Symbol.dispose) Loader.prototype[Symbol.dispose] = Loader.prototype.free;

/**
 * Run `reps` matrix multiplies of m x k by k x n (to time from JavaScript and pick the fastest kernel for this
 * device). mode 0: float32 weights with r-row register tiles; 1: int8 weights through the float kernel; 2: int8
 * weights through the int16 dot path; 3: int8 through the 7-bit dot path. Restores the int8 path switches it
 * changed; leaves the tile rows at r. Returns a checksum so the work is not optimised away.
 * @param {number} r
 * @param {number} m
 * @param {number} k
 * @param {number} n
 * @param {number} reps
 * @param {number | null} [mode]
 * @returns {number}
 */
export function bench_gemm(r, m, k, n, reps, mode) {
    const ret = wasm.bench_gemm(r, m, k, n, reps, isLikeNone(mode) ? 0xFFFFFF : mode);
    return ret;
}

/**
 * @returns {boolean}
 */
export function dot7() {
    const ret = wasm.dot7();
    return ret !== 0;
}

/**
 * Multi-threaded build only: start `n` pool threads (workers sharing this module's memory); returns a Promise that
 * resolves when they are running. The calling thread works too, so n = cores - 1 uses every core. Call once,
 * after init. In single-threaded builds this resolves at once and does nothing.
 * @param {number} n
 * @returns {any}
 */
export function initThreadPool(n) {
    const ret = wasm.initThreadPool(n);
    return ret;
}

/**
 * @returns {boolean}
 */
export function int8_path() {
    const ret = wasm.int8_path();
    return ret !== 0;
}

/**
 * The reference conditioning (see eegfm_rt::preprocess): raw [C * T] row-major in microvolts at `sfreq` ->
 * [C * T'] at 200 Hz in units of 100 uV, clipped to +-20 (T' = length / C). `notch`: mains frequency, default 60
 * (50 in Europe; 0 = none).
 * @param {Float32Array} raw
 * @param {number} c
 * @param {number} t
 * @param {number} sfreq
 * @param {number | null} [notch]
 * @returns {Float32Array}
 */
export function preprocess(raw, c, t, sfreq, notch) {
    const ptr0 = passArrayF32ToWasm0(raw, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.preprocess(ptr0, len0, c, t, sfreq, !isLikeNone(notch), isLikeNone(notch) ? 0 : notch);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v2 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v2;
}

/**
 * True when this build uses relaxed SIMD (fused multiply-add).
 * @returns {boolean}
 */
export function relaxed() {
    const ret = wasm.relaxed();
    return ret !== 0;
}

/**
 * int8 matrices through the 7-bit-activation int8 dot product (relaxed-SIMD builds: i32x4.relaxed_dot_i8x16_i7x16;
 * a scalar emulation elsewhere). Faster where the CPU has an int8 dot instruction; coarser activations.
 * @param {boolean} on
 */
export function set_dot7(on) {
    wasm.set_dot7(on);
}

/**
 * Which matrices take the 7-bit path (bits: 1 qkv, 2 attention proj, 4 MLP up, 8 MLP down, 16 other).
 * @param {number} mask
 */
export function set_dot7_roles(mask) {
    wasm.set_dot7_roles(mask);
}

/**
 * Integer path for int8 matrices (int16 activations, i32x4.dot_i16x8_s): on by default in SIMD builds. Off
 * converts int8 panels to float32 as for the other formats.
 * @param {boolean} on
 */
export function set_int8_path(on) {
    wasm.set_int8_path(on);
}

/**
 * Use at most n threads (pool + caller) per window from now on (n >= 1; more than started has no effect).
 * @param {number} n
 */
export function set_threads(n) {
    wasm.set_threads(n);
}

/**
 * Rows per register tile of the f32 multiply (2 to 6; 0 = default).
 * @param {number} r
 */
export function set_tile_rows(r) {
    wasm.set_tile_rows(r);
}

/**
 * True when this build uses WebAssembly SIMD.
 * @returns {boolean}
 */
export function simd() {
    const ret = wasm.relaxed();
    return ret !== 0;
}

/**
 * Threads that work on a window (pool threads + the calling thread).
 * @returns {number}
 */
export function thread_count() {
    const ret = wasm.thread_count();
    return ret >>> 0;
}

/**
 * True when this build is the multi-threaded one (shared memory, atomics).
 * @returns {boolean}
 */
export function threaded() {
    const ret = wasm.relaxed();
    return ret !== 0;
}

/**
 * Size of this module's linear memory in bytes (it only grows; the peak of the session).
 * @returns {number}
 */
export function wasm_memory_bytes() {
    const ret = wasm.wasm_memory_bytes();
    return ret;
}

/**
 * Body of a pool worker (called by pool.js; never returns).
 */
export function worker_main() {
    wasm.worker_main();
}

function __wbg_get_imports(memory) {
    const import0 = {
        __proto__: null,
        __wbg_Error_8c4e43fe74559d73: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg___wbindgen_memory_bd1fbcf21fbef3c8: function() {
            const ret = wasm.memory;
            return ret;
        },
        __wbg___wbindgen_module_f6b8052d79c1cc16: function() {
            const ret = wasmModule;
            return ret;
        },
        __wbg___wbindgen_throw_be289d5034ed271b: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_startWorkers_df90bbb9ed08d1e2: function(arg0, arg1, arg2) {
            const ret = startWorkers(arg0, arg1, arg2 >>> 0);
            return ret;
        },
        __wbindgen_cast_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
        memory: memory || new WebAssembly.Memory({initial:18,maximum:16384,shared:true}),
    };
    return {
        __proto__: null,
        "./eegfm_wasm_bg.js": import0,
    };
}

const EncoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_encoder_free(ptr >>> 0, 1));
const LoaderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_loader_free(ptr >>> 0, 1));

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayJsValueFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    const mem = getDataViewMemory0();
    const result = [];
    for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
    }
    wasm.__externref_drop_slice(ptr, len);
    return result;
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer !== wasm.memory.buffer) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.buffer !== wasm.memory.buffer) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(ptr, len);
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.buffer !== wasm.memory.buffer) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.buffer !== wasm.memory.buffer) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = (typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { ignoreBOM: true, fatal: true }) : undefined);
if (cachedTextDecoder) cachedTextDecoder.decode();

const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().slice(ptr, ptr + len));
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasm;
function __wbg_finalize_init(instance, module, thread_stack_size) {
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    if (typeof thread_stack_size !== 'undefined' && (typeof thread_stack_size !== 'number' || thread_stack_size === 0 || thread_stack_size % 65536 !== 0)) {
        throw 'invalid stack size';
    }
    wasm.__wbindgen_start(thread_stack_size);
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = module.ok && expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module, memory) {
    if (wasm !== undefined) return wasm;

    let thread_stack_size
    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module, memory, thread_stack_size} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports(memory);
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module, thread_stack_size);
}

async function __wbg_init(module_or_path, memory) {
    if (wasm !== undefined) return wasm;

    let thread_stack_size
    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path, memory, thread_stack_size} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('eegfm_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports(memory);

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module, thread_stack_size);
}

export { initSync, __wbg_init as default };
