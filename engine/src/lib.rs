// DRAFT - research code, results unreviewed.
//! tinyinfer engine: a Llama forward pass with a KV cache, exposed to Python through a C ABI
//! (python/tinyinfer/engine.py). Return codes: 0 ok, otherwise `model::Error` as an integer.

pub mod kernels;
pub mod model;

use std::slice::from_raw_parts;

pub use model::{Ctx, Dims, Error, LayerIn, Model};

/// Weights per layer, in this order: attn_norm, q, k, v, o, mlp_norm, gate, up, down.
const PER_LAYER: usize = 9;

/// # Safety
/// `dims` points to 8 values: vocab, d_model, d_ff, n_layers, n_heads, n_kv_heads, max_seq, max_chunk. Every
/// weight pointer must be valid for the size those dims imply (the caller checks shapes); `unembed` may be null
/// for tied embeddings. Weights are copied, so the caller may free them after this returns. Returns null if the
/// dims are inconsistent.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ti_create(
    dims: *const usize,
    eps: f32,
    embed: *const f32,
    unembed: *const f32,
    final_norm: *const f32,
    layers: *const *const f32,
    cos: *const f32,
    sin: *const f32,
) -> *mut Model {
    let v = unsafe { from_raw_parts(dims, 8) };
    let (n_heads, d_model) = (v[4], v[1]);
    if n_heads == 0 || d_model % n_heads != 0 {
        return std::ptr::null_mut();
    }
    let d = Dims {
        vocab: v[0],
        d_model,
        d_ff: v[2],
        n_layers: v[3],
        n_heads,
        n_kv_heads: v[5],
        head_dim: d_model / n_heads,
        max_seq: v[6],
        max_chunk: v[7],
    };
    let (q, kv) = (d_model, d.n_kv_heads * d.head_dim);
    let s = |p: *const f32, n: usize| unsafe { from_raw_parts(p, n) };
    let ptrs = unsafe { from_raw_parts(layers, d.n_layers * PER_LAYER) };
    let layers: Vec<LayerIn> = ptrs
        .chunks_exact(PER_LAYER)
        .map(|p| LayerIn {
            attn_norm: s(p[0], d_model),
            q: s(p[1], q * d_model),
            k: s(p[2], kv * d_model),
            v: s(p[3], kv * d_model),
            o: s(p[4], d_model * q),
            mlp_norm: s(p[5], d_model),
            gate: s(p[6], d.d_ff * d_model),
            up: s(p[7], d.d_ff * d_model),
            down: s(p[8], d_model * d.d_ff),
        })
        .collect();
    let table = d.max_seq * d.head_dim / 2;
    let unembed = (!unembed.is_null()).then(|| s(unembed, d.vocab * d_model));
    match Model::new(d, eps, s(embed, d.vocab * d_model), unembed, s(final_norm, d_model), &layers, s(cos, table), s(sin, table)) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `m` comes from `ti_create` and is not used concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ti_configure(m: *mut Model, threads: usize, simd: bool, blocked: bool, fused: bool) -> i32 {
    match unsafe { &mut *m }.configure(threads, simd, blocked, fused) {
        Ok(()) => 0,
        Err(e) => e as i32,
    }
}

/// # Safety
/// `m` comes from `ti_create`; `tokens` holds `n` ids; `out` holds n * vocab floats if `all`, else vocab.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ti_forward(m: *mut Model, tokens: *const u32, n: usize, start: usize, out: *mut f32, all: bool) -> i32 {
    let m = unsafe { &mut *m };
    let size = if all { n * m.dims().vocab } else { m.dims().vocab };
    let (tokens, out) = unsafe { (from_raw_parts(tokens, n), std::slice::from_raw_parts_mut(out, size)) };
    match m.forward(tokens, start, out, all) {
        Ok(()) => 0,
        Err(e) => e as i32,
    }
}

/// # Safety
/// `m` comes from `ti_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ti_len(m: *const Model) -> usize {
    unsafe { &*m }.len()
}

/// # Safety
/// `m` comes from `ti_create` and is not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ti_free(m: *mut Model) {
    if !m.is_null() {
        drop(unsafe { Box::from_raw(m) });
    }
}
