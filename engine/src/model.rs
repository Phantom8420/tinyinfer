// DRAFT - research code, results unreviewed.
//! Llama forward pass with a preallocated KV cache. Same mathematics as reference/forward.py; docs/engine.md
//! describes the layout and the optimisations.

use std::ops::Range;

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::kernels::{dot_scalar, simd_available};
#[cfg(target_arch = "x86_64")]
use crate::kernels::{dot4_avx2, dot_avx2};

/// Rows of a weight matrix handled by one task. 16 rows of 960 floats is 61 KB, which stays in L2 while every
/// token of a prefill chunk is multiplied by it.
const TILE: usize = 16; // even: gate/up pairs never straddle two tiles

#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub vocab: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// KV cache length in positions.
    pub max_seq: usize,
    /// Prefill tokens processed per pass; scratch buffers are sized for this many.
    pub max_chunk: usize,
}

impl Dims {
    fn q(&self) -> usize {
        self.n_heads * self.head_dim
    }
    fn kv(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    fn qkv(&self) -> usize {
        self.q() + 2 * self.kv()
    }
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Positions = 1,
    Token = 2,
    Output = 3,
    Config = 4,
}

/// One layer's weights as stored in the checkpoint, each (out, in) row-major.
#[derive(Clone, Copy)]
pub struct LayerIn<'a> {
    pub attn_norm: &'a [f32],
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub o: &'a [f32],
    pub mlp_norm: &'a [f32],
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
}

struct Layer {
    attn_norm: Vec<f32>,
    qkv: Vec<f32>, // q, k and v rows stacked: one pass over the normed input instead of three
    o: Vec<f32>,
    mlp_norm: Vec<f32>,
    gate_up: Vec<f32>, // gate and up rows interleaved, so a task holds both halves of the outputs it finishes
    down: Vec<f32>,
}

pub struct Ctx {
    simd: bool,
    blocked: bool,
    fused: bool,
    pool: Option<ThreadPool>,
}

/// Raw output pointer shared by tasks that write disjoint elements.
#[derive(Clone, Copy)]
pub struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}
impl Out {
    /// # Safety
    /// In bounds, and no other task writes element `i` concurrently.
    unsafe fn set(self, i: usize, v: f32) {
        unsafe { *self.0.add(i) = v }
    }
    /// # Safety
    /// In bounds, and no other task writes element `i` concurrently.
    unsafe fn get(self, i: usize) -> f32 {
        unsafe { *self.0.add(i) }
    }
    /// # Safety
    /// In bounds, and no other task touches this range concurrently.
    unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

impl Ctx {
    pub fn new(threads: usize, simd: bool, blocked: bool, fused: bool) -> Result<Ctx, Error> {
        if threads == 0 || (simd && !simd_available()) {
            return Err(Error::Config);
        }
        let pool = match threads {
            1 => None,
            n => Some(ThreadPoolBuilder::new().num_threads(n).build().map_err(|_| Error::Config)?),
        };
        Ok(Ctx { simd, blocked, fused, pool })
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.simd {
            return unsafe { dot_avx2(a, b) };
        }
        dot_scalar(a, b)
    }

    pub fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => f(),
        }
    }

    /// Call f(0..n), across the pool when there is one. Only called inside `run`.
    fn par<F: Fn(usize) + Sync + Send>(&self, n: usize, f: F) {
        match self.pool {
            Some(_) => (0..n).into_par_iter().for_each(f),
            None => (0..n).for_each(f),
        }
    }

    /// y (t, n) = x (t, k) times w (n, k) transposed.
    pub fn matmul(&self, x: &[f32], t: usize, k: usize, w: &[f32], n: usize, y: &mut [f32]) {
        self.matmul_then(x, t, k, w, n, y, |_, _, _| {});
    }

    /// `matmul`, then `after(y, tokens, rows)` inside the same task once those outputs are written, so element-wise
    /// work on them runs on the pool without another fork-join.
    #[allow(clippy::too_many_arguments)]
    fn matmul_then<F>(&self, x: &[f32], t: usize, k: usize, w: &[f32], n: usize, y: &mut [f32], after: F)
    where
        F: Fn(Out, Range<usize>, Range<usize>) + Sync + Send,
    {
        assert!(x.len() >= t * k && w.len() == n * k && y.len() >= t * n);
        let out = Out(y.as_mut_ptr());
        let row = |r: usize| &w[r * k..(r + 1) * k];
        let xr = |i: usize| &x[i * k..(i + 1) * k];
        let tiles = n.div_ceil(TILE);
        if !self.blocked {
            // Each token streams the whole matrix from memory again.
            for i in 0..t {
                self.par(tiles, |tile| {
                    let rows = tile * TILE..n.min(tile * TILE + TILE);
                    for r in rows.clone() {
                        unsafe { out.set(i * n + r, self.dot(xr(i), row(r))) }
                    }
                    after(out, i..i + 1, rows);
                });
            }
            return;
        }
        // Each tile of rows is read from memory once and reused for every token while it is in cache.
        self.par(tiles, |tile| {
            let rows = tile * TILE..n.min(tile * TILE + TILE);
            let mut i = 0;
            #[cfg(target_arch = "x86_64")]
            if self.simd {
                while i + 4 <= t {
                    for r in rows.clone() {
                        let s = unsafe { dot4_avx2(row(r), [xr(i), xr(i + 1), xr(i + 2), xr(i + 3)]) };
                        for (j, v) in s.into_iter().enumerate() {
                            unsafe { out.set((i + j) * n + r, v) }
                        }
                    }
                    i += 4;
                }
            }
            for i in i..t {
                for r in rows.clone() {
                    unsafe { out.set(i * n + r, self.dot(xr(i), row(r))) }
                }
            }
            after(out, 0..t, rows);
        });
    }
}

fn rms_norm(x: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = (ms + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(g) {
        *o = v / r * w;
    }
}

/// Rotate pairs (i, i + d/2) by the angles of one position.
fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let (a, b) = x.split_at_mut(cos.len());
    for i in 0..cos.len() {
        let (u, v) = (a[i], b[i]);
        a[i] = u * cos[i] - v * sin[i];
        b[i] = v * cos[i] + u * sin[i];
    }
}

pub struct Model {
    dims: Dims,
    eps: f32,
    embed: Vec<f32>,
    unembed: Option<Vec<f32>>, // None: tied to embed
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    cos: Vec<f32>, // (max_seq, head_dim / 2)
    sin: Vec<f32>,
    k_cache: Vec<f32>, // (layer, kv head, position, head_dim)
    v_cache: Vec<f32>,
    len: usize,
    ctx: Ctx,
    // scratch, sized for max_chunk tokens
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    gate_up: Vec<f32>,
    act: Vec<f32>,
    scores: Vec<f32>, // (n_heads, max_seq)
}

impl Model {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dims: Dims,
        eps: f32,
        embed: &[f32],
        unembed: Option<&[f32]>,
        final_norm: &[f32],
        layers: &[LayerIn],
        cos: &[f32],
        sin: &[f32],
    ) -> Result<Model, Error> {
        let d = dims;
        let ok = d.vocab > 0
            && d.n_layers > 0
            && d.n_kv_heads > 0
            && d.n_heads % d.n_kv_heads == 0
            && d.head_dim % 2 == 0
            && d.q() == d.d_model
            && d.max_seq > 0
            && d.max_chunk > 0
            && embed.len() == d.vocab * d.d_model
            && unembed.is_none_or(|u| u.len() == embed.len())
            && final_norm.len() == d.d_model
            && layers.len() == d.n_layers
            && cos.len() == d.max_seq * d.head_dim / 2
            && sin.len() == cos.len()
            && layers.iter().all(|l| {
                l.attn_norm.len() == d.d_model
                    && l.q.len() == d.q() * d.d_model
                    && l.k.len() == d.kv() * d.d_model
                    && l.v.len() == l.k.len()
                    && l.o.len() == d.d_model * d.q()
                    && l.mlp_norm.len() == d.d_model
                    && l.gate.len() == d.d_ff * d.d_model
                    && l.up.len() == l.gate.len()
                    && l.down.len() == l.gate.len()
            });
        if !ok {
            return Err(Error::Config);
        }
        let cache = d.n_layers * d.kv() * d.max_seq;
        let c = d.max_chunk;
        Ok(Model {
            dims,
            eps,
            embed: embed.to_vec(),
            unembed: unembed.map(<[f32]>::to_vec),
            final_norm: final_norm.to_vec(),
            layers: layers
                .iter()
                .map(|l| Layer {
                    attn_norm: l.attn_norm.to_vec(),
                    qkv: [l.q, l.k, l.v].concat(),
                    o: l.o.to_vec(),
                    mlp_norm: l.mlp_norm.to_vec(),
                    gate_up: l.gate.chunks_exact(d.d_model).zip(l.up.chunks_exact(d.d_model)).flat_map(|(g, u)| [g, u]).flatten().copied().collect(),
                    down: l.down.to_vec(),
                })
                .collect(),
            cos: cos.to_vec(),
            sin: sin.to_vec(),
            k_cache: vec![0.0; cache],
            v_cache: vec![0.0; cache],
            len: 0,
            ctx: Ctx::new(1, false, false, false)?,
            x: vec![0.0; c * d.d_model],
            h: vec![0.0; c * d.d_model],
            qkv: vec![0.0; c * d.qkv()],
            att: vec![0.0; c * d.q()],
            gate_up: vec![0.0; c * 2 * d.d_ff],
            act: vec![0.0; c * d.d_ff],
            scores: vec![0.0; d.n_heads * d.max_seq],
        })
    }

    pub fn configure(&mut self, threads: usize, simd: bool, blocked: bool, fused: bool) -> Result<(), Error> {
        self.ctx = Ctx::new(threads, simd, blocked, fused)?;
        Ok(())
    }

    pub fn dims(&self) -> Dims {
        self.dims
    }

    /// Positions currently held in the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Run `tokens` at positions start.. and leave the cache holding start + tokens.len() positions. `start` may be
    /// below `len()`, which discards the later positions. `out` receives logits for every token if `all`, else only
    /// for the last one.
    pub fn forward(&mut self, tokens: &[u32], start: usize, out: &mut [f32], all: bool) -> Result<(), Error> {
        let d = self.dims;
        let n = tokens.len();
        if n == 0 || start > self.len || start + n > d.max_seq {
            return Err(Error::Positions);
        }
        if tokens.iter().any(|&t| t as usize >= d.vocab) {
            return Err(Error::Token);
        }
        if out.len() != if all { n * d.vocab } else { d.vocab } {
            return Err(Error::Output);
        }
        let Model { eps, embed, unembed, final_norm, layers, cos, sin, k_cache, v_cache, ctx, x, h, qkv, att, gate_up, act, scores, .. } =
            self;
        let (eps, dm) = (*eps, d.d_model);
        let unembed = unembed.as_deref().unwrap_or(embed);
        ctx.run(|| {
            let mut last = 0;
            for c0 in (0..n).step_by(d.max_chunk) {
                let t = d.max_chunk.min(n - c0);
                for (i, &tok) in tokens[c0..c0 + t].iter().enumerate() {
                    let tok = tok as usize;
                    x[i * dm..(i + 1) * dm].copy_from_slice(&embed[tok * dm..(tok + 1) * dm]);
                }
                for (l, lw) in layers.iter().enumerate() {
                    let p0 = start + c0;
                    // attention block
                    for i in 0..t {
                        rms_norm(&x[i * dm..(i + 1) * dm], &lw.attn_norm, eps, &mut h[i * dm..(i + 1) * dm]);
                    }
                    ctx.matmul(h, t, dm, &lw.qkv, d.qkv(), qkv);
                    write_cache(&d, l, p0, t, qkv, cos, sin, k_cache, v_cache);
                    attention(ctx, &d, l, p0, t, qkv, k_cache, v_cache, att, scores);
                    ctx.matmul(att, t, d.q(), &lw.o, dm, h);
                    x[..t * dm].iter_mut().zip(&h[..t * dm]).for_each(|(a, b)| *a += b);
                    // feed-forward block
                    for i in 0..t {
                        rms_norm(&x[i * dm..(i + 1) * dm], &lw.mlp_norm, eps, &mut h[i * dm..(i + 1) * dm]);
                    }
                    let silu = |g: f32, u: f32| g / (1.0 + (-g).exp()) * u;
                    let a = Out(act.as_mut_ptr());
                    if ctx.fused {
                        // Fused into the gate/up product: libm expf costs about 34 ns here, too slow to run serially.
                        ctx.matmul_then(h, t, dm, &lw.gate_up, 2 * d.d_ff, gate_up, |gu, tokens, rows| {
                            for i in tokens {
                                for r in rows.clone().step_by(2) {
                                    let at = i * 2 * d.d_ff + r;
                                    unsafe { a.set(i * d.d_ff + r / 2, silu(gu.get(at), gu.get(at + 1))) }
                                }
                            }
                        });
                    } else {
                        ctx.matmul(h, t, dm, &lw.gate_up, 2 * d.d_ff, gate_up);
                        for (o, gu) in act[..t * d.d_ff].iter_mut().zip(gate_up.chunks_exact(2)) {
                            *o = silu(gu[0], gu[1]);
                        }
                    }
                    ctx.matmul(act, t, d.d_ff, &lw.down, dm, h);
                    x[..t * dm].iter_mut().zip(&h[..t * dm]).for_each(|(a, b)| *a += b);
                }
                if all {
                    for i in 0..t {
                        rms_norm(&x[i * dm..(i + 1) * dm], final_norm, eps, &mut h[i * dm..(i + 1) * dm]);
                    }
                    ctx.matmul(h, t, dm, unembed, d.vocab, &mut out[c0 * d.vocab..(c0 + t) * d.vocab]);
                }
                last = t - 1;
            }
            if !all {
                // Decode only needs the last token's logits; the (vocab, d_model) unembedding is the largest matrix.
                rms_norm(&x[last * dm..(last + 1) * dm], final_norm, eps, &mut h[..dm]);
                ctx.matmul(h, 1, dm, unembed, d.vocab, out);
            }
        });
        self.len = start + n;
        Ok(())
    }
}

/// Apply RoPE to the queries in place and write rotated keys and plain values into the cache (one pass).
#[allow(clippy::too_many_arguments)]
fn write_cache(d: &Dims, l: usize, p0: usize, t: usize, qkv: &mut [f32], cos: &[f32], sin: &[f32], kc: &mut [f32], vc: &mut [f32]) {
    let (hd, half) = (d.head_dim, d.head_dim / 2);
    for i in 0..t {
        let pos = p0 + i;
        let (c, s) = (&cos[pos * half..(pos + 1) * half], &sin[pos * half..(pos + 1) * half]);
        let row = &mut qkv[i * d.qkv()..(i + 1) * d.qkv()];
        for q in row[..d.q()].chunks_exact_mut(hd) {
            rope(q, c, s);
        }
        for g in 0..d.n_kv_heads {
            let at = ((l * d.n_kv_heads + g) * d.max_seq + pos) * hd;
            let k = &mut kc[at..at + hd];
            k.copy_from_slice(&row[d.q() + g * hd..][..hd]);
            rope(k, c, s);
            vc[at..at + hd].copy_from_slice(&row[d.q() + d.kv() + g * hd..][..hd]);
        }
    }
}

/// Causal attention for t queries at positions p0.. against the cache. The mask is the loop bound: the query at
/// position p reads keys 0..=p only. Query head i uses key/value head i / (n_heads / n_kv_heads).
#[allow(clippy::too_many_arguments)]
fn attention(ctx: &Ctx, d: &Dims, l: usize, p0: usize, t: usize, qkv: &[f32], kc: &[f32], vc: &[f32], att: &mut [f32], scores: &mut [f32]) {
    let (hd, group, scale) = (d.head_dim, d.n_heads / d.n_kv_heads, (d.head_dim as f32).sqrt());
    let (att, scores) = (Out(att.as_mut_ptr()), Out(scores.as_mut_ptr()));
    ctx.par(d.n_heads, |head| {
        let base = (l * d.n_kv_heads + head / group) * d.max_seq * hd;
        let sc = unsafe { scores.slice(head * d.max_seq, d.max_seq) };
        for i in 0..t {
            let pos = p0 + i;
            let q = &qkv[i * d.qkv() + head * hd..][..hd];
            let mut max = f32::NEG_INFINITY;
            for (j, s) in sc[..=pos].iter_mut().enumerate() {
                *s = ctx.dot(q, &kc[base + j * hd..][..hd]) / scale;
                max = max.max(*s);
            }
            let mut sum = 0.0;
            for s in &mut sc[..=pos] {
                *s = (*s - max).exp();
                sum += *s;
            }
            let o = unsafe { att.slice(i * d.q() + head * hd, hd) };
            o.fill(0.0);
            for (j, s) in sc[..=pos].iter().enumerate() {
                let p = s / sum;
                for (o, v) in o.iter_mut().zip(&vc[base + j * hd..][..hd]) {
                    *o += p * v;
                }
            }
        }
    });
}
