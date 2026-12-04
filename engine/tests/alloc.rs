// DRAFT - research code, results unreviewed.
//! The forward pass must not allocate: all buffers, including the KV cache, are made by `Model::new`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use tinyinfer_engine::{Dims, LayerIn, Model};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn single_thread_forward_does_not_allocate() {
    let d = Dims { vocab: 50, d_model: 32, d_ff: 48, n_layers: 2, n_heads: 4, n_kv_heads: 2, head_dim: 8, max_seq: 40, max_chunk: 8 };
    let w = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i * 7919 % 101) as f32 - 50.0) / 500.0).collect() };
    let (dm, kv) = (d.d_model, d.n_kv_heads * d.head_dim);
    let (embed, norm, q, k, o, ff) = (w(d.vocab * dm), vec![1.0; dm], w(dm * dm), w(kv * dm), w(dm * dm), w(d.d_ff * dm));
    let layer = LayerIn { attn_norm: &norm, q: &q, k: &k, v: &k, o: &o, mlp_norm: &norm, gate: &ff, up: &ff, down: &ff };
    let (cos, sin) = (vec![1.0; d.max_seq * d.head_dim / 2], vec![0.0; d.max_seq * d.head_dim / 2]);
    let mut m = Model::new(d, 1e-5, &embed, None, &norm, &[layer, layer], &cos, &sin).unwrap();
    for simd in [false, tinyinfer_engine::kernels::simd_available()] {
        for (blocked, fused) in [(false, false), (true, false), (true, true)] {
            m.configure(1, simd, blocked, fused).unwrap();
            let (prompt, mut out) = ([1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], vec![0.0; d.vocab]);
            let before = ALLOCS.load(Ordering::SeqCst);
            m.forward(&prompt, 0, &mut out, false).unwrap();
            for p in prompt.len()..d.max_seq {
                m.forward(&[3], p, &mut out, false).unwrap();
            }
            assert_eq!(ALLOCS.load(Ordering::SeqCst) - before, 0, "simd={simd} blocked={blocked} fused={fused}");
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}
