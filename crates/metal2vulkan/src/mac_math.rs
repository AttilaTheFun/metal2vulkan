//! The process-wide switch for Mac-matching arithmetic, re-exported at the crate root.

static LIKE_A_MAC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Translate as a Mac's GPU computes (off by default): `float` and `half` multiply-adds fused as Apple's GPU compiler
/// fuses them, `dot` as its chain of fused multiply-adds, `mix` in Metal's own form, a `half` `fma` rounded once, and
/// every narrowing to `half` kept (`NoContraction`), all measured black-box against a Mac
/// (juicebox's `tools/gpu-precision`), for a consumer (juicebox's mtlvk) whose output must match a Mac's bit for bit
/// rather than the device's native instructions. Process-wide; set it before translating. Pipeline keys carry it.
pub fn set_like_a_mac(on: bool) {
    LIKE_A_MAC.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_like_a_mac`] is on.
pub fn like_a_mac() -> bool {
    LIKE_A_MAC.load(std::sync::atomic::Ordering::Relaxed)
}
