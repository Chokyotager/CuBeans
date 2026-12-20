// CuBean × Bean FFI — Exposes CuBean's single-source-of-truth Ampere/Ada MMA SDPA & Generalized
// FlexAttention emitters (`sdpa_ampere_mma.h` + `flex_attn_ada.h`) to Python (`bean_bridge/`),
// supporting BOTH batched GQA/Cross-Attn ABI and upstream Bean's exact `bean_run_cuda` ABI!

#include "cubean/sdpa_ampere_mma.h"
#include "cubean/flex_attn_ada.h"
#include <cstring>
#include <sstream>
#include <string>

using namespace cubean;

static std::string g_last_src;
static std::string g_last_summary;

static SdpaAdaGenome unpack_q22(const int *q) {
    SdpaAdaGenome g{};
    g.warps_idx     = (uint8_t)q[0];
    g.wm_t_idx      = (uint8_t)q[1];
    g.bc_idx        = (uint8_t)q[2];
    g.q_in_reg      = (uint8_t)q[3];
    g.kv_stage_mode = (uint8_t)q[4];
    g.swz_B         = (uint8_t)q[5];
    g.cp_cache      = (uint8_t)q[6];
    g.exp_mode      = (uint8_t)q[7];
    g.scale_mode    = (uint8_t)q[8];
    g.mma_order     = (uint8_t)q[9];
    g.causal_fast   = (uint8_t)q[10];
    g.cta_sched     = (uint8_t)q[11];
    g.lazy_rescale  = (uint8_t)q[12];
    g.gemm1_dbuf    = (uint8_t)q[13];
    g.gemm2_dbuf    = (uint8_t)q[14];
    g.p_pack_sched  = (uint8_t)q[15];
    g.ldm_k_width   = (uint8_t)q[16];
    g.epilogue_mode = (uint8_t)q[17];
    g.max_ctas_hint = (uint8_t)q[18];
    g.maxrreg_idx   = (uint8_t)q[19];
    g.unroll_g1     = (uint8_t)q[20];
    g.unroll_g2     = (uint8_t)q[21];
    return g;
}

static FlexAdaGenome unpack_q23(const int *q) {
    FlexAdaGenome g{};
    g.warps_idx     = (uint8_t)q[0];
    g.wm_t_idx      = (uint8_t)q[1];
    g.bc_idx        = (uint8_t)q[2];
    g.q_in_reg      = (uint8_t)q[3];
    g.kv_stage_mode = (uint8_t)q[4];
    g.swz_B         = (uint8_t)q[5];
    g.cp_cache      = (uint8_t)q[6];
    g.exp_mode      = (uint8_t)q[7];
    g.scale_mode    = (uint8_t)q[8];
    g.mma_order     = (uint8_t)q[9];
    g.causal_fast   = (uint8_t)q[10];
    g.cta_sched     = (uint8_t)q[11];
    g.lazy_rescale  = (uint8_t)q[12];
    g.gemm1_dbuf    = (uint8_t)q[13];
    g.gemm2_dbuf    = (uint8_t)q[14];
    g.p_pack_sched  = (uint8_t)q[15];
    g.ldm_k_width   = (uint8_t)q[16];
    g.epilogue_mode = (uint8_t)q[17];
    g.max_ctas_hint = (uint8_t)q[18];
    g.maxrreg_idx   = (uint8_t)q[19];
    g.unroll_g1     = (uint8_t)q[20];
    g.unroll_g2     = (uint8_t)q[21];
    g.tanh_mode     = (uint8_t)q[22];
    return g;
}

extern "C" {

const char *cubean_emit_sdpa_ada(
    const int *q22,
    int D,
    int causal,
    const char *kernel_name,
    int bean_single_head_abi,
    int max_smem_per_sm,
    int max_threads_per_sm,
    int *out_br,
    int *out_bc,
    int *out_threads,
    int *out_smem,
    int *out_max_regs
) {
    SdpaAdaGenome g = unpack_q22(q22);
    if (out_br)       *out_br       = g.Br();
    if (out_bc)       *out_bc       = g.Bc();
    if (out_threads)  *out_threads  = g.threads();
    if (out_smem)     *out_smem     = g.smem_bytes(D);
    if (out_max_regs) *out_max_regs = g.max_regs();

    std::string kname = kernel_name ? kernel_name : "cubean_evolved_sdpa_ada";
    std::string src = emit_sdpa_ada_mma_kernel(g, D, causal, kname, max_smem_per_sm, max_threads_per_sm);

    if (bean_single_head_abi) {
        std::string old_sig =
            kname + "(\n"
            "    const u16* __restrict__ Q,\n"
            "    const u16* __restrict__ K,\n"
            "    const u16* __restrict__ V,\n"
            "    u16*       __restrict__ O,\n"
            "    int BH, int N, float scale)\n{";
        std::string new_sig =
            kname + "(\n"
            "    const u16* __restrict__ Q,\n"
            "    const u16* __restrict__ K,\n"
            "    const u16* __restrict__ V,\n"
            "    float scale,\n"
            "    u16*       __restrict__ O,\n"
            "    int N, int D_runtime)\n{\n  const int BH = 1; (void)D_runtime;";
        size_t pos = src.find(old_sig);
        if (pos != std::string::npos) {
            src.replace(pos, old_sig.size(), new_sig);
        }
    }

    g_last_src = std::move(src);
    return g_last_src.c_str();
}

const char *cubean_sdpa_ada_summary(const int *q22, int D) {
    SdpaAdaGenome g = unpack_q22(q22);
    g_last_summary = sdpa_ada_summary(g, D);
    return g_last_summary.c_str();
}

// Generalized FlexAttention Ada/Ampere FFI Emitter
// Supports all 7 FlexModes (including FLEX_CUSTOM_BEAN with arbitrary .bean-compiled score_mod/mask_mod!)
// If `bean_sig_override` is non-empty, rewrites the kernel parameter list + prologue to match exact
// upstream Bean `bean_run_cuda` ABI while keeping the 100% identical Tensor-Core device body!
const char *cubean_emit_flex_attn_ada(
    const int *q23,
    int mode,
    int is_bf16,
    int D,
    int custom_is_causal,
    const char *custom_device_code,
    const char *kernel_name,
    const char *bean_sig_override,
    int max_smem_per_sm,
    int max_threads_per_sm,
    int *out_br,
    int *out_bc,
    int *out_threads,
    int *out_smem,
    int *out_max_regs
) {
    FlexAdaGenome g = unpack_q23(q23);
    if (out_br)       *out_br       = g.Br();
    if (out_bc)       *out_bc       = g.Bc();
    if (out_threads)  *out_threads  = g.threads();
    if (out_smem)     *out_smem     = g.smem_bytes(D);
    if (out_max_regs) *out_max_regs = g.max_regs();

    FlexWorkload wl{};
    wl.mode = (FlexMode)mode;
    wl.dtype = is_bf16 ? FLEX_BF16 : FLEX_FP16;
    wl.D = D;
    wl.custom_is_causal = (custom_is_causal != 0);
    if (custom_device_code && custom_device_code[0] != '\0') {
        wl.custom_device_code = custom_device_code;
    }

    std::string kname = kernel_name ? kernel_name : "cubean_evolved_flex_ada";
    std::string src = emit_flex_attn_ada_kernel(g, wl, kname, max_smem_per_sm, max_threads_per_sm);

    if (bean_sig_override && bean_sig_override[0] != '\0') {
        std::string old_sig =
            kname + "(\n"
            "    const u16* __restrict__ Q,\n"
            "    const u16* __restrict__ K,\n"
            "    const u16* __restrict__ V,\n"
            "    u16*       __restrict__ O,\n"
            "    int B, int Hq, int Hkv, int Nq, int Nkv,\n"
            "    float scale, int window, int sinks, float softcap)\n{";
        size_t pos = src.find(old_sig);
        if (pos != std::string::npos) {
            src.replace(pos, old_sig.size(), std::string(bean_sig_override));
        }
    }

    g_last_src = std::move(src);
    return g_last_src.c_str();
}

const char *cubean_flex_attn_ada_summary(const int *q23, int D) {
    FlexAdaGenome g = unpack_q23(q23);
    g_last_summary = flex_ada_summary(g, D);
    return g_last_summary.c_str();
}

} // extern "C"
