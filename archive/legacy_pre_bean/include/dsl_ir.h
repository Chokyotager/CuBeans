#pragma once
// CuBean — 4-Stage Architecture-Agnostic ML Kernel DSL IR & Genome Codec
//
// Design invariants:
//   1. Immutable TaskSpec (operator + shapes + verification contract) prevents reward hacking.
//   2. CuBeanGenome is a fixed-size POD struct whose coordinates are invariant-factorized:
//      every coordinate vector yields a structurally legal, deadlock-free, terminating kernel.
//   3. Ordered discrete manifolds (tile ladders, K_DEC, swizzle, radix, clip) preserve
//      local smoothness for PT-DHMC Laplace momentum.

#include "arch_profile.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <string>
#include <sstream>

namespace cubean {

// ============================================================================
// Layer A: Immutable Operator & Anti-Loophole Verification Contract
// ============================================================================
enum class OpKind : uint8_t {
    GEMM           = 0, // C[M,N] = A[M,K] @ B[N,K]^T
    FUSED_GEMM_ACT = 1, // C = Act(A @ B^T + bias)
    FLASH_ATTN     = 2, // O = softmax(Q K^T / sqrt(d)) V
    FUSED_NORM_ACT = 3, // Y = RMSNorm(X) -> Act / Quant
};

enum class VerifyMode : uint8_t {
    EXACT       = 0, // Bit-exact or within exact FP16/FP32 reorder tol (e.g. 1e-4)
    BOUNDED     = 1, // Minimax NRMSE, cos, p99.9 tail, bias vs unquantized FP32 truth
    CONDITIONAL = 2, // BOUNDED + runtime guard with hard fallback-rate cap
};

enum class TimingRegime : uint8_t {
    CORE_ONLY     = 0, // Prepacked operands already in kernel's native input format
    INFERENCE_E2E = 1, // Static prepacked weights + online activation pack + core + decode
    TRAINING_E2E  = 2, // Full dynamic online encA + encB + core + decode
};

enum class PackMode : uint8_t {
    NONE          = 0, // 1x standard dense FP16 / BF16 / etc.
    PACK_A_2X_FP4 = 1, // 2x one-sided FP4 row-packing into FP16 (ReverseBean 2x)
    BILAT_2X2_T15 = 2, // 4x bilateral Kronecker ternary packing (ReverseBean 4x)
};

struct VerifyContract {
    VerifyMode mode         = VerifyMode::EXACT;
    float      max_abs_err  = 1e-3f;   // used in EXACT mode (0.0f for integer/exact tests)
    float      max_nrmse    = 0.25f;   // global NRMSE vs unquantized FP32 truth
    float      max_worst_dist_nrmse = 0.30f; // worst-distribution NRMSE
    float      min_cos      = 0.96f;   // minimum cosine similarity
    float      max_p999_err = 10.0f;   // p99.9 normalized error cap
    float      max_bias_norm = 0.05f;  // |mean(err)| / std(ref)
    float      max_fb_rate  = 0.0f;    // fallback cap in CONDITIONAL mode
    int        max_spill_bytes = 0;    // hard zero-spill requirement for elites
};

struct GemmShape {
    int M;
    int N;
    int K;
};

struct TaskSpec {
    OpKind         op           = OpKind::GEMM;
    PackMode       req_pack     = PackMode::NONE;
    TimingRegime   regime       = TimingRegime::CORE_ONLY;
    VerifyContract contract     = {};
    GemmShape      primary      = {4096, 4096, 4096};
    int            num_holdout_shapes = 4;
    GemmShape      holdout[6]   = {
        {128, 128, 128},
        {256, 256, 256},
        {384, 512, 256},
        {137, 263, 192},  // non-divisible M, N!
        {512, 1024, 512},
        {1024, 1024, 512},
    };
};

// ============================================================================
// Layer B: 4-Stage Evolvable Kernel Genome (POD, ~144 bytes)
// ============================================================================
static constexpr int L_PRE_OPS   = 6;
static constexpr int L_INNER_OPS = 8;
static constexpr int L_FINAL_OPS = 6;

// Ordered semantic families so ±1 steps stay local under PT-DHMC momentum
enum class MicroOp : uint8_t {
    NOP = 0,
    // Family 1: Bitwise / Nibble Unpack
    SHL_C, SHR_C, AND_MASK, OR_R, XOR_R, BFE_S32,
    // Family 2: Linear Arithmetic
    ADD, SUB, NEG, ADD_C, MUL, MUL_C, FMA,
    // Family 3: Quantize, Round, Nonlinear
    ABS, RINT, CLAMP_C, RCP_APPROX, EX2_APPROX,
    // Family 4: Select / Guard
    SEL_LT_C, SEL_GT_C,
    // Family 5: Lockstep Warp Reduction (implicit __syncwarp)
    SHFL_XOR_SUM, SHFL_XOR_MAX,
    NUM_OPS
};

static constexpr int NUM_CONST_POOL = 24;
static constexpr float kConstPool[NUM_CONST_POOL] = {
    0.0f, 1.0f, -1.0f, 2.0f, 0.5f, 4.0f, 8.0f, 12.0f,
    16.0f, 32.0f, 33.0f, 45.0f, 64.0f, 128.0f, 144.0f, 256.0f,
    512.0f, 640.0f, 665.0f, 1024.0f, 0.0015625f /*1/640*/, 0.02222222f /*1/45*/,
    0.03030303f /*1/33*/, 0.03125f /*1/32*/
};

// Ordered ladders for Stage 1 & Stage 3 coordinates (host+device safe helpers)
static constexpr int   kRepLadder[4]    = {1, 2, 4, 8};
static constexpr int   kWgLadder[4]     = {1, 2, 4, 8};
static constexpr int   kStagesLadder[4] = {1, 2, 3, 4};
static constexpr int   kSplitKLadder[4] = {1, 2, 4, 8};
static constexpr int   kKDecLadder[7]   = {16, 32, 64, 128, 256, 512, 0}; // 0 = full K
static constexpr int   kBeta2xLadder[8] = {128, 256, 384, 512, 640, 768, 1024, 1536};
static constexpr int   kBeta4xLadder[6] = {16, 24, 32, 33, 40, 45};
static constexpr float kClipLadder[8]   = {0.80f, 0.90f, 0.95f, 1.00f, 1.05f, 1.10f, 1.185f, 1.25f};

__host__ __device__ __forceinline__ int hd_rep_val(int idx) { return 1 << (idx & 3); }
__host__ __device__ __forceinline__ int hd_wg_val(int idx)  { return 1 << (idx & 3); }
__host__ __device__ __forceinline__ int hd_stages_val(int idx) { return (idx & 3) + 1; }
__host__ __device__ __forceinline__ int hd_kdec_val(int idx) {
    switch (idx) {
        case 0: return 16; case 1: return 32; case 2: return 64;
        case 3: return 128; case 4: return 256; case 5: return 512;
        default: return 0;
    }
}
__host__ __device__ __forceinline__ float hd_beta2x_val(int idx) {
    switch (idx) {
        case 0: return 128.0f; case 1: return 256.0f; case 2: return 384.0f; case 3: return 512.0f;
        case 4: return 640.0f; case 5: return 768.0f; case 6: return 1024.0f; default: return 1536.0f;
    }
}
__host__ __device__ __forceinline__ float hd_beta4x_val(int idx) {
    switch (idx) {
        case 0: return 16.0f; case 1: return 24.0f; case 2: return 32.0f;
        case 3: return 33.0f; case 4: return 40.0f; default: return 45.0f;
    }
}
__host__ __device__ __forceinline__ float hd_clip_val(int idx) {
    switch (idx & 7) {
        case 0: return 0.80f; case 1: return 0.90f; case 2: return 0.95f; case 3: return 1.00f;
        case 4: return 1.05f; case 5: return 1.10f; case 6: return 1.185f; default: return 1.25f;
    }
}

// Bijective CuTe-style XOR swizzle: Swizzle<B, M, S>
// Enforces M >= B and S >= B so the map is GUARANTEED 1-to-1 (bijective)!
__host__ __device__ __forceinline__ int swizzle_apply(int idx, int B, int M, int S) {
    if (B <= 0) return idx;
    int eff_S = (S < B) ? B : S;
    int mask  = ((1 << B) - 1) << M;
    return idx ^ ((idx >> eff_S) & mask);
}

// Stage 1: Atom-relative tiling & memory hierarchy
struct TileMemGene {
    uint8_t atom_idx;        // [0, arch.num_atoms - 1]
    uint8_t rep_m_idx;       // kRepLadder[0..3] -> WM = atom.m * rep_m
    uint8_t rep_n_idx;       // kRepLadder[0..3] -> WN = atom.n * rep_n
    uint8_t rep_k_idx;       // kRepLadder[0..3] -> BK = atom.k * rep_k
    uint8_t wg_m_idx;        // kWgLadder[0..3]  -> BM = WM * wg_m
    uint8_t wg_n_idx;        // kWgLadder[0..3]  -> BN = WN * wg_n
    uint8_t k_dec_idx;       // kKDecLadder[0..6]
    uint8_t split_k_idx;     // kSplitKLadder[0..3]
    uint8_t stages_idx;      // kStagesLadder[0..3]
    uint8_t copy_mech;       // 0=SYNC_REG, 1=CP_ASYNC, 2=TMA (masked to ArchProfile)
    uint8_t smem_load_mech;  // 0=LDS, 1=WMMA, 2=LDMATRIX, 3=WGMMA_DSC
    uint8_t cta_swizzle;     // 0=linear, 1=swz2, 2=swz4, 3=swz8, 4=swz16
    uint8_t swz_B;           // [0..3]
    uint8_t swz_M;           // [2..4]
    uint8_t swz_S;           // [2..4]
    uint8_t accum_placement; // 0=ALL_REG, 1=SPLIT_SMEM_50, 2=SPLIT_SMEM_25
    uint8_t warp_spec_mode;  // 0=homogeneous, 1..7=dual_pipe_ratio
};

// Stage 2: Structured deadlock-free schedule
struct ScheduleGene {
    uint8_t mma_order;        // 0=row_major, 1=col_major, 2=snake_m, 3=snake_n
    uint8_t vec_load_a;       // 0=32b, 1=64b, 2=128b
    uint8_t vec_load_b;       // 0=32b, 1=64b, 2=128b
    uint8_t vec_store_c;      // 0=32b, 1=64b, 2=128b
    uint8_t interleave_ratio; // 0..4
    uint8_t epilogue_mode;    // 0=direct_reg_stg, 1=smem_coalesced_stg128
    uint8_t reg_double_buf;   // 0, 1
    uint8_t persistent_cta;   // 0, 1
};

// Stage 3/4 SSA micro-instruction (typed DAG: r1, r2, r3 <= slot_idx + n_in - 1)
struct SsaInstr {
    uint8_t op;
    uint8_t r1;
    uint8_t r2;
    uint8_t r3;
    uint8_t cidx;
};

struct PackHeader {
    uint8_t pack_mode;   // PackMode: 0=NONE, 1=PACK_A_2X_FP4, 2=BILAT_2X2_T15
    uint8_t grid_mode;   // 0=std_e2m1, 1=tail_comp_e2m1, 2=ternary
    uint8_t beta_a_idx;  // index into kBeta2xLadder or kBeta4xLadder
    uint8_t beta_b_idx;  // secondary radix index
    uint8_t clip_idx;    // index into kClipLadder
    uint8_t scale_mode;  // 0=per_row_col, 1=block_scaled_kdec
    uint8_t guard_type;  // 0=none, 1=cauchy_schwarz
    uint8_t guard_tau;   // 0..15 threshold ladder
};

struct PreOpProg {
    PackHeader hdr;
    SsaInstr   encA[L_PRE_OPS];
    SsaInstr   encB[L_PRE_OPS];
    uint8_t    outA_reg;
    uint8_t    outB_reg;
};

struct PostOpProg {
    SsaInstr post_inner[L_INNER_OPS];
    uint8_t  inner_out_regs[4];
    SsaInstr post_final[L_FINAL_OPS];
    uint8_t  final_out_regs[4];
};

struct CuBeanGenome {
    TileMemGene  tile;
    ScheduleGene sched;
    PreOpProg    pre;
    PostOpProg   post;

    // Derived concrete tile dimensions (guaranteed divisible by atom!)
    __host__ __device__ void derived_dims(const ArchProfile &arch,
                                          int &BM, int &BN, int &BK,
                                          int &WM, int &WN,
                                          int &warps_m, int &warps_n,
                                          int &threads_per_cta) const {
        int aid = (tile.atom_idx < arch.num_atoms) ? tile.atom_idx : 0;
        const MatMulAtomSpec &a = arch.atoms[aid];
        int rm = hd_rep_val(tile.rep_m_idx);
        int rn = hd_rep_val(tile.rep_n_idx);
        int rk = hd_rep_val(tile.rep_k_idx);
        warps_m = hd_wg_val(tile.wg_m_idx);
        warps_n = hd_wg_val(tile.wg_n_idx);
        WM = a.m * rm;
        WN = a.n * rn;
        BM = WM * warps_m;
        BN = WN * warps_n;
        BK = a.k * rk;
        threads_per_cta = warps_m * warps_n * a.warps_per_group * arch.warp_size;
    }

    __host__ __device__ int k_dec_value() const {
        return hd_kdec_val(tile.k_dec_idx);
    }

    __host__ __device__ int num_stages() const {
        return hd_stages_val(tile.stages_idx);
    }

    __host__ __device__ float beta_value() const {
        if (pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15)) {
            return hd_beta4x_val(pre.hdr.beta_a_idx);
        }
        return hd_beta2x_val(pre.hdr.beta_a_idx);
    }

    __host__ __device__ float clip_mult_value() const {
        return hd_clip_val(pre.hdr.clip_idx);
    }

    __host__ __device__ int pack_factor_m() const {
        if (pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::PACK_A_2X_FP4)) return 2;
        if (pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15)) return 2;
        return 1;
    }

    __host__ __device__ int pack_factor_n() const {
        if (pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15)) return 2;
        return 1;
    }
};

// ============================================================================
// Genome Helpers: Clean Defaults & Canonical Presets (Positive Controls)
// ============================================================================
inline CuBeanGenome make_default_genome(int atom_idx = 0) {
    CuBeanGenome g{};
    std::memset(&g, 0, sizeof(g));
    g.tile.atom_idx        = static_cast<uint8_t>(atom_idx);
    g.tile.rep_m_idx       = 2; // 4
    g.tile.rep_n_idx       = 2; // 4
    g.tile.rep_k_idx       = 1; // 2
    g.tile.wg_m_idx        = 1; // 2
    g.tile.wg_n_idx        = 2; // 4
    g.tile.k_dec_idx       = 6; // full K
    g.tile.split_k_idx     = 0; // 1
    g.tile.stages_idx      = 1; // 2 stages
    g.tile.copy_mech       = 0;
    g.tile.smem_load_mech  = 0;
    g.tile.cta_swizzle     = 3; // swz8
    g.tile.swz_B           = 3;
    g.tile.swz_M           = 3;
    g.tile.swz_S           = 3;
    g.tile.accum_placement = 0; // ALL_REG
    g.tile.warp_spec_mode  = 0;

    g.sched.mma_order      = 2; // snake_m
    g.sched.vec_load_a     = 2; // 128b
    g.sched.vec_load_b     = 2; // 128b
    g.sched.vec_store_c    = 2; // 128b
    g.sched.interleave_ratio = 1;
    g.sched.epilogue_mode  = 0;
    g.sched.reg_double_buf = 0;
    g.sched.persistent_cta = 0;

    g.pre.hdr.pack_mode    = static_cast<uint8_t>(PackMode::NONE);
    g.pre.hdr.grid_mode    = 0;
    g.pre.hdr.beta_a_idx   = 4; // 640
    g.pre.hdr.beta_b_idx   = 0;
    g.pre.hdr.clip_idx     = 3; // 1.00
    g.pre.hdr.scale_mode   = 0;
    g.pre.hdr.guard_type   = 0;
    g.pre.hdr.guard_tau    = 0;
    return g;
}

inline std::string genome_summary(const CuBeanGenome &g, const ArchProfile &arch) {
    int BM, BN, BK, WM, WN, wm, wn, thr;
    g.derived_dims(arch, BM, BN, BK, WM, WN, wm, wn, thr);
    int aid = (g.tile.atom_idx < arch.num_atoms) ? g.tile.atom_idx : 0;
    std::ostringstream os;
    os << "atom=" << arch.atoms[aid].name
       << " packedTile=" << BM << "x" << BN << "x" << BK
       << " unpackedTile=" << (BM * g.pack_factor_m()) << "x" << (BN * g.pack_factor_n())
       << " warps=" << wm << "x" << wn << "(" << thr << "t)"
       << " stages=" << g.num_stages()
       << " swz=(" << (int)g.tile.swz_B << "," << (int)g.tile.swz_M << "," << (int)g.tile.swz_S << ")"
       << " ctaSwz=" << (int)g.tile.cta_swizzle
       << " accum=" << (int)g.tile.accum_placement
       << " pack=" << (int)g.pre.hdr.pack_mode
       << " K_DEC=" << g.k_dec_value()
       << " beta=" << (int)g.beta_value();
    return os.str();
}

} // namespace cubean
