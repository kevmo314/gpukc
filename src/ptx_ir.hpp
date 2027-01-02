#pragma once
#include <gpukc.h>

#if defined(__CUDACC__)
#define HD       __host__ __device__
#define HD_FAST  __host__ __device__ __forceinline__
#define HD_STAGE __host__ __device__ __noinline__
#define KERNEL   __global__
#elif defined(__HIP__) || defined(__HIPCC__)
#define HD       __attribute__((host, device))
#define HD_FAST  __attribute__((host, device, always_inline)) inline
#define HD_STAGE __attribute__((host, device, noinline))
#define KERNEL   __attribute__((global))
#else
#define HD
#define HD_FAST  __attribute__((always_inline)) inline
#define HD_STAGE
#define KERNEL
#endif

namespace gpukc {

HD_FAST uint32_t gpu_tid() {
#if defined(__CUDA_ARCH__)
    return blockIdx.x * blockDim.x + threadIdx.x;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x();
#else
    return 0;
#endif
}
HD_FAST uint64_t gpu_atomic_add64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
    return uint64_t(atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v)));
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
HD_FAST uint32_t ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return x ? uint32_t(__ffsll(static_cast<long long>(x)) - 1) : 64u;
#else
    return x ? uint32_t(__builtin_ctzll(x)) : 64u;
#endif
}
HD_FAST void mem_zero(void* dst, size_t n) { uint8_t* d = static_cast<uint8_t*>(dst); for (size_t i = 0; i < n; ++i) d[i] = 0; }
HD_FAST bool is_ws(char c)  { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
HD_FAST bool is_dig(char c) { return c >= '0' && c <= '9'; }
HD_FAST bool is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
HD_FAST bool is_id(char c)  { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '$' || c == '%'; }
HD_FAST uint32_t hex_v(char c) { return c <= '9' ? uint32_t(c - '0') : (c <= 'F' ? uint32_t(c - 'A' + 10) : uint32_t(c - 'a' + 10)); }
HD_FAST bool sv_eq(const char* a, uint32_t al, const char* b) { uint32_t i = 0; while (i < al && b[i]) { if (a[i] != b[i]) return false; ++i; } return i == al && b[i] == 0; }
HD_FAST bool sv_eq2(const char* a, uint32_t al, const char* b, uint32_t bl) { if (al != bl) return false; for (uint32_t i = 0; i < al; ++i) if (a[i] != b[i]) return false; return true; }
HD_FAST uint32_t fnv1a(const char* s, uint32_t n) { uint32_t h = 2166136261u; for (uint32_t i = 0; i < n; ++i) h = (h ^ uint8_t(s[i])) * 16777619u; return h; }

static constexpr uint32_t MAX_SHARED   = 32;
static constexpr uint32_t MAX_REG_GRPS = 32;
static constexpr uint32_t MAX_VREGS    = 512;
static constexpr uint32_t MAX_LABELS   = 256;
static constexpr uint32_t MAX_BBS      = 256;
static constexpr uint32_t MAX_INSTS    = 1536;
static constexpr uint32_t VREG_WORDS   = MAX_VREGS / 64;

enum PtxType : uint8_t {
    T_NONE = 0, T_PRED, T_U8, T_S8, T_B8, T_U16, T_S16, T_B16, T_F16,
    T_U32, T_S32, T_B32, T_F32, T_U64, T_S64, T_B64, T_F64
};

enum PtxOp : uint8_t {
    OP_NOP = 0,
    OP_MOV, OP_LD_PARAM, OP_CVTA_GLOBAL, OP_CVTA_SHARED,
    OP_LD_GLOBAL, OP_ST_GLOBAL, OP_LD_SHARED, OP_ST_SHARED,
    OP_ATOM_GLOBAL, OP_ATOM_SHARED,
    OP_ADD, OP_SUB, OP_MUL, OP_MAD, OP_FMA, OP_DIV, OP_REM,
    OP_AND, OP_OR, OP_XOR, OP_NOT, OP_SHL, OP_SHR,
    OP_MIN, OP_MAX, OP_ABS, OP_NEG,
    OP_RCP, OP_SQRT, OP_RSQRT, OP_SIN, OP_COS, OP_EX2, OP_LG2,
    OP_POPC, OP_BREV, OP_CLZ, OP_BFI, OP_BFE,
    OP_CVT, OP_SETP, OP_SELP,
    OP_BRA, OP_BAR, OP_MEMBAR, OP_SHFL, OP_WGMMA, OP_SETMAXNREG, OP_ELECT, OP_MBAR, OP_TMA_LDG, OP_TMA_STG, OP_STSM, OP_MAPA, OP_RET
};

enum SRegKind : uint8_t {
    SR_TID_X = 0, SR_TID_Y, SR_TID_Z,
    SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z,
    SR_NTID_X, SR_NTID_Y, SR_NTID_Z,
    SR_NCTAID_X, SR_NCTAID_Y, SR_NCTAID_Z,
    SR_LANEID, SR_CLUSTER_CTARANK
};

enum CmpKind : uint8_t {
    CMP_EQ = 0, CMP_NE, CMP_LT, CMP_LE, CMP_GT, CMP_GE,
    CMP_EQU, CMP_NEU, CMP_LTU, CMP_LEU, CMP_GTU, CMP_GEU, CMP_NUM, CMP_NAN
};

enum AtomKind : uint8_t {
    AT_ADD = 0, AT_AND, AT_OR, AT_XOR, AT_MIN, AT_MAX, AT_EXCH, AT_CAS
};

enum ShflKind : uint8_t { SHFL_IDX = 0, SHFL_BFLY = 1, SHFL_DOWN = 2, SHFL_UP = 3 };
enum MulMod   : uint8_t { MUL_LO = 0, MUL_HI = 1, MUL_WIDE = 2 };
enum RndMod   : uint8_t { RND_RN = 0, RND_RZ = 1, RND_RM = 2, RND_RP = 3 };

enum OpKind : uint8_t { OK_NONE = 0, OK_REG, OK_IMM32, OK_IMM64, OK_SREG, OK_PARAM, OK_SHARED, OK_LABEL };

struct Opnd {
    uint8_t  kind, neg;
    uint16_t id;
    uint32_t lo, hi;
};

struct Inst {
    uint8_t  op, ty, src_ty, sub;
    uint8_t  pred_inv, nsrc;
    uint16_t pred_vid, dst_pred, bb, flags;
    Opnd     dst;
    Opnd     src[7];
    uint16_t vec[4];
};

struct RegGrp { uint32_t name_off, name_len; uint16_t base, cnt; uint8_t ty; };
struct SymDef { uint32_t name_off, name_len, off, size, align; };

struct PtxIr {
    const char* text;
    uint32_t    tlen, pos, line, err_det;

    char           entry_name[64];
    uint8_t        num_params, nshared, ngrp, has_backedge, has_barrier, uses_tid, nwg_grp, has_wgmma, has_tma, has_reg_reconfig, is_reqntid, target_arch;
    uint8_t        wg_grp_cnt[4];
    uint16_t       param_bytes, nvreg, nlabel, nbb, ninst, rpo_n, max_ntid_x, max_ntid_y, max_ntid_z, mbar_count;
    uint32_t       shared_bytes, num_barriers, max_reg, tune_flags;
    uint16_t       wg_grp[4][128];
    GpukcParamInfo params[GPUKC_MAX_PARAMS];
    uint32_t       param_noff[GPUKC_MAX_PARAMS], param_nlen[GPUKC_MAX_PARAMS];
    SymDef         shared[MAX_SHARED];
    RegGrp         grp[MAX_REG_GRPS];
    uint32_t       lbl_noff[MAX_LABELS], lbl_nlen[MAX_LABELS];
    uint16_t       lbl_bb[MAX_LABELS];

    uint8_t  vty[MAX_VREGS], preg[MAX_VREGS], preg_hi[MAX_VREGS], param_sg[MAX_VREGS];
    uint16_t use_cnt[MAX_VREGS], def_cnt[MAX_VREGS], param_cb[MAX_VREGS];
    Inst     inst[MAX_INSTS];

    uint16_t bb_start[MAX_BBS], bb_end[MAX_BBS], rpo[MAX_BBS], rpos[MAX_BBS];
    uint16_t iv_s[MAX_VREGS], iv_e[MAX_VREGS];
    uint64_t succ[MAX_BBS][4], bb_barrier[4];
    union {
        struct {
            uint64_t live_in[MAX_BBS][VREG_WORDS], live_out[MAX_BBS][VREG_WORDS];
            uint64_t bb_use[MAX_BBS][VREG_WORDS],  bb_def[MAX_BBS][VREG_WORDS];
        };
        struct {
            uint64_t s_adj[128][2], s_raw[128][2];
            uint16_t s_indeg[128], s_h[128], s_est[128], s_rem[128];
            uint8_t  s_lat[128], s_isld[128], s_ord[128];
            uint16_t o_dcnt[MAX_VREGS], o_dbb[MAX_VREGS], o_alias[MAX_VREGS];
            uint32_t o_imm[MAX_VREGS];
            uint8_t  o_isimm[MAX_VREGS], o_a16[MAX_VREGS];
            uint16_t dfs_stk[MAX_BBS], dfs_po[MAX_BBS];
            uint64_t dfs_it[MAX_BBS][4];
        };
        struct {
            uint16_t a_qlead[MAX_VREGS], a_qidx[MAX_VREGS], a_qmem[64][4];
            uint16_t a_peer[MAX_VREGS], a_peer2[MAX_VREGS], a_coal[MAX_VREGS], a_ord[MAX_VREGS], a_rend[256];
        };
    };

    HD_FAST static bool is_64(uint8_t t)   { return t >= T_U64; }
    HD_FAST static bool is_f(uint8_t t)    { return t == T_F32 || t == T_F64 || t == T_F16; }
    HD_FAST static bool is_sgn(uint8_t t)  { return t == T_S8 || t == T_S16 || t == T_S32 || t == T_S64; }
    HD_FAST static uint32_t ty_bytes(uint8_t t) {
        if (t >= T_U64) return 8;
        if (t >= T_U32) return 4;
        if (t >= T_U16) return 2;
        return 1;
    }
    HD_FAST static uint32_t mem_wc(uint8_t ty) {
        if (ty == T_S8)  return 1u;
        if (ty == T_U8 || ty == T_B8) return 0u;
        if (ty == T_S16) return 3u;
        if (ty == T_U16 || ty == T_B16) return 2u;
        return is_64(ty) ? 5u : 4u;
    }
    HD_FAST static int32_t pow2_shift(const Opnd& o, bool sgn = false) {
        if (o.kind != OK_IMM32 || o.neg) return -1;
        uint32_t v = o.lo;
        if (v < 2u || (v & (v - 1u)) != 0 || (sgn && v == 0x80000000u)) return -1;
        return int32_t(ctz64(v));
    }
    HD_FAST static bool inst_clobbers_pred(const Inst& in, bool is_sass) {
        if (in.pred_vid != 0xFFFFu) return true;
        if (in.op == OP_SETP || in.op == OP_SELP || in.op == OP_BRA || in.op == OP_RET || (!is_sass && in.op == OP_BAR) || in.op == OP_SHFL || in.op == OP_BFE || in.op == OP_BFI ||
            in.op == OP_SETMAXNREG || in.op == OP_ELECT || in.op == OP_MBAR || in.op == OP_TMA_LDG || in.op == OP_TMA_STG || in.op == OP_STSM) return true;
        if ((in.op == OP_SHL || in.op == OP_SHR) && in.src[1].kind != OK_IMM32) return true;
        if (!is_sass && (in.op == OP_ADD || in.op == OP_SUB) && is_64(in.ty) && !is_f(in.ty)) return true;
        if ((in.op == OP_MAD || in.op == OP_FMA || (!is_sass && in.op == OP_MUL)) && !is_f(in.ty) &&
            (in.sub == MUL_WIDE || (!is_sass && in.sub == MUL_HI))) return true;
        if ((in.op == OP_DIV || in.op == OP_REM) && (!is_f(in.ty) || !is_sass)) return true;
        if (in.op == OP_LD_GLOBAL || in.op == OP_ST_GLOBAL || in.op == OP_ATOM_GLOBAL) {
            int32_t off = int32_t(in.src[0].lo);
            if (is_sass ? (off < -0x7FFFFF || off > 0x7FFFFF || (in.op == OP_ATOM_GLOBAL && off != 0))
                        : (off < 0 || off > 2040 || (in.op == OP_ATOM_GLOBAL && off != 0))) return true;
        }
        return false;
    }
    HD_FAST static bool is_pure_alu_op(uint8_t op) {
        return op == OP_FMA || op == OP_MAD || op == OP_MUL || op == OP_ADD || op == OP_SUB ||
               op == OP_AND || op == OP_OR || op == OP_XOR || op == OP_NOT || op == OP_SHL || op == OP_SHR ||
               op == OP_MIN || op == OP_MAX || op == OP_ABS || op == OP_NEG || op == OP_MOV || op == OP_CVT || op == OP_SELP;
    }
    HD_FAST uint32_t unroll_override(uint32_t def_u) const { uint32_t k = (tune_flags >> 4) & 7u; return (k >= 1u && k <= 4u) ? (1u << (k - 1u)) : def_u; }
    HD_FAST uint16_t alloc_vreg(uint8_t ty) {
        uint16_t v = nvreg++;
        vty[v] = ty; param_cb[v] = 0; param_sg[v] = 0;
        return v;
    }
    HD_FAST bool in_wg(uint16_t v) const {
        for (uint32_t g = 0; g < nwg_grp; ++g)
            for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) if (wg_grp[g][k] == v) return true;
        return false;
    }
    HD_FAST static bool sass_can_native_pred(const Inst& in) {
        switch (in.op) {
            case OP_MOV: case OP_CVTA_GLOBAL: case OP_CVTA_SHARED:
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_MAD: case OP_FMA:
            case OP_AND: case OP_OR: case OP_XOR: case OP_NOT:
            case OP_MIN: case OP_MAX: case OP_ABS: case OP_NEG:
            case OP_LD_GLOBAL: case OP_ST_GLOBAL: case OP_LD_SHARED: case OP_ST_SHARED:
                return true;
            case OP_BAR: return in.nsrc >= 2u;
            case OP_MBAR: return (in.sub == 1u || in.sub == 2u || in.sub == 4u) && !(in.flags & 1u);
            case OP_SHL: case OP_SHR: return in.src[1].kind == OK_IMM32;
            default: return false;
        }
    }
    HD_FAST bool can_fuse_setp(uint32_t ii, uint32_t bb_e, bool is_sass) const {
        const Inst& in = inst[ii];
        if (in.dst.kind != OK_REG || use_cnt[in.dst.id] != 1u || def_cnt[in.dst.id] != 1u) return false;
        uint16_t d = in.dst.id;
        for (uint32_t k = ii + 1u; k < bb_e; ++k) {
            const Inst& nk = inst[k];
            if (((nk.op == OP_BRA || (is_sass && nk.op == OP_RET)) && nk.pred_vid == d) ||
                (is_sass && nk.pred_vid == d && nk.op != OP_BAR && sass_can_native_pred(nk)) ||
                (nk.op == OP_SELP && nk.pred_vid == 0xFFFFu && nk.src[2].kind == OK_REG && nk.src[2].id == d && !nk.src[2].neg) ||
                (nk.op == OP_SETP && nk.pred_vid == 0xFFFFu && nk.src_ty != 0 && nk.nsrc >= 3 && !is_64(nk.ty) && nk.src[2].kind == OK_REG && nk.src[2].id == d && !nk.src[2].neg))
                return true;
            if (inst_clobbers_pred(nk, is_sass) || (nk.op == OP_BAR && nk.sub >= 2u)) return false;
        }
        return false;
    }

    HD_FAST static void bs_set(uint64_t* a, uint32_t b) { a[b >> 6] |= (1ull << (b & 63u)); }
    HD_FAST static bool bs_get(const uint64_t* a, uint32_t b) { return (a[b >> 6] & (1ull << (b & 63u))) != 0; }
    HD_FAST static uint32_t bs_pop_first(uint64_t* a) {
        for (uint32_t w = 0; w < 4; ++w) if (a[w]) { uint32_t bit = ctz64(a[w]); a[w] &= a[w] - 1; return (w << 6) | bit; }
        return 0xFFFFFFFFu;
    }

    HD_FAST void skip_ws() {
        while (pos < tlen) {
            char c = text[pos];
            if (is_ws(c)) { if (c == '\n') line++; pos++; }
            else if (c == '/' && pos + 1 < tlen && text[pos + 1] == '/') {
                pos += 2; while (pos < tlen && text[pos] != '\n') pos++;
            } else if (c == '/' && pos + 1 < tlen && text[pos + 1] == '*') {
                pos += 2;
                while (pos + 1 < tlen && !(text[pos] == '*' && text[pos + 1] == '/')) { if (text[pos] == '\n') line++; pos++; }
                if (pos + 1 < tlen) pos += 2;
            } else break;
        }
    }

    HD_FAST bool peek_ch(char c) { skip_ws(); return pos < tlen && text[pos] == c; }
    HD_FAST bool eat_ch(char c)  { skip_ws(); if (pos < tlen && text[pos] == c) { pos++; return true; } return false; }

    // mode: 0=ident, 1=tok (ident + '.'), 2=op_tok (ident + '.' + '::')
    HD_FAST bool read_tok(uint32_t& off, uint32_t& len, uint8_t mode = 1) {
        skip_ws(); off = pos;
        while (pos < tlen) {
            char c = text[pos];
            if (is_id(c) || (mode >= 1 && c == '.')) pos++;
            else if (mode == 2 && c == ':' && pos + 1 < tlen && text[pos + 1] == ':') pos += 2;
            else break;
        }
        len = pos - off;
        return len > 0;
    }
    HD_FAST void skip_line() { while (pos < tlen && text[pos] != '\n') pos++; }
    HD_FAST void skip_stmt() {
        int br = 0;
        while (pos < tlen) {
            skip_ws(); if (pos >= tlen) break;
            char c = text[pos++];
            if (c == '{') br++;
            else if (c == '}') { if (br > 0) br--; if (br == 0) break; }
            else if (c == ';' && br == 0) break;
        }
    }

    HD_FAST static uint8_t parse_ty(const char* s, uint32_t n) {
        static constexpr const char* NM[16] = {"pred","u8","s8","b8","u16","s16","b16","f16","u32","s32","b32","f32","u64","s64","b64","f64"};
        if (n < 2 || n > 4) return T_NONE;
        for (uint32_t i = 0; i < 16u; ++i) if (sv_eq(s, n, NM[i])) return uint8_t(i + 1u);
        return T_NONE;
    }

    HD_FAST bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos >= tlen) return false;
        bool neg = false;
        if (text[pos] == '-') { neg = true; pos++; }
        else if (text[pos] == '+') pos++;
        if (pos >= tlen || !is_dig(text[pos])) return false;
        uint64_t v = 0;
        if (text[pos] == '0' && pos + 1 < tlen && (text[pos + 1] == 'x' || text[pos + 1] == 'X' || text[pos + 1] == 'f' || text[pos + 1] == 'F' || text[pos + 1] == 'd' || text[pos + 1] == 'D')) {
            pos += 2;
            while (pos < tlen && is_hex(text[pos])) v = (v << 4) | hex_v(text[pos++]);
        } else {
            while (pos < tlen && is_dig(text[pos])) v = v * 10 + uint64_t(text[pos++] - '0');
        }
        while (pos < tlen && (text[pos] == 'U' || text[pos] == 'u' || text[pos] == 'L' || text[pos] == 'l')) pos++;
        if (pos < tlen && text[pos] == '.') return false; // reject decimal float literals cleanly
        out = neg ? (0ull - v) : v;
        return true;
    }

    HD int32_t find_or_add_label(uint32_t off, uint32_t len) {
        for (uint32_t i = 0; i < nlabel; ++i) if (sv_eq2(text + lbl_noff[i], lbl_nlen[i], text + off, len)) return int32_t(i);
        if (nlabel >= MAX_LABELS) return -1;
        uint32_t id = nlabel++;
        lbl_noff[id] = off; lbl_nlen[id] = len; lbl_bb[id] = 0xFFFFu;
        return int32_t(id);
    }

    HD int32_t find_param(uint32_t off, uint32_t len) const {
        for (uint32_t i = 0; i < num_params; ++i) if (sv_eq2(text + param_noff[i], param_nlen[i], text + off, len)) return int32_t(i);
        return -1;
    }

    HD int32_t find_shared(uint32_t off, uint32_t len) const {
        for (uint32_t i = 0; i < nshared; ++i) if (sv_eq2(text + shared[i].name_off, shared[i].name_len, text + off, len)) return int32_t(i);
        return -1;
    }

    HD int32_t find_vreg(const char* s, uint32_t n) const {
        if (!n) return -1;
        // First exact match
        for (uint32_t i = 0; i < ngrp; ++i)
            if (grp[i].cnt == 1 && sv_eq2(text + grp[i].name_off, grp[i].name_len, s, n)) return int32_t(grp[i].base);
        // Split trailing digits for parameterized group %r<N>
        uint32_t p = n;
        while (p > 0 && is_dig(s[p - 1])) p--;
        if (p == n || p == 0) return -1;
        uint32_t idx = 0;
        for (uint32_t k = p; k < n; ++k) idx = idx * 10 + uint32_t(s[k] - '0');
        for (uint32_t i = 0; i < ngrp; ++i)
            if (sv_eq2(text + grp[i].name_off, grp[i].name_len, s, p) && idx < grp[i].cnt) return int32_t(grp[i].base + idx);
        return -1;
    }

    HD int32_t match_sreg(const char* s, uint32_t n) {
        static constexpr const char* SR[14] = {
            "%tid.x","%tid.y","%tid.z","%ctaid.x","%ctaid.y","%ctaid.z",
            "%ntid.x","%ntid.y","%ntid.z","%nctaid.x","%nctaid.y","%nctaid.z","%laneid","%cluster_ctarank"
        };
        for (uint32_t i = 0; i < 14u; ++i)
            if (sv_eq(s, n, SR[i])) { if (i <= 2u) uses_tid |= uint8_t(1u << i); return int32_t(i); }
        return -1;
    }

    HD_STAGE GpukcStatus parse_shared_decl() {
        uint32_t align = 1, ety = T_B8;
        while (pos < tlen) {
            skip_ws();
            if (pos < tlen && text[pos] == '.') {
                uint32_t o, l; read_tok(o, l);
                if (sv_eq(text + o, l, ".align")) {
                    uint64_t a = 1; if (!parse_u64(a)) return GPUKC_ERR_PARSE;
                    align = uint32_t(a);
                } else {
                    uint8_t t = parse_ty(text + o + 1, l - 1);
                    if (t != T_NONE) ety = t;
                }
            } else break;
        }
        uint32_t no, nl;
        if (!read_tok(no, nl, 0)) return GPUKC_ERR_PARSE;
        uint64_t cnt = 1;
        if (eat_ch('[')) {
            if (peek_ch(']')) cnt = 0;
            else if (!parse_u64(cnt)) return GPUKC_ERR_PARSE;
            if (!eat_ch(']')) return GPUKC_ERR_PARSE;
        }
        if (!eat_ch(';')) return GPUKC_ERR_PARSE;
        uint32_t esz = ty_bytes(uint8_t(ety));
        if (align < esz) align = esz;
        if (align == 0 || (align & (align - 1u)) != 0) return GPUKC_ERR_PARSE;
        if (nshared >= MAX_SHARED) return GPUKC_ERR_OUT_OF_SCRATCH;
        uint32_t sz = uint32_t(cnt) * esz;
        uint32_t off = sz ? ((shared_bytes + align - 1u) & ~(align - 1u)) : 0u;
        shared[nshared++] = {no, nl, off, sz, align};
        if (sz) shared_bytes = off + sz;
        return GPUKC_OK;
    }

    HD_STAGE GpukcStatus parse_reg_decl() {
        uint32_t o, l;
        if (!read_tok(o, l) || text[o] != '.') return GPUKC_ERR_PARSE;
        // Skip optional .v2/.v4
        uint8_t ty = parse_ty(text + o + 1, l - 1);
        if (ty == T_NONE) { if (!read_tok(o, l) || text[o] != '.') return GPUKC_ERR_PARSE; ty = parse_ty(text + o + 1, l - 1); }
        if (ty == T_NONE) return GPUKC_ERR_PARSE;
        while (pos < tlen) {
            uint32_t no, nl;
            if (!read_tok(no, nl, 0)) return GPUKC_ERR_PARSE;
            uint32_t cnt = 1;
            if (eat_ch('<')) {
                uint64_t c = 0;
                if (!parse_u64(c) || !eat_ch('>')) return GPUKC_ERR_PARSE;
                if (c == 0 || c > MAX_VREGS || c > uint64_t(MAX_VREGS - nvreg)) return GPUKC_ERR_OUT_OF_SCRATCH;
                cnt = uint32_t(c);
            }
            if (ngrp >= MAX_REG_GRPS || cnt > MAX_VREGS - nvreg) return GPUKC_ERR_OUT_OF_SCRATCH;
            uint16_t base = nvreg;
            grp[ngrp++] = {no, nl, base, uint16_t(cnt), ty};
            for (uint32_t i = 0; i < cnt; ++i) vty[nvreg++] = ty;
            if (eat_ch(',')) continue;
            if (!eat_ch(';')) return GPUKC_ERR_PARSE;
            break;
        }
        return GPUKC_OK;
    }

    HD_STAGE GpukcStatus parse_opnd(Opnd& op, bool is_mem, bool is_branch) {
        op = {};
        skip_ws();
        if (pos >= tlen) return GPUKC_ERR_PARSE;
        if (is_mem) {
            if (!eat_ch('[')) return GPUKC_ERR_PARSE;
            skip_ws();
            uint32_t o, l;
            if (!read_tok(o, l, 0)) return GPUKC_ERR_PARSE;
            int32_t vr = (text[o] == '%') ? find_vreg(text + o, l) : -1;
            int32_t pr = (vr < 0) ? find_param(o, l) : -1;
            int32_t sh = (vr < 0 && pr < 0) ? find_shared(o, l) : -1;
            if (vr >= 0) { op.kind = OK_REG; op.id = uint16_t(vr); }
            else if (pr >= 0) { op.kind = OK_PARAM; op.id = uint16_t(pr); }
            else if (sh >= 0) { op.kind = OK_SHARED; op.id = uint16_t(sh); }
            else return GPUKC_ERR_PARSE;
            skip_ws();
            if (pos < tlen && (text[pos] == '+' || text[pos] == '-')) {
                bool neg = (text[pos++] == '-');
                uint64_t off = 0;
                if (!parse_u64(off)) return GPUKC_ERR_PARSE;
                op.lo = neg ? (0u - uint32_t(off)) : uint32_t(off);
            }
            if (!eat_ch(']')) return GPUKC_ERR_PARSE;
            return GPUKC_OK;
        }
        if (text[pos] == '!') { op.neg = 1; pos++; skip_ws(); }
        else if (text[pos] == '-' && pos + 1 < tlen && !is_dig(text[pos + 1])) { op.neg = 1; pos++; skip_ws(); }

        if (text[pos] == '-' || text[pos] == '+' || is_dig(text[pos])) {
            uint64_t v = 0;
            if (!parse_u64(v)) return GPUKC_ERR_PARSE;
            op.lo = uint32_t(v); op.hi = uint32_t(v >> 32);
            bool fits32 = (op.hi == 0) || (op.hi == 0xFFFFFFFFu && (op.lo & 0x80000000u) != 0);
            op.kind = fits32 ? OK_IMM32 : OK_IMM64;
            return GPUKC_OK;
        }
        uint32_t o, l;
        if (!read_tok(o, l)) return GPUKC_ERR_PARSE;
        if (is_branch) {
            int32_t li = find_or_add_label(o, l);
            if (li < 0) return GPUKC_ERR_OUT_OF_SCRATCH;
            op.kind = OK_LABEL; op.id = uint16_t(li);
            return GPUKC_OK;
        }
        if (sv_eq(text + o, l, "_")) { op.kind = OK_NONE; return GPUKC_OK; }
        if (text[o] == '%') {
            int32_t sr = match_sreg(text + o, l);
            if (sr >= 0) { op.kind = OK_SREG; op.id = uint16_t(sr); return GPUKC_OK; }
            int32_t vr = find_vreg(text + o, l);
            if (vr >= 0) { op.kind = OK_REG; op.id = uint16_t(vr); return GPUKC_OK; }
            return GPUKC_ERR_PARSE;
        }
        int32_t sh = find_shared(o, l);
        if (sh >= 0) { op.kind = OK_SHARED; op.id = uint16_t(sh); return GPUKC_OK; }
        int32_t pr = find_param(o, l);
        if (pr >= 0) { op.kind = OK_PARAM; op.id = uint16_t(pr); return GPUKC_OK; }
        return GPUKC_ERR_PARSE;
    }

    HD GpukcStatus parse_vec(uint16_t vec[4], uint32_t n, bool allow_discard) {
        if (!eat_ch('{')) return GPUKC_ERR_PARSE;
        for (uint32_t i = 0; i < n; ++i) {
            if (i && !eat_ch(',')) return GPUKC_ERR_PARSE;
            Opnd o; GpukcStatus st = parse_opnd(o, false, false);
            if (st != GPUKC_OK) return st;
            if (o.kind == OK_REG) vec[i] = o.id;
            else if (allow_discard && o.kind == OK_NONE) vec[i] = 0xFFFFu;
            else return GPUKC_ERR_UNSUPPORTED_OP;
        }
        return eat_ch('}') ? GPUKC_OK : GPUKC_ERR_PARSE;
    }

    HD_STAGE GpukcStatus parse_entry_params() {
        if (!eat_ch('(')) return GPUKC_ERR_PARSE;
        uint32_t off = 0;
        while (!eat_ch(')')) {
            uint32_t o, l;
            if (!read_tok(o, l) || !sv_eq(text + o, l, ".param")) return GPUKC_ERR_PARSE;
            uint32_t align = 0; uint8_t ty = T_U32; bool is_ptr = false;
            while (pos < tlen) {
                skip_ws();
                if (pos < tlen && text[pos] == '.') {
                    read_tok(o, l);
                    if (sv_eq(text + o, l, ".ptr")) is_ptr = true;
                    else if (sv_eq(text + o, l, ".align")) {
                        uint64_t a; if (!parse_u64(a)) return GPUKC_ERR_PARSE;
                        if (!is_ptr && a > 0 && a <= 64u) align = uint32_t(a);
                    } else { uint8_t t = parse_ty(text + o + 1, l - 1); if (t != T_NONE) ty = t; }
                } else break;
            }
            uint32_t no, nl;
            if (!read_tok(no, nl, 0)) return GPUKC_ERR_PARSE;
            uint64_t cnt = 1;
            if (eat_ch('[')) { if (!parse_u64(cnt) || !eat_ch(']')) return GPUKC_ERR_PARSE; }
            if (cnt == 0 || cnt > 4096u) return GPUKC_ERR_OUT_OF_SCRATCH;
            uint32_t sz = ty_bytes(ty) * uint32_t(cnt);
            if (!align) align = ty_bytes(ty);
            off = (off + align - 1u) & ~(align - 1u);
            if (num_params >= GPUKC_MAX_PARAMS || off + sz > 4096u) return GPUKC_ERR_OUT_OF_SCRATCH;
            params[num_params] = {uint16_t(off), uint16_t(sz), uint8_t(sz == 8 ? 1 : 0), 0};
            param_noff[num_params] = no; param_nlen[num_params] = nl;
            num_params++; off += sz;
            eat_ch(',');
        }
        param_bytes = uint16_t(off);
        return GPUKC_OK;
    }

    HD_STAGE GpukcStatus parse_inst(uint16_t cur_bb) {
        if (ninst >= MAX_INSTS) return GPUKC_ERR_OUT_OF_SCRATCH;
        Inst& in = inst[ninst];
        mem_zero(&in, sizeof(in));
        in.pred_vid = 0xFFFFu; in.dst_pred = 0xFFFFu; in.bb = cur_bb;

        if (eat_ch('@')) {
            if (eat_ch('!')) in.pred_inv = 1;
            uint32_t po, pl;
            if (!read_tok(po, pl, 0)) return GPUKC_ERR_PARSE;
            int32_t pv = find_vreg(text + po, pl);
            if (pv < 0) return GPUKC_ERR_PARSE;
            in.pred_vid = uint16_t(pv);
        }

        uint32_t mo, ml;
        if (!read_tok(mo, ml, 2)) return GPUKC_ERR_PARSE;
        const char* ms = text + mo;

        // Split opcode.mod1.mod2... into parts
        uint32_t ps[12], pl[12], np = 0, i = 0;
        while (i < ml && np < 12) {
            uint32_t s = i;
            while (i < ml && ms[i] != '.') i++;
            ps[np] = s; pl[np] = i - s; np++;
            if (i < ml && ms[i] == '.') i++;
        }
        auto part = [&](uint32_t k, const char* lit) -> bool { return k < np && sv_eq(ms + ps[k], pl[k], lit); };

        auto finish_special = [&](GpukcStatus st) -> GpukcStatus {
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
            if (st != GPUKC_OK) err_det = (line << 16) | (fnv1a(ms, ml) & 0xFFFFu);
            else ninst++;
            return st;
        };
        auto need_op = [&](GpukcStatus& st, Opnd& o, bool mem = false, bool comma = true) {
            if (st == GPUKC_OK && comma && !eat_ch(',')) st = GPUKC_ERR_PARSE;
            if (st == GPUKC_OK) st = parse_opnd(o, mem, false);
        };
        auto need_ch = [&](GpukcStatus& st, char c) { if (st == GPUKC_OK && !eat_ch(c)) st = GPUKC_ERR_PARSE; };
        auto is_sh_cta = [&](uint32_t idx) { return part(idx, "shared::cta") || part(idx, "shared"); };
        auto valid_sh_addr = [](const Opnd& o) { return o.kind == OK_REG || o.kind == OK_SHARED; };

        if (part(0, "fence")) {
            if (in.pred_vid != 0xFFFFu) return GPUKC_ERR_UNSUPPORTED_OP;
            if (part(1, "proxy") && part(2, "async") && (np == 3u || (np == 4u && part(3, "shared::cta")))) { in.op = OP_MEMBAR; in.sub = 1u; return finish_special(GPUKC_OK); }
            if (part(1, "mbarrier_init") && part(2, "release") && (part(3, "cluster") || part(3, "cta"))) { in.op = OP_MEMBAR; in.sub = 2u; return finish_special(GPUKC_OK); }
            return GPUKC_ERR_UNSUPPORTED_OP;
        }
        if (part(0, "setmaxnreg")) {
            if (in.pred_vid != 0xFFFFu || np != 5u || !part(2, "sync") || !part(3, "aligned") || !part(4, "u32") || (!part(1, "inc") && !part(1, "dec")))
                return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            in.op = OP_SETMAXNREG; in.sub = part(1, "inc") ? 1u : 0u; has_reg_reconfig = 1;
            GpukcStatus st = parse_opnd(in.src[0], false, false); in.nsrc = 1;
            if (st == GPUKC_OK && (in.src[0].kind != OK_IMM32 || in.src[0].neg || in.src[0].lo < 24u || in.src[0].lo > 248u || (in.src[0].lo & 7u) != 0u))
                st = GPUKC_ERR_UNSUPPORTED_OP;
            return finish_special(st);
        }
        if (part(0, "elect")) {
            if (in.pred_vid != 0xFFFFu || np != 2u || !part(1, "sync") || !eat_ch('_')) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            in.op = OP_ELECT;
            GpukcStatus st = eat_ch('|') ? GPUKC_OK : GPUKC_ERR_PARSE;
            Opnd dp{}; need_op(st, dp, false, false);
            if (st == GPUKC_OK && (dp.kind != OK_REG || vty[dp.id] != T_PRED)) st = GPUKC_ERR_UNSUPPORTED_OP;
            if (st == GPUKC_OK) in.dst_pred = dp.id;
            need_op(st, in.src[0]); in.nsrc = 1;
            if (st == GPUKC_OK && (in.src[0].kind != OK_IMM32 || in.src[0].neg || in.src[0].lo != 0xFFFFFFFFu)) st = GPUKC_ERR_UNSUPPORTED_OP;
            return finish_special(st);
        }
        if (part(0, "mbarrier")) {
            in.op = OP_MBAR; has_tma = 1;
            GpukcStatus st = GPUKC_OK;
            if (np == 4u && part(1, "init") && is_sh_cta(2) && part(3, "b64")) {
                in.sub = 0; mbar_count++;
                need_op(st, in.src[0], true, false); need_op(st, in.src[1]); in.nsrc = 2;
            } else if (part(1, "arrive") && part(2, "expect_tx") &&
                       ((np == 5u && is_sh_cta(3) && part(4, "b64")) ||
                        (np == 7u && (part(3, "relaxed") || part(3, "release")) && part(4, "cta") && is_sh_cta(5) && part(6, "b64")))) {
                in.sub = 1; if (np == 7u && part(3, "release")) in.flags = 1u;
                if (!eat_ch('_')) st = GPUKC_ERR_UNSUPPORTED_OP;
                need_op(st, in.src[0], true); need_op(st, in.src[1]); in.nsrc = 2;
            } else if (part(1, "arrive") &&
                       ((np == 4u && (is_sh_cta(2) || part(2, "shared::cluster")) && part(3, "b64")) ||
                        (np == 6u && (part(2, "relaxed") || part(2, "release")) && (part(3, "cta") || part(3, "cluster")) && (is_sh_cta(4) || part(4, "shared::cluster")) && part(5, "b64")))) {
                bool is_cl = (np == 4u && part(2, "shared::cluster")) || (np == 6u && part(4, "shared::cluster"));
                in.sub = is_cl ? 4u : 2u; if (np == 6u && part(2, "release")) in.flags = 1u;
                if (!eat_ch('_')) st = GPUKC_ERR_UNSUPPORTED_OP;
                need_op(st, in.src[0], true); in.nsrc = 1;
            } else if (np == 5u && part(1, "try_wait") && part(2, "parity") && is_sh_cta(3) && part(4, "b64")) {
                in.sub = 3;
                need_op(st, in.dst, false, false);
                if (st == GPUKC_OK && (in.dst.kind != OK_REG || vty[in.dst.id] != T_PRED)) st = GPUKC_ERR_UNSUPPORTED_OP;
                need_op(st, in.src[0], true); need_op(st, in.src[1]); in.nsrc = 2;
            } else st = GPUKC_ERR_UNSUPPORTED_OP;
            if (st == GPUKC_OK && !valid_sh_addr(in.src[0])) st = GPUKC_ERR_UNSUPPORTED_OP;
            return finish_special(st);
        }
        if (part(0, "mapa")) {
            if (np != 3u || !part(1, "shared::cluster") || !part(2, "u32")) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            in.op = OP_MAPA; in.ty = T_U32; has_tma = 1; in.nsrc = 2;
            GpukcStatus st = GPUKC_OK;
            need_op(st, in.dst, false, false); need_op(st, in.src[0]); need_op(st, in.src[1]);
            return finish_special(st);
        }
        if (part(0, "barrier") && np >= 3u && part(1, "cluster")) {
            if (in.pred_vid != 0xFFFFu) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            in.op = OP_BAR; has_barrier = 1; has_tma = 1;
            if (part(2, "arrive") && ((np == 4u && part(3, "aligned")) || (np == 5u && part(3, "relaxed") && part(4, "aligned")))) {
                in.sub = 2u; in.flags = (np == 4u) ? 1u : 0u; return finish_special(GPUKC_OK);
            }
            if (np == 4u && part(2, "wait") && part(3, "aligned")) { in.sub = 3u; return finish_special(GPUKC_OK); }
            return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
        }
        if (part(0, "stmatrix")) {
            if (in.pred_vid != 0xFFFFu || np != 7u || !part(1, "sync") || !part(2, "aligned") || !part(3, "m8n8") ||
                !part(4, "x4") || !is_sh_cta(5) || !part(6, "b16"))
                return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            in.op = OP_STSM; in.sub = 4; in.ty = T_B32; has_tma = 1; in.nsrc = 1;
            GpukcStatus st = parse_opnd(in.src[0], true, false);
            if (st == GPUKC_OK && !valid_sh_addr(in.src[0])) st = GPUKC_ERR_UNSUPPORTED_OP;
            need_ch(st, ',');
            if (st == GPUKC_OK) st = parse_vec(in.vec, 4u, false);
            return finish_special(st);
        }
        if (part(0, "createpolicy") && part(1, "fractional") && part(np - 1u, "b64") && (np == 4u || np == 5u)) {
            uint32_t base = 0u;
            if (part(2, "L2::evict_unchanged")) base = 0x100u;
            else if (part(2, "L2::evict_first")) base = 0x120u;
            else if (part(2, "L2::evict_last")) base = 0x140u;
            else if (part(2, "L2::evict_normal")) base = 0x160u;
            else return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            if (np == 5u) {
                if (part(3, "L2::evict_first")) base += 0x10u;
                else if (!part(3, "L2::evict_unchanged")) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
            }
            in.op = OP_MOV; in.ty = T_B64; in.nsrc = 1;
            GpukcStatus st = parse_opnd(in.dst, false, false);
            if (st == GPUKC_OK && (in.dst.kind != OK_REG || in.dst.neg || !is_64(vty[in.dst.id]))) st = GPUKC_ERR_UNSUPPORTED_OP;
            uint32_t frac_n = 15u;
            if (st == GPUKC_OK && eat_ch(',')) {
                skip_ws();
                if (pos < tlen && text[pos] == '%') {
                    Opnd tmp{}; st = parse_opnd(tmp, false, false);
                    if (st == GPUKC_OK) st = GPUKC_ERR_UNSUPPORTED_OP;
                } else if (pos + 2u < tlen && text[pos] == '0' && (text[pos + 1] == 'f' || text[pos + 1] == 'F' || text[pos + 1] == 'd' || text[pos + 1] == 'D')) {
                    bool is_d = (text[pos + 1] == 'd' || text[pos + 1] == 'D');
                    uint32_t need_h = is_d ? 16u : 8u; pos += 2u;
                    uint64_t bits = 0; uint32_t cnt = 0;
                    while (pos < tlen && is_id(text[pos])) {
                        char c = text[pos];
                        uint32_t d = (c >= '0' && c <= '9') ? uint32_t(c - '0') : ((c >= 'a' && c <= 'f') ? uint32_t(c - 'a' + 10) : ((c >= 'A' && c <= 'F') ? uint32_t(c - 'A' + 10) : 16u));
                        if (d >= 16u) { cnt = 99u; break; }
                        if (cnt < need_h) bits = (bits << 4) | d;
                        cnt++; pos++;
                    }
                    if (cnt != need_h) st = GPUKC_ERR_PARSE;
                    else if (!is_d) {
                        union { uint32_t u; float f; } uf; uf.u = uint32_t(bits);
                        if (!(uf.f > 0.0f && uf.f <= 1.0f)) st = GPUKC_ERR_PARSE;
                        else { uint32_t q = uint32_t(uf.f * 15.99f); frac_n = q > 15u ? 15u : q; }
                    } else {
                        union { uint64_t u; double d; } ud; ud.u = bits;
                        if (!(ud.d > 0.0 && ud.d <= 1.0)) st = GPUKC_ERR_PARSE;
                        else { uint32_t q = uint32_t(ud.d * 15.99); frac_n = q > 15u ? 15u : q; }
                    }
                } else {
                    if (pos < tlen && text[pos] == '+') pos++;
                    uint64_t sig = 0; int32_t exp10 = 0; uint32_t nsig = 0;
                    bool dot = false, any = false, has_exp = false, extra_nz = false;
                    while (pos < tlen && (is_dig(text[pos]) || text[pos] == '.')) {
                        if (text[pos] == '.') { if (dot) { any = false; break; } dot = true; pos++; continue; }
                        any = true; uint32_t d = uint32_t(text[pos] - '0');
                        if (sig != 0 || d != 0) {
                            if (nsig < 17u) { sig = sig * 10ull + d; nsig++; if (dot) exp10--; }
                            else { if (d != 0) extra_nz = true; if (!dot) exp10++; }
                        } else if (dot) exp10--;
                        pos++;
                    }
                    if (any && pos < tlen && (text[pos] == 'e' || text[pos] == 'E')) {
                        has_exp = true; pos++; bool eneg = false;
                        if (pos < tlen && (text[pos] == '-' || text[pos] == '+')) { eneg = (text[pos] == '-'); pos++; }
                        int32_t ev = 0; bool eany = false;
                        while (pos < tlen && is_dig(text[pos])) { eany = true; if (ev < 10000) ev = ev * 10 + int32_t(text[pos] - '0'); pos++; }
                        if (!eany) any = false;
                        else exp10 += eneg ? -ev : ev;
                    }
                    if (!any || (!dot && !has_exp) || sig == 0) st = GPUKC_ERR_PARSE;
                    else if (exp10 > 20) st = GPUKC_ERR_PARSE;
                    else if (exp10 < -300) frac_n = 0u;
                    else {
                        double v = double(sig);
                        if (exp10 > 0) { for (int32_t k = 0; k < exp10; ++k) v *= 10.0; }
                        else if (exp10 < 0) { for (int32_t k = 0; k < -exp10; ++k) v *= 0.1; }
                        if (!(v > 0.0 && v <= 1.0) || (v == 1.0 && extra_nz)) st = GPUKC_ERR_PARSE;
                        else { uint32_t q = uint32_t(v * 15.99); frac_n = q > 15u ? 15u : q; }
                    }
                }
            }
            in.src[0] = {OK_IMM64, 0, 0, 0u, (base | frac_n) << 20};
            return finish_special(st);
        }
        if (part(0, "cp") && part(1, "async") && part(2, "bulk")) {
            has_tma = 1;
            auto parse_tmap_coords = [&](GpukcStatus& st) {
                need_ch(st, '['); need_op(st, in.src[1], false, false); need_ch(st, ',');
                need_ch(st, '{'); need_op(st, in.src[2], false, false); need_op(st, in.src[3]);
                need_ch(st, '}'); need_ch(st, ']');
            };
            auto valid_pol = [&](const Opnd& o) {
                return (o.kind == OK_REG && !o.neg && is_64(vty[o.id])) || ((o.kind == OK_IMM64 || o.kind == OK_IMM32) && !o.neg);
            };
            if (np == 4u && part(3, "commit_group")) { in.op = OP_TMA_STG; in.sub = 1u; return finish_special(GPUKC_OK); }
            if (np == 5u && part(3, "wait_group") && part(4, "read")) {
                in.op = OP_TMA_STG; in.sub = 2u; in.nsrc = 1;
                GpukcStatus st = parse_opnd(in.src[0], false, false);
                if (st == GPUKC_OK && (in.src[0].kind != OK_IMM32 || in.src[0].neg || in.src[0].lo > 63u)) st = GPUKC_ERR_UNSUPPORTED_OP;
                return finish_special(st);
            }
            bool stg_hint = (np == 10u && part(9, "L2::cache_hint"));
            if ((np == 9u || stg_hint) && part(3, "tensor") && part(4, "2d") && part(5, "global") && is_sh_cta(6) && part(7, "tile") && part(8, "bulk_group")) {
                in.op = OP_TMA_STG; in.sub = 0u; in.flags = stg_hint ? 1u : 0u; in.nsrc = stg_hint ? 5u : 4u;
                GpukcStatus st = GPUKC_OK;
                parse_tmap_coords(st); need_op(st, in.src[0], true);
                if (stg_hint) need_op(st, in.src[4]);
                if (st == GPUKC_OK && (!valid_sh_addr(in.src[0]) || (stg_hint && !valid_pol(in.src[4])))) st = GPUKC_ERR_UNSUPPORTED_OP;
                return finish_special(st);
            }
            if (part(3, "tensor") && part(4, "2d")) {
                bool is_mc = false, has_hint = false;
                uint32_t pi = 9u;
                while (pi < np) {
                    if (!is_mc && part(pi, "multicast::cluster")) { is_mc = true; pi++; }
                    else if (!has_hint && part(pi, "L2::cache_hint")) { has_hint = true; pi++; }
                    else break;
                }
                if (pi != np || !(part(5, "shared::cluster") || part(5, "shared::cta")) ||
                    !part(6, "global") || !part(7, "tile") || !part(8, "mbarrier::complete_tx::bytes"))
                    return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
                in.op = OP_TMA_LDG; in.sub = is_mc ? 1u : 0u; in.flags = has_hint ? 1u : 0u;
                in.nsrc = uint8_t(5u + (is_mc ? 1u : 0u) + (has_hint ? 1u : 0u));
                GpukcStatus st = GPUKC_OK;
                need_op(st, in.src[0], true, false); need_ch(st, ','); parse_tmap_coords(st); need_op(st, in.src[4], true);
                uint32_t si = 5u;
                if (is_mc) need_op(st, in.src[si++]);
                if (has_hint) need_op(st, in.src[si++]);
                if (st == GPUKC_OK && (!valid_sh_addr(in.src[0]) || !valid_sh_addr(in.src[4]) || (has_hint && !valid_pol(in.src[in.nsrc - 1u]))))
                    st = GPUKC_ERR_UNSUPPORTED_OP;
                return finish_special(st);
            }
            return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
        }
        if (part(0, "cvt") && np == 4u && part(1, "rn") && part(2, "bf16x2") && part(3, "f32")) {
            in.op = OP_CVT; in.sub = 1u; in.ty = T_B32; in.src_ty = T_F32; in.nsrc = 2;
            GpukcStatus st = GPUKC_OK;
            need_op(st, in.dst, false, false); need_op(st, in.src[0]); need_op(st, in.src[1]);
            return finish_special(st);
        }
        if (part(0, "wgmma")) {
            if (in.pred_vid != 0xFFFFu) return GPUKC_ERR_UNSUPPORTED_OP;
            in.op = OP_WGMMA; has_wgmma = 1;
            GpukcStatus st = GPUKC_OK;
            auto is_imm = [](const Opnd& o, uint32_t v) { return o.kind == OK_IMM32 && !o.neg && o.lo == v; };
            if (np == 4u && part(1, "fence") && part(2, "sync") && part(3, "aligned")) { in.sub = 0; }
            else if (np == 4u && part(1, "commit_group") && part(2, "sync") && part(3, "aligned")) { in.sub = 1; }
            else if (np == 4u && part(1, "wait_group") && part(2, "sync") && part(3, "aligned")) {
                in.sub = 2; in.nsrc = 1; need_op(st, in.src[0], false, false);
                if (st == GPUKC_OK && (in.src[0].kind != OK_IMM32 || in.src[0].neg || in.src[0].lo > 63u)) st = GPUKC_ERR_UNSUPPORTED_OP;
            } else if (np == 8u && part(1, "mma_async") && part(2, "sync") && part(3, "aligned") && part(5, "f32")) {
                uint32_t nacc = 0;
                if (part(6, "bf16") && part(7, "bf16")) {
                    if (part(4, "m64n64k16")) { in.sub = 3; nacc = 32; }
                    else if (part(4, "m64n128k16")) { in.sub = 5; nacc = 64; }
                    else if (part(4, "m64n256k16")) { in.sub = 6; nacc = 128; }
                    else if (part(4, "m64n192k16")) { in.sub = 7; nacc = 96; }
                } else {
                    int ea = part(6, "e4m3") ? 0 : (part(6, "e5m2") ? 1 : -1);
                    int eb = part(7, "e4m3") ? 0 : (part(7, "e5m2") ? 1 : -1);
                    if (ea >= 0 && eb >= 0) {
                        if (part(4, "m64n64k32"))       nacc = 32;
                        else if (part(4, "m64n128k32")) nacc = 64;
                        else if (part(4, "m64n192k32")) nacc = 96;
                        else if (part(4, "m64n256k32")) nacc = 128;
                        if (nacc) in.sub = uint8_t((ea == 0 && eb == 0) ? 4u : (8u + ea + eb * 2));
                    }
                }
                if (!nacc) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
                uint16_t dv[128];
                if (!eat_ch('{')) return finish_special(GPUKC_ERR_PARSE);
                for (uint32_t k = 0; k < nacc; ++k) {
                    Opnd o{}; need_op(st, o, false, k > 0);
                    if (st != GPUKC_OK || o.kind != OK_REG || o.neg) return finish_special(GPUKC_ERR_PARSE);
                    if (vty[o.id] != T_F32) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
                    for (uint32_t m = 0; m < k; ++m) if (dv[m] == o.id) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
                    dv[k] = o.id;
                }
                if (!eat_ch('}')) return finish_special(GPUKC_ERR_PARSE);
                uint32_t g = nwg_grp;
                for (uint32_t gi = 0; gi < nwg_grp; ++gi) {
                    bool eq = (wg_grp_cnt[gi] == nacc), ov = false;
                    for (uint32_t k = 0; k < wg_grp_cnt[gi]; ++k) {
                        if (eq && wg_grp[gi][k] != dv[k]) eq = false;
                        for (uint32_t m = 0; m < nacc; ++m) if (wg_grp[gi][k] == dv[m]) ov = true;
                    }
                    if (eq) { g = gi; break; }
                    if (ov) return finish_special(GPUKC_ERR_UNSUPPORTED_OP);
                }
                if (g == nwg_grp) {
                    if (nwg_grp >= 4u) return finish_special(GPUKC_ERR_OUT_OF_SCRATCH);
                    wg_grp_cnt[nwg_grp] = uint8_t(nacc);
                    for (uint32_t k = 0; k < nacc; ++k) wg_grp[nwg_grp][k] = dv[k];
                    nwg_grp++;
                }
                in.flags = uint16_t(g); in.nsrc = 2;
                Opnd sc_a{}, sc_b{}, ta{}, tb{};
                need_op(st, in.src[0]); need_op(st, in.src[1]);
                if (st == GPUKC_OK && (in.src[0].kind != OK_REG || in.src[0].neg || !is_64(vty[in.src[0].id]) ||
                                       in.src[1].kind != OK_REG || in.src[1].neg || !is_64(vty[in.src[1].id])))
                    st = GPUKC_ERR_UNSUPPORTED_OP;
                need_op(st, in.src[2]);
                if (st == GPUKC_OK && !(is_imm(in.src[2], 0u) || is_imm(in.src[2], 1u))) st = GPUKC_ERR_UNSUPPORTED_OP;
                need_op(st, sc_a); need_op(st, sc_b);
                if (st == GPUKC_OK && (!is_imm(sc_a, 1u) || !is_imm(sc_b, 1u))) st = GPUKC_ERR_UNSUPPORTED_OP;
                if (in.sub != 4u && in.sub < 8u) {
                    need_op(st, ta); need_op(st, tb);
                    if (st == GPUKC_OK && (!is_imm(ta, 0u) || !is_imm(tb, 0u))) st = GPUKC_ERR_UNSUPPORTED_OP;
                }
            } else st = GPUKC_ERR_UNSUPPORTED_OP;
            return finish_special(st);
        }

        // Classify opcode & modifiers (strict table-driven whitelist)
        uint8_t space = 0, vwidth = 1, types[2] = {T_NONE, T_NONE}, nty = 0;
        uint8_t cmp_cc = 0, cmp_bool = 0, mul_m = MUL_LO, rnd_m = RND_RN, at_op = AT_ADD, sh_m = SHFL_IDX;
        bool has_sat = false, is_setp = part(0, "setp"), has_at = false, has_rnd = false, has_approx = false;
        bool has_cmp = false, has_sh = false, has_mul_m = false, bad_mod = false;
        static constexpr const char* AT_NM[8]  = {"add","and","or","xor","min","max","exch","cas"};
        static constexpr const char* SH_NM[4]  = {"idx","bfly","down","up"};
        static constexpr const char* CMP_NM[14]= {"eq","ne","lt","le","gt","ge","equ","neu","ltu","leu","gtu","geu","num","nan"};
        static constexpr const char* RND_A[4]  = {"rn","rz","rm","rp"};
        static constexpr const char* RND_B[4]  = {"rni","rzi","rmi","rpi"};
        static constexpr const char* IGN_NM[21]= {"ftz","to","sync","uni","nc","ca","cg","cs","lu","cv","wb","wt",
                                                  "volatile","weak","relaxed","acquire","release","cta","gl","gpu","sys"};
        for (uint32_t k = 1; k < np; ++k) {
            const char* p = ms + ps[k]; uint32_t l = pl[k];
            uint8_t t = parse_ty(p, l);
            if (t != T_NONE) { if (nty < 2) types[nty++] = t; else bad_mod = true; continue; }
            if (sv_eq(p, l, "global")) { space = 1; continue; }
            if (sv_eq(p, l, "shared")) { space = 2; continue; }
            if (sv_eq(p, l, "param"))  { space = 3; continue; }
            if (sv_eq(p, l, "v2"))     { vwidth = 2; continue; }
            if (sv_eq(p, l, "v4"))     { vwidth = 4; continue; }
            if (sv_eq(p, l, "sat"))    { has_sat = true; continue; }
            if (sv_eq(p, l, "approx")) { has_approx = true; continue; }
            if (sv_eq(p, l, "wide"))   { mul_m = MUL_WIDE; has_mul_m = true; continue; }
            if (!is_setp && (sv_eq(p, l, "lo") || sv_eq(p, l, "hi"))) { mul_m = p[0] == 'h' ? MUL_HI : MUL_LO; has_mul_m = true; continue; }
            if (is_setp && sv_eq(p, l, "lo")) { cmp_cc = CMP_LT; has_cmp = true; continue; }
            if (is_setp && sv_eq(p, l, "hi")) { cmp_cc = CMP_GT; has_cmp = true; continue; }
            if (sv_eq(p, l, "ls")) { cmp_cc = CMP_LE; has_cmp = true; continue; }
            if (sv_eq(p, l, "hs")) { cmp_cc = CMP_GE; has_cmp = true; continue; }
            bool hit = false;
            for (uint32_t j = 0; j < 4u && !hit; ++j) if (sv_eq(p, l, RND_A[j]) || sv_eq(p, l, RND_B[j])) { rnd_m = uint8_t(j); has_rnd = hit = true; }
            for (uint32_t j = 0; j < 4u && !hit; ++j) if (sv_eq(p, l, SH_NM[j]))  { sh_m = uint8_t(j); has_sh = hit = true; }
            for (uint32_t j = 0; j < 8u && !hit; ++j) if (sv_eq(p, l, AT_NM[j]))  { at_op = uint8_t(j); has_at = hit = true; if (j >= 1 && j <= 3) cmp_bool = uint8_t(j); }
            for (uint32_t j = 0; j < 14u && !hit; ++j) if (sv_eq(p, l, CMP_NM[j])) { cmp_cc = uint8_t(j); has_cmp = hit = true; }
            for (uint32_t j = 0; j < 21u && !hit; ++j) if (sv_eq(p, l, IGN_NM[j])) hit = true;
            if (!hit && (part(0, "bar") || part(0, "barrier")) && k == 1u && sv_eq(p, l, "arrive")) hit = true;
            if (!hit) bad_mod = true;
        }
        in.ty = types[0];
        in.src_ty = (nty >= 2) ? types[1] : types[0];
        in.flags = (has_sat ? 1u : 0u) | (uint16_t(rnd_m) << 1) | (has_rnd ? 8u : 0u) | (has_approx ? 16u : 0u);

        static constexpr struct { const char* nm; uint8_t op, min_s; } OPS[37] = {
            {"mov",OP_MOV,1},{"add",OP_ADD,2},{"sub",OP_SUB,2},{"mul",OP_MUL,2},{"mad",OP_MAD,3},{"fma",OP_FMA,3},
            {"div",OP_DIV,2},{"rem",OP_REM,2},{"and",OP_AND,2},{"or",OP_OR,2},{"xor",OP_XOR,2},{"not",OP_NOT,1},
            {"shl",OP_SHL,2},{"shr",OP_SHR,2},{"min",OP_MIN,2},{"max",OP_MAX,2},{"abs",OP_ABS,1},{"neg",OP_NEG,1},
            {"rcp",OP_RCP,1},{"sqrt",OP_SQRT,1},{"rsqrt",OP_RSQRT,1},{"sin",OP_SIN,1},{"cos",OP_COS,1},{"ex2",OP_EX2,1},
            {"lg2",OP_LG2,1},{"popc",OP_POPC,1},{"brev",OP_BREV,1},{"clz",OP_CLZ,1},{"bfi",OP_BFI,4},{"bfe",OP_BFE,3},
            {"cvt",OP_CVT,1},{"setp",OP_SETP,2},{"selp",OP_SELP,3},{"bra",OP_BRA,1},{"membar",OP_MEMBAR,0},{"shfl",OP_SHFL,3},{"ret",OP_RET,0}
        };
        uint8_t min_s = 1u;
        if      (part(0, "cvta"))   in.op = (space == 2) ? OP_CVTA_SHARED : OP_CVTA_GLOBAL;
        else if (part(0, "ld"))     in.op = (space == 3) ? OP_LD_PARAM : (space == 2 ? OP_LD_SHARED : (space == 1 ? OP_LD_GLOBAL : OP_NOP));
        else if (part(0, "st"))     in.op = (space == 2) ? OP_ST_SHARED : (space == 1 ? OP_ST_GLOBAL : OP_NOP);
        else if (part(0, "atom") || part(0, "red")) in.op = (space == 2) ? OP_ATOM_SHARED : OP_ATOM_GLOBAL;
        else if (part(0, "bar") || part(0, "barrier")) {
            if (np != 2u || !(part(1, "sync") || part(1, "arrive"))) bad_mod = true;
            in.op = OP_BAR; in.sub = (part(1, "arrive") ? 1u : 0u); has_barrier = 1;
            if (num_barriers < 1u) num_barriers = 1u;
        }
        else if (part(0, "exit"))   in.op = OP_RET;
        else {
            for (uint32_t j = 0; j < 37u; ++j) if (part(0, OPS[j].nm)) { in.op = OPS[j].op; min_s = OPS[j].min_s; break; }
            if (in.op == OP_MUL || in.op == OP_MAD) in.sub = mul_m;
            else if (in.op == OP_SETP) { in.sub = cmp_cc; in.src_ty = cmp_bool; if (cmp_bool) min_s = 3u; }
            else if (in.op == OP_SHFL) in.sub = sh_m;
        }
        if (in.op == OP_NOP || bad_mod) { err_det = (line << 16) | (fnv1a(ms, ml) & 0xFFFFu); return GPUKC_ERR_UNSUPPORTED_OP; }

        GpukcStatus st = GPUKC_OK;
        bool is_red = part(0, "red");
        if (in.op == OP_RET || in.op == OP_MEMBAR) {
        } else if (in.op == OP_BAR) {
            if (!peek_ch(';')) { need_op(st, in.src[0], false, false); in.nsrc = 1; }
            if (st == GPUKC_OK && eat_ch(',')) { need_op(st, in.src[1], false, false); in.nsrc = 2; }
            if (st == GPUKC_OK) {
                if ((in.sub == 1u && in.nsrc != 2u) ||
                    (in.nsrc >= 1 && (in.src[0].kind != OK_IMM32 || in.src[0].neg || in.src[0].lo > 15u)) ||
                    (in.nsrc == 2 && (in.src[1].kind != OK_IMM32 || in.src[1].neg || (in.src[1].lo & 31u) != 0 || in.src[1].lo == 0 || in.src[1].lo > 1024u)))
                    st = GPUKC_ERR_UNSUPPORTED_OP;
                else if (in.nsrc >= 1 && in.src[0].lo + 1u > num_barriers) num_barriers = in.src[0].lo + 1u;
            }
        } else if (in.op == OP_BRA) {
            st = parse_opnd(in.src[0], false, true); in.nsrc = 1;
        } else if (in.op == OP_LD_PARAM || in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) {
            if (in.op == OP_LD_PARAM && vwidth > 1) return GPUKC_ERR_UNSUPPORTED_OP;
            in.sub = vwidth; in.nsrc = 1;
            st = (vwidth > 1) ? parse_vec(in.vec, vwidth, true) : parse_opnd(in.dst, false, false);
            need_op(st, in.src[0], true);
            if (st == GPUKC_OK && in.op == OP_LD_PARAM && in.src[0].kind != OK_PARAM) st = GPUKC_ERR_UNSUPPORTED_OP;
        } else if (in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) {
            in.sub = vwidth; in.nsrc = (vwidth > 1) ? 1u : 2u;
            need_op(st, in.src[0], true, false); need_ch(st, ',');
            if (st == GPUKC_OK) st = (vwidth > 1) ? parse_vec(in.vec, vwidth, false) : parse_opnd(in.src[1], false, false);
        } else if (in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED) {
            if (!has_at) return GPUKC_ERR_UNSUPPORTED_OP;
            in.sub = at_op; in.nsrc = (at_op == AT_CAS) ? 3u : 2u;
            if (!is_red) { need_op(st, in.dst, false, false); need_ch(st, ','); }
            need_op(st, in.src[0], true, false); need_op(st, in.src[1]);
            if (at_op == AT_CAS) need_op(st, in.src[2]);
        } else {
            need_op(st, in.dst, false, false);
            if (st == GPUKC_OK && eat_ch('|')) {
                Opnd dp; st = parse_opnd(dp, false, false);
                if (st == GPUKC_OK && dp.kind == OK_REG) in.dst_pred = dp.id;
            }
            while (st == GPUKC_OK && eat_ch(',')) {
                if (in.nsrc >= 4) return GPUKC_ERR_PARSE;
                st = parse_opnd(in.src[in.nsrc++], false, false);
            }
            if (st == GPUKC_OK && in.nsrc < min_s) st = GPUKC_ERR_PARSE;
        }
        need_ch(st, ';');
        // Reject unsupported (op, type, modifier) combinations explicitly (zero silent miscompiles)
        if (st == GPUKC_OK) {
            bool sub32 = (in.ty >= T_U8 && in.ty <= T_F16), src_sub32 = (in.src_ty >= T_U8 && in.src_ty <= T_B16);
            bool mem_or_mov = (in.op == OP_LD_GLOBAL || in.op == OP_ST_GLOBAL || in.op == OP_LD_SHARED || in.op == OP_ST_SHARED || in.op == OP_LD_PARAM || in.op == OP_MOV || in.op == OP_CVT);
            bool bad_wide = ((in.op == OP_MUL || in.op == OP_MAD) && in.sub == MUL_WIDE &&
                             (is_f(in.ty) || is_64(in.ty) || in.dst.kind != OK_REG || !is_64(vty[in.dst.id])));
            if (in.ty == T_F16 || in.src_ty == T_F16 || bad_wide ||
                (has_cmp != (in.op == OP_SETP)) || (has_sh != (in.op == OP_SHFL)) ||
                (has_mul_m && ((in.op != OP_MUL && in.op != OP_MAD) || is_f(in.ty))) ||
                (has_at && in.op != OP_ATOM_GLOBAL && in.op != OP_ATOM_SHARED && !(in.op == OP_SETP && cmp_bool)) ||
                (vwidth > 1 && in.op != OP_LD_GLOBAL && in.op != OP_ST_GLOBAL && in.op != OP_LD_SHARED && in.op != OP_ST_SHARED) ||
                ((in.flags & 1u) && !(in.op == OP_CVT && in.ty == T_F32)) ||
                (has_rnd && rnd_m != RND_RN && in.op != OP_CVT) ||
                (in.op == OP_SETP && in.dst_pred != 0xFFFFu) || (in.op == OP_MAD && in.sub == MUL_HI) ||
                (sub32 && !mem_or_mov) ||
                (in.op == OP_CVT && ((has_rnd && ((!is_f(in.ty) && is_f(in.src_ty) && rnd_m != RND_RZ) || (is_f(in.ty) && !is_f(in.src_ty) && rnd_m != RND_RN))) ||
                                     (is_64(in.ty) && is_f(in.src_ty)) || (is_f(in.ty) && is_64(in.src_ty)) ||
                                     ((sub32 || src_sub32) && (is_f(in.ty) || is_f(in.src_ty))))))
                st = GPUKC_ERR_UNSUPPORTED_OP;
        }
        if (st != GPUKC_OK) { err_det = (line << 16) | uint32_t(in.op); return st; }
        ninst++;
        return GPUKC_OK;
    }

    HD_STAGE GpukcStatus parse(const uint8_t* bytes, uint32_t size, uint32_t tgt = GPUKC_TARGET_RDNA3, uint32_t tflags = 0) {
        text = reinterpret_cast<const char*>(bytes); tlen = size; pos = 0; line = 1; err_det = 0;
        mem_zero(entry_name, sizeof(entry_name));
        num_params = nshared = ngrp = has_backedge = has_barrier = uses_tid = nwg_grp = has_wgmma = has_tma = has_reg_reconfig = is_reqntid = 0;
        target_arch = uint8_t(tgt); tune_flags = tflags;
        param_bytes = nvreg = nlabel = nbb = ninst = rpo_n = max_ntid_x = max_ntid_y = max_ntid_z = mbar_count = 0;
        for (uint32_t g = 0; g < 4u; ++g) wg_grp_cnt[g] = 0;
        shared_bytes = num_barriers = max_reg = 0;

        bool found_entry = false;
        while (pos < tlen) {
            skip_ws(); if (pos >= tlen) break;
            uint32_t o, l;
            if (!read_tok(o, l)) { err_det = line << 16; return GPUKC_ERR_PARSE; }
            if (sv_eq(text + o, l, ".visible") || sv_eq(text + o, l, ".extern") || sv_eq(text + o, l, ".weak")) continue;
            if (sv_eq(text + o, l, ".version") || sv_eq(text + o, l, ".target") || sv_eq(text + o, l, ".address_size") || sv_eq(text + o, l, ".file") || sv_eq(text + o, l, ".loc")) { skip_line(); continue; }
            if (sv_eq(text + o, l, ".shared")) { GpukcStatus st = parse_shared_decl(); if (st != GPUKC_OK) return st; continue; }
            if (sv_eq(text + o, l, ".entry")) {
                uint32_t eo, el;
                if (!read_tok(eo, el, 0) || el >= 64u) { err_det = line << 16; return GPUKC_ERR_PARSE; }
                for (uint32_t i = 0; i < el; ++i) entry_name[i] = text[eo + i];
                entry_name[el] = 0;
                GpukcStatus st = parse_entry_params();
                if (st != GPUKC_OK) { err_det = line << 16; return st; }
                // Parse optional .maxntid/.reqntid/.minnctapersm directives before '{'
                while (!peek_ch('{') && pos < tlen) {
                    if (text[pos] == ';') { pos++; break; }
                    if (text[pos] == '.') {
                        uint32_t doff, dlen; read_tok(doff, dlen);
                        if (sv_eq(text + doff, dlen, ".maxntid") || sv_eq(text + doff, dlen, ".reqntid")) {
                            bool req = sv_eq(text + doff, dlen, ".reqntid");
                            uint64_t x = 1, y = 1, z = 1;
                            if (parse_u64(x)) {
                                if (eat_ch(',')) { parse_u64(y); if (eat_ch(',')) parse_u64(z); }
                                uint64_t tot = x * y * z;
                                if (x >= 1u && y >= 1u && z >= 1u && tot >= 1u && tot <= 1024u) {
                                    max_ntid_x = uint16_t(x); max_ntid_y = uint16_t(y); max_ntid_z = uint16_t(z);
                                    is_reqntid = req ? 1u : 0u;
                                }
                            }
                        }
                    } else pos++;
                }
                if (!eat_ch('{')) { err_det = line << 16; return GPUKC_ERR_PARSE; }
                found_entry = true;
                break;
            }
            skip_stmt();
        }
        if (!found_entry) { err_det = line << 16; return GPUKC_ERR_PARSE; }

        // Parse entry body
        nbb = 1; bb_start[0] = 0; bb_end[0] = 0;
        int depth = 1;
        bool need_new_bb = false;
        while (pos < tlen && depth > 0) {
            skip_ws(); if (pos >= tlen) break;
            if (text[pos] == '}') { pos++; depth--; continue; }
            if (text[pos] == '{') { pos++; depth++; continue; }
            if (text[pos] == ';') { pos++; continue; }

            // Directives inside body (.reg, .shared, .pragma, .loc, ...)
            if (text[pos] == '.') {
                uint32_t o, l; read_tok(o, l);
                if (sv_eq(text + o, l, ".reg")) { GpukcStatus st = parse_reg_decl(); if (st != GPUKC_OK) { err_det = line << 16; return st; } }
                else if (sv_eq(text + o, l, ".shared")) { GpukcStatus st = parse_shared_decl(); if (st != GPUKC_OK) { err_det = line << 16; return st; } }
                else if (sv_eq(text + o, l, ".loc") || sv_eq(text + o, l, ".file")) skip_line();
                else skip_stmt();
                continue;
            }

            // Peek ahead for label `name:`
            uint32_t save_p = pos, save_l = line, lo = 0, ll = 0;
            if (text[pos] != '@' && read_tok(lo, ll) && eat_ch(':') && (pos >= tlen || text[pos] != ':')) {
                int32_t li = find_or_add_label(lo, ll);
                if (li < 0) return GPUKC_ERR_OUT_OF_SCRATCH;
                if (ninst > bb_start[nbb - 1] || need_new_bb) {
                    if (!need_new_bb) bb_end[nbb - 1] = ninst;
                    if (nbb >= MAX_BBS) return GPUKC_ERR_OUT_OF_SCRATCH;
                    bb_start[nbb] = ninst; bb_end[nbb] = ninst; nbb++;
                    need_new_bb = false;
                }
                lbl_bb[li] = uint16_t(nbb - 1);
                continue;
            }
            pos = save_p; line = save_l;

            if (need_new_bb) {
                if (nbb >= MAX_BBS) return GPUKC_ERR_OUT_OF_SCRATCH;
                bb_start[nbb] = ninst; bb_end[nbb] = ninst; nbb++;
                need_new_bb = false;
            }
            GpukcStatus st = parse_inst(uint16_t(nbb - 1));
            if (st != GPUKC_OK) return st;
            uint8_t op = inst[ninst - 1].op;
            if (op == OP_BRA || op == OP_RET) { bb_end[nbb - 1] = ninst; need_new_bb = true; }
        }
        if (depth != 0) { err_det = line << 16; return GPUKC_ERR_PARSE; }
        if (!need_new_bb) bb_end[nbb - 1] = ninst;
        if (ninst > 0 && inst[ninst - 1].op == OP_BRA && inst[ninst - 1].pred_vid != 0xFFFFu) {
            if (nbb >= MAX_BBS || ninst >= MAX_INSTS) return GPUKC_ERR_OUT_OF_SCRATCH;
            bb_start[nbb] = ninst;
            Inst& r = inst[ninst]; mem_zero(&r, sizeof(r));
            r.op = OP_RET; r.pred_vid = 0xFFFFu; r.dst_pred = 0xFFFFu; r.bb = nbb;
            bb_end[nbb] = ++ninst; nbb++;
        }

        // Resolve branch targets & verify labels
        for (uint32_t i = 0; i < ninst; ++i) {
            if (inst[i].op == OP_BRA) {
                uint16_t li = inst[i].src[0].id;
                if (li >= nlabel || lbl_bb[li] == 0xFFFFu) { err_det = (i << 16) | 0xEEu; return GPUKC_ERR_PARSE; }
                inst[i].src[0].id = lbl_bb[li];
            }
        }
        if (target_arch == GPUKC_TARGET_SM90 && has_tma) {
            // Hopper reserves SMEM [0..0x3ff] (.nv.reservedSmem.offset0); declare it in static .nv.shared just like ptxas.
            for (uint32_t k = 0; k < nshared; ++k) if (shared[k].size > 0) shared[k].off += 1024u;
            shared_bytes += 1024u;
        }
        for (uint32_t k = 0; k < nshared; ++k) if (shared[k].size == 0) {
            uint32_t ea = shared[k].align > 16u ? shared[k].align : 16u;
            uint32_t off = (shared_bytes + ea - 1u) & ~(ea - 1u);
            shared[k].off = off;
            if (off > shared_bytes) shared_bytes = off;
        }
        compute_cfg();
        opt_ir();
        return GPUKC_OK;
    }

    HD_STAGE void compute_cfg() {
        for (uint32_t i = 0; i < 4; ++i) bb_barrier[i] = 0;
        for (uint32_t b = 0; b < nbb; ++b) {
            for (uint32_t w = 0; w < 4; ++w) succ[b][w] = 0;
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i)
                if (inst[i].op == OP_BAR) bs_set(bb_barrier, b);
            if (bb_start[b] == bb_end[b]) {
                if (b + 1u < nbb) bs_set(succ[b], b + 1u);
                continue;
            }
            const Inst& t = inst[bb_end[b] - 1];
            if (t.op == OP_BRA) {
                bs_set(succ[b], t.src[0].id);
                if (t.pred_vid != 0xFFFFu && b + 1u < nbb) bs_set(succ[b], b + 1u);
            } else if (t.op == OP_RET) {
                if (t.pred_vid != 0xFFFFu && b + 1u < nbb) bs_set(succ[b], b + 1u);
            } else if (b + 1u < nbb) {
                bs_set(succ[b], b + 1u);
            }
        }
        uint64_t vis[4] = {};
        uint32_t sp = 0, pon = 0;
        bs_set(vis, 0); dfs_stk[sp] = 0; for (uint32_t w = 0; w < 4; ++w) dfs_it[sp][w] = succ[0][w]; sp++;
        while (sp) {
            uint32_t nxt = bs_pop_first(dfs_it[sp - 1]);
            if (nxt != 0xFFFFFFFFu) {
                if (!bs_get(vis, nxt)) {
                    bs_set(vis, nxt); dfs_stk[sp] = uint16_t(nxt);
                    for (uint32_t w = 0; w < 4; ++w) dfs_it[sp][w] = succ[nxt][w];
                    sp++;
                }
            } else {
                dfs_po[pon++] = dfs_stk[--sp];
            }
        }
        rpo_n = uint16_t(pon);
        for (uint32_t i = 0; i < nbb; ++i) rpos[i] = 0xFFFFu;
        for (uint32_t i = 0; i < pon; ++i) { rpo[i] = dfs_po[pon - 1 - i]; rpos[rpo[i]] = uint16_t(i); }
        has_backedge = 0;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm))
                if (rpos[v] <= ri) has_backedge = 1;
        }
    }

    HD_FAST static uint8_t inst_lat(const Inst& in) {
        switch (in.op) {
            case OP_LD_GLOBAL: return 24;
            case OP_LD_SHARED: return 16;
            case OP_LD_PARAM:  return 12;
            case OP_RSQRT: case OP_SQRT: case OP_RCP: case OP_SIN: case OP_COS:
            case OP_EX2: case OP_LG2: case OP_DIV: case OP_REM: return 12;
            case OP_SETP: return 8;
            case OP_FMA: case OP_MAD: case OP_MUL: case OP_ADD: case OP_SUB: case OP_CVT: return 4;
            default: return 2;
        }
    }
    HD_FAST static uint8_t inst_rw(const Inst& in, uint16_t rd[10], uint16_t wr[5], uint8_t& nrd, uint8_t& nwr) {
        nrd = nwr = 0;
        if (in.pred_vid != 0xFFFFu) rd[nrd++] = in.pred_vid;
        for (uint32_t s = 0; s < in.nsrc; ++s) if (in.src[s].kind == OK_REG) rd[nrd++] = in.src[s].id;
        if ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED || in.op == OP_STSM) && in.sub > 1)
            for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) rd[nrd++] = in.vec[k];
        if (in.dst.kind == OK_REG) wr[nwr++] = in.dst.id;
        if (in.dst_pred != 0xFFFFu) wr[nwr++] = in.dst_pred;
        if ((in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) && in.sub > 1)
            for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) wr[nwr++] = in.vec[k];
        if (in.pred_vid != 0xFFFFu)
            for (uint8_t k = 0; k < nwr; ++k) rd[nrd++] = wr[k]; // predicated def preserves prior value
        if (in.op == OP_LD_GLOBAL) return 1;
        if (in.op == OP_ST_GLOBAL) return 2;
        if (in.op == OP_LD_SHARED) return 3;
        if (in.op == OP_ST_SHARED || in.op == OP_STSM) return 4;
        return 0;
    }

    HD_STAGE void compact_bb(uint32_t b, const uint16_t* alias = nullptr) {
        uint32_t di = bb_start[b];
        for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
            Inst& in = inst[i];
            if (in.op == OP_NOP) continue;
            if (alias) {
                if (in.pred_vid != 0xFFFFu) in.pred_vid = alias[in.pred_vid];
                for (uint32_t s = 0; s < in.nsrc; ++s) if (in.src[s].kind == OK_REG) in.src[s].id = alias[in.src[s].id];
                if ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED || in.op == OP_STSM) && in.sub > 1)
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) in.vec[k] = alias[in.vec[k]];
            }
            if (di != i) inst[di] = in;
            di++;
        }
        bb_end[b] = uint16_t(di);
    }

    HD_STAGE void sched_region(uint32_t rs, uint32_t re, uint16_t term_pred) {
        uint32_t n = re - rs;
        uint32_t smode = tune_flags & 3u;
        if (n < 3u || n > 128u || smode == 3u) return;
        bool is_sass = (target_arch >= GPUKC_TARGET_SM75);
        auto& adj = s_adj; auto& raw_e = s_raw; auto& indeg = s_indeg; auto& h = s_h; auto& est = s_est;
        auto& rem_use = s_rem; auto& lat = s_lat; auto& is_ld = s_isld; auto& order = s_ord;
        uint32_t tp_idx = 0xFFFFFFFFu, wg_wait = 0xFFFFFFFFu;
        if (has_wgmma)
            for (uint32_t i = 0; i < n; ++i)
                if (inst[rs + i].op == OP_WGMMA && inst[rs + i].sub == 2u) wg_wait = i;
        bool wg_post = (wg_wait != 0xFFFFFFFFu && n - 1u - wg_wait >= 4u);
        for (uint32_t i = 0; i < n; ++i) {
            adj[i][0] = adj[i][1] = raw_e[i][0] = raw_e[i][1] = 0; indeg[i] = est[i] = rem_use[i] = 0;
            const Inst& in = inst[rs + i];
            lat[i] = (in.op == OP_WGMMA) ? 1u : inst_lat(in);
            is_ld[i] = (in.op == OP_LD_GLOBAL) ? uint8_t(0x80u | in.sub) : ((in.op == OP_LD_SHARED) ? uint8_t(in.sub) : 0u);
            if (term_pred != 0xFFFFu && in.dst.kind == OK_REG && in.dst.id == term_pred) tp_idx = i;
            uint16_t lboost = (smode == 1u && is_ld[i]) ? 12u : 0u;
            uint16_t pboost = (smode != 2u && in.op == OP_LD_PARAM) ? 24u : 0u;
            uint16_t wboost = (in.op == OP_WGMMA && in.sub != 2u) ? (wg_post ? 64u : 10u) : 0u;
            h[i] = uint16_t(lat[i] + lboost + pboost + wboost);
        }
        auto add_edge = [&](uint32_t a, uint32_t b, bool raw_ld) {
            uint64_t bit = 1ull << (b & 63u);
            if (!(adj[a][b >> 6] & bit)) { adj[a][b >> 6] |= bit; indeg[b]++; }
            if (raw_ld && !(raw_e[a][b >> 6] & bit)) { raw_e[a][b >> 6] |= bit; rem_use[a]++; }
        };
        auto touches_wg = [&](const Inst& in, uint16_t* rd, uint8_t nrd, uint16_t* wr, uint8_t nwr) -> bool {
            if (!has_wgmma) return false;
            if (in.op == OP_WGMMA || in.op == OP_LD_SHARED || in.op == OP_ST_SHARED || in.op == OP_STSM) return true;
            for (uint8_t a = 0; a < nrd; ++a) if (in_wg(rd[a])) return true;
            for (uint8_t a = 0; a < nwr; ++a) if (in_wg(wr[a])) return true;
            return false;
        };
        uint16_t rdi[10], wri[5], rdj[10], wrj[5];
        uint8_t nrdi, nwri, nrdj, nwrj;
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t mi = inst_rw(inst[rs + i], rdi, wri, nrdi, nwri);
            bool wgi = has_wgmma && touches_wg(inst[rs + i], rdi, nrdi, wri, nwri);
            for (uint32_t j = i + 1u; j < n; ++j) {
                uint8_t mj = inst_rw(inst[rs + j], rdj, wrj, nrdj, nwrj);
                bool raw = false, dep = false;
                if (wgi && (inst[rs + i].op == OP_WGMMA || inst[rs + j].op == OP_WGMMA) &&
                    touches_wg(inst[rs + j], rdj, nrdj, wrj, nwrj)) {
                    const Inst &wi = inst[rs + i], &wj = inst[rs + j];
                    if (!(wi.op == OP_WGMMA && wj.op == OP_WGMMA && wi.sub >= 3u && wj.sub >= 3u && wi.flags != wj.flags))
                        dep = true;
                }
                for (uint8_t a = 0; a < nwri && !raw; ++a)
                    for (uint8_t b = 0; b < nrdj; ++b) if (wri[a] == rdj[b]) { raw = true; break; }
                if (!raw && !dep) {
                    for (uint8_t a = 0; a < nrdi && !dep; ++a)
                        for (uint8_t b = 0; b < nwrj; ++b) if (rdi[a] == wrj[b]) { dep = true; break; }
                    for (uint8_t a = 0; a < nwri && !dep; ++a)
                        for (uint8_t b = 0; b < nwrj; ++b) if (wri[a] == wrj[b]) { dep = true; break; }
                    if (!dep && mi && mj) {
                        if ((mi == 2 && (mj == 1 || mj == 2)) || (mj == 2 && mi == 1) ||
                            (mi == 4 && (mj == 3 || mj == 4)) || (mj == 4 && mi == 3)) dep = true;
                    }
                }
                if (raw || dep) add_edge(i, j, raw && is_ld[i]);
            }
        }
        if (wg_post)
            for (uint32_t j = wg_wait + 1u; j < n; ++j) add_edge(wg_wait, j, false);
        else if (wg_wait == n - 1u)
            for (uint32_t k = 0; k < wg_wait; ++k) add_edge(k, wg_wait, false);
        // On SASS, hoist term_pred above non-clobbering ops to hide ISETP->BRA latency; on RDNA, pin at end for v_cmpx
        if (tp_idx != 0xFFFFFFFFu) {
            if (!is_sass) {
                h[tp_idx] = 0u;
            } else {
                uint64_t reach[2] = {0, 0};
                reach[tp_idx >> 6] |= (1ull << (tp_idx & 63u));
                for (uint32_t i = tp_idx; i < n; ++i)
                    if (reach[i >> 6] & (1ull << (i & 63u))) { reach[0] |= adj[i][0]; reach[1] |= adj[i][1]; }
                bool can_hoist = (inst[rs + tp_idx].op == OP_SETP && inst[rs + tp_idx].pred_vid == 0xFFFFu);
                for (uint32_t k = 0; k < n && can_hoist; ++k)
                    if (k != tp_idx && (reach[k >> 6] & (1ull << (k & 63u))) && inst_clobbers_pred(inst[rs + k], true))
                        can_hoist = false;
                if (can_hoist) {
                    for (uint32_t k = 0; k < n; ++k)
                        if (k != tp_idx && inst_clobbers_pred(inst[rs + k], true)) add_edge(k, tp_idx, false);
                    h[tp_idx] = 18u;
                } else h[tp_idx] = 0u;
            }
        }
        // Backward critical-path height
        for (int32_t i = int32_t(n) - 1; i >= 0; --i) {
            uint16_t best = h[i];
            for (uint32_t w = 0; w < 2u; ++w) {
                uint64_t m = adj[i][w];
                while (m) {
                    uint32_t j = (w << 6) | ctz64(m); m &= m - 1;
                    uint16_t cand = uint16_t(h[j] + lat[i]);
                    if (cand > best) best = cand;
                }
            }
            h[i] = best;
        }
        // Forward list scheduling with live-load and register-pressure throttle
        static constexpr uint16_t S_LIM_R[4] = {10, 6, 12, 16}, G_LIM_R[4] = {12, 8, 12, 20};
        static constexpr uint16_t S_LIM_S[4] = {6, 10, 12, 16}, G_LIM_S[4] = {16, 8, 12, 24};
        uint32_t ilvl = (tune_flags >> 2) & 3u;
        uint16_t lim_s = is_sass ? S_LIM_S[ilvl] : S_LIM_R[ilvl];
        uint16_t lim_g = is_sass ? G_LIM_S[ilvl] : G_LIM_R[ilvl];
        bool rp_on = is_sass && !has_wgmma && smode != 2u;
        auto& v_rem = o_dcnt; auto& v_flg = o_a16; // bit0: defd_in_reg, bit1: currently_live
        int32_t cur_live = 0;
        if (rp_on) {
            for (uint32_t v = 0; v < nvreg; ++v) { v_rem[v] = 0; v_flg[v] = 0; }
            for (uint32_t i = 0; i < n; ++i) {
                inst_rw(inst[rs + i], rdi, wri, nrdi, nwri);
                for (uint8_t a = 0; a < nrdi; ++a) {
                    uint16_t v = rdi[a];
                    if (v < nvreg && !param_cb[v] && vty[v] != T_PRED) {
                        if (!v_rem[v] && !(v_flg[v] & 1u)) { cur_live += is_64(vty[v]) ? 2 : 1; v_flg[v] |= 2u; }
                        v_rem[v]++;
                    }
                }
                for (uint8_t a = 0; a < nwri; ++a) {
                    uint16_t v = wri[a];
                    if (v < nvreg && !param_cb[v] && vty[v] != T_PRED) v_flg[v] |= 1u;
                }
            }
        }
        auto net_reg = [&](uint32_t i) -> int32_t {
            inst_rw(inst[rs + i], rdi, wri, nrdi, nwri);
            int32_t d = 0;
            for (uint8_t a = 0; a < nwri; ++a) {
                uint16_t v = wri[a];
                if (v < nvreg && !param_cb[v] && vty[v] != T_PRED && !(v_flg[v] & 2u)) d += is_64(vty[v]) ? 2 : 1;
            }
            for (uint8_t a = 0; a < nrdi; ++a) {
                uint16_t v = rdi[a];
                if (v >= nvreg || param_cb[v] || vty[v] == T_PRED) continue;
                bool dup = false;
                for (uint8_t b = 0; b < a; ++b) if (rdi[b] == v) { dup = true; break; }
                if (dup) continue;
                uint16_t uc = 0; for (uint8_t b = a; b < nrdi; ++b) if (rdi[b] == v) uc++;
                bool also_wr = false; for (uint8_t b = 0; b < nwri; ++b) if (wri[b] == v) { also_wr = true; break; }
                if (v_rem[v] == uc && !also_wr) d -= is_64(vty[v]) ? 2 : 1;
            }
            return d;
        };
        uint8_t last_wg_g = 0xFFu;
        uint64_t rdy[2] = {0, 0};
        for (uint32_t i = 0; i < n; ++i) if (!indeg[i]) rdy[i >> 6] |= (1ull << (i & 63u));
        uint16_t cur = 0, inflight_g = 0, inflight_s = 0, prev_setp_d = 0xFFFFu;
        for (uint32_t step = 0; step < n; ++step) {
            uint32_t pick = 0xFFFFFFFFu;
            if (prev_setp_d != 0xFFFFu) {
                for (uint32_t w = 0; w < 2u && pick == 0xFFFFFFFFu; ++w) {
                    uint64_t m = rdy[w];
                    while (m) {
                        uint32_t i = (w << 6) | ctz64(m); m &= m - 1;
                        const Inst& ci = inst[rs + i];
                        if (ci.op == OP_SETP && ci.src_ty != 0 && ci.nsrc >= 3u && ci.src[2].kind == OK_REG && ci.src[2].id == prev_setp_d) { pick = i; break; }
                    }
                }
            }
            bool thr_s = (inflight_s >= lim_s), thr_g = (inflight_g >= lim_g), thr_rp = (rp_on && cur_live >= 24);
            auto try_pick = [&](bool only_ready_now, bool skip_thr, bool skip_grow) -> uint32_t {
                uint32_t bp = 0xFFFFFFFFu;
                for (uint32_t w = 0; w < 2u; ++w) {
                    uint64_t m = rdy[w];
                    while (m) {
                        uint32_t i = (w << 6) | ctz64(m); m &= m - 1;
                        if (skip_thr && is_ld[i] && ((!(is_ld[i] & 0x80u) && thr_s) || ((is_ld[i] & 0x80u) && thr_g))) continue;
                        if (skip_grow && !is_ld[i] && net_reg(i) > 0) continue;
                        if (only_ready_now && est[i] > cur) continue;
                        bool better = (bp == 0xFFFFFFFFu);
                        if (!better) {
                            bool wg_both = has_wgmma && last_wg_g != 0xFFu &&
                                           inst[rs + i].op == OP_WGMMA && inst[rs + i].sub >= 3u &&
                                           inst[rs + bp].op == OP_WGMMA && inst[rs + bp].sub >= 3u;
                            if (wg_both && (inst[rs + i].flags != last_wg_g) != (inst[rs + bp].flags != last_wg_g))
                                better = (inst[rs + i].flags != last_wg_g);
                            else
                                better = (!only_ready_now && est[i] < est[bp]) ||
                                         ((only_ready_now || est[i] == est[bp]) && (h[i] > h[bp] || (h[i] == h[bp] && i < bp)));
                        }
                        if (better) bp = i;
                    }
                }
                return bp;
            };
            if (pick == 0xFFFFFFFFu && thr_rp) pick = try_pick(true, thr_s || thr_g, true);
            if (pick == 0xFFFFFFFFu && thr_rp && cur_live < 30) pick = try_pick(true, thr_s || thr_g, false);
            if (pick == 0xFFFFFFFFu && thr_rp) pick = try_pick(false, thr_s || thr_g, true);
            if (pick == 0xFFFFFFFFu && (thr_s || thr_g)) pick = try_pick(true, true, false);
            if (pick == 0xFFFFFFFFu && (thr_s || thr_g)) pick = try_pick(false, true, false);
            if (pick == 0xFFFFFFFFu) pick = try_pick(true, false, false);
            if (pick == 0xFFFFFFFFu) pick = try_pick(false, false, false);
            if (rp_on) {
                cur_live += net_reg(pick);
                inst_rw(inst[rs + pick], rdi, wri, nrdi, nwri);
                for (uint8_t a = 0; a < nrdi; ++a) {
                    uint16_t v = rdi[a];
                    if (v < nvreg && !param_cb[v] && vty[v] != T_PRED && v_rem[v]) {
                        if (--v_rem[v] == 0u) v_flg[v] &= uint8_t(~2u);
                    }
                }
                for (uint8_t a = 0; a < nwri; ++a) {
                    uint16_t v = wri[a];
                    if (v < nvreg && !param_cb[v] && vty[v] != T_PRED) v_flg[v] |= 2u;
                }
            }
            if (est[pick] > cur) cur = est[pick];
            rdy[pick >> 6] &= ~(1ull << (pick & 63u));
            order[step] = uint8_t(pick);
            const Inst& pi = inst[rs + pick];
            if (pi.op == OP_WGMMA && pi.sub >= 3u) last_wg_g = uint8_t(pi.flags);
            prev_setp_d = (pi.op == OP_SETP && pi.pred_vid == 0xFFFFu && pi.dst.kind == OK_REG) ? pi.dst.id : 0xFFFFu;
            if (is_ld[pick] && rem_use[pick]) {
                uint16_t cnt = uint16_t(is_ld[pick] & 0x7Fu);
                if (is_ld[pick] & 0x80u) inflight_g = uint16_t(inflight_g + cnt);
                else inflight_s = uint16_t(inflight_s + cnt);
            }
            for (uint32_t p = 0; p < step; ++p) {
                uint32_t u = order[p];
                if (is_ld[u] && rem_use[u] && (raw_e[u][pick >> 6] & (1ull << (pick & 63u)))) {
                    if (--rem_use[u] == 0) {
                        uint16_t cnt = uint16_t(is_ld[u] & 0x7Fu);
                        if (is_ld[u] & 0x80u) inflight_g = uint16_t(inflight_g - cnt);
                        else inflight_s = uint16_t(inflight_s - cnt);
                    }
                }
            }
            for (uint32_t w = 0; w < 2u; ++w) {
                uint64_t m = adj[pick][w];
                while (m) {
                    uint32_t j = (w << 6) | ctz64(m); m &= m - 1;
                    uint16_t ne = uint16_t(cur + lat[pick]);
                    if (ne > est[j]) est[j] = ne;
                    if (--indeg[j] == 0) rdy[j >> 6] |= (1ull << (j & 63u));
                }
            }
            cur++;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (order[i] == i || order[i] == 0xFFu) continue;
            Inst saved = inst[rs + i];
            uint32_t cur_i = i;
            for (;;) {
                uint32_t nxt = order[cur_i]; order[cur_i] = 0xFFu;
                if (nxt == i) { inst[rs + cur_i] = saved; break; }
                inst[rs + cur_i] = inst[rs + nxt]; cur_i = nxt;
            }
        }
    }

    HD_STAGE void splice_bb(uint32_t k_bb, uint32_t ins_pos, int32_t delta) {
        if (!delta) return;
        if (delta > 0) {
            for (int32_t i = int32_t(ninst) - 1; i >= int32_t(ins_pos); --i) inst[i + delta] = inst[i];
        } else {
            for (uint32_t i = ins_pos; i < ninst; ++i) inst[i + delta] = inst[i];
        }
        ninst = uint16_t(int32_t(ninst) + delta);
        bb_end[k_bb] = uint16_t(int32_t(bb_end[k_bb]) + delta);
        for (uint32_t k = k_bb + 1u; k < nbb; ++k) {
            bb_start[k] = uint16_t(int32_t(bb_start[k]) + delta);
            bb_end[k]   = uint16_t(int32_t(bb_end[k]) + delta);
        }
    }

    HD_STAGE void count_use_def() {
        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
        for (uint32_t v = 0; v < nvreg; ++v) use_cnt[v] = def_cnt[v] = 0;
        for (uint32_t r2 = 0; r2 < rpo_n; ++r2) {
            uint32_t bb = rpo[r2];
            for (uint32_t i = bb_start[bb]; i < bb_end[bb]; ++i) {
                inst_rw(inst[i], rd, wr, nrd, nwr);
                for (uint8_t k = 0; k < nrd; ++k) if (rd[k] < nvreg) use_cnt[rd[k]]++;
                for (uint8_t k = 0; k < nwr; ++k) if (wr[k] < nvreg) def_cnt[wr[k]]++;
                if (inst[i].op == OP_WGMMA && inst[i].sub >= 3u) {
                    uint32_t g = inst[i].flags;
                    for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) { uint16_t v = wg_grp[g][k]; use_cnt[v]++; def_cnt[v]++; }
                }
            }
        }
    }

    HD_STAGE void mark_reach(const uint64_t seed[4], uint64_t out[4]) const {
        for (uint32_t w = 0; w < 4u; ++w) out[w] = seed[w];
        bool chg = true;
        while (chg) {
            chg = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                if (bs_get(out, b)) continue;
                uint64_t ov = (succ[b][0] & out[0]) | (succ[b][1] & out[1]) | (succ[b][2] & out[2]) | (succ[b][3] & out[3]);
                if (ov) { bs_set(out, b); chg = true; }
            }
        }
    }

    HD_STAGE bool compute_liveness() {
        uint32_t nw = (nvreg + 63u) >> 6;
        for (uint32_t v = 0; v < nvreg; ++v) use_cnt[v] = def_cnt[v] = 0;
        for (uint32_t b = 0; b < nbb; ++b)
            for (uint32_t w = 0; w < nw; ++w) bb_use[b][w] = bb_def[b][w] = live_in[b][w] = live_out[b][w] = 0;
        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri]; uint64_t *u = bb_use[b], *d = bb_def[b];
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                inst_rw(inst[i], rd, wr, nrd, nwr);
                for (uint8_t k = 0; k < nrd; ++k) { uint16_t v = rd[k]; if (v < nvreg) { use_cnt[v]++; if (!bs_get(d, v)) bs_set(u, v); } }
                for (uint8_t k = 0; k < nwr; ++k) { uint16_t v = wr[k]; if (v < nvreg) { def_cnt[v]++; bs_set(d, v); } }
                if (inst[i].op == OP_WGMMA && inst[i].sub >= 3u) {
                    uint32_t g = inst[i].flags;
                    for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) {
                        uint16_t v = wg_grp[g][k]; use_cnt[v]++; def_cnt[v]++;
                        if (!bs_get(d, v)) bs_set(u, v);
                        bs_set(d, v);
                    }
                }
            }
        }
        bool chg = true;
        for (uint32_t it = 0; chg && it <= rpo_n; ++it) {
            chg = false;
            for (int32_t ri = int32_t(rpo_n) - 1; ri >= 0; --ri) {
                uint32_t b = rpo[ri];
                uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
                for (uint32_t s = bs_pop_first(sm); s != 0xFFFFFFFFu; s = bs_pop_first(sm))
                    for (uint32_t w = 0; w < nw; ++w) {
                        uint64_t nv = live_out[b][w] | live_in[s][w];
                        if (nv != live_out[b][w]) { live_out[b][w] = nv; chg = true; }
                    }
                for (uint32_t w = 0; w < nw; ++w) {
                    uint64_t nv = bb_use[b][w] | (live_out[b][w] & ~bb_def[b][w]);
                    if (nv != live_in[b][w]) { live_in[b][w] = nv; chg = true; }
                }
            }
        }
        return !chg;
    }

    HD_STAGE bool match_counted_loop(uint32_t b, uint32_t max_len, uint32_t& sl_m, uint16_t& pvid, uint32_t& setp_i, uint32_t& add_i, uint16_t& iv) {
        uint32_t sl_l = 0, bs = bb_start[b], be = bb_end[b];
        if (!is_simple_loop_at(b, sl_l, sl_m) || sl_l != b || be <= bs + 3u || be - bs > max_len) return false;
        const Inst& term = inst[be - 1u];
        if (term.op != OP_BRA || term.pred_vid == 0xFFFFu || term.pred_inv || term.src[0].id != b) return false;
        pvid = term.pred_vid;
        count_use_def();
        if (def_cnt[pvid] != 1u || use_cnt[pvid] != 1u) return false;
        setp_i = add_i = 0xFFFFFFFFu;
        for (uint32_t i = bs; i + 1u < be; ++i) {
            const Inst& in = inst[i];
            if (in.op == OP_SETP && in.pred_vid == 0xFFFFu && in.src_ty == 0 && !is_f(in.ty) && !is_64(in.ty) &&
                in.dst.kind == OK_REG && in.dst.id == pvid && in.src[0].kind == OK_REG && !in.src[0].neg) { setp_i = i; break; }
        }
        if (setp_i == 0xFFFFFFFFu) return false;
        iv = inst[setp_i].src[0].id;
        for (uint32_t i = bs; i < setp_i; ++i) {
            const Inst& in = inst[i];
            if (in.op == OP_ADD && in.pred_vid == 0xFFFFu && !is_f(in.ty) && !is_64(in.ty) &&
                in.dst.kind == OK_REG && in.dst.id == iv && in.src[0].kind == OK_REG && in.src[0].id == iv && !in.src[0].neg &&
                in.src[1].kind == OK_IMM32 && !in.src[1].neg && in.src[1].lo != 0u) { add_i = i; break; }
        }
        return add_i != 0xFFFFFFFFu;
    }

    HD_STAGE void opt_pipeline_loops(uint32_t U, bool ping_pong = false) {
        U = unroll_override(U);
        if (U < 2u || (U & 1u)) return;
        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri], sl_m = 0, setp_i = 0, iv_add_i = 0;
            uint16_t pvid = 0, iv = 0;
            if (!match_counted_loop(b, 48u, sl_m, pvid, setp_i, iv_add_i, iv)) continue;
            uint32_t bs = bb_start[b], be = bb_end[b];
            const Inst &term = inst[be - 1u], &sp = inst[setp_i];
            if ((sp.sub != CMP_NE && sp.sub != CMP_LT) || sp.src[1].kind != OK_IMM32 || sp.src[1].neg ||
                inst[iv_add_i].src[1].lo != 1u || use_cnt[iv] != 2u) continue;
            uint32_t trip_n = sp.src[1].lo;
            if ((is_sgn(sp.ty) && int32_t(trip_n) <= 0) || trip_n < U || (trip_n % U) != 0) continue;

            // Require unique external predecessor pb (whose only succ is b, not ending in @p ret, initializing iv=0)
            uint32_t pb = 0xFFFFFFFFu, npb = 0, pb_ns = 0;
            for (uint32_t x = 0; x < nbb; ++x) if (x != b && bs_get(succ[x], b)) { pb = x; npb++; }
            if (npb != 1u) continue;
            for (uint32_t x = 0; x < nbb; ++x) if (bs_get(succ[pb], x)) pb_ns++;
            if (pb_ns != 1u || (bb_end[pb] > bb_start[pb] && inst[bb_end[pb] - 1u].op == OP_RET)) continue;
            bool iv_zero = false;
            for (int32_t i = int32_t(bb_end[pb]) - 1; i >= int32_t(bb_start[pb]); --i) {
                const Inst& in = inst[i];
                inst_rw(in, rd, wr, nrd, nwr);
                bool wiv = false; for (uint8_t k = 0; k < nwr; ++k) if (wr[k] == iv) wiv = true;
                if (wiv) { iv_zero = (in.op == OP_MOV && in.pred_vid == 0xFFFFu && in.src[0].kind == OK_IMM32 && !in.src[0].neg && in.src[0].lo == 0); break; }
            }
            if (!iv_zero) continue;

            // Classify instructions in b: shared loads, ptr += stride, pure ALU
            uint32_t ld_idx[4], ptr_idx[4], comp_idx[40], n_ld = 0, n_ptr = 0, n_comp = 0;
            uint16_t ptr_v[4]; uint32_t ptr_stride[4]; uint8_t ptr_used[4] = {};
            bool ok = true;
            for (uint32_t i = bs; i + 1u < be && ok; ++i) {
                if (i == setp_i || i == iv_add_i) continue;
                const Inst& in = inst[i];
                if (in.pred_vid != 0xFFFFu || in.dst_pred != 0xFFFFu) { ok = false; break; }
                if (in.op == OP_LD_SHARED && (in.sub == 4u || in.sub == 1u) && ty_bytes(in.ty) == 4u &&
                    in.src[0].kind == OK_REG && !in.src[0].neg && n_ld < 4u) {
                    ld_idx[n_ld++] = i;
                } else if (in.op == OP_ADD && !is_f(in.ty) && !is_64(in.ty) && in.dst.kind == OK_REG &&
                           in.src[0].kind == OK_REG && in.src[0].id == in.dst.id && !in.src[0].neg &&
                           in.src[1].kind == OK_IMM32 && !in.src[1].neg && int32_t(in.src[1].lo) > 0 && in.src[1].lo <= 0xFFFFu && n_ptr < 4u) {
                    for (uint32_t p = 0; p < n_ptr; ++p) if (ptr_v[p] == in.dst.id) ok = false;
                    ptr_v[n_ptr] = in.dst.id; ptr_stride[n_ptr] = in.src[1].lo; ptr_idx[n_ptr++] = i;
                } else if (is_pure_alu_op(in.op) && in.dst.kind == OK_REG && n_comp < 40u) {
                    comp_idx[n_comp++] = i;
                } else ok = false;
            }
            if (!ok || !n_ld || !n_ptr || !n_comp) continue;

            uint16_t v0[16]; uint32_t v0_ld[16], nv0 = 0; uint8_t ld_pi[4];
            for (uint32_t k = 0; k < n_ld && ok; ++k) {
                const Inst& li = inst[ld_idx[k]];
                uint32_t pi = 0xFFFFFFFFu;
                for (uint32_t p = 0; p < n_ptr; ++p) if (ptr_v[p] == li.src[0].id) { pi = p; break; }
                if (pi == 0xFFFFFFFFu || ld_idx[k] >= ptr_idx[pi] ||
                    uint64_t(li.src[0].lo) + uint64_t(U - 1u) * ptr_stride[pi] > 0xFFFFu) { ok = false; break; }
                ld_pi[k] = uint8_t(pi); ptr_used[pi] = 1;
                uint32_t nw_l = (li.sub == 4u) ? 4u : 1u;
                for (uint32_t c = 0; c < nw_l; ++c) {
                    uint16_t vv = (li.sub == 4u) ? li.vec[c] : (li.dst.kind == OK_REG ? li.dst.id : 0xFFFFu);
                    if (vv >= nvreg || def_cnt[vv] != 1u || nv0 >= 16u) { ok = false; break; }
                    v0[nv0] = vv; v0_ld[nv0++] = ld_idx[k];
                }
            }
            if (!ok) continue;

            // Every V0 use must follow its load inside b; every ptr_v must only feed loads & its own update; compute cannot overwrite iv/pvid/ptr_v/v0
            for (uint32_t m = 0; m < nv0 && ok; ++m) {
                uint32_t in_u = 0;
                for (uint32_t i = bs; i + 1u < be; ++i) {
                    inst_rw(inst[i], rd, wr, nrd, nwr);
                    for (uint8_t j = 0; j < nrd; ++j) if (rd[j] == v0[m]) { in_u++; if (i <= v0_ld[m]) ok = false; }
                }
                if (in_u != use_cnt[v0[m]]) ok = false;
            }
            for (uint32_t p = 0; p < n_ptr && ok; ++p) {
                if (!ptr_used[p]) { ok = false; break; }
                uint32_t in_u = 0;
                for (uint32_t i = bs; i + 1u < be; ++i) {
                    inst_rw(inst[i], rd, wr, nrd, nwr);
                    for (uint8_t j = 0; j < nrd; ++j) if (rd[j] == ptr_v[p]) {
                        in_u++;
                        bool ok_u = (i == ptr_idx[p]);
                        for (uint32_t k = 0; k < n_ld; ++k) if (i == ld_idx[k]) ok_u = true;
                        if (!ok_u) ok = false;
                    }
                    for (uint8_t j = 0; j < nwr; ++j) if (wr[j] == ptr_v[p] && i != ptr_idx[p]) ok = false;
                }
                if (in_u != use_cnt[ptr_v[p]]) ok = false;
            }
            for (uint32_t ci = 0; ci < n_comp && ok; ++ci) {
                inst_rw(inst[comp_idx[ci]], rd, wr, nrd, nwr);
                for (uint8_t j = 0; j < nwr; ++j) {
                    if (wr[j] == iv || wr[j] == pvid) ok = false;
                    for (uint32_t p = 0; p < n_ptr; ++p) if (wr[j] == ptr_v[p]) ok = false;
                    for (uint32_t m = 0; m < nv0; ++m) if (wr[j] == v0[m]) ok = false;
                }
            }
            if (!ok) continue;

            Inst lds[4], ptrs[4], comps[40], iv_add = inst[iv_add_i], iv_setp = inst[setp_i], br_in = term;
            for (uint32_t k = 0; k < n_ld; ++k) lds[k] = inst[ld_idx[k]];
            for (uint32_t p = 0; p < n_ptr; ++p) ptrs[p] = inst[ptr_idx[p]];
            for (uint32_t c = 0; c < n_comp; ++c) comps[c] = inst[comp_idx[c]];
            int32_t delta_b = int32_t(U * (n_ld + n_comp) + n_ptr + 3u) - int32_t(be - bs);
            if (int32_t(ninst) + delta_b > int32_t(MAX_INSTS)) continue;

            bool pp = ping_pong && nv0 > 0u && nv0 <= 16u && nvreg + nv0 <= MAX_VREGS;
            uint16_t v1[16] = {};
            if (pp) for (uint32_t m = 0; m < nv0; ++m) v1[m] = alloc_vreg(vty[v0[m]]);
            auto remap_v = [&](Inst& x, bool odd) {
                if (!pp || !odd) return;
                auto rep = [&](uint16_t& id) { for (uint32_t m = 0; m < nv0; ++m) if (v0[m] == id) { id = v1[m]; break; } };
                if (x.dst.kind == OK_REG) rep(x.dst.id);
                if ((x.op == OP_LD_SHARED || x.op == OP_LD_GLOBAL) && x.sub > 1u) for (uint32_t k = 0; k < x.sub; ++k) rep(x.vec[k]);
                for (uint32_t a = 0; a < x.nsrc; ++a) if (x.src[a].kind == OK_REG) rep(x.src[a].id);
            };
            auto emit_lds = [&](uint32_t s, uint32_t& wi) {
                for (uint32_t k = 0; k < n_ld; ++k) { Inst x = lds[k]; x.src[0].lo += s * ptr_stride[ld_pi[k]]; remap_v(x, (s & 1u) != 0); inst[wi++] = x; }
            };
            uint32_t w = bb_start[b];
            splice_bb(b, bb_end[b], delta_b);
            iv_add.src[1].lo = U;
            if (pp) emit_lds(0u, w);
            for (uint32_t s = 0; s < U; ++s) {
                if (!pp) emit_lds(s, w); else if (s + 1u < U) emit_lds(s + 1u, w);
                if (s + 1u == U) {
                    for (uint32_t p = 0; p < n_ptr; ++p) { Inst x = ptrs[p]; x.src[1].lo = U * ptr_stride[p]; inst[w++] = x; }
                    inst[w++] = iv_add; inst[w++] = iv_setp;
                }
                for (uint32_t c = 0; c < n_comp; ++c) { Inst x = comps[c]; remap_v(x, (s & 1u) != 0); inst[w++] = x; }
            }
            inst[w++] = br_in;
        }
    }

    // Sound pure-ALU / strided-global counted self-loop unroller with exact 1x remainder tail (exact for all 2^32 inputs)
    HD_STAGE void opt_unroll_alu_loops(uint32_t U) {
        U = unroll_override(U);
        if (U < 2u || U > 8u) return;
        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
        uint32_t orig_nbb = nbb;
        for (;;) {
            bool chg = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri], sl_m = 0, setp_i = 0, add_i = 0;
                uint16_t pvid = 0, iv = 0;
                if (b >= orig_nbb || !match_counted_loop(b, 56u, sl_m, pvid, setp_i, add_i, iv)) continue;
                uint32_t bs = bb_start[b], be = bb_end[b];
                const Inst &term = inst[be - 1u], &sp = inst[setp_i];
                uint32_t step_u = inst[add_i].src[1].lo, neg_step = 0u - step_u;
                bool pat1 = (sp.sub == CMP_NE && sp.src[1].kind == OK_IMM32 && !sp.src[1].neg && sp.src[1].lo == 0u &&
                             int32_t(step_u) < 0 && neg_step <= 64u && (neg_step & (neg_step - 1u)) == 0u);
                bool pat2 = (sp.sub == CMP_LT && !sp.src[1].neg && (sp.src[1].kind == OK_IMM32 || sp.src[1].kind == OK_REG) &&
                             (step_u == 1u || (!is_sgn(sp.ty) && step_u >= 1u && step_u <= 64u)));
                if (!pat1 && !pat2) continue;

                uint32_t u_eff = U;
                uint32_t u_ld = (unroll_override(2u) == 4u) ? 4u : 2u;
                Inst body[56], ptr_adds[2];
                uint16_t ptr_v[2] = {}; uint32_t ptr_stride[2] = {}, ptr_idx[2] = {}, n_ptr = 0, n_ld = 0;
                uint32_t nbody = 0; bool ok = true;
                uint16_t bnd_r = (pat2 && sp.src[1].kind == OK_REG) ? sp.src[1].id : 0xFFFFu;
                if (bnd_r == iv) continue;
                // Detect optional strided read-only global load pointers (SASS only, 2x or 4x unroll)
                if (target_arch >= GPUKC_TARGET_SM75 && !has_wgmma && pat2 && !is_sgn(sp.ty)) {
                    for (uint32_t i = bs; i + 1u < be; ++i) {
                        const Inst& in = inst[i];
                        if (in.pred_vid == 0xFFFFu && in.op == OP_ADD && is_64(in.ty) && !is_f(in.ty) &&
                            in.dst.kind == OK_REG && in.src[0].kind == OK_REG && in.src[0].id == in.dst.id && !in.src[0].neg &&
                            in.src[1].kind == OK_IMM32 && !in.src[1].neg && in.src[1].lo > 0u && in.src[1].lo <= 0x10000u && n_ptr < 2u) {
                            ptr_v[n_ptr] = in.dst.id; ptr_stride[n_ptr] = in.src[1].lo; ptr_idx[n_ptr] = i; ptr_adds[n_ptr] = in; n_ptr++;
                        }
                    }
                }
                for (uint32_t i = bs; i + 1u < be && ok; ++i) {
                    if (i == add_i || i == setp_i) continue;
                    bool is_pa = false;
                    for (uint32_t p = 0; p < n_ptr; ++p) if (i == ptr_idx[p]) is_pa = true;
                    if (is_pa) continue;
                    const Inst& in = inst[i];
                    if (in.pred_vid != 0xFFFFu || in.dst_pred != 0xFFFFu || nbody >= 56u) { ok = false; break; }
                    if (in.op == OP_LD_GLOBAL && in.sub == 1u && ty_bytes(in.ty) == 4u && n_ptr > 0u &&
                        in.src[0].kind == OK_REG && !in.src[0].neg && in.dst.kind == OK_REG) {
                        uint32_t pi = 0xFFFFFFFFu;
                        for (uint32_t p = 0; p < n_ptr; ++p) if (ptr_v[p] == in.src[0].id) { pi = p; break; }
                        if (pi == 0xFFFFFFFFu || i >= ptr_idx[pi] || int32_t(in.src[0].lo) < 0 ||
                            uint64_t(in.src[0].lo) + uint64_t(u_ld - 1u) * ptr_stride[pi] > 0x7FFFFFu || n_ld >= 8u) { ok = false; break; }
                        n_ld++;
                    } else if (!is_pure_alu_op(in.op)) { ok = false; break; }
                    inst_rw(in, rd, wr, nrd, nwr);
                    for (uint8_t k = 0; k < nrd; ++k) {
                        if (rd[k] == iv || rd[k] == pvid) ok = false;
                        if (in.op != OP_LD_GLOBAL) for (uint32_t p = 0; p < n_ptr; ++p) if (rd[k] == ptr_v[p]) ok = false;
                    }
                    for (uint8_t k = 0; k < nwr; ++k) {
                        if (wr[k] == iv || wr[k] == pvid || wr[k] == bnd_r) ok = false;
                        for (uint32_t p = 0; p < n_ptr; ++p) if (wr[k] == ptr_v[p]) ok = false;
                    }
                    body[nbody++] = in;
                }
                if (n_ld > 0u) {
                    u_eff = u_ld;
                    for (uint32_t p = 0; p < n_ptr && ok; ++p) {
                        uint32_t u_in = 0;
                        for (uint32_t j = 0; j < nbody; ++j) if (body[j].op == OP_LD_GLOBAL && body[j].src[0].id == ptr_v[p]) u_in++;
                        if (u_in == 0u) ok = false;
                    }
                } else if (n_ptr > 0u || be - bs > 24u || (pat2 && step_u != 1u)) ok = false;
                if (!ok || !nbody) continue;

                uint32_t need_inst = (u_eff + 1u) * (nbody + n_ptr) + 22u;
                if (ninst + need_inst > MAX_INSTS || nbb + 7u > MAX_BBS || nvreg + 5u > MAX_VREGS) continue;

                Inst iv_add = inst[add_i], sp_orig = sp, br_orig = term;
                uint16_t tv = alloc_vreg(T_U32);
                uint16_t p1 = alloc_vreg(T_PRED), p2 = alloc_vreg(T_PRED), p3 = alloc_vreg(T_PRED), p4 = alloc_vreg(T_PRED);

                auto add_bb = [&]() -> uint16_t { uint16_t id = nbb++; bb_start[id] = bb_end[id] = ninst; return id; };
                auto emit_i = [&](uint16_t bb_id, const Inst& x) { Inst c = x; c.bb = bb_id; inst[ninst++] = c; bb_end[bb_id] = ninst; };
                auto mk_op = [](uint8_t op, uint8_t ty, uint8_t sub, uint16_t d, uint16_t pv, Opnd s0, Opnd s1 = {}) -> Inst {
                    Inst x{}; x.op = op; x.ty = ty; x.sub = sub; x.pred_vid = pv; x.dst_pred = 0xFFFFu;
                    if (d != 0xFFFFu) x.dst = {OK_REG, 0, d, 0, 0};
                    x.src[0] = s0; x.src[1] = s1; x.nsrc = (s1.kind != OK_NONE) ? 2u : 1u; return x;
                };
                auto mk_bra = [&](uint16_t tgt, uint16_t pv = 0xFFFFu) { return mk_op(OP_BRA, 0, 0, 0xFFFFu, pv, {OK_LABEL, 0, tgt, 0, 0}); };
                auto imm32 = [](uint32_t v) -> Opnd { return {OK_IMM32, 0, 0, v, 0}; };

                // Identify loop-local single-def 32-bit temps in body[] so each unrolled copy gets independent live ranges
                uint16_t loc_v[24]; uint32_t nloc = 0;
                for (uint32_t j = 0; j < nbody; ++j) {
                    if (body[j].dst.kind != OK_REG || (n_ld > 0u && body[j].op != OP_LD_GLOBAL)) continue;
                    uint16_t dv = body[j].dst.id;
                    if (dv >= nvreg || is_64(vty[dv]) || def_cnt[dv] != 1u || in_wg(dv)) continue;
                    uint32_t in_u = 0; bool pre_use = false;
                    for (uint32_t k = 0; k < nbody; ++k) {
                        inst_rw(body[k], rd, wr, nrd, nwr);
                        for (uint8_t m = 0; m < nrd; ++m) if (rd[m] == dv) { in_u++; if (k <= j) pre_use = true; }
                    }
                    if (!pre_use && in_u == use_cnt[dv] && nloc < 24u) loc_v[nloc++] = dv;
                }
                bool pp2 = (n_ld > 0u && u_eff > 2u);
                bool do_ren = (nloc > 0u && nvreg + nloc * (pp2 ? 2u : u_eff) <= MAX_VREGS);
                uint16_t rbank[2][24] = {};
                if (do_ren && pp2) for (uint32_t bk = 0; bk < 2u; ++bk) for (uint32_t m = 0; m < nloc; ++m) rbank[bk][m] = alloc_vreg(vty[loc_v[m]]);
                auto emit_unroll_body = [&](uint16_t bb_id) {
                    for (uint32_t u = 0; u < u_eff; ++u) {
                        uint16_t rmap[24] = {};
                        if (do_ren) for (uint32_t m = 0; m < nloc; ++m) rmap[m] = pp2 ? rbank[u & 1u][m] : alloc_vreg(vty[loc_v[m]]);
                        for (uint32_t j = 0; j < nbody; ++j) {
                            Inst x = body[j];
                            if (n_ld > 0u && x.op == OP_LD_GLOBAL)
                                for (uint32_t p = 0; p < n_ptr; ++p) if (x.src[0].id == ptr_v[p]) { x.src[0].lo += u * ptr_stride[p]; break; }
                            if (do_ren) {
                                auto rep = [&](uint16_t& id) { for (uint32_t m = 0; m < nloc; ++m) if (loc_v[m] == id) { id = rmap[m]; break; } };
                                if (x.dst.kind == OK_REG) rep(x.dst.id);
                                for (uint32_t s = 0; s < x.nsrc; ++s) if (x.src[s].kind == OK_REG) rep(x.src[s].id);
                            }
                            emit_i(bb_id, x);
                        }
                    }
                    for (uint32_t p = 0; p < n_ptr; ++p) { Inst pa = ptr_adds[p]; pa.src[1].lo = u_eff * ptr_stride[p]; emit_i(bb_id, pa); }
                };

                Opnd o_iv = {OK_REG, 0, iv, 0, 0}, o_tv = {OK_REG, 0, tv, 0, 0};
                uint16_t b_g1 = add_bb(), b_g2 = add_bb(), b_un = add_bb(), b_mid = add_bb(), b_tail = add_bb(), b_hop = add_bb();
                inst[bs] = mk_bra(b_g1); inst[bs].bb = uint16_t(b); bb_end[b] = uint16_t(bs + 1u);

                bb_start[b_g1] = bb_end[b_g1] = ninst;
                if (pat1) {
                    uint32_t k = neg_step, M = u_eff * k;
                    if (k > 1u) {
                        emit_i(b_g1, mk_op(OP_AND, T_U32, 0, tv, 0xFFFFu, o_iv, imm32(k - 1u)));
                        emit_i(b_g1, mk_op(OP_SETP, T_U32, CMP_NE, p1, 0xFFFFu, o_tv, imm32(0u)));
                        emit_i(b_g1, mk_bra(b_tail, p1));
                    }
                    bb_start[b_g2] = bb_end[b_g2] = ninst;
                    emit_i(b_g2, mk_op(OP_SETP, T_U32, CMP_LT, p2, 0xFFFFu, o_iv, imm32(M)));
                    emit_i(b_g2, mk_bra(b_tail, p2));
                    bb_start[b_un] = bb_end[b_un] = ninst;
                    emit_unroll_body(b_un);
                    Inst ua = iv_add; ua.src[1].lo = 0u - M; emit_i(b_un, ua);
                    emit_i(b_un, mk_op(OP_SETP, T_U32, CMP_GE, p3, 0xFFFFu, o_iv, imm32(M)));
                    emit_i(b_un, mk_bra(b_un, p3));
                    bb_start[b_mid] = bb_end[b_mid] = ninst;
                    emit_i(b_mid, mk_op(OP_SETP, T_U32, CMP_EQ, p4, 0xFFFFu, o_iv, imm32(0u)));
                    emit_i(b_mid, mk_bra(uint16_t(sl_m), p4));
                } else {
                    uint8_t cty = sp_orig.ty; Opnd o_bnd = sp_orig.src[1];
                    uint32_t M = u_eff * step_u;
                    emit_i(b_g1, mk_op(OP_SETP, cty, CMP_GE, p1, 0xFFFFu, o_iv, o_bnd));
                    emit_i(b_g1, mk_bra(b_tail, p1));
                    bb_start[b_g2] = bb_end[b_g2] = ninst;
                    emit_i(b_g2, mk_op(OP_SUB, T_U32, 0, tv, 0xFFFFu, o_bnd, o_iv));
                    emit_i(b_g2, mk_op(OP_SETP, T_U32, CMP_LT, p2, 0xFFFFu, o_tv, imm32(M)));
                    emit_i(b_g2, o_bnd.kind == OK_IMM32 ? mk_op(OP_MOV, T_U32, 0, tv, 0xFFFFu, imm32(o_bnd.lo - M))
                                                        : mk_op(OP_ADD, T_U32, 0, tv, 0xFFFFu, o_bnd, imm32(0u - M)));
                    emit_i(b_g2, mk_bra(b_tail, p2));
                    bb_start[b_un] = bb_end[b_un] = ninst;
                    emit_unroll_body(b_un);
                    Inst ua = iv_add; ua.src[1].lo = M; emit_i(b_un, ua);
                    emit_i(b_un, mk_op(OP_SETP, cty, CMP_LE, p3, 0xFFFFu, o_iv, o_tv));
                    emit_i(b_un, mk_bra(b_un, p3));
                    bb_start[b_mid] = bb_end[b_mid] = ninst;
                    emit_i(b_mid, mk_op(OP_SETP, cty, CMP_GE, p4, 0xFFFFu, o_iv, o_bnd));
                    emit_i(b_mid, mk_bra(uint16_t(sl_m), p4));
                }
                bb_start[b_tail] = bb_end[b_tail] = ninst;
                for (uint32_t j = 0; j < nbody; ++j) emit_i(b_tail, body[j]);
                for (uint32_t p = 0; p < n_ptr; ++p) emit_i(b_tail, ptr_adds[p]);
                emit_i(b_tail, iv_add);
                emit_i(b_tail, sp_orig);
                Inst bt = br_orig; bt.src[0].id = b_tail; emit_i(b_tail, bt);
                bb_start[b_hop] = bb_end[b_hop] = ninst;
                emit_i(b_hop, mk_bra(uint16_t(sl_m)));
                compute_cfg();
                chg = true; break;
            }
            if (!chg) break;
        }
    }

    // True if any OP_ST_GLOBAL/OP_ATOM_GLOBAL can reach any OP_BAR (so RDNA barriers need vscnt + gl0_inv)
    HD_STAGE bool bar_needs_vscnt() const {
        if (!has_barrier) return false;
        uint64_t reach_bar[4];
        mark_reach(bb_barrier, reach_bar);
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            if (!bs_get(reach_bar, b)) continue;
            bool succ_bar = false;
            for (uint32_t w = 0; w < 4u; ++w) if (succ[b][w] & reach_bar[w]) succ_bar = true;
            uint32_t lim = bb_end[b];
            if (!succ_bar && bs_get(bb_barrier, b)) {
                lim = bb_start[b];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i)
                    if (inst[i].op == OP_BAR) lim = i;
            }
            for (uint32_t i = bb_start[b]; i < lim; ++i)
                if (inst[i].op == OP_ST_GLOBAL || inst[i].op == OP_ATOM_GLOBAL) return true;
        }
        return false;
    }

    // Compute per-BB warp-divergence entry mask `bb_div_out` (for eliminating redundant WARPSYNCs).
    HD_STAGE void compute_bb_div(uint64_t* bb_div_out) const {
        uint64_t non_u[VREG_WORDS] = {}, tid_al32[VREG_WORDS] = {}, bb_div[4] = {};
        for (uint32_t g = 0; g < nwg_grp; ++g)
            for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k)
                if (wg_grp[g][k] < nvreg) bs_set(non_u, wg_grp[g][k]);
        bool is_1d = (is_reqntid && max_ntid_x > 0u && max_ntid_y <= 1u && max_ntid_z <= 1u);
        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
        bool chg = true;
        for (uint32_t iter = 0; chg && iter <= nvreg + nbb + 2u; ++iter) {
            chg = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                bool div = bs_get(bb_div, b);
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    const Inst& in = inst[i];
                    inst_rw(in, rd, wr, nrd, nwr);
                    bool bad = (div || in.pred_vid != 0xFFFFu || in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED ||
                                in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED || in.op == OP_SHFL || in.op == OP_WGMMA ||
                                in.op == OP_ELECT || (in.op == OP_MBAR && in.sub != 3u) ||
                                in.op == OP_TMA_LDG || in.op == OP_TMA_STG || in.op == OP_STSM || in.op == OP_SETMAXNREG);
                    for (uint32_t s = 0; s < in.nsrc && !bad; ++s)
                        if (in.src[s].kind == OK_SREG && (in.src[s].id <= SR_TID_Z || in.src[s].id == SR_LANEID)) bad = true;
                    for (uint8_t k = 0; k < nrd && !bad; ++k) if (rd[k] < nvreg && bs_get(non_u, rd[k])) bad = true;
                    // 1D CTA (.reqntid) warp-aligned tid.x: (tid.x +/- 32k) has lane in 0..31, so unsigned >> (>=5) and (< / >= 32k) are warp-uniform
                    if (is_1d && !div && in.pred_vid == 0xFFFFu && in.dst.kind == OK_REG && in.dst.id < nvreg &&
                        in.dst_pred == 0xFFFFu && def_cnt[in.dst.id] == 1u) {
                        uint16_t dv = in.dst.id;
                        if (in.op == OP_MOV && in.nsrc == 1u && !in.src[0].neg && in.src[0].kind == OK_SREG && in.src[0].id == SR_TID_X) {
                            if (!bs_get(tid_al32, dv)) { bs_set(tid_al32, dv); chg = true; }
                        } else if ((in.op == OP_ADD || in.op == OP_SUB) && !is_64(in.ty) && !is_f(in.ty) &&
                                   in.nsrc == 2u && !in.src[0].neg && !in.src[1].neg &&
                                   in.src[0].kind == OK_REG && in.src[0].id < nvreg && bs_get(tid_al32, in.src[0].id) &&
                                   in.src[1].kind == OK_IMM32 && (in.src[1].lo & 31u) == 0u) {
                            if (!bs_get(tid_al32, dv)) { bs_set(tid_al32, dv); chg = true; }
                        } else if (in.op == OP_SHR && !is_64(in.ty) && !is_f(in.ty) && !is_sgn(in.ty) &&
                                   in.nsrc == 2u && !in.src[0].neg && !in.src[1].neg &&
                                   in.src[0].kind == OK_REG && in.src[0].id < nvreg && bs_get(tid_al32, in.src[0].id) &&
                                   in.src[1].kind == OK_IMM32 && in.src[1].lo >= 5u && in.src[1].lo < 32u) {
                            bad = false;
                        } else if (in.op == OP_SETP && !is_64(in.ty) && !is_f(in.ty) && (in.sub == CMP_LT || in.sub == CMP_GE) &&
                                   in.nsrc == 2u && !in.src[0].neg && !in.src[1].neg &&
                                   in.src[0].kind == OK_REG && in.src[0].id < nvreg && bs_get(tid_al32, in.src[0].id) &&
                                   in.src[1].kind == OK_IMM32 && (in.src[1].lo & 31u) == 0u) {
                            bad = false;
                        }
                    }
                    if (bad)
                        for (uint8_t k = 0; k < nwr; ++k)
                            if (wr[k] < nvreg && !bs_get(non_u, wr[k])) { bs_set(non_u, wr[k]); chg = true; }
                    if (in.pred_vid != 0xFFFFu && (in.op == OP_BRA || in.op == OP_RET || in.op == OP_BAR || !sass_can_native_pred(in))) {
                        if (in.pred_vid >= nvreg || bs_get(non_u, in.pred_vid)) div = true;
                    } else if (in.pred_vid == 0xFFFFu &&
                               (in.op == OP_BAR || in.op == OP_STSM || in.op == OP_SHFL || (in.op == OP_WGMMA && in.sub == 0u))) {
                        div = false;
                    }
                }
                if (div) {
                    uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
                    for (uint32_t s = bs_pop_first(sm); s != 0xFFFFFFFFu; s = bs_pop_first(sm))
                        if (!bs_get(bb_div, s)) { bs_set(bb_div, s); chg = true; }
                }
            }
        }
        for (uint32_t w = 0; w < 4u; ++w) bb_div_out[w] = chg ? ~0ull : bb_div[w];
    }

    HD_STAGE void opt_ir() {
        for (uint32_t v = 0; v < nvreg; ++v) param_cb[v] = 0;
        // 1. Entry-block single-def copy propagation + param cbank map + pred-combine folding
        bool bb0_pred = false;
        for (uint32_t ri = 0; ri < rpo_n; ++ri)
            if (bs_get(succ[rpo[ri]], 0)) { bb0_pred = true; break; }
        if (!bb0_pred && nvreg <= MAX_VREGS) {
            auto& dcnt = o_dcnt; auto& dbb = o_dbb; auto& alias = o_alias;
            uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
            for (uint32_t v = 0; v < nvreg; ++v) { dcnt[v] = 0; dbb[v] = 0xFFFFu; alias[v] = uint16_t(v); o_isimm[v] = 0; o_imm[v] = 0; }
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    inst_rw(inst[i], rd, wr, nrd, nwr);
                    for (uint8_t k = 0; k < nwr; ++k) { dcnt[wr[k]]++; dbb[wr[k]] = uint16_t(b); }
                }
            }
            for (uint32_t g = 0; g < nwg_grp; ++g)
                for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) dcnt[wg_grp[g][k]] += 2u;
            bool any_alias = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    Inst& in = inst[i];
                    if (in.pred_vid != 0xFFFFu) continue;
                    if (b == 0u && in.op == OP_LD_PARAM && in.dst.kind == OK_REG &&
                        ty_bytes(in.ty) >= 4u && is_64(vty[in.dst.id]) == is_64(in.ty) && dcnt[in.dst.id] == 1u) {
                        uint32_t off = 0x160u + params[in.src[0].id].offset + in.src[0].lo;
                        if ((off & 3u) == 0 && off + ty_bytes(in.ty) <= 0x400u) param_cb[in.dst.id] = uint16_t(off);
                    }
                    if (in.op == OP_MOV && in.dst.kind == OK_REG && in.src[0].kind == OK_IMM32 && !in.src[0].neg &&
                        !is_64(in.ty) && !is_64(vty[in.dst.id]) && in.ty != T_PRED && dcnt[in.dst.id] == 1u) {
                        o_isimm[in.dst.id] = 1; o_imm[in.dst.id] = in.src[0].lo;
                    }
                    if (in.op == OP_MOV && in.dst.kind == OK_REG && in.src[0].kind == OK_IMM64 && !in.src[0].neg &&
                        in.src[0].lo == 0u && is_64(in.ty) && is_64(vty[in.dst.id]) && dcnt[in.dst.id] == 1u) {
                        o_isimm[in.dst.id] = 2; o_imm[in.dst.id] = in.src[0].hi;
                    }
                    if (in.op == OP_MOV && in.src[0].kind == OK_REG && !in.src[0].neg && !is_64(in.ty) && in.ty != T_PRED && o_isimm[in.src[0].id] == 1u) {
                        in.src[0] = {OK_IMM32, 0, 0, o_imm[in.src[0].id], 0};
                    }
                    if ((in.op == OP_CVTA_GLOBAL || in.op == OP_MOV) && in.dst.kind == OK_REG && in.src[0].kind == OK_REG && !in.src[0].neg) {
                        uint16_t d = in.dst.id, s = alias[in.src[0].id];
                        if (d != s && dcnt[d] == 1u && dcnt[s] == 1u && dbb[s] == 0u && is_64(vty[d]) == is_64(vty[s])) {
                            alias[d] = s; in.op = OP_NOP; any_alias = true;
                        }
                    }
                    if (in.op == OP_SHFL && in.src[2].kind == OK_REG && o_isimm[in.src[2].id] == 1u) {
                        in.src[2] = {OK_IMM32, 0, 0, o_imm[in.src[2].id], 0};
                    }
                    if ((in.op == OP_TMA_LDG || (in.op == OP_TMA_STG && in.sub == 0u)) && (in.flags & 1u)) {
                        uint32_t pi = in.nsrc - 1u;
                        if (in.src[pi].kind == OK_REG && !in.src[pi].neg && o_isimm[in.src[pi].id] == 2u)
                            in.src[pi] = {OK_IMM64, 0, 0, 0u, o_imm[in.src[pi].id]};
                    }
                }
            }
            if (any_alias) {
                for (uint32_t v = 0; v < nvreg; ++v) { uint16_t r = v; while (alias[r] != r) r = alias[r]; alias[v] = r; }
                for (uint32_t b = 0; b < nbb; ++b) compact_bb(b, alias);
            }
            // Count uses, eliminate now-dead single-def imm MOVs, and fold setp + {and,or,xor}.pred
            for (uint32_t v = 0; v < nvreg; ++v) use_cnt[v] = 0;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    inst_rw(inst[i], rd, wr, nrd, nwr);
                    for (uint8_t k = 0; k < nrd; ++k) use_cnt[rd[k]]++;
                }
            }
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri]; bool chg = false;
                auto find_fuse = [&](uint32_t i, uint8_t tgt_op, uint16_t& other_out) -> int32_t {
                    const Inst& in = inst[i];
                    uint16_t s0 = in.src[0].id, s1 = in.src[1].id;
                    for (int32_t k = int32_t(i) - 1; k >= int32_t(bb_start[b]); --k) {
                        const Inst& p = inst[k];
                        if (p.op != tgt_op || p.pred_vid != 0xFFFFu || p.dst.kind != OK_REG) continue;
                        if (tgt_op == OP_MUL && p.sub != MUL_WIDE) continue;
                        if (tgt_op == OP_SETP && p.src_ty != 0) continue;
                        uint16_t pd = p.dst.id;
                        if ((pd != s0 && pd != s1) || dcnt[pd] != 1u || use_cnt[pd] != 1u) continue;
                        uint16_t oth = (pd == s0) ? s1 : s0;
                        if (oth == pd || oth == in.dst.id) continue;
                        bool ok = true;
                        for (uint32_t m = uint32_t(k) + 1u; m < i && ok; ++m) {
                            inst_rw(inst[m], rd, wr, nrd, nwr);
                            for (uint8_t j = 0; j < nwr; ++j) if (wr[j] == oth || wr[j] == in.dst.id) ok = false;
                            for (uint8_t j = 0; j < nrd; ++j) if (rd[j] == in.dst.id) ok = false;
                        }
                        if (ok) { other_out = oth; return k; }
                    }
                    return -1;
                };
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    Inst& in = inst[i];
                    if (in.pred_vid != 0xFFFFu || in.dst.kind != OK_REG) continue;
                    if (in.op == OP_MOV && o_isimm[in.dst.id] && use_cnt[in.dst.id] == 0u) { in.op = OP_NOP; chg = true; continue; }
                    if (in.nsrc < 2u || in.src[0].kind != OK_REG || in.src[1].kind != OK_REG || in.src[0].neg || in.src[1].neg) continue;
                    uint16_t oth = 0;
                    if (in.op == OP_ADD && is_64(in.ty) && !is_f(in.ty)) {
                        int32_t k = find_fuse(i, OP_MUL, oth);
                        if (k >= 0) { inst[k].op = OP_MAD; inst[k].dst = in.dst; inst[k].src[2] = {OK_REG, 0, oth, 0, 0}; inst[k].nsrc = 3; in.op = OP_NOP; chg = true; }
                    } else if (in.ty == T_PRED && (in.op == OP_AND || in.op == OP_OR || in.op == OP_XOR)) {
                        int32_t k = find_fuse(i, OP_SETP, oth);
                        if (k >= 0) { inst[k].dst = in.dst; inst[k].src_ty = (in.op == OP_AND) ? 1u : (in.op == OP_OR ? 2u : 3u); inst[k].src[2] = {OK_REG, 0, oth, 0, 0}; inst[k].nsrc = 3; in.op = OP_NOP; chg = true; }
                    } else if (target_arch >= GPUKC_TARGET_SM75 && (in.op == OP_FMA || in.op == OP_MAD) && in.ty == T_F32 && in.nsrc >= 3u) {
                        for (uint32_t s = 0; s < 3u; ++s) {
                            if (in.src[s].kind != OK_REG || in.src[s].neg) continue;
                            uint16_t sv = in.src[s].id;
                            if (dcnt[sv] != 1u || use_cnt[sv] != 1u) continue;
                            for (int32_t k = int32_t(i) - 1; k >= int32_t(bb_start[b]); --k) {
                                Inst& p = inst[k];
                                if (p.op == OP_NEG && p.ty == T_F32 && p.pred_vid == 0xFFFFu && p.dst.kind == OK_REG && p.dst.id == sv &&
                                    p.src[0].kind == OK_REG && !p.src[0].neg && !param_cb[p.src[0].id] && !in_wg(p.src[0].id)) {
                                    uint16_t orig = p.src[0].id;
                                    bool ok = true;
                                    for (uint32_t m = uint32_t(k) + 1u; m < i && ok; ++m) {
                                        inst_rw(inst[m], rd, wr, nrd, nwr);
                                        for (uint8_t j = 0; j < nwr; ++j) if (wr[j] == orig) ok = false;
                                    }
                                    if (ok) { in.src[s] = {OK_REG, 1, orig, 0, 0}; p.op = OP_NOP; chg = true; }
                                    break;
                                }
                            }
                        }
                    }
                }
                if (chg) compact_bb(b);
            }
        }
        // 1c. Intra-BB 32-bit copy propagation + liveness-based re-def splitting + dead OP_MOV cleanup
        {
            uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    const Inst& mv = inst[i];
                    if (mv.op != OP_MOV || mv.pred_vid != 0xFFFFu || is_64(mv.ty) ||
                        mv.dst.kind != OK_REG || mv.src[0].neg) continue;
                    uint16_t dv = mv.dst.id;
                    if (dv >= nvreg || param_cb[dv] || is_64(vty[dv]) || vty[dv] == T_PRED || in_wg(dv)) continue;
                    if (mv.src[0].kind == OK_IMM32) {
                        Opnd iv_o = mv.src[0];
                        for (uint32_t j = i + 1u; j < bb_end[b]; ++j) {
                            Inst& nj = inst[j];
                            if (nj.op == OP_SHFL && nj.nsrc >= 2 && nj.src[1].kind == OK_REG && nj.src[1].id == dv && !nj.src[1].neg && iv_o.lo < 32u) nj.src[1] = iv_o;
                            else if (nj.op == OP_SHFL && nj.nsrc >= 3 && nj.src[2].kind == OK_REG && nj.src[2].id == dv && !nj.src[2].neg) nj.src[2] = iv_o;
                            inst_rw(nj, rd, wr, nrd, nwr);
                            bool stop = false; for (uint8_t k = 0; k < nwr; ++k) if (wr[k] == dv) stop = true;
                            if (stop) break;
                        }
                        continue;
                    }
                    if (mv.src[0].kind != OK_REG) continue;
                    uint16_t sv = mv.src[0].id;
                    if (dv == sv || sv >= nvreg || is_64(vty[sv]) || vty[sv] == T_PRED || in_wg(sv)) continue;
                    for (uint32_t j = i + 1u; j < bb_end[b]; ++j) {
                        Inst& nj = inst[j];
                        for (uint32_t k = 0; k < nj.nsrc; ++k)
                            if (nj.src[k].kind == OK_REG && nj.src[k].id == dv) nj.src[k].id = sv;
                        if ((nj.op == OP_ST_GLOBAL || nj.op == OP_ST_SHARED || nj.op == OP_STSM) && nj.sub > 1u)
                            for (uint32_t k = 0; k < nj.sub; ++k) if (nj.vec[k] == dv) nj.vec[k] = sv;
                        inst_rw(nj, rd, wr, nrd, nwr);
                        bool stop = false; for (uint8_t k = 0; k < nwr; ++k) if (wr[k] == dv || wr[k] == sv) stop = true;
                        if (stop) break;
                    }
                }
            }
            if (compute_liveness()) {
                uint32_t orig_nv = nvreg;
                if (nvreg + 16u < MAX_VREGS) {
                    auto& cur_v = iv_s; auto& last_d = iv_e; auto& b_dcnt = preg; auto& b_flg = preg_hi; // bit0: forbid, bit1: read_before_def, bit2: elig
                    for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                        uint32_t b = rpo[ri], bs = bb_start[b], be = bb_end[b];
                        for (uint32_t v = 0; v < orig_nv; ++v) { cur_v[v] = uint16_t(v); b_dcnt[v] = 0; b_flg[v] = 0; last_d[v] = 0; }
                        for (uint32_t i = bs; i < be; ++i) {
                            const Inst& in = inst[i];
                            inst_rw(in, rd, wr, nrd, nwr);
                            for (uint8_t k = 0; k < nrd; ++k) if (rd[k] < orig_nv && !b_dcnt[rd[k]]) b_flg[rd[k]] |= 2u;
                            if (in.dst_pred != 0xFFFFu && in.dst_pred < orig_nv) b_flg[in.dst_pred] |= 1u;
                            if ((in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) && in.sub > 1u)
                                for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] < orig_nv) b_flg[in.vec[k]] |= 1u;
                            if (in.op == OP_WGMMA && in.sub >= 3u)
                                for (uint32_t k = 0; k < wg_grp_cnt[in.flags]; ++k) if (wg_grp[in.flags][k] < orig_nv) b_flg[wg_grp[in.flags][k]] |= 1u;
                            for (uint8_t k = 0; k < nwr; ++k) {
                                uint16_t v = wr[k]; if (v >= orig_nv) continue;
                                if (in.pred_vid != 0xFFFFu) b_flg[v] |= 1u;
                                b_dcnt[v]++; last_d[v] = uint16_t(i);
                            }
                        }
                        bool any_e = false;
                        for (uint32_t v = 0; v < orig_nv; ++v) {
                            if (!b_dcnt[v] || (b_flg[v] & 1u) || param_cb[v] || in_wg(uint16_t(v))) continue;
                            bool lo = bs_get(live_out[b], v), li = bs_get(live_in[b], v);
                            if (vty[v] == T_PRED) {
                                if (def_cnt[v] > 1u && (!lo || b_dcnt[v] >= 2u)) { b_flg[v] |= 4u; any_e = true; }
                            } else if (target_arch >= GPUKC_TARGET_SM75 && nvreg + 64u < MAX_VREGS) {
                                bool ok_s = (is_64(vty[v]) && b_dcnt[v] >= 2u) ||
                                            (!has_backedge && !has_wgmma && (b_dcnt[v] >= 2u || ((b_flg[v] & 2u) && !lo)));
                                if (ok_s) { b_flg[v] |= 4u; any_e = true; }
                                else if (!lo && !li && def_cnt[v] > b_dcnt[v]) { b_flg[v] |= 8u; any_e = true; }
                            } else if (!lo && !li && def_cnt[v] > b_dcnt[v] && nvreg + 64u < MAX_VREGS) {
                                b_flg[v] |= 8u; any_e = true;
                            }
                        }
                        if (!any_e) continue;
                        for (uint32_t v = 0; v < orig_nv; ++v)
                            if ((b_flg[v] & 8u) && nvreg + 16u < MAX_VREGS) cur_v[v] = alloc_vreg(vty[v]);
                        for (uint32_t i = bs; i < be; ++i) {
                            Inst& in = inst[i];
                            if (in.pred_vid != 0xFFFFu && in.pred_vid < orig_nv) in.pred_vid = cur_v[in.pred_vid];
                            for (uint32_t k = 0; k < in.nsrc; ++k)
                                if (in.src[k].kind == OK_REG && in.src[k].id < orig_nv) in.src[k].id = cur_v[in.src[k].id];
                            if ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED || in.op == OP_STSM) && in.sub > 1u)
                                for (uint32_t k = 0; k < in.sub; ++k)
                                    if (in.vec[k] < orig_nv) in.vec[k] = cur_v[in.vec[k]];
                            bool is_vld = (in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) && in.sub > 1u;
                            if (in.pred_vid == 0xFFFFu && in.dst.kind == OK_REG && in.dst.id < orig_nv &&
                                !is_vld && in.op != OP_WGMMA) {
                                uint16_t v = in.dst.id;
                                if (b_flg[v] & 4u) {
                                    if (i == last_d[v] && bs_get(live_out[b], v)) { cur_v[v] = v; in.dst.id = v; }
                                    else if (nvreg + 16u < MAX_VREGS) { uint16_t nv = alloc_vreg(vty[v]); in.dst.id = nv; cur_v[v] = nv; }
                                    else cur_v[v] = v;
                                } else if (b_flg[v] & 8u) in.dst.id = cur_v[v];
                            }
                        }
                    }
                }
                // Dead intra-BB OP_MOV cleanup (using live_out)
                for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                    uint32_t b = rpo[ri], bs = bb_start[b], be = bb_end[b];
                    bool chg_b = false;
                    for (uint32_t i = bs; i < be; ++i) {
                        Inst& in = inst[i];
                        if (in.op != OP_MOV || in.pred_vid != 0xFFFFu || in.dst.kind != OK_REG ||
                            in.dst.id >= nvreg || in_wg(in.dst.id)) continue;
                        uint16_t dv = in.dst.id;
                        bool live_aft = (dv < orig_nv && bs_get(live_out[b], dv)), rd_aft = false, wr_kill = false;
                        for (uint32_t j = i + 1u; j < be; ++j) {
                            inst_rw(inst[j], rd, wr, nrd, nwr);
                            for (uint8_t k = 0; k < nrd; ++k) if (rd[k] == dv) { rd_aft = true; break; }
                            if (rd_aft) break;
                            for (uint8_t k = 0; k < nwr; ++k) if (wr[k] == dv && inst[j].pred_vid == 0xFFFFu) { wr_kill = true; break; }
                            if (wr_kill) break;
                        }
                        if (!rd_aft && (wr_kill || !live_aft)) { in.op = OP_NOP; chg_b = true; }
                    }
                    if (chg_b) compact_bb(b);
                }
            }
        }
        // 1b. Sound 16-byte aligned LDS.128 / ds_load_b128 coalescing (post-split so reused dst vregs coalesce too)
        {
            uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
            auto& dcnt = def_cnt; auto& align16 = o_a16;
            for (uint32_t v = 0; v < nvreg; ++v) { dcnt[v] = 0; align16[v] = 0; }
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    inst_rw(inst[i], rd, wr, nrd, nwr);
                    for (uint8_t k = 0; k < nwr; ++k) dcnt[wr[k]]++;
                }
            }
            for (uint32_t g = 0; g < nwg_grp; ++g)
                for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) dcnt[wg_grp[g][k]] += 2u;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    const Inst& in = inst[i];
                    if (in.pred_vid != 0xFFFFu || in.dst.kind != OK_REG || dcnt[in.dst.id] != 1u) continue;
                    auto is_a16 = [&](const Opnd& o) -> bool {
                        if (o.kind == OK_REG) return align16[o.id] != 0;
                        if (o.kind == OK_IMM32) return (o.lo & 15u) == 0;
                        if (o.kind == OK_SHARED) return ((shared[o.id].off + o.lo) & 15u) == 0;
                        return false;
                    };
                    if (in.op == OP_MOV && is_a16(in.src[0])) align16[in.dst.id] = 1;
                    else if (in.op == OP_SHL && in.src[1].kind == OK_IMM32 && in.src[1].lo >= 4u) align16[in.dst.id] = 1;
                    else if (in.op == OP_MUL && !is_f(in.ty) && in.sub == MUL_LO && in.src[1].kind == OK_IMM32 && (in.src[1].lo & 15u) == 0) align16[in.dst.id] = 1;
                    else if ((in.op == OP_ADD || in.op == OP_SUB) && !is_f(in.ty) && is_a16(in.src[0]) && is_a16(in.src[1])) align16[in.dst.id] = 1;
                }
            }
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                bool coal = false;
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    Inst& in0 = inst[i];
                    if (in0.op != OP_LD_SHARED || in0.sub != 1u || in0.pred_vid != 0xFFFFu || ty_bytes(in0.ty) != 4u) continue;
                    if (in0.src[0].kind != OK_REG || !align16[in0.src[0].id] || (in0.src[0].lo & 15u) != 0) continue;
                    if (in0.dst.kind != OK_REG || is_64(vty[in0.dst.id]) || dcnt[in0.dst.id] != 1u) continue;
                    uint16_t base = in0.src[0].id; uint32_t boff = in0.src[0].lo;
                    uint32_t idx[4] = {i, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
                    for (uint32_t j = i + 1u; j < bb_end[b]; ++j) {
                        const Inst& nj = inst[j];
                        if (nj.op == OP_ST_SHARED || nj.op == OP_STSM || nj.op == OP_BAR || nj.op == OP_MEMBAR || nj.op == OP_ATOM_SHARED ||
                            nj.op == OP_MBAR || nj.op == OP_TMA_LDG || nj.op == OP_TMA_STG) break;
                        inst_rw(nj, rd, wr, nrd, nwr);
                        bool bw = false; for (uint8_t k = 0; k < nwr; ++k) if (wr[k] == base) bw = true;
                        if (bw) break;
                        if (nj.op == OP_LD_SHARED && nj.sub == 1u && nj.pred_vid == 0xFFFFu && ty_bytes(nj.ty) == 4u &&
                            nj.src[0].kind == OK_REG && nj.src[0].id == base && nj.dst.kind == OK_REG &&
                            !is_64(vty[nj.dst.id]) && dcnt[nj.dst.id] == 1u) {
                            uint32_t d = nj.src[0].lo - boff;
                            if (d == 4u && idx[1] == 0xFFFFFFFFu) idx[1] = j;
                            else if (d == 8u && idx[2] == 0xFFFFFFFFu) idx[2] = j;
                            else if (d == 12u && idx[3] == 0xFFFFFFFFu) { idx[3] = j; break; }
                        }
                    }
                    if (idx[1] == 0xFFFFFFFFu || idx[2] == 0xFFFFFFFFu || idx[3] == 0xFFFFFFFFu) continue;
                    uint16_t dv[4] = {inst[idx[0]].dst.id, inst[idx[1]].dst.id, inst[idx[2]].dst.id, inst[idx[3]].dst.id};
                    bool dup = false;
                    for (int a = 0; a < 4; ++a) for (int c = a + 1; c < 4; ++c) if (dv[a] == dv[c]) dup = true;
                    for (int k = 1; k < 4 && !dup; ++k)
                        for (uint32_t m = i + 1u; m < idx[k] && !dup; ++m) {
                            inst_rw(inst[m], rd, wr, nrd, nwr);
                            for (uint8_t j = 0; j < nrd; ++j) if (rd[j] == dv[k]) dup = true;
                            for (uint8_t j = 0; j < nwr; ++j) if (wr[j] == dv[k]) dup = true;
                        }
                    if (dup) continue;
                    in0.sub = 4; in0.dst = {};
                    for (int k = 0; k < 4; ++k) in0.vec[k] = dv[k];
                    inst[idx[1]].op = OP_NOP; inst[idx[2]].op = OP_NOP; inst[idx[3]].op = OP_NOP;
                    coal = true;
                }
                if (coal) compact_bb(b);
            }
        }
        // 1d. Pure-ALU / strided-global counted loop unrolling (with 1x remainder)
        opt_unroll_alu_loops(4u);
        // 2. Local basic-block list scheduler (WGMMA stays in-region for counter/setp hiding)
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri], s = bb_start[b], e = bb_end[b], cur = s;
            while (cur < e) {
                uint32_t rs = cur;
                while (cur < e) {
                    const Inst& in = inst[cur];
                    if (in.op == OP_BRA || in.op == OP_RET || in.op == OP_BAR ||
                        in.op == OP_MEMBAR || in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED || in.op == OP_SHFL ||
                        in.op == OP_SETMAXNREG || in.op == OP_ELECT || in.op == OP_MBAR || in.op == OP_TMA_LDG || in.op == OP_TMA_STG || in.op == OP_STSM)
                        break;
                    cur++;
                }
                uint32_t tk = cur;
                while (target_arch >= GPUKC_TARGET_SM75 && tk < e && (inst[tk].op == OP_MEMBAR || inst[tk].op == OP_BAR) && inst[tk].pred_vid == 0xFFFFu) tk++;
                uint16_t tp = (tk < e && inst[tk].op == OP_BRA && inst[tk].pred_vid != 0xFFFFu) ? inst[tk].pred_vid : 0xFFFFu;
                for (uint32_t p = rs; p < cur; p += 128u) {
                    uint32_t pe = (p + 128u < cur) ? (p + 128u) : cur;
                    sched_region(p, pe, pe == cur ? tp : 0xFFFFu);
                }
                if (cur < e) cur++;
            }
        }
    }

    HD_STAGE bool alloc_regs(uint32_t base_reg, uint32_t max_phys, bool use_sg_params = false, bool use_cb_params = false,
                             const uint8_t* tid_reg = nullptr, const uint8_t* ctaid_sg = nullptr,
                             bool use_pred_fuse = false, bool stsm_hi = true) {
        for (uint32_t v = 0; v < nvreg; ++v) preg[v] = preg_hi[v] = param_sg[v] = 0;
        uint32_t nw = (nvreg + 63u) >> 6;
        if (!compute_liveness()) return false;
        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;

        // Build live intervals in RPO linear order
        for (uint32_t v = 0; v < nvreg; ++v) { iv_s[v] = 0xFFFFu; iv_e[v] = 0; }
        auto touch = [&](uint16_t v, uint16_t p) {
            if (v >= nvreg) return;
            if (p < iv_s[v]) iv_s[v] = p;
            if (p > iv_e[v]) iv_e[v] = p;
        };
        uint16_t lin = 0;
        uint8_t wg_act = 0;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            uint16_t bs = lin, be = uint16_t(lin + (bb_end[b] - bb_start[b]));
            for (uint32_t w = 0; w < nw; ++w) {
                uint64_t m = live_in[b][w];
                while (m) { uint32_t bit = ctz64(m); m &= m - 1; touch(uint16_t((w << 6) | bit), bs); }
                m = live_out[b][w];
                while (m) { uint32_t bit = ctz64(m); m &= m - 1; touch(uint16_t((w << 6) | bit), be); }
            }
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i, ++lin) {
                uint8_t op = inst[i].op;
                inst_rw(inst[i], rd, wr, nrd, nwr);
                bool is_sfu = use_cb_params && (op == OP_RSQRT || op == OP_RCP || op == OP_SQRT || op == OP_SIN || op == OP_COS || op == OP_EX2 || op == OP_LG2);
                uint16_t re_p = is_sfu ? uint16_t(lin + 3u < be ? lin + 3u : be) : lin;
                for (uint8_t k = 0; k < nrd; ++k) touch(rd[k], re_p);
                for (uint8_t k = 0; k < nwr; ++k) touch(wr[k], lin);
                if (inst[i].op == OP_WGMMA && inst[i].sub >= 3u) {
                    uint32_t g = inst[i].flags; wg_act |= uint8_t(1u << g);
                    for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) touch(wg_grp[g][k], lin);
                } else if (inst[i].op == OP_WGMMA && inst[i].sub == 2u && wg_act) {
                    for (uint32_t g = 0; g < nwg_grp; ++g)
                        if (wg_act & (1u << g)) for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) touch(wg_grp[g][k], lin);
                    if (inst[i].src[0].lo == 0u) wg_act = 0;
                }
            }
        }
        if (wg_act && lin > 0u)
            for (uint32_t g = 0; g < nwg_grp; ++g)
                if (wg_act & (1u << g)) for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) touch(wg_grp[g][k], uint16_t(lin - 1u));

        // live_in/live_out are dead now -> reuse union storage for linear scan
        auto& q_lead = a_qlead; auto& q_idx = a_qidx; auto& q_mem = a_qmem;
        auto& peer = a_peer; auto& peer2 = a_peer2; auto& coal = a_coal; auto& ord = a_ord; auto& reg_end = a_rend;
        uint32_t nquad = 0; uint64_t q_stsm = 0; uint8_t q_w[64]; uint16_t q_s[64], q_e[64];
        for (uint32_t v = 0; v < nvreg; ++v) { q_lead[v] = q_idx[v] = peer[v] = peer2[v] = coal[v] = 0xFFFFu; }
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            uint32_t tw = (pass == 0u) ? 4u : 2u;
            if (tw == 2u && !use_cb_params) break;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    const Inst& in = inst[i];
                    bool ok_op = (tw == 4u)
                        ? (in.op == OP_LD_SHARED || in.op == OP_LD_GLOBAL || in.op == OP_ST_GLOBAL || (use_cb_params && in.op == OP_ST_SHARED) || in.op == OP_STSM)
                        : (in.op == OP_LD_GLOBAL || in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED);
                    if (ok_op && in.sub == tw && ty_bytes(in.ty) == 4u) {
                        uint16_t ld = in.vec[0];
                        if (nquad < 64u && ld < nvreg && q_idx[ld] == 0xFFFFu) {
                            bool ok = true;
                            for (uint32_t k = 0; k < tw && ok; ++k) {
                                uint16_t vv = in.vec[k];
                                if (vv >= nvreg || is_64(vty[vv]) || vty[vv] == T_PRED || param_cb[vv] || param_sg[vv] || q_lead[vv] != 0xFFFFu || iv_s[vv] == 0xFFFFu || in_wg(vv)) ok = false;
                                for (uint32_t m = 0; m < k; ++m) if (in.vec[m] == vv) ok = false;
                            }
                            if (ok) {
                                q_idx[ld] = uint16_t(nquad); q_w[nquad] = uint8_t(tw);
                                uint16_t qs = 0xFFFFu, qe = 0;
                                for (uint32_t k = 0; k < tw; ++k) {
                                    uint16_t vv = in.vec[k]; q_lead[vv] = ld; q_mem[nquad][k] = vv;
                                    if (iv_s[vv] < qs) qs = iv_s[vv];
                                    if (iv_e[vv] > qe) qe = iv_e[vv];
                                }
                                q_s[nquad] = qs; q_e[nquad] = qe;
                                if (in.op == OP_STSM) q_stsm |= (1ull << nquad);
                                nquad++;
                            }
                        } else if (in.op == OP_STSM && ld < nvreg && q_idx[ld] != 0xFFFFu) {
                            q_stsm |= (1ull << q_idx[ld]);
                        }
                    }
                }
            }
        }
        lin = 0;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i, ++lin) {
                const Inst& in = inst[i];
                if (!use_cb_params && (in.op == OP_FMA || in.op == OP_MAD) && is_f(in.ty) && !is_64(in.ty) &&
                    in.dst.kind == OK_REG && in.src[2].kind == OK_REG && !in.src[2].neg &&
                    in.dst.id != in.src[2].id && iv_s[in.dst.id] == lin && iv_e[in.src[2].id] == lin &&
                    !is_64(vty[in.dst.id]) && !is_64(vty[in.src[2].id]))
                    coal[in.dst.id] = in.src[2].id;
                if (use_cb_params && (in.op == OP_FMA || in.op == OP_MAD || in.op == OP_ADD || in.op == OP_SUB || in.op == OP_MUL)) {
                    uint16_t rs[3] = {0xFFFFu, 0xFFFFu, 0xFFFFu};
                    for (uint32_t s = 0; s < in.nsrc && s < 3u; ++s)
                        if (in.src[s].kind == OK_REG && !param_cb[in.src[s].id]) rs[s] = in.src[s].id;
                    auto add_p = [&](uint16_t a, uint16_t b2) {
                        if (a == 0xFFFFu || b2 == 0xFFFFu || a == b2) return;
                        if (peer[a] == 0xFFFFu) peer[a] = b2; else if (peer[a] != b2 && peer2[a] == 0xFFFFu) peer2[a] = b2;
                        if (peer[b2] == 0xFFFFu) peer[b2] = a; else if (peer[b2] != a && peer2[b2] == 0xFFFFu) peer2[b2] = a;
                    };
                    add_p(rs[0], rs[1]); add_p(rs[0], rs[2]); add_p(rs[1], rs[2]);
                }
            }
        }

        // Optional RDNA SGPR param/ctaid/ntid/uniform-SALU caching & direct tid.x/y/z binding
        if (use_sg_params && nbb <= 44u) {
            bool bb0_pred = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) if (bs_get(succ[rpo[ri]], 0)) { bb0_pred = true; break; }
            if (!bb0_pred) {
                uint32_t sg = 64u;
                for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                    uint32_t b = rpo[ri];
                    for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                        const Inst& in = inst[i];
                        if (in.pred_vid != 0xFFFFu || in.dst.kind != OK_REG || def_cnt[in.dst.id] != 1u) continue;
                        uint16_t d = in.dst.id;
                        if (b == 0u && in.op == OP_LD_PARAM && ty_bytes(in.ty) >= 4u && is_64(vty[d]) == is_64(in.ty)) {
                            uint32_t need = is_64(in.ty) ? 2u : 1u;
                            if (need == 2u && (sg & 1u)) sg++;
                            if (sg + need <= 84u) { param_sg[d] = uint8_t(sg); sg += need; }
                        } else if (b == 0u && in.op == OP_MOV && in.src[0].kind == OK_SREG && !in.src[0].neg && !is_64(in.ty) && !is_64(vty[d])) {
                            uint16_t sr = in.src[0].id;
                            if (tid_reg && sr <= SR_TID_Z && tid_reg[sr]) preg[d] = tid_reg[sr];
                            else if (ctaid_sg && sr >= SR_CTAID_X && sr <= SR_CTAID_Z && ctaid_sg[sr - SR_CTAID_X]) param_sg[d] = ctaid_sg[sr - SR_CTAID_X];
                            else if (sr >= SR_NTID_X && sr <= SR_NTID_Z && sg < 84u) param_sg[d] = uint8_t(sg++);
                        } else if (sg < 84u && !is_64(in.ty) && !is_64(vty[d]) && !is_f(in.ty) && in.ty != T_PRED &&
                                   in.src[0].kind == OK_REG && !in.src[0].neg && param_sg[in.src[0].id]) {
                            bool s1_sg = (in.nsrc > 1 && in.src[1].kind == OK_REG && !in.src[1].neg && param_sg[in.src[1].id]);
                            bool s1_im = (in.nsrc > 1 && in.src[1].kind == OK_IMM32 && !in.src[1].neg);
                            if (((in.op == OP_SHL || (in.op == OP_SHR && !is_sgn(in.ty))) && s1_im && in.src[1].lo < 32u) ||
                                (in.op == OP_MUL && in.sub == MUL_LO && s1_sg) ||
                                ((in.op == OP_ADD || in.op == OP_SUB || in.op == OP_AND || in.op == OP_OR || in.op == OP_XOR) && (s1_sg || s1_im)))
                                param_sg[d] = uint8_t(sg++);
                        }
                    }
                }
            }
        }

        uint64_t fused_p[VREG_WORDS] = {};
        if (use_pred_fuse)
            for (uint32_t ri = 0; ri < rpo_n; ++ri)
                for (uint32_t i = bb_start[rpo[ri]]; i < bb_end[rpo[ri]]; ++i)
                    if (inst[i].op == OP_SETP && inst[i].pred_vid == 0xFFFFu && can_fuse_setp(i, bb_end[rpo[ri]], use_cb_params))
                        bs_set(fused_p, inst[i].dst.id);

        // 1) Allocate aligned multi-reg blocks first (WGMMA groups, then 4-reg quads) into unified blk[]
        uint8_t blk_r[68], blk_w[68]; uint16_t blk_s[68], blk_e[68], qord[64]; uint32_t nblk = 0;
        max_reg = base_reg;
        auto blk_hit = [&](uint32_t r, uint32_t w, uint16_t s, uint16_t e) -> bool {
            for (uint32_t k = 0; k < nblk; ++k)
                if (r < uint32_t(blk_r[k]) + blk_w[k] && r + w > uint32_t(blk_r[k]) && s <= blk_e[k] && e >= blk_s[k]) return true;
            return false;
        };
        auto alloc_blk = [&](uint16_t s, uint16_t e, uint32_t w, uint32_t al, uint32_t min_r, const uint16_t* mems) -> bool {
            uint32_t r0 = (min_r + al - 1u) & ~(al - 1u), chosen = 0xFFFFu;
            for (uint32_t r = r0; r + w <= max_phys; r += al) if (!blk_hit(r, w, s, e)) { chosen = r; break; }
            if (chosen == 0xFFFFu) return false;
            blk_r[nblk] = uint8_t(chosen); blk_w[nblk] = uint8_t(w); blk_s[nblk] = s; blk_e[nblk] = e; nblk++;
            for (uint32_t k = 0; k < w; ++k) preg[mems[k]] = uint8_t(chosen + k);
            if (chosen + w > max_reg) max_reg = chosen + w;
            return true;
        };
        for (uint32_t g = 0; g < nwg_grp; ++g) {
            uint16_t s = 0xFFFFu, e = 0;
            for (uint32_t k = 0; k < wg_grp_cnt[g]; ++k) { uint16_t v = wg_grp[g][k]; if (iv_s[v] < s) s = iv_s[v]; if (iv_e[v] > e) e = iv_e[v]; }
            if (!alloc_blk(s, e, wg_grp_cnt[g], 8u, (has_reg_reconfig && base_reg < 40u) ? 40u : base_reg, wg_grp[g])) return false;
        }
        auto sort_by_iv_s = [&](uint16_t* arr, uint32_t n, bool is_q) {
            for (uint32_t i = 1; i < n; ++i) {
                uint16_t key = arr[i], ks = is_q ? q_s[key] : iv_s[key];
                int32_t j = int32_t(i) - 1;
                while (j >= 0 && (is_q ? q_s[arr[j]] : iv_s[arr[j]]) > ks) { arr[j + 1] = arr[j]; j--; }
                arr[j + 1] = key;
            }
        };
        for (uint32_t q = 0; q < nquad; ++q) qord[q] = uint16_t(q);
        sort_by_iv_s(qord, nquad, true);
        uint32_t nblk_wg = nblk, max_reg_wg = max_reg;
        for (int attempt = 0; attempt < (nquad ? 2 : 1); ++attempt) {
            if (attempt == 1) {
                nblk = nblk_wg; max_reg = max_reg_wg;
                for (uint32_t v = 0; v < nvreg; ++v) {
                    if (!in_wg(uint16_t(v)) && preg[v] >= base_reg) { preg[v] = 0; preg_hi[v] = 0; }
                    q_lead[v] = 0xFFFFu;
                }
            } else {
                for (uint32_t pass = 0; pass < 2u; ++pass) {
                    uint32_t tw = (pass == 0u) ? 4u : 2u;
                    for (uint32_t i = 0; i < nquad; ++i) {
                        uint16_t qi = qord[i];
                        if (q_w[qi] != tw) continue;
                        uint32_t qmin = (stsm_hi && has_reg_reconfig && ((q_stsm >> qi) & 1ull) && base_reg < 40u) ? 40u : base_reg;
                        if (!alloc_blk(q_s[qi], q_e[qi], tw, tw, qmin, q_mem[qi]) &&
                            !(qmin > base_reg && alloc_blk(q_s[qi], q_e[qi], tw, tw, base_reg, q_mem[qi]))) {
                            for (uint32_t k = 0; k < tw; ++k) q_lead[q_mem[qi][k]] = 0xFFFFu;
                        }
                    }
                }
            }

            // 2) Linear scan over scalar (w=1) and 64-bit pair (w=2) intervals, backfilling around blocks
            uint16_t nord = 0;
            for (uint32_t v = 0; v < nvreg; ++v)
                if (iv_s[v] != 0xFFFFu && !preg[v] && !param_sg[v] && !(use_cb_params && param_cb[v]) &&
                    !bs_get(fused_p, v) && q_lead[v] == 0xFFFFu) ord[nord++] = uint16_t(v);
            sort_by_iv_s(ord, nord, false);

            bool ok_scan = true;
            for (uint32_t r = 0; r < 256u; ++r) reg_end[r] = 0;
            for (uint32_t i = 0; i < nord; ++i) {
                uint16_t v = ord[i], s = iv_s[v], e = iv_e[v];
                uint32_t w = is_64(vty[v]) ? 2u : 1u, r0 = (base_reg + w - 1u) & ~(w - 1u);
                uint32_t avoid_b4 = 0u, want_par = 2u, chosen = 0xFFFFu;
                if (w == 1u) {
                    uint32_t p1 = (peer[v] != 0xFFFFu && preg[peer[v]] >= base_reg) ? preg[peer[v]] : 0xFFFFu;
                    uint32_t p2 = (peer2[v] != 0xFFFFu && preg[peer2[v]] >= base_reg) ? preg[peer2[v]] : 0xFFFFu;
                    if (p1 != 0xFFFFu) avoid_b4 |= (1u << (p1 & 3u));
                    if (p2 != 0xFFFFu) avoid_b4 |= (1u << (p2 & 3u));
                    if (p1 != 0xFFFFu && (p2 == 0xFFFFu || ((p1 ^ p2) & 1u) == 0u)) want_par = (p1 ^ 1u) & 1u;
                    else if (p1 == 0xFFFFu && p2 != 0xFFFFu) want_par = (p2 ^ 1u) & 1u;
                    if (coal[v] != 0xFFFFu) {
                        uint16_t cv = coal[v]; uint32_t cr = preg[cv];
                        if (cr >= base_reg && cr < max_phys && !param_sg[cv] && q_lead[cv] == 0xFFFFu &&
                            reg_end[cr] == uint16_t(s + 1u) && !blk_hit(cr, 1u, s, e)) chosen = cr;
                    }
                }
                for (uint32_t pass = 0; pass < (avoid_b4 ? 2u : 1u) && chosen == 0xFFFFu; ++pass) {
                    uint32_t rlim = (pass == 0u && avoid_b4 && max_reg > r0) ? max_reg : max_phys;
                    for (uint32_t r = r0; r + w <= rlim; r += w) {
                        if (pass == 0u && ((want_par < 2u && (r & 1u) != want_par) || (avoid_b4 & (1u << (r & 3u))))) continue;
                        bool ok = !blk_hit(r, w, s, e);
                        for (uint32_t k = 0; k < w && ok; ++k) if (reg_end[r + k] > s) ok = false;
                        if (ok) { chosen = r; break; }
                    }
                }
                if (chosen == 0xFFFFu) { ok_scan = false; break; }
                preg[v] = uint8_t(chosen);
                if (w == 2u) preg_hi[v] = uint8_t(chosen + 1u);
                for (uint32_t k = 0; k < w; ++k) reg_end[chosen + k] = uint16_t(e + 1u);
                if (chosen + w > max_reg) max_reg = chosen + w;
            }
            if (ok_scan) return true;
        }
        return false;
    }

    HD bool is_simple_loop_at(uint32_t h, uint32_t& out_l, uint32_t& out_m) const {
        if (!has_backedge) return false;
        uint32_t rh = rpos[h], nh = 0, l = 0;
        for (uint32_t ri = rh; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            if (bs_get(succ[b], h)) { nh++; l = b; }
        }
        if (nh != 1u || bb_end[l] == bb_start[l] || inst[bb_end[l] - 1u].op != OP_BRA) return false;
        uint32_t rl = rpos[l], m = 0xFFFFFFFFu, exits = 0;
        for (uint32_t ri = rh; ri <= rl; ++ri) {
            uint32_t b = rpo[ri];
            if (bs_get(bb_barrier, b)) return false;
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) if (inst[i].op == OP_RET) return false;
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            uint32_t in_cnt = 0;
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm)) {
                if (rpos[v] >= rh && rpos[v] <= rl) {
                    if (v != h && rpos[v] != ri + 1u) return false;
                    in_cnt++;
                } else {
                    if (m != 0xFFFFFFFFu && m != v) return false;
                    m = v; exits++;
                }
            }
            if (ri < rl && in_cnt != 1u) return false;
        }
        if (m == 0xFFFFFFFFu || rpos[m] <= rl || exits > 16u) return false;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            if (ri >= rh && ri <= rl) continue;
            uint32_t b = rpo[ri];
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm))
                if (rpos[v] > rh && rpos[v] <= rl) return false;
        }
        out_l = l; out_m = m;
        return true;
    }
};

} // namespace gpukc
