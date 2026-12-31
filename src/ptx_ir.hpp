#pragma once
#include "defs.hpp"

namespace gpukc {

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
    OP_BRA, OP_BAR, OP_MEMBAR, OP_SHFL, OP_RET
};

enum SRegKind : uint8_t {
    SR_TID_X = 0, SR_TID_Y, SR_TID_Z,
    SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z,
    SR_NTID_X, SR_NTID_Y, SR_NTID_Z,
    SR_NCTAID_X, SR_NCTAID_Y, SR_NCTAID_Z,
    SR_LANEID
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
    Opnd     src[4];
    uint16_t vec[4];
};

struct RegGrp { uint32_t name_off, name_len; uint16_t base, cnt; uint8_t ty; };
struct SymDef { uint32_t name_off, name_len, off, size; };

struct PtxIr {
    const char* text;
    uint32_t    tlen, pos, line, err_det;

    char           entry_name[64];
    uint8_t        num_params, nshared, ngrp, has_backedge, has_barrier, uses_tid;
    uint16_t       param_bytes, nvreg, nlabel, nbb, ninst, rpo_n;
    uint32_t       shared_bytes, num_barriers, max_reg;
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
            uint16_t a_peer[MAX_VREGS], a_ord[MAX_VREGS], a_rend[256];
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
    HD_FAST bool can_fuse_setp(uint32_t ii, uint32_t bb_e, bool (*clobbers)(const Inst&)) const {
        const Inst& in = inst[ii];
        if (in.dst.kind != OK_REG || use_cnt[in.dst.id] != 1u || def_cnt[in.dst.id] != 1u) return false;
        uint16_t d = in.dst.id;
        for (uint32_t k = ii + 1u; k < bb_e; ++k) {
            const Inst& nk = inst[k];
            if ((nk.op == OP_BRA && nk.pred_vid == d) ||
                (nk.op == OP_SELP && nk.pred_vid == 0xFFFFu && nk.src[2].kind == OK_REG && nk.src[2].id == d && !nk.src[2].neg) ||
                (nk.op == OP_SETP && nk.pred_vid == 0xFFFFu && nk.src_ty != 0 && nk.nsrc >= 3 && !is_64(nk.ty) && nk.src[2].kind == OK_REG && nk.src[2].id == d && !nk.src[2].neg))
                return true;
            if (clobbers(nk)) return false;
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

    HD_FAST bool read_tok(uint32_t& off, uint32_t& len) {
        skip_ws();
        off = pos;
        while (pos < tlen && (is_id(text[pos]) || text[pos] == '.')) pos++;
        len = pos - off;
        return len > 0;
    }

    HD_FAST bool read_ident(uint32_t& off, uint32_t& len) {
        skip_ws();
        off = pos;
        while (pos < tlen && is_id(text[pos])) pos++;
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

    HD_FAST bool parse_u64(uint64_t& out, bool& is_flt_hex) {
        skip_ws(); is_flt_hex = false;
        if (pos >= tlen) return false;
        bool neg = false;
        if (text[pos] == '-') { neg = true; pos++; }
        else if (text[pos] == '+') pos++;
        if (pos >= tlen || !is_dig(text[pos])) return false;
        uint64_t v = 0;
        if (text[pos] == '0' && pos + 1 < tlen && (text[pos + 1] == 'x' || text[pos + 1] == 'X' || text[pos + 1] == 'f' || text[pos + 1] == 'F' || text[pos + 1] == 'd' || text[pos + 1] == 'D')) {
            char tag = text[pos + 1];
            is_flt_hex = (tag == 'f' || tag == 'F' || tag == 'd' || tag == 'D');
            pos += 2;
            while (pos < tlen && is_hex(text[pos])) { v = (v << 4) | hex_v(text[pos++]); }
        } else {
            while (pos < tlen && is_dig(text[pos])) v = v * 10 + uint64_t(text[pos++] - '0');
        }
        while (pos < tlen && (text[pos] == 'U' || text[pos] == 'u' || text[pos] == 'L' || text[pos] == 'l')) pos++;
        if (pos < tlen && text[pos] == '.') return false; // reject decimal float literals cleanly
        out = neg ? uint64_t(-int64_t(v)) : v;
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
        static constexpr const char* SR[13] = {
            "%tid.x","%tid.y","%tid.z","%ctaid.x","%ctaid.y","%ctaid.z",
            "%ntid.x","%ntid.y","%ntid.z","%nctaid.x","%nctaid.y","%nctaid.z","%laneid"
        };
        for (uint32_t i = 0; i < 13u; ++i)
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
                    uint64_t a = 1; bool fh; if (!parse_u64(a, fh)) return GPUKC_ERR_PARSE;
                    align = uint32_t(a);
                } else {
                    uint8_t t = parse_ty(text + o + 1, l - 1);
                    if (t != T_NONE) ety = t;
                }
            } else break;
        }
        uint32_t no, nl;
        if (!read_ident(no, nl)) return GPUKC_ERR_PARSE;
        uint64_t cnt = 1;
        if (eat_ch('[')) {
            if (peek_ch(']')) cnt = 0;
            else { bool fh; if (!parse_u64(cnt, fh)) return GPUKC_ERR_PARSE; }
            if (!eat_ch(']')) return GPUKC_ERR_PARSE;
        }
        if (!eat_ch(';')) return GPUKC_ERR_PARSE;
        uint32_t esz = ty_bytes(uint8_t(ety));
        if (align < esz) align = esz;
        if (nshared >= MAX_SHARED) return GPUKC_ERR_OUT_OF_SCRATCH;
        uint32_t off = (shared_bytes + align - 1u) & ~(align - 1u);
        uint32_t sz = uint32_t(cnt) * esz;
        shared[nshared++] = {no, nl, off, sz};
        shared_bytes = off + sz;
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
            if (!read_ident(no, nl)) return GPUKC_ERR_PARSE;
            uint32_t cnt = 1;
            if (eat_ch('<')) {
                uint64_t c = 0; bool fh;
                if (!parse_u64(c, fh) || !eat_ch('>')) return GPUKC_ERR_PARSE;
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
            if (!read_ident(o, l)) return GPUKC_ERR_PARSE;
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
                uint64_t off = 0; bool fh;
                if (!parse_u64(off, fh)) return GPUKC_ERR_PARSE;
                op.lo = neg ? uint32_t(-int32_t(off)) : uint32_t(off);
            }
            if (!eat_ch(']')) return GPUKC_ERR_PARSE;
            return GPUKC_OK;
        }
        if (text[pos] == '!') { op.neg = 1; pos++; skip_ws(); }
        else if (text[pos] == '-' && pos + 1 < tlen && !is_dig(text[pos + 1])) { op.neg = 1; pos++; skip_ws(); }

        if (text[pos] == '-' || text[pos] == '+' || is_dig(text[pos])) {
            uint64_t v = 0; bool fh = false;
            if (!parse_u64(v, fh)) return GPUKC_ERR_PARSE;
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
                        uint64_t a; bool fh; if (!parse_u64(a, fh)) return GPUKC_ERR_PARSE;
                        if (!is_ptr && a > 0 && a <= 64u) align = uint32_t(a);
                    } else { uint8_t t = parse_ty(text + o + 1, l - 1); if (t != T_NONE) ty = t; }
                } else break;
            }
            uint32_t no, nl;
            if (!read_ident(no, nl)) return GPUKC_ERR_PARSE;
            uint64_t cnt = 1;
            if (eat_ch('[')) { bool fh; if (!parse_u64(cnt, fh) || !eat_ch(']')) return GPUKC_ERR_PARSE; }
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
            if (!read_ident(po, pl)) return GPUKC_ERR_PARSE;
            int32_t pv = find_vreg(text + po, pl);
            if (pv < 0) return GPUKC_ERR_PARSE;
            in.pred_vid = uint16_t(pv);
        }

        uint32_t mo, ml;
        if (!read_tok(mo, ml)) return GPUKC_ERR_PARSE;
        const char* ms = text + mo;

        // Split opcode.mod1.mod2... into parts
        uint32_t ps[8], pl[8], np = 0, i = 0;
        while (i < ml && np < 8) {
            uint32_t s = i;
            while (i < ml && ms[i] != '.') i++;
            ps[np] = s; pl[np] = i - s; np++;
            if (i < ml && ms[i] == '.') i++;
        }
        auto part = [&](uint32_t k, const char* lit) -> bool { return k < np && sv_eq(ms + ps[k], pl[k], lit); };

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
            if (!hit) bad_mod = true;
        }
        in.ty = types[0];
        in.src_ty = (nty >= 2) ? types[1] : types[0];
        in.flags = (has_sat ? 1u : 0u) | (uint16_t(rnd_m) << 1) | (has_rnd ? 8u : 0u) | (has_approx ? 16u : 0u);

        static constexpr const char* OP_NM[37] = {
            "mov","add","sub","mul","mad","fma","div","rem","and","or","xor","not","shl","shr",
            "min","max","abs","neg","rcp","sqrt","rsqrt","sin","cos","ex2","lg2",
            "popc","brev","clz","bfi","bfe","cvt","setp","selp","bra","membar","shfl","ret"
        };
        static constexpr uint8_t OP_ID[37] = {
            OP_MOV,OP_ADD,OP_SUB,OP_MUL,OP_MAD,OP_FMA,OP_DIV,OP_REM,OP_AND,OP_OR,OP_XOR,OP_NOT,OP_SHL,OP_SHR,
            OP_MIN,OP_MAX,OP_ABS,OP_NEG,OP_RCP,OP_SQRT,OP_RSQRT,OP_SIN,OP_COS,OP_EX2,OP_LG2,
            OP_POPC,OP_BREV,OP_CLZ,OP_BFI,OP_BFE,OP_CVT,OP_SETP,OP_SELP,OP_BRA,OP_MEMBAR,OP_SHFL,OP_RET
        };
        if      (part(0, "cvta"))   in.op = (space == 2) ? OP_CVTA_SHARED : OP_CVTA_GLOBAL;
        else if (part(0, "ld"))     in.op = (space == 3) ? OP_LD_PARAM : (space == 2 ? OP_LD_SHARED : (space == 1 ? OP_LD_GLOBAL : OP_NOP));
        else if (part(0, "st"))     in.op = (space == 2) ? OP_ST_SHARED : (space == 1 ? OP_ST_GLOBAL : OP_NOP);
        else if (part(0, "atom") || part(0, "red")) in.op = (space == 2) ? OP_ATOM_SHARED : OP_ATOM_GLOBAL;
        else if (part(0, "bar") || part(0, "barrier")) { in.op = OP_BAR; has_barrier = 1; num_barriers = 1; }
        else if (part(0, "exit"))   in.op = OP_RET;
        else {
            for (uint32_t j = 0; j < 37u; ++j) if (part(0, OP_NM[j])) { in.op = OP_ID[j]; break; }
            if (in.op == OP_MUL || in.op == OP_MAD) in.sub = mul_m;
            else if (in.op == OP_SETP) { in.sub = cmp_cc; in.src_ty = cmp_bool; }
            else if (in.op == OP_SHFL) in.sub = sh_m;
        }
        if (in.op == OP_NOP || bad_mod) { err_det = (line << 16) | (fnv1a(ms, ml) & 0xFFFFu); return GPUKC_ERR_UNSUPPORTED_OP; }

        GpukcStatus st = GPUKC_OK;
        bool is_red = part(0, "red");
        if (in.op == OP_RET || in.op == OP_MEMBAR) {
            if (!eat_ch(';')) st = GPUKC_ERR_PARSE;
        } else if (in.op == OP_BAR) {
            if (!peek_ch(';')) { st = parse_opnd(in.src[0], false, false); in.nsrc = 1; }
            if (st == GPUKC_OK && (eat_ch(',') || (in.nsrc == 1 && (in.src[0].kind != OK_IMM32 || in.src[0].lo != 0)))) st = GPUKC_ERR_UNSUPPORTED_OP;
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
        } else if (in.op == OP_BRA) {
            st = parse_opnd(in.src[0], false, true); in.nsrc = 1;
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
        } else if (in.op == OP_LD_PARAM || in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) {
            if (in.op == OP_LD_PARAM && vwidth > 1) return GPUKC_ERR_UNSUPPORTED_OP;
            in.sub = vwidth;
            if (vwidth > 1) st = parse_vec(in.vec, vwidth, true);
            else st = parse_opnd(in.dst, false, false);
            if (st == GPUKC_OK) { if (!eat_ch(',')) return GPUKC_ERR_PARSE; st = parse_opnd(in.src[0], true, false); in.nsrc = 1; }
            if (st == GPUKC_OK && in.op == OP_LD_PARAM && in.src[0].kind != OK_PARAM) st = GPUKC_ERR_UNSUPPORTED_OP;
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
        } else if (in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) {
            in.sub = vwidth;
            st = parse_opnd(in.src[0], true, false); in.nsrc = 1;
            if (st == GPUKC_OK) {
                if (!eat_ch(',')) return GPUKC_ERR_PARSE;
                if (vwidth > 1) st = parse_vec(in.vec, vwidth, false);
                else { st = parse_opnd(in.src[1], false, false); in.nsrc = 2; }
            }
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
        } else if (in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED) {
            if (!has_at) return GPUKC_ERR_UNSUPPORTED_OP;
            in.sub = at_op;
            if (!is_red) { st = parse_opnd(in.dst, false, false); if (st == GPUKC_OK && !eat_ch(',')) return GPUKC_ERR_PARSE; }
            if (st == GPUKC_OK) st = parse_opnd(in.src[0], true, false);
            if (st == GPUKC_OK && !eat_ch(',')) return GPUKC_ERR_PARSE;
            if (st == GPUKC_OK) st = parse_opnd(in.src[1], false, false);
            in.nsrc = 2;
            if (st == GPUKC_OK && at_op == AT_CAS) {
                if (!eat_ch(',')) return GPUKC_ERR_PARSE;
                st = parse_opnd(in.src[2], false, false);
                in.nsrc = 3;
            }
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
        } else {
            // General: dst[|dst_pred], src0 [, src1 [, src2 [, src3]]]
            st = parse_opnd(in.dst, false, false);
            if (st == GPUKC_OK && eat_ch('|')) {
                Opnd dp; st = parse_opnd(dp, false, false);
                if (st == GPUKC_OK && dp.kind == OK_REG) in.dst_pred = dp.id;
            }
            while (st == GPUKC_OK && eat_ch(',')) {
                if (in.nsrc >= 4) return GPUKC_ERR_PARSE;
                st = parse_opnd(in.src[in.nsrc++], false, false);
            }
            if (st == GPUKC_OK && !eat_ch(';')) st = GPUKC_ERR_PARSE;
            if (st == GPUKC_OK) {
                uint8_t min_s = 1;
                if (in.op == OP_BFI) min_s = 4;
                else if (in.op == OP_MAD || in.op == OP_FMA || in.op == OP_BFE || in.op == OP_SELP || in.op == OP_SHFL || (in.op == OP_SETP && in.src_ty)) min_s = 3;
                else if (in.op == OP_ADD || in.op == OP_SUB || in.op == OP_MUL || in.op == OP_DIV || in.op == OP_REM ||
                         in.op == OP_AND || in.op == OP_OR || in.op == OP_XOR || in.op == OP_SHL || in.op == OP_SHR ||
                         in.op == OP_MIN || in.op == OP_MAX || in.op == OP_SETP) min_s = 2;
                if (in.nsrc < min_s) st = GPUKC_ERR_PARSE;
            }
        }
        // Reject unsupported (op, type, modifier) combinations explicitly (zero silent miscompiles)
        if (st == GPUKC_OK) {
            bool sub32 = (in.ty >= T_U8 && in.ty <= T_F16);
            if (in.ty == T_F16 || in.src_ty == T_F16) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if ((has_cmp && in.op != OP_SETP) || (in.op == OP_SETP && !has_cmp)) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if ((has_sh && in.op != OP_SHFL) || (in.op == OP_SHFL && !has_sh)) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (has_mul_m && in.op != OP_MUL && in.op != OP_MAD) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (has_at && in.op != OP_ATOM_GLOBAL && in.op != OP_ATOM_SHARED && !(in.op == OP_SETP && cmp_bool)) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (vwidth > 1 && in.op != OP_LD_GLOBAL && in.op != OP_ST_GLOBAL && in.op != OP_LD_SHARED && in.op != OP_ST_SHARED) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if ((in.flags & 1u) && !(in.op == OP_CVT && in.ty == T_F32)) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (has_rnd && rnd_m != RND_RN && in.op != OP_CVT) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (in.op == OP_SETP && in.dst_pred != 0xFFFFu) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (in.op == OP_MAD && in.sub == MUL_HI) st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (sub32 && in.op != OP_LD_GLOBAL && in.op != OP_ST_GLOBAL && in.op != OP_LD_SHARED && in.op != OP_ST_SHARED && in.op != OP_LD_PARAM && in.op != OP_MOV && in.op != OP_CVT)
                st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (in.op == OP_CVT && has_rnd && !is_f(in.ty) && is_f(in.src_ty) && rnd_m != RND_RZ)
                st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (in.op == OP_CVT && has_rnd && is_f(in.ty) && !is_f(in.src_ty) && rnd_m != RND_RN)
                st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (in.op == OP_CVT && ((is_64(in.ty) && is_f(in.src_ty)) || (is_f(in.ty) && is_64(in.src_ty))))
                st = GPUKC_ERR_UNSUPPORTED_OP;
            else if (in.op == OP_CVT && ((in.ty >= T_U8 && in.ty <= T_B16) || (in.src_ty >= T_U8 && in.src_ty <= T_B16)) && (is_f(in.ty) || is_f(in.src_ty)))
                st = GPUKC_ERR_UNSUPPORTED_OP;
        }
        if (st != GPUKC_OK) { err_det = (line << 16) | uint32_t(in.op); return st; }
        ninst++;
        return GPUKC_OK;
    }

    HD_STAGE GpukcStatus parse(const uint8_t* bytes, uint32_t size) {
        text = reinterpret_cast<const char*>(bytes); tlen = size; pos = 0; line = 1; err_det = 0;
        mem_zero(entry_name, sizeof(entry_name));
        num_params = nshared = ngrp = has_backedge = has_barrier = uses_tid = 0;
        param_bytes = nvreg = nlabel = nbb = ninst = rpo_n = 0;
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
                if (!read_ident(eo, el) || el >= 64u) { err_det = line << 16; return GPUKC_ERR_PARSE; }
                for (uint32_t i = 0; i < el; ++i) entry_name[i] = text[eo + i];
                entry_name[el] = 0;
                GpukcStatus st = parse_entry_params();
                if (st != GPUKC_OK) { err_det = line << 16; return st; }
                // Skip optional .maxntid/.reqntid/.minnctapersm directives before '{'
                while (!peek_ch('{') && pos < tlen) {
                    if (text[pos] == ';') { pos++; break; }
                    pos++;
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
            if (text[pos] != '@' && read_tok(lo, ll) && eat_ch(':')) {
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

        // Resolve branch targets & verify labels
        for (uint32_t i = 0; i < ninst; ++i) {
            if (inst[i].op == OP_BRA) {
                uint16_t li = inst[i].src[0].id;
                if (li >= nlabel || lbl_bb[li] == 0xFFFFu) { err_det = (i << 16) | 0xEEu; return GPUKC_ERR_PARSE; }
                inst[i].src[0].id = lbl_bb[li];
            }
        }
        return build_cfg();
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

    HD_STAGE GpukcStatus build_cfg() {
        for (uint32_t k = 0; k < nshared; ++k) if (shared[k].size == 0) shared[k].off = (shared_bytes + 15u) & ~15u;
        compute_cfg();
        opt_ir();
        return GPUKC_OK;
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
        if ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) && in.sub > 1)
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
        if (in.op == OP_ST_SHARED) return 4;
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
                if ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) && in.sub > 1)
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) in.vec[k] = alias[in.vec[k]];
            }
            if (di != i) inst[di] = in;
            di++;
        }
        bb_end[b] = uint16_t(di);
    }

    HD_STAGE void sched_region(uint32_t rs, uint32_t re, uint16_t term_pred) {
        uint32_t n = re - rs;
        if (n < 3u || n > 128u) return;
        auto& adj = s_adj; auto& raw_e = s_raw; auto& indeg = s_indeg; auto& h = s_h; auto& est = s_est;
        auto& rem_use = s_rem; auto& lat = s_lat; auto& is_ld = s_isld; auto& order = s_ord;
        for (uint32_t i = 0; i < n; ++i) {
            adj[i][0] = adj[i][1] = raw_e[i][0] = raw_e[i][1] = 0; indeg[i] = est[i] = rem_use[i] = 0;
            const Inst& in = inst[rs + i];
            lat[i] = inst_lat(in);
            is_ld[i] = (in.op == OP_LD_GLOBAL) ? uint8_t(0x80u | in.sub) : ((in.op == OP_LD_SHARED) ? uint8_t(in.sub) : 0u);
            h[i] = (term_pred != 0xFFFFu && in.dst.kind == OK_REG && in.dst.id == term_pred) ? 0u
                 : uint16_t(lat[i] + (in.op == OP_LD_PARAM ? 24u : 0u));
        }
        auto add_edge = [&](uint32_t a, uint32_t b, bool raw_ld) {
            uint64_t bit = 1ull << (b & 63u);
            if (!(adj[a][b >> 6] & bit)) { adj[a][b >> 6] |= bit; indeg[b]++; }
            if (raw_ld && !(raw_e[a][b >> 6] & bit)) { raw_e[a][b >> 6] |= bit; rem_use[a]++; }
        };
        uint16_t rdi[10], wri[5], rdj[10], wrj[5];
        uint8_t nrdi, nwri, nrdj, nwrj;
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t mi = inst_rw(inst[rs + i], rdi, wri, nrdi, nwri);
            for (uint32_t j = i + 1u; j < n; ++j) {
                uint8_t mj = inst_rw(inst[rs + j], rdj, wrj, nrdj, nwrj);
                bool raw = false, dep = false;
                for (uint8_t a = 0; a < nwri && !raw; ++a)
                    for (uint8_t b = 0; b < nrdj; ++b) if (wri[a] == rdj[b]) { raw = true; break; }
                if (!raw) {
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
        // Backward critical-path height
        for (int32_t i = int32_t(n) - 1; i >= 0; --i) {
            uint16_t best = h[i];
            for (uint32_t w = 0; w < 2u; ++w) {
                uint64_t m = adj[i][w];
                while (m) {
                    uint32_t b = ctz64(m); m &= m - 1;
                    uint32_t j = (w << 6) | b;
                    uint16_t cand = uint16_t(h[j] + lat[i]);
                    if (cand > best) best = cand;
                }
            }
            h[i] = best;
        }
        // Forward list scheduling with live-load pressure throttle
        uint64_t rdy[2] = {0, 0};
        for (uint32_t i = 0; i < n; ++i) if (!indeg[i]) rdy[i >> 6] |= (1ull << (i & 63u));
        uint16_t cur = 0, inflight_g = 0, inflight_s = 0;
        for (uint32_t step = 0; step < n; ++step) {
            uint32_t pick = 0xFFFFFFFFu;
            bool thr_s = (inflight_s >= 10u), thr_g = (inflight_g >= 12u);
            auto try_pick = [&](bool only_ready_now, bool skip_thr) -> uint32_t {
                uint32_t bp = 0xFFFFFFFFu;
                for (uint32_t w = 0; w < 2u; ++w) {
                    uint64_t m = rdy[w];
                    while (m) {
                        uint32_t b = ctz64(m); m &= m - 1;
                        uint32_t i = (w << 6) | b;
                        if (skip_thr && is_ld[i] && ((!(is_ld[i] & 0x80u) && thr_s) || ((is_ld[i] & 0x80u) && thr_g))) continue;
                        if (only_ready_now && est[i] > cur) continue;
                        if (bp == 0xFFFFFFFFu ||
                            (!only_ready_now && est[i] < est[bp]) ||
                            ((only_ready_now || est[i] == est[bp]) && (h[i] > h[bp] || (h[i] == h[bp] && i < bp))))
                            bp = i;
                    }
                }
                return bp;
            };
            if (thr_s || thr_g) pick = try_pick(true, true);
            if (pick == 0xFFFFFFFFu && (thr_s || thr_g)) pick = try_pick(false, true);
            if (pick == 0xFFFFFFFFu) pick = try_pick(true, false);
            if (pick == 0xFFFFFFFFu) pick = try_pick(false, false);
            if (est[pick] > cur) cur = est[pick];
            rdy[pick >> 6] &= ~(1ull << (pick & 63u));
            order[step] = uint8_t(pick);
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
                    uint32_t b = ctz64(m); m &= m - 1;
                    uint32_t j = (w << 6) | b;
                    uint16_t ne = uint16_t(cur + lat[pick]);
                    if (ne > est[j]) est[j] = ne;
                    if (--indeg[j] == 0) rdy[j >> 6] |= (1ull << (j & 63u));
                }
            }
            cur++;
        }
        bool changed = false;
        for (uint32_t i = 0; i < n; ++i) if (order[i] != i) { changed = true; break; }
        if (!changed) return;
        for (uint32_t i = 0; i < n; ++i) {
            if (order[i] == i || order[i] == 0xFFu) continue;
            Inst saved = inst[rs + i];
            uint32_t cur_i = i;
            for (;;) {
                uint32_t nxt = order[cur_i];
                order[cur_i] = 0xFFu;
                if (nxt == i) { inst[rs + cur_i] = saved; break; }
                inst[rs + cur_i] = inst[rs + nxt];
                cur_i = nxt;
            }
        }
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
                    if (in.op == OP_MOV && in.src[0].kind == OK_REG && !in.src[0].neg && !is_64(in.ty) && in.ty != T_PRED && o_isimm[in.src[0].id]) {
                        in.src[0] = {OK_IMM32, 0, 0, o_imm[in.src[0].id], 0};
                    }
                    if ((in.op == OP_CVTA_GLOBAL || in.op == OP_MOV) && in.dst.kind == OK_REG && in.src[0].kind == OK_REG && !in.src[0].neg) {
                        uint16_t d = in.dst.id, s = alias[in.src[0].id];
                        if (d != s && dcnt[d] == 1u && dcnt[s] == 1u && dbb[s] == 0u && is_64(vty[d]) == is_64(vty[s])) {
                            alias[d] = s; in.op = OP_NOP; any_alias = true;
                        }
                    }
                    if (in.op == OP_SHFL && in.src[2].kind == OK_REG && o_isimm[in.src[2].id]) {
                        in.src[2] = {OK_IMM32, 0, 0, o_imm[in.src[2].id], 0};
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
                for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                    Inst& in = inst[i];
                    if (in.op == OP_MOV && in.pred_vid == 0xFFFFu && in.dst.kind == OK_REG && o_isimm[in.dst.id] && use_cnt[in.dst.id] == 0u) {
                        in.op = OP_NOP; chg = true; continue;
                    }
                    if (in.pred_vid != 0xFFFFu || in.ty != T_PRED || (in.op != OP_AND && in.op != OP_OR && in.op != OP_XOR)) continue;
                    if (in.src[0].kind != OK_REG || in.src[1].kind != OK_REG || in.src[0].neg || in.src[1].neg || in.dst.kind != OK_REG) continue;
                    uint16_t p0 = in.src[0].id, p1 = in.src[1].id;
                    for (int32_t k = int32_t(i) - 1; k >= int32_t(bb_start[b]); --k) {
                        Inst& sp = inst[k];
                        if (sp.op != OP_SETP || sp.pred_vid != 0xFFFFu || sp.src_ty != 0 || sp.dst.kind != OK_REG) continue;
                        uint16_t pd = sp.dst.id;
                        if ((pd != p0 && pd != p1) || dcnt[pd] != 1u || use_cnt[pd] != 1u) continue;
                        uint16_t other = (pd == p0) ? p1 : p0;
                        if (other == pd || other == in.dst.id) continue;
                        bool ok = true;
                        for (uint32_t m = uint32_t(k) + 1u; m < i && ok; ++m) {
                            inst_rw(inst[m], rd, wr, nrd, nwr);
                            for (uint8_t j = 0; j < nwr; ++j) if (wr[j] == other || wr[j] == in.dst.id) ok = false;
                            for (uint8_t j = 0; j < nrd; ++j) if (rd[j] == in.dst.id) ok = false;
                        }
                        if (!ok) continue;
                        sp.dst = in.dst;
                        sp.src_ty = (in.op == OP_AND) ? 1u : (in.op == OP_OR ? 2u : 3u);
                        sp.src[2] = {OK_REG, 0, other, 0, 0};
                        sp.nsrc = 3;
                        in.op = OP_NOP; chg = true;
                        break;
                    }
                }
                if (chg) compact_bb(b);
            }
            // 1b. Sound 16-byte aligned LDS.128 / ds_load_b128 coalescing
            auto& align16 = o_a16;
            for (uint32_t v = 0; v < nvreg; ++v) align16[v] = 0;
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
                    else if (in.op == OP_MUL && in.sub == MUL_LO && in.src[1].kind == OK_IMM32 && (in.src[1].lo & 15u) == 0) align16[in.dst.id] = 1;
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
                        if (nj.op == OP_ST_SHARED || nj.op == OP_BAR || nj.op == OP_MEMBAR || nj.op == OP_ATOM_SHARED) break;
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
                    // Verify none of dv[1..3] are read/written before their original load (e.g. across loop wraparound)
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
        // 2. Local basic-block list scheduler
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri], s = bb_start[b], e = bb_end[b], cur = s;
            while (cur < e) {
                uint32_t rs = cur;
                while (cur < e) {
                    const Inst& in = inst[cur];
                    if (in.op == OP_BRA || in.op == OP_RET || in.op == OP_BAR ||
                        in.op == OP_MEMBAR || in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED || in.op == OP_SHFL)
                        break;
                    cur++;
                }
                uint16_t tp = (cur < e && inst[cur].op == OP_BRA && inst[cur].pred_vid != 0xFFFFu) ? inst[cur].pred_vid : 0xFFFFu;
                for (uint32_t p = rs; p < cur; p += 128u) {
                    uint32_t pe = (p + 128u < cur) ? (p + 128u) : cur;
                    sched_region(p, pe, pe == cur ? tp : 0xFFFFu);
                }
                if (cur < e) cur++;
            }
        }
    }

    HD_STAGE bool alloc_regs(uint32_t base_reg, uint32_t max_phys, bool use_sg_params = false, bool use_cb_params = false,
                             const uint8_t* tid_reg = nullptr, const uint8_t* ctaid_sg = nullptr) {
        for (uint32_t v = 0; v < nvreg; ++v) { use_cnt[v] = def_cnt[v] = 0; preg[v] = preg_hi[v] = param_sg[v] = 0; }
        uint32_t nw = (nvreg + 63u) >> 6;
        for (uint32_t b = 0; b < nbb; ++b)
            for (uint32_t w = 0; w < nw; ++w) bb_use[b][w] = bb_def[b][w] = live_in[b][w] = live_out[b][w] = 0;

        uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            uint64_t *u = bb_use[b], *d = bb_def[b];
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                inst_rw(inst[i], rd, wr, nrd, nwr);
                for (uint8_t k = 0; k < nrd; ++k) { uint16_t v = rd[k]; if (v < nvreg) { use_cnt[v]++; if (!bs_get(d, v)) bs_set(u, v); } }
                for (uint8_t k = 0; k < nwr; ++k) { uint16_t v = wr[k]; if (v < nvreg) { def_cnt[v]++; bs_set(d, v); } }
            }
        }

        // Iterative backward liveness
        bool chg = true;
        for (uint32_t iter = 0; chg && iter < 64u; ++iter) {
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

        // Build live intervals in RPO linear order
        for (uint32_t v = 0; v < nvreg; ++v) { iv_s[v] = 0xFFFFu; iv_e[v] = 0; }
        auto touch = [&](uint16_t v, uint16_t p) {
            if (v >= nvreg) return;
            if (p < iv_s[v]) iv_s[v] = p;
            if (p > iv_e[v]) iv_e[v] = p;
        };
        uint16_t lin = 0;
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
                inst_rw(inst[i], rd, wr, nrd, nwr);
                for (uint8_t k = 0; k < nrd; ++k) touch(rd[k], lin);
                for (uint8_t k = 0; k < nwr; ++k) touch(wr[k], lin);
            }
        }

        // live_in/live_out are dead now -> reuse union storage for linear scan
        auto& q_lead = a_qlead; auto& q_idx = a_qidx; auto& q_mem = a_qmem;
        auto& peer = a_peer; auto& ord = a_ord; auto& reg_end = a_rend;
        uint32_t nquad = 0;
        for (uint32_t v = 0; v < nvreg; ++v) { q_lead[v] = 0xFFFFu; q_idx[v] = 0xFFFFu; peer[v] = 0xFFFFu; }
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                const Inst& in = inst[i];
                if ((in.op == OP_LD_SHARED || in.op == OP_LD_GLOBAL) && in.sub == 4u && ty_bytes(in.ty) == 4u && nquad < 64u) {
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        uint16_t vv = in.vec[k];
                        if (vv >= nvreg || is_64(vty[vv]) || def_cnt[vv] != 1u || q_lead[vv] != 0xFFFFu || iv_s[vv] == 0xFFFFu) { ok = false; break; }
                        for (int m = 0; m < k; ++m) if (in.vec[m] == vv) ok = false;
                    }
                    if (ok) {
                        uint16_t ld = in.vec[0]; q_idx[ld] = uint16_t(nquad);
                        for (int k = 0; k < 4; ++k) {
                            uint16_t vv = in.vec[k]; q_lead[vv] = ld; q_mem[nquad][k] = vv;
                            if (iv_s[vv] < iv_s[ld]) iv_s[ld] = iv_s[vv];
                            if (iv_e[vv] > iv_e[ld]) iv_e[ld] = iv_e[vv];
                        }
                        nquad++;
                    }
                }
                if (use_cb_params && (in.op == OP_FMA || in.op == OP_MAD || in.op == OP_ADD || in.op == OP_SUB || in.op == OP_MUL)) {
                    uint16_t r0 = (in.src[0].kind == OK_REG && !param_cb[in.src[0].id]) ? in.src[0].id : 0xFFFFu;
                    uint16_t r1 = (in.nsrc > 1 && in.src[1].kind == OK_REG && !param_cb[in.src[1].id]) ? in.src[1].id : 0xFFFFu;
                    uint16_t r2 = (in.nsrc > 2 && in.src[2].kind == OK_REG && !param_cb[in.src[2].id]) ? in.src[2].id : 0xFFFFu;
                    if (r0 != 0xFFFFu && r1 != 0xFFFFu && r0 != r1) { if (peer[r1] == 0xFFFFu) peer[r1] = r0; if (peer[r0] == 0xFFFFu) peer[r0] = r1; }
                    if (r0 != 0xFFFFu && r2 != 0xFFFFu && r0 != r2) { if (peer[r2] == 0xFFFFu) peer[r2] = r0; if (peer[r0] == 0xFFFFu) peer[r0] = r2; }
                    if (r1 != 0xFFFFu && r2 != 0xFFFFu && r1 != r2) { if (peer[r2] == 0xFFFFu) peer[r2] = r1; if (peer[r1] == 0xFFFFu) peer[r1] = r2; }
                }
            }
        }

        // Optional RDNA SGPR param/ctaid/uniform-SALU caching & direct tid.x/y/z binding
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
                            bool b64 = is_64(in.ty);
                            if (b64 && (sg & 1u)) sg++;
                            uint32_t need = b64 ? 2u : 1u;
                            if (sg + need <= 84u) { param_sg[d] = uint8_t(sg); sg += need; }
                        } else if (b == 0u && in.op == OP_MOV && in.src[0].kind == OK_SREG && !in.src[0].neg && !is_64(in.ty) && !is_64(vty[d])) {
                            uint16_t sr = in.src[0].id;
                            if (tid_reg && sr <= SR_TID_Z && tid_reg[sr]) preg[d] = tid_reg[sr];
                            else if (ctaid_sg && sr >= SR_CTAID_X && sr <= SR_CTAID_Z && ctaid_sg[sr - SR_CTAID_X]) param_sg[d] = ctaid_sg[sr - SR_CTAID_X];
                        } else if (sg < 84u && !is_64(in.ty) && !is_64(vty[d]) &&
                                   in.src[0].kind == OK_REG && !in.src[0].neg && param_sg[in.src[0].id]) {
                            if ((in.op == OP_SHL || (in.op == OP_SHR && !is_sgn(in.ty))) &&
                                in.src[1].kind == OK_IMM32 && !in.src[1].neg && in.src[1].lo < 32u)
                                param_sg[d] = uint8_t(sg++);
                            else if (in.op == OP_MUL && in.sub == MUL_LO && !is_f(in.ty) &&
                                     in.src[1].kind == OK_REG && !in.src[1].neg && param_sg[in.src[1].id])
                                param_sg[d] = uint8_t(sg++);
                        }
                    }
                }
            }
        }

        // Unified linear scan over scalar (w=1), 64-bit pair (w=2), and aligned quad (w=4) intervals
        uint16_t nord = 0;
        for (uint32_t v = 0; v < nvreg; ++v)
            if (iv_s[v] != 0xFFFFu && !preg[v] && !param_sg[v] && !(use_cb_params && param_cb[v]) &&
                (q_lead[v] == 0xFFFFu || q_idx[v] != 0xFFFFu))
                ord[nord++] = uint16_t(v);
        for (uint32_t i = 1; i < nord; ++i) {
            uint16_t key = ord[i], ks = iv_s[key];
            int32_t j = int32_t(i) - 1;
            while (j >= 0 && iv_s[ord[j]] > ks) { ord[j + 1] = ord[j]; j--; }
            ord[j + 1] = key;
        }

        for (uint32_t r = 0; r < 256u; ++r) reg_end[r] = 0;
        max_reg = base_reg;
        for (uint32_t i = 0; i < nord; ++i) {
            uint16_t v = ord[i], s = iv_s[v], e = iv_e[v];
            uint32_t w = (q_idx[v] != 0xFFFFu) ? 4u : (is_64(vty[v]) ? 2u : 1u);
            uint32_t r0 = (base_reg + w - 1u) & ~(w - 1u);
            uint32_t want_par = (w == 1u && peer[v] != 0xFFFFu && preg[peer[v]] >= base_reg) ? ((preg[peer[v]] ^ 1u) & 1u) : 2u;
            uint32_t chosen = 0xFFFFu;
            for (uint32_t pass = 0; pass < (want_par < 2u ? 2u : 1u) && chosen == 0xFFFFu; ++pass) {
                for (uint32_t r = r0; r + w <= max_phys; r += w) {
                    if (pass == 0u && want_par < 2u && (r & 1u) != want_par) continue;
                    bool ok = true;
                    for (uint32_t k = 0; k < w; ++k) if (reg_end[r + k] > s) { ok = false; break; }
                    if (ok) { chosen = r; break; }
                }
            }
            if (chosen == 0xFFFFu) return false;
            if (w == 4u) {
                for (uint32_t k = 0; k < 4u; ++k) { preg[q_mem[q_idx[v]][k]] = uint8_t(chosen + k); reg_end[chosen + k] = uint16_t(e + 1u); }
            } else {
                preg[v] = uint8_t(chosen);
                if (w == 2u) preg_hi[v] = uint8_t(chosen + 1u);
                for (uint32_t k = 0; k < w; ++k) reg_end[chosen + k] = uint16_t(e + 1u);
            }
            if (chosen + w > max_reg) max_reg = chosen + w;
        }
        return true;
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
