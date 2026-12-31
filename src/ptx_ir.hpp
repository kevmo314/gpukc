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

struct RegGrp { uint32_t name_off, name_len; uint16_t base, cnt; uint8_t ty, pad; };
struct SymDef { uint32_t name_off, name_len, off, size; };

struct PtxIr {
    const char* text;
    uint32_t    tlen, pos, line, err_det;

    char           entry_name[64];
    uint8_t        num_params, nshared, ngrp, has_backedge, has_barrier, uses_tid_x, uses_tid_yz, uses_ctaid;
    uint16_t       param_bytes, nvreg, nlabel, nbb, ninst, rpo_n;
    uint32_t       shared_bytes, num_barriers, max_reg;
    GpukcParamInfo params[GPUKC_MAX_PARAMS];
    uint32_t       param_noff[GPUKC_MAX_PARAMS], param_nlen[GPUKC_MAX_PARAMS];
    SymDef         shared[MAX_SHARED];
    RegGrp         grp[MAX_REG_GRPS];
    uint32_t       lbl_noff[MAX_LABELS], lbl_nlen[MAX_LABELS];
    uint16_t       lbl_bb[MAX_LABELS];

    uint8_t  vty[MAX_VREGS], preg[MAX_VREGS], preg_hi[MAX_VREGS];
    uint16_t use_cnt[MAX_VREGS], def_cnt[MAX_VREGS];
    Inst     inst[MAX_INSTS];

    uint16_t bb_start[MAX_BBS], bb_end[MAX_BBS], rpo[MAX_BBS], rpos[MAX_BBS];
    uint64_t succ[MAX_BBS][4], bb_barrier[4];
    uint64_t live_in[MAX_BBS][VREG_WORDS], live_out[MAX_BBS][VREG_WORDS];
    uint64_t bb_use[MAX_BBS][VREG_WORDS],  bb_def[MAX_BBS][VREG_WORDS];

    HD_FAST static bool is_64(uint8_t t)   { return t >= T_U64; }
    HD_FAST static bool is_f(uint8_t t)    { return t == T_F32 || t == T_F64 || t == T_F16; }
    HD_FAST static bool is_sgn(uint8_t t)  { return t == T_S8 || t == T_S16 || t == T_S32 || t == T_S64; }
    HD_FAST static uint32_t ty_bytes(uint8_t t) {
        if (t >= T_U64) return 8;
        if (t >= T_U32) return 4;
        if (t >= T_U16) return 2;
        return 1;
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
        if (n < 2) return T_NONE;
        if (sv_eq(s, n, "pred")) return T_PRED;
        if (sv_eq(s, n, "u8"))  return T_U8;
        if (sv_eq(s, n, "s8"))  return T_S8;
        if (sv_eq(s, n, "b8"))  return T_B8;
        if (sv_eq(s, n, "u16")) return T_U16;
        if (sv_eq(s, n, "s16")) return T_S16;
        if (sv_eq(s, n, "b16")) return T_B16;
        if (sv_eq(s, n, "f16")) return T_F16;
        if (sv_eq(s, n, "u32")) return T_U32;
        if (sv_eq(s, n, "s32")) return T_S32;
        if (sv_eq(s, n, "b32")) return T_B32;
        if (sv_eq(s, n, "f32")) return T_F32;
        if (sv_eq(s, n, "u64")) return T_U64;
        if (sv_eq(s, n, "s64")) return T_S64;
        if (sv_eq(s, n, "b64")) return T_B64;
        if (sv_eq(s, n, "f64")) return T_F64;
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
        if (sv_eq(s, n, "%tid.x"))    { uses_tid_x = 1; return SR_TID_X; }
        if (sv_eq(s, n, "%tid.y"))    { uses_tid_yz = 1; return SR_TID_Y; }
        if (sv_eq(s, n, "%tid.z"))    { uses_tid_yz = 1; return SR_TID_Z; }
        if (sv_eq(s, n, "%ctaid.x"))  { uses_ctaid = 1; return SR_CTAID_X; }
        if (sv_eq(s, n, "%ctaid.y"))  { uses_ctaid = 1; return SR_CTAID_Y; }
        if (sv_eq(s, n, "%ctaid.z"))  { uses_ctaid = 1; return SR_CTAID_Z; }
        if (sv_eq(s, n, "%ntid.x"))   return SR_NTID_X;
        if (sv_eq(s, n, "%ntid.y"))   return SR_NTID_Y;
        if (sv_eq(s, n, "%ntid.z"))   return SR_NTID_Z;
        if (sv_eq(s, n, "%nctaid.x")) return SR_NCTAID_X;
        if (sv_eq(s, n, "%nctaid.y")) return SR_NCTAID_Y;
        if (sv_eq(s, n, "%nctaid.z")) return SR_NCTAID_Z;
        if (sv_eq(s, n, "%laneid"))   return SR_LANEID;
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
            bool fh; if (!parse_u64(cnt, fh) || !eat_ch(']')) return GPUKC_ERR_PARSE;
        }
        eat_ch(';');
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
                cnt = uint32_t(c);
            }
            if (ngrp >= MAX_REG_GRPS || nvreg + cnt > MAX_VREGS) return GPUKC_ERR_OUT_OF_SCRATCH;
            uint16_t base = nvreg;
            grp[ngrp++] = {no, nl, base, uint16_t(cnt), ty, 0};
            for (uint32_t i = 0; i < cnt; ++i) vty[nvreg++] = ty;
            if (eat_ch(',')) continue;
            eat_ch(';'); break;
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
            op.kind = (op.hi != 0) ? OK_IMM64 : OK_IMM32;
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

    HD GpukcStatus parse_vec(uint16_t vec[4], uint32_t n) {
        if (!eat_ch('{')) return GPUKC_ERR_PARSE;
        for (uint32_t i = 0; i < n; ++i) {
            if (i && !eat_ch(',')) return GPUKC_ERR_PARSE;
            Opnd o; GpukcStatus st = parse_opnd(o, false, false);
            if (st != GPUKC_OK) return st;
            vec[i] = (o.kind == OK_REG) ? o.id : 0xFFFFu;
        }
        return eat_ch('}') ? GPUKC_OK : GPUKC_ERR_PARSE;
    }

    HD_STAGE GpukcStatus parse_entry_params() {
        if (!eat_ch('(')) return GPUKC_ERR_PARSE;
        uint32_t off = 0;
        while (!eat_ch(')')) {
            uint32_t o, l;
            if (!read_tok(o, l) || !sv_eq(text + o, l, ".param")) return GPUKC_ERR_PARSE;
            uint32_t align = 0; uint8_t ty = T_U32;
            while (pos < tlen) {
                skip_ws();
                if (pos < tlen && text[pos] == '.') {
                    read_tok(o, l);
                    if (sv_eq(text + o, l, ".align")) { uint64_t a; bool fh; if (!parse_u64(a, fh)) return GPUKC_ERR_PARSE; align = uint32_t(a); }
                    else { uint8_t t = parse_ty(text + o + 1, l - 1); if (t != T_NONE) ty = t; }
                } else break;
            }
            uint32_t no, nl;
            if (!read_ident(no, nl)) return GPUKC_ERR_PARSE;
            uint64_t cnt = 1;
            if (eat_ch('[')) { bool fh; if (!parse_u64(cnt, fh) || !eat_ch(']')) return GPUKC_ERR_PARSE; }
            uint32_t sz = ty_bytes(ty) * uint32_t(cnt);
            if (!align) align = ty_bytes(ty);
            off = (off + align - 1u) & ~(align - 1u);
            if (num_params >= GPUKC_MAX_PARAMS) return GPUKC_ERR_OUT_OF_SCRATCH;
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

        // Classify opcode & modifiers
        uint8_t space = 0, vwidth = 1, types[2] = {T_NONE, T_NONE}, nty = 0;
        uint8_t cmp_cc = 0, cmp_bool = 0, mul_m = MUL_LO, rnd_m = RND_RN, at_op = AT_ADD, sh_m = SHFL_IDX;
        bool has_sat = false, is_uni = false;
        for (uint32_t k = 1; k < np; ++k) {
            const char* p = ms + ps[k]; uint32_t l = pl[k];
            uint8_t t = parse_ty(p, l);
            if (t != T_NONE) { if (nty < 2) types[nty++] = t; continue; }
            if (sv_eq(p, l, "global")) space = 1;
            else if (sv_eq(p, l, "shared")) space = 2;
            else if (sv_eq(p, l, "param"))  space = 3;
            else if (sv_eq(p, l, "v2")) vwidth = 2;
            else if (sv_eq(p, l, "v4")) vwidth = 4;
            else if (sv_eq(p, l, "lo")) mul_m = MUL_LO;
            else if (sv_eq(p, l, "hi")) mul_m = MUL_HI;
            else if (sv_eq(p, l, "wide")) mul_m = MUL_WIDE;
            else if (sv_eq(p, l, "sat")) has_sat = true;
            else if (sv_eq(p, l, "uni")) is_uni = true;
            else if (sv_eq(p, l, "rn") || sv_eq(p, l, "rni")) rnd_m = RND_RN;
            else if (sv_eq(p, l, "rz") || sv_eq(p, l, "rzi")) rnd_m = RND_RZ;
            else if (sv_eq(p, l, "rm") || sv_eq(p, l, "rmi")) rnd_m = RND_RM;
            else if (sv_eq(p, l, "rp") || sv_eq(p, l, "rpi")) rnd_m = RND_RP;
            else if (sv_eq(p, l, "idx"))  sh_m = SHFL_IDX;
            else if (sv_eq(p, l, "bfly")) sh_m = SHFL_BFLY;
            else if (sv_eq(p, l, "down")) sh_m = SHFL_DOWN;
            else if (sv_eq(p, l, "up"))   sh_m = SHFL_UP;
            else if (sv_eq(p, l, "add"))  at_op = AT_ADD;
            else if (sv_eq(p, l, "and"))  { at_op = AT_AND; cmp_bool = 1; }
            else if (sv_eq(p, l, "or"))   { at_op = AT_OR;  cmp_bool = 2; }
            else if (sv_eq(p, l, "xor"))  { at_op = AT_XOR; cmp_bool = 3; }
            else if (sv_eq(p, l, "min"))  at_op = AT_MIN;
            else if (sv_eq(p, l, "max"))  at_op = AT_MAX;
            else if (sv_eq(p, l, "exch")) at_op = AT_EXCH;
            else if (sv_eq(p, l, "cas"))  at_op = AT_CAS;
            else if (sv_eq(p, l, "eq"))  cmp_cc = CMP_EQ;
            else if (sv_eq(p, l, "ne"))  cmp_cc = CMP_NE;
            else if (sv_eq(p, l, "lt") || sv_eq(p, l, "lo")) cmp_cc = CMP_LT;
            else if (sv_eq(p, l, "le") || sv_eq(p, l, "ls")) cmp_cc = CMP_LE;
            else if (sv_eq(p, l, "gt") || sv_eq(p, l, "hi")) cmp_cc = CMP_GT;
            else if (sv_eq(p, l, "ge") || sv_eq(p, l, "hs")) cmp_cc = CMP_GE;
            else if (sv_eq(p, l, "equ")) cmp_cc = CMP_EQU;
            else if (sv_eq(p, l, "neu")) cmp_cc = CMP_NEU;
            else if (sv_eq(p, l, "ltu")) cmp_cc = CMP_LTU;
            else if (sv_eq(p, l, "leu")) cmp_cc = CMP_LEU;
            else if (sv_eq(p, l, "gtu")) cmp_cc = CMP_GTU;
            else if (sv_eq(p, l, "geu")) cmp_cc = CMP_GEU;
            else if (sv_eq(p, l, "num")) cmp_cc = CMP_NUM;
            else if (sv_eq(p, l, "nan")) cmp_cc = CMP_NAN;
        }
        in.ty = types[0];
        in.src_ty = (nty >= 2) ? types[1] : types[0];
        in.flags = (has_sat ? 1u : 0u) | (uint16_t(rnd_m) << 1) | (is_uni ? 8u : 0u);

        if      (part(0, "mov"))    in.op = OP_MOV;
        else if (part(0, "cvta"))   in.op = (space == 2) ? OP_CVTA_SHARED : OP_CVTA_GLOBAL;
        else if (part(0, "ld"))     in.op = (space == 3) ? OP_LD_PARAM : (space == 2 ? OP_LD_SHARED : (space == 1 ? OP_LD_GLOBAL : OP_NOP));
        else if (part(0, "st"))     in.op = (space == 2) ? OP_ST_SHARED : (space == 1 ? OP_ST_GLOBAL : OP_NOP);
        else if (part(0, "atom") || part(0, "red")) in.op = (space == 2) ? OP_ATOM_SHARED : OP_ATOM_GLOBAL;
        else if (part(0, "add"))    in.op = OP_ADD;
        else if (part(0, "sub"))    in.op = OP_SUB;
        else if (part(0, "mul"))    { in.op = OP_MUL; in.sub = mul_m; }
        else if (part(0, "mad"))    { in.op = OP_MAD; in.sub = mul_m; }
        else if (part(0, "fma"))    in.op = OP_FMA;
        else if (part(0, "div"))    in.op = OP_DIV;
        else if (part(0, "rem"))    in.op = OP_REM;
        else if (part(0, "and"))    in.op = OP_AND;
        else if (part(0, "or"))     in.op = OP_OR;
        else if (part(0, "xor"))    in.op = OP_XOR;
        else if (part(0, "not"))    in.op = OP_NOT;
        else if (part(0, "shl"))    in.op = OP_SHL;
        else if (part(0, "shr"))    in.op = OP_SHR;
        else if (part(0, "min"))    in.op = OP_MIN;
        else if (part(0, "max"))    in.op = OP_MAX;
        else if (part(0, "abs"))    in.op = OP_ABS;
        else if (part(0, "neg"))    in.op = OP_NEG;
        else if (part(0, "rcp"))    in.op = OP_RCP;
        else if (part(0, "sqrt"))   in.op = OP_SQRT;
        else if (part(0, "rsqrt"))  in.op = OP_RSQRT;
        else if (part(0, "sin"))    in.op = OP_SIN;
        else if (part(0, "cos"))    in.op = OP_COS;
        else if (part(0, "ex2"))    in.op = OP_EX2;
        else if (part(0, "lg2"))    in.op = OP_LG2;
        else if (part(0, "popc"))   in.op = OP_POPC;
        else if (part(0, "brev"))   in.op = OP_BREV;
        else if (part(0, "clz"))    in.op = OP_CLZ;
        else if (part(0, "bfi"))    in.op = OP_BFI;
        else if (part(0, "bfe"))    in.op = OP_BFE;
        else if (part(0, "cvt"))    in.op = OP_CVT;
        else if (part(0, "setp"))   { in.op = OP_SETP; in.sub = cmp_cc; in.src_ty = cmp_bool; }
        else if (part(0, "selp"))   in.op = OP_SELP;
        else if (part(0, "bra"))    in.op = OP_BRA;
        else if (part(0, "bar") || part(0, "barrier")) { in.op = OP_BAR; has_barrier = 1; num_barriers = 1; }
        else if (part(0, "membar")) in.op = OP_MEMBAR;
        else if (part(0, "shfl"))   { in.op = OP_SHFL; in.sub = sh_m; }
        else if (part(0, "ret") || part(0, "exit")) in.op = OP_RET;
        else { err_det = (line << 16) | (fnv1a(ms, ml) & 0xFFFFu); return GPUKC_ERR_UNSUPPORTED_OP; }

        if (in.op == OP_NOP) { err_det = (line << 16) | (fnv1a(ms, ml) & 0xFFFFu); return GPUKC_ERR_UNSUPPORTED_OP; }

        GpukcStatus st = GPUKC_OK;
        bool is_red = part(0, "red");
        if (in.op == OP_RET || in.op == OP_MEMBAR) {
            eat_ch(';');
        } else if (in.op == OP_BAR) {
            if (!peek_ch(';')) { st = parse_opnd(in.src[0], false, false); in.nsrc = 1; }
            eat_ch(';');
        } else if (in.op == OP_BRA) {
            st = parse_opnd(in.src[0], false, true); in.nsrc = 1;
            eat_ch(';');
        } else if (in.op == OP_LD_PARAM || in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) {
            in.sub = vwidth;
            if (vwidth > 1) st = parse_vec(in.vec, vwidth);
            else st = parse_opnd(in.dst, false, false);
            if (st == GPUKC_OK) { if (!eat_ch(',')) return GPUKC_ERR_PARSE; st = parse_opnd(in.src[0], true, false); in.nsrc = 1; }
            eat_ch(';');
        } else if (in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) {
            in.sub = vwidth;
            st = parse_opnd(in.src[0], true, false); in.nsrc = 1;
            if (st == GPUKC_OK) {
                if (!eat_ch(',')) return GPUKC_ERR_PARSE;
                if (vwidth > 1) st = parse_vec(in.vec, vwidth);
                else { st = parse_opnd(in.src[1], false, false); in.nsrc = 2; }
            }
            eat_ch(';');
        } else if (in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED) {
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
            eat_ch(';');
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
            eat_ch(';');
        }
        if (st != GPUKC_OK) { err_det = (line << 16) | uint32_t(in.op); return st; }
        ninst++;
        return GPUKC_OK;
    }

    HD_STAGE GpukcStatus parse(const uint8_t* bytes, uint32_t size) {
        text = reinterpret_cast<const char*>(bytes); tlen = size; pos = 0; line = 1; err_det = 0;
        entry_name[0] = 0; num_params = nshared = ngrp = has_backedge = has_barrier = uses_tid_x = uses_tid_yz = uses_ctaid = 0;
        param_bytes = nvreg = nlabel = nbb = ninst = rpo_n = 0;
        shared_bytes = num_barriers = max_reg = 0;

        bool found_entry = false;
        while (pos < tlen) {
            skip_ws(); if (pos >= tlen) break;
            uint32_t o, l;
            if (!read_tok(o, l)) { err_det = line << 16; return GPUKC_ERR_PARSE; }
            if (sv_eq(text + o, l, ".visible") || sv_eq(text + o, l, ".extern")) continue;
            if (sv_eq(text + o, l, ".version") || sv_eq(text + o, l, ".target") || sv_eq(text + o, l, ".address_size") || sv_eq(text + o, l, ".file") || sv_eq(text + o, l, ".loc")) { skip_line(); continue; }
            if (sv_eq(text + o, l, ".shared")) { GpukcStatus st = parse_shared_decl(); if (st != GPUKC_OK) return st; continue; }
            if (sv_eq(text + o, l, ".entry")) {
                uint32_t eo, el;
                if (!read_ident(eo, el)) { err_det = line << 16; return GPUKC_ERR_PARSE; }
                uint32_t cp = el < 63 ? el : 63;
                for (uint32_t i = 0; i < cp; ++i) entry_name[i] = text[eo + i];
                entry_name[cp] = 0;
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

    HD_STAGE GpukcStatus build_cfg() {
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

        // Compute RPO via iterative DFS from BB 0
        uint64_t vis[4] = {};
        uint16_t stk[MAX_BBS], po[MAX_BBS]; uint64_t it[MAX_BBS][4];
        uint32_t sp = 0, pon = 0;
        bs_set(vis, 0); stk[sp] = 0; for (uint32_t w = 0; w < 4; ++w) it[sp][w] = succ[0][w]; sp++;
        while (sp) {
            uint32_t nxt = bs_pop_first(it[sp - 1]);
            if (nxt != 0xFFFFFFFFu) {
                if (!bs_get(vis, nxt)) {
                    bs_set(vis, nxt); stk[sp] = uint16_t(nxt);
                    for (uint32_t w = 0; w < 4; ++w) it[sp][w] = succ[nxt][w];
                    sp++;
                }
            } else {
                po[pon++] = stk[--sp];
            }
        }
        rpo_n = uint16_t(pon);
        for (uint32_t i = 0; i < nbb; ++i) rpos[i] = 0xFFFFu;
        for (uint32_t i = 0; i < pon; ++i) { rpo[i] = po[pon - 1 - i]; rpos[rpo[i]] = uint16_t(i); }
        has_backedge = 0;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm))
                if (rpos[v] <= ri) has_backedge = 1;
        }
        return GPUKC_OK;
    }

    HD_FAST void mark_use(uint16_t v, uint64_t* u, const uint64_t* d) {
        if (v >= nvreg) return;
        use_cnt[v]++;
        if (!bs_get(d, v)) bs_set(u, v);
    }
    HD_FAST void mark_def(uint16_t v, uint64_t* d) {
        if (v >= nvreg) return;
        def_cnt[v]++;
        bs_set(d, v);
    }

    HD_STAGE bool alloc_regs(uint32_t base_reg, uint32_t max_phys) {
        for (uint32_t v = 0; v < nvreg; ++v) { use_cnt[v] = def_cnt[v] = 0; preg[v] = preg_hi[v] = 0; }
        uint32_t nw = (nvreg + 63u) >> 6;
        for (uint32_t b = 0; b < nbb; ++b)
            for (uint32_t w = 0; w < nw; ++w) bb_use[b][w] = bb_def[b][w] = live_in[b][w] = live_out[b][w] = 0;

        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            uint64_t *u = bb_use[b], *d = bb_def[b];
            for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
                const Inst& in = inst[i];
                if (in.pred_vid != 0xFFFFu) mark_use(in.pred_vid, u, d);
                for (uint32_t s = 0; s < in.nsrc; ++s) if (in.src[s].kind == OK_REG) mark_use(in.src[s].id, u, d);
                if ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) && in.sub > 1)
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) mark_use(in.vec[k], u, d);
                // Predicated defs also preserve prior register value -> implicit read!
                if (in.pred_vid != 0xFFFFu && in.dst.kind == OK_REG) mark_use(in.dst.id, u, d);
                if (in.dst.kind == OK_REG) mark_def(in.dst.id, d);
                if (in.dst_pred != 0xFFFFu) mark_def(in.dst_pred, d);
                if ((in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED) && in.sub > 1)
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) mark_def(in.vec[k], d);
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
        uint16_t iv_s[MAX_VREGS], iv_e[MAX_VREGS];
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
                const Inst& in = inst[i];
                if (in.pred_vid != 0xFFFFu) touch(in.pred_vid, lin);
                for (uint32_t s = 0; s < in.nsrc; ++s) if (in.src[s].kind == OK_REG) touch(in.src[s].id, lin);
                if (in.dst.kind == OK_REG) touch(in.dst.id, lin);
                if (in.dst_pred != 0xFFFFu) touch(in.dst_pred, lin);
                if ((in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED || in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) && in.sub > 1)
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) touch(in.vec[k], lin);
            }
        }

        // Linear scan over intervals
        uint16_t ord[MAX_VREGS], nord = 0;
        for (uint32_t v = 0; v < nvreg; ++v) if (iv_s[v] != 0xFFFFu) ord[nord++] = uint16_t(v);
        // Insertion sort by start position (nord <= 512, nearly sorted in PTX order)
        for (uint32_t i = 1; i < nord; ++i) {
            uint16_t key = ord[i], ks = iv_s[key];
            int32_t j = int32_t(i) - 1;
            while (j >= 0 && iv_s[ord[j]] > ks) { ord[j + 1] = ord[j]; j--; }
            ord[j + 1] = key;
        }

        uint16_t reg_end[256];
        for (uint32_t r = 0; r < 256u; ++r) reg_end[r] = 0;
        max_reg = base_reg;
        for (uint32_t i = 0; i < nord; ++i) {
            uint16_t v = ord[i], s = iv_s[v], e = iv_e[v];
            bool b64 = is_64(vty[v]);
            uint32_t chosen = 0xFFFFu;
            if (b64) {
                uint32_t r0 = (base_reg + 1u) & ~1u;
                for (uint32_t r = r0; r + 1u < max_phys; r += 2u) {
                    if (reg_end[r] <= s && reg_end[r + 1] <= s) { chosen = r; break; }
                }
                if (chosen == 0xFFFFu) return false;
                preg[v] = uint8_t(chosen); preg_hi[v] = uint8_t(chosen + 1u);
                reg_end[chosen] = reg_end[chosen + 1u] = uint16_t(e + 1u);
                if (chosen + 2u > max_reg) max_reg = chosen + 2u;
            } else {
                for (uint32_t r = base_reg; r < max_phys; ++r) {
                    if (reg_end[r] <= s) { chosen = r; break; }
                }
                if (chosen == 0xFFFFu) return false;
                preg[v] = uint8_t(chosen);
                reg_end[chosen] = uint16_t(e + 1u);
                if (chosen + 1u > max_reg) max_reg = chosen + 1u;
            }
        }
        return true;
    }

    HD bool find_simple_loop(uint32_t& out_h, uint32_t& out_l, uint32_t& out_m) const {
        if (!has_backedge || has_barrier) return false;
        uint32_t nh = 0, h = 0, l = 0;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri];
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm)) {
                if (rpos[v] <= ri) { nh++; h = v; l = b; }
            }
        }
        if (nh != 1u) return false;
        uint32_t rh = rpos[h], rl = rpos[l], m = 0xFFFFFFFFu;
        for (uint32_t ri = rh; ri <= rl; ++ri) {
            uint32_t b = rpo[ri];
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            uint32_t in_cnt = 0;
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm)) {
                if (rpos[v] >= rh && rpos[v] <= rl) {
                    if (v != h && rpos[v] != ri + 1u) return false;
                    in_cnt++;
                } else {
                    if (m != 0xFFFFFFFFu && m != v) return false;
                    m = v;
                }
            }
            if (ri < rl && in_cnt != 1u) return false;
        }
        if (m == 0xFFFFFFFFu || rpos[m] <= rl) return false;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            if (ri >= rh && ri <= rl) continue;
            uint32_t b = rpo[ri];
            uint64_t sm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
            for (uint32_t v = bs_pop_first(sm); v != 0xFFFFFFFFu; v = bs_pop_first(sm))
                if (rpos[v] > rh && rpos[v] <= rl) return false;
        }
        out_h = h; out_l = l; out_m = m;
        return true;
    }
};

} // namespace gpukc
