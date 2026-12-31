#pragma once
#include "ptx_ir.hpp"

namespace gpukc {

struct RdnaEmitter {
    uint32_t* buf;
    uint32_t  cap, len, arch, hidden_base, vcc_vid, r_tidx, r_tidy, r_tidz;
    uint16_t  v_age[256], vcc_age, valu_seq, valu_ready;
    uint64_t  vm_m[4], lgkm_m[4];
    uint8_t   vcc_src; // vcc_src: 1=VALU, 2=SALU (RDNA4)
    bool      ov, big_cfg, has_vm_p, has_lgkm_p;
    GpukcStatus st;

    HD_FAST bool is_r2() const { return arch == GPUKC_TARGET_RDNA2; }
    HD_FAST bool is_r4() const { return arch == GPUKC_TARGET_RDNA4; }
    HD_FAST void w(uint32_t x) { if (len < cap) buf[len++] = x; else ov = true; }
    HD_FAST void w2(uint32_t a, uint32_t b) { w(a); w(b); }

    HD_FAST void s_wait_lgkm() { w(is_r4() ? 0xBFC70000u : (is_r2() ? 0xBF8CC07Fu : 0xBF89FC07u)); }
    HD_FAST void s_wait_vm()   { w(is_r4() ? 0xBFC00000u : (is_r2() ? 0xBF8C3F70u : 0xBF8903F7u)); }
    HD_FAST void s_wait_vs()   { w(is_r4() ? 0xBFC10000u : (is_r2() ? 0xBBFD0000u : 0xBC7C0000u)); }
    HD_FAST void s_depctr()    { w(is_r2() ? 0xBFA30FFFu : 0xBF880FFFu); }
    HD_FAST void s_barrier()   { if (is_r4()) w2(0xBE804EC1u, 0xBF94FFFFu); else w(is_r2() ? 0xBF8A0000u : 0xBFBD0000u); }
    HD_FAST void s_gl0_inv()   { if (is_r4()) { w(0xEE0AC07Cu); w(0x00080000u); w(0u); } else w2(is_r2() ? 0xE1C40000u : 0xE0AC0000u, 0u); }
    HD_FAST void s_endpgm()    { w(is_r2() ? 0xBF810000u : 0xBFB00000u); }

    HD_FAST void flush_vm() {
        if (!has_vm_p) return;
        s_wait_vm();
        vm_m[0] = vm_m[1] = vm_m[2] = vm_m[3] = 0;
        has_vm_p = false;
    }
    HD_FAST void flush_lgkm() {
        if (!has_lgkm_p) return;
        s_wait_lgkm();
        lgkm_m[0] = lgkm_m[1] = lgkm_m[2] = lgkm_m[3] = 0;
        has_lgkm_p = false;
    }
    HD_FAST void flush_all() { flush_vm(); flush_lgkm(); }
    HD_FAST void chk_pend_v(uint32_t v) {
        if (v >= 256u) return;
        uint64_t bit = 1ull << (v & 63u);
        if (has_vm_p && (vm_m[v >> 6] & bit)) flush_vm();
        if (has_lgkm_p && (lgkm_m[v >> 6] & bit)) flush_lgkm();
    }

    HD_FAST void reset_alu() { valu_ready = uint16_t(valu_seq - 1u); vcc_src = 0; }
    HD_FAST void wait_vcc_r4() { if (is_r4() && vcc_src) { w(vcc_src == 1 ? 0xBF88FFFDu : 0xBF88FFFEu); vcc_src = 0; } }
    HD_STAGE void chk_alu(uint32_t s0, uint32_t s1 = 0, uint32_t s2 = 0) {
        uint32_t ss[3] = {s0, s1, s2};
        for (int i = 0; i < 3; ++i) if (ss[i] & 0x100u) chk_pend_v(ss[i] & 0xFFu);
        if (s0 == 0x6Au || s1 == 0x6Au || s2 == 0x6Au) wait_vcc_r4();
        if (is_r2()) return;
        uint32_t d = 99;
        for (int i = 0; i < 3; ++i) {
            uint32_t s = ss[i];
            uint16_t ag = (s & 0x100u) ? ((s & 0xFFu) < 256u ? v_age[s & 0xFFu] : 0u) : (s == 0x6Au ? vcc_age : 0u);
            if (ag > valu_ready) { uint32_t a = uint32_t(valu_seq - ag); if (a < d) d = a; }
        }
        if (d >= 1u && d <= 4u) { w(0xBF870000u | d); valu_ready = uint16_t(valu_seq - d); }
    }
    HD_FAST void wr_v(uint32_t vd, bool wr_vcc = false) {
        if (vd < 256u) { chk_pend_v(vd); v_age[vd] = valu_seq; }
        if (wr_vcc) { vcc_age = valu_seq; vcc_src = 1; }
        valu_seq++;
    }

    HD_FAST int32_t inline_src(uint32_t imm) const {
        if (imm <= 64u) return int32_t(0x80u + imm);
        int32_t s = int32_t(imm);
        if (s >= -16 && s <= -1) return int32_t(0xC0u - uint32_t(s));
        switch (imm) {
            case 0x3F000000u: return 0xF0; case 0xBF000000u: return 0xF1; case 0x3F800000u: return 0xF2; case 0xBF800000u: return 0xF3;
            case 0x40000000u: return 0xF4; case 0xC0000000u: return 0xF5; case 0x40800000u: return 0xF6; case 0xC0800000u: return 0xF7;
            default: return -1;
        }
    }

    HD_FAST void s_load(uint32_t op, uint32_t sd, uint32_t sbase, uint32_t off) {
        w2(0xF4000000u | (op << (is_r4() ? 13u : 18u)) | ((sd & 0x7Fu) << 6) | ((sbase >> 1) & 0x3Fu),
           (is_r2() ? 0xFA000000u : 0xF8000000u) | (off & 0xFFFFFFu));
    }
    HD_FAST void s_and_imm(uint32_t sd, uint32_t s0, uint32_t imm) { w2((is_r2() ? 0x8700FF00u : 0x8B00FF00u) | ((sd & 0x7Fu) << 16) | (s0 & 0x7Fu), imm); }
    HD_FAST void s_lshr_imm(uint32_t sd, uint32_t s0, uint32_t sh) { w((is_r2() ? 0x8F800000u : 0x85000000u) | ((sd & 0x7Fu) << 16) | ((0x80u + sh) << 8) | (s0 & 0x7Fu)); }
    HD_FAST void s_mov_s(uint32_t sd, uint32_t s0) {
        if (s0 == 0x6Au) chk_alu(0x6Au);
        if (sd == 0x6Au) { vcc_age = 0; vcc_src = 2; }
        w((is_r2() ? 0xBE800300u : 0xBE800000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu));
    }
    HD_FAST void s_and_saveexec(uint32_t sd, uint32_t s0) {
        if (s0 == 0x6Au) chk_alu(0x6Au);
        w((is_r2() ? 0xBE802400u : 0xBE802000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu));
    }
    HD_FAST void sop2(uint32_t op, uint32_t sd, uint32_t a, uint32_t b) {
        if (a == 0x6Au || b == 0x6Au) chk_alu(0x6Au);
        if (sd == 0x6Au) { vcc_age = 0; vcc_src = 2; }
        if (is_r2()) op = (op == 0x16u) ? 0x0Eu : (op == 0x18u ? 0x10u : (op == 0x22u ? 0x14u : op));
        w(0x80000000u | (op << 23) | ((sd & 0x7Fu) << 16) | ((b & 0xFFu) << 8) | (a & 0xFFu));
    }
    HD_FAST void go(uint32_t b, uint32_t m) {
        if (big_cfg) { v_mov_imm(1, b); vop3(0x101, 7, 0x107u, 0x101u, m == 0x7Eu ? 0x7Eu : m); }
        else sop2(0x18, 20 + b, 20 + b, m);
    }
    HD_FAST uint32_t s_br(uint32_t kind) {
        uint32_t op = (kind == 0) ? (is_r2() ? 0xBF850000u : 0xBFA20000u)
                    : (kind == 1) ? (is_r2() ? 0xBF880000u : 0xBFA50000u)
                    : (kind == 2) ? (is_r2() ? 0xBF890000u : 0xBFA60000u)
                                  : (is_r2() ? 0xBF840000u : 0xBFA10000u);
        uint32_t p = len; w(op); return p;
    }
    HD_FAST void patch_br(uint32_t pos, uint32_t target) { if (!ov && pos < cap) buf[pos] = (buf[pos] & 0xFFFF0000u) | uint16_t(int16_t(int32_t(target) - int32_t(pos) - 1)); }

    HD_FAST void v_mov_imm(uint32_t vd, uint32_t imm) {
        chk_pend_v(vd);
        int32_t inl = inline_src(imm);
        if (inl >= 0) w(0x7E000200u | ((vd & 0xFFu) << 17) | uint32_t(inl)); else w2(0x7E0002FFu | ((vd & 0xFFu) << 17), imm);
        wr_v(vd);
    }
    HD_FAST void v_mov_s(uint32_t vd, uint32_t s) { chk_alu(s); chk_pend_v(vd); w(0x7E000200u | ((vd & 0xFFu) << 17) | (s & 0x7Fu)); wr_v(vd); }
    HD_FAST void vop1(uint32_t op, uint32_t vd, uint32_t vs) { chk_alu(0x100u | vs); chk_pend_v(vd); w(0x7E000100u | ((vd & 0xFFu) << 17) | ((op & 0xFFu) << 9) | (vs & 0xFFu)); wr_v(vd); }
    HD_FAST void vop1_tr(uint32_t op, uint32_t vd, uint32_t vs) { vop1(op, vd, vs); s_depctr(); if (vd < 256u) v_age[vd] = 0; }
    HD_FAST void vop2_s0(uint32_t op, uint32_t vd, uint32_t src0, uint32_t vs1) {
        if (is_r2()) { if (op == 0x18u) op = 0x1Au; else if (op == 0x19u) op = 0x16u; else if (op == 0x1Au) op = 0x18u; }
        else if (is_r4()) { if (op == 0x0Fu) op = 0x15u; else if (op == 0x10u) op = 0x16u; }
        chk_alu(src0, 0x100u | vs1); chk_pend_v(vd);
        w((op << 25) | ((vd & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); wr_v(vd);
    }
    HD_FAST void vop2(uint32_t op, uint32_t vd, uint32_t vs0, uint32_t vs1) { vop2_s0(op, vd, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void vop3(uint32_t op10, uint32_t vd, uint32_t s0, uint32_t s1, uint32_t s2 = 0, uint32_t sd = 0, uint32_t w1_hi = 0) {
        if (is_r2()) {
            switch (op10) {
                case 0x32Cu: op10 = 0x169u; break; case 0x32Du: op10 = 0x16Au; break;
                case 0x213u: op10 = 0x14Bu; break; case 0x227u: op10 = 0x15Fu; break;
                case 0x210u: op10 = 0x148u; break; case 0x211u: op10 = 0x149u; break; case 0x212u: op10 = 0x14Au; break;
                case 0x31Eu: op10 = 0x364u; break; case 0x31Fu: op10 = 0x365u; break;
                case 0x300u: op10 = 0x30Fu; break; case 0x301u: op10 = 0x310u; break;
                case 0x120u: op10 = 0x128u; break; case 0x121u: op10 = 0x129u; break;
                case 0x327u: op10 = 0x164u; break; case 0x328u: op10 = 0x165u; break;
                default: break;
            }
            if (sd == 0x7Cu) sd = 0x7Du;
        } else if (is_r4()) {
            if (op10 == 0x327u) { chk_alu(s0, s1); w(0x04000000u | ((vd & 0xFFu) << 17) | ((s1 & 0xFFu) << 9) | (s0 & 0x1FFu)); wr_v(vd); wr_v(vd + 1); return; }
            if (op10 == 0x328u) { chk_alu(s0, s1); w(0x0C000000u | ((vd & 0xFFu) << 17) | ((s1 & 0xFFu) << 9) | (s0 & 0x1FFu)); wr_v(vd); wr_v(vd + 1); return; }
        }
        chk_alu(s0, s1, s2); chk_pend_v(vd);
        w2(0xD4000000u | (op10 << 16) | ((sd & 0x7Fu) << 8) | (vd & 0xFFu), w1_hi | ((s2 & 0x1FFu) << 18) | ((s1 & 0x1FFu) << 9) | (s0 & 0x1FFu));
        wr_v(vd, sd == 0x6Au);
    }
    HD_FAST void vcmp_s0(uint32_t op8, uint32_t src0, uint32_t vs1) {
        if (is_r2()) {
            if (op8 >= 0x10u && op8 <= 0x1Fu) op8 -= 0x10u;
            else if (op8 >= 0x40u && op8 <= 0x47u) op8 = 0x80u + (op8 - 0x40u);
            else if (op8 >= 0x48u && op8 <= 0x4Fu) op8 = 0xC0u + (op8 - 0x48u);
        }
        chk_alu(src0, 0x100u | vs1);
        w(0x7C000000u | ((op8 & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); vcc_age = valu_seq++; vcc_src = 1;
    }
    HD_FAST void vcmp(uint32_t op8, uint32_t vs0, uint32_t vs1) { vcmp_s0(op8, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void v_mov(uint32_t vd, uint32_t vs) { if (vd != vs) vop1(0x01, vd, vs); }
    HD_FAST void v_mul_lo_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32C, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_mul_hi_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32D, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_fma_f32(uint32_t vd, uint32_t a, uint32_t b, uint32_t c, uint32_t neg = 0) {
        if (!neg && vd == c) vop2(0x2B, vd, a, b);
        else vop3(0x213, vd, 0x100u + a, 0x100u + b, 0x100u + c, 0, neg);
    }
    HD_FAST void v_cndmask(uint32_t vd, uint32_t vf, uint32_t vt) { vop3(0x101, vd, 0x100u + vf, 0x100u + vt, 0x6Au); }

    HD_FAST void add64_v(uint32_t dlo, uint32_t dhi, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
        vop3(0x300, dlo, 0x100u + alo, 0x100u + blo, 0, 0x6Au);
        vop3(0x120, dhi, 0x100u + ahi, 0x100u + bhi, 0x6Au, 0x7Cu);
    }
    HD_FAST void sub64_v(uint32_t dlo, uint32_t dhi, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
        vop3(0x301, dlo, 0x100u + alo, 0x100u + blo, 0, 0x6Au);
        vop3(0x121, dhi, 0x100u + ahi, 0x100u + bhi, 0x6Au, 0x7Cu);
    }

    HD_FAST void ds_load(uint32_t vd, uint32_t va, uint32_t off = 0, bool b64 = false) {
        chk_pend_v(va); chk_pend_v(vd); if (b64) chk_pend_v(vd + 1);
        w2((b64 ? 0xD9D80000u : 0xD8D80000u) | (off & 0xFFFFu), ((vd & 0xFFu) << 24) | (va & 0xFFu));
        lgkm_m[vd >> 6] |= (1ull << (vd & 63u)); if (b64) lgkm_m[(vd + 1) >> 6] |= (1ull << ((vd + 1) & 63u)); has_lgkm_p = true;
    }
    HD_FAST void ds_store(uint32_t va, uint32_t vd, uint32_t off = 0, bool b64 = false) {
        chk_pend_v(va); chk_pend_v(vd); if (b64) chk_pend_v(vd + 1);
        w2((b64 ? 0xD9340000u : 0xD8340000u) | (off & 0xFFFFu), ((vd & 0xFFu) << 8) | (va & 0xFFu));
    }
    HD_FAST void ds_bpermute(uint32_t vd, uint32_t va, uint32_t vdata) {
        chk_alu(0x100u | va, 0x100u | vdata); chk_pend_v(vd);
        w2(0xDACC0000u, ((vd & 0xFFu) << 24) | ((vdata & 0xFFu) << 8) | (va & 0xFFu));
        s_wait_lgkm(); wr_v(vd);
    }
    HD_FAST void ds_rmw(uint32_t aop, uint32_t vd, uint32_t va, uint32_t vv, bool sgn, bool b64 = false) {
        chk_pend_v(va); chk_pend_v(vv); if (b64) chk_pend_v(vv + 1);
        // AT_ADD=0, AND=1, OR=2, XOR=3, MIN=4, MAX=5, EXCH=6
        uint8_t op = 0x80;
        if      (aop == AT_ADD)  op = 0x80;
        else if (aop == AT_AND)  op = 0xA4;
        else if (aop == AT_OR)   op = 0xA8;
        else if (aop == AT_XOR)  op = 0xAC;
        else if (aop == AT_MIN)  op = sgn ? 0x94 : 0x9C;
        else if (aop == AT_MAX)  op = sgn ? 0x98 : 0xA0;
        else if (aop == AT_EXCH) op = 0xB4;
        uint32_t d = vd ? vd : 1u;
        w2((b64 ? 0xD9000000u : 0xD8000000u) | (uint32_t(op) << 16), ((d & 0xFFu) << 24) | ((vv & 0xFFu) << 8) | (va & 0xFFu));
        s_wait_lgkm(); wr_v(d); if (b64) wr_v(d + 1);
    }
    HD_FAST void ds_cmpxchg(uint32_t vd, uint32_t va, uint32_t vc, uint32_t vv, bool b64 = false) {
        chk_pend_v(va); chk_pend_v(vc); chk_pend_v(vv);
        uint32_t d = vd ? vd : 1u;
        w2(b64 ? 0xD9C00000u : 0xD8C00000u, ((d & 0xFFu) << 24) | ((vv & 0xFFu) << 16) | ((vc & 0xFFu) << 8) | (va & 0xFFu));
        s_wait_lgkm(); wr_v(d); if (b64) wr_v(d + 1);
    }

    HD_FAST void g_load(uint32_t vd, uint32_t va, uint32_t off = 0, uint32_t sz_k = 0) {
        // sz_k: 0=32b, 1=64b, 2=128b
        chk_pend_v(va); chk_pend_v(va + 1);
        uint32_t dn = 1u << sz_k;
        for (uint32_t k = 0; k < dn; ++k) chk_pend_v(vd + k);
        if (is_r4()) {
            static constexpr uint32_t OP[3] = {0xEE05007Cu, 0xEE05407Cu, 0xEE05C07Cu};
            w(OP[sz_k]); w(vd & 0xFFu); w((va & 0xFFu) | ((off & 0xFFFFFFu) << 8));
        } else if (is_r2()) {
            static constexpr uint32_t OP[3] = {0xDC308000u, 0xDC348000u, 0xDC388000u};
            w2(OP[sz_k] | (off & 0xFFFu), ((vd & 0xFFu) << 24) | 0x007D0000u | (va & 0xFFu));
        } else {
            static constexpr uint32_t OP[3] = {0xDC520000u, 0xDC560000u, 0xDC5E0000u};
            w2(OP[sz_k] | (off & 0x1FFFu), ((vd & 0xFFu) << 24) | 0x007C0000u | (va & 0xFFu));
        }
        for (uint32_t k = 0; k < dn; ++k) vm_m[(vd + k) >> 6] |= (1ull << ((vd + k) & 63u));
        has_vm_p = true;
    }
    HD_FAST void g_store(uint32_t va, uint32_t vd, uint32_t off = 0, uint32_t sz_k = 0) {
        chk_pend_v(va); chk_pend_v(va + 1);
        uint32_t dn = 1u << sz_k;
        for (uint32_t k = 0; k < dn; ++k) chk_pend_v(vd + k);
        if (is_r4()) {
            static constexpr uint32_t OP[3] = {0xEE06807Cu, 0xEE06C07Cu, 0xEE07407Cu};
            w(OP[sz_k]); w((vd & 0xFFu) << 23); w((va & 0xFFu) | ((off & 0xFFFFFFu) << 8));
        } else if (is_r2()) {
            static constexpr uint32_t OP[3] = {0xDC708000u, 0xDC748000u, 0xDC788000u};
            w2(OP[sz_k] | (off & 0xFFFu), 0x007D0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu));
        } else {
            static constexpr uint32_t OP[3] = {0xDC6A0000u, 0xDC6E0000u, 0xDC760000u};
            w2(OP[sz_k] | (off & 0x1FFFu), 0x007C0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu));
        }
    }
    HD_FAST void g_atomic(uint32_t idx, uint32_t vd, uint32_t va, uint32_t vv, bool cas = false, bool b64 = false) {
        // idx: 0=add, 1=and, 2=or, 3=xor, 4=imin, 5=imax, 6=umin, 7=umax, 8=xchg
        chk_pend_v(va); chk_pend_v(va + 1); chk_pend_v(vv); if (b64 || cas) chk_pend_v(vv + 1);
        uint32_t d = vd ? vd : 1u;
        if (b64) {
            if (is_r4()) {
                static constexpr uint32_t A4[9] = {0xEE10C07Cu,0xEE12807Cu,0xEE12C07Cu,0xEE13007Cu,0xEE11807Cu,0xEE12007Cu,0xEE11C07Cu,0xEE12407Cu,0xEE10407Cu};
                w(cas ? 0xEE10807Cu : A4[idx]); w(0x00100000u | ((vv & 0xFFu) << 23) | (d & 0xFFu)); w(va & 0xFFu);
            } else if (is_r2()) {
                static constexpr uint32_t A2[9] = {0xDD498000u,0xDD658000u,0xDD698000u,0xDD6D8000u,0xDD558000u,0xDD5D8000u,0xDD598000u,0xDD618000u,0xDD418000u};
                w2(cas ? 0xDD458000u : A2[idx], ((d & 0xFFu) << 24) | 0x007D0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
            } else {
                static constexpr uint32_t A3[9] = {0xDD0E4000u,0xDD2A4000u,0xDD2E4000u,0xDD324000u,0xDD1A4000u,0xDD224000u,0xDD1E4000u,0xDD264000u,0xDD064000u};
                w2(cas ? 0xDD0A4000u : A3[idx], ((d & 0xFFu) << 24) | 0x007C0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
            }
        } else {
            if (is_r4()) {
                static constexpr uint32_t A4[9] = {0xEE0D407Cu,0xEE0F007Cu,0xEE0F407Cu,0xEE0F807Cu,0xEE0E007Cu,0xEE0E807Cu,0xEE0E407Cu,0xEE0EC07Cu,0xEE0CC07Cu};
                w(cas ? 0xEE0D007Cu : A4[idx]); w(0x00100000u | ((vv & 0xFFu) << 23) | (d & 0xFFu)); w(va & 0xFFu);
            } else if (is_r2()) {
                static constexpr uint32_t A2[9] = {0xDCC98000u,0xDCE58000u,0xDCE98000u,0xDCED8000u,0xDCD58000u,0xDCDD8000u,0xDCD98000u,0xDCE18000u,0xDCC18000u};
                w2(cas ? 0xDCC58000u : A2[idx], ((d & 0xFFu) << 24) | 0x007D0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
            } else {
                static constexpr uint32_t A3[9] = {0xDCD64000u,0xDCF24000u,0xDCF64000u,0xDCFA4000u,0xDCE24000u,0xDCEA4000u,0xDCE64000u,0xDCEE4000u,0xDCCE4000u};
                w2(cas ? 0xDCD24000u : A3[idx], ((d & 0xFFu) << 24) | 0x007C0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
            }
        }
        s_wait_vm(); wr_v(d); if (b64) wr_v(d + 1);
    }

    HD_STAGE void emit_sreg(uint32_t vd, uint32_t sr) {
        switch (sr) {
            case SR_TID_X: v_mov(vd, r_tidx); break;
            case SR_TID_Y: v_mov(vd, r_tidy); break;
            case SR_TID_Z: v_mov(vd, r_tidz); break;
            case SR_CTAID_X: v_mov_s(vd, is_r4() ? 0x75u : 2u); break;
            case SR_CTAID_Y:
                if (!is_r4()) v_mov_s(vd, 3u);
                else { s_and_imm(10, 0x73u, 0xFFFFu); v_mov_s(vd, 10); }
                break;
            case SR_CTAID_Z:
                if (!is_r4()) v_mov_s(vd, 4u);
                else { s_lshr_imm(10, 0x73u, 16u); v_mov_s(vd, 10); }
                break;
            case SR_NCTAID_X: case SR_NCTAID_Y: case SR_NCTAID_Z:
                s_load(0, 10, 0, hidden_base + (sr - SR_NCTAID_X) * 4u); s_wait_lgkm(); v_mov_s(vd, 10); break;
            case SR_NTID_X:
                s_load(0, 10, 0, hidden_base + 12u); s_wait_lgkm(); s_and_imm(10, 10, 0xFFFFu); v_mov_s(vd, 10); break;
            case SR_NTID_Y:
                s_load(0, 10, 0, hidden_base + 12u); s_wait_lgkm(); s_lshr_imm(10, 10, 16u); v_mov_s(vd, 10); break;
            case SR_NTID_Z:
                s_load(0, 10, 0, hidden_base + 16u); s_wait_lgkm(); s_and_imm(10, 10, 0xFFFFu); v_mov_s(vd, 10); break;
            case SR_LANEID:
                vop3(0x31F, vd, 0xC1u, 0x80u); break; // v_mbcnt_lo_u32_b32 vd, -1, 0
            default: v_mov_imm(vd, 0); break;
        }
    }

    HD_STAGE uint32_t load_op(const PtxIr& ir, const Opnd& o, uint32_t tmp, bool is_pred = false) {
        uint32_t r = tmp;
        if (o.kind == OK_REG) r = ir.preg[o.id];
        else if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { v_mov_imm(tmp, o.lo); r = tmp; }
        else if (o.kind == OK_SREG) { emit_sreg(tmp, o.id); r = tmp; }
        else if (o.kind == OK_SHARED) { v_mov_imm(tmp, ir.shared[o.id].off + o.lo); r = tmp; }
        else { v_mov_imm(tmp, 0); r = tmp; }
        if (o.neg) {
            if (is_pred) { vop2_s0(0x1D, tmp, 0x81u, r); return tmp; }
            v_mov_imm(0, 0x80000000u); vop2(0x1D, tmp, r, 0); return tmp;
        }
        return r;
    }
    HD uint32_t load_op_hi(const PtxIr& ir, const Opnd& o, uint32_t tmp) {
        if (o.kind == OK_REG) return ir.preg_hi[o.id];
        if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { v_mov_imm(tmp, o.hi); return tmp; }
        v_mov_imm(tmp, 0); return tmp;
    }

    HD uint32_t prep_gaddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        uint32_t base = ir.preg[m.id];
        int32_t off = int32_t(m.lo);
        if (off >= 0 && off <= 2040) { out_off = uint32_t(off); return base; }
        v_mov_imm(2, uint32_t(off));
        v_mov_imm(3, off < 0 ? 0xFFFFFFFFu : 0u);
        add64_v(4, 5, base, base + 1u, 2, 3);
        out_off = 0; return 4;
    }
    HD uint32_t prep_saddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        if (m.kind == OK_SHARED) {
            uint32_t tot = ir.shared[m.id].off + m.lo;
            if (tot <= 0xFFFFu) { v_mov_imm(6, 0); out_off = tot; return 6; }
            v_mov_imm(6, tot); out_off = 0; return 6;
        }
        uint32_t r = ir.preg[m.id];
        if (m.lo <= 0xFFFFu) { out_off = m.lo; return r; }
        v_mov_imm(1, m.lo); vop2(0x25, 6, r, 1); out_off = 0; return 6;
    }

    HD_STAGE void emit_udiv_rem(uint32_t vd, uint32_t va, uint32_t vb, bool rem) {
        v_mov(4, va); v_mov(5, vb);
        vop1(0x06, 6, 5); vop1_tr(0x2A, 6, 6); v_mov_imm(1, 0x4F7FFFFEu); vop2(0x08, 6, 6, 1); vop1(0x07, 6, 6);
        v_mul_lo_u32(7, 5, 6); vop2_s0(0x26, 7, 0x80u, 7); v_mul_hi_u32(1, 6, 7); vop2(0x25, 6, 6, 1);
        v_mul_hi_u32(6, 4, 6); v_mul_lo_u32(7, 6, 5); vop2(0x26, 7, 4, 7);
        for (int c = 0; c < 2; ++c) { vcmp(0x4E, 7, 5); vop2_s0(0x25, 1, 0x81u, 6); v_cndmask(6, 6, 1); vop2(0x26, 1, 7, 5); v_cndmask(7, 7, 1); }
        v_mov(vd, rem ? 7 : 6);
    }
    HD_STAGE void emit_sdiv_rem(uint32_t vd, uint32_t va, uint32_t vb, bool rem) {
        v_mov(4, va); v_mov(5, vb);
        if (!rem) { vop2(0x1D, 1, 4, 5); vcmp_s0(0x44, 0x80u, 1); } else vcmp_s0(0x44, 0x80u, 4);
        s_mov_s(19, 0x6Au);
        vop2_s0(0x1A, 2, 0x9Fu, 4); vop2(0x1D, 4, 4, 2); vop2(0x26, 4, 4, 2);
        vop2_s0(0x1A, 2, 0x9Fu, 5); vop2(0x1D, 5, 5, 2); vop2(0x26, 5, 5, 2);
        emit_udiv_rem(vd, 4, 5, rem);
        vop2_s0(0x26, 1, 0x80u, vd); s_mov_s(0x6Au, 19); v_cndmask(vd, vd, 1);
    }

    HD_STAGE void emit_inst(const PtxIr& ir, uint32_t ii, uint32_t next_ii) {
        const Inst& in = ir.inst[ii];
        uint32_t prev_vcc = vcc_vid;
        vcc_vid = 0xFFFFu;

        // Guarded non-branch instruction: save EXEC, mask with pred, emit body, restore EXEC
        bool guarded = (in.pred_vid != 0xFFFFu && in.op != OP_BRA && in.op != OP_RET);
        if (guarded) {
            if (in.pred_vid == prev_vcc) {
                if (in.pred_inv) sop2(0x22, 0x6Au, 0x7Eu, 0x6Au);
            } else {
                vcmp_s0(in.pred_inv ? 0x4Au : 0x4Du, 0x80u, ir.preg[in.pred_vid]);
            }
            s_and_saveexec(19, 0x6Au);
        }

        uint32_t vd = (in.dst.kind == OK_REG) ? ir.preg[in.dst.id] : 0u;
        uint32_t vh = (in.dst.kind == OK_REG) ? ir.preg_hi[in.dst.id] : 0u;
        bool b64 = PtxIr::is_64(in.ty), flt = PtxIr::is_f(in.ty), sgn = PtxIr::is_sgn(in.ty);

        switch (in.op) {
            case OP_MOV: {
                if (b64) { v_mov(vd, load_op(ir, in.src[0], 1)); v_mov(vh, load_op_hi(ir, in.src[0], 2)); }
                else if (in.src[0].kind == OK_SREG) emit_sreg(vd, in.src[0].id);
                else if (in.src[0].kind == OK_IMM32 || in.src[0].kind == OK_IMM64) v_mov_imm(vd, in.src[0].lo);
                else if (in.src[0].kind == OK_SHARED) v_mov_imm(vd, ir.shared[in.src[0].id].off + in.src[0].lo);
                else v_mov(vd, load_op(ir, in.src[0], 1, in.ty == T_PRED));
                break;
            }
            case OP_CVTA_GLOBAL:
                v_mov(vd, load_op(ir, in.src[0], 1)); v_mov(vh, load_op_hi(ir, in.src[0], 2)); break;
            case OP_CVTA_SHARED:
                v_mov(vd, load_op(ir, in.src[0], 1)); if (b64) v_mov_imm(vh, 0); break;
            case OP_LD_PARAM: {
                uint32_t off = ir.params[in.src[0].id].offset + in.src[0].lo;
                if (b64) { s_load(1, 10, 0, off); s_wait_lgkm(); v_mov_s(vd, 10); v_mov_s(vh, 11); }
                else     { s_load(0, 10, 0, off); s_wait_lgkm(); v_mov_s(vd, 10); }
                break;
            }
            case OP_LD_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    g_load(vd, ba, off, b64 ? 1u : 0u);
                } else {
                    uint32_t sk = (in.sub == 4) ? 2u : 1u;
                    g_load(4, ba, off, sk); flush_vm();
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) v_mov(ir.preg[in.vec[k]], 4 + k);
                }
                break;
            }
            case OP_ST_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) { v_mov(6, load_op(ir, in.src[1], 6)); v_mov(7, load_op_hi(ir, in.src[1], 7)); g_store(ba, 6, off, 1u); }
                    else g_store(ba, load_op(ir, in.src[1], 6), off, 0u);
                } else {
                    for (uint32_t k = 0; k < in.sub; ++k) v_mov(4 + k, ir.preg[in.vec[k]]);
                    g_store(ba, 4, off, in.sub == 4 ? 2u : 1u);
                }
                break;
            }
            case OP_LD_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) ds_load(vd, sa, off, b64);
                else {
                    for (uint32_t k = 0; k < in.sub; ++k)
                        if (in.vec[k] != 0xFFFFu) ds_load(ir.preg[in.vec[k]], sa, off + k * 4u, false);
                }
                break;
            }
            case OP_ST_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) { v_mov(4, load_op(ir, in.src[1], 4)); v_mov(5, load_op_hi(ir, in.src[1], 5)); ds_store(sa, 4, off, true); }
                    else ds_store(sa, load_op(ir, in.src[1], 4), off, false);
                } else {
                    for (uint32_t k = 0; k < in.sub; ++k) ds_store(sa, ir.preg[in.vec[k]], off + k * 4u, false);
                }
                break;
            }
            case OP_ATOM_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (off) { v_mov_imm(2, off); v_mov_imm(3, 0); add64_v(4, 5, ba, ba + 1u, 2, 3); ba = 4; }
                if (in.sub == AT_CAS) {
                    // AMDGPU cmpswap: v[6]=new (src[2]), v[7]=cmp (src[1])
                    v_mov(6, load_op(ir, in.src[2], 1)); v_mov(7, load_op(ir, in.src[1], 2));
                    g_atomic(0, vd, ba, 6, true, false);
                } else {
                    uint32_t idx = 0;
                    if      (in.sub == AT_ADD)  idx = 0;
                    else if (in.sub == AT_AND)  idx = 1;
                    else if (in.sub == AT_OR)   idx = 2;
                    else if (in.sub == AT_XOR)  idx = 3;
                    else if (in.sub == AT_MIN)  idx = sgn ? 4 : 6;
                    else if (in.sub == AT_MAX)  idx = sgn ? 5 : 7;
                    else if (in.sub == AT_EXCH) idx = 8;
                    if (b64) { v_mov(6, load_op(ir, in.src[1], 1)); v_mov(7, load_op_hi(ir, in.src[1], 2)); g_atomic(idx, vd, ba, 6, false, true); }
                    else g_atomic(idx, vd, ba, load_op(ir, in.src[1], 6), false, false);
                }
                break;
            }
            case OP_ATOM_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (off) { v_mov_imm(1, off); vop2(0x25, 6, sa, 1); sa = 6; }
                if (in.sub == AT_CAS) {
                    uint32_t vc = load_op(ir, in.src[1], 4), vn = load_op(ir, in.src[2], 5);
                    ds_cmpxchg(vd, sa, vc, vn, false);
                } else {
                    ds_rmw(in.sub, vd, sa, load_op(ir, in.src[1], 4), sgn, false);
                }
                break;
            }
            case OP_ADD: case OP_SUB: {
                if (b64) {
                    if (flt) {
                        v_mov(4, load_op(ir, in.src[0], 1)); v_mov(5, load_op_hi(ir, in.src[0], 2));
                        v_mov(6, load_op(ir, in.src[1], 1)); v_mov(7, load_op_hi(ir, in.src[1], 2));
                        if (in.op == OP_SUB) { v_mov_imm(1, 0x80000000u); vop2(0x1D, 7, 7, 1); }
                        vop3(0x327, vd, 0x104u, 0x106u);
                    } else {
                        uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                        uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                        if (in.op == OP_ADD) add64_v(vd, vh, al, ah, bl, bh); else sub64_v(vd, vh, al, ah, bl, bh);
                    }
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2);
                    vop2(flt ? (in.op == OP_ADD ? 0x03u : 0x04u) : (in.op == OP_ADD ? 0x25u : 0x26u), vd, a, b);
                }
                break;
            }
            case OP_MUL: {
                if (in.sub == MUL_WIDE) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    v_mul_lo_u32(1, a, b); v_mul_hi_u32(2, a, b);
                    if (sgn) {
                        vcmp_s0(0x44, 0x80u, a); vop2(0x26, 6, 2, b); v_cndmask(2, 2, 6);
                        vcmp_s0(0x44, 0x80u, b); vop2(0x26, 6, 2, a); v_cndmask(2, 2, 6);
                    }
                    v_mov(vd, 1); v_mov(vh, 2);
                } else if (b64 && flt) {
                    v_mov(4, load_op(ir, in.src[0], 1)); v_mov(5, load_op_hi(ir, in.src[0], 2));
                    v_mov(6, load_op(ir, in.src[1], 1)); v_mov(7, load_op_hi(ir, in.src[1], 2));
                    vop3(0x328, vd, 0x104u, 0x106u);
                } else if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    v_mul_lo_u32(1, al, bl); v_mul_hi_u32(2, al, bl);
                    v_mul_lo_u32(3, al, bh); vop2(0x25, 2, 2, 3);
                    v_mul_lo_u32(3, ah, bl); vop2(0x25, vh, 2, 3); v_mov(vd, 1);
                } else if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2);
                    vop2(0x08, vd, a, b);
                } else if (in.sub == MUL_HI) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    v_mul_hi_u32(2, a, b);
                    if (sgn) {
                        vcmp_s0(0x44, 0x80u, a); vop2(0x26, 6, 2, b); v_cndmask(2, 2, 6);
                        vcmp_s0(0x44, 0x80u, b); vop2(0x26, 6, 2, a); v_cndmask(2, 2, 6);
                    }
                    v_mov(vd, 2);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2);
                    v_mul_lo_u32(vd, a, b);
                }
                break;
            }
            case OP_MAD: case OP_FMA: {
                if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2), c = load_op(ir, in.src[2], 6);
                    v_fma_f32(vd, a, b, c);
                } else if (in.sub == MUL_WIDE) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    v_mul_lo_u32(1, a, b); v_mul_hi_u32(2, a, b);
                    if (sgn) {
                        vcmp_s0(0x44, 0x80u, a); vop2(0x26, 6, 2, b); v_cndmask(2, 2, 6);
                        vcmp_s0(0x44, 0x80u, b); vop2(0x26, 6, 2, a); v_cndmask(2, 2, 6);
                    }
                    uint32_t cl = load_op(ir, in.src[2], 6), ch = load_op_hi(ir, in.src[2], 7);
                    add64_v(vd, vh, 1, 2, cl, ch);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2);
                    v_mul_lo_u32(6, a, b);
                    uint32_t c = load_op(ir, in.src[2], 2);
                    vop2(0x25, vd, 6, c);
                }
                break;
            }
            case OP_DIV: case OP_REM: {
                if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    vop1_tr(0x2A, 6, b); // r = rcp(b)
                    v_mov_imm(1, 0x3F800000u);
                    v_fma_f32(7, b, 6, 1, 0x20000000u); // 1 - b*r (neg src0)
                    v_fma_f32(6, 6, 7, 6);              // r = r + r*(1-b*r)
                    vop2(0x08, vd, a, 6);
                } else if (sgn) {
                    emit_sdiv_rem(vd, load_op(ir, in.src[0], 4), load_op(ir, in.src[1], 5), in.op == OP_REM);
                } else {
                    emit_udiv_rem(vd, load_op(ir, in.src[0], 4), load_op(ir, in.src[1], 5), in.op == OP_REM);
                }
                break;
            }
            case OP_AND: case OP_OR: case OP_XOR: {
                uint32_t bop = (in.op == OP_AND) ? 0x1Bu : (in.op == OP_OR ? 0x1Cu : 0x1Du);
                bool ip = (in.ty == T_PRED);
                if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    vop2(bop, vd, al, bl); vop2(bop, vh, ah, bh);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1, ip), b = load_op(ir, in.src[1], 2, ip);
                    vop2(bop, vd, a, b);
                }
                break;
            }
            case OP_NOT: {
                uint32_t a = load_op(ir, in.src[0], 1, in.ty == T_PRED);
                if (in.ty == T_PRED) vop2_s0(0x1D, vd, 0x81u, a);
                else { vop1(0x37, vd, a); if (b64) vop1(0x37, vh, load_op_hi(ir, in.src[0], 2)); }
                break;
            }
            case OP_SHL: case OP_SHR: {
                if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t sh = in.src[1].lo & 63u;
                    if (in.src[1].kind == OK_IMM32 || in.src[1].kind == OK_IMM64) {
                        if (in.op == OP_SHL) {
                            if (sh >= 32) { vop2_s0(0x18, vh, 0x80u + (sh - 32), al); v_mov_imm(vd, 0); }
                            else if (sh == 0) { v_mov(vd, al); v_mov(vh, ah); }
                            else { vop2_s0(0x19, 1, 0x80u + (32 - sh), al); vop2_s0(0x18, 2, 0x80u + sh, ah); vop2(0x1C, vh, 1, 2); vop2_s0(0x18, vd, 0x80u + sh, al); }
                        } else {
                            uint32_t srop = sgn ? 0x1Au : 0x19u;
                            if (sh >= 32) { vop2_s0(srop, vd, 0x80u + (sh - 32), ah); if (sgn) vop2_s0(0x1A, vh, 0x9Fu, ah); else v_mov_imm(vh, 0); }
                            else if (sh == 0) { v_mov(vd, al); v_mov(vh, ah); }
                            else { vop2_s0(0x18, 1, 0x80u + (32 - sh), ah); vop2_s0(0x19, 2, 0x80u + sh, al); vop2(0x1C, vd, 1, 2); vop2_s0(srop, vh, 0x80u + sh, ah); }
                        }
                    } else {
                        // Dynamic 64-bit shift via v_lshlrev_b64 / v_lshrrev_b64 / v_ashrrev_i64
                        v_mov(4, al); v_mov(5, ah); uint32_t sr = load_op(ir, in.src[1], 6);
                        uint32_t sop = (in.op == OP_SHL) ? (is_r2() ? 0x2FFu : 0x33Cu) : (sgn ? (is_r2() ? 0x301u : 0x33Eu) : (is_r2() ? 0x300u : 0x33Du));
                        vop3(sop, vd, 0x100u + sr, 0x104u); wr_v(vh);
                    }
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1);
                    uint32_t sop = (in.op == OP_SHL) ? 0x18u : (sgn ? 0x1Au : 0x19u);
                    if (in.src[1].kind == OK_IMM32 && (in.src[1].lo & 31u) <= 31u) vop2_s0(sop, vd, 0x80u + (in.src[1].lo & 31u), a);
                    else { uint32_t b = load_op(ir, in.src[1], 2); vop2(sop, vd, b, a); }
                }
                break;
            }
            case OP_MIN: case OP_MAX: {
                uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2);
                uint32_t mop = flt ? (in.op == OP_MIN ? 0x0Fu : 0x10u) : (sgn ? (in.op == OP_MIN ? 0x11u : 0x12u) : (in.op == OP_MIN ? 0x13u : 0x14u));
                vop2(mop, vd, a, b); break;
            }
            case OP_ABS: {
                uint32_t a = load_op(ir, in.src[0], 1);
                if (flt) { v_mov_imm(2, 0x7FFFFFFFu); vop2(0x1B, vd, a, 2); }
                else { vop2_s0(0x26, 2, 0x80u, a); vop2(0x12, vd, a, 2); }
                break;
            }
            case OP_NEG: {
                uint32_t a = load_op(ir, in.src[0], 1);
                if (flt) { v_mov_imm(2, 0x80000000u); vop2(0x1D, vd, a, 2); }
                else vop2_s0(0x26, vd, 0x80u, a);
                break;
            }
            case OP_RCP:   vop1_tr(0x2A, vd, load_op(ir, in.src[0], 1)); break;
            case OP_SQRT:  vop1_tr(0x33, vd, load_op(ir, in.src[0], 1)); break;
            case OP_RSQRT: vop1_tr(0x2E, vd, load_op(ir, in.src[0], 1)); break;
            case OP_EX2:   vop1_tr(0x25, vd, load_op(ir, in.src[0], 1)); break;
            case OP_LG2:   vop1_tr(0x27, vd, load_op(ir, in.src[0], 1)); break;
            case OP_SIN: case OP_COS: {
                uint32_t a = load_op(ir, in.src[0], 1);
                v_mov_imm(2, 0x3E22F983u); vop2(0x08, 1, a, 2); vop1(0x20, 1, 1);
                vop1_tr(in.op == OP_SIN ? 0x35u : 0x36u, vd, 1); break;
            }
            case OP_POPC: vop3(0x31E, vd, 0x100u + load_op(ir, in.src[0], 1), 0x80u); break;
            case OP_BREV: vop1(0x38, vd, load_op(ir, in.src[0], 1)); break;
            case OP_CLZ:  { uint32_t a = load_op(ir, in.src[0], 1); vop1(0x39, vd, a); vop2_s0(0x13, vd, 0xA0u, vd); break; } // min_u32(v_clz, 32)
            case OP_BFE: {
                uint32_t a = load_op(ir, in.src[0], 6), b = load_op(ir, in.src[1], 2), c = load_op(ir, in.src[2], 1);
                vop3(sgn ? 0x211u : 0x210u, vd, 0x100u + a, 0x100u + b, 0x100u + c); break;
            }
            case OP_BFI: {
                // PTX bfi.b32 d, f, b, start, len -> insert len bits of f at start into b
                uint32_t st_r = load_op(ir, in.src[2], 1), ln_r = load_op(ir, in.src[3], 2);
                v_mov_imm(7, 1u); vop2(0x18, 6, ln_r, 7); vop2_s0(0x25, 6, 0xC1u, 6); vop2(0x18, 6, st_r, 6);
                uint32_t f_r = load_op(ir, in.src[0], 7); vop2(0x18, 7, st_r, f_r);
                uint32_t b_r = load_op(ir, in.src[1], 1); vop3(0x212, vd, 0x106u, 0x107u, 0x100u + b_r); break;
            }
            case OP_CVT: {
                uint8_t dt = in.ty, st_t = in.src_ty;
                uint32_t a = load_op(ir, in.src[0], 1);
                if (dt == T_F32 && st_t == T_F32) {
                    static constexpr uint8_t RM[4] = {0x23, 0x21, 0x24, 0x22};
                    vop1(RM[(in.flags >> 1) & 3u], vd, a);
                } else if (dt == T_F32 && !PtxIr::is_f(st_t)) {
                    vop1(PtxIr::is_sgn(st_t) ? 0x05u : 0x06u, vd, a);
                } else if (!PtxIr::is_f(dt) && st_t == T_F32) {
                    vop1(PtxIr::is_sgn(dt) ? 0x08u : 0x07u, vd, a);
                } else if (PtxIr::is_64(dt) && !PtxIr::is_64(st_t)) {
                    v_mov(vd, a);
                    if (PtxIr::is_sgn(st_t)) vop2_s0(0x1A, vh, 0x9Fu, a); else v_mov_imm(vh, 0);
                } else if (!PtxIr::is_64(dt) && PtxIr::is_64(st_t)) {
                    v_mov(vd, a);
                } else if (PtxIr::is_64(dt) && PtxIr::is_64(st_t)) {
                    v_mov(vd, a); v_mov(vh, load_op_hi(ir, in.src[0], 2));
                } else {
                    v_mov(vd, a);
                }
                if (in.flags & 1u) { vop2_s0(0x10, vd, 0x80u, vd); vop2_s0(0x0F, vd, 0xF2u, vd); }
                break;
            }
            case OP_SETP: {
                // Float ordered/unordered & int comparisons -> vcc_lo
                uint32_t cop = 0;
                if (flt) {
                    static constexpr uint8_t FC[14] = {0x12,0x15,0x11,0x13,0x14,0x16, 0x1A,0x1D,0x19,0x1B,0x1C,0x1E, 0x17,0x18};
                    cop = FC[in.sub < 14 ? in.sub : 0];
                } else if (sgn) {
                    static constexpr uint8_t SC[6] = {0x42,0x45,0x41,0x43,0x44,0x46};
                    cop = SC[in.sub < 6 ? in.sub : 0];
                } else {
                    static constexpr uint8_t UC[6] = {0x4A,0x4D,0x49,0x4B,0x4C,0x4E};
                    cop = UC[in.sub < 6 ? in.sub : 0];
                }
                if (b64 && !flt) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    if (in.sub == CMP_EQ || in.sub == CMP_NE) {
                        vop2(0x1D, 1, al, bl); vop2(0x1D, 2, ah, bh); vop2(0x1C, 1, 1, 2);
                        vcmp_s0(in.sub == CMP_EQ ? 0x4Au : 0x4Du, 0x80u, 1);
                    } else {
                        vcmp(0x4A, ah, bh); s_mov_s(18, 0x6Au);
                        uint32_t ucop = (in.sub == CMP_LT) ? 0x49u : (in.sub == CMP_LE ? 0x4Bu : (in.sub == CMP_GT ? 0x4Cu : 0x4Eu));
                        vcmp(ucop, al, bl); sop2(0x16, 18, 18, 0x6Au);
                        vcmp(sgn ? (in.sub <= CMP_LE ? 0x41u : 0x44u) : (in.sub <= CMP_LE ? 0x49u : 0x4Cu), ah, bh);
                        sop2(0x18, 0x6Au, 0x6Au, 18);
                    }
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2);
                    vcmp(cop, a, b);
                }
                if (in.src_ty && in.nsrc >= 3) {
                    s_mov_s(18, 0x6Au);
                    uint32_t p3 = load_op(ir, in.src[2], 1, true);
                    vcmp_s0(0x4D, 0x80u, p3);
                    sop2(in.src_ty == 1 ? 0x16u : (in.src_ty == 2 ? 0x18u : 0x1Au), 0x6Au, 18, 0x6Au);
                }
                bool fused = (!guarded && in.dst.kind == OK_REG && ir.use_cnt[in.dst.id] == 1u && ir.def_cnt[in.dst.id] == 1u &&
                              next_ii < ir.ninst && ir.inst[next_ii].bb == in.bb) &&
                             ((ir.inst[next_ii].op == OP_BRA && ir.inst[next_ii].pred_vid == in.dst.id) ||
                              (ir.inst[next_ii].op == OP_SELP && ir.inst[next_ii].src[2].kind == OK_REG && ir.inst[next_ii].src[2].id == in.dst.id));
                if (fused) vcc_vid = in.dst.id;
                else if (in.dst.kind == OK_REG) vop3(0x101, vd, 0x80u, 0x81u, 0x6Au);
                break;
            }
            case OP_SELP: {
                if (!(in.src[2].kind == OK_REG && in.src[2].id == prev_vcc && !in.src[2].neg))
                    vcmp_s0(0x4D, 0x80u, load_op(ir, in.src[2], 6, true));
                uint32_t tv = load_op(ir, in.src[0], 1), fv = load_op(ir, in.src[1], 2);
                v_cndmask(vd, fv, tv);
                if (b64) {
                    uint32_t tvh = load_op_hi(ir, in.src[0], 1), fvh = load_op_hi(ir, in.src[1], 2);
                    v_cndmask(vh, fvh, tvh);
                }
                break;
            }
            case OP_SHFL: {
                // src[0]=val, src[1]=lane/mask/delta, src[2]=clamp/segmask
                uint32_t val = load_op(ir, in.src[0], 4), arg = load_op(ir, in.src[1], 5);
                vop3(0x31F, 6, 0xC1u, 0x80u); // v6 = laneid (0..31)
                if (in.sub == SHFL_IDX) {
                    v_mov_imm(1, 31u); vop2(0x1B, 7, arg, 1);
                } else if (in.sub == SHFL_BFLY) {
                    v_mov_imm(1, 31u); vop2(0x1B, 7, arg, 1); vop2(0x1D, 7, 6, 7);
                } else if (in.sub == SHFL_DOWN) {
                    uint32_t cl = load_op(ir, in.src[2], 2);
                    v_mov_imm(1, 31u); vop2(0x1B, 2, cl, 1); vop2(0x1B, 1, arg, 1);
                    vop2(0x25, 7, 6, 1); vcmp(0x4E, 2, 7); v_cndmask(7, 6, 7); // if (lane+delta <= clamp) lane+delta else lane
                } else { // SHFL_UP
                    uint32_t cl = load_op(ir, in.src[2], 2);
                    v_mov_imm(1, 31u); vop2(0x1B, 2, cl, 1); vop2(0x1B, 1, arg, 1);
                    vop2(0x26, 7, 6, 1); vcmp(0x4E, 6, 1); v_cndmask(7, 6, 7);
                }
                vop2_s0(0x18, 7, 0x82u, 7); // byte addr = src_lane * 4
                ds_bpermute(vd, 7, val);
                if (in.dst_pred != 0xFFFFu) v_mov_imm(ir.preg[in.dst_pred], 1u);
                break;
            }
            case OP_BAR:
                flush_all(); s_wait_vs(); s_barrier(); reset_alu(); break;
            case OP_MEMBAR:
                flush_all(); s_wait_vs(); s_gl0_inv(); break;
            case OP_BRA: {
                flush_all();
                uint32_t tb = in.src[0].id, fb = in.bb + 1u;
                if (in.pred_vid == 0xFFFFu) {
                    if (ir.nbb > 1) go(tb, 0x7Eu);
                } else {
                    if (in.pred_vid != prev_vcc) vcmp_s0(0x4D, 0x80u, ir.preg[in.pred_vid]);
                    if (in.pred_inv) {
                        go(fb, 0x6Au); sop2(0x22, 18, 0x7Eu, 0x6Au); go(tb, 18);
                    } else {
                        go(tb, 0x6Au); sop2(0x22, 18, 0x7Eu, 0x6Au); go(fb, 18);
                    }
                }
                break;
            }
            case OP_RET: {
                flush_all();
                if (in.pred_vid == 0xFFFFu) {
                    if (ir.nbb > 1) { if (big_cfg) v_mov_imm(7, 0xFFFFu); else sop2(0x22, 16, 16, 0x7Eu); }
                } else {
                    if (in.pred_vid != prev_vcc) vcmp_s0(0x4D, 0x80u, ir.preg[in.pred_vid]);
                    if (in.pred_inv) sop2(0x22, 0x6Au, 0x7Eu, 0x6Au);
                    if (big_cfg) { v_mov_imm(1, 0xFFFFu); v_cndmask(7, 7, 1); }
                    else { sop2(0x22, 16, 16, 0x6Au); sop2(0x22, 18, 0x7Eu, 0x6Au); if (in.bb + 1u < ir.nbb) go(in.bb + 1u, 18); }
                }
                break;
            }
            default: st = GPUKC_ERR_UNSUPPORTED_OP; break;
        }

        if (guarded) { flush_all(); s_mov_s(0x7Eu, 19); reset_alu(); }
    }

    HD_STAGE GpukcStatus emit(PtxIr& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint32_t*>(out_bytes);
        cap = out_cap_bytes >> 2; len = 0; ov = false; st = GPUKC_OK; arch = target_arch;
        hidden_base = (ir.param_bytes + 7u) & ~7u;
        vcc_vid = 0xFFFFu; big_cfg = (ir.nbb > 64u);
        has_vm_p = has_lgkm_p = false;
        for (uint32_t i = 0; i < 4u; ++i) vm_m[i] = lgkm_m[i] = 0;
        for (uint32_t i = 0; i < 256u; ++i) v_age[i] = 0;
        valu_seq = 1; valu_ready = 0; vcc_age = 0; vcc_src = 0;

        r_tidx = 8; r_tidy = 9; r_tidz = 10;
        uint32_t base_reg = ir.uses_tid_yz ? 12u : (ir.uses_tid_x ? 10u : 8u);
        if (!ir.alloc_regs(base_reg, 248)) return GPUKC_ERR_OUT_OF_SCRATCH;

        // Prologue: unpack workitem IDs into preserved VGPRs (v8=x, v9=y, v10=z) so v0..v7 are 100% free scratch
        if (is_r2()) {
            if (ir.uses_tid_yz) { v_mov(r_tidz, 2); v_mov(r_tidy, 1); v_mov(r_tidx, 0); }
            else if (ir.uses_tid_x) v_mov(r_tidx, 0);
        } else {
            if (ir.uses_tid_yz) {
                vop3(0x210, r_tidz, 0x100u, 0x94u, 0x8Au); // (v0 >> 20) & 0x3FF
                vop3(0x210, r_tidy, 0x100u, 0x8Au, 0x8Au); // (v0 >> 10) & 0x3FF
                v_mov_imm(1, 0x3FFu); vop2(0x1B, r_tidx, 0, 1);
            } else if (ir.uses_tid_x) {
                v_mov_imm(1, 0x3FFu); vop2(0x1B, r_tidx, 0, 1);
            }
        }

        if (ir.nbb == 1) {
            for (uint32_t i = ir.bb_start[0]; i < ir.bb_end[0] && st == GPUKC_OK; ++i)
                emit_inst(ir, i, i + 1 < ir.bb_end[0] ? i + 1 : 0xFFFFFFFFu);
            flush_all(); s_endpgm();
        } else if (big_cfg) {
            v_mov_imm(7, 0);
            uint32_t loop_top = len;
            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUKC_OK; ++ri) {
                uint32_t b = ir.rpo[ri]; reset_alu();
                v_mov_imm(1, b); vcmp(0x4A, 7, 1);
                s_and_saveexec(17, 0x6Au);
                uint32_t br_skip = s_br(1);
                for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b] && st == GPUKC_OK; ++i)
                    emit_inst(ir, i, i + 1 < ir.bb_end[b] ? i + 1 : 0xFFFFFFFFu);
                if (ir.bb_start[b] == ir.bb_end[b] || (ir.inst[ir.bb_end[b] - 1].op != OP_BRA && ir.inst[ir.bb_end[b] - 1].op != OP_RET))
                    if (b + 1u < ir.nbb) go(b + 1u, 0x7Eu);
                flush_all(); patch_br(br_skip, len); s_mov_s(0x7Eu, 17); reset_alu();
            }
            if (ir.has_backedge) { v_mov_imm(1, 0xFFFFu); vcmp(0x4D, 7, 1); w(0xBF07806Au); patch_br(s_br(0), loop_top); }
            s_endpgm();
        } else {
            uint32_t bb_pos[MAX_BBS], back_ri = ir.rpo_n;
            for (uint32_t i = 0; i < ir.nbb; ++i) bb_pos[i] = 0;
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                uint64_t sm[4] = {ir.succ[ir.rpo[ri]][0], ir.succ[ir.rpo[ri]][1], ir.succ[ir.rpo[ri]][2], ir.succ[ir.rpo[ri]][3]};
                for (uint32_t v = PtxIr::bs_pop_first(sm); v != 0xFFFFFFFFu; v = PtxIr::bs_pop_first(sm))
                    if (ir.rpos[v] <= ri && ir.rpos[v] < back_ri) back_ri = ir.rpos[v];
            }
            uint32_t sl_h = 0xFFFFFFFFu, sl_l = 0xFFFFFFFFu, sl_m = 0xFFFFFFFFu;
            bool has_sl = ir.find_simple_loop(sl_h, sl_l, sl_m);
            s_mov_s(16, 0x7Eu); s_mov_s(20, 0x7Eu);
            for (uint32_t ri = 1; ri < ir.rpo_n; ++ri) s_mov_s(20u + ir.rpo[ri], 0x80u);
            uint32_t loop_top = len;

            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUKC_OK; ++ri) {
                if (ri == back_ri) loop_top = len;
                uint32_t b = ir.rpo[ri];
                if (has_sl && b == sl_h) {
                    s_mov_s(0x7Eu, 20u + sl_h); s_mov_s(20u + sl_h, 0x80u);
                    uint32_t br_skip = s_br(1);
                    s_mov_s(17, 0x7Eu);
                    while (len & 15u) w(0xBF800000u); // s_nop 0 (64B I-cache align)
                    uint32_t hdr_pos = len; bb_pos[sl_h] = len; reset_alu();
                    uint32_t ri_end = ir.rpos[sl_l], br_exit[4], n_exit = 0;
                    for (uint32_t li = ri; li <= ri_end && st == GPUKC_OK; ++li) {
                        uint32_t lb = ir.rpo[li];
                        uint32_t ps = ir.bb_start[lb], pe = ir.bb_end[lb];
                        uint32_t last = (pe > ps && (ir.inst[pe - 1].op == OP_BRA || ir.inst[pe - 1].op == OP_RET)) ? pe - 1 : pe;
                        for (uint32_t i = ps; i < last && st == GPUKC_OK; ++i)
                            emit_inst(ir, i, i + 1 < pe ? i + 1 : 0xFFFFFFFFu);
                        flush_all();
                        if (last < pe) {
                            const Inst& t = ir.inst[last];
                            if (t.op == OP_BRA && t.pred_vid == 0xFFFFu) {
                                if (t.src[0].id == sl_h) patch_br(s_br(2), hdr_pos);
                            } else if (t.op == OP_BRA) {
                                if (t.pred_vid != vcc_vid) vcmp_s0(0x4D, 0x80u, ir.preg[t.pred_vid]);
                                vcc_vid = 0xFFFFu;
                                uint32_t tb = t.pred_inv ? (lb + 1u) : t.src[0].id;
                                uint32_t fb = t.pred_inv ? t.src[0].id : (lb + 1u);
                                if (tb == sl_m) {
                                    sop2(0x22, 0x7Eu, 0x7Eu, 0x6Au);
                                    if (fb == sl_h) patch_br(s_br(2), hdr_pos);
                                    else if (n_exit < 4u) br_exit[n_exit++] = s_br(1);
                                } else {
                                    sop2(0x16, 0x7Eu, 0x7Eu, 0x6Au);
                                    if (tb == sl_h) patch_br(s_br(2), hdr_pos);
                                    else if (n_exit < 4u) br_exit[n_exit++] = s_br(1);
                                }
                            }
                        }
                    }
                    for (uint32_t k = 0; k < n_exit; ++k) patch_br(br_exit[k], len);
                    go(sl_m, 17);
                    patch_br(br_skip, len); reset_alu();
                    ri = ri_end; continue;
                }
                if (ri == back_ri) { while (len & 15u) w(0xBF800000u); loop_top = len; }
                bb_pos[b] = len; reset_alu();
                uint32_t br_defer = 0xFFFFFFFFu;
                if (ir.has_backedge && PtxIr::bs_get(ir.bb_barrier, b)) { w(0xBF070000u | (16u << 8) | (20u + b)); br_defer = s_br(0); }
                s_mov_s(0x7Eu, 20u + b); s_mov_s(20u + b, 0x80u);
                uint32_t br_skip = s_br(1);
                for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b] && st == GPUKC_OK; ++i)
                    emit_inst(ir, i, i + 1 < ir.bb_end[b] ? i + 1 : 0xFFFFFFFFu);
                if (ir.bb_start[b] == ir.bb_end[b] || (ir.inst[ir.bb_end[b] - 1].op != OP_BRA && ir.inst[ir.bb_end[b] - 1].op != OP_RET))
                    if (b + 1u < ir.nbb) go(b + 1u, 0x7Eu);
                flush_all(); patch_br(br_skip, len); reset_alu();
                if (br_defer != 0xFFFFFFFFu) { patch_br(br_defer, len); reset_alu(); }
                if (!ir.has_barrier) {
                    uint32_t ih = 0xFFFFFFFFu;
                    uint64_t sm[4] = {ir.succ[b][0], ir.succ[b][1], ir.succ[b][2], ir.succ[b][3]};
                    for (uint32_t v = PtxIr::bs_pop_first(sm); v != 0xFFFFFFFFu; v = PtxIr::bs_pop_first(sm))
                        if (ir.rpos[v] <= ri && (ih == 0xFFFFFFFFu || ir.rpos[v] > ir.rpos[ih])) ih = v;
                    if (ih != 0xFFFFFFFFu) { w(0xBF078000u | (20u + ih)); patch_br(s_br(0), bb_pos[ih]); }
                }
            }
            if (ir.has_backedge && !has_sl) { w(0xBF078000u | 16u); patch_br(s_br(0), loop_top); }
            s_endpgm();
        }
        if (st != GPUKC_OK) return st;
        if (ov) return GPUKC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 4u; return GPUKC_OK;
    }
};

} // namespace gpukc
