#pragma once
#include "ptx_ir.hpp"

namespace gpukc {

struct RdnaEmitter {
    struct SLoad { uint8_t sr, vd, vh, kind; }; // kind: 0=32b, 1=64b, 2=lo16, 3=hi16
    struct PendFmac { uint16_t s0; uint8_t d, s1; };
    struct DsPend { uint8_t vd, dn; };
    uint32_t* buf;
    uint32_t  cap, len, arch, hidden_base, vcc_vid, r_pc, r_tidx, r_tidy, r_tidz, delay_pos;
    uint16_t  v_age[256], vcc_age, valu_seq, valu_ready;
    uint64_t  vm_m[4], ds_m[4], tr_m[4];
    SLoad     sloads[16];
    PendFmac  pfmac[32];
    DsPend    ds_q[8];
    uint8_t   vcc_src, nsload, s_cur, npfmac, nds_q, delay_skip, delay_pack_off, vopd_off;
    bool      ov, big_cfg, has_vm_p, has_ds_p, has_ds_st, has_tr_p, has_psg_p, bar_vscnt;
    GpukcStatus st;

    HD_FAST bool is_r2() const { return arch == GPUKC_TARGET_RDNA2; }
    HD_FAST bool is_r4() const { return arch == GPUKC_TARGET_RDNA4; }
    HD_FAST void w(uint32_t x) { if (len < cap) buf[len++] = x; else ov = true; }
    HD_FAST void w2(uint32_t a, uint32_t b) { w(a); w(b); }
    HD_FAST void count_inst() { if (delay_pos != 0xFFFFFFFFu) { if (delay_skip < 6u) delay_skip++; else delay_pos = 0xFFFFFFFFu; } }
    HD_FAST void break_delay() { delay_pos = 0xFFFFFFFFu; }

    HD_FAST void s_wait_lgkm() { w(is_r4() ? 0xBFC70000u : (is_r2() ? 0xBF8CC07Fu : 0xBF89FC07u)); count_inst(); }
    HD_FAST void s_wait_ds(uint32_t rem = 0) {
        rem &= 0x3Fu;
        w(is_r4() ? (0xBFC60000u | rem) : (is_r2() ? (0xBF8CC07Fu | (rem << 8)) : (0xBF89FC07u | (rem << 4))));
        count_inst();
    }
    HD_FAST void s_wait_vm()   { w(is_r4() ? 0xBFC00000u : (is_r2() ? 0xBF8C3F70u : 0xBF8903F7u)); count_inst(); }
    HD_FAST void s_wait_vs()   { w(is_r4() ? 0xBFC10000u : (is_r2() ? 0xBBFD0000u : 0xBC7C0000u)); count_inst(); }
    HD_FAST void s_depctr()    { break_delay(); w(is_r2() ? 0xBFA30FFFu : 0xBF880FFFu); }
    HD_FAST void s_barrier()   { break_delay(); if (is_r4()) w2(0xBE804EC1u, 0xBF94FFFFu); else w(is_r2() ? 0xBF8A0000u : 0xBFBD0000u); }
    HD_FAST void s_gl0_inv()   { break_delay(); if (is_r4()) { w(0xEE0AC07Cu); w(0x00080000u); w(0u); } else w2(is_r2() ? 0xE1C40000u : 0xE0AC0000u, 0u); }
    HD_FAST void s_endpgm()    { break_delay(); w(is_r2() ? 0xBF810000u : 0xBFB00000u); }

    HD_FAST void flush_vm() {
        if (!has_vm_p) return;
        s_wait_vm();
        vm_m[0] = vm_m[1] = vm_m[2] = vm_m[3] = 0;
        has_vm_p = false;
    }
    HD_FAST void flush_ds() {
        if (!has_ds_p && !has_ds_st) return;
        s_wait_ds(0);
        ds_m[0] = ds_m[1] = ds_m[2] = ds_m[3] = 0;
        nds_q = 0;
        has_ds_p = has_ds_st = false;
    }
    HD_STAGE void drain_ds(int32_t hit) {
        uint32_t rem = uint32_t(nds_q - 1u - uint32_t(hit));
        s_wait_ds(rem);
        for (uint32_t i = 0; i < rem; ++i) ds_q[i] = ds_q[uint32_t(hit) + 1u + i];
        nds_q = uint8_t(rem);
        ds_m[0] = ds_m[1] = ds_m[2] = ds_m[3] = 0;
        for (uint32_t i = 0; i < nds_q; ++i)
            for (uint32_t k = 0; k < ds_q[i].dn; ++k)
                ds_m[(ds_q[i].vd + k) >> 6] |= (1ull << ((ds_q[i].vd + k) & 63u));
        has_ds_p = (nds_q > 0);
    }
    HD_STAGE void flush_ds_for(uint32_t v) {
        if (!has_ds_p) return;
        if (has_ds_st || !nds_q) { flush_ds(); return; }
        int32_t hit = -1;
        for (int32_t i = int32_t(nds_q) - 1; i >= 0; --i)
            if (v >= ds_q[i].vd && v < uint32_t(ds_q[i].vd) + ds_q[i].dn) { hit = i; break; }
        if (hit < 0) flush_ds(); else drain_ds(hit);
    }
    HD_FAST void flush_tr() {
        if (!has_tr_p) return;
        if (!is_r2()) s_depctr();
        for (uint32_t i = 0; i < 4u; ++i) {
            uint64_t m = tr_m[i];
            while (m) { uint32_t b = ctz64(m); m &= m - 1; v_age[(i << 6) | b] = 0; }
            tr_m[i] = 0;
        }
        has_tr_p = false;
    }
    HD_STAGE void flush_sloads() {
        if (!nsload && !has_psg_p) return;
        s_wait_lgkm();
        has_psg_p = false;
        for (uint32_t i = 0; i < nsload; ++i) {
            const SLoad& sl = sloads[i];
            if (sl.kind == 1u) { v_mov_s(sl.vd, sl.sr); v_mov_s(sl.vh, sl.sr + 1u); }
            else if (sl.kind == 2u) { s_and_imm(sl.sr, sl.sr, 0xFFFFu); v_mov_s(sl.vd, sl.sr); }
            else if (sl.kind == 3u) { s_lshr_imm(sl.sr, sl.sr, 16u); v_mov_s(sl.vd, sl.sr); }
            else if (sl.kind == 4u) { s_and_imm(sl.sr, sl.sr, 0xFFFFu); }
            else if (sl.kind == 5u) { s_lshr_imm(sl.sr, sl.sr, 16u); }
            else v_mov_s(sl.vd, sl.sr);
        }
        nsload = 0; s_cur = 0;
    }
    HD_FAST uint32_t alloc_sload(bool b64) {
        uint32_t need = b64 ? 2u : 1u;
        if (b64 && (s_cur & 1u)) s_cur++;
        if (s_cur + need > 16u || nsload >= 16u) flush_sloads();
        uint32_t idx = s_cur; s_cur = uint8_t(s_cur + need);
        return idx < 10u ? (6u + idx) : (84u + (idx - 10u));
    }
    HD_STAGE void flush_fmac() {
        if (!npfmac) return;
        uint32_t n = npfmac; npfmac = 0;
        uint32_t used = 0;
        auto pair_ok = [](uint16_t sX0, uint8_t vX1, uint16_t sY0, uint8_t vY1) -> bool {
            if ((vX1 & 3u) == (vY1 & 3u)) return false;
            if ((sX0 & 0x100u) && (sY0 & 0x100u) && ((sX0 & 3u) == (sY0 & 3u))) return false;
            if (sX0 < 0x80u && sY0 < 0x80u && sX0 != sY0) return false;
            return true;
        };
        for (uint32_t i = 0; i < n; ++i) {
            if (used & (1u << i)) continue;
            const PendFmac& a = pfmac[i];
            uint32_t match = 0xFFFFFFFFu; bool swap_b = false;
            for (uint32_t j = i + 1u; j < n; ++j) {
                if (used & (1u << j)) continue;
                const PendFmac& b = pfmac[j];
                if ((a.d & 1u) == (b.d & 1u)) continue;
                if (pair_ok(a.s0, a.s1, b.s0, b.s1)) { match = j; break; }
                if ((b.s0 & 0x100u) && pair_ok(a.s0, a.s1, 0x100u | b.s1, uint8_t(b.s0 & 0xFFu))) { match = j; swap_b = true; break; }
            }
            used |= (1u << i);
            if (match != 0xFFFFFFFFu) {
                used |= (1u << match);
                const PendFmac& b = pfmac[match];
                uint16_t bs0 = swap_b ? uint16_t(0x100u | b.s1) : b.s0;
                uint8_t  bs1 = swap_b ? uint8_t(b.s0 & 0xFFu) : b.s1;
                uint32_t ss[6] = {a.s0, 0x100u | a.s1, 0x100u | a.d, bs0, 0x100u | bs1, 0x100u | b.d};
                chk_alu_n(ss, 6);
                w2(0xC8000000u | ((uint32_t(a.s1) & 0xFFu) << 9) | (uint32_t(a.s0) & 0x1FFu),
                   ((uint32_t(a.d) & 0xFFu) << 24) | (((uint32_t(b.d) >> 1) & 0x7Fu) << 17) | ((uint32_t(bs1) & 0xFFu) << 9) | (uint32_t(bs0) & 0x1FFu));
                count_inst();
                v_age[a.d] = valu_seq; v_age[b.d] = valu_seq; valu_seq++;
            } else {
                vop2_s0(0x2Bu, a.d, a.s0, a.s1);
            }
        }
    }
    HD_FAST void queue_fmac(uint32_t vd, uint32_t s0, uint32_t vs1) {
        if (is_r2() || vopd_off) { vop2_s0(0x2Bu, vd, s0, vs1); return; }
        bool conflict = (npfmac >= 32u);
        for (uint32_t i = 0; i < npfmac && !conflict; ++i) {
            const PendFmac& p = pfmac[i];
            if (p.d == vd || p.s1 == vd || (p.s0 == (0x100u | vd)) ||
                vs1 == p.d || (s0 == (0x100u | p.d))) conflict = true;
        }
        if (conflict) flush_fmac();
        pfmac[npfmac++] = {uint16_t(s0), uint8_t(vd), uint8_t(vs1)};
    }
    HD_FAST void flush_all() { flush_fmac(); flush_sloads(); flush_vm(); flush_ds(); flush_tr(); }
    HD_FAST void chk_pend_v(uint32_t v) {
        if (v >= 256u) return;
        uint64_t bit = 1ull << (v & 63u);
        if (has_vm_p && (vm_m[v >> 6] & bit)) flush_vm();
        if (has_ds_p && (ds_m[v >> 6] & bit)) flush_ds_for(v);
        if (has_tr_p && (tr_m[v >> 6] & bit)) flush_tr();
    }

    HD_FAST void reset_alu() { valu_ready = uint16_t(valu_seq - 1u); vcc_src = 0; break_delay(); }
    HD_FAST void wait_vcc_r4() { if (is_r4() && vcc_src) { break_delay(); w(vcc_src == 1 ? 0xBF88FFFDu : 0xBF88FFFEu); vcc_src = 0; } }
    HD_STAGE void chk_alu_n(const uint32_t* ss, uint32_t n) {
        bool rd_vcc = false;
        int32_t ds_hit = -1;
        for (uint32_t i = 0; i < n; ++i) {
            if (ss[i] & 0x100u) {
                uint32_t v = ss[i] & 0xFFu;
                uint64_t bit = 1ull << (v & 63u);
                if (has_vm_p && (vm_m[v >> 6] & bit)) flush_vm();
                if (has_tr_p && (tr_m[v >> 6] & bit)) flush_tr();
                if (has_ds_p && (ds_m[v >> 6] & bit)) {
                    if (has_ds_st || !nds_q) { flush_ds(); ds_hit = -1; }
                    else {
                        for (int32_t k = int32_t(nds_q) - 1; k >= 0; --k)
                            if (v >= ds_q[k].vd && v < uint32_t(ds_q[k].vd) + ds_q[k].dn) { if (k > ds_hit) ds_hit = k; break; }
                    }
                }
            }
            if (ss[i] == 0x6Au) rd_vcc = true;
        }
        if (ds_hit >= 0) drain_ds(ds_hit);
        if (rd_vcc) wait_vcc_r4();
        if (is_r2()) return;
        uint32_t d = 99;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t s = ss[i];
            uint16_t ag = (s & 0x100u) ? ((s & 0xFFu) < 256u ? v_age[s & 0xFFu] : 0u) : (s == 0x6Au ? vcc_age : 0u);
            if (ag > valu_ready) { uint32_t a = uint32_t(valu_seq - ag); if (a < d) d = a; }
        }
        if (d >= 1u && d <= 3u) {
            if (!delay_pack_off && delay_pos != 0xFFFFFFFFu && delay_skip >= 1u && delay_skip <= 5u && !ov && delay_pos < cap) {
                buf[delay_pos] |= (uint32_t(delay_skip) << 4) | (d << 7);
                delay_pos = 0xFFFFFFFFu;
            } else {
                delay_pos = len; delay_skip = 0;
                w(0xBF870000u | d);
            }
            valu_ready = uint16_t(valu_seq - d);
        }
    }
    HD_FAST void chk_alu(uint32_t s0, uint32_t s1 = 0, uint32_t s2 = 0) {
        uint32_t ss[3] = {s0, s1, s2};
        chk_alu_n(ss, 3);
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
        count_inst();
    }
    HD_FAST void s_and_imm(uint32_t sd, uint32_t s0, uint32_t imm) { w2((is_r2() ? 0x8700FF00u : 0x8B00FF00u) | ((sd & 0x7Fu) << 16) | (s0 & 0x7Fu), imm); count_inst(); }
    HD_FAST void s_lshl_imm(uint32_t sd, uint32_t s0, uint32_t sh) { w((is_r2() ? 0x8F000000u : 0x84000000u) | ((sd & 0x7Fu) << 16) | ((0x80u + sh) << 8) | (s0 & 0x7Fu)); count_inst(); }
    HD_FAST void s_lshr_imm(uint32_t sd, uint32_t s0, uint32_t sh) { w((is_r2() ? 0x90000000u : 0x85000000u) | ((sd & 0x7Fu) << 16) | ((0x80u + sh) << 8) | (s0 & 0x7Fu)); count_inst(); }
    HD_FAST void s_mul_s(uint32_t sd, uint32_t s0, uint32_t s1)    { w((is_r2() ? 0x93000000u : 0x96000000u) | ((sd & 0x7Fu) << 16) | ((s1 & 0x7Fu) << 8) | (s0 & 0x7Fu)); count_inst(); }
    HD_FAST void s_mov_s(uint32_t sd, uint32_t s0) {
        if (s0 == 0x6Au) chk_alu(0x6Au);
        if (sd == 0x6Au) { vcc_age = 0; vcc_src = 2; }
        w((is_r2() ? 0xBE800300u : 0xBE800000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu)); count_inst();
    }
    HD_FAST void s_and_saveexec(uint32_t sd, uint32_t s0) {
        if (s0 == 0x6Au) chk_alu(0x6Au);
        break_delay();
        w((is_r2() ? 0xBE802400u : 0xBE802000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu));
    }
    HD_FAST void sop2(uint32_t op, uint32_t sd, uint32_t a, uint32_t b) {
        if (a == 0x6Au || b == 0x6Au) chk_alu(0x6Au);
        if (sd == 0x6Au) { vcc_age = 0; vcc_src = 2; }
        if (is_r2()) op = (op == 0x16u) ? 0x0Eu : (op == 0x18u ? 0x10u : (op == 0x1Au ? 0x12u : (op == 0x22u ? 0x14u : op)));
        w(0x80000000u | (op << 23) | ((sd & 0x7Fu) << 16) | ((b & 0xFFu) << 8) | (a & 0xFFu)); count_inst();
    }
    HD_FAST void sop2_imm(uint32_t op, uint32_t sd, uint32_t a, uint32_t imm) {
        int32_t inl = inline_src(imm);
        if (inl >= 0) { sop2(op, sd, a, uint32_t(inl)); return; }
        if (is_r2()) op = (op == 0x16u) ? 0x0Eu : (op == 0x18u ? 0x10u : (op == 0x1Au ? 0x12u : (op == 0x22u ? 0x14u : op)));
        w2(0x80000000u | (op << 23) | ((sd & 0x7Fu) << 16) | 0xFF00u | (a & 0xFFu), imm); count_inst();
    }
    HD_FAST void go(uint32_t b, uint32_t m) {
        if (big_cfg) { v_mov_imm(1, b); vop3(0x101, r_pc, 0x100u + r_pc, 0x101u, m == 0x7Eu ? 0x7Eu : m); }
        else sop2(0x18, 20 + b, 20 + b, m);
    }
    HD_FAST uint32_t s_br(uint32_t kind) {
        break_delay();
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
        count_inst(); wr_v(vd);
    }
    HD_FAST void v_mov_s(uint32_t vd, uint32_t s) { chk_alu(s); chk_pend_v(vd); w(0x7E000200u | ((vd & 0xFFu) << 17) | (s & 0x7Fu)); count_inst(); wr_v(vd); }
    HD_FAST void vop1(uint32_t op, uint32_t vd, uint32_t vs) { chk_alu(0x100u | vs); chk_pend_v(vd); w(0x7E000100u | ((vd & 0xFFu) << 17) | ((op & 0xFFu) << 9) | (vs & 0xFFu)); count_inst(); wr_v(vd); }
    HD_FAST void vop1_tr(uint32_t op, uint32_t vd, uint32_t vs) {
        vop1(op, vd, vs);
        if (vd < 256u) { tr_m[vd >> 6] |= (1ull << (vd & 63u)); has_tr_p = true; }
    }
    HD_FAST uint32_t vop2_op(uint32_t op) const {
        if (is_r2()) { if (op == 0x18u) return 0x1Au; if (op == 0x19u) return 0x16u; if (op == 0x1Au) return 0x18u; }
        else if (is_r4()) { if (op == 0x0Fu) return 0x15u; if (op == 0x10u) return 0x16u; }
        return op;
    }
    HD_FAST void vop2_s0(uint32_t op, uint32_t vd, uint32_t src0, uint32_t vs1) {
        chk_alu(src0, 0x100u | vs1, op == 0x2Bu ? (0x100u | vd) : 0u); chk_pend_v(vd);
        w((vop2_op(op) << 25) | ((vd & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); count_inst(); wr_v(vd);
    }
    HD_FAST void vop2_lit(uint32_t op, uint32_t vd, uint32_t imm, uint32_t vs1) {
        int32_t inl = inline_src(imm);
        if (inl >= 0) { vop2_s0(op, vd, uint32_t(inl), vs1); return; }
        chk_alu(0x100u | vs1, op == 0x2Bu ? (0x100u | vd) : 0u); chk_pend_v(vd);
        w2((vop2_op(op) << 25) | ((vd & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | 0xFFu, imm); count_inst(); wr_v(vd);
    }
    HD_FAST void vop2(uint32_t op, uint32_t vd, uint32_t vs0, uint32_t vs1) { vop2_s0(op, vd, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void vop3(uint32_t op10, uint32_t vd, uint32_t s0, uint32_t s1, uint32_t s2 = 0, uint32_t sd = 0, uint32_t w1_hi = 0) {
        if (op10 == 0x237u) chk_alu(0x6Au);
        if (is_r2()) {
            static constexpr uint16_t R3[17] = {0x32C,0x32D,0x32E,0x213,0x227,0x2FC,0x237,0x210,0x211,0x212,0x31E,0x31F,0x300,0x301,0x120,0x121,0x327};
            static constexpr uint16_t R2[17] = {0x169,0x16A,0x16C,0x14B,0x15F,0x16D,0x16F,0x148,0x149,0x14A,0x364,0x365,0x30F,0x310,0x128,0x129,0x164};
            if (op10 == 0x328u) op10 = 0x165u;
            else for (uint32_t k = 0; k < 17u; ++k) if (op10 == R3[k]) { op10 = R2[k]; break; }
            if (sd == 0x7Cu) sd = 0x7Du;
        } else if (is_r4() && (op10 == 0x327u || op10 == 0x328u)) {
            chk_alu(s0, s1); w((op10 == 0x327u ? 0x04000000u : 0x0C000000u) | ((vd & 0xFFu) << 17) | ((s1 & 0xFFu) << 9) | (s0 & 0x1FFu));
            count_inst(); wr_v(vd); wr_v(vd + 1); return;
        }
        chk_alu(s0, s1, s2); chk_pend_v(vd);
        w2(0xD4000000u | (op10 << 16) | ((sd & 0x7Fu) << 8) | (vd & 0xFFu), w1_hi | ((s2 & 0x1FFu) << 18) | ((s1 & 0x1FFu) << 9) | (s0 & 0x1FFu));
        count_inst(); wr_v(vd, sd == 0x6Au);
    }
    HD_FAST void vcmp_s0(uint32_t op8, uint32_t src0, uint32_t vs1) {
        if (is_r2()) {
            if (op8 >= 0x10u && op8 <= 0x1Fu) op8 -= 0x10u;
            else if (op8 >= 0x40u && op8 <= 0x47u) op8 = 0x80u + (op8 - 0x40u);
            else if (op8 >= 0x48u && op8 <= 0x4Fu) op8 = 0xC0u + (op8 - 0x48u);
        }
        chk_alu(src0, 0x100u | vs1);
        w(0x7C000000u | ((op8 & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); count_inst(); vcc_age = valu_seq++; vcc_src = 1;
    }
    HD_FAST void vcmpx_s0(uint32_t op8, uint32_t src0, uint32_t vs1) {
        if (is_r2()) {
            if (op8 >= 0x10u && op8 <= 0x1Fu) op8 = (op8 - 0x10u) | 0x10u;
            else if (op8 >= 0x40u && op8 <= 0x47u) op8 = (0x80u + (op8 - 0x40u)) | 0x10u;
            else if (op8 >= 0x48u && op8 <= 0x4Fu) op8 = (0xC0u + (op8 - 0x48u)) | 0x10u;
        }
        chk_alu(src0, 0x100u | vs1);
        break_delay();
        w((is_r2() ? 0x7C000000u : 0x7D000000u) | ((op8 & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu));
    }
    HD_FAST void vcmp(uint32_t op8, uint32_t vs0, uint32_t vs1) { vcmp_s0(op8, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void v_mov(uint32_t vd, uint32_t vs) { if (vd != vs) vop1(0x01, vd, vs); }
    HD_FAST void v_mul_lo_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32C, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_mul_hi_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32D, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_mul_hi_i32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32E, vd, 0x100u + a, 0x100u + b); }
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

    HD_FAST void ds_load(uint32_t vd, uint32_t va, uint32_t off = 0, uint32_t wc = 4u) {
        static constexpr uint32_t OP[7] = {0xD8E80000u, 0xD8E40000u, 0xD8F00000u, 0xD8EC0000u, 0xD8D80000u, 0xD9D80000u, 0xDBFC0000u};
        uint32_t dn = (wc == 6u) ? 4u : ((wc == 5u) ? 2u : 1u);
        chk_pend_v(va);
        for (uint32_t k = 0; k < dn; ++k) chk_pend_v(vd + k);
        if (nds_q >= 8u) flush_ds();
        w2(OP[wc] | (off & 0xFFFFu), ((vd & 0xFFu) << 24) | (va & 0xFFu));
        count_inst();
        for (uint32_t k = 0; k < dn; ++k) ds_m[(vd + k) >> 6] |= (1ull << ((vd + k) & 63u));
        ds_q[nds_q++] = {uint8_t(vd), uint8_t(dn)};
        has_ds_p = true;
    }
    HD_FAST void ds_store(uint32_t va, uint32_t vd, uint32_t off = 0, uint32_t wc = 4u) {
        static constexpr uint32_t OP[6] = {0xD8780000u, 0xD8780000u, 0xD87C0000u, 0xD87C0000u, 0xD8340000u, 0xD9340000u};
        bool b64 = (wc == 5u);
        chk_pend_v(va); chk_pend_v(vd); if (b64) chk_pend_v(vd + 1);
        w2(OP[wc] | (off & 0xFFFFu), ((vd & 0xFFu) << 8) | (va & 0xFFu));
        count_inst();
        has_ds_st = true;
    }
    HD_FAST void ds_bpermute(uint32_t vd, uint32_t va, uint32_t vdata) {
        chk_alu(0x100u | va, 0x100u | vdata); chk_pend_v(vd);
        w2(0xDACC0000u, ((vd & 0xFFu) << 24) | ((vdata & 0xFFu) << 8) | (va & 0xFFu));
        count_inst();
        s_wait_ds(); wr_v(vd);
    }
    HD_FAST void ds_rmw(uint32_t aop, uint32_t vd, uint32_t va, uint32_t vv, bool sgn) {
        chk_pend_v(va); chk_pend_v(vv);
        uint8_t op = (aop == AT_ADD) ? 0x80 : (aop == AT_AND ? 0xA4 : (aop == AT_OR ? 0xA8 : (aop == AT_XOR ? 0xAC :
                     (aop == AT_MIN ? (sgn ? 0x94 : 0x9C) : (aop == AT_MAX ? (sgn ? 0x98 : 0xA0) : 0xB4)))));
        uint32_t d = vd ? vd : 1u;
        w2(0xD8000000u | (uint32_t(op) << 16), ((d & 0xFFu) << 24) | ((vv & 0xFFu) << 8) | (va & 0xFFu));
        count_inst();
        s_wait_ds(); wr_v(d);
    }
    HD_FAST void ds_cmpxchg(uint32_t vd, uint32_t va, uint32_t vc, uint32_t vv) {
        chk_pend_v(va); chk_pend_v(vc); chk_pend_v(vv);
        uint32_t d = vd ? vd : 1u;
        w2(0xD8C00000u, ((d & 0xFFu) << 24) | ((vv & 0xFFu) << 16) | ((vc & 0xFFu) << 8) | (va & 0xFFu));
        count_inst();
        s_wait_ds(); wr_v(d);
    }

    HD_FAST void emit_flat_g(uint32_t op, uint32_t vd, uint32_t va, uint32_t vs, uint32_t off, bool is_st, bool is_at = false) {
        if (is_r4()) {
            w(op);
            w((is_at ? 0x00100000u : 0u) | ((is_st || is_at) ? ((vs & 0xFFu) << 23) : 0u) | (is_st ? 0u : (vd & 0xFFu)));
            w((va & 0xFFu) | ((off & 0xFFFFFFu) << 8));
        } else {
            w2(op | (off & (is_r2() ? 0xFFFu : 0x1FFFu)),
               (is_st ? 0u : ((vd & 0xFFu) << 24)) | (is_r2() ? 0x007D0000u : 0x007C0000u) | ((is_st || is_at) ? ((vs & 0xFFu) << 8) : 0u) | (va & 0xFFu));
        }
        count_inst();
    }
    HD_FAST void g_load(uint32_t vd, uint32_t va, uint32_t off = 0, uint32_t wc = 4u) {
        static constexpr uint32_t OP[3][7] = {
            {0xDC208000u,0xDC248000u,0xDC288000u,0xDC2C8000u,0xDC308000u,0xDC348000u,0xDC388000u},
            {0xDC420000u,0xDC460000u,0xDC4A0000u,0xDC4E0000u,0xDC520000u,0xDC560000u,0xDC5E0000u},
            {0xEE04007Cu,0xEE04407Cu,0xEE04807Cu,0xEE04C07Cu,0xEE05007Cu,0xEE05407Cu,0xEE05C07Cu}};
        chk_pend_v(va); chk_pend_v(va + 1);
        uint32_t dn = (wc == 6u) ? 4u : ((wc == 5u) ? 2u : 1u);
        for (uint32_t k = 0; k < dn; ++k) chk_pend_v(vd + k);
        emit_flat_g(OP[arch][wc], vd, va, 0, off, false);
        for (uint32_t k = 0; k < dn; ++k) vm_m[(vd + k) >> 6] |= (1ull << ((vd + k) & 63u));
        has_vm_p = true;
    }
    HD_FAST void g_store(uint32_t va, uint32_t vd, uint32_t off = 0, uint32_t wc = 4u) {
        static constexpr uint32_t OP[3][7] = {
            {0xDC608000u,0xDC608000u,0xDC688000u,0xDC688000u,0xDC708000u,0xDC748000u,0xDC788000u},
            {0xDC620000u,0xDC620000u,0xDC660000u,0xDC660000u,0xDC6A0000u,0xDC6E0000u,0xDC760000u},
            {0xEE06007Cu,0xEE06007Cu,0xEE06407Cu,0xEE06407Cu,0xEE06807Cu,0xEE06C07Cu,0xEE07407Cu}};
        chk_pend_v(va); chk_pend_v(va + 1);
        uint32_t dn = (wc == 6u) ? 4u : ((wc == 5u) ? 2u : 1u);
        for (uint32_t k = 0; k < dn; ++k) chk_pend_v(vd + k);
        emit_flat_g(OP[arch][wc], 0, va, vd, off, true);
    }
    HD_FAST void g_atomic(uint32_t idx, uint32_t vd, uint32_t va, uint32_t vv, bool cas = false, bool b64 = false) {
        static constexpr uint32_t A32[3][10] = {
            {0xDCC98000u,0xDCE58000u,0xDCE98000u,0xDCED8000u,0xDCD58000u,0xDCDD8000u,0xDCD98000u,0xDCE18000u,0xDCC18000u,0xDCC58000u},
            {0xDCD64000u,0xDCF24000u,0xDCF64000u,0xDCFA4000u,0xDCE24000u,0xDCEA4000u,0xDCE64000u,0xDCEE4000u,0xDCCE4000u,0xDCD24000u},
            {0xEE0D407Cu,0xEE0F007Cu,0xEE0F407Cu,0xEE0F807Cu,0xEE0E007Cu,0xEE0E807Cu,0xEE0E407Cu,0xEE0EC07Cu,0xEE0CC07Cu,0xEE0D007Cu}};
        static constexpr uint32_t A64[3][10] = {
            {0xDD498000u,0xDD658000u,0xDD698000u,0xDD6D8000u,0xDD558000u,0xDD5D8000u,0xDD598000u,0xDD618000u,0xDD418000u,0xDD458000u},
            {0xDD0E4000u,0xDD2A4000u,0xDD2E4000u,0xDD324000u,0xDD1A4000u,0xDD224000u,0xDD1E4000u,0xDD264000u,0xDD064000u,0xDD0A4000u},
            {0xEE10C07Cu,0xEE12807Cu,0xEE12C07Cu,0xEE13007Cu,0xEE11807Cu,0xEE12007Cu,0xEE11C07Cu,0xEE12407Cu,0xEE10407Cu,0xEE10807Cu}};
        chk_pend_v(va); chk_pend_v(va + 1); chk_pend_v(vv); if (b64 || cas) chk_pend_v(vv + 1);
        uint32_t d = vd ? vd : 1u, slot = cas ? 9u : idx;
        emit_flat_g(b64 ? A64[arch][slot] : A32[arch][slot], d, va, vv, 0, false, true);
        s_wait_vm(); wr_v(d); if (b64) wr_v(d + 1);
    }

    HD_STAGE void emit_sreg(uint32_t vd, uint32_t sr, bool allow_batch = false) {
        switch (sr) {
            case SR_TID_X: v_mov(vd, r_tidx); break;
            case SR_TID_Y: v_mov(vd, r_tidy); break;
            case SR_TID_Z: v_mov(vd, r_tidz); break;
            case SR_CTAID_X: v_mov_s(vd, is_r4() ? 0x75u : 2u); break;
            case SR_CTAID_Y:
                if (!is_r4()) v_mov_s(vd, 3u);
                else { s_and_imm(90, 0x73u, 0xFFFFu); v_mov_s(vd, 90); }
                break;
            case SR_CTAID_Z:
                if (!is_r4()) v_mov_s(vd, 4u);
                else { s_lshr_imm(90, 0x73u, 16u); v_mov_s(vd, 90); }
                break;
            case SR_NCTAID_X: case SR_NCTAID_Y: case SR_NCTAID_Z: {
                uint32_t off = hidden_base + (sr - SR_NCTAID_X) * 4u;
                if (allow_batch) { uint32_t s = alloc_sload(false); s_load(0, s, 0, off); sloads[nsload++] = {uint8_t(s), uint8_t(vd), 0, 0}; }
                else { s_load(0, 90, 0, off); s_wait_lgkm(); v_mov_s(vd, 90); }
                break;
            }
            case SR_NTID_X:
                if (allow_batch) { uint32_t s = alloc_sload(false); s_load(0, s, 0, hidden_base + 12u); sloads[nsload++] = {uint8_t(s), uint8_t(vd), 0, 2}; }
                else { s_load(0, 90, 0, hidden_base + 12u); s_wait_lgkm(); s_and_imm(90, 90, 0xFFFFu); v_mov_s(vd, 90); }
                break;
            case SR_NTID_Y:
                if (allow_batch) { uint32_t s = alloc_sload(false); s_load(0, s, 0, hidden_base + 12u); sloads[nsload++] = {uint8_t(s), uint8_t(vd), 0, 3}; }
                else { s_load(0, 90, 0, hidden_base + 12u); s_wait_lgkm(); s_lshr_imm(90, 90, 16u); v_mov_s(vd, 90); }
                break;
            case SR_NTID_Z:
                if (allow_batch) { uint32_t s = alloc_sload(false); s_load(0, s, 0, hidden_base + 16u); sloads[nsload++] = {uint8_t(s), uint8_t(vd), 0, 2}; }
                else { s_load(0, 90, 0, hidden_base + 16u); s_wait_lgkm(); s_and_imm(90, 90, 0xFFFFu); v_mov_s(vd, 90); }
                break;
            case SR_LANEID:
                vop3(0x31F, vd, 0xC1u, 0x80u); break; // v_mbcnt_lo_u32_b32 vd, -1, 0
            case SR_CLUSTER_CTARANK:
                st = GPUKC_ERR_UNSUPPORTED_OP; break;
            default: v_mov_imm(vd, 0); break;
        }
    }

    HD_FAST bool try_s0(const PtxIr& ir, const Opnd& o, uint32_t& out, bool allow_sg = true) const {
        if (o.neg) return false;
        if (allow_sg && o.kind == OK_REG && ir.param_sg[o.id]) { out = ir.param_sg[o.id]; return true; }
        if (o.kind != OK_IMM32) return false;
        int32_t inl = inline_src(o.lo);
        if (inl < 0) return false;
        out = uint32_t(inl);
        return true;
    }
    HD_STAGE void emit_vop2_comm(const PtxIr& ir, uint32_t op, uint32_t vd, const Opnd& o0, const Opnd& o1, bool ip = false) {
        uint32_t inl = 0;
        if (!ip && o1.kind == OK_IMM32 && !o1.neg)      vop2_lit(op, vd, o1.lo, load_op(ir, o0, 1));
        else if (!ip && o0.kind == OK_IMM32 && !o0.neg) vop2_lit(op, vd, o0.lo, load_op(ir, o1, 2));
        else if (!ip && try_s0(ir, o1, inl))            vop2_s0(op, vd, inl, load_op(ir, o0, 1));
        else if (!ip && try_s0(ir, o0, inl))            vop2_s0(op, vd, inl, load_op(ir, o1, 2));
        else { uint32_t a = load_op(ir, o0, 1, ip), b = load_op(ir, o1, 2, ip); vop2(op, vd, a, b); }
    }

    HD_STAGE uint32_t load_op(const PtxIr& ir, const Opnd& o, uint32_t tmp, bool is_pred = false) {
        uint32_t r = tmp;
        if (o.kind == OK_REG) {
            if (ir.param_sg[o.id]) { v_mov_s(tmp, ir.param_sg[o.id]); r = tmp; }
            else r = ir.preg[o.id];
        } else if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { v_mov_imm(tmp, o.lo); r = tmp; }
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
        if (o.kind == OK_REG) {
            if (ir.param_sg[o.id]) { v_mov_s(tmp, ir.param_sg[o.id] + 1u); return tmp; }
            return ir.preg_hi[o.id];
        }
        if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { v_mov_imm(tmp, o.hi); return tmp; }
        v_mov_imm(tmp, 0); return tmp;
    }

    HD uint32_t prep_gaddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        uint32_t base = ir.preg[m.id];
        int32_t off = int32_t(m.lo);
        if (ir.param_sg[m.id]) {
            uint32_t sg = ir.param_sg[m.id];
            if (off >= 0 && off <= 2040) { v_mov_s(2, sg); v_mov_s(3, sg + 1u); out_off = uint32_t(off); return 2; }
            v_mov_imm(0, uint32_t(off)); v_mov_imm(1, off < 0 ? 0xFFFFFFFFu : 0u);
            vop3(0x300, 2, sg, 0x100u, 0, 0x6Au); vop3(0x120, 3, sg + 1u, 0x101u, 0x6Au, 0x7Cu);
            out_off = 0; return 2;
        }
        if (off >= 0 && off <= 2040) { out_off = uint32_t(off); return base; }
        v_mov_imm(0, uint32_t(off));
        v_mov_imm(1, off < 0 ? 0xFFFFFFFFu : 0u);
        add64_v(2, 3, base, base + 1u, 0, 1);
        out_off = 0; return 2;
    }
    HD uint32_t prep_saddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        if (m.kind == OK_SHARED) {
            uint32_t tot = ir.shared[m.id].off + m.lo;
            if (tot <= 0xFFFFu) { v_mov_imm(6, 0); out_off = tot; return 6; }
            v_mov_imm(6, tot); out_off = 0; return 6;
        }
        uint32_t r = ir.param_sg[m.id] ? (v_mov_s(6, ir.param_sg[m.id]), 6u) : uint32_t(ir.preg[m.id]);
        if (m.lo <= 0xFFFFu) { out_off = m.lo; return r; }
        vop2_lit(0x25, 6, m.lo, r); out_off = 0; return 6;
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
        s_mov_s(90, 0x6Au);
        vop2_s0(0x1A, 2, 0x9Fu, 4); vop2(0x1D, 4, 4, 2); vop2(0x26, 4, 4, 2);
        vop2_s0(0x1A, 2, 0x9Fu, 5); vop2(0x1D, 5, 5, 2); vop2(0x26, 5, 5, 2);
        emit_udiv_rem(vd, 4, 5, rem);
        vop2_s0(0x26, 1, 0x80u, vd); s_mov_s(0x6Au, 90); v_cndmask(vd, vd, 1);
    }

    HD_FAST static uint32_t rdna_cc_op(uint32_t sub, bool flt, bool sgn, bool rev = false, bool inv = false) {
        static constexpr uint8_t FC[14]  = {0x12,0x15,0x11,0x13,0x14,0x16, 0x1A,0x1D,0x19,0x1B,0x1C,0x1E, 0x17,0x18};
        static constexpr uint8_t SC[6]   = {0x42,0x45,0x41,0x43,0x44,0x46};
        static constexpr uint8_t UC[6]   = {0x4A,0x4D,0x49,0x4B,0x4C,0x4E};
        static constexpr uint8_t REV[14] = {0,1,4,5,2,3, 6,7,10,11,8,9, 12,13};
        uint32_t s = sub < 14u ? (rev ? REV[sub] : sub) : 0u;
        uint32_t op = flt ? FC[s] : (sgn ? SC[s < 6u ? s : 0u] : UC[s < 6u ? s : 0u]);
        return inv ? (op ^ (flt ? 0x0Fu : 0x07u)) : op;
    }

    HD_FAST void widen_to_64(uint32_t vd, uint32_t vh, uint8_t ty, bool dst64) {
        if (dst64 && !PtxIr::is_64(ty)) { if (PtxIr::is_sgn(ty)) vop2_s0(0x1Au, vh, 0x9Fu, vd); else v_mov_imm(vh, 0); }
    }
    HD_STAGE void emit_inst(const PtxIr& ir, uint32_t ii, uint32_t bb_end) {
        const Inst& in = ir.inst[ii];
        bool guarded = (in.pred_vid != 0xFFFFu && in.op != OP_BRA && in.op != OP_RET && in.op != OP_BAR && in.op != OP_MEMBAR);
        bool dst64 = (in.dst.kind == OK_REG && PtxIr::is_64(ir.vty[in.dst.id]));
        bool can_batch = !guarded &&
                         ((in.op == OP_LD_PARAM && PtxIr::ty_bytes(in.ty) >= 4u && dst64 == PtxIr::is_64(in.ty)) ||
                          (in.op == OP_MOV && in.src[0].kind == OK_SREG));
        bool is_fmac_cand = !guarded && !is_r2() && (in.op == OP_FMA || in.op == OP_MAD) && PtxIr::is_f(in.ty) && !PtxIr::is_64(in.ty);
        if (!is_fmac_cand) flush_fmac();
        if (!can_batch) flush_sloads();

        uint32_t prev_vcc = vcc_vid;
        if (PtxIr::inst_clobbers_pred(in, false)) vcc_vid = 0xFFFFu;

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
                if (in.dst.kind == OK_REG && ir.param_sg[in.dst.id]) {
                    if (in.src[0].kind == OK_SREG && in.src[0].id >= SR_NTID_X && in.src[0].id <= SR_NTID_Z) {
                        uint32_t sr = in.src[0].id, sd = ir.param_sg[in.dst.id];
                        if (nsload >= 16u) flush_sloads();
                        s_load(0, sd, 0, hidden_base + (sr == SR_NTID_Z ? 16u : 12u));
                        sloads[nsload++] = {uint8_t(sd), 0, 0, uint8_t(sr == SR_NTID_Y ? 5u : 4u)};
                        has_psg_p = true;
                    }
                    break;
                }
                if (b64) { v_mov(vd, load_op(ir, in.src[0], 1)); v_mov(vh, load_op_hi(ir, in.src[0], 2)); }
                else if (in.src[0].kind == OK_SREG) {
                    for (uint32_t k = 0; k < nsload; ++k) if (sloads[k].vd == vd || (sloads[k].kind == 1u && sloads[k].vh == vd)) { flush_sloads(); break; }
                    emit_sreg(vd, in.src[0].id, can_batch);
                } else if (in.src[0].kind == OK_IMM32 || in.src[0].kind == OK_IMM64) v_mov_imm(vd, in.src[0].lo);
                else if (in.src[0].kind == OK_SHARED) v_mov_imm(vd, ir.shared[in.src[0].id].off + in.src[0].lo);
                else v_mov(vd, load_op(ir, in.src[0], 1, in.ty == T_PRED));
                break;
            }
            case OP_CVTA_GLOBAL:
                v_mov(vd, load_op(ir, in.src[0], 1)); v_mov(vh, load_op_hi(ir, in.src[0], 2)); break;
            case OP_CVTA_SHARED:
                v_mov(vd, load_op(ir, in.src[0], 1)); if (b64) v_mov_imm(vh, 0); break;
            case OP_LD_PARAM: {
                uint32_t off = ir.params[in.src[0].id].offset + in.src[0].lo, tb = PtxIr::ty_bytes(in.ty);
                if (tb < 4u) {
                    if (tb == 2u && (off & 3u) == 3u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    s_load(0, 90, 0, off & ~3u); s_wait_lgkm(); v_mov_s(vd, 90);
                    uint32_t sh = (off & 3u) * 8u;
                    if (sgn) {
                        uint32_t lsh = (4u - tb) * 8u - sh;
                        if (lsh) vop2_s0(0x18, vd, 0x80u + lsh, vd);
                        vop2_s0(0x1A, vd, 0x80u + (4u - tb) * 8u, vd);
                    } else {
                        if (sh) vop2_s0(0x19, vd, 0x80u + sh, vd);
                        vop2_lit(0x1B, vd, tb == 1u ? 0xFFu : 0xFFFFu, vd);
                    }
                    widen_to_64(vd, vh, in.ty, dst64);
                } else if (in.dst.kind == OK_REG && ir.param_sg[in.dst.id]) {
                    s_load(b64 ? 1u : 0u, ir.param_sg[in.dst.id], 0, off);
                    has_psg_p = true;
                } else if (can_batch) {
                    uint32_t sr = alloc_sload(b64);
                    s_load(b64 ? 1u : 0u, sr, 0, off);
                    sloads[nsload++] = {uint8_t(sr), uint8_t(vd), uint8_t(vh), b64 ? uint8_t(1u) : uint8_t(0u)};
                } else if (b64) { s_load(1, 90, 0, off); s_wait_lgkm(); v_mov_s(vd, 90); v_mov_s(vh, 91); }
                else            { s_load(0, 90, 0, off); s_wait_lgkm(); v_mov_s(vd, 90); widen_to_64(vd, vh, in.ty, dst64); }
                break;
            }
            case OP_LD_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    g_load(vd, ba, off, PtxIr::mem_wc(in.ty));
                    widen_to_64(vd, vh, in.ty, dst64);
                } else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    g_load(4, ba, off, in.sub == 4 ? 6u : 5u); flush_vm();
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) v_mov(ir.preg[in.vec[k]], 4 + k);
                }
                break;
            }
            case OP_ST_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) { v_mov(6, load_op(ir, in.src[1], 6)); v_mov(7, load_op_hi(ir, in.src[1], 7)); g_store(ba, 6, off, 5u); }
                    else g_store(ba, load_op(ir, in.src[1], 6), off, PtxIr::mem_wc(in.ty));
                } else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    for (uint32_t k = 0; k < in.sub; ++k) {
                        uint16_t vk = in.vec[k];
                        if (ir.param_sg[vk]) v_mov_s(4 + k, ir.param_sg[vk]); else v_mov(4 + k, ir.preg[vk]);
                    }
                    g_store(ba, 4, off, in.sub == 4 ? 6u : 5u);
                }
                break;
            }
            case OP_LD_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) { ds_load(vd, sa, off, PtxIr::mem_wc(in.ty)); widen_to_64(vd, vh, in.ty, dst64); }
                else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    if (in.sub == 4u && in.vec[0] != 0xFFFFu && in.vec[1] != 0xFFFFu && in.vec[2] != 0xFFFFu && in.vec[3] != 0xFFFFu &&
                        (off & 15u) == 0 && (ir.preg[in.vec[0]] & 3u) == 0 &&
                        ir.preg[in.vec[1]] == ir.preg[in.vec[0]] + 1u &&
                        ir.preg[in.vec[2]] == ir.preg[in.vec[0]] + 2u &&
                        ir.preg[in.vec[3]] == ir.preg[in.vec[0]] + 3u) {
                        ds_load(ir.preg[in.vec[0]], sa, off, 6u);
                    } else {
                        for (uint32_t k = 0; k < in.sub; ++k)
                            if (in.vec[k] != 0xFFFFu && ir.preg[in.vec[k]] == sa) { v_mov(6, sa); sa = 6; break; }
                        for (uint32_t k = 0; k < in.sub; ++k)
                            if (in.vec[k] != 0xFFFFu) ds_load(ir.preg[in.vec[k]], sa, off + k * 4u, 4u);
                    }
                }
                break;
            }
            case OP_ST_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) { v_mov(4, load_op(ir, in.src[1], 4)); v_mov(5, load_op_hi(ir, in.src[1], 5)); ds_store(sa, 4, off, 5u); }
                    else ds_store(sa, load_op(ir, in.src[1], 4), off, PtxIr::mem_wc(in.ty));
                } else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    for (uint32_t k = 0; k < in.sub; ++k) {
                        uint16_t vk = in.vec[k];
                        uint32_t sv = ir.param_sg[vk] ? (v_mov_s(4, ir.param_sg[vk]), 4u) : uint32_t(ir.preg[vk]);
                        ds_store(sa, sv, off + k * 4u, 4u);
                    }
                }
                break;
            }
            case OP_ATOM_GLOBAL: {
                if (flt || (b64 && in.sub == AT_CAS)) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (off) { v_mov_imm(0, off); v_mov_imm(1, 0); add64_v(2, 3, ba, ba + 1u, 0, 1); ba = 2; }
                if (in.sub == AT_CAS) {
                    v_mov(6, load_op(ir, in.src[2], 1)); v_mov(7, load_op(ir, in.src[1], 2));
                    g_atomic(0, vd, ba, 6, true, false);
                } else {
                    uint32_t idx = (in.sub == AT_ADD) ? 0 : (in.sub == AT_AND ? 1 : (in.sub == AT_OR ? 2 : (in.sub == AT_XOR ? 3 :
                                   (in.sub == AT_MIN ? (sgn ? 4 : 6) : (in.sub == AT_MAX ? (sgn ? 5 : 7) : 8)))));
                    if (b64) { v_mov(6, load_op(ir, in.src[1], 1)); v_mov(7, load_op_hi(ir, in.src[1], 2)); g_atomic(idx, vd, ba, 6, false, true); }
                    else g_atomic(idx, vd, ba, load_op(ir, in.src[1], 6), false, false);
                }
                break;
            }
            case OP_ATOM_SHARED: {
                if (flt || b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (off) { vop2_lit(0x25, 6, off, sa); sa = 6; }
                if (in.sub == AT_CAS) {
                    uint32_t vc = load_op(ir, in.src[1], 4), vn = load_op(ir, in.src[2], 5);
                    ds_cmpxchg(vd, sa, vc, vn);
                } else {
                    ds_rmw(in.sub, vd, sa, load_op(ir, in.src[1], 4), sgn);
                }
                break;
            }
            case OP_ADD: case OP_SUB: {
                if (!b64 && !flt && in.dst.kind == OK_REG && ir.param_sg[in.dst.id]) {
                    uint32_t sd = ir.param_sg[in.dst.id], s0 = ir.param_sg[in.src[0].id];
                    uint32_t sop = (in.op == OP_ADD) ? 0x02u : 0x03u;
                    if (in.src[1].kind == OK_REG) sop2(sop, sd, s0, ir.param_sg[in.src[1].id]);
                    else                          sop2_imm(sop, sd, s0, in.src[1].lo);
                } else if (b64) {
                    if (flt) {
                        v_mov(4, load_op(ir, in.src[0], 1)); v_mov(5, load_op_hi(ir, in.src[0], 2));
                        v_mov(6, load_op(ir, in.src[1], 1)); v_mov(7, load_op_hi(ir, in.src[1], 2));
                        if (in.op == OP_SUB) vop2_lit(0x1D, 7, 0x80000000u, 7);
                        vop3(0x327, vd, 0x104u, 0x106u);
                    } else if (in.op == OP_ADD && in.src[0].kind == OK_REG && !in.src[0].neg && ir.param_sg[in.src[0].id]) {
                        uint32_t sg = ir.param_sg[in.src[0].id];
                        uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                        vop3(0x300, vd, sg, 0x100u + bl, 0, 0x6Au);
                        vop3(0x120, vh, sg + 1u, 0x100u + bh, 0x6Au, 0x7Cu);
                    } else if (in.op == OP_ADD && in.src[1].kind == OK_REG && !in.src[1].neg && ir.param_sg[in.src[1].id]) {
                        uint32_t sg = ir.param_sg[in.src[1].id];
                        uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                        vop3(0x300, vd, sg, 0x100u + al, 0, 0x6Au);
                        vop3(0x120, vh, sg + 1u, 0x100u + ah, 0x6Au, 0x7Cu);
                    } else {
                        uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                        uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                        if (in.op == OP_ADD) add64_v(vd, vh, al, ah, bl, bh); else sub64_v(vd, vh, al, ah, bl, bh);
                    }
                } else if (in.op == OP_ADD) {
                    emit_vop2_comm(ir, flt ? 0x03u : 0x25u, vd, in.src[0], in.src[1]);
                } else {
                    uint32_t inl = 0;
                    if (!flt && in.src[1].kind == OK_IMM32 && !in.src[1].neg) vop2_lit(0x25u, vd, uint32_t(-int32_t(in.src[1].lo)), load_op(ir, in.src[0], 1));
                    else if (in.src[0].kind == OK_IMM32 && !in.src[0].neg) vop2_lit(flt ? 0x04u : 0x26u, vd, in.src[0].lo, load_op(ir, in.src[1], 2));
                    else if (flt && in.src[1].kind == OK_IMM32 && !in.src[1].neg) vop2_lit(0x05u, vd, in.src[1].lo, load_op(ir, in.src[0], 1));
                    else if (try_s0(ir, in.src[0], inl)) vop2_s0(flt ? 0x04u : 0x26u, vd, inl, load_op(ir, in.src[1], 2));
                    else if (flt && try_s0(ir, in.src[1], inl)) vop2_s0(0x05u, vd, inl, load_op(ir, in.src[0], 1));
                    else { uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2); vop2(flt ? 0x04u : 0x26u, vd, a, b); }
                }
                break;
            }
            case OP_MUL: {
                if (in.sub == MUL_WIDE) {
                    int32_t sh = PtxIr::pow2_shift(in.src[1], sgn);
                    uint32_t a = load_op(ir, in.src[0], 4);
                    if (sh > 0) {
                        uint32_t srop = sgn ? 0x1Au : 0x19u;
                        if (vd == a) { vop2_s0(srop, vh, 0x80u + (32u - uint32_t(sh)), a); vop2_s0(0x18u, vd, 0x80u + uint32_t(sh), a); }
                        else         { vop2_s0(0x18u, vd, 0x80u + uint32_t(sh), a); vop2_s0(srop, vh, 0x80u + (32u - uint32_t(sh)), a); }
                    } else {
                        uint32_t b = load_op(ir, in.src[1], 5);
                        v_mul_lo_u32(1, a, b); if (sgn) v_mul_hi_i32(vh, a, b); else v_mul_hi_u32(vh, a, b); v_mov(vd, 1);
                    }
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
                    emit_vop2_comm(ir, 0x08u, vd, in.src[0], in.src[1]);
                } else if (in.sub == MUL_HI) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    if (sgn) v_mul_hi_i32(vd, a, b); else v_mul_hi_u32(vd, a, b);
                } else if (in.dst.kind == OK_REG && ir.param_sg[in.dst.id]) {
                    s_mul_s(ir.param_sg[in.dst.id], ir.param_sg[in.src[0].id], ir.param_sg[in.src[1].id]);
                } else {
                    int32_t sh = PtxIr::pow2_shift(in.src[1], false);
                    uint32_t s0 = 0, s1 = 0;
                    if (sh > 0) vop2_s0(0x18u, vd, 0x80u + uint32_t(sh), load_op(ir, in.src[0], 1));
                    else if (try_s0(ir, in.src[1], s1)) vop3(0x32C, vd, 0x100u + load_op(ir, in.src[0], 1), s1);
                    else if (try_s0(ir, in.src[0], s0)) vop3(0x32C, vd, s0, 0x100u + load_op(ir, in.src[1], 2));
                    else { uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2); v_mul_lo_u32(vd, a, b); }
                }
                break;
            }
            case OP_MAD: case OP_FMA: {
                if (flt) {
                    if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    uint32_t s0, s1, s2; bool sg_used = false;
                    bool s0_reg = (in.src[0].kind == OK_REG && !in.src[0].neg && !ir.param_sg[in.src[0].id]);
                    bool s1_reg = (in.src[1].kind == OK_REG && !in.src[1].neg && !ir.param_sg[in.src[1].id]);
                    bool s2_dst = (in.src[2].kind == OK_REG && !in.src[2].neg && !ir.param_sg[in.src[2].id] && ir.preg[in.src[2].id] == vd);
                    if (is_fmac_cand && s2_dst && (s0_reg || s1_reg)) {
                        bool ok0 = s0_reg ? (s0 = 0x100u + ir.preg[in.src[0].id], true) : try_s0(ir, in.src[0], s0, true);
                        bool ok1 = s1_reg ? (s1 = 0x100u + ir.preg[in.src[1].id], true) : try_s0(ir, in.src[1], s1, !(ok0 && s0 < 106u));
                        if (ok0 && ok1 && ((s1 & 0x100u) || (s0 & 0x100u))) {
                            if (s1 & 0x100u) queue_fmac(vd, s0, s1 & 0xFFu);
                            else             queue_fmac(vd, s1, s0 & 0xFFu);
                            break;
                        }
                    }
                    flush_fmac();
                    if (try_s0(ir, in.src[0], s0, !sg_used)) { if (s0 < 106u) sg_used = true; } else s0 = 0x100u + load_op(ir, in.src[0], 1);
                    if (try_s0(ir, in.src[1], s1, !sg_used)) { if (s1 < 106u) sg_used = true; } else s1 = 0x100u + load_op(ir, in.src[1], 2);
                    if (try_s0(ir, in.src[2], s2, !sg_used)) { if (s2 < 106u) sg_used = true; } else s2 = 0x100u + load_op(ir, in.src[2], 6);
                    if (s2 == (0x100u + vd) && (s1 & 0x100u)) vop2_s0(0x2Bu, vd, s0, s1 & 0xFFu);
                    else if (s2 == (0x100u + vd) && (s0 & 0x100u)) vop2_s0(0x2Bu, vd, s1, s0 & 0xFFu);
                    else vop3(0x213, vd, s0, s1, s2);
                } else if (in.sub == MUL_WIDE) {
                    int32_t sh = PtxIr::pow2_shift(in.src[1], sgn);
                    uint32_t a = load_op(ir, in.src[0], 4);
                    if (sh > 0) {
                        vop2_s0(0x18u, 1, 0x80u + uint32_t(sh), a);
                        vop2_s0(sgn ? 0x1Au : 0x19u, 2, 0x80u + (32u - uint32_t(sh)), a);
                    } else {
                        uint32_t b = load_op(ir, in.src[1], 5);
                        v_mul_lo_u32(1, a, b);
                        if (sgn) v_mul_hi_i32(2, a, b); else v_mul_hi_u32(2, a, b);
                    }
                    if (in.src[2].kind == OK_REG && !in.src[2].neg && ir.param_sg[in.src[2].id]) {
                        uint32_t sg = ir.param_sg[in.src[2].id];
                        vop3(0x300, vd, sg, 0x101u, 0, 0x6Au);
                        vop3(0x120, vh, sg + 1u, 0x102u, 0x6Au, 0x7Cu);
                    } else {
                        uint32_t cl = load_op(ir, in.src[2], 6), ch = load_op_hi(ir, in.src[2], 7);
                        add64_v(vd, vh, 1, 2, cl, ch);
                    }
                } else if (b64) {
                    st = GPUKC_ERR_UNSUPPORTED_OP;
                } else {
                    if (in.src[0].kind == OK_REG && !in.src[0].neg && ir.param_sg[in.src[0].id] &&
                        in.src[1].kind == OK_REG && !in.src[1].neg && ir.param_sg[in.src[1].id]) {
                        s_mul_s(90, ir.param_sg[in.src[0].id], ir.param_sg[in.src[1].id]);
                        vop2_s0(0x25u, vd, 90, load_op(ir, in.src[2], 1));
                        break;
                    }
                    uint32_t s0 = 0, s1 = 0;
                    if (try_s0(ir, in.src[1], s1)) vop3(0x32C, 6, 0x100u + load_op(ir, in.src[0], 1), s1);
                    else if (try_s0(ir, in.src[0], s0)) vop3(0x32C, 6, s0, 0x100u + load_op(ir, in.src[1], 2));
                    else { uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2); v_mul_lo_u32(6, a, b); }
                    uint32_t inl = 0;
                    if (in.src[2].kind == OK_IMM32 && !in.src[2].neg) vop2_lit(0x25u, vd, in.src[2].lo, 6);
                    else if (try_s0(ir, in.src[2], inl)) vop2_s0(0x25u, vd, inl, 6);
                    else { uint32_t c = load_op(ir, in.src[2], 2); vop2(0x25, vd, 6, c); }
                }
                break;
            }
            case OP_DIV: case OP_REM: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                if (flt) {
                    if (in.flags & 16u) { vop1_tr(0x2A, 6, b); vop2(0x08, vd, a, 6); }
                    else {
                        // Exact IEEE-754 f32 division (0.5 ULP incl. denorms/inf/0/NaN)
                        v_mov(4, a); v_mov(5, b);
                        vop3(0x2FC, 6, 0x105u, 0x105u, 0x104u, 0x6Au);
                        vop1_tr(0x2A, 1, 6);
                        vop3(0x2FC, 7, 0x104u, 0x105u, 0x104u, 0x7Cu);
                        for (int k = 0; k < 2; ++k) { vop3(0x213, 2, 0x106u, 0x101u, 0xF2u, 0, 0x20000000u); v_fma_f32(1, 2, 1, 1); }
                        vop2(0x08, 2, 7, 1);
                        vop3(0x213, 3, 0x106u, 0x102u, 0x107u, 0, 0x20000000u);
                        vop3(0x237, 2, 0x103u, 0x101u, 0x102u);
                        vop3(0x227, vd, 0x102u, 0x105u, 0x104u);
                    }
                } else if (sgn) emit_sdiv_rem(vd, a, b, in.op == OP_REM);
                else            emit_udiv_rem(vd, a, b, in.op == OP_REM);
                break;
            }
            case OP_AND: case OP_OR: case OP_XOR: {
                uint32_t bop = (in.op == OP_AND) ? 0x1Bu : (in.op == OP_OR ? 0x1Cu : 0x1Du);
                if (!b64 && in.ty != T_PRED && in.dst.kind == OK_REG && ir.param_sg[in.dst.id]) {
                    uint32_t sd = ir.param_sg[in.dst.id], s0 = ir.param_sg[in.src[0].id];
                    uint32_t sop = (in.op == OP_AND) ? 0x16u : (in.op == OP_OR ? 0x18u : 0x1Au);
                    if (in.src[1].kind == OK_REG) sop2(sop, sd, s0, ir.param_sg[in.src[1].id]);
                    else                          sop2_imm(sop, sd, s0, in.src[1].lo);
                } else if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    vop2(bop, vd, al, bl); vop2(bop, vh, ah, bh);
                } else emit_vop2_comm(ir, bop, vd, in.src[0], in.src[1], in.ty == T_PRED);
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
                        uint32_t sop = (in.op == OP_SHL) ? (is_r2() ? 0x2FFu : (is_r4() ? 0x11Fu : 0x33Cu))
                                     : (sgn ? (is_r2() ? 0x301u : 0x33Eu) : (is_r2() ? 0x300u : 0x33Du));
                        vop3(sop, vd, 0x100u + sr, 0x104u); wr_v(vh);
                    }
                } else if (in.dst.kind == OK_REG && ir.param_sg[in.dst.id]) {
                    if (in.op == OP_SHL) s_lshl_imm(ir.param_sg[in.dst.id], ir.param_sg[in.src[0].id], in.src[1].lo);
                    else                 s_lshr_imm(ir.param_sg[in.dst.id], ir.param_sg[in.src[0].id], in.src[1].lo);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 1);
                    uint32_t sop = (in.op == OP_SHL) ? 0x18u : (sgn ? 0x1Au : 0x19u);
                    if (in.src[1].kind == OK_IMM32) {
                        uint32_t sh = in.src[1].lo;
                        if (sh >= 32u) { if (in.op == OP_SHR && sgn) vop2_s0(0x1Au, vd, 0x9Fu, a); else v_mov_imm(vd, 0); }
                        else vop2_s0(sop, vd, 0x80u + sh, a);
                    } else {
                        uint32_t b = load_op(ir, in.src[1], 2);
                        vop2(sop, 6, b, a);
                        vcmp_s0(0x4Cu, 0xA0u, b); // 32 > b  <=>  b < 32
                        if (in.op == OP_SHR && sgn) { vop2_s0(0x1Au, 7, 0x9Fu, a); v_cndmask(vd, 7, 6); }
                        else vop3(0x101, vd, 0x80u, 0x106u, 0x6Au);
                    }
                }
                break;
            }
            case OP_MIN: case OP_MAX: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t mop = flt ? (in.op == OP_MIN ? 0x0Fu : 0x10u) : (sgn ? (in.op == OP_MIN ? 0x11u : 0x12u) : (in.op == OP_MIN ? 0x13u : 0x14u));
                emit_vop2_comm(ir, mop, vd, in.src[0], in.src[1]);
                break;
            }
            case OP_ABS: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 1);
                if (flt) { v_mov_imm(2, 0x7FFFFFFFu); vop2(0x1B, vd, a, 2); }
                else { vop2_s0(0x26, 2, 0x80u, a); vop2(0x12, vd, a, 2); }
                break;
            }
            case OP_NEG: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 1);
                if (flt) { v_mov_imm(2, 0x80000000u); vop2(0x1D, vd, a, 2); }
                else vop2_s0(0x26, vd, 0x80u, a);
                break;
            }
            case OP_RCP:   if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop1_tr(0x2A, vd, load_op(ir, in.src[0], 1)); break;
            case OP_SQRT:  if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop1_tr(0x33, vd, load_op(ir, in.src[0], 1)); break;
            case OP_RSQRT: if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop1_tr(0x2E, vd, load_op(ir, in.src[0], 1)); break;
            case OP_EX2:   if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop1_tr(0x25, vd, load_op(ir, in.src[0], 1)); break;
            case OP_LG2:   if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop1_tr(0x27, vd, load_op(ir, in.src[0], 1)); break;
            case OP_SIN: case OP_COS: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 1);
                v_mov_imm(2, 0x3E22F983u); vop2(0x08, 1, a, 2); vop1(0x20, 1, 1);
                vop1_tr(in.op == OP_SIN ? 0x35u : 0x36u, vd, 1); break;
            }
            case OP_POPC: if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop3(0x31E, vd, 0x100u + load_op(ir, in.src[0], 1), 0x80u); break;
            case OP_BREV: if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } vop1(0x38, vd, load_op(ir, in.src[0], 1)); break;
            case OP_CLZ:  if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } { uint32_t a = load_op(ir, in.src[0], 1); vop1(0x39, vd, a); vop2_s0(0x13, vd, 0xA0u, vd); break; } // min_u32(v_clz, 32)
            case OP_BFE: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5), c = load_op(ir, in.src[2], 6);
                vop2_s0(sgn ? 0x1Au : 0x19u, 7, 0x100u + b, a); // a >> (start & 31)
                vcmp_s0(0x4Cu, 0xA0u, b); // start < 32
                if (sgn) { vop2_s0(0x1Au, 2, 0x9Fu, a); v_cndmask(7, 2, 7); } else vop3(0x101, 7, 0x80u, 0x107u, 0x6Au);
                vop3(sgn ? 0x211u : 0x210u, 1, 0x100u + a, 0x100u + b, 0x100u + c);
                vcmp_s0(0x4Cu, 0xA0u, c); // len < 32
                v_cndmask(vd, 7, 1);
                break;
            }
            case OP_BFI: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                // PTX bfi.b32 d, f, b, start, len -> insert len bits of f at start into b
                uint32_t st_r = load_op(ir, in.src[2], 1), ln_r = load_op(ir, in.src[3], 2);
                v_mov_imm(7, 1u); vop2(0x18, 6, ln_r, 7); vop2_s0(0x25, 6, 0xC1u, 6);
                vcmp_s0(0x4Bu, 0xA0u, ln_r); // 32 <= len
                vop3(0x101, 6, 0x106u, 0xC1u, 0x6Au); // len >= 32 ? -1 : mask
                vop2(0x18, 6, st_r, 6);
                vcmp_s0(0x4Cu, 0xA0u, st_r); // start < 32
                vop3(0x101, 6, 0x80u, 0x106u, 0x6Au);
                uint32_t f_r = load_op(ir, in.src[0], 7); vop2(0x18, 7, st_r, f_r);
                uint32_t b_r = load_op(ir, in.src[1], 1); vop3(0x212, vd, 0x106u, 0x107u, 0x100u + b_r); break;
            }
            case OP_CVT: {
                if (in.sub == 1u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint8_t dt = in.ty, st_t = in.src_ty;
                if (dt == T_F64 || st_t == T_F64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 1);
                uint32_t sb = PtxIr::ty_bytes(st_t), db = PtxIr::ty_bytes(dt);
                if (!PtxIr::is_f(st_t) && sb < 4u) {
                    if (PtxIr::is_sgn(st_t)) { uint32_t sh = (4u - sb) * 8u; vop2_s0(0x18, 1, 0x80u + sh, a); vop2_s0(0x1A, 1, 0x80u + sh, 1); }
                    else { v_mov_imm(2, sb == 1u ? 0xFFu : 0xFFFFu); vop2(0x1B, 1, a, 2); }
                    a = 1;
                }
                if (dt == T_F32 && st_t == T_F32) {
                    if (in.flags & 8u) {
                        static constexpr uint8_t RM[4] = {0x23, 0x21, 0x24, 0x22};
                        vop1(RM[(in.flags >> 1) & 3u], vd, a);
                    } else v_mov(vd, a);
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
                if (!PtxIr::is_f(dt) && db < 4u) { v_mov_imm(2, db == 1u ? 0xFFu : 0xFFFFu); vop2(0x1B, vd, vd, 2); }
                if (in.flags & 1u) { vop2_s0(0x10, vd, 0x80u, vd); vop2_s0(0x0F, vd, 0xF2u, vd); }
                break;
            }
            case OP_SETP: {
                if (b64 && flt) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                bool comb_vcc = (in.src_ty && in.nsrc >= 3 && in.src[2].kind == OK_REG && in.src[2].id == prev_vcc && !in.src[2].neg && !b64);
                if (comb_vcc) s_mov_s(18, 0x6Au);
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
                    uint32_t inl = 0;
                    if (try_s0(ir, in.src[0], inl)) vcmp_s0(rdna_cc_op(in.sub, flt, sgn), inl, load_op(ir, in.src[1], 2));
                    else if (try_s0(ir, in.src[1], inl)) vcmp_s0(rdna_cc_op(in.sub, flt, sgn, true), inl, load_op(ir, in.src[0], 1));
                    else { uint32_t a = load_op(ir, in.src[0], 1), b = load_op(ir, in.src[1], 2); vcmp(rdna_cc_op(in.sub, flt, sgn), a, b); }
                }
                if (in.src_ty && in.nsrc >= 3) {
                    if (!comb_vcc) {
                        s_mov_s(18, 0x6Au);
                        uint32_t p3 = load_op(ir, in.src[2], 1, true);
                        vcmp_s0(0x4D, 0x80u, p3);
                    }
                    sop2(in.src_ty == 1 ? 0x16u : (in.src_ty == 2 ? 0x18u : 0x1Au), 0x6Au, 18, 0x6Au);
                }
                if (!guarded && ir.can_fuse_setp(ii, bb_end, false)) vcc_vid = in.dst.id;
                else if (in.dst.kind == OK_REG) vop3(0x101, vd, 0x80u, 0x81u, 0x6Au);
                break;
            }
            case OP_SELP: {
                if (in.src[2].kind == OK_REG && in.src[2].id == prev_vcc && !in.src[2].neg) vcc_vid = 0xFFFFu;
                else vcmp_s0(0x4D, 0x80u, load_op(ir, in.src[2], 6, true));
                uint32_t tv = load_op(ir, in.src[0], 1), fv = load_op(ir, in.src[1], 2);
                v_cndmask(vd, fv, tv);
                if (b64) {
                    uint32_t tvh = load_op_hi(ir, in.src[0], 1), fvh = load_op_hi(ir, in.src[1], 2);
                    v_cndmask(vh, fvh, tvh);
                }
                break;
            }
            case OP_SHFL: {
                if (in.src[2].kind != OK_IMM32 && in.src[2].kind != OK_IMM64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t c_imm = in.src[2].lo & 0x1FFFu;
                if ((c_imm >> 8) != 0) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                bool need_p = (in.dst_pred != 0xFFFFu && ir.use_cnt[in.dst_pred] > 0u);
                // src[0]=val, src[1]=lane/mask/delta, src[2]=clamp/segmask
                uint32_t val = load_op(ir, in.src[0], 4), arg = load_op(ir, in.src[1], 5);
                vop3(0x31F, 6, 0xC1u, 0x80u); // v6 = laneid (0..31)
                if (in.sub == SHFL_IDX) {
                    vop2_s0(0x1B, 7, 0x9Fu, arg);
                    if (need_p) v_mov_imm(ir.preg[in.dst_pred], 1u);
                } else if (in.sub == SHFL_BFLY) {
                    vop2_s0(0x1B, 7, 0x9Fu, arg); vop2(0x1D, 7, 6, 7);
                    if (need_p) v_mov_imm(ir.preg[in.dst_pred], 1u);
                } else if (in.sub == SHFL_DOWN) {
                    uint32_t cl = c_imm & 31u;
                    vop2_s0(0x1B, 1, 0x9Fu, arg);
                    vop2(0x25, 7, 6, 1); vcmp_s0(0x4E, 0x80u + cl, 7); v_cndmask(7, 6, 7);
                    if (need_p) vop3(0x101, ir.preg[in.dst_pred], 0x80u, 0x81u, 0x6Au);
                } else { // SHFL_UP
                    uint32_t cl = c_imm & 31u;
                    vop2_s0(0x1B, 1, 0x9Fu, arg);
                    vop2(0x26, 7, 6, 1);
                    if (cl == 0) { vcmp(0x4E, 6, 1); v_cndmask(7, 6, 7); }
                    else { vop2_s0(0x25, 2, 0x80u + cl, 1); vcmp(0x4E, 6, 2); v_cndmask(7, 6, 7); }
                    if (need_p) vop3(0x101, ir.preg[in.dst_pred], 0x80u, 0x81u, 0x6Au);
                }
                vop2_s0(0x18, 7, 0x82u, 7); // byte addr = src_lane * 4
                ds_bpermute(vd, 7, val);
                break;
            }
            case OP_BAR:
                if (in.sub != 0u || in.nsrc > 1u || (in.nsrc == 1u && in.src[0].lo != 0u)) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                flush_all(); if (bar_vscnt) s_wait_vs(); s_barrier(); if (bar_vscnt) s_gl0_inv(); reset_alu(); break;
            case OP_MEMBAR:
                if (in.sub >= 1u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                flush_all(); s_wait_vs(); s_gl0_inv(); break;
            case OP_SETMAXNREG: case OP_ELECT: case OP_MBAR: case OP_TMA_LDG:
                st = GPUKC_ERR_UNSUPPORTED_OP; break;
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
                    if (ir.nbb > 1) { if (big_cfg) v_mov_imm(r_pc, 0xFFFFu); else sop2(0x22, 16, 16, 0x7Eu); }
                } else {
                    if (in.pred_vid != prev_vcc) vcmp_s0(0x4D, 0x80u, ir.preg[in.pred_vid]);
                    if (in.pred_inv) sop2(0x22, 0x6Au, 0x7Eu, 0x6Au);
                    if (big_cfg) {
                        v_mov_imm(1, 0xFFFFu);
                        if (in.bb + 1u < ir.nbb) { v_mov_imm(2, in.bb + 1u); v_cndmask(r_pc, 2, 1); }
                        else v_cndmask(r_pc, r_pc, 1);
                    } else { sop2(0x22, 16, 16, 0x6Au); sop2(0x22, 18, 0x7Eu, 0x6Au); if (in.bb + 1u < ir.nbb) go(in.bb + 1u, 18); }
                }
                break;
            }
            default: st = GPUKC_ERR_UNSUPPORTED_OP; break;
        }

        if (guarded) { flush_all(); s_mov_s(0x7Eu, 19); }
    }

    HD_STAGE GpukcStatus emit(PtxIr& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        ir.opt_pipeline_loops(4u, true);
        buf = reinterpret_cast<uint32_t*>(out_bytes);
        cap = out_cap_bytes >> 2; len = 0; ov = false; st = GPUKC_OK; arch = target_arch;
        hidden_base = (ir.param_bytes + 7u) & ~7u;
        vcc_vid = 0xFFFFu; big_cfg = (ir.nbb > 64u);
        has_vm_p = has_ds_p = has_ds_st = has_tr_p = has_psg_p = false;
        bar_vscnt = ir.bar_needs_vscnt();
        nsload = s_cur = npfmac = nds_q = 0;
        delay_pos = 0xFFFFFFFFu; delay_skip = 0;
        delay_pack_off = uint8_t((ir.tune_flags >> 8) & 1u);
        vopd_off = uint8_t((ir.tune_flags >> 12) & 1u);
        for (uint32_t i = 0; i < 4u; ++i) vm_m[i] = ds_m[i] = tr_m[i] = 0;
        for (uint32_t i = 0; i < 256u; ++i) v_age[i] = 0;
        valu_seq = 1; valu_ready = 0; vcc_age = 0; vcc_src = 0;

        r_pc = 8; r_tidx = r_tidy = r_tidz = 0;
        uint32_t next_r = big_cfg ? 9u : 8u;
        if (ir.uses_tid & 1u) r_tidx = next_r++;
        if (ir.uses_tid & 2u) r_tidy = next_r++;
        if (ir.uses_tid & 4u) r_tidz = next_r++;
        uint8_t tid_r[3] = {uint8_t(r_tidx), uint8_t(r_tidy), uint8_t(r_tidz)};
        uint8_t cta_sg[3] = {uint8_t(is_r4() ? 0u : 2u), uint8_t(is_r4() ? 0u : 3u), uint8_t(is_r4() ? 0u : 4u)};
        if (!ir.alloc_regs(next_r, 248, !big_cfg, false, tid_r, cta_sg, true)) return GPUKC_ERR_OUT_OF_SCRATCH;

        // Prologue: unpack workitem IDs into preserved VGPRs so v0..v7 are 100% free scratch
        if (is_r2()) {
            if (r_tidz) v_mov(r_tidz, 2);
            if (r_tidy) v_mov(r_tidy, 1);
            if (r_tidx) v_mov(r_tidx, 0);
        } else {
            if (r_tidz) vop3(0x210, r_tidz, 0x100u, 0x94u, 0x8Au);
            if (r_tidy) vop3(0x210, r_tidy, 0x100u, 0x8Au, 0x8Au);
            if (r_tidx) { w2((0x1Bu << 25) | ((r_tidx & 0xFFu) << 17) | 0xFFu, 0x3FFu); count_inst(); wr_v(r_tidx); }
        }

        if (ir.nbb == 1) {
            for (uint32_t i = ir.bb_start[0]; i < ir.bb_end[0] && st == GPUKC_OK; ++i)
                emit_inst(ir, i, ir.bb_end[0]);
            flush_all(); s_endpgm();
        } else if (big_cfg) {
            v_mov_imm(r_pc, 0);
            uint32_t loop_top = len;
            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUKC_OK; ++ri) {
                uint32_t b = ir.rpo[ri]; reset_alu(); vcc_vid = 0xFFFFu;
                v_mov_imm(1, b); vcmp(0x4A, r_pc, 1);
                s_and_saveexec(17, 0x6Au);
                uint32_t br_skip = s_br(1);
                for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b] && st == GPUKC_OK; ++i)
                    emit_inst(ir, i, ir.bb_end[b]);
                if (ir.bb_start[b] == ir.bb_end[b] || (ir.inst[ir.bb_end[b] - 1].op != OP_BRA && ir.inst[ir.bb_end[b] - 1].op != OP_RET))
                    if (b + 1u < ir.nbb) go(b + 1u, 0x7Eu);
                flush_all(); patch_br(br_skip, len); s_mov_s(0x7Eu, 17); reset_alu();
            }
            if (ir.has_backedge) { v_mov_imm(1, 0xFFFFu); vcmp(0x4D, r_pc, 1); w(0xBF07806Au); patch_br(s_br(0), loop_top); }
            s_endpgm();
        } else {
            uint32_t bb_pos[MAX_BBS], back_ri = ir.rpo_n;
            for (uint32_t i = 0; i < ir.nbb; ++i) bb_pos[i] = 0;
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                uint64_t sm[4] = {ir.succ[ir.rpo[ri]][0], ir.succ[ir.rpo[ri]][1], ir.succ[ir.rpo[ri]][2], ir.succ[ir.rpo[ri]][3]};
                for (uint32_t v = PtxIr::bs_pop_first(sm); v != 0xFFFFFFFFu; v = PtxIr::bs_pop_first(sm))
                    if (ir.rpos[v] <= ri && ir.rpos[v] < back_ri) back_ri = ir.rpos[v];
            }
            s_mov_s(16, 0x7Eu); s_mov_s(20, 0x7Eu);
            for (uint32_t ri = 1; ri < ir.rpo_n; ++ri) s_mov_s(20u + ir.rpo[ri], 0x80u);
            uint32_t loop_top = len;
            bool any_unhandled_back = false;

            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUKC_OK; ++ri) {
                if (ri == back_ri) loop_top = len;
                uint32_t b = ir.rpo[ri], sl_l = 0, sl_m = 0;
                if (ir.is_simple_loop_at(b, sl_l, sl_m)) {
                    s_mov_s(0x7Eu, 20u + b); s_mov_s(20u + b, 0x80u);
                    uint32_t br_skip = s_br(1);
                    s_mov_s(17, 0x7Eu);
                    while (len & 15u) w(0xBF800000u); // 64B I-cache align
                    uint32_t hdr_pos = len; bb_pos[b] = len; reset_alu(); vcc_vid = 0xFFFFu;
                    uint32_t ri_end = ir.rpos[sl_l], br_exit[16], n_exit = 0;
                    for (uint32_t li = ri; li <= ri_end && st == GPUKC_OK; ++li) {
                        uint32_t lb = ir.rpo[li];
                        uint32_t ps = ir.bb_start[lb], pe = ir.bb_end[lb];
                        uint32_t last = (pe > ps && (ir.inst[pe - 1].op == OP_BRA || ir.inst[pe - 1].op == OP_RET)) ? pe - 1 : pe;
                        // Fuse single-use 32-bit OP_SETP + simple-loop @p BRA into direct v_cmpx (updates exec_lo directly!)
                        uint32_t cmpx_i = 0xFFFFFFFFu;
                        if (last < pe && ir.inst[last].op == OP_BRA && ir.inst[last].pred_vid != 0xFFFFu &&
                            last > ps && ir.inst[last - 1u].op == OP_SETP) {
                            const Inst& sp = ir.inst[last - 1u];
                            uint16_t pv = ir.inst[last].pred_vid;
                            if (sp.pred_vid == 0xFFFFu && sp.src_ty == 0 && !PtxIr::is_64(sp.ty) &&
                                sp.dst.kind == OK_REG && sp.dst.id == pv && ir.def_cnt[pv] == 1u && ir.use_cnt[pv] == 1u)
                                cmpx_i = last - 1u;
                        }
                        for (uint32_t i = ps; i < last && st == GPUKC_OK; ++i)
                            if (i != cmpx_i) emit_inst(ir, i, pe);
                        flush_all();
                        if (cmpx_i != 0xFFFFFFFFu) {
                            const Inst& sp = ir.inst[cmpx_i];
                            const Inst& t = ir.inst[last];
                            uint32_t tb = t.pred_inv ? (lb + 1u) : t.src[0].id;
                            uint32_t fb = t.pred_inv ? t.src[0].id : (lb + 1u);
                            bool flt = PtxIr::is_f(sp.ty), sgn = PtxIr::is_sgn(sp.ty), inv_cc = (tb == sl_m);
                            uint32_t inl = 0;
                            if (try_s0(ir, sp.src[0], inl))      vcmpx_s0(rdna_cc_op(sp.sub, flt, sgn, false, inv_cc), inl, load_op(ir, sp.src[1], 2));
                            else if (try_s0(ir, sp.src[1], inl)) vcmpx_s0(rdna_cc_op(sp.sub, flt, sgn, true,  inv_cc), inl, load_op(ir, sp.src[0], 1));
                            else { uint32_t a = load_op(ir, sp.src[0], 1), b2 = load_op(ir, sp.src[1], 2); vcmpx_s0(rdna_cc_op(sp.sub, flt, sgn, false, inv_cc), 0x100u | a, b2); }
                            vcc_vid = 0xFFFFu;
                            uint32_t stay = inv_cc ? fb : tb;
                            if (stay == b) patch_br(s_br(2), hdr_pos);
                            else if (n_exit < 16u) br_exit[n_exit++] = s_br(1);
                        } else if (last < pe) {
                            const Inst& t = ir.inst[last];
                            if (t.op == OP_BRA && t.pred_vid == 0xFFFFu) {
                                if (t.src[0].id == b) patch_br(s_br(2), hdr_pos);
                            } else if (t.op == OP_BRA) {
                                if (t.pred_vid != vcc_vid) vcmp_s0(0x4D, 0x80u, ir.preg[t.pred_vid]);
                                vcc_vid = 0xFFFFu;
                                uint32_t tb = t.pred_inv ? (lb + 1u) : t.src[0].id;
                                uint32_t fb = t.pred_inv ? t.src[0].id : (lb + 1u);
                                if (tb == sl_m) {
                                    sop2(0x22, 0x7Eu, 0x7Eu, 0x6Au);
                                    if (fb == b) patch_br(s_br(2), hdr_pos);
                                    else if (n_exit < 16u) br_exit[n_exit++] = s_br(1);
                                } else {
                                    sop2(0x16, 0x7Eu, 0x7Eu, 0x6Au);
                                    if (tb == b) patch_br(s_br(2), hdr_pos);
                                    else if (n_exit < 16u) br_exit[n_exit++] = s_br(1);
                                }
                            }
                        }
                    }
                    for (uint32_t k = 0; k < n_exit; ++k) patch_br(br_exit[k], len);
                    go(sl_m, 17);
                    patch_br(br_skip, len); reset_alu(); vcc_vid = 0xFFFFu;
                    ri = ri_end; continue;
                }
                if (ri == back_ri) { while (len & 15u) w(0xBF800000u); loop_top = len; }
                bb_pos[b] = len; reset_alu(); vcc_vid = 0xFFFFu;
                uint32_t br_defer = 0xFFFFFFFFu;
                if (ir.has_backedge && PtxIr::bs_get(ir.bb_barrier, b)) { w(0xBF070000u | (16u << 8) | (20u + b)); br_defer = s_br(0); }
                uint32_t br_skip = 0xFFFFFFFFu;
                if (ri > 0 || back_ri == 0) { s_mov_s(0x7Eu, 20u + b); s_mov_s(20u + b, 0x80u); br_skip = s_br(1); }
                else { s_mov_s(20u, 0x80u); }
                for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b] && st == GPUKC_OK; ++i)
                    emit_inst(ir, i, ir.bb_end[b]);
                if (ir.bb_start[b] == ir.bb_end[b] || (ir.inst[ir.bb_end[b] - 1].op != OP_BRA && ir.inst[ir.bb_end[b] - 1].op != OP_RET))
                    if (b + 1u < ir.nbb) go(b + 1u, 0x7Eu);
                flush_all(); if (br_skip != 0xFFFFFFFFu) patch_br(br_skip, len); reset_alu();
                if (br_defer != 0xFFFFFFFFu) { patch_br(br_defer, len); reset_alu(); }
                uint64_t sm[4] = {ir.succ[b][0], ir.succ[b][1], ir.succ[b][2], ir.succ[b][3]};
                uint32_t ih = 0xFFFFFFFFu;
                for (uint32_t v = PtxIr::bs_pop_first(sm); v != 0xFFFFFFFFu; v = PtxIr::bs_pop_first(sm))
                    if (ir.rpos[v] <= ri) { any_unhandled_back = true; if (ih == 0xFFFFFFFFu || ir.rpos[v] > ir.rpos[ih]) ih = v; }
                if (!ir.has_barrier && ih != 0xFFFFFFFFu) { w(0xBF078000u | (20u + ih)); patch_br(s_br(0), bb_pos[ih]); }
            }
            if (any_unhandled_back) { w(0xBF078000u | 16u); patch_br(s_br(0), loop_top); }
            s_endpgm();
        }
        if (st != GPUKC_OK) return st;
        if (ov) return GPUKC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 4u; return GPUKC_OK;
    }
};

} // namespace gpukc
