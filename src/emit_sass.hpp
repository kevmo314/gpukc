#pragma once
#include "ptx_ir.hpp"

namespace gpukc {

struct SassEmitter {
    uint64_t* buf;
    uint32_t  cap, len, pred_vid, n_patch, arch, patch_pos[1024];
    uint16_t  r_ready[256], p_ready, cyc, patch_bb[1024];
    uint8_t   wbar[256], rbar[256], r_fp[256], next_bar, wbar_live, rbar_live;
    bool      ov;
    GpukcStatus st;

    HD_FAST bool is_sm75() const { return arch == GPUKC_TARGET_SM75; }

    HD_FAST void reset_sched() {
        if (len && !ov && (len * 2u - 1u) < cap) {
            uint64_t& ph = buf[len * 2u - 1u];
            if (((ph >> 41) & 0xFu) < 4u) ph = (ph & ~(0x1Full << 41)) | (4ull << 41) | (1ull << 45);
        }
        cyc = 0; p_ready = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; r_fp[i] = 0; }
    }

    HD_STAGE uint32_t ins(uint64_t lo, uint64_t hi,
                         const uint32_t* srcs, uint32_t nsrc, bool rd_p,
                         uint32_t dst, uint32_t dst_n, uint32_t lat,
                         bool wr_p, bool var_lat, bool rd_bar, bool sync_all, bool is_br, uint32_t guard = 7u, bool is_fp = false) {
        lo = (lo & ~(0xFull << 12)) | (uint64_t(guard & 0xFu) << 12);
        if (guard != 7u) rd_p = true;
        uint32_t wm = 0, need = 1;
        for (uint32_t i = 0; i < nsrc; ++i) {
            uint32_t r = srcs[i]; if (r >= 255u) continue;
            wm |= wbar[r];
            if (r_ready[r] > cyc) {
                uint32_t d = uint32_t(r_ready[r] - cyc);
                if (!is_sm75() && is_fp && r_fp[r] && d > 1u) d--;
                if (d > need) need = d;
            }
        }
        for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) wm |= uint32_t(wbar[dst + k] | rbar[dst + k]);
        if (rd_p && p_ready > cyc) { uint32_t d = uint32_t(p_ready - cyc) + (is_br ? 8u : 0u); if (d > need) need = d; }
        if (sync_all) { wm |= uint32_t(wbar_live | rbar_live); if (!is_br && need < 10u) need = 10u; }
        if (wm) {
            uint8_t wc = uint8_t(wm & 0x1Fu), rc = uint8_t(wm & 0x20u);
            if (wc) { for (uint32_t i = 0; i < 256u; ++i) wbar[i] &= uint8_t(~wc); wbar_live &= uint8_t(~wc); }
            if (rc) { for (uint32_t i = 0; i < 256u; ++i) rbar[i] &= uint8_t(~rc); rbar_live &= uint8_t(~rc); }
        }
        if (need > 15u) need = 15u;
        if (len && !ov && (len * 2u - 1u) < cap) {
            uint64_t& ph = buf[len * 2u - 1u];
            if (need > uint32_t((ph >> 41) & 0xFu)) ph = (ph & ~(0x1Full << 41)) | (uint64_t(need) << 41) | ((need <= 11u ? 1ull : 0ull) << 45);
        }
        cyc = uint16_t(cyc + need);

        uint32_t wb = 7u, rb = 7u;
        if (var_lat && dst_n) {
            wb = next_bar; next_bar = uint8_t((next_bar + 1u) % 5u);
            uint8_t bm = uint8_t(1u << wb);
            if (wbar_live & bm) { wm |= bm; for (uint32_t i = 0; i < 256u; ++i) wbar[i] &= uint8_t(~bm); }
            wbar_live |= bm;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { wbar[dst + k] |= bm; r_ready[dst + k] = uint16_t(cyc + 2u); r_fp[dst + k] = 0; }
        } else if (dst_n) {
            uint32_t min_l = is_sm75() ? 6u : 5u;
            uint32_t l = lat < min_l ? min_l : lat;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { r_ready[dst + k] = uint16_t(cyc + l); r_fp[dst + k] = is_fp ? 1u : 0u; }
        }
        bool has_rsrc = false;
        if (rd_bar) for (uint32_t i = 0; i < nsrc; ++i) if (srcs[i] < 255u) { has_rsrc = true; rbar[srcs[i]] |= 0x20u; }
        if (has_rsrc) { rb = 5u; rbar_live |= 0x20u; }
        if (wr_p) p_ready = uint16_t(cyc + (is_sm75() ? 6u : 5u));

        uint32_t ist = (wb < 7u || rb < 7u) ? 2u : (is_br ? 5u : 1u);
        uint64_t ctrl = (uint64_t(ist) << 41) | (1ull << 45) | (uint64_t(wb) << 46) | (uint64_t(rb) << 49) | (uint64_t(wm & 0x3Fu) << 52);
        uint32_t idx = len;
        if (len * 2u + 1u < cap) { buf[len * 2u] = lo; buf[len * 2u + 1u] = hi | ctrl; len++; } else ov = true;
        return idx;
    }

    HD_FAST void alu(uint64_t op, uint64_t hi, uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool imm_b = false, uint32_t lat = 5, bool rd_p = false, bool wr_p = false, uint32_t dn = 1, bool is_fp = false) {
        uint32_t ss[3] = {a, imm_b ? 255u : b, c};
        uint64_t lo = (uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | op;
        ins(lo, hi, ss, 3, rd_p, d, dn, lat, wr_p, false, false, false, false, 7u, is_fp);
    }
    HD_FAST void vop(uint64_t lo, uint64_t hi, uint32_t d, uint32_t dn, uint32_t s0, uint32_t s1 = 255, uint32_t s2 = 255, uint32_t s3 = 255) {
        uint32_t ss[4] = {s0, s1, s2, s3};
        ins(lo, hi, ss, 4, false, d, dn, 2, false, true, true, false, false);
    }

    HD_FAST void s_mov(uint32_t d, uint32_t s)       { if (d != s) alu(0x7202, 0x0F00, d, 0, s); }
    HD_FAST void s_mov_imm(uint32_t d, uint32_t imm) { alu(0x7802, 0x0F00, d, 0, imm, 255, true); }
    HD_FAST void s_mov_cb(uint32_t d, uint32_t off)  { alu(0x7A02, 0x0F00, d, 0, (off >> 2) << 8, 255, true, 6); }
    HD_FAST void s_s2r(uint32_t d, uint32_t sr)      { vop((uint64_t(d) << 16) | 0x7919ull, uint64_t(sr) << 8, d, 1, 255); }
    HD_FAST void s_exit(uint32_t p = 7u)             { ins(0x94Dull, 0x03800000ull, nullptr, 0, p != 7u, 255, 0, 1, false, false, false, true, true, p); }
    HD_FAST void s_membar()                          { ins(0x7992ull, 0x2000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, false); }
    HD_FAST void s_bar() {
        s_mov_imm(3, 0xFFFFFFFFu);
        uint32_t ss[1] = {3u};
        ins((3ull << 32) | 0x7348ull, 0x03800000ull, ss, 1, false, 255, 0, 1, false, false, false, true, true);
        ins(0x7B1Dull, is_sm75() ? 0ull : 0x10000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, true);
        reset_sched();
    }

    HD_FAST uint32_t s_bra(uint32_t p = 7u) {
        uint32_t pos = ins(0x947ull, 0x03800000ull, nullptr, 0, p != 7u, 255, 0, 1, false, false, false, true, true, p);
        reset_sched(); return pos;
    }
    HD_FAST void patch_bra(uint32_t pos, uint32_t target) {
        if (ov || pos * 2u + 1u >= cap) return;
        int32_t d = (int32_t(target) - int32_t(pos) - 1) * 16;
        buf[pos * 2u] = (buf[pos * 2u] & 0xFFFFFFFFull) | (uint64_t(uint32_t(d)) << 32);
        buf[pos * 2u + 1u] = (buf[pos * 2u + 1u] & ~0x3FFFFull) | (d < 0 ? 0x3FFFFull : 0ull);
    }
    HD_FAST void add_patch(uint32_t pos, uint32_t bb) { if (n_patch < 1024u) { patch_pos[n_patch] = pos; patch_bb[n_patch++] = uint16_t(bb); } else st = GPUKC_ERR_OUT_OF_SCRATCH; }

    HD_FAST void s_iadd3(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool nb = false) { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07FFE000ull | c, d, a, b, c); }
    HD_FAST void s_iadd3_p0(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07F1E0FFull, d, a, b, 255, false, 6, false, true); }
    HD_FAST void s_iadd3_x(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                 { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x007FE4FFull, d, a, b, 255, false, 6, true, false); }
    HD_FAST void s_iadd3_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t c = 255)            { alu(0x7810, 0x07FFE000ull | c, d, a, imm, c, true); }
    HD_FAST void s_imad(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255)                   { alu(0x7224, 0x078E0000ull | c, d, a, b, c, false, 6); }
    HD_FAST void s_imad_hi(uint32_t d, uint32_t a, uint32_t b, bool sgn)                        { alu(0x7227, sgn ? 0x078E02FFull : 0x078E00FFull, d, a, b, 255, false, 6); }
    HD_FAST void s_lop3(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint32_t lut)           { alu(0x7212, 0x078E0000ull | (uint64_t(lut) << 8) | c, d, a, b, c); }
    HD_FAST void s_lop3_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t lut)                 { alu(0x7812, 0x078E00FFull | (uint64_t(lut) << 8), d, a, imm, 255, true); }
    HD_FAST void s_shl(uint32_t d, uint32_t a, uint32_t sh)                                     { alu(0x7219, 0x000006FFull, d, a, sh); }
    HD_FAST void s_shl_imm(uint32_t d, uint32_t a, uint32_t sh)                                 { alu(0x7819, 0x000006FFull, d, a, sh & 31u, 255, true); }
    HD_FAST void s_shr(uint32_t d, uint32_t a, uint32_t sh, bool sgn)                           { alu(0x7219, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, sh, a); }
    HD_FAST void s_shr_imm(uint32_t d, uint32_t a, uint32_t sh, bool sgn)                       { alu(0x7819, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, sh & 31u, a, true); }
    HD_FAST void s_imnmx(uint32_t d, uint32_t a, uint32_t b, bool mx, bool sgn)                 { alu(0x7217, (mx ? 0x07800000ull : 0x03800000ull) | (sgn ? 0x200ull : 0ull), d, a, b); }
    HD_FAST void s_fmnmx(uint32_t d, uint32_t a, uint32_t b, bool mx)                           { alu(0x7209, mx ? 0x07800000ull : 0x03800000ull, d, a, b, 255, false, 5, false, false, 1, true); }
    HD_FAST void s_fadd(uint32_t d, uint32_t a, uint32_t b, bool nb = false, bool aa = false)   { alu(0x7221ull | (nb ? (1ull << 63) : 0ull), aa ? 0x200ull : 0ull, d, a, b, 255, false, 5, false, false, 1, true); }
    HD_FAST void s_fmul(uint32_t d, uint32_t a, uint32_t b)                                     { alu(0x7220, 0x00400000ull, d, a, b, 255, false, 5, false, false, 1, true); }
    HD_FAST void s_fmul_imm(uint32_t d, uint32_t a, uint32_t imm)                               { alu(0x7820, 0x00400000ull, d, a, imm, 255, true, 5, false, false, 1, true); }
    HD_FAST void s_ffma(uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool na = false, bool nc = false) { alu(0x7223, (na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull) | c, d, a, b, c, false, 5, false, false, 1, true); }
    HD_FAST void s_dadd(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                    { uint32_t ss[4]={a,a+1,b,b+1}; ins((uint64_t(a)<<24)|(uint64_t(d)<<16)|0x7229ull, (nb?0x800ull:0ull)|b, ss, 4, false, d, 2, 12, false, true, true, false, false); }
    HD_FAST void s_dmul(uint32_t d, uint32_t a, uint32_t b)                                     { uint32_t ss[4]={a,a+1,b,b+1}; ins((uint64_t(b)<<32)|(uint64_t(a)<<24)|(uint64_t(d)<<16)|0x7228ull, 0ull, ss, 4, false, d, 2, 12, false, true, true, false, false); }
    HD_FAST void s_mufu(uint32_t d, uint32_t s, uint32_t sub)                                   { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7308ull, uint64_t(sub) << 10, d, 1, s); }
    HD_FAST void s_frnd(uint32_t d, uint32_t s, uint32_t rm)                                    { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7307ull, 0x00201000ull | (uint64_t(rm) << 14), d, 1, s); }
    HD_FAST void s_f2i(uint32_t d, uint32_t s, bool sgn)                                        { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7305ull, sgn ? 0x0020F100ull : 0x0020F000ull, d, 1, s); }
    HD_FAST void s_i2f(uint32_t d, uint32_t s, bool sgn) {
        if (arch <= GPUKC_TARGET_SM80) vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7306ull, sgn ? 0x00201400ull : 0x00201000ull, d, 1, s);
        else                           alu(0x7245, sgn ? 0x00201400ull : 0x00201000ull, d, 0, s);
    }
    HD_FAST void s_flo(uint32_t d, uint32_t s, bool sgn, bool sh) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7300ull, 0x000E0000ull | (sgn ? 0x200ull : 0ull) | (sh ? 0x400ull : 0ull), d, 1, s); }
    HD_FAST void s_brev(uint32_t d, uint32_t s) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7301ull, 0ull, d, 1, s); }
    HD_FAST void s_popc(uint32_t d, uint32_t s) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7309ull, 0ull, d, 1, s); }
    HD_FAST void s_shfl(uint32_t mode, uint32_t d, uint32_t a, uint32_t b, uint32_t c_imm = 0x1Fu) {
        // mode: 0=IDX, 1=BFLY (0x0C), 2=DOWN (0x08), 3=UP (0x04)
        static constexpr uint64_t M[4] = {0x00ull, 0x0Cull, 0x08ull, 0x04ull};
        vop((M[mode] << 56) | (uint64_t(c_imm & 0x1FFFu) << 40) | (uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7589ull,
            0x000E0000ull, d, 1, a, b);
    }
    HD_FAST void s_isetp(uint32_t cc, bool sgn, uint32_t a, uint32_t b, uint32_t pd = 0)     { if (a < 255u && r_ready[a] > cyc) r_ready[a]++; if (b < 255u && r_ready[b] > cyc) r_ready[b]++; alu(0x720C, 0x03F00070ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12) | (sgn ? 0x200ull : 0ull), 0, a, b, 255, false, 5, false, true, 0); }
    HD_FAST void s_isetp_imm(uint32_t cc, bool sgn, uint32_t a, uint32_t imm, uint32_t pd=0) { if (a < 255u && r_ready[a] > cyc) r_ready[a]++; alu(0x780C, 0x03F00070ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12) | (sgn ? 0x200ull : 0ull), 0, a, imm, 255, true, 5, false, true, 0); }
    HD_FAST void s_fsetp(uint32_t cc, uint32_t a, uint32_t b, uint32_t pd = 0)               { if (a < 255u && r_ready[a] > cyc) r_ready[a]++; if (b < 255u && r_ready[b] > cyc) r_ready[b]++; alu(0x720B, 0x03F00000ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12), 0, a, b, 255, false, 5, false, true, 0); }
    HD_FAST void s_sel(uint32_t d, uint32_t a, uint32_t b, uint32_t p = 0, bool inv = false) { alu(0x7207, (uint64_t(p) << 23) | (inv ? 0x04000000ull : 0ull), d, a, b, 255, false, 6, true); }
    HD_FAST void s_sel_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t p = 0, bool inv=0) { alu(0x7807, (uint64_t(p) << 23) | (inv ? 0x04000000ull : 0ull), d, a, imm, 255, true, 6, true); }

    HD_FAST void s_lds(uint32_t d, uint32_t a, uint32_t off = 0, bool b64 = false) {
        uint64_t hi = (is_sm75() ? 0x1800ull : 0x0800ull) | (b64 ? 0x200ull : 0ull);
        vop((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7984ull, hi, d, b64 ? 2u : 1u, a);
    }
    HD_FAST void s_sts(uint32_t a, uint32_t v, uint32_t off = 0, bool b64 = false) {
        uint32_t ss[3] = {a, v, b64 ? v + 1u : 255u};
        ins((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | 0x7388ull, b64 ? 0x0A00ull : 0x0800ull, ss, 3, false, 255, 0, 2, false, false, true, false, false);
    }
    HD_FAST void s_atoms(uint32_t idx, uint32_t d, uint32_t a, uint32_t v, bool b64 = false) {
        // idx: 0=add, 1=and, 2=or, 3=xor, 4=imin, 5=imax, 6=umin, 7=umax, 8=xchg
        static constexpr uint64_t HI[9] = {
            0x000000FFull, 0x028000FFull, 0x030000FFull, 0x038000FFull,
            0x008002FFull, 0x010002FFull, 0x008000FFull, 0x010000FFull, 0x040000FFull
        };
        vop((uint64_t(v) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x738Cull, HI[idx] | (b64 ? 0x400ull : 0ull), d, b64 ? 2u : 1u, a, v, b64 ? v + 1u : 255u);
    }
    HD_FAST void s_atoms_cas(uint32_t d, uint32_t a, uint32_t cmp, uint32_t val, bool b64 = false) {
        uint32_t ss[5] = {a, cmp, b64 ? cmp + 1u : 255u, val, b64 ? val + 1u : 255u};
        ins((uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x738Dull, (b64 ? 0x400ull : 0ull) | val, ss, 5, false, d, b64 ? 2u : 1u, 2, false, true, true, false, false);
    }

    HD_FAST void s_ldg(uint32_t d, uint32_t a, uint32_t off = 0, uint32_t sz_k = 0) {
        static constexpr uint64_t H75[3] = {0x001EE900ull, 0x001EEB00ull, 0x001EED00ull};
        static constexpr uint64_t H8X[3] = {0x0C1E1900ull, 0x0C1E1B00ull, 0x0C1E1D00ull};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | (is_sm75() ? 0x7381ull : (0x3Full << 32) | 0x7981ull);
        vop(lo, is_sm75() ? H75[sz_k] : H8X[sz_k], d, 1u << sz_k, a, a + 1u);
    }
    HD_FAST void s_stg(uint32_t a, uint32_t v, uint32_t off = 0, uint32_t sz_k = 0) {
        uint32_t dn = 1u << sz_k;
        uint32_t ss[6] = {a, a + 1u, v, dn >= 2 ? v + 1u : 255u, dn >= 4 ? v + 2u : 255u, dn >= 4 ? v + 3u : 255u};
        static constexpr uint64_t H75[3] = {0x0010E900ull, 0x0010EB00ull, 0x0010ED00ull};
        static constexpr uint64_t H8X[3] = {0x0C10193Full, 0x0C101B3Full, 0x0C101D3Full};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | (is_sm75() ? 0x7386ull : 0x7986ull);
        ins(lo, is_sm75() ? H75[sz_k] : H8X[sz_k], ss, 2u + dn, false, 255, 0, 2, false, false, true, false, false);
    }
    HD_FAST void s_atomg(uint32_t idx, uint32_t d, uint32_t a, uint32_t v, bool b64 = false) {
        static constexpr uint64_t HI[9] = {
            0x001F41FFull, 0x029F41FFull, 0x031F41FFull, 0x039F41FFull,
            0x009F43FFull, 0x011F43FFull, 0x009F41FFull, 0x011F41FFull, 0x041F41FFull
        };
        vop((uint64_t(v) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A8ull, HI[idx] | (b64 ? 0x400ull : 0ull), d, b64 ? 2u : 1u, a, a + 1u, v, b64 ? v + 1u : 255u);
    }
    HD_FAST void s_atomg_cas(uint32_t d, uint32_t a, uint32_t cmp, uint32_t val, bool b64 = false) {
        uint32_t ss[6] = {a, a + 1u, cmp, b64 ? cmp + 1u : 255u, val, b64 ? val + 1u : 255u};
        ins((uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A9ull, (b64 ? 0x001F4500ull : 0x001F4100ull) | val, ss, 6, false, d, b64 ? 2u : 1u, 2, false, true, true, false, false);
    }

    HD_STAGE void emit_sreg(uint32_t d, uint32_t sr) {
        switch (sr) {
            case SR_TID_X: case SR_TID_Y: case SR_TID_Z:     s_s2r(d, 0x21u + (sr - SR_TID_X)); break;
            case SR_CTAID_X: case SR_CTAID_Y: case SR_CTAID_Z: s_s2r(d, 0x25u + (sr - SR_CTAID_X)); break;
            case SR_NTID_X: case SR_NTID_Y: case SR_NTID_Z:  s_mov_cb(d, (sr - SR_NTID_X) * 4u); break;
            case SR_NCTAID_X: case SR_NCTAID_Y: case SR_NCTAID_Z: s_mov_cb(d, 0x0Cu + (sr - SR_NCTAID_X) * 4u); break;
            case SR_LANEID: s_s2r(d, 0x00u); break;
            default: s_mov_imm(d, 0); break;
        }
    }

    HD_STAGE uint32_t load_op(const PtxIr& ir, const Opnd& o, uint32_t tmp, bool is_pred = false) {
        uint32_t r = tmp;
        if (o.kind == OK_REG) r = ir.preg[o.id];
        else if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { if (!o.lo && !o.neg) return 255u; s_mov_imm(tmp, o.lo); r = tmp; }
        else if (o.kind == OK_SREG) { emit_sreg(tmp, o.id); r = tmp; }
        else if (o.kind == OK_SHARED) { uint32_t v = ir.shared[o.id].off + o.lo; if (!v) return 255u; s_mov_imm(tmp, v); r = tmp; }
        else return 255u;
        if (o.neg) {
            if (is_pred) { s_lop3_imm(tmp, r, 1u, 0x3C); return tmp; }
            s_lop3_imm(tmp, r, 0x80000000u, 0x3C); return tmp;
        }
        return r;
    }
    HD uint32_t load_op_hi(const PtxIr& ir, const Opnd& o, uint32_t tmp) {
        if (o.kind == OK_REG) return ir.preg_hi[o.id];
        if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { if (!o.hi) return 255u; s_mov_imm(tmp, o.hi); return tmp; }
        return 255u;
    }

    HD uint32_t prep_gaddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        uint32_t base = ir.preg[m.id];
        int32_t off = int32_t(m.lo);
        if (off >= -0x7FFFFF && off <= 0x7FFFFF) { out_off = uint32_t(off) & 0xFFFFFFu; return base; }
        s_mov_imm(2, uint32_t(off)); s_mov_imm(3, off < 0 ? 0xFFFFFFFFu : 0u);
        s_iadd3_p0(4, base, 2); s_iadd3_x(5, base + 1u, 3);
        out_off = 0; return 4;
    }
    HD uint32_t prep_saddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        if (m.kind == OK_SHARED) { out_off = (ir.shared[m.id].off + m.lo) & 0xFFFFFFu; return 255u; }
        out_off = m.lo & 0xFFFFFFu; return ir.preg[m.id];
    }

    HD_STAGE void emit_udiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        s_i2f(6, 5, false); s_mufu(6, 6, 4); s_fmul_imm(6, 6, 0x4F7FFFFEu); s_f2i(6, 6, false);
        s_imad(7, 5, 6); s_iadd3(7, 255, 7, 255, true); s_imad_hi(3, 6, 7, false); s_iadd3(6, 6, 3);
        s_imad_hi(6, 4, 6, false); s_imad(7, 6, 5); s_iadd3(7, 4, 7, 255, true);
        for (int c = 0; c < 2; ++c) {
            s_isetp(6, false, 7, 5, 1);
            s_iadd3_imm(3, 6, 1u); s_sel(6, 3, 6, 1);
            s_iadd3(3, 7, 5, 255, true); s_sel(7, 3, 7, 1);
        }
        s_mov(d, rem ? 7u : 6u);
    }
    HD_STAGE void emit_sdiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        if (!rem) { s_lop3(3, 4, 5, 255, 0x3C); s_isetp(1, true, 3, 255, 2); } else s_isetp(1, true, 4, 255, 2);
        s_shr_imm(9, 4, 31, true); s_lop3(4, 4, 9, 255, 0x3C); s_iadd3(4, 4, 9, 255, true);
        s_shr_imm(9, 5, 31, true); s_lop3(5, 5, 9, 255, 0x3C); s_iadd3(5, 5, 9, 255, true);
        emit_udiv_rem(d, 4, 5, rem);
        s_iadd3(3, 255, d, 255, true); s_sel(d, 3, d, 2);
    }

    HD_STAGE void emit_inst(const PtxIr& ir, uint32_t ii, uint32_t next_bb, uint32_t next_ii) {
        const Inst& in = ir.inst[ii];
        uint32_t prev_p = pred_vid;
        pred_vid = 0xFFFFu;

        // Guarded non-branch instruction: skip via short conditional branch over the lowered sequence
        uint32_t j_skip = 0xFFFFFFFFu;
        if (in.pred_vid != 0xFFFFu && in.op != OP_BRA && in.op != OP_RET) {
            if (in.pred_vid != prev_p) s_isetp(5, false, ir.preg[in.pred_vid], 255, 0);
            j_skip = s_bra(in.pred_inv ? 0u : 8u);
        }

        uint32_t d = (in.dst.kind == OK_REG) ? ir.preg[in.dst.id] : 255u;
        uint32_t dh = (in.dst.kind == OK_REG) ? ir.preg_hi[in.dst.id] : 255u;
        bool b64 = PtxIr::is_64(in.ty), flt = PtxIr::is_f(in.ty), sgn = PtxIr::is_sgn(in.ty);

        switch (in.op) {
            case OP_MOV: {
                if (b64) { s_mov(d, load_op(ir, in.src[0], 3)); s_mov(dh, load_op_hi(ir, in.src[0], 6)); }
                else if (in.src[0].kind == OK_SREG) emit_sreg(d, in.src[0].id);
                else if (in.src[0].kind == OK_IMM32 || in.src[0].kind == OK_IMM64) s_mov_imm(d, in.src[0].lo);
                else if (in.src[0].kind == OK_SHARED) s_mov_imm(d, ir.shared[in.src[0].id].off + in.src[0].lo);
                else s_mov(d, load_op(ir, in.src[0], 3, in.ty == T_PRED));
                break;
            }
            case OP_CVTA_GLOBAL:
                s_mov(d, load_op(ir, in.src[0], 3)); s_mov(dh, load_op_hi(ir, in.src[0], 6)); break;
            case OP_CVTA_SHARED:
                s_mov(d, load_op(ir, in.src[0], 3)); if (b64) s_mov_imm(dh, 0); break;
            case OP_LD_PARAM: {
                uint32_t off = 0x160u + ir.params[in.src[0].id].offset + in.src[0].lo;
                s_mov_cb(d, off);
                if (b64) s_mov_cb(dh, off + 4u);
                break;
            }
            case OP_LD_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) s_ldg(d, ba, off, b64 ? 1u : 0u);
                else {
                    s_ldg(4, ba, off, in.sub == 4 ? 2u : 1u);
                    for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) s_mov(ir.preg[in.vec[k]], 4 + k);
                }
                break;
            }
            case OP_ST_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) { s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7)); s_stg(ba, 6, off, 1u); }
                    else s_stg(ba, load_op(ir, in.src[1], 6), off, 0u);
                } else {
                    for (uint32_t k = 0; k < in.sub; ++k) s_mov(4 + k, ir.preg[in.vec[k]]);
                    s_stg(ba, 4, off, in.sub == 4 ? 2u : 1u);
                }
                break;
            }
            case OP_LD_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) s_lds(d, sa, off, b64);
                else for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) s_lds(ir.preg[in.vec[k]], sa, off + k * 4u, false);
                break;
            }
            case OP_ST_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) { s_mov(4, load_op(ir, in.src[1], 4)); s_mov(5, load_op_hi(ir, in.src[1], 5)); s_sts(sa, 4, off, true); }
                    else s_sts(sa, load_op(ir, in.src[1], 3), off, false);
                } else {
                    for (uint32_t k = 0; k < in.sub; ++k) s_sts(sa, ir.preg[in.vec[k]], off + k * 4u, false);
                }
                break;
            }
            case OP_ATOM_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (off) { s_mov_imm(2, off); s_iadd3_p0(4, ba, 2); s_iadd3_x(5, ba + 1u, 255); ba = 4; }
                uint32_t dst_r = (d < 255u) ? d : 3u;
                if (in.sub == AT_CAS) {
                    uint32_t vc = load_op(ir, in.src[1], 6), vn = load_op(ir, in.src[2], 7);
                    s_atomg_cas(dst_r, ba, vc, vn, false);
                } else {
                    uint32_t idx = (in.sub == AT_ADD) ? 0 : (in.sub == AT_AND ? 1 : (in.sub == AT_OR ? 2 : (in.sub == AT_XOR ? 3 :
                                   (in.sub == AT_MIN ? (sgn ? 4 : 6) : (in.sub == AT_MAX ? (sgn ? 5 : 7) : 8)))));
                    if (b64) { s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7)); s_atomg(idx, dst_r, ba, 6, true); }
                    else s_atomg(idx, dst_r, ba, load_op(ir, in.src[1], 7), false);
                }
                break;
            }
            case OP_ATOM_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (off) { if (sa == 255u) { s_mov_imm(6, off); sa = 6; } else { s_iadd3_imm(6, sa, off); sa = 6; } }
                uint32_t dst_r = (d < 255u) ? d : 3u;
                if (in.sub == AT_CAS) {
                    uint32_t vc = load_op(ir, in.src[1], 4), vn = load_op(ir, in.src[2], 5);
                    s_atoms_cas(dst_r, sa, vc, vn, false);
                } else {
                    uint32_t idx = (in.sub == AT_ADD) ? 0 : (in.sub == AT_AND ? 1 : (in.sub == AT_OR ? 2 : (in.sub == AT_XOR ? 3 :
                                   (in.sub == AT_MIN ? (sgn ? 4 : 6) : (in.sub == AT_MAX ? (sgn ? 5 : 7) : 8)))));
                    s_atoms(idx, dst_r, sa, load_op(ir, in.src[1], 7), false);
                }
                break;
            }
            case OP_ADD: case OP_SUB: {
                if (b64) {
                    if (flt) {
                        s_mov(4, load_op(ir, in.src[0], 4)); s_mov(5, load_op_hi(ir, in.src[0], 5));
                        s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7));
                        s_dadd(d, 4, 6, in.op == OP_SUB);
                    } else {
                        uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                        uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                        s_iadd3_p0(d, al, bl, in.op == OP_SUB); s_iadd3_x(dh, ah, bh, in.op == OP_SUB);
                    }
                } else if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_fadd(d, a, b, in.op == OP_SUB);
                } else if (in.op == OP_ADD && in.src[1].kind == OK_IMM32) {
                    s_iadd3_imm(d, load_op(ir, in.src[0], 3), in.src[1].lo);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_iadd3(d, a, b, 255, in.op == OP_SUB);
                }
                break;
            }
            case OP_MUL: {
                if (in.sub == MUL_WIDE) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    s_imad(3, a, b); s_imad_hi(dh, a, b, sgn); s_mov(d, 3);
                } else if (b64 && flt) {
                    s_mov(4, load_op(ir, in.src[0], 4)); s_mov(5, load_op_hi(ir, in.src[0], 5));
                    s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7));
                    s_dmul(d, 4, 6);
                } else if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    s_imad(3, al, bl); s_imad_hi(9, al, bl, false);
                    s_imad(9, al, bh, 9); s_imad(dh, ah, bl, 9); s_mov(d, 3);
                } else if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_fmul(d, a, b);
                } else if (in.sub == MUL_HI) {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_imad_hi(d, a, b, sgn);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_imad(d, a, b);
                }
                break;
            }
            case OP_MAD: case OP_FMA: {
                if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6), c = load_op(ir, in.src[2], 7);
                    s_ffma(d, a, b, c);
                } else if (in.sub == MUL_WIDE) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    s_imad(3, a, b); s_imad_hi(9, a, b, sgn);
                    uint32_t cl = load_op(ir, in.src[2], 6), ch = load_op_hi(ir, in.src[2], 7);
                    s_iadd3_p0(d, 3, cl); s_iadd3_x(dh, 9, ch);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6), c = load_op(ir, in.src[2], 7);
                    s_imad(d, a, b, c);
                }
                break;
            }
            case OP_DIV: case OP_REM: {
                if (flt) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    s_mufu(6, b, 4); s_mov_imm(3, 0x3F800000u);
                    s_ffma(7, b, 6, 3, true); // 1 - b*r
                    s_ffma(6, 6, 7, 6);       // r + r*(1-b*r)
                    s_fmul(d, a, 6);
                } else if (sgn) {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    emit_sdiv_rem(d, a, b, in.op == OP_REM);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                    emit_udiv_rem(d, a, b, in.op == OP_REM);
                }
                break;
            }
            case OP_AND: case OP_OR: case OP_XOR: {
                uint32_t lut = (in.op == OP_AND) ? 0xC0u : (in.op == OP_OR ? 0xFCu : 0x3Cu);
                bool ip = (in.ty == T_PRED);
                if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    s_lop3(d, al, bl, 255, lut); s_lop3(dh, ah, bh, 255, lut);
                } else if (!ip && in.src[1].kind == OK_IMM32) {
                    s_lop3_imm(d, load_op(ir, in.src[0], 3), in.src[1].lo, lut);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 3, ip), b = load_op(ir, in.src[1], 6, ip);
                    s_lop3(d, a, b, 255, lut);
                }
                break;
            }
            case OP_NOT: {
                uint32_t a = load_op(ir, in.src[0], 3, in.ty == T_PRED);
                if (in.ty == T_PRED) s_lop3_imm(d, a, 1u, 0x3C);
                else { s_lop3(d, a, 255, 255, 0x0F); if (b64) s_lop3(dh, load_op_hi(ir, in.src[0], 6), 255, 255, 0x0F); }
                break;
            }
            case OP_SHL: case OP_SHR: {
                if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t sh = in.src[1].lo & 63u;
                    if (in.op == OP_SHL) {
                        if (sh >= 32) { s_shl_imm(dh, al, sh - 32); s_mov_imm(d, 0); }
                        else if (sh == 0) { s_mov(d, al); s_mov(dh, ah); }
                        else { s_shr_imm(3, al, 32 - sh, false); s_shl_imm(9, ah, sh); s_lop3(dh, 3, 9, 255, 0xFC); s_shl_imm(d, al, sh); }
                    } else {
                        if (sh >= 32) { s_shr_imm(d, ah, sh - 32, sgn); if (sgn) s_shr_imm(dh, ah, 31, true); else s_mov_imm(dh, 0); }
                        else if (sh == 0) { s_mov(d, al); s_mov(dh, ah); }
                        else { s_shl_imm(3, ah, 32 - sh); s_shr_imm(9, al, sh, false); s_lop3(d, 3, 9, 255, 0xFC); s_shr_imm(dh, ah, sh, sgn); }
                    }
                } else {
                    uint32_t a = load_op(ir, in.src[0], 3);
                    if (in.src[1].kind == OK_IMM32) {
                        if (in.op == OP_SHL) s_shl_imm(d, a, in.src[1].lo); else s_shr_imm(d, a, in.src[1].lo, sgn);
                    } else {
                        uint32_t b = load_op(ir, in.src[1], 6);
                        if (in.op == OP_SHL) s_shl(d, a, b); else s_shr(d, a, b, sgn);
                    }
                }
                break;
            }
            case OP_MIN: case OP_MAX: {
                uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                if (flt) s_fmnmx(d, a, b, in.op == OP_MAX);
                else     s_imnmx(d, a, b, in.op == OP_MAX, sgn);
                break;
            }
            case OP_ABS: {
                uint32_t a = load_op(ir, in.src[0], 3);
                if (flt) s_fadd(d, a, 255, true, true);
                else { s_iadd3(6, 255, a, 255, true); s_imnmx(d, a, 6, true, true); }
                break;
            }
            case OP_NEG: {
                uint32_t a = load_op(ir, in.src[0], 3);
                if (flt) s_lop3_imm(d, a, 0x80000000u, 0x3C);
                else s_iadd3(d, 255, a, 255, true);
                break;
            }
            case OP_RCP:   s_mufu(d, load_op(ir, in.src[0], 3), 4); break;
            case OP_SQRT:  s_mufu(d, load_op(ir, in.src[0], 3), 8); break;
            case OP_RSQRT: s_mufu(d, load_op(ir, in.src[0], 3), 5); break;
            case OP_EX2:   s_mufu(d, load_op(ir, in.src[0], 3), 2); break;
            case OP_LG2:   s_mufu(d, load_op(ir, in.src[0], 3), 3); break;
            case OP_SIN: case OP_COS: {
                s_fmul_imm(6, load_op(ir, in.src[0], 3), 0x3E22F983u);
                s_mufu(d, 6, in.op == OP_SIN ? 1u : 0u); break;
            }
            case OP_POPC: s_popc(d, load_op(ir, in.src[0], 3)); break;
            case OP_BREV: s_brev(d, load_op(ir, in.src[0], 3)); break;
            case OP_CLZ:  { s_flo(6, load_op(ir, in.src[0], 3), false, false); s_mov_imm(3, 31u); s_iadd3(d, 3, 6, 255, true); break; }
            case OP_BFE: {
                s_lop3_imm(6, load_op(ir, in.src[1], 6), 31u, 0xC0); // start
                s_lop3_imm(3, load_op(ir, in.src[2], 3), 31u, 0xC0); // len
                uint32_t v = load_op(ir, in.src[0], 7);
                s_mov_imm(9, 32u); s_iadd3(9, 9, 3, 255, true); s_iadd3(3, 9, 6, 255, true);
                s_shl(7, v, 3); s_shr(d, 7, 9, sgn); break;
            }
            case OP_BFI: {
                s_lop3_imm(6, load_op(ir, in.src[2], 6), 31u, 0xC0); // start
                s_lop3_imm(3, load_op(ir, in.src[3], 3), 31u, 0xC0); // len
                s_mov_imm(7, 1u); s_shl(7, 7, 3); s_iadd3_imm(7, 7, 0xFFFFFFFFu); s_shl(7, 7, 6);
                s_shl(9, load_op(ir, in.src[0], 9), 6); s_lop3(d, 7, 9, load_op(ir, in.src[1], 3), 0xCA); break;
            }
            case OP_CVT: {
                uint8_t dt = in.ty, st_t = in.src_ty;
                uint32_t a = load_op(ir, in.src[0], 3);
                if (dt == T_F32 && st_t == T_F32) {
                    static constexpr uint8_t RM[4] = {0, 3, 1, 2};
                    s_frnd(d, a, RM[(in.flags >> 1) & 3u]);
                } else if (dt == T_F32 && !PtxIr::is_f(st_t)) {
                    s_i2f(d, a, PtxIr::is_sgn(st_t));
                } else if (!PtxIr::is_f(dt) && st_t == T_F32) {
                    s_f2i(d, a, PtxIr::is_sgn(dt));
                } else if (PtxIr::is_64(dt) && !PtxIr::is_64(st_t)) {
                    s_mov(d, a);
                    if (PtxIr::is_sgn(st_t)) s_shr_imm(dh, a, 31, true); else s_mov_imm(dh, 0);
                } else if (!PtxIr::is_64(dt) && PtxIr::is_64(st_t)) {
                    s_mov(d, a);
                } else if (PtxIr::is_64(dt) && PtxIr::is_64(st_t)) {
                    s_mov(d, a); s_mov(dh, load_op_hi(ir, in.src[0], 6));
                } else {
                    s_mov(d, a);
                }
                if (in.flags & 1u) { s_fmnmx(d, d, 255, true); s_mov_imm(3, 0x3F800000u); s_fmnmx(d, d, 3, false); }
                break;
            }
            case OP_SETP: {
                if (b64 && !flt) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    if (in.sub == CMP_EQ || in.sub == CMP_NE) {
                        s_lop3(3, al, bl, 255, 0x3C); s_lop3(9, ah, bh, 255, 0x3C); s_lop3(3, 3, 9, 255, 0xFC);
                        s_isetp(in.sub == CMP_EQ ? 2u : 5u, false, 3, 255, 0);
                    } else {
                        s_isetp(2, false, ah, bh, 1);
                        uint32_t ic = (in.sub == CMP_LT) ? 1u : (in.sub == CMP_LE ? 3u : (in.sub == CMP_GT ? 4u : 6u));
                        s_isetp(ic, false, al, bl, 0); s_sel_imm(3, 255, 1u, 0, true);
                        s_isetp(in.sub <= CMP_LE ? 1u : 4u, sgn, ah, bh, 0); s_sel_imm(9, 255, 1u, 0, true);
                        s_sel(3, 3, 9, 1); s_isetp(5, false, 3, 255, 0);
                    }
                } else if (flt) {
                    static constexpr uint8_t FC[14] = {2,5,1,3,4,6, 10,13,9,11,12,14, 7,8};
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_fsetp(FC[in.sub < 14 ? in.sub : 0], a, b, 0);
                } else {
                    static constexpr uint8_t IC[6] = {2,5,1,3,4,6};
                    uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                    s_isetp(IC[in.sub < 6 ? in.sub : 0], sgn, a, b, 0);
                }
                if (in.src_ty && in.nsrc >= 3) {
                    s_sel_imm(3, 255, 1u, 0, true);
                    uint32_t p3 = load_op(ir, in.src[2], 6, true);
                    s_lop3(3, 3, p3, 255, in.src_ty == 1 ? 0xC0u : (in.src_ty == 2 ? 0xFCu : 0x3Cu));
                    s_isetp(5, false, 3, 255, 0);
                }
                bool fused = (j_skip == 0xFFFFFFFFu && in.dst.kind == OK_REG && ir.use_cnt[in.dst.id] == 1u && ir.def_cnt[in.dst.id] == 1u &&
                              next_ii < ir.ninst && ir.inst[next_ii].bb == in.bb) &&
                             ((ir.inst[next_ii].op == OP_BRA && ir.inst[next_ii].pred_vid == in.dst.id) ||
                              (ir.inst[next_ii].op == OP_SELP && ir.inst[next_ii].src[2].kind == OK_REG && ir.inst[next_ii].src[2].id == in.dst.id));
                if (fused) pred_vid = in.dst.id;
                else if (d < 255u) s_sel_imm(d, 255, 1u, 0, true);
                break;
            }
            case OP_SELP: {
                if (!(in.src[2].kind == OK_REG && in.src[2].id == prev_p && !in.src[2].neg))
                    s_isetp(5, false, load_op(ir, in.src[2], 3, true), 255, 0);
                uint32_t a = load_op(ir, in.src[0], 3), b = load_op(ir, in.src[1], 6);
                s_sel(d, a, b, 0);
                if (b64) { uint32_t ah = load_op_hi(ir, in.src[0], 3), bh = load_op_hi(ir, in.src[1], 6); s_sel(dh, ah, bh, 0); }
                break;
            }
            case OP_SHFL: {
                uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                uint32_t c_imm = (in.src[2].kind == OK_IMM32) ? (in.src[2].lo & 0x1FFFu) : (in.sub == SHFL_UP ? 0u : 0x1Fu);
                s_shfl(in.sub, d < 255u ? d : 3u, a, b, c_imm);
                if (in.dst_pred != 0xFFFFu) s_mov_imm(ir.preg[in.dst_pred], 1u);
                break;
            }
            case OP_BAR:    s_bar(); break;
            case OP_MEMBAR: s_membar(); break;
            case OP_BRA: {
                uint32_t tb = in.src[0].id, fb = in.bb + 1u;
                if (in.pred_vid == 0xFFFFu) {
                    if (tb != next_bb) add_patch(s_bra(7u), tb);
                } else {
                    if (in.pred_vid != prev_p) s_isetp(5, false, ir.preg[in.pred_vid], 255, 0);
                    uint32_t t_p = in.pred_inv ? 8u : 0u, f_p = in.pred_inv ? 0u : 8u;
                    if (fb == next_bb) add_patch(s_bra(t_p), tb);
                    else if (tb == next_bb) add_patch(s_bra(f_p), fb);
                    else { add_patch(s_bra(t_p), tb); add_patch(s_bra(7u), fb); }
                }
                break;
            }
            case OP_RET: {
                if (in.pred_vid == 0xFFFFu) s_exit(7u);
                else {
                    if (in.pred_vid != prev_p) s_isetp(5, false, ir.preg[in.pred_vid], 255, 0);
                    s_exit(in.pred_inv ? 8u : 0u);
                    if (in.bb + 1u < ir.nbb && in.bb + 1u != next_bb) add_patch(s_bra(7u), in.bb + 1u);
                }
                break;
            }
            default: st = GPUKC_ERR_UNSUPPORTED_OP; break;
        }

        if (j_skip != 0xFFFFFFFFu) { reset_sched(); patch_bra(j_skip, len); }
    }

    HD_STAGE GpukcStatus emit(PtxIr& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint64_t*>(out_bytes);
        cap = out_cap_bytes >> 3; len = 0; ov = false; st = GPUKC_OK; arch = target_arch;
        pred_vid = 0xFFFFu; n_patch = 0;
        if (!ir.alloc_regs(12, 248)) return GPUKC_ERR_OUT_OF_SCRATCH;
        cyc = 0; p_ready = 0; next_bar = 0; wbar_live = rbar_live = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; wbar[i] = rbar[i] = 0; }

        uint32_t bb_pos[MAX_BBS];
        for (uint32_t i = 0; i < ir.nbb; ++i) bb_pos[i] = 0;
        for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUKC_OK; ++ri) {
            uint32_t b = ir.rpo[ri], nb = (ri + 1u < ir.rpo_n) ? ir.rpo[ri + 1u] : 0xFFFFFFFFu;
            reset_sched(); bb_pos[b] = len;
            for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b] && st == GPUKC_OK; ++i)
                emit_inst(ir, i, nb, i + 1 < ir.bb_end[b] ? i + 1 : 0xFFFFFFFFu);
            if (ir.bb_start[b] == ir.bb_end[b] || (ir.inst[ir.bb_end[b] - 1].op != OP_BRA && ir.inst[ir.bb_end[b] - 1].op != OP_RET))
                if (b + 1u < ir.nbb && b + 1u != nb) add_patch(s_bra(7u), b + 1u);
        }
        for (uint32_t i = 0; i < n_patch; ++i) patch_bra(patch_pos[i], bb_pos[patch_bb[i]]);
        if (st != GPUKC_OK) return st;
        if (ov) return GPUKC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 16u; return GPUKC_OK;
    }
};

} // namespace gpukc
