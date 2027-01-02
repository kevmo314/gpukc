#pragma once
#include "ptx_ir.hpp"

namespace gpukc {

struct SassEmitter {
    static constexpr uint32_t UR_SLOTS = 12u;
    static constexpr uint32_t MAX_PIN_DESC = 32u;
    static HD_FAST uint32_t slot_ur(uint32_t s) { return (s < 11u) ? (s * 4u) : 52u; }
    uint64_t* buf;
    uint32_t  cap, len, pred_vid, p1_vid, p2_vid, cur_guard, n_patch, arch, last_ffma, last_wgmma, r0_imm_v, bb_start_len, patch_pos[1024];
    uint16_t  r_ready[256], p_ready[7], cyc, patch_bb[1024], ur_a[UR_SLOTS], ur_b[UR_SLOTS], pre_p, pin_p[3];
    uint8_t   tma_slot, pre_sl, pre_rem;
    uint8_t   wbar[256], rbar[256], r_cls[256], wb_cnt[4], next_bar, wbar_live, rbar_live, lds_wb_mask, last_wb;
    uint8_t   yield_thr, reuse_off, hgmma_st, ldg_cache, wb_pol, rb_split, mem_yield, p_lru, n_ur_pin, n_pin_desc, ur_rr, n_pbase, pbase_ur[5], ur_slots;
    uint16_t  pin_bb, cur_bb;
    uint64_t  pin_dom[4], pin_live[4], bb_div[4], par_sh[VREG_WORDS];
    uint8_t   pin_ai[MAX_PIN_DESC], pin_bi[MAX_PIN_DESC];
    uint32_t  pin_ad[MAX_PIN_DESC], pin_bd[MAX_PIN_DESC];
    uint16_t  pbase_v[5];
    bool      ov, r0_imm_ok, bar_vscnt, cur_div, has_fp8_wg;
    GpukcStatus st;

    HD_FAST bool is_sm75() const { return arch == GPUKC_TARGET_SM75; }
    HD_FAST bool is_sm90() const { return arch == GPUKC_TARGET_SM90; }
    HD_FAST uint32_t pcb(uint16_t cb) const { return cb ? (uint32_t(cb) + (is_sm90() ? 0xB0u : 0u)) : 0u; }

    HD_FAST void patch_ctrl(uint32_t idx, uint32_t st_c, uint32_t wb, uint32_t rb, uint32_t wait_or = 0u, bool yld = false) {
        if (ov || idx * 2u + 1u >= cap) return;
        uint64_t& h = buf[idx * 2u + 1u];
        uint64_t wm = ((h >> 52) & 0x3Full) | uint64_t(wait_or & 0x3Fu);
        h = (h & 0x000001FFFFFFFFFFull) | (uint64_t(st_c & 0xFu) << 41) | ((yld ? 1ull : 0ull) << 45)
          | (uint64_t(wb & 7u) << 46) | (uint64_t(rb & 7u) << 49) | (wm << 52);
    }
    HD_FAST void clear_wb(uint8_t wc) {
        if (!wc) return;
        for (uint32_t i = 0; i < 256u; ++i) wbar[i] &= uint8_t(~wc);
        wbar_live &= uint8_t(~wc); lds_wb_mask &= uint8_t(~wc);
        for (uint32_t b = 0; b < 4u; ++b) if (wc & (1u << b)) wb_cnt[b] = 0;
    }
    HD_FAST void clear_rb(uint8_t rc) {
        if (!rc) return;
        for (uint32_t i = 0; i < 256u; ++i) rbar[i] &= uint8_t(~rc);
        rbar_live &= uint8_t(~rc);
    }
    HD_FAST void wait_rbar_mask(uint8_t m) {
        uint8_t live = uint8_t(rbar_live & m);
        if (!live) return;
        uint32_t ni = ins(0x7918ull, 0ull, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
        patch_ctrl(ni, 1u, 7u, 7u, live, true);
        clear_rb(live);
    }
    HD_FAST uint32_t emit_r2ur(uint32_t ur, uint32_t r) {
        uint32_t sr[1] = {r};
        return ins((uint64_t(r) << 24) | (uint64_t(ur) << 16) | 0x72CAull, 0xE0000ull, sr, 1, 0, 255, 0, 1, 0, false, false, false, false);
    }

    HD_FAST void reset_sched() {
        if (len && !ov && (len * 2u - 1u) < cap && (buf[(len - 1u) * 2u] & 0xFFFull) != 0x9C8ull) {
            uint64_t pl = buf[(len - 1u) * 2u] & 0xFFFull;
            uint64_t& ph = buf[len * 2u - 1u];
            uint32_t cur_st = uint32_t((ph >> 41) & 0xFu), need = 0u;
            for (uint32_t k = 4u; k < 7u; ++k)
                if (p_ready[k] && uint32_t(p_ready[k]) + 8u > cyc) {
                    uint32_t d = uint32_t(p_ready[k]) + 8u - cyc;
                    if (d > need) need = d;
                }
            if (pl == 0x9A7ull) {
                for (uint32_t r = 0; r < 256u; ++r)
                    if (r_ready[r] > cyc && uint32_t(r_ready[r] - cyc) > need) need = uint32_t(r_ready[r] - cyc);
            } else if (pl != 0x947ull && pl != 0x94Dull && need < 6u) {
                need = 6u;
            }
            if (need > 15u) need = 15u;
            if (need > cur_st) ph = (ph & ~(0x1Full << 41)) | (uint64_t(need) << 41) | ((need <= yield_thr ? 1ull : 0ull) << 45);
        }
        cyc = 0; last_ffma = 0xFFFFFFFFu; last_wgmma = 0xFFFFFFFFu; r0_imm_ok = false; pre_p = 0xFFFFu;
        for (uint32_t i = 0; i < 7u; ++i) p_ready[i] = 0;
        for (uint32_t s = n_ur_pin; s < UR_SLOTS; ++s) ur_a[s] = ur_b[s] = 0xFFFFu;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; r_cls[i] = 0; }
    }

    HD_STAGE uint32_t ins(uint64_t lo, uint64_t hi,
                         const uint32_t* srcs, uint32_t nsrc, uint8_t rd_p,
                         uint32_t dst, uint32_t dst_n, uint32_t lat,
                         uint8_t wr_p, bool var_lat, uint8_t rd_bar, bool sync_all, bool is_br, uint32_t guard = 7u, uint8_t cls = 0, int8_t force_wb = -1) {
        lo = (lo & ~(0xFull << 12)) | (uint64_t(guard & 0xFu) << 12);
        uint32_t wm = 0, need = 1;
        for (uint32_t i = 0; i < nsrc; ++i) {
            uint32_t r = srcs[i]; if (r >= 255u) continue;
            wm |= wbar[r];
            if (r_ready[r] > cyc) {
                uint32_t d = uint32_t(r_ready[r] - cyc);
                if (!is_sm75() && cls && r_cls[r] == cls && d > 1u) d--;
                if (d > need) need = d;
            }
        }
        for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) wm |= uint32_t(wbar[dst + k] | rbar[dst + k]);
        if (rd_p && rd_p <= 7u && p_ready[rd_p - 1u]) {
            uint32_t pr = uint32_t(p_ready[rd_p - 1u]) + (is_br ? 8u : 0u);
            if (pr > cyc && pr - cyc > need) need = pr - cyc;
        }
        if (guard != 7u) {
            uint32_t gp = guard & 7u;
            if (gp < 7u && p_ready[gp]) {
                uint32_t pr = uint32_t(p_ready[gp]) + 8u;
                if (pr > cyc && pr - cyc > need) need = pr - cyc;
            }
        }
        if (sync_all) { wm |= uint32_t(wbar_live | rbar_live); if (!is_br && need < 10u) need = 10u; }
        if (wm) { clear_wb(uint8_t(wm & 0x0Fu)); clear_rb(uint8_t(wm & 0x30u)); }
        if (need > 15u) need = 15u;
        uint32_t adv = need;
        if (len && !ov && (len * 2u - 1u) < cap && (buf[(len - 1u) * 2u] & 0xFFFull) != 0x9C8ull) {
            uint64_t& ph = buf[len * 2u - 1u];
            uint32_t prev_st = uint32_t((ph >> 41) & 0xFu);
            if (need > prev_st) ph = (ph & ~(0x1Full << 41)) | (uint64_t(need) << 41) | ((need <= yield_thr ? 1ull : 0ull) << 45);
            else adv = prev_st;
        }
        cyc = uint16_t(cyc + adv);

        uint32_t wb = 7u, rb = 7u;
        if (var_lat && dst_n) {
            uint32_t chosen = 7u;
            if (force_wb >= 0) {
                chosen = uint32_t(force_wb);
            } else {
                uint32_t nlim = (wb_pol == 2u && !bar_vscnt) ? 3u : 4u;
                for (uint32_t k = 0; k < nlim; ++k) {
                    uint32_t b = (next_bar + k) % nlim;
                    if (!(wbar_live & (1u << b))) { chosen = b; next_bar = uint8_t((b + 1u) % nlim); break; }
                }
                if (chosen == 7u) {
                    if (wb_pol == 2u) chosen = (next_bar + nlim - 1u) % nlim;
                    else { chosen = next_bar % nlim; next_bar = uint8_t((chosen + 1u) % nlim); }
                }
            }
            if (wb_cnt[chosen] >= 16u) { uint8_t bm = uint8_t(1u << chosen); wm |= bm; clear_wb(bm); }
            wb = chosen; last_wb = uint8_t(wb);
            uint8_t bm = uint8_t(1u << wb);
            wbar_live |= bm; wb_cnt[wb]++;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { wbar[dst + k] |= bm; r_ready[dst + k] = uint16_t(cyc + 2u); r_cls[dst + k] = 0; }
        } else if (dst_n) {
            uint32_t min_l = is_sm75() ? 6u : 5u;
            uint32_t l = lat < min_l ? min_l : lat;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { r_ready[dst + k] = uint16_t(cyc + l); r_cls[dst + k] = cls; }
        }
        bool has_rsrc = false;
        uint8_t rbm = (rd_bar == 2u) ? 0x10u : 0x20u;
        if (rd_bar) for (uint32_t i = 0; i < nsrc; ++i) if (srcs[i] < 255u) { has_rsrc = true; rbar[srcs[i]] |= rbm; }
        if (has_rsrc) { rb = (rd_bar == 2u) ? 4u : 5u; rbar_live |= rbm; }
        if (wr_p && wr_p <= 7u) p_ready[wr_p - 1u] = uint16_t(cyc + (is_sm75() ? 6u : 5u));

        uint32_t ist = (wb < 7u || rb < 7u) ? 2u : (is_br ? 5u : 1u);
        uint64_t ctrl = (uint64_t(ist) << 41) | (1ull << 45) | (uint64_t(wb) << 46) | (uint64_t(rb) << 49) | (uint64_t(wm & 0x3Fu) << 52);
        if (dst_n && dst == 0u) r0_imm_ok = false;
        uint32_t idx = len;
        if (len * 2u + 1u < cap) { buf[len * 2u] = lo; buf[len * 2u + 1u] = hi | ctrl; len++; } else ov = true;
        return idx;
    }

    HD_FAST void alu(uint64_t op, uint64_t hi, uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool imm_b = false, uint32_t lat = 5, uint8_t rd_p = 0, uint8_t wr_p = 0, uint32_t dn = 1, uint8_t cls = 0) {
        uint32_t ss[3] = {a, imm_b ? 255u : b, c};
        uint64_t lo = (uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | op;
        ins(lo, hi, ss, 3, rd_p, d, dn, lat, wr_p, false, false, false, false, cur_guard, cls);
    }
    HD_FAST void vop(uint64_t lo, uint64_t hi, uint32_t d, uint32_t dn, uint32_t s0, uint32_t s1 = 255, uint32_t s2 = 255, uint32_t s3 = 255, uint8_t rd_bar = 1u, int8_t force_wb = -1) {
        uint32_t ss[4] = {s0, s1, s2, s3};
        ins(lo, hi, ss, 4, false, d, dn, 2, false, true, rd_bar, false, false, cur_guard, 0, force_wb);
    }

    HD_FAST void s_mov(uint32_t d, uint32_t s)       { if (d != s) alu(0x7202, 0x0F00, d, 0, s); }
    HD_FAST void s_mov_imm(uint32_t d, uint32_t imm) {
        if (d == 0u && cur_guard == 7u && r0_imm_ok && r0_imm_v == imm) return;
        alu(0x7802, 0x0F00, d, 0, imm, 255, true);
        if (d == 0u && cur_guard == 7u) { r0_imm_ok = true; r0_imm_v = imm; }
    }
    HD_FAST void s_mov_cb(uint32_t d, uint32_t off)  { alu(0x7A02, 0x0F00, d, 0, (off >> 2) << 8, 255, true, 6); }
    HD_FAST void s_release_cluster() {
        ins(0x7992ull, 0x8000ull, nullptr, 0, false, 255, 0, 6, false, false, false, true, false);  // MEMBAR.ALL.CTA
        ins(0x7992ull, 0xA000ull, nullptr, 0, false, 255, 0, 6, false, false, false, false, false); // MEMBAR.ALL.GPU
        ins(0x79ABull, 0ull,      nullptr, 0, false, 255, 0, 2, false, false, false, false, false); // ERRBAR
        ins(0x75ABull, 0ull,      nullptr, 0, false, 255, 0, 8, false, false, false, false, false); // CGAERRBAR
    }
    HD_FAST void ensure_warpsync(bool cond, uint32_t j_skip) {
        if (!cond) return;
        if (is_sm90()) {
            ins(0x7948ull, 0x03800000ull, nullptr, 0, false, 255, 0, 5, false, false, false, false, true);
        } else {
            s_mov_imm(0, 0xFFFFFFFFu);
            uint32_t ss[1] = {0};
            ins(0x7348ull, 0x03800000ull, ss, 1, false, 255, 0, 1, false, false, false, false, true);
        }
        if (j_skip == 0xFFFFFFFFu) cur_div = false;
    }
    HD_FAST uint32_t pinned_pr(uint16_t v) const {
        for (uint32_t k = 0; k < 3u; ++k) if (pin_p[k] == v) return 4u + k;
        return 0u;
    }
    HD_FAST uint32_t s_bra(uint32_t p = 7u) {
        uint8_t rp = ((p & 7u) < 7u) ? uint8_t((p & 7u) + 1u) : 0u;
        uint32_t pos = ins(0x947ull, 0x03800000ull, nullptr, 0, rp, 255, 0, 1, 0, false, false, true, true, p);
        reset_sched(); return pos;
    }
    HD_FAST void patch_bra(uint32_t pos, uint32_t target) {
        if (ov || pos * 2u + 1u >= cap) return;
        int32_t di = int32_t(target) - int32_t(pos) - 1;
        if (is_sm90() && (buf[pos * 2u] & 0xFFFull) == 0x947ull) {
            buf[pos * 2u] = (buf[pos * 2u] & 0xFF03FFFFull) | (uint64_t(di & 0x3F) << 18) | (uint64_t(uint32_t(di >> 6)) << 34);
            buf[pos * 2u + 1u] = (buf[pos * 2u + 1u] & ~0x3FFFFull) | (di < 0 ? 0x3FFFFull : 0ull);
            return;
        }
        int32_t d = di * 16;
        buf[pos * 2u] = (buf[pos * 2u] & 0xFFFFFFFFull) | (uint64_t(uint32_t(d)) << 32);
        buf[pos * 2u + 1u] = (buf[pos * 2u + 1u] & ~0x3FFFFull) | (d < 0 ? 0x3FFFFull : 0ull);
    }
    HD_FAST void add_patch(uint32_t pos, uint32_t bb) { if (n_patch < 1024u) { patch_pos[n_patch] = pos; patch_bb[n_patch++] = uint16_t(bb); } else st = GPUKC_ERR_OUT_OF_SCRATCH; }

    // mode: 0=reg, 1=imm, 2=cb; cy: 0=normal, 1=carry-out(P3), 2=carry-in(P3)
    HD_FAST void s_iadd3(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, uint8_t mode = 0, uint8_t cy = 0, bool nb = false) {
        uint64_t op = (mode == 0 ? 0x7210ull : (mode == 1 ? 0x7810ull : 0x7A10ull)) | (nb ? (1ull << 63) : 0ull);
        uint64_t hi = (cy == 0) ? (0x07FFE000ull | c) : (cy == 1 ? 0x07F7E0FFull : 0x01FFE4FFull);
        alu(op, hi, d, a, mode == 2 ? ((b >> 2) << 8) : b, cy ? 255u : c, mode != 0, cy ? 6u : 5u, cy == 2 ? 4u : 0u, cy == 1 ? 4u : 0u, 1, cy ? 0 : 2);
    }
    HD_FAST void s_imad(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool cb = false) { alu(cb ? 0x7A24 : 0x7224, 0x078E0000ull | c, d, a, cb ? ((b >> 2) << 8) : b, c, cb, 6); }
    HD_FAST void s_imad_hi(uint32_t d, uint32_t a, uint32_t b, bool sgn) { alu(0x7227, sgn ? 0x078E02FFull : 0x078E00FFull, d, a, b, 255, false, 6); }
    HD_FAST void s_lop3(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint32_t lut, bool imm = false) { alu(imm ? 0x7812 : 0x7212, 0x078E0000ull | (uint64_t(lut) << 8) | c, d, a, b, c, imm, 5, 0, 0, 1, 2); }
    HD_FAST void s_shf(uint32_t d, uint32_t a, uint32_t sh, bool right = false, bool sgn = false, bool imm = true) {
        uint64_t op = imm ? 0x7819ull : 0x7219ull; uint32_t s = imm ? (sh & 31u) : sh;
        if (!right) alu(op, 0x000006FFull, d, a, s, 255, imm, 5, 0, 0, 1, 2);
        else        alu(op, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, s, a, imm, 5, 0, 0, 1, 2);
    }
    HD_FAST void s_ffma(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint8_t mode = 0, bool na = false, bool nc = false) {
        if (!reuse_off && cur_guard == 7u && !ov && last_ffma != 0xFFFFFFFFu && last_ffma + 1u == len && last_ffma * 2u + 1u < cap) {
            uint64_t plo = buf[last_ffma * 2u];
            uint32_t pop = uint32_t(plo & 0xFFFFu), pd = uint32_t((plo >> 16) & 0xFFu), pa = uint32_t((plo >> 24) & 0xFFu), pb = uint32_t((plo >> 32) & 0xFFu);
            if (a < 255u && a == pa && pd != a) buf[last_ffma * 2u + 1u] |= (1ull << 58);
            if (mode == 0 && pop == 0x7223u && b < 255u && b == pb && pd != b) buf[last_ffma * 2u + 1u] |= (1ull << 59);
        }
        uint32_t idx = len;
        uint32_t bv = (mode == 0 || mode == 3) ? b : ((mode == 1 ? b : c) >> 2) << 8;
        uint32_t cv = (mode == 2) ? b : c;
        uint64_t op = (mode == 0) ? 0x7223ull : (mode == 1 ? 0x7A23ull : (mode == 2 ? 0x7623ull : 0x7823ull));
        uint64_t hi = (((mode == 0 || mode == 3) ? ((na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull)) : 0ull)) | cv;
        alu(op, hi, d, a, bv, cv, mode != 0, 5, 0, 0, 1, 1);
        if (cur_guard == 7u && !na && !nc && mode == 0) last_ffma = idx;
    }
    HD_FAST void s_mufu(uint32_t d, uint32_t s, uint32_t sub) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7308ull, uint64_t(sub) << 10, d, 1, s, 255, 255, 255, 2u); }
    HD_FAST void s_i2f(uint32_t d, uint32_t s, bool sgn) {
        if (arch <= GPUKC_TARGET_SM80) vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7306ull, sgn ? 0x00201400ull : 0x00201000ull, d, 1, s, 255, 255, 255, 2u);
        else                           alu(0x7245, sgn ? 0x00201400ull : 0x00201000ull, d, 0, s);
    }
    HD_FAST void s_setp(uint32_t cc, uint32_t a, uint32_t b, uint32_t pd = 0, uint8_t mode = 0, bool flt = false, bool sgn = false, uint32_t ps0 = 7u, uint32_t bop = 0u) {
        if (is_sm75()) { if (a < 255u && r_ready[a] > cyc) r_ready[a]++; if (mode == 0 && b < 255u && r_ready[b] > cyc) r_ready[b]++; }
        uint64_t op = (flt ? 0x0Bull : 0x0Cull) | (mode == 0 ? 0x7200ull : (mode == 1 ? 0x7800ull : 0x7A00ull));
        uint64_t hi = (flt ? 0x00700000ull : (0x00700070ull | (sgn ? 0x200ull : 0ull))) | (uint64_t(ps0) << 23) | (uint64_t(pd) << 17) | (uint64_t(cc) << 12) | (uint64_t(bop) << 10);
        alu(op, hi, 0, a, mode == 2 ? ((b >> 2) << 8) : b, 255, mode != 0, 5, ps0 < 3u ? uint8_t(ps0 + 1u) : 0u, uint8_t(pd + 1u), 0, flt ? 0 : 2);
    }
    HD_FAST void s_sel(uint32_t d, uint32_t a, uint32_t b, uint32_t p = 0, bool inv = false, bool imm = false) {
        alu(imm ? 0x7807 : 0x7207, (uint64_t(p) << 23) | (inv ? 0x04000000ull : 0ull), d, a, b, 255, imm, 6, uint8_t(p + 1u));
    }

    HD_FAST void s_lds(uint32_t d, uint32_t a, uint32_t off = 0, uint32_t wc = 4u) {
        uint32_t dn = (wc == 6u) ? 4u : ((wc == 5u) ? 2u : 1u);
        uint64_t hi = (is_sm75() ? 0x1000ull : 0ull) | (uint64_t(wc) << 9);
        vop((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7984ull, hi, d, dn, a, 255, 255, 255, 1u, (wb_pol == 2u && !bar_vscnt) ? 3 : -1);
        if (last_wb < 4u) lds_wb_mask |= uint8_t(1u << last_wb);
    }
    HD_FAST void s_sts(uint32_t a, uint32_t v, uint32_t off = 0, uint32_t wc = 4u) {
        uint32_t swc = (wc == 1u) ? 0u : ((wc == 3u) ? 2u : wc), dn = (swc == 6u) ? 4u : ((swc == 5u) ? 2u : 1u);
        uint32_t ss[5] = {a, v, dn >= 2u ? v + 1u : 255u, dn >= 4u ? v + 2u : 255u, dn >= 4u ? v + 3u : 255u};
        uint32_t idx = ins((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | 0x7388ull, uint64_t(swc) << 9, ss, 1u + dn, false, 255, 0, 2, false, false, true, false, false, cur_guard);
        if (mem_yield && !ov && idx * 2u + 1u < cap) buf[idx * 2u + 1u] &= ~(1ull << 45);
    }
    HD_FAST void s_ldg(uint32_t d, uint32_t a, uint32_t off = 0, uint32_t wc = 4u) {
        uint32_t dn = (wc == 6u) ? 4u : ((wc == 5u) ? 2u : 1u);
        static constexpr uint64_t CH90[4] = {0x0C1E1100ull, 0x0C1E1130ull, 0x0C0E1130ull, 0x0C5E1130ull};
        uint64_t hi = (is_sm75() ? 0x001EE100ull : (is_sm90() ? CH90[ldg_cache & 3u] : 0x0C1E1100ull)) | (uint64_t(wc) << 9);
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | (is_sm75() ? 0x7381ull : (0x3Full << 32) | 0x7981ull);
        uint32_t idx = len;
        vop(lo, hi, d, dn, a, a + 1u, 255, 255, rb_split ? 2u : 1u);
        if (mem_yield && !ov && idx * 2u + 1u < cap) buf[idx * 2u + 1u] &= ~(1ull << 45);
    }
    HD_FAST void s_stg(uint32_t a, uint32_t v, uint32_t off = 0, uint32_t wc = 4u) {
        uint32_t swc = (wc == 1u) ? 0u : ((wc == 3u) ? 2u : wc), dn = (swc == 6u) ? 4u : ((swc == 5u) ? 2u : 1u);
        uint32_t ss[6] = {a, a + 1u, v, dn >= 2 ? v + 1u : 255u, dn >= 4 ? v + 2u : 255u, dn >= 4 ? v + 3u : 255u};
        uint64_t hi = (is_sm75() ? 0x0010E100ull : 0x0C10113Full) | (uint64_t(swc) << 9);
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | (is_sm75() ? 0x7386ull : 0x7986ull);
        ins(lo, hi, ss, 2u + dn, false, 255, 0, 2, false, false, true, false, false, cur_guard);
    }

    HD_STAGE void emit_sreg(uint32_t d, uint32_t sr) {
        auto s2r = [&](uint32_t r) { vop((uint64_t(d) << 16) | 0x7919ull, uint64_t(r) << 8, d, 1, 255, 255, 255, 255, false); };
        switch (sr) {
            case SR_TID_X: case SR_TID_Y: case SR_TID_Z:         s2r(0x21u + (sr - SR_TID_X)); break;
            case SR_CTAID_X: case SR_CTAID_Y: case SR_CTAID_Z:   s2r(0x25u + (sr - SR_CTAID_X)); break;
            case SR_NTID_X: case SR_NTID_Y: case SR_NTID_Z:      s_mov_cb(d, (sr - SR_NTID_X) * 4u); break;
            case SR_NCTAID_X: case SR_NCTAID_Y: case SR_NCTAID_Z: s_mov_cb(d, 0x0Cu + (sr - SR_NCTAID_X) * 4u); break;
            case SR_LANEID: s2r(0x00u); break;
            case SR_CLUSTER_CTARANK: if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } s2r(0x88u); break;
            default: s_mov_imm(d, 0); break;
        }
    }

    HD_FAST void emit_smem_addr(uint32_t d, uint32_t v) {
        if (is_sm90()) {
            vop((uint64_t(d) << 16) | 0x7919ull, 0x88ull << 8, d, 1, 255, 255, 255, 255, false); // SR_CgaCtaId
            s_shf(d, d, 24u);
            if (v) s_lop3(d, d, v, 255, 0xFCu, true);
        } else {
            if (!v) s_mov(d, 255); else s_mov_imm(d, v);
        }
    }
    HD_STAGE uint32_t load_op(const PtxIr& ir, const Opnd& o, uint32_t tmp, bool is_pred = false) {
        uint32_t r = tmp;
        if (o.kind == OK_REG) {
            if (ir.param_cb[o.id]) { s_mov_cb(tmp, pcb(ir.param_cb[o.id])); r = tmp; }
            else r = ir.preg[o.id];
        } else if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { if (!o.lo && !o.neg) return 255u; s_mov_imm(tmp, o.lo); r = tmp; }
        else if (o.kind == OK_SREG) { emit_sreg(tmp, o.id); r = tmp; }
        else if (o.kind == OK_SHARED) { uint32_t v = ir.shared[o.id].off + o.lo; if (!is_sm90() && !v) return 255u; emit_smem_addr(tmp, v); r = tmp; }
        else return 255u;
        if (o.neg) { s_lop3(tmp, r, is_pred ? 1u : 0x80000000u, 255, 0x3C, true); return tmp; }
        return r;
    }
    HD uint32_t load_op_hi(const PtxIr& ir, const Opnd& o, uint32_t tmp) {
        if (o.kind == OK_REG) {
            if (ir.param_cb[o.id]) { s_mov_cb(tmp, pcb(ir.param_cb[o.id]) + 4u); return tmp; }
            return ir.preg_hi[o.id];
        }
        if (o.kind == OK_IMM32 || o.kind == OK_IMM64) { if (!o.hi) return 255u; s_mov_imm(tmp, o.hi); return tmp; }
        return 255u;
    }
    HD_FAST void widen_to_64(uint32_t d, uint32_t dh, uint8_t ty, bool dst64) {
        if (dst64 && !PtxIr::is_64(ty)) {
            if (PtxIr::is_sgn(ty)) s_shf(dh, d, 31u, true, true);
            else s_mov_imm(dh, 0);
        }
    }

    HD uint32_t prep_gaddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        int32_t off = int32_t(m.lo);
        if (ir.param_cb[m.id]) {
            uint32_t cbo = pcb(ir.param_cb[m.id]);
            if (off >= -0x7FFFFF && off <= 0x7FFFFF) { s_mov_cb(0, cbo); s_mov_cb(1, cbo + 4u); out_off = uint32_t(off) & 0xFFFFFFu; return 0; }
            s_mov_imm(2, uint32_t(off)); s_mov_imm(3, off < 0 ? 0xFFFFFFFFu : 0u);
            s_iadd3(0, 2, cbo, 255, 2, 1); s_iadd3(1, 3, cbo + 4u, 255, 2, 2);
            out_off = 0; return 0;
        }
        uint32_t base = ir.preg[m.id];
        if (off >= -0x7FFFFF && off <= 0x7FFFFF) { out_off = uint32_t(off) & 0xFFFFFFu; return base; }
        s_mov_imm(2, uint32_t(off)); s_mov_imm(3, off < 0 ? 0xFFFFFFFFu : 0u);
        s_iadd3(0, base, 2, 255, 0, 1); s_iadd3(1, base + 1u, 3, 255, 0, 2);
        out_off = 0; return 0;
    }
    HD uint32_t prep_saddr(const PtxIr& ir, const Opnd& m, uint32_t& out_off) {
        if (m.kind == OK_SHARED) {
            uint32_t v = ir.shared[m.id].off + m.lo;
            if (is_sm90()) { emit_smem_addr(0, v); out_off = 0; return 0u; }
            out_off = v & 0xFFFFFFu; return 255u;
        }
        out_off = m.lo & 0xFFFFFFu;
        if (ir.param_cb[m.id]) { s_mov_cb(0, pcb(ir.param_cb[m.id])); return 0u; }
        return ir.preg[m.id];
    }

    HD_STAGE void emit_udiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        s_i2f(6, 5, false); s_mufu(6, 6, 4); alu(0x7820, 0x00400000ull, 6, 6, 0x4F7FFFFEu, 255, true, 5, 0, 0, 1, 1);
        vop((6ull << 32) | (6ull << 16) | 0x7305ull, 0x0020F000ull, 6, 1, 6, 255, 255, 255, 2u);
        s_imad(7, 5, 6); s_iadd3(7, 255, 7, 255, 0, 0, true); s_imad_hi(3, 6, 7, false); s_iadd3(6, 6, 3);
        s_imad_hi(6, 4, 6, false); s_imad(7, 6, 5); s_iadd3(7, 4, 7, 255, 0, 0, true);
        for (int c = 0; c < 2; ++c) {
            s_setp(6, 7, 5, 1);
            s_iadd3(3, 6, 1u, 255, 1); s_sel(6, 3, 6, 1);
            s_iadd3(3, 7, 5, 255, 0, 0, true); s_sel(7, 3, 7, 1);
        }
        s_mov(d, rem ? 7u : 6u);
    }
    HD_STAGE void emit_sdiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        if (!rem) { s_lop3(3, 4, 5, 255, 0x3C); s_setp(1, 3, 255, 2, 0, false, true); } else s_setp(1, 4, 255, 2, 0, false, true);
        s_shf(2, 4, 31, true, true); s_lop3(4, 4, 2, 255, 0x3C); s_iadd3(4, 4, 2, 255, 0, 0, true);
        s_shf(2, 5, 31, true, true); s_lop3(5, 5, 2, 255, 0x3C); s_iadd3(5, 5, 2, 255, 0, 0, true);
        emit_udiv_rem(d, 4, 5, rem);
        s_iadd3(3, 255, d, 255, 0, 0, true); s_sel(d, 3, d, 2);
    }

    HD_FAST uint32_t cb_off(const PtxIr& ir, const Opnd& o) const {
        return (o.kind == OK_REG && !o.neg) ? pcb(ir.param_cb[o.id]) : 0u;
    }

    HD_FAST static bool is_aligned_vec(const PtxIr& ir, const Inst& in, uint32_t w, bool allow_cb = false) {
        if (in.sub != w || PtxIr::ty_bytes(in.ty) != 4u) return false;
        uint16_t v0 = in.vec[0];
        if (v0 == 0xFFFFu || (!allow_cb && ir.param_cb[v0])) return false;
        uint32_t r0 = ir.preg[v0];
        if ((r0 & (w - 1u)) != 0) return false;
        for (uint32_t k = 1; k < w; ++k) {
            uint16_t vk = in.vec[k];
            if (vk == 0xFFFFu || (!allow_cb && ir.param_cb[vk]) || ir.preg[vk] != r0 + k) return false;
        }
        return true;
    }

    HD_FAST uint32_t s_uiadd3_64(uint32_t ud, uint32_t ua, uint32_t imm) {
        return ins((uint64_t(imm) << 32) | (uint64_t(ua) << 24) | (uint64_t(ud) << 16) | 0x7897ull,
                   0x0FFFE03Full, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
    }

    HD_FAST uint32_t emit_umov_imm(uint32_t ur, uint32_t imm) {
        return ins((uint64_t(imm) << 32) | (uint64_t(ur) << 16) | 0x7882ull, 0ull, nullptr, 0, 0, 255, 0, 1, 0, false, false, false, false);
    }

    HD_STAGE void load_ur_desc(const PtxIr& ir, const Opnd& o, uint32_t ur, uint32_t& last_ur) {
        if (o.kind == OK_IMM32 || o.kind == OK_IMM64) {
            emit_umov_imm(ur, o.lo);
            last_ur = emit_umov_imm(ur + 1u, o.hi);
        } else if (uint32_t cb = cb_off(ir, o))
            last_ur = ins((uint64_t(cb >> 2) << 40) | (uint64_t(ur) << 16) | 0x7AB9ull, 0xA00ull, nullptr, 0, 0, 255, 0, 1, 0, false, false, false, false);
        else {
            emit_r2ur(ur, load_op(ir, o, 0));
            last_ur = emit_r2ur(ur + 1u, load_op_hi(ir, o, 1));
        }
    }
    HD_STAGE void finish_ur_desc(uint32_t last_ur, uint32_t stall = 14u) {
        if (last_ur != 0xFFFFFFFFu && !ov && last_ur * 2u + 1u < cap)
            buf[last_ur * 2u + 1u] = (buf[last_ur * 2u + 1u] & ~(0x1Full << 41)) | (uint64_t(stall) << 41);
    }
    HD_STAGE void emit_tma_2d(const PtxIr& ir, const Inst& in, bool is_ld) {
        bool is_mc = is_ld && (in.sub == 1u);
        bool has_hint = (in.flags & 1u) != 0u;
        bool free_hi_ur = !PtxIr::bs_get(pin_live, cur_bb) || (n_pbase == 0u && ur_slots <= 11u);
        // Ping-pong across two UR banks: bank 0 = UR44..49 (rd_b=5), bank 1 = UR52..57 (rd_b=4)
        // Blocks disjoint from WGMMA pbase/slot-11 URs use dedicated pol/mc URs per bank (UR50..51/58 vs UR60..61/59)
        bool use_bank1 = free_hi_ur || ((n_pbase <= 2u) && (is_ld || ur_slots <= 11u) && !(is_mc && has_hint));
        uint32_t sl = use_bank1 ? tma_slot : 0u; if (use_bank1) tma_slot ^= 1u;
        uint32_t u_arg = sl ? 52u : 44u, u_tm = sl ? 56u : 48u, rb = sl ? 4u : 5u;
        uint32_t u_pol = free_hi_ur ? (sl ? 60u : 50u) : 50u;
        uint32_t u_mc  = free_hi_ur ? (sl ? 59u : 58u) : (has_hint ? 62u : 50u);
        uint8_t rbm = uint8_t(1u << rb);
        bool shared_ur = !free_hi_ur && (is_mc || has_hint);
        wait_rbar_mask(shared_ur ? 0x30u : rbm);
        bool is_cb_tm = (cb_off(ir, in.src[1]) != 0u);
        const Opnd* pol_op = has_hint ? &in.src[in.nsrc - 1u] : nullptr;
        bool is_cb_pol = has_hint && (cb_off(ir, *pol_op) != 0u);
        uint32_t ulb = !(wbar_live & 2u) ? 1u : (!(wbar_live & 4u) ? 2u : 3u); // Never use SB0 (reserved for UTMACMDFLUSH)
        uint32_t lu = 0xFFFFFFFFu;
        load_ur_desc(ir, in.src[1], u_tm, lu);
        if (is_cb_tm && lu != 0xFFFFFFFFu) patch_ctrl(lu, 2u, ulb, 7u, 0u, true);
        if (has_hint) {
            uint32_t lp = 0xFFFFFFFFu;
            load_ur_desc(ir, *pol_op, u_pol, lp);
            if (is_cb_pol && lp != 0xFFFFFFFFu) patch_ctrl(lp, 2u, ulb, 7u, 0u, true);
        }
        uint32_t r_smem = load_op(ir, in.src[0], 0);
        if (in.src[0].kind == OK_REG && in.src[0].lo) { s_iadd3(0, r_smem, in.src[0].lo, 255, 1); r_smem = 0; }
        emit_r2ur(u_arg, r_smem);
        uint32_t ci = 1u;
        if (is_ld) {
            uint32_t r_mbar = load_op(ir, in.src[4], 0);
            if (in.src[4].kind == OK_REG && in.src[4].lo) { s_iadd3(0, r_mbar, in.src[4].lo, 255, 1); r_mbar = 0; }
            emit_r2ur(u_arg + ci++, r_mbar);
        }
        emit_r2ur(u_arg + ci++, load_op(ir, in.src[2], 0));
        uint32_t lr2 = emit_r2ur(u_arg + ci, load_op(ir, in.src[3], 0));
        if (is_mc) { s_shf(0, load_op(ir, in.src[5], 0), 16u); lr2 = emit_r2ur(u_mc, 0u); }
        finish_ur_desc(lr2, 14u);
        uint64_t t_lo = (has_hint ? (uint64_t(u_pol) << 40) : 0ull) | (uint64_t(u_arg) << 32) | (uint64_t(u_tm) << 24) |
                        (is_ld ? (is_mc ? 0x73B4ull : 0x75B4ull) : 0x73B5ull);
        uint64_t t_hi = (is_mc ? (0x08008800ull | uint64_t(u_mc)) : 0x08008000ull) | (has_hint ? 0x1000ull : 0ull);
        uint32_t twm = ((is_cb_tm || is_cb_pol) ? (1u << ulb) : 0u) | (!is_ld ? uint32_t(lds_wb_mask) : 0u);
        if (!is_ld && lds_wb_mask && !cur_div && cur_guard == 7u) clear_wb(lds_wb_mask);
        uint32_t ti = ins(t_lo, t_hi, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
        patch_ctrl(ti, 4u, 7u, rb, twm, false);
        rbar_live |= rbm;
    }

    HD_STAGE void emit_inst(const PtxIr& ir, uint32_t ii, uint32_t next_bb, uint32_t bb_end) {
        const Inst& in = ir.inst[ii];
        uint32_t prev_p = pred_vid;
        if (PtxIr::inst_clobbers_pred(in, true)) pred_vid = 0xFFFFu;

        // Guarded non-branch instruction: native SASS predication via P1/P2 when safe, else short skip branch
        uint32_t j_skip = 0xFFFFFFFFu;
        cur_guard = 7u;
        if (in.pred_vid != 0xFFFFu && in.op != OP_BRA && in.op != OP_RET) {
            uint32_t ppr = pinned_pr(in.pred_vid);
            if (PtxIr::sass_can_native_pred(in) && !(in.op == OP_BAR && cur_div)) {
                uint32_t pr = ppr;
                if (!pr && in.pred_vid == prev_p) {
                    cur_guard = (in.pred_inv ? 8u : 0u);
                } else {
                    if (!pr) {
                        if (p1_vid == in.pred_vid) { pr = 1u; p_lru = 1u; }
                        else if (p2_vid == in.pred_vid) { pr = 2u; p_lru = 0u; }
                        else {
                            pr = p_lru ? 2u : 1u;
                            s_setp(5, ir.preg[in.pred_vid], 255, pr);
                            if (pr == 1u) { p1_vid = in.pred_vid; p_lru = 1u; }
                            else          { p2_vid = in.pred_vid; p_lru = 0u; }
                        }
                    }
                    cur_guard = (in.pred_inv ? 8u : 0u) | pr;
                }
            } else {
                if (!ppr && in.pred_vid != prev_p) s_setp(5, ir.preg[in.pred_vid], 255, 0);
                j_skip = s_bra((in.pred_inv ? 0u : 8u) | ppr);
                p1_vid = p2_vid = 0xFFFFu;
                cur_div = true;
            }
        }

        uint32_t d = (in.dst.kind == OK_REG) ? ir.preg[in.dst.id] : 255u;
        uint32_t dh = (in.dst.kind == OK_REG) ? ir.preg_hi[in.dst.id] : 255u;
        bool dst64 = (in.dst.kind == OK_REG && PtxIr::is_64(ir.vty[in.dst.id]));
        bool b64 = PtxIr::is_64(in.ty), flt = PtxIr::is_f(in.ty), sgn = PtxIr::is_sgn(in.ty);

        switch (in.op) {
            case OP_MOV: {
                if (b64) { s_mov(d, load_op(ir, in.src[0], 0)); s_mov(dh, load_op_hi(ir, in.src[0], 1)); }
                else if (in.src[0].kind == OK_SREG) emit_sreg(d, in.src[0].id);
                else if (in.src[0].kind == OK_IMM32 || in.src[0].kind == OK_IMM64) {
                    uint32_t imm = (in.dst.kind == OK_REG && in.dst.id < ir.nvreg && PtxIr::bs_get(par_sh, in.dst.id)) ? (in.src[0].lo << 31) : in.src[0].lo;
                    if (!imm) s_mov(d, 255); else s_mov_imm(d, imm);
                }
                else if (in.src[0].kind == OK_SHARED) emit_smem_addr(d, ir.shared[in.src[0].id].off + in.src[0].lo);
                else s_mov(d, load_op(ir, in.src[0], 0, in.ty == T_PRED));
                break;
            }
            case OP_CVTA_GLOBAL:
                s_mov(d, load_op(ir, in.src[0], 0)); s_mov(dh, load_op_hi(ir, in.src[0], 1)); break;
            case OP_CVTA_SHARED:
                s_mov(d, load_op(ir, in.src[0], 0)); if (b64) s_mov_imm(dh, 0); break;
            case OP_LD_PARAM: {
                if (in.dst.kind == OK_REG && ir.param_cb[in.dst.id]) break;
                uint32_t off = (is_sm90() ? 0x210u : 0x160u) + ir.params[in.src[0].id].offset + in.src[0].lo, tb = PtxIr::ty_bytes(in.ty);
                if (tb < 4u) {
                    if (tb == 2u && (off & 3u) == 3u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    s_mov_cb(d, off & ~3u);
                    uint32_t sh = (off & 3u) * 8u;
                    if (sgn) {
                        uint32_t lsh = (4u - tb) * 8u - sh;
                        if (lsh) s_shf(d, d, lsh);
                        s_shf(d, d, (4u - tb) * 8u, true, true);
                    } else {
                        if (sh) s_shf(d, d, sh, true, false);
                        s_lop3(d, d, tb == 1u ? 0xFFu : 0xFFFFu, 255, 0xC0, true);
                    }
                    widen_to_64(d, dh, in.ty, dst64);
                } else {
                    s_mov_cb(d, off);
                    if (b64) s_mov_cb(dh, off + 4u); else widen_to_64(d, dh, in.ty, dst64);
                }
                break;
            }
            case OP_LD_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) { s_ldg(d, ba, off, PtxIr::mem_wc(in.ty)); widen_to_64(d, dh, in.ty, dst64); }
                else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    if (is_aligned_vec(ir, in, in.sub, true)) {
                        uint32_t r0 = ir.preg[in.vec[0]];
                        if ((ba >= r0 && ba < r0 + in.sub) || (ba + 1u >= r0 && ba + 1u < r0 + in.sub)) { s_mov(0, ba); s_mov(1, ba + 1u); ba = 0; }
                        s_ldg(r0, ba, off, in.sub == 4u ? 6u : 5u);
                    } else {
                        for (uint32_t k = 0; k < in.sub; ++k)
                            if (in.vec[k] != 0xFFFFu && (ir.preg[in.vec[k]] == ba || ir.preg[in.vec[k]] == ba + 1u)) { s_mov(0, ba); s_mov(1, ba + 1u); ba = 0; break; }
                        for (uint32_t k = 0; k < in.sub; ++k)
                            if (in.vec[k] != 0xFFFFu) s_ldg(ir.preg[in.vec[k]], ba, off + k * 4u, 4u);
                    }
                }
                break;
            }
            case OP_ST_GLOBAL: {
                uint32_t off = 0, ba = prep_gaddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) {
                        if (in.src[1].kind == OK_REG && !in.src[1].neg && !ir.param_cb[in.src[1].id])
                            s_stg(ba, ir.preg[in.src[1].id], off, 5u);
                        else { s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7)); s_stg(ba, 6, off, 5u); }
                    } else s_stg(ba, load_op(ir, in.src[1], 2), off, PtxIr::mem_wc(in.ty));
                } else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    if (is_aligned_vec(ir, in, in.sub)) {
                        s_stg(ba, ir.preg[in.vec[0]], off, in.sub == 4u ? 6u : 5u);
                    } else {
                        for (uint32_t k = 0; k < in.sub; ++k) {
                            uint16_t vk = in.vec[k];
                            uint32_t sv = ir.param_cb[vk] ? (s_mov_cb(2, pcb(ir.param_cb[vk])), 2u) : uint32_t(ir.preg[vk]);
                            s_stg(ba, sv, off + k * 4u, 4u);
                        }
                    }
                }
                break;
            }
            case OP_LD_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) { s_lds(d, sa, off, PtxIr::mem_wc(in.ty)); widen_to_64(d, dh, in.ty, dst64); }
                else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    if (in.sub == 4u && (off & 15u) == 0 && is_aligned_vec(ir, in, 4u, true)) {
                        s_lds(ir.preg[in.vec[0]], sa, off, 6u);
                    } else {
                        for (uint32_t k = 0; k < in.sub; ++k)
                            if (in.vec[k] != 0xFFFFu && ir.preg[in.vec[k]] == sa) { s_mov(1, sa); sa = 1; break; }
                        for (uint32_t k = 0; k < in.sub; ++k) if (in.vec[k] != 0xFFFFu) s_lds(ir.preg[in.vec[k]], sa, off + k * 4u, 4u);
                    }
                }
                break;
            }
            case OP_ST_SHARED: {
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                if (in.sub == 1) {
                    if (b64) {
                        if (in.src[1].kind == OK_REG && !in.src[1].neg && !ir.param_cb[in.src[1].id])
                            s_sts(sa, ir.preg[in.src[1].id], off, 5u);
                        else { s_mov(4, load_op(ir, in.src[1], 4)); s_mov(5, load_op_hi(ir, in.src[1], 5)); s_sts(sa, 4, off, 5u); }
                    } else s_sts(sa, load_op(ir, in.src[1], 1), off, PtxIr::mem_wc(in.ty));
                } else {
                    if (PtxIr::ty_bytes(in.ty) != 4u) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    if ((off & (in.sub * 4u - 1u)) == 0 && is_aligned_vec(ir, in, in.sub)) {
                        s_sts(sa, ir.preg[in.vec[0]], off, in.sub == 4u ? 6u : 5u);
                    } else {
                        for (uint32_t k = 0; k < in.sub; ++k) {
                            uint16_t vk = in.vec[k];
                            uint32_t sv = ir.param_cb[vk] ? (s_mov_cb(1, pcb(ir.param_cb[vk])), 1u) : uint32_t(ir.preg[vk]);
                            s_sts(sa, sv, off + k * 4u, 4u);
                        }
                    }
                }
                break;
            }
            case OP_ATOM_GLOBAL: case OP_ATOM_SHARED: {
                bool is_g = (in.op == OP_ATOM_GLOBAL);
                if (flt || (b64 && (!is_g || in.sub == AT_CAS))) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t off = 0, ba = is_g ? prep_gaddr(ir, in.src[0], off) : prep_saddr(ir, in.src[0], off);
                if (off) {
                    if (is_g) { s_mov_imm(2, off); s_iadd3(0, ba, 2, 255, 0, 1); s_iadd3(1, ba + 1u, 255, 255, 0, 2); ba = 0; }
                    else      { if (ba == 255u) s_mov_imm(6, off); else s_iadd3(6, ba, off, 255, 1); ba = 6; }
                }
                uint32_t dst_r = (d < 255u) ? d : 3u;
                if (in.sub == AT_CAS) {
                    uint32_t vc = load_op(ir, in.src[1], is_g ? 6u : 4u), vn = load_op(ir, in.src[2], is_g ? 7u : 5u);
                    if (is_g) { uint32_t ss[4] = {ba, ba + 1u, vc, vn}; ins((uint64_t(vc) << 32) | (uint64_t(ba) << 24) | (uint64_t(dst_r) << 16) | 0x73A9ull, 0x001F4100ull | vn, ss, 4, false, dst_r, 1u, 2, false, true, true, false, false); }
                    else      { uint32_t ss[3] = {ba, vc, vn}; ins((uint64_t(vc) << 32) | (uint64_t(ba) << 24) | (uint64_t(dst_r) << 16) | 0x738Dull, vn, ss, 3, false, dst_r, 1u, 2, false, true, true, false, false); }
                } else {
                    static constexpr uint8_t IDX_U[8] = {0, 1, 2, 3, 6, 7, 8, 8}, IDX_S[8] = {0, 1, 2, 3, 4, 5, 8, 8};
                    static constexpr uint64_t HI_S[9] = {0x000000FFull,0x028000FFull,0x030000FFull,0x038000FFull,0x008002FFull,0x010002FFull,0x008000FFull,0x010000FFull,0x040000FFull};
                    static constexpr uint64_t HI_G[9] = {0x001F41FFull,0x029F41FFull,0x031F41FFull,0x039F41FFull,0x009F43FFull,0x011F43FFull,0x009F41FFull,0x011F41FFull,0x041F41FFull};
                    uint32_t idx = (sgn ? IDX_S : IDX_U)[in.sub & 7u];
                    uint32_t vr = b64 ? (s_mov(6, load_op(ir, in.src[1], 6)), s_mov(7, load_op_hi(ir, in.src[1], 7)), 6u) : load_op(ir, in.src[1], 7);
                    if (is_g) vop((uint64_t(vr) << 32) | (uint64_t(ba) << 24) | (uint64_t(dst_r) << 16) | 0x73A8ull, HI_G[idx] | (b64 ? 0x400ull : 0ull), dst_r, b64 ? 2u : 1u, ba, ba + 1u, vr, b64 ? vr + 1u : 255u);
                    else      vop((uint64_t(vr) << 32) | (uint64_t(ba) << 24) | (uint64_t(dst_r) << 16) | 0x738Cull, HI_S[idx], dst_r, 1u, ba, vr);
                }
                break;
            }
            case OP_ADD: case OP_SUB: {
                bool is_sub = (in.op == OP_SUB);
                if (b64) {
                    if (flt) {
                        s_mov(4, load_op(ir, in.src[0], 4)); s_mov(5, load_op_hi(ir, in.src[0], 5));
                        s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7));
                        uint32_t ss[4] = {4, 5, 6, 7};
                        ins((4ull << 24) | (uint64_t(d) << 16) | 0x7229ull, (is_sub ? 0x800ull : 0ull) | 6ull, ss, 4, false, d, 2, 12, false, true, true, false, false, cur_guard);
                    } else if (uint32_t cb1 = cb_off(ir, in.src[1])) {
                        uint32_t al = load_op(ir, in.src[0], 0), ah = load_op_hi(ir, in.src[0], 1);
                        s_iadd3(d, al, cb1, 255, 2, 1, is_sub); s_iadd3(dh, ah, cb1 + 4u, 255, 2, 2, is_sub);
                    } else if (!is_sub && cb_off(ir, in.src[0])) {
                        uint32_t cb0 = cb_off(ir, in.src[0]);
                        uint32_t bl = load_op(ir, in.src[1], 0), bh = load_op_hi(ir, in.src[1], 1);
                        s_iadd3(d, bl, cb0, 255, 2, 1); s_iadd3(dh, bh, cb0 + 4u, 255, 2, 2);
                    } else if ((in.src[1].kind == OK_IMM32 || in.src[1].kind == OK_IMM64) && !in.src[1].neg) {
                        uint64_t iv = (uint64_t(in.src[1].hi) << 32) | in.src[1].lo;
                        if (is_sub) iv = 0ull - iv;
                        s_iadd3(d, load_op(ir, in.src[0], 0), uint32_t(iv), 255, 1, 1);
                        s_iadd3(dh, load_op_hi(ir, in.src[0], 0), uint32_t(iv >> 32), 255, 1, 2);
                    } else {
                        uint32_t al = load_op(ir, in.src[0], 0), bl = load_op(ir, in.src[1], 1);
                        s_iadd3(d, al, bl, 255, 0, 1, is_sub);
                        uint32_t ah = load_op_hi(ir, in.src[0], 0), bh = load_op_hi(ir, in.src[1], 1);
                        s_iadd3(dh, ah, bh, 255, 0, 2, is_sub);
                    }
                } else if (flt) {
                    uint32_t cb1 = cb_off(ir, in.src[1]), cb0 = !is_sub ? cb_off(ir, in.src[0]) : 0u;
                    if (in.src[1].kind == OK_IMM32 && !in.src[1].neg)
                        alu(0x7421, 0ull, d, load_op(ir, in.src[0], 0), is_sub ? (in.src[1].lo ^ 0x80000000u) : in.src[1].lo, 255, true, 5, 0, 0, 1, 1);
                    else if (cb1) alu(0x7621ull | (is_sub ? (1ull << 63) : 0ull), 0ull, d, load_op(ir, in.src[0], 0), (cb1 >> 2) << 8, 255, true, 5, 0, 0, 1, 1);
                    else if (cb0) alu(0x7621ull, 0ull, d, load_op(ir, in.src[1], 1), (cb0 >> 2) << 8, 255, true, 5, 0, 0, 1, 1);
                    else { uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1); alu(0x7221ull | (is_sub ? (1ull << 63) : 0ull), 0ull, d, a, b, 255, false, 5, 0, 0, 1, 1); }
                } else if (in.src[1].kind == OK_IMM32 && !in.src[1].neg) {
                    s_iadd3(d, load_op(ir, in.src[0], 0), !is_sub ? in.src[1].lo : (0u - in.src[1].lo), 255, 1);
                } else if (uint32_t cb1 = cb_off(ir, in.src[1])) {
                    s_iadd3(d, load_op(ir, in.src[0], 0), cb1, 255, 2, 0, is_sub);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1);
                    s_iadd3(d, a, b, 255, 0, 0, is_sub);
                }
                break;
            }
            case OP_MUL: {
                if (in.sub == MUL_WIDE) {
                    int32_t sh = PtxIr::pow2_shift(in.src[1], sgn);
                    uint32_t a = load_op(ir, in.src[0], 0);
                    if (sh > 0) {
                        if (d == a) { s_shf(dh, a, 32 - sh, true, sgn); s_shf(d, a, sh); }
                        else        { s_shf(d, a, sh); s_shf(dh, a, 32 - sh, true, sgn); }
                    } else {
                        uint32_t b = load_op(ir, in.src[1], 1);
                        if (dh != a && dh != b) { s_imad_hi(dh, a, b, sgn); s_imad(d, a, b); }
                        else                    { s_imad(2, a, b); s_imad_hi(dh, a, b, sgn); s_mov(d, 2); }
                    }
                } else if (b64 && flt) {
                    s_mov(4, load_op(ir, in.src[0], 4)); s_mov(5, load_op_hi(ir, in.src[0], 5));
                    s_mov(6, load_op(ir, in.src[1], 6)); s_mov(7, load_op_hi(ir, in.src[1], 7));
                    uint32_t ss[4] = {4, 5, 6, 7};
                    ins((6ull << 32) | (4ull << 24) | (uint64_t(d) << 16) | 0x7228ull, 0ull, ss, 4, false, d, 2, 12, false, true, true, false, false, cur_guard);
                } else if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    s_imad(3, al, bl); s_imad_hi(2, al, bl, false);
                    s_imad(2, al, bh, 2); s_imad(dh, ah, bl, 2); s_mov(d, 3);
                } else if (flt) {
                    if (in.src[1].kind == OK_IMM32 && !in.src[1].neg) alu(0x7820, 0x00400000ull, d, load_op(ir, in.src[0], 0), in.src[1].lo, 255, true, 5, 0, 0, 1, 1);
                    else if (uint32_t cb1 = cb_off(ir, in.src[1])) alu(0x7A20, 0x00400000ull, d, load_op(ir, in.src[0], 0), (cb1 >> 2) << 8, 255, true, 5, 0, 0, 1, 1);
                    else if (uint32_t cb0 = cb_off(ir, in.src[0])) alu(0x7A20, 0x00400000ull, d, load_op(ir, in.src[1], 1), (cb0 >> 2) << 8, 255, true, 5, 0, 0, 1, 1);
                    else { uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1); alu(0x7220, 0x00400000ull, d, a, b, 255, false, 5, 0, 0, 1, 1); }
                } else if (in.sub == MUL_HI) {
                    uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1);
                    s_imad_hi(d, a, b, sgn);
                } else {
                    int32_t sh = PtxIr::pow2_shift(in.src[1], false);
                    if (sh > 0) s_shf(d, load_op(ir, in.src[0], 0), uint32_t(sh));
                    else if (uint32_t cb1 = cb_off(ir, in.src[1])) s_imad(d, load_op(ir, in.src[0], 0), cb1, 255, true);
                    else if (uint32_t cb0 = cb_off(ir, in.src[0])) s_imad(d, load_op(ir, in.src[1], 1), cb0, 255, true);
                    else { uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1); s_imad(d, a, b); }
                }
                break;
            }
            case OP_MAD: case OP_FMA: {
                if (flt) {
                    if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    bool na = (in.src[0].neg != in.src[1].neg), nc = (in.src[2].neg != 0);
                    uint32_t cb1 = cb_off(ir, in.src[1]), cb0 = cb_off(ir, in.src[0]), cb2 = cb_off(ir, in.src[2]);
                    if (!na && !nc && cb1) { uint32_t a = load_op(ir, in.src[0], 0), c = load_op(ir, in.src[2], 2); s_ffma(d, a, cb1, c, 1); }
                    else if (!na && !nc && cb0) { uint32_t b = load_op(ir, in.src[1], 1), c = load_op(ir, in.src[2], 2); s_ffma(d, b, cb0, c, 1); }
                    else if (!na && !nc && cb2) { uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1); s_ffma(d, a, b, cb2, 2); }
                    else if (in.src[1].kind == OK_IMM32 && !in.src[1].neg && !in.src[0].neg && !in.src[2].neg) {
                        uint32_t a = load_op(ir, in.src[0], 0), c = load_op(ir, in.src[2], 2);
                        s_ffma(d, a, in.src[1].lo, c, 3);
                    } else {
                        Opnd o0 = in.src[0], o1 = in.src[1], o2 = in.src[2];
                        o0.neg = o1.neg = o2.neg = 0;
                        uint32_t a = load_op(ir, o0, 0), b = load_op(ir, o1, 1), c = load_op(ir, o2, 2);
                        s_ffma(d, a, b, c, 0, na, nc);
                    }
                } else if (in.sub == MUL_WIDE) {
                    uint32_t cb2 = cb_off(ir, in.src[2]);
                    if (cb2) {
                        uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], a == 0u ? 1u : 0u);
                        alu(0x7625, (sgn ? 0x078E0200ull : 0x078E0000ull) | b, d, a, (cb2 >> 2) << 8, b, true, 6, 0, 0, 2);
                    } else {
                        uint32_t a = load_op(ir, in.src[0], 4);
                        int32_t sh = PtxIr::pow2_shift(in.src[1], sgn);
                        if (sh > 0) { s_shf(3, a, uint32_t(sh)); s_shf(2, a, uint32_t(32 - sh), true, sgn); }
                        else { uint32_t b = load_op(ir, in.src[1], 5); s_imad(3, a, b); s_imad_hi(2, a, b, sgn); }
                        uint32_t cl = load_op(ir, in.src[2], 6), ch = load_op_hi(ir, in.src[2], 7);
                        s_iadd3(d, 3, cl, 255, 0, 1); s_iadd3(dh, 2, ch, 255, 0, 2);
                    }
                } else if (b64) {
                    st = GPUKC_ERR_UNSUPPORTED_OP;
                } else if (uint32_t cb1 = cb_off(ir, in.src[1])) {
                    uint32_t a = load_op(ir, in.src[0], 0), c = load_op(ir, in.src[2], 2); s_imad(d, a, cb1, c, true);
                } else if (uint32_t cb0 = cb_off(ir, in.src[0])) {
                    uint32_t b = load_op(ir, in.src[1], 1), c = load_op(ir, in.src[2], 2); s_imad(d, b, cb0, c, true);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1), c = load_op(ir, in.src[2], 2);
                    s_imad(d, a, b, c);
                }
                break;
            }
            case OP_DIV: case OP_REM: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 4), b = load_op(ir, in.src[1], 5);
                if (flt) {
                    s_mufu(6, b, 4);
                    if (!(in.flags & 16u)) {
                        s_mov_imm(3, 0x3F800000u);
                        s_ffma(7, b, 6, 3, 0, true); // 1 - b*r
                        s_ffma(3, 6, 7, 6);          // r' = r + r*(1-b*r)
                        s_setp(2, 3, 3, 1, 0, true); // P1 = !isnan(r')
                        s_sel(6, 3, 6, 1);
                    }
                    alu(0x7220, 0x00400000ull, d, a, 6, 255, false, 5, 0, 0, 1, 1);
                } else if (sgn) emit_sdiv_rem(d, a, b, in.op == OP_REM);
                else            emit_udiv_rem(d, a, b, in.op == OP_REM);
                break;
            }
            case OP_AND: case OP_OR: case OP_XOR: {
                uint32_t lut = (in.op == OP_AND) ? 0xC0u : (in.op == OP_OR ? 0xFCu : 0x3Cu);
                bool ip = (in.ty == T_PRED);
                if (b64) {
                    uint32_t al = load_op(ir, in.src[0], 0), bl = load_op(ir, in.src[1], 1);
                    s_lop3(d, al, bl, 255, lut);
                    uint32_t ah = load_op_hi(ir, in.src[0], 0), bh = load_op_hi(ir, in.src[1], 1);
                    s_lop3(dh, ah, bh, 255, lut);
                } else if (!ip && in.src[1].kind == OK_IMM32 && !in.src[1].neg) {
                    uint32_t imm = (in.op == OP_XOR && in.dst.kind == OK_REG && in.dst.id < ir.nvreg && PtxIr::bs_get(par_sh, in.dst.id)) ? 0x80000000u : in.src[1].lo;
                    s_lop3(d, load_op(ir, in.src[0], 0), imm, 255, lut, true);
                } else {
                    uint32_t a = load_op(ir, in.src[0], 0, ip), b = load_op(ir, in.src[1], 1, ip);
                    s_lop3(d, a, b, 255, lut);
                }
                break;
            }
            case OP_NOT: {
                uint32_t a = load_op(ir, in.src[0], 0, in.ty == T_PRED);
                if (in.ty == T_PRED) s_lop3(d, a, 1u, 255, 0x3C, true);
                else { s_lop3(d, a, 255, 255, 0x0F); if (b64) s_lop3(dh, load_op_hi(ir, in.src[0], 1), 255, 255, 0x0F); }
                break;
            }
            case OP_SHL: case OP_SHR: {
                if (b64) {
                    if (in.src[1].kind != OK_IMM32 && in.src[1].kind != OK_IMM64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t sh = in.src[1].lo & 63u;
                    if (in.op == OP_SHL) {
                        if (sh >= 32) { s_shf(dh, al, sh - 32); s_mov_imm(d, 0); }
                        else if (sh == 0) { s_mov(d, al); s_mov(dh, ah); }
                        else { s_shf(3, al, 32 - sh, true, false); s_shf(2, ah, sh); s_lop3(dh, 3, 2, 255, 0xFC); s_shf(d, al, sh); }
                    } else {
                        if (sh >= 32) { s_shf(d, ah, sh - 32, true, sgn); if (sgn) s_shf(dh, ah, 31, true, true); else s_mov_imm(dh, 0); }
                        else if (sh == 0) { s_mov(d, al); s_mov(dh, ah); }
                        else { s_shf(3, ah, 32 - sh); s_shf(2, al, sh, true, false); s_lop3(d, 3, 2, 255, 0xFC); s_shf(dh, ah, sh, true, sgn); }
                    }
                } else {
                    uint32_t a = load_op(ir, in.src[0], 0);
                    if (in.src[1].kind == OK_IMM32) {
                        uint32_t sh = in.src[1].lo;
                        if (sh >= 32u) { if (in.op == OP_SHR && sgn) s_shf(d, a, 31u, true, true); else s_mov_imm(d, 0); }
                        else s_shf(d, a, sh, in.op == OP_SHR, sgn);
                    } else {
                        uint32_t b = load_op(ir, in.src[1], 6);
                        s_shf(7, a, b, in.op == OP_SHR, sgn, false);
                        s_setp(1, b, 32u, 0, 1);
                        if (in.op == OP_SHR && sgn) { s_shf(2, a, 31u, true, true); s_sel(d, 7, 2, 0); }
                        else s_sel(d, 7, 255, 0);
                    }
                }
                break;
            }
            case OP_MIN: case OP_MAX: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1);
                uint64_t hi = (in.op == OP_MAX) ? 0x07800000ull : 0x03800000ull;
                if (flt) alu(0x7209, hi, d, a, b, 255, false, 5, 0, 0, 1, 1);
                else     alu(0x7217, hi | (sgn ? 0x200ull : 0ull), d, a, b);
                break;
            }
            case OP_ABS: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 0);
                if (flt) alu(0x7221ull | (1ull << 63), 0x200ull, d, a, 255, 255, false, 5, 0, 0, 1, 1);
                else { s_iadd3(1, 255, a, 255, 0, 0, true); alu(0x7217, 0x07800200ull, d, a, 1); }
                break;
            }
            case OP_NEG: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 0);
                if (flt) s_lop3(d, a, 0x80000000u, 255, 0x3C, true);
                else s_iadd3(d, 255, a, 255, 0, 0, true);
                break;
            }
            case OP_RCP:   if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } s_mufu(d, load_op(ir, in.src[0], 0), 4); break;
            case OP_SQRT:  if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } s_mufu(d, load_op(ir, in.src[0], 0), 8); break;
            case OP_RSQRT: if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } s_mufu(d, load_op(ir, in.src[0], 0), 5); break;
            case OP_EX2:   if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } s_mufu(d, load_op(ir, in.src[0], 0), 2); break;
            case OP_LG2:   if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } s_mufu(d, load_op(ir, in.src[0], 0), 3); break;
            case OP_SIN: case OP_COS: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                alu(0x7820, 0x00400000ull, 1, load_op(ir, in.src[0], 0), 0x3E22F983u, 255, true, 5, 0, 0, 1, 1);
                s_mufu(d, 1, in.op == OP_SIN ? 1u : 0u); break;
            }
            case OP_POPC: if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } { uint32_t s = load_op(ir, in.src[0], 0); vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7309ull, 0ull, d, 1, s, 255, 255, 255, 2u); break; }
            case OP_BREV: if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } { uint32_t s = load_op(ir, in.src[0], 0); vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7301ull, 0ull, d, 1, s, 255, 255, 255, 2u); break; }
            case OP_CLZ:  if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; } { uint32_t s = load_op(ir, in.src[0], 0); vop((uint64_t(s) << 32) | (1ull << 16) | 0x7300ull, 0x000E0000ull, 1, 1, s, 255, 255, 255, 2u); s_mov_imm(0, 31u); s_iadd3(d, 0, 1, 255, 0, 0, true); break; }
            case OP_BFE: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t v = load_op(ir, in.src[0], 4);
                s_lop3(6, load_op(ir, in.src[1], 6), 0xFFu, 255, 0xC0, true);
                s_lop3(3, load_op(ir, in.src[2], 3), 0xFFu, 255, 0xC0, true);
                s_shf(5, v, 6, true, sgn, false); s_setp(1, 6, 32u, 0, 1);
                if (sgn) { s_shf(2, v, 31u, true, true); s_sel(5, 5, 2, 0); } else s_sel(5, 5, 255, 0);
                s_mov_imm(7, 32u); s_iadd3(2, 7, 3, 255, 0, 0, true);
                s_shf(7, 5, 2, false, false, false); s_shf(7, 7, 2, true, sgn, false);
                s_setp(1, 3, 32u, 0, 1); s_sel(7, 7, 5, 0);
                s_setp(2, 3, 0u, 0, 1); s_sel(d, 255, 7, 0);
                break;
            }
            case OP_BFI: {
                if (b64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                s_lop3(6, load_op(ir, in.src[2], 6), 0xFFu, 255, 0xC0, true);
                s_lop3(3, load_op(ir, in.src[3], 3), 0xFFu, 255, 0xC0, true);
                s_mov_imm(7, 1u); s_shf(7, 7, 3, false, false, false); s_iadd3(7, 7, 0xFFFFFFFFu, 255, 1);
                s_setp(6, 3, 32u, 0, 1); s_mov_imm(2, 0xFFFFFFFFu); s_sel(7, 2, 7, 0);
                s_shf(7, 7, 6, false, false, false); s_setp(1, 6, 32u, 0, 1); s_sel(7, 7, 255, 0);
                s_shf(2, load_op(ir, in.src[0], 2), 6, false, false, false); s_lop3(d, 7, 2, load_op(ir, in.src[1], 3), 0xCA); break;
            }
            case OP_CVT: {
                if (in.sub == 1u) {
                    if (is_sm75()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1);
                    alu(0x723Eull, 0x10FFull, d, a, b);
                    break;
                }
                uint8_t dt = in.ty, st_t = in.src_ty;
                if (dt == T_F64 || st_t == T_F64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 0);
                uint32_t sb = PtxIr::ty_bytes(st_t), db = PtxIr::ty_bytes(dt);
                if (!PtxIr::is_f(st_t) && sb < 4u) {
                    if (PtxIr::is_sgn(st_t)) { uint32_t sh = (4u - sb) * 8u; s_shf(0, a, sh); s_shf(0, 0, sh, true, true); }
                    else s_lop3(0, a, sb == 1u ? 0xFFu : 0xFFFFu, 255, 0xC0, true);
                    a = 0;
                }
                if (dt == T_F32 && st_t == T_F32) {
                    if (in.flags & 8u) {
                        static constexpr uint8_t RM[4] = {0, 3, 1, 2};
                        vop((uint64_t(a) << 32) | (uint64_t(d) << 16) | 0x7307ull, 0x00201000ull | (uint64_t(RM[(in.flags >> 1) & 3u]) << 14), d, 1, a, 255, 255, 255, 2u);
                    } else s_mov(d, a);
                } else if (dt == T_F32 && !PtxIr::is_f(st_t)) {
                    s_i2f(d, a, PtxIr::is_sgn(st_t));
                } else if (!PtxIr::is_f(dt) && st_t == T_F32) {
                    vop((uint64_t(a) << 32) | (uint64_t(d) << 16) | 0x7305ull, PtxIr::is_sgn(dt) ? 0x0020F100ull : 0x0020F000ull, d, 1, a, 255, 255, 255, 2u);
                } else if (PtxIr::is_64(dt) && !PtxIr::is_64(st_t)) {
                    s_mov(d, a);
                    if (PtxIr::is_sgn(st_t)) s_shf(dh, a, 31, true, true); else s_mov_imm(dh, 0);
                } else if (!PtxIr::is_64(dt) && PtxIr::is_64(st_t)) {
                    s_mov(d, a);
                } else if (PtxIr::is_64(dt) && PtxIr::is_64(st_t)) {
                    s_mov(d, a); s_mov(dh, load_op_hi(ir, in.src[0], 1));
                } else {
                    s_mov(d, a);
                }
                if (!PtxIr::is_f(dt) && db < 4u) s_lop3(d, d, db == 1u ? 0xFFu : 0xFFFFu, 255, 0xC0, true);
                if (in.flags & 1u) { alu(0x7209, 0x07800000ull, d, d, 255, 255, false, 5, 0, 0, 1, 1); s_mov_imm(0, 0x3F800000u); alu(0x7209, 0x03800000ull, d, d, 0, 255, false, 5, 0, 0, 1, 1); }
                break;
            }
            case OP_SETP: {
                if (b64 && flt) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                bool comb_p0 = (in.src_ty && in.nsrc >= 3 && in.src[2].kind == OK_REG && in.src[2].id == prev_p && !in.src[2].neg && !b64);
                uint32_t ps0 = comb_p0 ? 0u : 7u, bop = comb_p0 ? uint32_t(in.src_ty - 1u) : 0u;
                if (b64 && !flt) {
                    uint32_t al = load_op(ir, in.src[0], 4), ah = load_op_hi(ir, in.src[0], 5);
                    uint32_t bl = load_op(ir, in.src[1], 6), bh = load_op_hi(ir, in.src[1], 7);
                    if (in.sub == CMP_EQ || in.sub == CMP_NE) {
                        s_lop3(3, al, bl, 255, 0x3C); s_lop3(2, ah, bh, 255, 0x3C); s_lop3(3, 3, 2, 255, 0xFC);
                        s_setp(in.sub == CMP_EQ ? 2u : 5u, 3, 255);
                    } else {
                        s_setp(2, ah, bh, 1);
                        uint32_t ic = (in.sub == CMP_LT) ? 1u : (in.sub == CMP_LE ? 3u : (in.sub == CMP_GT ? 4u : 6u));
                        s_setp(ic, al, bl); s_sel(3, 255, 1u, 0, true, true);
                        s_setp(in.sub <= CMP_LE ? 1u : 4u, ah, bh, 0, 0, false, sgn); s_sel(2, 255, 1u, 0, true, true);
                        s_sel(3, 3, 2, 1); s_setp(5, 3, 255);
                    }
                } else if (flt) {
                    static constexpr uint8_t FC[14] = {2,5,1,3,4,6, 10,13,9,11,12,14, 7,8};
                    uint32_t cc = FC[in.sub < 14 ? in.sub : 0], a = load_op(ir, in.src[0], 0);
                    if (in.src[1].kind == OK_IMM32 && !in.src[1].neg) s_setp(cc, a, in.src[1].lo, 0, 1, true, false, ps0, bop);
                    else s_setp(cc, a, load_op(ir, in.src[1], 1), 0, 0, true, false, ps0, bop);
                } else {
                    static constexpr uint8_t IC[6] = {2,5,1,3,4,6}, IC_REV[6] = {2,5,4,6,1,3};
                    uint32_t sub_i = in.sub < 6 ? in.sub : 0;
                    uint32_t cb0 = cb_off(ir, in.src[0]), cb1 = cb_off(ir, in.src[1]);
                    if (!cb1 && cb0 && (in.src[1].kind == OK_REG || (in.src[1].kind == OK_IMM32 && !in.src[1].neg && in.src[1].lo == 0u))) {
                        s_setp(IC_REV[sub_i], load_op(ir, in.src[1], 0), cb0, 0, 2, false, sgn, ps0, bop);
                    } else {
                        uint32_t cc = IC[sub_i], a = load_op(ir, in.src[0], 0);
                        if (in.src[1].kind == OK_IMM32 && !in.src[1].neg) s_setp(cc, a, in.src[1].lo, 0, 1, false, sgn, ps0, bop);
                        else if (cb1) s_setp(cc, a, cb1, 0, 2, false, sgn, ps0, bop);
                        else s_setp(cc, a, load_op(ir, in.src[1], 1), 0, 0, false, sgn, ps0, bop);
                    }
                }
                if (in.src_ty && in.nsrc >= 3 && !comb_p0) {
                    s_sel(0, 255, 1u, 0, true, true);
                    uint32_t p3 = load_op(ir, in.src[2], 1, true);
                    s_lop3(0, 0, p3, 255, in.src_ty == 1 ? 0xC0u : (in.src_ty == 2 ? 0xFCu : 0x3Cu));
                    s_setp(5, 0, 255);
                }
                if (j_skip == 0xFFFFFFFFu && ir.can_fuse_setp(ii, bb_end, true)) pred_vid = in.dst.id;
                else if (d < 255u) s_sel(d, 255, 1u, 0, true, true);
                break;
            }
            case OP_SELP: {
                if (in.src[2].kind == OK_REG && in.src[2].id == prev_p && !in.src[2].neg) pred_vid = 0xFFFFu;
                else s_setp(5, load_op(ir, in.src[2], 0, true), 255);
                uint32_t a = load_op(ir, in.src[0], 0), b = load_op(ir, in.src[1], 1);
                s_sel(d, a, b, 0);
                if (b64) { uint32_t ah = load_op_hi(ir, in.src[0], 0), bh = load_op_hi(ir, in.src[1], 1); s_sel(dh, ah, bh, 0); }
                break;
            }
            case OP_SHFL: {
                if (in.src[2].kind != OK_IMM32 && in.src[2].kind != OK_IMM64) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t c_imm = in.src[2].lo & 0x1FFFu;
                if ((c_imm >> 8) != 0) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                bool need_p = (in.dst_pred != 0xFFFFu && ir.use_cnt[in.dst_pred] > 0u);
                ensure_warpsync(cur_div, j_skip);
                uint32_t a = load_op(ir, in.src[0], 0);
                bool b_imm = (in.src[1].kind == OK_IMM32 && !in.src[1].neg && in.src[1].lo < 32u);
                uint32_t b = b_imm ? in.src[1].lo : load_op(ir, in.src[1], 1), sd = d < 255u ? d : 0u;
                static constexpr uint64_t SHM[4] = {0x00ull, 0x0Cull, 0x08ull, 0x04ull};
                uint32_t ss[2] = {a, b};
                uint64_t lo = (SHM[in.sub] << 56) | (uint64_t(c_imm & 0x1FFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(sd) << 16) |
                              (b_imm ? ((uint64_t(b & 0x1Fu) << 53) | 0x7F89ull) : ((uint64_t(b) << 32) | 0x7589ull));
                ins(lo, need_p ? 0ull : 0x000E0000ull, ss, b_imm ? 1u : 2u, false, sd, 1, 2, need_p, true, true, false, false);
                if (need_p) {
                    // SHFL writes P0 asynchronously via its write barrier; wait on sd before reading P0
                    uint32_t s1[1] = {sd};
                    ins(0x7918ull, 0ull, s1, 1, false, 255, 0, 1, false, false, false, false, false);
                    s_sel(ir.preg[in.dst_pred], 255, 1u, 0, true, true);
                }
                break;
            }
            case OP_BAR: {
                if (in.sub == 2u) {
                    if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    ensure_warpsync(cur_div, j_skip);
                    if (in.flags & 1u) s_release_cluster();
                    ins(0x79C7ull, 0x08000000ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, true, false);
                    pred_vid = 0xFFFFu;
                    if (j_skip == 0xFFFFFFFFu) cur_div = false;
                } else if (in.sub == 3u) {
                    if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    ensure_warpsync(cur_div, j_skip);
                    ins(0x7DC7ull, 0x08000000ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, true, false);
                    ins(0x00000000FF00798Full, 0x02000000ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, false, false);
                    reset_sched(); pred_vid = 0xFFFFu;
                    if (j_skip == 0xFFFFFFFFu) cur_div = false;
                } else if (in.nsrc == 0 || (in.nsrc == 1 && in.src[0].lo == 0u && in.sub == 0u)) {
                    ensure_warpsync(cur_div, j_skip);
                    uint32_t bst = 6u;
                    if (bar_vscnt) {
                        uint32_t bi = ins(0x7B1Dull, is_sm75() ? 0ull : 0x10000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, true);
                        if (pred_vid != 0xFFFFu && p_ready[0] && uint32_t(p_ready[0]) + 8u > cyc + bst) bst = uint32_t(p_ready[0]) + 8u - cyc;
                        if (bst > 15u) bst = 15u;
                        patch_ctrl(bi, bst, 7u, 7u, 0u, false); // BAR.SYNC.DEFER_BLOCKING requires stall>=6 + any pending P0 guard spacing
                    } else {
                        uint32_t wm = uint32_t(rbar_live | (wbar_live & lds_wb_mask));
                        clear_wb(uint8_t(wm & 0x0Fu)); clear_rb(uint8_t(wm & 0x30u));
                        uint32_t bi = ins(0x7B1Dull, is_sm75() ? 0ull : 0x10000ull, nullptr, 0, false, 255, 0, 1, false, false, false, false, true);
                        if (pred_vid != 0xFFFFu && p_ready[0] && uint32_t(p_ready[0]) + 8u > cyc + bst) bst = uint32_t(p_ready[0]) + 8u - cyc;
                        if (bst > 15u) bst = 15u;
                        patch_ctrl(bi, bst, 7u, 7u, wm, bst == 6u);
                    }
                    reset_sched();
                    if (j_skip == 0xFFFFFFFFu) cur_div = false;
                } else {
                    if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    ensure_warpsync(cur_div, j_skip);
                    uint64_t bid = in.src[0].lo & 15ull, cnt = (in.nsrc >= 2) ? ((uint64_t(in.src[1].lo) >> 5) & 0x7Full) : 0ull;
                    uint32_t wm = (cur_guard != 7u) ? uint32_t(wbar_live | rbar_live) : 0u;
                    uint32_t bi = ins(0x7B1Dull | (bid << 54) | (cnt << 47), (in.sub == 1u) ? 0x2000ull : 0x10000ull, nullptr, 0, 0, 255, 0, 12, 0, false, false, cur_guard == 7u, false, cur_guard);
                    patch_ctrl(bi, 6u, 7u, 7u, wm, true); // BAR.SYNC / BAR.ARV: st=6 y=1 (st=12 y=1 is invalid opex encoding!)
                    if (j_skip == 0xFFFFFFFFu && cur_guard == 7u) cur_div = false;
                }
                break;
            }
            case OP_MEMBAR:
                if (in.sub == 1u) {
                    if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    uint32_t wm = uint32_t(wbar_live & lds_wb_mask);
                    clear_wb(uint8_t(wm & 0x0Fu));
                    uint32_t mi = ins(0x7992ull, 0x8000ull, nullptr, 0, false, 255, 0, 6, false, false, false, false, false);
                    patch_ctrl(mi, 6u, 7u, 3u, wm, true); // rb=3 chains MEMBAR.ALL.CTA -> FENCE.VIEW.ASYNC.S (matches ptxas)
                    uint32_t idx = ins(0x73C6ull, 0ull, nullptr, 0, false, 255, 0, 2, false, false, false, false, false);
                    uint32_t wb = 3u; // Never SB0 (reserved for UTMACMDFLUSH)
                    wbar_live |= uint8_t(1u << wb); lds_wb_mask |= uint8_t(1u << wb);
                    patch_ctrl(idx, 2u, wb, 7u, 1u << wb, true);
                } else if (in.sub == 2u && !is_sm90()) {
                    st = GPUKC_ERR_UNSUPPORTED_OP;
                } else ins(0x7992ull, 0x2000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, false);
                break;
            case OP_SETMAXNREG: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint64_t nreg = in.src[0].lo & 0xFFull;
                uint32_t loop_pos = len;
                // Preserve wait mask computed by sync_all=true so pending loads complete before reconfig
                uint32_t ws = ins(0x7948ull, 0x03800000ull, nullptr, 0, 0, 255, 0, 12, 0, false, false, true, false);
                patch_ctrl(ws, 9u, 7u, 7u, 0u, true);
                uint32_t idx = ins(0x79C8ull | (nreg << 32), in.sub ? 0x08000600ull : 0x080E0500ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, false, false);
                patch_ctrl(idx, in.sub ? 2u : 0u, 0u, 7u, 0u, in.sub != 0u);
                if (in.sub != 0u) {
                    uint32_t p_idx = ins(0x781Cull, 0x03F0F008ull, nullptr, 0, 0, 255, 0, 13, 1, false, false, false, false);
                    patch_ctrl(p_idx, 13u, 7u, 7u, 1u, false);
                    patch_bra(s_bra(8u), loop_pos);
                }
                break;
            }
            case OP_ELECT: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                ins(0x00000000003F782Full, 0x03800000ull, nullptr, 0, 0, 255, 0, 6, 1, false, false, false, false);
                if (in.dst_pred != 0xFFFFu) s_sel(ir.preg[in.dst_pred], 255, 1u, 0, true, true);
                break;
            }
            case OP_MBAR: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t ma = load_op(ir, in.src[0], 0);
                int32_t moff = (in.src[0].kind == OK_SHARED) ? 0 : int32_t(in.src[0].lo);
                if (in.sub == 0u) {
                    if (moff) { s_iadd3(0, ma, uint32_t(moff), 255, 1); ma = 0; }
                    wait_rbar_mask(0x30u);
                    emit_r2ur(50u, ma);
                    uint32_t r_cnt = load_op(ir, in.src[1], 0);
                    s_mov_imm(1, 0x100000u);
                    s_iadd3(1, 1, r_cnt, 255, 0, 0, true);
                    s_shf(0, 1, 1u); s_shf(1, 1, 11u);
                    emit_r2ur(48u, 0u);
                    finish_ur_desc(emit_r2ur(49u, 1u), 14u);
                    // FENCE.VIEW.ASYNC.S (wr_b=0, st=4) -> SYNCS.EXCH.64 (wait b0, wr_b=0, rd_b=5, st=4) -> NOP wait b0
                    uint32_t fi = ins(0x73C6ull, 0ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, false, false);
                    patch_ctrl(fi, 4u, 0u, 7u, 0u, true);
                    uint32_t ex = ins((48ull << 32) | (50ull << 24) | (0x3Full << 16) | 0x75B2ull, 0x08000100ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, false, false);
                    patch_ctrl(ex, 4u, 0u, 5u, 1u, false);
                    uint32_t wn = ins(0x7918ull, 0ull, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
                    patch_ctrl(wn, 1u, 7u, 7u, 1u, true);
                    rbar_live |= 0x20u;
                } else {
                    if (moff < -0x800000 || moff > 0x7FFFFF) { s_iadd3(0, ma, uint32_t(moff), 255, 1); ma = 0; moff = 0; }
                    uint64_t off24 = uint64_t(uint32_t(moff) & 0xFFFFFFu) << 40;
                    if ((in.sub == 1u || in.sub == 2u || in.sub == 4u) && (in.flags & 1u)) s_release_cluster();
                    if (in.sub == 1u) {
                        uint32_t r_tx = load_op(ir, in.src[1], 1), ss[2] = {ma, r_tx};
                        uint32_t idx = ins(off24 | (uint64_t(r_tx) << 32) | (uint64_t(ma) << 24) | (0xFFull << 16) | 0x79A7ull,
                            0x0800003Full, ss, 2, 0, 255, 0, 8, 0, false, 1, false, false, cur_guard);
                        finish_ur_desc(idx, 8u);
                    } else if (in.sub == 2u || in.sub == 4u) {
                        uint32_t ss[1] = {ma};
                        uint8_t rdb = 1u;
                        if (ma >= 8u && ma < 255u) {
                            auto wr_ma = [&](const Inst& x) -> bool {
                                uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
                                PtxIr::inst_rw(x, rd, wr, nrd, nwr);
                                for (uint8_t k = 0; k < nwr; ++k) if (wr[k] < ir.nvreg && !ir.param_cb[wr[k]]) {
                                    if (ir.preg[wr[k]] == ma) return true;
                                    if (PtxIr::is_64(ir.vty[wr[k]]) && ir.preg_hi[wr[k]] == ma) return true;
                                }
                                if (x.op == OP_WGMMA && x.sub >= 3u && x.flags < ir.nwg_grp) {
                                    uint32_t r0 = ir.preg[ir.wg_grp[x.flags][0]];
                                    if (ma >= r0 && ma < r0 + ir.wg_grp_cnt[x.flags]) return true;
                                }
                                if (x.op == OP_SETMAXNREG && (x.src[0].lo > 2u ? (x.src[0].lo - 2u) : 0u) <= ma) return true;
                                return false;
                            };
                            bool clob = false;
                            for (uint32_t j = ii + 1u; j < bb_end && !clob; ++j) if (wr_ma(ir.inst[j])) clob = true;
                            if (!clob) {
                                uint64_t rch[4] = {ir.succ[cur_bb][0], ir.succ[cur_bb][1], ir.succ[cur_bb][2], ir.succ[cur_bb][3]};
                                for (bool chg = true; chg; ) {
                                    chg = false;
                                    for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                                        uint32_t b2 = ir.rpo[r2]; if (!PtxIr::bs_get(rch, b2)) continue;
                                        uint64_t sm[4] = {ir.succ[b2][0], ir.succ[b2][1], ir.succ[b2][2], ir.succ[b2][3]};
                                        for (uint32_t s = PtxIr::bs_pop_first(sm); s != 0xFFFFFFFFu; s = PtxIr::bs_pop_first(sm))
                                            if (!PtxIr::bs_get(rch, s)) { PtxIr::bs_set(rch, s); chg = true; }
                                    }
                                }
                                for (uint32_t r2 = 0; r2 < ir.rpo_n && !clob; ++r2) {
                                    uint32_t b2 = ir.rpo[r2]; if (!PtxIr::bs_get(rch, b2)) continue;
                                    for (uint32_t j = ir.bb_start[b2]; j < ir.bb_end[b2]; ++j)
                                        if (wr_ma(ir.inst[j])) { clob = true; break; }
                                }
                            }
                            if (!clob) rdb = 0u;
                        }
                        ins(off24 | (0xFFull << 32) | (uint64_t(ma) << 24) | (0xFFull << 16) | 0x79A7ull,
                            (in.sub == 4u ? 0x0810043Full : 0x0810003Full), ss, 1, 0, 255, 0, 2, 0, false, rdb, false, false, cur_guard);
                    } else {
                        uint32_t r_par;
                        if (in.src[1].kind == OK_REG && !in.src[1].neg && in.src[1].id < ir.nvreg && PtxIr::bs_get(par_sh, in.src[1].id)) {
                            r_par = ir.preg[in.src[1].id];
                        } else {
                            r_par = load_op(ir, in.src[1], 1);
                            if (ma == 0u) { s_mov(1, r_par); s_shf(1, 1, 31u); r_par = 1; }
                            else          { s_shf(1, r_par, 31u); r_par = 1; }
                        }
                        uint32_t ss[2] = {ma, r_par};
                        uint32_t idx = ins(off24 | (uint64_t(r_par) << 32) | (uint64_t(ma) << 24) | 0x75A7ull,
                                           0x0800017Full, ss, 2, 0, 255, 0, 4, 1, false, 1, false, false);
                        bool fuse_bra = (j_skip == 0xFFFFFFFFu && ii + 1u < bb_end && ir.inst[ii + 1u].op == OP_BRA &&
                                         ir.inst[ii + 1u].pred_vid == in.dst.id && ir.can_fuse_setp(ii, bb_end, true));
                        if (fuse_bra) {
                            patch_ctrl(idx, 2u, 2u, 5u, 0u, true);
                            wbar_live |= 4u;
                            p_ready[0] = 0; // SB2 wait on fused BRA already synchronizes P0
                            pred_vid = in.dst.id;
                        } else {
                            patch_ctrl(idx, 4u, 2u, 5u, 0u, false);
                            uint32_t wn = ins(0x7918ull, 0ull, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
                            patch_ctrl(wn, 1u, 7u, 7u, 4u, true);
                            if (j_skip == 0xFFFFFFFFu && ir.can_fuse_setp(ii, bb_end, true)) pred_vid = in.dst.id;
                            else if (d < 255u) s_sel(d, 255, 1u, 0, true, true);
                        }
                    }
                }
                break;
            }
            case OP_MAPA: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                uint32_t a = load_op(ir, in.src[0], 0), rk = load_op(ir, in.src[1], 1);
                s_lop3(0, a, 0x00FFFFFFu, 255, 0xC0u, true);
                s_shf(1, rk, 24u);
                s_lop3(d, 0, 1, 255, 0xFCu);
                break;
            }
            case OP_STSM: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                ensure_warpsync(cur_div, j_skip);
                uint32_t off = 0, sa = prep_saddr(ir, in.src[0], off);
                uint32_t rb = ir.preg[in.vec[0]];
                if (!is_aligned_vec(ir, in, 4u)) {
                    if (sa >= 4u && sa <= 7u) { s_mov(0, sa); sa = 0; }
                    for (uint32_t k = 0; k < 4u; ++k) {
                        uint16_t vk = in.vec[k];
                        if (ir.param_cb[vk]) s_mov_cb(4u + k, pcb(ir.param_cb[vk]));
                        else s_mov(4u + k, ir.preg[vk]);
                    }
                    rb = 4u;
                }
                uint32_t ss[5] = {sa, rb, rb + 1u, rb + 2u, rb + 3u};
                ins((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(rb) << 32) | (uint64_t(sa) << 24) | 0x7844ull,
                    0x0200ull, ss, 5, 0, 255, 0, 2, 0, false, 1, false, false);
                break;
            }
            case OP_TMA_STG: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                if (in.sub == 1u) {
                    uint8_t rb = uint8_t(rbar_live & 0x30u);
                    clear_rb(rb);
                    uint32_t fi = ins(0x79B7ull, 0ull, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
                    patch_ctrl(fi, 2u, 7u, 0u, rb, true);
                } else if (in.sub == 2u) {
                    uint32_t di = ins(0x000080000000791Aull | ((in.src[0].lo & 0x3Full) << 38), 0ull, nullptr, 0, 0, 255, 0, 4, 0, false, false, false, false);
                    patch_ctrl(di, 4u, 7u, 7u, 0u, false);
                } else emit_tma_2d(ir, in, false);
                break;
            }
            case OP_TMA_LDG: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                emit_tma_2d(ir, in, true);
                break;
            }
            case OP_WGMMA: {
                if (!is_sm90()) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                if (in.sub == 0u) {
                    ensure_warpsync(cur_div, j_skip);
                    uint32_t accs[256], na = 0;
                    for (uint32_t g = 0; g < ir.nwg_grp; ++g) {
                        uint32_t r0 = ir.preg[ir.wg_grp[g][0]];
                        for (uint32_t k = 0; k < ir.wg_grp_cnt[g] && na < 256u; ++k) accs[na++] = r0 + k;
                    }
                    uint8_t wm = 0;
                    for (uint32_t k = 0; k < na; ++k) wm |= uint8_t(wbar[accs[k]] | rbar[accs[k]]);
                    uint32_t idx = ins(0x79C5ull, 0ull, accs, na, 0, 255, 0, 1, 0, false, false, false, false);
                    bool prev_reconf = (idx > bb_start_len && !ov && (idx - 1u) * 2u + 1u < cap &&
                                        (buf[(idx - 1u) * 2u] & 0xFFFull) == 0x9C8ull);
                    if (prev_reconf) wm |= 1u;
                    if (wm) { clear_wb(uint8_t(wm & 0x0Fu)); clear_rb(wm); }
                    // FP8 QGMMA WAR hazard: ensure >=2 cycles after prior acc reader + 6-cycle ARRIVE stall (matches ptxas)
                    if (has_fp8_wg && idx > bb_start_len && !ov && !prev_reconf && (idx - 1u) * 2u + 1u < cap) {
                        uint64_t& ph = buf[(idx - 1u) * 2u + 1u];
                        if (((ph >> 41) & 0xFu) < 2u) ph = (ph & ~(0xFull << 41)) | (2ull << 41);
                    }
                    patch_ctrl(idx, has_fp8_wg ? 6u : 1u, 7u, 7u, wm, !has_fp8_wg);
                } else if (in.sub == 1u) {
                    if (last_wgmma == 0xFFFFFFFFu) { st = GPUKC_ERR_UNSUPPORTED_OP; break; }
                    if (!ov && last_wgmma * 2u + 1u < cap) {
                        uint64_t& lh = buf[last_wgmma * 2u + 1u];
                        uint32_t ns = uint32_t((lh >> 41) & 0xFu);
                        if (hgmma_st > ns) ns = hgmma_st;
                        if ((buf[last_wgmma * 2u] & 0xFFFFull) == 0x79F3ull && ns < 6u) ns = 6u;
                        lh = (lh & ~((7ull << 20) | (0x1Full << 41))) | (uint64_t(ns) << 41) | ((ns <= yield_thr ? 1ull : 0ull) << 45);
                    }
                    last_wgmma = 0xFFFFFFFFu;
                } else if (in.sub == 2u) {
                    uint32_t idx = ins(0x00008000000079C5ull, 0x00010000ull | ((in.src[0].lo & 0x3Full) << 8), nullptr, 0, 0, 255, 0, 1, 0, false, false, false, false);
                    patch_ctrl(idx, 2u, 7u, 7u, 0u, true);
                } else {
                    uint32_t slot = UR_SLOTS;
                    if (in.src[0].kind == OK_IMM32 && in.src[1].kind == OK_IMM32) {
                        uint32_t p = in.src[0].id;
                        if (p < n_ur_pin) {
                            slot = p;
                        } else {
                            uint32_t dyn = ur_slots - n_ur_pin;
                            bool has_next = (dyn >= 2u && ii + 1u < bb_end && ir.inst[ii + 1u].op == OP_WGMMA &&
                                             ir.inst[ii + 1u].sub >= 3u && ir.inst[ii + 1u].src[0].kind == OK_IMM32 &&
                                             ir.inst[ii + 1u].src[1].kind == OK_IMM32 && ir.inst[ii + 1u].src[0].id >= n_ur_pin);
                            if (pre_p == p) {
                                slot = pre_sl;
                                uint32_t need = pre_rem;
                                pre_p = 0xFFFFu;
                                uint32_t prev_st = (len && !ov) ? uint32_t((buf[len * 2u - 1u] >> 41) & 0xFu) : 0u;
                                if (has_next) {
                                    uint32_t bump_st = (prev_st < 2u) ? 2u : prev_st;
                                    if (bump_st > prev_st && len && !ov)
                                        buf[len * 2u - 1u] = (buf[len * 2u - 1u] & ~(0x1Full << 41)) | (uint64_t(bump_st) << 41) | ((bump_st <= yield_thr ? 1ull : 0ull) << 45);
                                    need = (need > bump_st) ? (need - bump_st) : 0u;
                                    uint32_t np = ir.inst[ii + 1u].src[0].id;
                                    uint32_t nsl = n_ur_pin + ((slot - n_ur_pin + 1u) % dyn);
                                    uint32_t nur = slot_ur(nsl);
                                    ur_a[nsl] = ur_b[nsl] = 0xFFFFu;
                                    s_uiadd3_64(nur,      pbase_ur[pin_ai[np]], pin_ad[np]);
                                    uint32_t lun = s_uiadd3_64(nur + 2u, pbase_ur[pin_bi[np]], pin_bd[np]);
                                    uint32_t st2 = (need > 3u) ? (need - 1u) : 2u;
                                    if (st2 > 15u) st2 = 15u;
                                    finish_ur_desc(lun, st2);
                                    pre_p = uint16_t(np); pre_sl = uint8_t(nsl);
                                    pre_rem = uint8_t((9u > st2) ? (9u - st2) : 0u);
                                } else {
                                    uint32_t tot_st = (need > prev_st) ? need : prev_st;
                                    if (tot_st > 15u) tot_st = 15u;
                                    if (tot_st > prev_st && len && !ov)
                                        buf[len * 2u - 1u] = (buf[len * 2u - 1u] & ~(0x1Full << 41)) | (uint64_t(tot_st) << 41);
                                }
                            } else {
                                slot = n_ur_pin + (ur_rr++ % dyn);
                                uint32_t ur = slot_ur(slot);
                                ur_a[slot] = ur_b[slot] = 0xFFFFu;
                                s_uiadd3_64(ur,      pbase_ur[pin_ai[p]], pin_ad[p]);
                                uint32_t lu = s_uiadd3_64(ur + 2u, pbase_ur[pin_bi[p]], pin_bd[p]);
                                if (has_next) {
                                    uint32_t np = ir.inst[ii + 1u].src[0].id;
                                    uint32_t nsl = n_ur_pin + ((slot - n_ur_pin + 1u) % dyn);
                                    uint32_t nur = slot_ur(nsl);
                                    ur_a[nsl] = ur_b[nsl] = 0xFFFFu;
                                    s_uiadd3_64(nur,      pbase_ur[pin_ai[np]], pin_ad[np]);
                                    uint32_t lun = s_uiadd3_64(nur + 2u, pbase_ur[pin_bi[np]], pin_bd[np]);
                                    finish_ur_desc(lun, 7u);
                                    pre_p = uint16_t(np); pre_sl = uint8_t(nsl); pre_rem = 2u;
                                } else {
                                    finish_ur_desc(lu, 9u);
                                    pre_p = 0xFFFFu;
                                }
                            }
                        }
                    } else {
                        pre_p = 0xFFFFu;
                        uint16_t va = (in.src[0].kind == OK_REG) ? in.src[0].id : 0xFFFFu;
                        uint16_t vb = (in.src[1].kind == OK_REG) ? in.src[1].id : 0xFFFFu;
                        if (va != 0xFFFFu && vb != 0xFFFFu)
                            for (uint32_t s = 0; s < ur_slots; ++s)
                                if (ur_a[s] == va && ur_b[s] == vb) { slot = s; break; }
                        if (slot == UR_SLOTS) {
                            uint32_t dyn = ur_slots - n_ur_pin;
                            slot = dyn ? (n_ur_pin + (ur_rr++ % dyn)) : (ur_slots - 1u);
                            uint32_t ur = slot_ur(slot), lu = 0xFFFFFFFFu;
                            if (va == 0xFFFFu || ur_a[slot] != va) { load_ur_desc(ir, in.src[0], ur, lu); ur_a[slot] = va; }
                            if (vb == 0xFFFFu || ur_b[slot] != vb) { load_ur_desc(ir, in.src[1], ur + 2u, lu); ur_b[slot] = vb; }
                            finish_ur_desc(lu, 14u);
                        }
                    }
                    uint32_t ur_base = slot_ur(slot), rd = ir.preg[ir.wg_grp[in.flags][0]];
                    bool acc = !(in.src[2].kind == OK_IMM32 && in.src[2].lo == 0);
                    uint64_t n_enc = (uint64_t(ir.wg_grp_cnt[in.flags]) >> 2) - 1ull;
                    bool is_fp8 = (in.sub == 4u || in.sub >= 8u);
                    uint64_t fp8_fmt = (in.sub >= 8u) ? (uint64_t(in.sub - 8u) << 12) : 0ull;
                    uint64_t lo = (n_enc << 53) | (uint64_t(ur_base) << 24) | (uint64_t(rd) << 16) | (is_fp8 ? 0x79F3ull : 0x79F0ull);
                    uint64_t hi = (is_fp8 ? (0x08700800ull | fp8_fmt) : 0x08701800ull) | (acc ? uint64_t(rd) : (0x04000000ull | 0xFFull));
                    last_wgmma = ins(lo, hi, nullptr, 0, 0, 255, 0, 2, 0, false, false, false, false);
                    patch_ctrl(last_wgmma, hgmma_st, 7u, 7u, 0u, !mem_yield);
                }
                break;
            }
            case OP_BRA: {
                uint32_t tb = in.src[0].id, fb = in.bb + 1u;
                if (in.pred_vid == 0xFFFFu) {
                    if (tb != next_bb) add_patch(s_bra(7u), tb);
                } else {
                    uint32_t ppr = pinned_pr(in.pred_vid);
                    if (!ppr && in.pred_vid != prev_p) s_setp(5, ir.preg[in.pred_vid], 255);
                    uint32_t t_p = (in.pred_inv ? 8u : 0u) | ppr, f_p = (in.pred_inv ? 0u : 8u) | ppr;
                    if (fb == next_bb) add_patch(s_bra(t_p), tb);
                    else if (tb == next_bb) add_patch(s_bra(f_p), fb);
                    else { add_patch(s_bra(t_p), tb); add_patch(s_bra(7u), fb); }
                }
                break;
            }
            case OP_RET: {
                uint32_t ep = 7u;
                if (in.pred_vid != 0xFFFFu) {
                    uint32_t ppr = pinned_pr(in.pred_vid);
                    if (!ppr && in.pred_vid != prev_p) s_setp(5, ir.preg[in.pred_vid], 255);
                    ep = (in.pred_inv ? 8u : 0u) | ppr;
                }
                uint8_t rp = ((ep & 7u) < 7u) ? uint8_t((ep & 7u) + 1u) : 0u;
                ins(0x94Dull, 0x03800000ull, nullptr, 0, rp, 255, 0, 1, false, false, false, true, true, ep);
                if (ep != 7u && in.bb + 1u < ir.nbb && in.bb + 1u != next_bb) add_patch(s_bra(7u), in.bb + 1u);
                break;
            }
            default: st = GPUKC_ERR_UNSUPPORTED_OP; break;
        }

        cur_guard = 7u;
        if (j_skip == 0xFFFFFFFFu && in.dst.kind == OK_REG) {
            if (uint32_t ppr = pinned_pr(in.dst.id)) s_setp(5, ir.preg[in.dst.id], 255, ppr);
        }
        if (in.op == OP_DIV || in.op == OP_REM || (in.op == OP_SETP && PtxIr::is_64(in.ty))) p1_vid = p2_vid = 0xFFFFu;
        if (p1_vid != 0xFFFFu || p2_vid != 0xFFFFu || ir.has_wgmma) {
            uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
            PtxIr::inst_rw(in, rd, wr, nrd, nwr);
            for (uint8_t k = 0; k < nwr; ++k) {
                if (wr[k] == p1_vid) p1_vid = 0xFFFFu;
                if (wr[k] == p2_vid) p2_vid = 0xFFFFu;
                if (ir.has_wgmma)
                    for (uint32_t s = n_ur_pin; s < UR_SLOTS; ++s) {
                        if (wr[k] == ur_a[s]) ur_a[s] = 0xFFFFu;
                        if (wr[k] == ur_b[s]) ur_b[s] = 0xFFFFu;
                    }
            }
        }
        if (j_skip != 0xFFFFFFFFu) { reset_sched(); p1_vid = p2_vid = 0xFFFFu; patch_bra(j_skip, len); }
    }

    HD_STAGE GpukcStatus emit(PtxIr& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        ir.opt_pipeline_loops(8u);
        buf = reinterpret_cast<uint64_t*>(out_bytes);
        cap = out_cap_bytes >> 3; len = 0; ov = false; st = GPUKC_OK; arch = target_arch;
        pred_vid = p1_vid = p2_vid = 0xFFFFu; p_lru = 0; cur_guard = 7u; n_patch = 0; last_ffma = last_wgmma = 0xFFFFFFFFu;
        n_ur_pin = n_pin_desc = ur_rr = n_pbase = tma_slot = 0; ur_slots = 11u;
        for (uint32_t s = 0; s < UR_SLOTS; ++s) ur_a[s] = ur_b[s] = 0xFFFFu;
        r0_imm_ok = false; cur_div = false; has_fp8_wg = false; bb_start_len = 0;
        bar_vscnt = ir.bar_needs_vscnt();
        if (ir.has_wgmma) {
            for (uint32_t ri = 0; ri < ir.rpo_n && !has_fp8_wg; ++ri)
                for (uint32_t j = ir.bb_start[ir.rpo[ri]]; j < ir.bb_end[ir.rpo[ri]]; ++j)
                    if (ir.inst[j].op == OP_WGMMA && (ir.inst[j].sub == 4u || ir.inst[j].sub >= 8u)) { has_fp8_wg = true; break; }
        }
        // Pre-plan UR pinning in deepest non-loop strict dominator of all WGMMA blocks (BB0 or consumer prologue)
        pin_bb = 0xFFFFu;
        for (uint32_t w = 0; w < 4u; ++w) pin_dom[w] = pin_live[w] = 0;
        if (ir.has_wgmma && is_sm90() && ir.nbb > 1u && ir.nbb <= MAX_BBS) {
            auto& dom = ir.live_in;
            uint32_t nw = (ir.nbb + 63u) >> 6;
            uint64_t all_b[4] = {};
            for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) PtxIr::bs_set(all_b, ir.rpo[r2]);
            for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                uint32_t b2 = ir.rpo[r2];
                for (uint32_t w = 0; w < nw; ++w) dom[b2][w] = (b2 == 0u) ? 0ull : all_b[w];
            }
            PtxIr::bs_set(dom[0], 0u);
            bool dchg = true;
            for (uint32_t it = 0; dchg && it < 64u; ++it) {
                dchg = false;
                for (uint32_t r2 = 1; r2 < ir.rpo_n; ++r2) {
                    uint32_t b2 = ir.rpo[r2];
                    uint64_t nd[4] = {all_b[0], all_b[1], all_b[2], all_b[3]};
                    for (uint32_t rp = 0; rp < ir.rpo_n; ++rp) {
                        uint32_t bp = ir.rpo[rp];
                        if (PtxIr::bs_get(ir.succ[bp], b2))
                            for (uint32_t w = 0; w < nw; ++w) nd[w] &= dom[bp][w];
                    }
                    PtxIr::bs_set(nd, b2);
                    for (uint32_t w = 0; w < nw; ++w) if (nd[w] != dom[b2][w]) { dom[b2][w] = nd[w]; dchg = true; }
                }
            }
            uint64_t wg_dom[4] = {all_b[0], all_b[1], all_b[2], all_b[3]};
            uint64_t wg_bbs[4] = {};
            bool any_wg = false;
            for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                uint32_t b2 = ir.rpo[r2];
                for (uint32_t j = ir.bb_start[b2]; j < ir.bb_end[b2]; ++j)
                    if (ir.inst[j].op == OP_WGMMA && ir.inst[j].sub >= 3u) {
                        PtxIr::bs_set(wg_bbs, b2); any_wg = true;
                        for (uint32_t w = 0; w < nw; ++w) wg_dom[w] &= dom[b2][w];
                        break;
                    }
            }
            // Pick deepest strict dominator of all WGMMA blocks that cannot reach itself (not in a loop)
            auto in_loop = [&](uint32_t cand) -> bool {
                uint64_t vis[4] = {}; uint32_t q[MAX_BBS], qh = 0, qt = 1; q[0] = cand;
                while (qh < qt) {
                    uint64_t s2[4] = {ir.succ[q[qh]][0], ir.succ[q[qh]][1], ir.succ[q[qh]][2], ir.succ[q[qh]][3]}; qh++;
                    for (uint32_t s = PtxIr::bs_pop_first(s2); s != 0xFFFFFFFFu; s = PtxIr::bs_pop_first(s2)) {
                        if (s == cand) return true;
                        if (!PtxIr::bs_get(vis, s)) { PtxIr::bs_set(vis, s); q[qt++] = s; }
                    }
                }
                return false;
            };
            if (!dchg && any_wg) {
                for (int32_t r2 = int32_t(ir.rpo_n) - 1; r2 >= 0; --r2) {
                    uint32_t b2 = ir.rpo[r2];
                    if (PtxIr::bs_get(wg_dom, b2) && !PtxIr::bs_get(wg_bbs, b2) && !in_loop(b2)) {
                        pin_bb = uint16_t(b2);
                        for (uint32_t w = 0; w < 4u; ++w) pin_dom[w] = dom[b2][w];
                        break;
                    }
                }
            }
            if (pin_bb != 0xFFFFu) {
                ir.count_use_def();
                auto def_pdom = [&](uint16_t v) -> bool {
                    if (v >= ir.nvreg || ir.def_cnt[v] != 1u) return false;
                    for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                        uint32_t b2 = ir.rpo[r2];
                        if (!PtxIr::bs_get(pin_dom, b2) || in_loop(b2)) continue;
                        uint32_t bs2 = ir.bb_start[b2], be2 = ir.bb_end[b2];
                        uint32_t last2 = (be2 > bs2 && (ir.inst[be2 - 1u].op == OP_BRA || ir.inst[be2 - 1u].op == OP_RET)) ? be2 - 1u : be2;
                        for (uint32_t j = bs2; j < last2; ++j) {
                            const Inst& ij = ir.inst[j];
                            bool is_vld = (ij.op == OP_LD_GLOBAL || ij.op == OP_LD_SHARED) && ij.sub > 1u;
                            if (ij.pred_vid == 0xFFFFu && ij.dst.kind == OK_REG && ij.dst.id == v && !is_vld) return true;
                        }
                    }
                    return false;
                };
                auto resolve_pdom = [&](uint16_t v, uint16_t& base, uint32_t& del) -> bool {
                    if (def_pdom(v)) { base = v; del = 0; return true; }
                    if (v >= ir.nvreg || ir.def_cnt[v] != 1u) return false;
                    for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                        uint32_t b2 = ir.rpo[r2];
                        for (uint32_t j = ir.bb_start[b2]; j < ir.bb_end[b2]; ++j) {
                            const Inst& ij = ir.inst[j];
                            if (ij.pred_vid == 0xFFFFu && ij.op == OP_ADD && PtxIr::is_64(ij.ty) && !PtxIr::is_f(ij.ty) &&
                                ij.dst.kind == OK_REG && ij.dst.id == v &&
                                ij.src[0].kind == OK_REG && !ij.src[0].neg && def_pdom(ij.src[0].id) &&
                                ij.src[1].kind == OK_IMM32 && !ij.src[1].neg && ij.src[1].lo <= 0x7FFFFFFFu) {
                                base = ij.src[0].id; del = ij.src[1].lo; return true;
                            }
                        }
                    }
                    return false;
                };
                auto get_pb = [&](uint16_t bv) -> int {
                    for (uint8_t k = 0; k < n_pbase; ++k) if (pbase_v[k] == bv) return k;
                    if (n_pbase >= 5u) return -1;
                    pbase_v[n_pbase] = bv; pbase_ur[n_pbase] = uint8_t(60u - n_pbase * 2u);
                    return n_pbase++;
                };
                bool has_unpinned_wg = false;
                for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                    uint32_t b2 = ir.rpo[r2];
                    for (uint32_t j = ir.bb_start[b2]; j < ir.bb_end[b2]; ++j) {
                        Inst& wg = ir.inst[j];
                        if (wg.op != OP_WGMMA || wg.sub < 3u || wg.src[0].kind != OK_REG || wg.src[1].kind != OK_REG) continue;
                        uint16_t va = wg.src[0].id, vb = wg.src[1].id, ba = 0, bb_v = 0; uint32_t da = 0, db = 0;
                        if (!resolve_pdom(va, ba, da) || !resolve_pdom(vb, bb_v, db)) { has_unpinned_wg = true; continue; }
                        int ia = get_pb(ba), ib = get_pb(bb_v);
                        if (ia < 0 || ib < 0) { has_unpinned_wg = true; continue; }
                        uint32_t slot = MAX_PIN_DESC;
                        for (uint32_t p = 0; p < n_pin_desc; ++p)
                            if (pin_ai[p] == uint8_t(ia) && pin_ad[p] == da && pin_bi[p] == uint8_t(ib) && pin_bd[p] == db) { slot = p; break; }
                        if (slot == MAX_PIN_DESC) {
                            if (n_pin_desc >= MAX_PIN_DESC) { has_unpinned_wg = true; continue; }
                            slot = n_pin_desc++;
                            pin_ai[slot] = uint8_t(ia); pin_ad[slot] = da;
                            pin_bi[slot] = uint8_t(ib); pin_bd[slot] = db;
                        }
                        wg.src[0] = {OK_IMM32, 0, uint16_t(slot), 0, 0};
                        wg.src[1] = {OK_IMM32, 0, uint16_t(slot), 0, 0};
                    }
                }
                // Compute blocks reachable from pin_bb (rch) and blocks that can reach pin_bb (pin_live = rch | rev)
                if (pin_bb != 0xFFFFu) {
                    uint64_t rch[4] = {}; PtxIr::bs_set(rch, pin_bb);
                    bool chg = true;
                    while (chg) {
                        chg = false;
                        for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                            uint32_t b2 = ir.rpo[r2]; if (!PtxIr::bs_get(rch, b2)) continue;
                            uint64_t sm[4] = {ir.succ[b2][0], ir.succ[b2][1], ir.succ[b2][2], ir.succ[b2][3]};
                            for (uint32_t s = PtxIr::bs_pop_first(sm); s != 0xFFFFFFFFu; s = PtxIr::bs_pop_first(sm))
                                if (!PtxIr::bs_get(rch, s)) { PtxIr::bs_set(rch, s); chg = true; }
                        }
                    }
                    uint64_t rev[4] = {}; PtxIr::bs_set(rev, pin_bb);
                    chg = true;
                    while (chg) {
                        chg = false;
                        for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                            uint32_t b2 = ir.rpo[r2]; if (PtxIr::bs_get(rev, b2)) continue;
                            if ((ir.succ[b2][0] & rev[0]) | (ir.succ[b2][1] & rev[1]) | (ir.succ[b2][2] & rev[2]) | (ir.succ[b2][3] & rev[3])) {
                                PtxIr::bs_set(rev, b2); chg = true;
                            }
                        }
                    }
                    for (uint32_t w = 0; w < 4u; ++w) pin_live[w] = rch[w] | rev[w];
                    if (n_pbase <= 2u) {
                        bool has_ldg = false;
                        for (uint32_t r2 = 0; r2 < ir.rpo_n && !has_ldg; ++r2) {
                            uint32_t b2 = ir.rpo[r2]; if (!PtxIr::bs_get(rch, b2)) continue;
                            for (uint32_t j = ir.bb_start[b2]; j < ir.bb_end[b2]; ++j)
                                if (ir.inst[j].op == OP_TMA_LDG) { has_ldg = true; break; }
                        }
                        if (!has_ldg) ur_slots = 12u;
                    }
                }
                n_ur_pin = (n_pin_desc <= ur_slots && !has_unpinned_wg) ? n_pin_desc : (n_pin_desc < ur_slots - 2u ? n_pin_desc : uint8_t(ur_slots - 2u));
                if (n_pin_desc > 0u) {
                    ir.count_use_def();
                    for (uint32_t r2 = 0; r2 < ir.rpo_n; ++r2) {
                        uint32_t b2 = ir.rpo[r2]; bool dead = false;
                        for (uint32_t j = ir.bb_start[b2]; j < ir.bb_end[b2]; ++j) {
                            Inst& ij = ir.inst[j];
                            if (ij.pred_vid == 0xFFFFu && ij.op == OP_ADD && PtxIr::is_64(ij.ty) && !PtxIr::is_f(ij.ty) &&
                                ij.dst.kind == OK_REG && ij.dst.id < ir.nvreg && ir.use_cnt[ij.dst.id] == 0u) {
                                bool is_pb = false;
                                for (uint8_t k = 0; k < n_pbase; ++k) if (pbase_v[k] == ij.dst.id) is_pb = true;
                                if (!is_pb) { ij.op = OP_NOP; dead = true; }
                            }
                        }
                        if (dead) ir.compact_bb(b2);
                    }
                }
            }
        }
        static constexpr uint8_t YTHR[4] = {2, 1, 3, 4}, HST[4] = {1, 4, 2, 6};
        yield_thr  = YTHR[(ir.tune_flags >> 7) & 3u];
        reuse_off  = uint8_t((ir.tune_flags >> 12) & 1u);
        hgmma_st   = HST[(ir.tune_flags >> 13) & 3u];
        ldg_cache  = uint8_t((ir.tune_flags >> 15) & 3u);
        wb_pol     = uint8_t((ir.tune_flags >> 17) & 3u);
        rb_split   = uint8_t((ir.tune_flags >> 24) & 1u);
        mem_yield  = uint8_t((ir.tune_flags >> 28) & 1u);
        ir.count_use_def();
        ir.compute_bb_div(bb_div);
        // Pin up to 3 high-use single-def predicates (dominated uses) directly into hardware P4..P6
        pin_p[0] = pin_p[1] = pin_p[2] = 0xFFFFu;
        {
            uint16_t p_def_bb[MAX_VREGS], p_def_ii[MAX_VREGS], p_puse[MAX_VREGS];
            for (uint32_t v = 0; v < ir.nvreg; ++v) { p_def_bb[v] = 0xFFFFu; p_def_ii[v] = 0; p_puse[v] = 0; }
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                uint32_t b = ir.rpo[ri];
                for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b]; ++i) {
                    const Inst& in = ir.inst[i];
                    if (in.pred_vid == 0xFFFFu && in.dst.kind == OK_REG && in.dst_pred == 0xFFFFu &&
                        in.dst.id < ir.nvreg && ir.vty[in.dst.id] == T_PRED && ir.def_cnt[in.dst.id] == 1u)
                        { p_def_bb[in.dst.id] = uint16_t(b); p_def_ii[in.dst.id] = uint16_t(i); }
                    if (in.pred_vid < ir.nvreg) p_puse[in.pred_vid]++;
                }
            }
            for (uint32_t k = 0; k < 3u; ++k) {
                for (;;) {
                    uint16_t best_v = 0xFFFFu, best_c = 2u;
                    for (uint32_t v = 0; v < ir.nvreg; ++v)
                        if (p_def_bb[v] != 0xFFFFu && p_puse[v] > best_c && v != pin_p[0] && v != pin_p[1])
                            { best_v = uint16_t(v); best_c = p_puse[v]; }
                    if (best_v == 0xFFFFu) break;
                    uint32_t db = p_def_bb[best_v];
                    // Blocks reachable from entry 0 without passing through db are NOT dominated by db (32B bitset!)
                    uint64_t vis[4] = {};
                    if (db != 0u) {
                        PtxIr::bs_set(vis, 0u);
                        bool chg = true;
                        while (chg) {
                            chg = false;
                            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                                uint32_t b = ir.rpo[ri];
                                if (!PtxIr::bs_get(vis, b)) continue;
                                uint64_t sm[4] = {ir.succ[b][0], ir.succ[b][1], ir.succ[b][2], ir.succ[b][3]};
                                for (uint32_t s = PtxIr::bs_pop_first(sm); s != 0xFFFFFFFFu; s = PtxIr::bs_pop_first(sm))
                                    if (s != db && !PtxIr::bs_get(vis, s)) { PtxIr::bs_set(vis, s); chg = true; }
                            }
                        }
                    }
                    bool ok = true;
                    for (uint32_t ri = 0; ri < ir.rpo_n && ok; ++ri) {
                        uint32_t b = ir.rpo[ri];
                        for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b]; ++i)
                            if (ir.inst[i].pred_vid == best_v && (PtxIr::bs_get(vis, b) || (b == db && i <= p_def_ii[best_v])))
                                { ok = false; break; }
                    }
                    if (ok) { pin_p[k] = best_v; break; }
                    p_def_bb[best_v] = 0xFFFFu;
                }
            }
        }
        uint32_t base_reg = 2u;
        auto bump = [&](uint32_t n) { if (n > base_reg) base_reg = n; };
        for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
            uint32_t b = ir.rpo[ri];
            for (uint32_t i = ir.bb_start[b]; i < ir.bb_end[b]; ++i) {
                const Inst& in = ir.inst[i];
                if (base_reg >= 8u) continue;
                bool b64 = PtxIr::is_64(in.ty), flt = PtxIr::is_f(in.ty), sgn = PtxIr::is_sgn(in.ty);
                if (in.op == OP_DIV || in.op == OP_REM || in.op == OP_BFE || in.op == OP_BFI ||
                    in.op == OP_ATOM_GLOBAL || in.op == OP_ATOM_SHARED || in.op == OP_STSM ||
                    ((in.op == OP_SHL || in.op == OP_SHR) && (b64 || in.src[1].kind != OK_IMM32)) ||
                    ((in.op == OP_SETP || in.op == OP_MUL) && b64) ||
                    ((in.op == OP_ADD || in.op == OP_SUB) && b64 && flt) ||
                    ((in.op == OP_MAD || in.op == OP_FMA) && in.sub == MUL_WIDE && !cb_off(ir, in.src[2])) ||
                    ((in.op == OP_LD_GLOBAL || in.op == OP_ST_GLOBAL) && (int32_t(in.src[0].lo) < -0x7FFFFF || int32_t(in.src[0].lo) > 0x7FFFFF)) ||
                    ((in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED) && in.sub == 1u && b64 && (in.src[1].kind != OK_REG || in.src[1].neg || ir.param_cb[in.src[1].id])))
                    bump(8u);
                else if ((in.op == OP_ST_GLOBAL && (in.sub > 1u || (!b64 && (in.src[1].kind != OK_REG || in.src[1].neg || ir.param_cb[in.src[1].id])))) ||
                         ((in.op == OP_MAD || in.op == OP_FMA) && in.sub != MUL_WIDE) ||
                         (in.op == OP_MUL && in.sub == MUL_WIDE && PtxIr::pow2_shift(in.src[1], sgn) <= 0))
                    bump(3u);
            }
        }
        auto eff_lim = [](uint32_t n) -> uint32_t { return n > 2u ? (n - 2u) : 0u; };
        auto check_reconfig = [&]() -> bool {
            if (!ir.has_reg_reconfig) return true;
            // Enforce per-warp active register limits across setmaxnreg.dec/inc paths
            // Hopper reserves 2 architectural GPRs per warp out of every setmaxnreg N allocation (usable: R0..R(N-3))
            uint32_t tot_t = ir.max_ntid_x ? (uint32_t(ir.max_ntid_x) * (ir.max_ntid_y ? ir.max_ntid_y : 1u) * (ir.max_ntid_z ? ir.max_ntid_z : 1u)) : 0u;
            uint32_t init_lim = (tot_t >= 128u) ? ((65536u / tot_t) & ~7u) : 248u;
            if (init_lim > 248u) init_lim = 248u;
            init_lim = eff_lim(init_lim);
            uint16_t bb_in[MAX_BBS];
            for (uint32_t i = 0; i < ir.nbb; ++i) bb_in[i] = 255u;
            bb_in[0] = uint16_t(init_lim);
            for (uint32_t it = 0; it < ir.nbb; ++it) {
                bool chg = false;
                for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                    uint32_t b = ir.rpo[ri], lim = bb_in[b];
                    for (uint32_t ii = ir.bb_start[b]; ii < ir.bb_end[b]; ++ii)
                        if (ir.inst[ii].op == OP_SETMAXNREG) lim = eff_lim(ir.inst[ii].src[0].lo);
                    uint64_t sm[4] = {ir.succ[b][0], ir.succ[b][1], ir.succ[b][2], ir.succ[b][3]};
                    for (uint32_t v = PtxIr::bs_pop_first(sm); v != 0xFFFFFFFFu; v = PtxIr::bs_pop_first(sm))
                        if (lim < bb_in[v]) { bb_in[v] = uint16_t(lim); chg = true; }
                }
                if (!chg) break;
            }
            auto chk_vid = [&](uint16_t vid, uint32_t lim) -> bool {
                if (vid >= ir.nvreg || ir.param_cb[vid]) return true;
                return ir.preg[vid] < lim && (!PtxIr::is_64(ir.vty[vid]) || uint32_t(ir.preg_hi[vid]) < lim);
            };
            uint32_t nw_v = (ir.nvreg + 63u) >> 6;
            uint16_t rd[10], wr[5]; uint8_t nrd, nwr;
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                uint32_t b = ir.rpo[ri], lim = bb_in[b], bs_b = ir.bb_start[b], be_b = ir.bb_end[b];
                for (uint32_t ii = bs_b; ii < be_b; ++ii) {
                    const Inst& in = ir.inst[ii];
                    if (in.op == OP_SETMAXNREG) { lim = eff_lim(in.src[0].lo); continue; }
                    PtxIr::inst_rw(in, rd, wr, nrd, nwr);
                    for (uint8_t k = 0; k < nrd; ++k) if (!chk_vid(rd[k], lim)) return false;
                    for (uint8_t k = 0; k < nwr; ++k) if (!chk_vid(wr[k], lim)) return false;
                    if (in.op == OP_WGMMA && in.sub >= 3u && in.flags < ir.nwg_grp &&
                        uint32_t(ir.preg[ir.wg_grp[in.flags][0]]) + ir.wg_grp_cnt[in.flags] > lim) return false;
                }
                uint64_t live[VREG_WORDS] = {};
                for (uint32_t w = 0; w < nw_v; ++w) live[w] = ir.live_out[b][w];
                for (uint32_t ii = be_b; ii-- > bs_b; ) {
                    const Inst& in = ir.inst[ii];
                    if (in.op == OP_SETMAXNREG && in.sub == 0u) {
                        uint32_t dlim = eff_lim(in.src[0].lo);
                        for (uint32_t w = 0; w < nw_v; ++w)
                            for (uint64_t m = live[w]; m; m &= m - 1ull)
                                if (!chk_vid(uint16_t((w << 6) | ctz64(m)), dlim)) return false;
                    }
                    PtxIr::inst_rw(in, rd, wr, nrd, nwr);
                    if (in.pred_vid == 0xFFFFu)
                        for (uint8_t k = 0; k < nwr; ++k) if (wr[k] < ir.nvreg) live[wr[k] >> 6] &= ~(1ull << (wr[k] & 63u));
                    for (uint8_t k = 0; k < nrd; ++k) if (rd[k] < ir.nvreg) PtxIr::bs_set(live, rd[k]);
                    if (in.op == OP_WGMMA && in.sub >= 3u) {
                        uint32_t g = in.flags; bool acc_in = !(in.src[2].kind == OK_IMM32 && in.src[2].lo == 0);
                        for (uint32_t k = 0; k < ir.wg_grp_cnt[g]; ++k) {
                            uint16_t v = ir.wg_grp[g][k];
                            if (v < ir.nvreg) { if (!acc_in) live[v >> 6] &= ~(1ull << (v & 63u)); else PtxIr::bs_set(live, v); }
                        }
                    }
                }
            }
            return true;
        };
        uint32_t max_phys = 248u;
        if (ir.has_reg_reconfig) {
            uint32_t tot_t = ir.max_ntid_x ? (uint32_t(ir.max_ntid_x) * (ir.max_ntid_y ? ir.max_ntid_y : 1u) * (ir.max_ntid_z ? ir.max_ntid_z : 1u)) : 0u;
            uint32_t lim0 = (tot_t >= 128u) ? ((65536u / tot_t) & ~7u) : 248u;
            max_phys = eff_lim(lim0 > 248u ? 248u : lim0);
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri)
                for (uint32_t ii = ir.bb_start[ir.rpo[ri]]; ii < ir.bb_end[ir.rpo[ri]]; ++ii)
                    if (ir.inst[ii].op == OP_SETMAXNREG) {
                        uint32_t el = eff_lim(ir.inst[ii].src[0].lo);
                        if (el > max_phys) max_phys = el;
                    }
            if (max_phys > 248u) max_phys = 248u;
        }
        if (!ir.alloc_regs(base_reg, max_phys, false, true, nullptr, nullptr, true, true) || !check_reconfig()) {
            if (!ir.has_reg_reconfig || !ir.alloc_regs(base_reg, max_phys, false, true, nullptr, nullptr, true, false) || !check_reconfig())
                return GPUKC_ERR_OUT_OF_SCRATCH;
        }
        cyc = 0; next_bar = 0; wbar_live = rbar_live = lds_wb_mask = 0; last_wb = 7u;
        for (uint32_t i = 0; i < 7u; ++i) p_ready[i] = 0;
        for (uint32_t b = 0; b < 4u; ++b) wb_cnt[b] = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; wbar[i] = rbar[i] = 0; }

        // Pre-shift pure mbarrier parity vregs (only mov 0/1, xor^1, try_wait src[1]) by << 31 to eliminate K-loop SHF
        for (uint32_t w = 0; w < VREG_WORDS; ++w) par_sh[w] = 0;
        if (is_sm90()) {
            uint64_t pcand[VREG_WORDS] = {}, pbad[VREG_WORDS] = {};
            auto mbad = [&](uint16_t v) { if (v < ir.nvreg) PtxIr::bs_set(pbad, v); };
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                uint32_t b = ir.rpo[ri];
                for (uint32_t ii = ir.bb_start[b]; ii < ir.bb_end[b]; ++ii) {
                    const Inst& in = ir.inst[ii];
                    mbad(in.pred_vid); mbad(in.dst_pred);
                    if (in.op == OP_LD_GLOBAL || in.op == OP_LD_SHARED || in.op == OP_ST_GLOBAL || in.op == OP_ST_SHARED || in.op == OP_STSM)
                        for (uint32_t k = 0; k < in.sub; ++k) mbad(in.vec[k]);
                    if (in.op == OP_WGMMA && in.sub >= 3u && in.flags < ir.nwg_grp)
                        for (uint32_t k = 0; k < ir.wg_grp_cnt[in.flags]; ++k) mbad(ir.wg_grp[in.flags][k]);
                    bool ok_mov = (in.pred_vid == 0xFFFFu && in.op == OP_MOV && in.nsrc == 1u && !PtxIr::is_64(in.ty) && !PtxIr::is_f(in.ty) &&
                                   in.dst.kind == OK_REG && in.src[0].kind == OK_IMM32 && !in.src[0].neg && in.src[0].lo <= 1u);
                    bool ok_xor = (in.pred_vid == 0xFFFFu && in.op == OP_XOR && in.nsrc == 2u && !PtxIr::is_64(in.ty) &&
                                   in.dst.kind == OK_REG && in.src[0].kind == OK_REG && in.src[0].id == in.dst.id && !in.src[0].neg &&
                                   in.src[1].kind == OK_IMM32 && !in.src[1].neg && in.src[1].lo == 1u);
                    bool ok_tw  = (in.op == OP_MBAR && in.sub == 3u && in.nsrc >= 2u && in.src[1].kind == OK_REG && !in.src[1].neg);
                    if (ok_tw && in.src[1].id < ir.nvreg && !ir.param_cb[in.src[1].id] && ir.vty[in.src[1].id] != T_PRED && !PtxIr::is_64(ir.vty[in.src[1].id]))
                        PtxIr::bs_set(pcand, in.src[1].id);
                    if (in.dst.kind == OK_REG && !ok_mov && !ok_xor) mbad(in.dst.id);
                    for (uint32_t s = 0; s < in.nsrc; ++s) {
                        if (in.src[s].kind != OK_REG) continue;
                        if (ok_xor && s == 0u) continue;
                        if (ok_tw && s == 1u) continue;
                        mbad(in.src[s].id);
                    }
                }
            }
            for (uint32_t w = 0; w < VREG_WORDS; ++w) par_sh[w] = pcand[w] & ~pbad[w];
        }

        uint32_t bb_pos[MAX_BBS];
        for (uint32_t i = 0; i < ir.nbb; ++i) bb_pos[i] = 0;
        for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUKC_OK; ++ri) {
            uint32_t b = ir.rpo[ri], nb = (ri + 1u < ir.rpo_n) ? ir.rpo[ri + 1u] : 0xFFFFFFFFu;
            cur_bb = uint16_t(b);
            if (ri > 0u && ir.has_tma) wait_rbar_mask(0x30u);
            reset_sched(); pred_vid = 0xFFFFu; p1_vid = p2_vid = 0xFFFFu; cur_div = PtxIr::bs_get(bb_div, b); bb_pos[b] = bb_start_len = len;

            // Reconverge divergent multi-BB simple loops via BSSY/BSYNC (coalesces post-loop memory ops)
            uint32_t bs = ir.bb_start[b], be = ir.bb_end[b], sl_l = 0, sl_m = 0;
            if (ir.is_simple_loop_at(b, sl_l, sl_m) && sl_l != b) {
                add_patch(ins(0x7945ull, 0x03800000ull, nullptr, 0, false, 255, 0, 1, 0, false, false, false, false, 7u), sl_m);
                uint32_t hdr_pos = len, ri_end = ir.rpos[sl_l], nb_after = (ri_end + 1u < ir.rpo_n) ? ir.rpo[ri_end + 1u] : 0xFFFFFFFFu;
                uint32_t ex_pos[16], n_ex = 0;
                for (uint32_t li = ri; li <= ri_end && st == GPUKC_OK; ++li) {
                    uint32_t lb = ir.rpo[li], lnb = (li + 1u <= ri_end) ? ir.rpo[li + 1u] : sl_m;
                    cur_bb = uint16_t(lb);
                    reset_sched(); pred_vid = 0xFFFFu; p1_vid = p2_vid = 0xFFFFu; cur_div = PtxIr::bs_get(bb_div, lb);
                    bb_start_len = len;
                    if (li > ri) bb_pos[lb] = len;
                    uint32_t ls = ir.bb_start[lb], le = ir.bb_end[lb];
                    uint32_t last = (le > ls && ir.inst[le - 1u].op == OP_BRA) ? le - 1u : le;
                    for (uint32_t i = ls; i < last && st == GPUKC_OK; ++i) emit_inst(ir, i, lnb, le);
                    if (last < le) {
                        const Inst& t = ir.inst[last];
                        uint32_t tb = t.src[0].id, fb = lb + 1u;
                        auto emit_edge = [&](uint32_t tgt, uint32_t p) {
                            if (tgt == b) patch_bra(s_bra(p), hdr_pos);
                            else if (tgt == sl_m) { uint32_t pos = s_bra(p); if (n_ex < 16u) ex_pos[n_ex++] = pos; else add_patch(pos, sl_m); }
                            else add_patch(s_bra(p), tgt);
                        };
                        if (t.pred_vid == 0xFFFFu) { if (tb != lnb || li == ri_end) emit_edge(tb, 7u); }
                        else {
                            uint32_t ppr = pinned_pr(t.pred_vid);
                            if (!ppr && t.pred_vid != pred_vid) s_setp(5, ir.preg[t.pred_vid], 255);
                            uint32_t tp = (t.pred_inv ? 8u : 0u) | ppr, fp = (t.pred_inv ? 0u : 8u) | ppr;
                            if (fb == lnb && !(li == ri_end && fb == sl_m)) emit_edge(tb, tp);
                            else if (tb == lnb && !(li == ri_end && tb == sl_m)) emit_edge(fb, fp);
                            else if (li == ri_end && fb == sl_m) emit_edge(tb, tp);
                            else if (li == ri_end && tb == sl_m) emit_edge(fb, fp);
                            else { emit_edge(tb, tp); emit_edge(fb, 7u); }
                        }
                    }
                }
                for (uint32_t k = 0; k < n_ex; ++k) patch_bra(ex_pos[k], len);
                ins(0x7941ull, 0x03800000ull, nullptr, 0, false, 255, 0, 1, 0, false, false, true, true, 7u);
                reset_sched();
                if (sl_m != nb_after) add_patch(s_bra(7u), sl_m);
                ri = ri_end; continue;
            }

            uint32_t last_non_term = (be > bs && (ir.inst[be - 1u].op == OP_BRA || ir.inst[be - 1u].op == OP_RET)) ? be - 1u : be;
            bool in_pdom = (pin_bb != 0xFFFFu && n_pin_desc > 0u && PtxIr::bs_get(pin_dom, b));
            for (uint32_t i = bs; i < last_non_term && st == GPUKC_OK; ++i) {
                emit_inst(ir, i, nb, be);
                if (in_pdom && st == GPUKC_OK) {
                    const Inst& di = ir.inst[i];
                    bool is_vld = (di.op == OP_LD_GLOBAL || di.op == OP_LD_SHARED) && di.sub > 1u;
                    if (di.pred_vid == 0xFFFFu && di.dst.kind == OK_REG && !is_vld && !ir.param_cb[di.dst.id]) {
                        for (uint8_t k = 0; k < n_pbase; ++k) if (pbase_v[k] == di.dst.id) {
                            uint32_t lu = 0xFFFFFFFFu;
                            load_ur_desc(ir, di.dst, pbase_ur[k], lu);
                            finish_ur_desc(lu, 14u);
                        }
                    }
                }
            }
            // Populate pinned WGMMA (descA, descB) UR4..UR43 slots once via UIADD3.64 before leaving pin_bb
            if (b == pin_bb && n_pin_desc > 0u && st == GPUKC_OK) {
                for (uint8_t k = 0; k < n_pbase; ++k) if (ir.param_cb[pbase_v[k]]) {
                    uint32_t lu = 0xFFFFFFFFu;
                    Opnd op = {OK_REG, 0, pbase_v[k], 0, 0};
                    load_ur_desc(ir, op, pbase_ur[k], lu);
                    finish_ur_desc(lu, 14u);
                }
                uint32_t last_ur = 0xFFFFFFFFu;
                for (uint32_t p = 0; p < n_ur_pin; ++p) {
                    uint32_t ur = slot_ur(p);
                    last_ur = s_uiadd3_64(ur,      pbase_ur[pin_ai[p]], pin_ad[p]);
                    last_ur = s_uiadd3_64(ur + 2u, pbase_ur[pin_bi[p]], pin_bd[p]);
                }
                finish_ur_desc(last_ur, 9u);
            }
            for (uint32_t i = last_non_term; i < be && st == GPUKC_OK; ++i)
                emit_inst(ir, i, nb, be);
            if (bs == be || (ir.inst[be - 1u].op != OP_BRA && ir.inst[be - 1u].op != OP_RET))
                if (b + 1u < ir.nbb && b + 1u != nb) add_patch(s_bra(7u), b + 1u);
        }
        for (uint32_t i = 0; i < n_patch; ++i) patch_bra(patch_pos[i], bb_pos[patch_bb[i]]);
        if (st != GPUKC_OK) return st;
        if (ov) return GPUKC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 16u; return GPUKC_OK;
    }
};

} // namespace gpukc
