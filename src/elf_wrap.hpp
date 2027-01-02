#pragma once
#include <gpukc.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace gpukc {

struct Buf {
    std::vector<uint8_t> d;
    void u8(uint8_t v)   { d.push_back(v); }
    void u16(uint16_t v) { d.push_back(v & 0xFF); d.push_back((v >> 8) & 0xFF); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) d.push_back((v >> (i * 8)) & 0xFF); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) d.push_back((v >> (i * 8)) & 0xFF); }
    void raw(const void* p, size_t n) { const uint8_t* b = static_cast<const uint8_t*>(p); d.insert(d.end(), b, b + n); }
    void zpad(size_t n) { d.insert(d.end(), n, 0); }
    void align(size_t a) { size_t r = d.size() % a; if (r) zpad(a - r); }
    uint32_t add_str(const char* s) { uint32_t o = uint32_t(d.size()); raw(s, std::strlen(s) + 1); return o; }
    uint64_t append(const Buf& x, size_t a = 1) { if (a > 1) align(a); uint64_t o = d.size(); raw(x.d.data(), x.d.size()); return o; }
    void patch32(size_t off, uint32_t v) { std::memcpy(d.data() + off, &v, 4); }
    void patch64(size_t off, uint64_t v) { std::memcpy(d.data() + off, &v, 8); }

    void mp_str(const char* s) { size_t n = std::strlen(s); if (n < 32) u8(0xA0 | uint8_t(n)); else { u8(0xD9); u8(uint8_t(n)); } raw(s, n); }
    void mp_u32(uint32_t v) {
        if (v < 128) u8(uint8_t(v));
        else if (v <= 0xFF) { u8(0xCC); u8(uint8_t(v)); }
        else if (v <= 0xFFFF) { u8(0xCD); u8((v >> 8) & 0xFF); u8(v & 0xFF); }
        else { u8(0xCE); u8((v >> 24) & 0xFF); u8((v >> 16) & 0xFF); u8((v >> 8) & 0xFF); u8(v & 0xFF); }
    }
    void mp_hdr(uint8_t base, uint8_t ext, uint32_t n) { if (n < 16) u8(base | n); else { u8(ext); u8((n >> 8) & 0xFF); u8(n & 0xFF); } }
    void mp_kv_str(const char* k, const char* v) { mp_str(k); mp_str(v); }
    void mp_kv_u32(const char* k, uint32_t v)    { mp_str(k); mp_u32(v); }

    void ei(uint8_t fmt, uint8_t attr, uint16_t val)      { u8(fmt); u8(attr); u16(val); }
    void ei_u32(uint8_t attr, uint32_t v)                 { ei(4, attr, 4); u32(v); }
    void ei_sym_u32(uint8_t attr, uint32_t s, uint32_t v) { ei(4, attr, 8); u32(s); u32(v); }

    void shdr(uint32_t name, uint32_t type, uint64_t flags, uint64_t addr, uint64_t off, uint64_t sz, uint32_t link, uint32_t info, uint64_t al, uint64_t es) {
        u32(name); u32(type); u64(flags); u64(addr); u64(off); u64(sz); u32(link); u32(info); u64(al); u64(es);
    }
    void phdr(uint32_t type, uint32_t flags, uint64_t off, uint64_t va, uint64_t pa, uint64_t fsz, uint64_t msz, uint64_t al) {
        u32(type); u32(flags); u64(off); u64(va); u64(pa); u64(fsz); u64(msz); u64(al);
    }
    void sym(uint32_t name, uint8_t info, uint8_t other, uint16_t shndx, uint64_t val, uint64_t sz) {
        u32(name); u8(info); u8(other); u16(shndx); u64(val); u64(sz);
    }
    void ehdr(uint8_t abi, uint8_t abiv, uint16_t etype, uint16_t emach, uint64_t ph_off, uint64_t sh_off, uint32_t flags, uint16_t nph, uint16_t nsh, uint16_t shstrndx) {
        const uint8_t id[16] = {0x7F,'E','L','F', 2,1,1, abi, abiv, 0,0,0,0,0,0,0};
        std::memcpy(d.data(), id, 16);
        Buf eh; eh.u16(etype); eh.u16(emach); eh.u32(1); eh.u64(0); eh.u64(ph_off); eh.u64(sh_off);
        eh.u32(flags); eh.u16(64); eh.u16(56); eh.u16(nph); eh.u16(64); eh.u16(nsh); eh.u16(shstrndx);
        std::memcpy(d.data() + 16, eh.d.data(), eh.d.size());
    }
};

static inline std::vector<uint8_t> build_hsaco(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res) {
    const char* ename = (res && res->entry_name[0]) ? res->entry_name : "gpukc_main";
    std::string kdname = std::string(ename) + ".kd";
    uint32_t csz = res ? res->output_bytes : 0, cpad = csz ? ((csz + 255u) & ~255u) : 256u;
    uint32_t hbase = res ? ((uint32_t(res->param_bytes) + 7u) & ~7u) : 0u, ksz = hbase + 24u;
    uint32_t vg = (res && res->num_regs && res->num_regs <= 256u) ? res->num_regs : 64u;
    uint32_t gran = vg > 8u ? ((vg + 7u) / 8u - 1u) : 0u, lds = res ? res->shared_bytes : 0u, np = res ? res->num_params : 0u;
    static constexpr uint8_t MACH[3] = {0x36, 0x41, 0x48};
    static constexpr const char* TGT[3] = {"amdgcn-amd-amdhsa--gfx1030", "amdgcn-amd-amdhsa--gfx1100", "amdgcn-amd-amdhsa--gfx1200"};

    Buf mp;
    mp.mp_hdr(0x80, 0xDE, 3);
    mp.mp_str("amdhsa.version"); mp.mp_hdr(0x90, 0xDC, 2); mp.mp_u32(1); mp.mp_u32(2);
    mp.mp_kv_str("amdhsa.target", TGT[target]);
    mp.mp_str("amdhsa.kernels"); mp.mp_hdr(0x90, 0xDC, 1); mp.mp_hdr(0x80, 0xDE, 16);
    mp.mp_kv_str(".name", ename); mp.mp_kv_str(".symbol", kdname.c_str());
    static constexpr const char* KVN[12] = {
        ".kernarg_segment_size", ".kernarg_segment_align", ".group_segment_fixed_size", ".private_segment_fixed_size",
        ".wavefront_size", ".sgpr_count", ".sgpr_spill_count", ".vgpr_count", ".vgpr_spill_count",
        ".max_flat_workgroup_size", ".uniform_work_group_size", ".workgroup_processor_mode"
    };
    const uint32_t KVV[12] = {ksz, 8, lds, 0, 32, 96, 0, vg, 0, 1024, 1, 1};
    for (int i = 0; i < 12; ++i) mp.mp_kv_u32(KVN[i], KVV[i]);
    mp.mp_str(".uses_dynamic_stack"); mp.u8(0xC2);
    mp.mp_str(".args"); mp.mp_hdr(0x90, 0xDC, np + 6u);
    auto mp_arg = [&](uint32_t off, uint32_t sz, const char* kind) {
        mp.mp_hdr(0x80, 0xDE, 3); mp.mp_kv_u32(".offset", off); mp.mp_kv_u32(".size", sz); mp.mp_kv_str(".value_kind", kind);
    };
    for (uint32_t i = 0; i < np; ++i) mp_arg(res->params[i].offset, res->params[i].size, "by_value");
    static constexpr const char* HAK[6] = {"hidden_block_count_x","hidden_block_count_y","hidden_block_count_z","hidden_group_size_x","hidden_group_size_y","hidden_group_size_z"};
    static constexpr uint8_t HAO[6] = {0,4,8,12,14,16}, HAS[6] = {4,4,4,2,2,2};
    for (int i = 0; i < 6; ++i) mp_arg(hbase + HAO[i], HAS[i], HAK[i]);

    Buf note;
    note.u32(7); note.u32(uint32_t(mp.d.size())); note.u32(32);
    note.raw("AMDGPU\0", 7); note.align(4); note.append(mp); note.align(4);

    Buf dynstr; dynstr.u8(0);
    uint32_t s_ename = dynstr.add_str(ename), s_kdname = dynstr.add_str(kdname.c_str());

    Buf shstr; shstr.u8(0);
    static constexpr const char* SN[10] = {".note",".dynsym",".hash",".dynstr",".rodata",".text",".dynamic",".symtab",".strtab",".shstrtab"};
    uint32_t sn[10]; for (int i = 0; i < 10; ++i) sn[i] = shstr.add_str(SN[i]);

    constexpr uint32_t NPH = 6;
    Buf elf; elf.zpad(64);
    uint64_t ph_off = elf.d.size(); elf.zpad(NPH * 56);
    uint64_t note_off = elf.append(note, 4);
    elf.align(8); uint64_t dsym_off = elf.d.size(); elf.zpad(3 * 24);
    elf.align(4); uint64_t hash_off = elf.d.size();
    for (uint32_t v : {1u, 3u, 1u, 0u, 2u, 0u}) elf.u32(v);
    uint64_t dstr_off = elf.append(dynstr);
    elf.align(64); uint64_t ro_off = elf.d.size(); elf.zpad(64);
    uint64_t seg_r_end = elf.d.size();

    elf.align(256);
    uint64_t text_off = elf.d.size(), text_va = ((seg_r_end + 4095u) & ~4095ull) + (text_off & 4095ull);
    if (code) elf.raw(code, csz); else elf.zpad(csz);
    for (uint32_t o = csz, nop = (target == GPUKC_TARGET_RDNA2) ? 0xBF800000u : 0xBF9F0000u; o < cpad; o += 4) elf.u32(nop);

    elf.align(8);
    uint64_t dyn_off = elf.d.size(), dyn_va = ((text_va + cpad + 4095u) & ~4095ull) + (dyn_off & 4095ull);
    const uint64_t dyn_kv[12] = {4, hash_off, 5, dstr_off, 6, dsym_off, 10, dynstr.d.size(), 11, 24, 0, 0};
    for (uint64_t v : dyn_kv) elf.u64(v);
    uint64_t shs_off = elf.append(shstr);

    Buf ds;
    ds.sym(0, 0, 0, 0, 0, 0);
    ds.sym(s_ename,  0x12, 0, 6, text_va, cpad);
    ds.sym(s_kdname, 0x11, 0, 5, ro_off, 64);
    std::memcpy(elf.d.data() + dsym_off, ds.d.data(), ds.d.size());
    uint64_t sym_off = elf.append(ds, 8), str_off = elf.append(dynstr);

    uint32_t rsrc3 = (target == GPUKC_TARGET_RDNA2) ? 0u : 0x20u;
    uint32_t rsrc1 = ((target == GPUKC_TARGET_RDNA4) ? 0xE00F0000u : 0xE0AF0000u) | (gran & 0x3Fu);
    uint16_t props = 0x0408u;
    elf.patch32(ro_off + 0x00, lds);
    elf.patch64(ro_off + 0x08, ksz);
    elf.patch64(ro_off + 0x10, uint64_t(int64_t(text_va) - int64_t(ro_off)));
    elf.patch32(ro_off + 0x2C, rsrc3);
    elf.patch32(ro_off + 0x30, rsrc1);
    elf.patch32(ro_off + 0x34, 0x00001384u);
    std::memcpy(elf.d.data() + ro_off + 0x38, &props, 2);

    elf.align(8); uint64_t sh_off = elf.d.size();
    elf.shdr(0,     0, 0, 0,        0,        0,               0, 0, 0,   0);
    elf.shdr(sn[0], 7, 2, note_off, note_off, note.d.size(),   0, 0, 4,   0);
    elf.shdr(sn[1], 11,2, dsym_off, dsym_off, ds.d.size(),     4, 1, 8,   24);
    elf.shdr(sn[2], 5, 2, hash_off, hash_off, 24,              2, 0, 4,   4);
    elf.shdr(sn[3], 3, 2, dstr_off, dstr_off, dynstr.d.size(), 0, 0, 1,   0);
    elf.shdr(sn[4], 1, 2, ro_off,   ro_off,   64,              0, 0, 64,  0);
    elf.shdr(sn[5], 1, 6, text_va,  text_off, cpad,            0, 0, 256, 0);
    elf.shdr(sn[6], 6, 3, dyn_va,   dyn_off,  96,              4, 0, 8,   16);
    elf.shdr(sn[7], 2, 0, 0,        sym_off,  ds.d.size(),     9, 1, 8,   24);
    elf.shdr(sn[8], 3, 0, 0,        str_off,  dynstr.d.size(), 0, 0, 1,   0);
    elf.shdr(sn[9], 3, 0, 0,        shs_off,  shstr.d.size(),  0, 0, 1,   0);

    Buf ph;
    ph.phdr(6, 4, ph_off,   ph_off,   ph_off,   NPH * 56,  NPH * 56,  8);
    ph.phdr(1, 4, 0,        0,        0,        seg_r_end, seg_r_end, 4096);
    ph.phdr(1, 5, text_off, text_va,  text_va,  cpad,      cpad,      4096);
    ph.phdr(1, 6, dyn_off,  dyn_va,   dyn_va,   96,        96,        4096);
    ph.phdr(2, 6, dyn_off,  dyn_va,   dyn_va,   96,        96,        8);
    ph.phdr(4, 4, note_off, note_off, note_off, note.d.size(), note.d.size(), 4);
    std::memcpy(elf.d.data() + ph_off, ph.d.data(), ph.d.size());

    elf.ehdr(64, 4, 3, 224, ph_off, sh_off, MACH[target], NPH, 11, 10);
    return elf.d;
}

static inline std::vector<uint8_t> build_cubin(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res) {
    const char* ename = (res && res->entry_name[0]) ? res->entry_name : "gpukc_main";
    static constexpr uint32_t SM[5] = {75, 80, 86, 89, 90};
    uint32_t sm = SM[target - GPUKC_TARGET_SM75], pbase = (target == GPUKC_TARGET_SM90) ? 0x210u : 0x160u;
    uint32_t regs = std::max(8u, std::min(255u, res ? res->num_regs + 2u : 32u));
    bool has_tma = res && (res->flags & 2u), has_rrc = res && (res->flags & 4u);
    uint32_t nt_x = res ? uint32_t(res->max_ntid_x) : 0u;
    uint32_t nt_y = (res && res->max_ntid_y) ? uint32_t(res->max_ntid_y) : 1u;
    uint32_t nt_z = (res && res->max_ntid_z) ? uint32_t(res->max_ntid_z) : 1u;
    uint32_t max_ntid = nt_x ? (nt_x * nt_y * nt_z) : 0u, maxreg_attr = 0x00FFu;
    if (has_rrc && max_ntid >= 128u) { regs = maxreg_attr = std::min(248u, (65536u / max_ntid) & ~7u); }
    uint32_t csz = res ? res->output_bytes : 0u, cpad = csz ? ((csz + 127u) & ~127u) : 128u;
    uint32_t pbytes = res ? uint32_t(res->param_bytes) : 0u, np = res ? uint32_t(res->num_params) : 0u;
    uint32_t shbytes = res ? res->shared_bytes : 0u, nbar = res ? res->num_barriers : 0u;

    std::vector<uint32_t> exits;
    if (code)
        for (uint32_t off = 0; off + 16 <= csz; off += 16) {
            uint64_t lo; std::memcpy(&lo, code + off, 8);
            if ((lo & 0xFFFull) == 0x94Dull) exits.push_back(off);
        }
    if (exits.empty()) exits.push_back(0);

    std::string s_info = ".nv.info." + std::string(ename), s_c0 = ".nv.constant0." + std::string(ename);
    std::string s_txt  = ".text." + std::string(ename),    s_shm = ".nv.shared." + std::string(ename);
    Buf shstr; shstr.u8(0);
    const char* snm[11] = {".shstrtab",".strtab",".symtab",".note.nv.tkinfo",".note.nv.cuinfo",".nv.info",s_info.c_str(),s_c0.c_str(),s_txt.c_str(),s_shm.c_str(),".nv.compat"};
    uint32_t sn[11]; for (int i = 0; i < 11; ++i) sn[i] = shstr.add_str(snm[i]);

    Buf strtab; strtab.u8(0);
    uint32_t st_txt = strtab.add_str(s_txt.c_str()), st_c0 = strtab.add_str(s_c0.c_str()), st_shm = strtab.add_str(s_shm.c_str()), st_ename = strtab.add_str(ename);

    bool has_shm = (shbytes > 0), is_sm90 = (target == GPUKC_TARGET_SM90);
    uint32_t fn_sym = has_shm ? 4u : 3u;
    Buf sym;
    sym.sym(0, 0, 0, 0, 0, 0);
    sym.sym(st_txt, 0x03, 0, 9, 0, 0);
    sym.sym(st_c0,  0x03, 0, 8, 0, 0);
    if (has_shm) sym.sym(st_shm, 0x03, 0, 10, 0, 0);
    sym.sym(st_ename, 0x12, 0x10, 9, 0, cpad);

    Buf tkinfo, cuinfo, nvinfo, kinfo;
    const char tk_str[] = "\0gpukc\0" "12.0\0" "gpukc\0\0";
    uint32_t tk_sz = 24u + uint32_t(sizeof(tk_str)), tk_pad = (tk_sz + 3u) & ~3u;
    tkinfo.u32(12); tkinfo.u32(tk_pad); tkinfo.u32(2000); tkinfo.raw("NVIDIA Corp\0", 12);
    for (uint32_t v : {2u, 0u, 1u, 7u, 12u, 18u}) tkinfo.u32(v);
    tkinfo.raw(tk_str, sizeof(tk_str)); tkinfo.zpad(tk_pad - tk_sz);

    cuinfo.u32(12); cuinfo.u32(8); cuinfo.u32(1000); cuinfo.raw("NVIDIA Corp\0", 12);
    cuinfo.u16(2); cuinfo.u16(uint16_t(sm)); cuinfo.u32(0x78);

    nvinfo.ei_sym_u32(0x2F, fn_sym, regs);
    nvinfo.ei_sym_u32(0x11, fn_sym, 0);
    nvinfo.ei_sym_u32(0x12, fn_sym, 0);

    kinfo.ei_u32(0x37, 0x78);
    kinfo.ei(4, 0x0A, 8); kinfo.u32(2); kinfo.u16(uint16_t(pbase)); kinfo.u16(uint16_t(pbytes));
    kinfo.ei(3, 0x19, uint16_t(pbytes));
    for (int i = int(np) - 1; i >= 0; --i) {
        kinfo.ei(4, 0x17, 12); kinfo.u32(0); kinfo.u16(uint16_t(i)); kinfo.u16(res->params[i].offset);
        kinfo.u32(((uint32_t(res->params[i].size) & 0x3FFFu) << 18) | (0x1Fu << 12));
    }
    kinfo.ei(3, 0x1B, uint16_t(maxreg_attr));
    if (has_rrc) { kinfo.ei(3, 0x5F, 0x0101u); kinfo.ei(1, 0x54, 0); }
    if (nt_x)    { kinfo.ei(4, 0x05, 12); kinfo.u32(nt_x); kinfo.u32(nt_y); kinfo.u32(nt_z); }
    if (has_tma) kinfo.ei(3, 0x38, (res && res->mbar_count) ? res->mbar_count : 1u);
    if (nbar)    kinfo.ei(2, 0x4C, uint16_t(nbar & 0xFFu));
    kinfo.ei(4, 0x1C, uint16_t(exits.size() * 4u));
    for (uint32_t e : exits) kinfo.u32(e);
    kinfo.ei_u32(0x1E, 0);

    Buf elf; elf.zpad(64);
    uint64_t shs_off = elf.append(shstr), str_off = elf.append(strtab), sym_off = elf.append(sym, 8);
    uint64_t tki_off = elf.append(tkinfo, 4), cui_off = elf.append(cuinfo, 4), nvi_off = elf.append(nvinfo, 4), ki_off = elf.append(kinfo, 4);
    elf.align(4); uint64_t c0_off = elf.d.size(), c0_sz = pbase + pbytes; elf.zpad(c0_sz);
    elf.align(128); uint64_t txt_off = elf.d.size();
    if (code) elf.raw(code, csz); else elf.zpad(csz);
    for (uint32_t o = csz; o < cpad; o += 16) { elf.u64(0x7918ull); elf.u64(0x000FC00000000000ull); }
    uint64_t shm_off = elf.d.size();
    uint8_t comp90[36] = {
        0x02,0x09,0x00,0x00, 0x02,0x02,0x01,0x00, 0x02,0x05,0x05,0x00, 0x03,0x07,0x01,0x01,
        0x02,0x03,0x00,0x00, 0x02,0x06,0x01,0x00, 0x04,0x0b,0x08,0x00
    };
    if (res && (res->flags & 7u)) { comp90[2] = 1u; comp90[6] = 4u; }
    if (has_tma) comp90[18] = 1u;
    elf.align(4); uint64_t comp_off = elf.d.size();
    if (is_sm90) elf.raw(comp90, sizeof(comp90));

    uint16_t nsec = uint16_t(10u + (has_shm ? 1u : 0u) + (is_sm90 ? 1u : 0u));
    elf.align(8); uint64_t sh_off = elf.d.size();
    elf.shdr(0,      0,          0,          0, 0,       0,                0, 0,      0,   0);
    elf.shdr(sn[0],  3,          0,          0, shs_off, shstr.d.size(),   0, 0,      1,   0);
    elf.shdr(sn[1],  3,          0,          0, str_off, strtab.d.size(),  0, 0,      1,   0);
    elf.shdr(sn[2],  2,          0,          0, sym_off, sym.d.size(),     2, fn_sym, 8,   24);
    elf.shdr(sn[3],  7,          0x02000000, 0, tki_off, tkinfo.d.size(),  0, 0,      4,   0);
    elf.shdr(sn[4],  7,          0x01000000, 0, cui_off, cuinfo.d.size(),  4, 0,      4,   0);
    elf.shdr(sn[5],  0x70000000, 0,          0, nvi_off, nvinfo.d.size(),  3, 0,      4,   0);
    elf.shdr(sn[6],  0x70000000, 0x40,       0, ki_off,  kinfo.d.size(),   3, 9,      4,   0);
    elf.shdr(sn[7],  1,          0x42,       0, c0_off,  c0_sz,            0, 9,      4,   0);
    elf.shdr(sn[8],  1,          0x06,       0, txt_off, cpad,             3, (regs << 24) | fn_sym, 128, 0);
    if (has_shm) elf.shdr(sn[9],  8, 0x43, 0, shm_off, shbytes, 0, 9, (is_sm90 && has_tma) ? 1024u : 128u, 0);
    if (is_sm90) elf.shdr(sn[10], 0x70000086u, 0, 0, comp_off, sizeof(comp90), 0, 0, 4, 0);

    elf.align(8); uint64_t ph_off = elf.d.size();
    uint16_t nph = has_shm ? 4u : 3u;
    uint64_t ph_sz = uint64_t(nph) * 56u, load_sz = (txt_off - c0_off) + cpad;
    elf.phdr(6, 5, ph_off, 0, 0, ph_sz, ph_sz, 8);
    elf.phdr(1, 5, c0_off, 0, 0, load_sz, load_sz, 8);
    if (has_shm) elf.phdr(1, 6, shm_off, 0, 0, 0, shbytes, 8);
    elf.phdr(1, 5, ph_off, 0, 0, ph_sz, ph_sz, 8);

    elf.ehdr(0x41, 8, 2, 190, ph_off, sh_off, 0x06000004u | (sm << 8), nph, nsec, 1);
    return elf.d;
}

} // namespace gpukc
