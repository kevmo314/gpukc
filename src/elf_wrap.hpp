#pragma once
#include <gpukc.h>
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
    void patch32(size_t off, uint32_t v) { std::memcpy(d.data() + off, &v, 4); }
    void patch64(size_t off, uint64_t v) { std::memcpy(d.data() + off, &v, 8); }

    // Tiny MessagePack helpers for AMDHSA .note
    void mp_map(uint32_t n) { if (n < 16) u8(0x80 | n); else { u8(0xDE); u8((n >> 8) & 0xFF); u8(n & 0xFF); } }
    void mp_arr(uint32_t n) { if (n < 16) u8(0x90 | n); else { u8(0xDC); u8((n >> 8) & 0xFF); u8(n & 0xFF); } }
    void mp_str(const char* s) {
        size_t n = std::strlen(s);
        if (n < 32) u8(0xA0 | uint8_t(n)); else { u8(0xD9); u8(uint8_t(n)); }
        raw(s, n);
    }
    void mp_u32(uint32_t v) {
        if (v < 128) u8(uint8_t(v));
        else if (v <= 0xFF) { u8(0xCC); u8(uint8_t(v)); }
        else if (v <= 0xFFFF) { u8(0xCD); u8((v >> 8) & 0xFF); u8(v & 0xFF); }
        else { u8(0xCE); u8((v >> 24) & 0xFF); u8((v >> 16) & 0xFF); u8((v >> 8) & 0xFF); u8(v & 0xFF); }
    }
    void mp_kv_str(const char* k, const char* v) { mp_str(k); mp_str(v); }
    void mp_kv_u32(const char* k, uint32_t v)    { mp_str(k); mp_u32(v); }
    void mp_kv_bool(const char* k, bool v)       { mp_str(k); u8(v ? 0xC3 : 0xC2); }
};

static inline void put_shdr(Buf& b, uint32_t name, uint32_t type, uint64_t flags, uint64_t addr,
                            uint64_t off, uint64_t size, uint32_t link, uint32_t info, uint64_t align, uint64_t es) {
    b.u32(name); b.u32(type); b.u64(flags); b.u64(addr); b.u64(off);
    b.u64(size); b.u32(link); b.u32(info); b.u64(align); b.u64(es);
}
static inline void put_phdr(Buf& b, uint32_t type, uint32_t flags, uint64_t off, uint64_t vaddr,
                            uint64_t paddr, uint64_t fsz, uint64_t msz, uint64_t align) {
    b.u32(type); b.u32(flags); b.u64(off); b.u64(vaddr); b.u64(paddr);
    b.u64(fsz); b.u64(msz); b.u64(align);
}
static inline void put_sym(Buf& b, uint32_t name, uint8_t info, uint8_t other, uint16_t shndx, uint64_t val, uint64_t sz) {
    b.u32(name); b.u8(info); b.u8(other); b.u16(shndx); b.u64(val); b.u64(sz);
}

static inline void write_ehdr(Buf& elf, uint8_t abi, uint8_t abiv, uint16_t etype, uint16_t emach,
                              uint64_t ph_off, uint64_t sh_off, uint32_t flags, uint16_t nph, uint16_t nsh, uint16_t shstrndx) {
    const uint8_t ident[16] = {0x7F,'E','L','F', 2,1,1, abi, abiv, 0,0,0,0,0,0,0};
    std::memcpy(elf.d.data(), ident, 16);
    Buf eh;
    eh.u16(etype); eh.u16(emach); eh.u32(1); eh.u64(0); eh.u64(ph_off); eh.u64(sh_off);
    eh.u32(flags); eh.u16(64); eh.u16(56); eh.u16(nph); eh.u16(64); eh.u16(nsh); eh.u16(shstrndx);
    std::memcpy(elf.d.data() + 16, eh.d.data(), eh.d.size());
}

static inline std::vector<uint8_t> build_hsaco(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res) {
    const char* ename = (res && res->entry_name[0]) ? res->entry_name : "gpukc_main";
    std::string kdname = std::string(ename) + ".kd";
    uint32_t csz = res ? res->output_bytes : 0;
    uint32_t cpad = (csz + 255u) & ~255u; if (!cpad) cpad = 256u;
    uint32_t hbase = res ? ((uint32_t(res->param_bytes) + 7u) & ~7u) : 0u;
    uint32_t ksz = hbase + 24u;
    uint32_t vg = (res && res->num_regs && res->num_regs <= 256u) ? res->num_regs : 64u;
    uint32_t gran = vg > 8u ? ((vg + 7u) / 8u - 1u) : 0u;
    uint32_t lds = res ? res->shared_bytes : 0u;

    static constexpr uint8_t MACH[3] = {0x36, 0x41, 0x48};
    static constexpr const char* TGT[3] = {"amdgcn-amd-amdhsa--gfx1030", "amdgcn-amd-amdhsa--gfx1100", "amdgcn-amd-amdhsa--gfx1200"};

    // 1. Build AMDGPU MessagePack metadata note payload
    Buf mp;
    mp.mp_map(3);
    mp.mp_str("amdhsa.version"); mp.mp_arr(2); mp.mp_u32(1); mp.mp_u32(2);
    mp.mp_kv_str("amdhsa.target", TGT[target]);
    mp.mp_str("amdhsa.kernels"); mp.mp_arr(1); mp.mp_map(16);
    mp.mp_kv_str(".name", ename); mp.mp_kv_str(".symbol", kdname.c_str());
    struct KVu { const char* k; uint32_t v; };
    const KVu kvs[12] = {
        {".kernarg_segment_size", ksz}, {".kernarg_segment_align", 8}, {".group_segment_fixed_size", lds},
        {".private_segment_fixed_size", 0}, {".wavefront_size", 32}, {".sgpr_count", 96},
        {".sgpr_spill_count", 0}, {".vgpr_count", vg}, {".vgpr_spill_count", 0},
        {".max_flat_workgroup_size", 1024}, {".uniform_work_group_size", 1}, {".workgroup_processor_mode", 1}
    };
    for (const auto& kv : kvs) mp.mp_kv_u32(kv.k, kv.v);
    mp.mp_kv_bool(".uses_dynamic_stack", false);
    uint32_t np = res ? res->num_params : 0u;
    mp.mp_str(".args"); mp.mp_arr(np + 6u);
    auto mp_arg = [&](uint32_t off, uint32_t sz, const char* kind) {
        mp.mp_map(3); mp.mp_kv_u32(".offset", off); mp.mp_kv_u32(".size", sz); mp.mp_kv_str(".value_kind", kind);
    };
    for (uint32_t i = 0; i < np; ++i) mp_arg(res->params[i].offset, res->params[i].size, "by_value");
    static constexpr const char* HAK[6] = {"hidden_block_count_x","hidden_block_count_y","hidden_block_count_z","hidden_group_size_x","hidden_group_size_y","hidden_group_size_z"};
    static constexpr uint8_t HAO[6] = {0,4,8,12,14,16}, HAS[6] = {4,4,4,2,2,2};
    for (int i = 0; i < 6; ++i) mp_arg(hbase + HAO[i], HAS[i], HAK[i]);

    Buf note;
    note.u32(7); note.u32(uint32_t(mp.d.size())); note.u32(32);
    note.raw("AMDGPU\0", 7); note.align(4);
    note.raw(mp.d.data(), mp.d.size()); note.align(4);

    // 2. Build .dynstr and .shstrtab
    Buf dynstr; dynstr.u8(0);
    uint32_t s_ename = dynstr.add_str(ename);
    uint32_t s_kdname = dynstr.add_str(kdname.c_str());

    Buf shstr; shstr.u8(0);
    uint32_t sn_note = shstr.add_str(".note");
    uint32_t sn_dsym = shstr.add_str(".dynsym");
    uint32_t sn_hash = shstr.add_str(".hash");
    uint32_t sn_dstr = shstr.add_str(".dynstr");
    uint32_t sn_ro   = shstr.add_str(".rodata");
    uint32_t sn_text = shstr.add_str(".text");
    uint32_t sn_dyn  = shstr.add_str(".dynamic");
    uint32_t sn_sym  = shstr.add_str(".symtab");
    uint32_t sn_str  = shstr.add_str(".strtab");
    uint32_t sn_shs  = shstr.add_str(".shstrtab");

    // 3. Layout ELF64 sections
    // 6 PHDRs: PT_PHDR, PT_LOAD(R), PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC, PT_NOTE
    constexpr uint32_t NPH = 6;
    Buf elf;
    // ELF64 header (64B) - patched at end
    elf.zpad(64);
    uint64_t ph_off = elf.d.size();
    elf.zpad(NPH * 56);

    elf.align(4);
    uint64_t note_off = elf.d.size(), note_sz = note.d.size();
    elf.raw(note.d.data(), note_sz);

    elf.align(8);
    uint64_t dsym_off = elf.d.size(), dsym_sz = 3 * 24;
    elf.zpad(dsym_sz); // patched once rodata/text vaddrs known

    elf.align(4);
    uint64_t hash_off = elf.d.size();
    // SysV .hash: nbucket=1, nchain=3 -> bucket[0]=1, chain[0]=0, chain[1]=2, chain[2]=0 (linear probes sym 1 then sym 2!)
    elf.u32(1); elf.u32(3); elf.u32(1); elf.u32(0); elf.u32(2); elf.u32(0);
    uint64_t hash_sz = elf.d.size() - hash_off;

    uint64_t dstr_off = elf.d.size(), dstr_sz = dynstr.d.size();
    elf.raw(dynstr.d.data(), dstr_sz);

    elf.align(64);
    uint64_t ro_off = elf.d.size(), ro_sz = 64;
    uint64_t ro_vaddr = ro_off;
    elf.zpad(64); // kernel descriptor filled below
    uint64_t seg_r_end = elf.d.size();

    elf.align(256);
    uint64_t text_off = elf.d.size();
    uint64_t text_vaddr = ((seg_r_end + 4095u) & ~4095ull) + (text_off & 4095ull);
    if (code) elf.raw(code, csz); else elf.zpad(csz);
    uint32_t nop = (target == GPUKC_TARGET_RDNA2) ? 0xBF800000u : 0xBF9F0000u;
    for (uint32_t o = csz; o < cpad; o += 4) elf.u32(nop);

    elf.align(8);
    uint64_t dyn_off = elf.d.size();
    uint64_t dyn_vaddr = ((text_vaddr + cpad + 4095u) & ~4095ull) + (dyn_off & 4095ull);
    // .dynamic: DT_HASH(4), DT_STRTAB(5), DT_SYMTAB(6), DT_STRSZ(10), DT_SYMENT(11), DT_NULL(0)
    elf.u64(4);  elf.u64(hash_off);
    elf.u64(5);  elf.u64(dstr_off);
    elf.u64(6);  elf.u64(dsym_off);
    elf.u64(10); elf.u64(dstr_sz);
    elf.u64(11); elf.u64(24);
    elf.u64(0);  elf.u64(0);
    uint64_t dyn_sz = elf.d.size() - dyn_off;

    uint64_t shs_off = elf.d.size(), shs_sz = shstr.d.size();
    elf.raw(shstr.d.data(), shs_sz);

    // Fill .dynsym (sym 0=null, sym 1=<ename> FUNC in .text [shndx=6], sym 2=<ename>.kd OBJECT in .rodata [shndx=5])
    Buf ds;
    put_sym(ds, 0, 0, 0, 0, 0, 0);
    put_sym(ds, s_ename,  0x12, 0, 6, text_vaddr, cpad);
    put_sym(ds, s_kdname, 0x11, 0, 5, ro_vaddr, 64);
    std::memcpy(elf.d.data() + dsym_off, ds.d.data(), ds.d.size());

    elf.align(8);
    uint64_t sym_off = elf.d.size(), sym_sz = ds.d.size();
    elf.raw(ds.d.data(), sym_sz);
    uint64_t str_off = elf.d.size(), str_sz = dynstr.d.size();
    elf.raw(dynstr.d.data(), str_sz);

    // Fill 64B amdhsa_kernel_descriptor_t at ro_off
    uint32_t rsrc3 = (target == GPUKC_TARGET_RDNA2) ? 0x00000000u : 0x00000020u;
    uint32_t rsrc1 = ((target == GPUKC_TARGET_RDNA4) ? 0xE00F0000u : 0xE0AF0000u) | (gran & 0x3Fu);
    uint32_t rsrc2 = 0x00001384u; // user_sgpr_count=2, wg_id_x/y/z=1, wi_id=2 (X,Y,Z)
    uint16_t props = 0x0408u;     // kernarg_segment_ptr=1, wavefront_size32=1
    elf.patch32(ro_off + 0x00, lds);
    elf.patch32(ro_off + 0x04, 0);
    elf.patch64(ro_off + 0x08, ksz);
    elf.patch64(ro_off + 0x10, uint64_t(int64_t(text_vaddr) - int64_t(ro_vaddr)));
    elf.patch32(ro_off + 0x2C, rsrc3);
    elf.patch32(ro_off + 0x30, rsrc1);
    elf.patch32(ro_off + 0x34, rsrc2);
    std::memcpy(elf.d.data() + ro_off + 0x38, &props, 2);

    // Write Section Headers (11 sections: NULL + 10)
    elf.align(8);
    uint64_t sh_off = elf.d.size();
    put_shdr(elf, 0,       0, 0, 0,          0,        0,       0, 0, 0,   0);
    put_shdr(elf, sn_note, 7, 2, note_off,   note_off, note_sz, 0, 0, 4,   0);
    put_shdr(elf, sn_dsym, 11,2, dsym_off,   dsym_off, dsym_sz, 4, 1, 8,   24);
    put_shdr(elf, sn_hash, 5, 2, hash_off,   hash_off, hash_sz, 2, 0, 4,   4);
    put_shdr(elf, sn_dstr, 3, 2, dstr_off,   dstr_off, dstr_sz, 0, 0, 1,   0);
    put_shdr(elf, sn_ro,   1, 2, ro_vaddr,   ro_off,   ro_sz,   0, 0, 64,  0);
    put_shdr(elf, sn_text, 1, 6, text_vaddr, text_off, cpad,    0, 0, 256, 0);
    put_shdr(elf, sn_dyn,  6, 3, dyn_vaddr,  dyn_off,  dyn_sz,  4, 0, 8,   16);
    put_shdr(elf, sn_sym,  2, 0, 0,          sym_off,  sym_sz,  9, 1, 8,   24);
    put_shdr(elf, sn_str,  3, 0, 0,          str_off,  str_sz,  0, 0, 1,   0);
    put_shdr(elf, sn_shs,  3, 0, 0,          shs_off,  shs_sz,  0, 0, 1,   0);

    // Write Program Headers
    Buf ph;
    put_phdr(ph, 6, 4, ph_off,   ph_off,     ph_off,     NPH * 56, NPH * 56, 8);
    put_phdr(ph, 1, 4, 0,        0,          0,          seg_r_end, seg_r_end, 4096);
    put_phdr(ph, 1, 5, text_off, text_vaddr, text_vaddr, cpad,     cpad,     4096);
    put_phdr(ph, 1, 6, dyn_off,  dyn_vaddr,  dyn_vaddr,  dyn_sz,   dyn_sz,   4096);
    put_phdr(ph, 2, 6, dyn_off,  dyn_vaddr,  dyn_vaddr,  dyn_sz,   dyn_sz,   8);
    put_phdr(ph, 4, 4, note_off, note_off,   note_off,   note_sz,  note_sz,  4);
    std::memcpy(elf.d.data() + ph_off, ph.d.data(), ph.d.size());

    write_ehdr(elf, 64, 4, 3, 224, ph_off, sh_off, MACH[target], NPH, 11, 10);
    return elf.d;
}

static inline std::vector<uint8_t> build_cubin(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res) {
    const char* ename = (res && res->entry_name[0]) ? res->entry_name : "gpukc_main";
    static constexpr uint32_t SM[5] = {75, 80, 86, 89, 90};
    uint32_t sm = SM[target - GPUKC_TARGET_SM75];
    uint32_t pbase = (target == GPUKC_TARGET_SM90) ? 0x210u : 0x160u;
    uint32_t regs = res ? res->num_regs + 2u : 32u;
    if (regs < 8u) regs = 8u;
    if (regs > 255u) regs = 255u;
    bool has_tma = res && ((res->flags & 2u) != 0);
    bool has_rrc = res && ((res->flags & 4u) != 0);
    uint32_t nt_x = res ? uint32_t(res->max_ntid_x) : 0u;
    uint32_t nt_y = res && res->max_ntid_y ? uint32_t(res->max_ntid_y) : 1u;
    uint32_t nt_z = res && res->max_ntid_z ? uint32_t(res->max_ntid_z) : 1u;
    uint32_t max_ntid = nt_x ? (nt_x * nt_y * nt_z) : 0u;
    uint32_t maxreg_attr = 0x00FFu;
    if (has_rrc && max_ntid >= 128u) {
        uint32_t init_r = (65536u / max_ntid) & ~7u;
        if (init_r > 248u) init_r = 248u;
        regs = init_r; maxreg_attr = init_r;
    }
    uint32_t csz = res ? res->output_bytes : 0u;
    uint32_t cpad = csz ? ((csz + 127u) & ~127u) : 128u;
    uint32_t pbytes = res ? uint32_t(res->param_bytes) : 0u;
    uint32_t np = res ? uint32_t(res->num_params) : 0u;
    uint32_t shbytes = res ? res->shared_bytes : 0u;
    uint32_t nbar = res ? res->num_barriers : 0u;

    std::vector<uint32_t> exits;
    if (code) {
        for (uint32_t off = 0; off + 16 <= csz; off += 16) {
            uint64_t lo; std::memcpy(&lo, code + off, 8);
            if ((lo & 0xFFFull) == 0x94Dull) exits.push_back(off);
        }
    }
    if (exits.empty()) exits.push_back(0);

    std::string s_info = std::string(".nv.info.") + ename;
    std::string s_c0   = std::string(".nv.constant0.") + ename;
    std::string s_txt  = std::string(".text.") + ename;
    std::string s_shm  = std::string(".nv.shared.") + ename;

    Buf shstr; shstr.u8(0);
    uint32_t sn_shs  = shstr.add_str(".shstrtab");
    uint32_t sn_str  = shstr.add_str(".strtab");
    uint32_t sn_sym  = shstr.add_str(".symtab");
    uint32_t sn_tkin = shstr.add_str(".note.nv.tkinfo");
    uint32_t sn_cuin = shstr.add_str(".note.nv.cuinfo");
    uint32_t sn_info = shstr.add_str(".nv.info");
    uint32_t sn_kinfo= shstr.add_str(s_info.c_str());
    uint32_t sn_c0   = shstr.add_str(s_c0.c_str());
    uint32_t sn_txt  = shstr.add_str(s_txt.c_str());
    uint32_t sn_shm  = shstr.add_str(s_shm.c_str());
    uint32_t sn_comp = shstr.add_str(".nv.compat");

    Buf strtab; strtab.u8(0);
    uint32_t st_txt   = strtab.add_str(s_txt.c_str());
    uint32_t st_c0    = strtab.add_str(s_c0.c_str());
    uint32_t st_shm   = strtab.add_str(s_shm.c_str());
    uint32_t st_ename = strtab.add_str(ename);

    // Symtab: [0]=NULL, [1]=.text.<e>(shndx=9), [2]=.nv.constant0.<e>(shndx=8), [3]=.nv.shared.<e>(shndx=10), [4]=<e>(GLOBAL FUNC, shndx=9)
    bool has_shm = (shbytes > 0), is_sm90 = (target == GPUKC_TARGET_SM90);
    uint32_t fn_sym = has_shm ? 4u : 3u;
    Buf sym;
    put_sym(sym, 0,        0,    0,    0, 0, 0);
    put_sym(sym, st_txt,   0x03, 0,    9, 0, 0);
    put_sym(sym, st_c0,    0x03, 0,    8, 0, 0);
    if (has_shm) put_sym(sym, st_shm, 0x03, 0, 10, 0, 0);
    put_sym(sym, st_ename, 0x12, 0x10, 9, 0, cpad);

    Buf tkinfo;
    // Minimal NVIDIA Toolkit Info NOTE (ver=2, tool="gpukc")
    const char tk_str[] = "\0gpukc\0" "12.0\0" "gpukc\0\0";
    uint32_t tk_desc_sz = 24u + uint32_t(sizeof(tk_str));
    uint32_t tk_desc_pad = (tk_desc_sz + 3u) & ~3u;
    tkinfo.u32(12); tkinfo.u32(tk_desc_pad); tkinfo.u32(2000);
    tkinfo.raw("NVIDIA Corp\0", 12);
    tkinfo.u32(2); tkinfo.u32(0); tkinfo.u32(1); tkinfo.u32(7); tkinfo.u32(12); tkinfo.u32(18);
    tkinfo.raw(tk_str, sizeof(tk_str)); tkinfo.zpad(tk_desc_pad - tk_desc_sz);

    Buf cuinfo;
    cuinfo.u32(12); cuinfo.u32(8); cuinfo.u32(1000);
    cuinfo.raw("NVIDIA Corp\0", 12);
    cuinfo.u16(2); cuinfo.u16(uint16_t(sm)); cuinfo.u32(0x78);

    // .nv.info: EIATTR_REGCOUNT, EIATTR_FRAME_SIZE, EIATTR_MIN_STACK_SIZE
    Buf nvinfo;
    nvinfo.u8(4); nvinfo.u8(0x2F); nvinfo.u16(8); nvinfo.u32(fn_sym); nvinfo.u32(regs);
    nvinfo.u8(4); nvinfo.u8(0x11); nvinfo.u16(8); nvinfo.u32(fn_sym); nvinfo.u32(0);
    nvinfo.u8(4); nvinfo.u8(0x12); nvinfo.u16(8); nvinfo.u32(fn_sym); nvinfo.u32(0);

    // .nv.info.<ename>
    Buf kinfo;
    // EIATTR_CUDA_API_VERSION = 12.0 (0x78)
    kinfo.u8(4); kinfo.u8(0x37); kinfo.u16(4); kinfo.u32(0x78);
    // EIATTR_PARAM_CBANK: sym=2 (.nv.constant0), offset=pbase, size=pbytes
    kinfo.u8(4); kinfo.u8(0x0A); kinfo.u16(8); kinfo.u32(2); kinfo.u16(uint16_t(pbase)); kinfo.u16(uint16_t(pbytes));
    // EIATTR_CBANK_PARAM_SIZE
    kinfo.u8(3); kinfo.u8(0x19); kinfo.u16(uint16_t(pbytes));
    // EIATTR_KPARAM_INFO for each param (reverse ordinal matches ptxas)
    for (int i = int(np) - 1; i >= 0; --i) {
        kinfo.u8(4); kinfo.u8(0x17); kinfo.u16(12);
        kinfo.u32(0); kinfo.u16(uint16_t(i)); kinfo.u16(res->params[i].offset);
        uint32_t sz_flags = ((uint32_t(res->params[i].size) & 0x3FFFu) << 18) | (0x1Fu << 12);
        kinfo.u32(sz_flags);
    }
    // EIATTR_MAXREG_COUNT
    kinfo.u8(3); kinfo.u8(0x1B); kinfo.u16(uint16_t(maxreg_attr));
    if (has_rrc) {
        kinfo.u8(3); kinfo.u8(0x5F); kinfo.u16(0x0101u); // EIATTR_MERCURY_ISA_VERSION
        kinfo.u8(1); kinfo.u8(0x54); kinfo.u16(0); // EIATTR_REG_RECONFIG
    }
    if (nt_x) {
        kinfo.u8(4); kinfo.u8(0x05); kinfo.u16(12); // EIATTR_MAX_THREADS
        kinfo.u32(nt_x); kinfo.u32(nt_y); kinfo.u32(nt_z);
    }
    if (has_tma) {
        uint16_t mb = (res && res->mbar_count) ? res->mbar_count : 1u;
        kinfo.u8(3); kinfo.u8(0x38); kinfo.u16(mb); // EIATTR_NUM_MBARRIERS
    }
    if (nbar) { kinfo.u8(2); kinfo.u8(0x4C); kinfo.u8(uint8_t(nbar)); kinfo.u8(0); }
    // EIATTR_EXIT_INSTR_OFFSETS
    kinfo.u8(4); kinfo.u8(0x1C); kinfo.u16(uint16_t(exits.size() * 4u));
    for (uint32_t e : exits) kinfo.u32(e);
    // EIATTR_CRS_STACK_SIZE
    kinfo.u8(4); kinfo.u8(0x1E); kinfo.u16(4); kinfo.u32(0);

    Buf elf;
    elf.zpad(64);
    uint64_t shs_off = elf.d.size(); elf.raw(shstr.d.data(), shstr.d.size());
    uint64_t str_off = elf.d.size(); elf.raw(strtab.d.data(), strtab.d.size());
    elf.align(8);
    uint64_t sym_off = elf.d.size(); elf.raw(sym.d.data(), sym.d.size());
    elf.align(4);
    uint64_t tki_off = elf.d.size(); elf.raw(tkinfo.d.data(), tkinfo.d.size());
    elf.align(4);
    uint64_t cui_off = elf.d.size(); elf.raw(cuinfo.d.data(), cuinfo.d.size());
    elf.align(4);
    uint64_t nvi_off = elf.d.size(); elf.raw(nvinfo.d.data(), nvinfo.d.size());
    elf.align(4);
    uint64_t ki_off  = elf.d.size(); elf.raw(kinfo.d.data(), kinfo.d.size());
    elf.align(4);
    uint64_t c0_off  = elf.d.size(), c0_sz = pbase + pbytes;
    elf.zpad(c0_sz);
    elf.align(128);
    uint64_t txt_off = elf.d.size();
    if (code) elf.raw(code, csz); else elf.zpad(csz);
    for (uint32_t o = csz; o < cpad; o += 16) {
        elf.u64(0x0000000000007918ull);
        elf.u64(0x000FC00000000000ull);
    }
    uint64_t shm_off = elf.d.size();
    uint8_t comp90[36] = {
        0x02,0x09,0x00,0x00, 0x02,0x02,0x01,0x00, 0x02,0x05,0x05,0x00,
        0x03,0x07,0x01,0x01, 0x02,0x03,0x00,0x00, 0x02,0x06,0x01,0x00,
        0x04,0x0b,0x08,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00
    };
    if (res && (res->flags & 7u)) { comp90[2] = 1u; comp90[6] = 4u; } // sm_90a accelerator ISA
    if (has_tma) comp90[18] = 1u; // EICOMPAT_ATTR_INST_TENSORMAP_V1
    elf.align(4);
    uint64_t comp_off = elf.d.size();
    if (is_sm90) elf.raw(comp90, sizeof(comp90));

    // Section headers (10, 11, or 12 sections)
    uint16_t nsec = uint16_t(10u + (has_shm ? 1u : 0u) + (is_sm90 ? 1u : 0u));
    elf.align(8);
    uint64_t sh_off = elf.d.size();
    put_shdr(elf, 0,        0,          0,          0, 0,       0,                0, 0,      0,   0);
    put_shdr(elf, sn_shs,   3,          0,          0, shs_off, shstr.d.size(),   0, 0,      1,   0);
    put_shdr(elf, sn_str,   3,          0,          0, str_off, strtab.d.size(),  0, 0,      1,   0);
    put_shdr(elf, sn_sym,   2,          0,          0, sym_off, sym.d.size(),     2, fn_sym, 8,   24);
    put_shdr(elf, sn_tkin,  7,          0x02000000, 0, tki_off, tkinfo.d.size(),  0, 0,      4,   0);
    put_shdr(elf, sn_cuin,  7,          0x01000000, 0, cui_off, cuinfo.d.size(),  4, 0,      4,   0);
    put_shdr(elf, sn_info,  0x70000000, 0,          0, nvi_off, nvinfo.d.size(),  3, 0,      4,   0);
    put_shdr(elf, sn_kinfo, 0x70000000, 0x40,       0, ki_off,  kinfo.d.size(),   3, 9,      4,   0);
    put_shdr(elf, sn_c0,    1,          0x42,       0, c0_off,  c0_sz,            0, 9,      4,   0);
    put_shdr(elf, sn_txt,   1,          0x06,       0, txt_off, cpad,             3, (regs << 24) | fn_sym, 128, 0);
    if (has_shm) put_shdr(elf, sn_shm, 8, 0x43, 0, shm_off, shbytes, 0, 9, (is_sm90 && has_tma) ? 1024u : 128u, 0);
    if (is_sm90) put_shdr(elf, sn_comp, 0x70000086u, 0, 0, comp_off, sizeof(comp90), 0, 0, 4, 0);

    // Program headers (3 PHDRs, or 4 PHDRs when .nv.shared is present, matching nvcc)
    elf.align(8);
    uint64_t ph_off = elf.d.size();
    uint16_t nph = has_shm ? 4u : 3u;
    uint64_t ph_sz = uint64_t(nph) * 56u;
    uint64_t load_sz = (txt_off - c0_off) + cpad;
    put_phdr(elf, 6, 5, ph_off, 0, 0, ph_sz, ph_sz, 8);
    put_phdr(elf, 1, 5, c0_off, 0, 0, load_sz, load_sz, 8);
    if (has_shm) put_phdr(elf, 1, 6, shm_off, 0, 0, 0, shbytes, 8);
    put_phdr(elf, 1, 5, ph_off, 0, 0, ph_sz, ph_sz, 8);

    write_ehdr(elf, 0x41, 8, 2, 190, ph_off, sh_off, 0x06000004u | (sm << 8), nph, nsec, 1);
    return elf.d;
}

} // namespace gpukc
