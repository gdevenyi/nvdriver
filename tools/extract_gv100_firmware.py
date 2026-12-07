#!/usr/bin/env python3
"""Extract the packed GV100 firmware payloads from the user's 580.178.04 driver.

The original driver carries its signed GPU firmware as packed descriptors in the
kernel object's read-only data. This tool copies the selected descriptors'
stored bytes, unchanged, into one container file that nvidia_rs loads with
request_firmware. It copies data only: no CPU code from the object is used, and
the payloads stay packed exactly as stored.

Container layout, little endian:
  0   magic "NVRSFW01"
  8   u32 version (1), u32 record count
  16  SHA-256 of the source kernel object
  48  records, 64 bytes each:
        u32 descriptor, u32 bundle, u32 tag, u32 decoded_size,
        u32 stored_bytes, u32 flags, u32 offset, u32 reserved,
        SHA-256 of the stored bytes
  ..  stored payload bytes, each 8-byte aligned

`descriptor` and `bundle` are addresses in the project's analysis database and `tag` is
the entry's tag in its tagged bundle; bundle and tag are zero for descriptors
selected directly.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBJECT_CANDIDATES = (
    Path("/usr/src/nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary"),
    Path("/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary"),
)
DEFAULT_OBJECT = next(
    (p for p in DEFAULT_OBJECT_CANDIDATES if p.exists()),
    DEFAULT_OBJECT_CANDIDATES[0],
)
DIGEST = "5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b"
MAGIC = b"NVRSFW01"
GM107_NETLIST_DESCRIPTOR = 0x1147E08
GM107_NETLIST_MAX_BYTES = 0x14000
GM107_NETLIST_MAX_REGIONS = 256
GM107_NETLIST_MAX_BLOCKS = 4096
GM107_NETLIST_MAX_SYMBOLS = 1 << 24
# Falcon HWCFG IMEM capacity field is 8 bits scaled by 256 bytes (`(cap & 0xff) << 8`),
# matching `load_gm107_falcon_dmem_imem` (`src/nvidia/kernel/adapter_start.rs`).
GM107_FALCON_IMEM_MAX_BYTES = 0xFF00
GM107_FALCON_IMEM_REGIONS = (1, 3)
# GM20x ACR HS bundle and unpack limits matching `boot_legacy_acr_hs`
# (`src/nvidia/kernel/adapter_start.rs`).
GM20X_ACR_BUNDLE = 0x11432B8
GM20X_ACR_IMAGE_TAG = 0x23
GM20X_ACR_HEADER_TAG = 0x18
GM20X_ACR_MAX_IMAGE = 24576
GM20X_ACR_IMAGE_MAX_BLOCKS = 1024
GM20X_ACR_IMAGE_MAX_SYMBOLS = 1_000_000
GM20X_ACR_HEADER_MIN_BYTES = 36
GM20X_ACR_HEADER_MAX_BYTES = 64
GM20X_ACR_HEADER_MAX_BLOCKS = 64
GM20X_ACR_HEADER_MAX_SYMBOLS = 4096
# Required GM107 netlist regions and element-size multiples matching
# boot_gm107_gr_nonsecure (src/nvidia/kernel/adapter_start.rs) and
# validate_regions_gm107 (src/nvidia/src/gpu/gr_golden.rs):
#   0: FECS DMEM (4B), 1: FECS IMEM (4B), 2: GPCCS DMEM (4B), 3: GPCCS IMEM (4B),
#   4: sw_bundle_init (8B), 5: sw_ctx_load (12B), 6: sw_non_ctx_load (8B), 7: sw_method_init (8B).
GM107_NETLIST_REQUIRED_REGIONS = (
    (0, 4),
    (1, 4),
    (2, 4),
    (3, 4),
    (4, 8),
    (5, 12),
    (6, 8),
    (7, 8),
)
# Tagged bundles selected for GV100 by the recovered ACR and SEC2 getters.
BUNDLES = (0x11430c8, 0x1141ea0, 0x1141350, 0x1141058, 0x1140830, 0x11407a0, 0x11401d8)
# Descriptors selected directly: netlist, LSF signatures and metadata for FECS
# and GPCCS, their bootloaders and the remaining GV100 candidates on record.
DIRECT = (0x1148528, 0x1148cd8, 0x1148e10, 0x1149410, 0x1149e90, 0x114a568, 0x1149308,
          0x114a460, 0x114a478, 0x114c6f8, 0x114cad0, 0x114fb18, 0x11508b0, 0x11509a0,
          0x1150b50, 0x1150c40, 0x1150d30, 0x1150ef8, 0x1150fb8, 0x11510a8, 0x1151528,
          0x1151618, 0x1151b28, 0x1151be8, 0x1151ca8, 0x1151e28, 0x1152368, 0x1152608,
          0x11545e8)
# Images the original loads on a GV100 that the first 59 records lacked
# (reports/gv100-acr-bootstrap-analysis.json). They follow the earlier records
# so those keep their order, descriptors, bundles and tags.
#   0x1146eb0  OBJBSP+0x260: HS image run on NVDEC in MemorySystem Load
#              (tags 0x23 image, 0x18 layout, 0x31/0x32 patch, 0xd/0xe signatures)
#   0x1146be8  OBJBSP+0x270: the bundle the same step uses instead when bits
#              24:20 of register 0x1180fc are at most 6 (_nv044493rm,
#              _nv018167rm); the traced V100 reads 7 and uses 0x1146eb0
#   0x1143718  PMU LS image (0x23) and its descriptor (0x12)
#   0x1140490  SEC2 LS image (0x23), descriptor (0x12) and signature (0x27)
LATER_BUNDLES = (0x1146eb0, 0x1143718, 0x1140490, 0x1146be8)
#   0x1147220  OBJBSP+0x288: NVDEC LS image
# The three records the WPR image builder reads besides the images
# (tools/check_gpu_wpr_blob_binary.py): the Falcon fields +0x490 and +0x4b0 the
# original fills for NVDEC and +0x4b0 for the PMU.
#   0x11471f0  OBJBSP+0x2c8: NVDEC LS image descriptor (364 bytes)
#   0x1147610  OBJBSP+0x2e8: NVDEC LS signature
#   0x114b138  PMU LS signature
LATER_DIRECT = (0x1147220, 0x11471f0, 0x1147610, 0x114b138)
# The header of the boot loader the PMU launcher _nv052043rm uses for the ACR
# unload image (tools/check_gpu_acr_unload_binary.py): tag 0x12 of the bundle
# 0x11432e0 that the PMU function at +370 (_nv052066rm) returns. Its code
# record, tag 0x23, is descriptor 0x114fb18, already selected directly above.
#   0x114fb00  entry and size of the PMU HS boot loader (24 bytes)
UNLOAD_DIRECT = (0x114fb00,)
# GV100 OBJMSENC (NVENC0..2) non-LS Falcon firmware (OBJMSENC+0x218 / +0x230):
#   0x114acd0  _nv046337rm: NVENC ucode image (110,336 B decoded / 59,630 B stored)
#   0x114ae08  _nv046327rm: NVENC segment header (236 B decoded / 79 B stored)
MSENC_DIRECT = (0x114acd0, 0x114ae08)
# GV100 MINION (NVLink 2.0) Falcon firmware bundle (_nv037963rm -> _nv005900rm bit 3):
#   0x114f3e0  tag 0x23: MINION ucode image (8,448 B decoded / 4,306 B stored)
#   0x114f3f8  tag 0x18: MINION 11-word layout header (44 B decoded / 29 B stored)
MINION_BUNDLES = (0x1143968,)

# Maxwell & Pascal pre-GSP firmware bundles recovered via REA from 580.178.04 nv-kernel.o_binary:
#   GM20x (gm20x.fw): _nv016827rm (0x11432b8 ACR HS), _nv016823rm/_nv016824rm (0x1143200/0x1143248 ACR sigs),
#                     _nv052064rm (0x1143330 PMU HS bl), _nv052095rm/_nv052096rm (0x11437b8/0x1143790 PMU LS)
#   GP100 (gp100.fw): _nv016828rm (0x1143290 ACR HS), _nv016825rm (0x11431b8 ACR sigs),
#                     _nv052065rm (0x1143308 PMU HS bl), _nv052097rm (0x1143740 PMU LS)
#   GP10x (gp10x.fw): _nv016888rm (0x1143150 ACR HS + sigs), _nv052065rm (0x1143308 PMU HS bl),
#                     _nv052098rm (0x1143768 PMU LS)
LEGACY_FAMILY_BUNDLES = {
    "gm20x": (0x11432b8, 0x1143200, 0x1143248, 0x1143330, 0x11437b8, 0x1143790),
    "gp100": (0x1143290, 0x11431b8, 0x1143308, 0x1143740),
    "gp10x": (0x1143150, 0x1143308, 0x1143768, 0x11432e0),  # GP104 Devinit PMU loader
}

# Direct (non-bundled) firmware descriptors required per legacy family:
#   GM107 (`gm20x.fw`): netlist image `0x1147e08` (71,624 B decoded, 32 regions:
#     FECS/GPCCS non-secure DMEM/IMEM + sw_bundle_init + sw_ctx_load + sw_non_ctx_load + sw_method_init).
LEGACY_FAMILY_DIRECT = {
    "gm20x": (0x1147e08,),
}

def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_stat = None
    try:
        existing_stat = os.stat(path)
    except FileNotFoundError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if existing_stat is not None:
            mode = stat.S_IMODE(existing_stat.st_mode)
            try:
                os.chown(tmp, existing_stat.st_uid, existing_stat.st_gid)
            except PermissionError:
                pass
        else:
            mode = 0o644
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _parse_elf_regions(source: bytes):
    e_shoff, = struct.unpack_from("<Q", source, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", source, 58)

    def _sh(idx):
        return struct.unpack_from("<IIQQQQIIQQ", source, e_shoff + idx * e_shentsize)

    shstr_off = _sh(e_shstrndx)[4]
    secs = {}
    for idx in range(e_shnum):
        s = _sh(idx)
        end = source.index(b"\0", shstr_off + s[0])
        secs[source[shstr_off + s[0]:end].decode()] = (idx, s)
    _, symtab = secs[".symtab"]
    sym_off, sym_ent = symtab[4], symtab[9]
    regions = {}
    for name, base in ((".data", 0x00f7e890), (".rodata", 0x0111d660)):
        idx, s = secs[name]
        regions[idx] = (base, source[s[4]:s[4] + s[5]])
    pointers = {}
    for rname, tname in ((".rela.data", ".data"), (".rela.rodata", ".rodata")):
        _, rs = secs[rname]
        tidx, _ = secs[tname]
        tbase = regions[tidx][0]
        for off in range(rs[4], rs[4] + rs[5], rs[9]):
            r_off, r_info, r_add = struct.unpack_from("<QQq", source, off)
            if (r_info & 0xffffffff) == 1:
                r_sym = r_info >> 32
                _, _, _, st_shndx, st_val, _ = struct.unpack_from(
                    "<IBBHQQ", source, sym_off + r_sym * sym_ent
                )
                if st_shndx in regions:
                    pointers[tbase + r_off] = regions[st_shndx][0] + st_val + r_add
    return regions, pointers


def pack_container(recs):
    hdr = 48 + 64 * len(recs)
    pay = bytearray()
    tbl = bytearray()
    for rec in recs:
        while (hdr + len(pay)) % 8:
            pay.append(0)
        rec["offset"] = hdr + len(pay)
        pay += rec["stored"]
        tbl += struct.pack("<8I", rec["descriptor"], rec["bundle"], rec["tag"],
                           rec["decoded_size"], rec["stored_bytes"], rec["flags"],
                           rec["offset"], 0)
        tbl += hashlib.sha256(rec["stored"]).digest()
    return (MAGIC + struct.pack("<II", 1, len(recs)) + bytes.fromhex(DIGEST)
            + bytes(tbl) + bytes(pay))


_DEFLATE_CODE_ORDER = (
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
)
_DEFLATE_LENGTH_BASE = (
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
    67, 83, 99, 115, 131, 163, 195, 227, 258,
)
_DEFLATE_LENGTH_EXTRA = (
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5, 0,
)
_DEFLATE_DISTANCE_BASE = (
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
    769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
)


def _build_huffman_table(lengths: list[int], max_symbols: int):
    if len(lengths) > max_symbols:
        return None
    counts = [0] * 16
    max_bits = 0
    for length in lengths:
        if length < 0 or length > 15:
            return None
        if length != 0:
            counts[length] += 1
            if length > max_bits:
                max_bits = length
    first = [0] * 16
    offset = [0] * 16
    code = 0
    position = 0
    for bits in range(1, 16):
        code = (code + counts[bits - 1]) << 1
        if code + counts[bits] > (1 << bits):
            return None
        first[bits] = code
        offset[bits] = position
        position += counts[bits]
    lookup = {}
    next_code = first[:]
    for sym, length in enumerate(lengths):
        if length != 0:
            lookup[(length, next_code[length])] = sym
            next_code[length] += 1
    return (max_bits, lookup)


def _inflate_bounded(
    stored: bytes, expected_size: int, max_blocks: int, max_symbols: int
) -> bytes | None:
    """Raw-DEFLATE decoder mirroring `src/nvidia/src/gpu/firmware_unpack.rs` exact budgets."""
    if expected_size <= 0:
        return None
    total_bits = len(stored) * 8
    pos = 0
    symbols = 0
    out = bytearray()

    def take(n: int) -> int | None:
        nonlocal pos
        if pos + n > total_bits:
            return None
        val = 0
        for bit in range(n):
            b = stored[pos >> 3]
            val |= ((b >> (pos & 7)) & 1) << bit
            pos += 1
        return val

    def decode_sym(table) -> int | None:
        nonlocal pos
        max_bits, lookup = table
        code = 0
        for bits in range(1, max_bits + 1):
            if pos >= total_bits:
                return None
            b = stored[pos >> 3]
            code = (code << 1) | ((b >> (pos & 7)) & 1)
            pos += 1
            sym = lookup.get((bits, code))
            if sym is not None:
                return sym
        return None

    fixed_lit = None
    fixed_dist = None

    for _ in range(max_blocks):
        final_bit = take(1)
        btype = take(2)
        if final_bit is None or btype is None:
            return None
        if btype == 0:
            pos = (pos + 7) & ~7
            length = take(16)
            inverse = take(16)
            if length is None or inverse is None or length != (inverse ^ 0xFFFF):
                return None
            if symbols + length > max_symbols:
                return None
            byte_pos = pos >> 3
            if byte_pos + length > len(stored) or len(out) + length > expected_size:
                return None
            out.extend(stored[byte_pos:byte_pos + length])
            pos += length * 8
            symbols += length
        elif btype in (1, 2):
            if btype == 1:
                if fixed_lit is None:
                    lit_lens = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8
                    fixed_lit = _build_huffman_table(lit_lens, 288)
                    fixed_dist = _build_huffman_table([5] * 32, 32)
                lit_table, dist_table = fixed_lit, fixed_dist
            else:
                hlit = take(5)
                hdist = take(5)
                hclen = take(4)
                if hlit is None or hdist is None or hclen is None:
                    return None
                literals = hlit + 257
                distances = hdist + 1
                codes = hclen + 4
                if literals > 286:
                    return None
                cl_lens = [0] * 19
                for idx in range(codes):
                    v = take(3)
                    if v is None:
                        return None
                    cl_lens[_DEFLATE_CODE_ORDER[idx]] = v
                cl_table = _build_huffman_table(cl_lens, 19)
                if cl_table is None:
                    return None
                total = literals + distances
                lengths = [0] * total
                index = 0
                while index < total:
                    sym = decode_sym(cl_table)
                    if sym is None:
                        return None
                    if sym <= 15:
                        val, cnt = sym, 1
                    elif sym == 16:
                        if index == 0:
                            return None
                        extra = take(2)
                        if extra is None:
                            return None
                        val, cnt = lengths[index - 1], extra + 3
                    elif sym == 17:
                        extra = take(3)
                        if extra is None:
                            return None
                        val, cnt = 0, extra + 3
                    elif sym == 18:
                        extra = take(7)
                        if extra is None:
                            return None
                        val, cnt = 0, extra + 11
                    else:
                        return None
                    if index + cnt > total:
                        return None
                    for k in range(index, index + cnt):
                        lengths[k] = val
                    index += cnt
                if lengths[256] == 0:
                    return None
                lit_table = _build_huffman_table(lengths[:literals], 288)
                dist_table = _build_huffman_table(lengths[literals:total], 32)
                if lit_table is None or dist_table is None:
                    return None

            while True:
                if symbols >= max_symbols:
                    return None
                symbols += 1
                sym = decode_sym(lit_table)
                if sym is None:
                    return None
                if sym < 256:
                    if len(out) >= expected_size:
                        return None
                    out.append(sym)
                elif sym == 256:
                    break
                elif sym <= 285:
                    lidx = sym - 257
                    lextra = take(_DEFLATE_LENGTH_EXTRA[lidx])
                    if lextra is None:
                        return None
                    length = _DEFLATE_LENGTH_BASE[lidx] + lextra
                    dcode = decode_sym(dist_table)
                    if dcode is None or dcode >= 30:
                        return None
                    dextra_bits = 0 if dcode < 4 else (dcode // 2 - 1)
                    dextra = take(dextra_bits)
                    if dextra is None:
                        return None
                    distance = _DEFLATE_DISTANCE_BASE[dcode] + dextra
                    if distance > len(out) or distance > 32768 or len(out) + length > expected_size:
                        return None
                    if distance >= length:
                        start = len(out) - distance
                        out.extend(out[start:start + length])
                    else:
                        for _ in range(length):
                            out.append(out[-distance])
                else:
                    return None
        else:
            return None

        if final_bit:
            if len(out) != expected_size:
                return None
            return bytes(out)
    return None


def _decode_record_bounded(
    stored: bytes,
    decoded_size: int,
    flags: int,
    max_output: int,
    max_blocks: int,
    max_symbols: int,
) -> bytes | None:
    if decoded_size <= 0 or decoded_size > max_output:
        return None
    if (flags & 1) == 0:
        if len(stored) != decoded_size:
            return None
        return stored
    return _inflate_bounded(stored, decoded_size, max_blocks, max_symbols)


def _parse_pack_records(path: Path):
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 48 or data[:8] != MAGIC:
        return None
    version, count = struct.unpack_from("<II", data, 8)
    if version != 1 or count == 0 or count > 4096 or data[16:48] != bytes.fromhex(DIGEST):
        return None
    table_end = 48 + 64 * count
    if table_end > len(data):
        return None
    seen = set()
    records = []
    for index in range(count):
        base = 48 + 64 * index
        desc, bundle, tag, decoded_size, stored_bytes, flags, offset, _rsvd = (
            struct.unpack_from("<8I", data, base)
        )
        if desc in seen:
            return None
        seen.add(desc)
        if offset < table_end or offset + stored_bytes > len(data):
            return None
        if (flags & 1) == 0 and decoded_size != stored_bytes:
            return None
        records.append((
            desc, bundle, tag, decoded_size, stored_bytes, flags,
            data[offset:offset + stored_bytes], data[base + 32:base + 64],
        ))
    return records


def validate_gm107_netlist(decoded: bytes) -> bool:
    """Validate decoded GM107 netlist header, region bounds, IMEM cap, and required regions."""
    if len(decoded) < 8 or len(decoded) > GM107_NETLIST_MAX_BYTES:
        return False
    _word0, count = struct.unpack_from("<II", decoded, 0)
    if count > GM107_NETLIST_MAX_REGIONS:
        return False
    header_end = 8 + count * 12
    if header_end > len(decoded):
        return False
    first_sizes = {}
    for index in range(count):
        entry = 8 + index * 12
        region_id, region_size, region_offset = struct.unpack_from("<III", decoded, entry)
        if region_offset + region_size > len(decoded):
            return False
        if region_id not in first_sizes:
            first_sizes[region_id] = region_size
    for region_id, align in GM107_NETLIST_REQUIRED_REGIONS:
        size = first_sizes.get(region_id)
        if size is None:
            return False
        if region_id in GM107_FALCON_IMEM_REGIONS:
            # The loaders upload complete words from the IMEM region.
            size -= size % 4
            if size > GM107_FALCON_IMEM_MAX_BYTES:
                return False
        if size == 0 or (size % align) != 0:
            return False
    return True


def pack_has_descriptor(path: Path, target_descriptor: int) -> bool:
    records = _parse_pack_records(path)
    if records is None:
        return False
    for desc, _bundle, _tag, decoded_size, _stored_bytes, flags, stored, expected_sha in records:
        if desc != target_descriptor:
            continue
        if hashlib.sha256(stored).digest() != expected_sha:
            return False
        if target_descriptor == GM107_NETLIST_DESCRIPTOR:
            decoded = _decode_record_bounded(
                stored,
                decoded_size,
                flags,
                GM107_NETLIST_MAX_BYTES,
                GM107_NETLIST_MAX_BLOCKS,
                GM107_NETLIST_MAX_SYMBOLS,
            )
            if decoded is None or not validate_gm107_netlist(decoded):
                return False
        return True
    return False


def pack_has_valid_gm107_netlist(path: Path) -> bool:
    return pack_has_descriptor(path, GM107_NETLIST_DESCRIPTOR)


def pack_has_valid_gm20x_acr(path: Path) -> bool:
    """Validate that `path` carries usable GM20x ACR HS image (tag 0x23) and header (tag 0x18)."""
    records = _parse_pack_records(path)
    if records is None:
        return False
    img_rec = None
    hdr_rec = None
    for rec in records:
        _desc, bundle, tag, *_rest = rec
        if bundle != GM20X_ACR_BUNDLE:
            continue
        if tag == GM20X_ACR_IMAGE_TAG and img_rec is None:
            img_rec = rec
        elif tag == GM20X_ACR_HEADER_TAG and hdr_rec is None:
            hdr_rec = rec
    if img_rec is None or hdr_rec is None:
        return False
    _d, _b, _t, img_decoded_size, _sb, img_flags, img_stored, img_sha = img_rec
    _d, _b, _t, hdr_decoded_size, _sb, hdr_flags, hdr_stored, hdr_sha = hdr_rec
    if hashlib.sha256(img_stored).digest() != img_sha:
        return False
    if hashlib.sha256(hdr_stored).digest() != hdr_sha:
        return False
    img_bytes = _decode_record_bounded(
        img_stored,
        img_decoded_size,
        img_flags,
        GM20X_ACR_MAX_IMAGE,
        GM20X_ACR_IMAGE_MAX_BLOCKS,
        GM20X_ACR_IMAGE_MAX_SYMBOLS,
    )
    hdr_bytes = _decode_record_bounded(
        hdr_stored,
        hdr_decoded_size,
        hdr_flags,
        GM20X_ACR_HEADER_MAX_BYTES,
        GM20X_ACR_HEADER_MAX_BLOCKS,
        GM20X_ACR_HEADER_MAX_SYMBOLS,
    )
    if img_bytes is None or hdr_bytes is None or len(hdr_bytes) < GM20X_ACR_HEADER_MIN_BYTES:
        return False
    os_code_off, os_code_sz, os_data_off, os_data_sz, _num_apps, app_code_off, app_code_sz = (
        struct.unpack_from("<7I", hdr_bytes, 0)
    )
    img_len = len(img_bytes)
    if (
        (os_code_sz % 4) != 0
        or (os_data_sz % 4) != 0
        or (app_code_sz % 4) != 0
        or os_code_off + os_code_sz > img_len
        or os_data_off + os_data_sz > img_len
        or app_code_off + app_code_sz > img_len
    ):
        return False
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--rm-object", type=Path, default=DEFAULT_OBJECT)
    parser.add_argument("--family", choices=("gv100", "gm20x", "gp100", "gp10x", "all"),
                        default="gv100",
                        help="target firmware family to extract (default: gv100; 'all' extracts gv100+gm20x+gp100+gp10x)")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "target/firmware/nvidia-rs/580.178.04/gv100.fw")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "reports/gv100-firmware-pack.json")
    parser.add_argument("--check", action="store_true",
                        help="fail if the existing container or manifest would change")
    parser.add_argument("--has-descriptor", nargs=2, metavar=("PACK", "DESCRIPTOR"),
                        help="exit 0 if PACK is a valid container holding DESCRIPTOR (hex or decimal), else 1")
    parser.add_argument("--validate-gm107-netlist", metavar="PACK",
                        help="exit 0 if PACK is a valid container holding a usable GM107 netlist (0x1147e08), else 1")
    parser.add_argument("--validate-gm20x-acr", metavar="PACK",
                        help="exit 0 if PACK is a valid container holding usable GM20x ACR HS records (bundle 0x11432b8), else 1")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    arguments = parse_args(argv)
    if arguments.validate_gm107_netlist is not None:
        return 0 if pack_has_valid_gm107_netlist(Path(arguments.validate_gm107_netlist)) else 1
    if arguments.validate_gm20x_acr is not None:
        return 0 if pack_has_valid_gm20x_acr(Path(arguments.validate_gm20x_acr)) else 1
    if arguments.has_descriptor is not None:
        pack_path = Path(arguments.has_descriptor[0])
        try:
            desc_id = int(arguments.has_descriptor[1], 0)
        except ValueError:
            return 1
        return 0 if pack_has_descriptor(pack_path, desc_id) else 1
    if not arguments.rm_object.is_file():
        raise SystemExit(
            f"kernel object not found: {arguments.rm_object}\n"
            "Pass --rm-object /path/to/580.178.04/nvidia/nv-kernel.o_binary"
        )
    source = arguments.rm_object.read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise SystemExit("the kernel object is not the 580.178.04 build this list was recovered from")
    regions, pointers = _parse_elf_regions(source)

    def read(address, length):
        for base, data in regions.values():
            if base <= address and address + length <= base + len(data):
                return bytes(data[address - base:address - base + length])
        raise SystemExit(f"{address:#x}+{length:#x} is outside the object's data sections")

    def word(address):
        return struct.unpack("<I", read(address, 4))[0]

    def descriptor(offset, bundle=0, tag=0):
        decoded_size, stored_bytes = word(offset), word(offset + 4)
        flags = word(offset + 0x10)
        stored = read(pointers[offset + 8], stored_bytes)
        if flags & 1:
            inflater = zlib.decompressobj(-15)
            decoded = inflater.decompress(stored)
            consumed = stored_bytes - len(inflater.unused_data)
        else:
            decoded, consumed = stored, stored_bytes
        # The original pads primary outputs to 256 bytes; only the prefix is produced here.
        if len(decoded) > decoded_size:
            raise SystemExit(f"descriptor {offset:#x} decodes past its declared size")
        return {"descriptor": offset, "bundle": bundle, "tag": tag, "decoded_size": decoded_size,
                "stored_bytes": stored_bytes, "flags": flags, "stored": stored,
                "consumed": consumed, "produced": len(decoded),
                "decoded_sha256": hashlib.sha256(decoded).hexdigest()}

    records = []
    seen = {}
    for bundle in BUNDLES:
        for index in range(word(bundle)):
            entry = bundle + 8 + 16 * index
            record = descriptor(pointers[entry + 8], bundle, word(entry))
            records.append(record)
            seen[record["descriptor"]] = record
    for offset in DIRECT:
        if offset not in seen:
            records.append(descriptor(offset))
            seen[offset] = records[-1]
    for bundle in LATER_BUNDLES:
        for index in range(word(bundle)):
            entry = bundle + 8 + 16 * index
            if pointers[entry + 8] in seen:
                raise SystemExit(f"bundle {bundle:#x} repeats descriptor {pointers[entry + 8]:#x}")
            records.append(descriptor(pointers[entry + 8], bundle, word(entry)))
            seen[records[-1]["descriptor"]] = records[-1]
    for offset in LATER_DIRECT:
        if offset in seen:
            raise SystemExit(f"descriptor {offset:#x} is already selected")
        records.append(descriptor(offset))
        seen[offset] = records[-1]

    for offset in UNLOAD_DIRECT:
        if offset in seen:
            raise SystemExit(f"descriptor {offset:#x} is already selected")
        records.append(descriptor(offset))
        seen[offset] = records[-1]
    for offset in MSENC_DIRECT:
        if offset in seen:
            raise SystemExit(f"descriptor {offset:#x} is already selected")
        records.append(descriptor(offset))
        seen[offset] = records[-1]
    for bundle in MINION_BUNDLES:
        for index in range(word(bundle)):
            entry = bundle + 8 + 16 * index
            if pointers[entry + 8] in seen:
                raise SystemExit(f"bundle {bundle:#x} repeats descriptor {pointers[entry + 8]:#x}")
            records.append(descriptor(pointers[entry + 8], bundle, word(entry)))
            seen[records[-1]["descriptor"]] = records[-1]
    if [pointers[0x11432e0 + 8 + 16 * index + 8] for index in range(word(0x11432e0))] != [
            0x114fb00, 0x114fb18] or [word(0x11432e0 + 8 + 16 * index) for index in range(2)] != [
                0x12, 0x23]:
        raise SystemExit("bundle 0x11432e0 is not the PMU boot loader pair")

    container = pack_container(records)
    manifest = {
        "source_sha256": DIGEST,
        "container": "nvidia-rs/580.178.04/gv100.fw",
        "container_bytes": len(container),
        "container_sha256": hashlib.sha256(container).hexdigest(),
        "previous_container": {
            "records": 59, "bytes": 93476,
            "sha256": "d0cc11446bf4c2422a47845216535f001fa51b868f541d54d9fbd3fbf28cb4e6",
            "note": "Container before the NVDEC HS (both bundles), NVDEC LS, PMU LS and SEC2 LS records were "
                    "appended. Its 59 records are the first 59 of this one with the same "
                    "descriptor, bundle, tag, sizes, flags and stored hashes; only their payload "
                    "offsets moved because the record table grew.",
        },
        "container_of_77_records": {
            "records": 77, "bytes": 407461,
            "sha256": "e4609de4e540648ac2c008d953229f952c9fdae984fb4dc11a76e0e5afa8d8f3",
            "note": "Container before the NVDEC LS descriptor, the NVDEC LS signature and the PMU LS "
                    "signature were appended for the WPR image builder. Its 77 records are the "
                    "first 77 of this one, unchanged except for their payload offsets.",
        },
        "container_of_80_records": {
            "records": 80, "bytes": 408216,
            "sha256": "949c532bc7579b7c1b2c57741f34019fea48967b4456f2a3a6aae0b6b5dd741a",
            "note": "Container before the header of the PMU HS boot loader (descriptor 0x114fb00) "
                    "was appended for the ACR unload. Its 80 records are the first 80 of this one, "
                    "unchanged except for their payload offsets.",
        },
        "scope": "Stored bytes of the selected packed firmware descriptors, copied unchanged from "
                 "the original kernel object's read-only data. Payloads remain packed and their "
                 "authenticity is established only by the GPU.",
        "records": [{key: (f"{value:#x}" if key in ("descriptor", "bundle", "tag", "flags") else value)
                     for key, value in record.items() if key != "stored"}
                    | {"stored_sha256": hashlib.sha256(record["stored"]).hexdigest()}
                    for record in records],
    }
    manifest_text = json.dumps(manifest, indent=1) + "\n"

    def build_legacy_pack(family_name):
        fam_records = []
        fam_seen = {}
        for bundle in LEGACY_FAMILY_BUNDLES[family_name]:
            for index in range(word(bundle)):
                entry = bundle + 8 + 16 * index
                desc_addr = pointers[entry + 8]
                if desc_addr in fam_seen:
                    continue
                rec = descriptor(desc_addr, bundle, word(entry))
                fam_records.append(rec)
                fam_seen[desc_addr] = rec
        for desc_addr in LEGACY_FAMILY_DIRECT.get(family_name, ()):
            if desc_addr in fam_seen:
                continue
            rec = descriptor(desc_addr)
            fam_records.append(rec)
            fam_seen[desc_addr] = rec
        blob = pack_container(fam_records)
        out_path = arguments.out.parent / f"{family_name}.fw"
        if arguments.check:
            if not out_path.exists() or out_path.read_bytes() != blob:
                raise SystemExit(f"the {family_name}.fw firmware container is missing or stale: {out_path}")
        else:
            _atomic_write_bytes(out_path, blob)
        print(f"{family_name}.fw: {len(fam_records)} records, {len(blob)} bytes, "
              f"sha256 {hashlib.sha256(blob).hexdigest()}")

    if arguments.family in ("gv100", "all"):
        if arguments.check:
            if (not arguments.out.exists() or arguments.out.read_bytes() != container
                    or not arguments.manifest.exists()
                    or arguments.manifest.read_text() != manifest_text):
                raise SystemExit("the firmware container or manifest is stale")
        else:
            _atomic_write_bytes(arguments.out, container)
            _atomic_write_bytes(arguments.manifest, manifest_text.encode("utf-8"))
        print(f"{len(records)} records, {len(container)} bytes, sha256 {manifest['container_sha256']}")

    if arguments.family == "all":
        for fam in ("gm20x", "gp100", "gp10x"):
            build_legacy_pack(fam)
    elif arguments.family in LEGACY_FAMILY_BUNDLES:
        build_legacy_pack(arguments.family)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
