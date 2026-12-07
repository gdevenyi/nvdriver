#!/usr/bin/env python3
"""Offline tests for development scripts and the GV100 firmware extractor."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

REPO = Path(__file__).resolve().parents[2]
STOCK_OBJ = Path("/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary")


class TestDevLoopScripts(unittest.TestCase):
    def test_shell_syntax_valid(self):
        for rel in ("tools/dev_mode.sh", "tools/dev_health.sh", "tools/dev_reload.sh"):
            proc = subprocess.run(["sh", "-n", str(REPO / rel)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{rel} syntax error: {proc.stderr}")

    def test_dev_mode_and_health_reject_bad_args(self):
        for cmd in (
            ["sh", str(REPO / "tools/dev_mode.sh"), "bogus"],
            ["sh", str(REPO / "tools/dev_mode.sh"), "status", "extra"],
            ["sh", str(REPO / "tools/dev_health.sh"), "bogus"],
            ["sh", str(REPO / "tools/dev_health.sh"), "pre", "extra"],
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, f"expected exit 2 for {cmd}, got {proc.returncode}")

    def test_dev_reload_rejects_malformed_and_missing_bdf(self):
        for bad_bdf in ("", "0000:01:00.0/../../x", "ZZZZ:01:00.0", "0000:ff:1f.7"):
            env = os.environ.copy()
            env["NV_RS_DEV_RELOAD_BDF"] = bad_bdf
            proc = subprocess.run(
                ["sh", str(REPO / "tools/dev_reload.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2, f"expected exit 2 for BDF={bad_bdf!r}")


class TestBindDevNodesArguments(unittest.TestCase):
    def run_script(self, args):
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dev", "sys", "proc", "bin"):
                (root / name).mkdir()
            # Redirect fixed device paths and trap commands so regressions cannot
            # touch host devices. The stub makes an accidental --unbind observable.
            source = (REPO / "tools/bind_dev_nodes.sh").read_text()
            for name in ("dev", "sys", "proc"):
                source = source.replace(f"/{name}/", f"{root}/{name}/")
            script = root / "bind_dev_nodes.sh"
            script.write_text(source)
            (root / "dev/nvidiactl").touch()
            log = root / "commands.log"
            for name in ("mountpoint", "mount", "umount", "mknod", "rm", "rmdir",
                         "mkdir", "touch", "stat", "grep", "awk", "cat"):
                command = root / "bin" / name
                command.write_text(
                    '#!/bin/sh\n'
                    'printf "%s\\n" "${0##*/} $*" >> "$NODE_COMMAND_LOG"\n'
                    'exit 97\n'
                )
                command.chmod(0o755)
            env = os.environ.copy()
            env.update(PATH=str(root / "bin"), NODE_COMMAND_LOG=str(log))
            proc = subprocess.run(
                [bash, str(script), *args],
                env=env, capture_output=True, text=True, timeout=5,
            )
            return proc, log.read_text() if log.exists() else ""

    def test_rejects_invalid_arguments_before_device_operations(self):
        for args in (
            ["--bind", "extra"], ["--unbind", "--help"], ["--unbind", "extra"],
            ["--help", "extra"], ["-h", "extra"], ["--bogus"], [""],
        ):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("Usage:", proc.stderr)
                self.assertEqual(calls, "")

    def test_help_exits_before_device_checks(self):
        for args in (["--help"], ["-h"]):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("Usage:", proc.stdout)
                self.assertEqual(proc.stderr, "")
                self.assertEqual(calls, "")

    def test_default_mode_remains_bind(self):
        for args in ([], ["--bind"]):
            with self.subTest(args=args):
                proc, calls = self.run_script(args)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("nvidia-rs-rmapi-ctl not found", proc.stderr)
                self.assertEqual(calls, "")


class TestExtractGv100Firmware(unittest.TestCase):
    def test_atomic_write_sets_readable_mode_and_preserves_existing_metadata(self):
        spec = importlib.util.spec_from_file_location(
            "extract_gv100_firmware", REPO / "tools/extract_gv100_firmware.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            mod._atomic_write_bytes(p, b"first\n")
            self.assertEqual(p.read_bytes(), b"first\n")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)

            p.chmod(0o640)
            st_before = p.stat()
            with mock.patch.object(mod.os, "chown", wraps=mod.os.chown) as chown_mock:
                mod._atomic_write_bytes(p, b"second\n")
            self.assertEqual(p.read_bytes(), b"second\n")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o640)
            chown_mock.assert_called_once()
            self.assertEqual(chown_mock.call_args.args[1:], (st_before.st_uid, st_before.st_gid))

    def test_missing_rm_object_gives_clean_error(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
             "--rm-object", "/nonexistent/nv-kernel.o_binary"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("kernel object not found", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_legacy_family_check_mode_does_not_write_and_detects_staleness(self):
        if not STOCK_OBJ.is_file():
            self.skipTest("580.178.04 nv-kernel.o_binary not present on host")
        with tempfile.TemporaryDirectory() as td:
            out_gv = Path(td) / "gv100.fw"
            out_gm = Path(td) / "gm20x.fw"
            manifest = Path(td) / "gv100.json"

            # --check on missing gm20x.fw must fail and NOT create gm20x.fw
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_gm.exists(), "--check must never write gm20x.fw")

            # Extract gm20x.fw, then --check must pass
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_gm.is_file())

            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # Corrupt one byte -> --check must fail
            data = bytearray(out_gm.read_bytes())
            data[-1] ^= 0xff
            out_gm.write_bytes(bytes(data))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--rm-object", str(STOCK_OBJ), "--family", "gm20x",
                 "--out", str(out_gv), "--manifest", str(manifest), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_validate_gm107_netlist_matches_kernel_layout_checks(self):
        spec = importlib.util.spec_from_file_location(
            "extract_gv100_firmware", REPO / "tools/extract_gv100_firmware.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def build_netlist(region_specs):
            hdr = bytearray(struct.pack("<II", 0, len(region_specs)))
            data = bytearray()
            base = 8 + 12 * len(region_specs)
            for rid, payload, explicit_offset in region_specs:
                off = base + len(data) if explicit_offset is None else explicit_offset
                hdr += struct.pack("<III", rid, len(payload), off)
                if explicit_offset is None:
                    data += payload
            return bytes(hdr + data)

        def valid_specs():
            return [
                (0, b"\x11" * 4, None),
                (1, b"\x22" * 4, None),
                (2, b"\x33" * 4, None),
                (3, b"\x44" * 4, None),
                (4, b"\x55" * 8, None),
                (5, b"\x66" * 12, None),
                (6, b"\x77" * 8, None),
                (7, b"\x88" * 8, None),
            ]

        def write_pack(td: Path, name: str, payload: bytes, compressed: bool = False) -> Path:
            if compressed:
                comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
                stored = comp.compress(payload) + comp.flush()
                flags = 1
            else:
                stored = payload
                flags = 0
            blob = mod.pack_container([{
                "descriptor": mod.GM107_NETLIST_DESCRIPTOR,
                "bundle": 0,
                "tag": 0,
                "decoded_size": len(payload),
                "stored_bytes": len(stored),
                "flags": flags,
                "stored": stored,
            }])
            p = td / name
            p.write_bytes(blob)
            return p

        valid_payload = build_netlist(valid_specs())
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            # Valid uncompressed and compressed netlists pass both helper and CLI flags.
            p_raw = write_pack(td, "valid_raw.fw", valid_payload, compressed=False)
            p_cmp = write_pack(td, "valid_cmp.fw", valid_payload, compressed=True)
            self.assertTrue(mod.pack_has_valid_gm107_netlist(p_raw))
            self.assertTrue(mod.pack_has_valid_gm107_netlist(p_cmp))
            for p in (p_raw, p_cmp):
                proc = subprocess.run(
                    [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                     "--validate-gm107-netlist", str(p)],
                    capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            # < 8 bytes fails.
            p_short = write_pack(td, "short.fw", b"\x00" * 7)
            self.assertFalse(mod.pack_has_valid_gm107_netlist(p_short))

            # region_count > 256 fails (even if payload is large enough to hold table).
            too_many = struct.pack("<II", 0, 257) + b"\x00" * (257 * 12)
            p_many = write_pack(td, "many.fw", too_many)
            self.assertFalse(mod.pack_has_valid_gm107_netlist(p_many))

            # Out-of-bounds region fails (uncompressed and compressed).
            oob_specs = valid_specs()
            oob_specs[0] = (0, b"\x11" * 4, 0x10000)
            oob_payload = build_netlist(oob_specs)
            self.assertFalse(mod.pack_has_valid_gm107_netlist(write_pack(td, "oob_raw.fw", oob_payload, False)))
            self.assertFalse(mod.pack_has_valid_gm107_netlist(write_pack(td, "oob_cmp.fw", oob_payload, True)))

            # Missing any required region (0..7) fails.
            for drop_id in range(8):
                missing_specs = [s for s in valid_specs() if s[0] != drop_id]
                p_miss = write_pack(td, f"miss_{drop_id}.fw", build_netlist(missing_specs))
                self.assertFalse(mod.pack_has_valid_gm107_netlist(p_miss), f"missing region {drop_id} should fail")

            # Misaligned required region (sw_ctx_load not multiple of 12) fails, including compressed.
            bad_align = valid_specs()
            bad_align[5] = (5, b"\x66" * 8, None)
            bad_align_payload = build_netlist(bad_align)
            self.assertFalse(mod.pack_has_valid_gm107_netlist(write_pack(td, "align_raw.fw", bad_align_payload, False)))
            p_align_cmp = write_pack(td, "align_cmp.fw", bad_align_payload, True)
            self.assertFalse(mod.pack_has_valid_gm107_netlist(p_align_cmp))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--validate-gm107-netlist", str(p_align_cmp)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)

            # Empty/non-netlist 32-byte dummy payload fails (both compressed and uncompressed).
            self.assertFalse(mod.pack_has_valid_gm107_netlist(write_pack(td, "dummy_raw.fw", b"\x02" * 32, False)))
            self.assertFalse(mod.pack_has_valid_gm107_netlist(write_pack(td, "dummy_cmp.fw", b"\x02" * 32, True)))

            # The stock GPCCS IMEM region has 0x245d bytes. Only complete words are uploaded.
            gpccs_tail = valid_specs()
            gpccs_tail[3] = (3, b"\x44" * 0x245D, None)
            self.assertTrue(
                mod.pack_has_valid_gm107_netlist(
                    write_pack(td, "gpccs_tail.fw", build_netlist(gpccs_tail), True)
                )
            )
            gpccs_tail[3] = (3, b"\x44" * 3, None)
            self.assertFalse(
                mod.pack_has_valid_gm107_netlist(
                    write_pack(td, "gpccs_no_word.fw", build_netlist(gpccs_tail), True)
                )
            )

            # Falcon IMEM regions (1 = FECS IMEM, 3 = GPCCS IMEM): 0xff00 fits hardware cap,
            # while 0xff04 exceeds the 8-bit*256 HWCFG capacity field and must be rejected.
            for imem_region in (1, 3):
                ok_specs = valid_specs()
                ok_specs[imem_region] = (imem_region, b"\xaa" * 0xFF00, None)
                self.assertTrue(
                    mod.pack_has_valid_gm107_netlist(
                        write_pack(td, f"imem_ok_{imem_region}.fw", build_netlist(ok_specs), True)
                    ),
                    f"region {imem_region} at 0xff00 should pass",
                )
                bad_specs = valid_specs()
                bad_specs[imem_region] = (imem_region, b"\xaa" * 0xFF04, None)
                self.assertFalse(
                    mod.pack_has_valid_gm107_netlist(
                        write_pack(td, f"imem_bad_{imem_region}.fw", build_netlist(bad_specs), True)
                    ),
                    f"region {imem_region} at 0xff04 should fail",
                )

            # Compressed DEFLATE block budget matches kernel's 4096-block limit:
            # 4096 stored blocks pass, 4097 stored blocks fail even though zlib accepts them.
            def make_n_block_deflate(payload: bytes, blocks: int) -> bytes:
                empty_stored = b"\x00\x00\x00\xff\xff"
                final_hdr = struct.pack("<BHH", 0x01, len(payload), len(payload) ^ 0xFFFF)
                return empty_stored * (blocks - 1) + final_hdr + payload

            def write_raw_stored_pack(name: str, decoded_len: int, stored: bytes) -> Path:
                blob = mod.pack_container([{
                    "descriptor": mod.GM107_NETLIST_DESCRIPTOR,
                    "bundle": 0,
                    "tag": 0,
                    "decoded_size": decoded_len,
                    "stored_bytes": len(stored),
                    "flags": 1,
                    "stored": stored,
                }])
                p = td / name
                p.write_bytes(blob)
                return p

            stored_4096 = make_n_block_deflate(valid_payload, 4096)
            stored_4097 = make_n_block_deflate(valid_payload, 4097)
            self.assertEqual(zlib.decompressobj(-15).decompress(stored_4097), valid_payload)
            self.assertTrue(
                mod.pack_has_valid_gm107_netlist(
                    write_raw_stored_pack("blocks_4096.fw", len(valid_payload), stored_4096)
                )
            )
            p_4097 = write_raw_stored_pack("blocks_4097.fw", len(valid_payload), stored_4097)
            self.assertFalse(mod.pack_has_valid_gm107_netlist(p_4097))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--validate-gm107-netlist", str(p_4097)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)

            # GM20x ACR validation (`--validate-gm20x-acr`): valid raw/compressed pass,
            # missing header, out-of-bounds segment, or over-budget block count fail.
            acr_img = b"\x33" * 256
            acr_hdr = struct.pack("<9I", 0, 64, 64, 64, 1, 128, 64, 0, 0)
            comp_img = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
            acr_img_cmp = comp_img.compress(acr_img) + comp_img.flush()
            comp_hdr = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
            acr_hdr_cmp = comp_hdr.compress(acr_hdr) + comp_hdr.flush()
            p_acr_ok = td / "acr_ok.fw"
            p_acr_ok.write_bytes(mod.pack_container([
                {
                    "descriptor": 0x114F000,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_IMAGE_TAG,
                    "decoded_size": len(acr_img),
                    "stored_bytes": len(acr_img_cmp),
                    "flags": 1,
                    "stored": acr_img_cmp,
                },
                {
                    "descriptor": 0x114F018,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_HEADER_TAG,
                    "decoded_size": len(acr_hdr),
                    "stored_bytes": len(acr_hdr_cmp),
                    "flags": 1,
                    "stored": acr_hdr_cmp,
                },
            ]))
            self.assertTrue(mod.pack_has_valid_gm20x_acr(p_acr_ok))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/extract_gv100_firmware.py"),
                 "--validate-gm20x-acr", str(p_acr_ok)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # Missing header record -> fails.
            p_acr_no_hdr = td / "acr_no_hdr.fw"
            p_acr_no_hdr.write_bytes(mod.pack_container([{
                "descriptor": 0x114F000,
                "bundle": mod.GM20X_ACR_BUNDLE,
                "tag": mod.GM20X_ACR_IMAGE_TAG,
                "decoded_size": len(acr_img),
                "stored_bytes": len(acr_img),
                "flags": 0,
                "stored": acr_img,
            }]))
            self.assertFalse(mod.pack_has_valid_gm20x_acr(p_acr_no_hdr))

            # Header segment past image end -> fails.
            bad_hdr = struct.pack("<9I", 0, 512, 64, 64, 1, 128, 64, 0, 0)
            p_acr_oob = td / "acr_oob.fw"
            p_acr_oob.write_bytes(mod.pack_container([
                {
                    "descriptor": 0x114F000,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_IMAGE_TAG,
                    "decoded_size": len(acr_img),
                    "stored_bytes": len(acr_img),
                    "flags": 0,
                    "stored": acr_img,
                },
                {
                    "descriptor": 0x114F018,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_HEADER_TAG,
                    "decoded_size": len(bad_hdr),
                    "stored_bytes": len(bad_hdr),
                    "flags": 0,
                    "stored": bad_hdr,
                },
            ]))
            self.assertFalse(mod.pack_has_valid_gm20x_acr(p_acr_oob))

            # ACR header DEFLATE block budget: 64 blocks pass, 65 blocks fail.
            hdr_64 = make_n_block_deflate(acr_hdr, 64)
            p_acr_hdr_64 = td / "acr_hdr_64.fw"
            p_acr_hdr_64.write_bytes(mod.pack_container([
                {
                    "descriptor": 0x114F000,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_IMAGE_TAG,
                    "decoded_size": len(acr_img),
                    "stored_bytes": len(acr_img),
                    "flags": 0,
                    "stored": acr_img,
                },
                {
                    "descriptor": 0x114F018,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_HEADER_TAG,
                    "decoded_size": len(acr_hdr),
                    "stored_bytes": len(hdr_64),
                    "flags": 1,
                    "stored": hdr_64,
                },
            ]))
            self.assertTrue(mod.pack_has_valid_gm20x_acr(p_acr_hdr_64))

            hdr_65 = make_n_block_deflate(acr_hdr, 65)
            p_acr_blocks = td / "acr_blocks.fw"
            p_acr_blocks.write_bytes(mod.pack_container([
                {
                    "descriptor": 0x114F000,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_IMAGE_TAG,
                    "decoded_size": len(acr_img),
                    "stored_bytes": len(acr_img),
                    "flags": 0,
                    "stored": acr_img,
                },
                {
                    "descriptor": 0x114F018,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_HEADER_TAG,
                    "decoded_size": len(acr_hdr),
                    "stored_bytes": len(hdr_65),
                    "flags": 1,
                    "stored": hdr_65,
                },
            ]))
            self.assertFalse(mod.pack_has_valid_gm20x_acr(p_acr_blocks))

            # ACR image DEFLATE block budget: 1024 blocks pass, 1025 blocks fail.
            img_1024 = make_n_block_deflate(acr_img, 1024)
            p_acr_img_1024 = td / "acr_img_1024.fw"
            p_acr_img_1024.write_bytes(mod.pack_container([
                {
                    "descriptor": 0x114F000,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_IMAGE_TAG,
                    "decoded_size": len(acr_img),
                    "stored_bytes": len(img_1024),
                    "flags": 1,
                    "stored": img_1024,
                },
                {
                    "descriptor": 0x114F018,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_HEADER_TAG,
                    "decoded_size": len(acr_hdr),
                    "stored_bytes": len(acr_hdr),
                    "flags": 0,
                    "stored": acr_hdr,
                },
            ]))
            self.assertTrue(mod.pack_has_valid_gm20x_acr(p_acr_img_1024))

            img_1025 = make_n_block_deflate(acr_img, 1025)
            p_acr_img_1025 = td / "acr_img_1025.fw"
            p_acr_img_1025.write_bytes(mod.pack_container([
                {
                    "descriptor": 0x114F000,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_IMAGE_TAG,
                    "decoded_size": len(acr_img),
                    "stored_bytes": len(img_1025),
                    "flags": 1,
                    "stored": img_1025,
                },
                {
                    "descriptor": 0x114F018,
                    "bundle": mod.GM20X_ACR_BUNDLE,
                    "tag": mod.GM20X_ACR_HEADER_TAG,
                    "decoded_size": len(acr_hdr),
                    "stored_bytes": len(acr_hdr),
                    "flags": 0,
                    "stored": acr_hdr,
                },
            ]))
            self.assertFalse(mod.pack_has_valid_gm20x_acr(p_acr_img_1025))


if __name__ == "__main__":
    unittest.main()
