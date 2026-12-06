"""Test archive publication with synthetic input files and archive writers."""

import fcntl
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/vm/build_initramfs.sh"


class ArchiveBuildTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.script = self.root / "tools/vm/build_initramfs.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.script)

        # All inputs are regular files. Supplying a console fixture and an
        # explicit kernel image keeps privileged helpers out of this test.
        for name in ("busybox", "kernel", "target/vm/root/dev/console",
                     "target/vm-module/nv_rs_edu_test.ko", "target/vm-module/rmapi_user_test"):
            artifact = self.root / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text("synthetic fixture\n", encoding="utf-8")

        self.output = self.root / "target/vm/initramfs.cpio.gz"
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.stub("sudo", 'echo "unexpected sudo invocation" >&2\nexit 99')

    def stub(self, name, body):
        command = self.bin_dir / name
        command.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        command.chmod(0o755)

    def build(self):
        env = dict(os.environ, BUSYBOX=str(self.root / "busybox"),
                   NV_RS_VMLINUZ=str(self.root / "kernel"), PATH=f"{self.bin_dir}:/usr/bin:/bin")
        result = subprocess.run(["/bin/sh", str(self.script)], env=env,
                                capture_output=True, text=True, check=False)
        self.assertNotIn("unexpected sudo invocation", result.stderr)
        self.assertFalse(list(self.output.parent.glob(".initramfs.*")))
        return result

    def test_cpio_failure_does_not_replace_a_known_good_archive(self):
        self.output.write_bytes(b"previous archive")
        self.stub("cpio", 'cat >/dev/null\nprintf "partial archive"\nexit 1')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_bytes(), b"previous archive")

    def test_find_failure_does_not_publish_an_archive(self):
        self.stub("find", "exit 1")
        self.stub("cpio", 'cat >/dev/null\nprintf "partial archive"')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_successful_writer_publishes_compressed_output(self):
        self.stub("cpio", 'cat >/dev/null\nprintf "synthetic archive"')
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(gzip.decompress(self.output.read_bytes()), b"synthetic archive")
        init = (self.root / "target/vm/root/init").read_text(encoding="utf-8")
        # a busybox without the poweroff applet (Void Linux) still powers the guest off instead of panicking
        self.assertIn("poweroff -f 2>/dev/null || echo o > /proc/sysrq-trigger", init)
        # a power-off that cannot be requested or does not happen is reported and ends the guest, not a timeout
        self.assertNotIn("while :;", init)
        self.assertEqual(init.count("NV_RS_VM_FAIL_POWEROFF"), 2)

    def test_ldd_failure_rejects_build_and_preserves_archive(self):
        self.output.write_bytes(b"previous archive")
        self.stub("ldd", 'echo "ldd internal error" >&2\nexit 1')
        self.stub("cpio", 'cat >/dev/null\nprintf "new archive"')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_bytes(), b"previous archive")

    def test_missing_shared_library_rejects_build_and_preserves_archive(self):
        self.output.write_bytes(b"previous archive")
        self.stub("ldd", 'printf "\\tlibmissing.so.1 => not found\\n"\nexit 0')
        self.stub("cpio", 'cat >/dev/null\nprintf "new archive"')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing shared library", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"previous archive")

    def test_dynamic_busybox_and_guest_elf_stage_loader_and_libraries(self):
        cc = shutil.which("cc")
        if not cc:
            self.skipTest("cc not available")
        src = self.root / "prog.c"
        src.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        busybox_elf = self.root / "busybox"
        subprocess.run([cc, str(src), "-o", str(busybox_elf)], check=True)
        # Keep rmapi_user_test as a plain non-dynamic fixture so this also proves
        # busybox itself triggers staging of its dynamic loader and libraries.
        ldd_out = subprocess.run(
            ["ldd", str(busybox_elf)],
            env=dict(os.environ, LC_ALL="C"),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        expected_paths = sorted(
            tok for tok in ldd_out.split() if tok.startswith("/")
        )
        self.assertTrue(expected_paths, f"expected dynamic deps from ldd: {ldd_out}")
        self.stub("cpio", 'cat >/dev/null\nprintf "dynamic archive"')
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(gzip.decompress(self.output.read_bytes()), b"dynamic archive")
        guest_root = self.root / "target/vm/root"
        for host_path in expected_paths:
            staged = guest_root / host_path.lstrip("/")
            self.assertTrue(
                staged.is_file(),
                f"expected dynamic dependency {host_path} staged at {staged}",
            )

    def test_host_library_dir_links_are_mirrored_for_the_guest_loader(self):
        # Void Linux: /lib, /lib64 -> usr/lib and /usr/lib64 -> lib. Its glibc loader searches /usr/lib64/
        # only; a real directory there (left by an earlier build) hid every library ldd reported in /usr/lib.
        host = self.root / "hostroot"
        (host / "usr/lib").mkdir(parents=True)
        os.symlink("usr/lib", host / "lib")
        os.symlink("usr/lib", host / "lib64")
        os.symlink("lib", host / "usr/lib64")
        guest_root = self.root / "target/vm/root"
        stale = guest_root / "usr/lib64"
        stale.mkdir(parents=True)
        (stale / "ld-linux-x86-64.so.2").write_text("stale\n", encoding="utf-8")
        library = self.root / "busybox"
        self.stub("ldd", f'printf "\\tlibfixture.so.1 => {library} (0x0)\\n"\nexit 0')
        self.stub("cpio", 'cat >/dev/null\nprintf "linked archive"')
        env = dict(os.environ, BUSYBOX=str(self.root / "busybox"), NV_RS_VMLINUZ=str(self.root / "kernel"),
                   NV_RS_INITRAMFS_HOST_ROOT=str(host), PATH=f"{self.bin_dir}:/usr/bin:/bin")
        result = subprocess.run(["/bin/sh", str(self.script)], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(os.readlink(guest_root / "lib"), "usr/lib")
        self.assertEqual(os.readlink(guest_root / "lib64"), "usr/lib")
        self.assertEqual(os.readlink(guest_root / "usr/lib64"), "../usr/lib")
        self.assertTrue((guest_root / "usr/lib").is_dir())
        self.assertFalse((guest_root / "usr/lib/ld-linux-x86-64.so.2").exists())
        # a second build keeps the links as they are
        result = subprocess.run(["/bin/sh", str(self.script)], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(os.readlink(guest_root / "usr/lib64"), "../usr/lib")
        # the host's /usr/lib64 becomes a directory of its own: the next build drops the alias it no longer has
        os.unlink(host / "usr/lib64")
        (host / "usr/lib64").mkdir()
        result = subprocess.run(["/bin/sh", str(self.script)], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((guest_root / "usr/lib64").is_symlink())
        self.assertEqual(os.readlink(guest_root / "lib64"), "usr/lib")

    def test_a_build_that_cannot_take_the_lock_changes_nothing(self):
        # a live build holds the output directory's lock: nothing is staged or published
        lock = self.root / "target/vm/.build.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with open(lock, "a", encoding="utf-8") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.stub("cpio", 'cat >/dev/null\nprintf "unexpected archive"')
            env = dict(os.environ, BUSYBOX=str(self.root / "busybox"), NV_RS_VMLINUZ=str(self.root / "kernel"),
                       NV_RS_INITRAMFS_LOCK_WAIT="1", PATH=f"{self.bin_dir}:/usr/bin:/bin")
            result = subprocess.run(["/bin/sh", str(self.script)], env=env, capture_output=True, text=True,
                                    check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("another build_initramfs.sh", result.stderr)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "target/vm/root/init").exists())

    def test_a_lock_file_left_by_a_killed_build_does_not_block(self):
        # the kernel released the killed build's lock: its file alone holds nothing
        lock = self.root / "target/vm/.build.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text("", encoding="utf-8")
        self.stub("cpio", 'cat >/dev/null\nprintf "after a killed build"')
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(gzip.decompress(self.output.read_bytes()), b"after a killed build")

    def test_static_busybox_is_preferred_when_installed(self):
        self.stub("busybox.static", "echo static-busybox")
        self.stub("busybox", "echo dynamic-busybox")
        self.stub("ldd", 'printf "\\tstatically linked\\n"\nexit 0')
        self.stub("cpio", 'cat >/dev/null\nprintf "static archive"')
        env = dict(os.environ, NV_RS_VMLINUZ=str(self.root / "kernel"), PATH=f"{self.bin_dir}:/usr/bin:/bin")
        env.pop("BUSYBOX", None)
        result = subprocess.run(["/bin/sh", str(self.script)], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        staged = (self.root / "target/vm/root/bin/busybox").read_text(encoding="utf-8")
        self.assertIn("static-busybox", staged)

    def test_missing_ldd_fails_closed(self):
        # Build a clean PATH without ldd so stage_elf_deps must reject the build.
        minimal_bin = self.root / "minimal_bin"
        minimal_bin.mkdir()
        for tool in ("sh", "dirname", "mkdir", "cp", "cat", "chmod", "mktemp", "rm", "rmdir", "find", "gzip", "mv", "uname",
                     "flock", "sleep"):
            p = shutil.which(tool)
            if p:
                os.symlink(p, minimal_bin / tool)
        self.stub("cpio", 'cat >/dev/null\nprintf "archive"')
        env = dict(
            os.environ,
            BUSYBOX=str(self.root / "busybox"),
            NV_RS_VMLINUZ=str(self.root / "kernel"),
            PATH=f"{self.bin_dir}:{minimal_bin}",
        )
        result = subprocess.run(
            ["/bin/sh", str(self.script)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ldd is required", result.stderr)
        self.assertFalse(self.output.exists())

    def test_static_elf_succeeds_without_staging_libs(self):
        self.stub("ldd", 'printf "\\tstatically linked\\n"\nexit 0')
        self.stub("cpio", 'cat >/dev/null\nprintf "static archive"')
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(gzip.decompress(self.output.read_bytes()), b"static archive")


if __name__ == "__main__":
    unittest.main()
