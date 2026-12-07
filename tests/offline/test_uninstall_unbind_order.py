"""Run the real uninstaller in private namespaces with no host devices/services.

Only shell ordering is tested. The fake operations do not establish that a GPU
can actually be unbound or that kernel references are released.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[2]
CORE = 'nvidia_rs'
MODULES = ['nvidia_rs_drm', 'nvidia_rs_modeset', 'nvidia_rs_peermem',
           'nvidia_rs_modeset_bridge', 'nvidia_rs_uvm_bridge', CORE]
HOOKS = r'''
lsmod() { cat /work/modules; }
mountpoint() {
    if [ "${MOUNTED_DEV_NODES:-0}" = "1" ]; then
        return 0
    fi
    return 1
}
dkms() { return 0; }
sudo() {
    case "$1" in
        systemctl) printf 'service:%s\n' "$*" >> /work/events ;;
        fuser)
            if [ "$3" = /dev/null ]; then [ "$FUSER_MISSING" != 1 ]
            elif [ "$FUSER_LATE" = 1 ]; then grep -q '^unbind:' /work/events
            else [ "$FUSER_BUSY" = 1 ]; fi ;;
        tee)
            local bdf; read -r bdf
            case "$2" in
                /sys/bus/pci/drivers/nvidia_rs/unbind)
                    printf 'unbind:%s\n' "$bdf" >> /work/events
                    [ "$FAIL_UNBIND" != 1 ] && [ "$FAIL_UNBIND" != "$bdf" ] ;;
                /sys/bus/pci/drivers/nvidia_rs/bind)
                    printf 'bind:%s\n' "$bdf" >> /work/events
                    [ "$FAIL_BIND" != 1 ] ;;
                *) printf 'unexpected:%s\n' "$*" >> /work/events; return 98 ;;
            esac ;;
        rmmod)
            printf 'rmmod:%s\n' "$2" >> /work/events
            [ "$FAIL_RMMOD" != "$2" ] ;;
        rmdir) return 0 ;;
        udevadm) return 0 ;;
        *) printf 'unexpected:%s\n' "$*" >> /work/events; return 98 ;;
    esac
}
'''

def sandbox_works():
    bwrap = shutil.which('bwrap')
    if not bwrap:
        return False
    # Hosts that block unprivileged user namespaces have bwrap but cannot use it.
    probe = subprocess.run([bwrap, '--unshare-all', '--ro-bind', '/usr', '/usr',
                            '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib',
                            '--symlink', 'usr/lib64', '/lib64', '/usr/bin/true'],
                           capture_output=True)
    return probe.returncode == 0

# An installed nvdriver lives under these paths; empty them so the script finds nothing to remove.
INSTALL_DIRS = [d for d in ('/usr/lib/modules', '/usr/local/sbin', '/usr/lib/firmware')
                if os.path.isdir(d)]

@unittest.skipUnless(sandbox_works(), 'requires bubblewrap and unprivileged user namespaces')
class UninstallUnbindOrder(unittest.TestCase):
    def exercise(self, modules=MODULES, devices=('0000:01:00.0', '0000:02:00.0'),
                 unload='1', fail_unbind='0', fail_rmmod='', dangling=False,
                 fuser_busy='0', fail_bind='0', fuser_missing='0', fuser_late='0'):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            driver = work / 'sys/bus/pci/drivers/nvidia_rs'
            driver.mkdir(parents=True)
            (work / 'etc').mkdir()
            for bdf in devices:
                (driver / bdf).mkdir()
            # Similar-looking names and a stale symlink must not be unbound.
            (driver / 'module').mkdir()
            (driver / 'unbind').touch()
            if dangling:
                (driver / '0000:03:00.0').symlink_to('/missing-device')
            (work / 'modules').write_text(''.join(f'{m} 4096 2\n' for m in modules))
            (work / 'hooks.sh').write_text(HOOKS)
            (work / 'events').touch()
            shutil.copyfile(ROOT / 'uninstall.sh', work / 'uninstall.sh')
            command = [shutil.which('bwrap'), '--unshare-all', '--die-with-parent',
                       '--cap-drop', 'ALL', '--ro-bind', '/usr', '/usr',
                       *[a for d in INSTALL_DIRS for a in ('--tmpfs', d)],
                       '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/sbin', '/sbin',
                       '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
                       '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
                       '--bind', str(work), '/work', '--ro-bind', str(work / 'sys'), '/sys',
                       '--ro-bind', str(work / 'etc'), '/etc', '--chdir', '/work',
                       '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
                       '--setenv', 'BASH_ENV', '/work/hooks.sh',
                       '--setenv', 'UNLOAD', unload,
                       '--setenv', 'FAIL_UNBIND', fail_unbind,
                       '--setenv', 'FAIL_RMMOD', fail_rmmod,
                       '--setenv', 'FUSER_BUSY', fuser_busy,
                       '--setenv', 'FAIL_BIND', fail_bind,
                       '--setenv', 'FUSER_MISSING', fuser_missing,
                       '--setenv', 'FUSER_LATE', fuser_late,
                       '/bin/bash', '/work/uninstall.sh']
            proc = subprocess.run(command, capture_output=True, text=True, timeout=15)
            events = (work / 'events').read_text().splitlines()
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse([e for e in events if e.startswith('unexpected:')], events)
            operations = [e for e in events if e.startswith(('unbind:', 'bind:', 'rmmod:'))]
            return operations, proc.stderr

    def test_every_bound_gpu_is_unbound_before_core_removal(self):
        ops, _ = self.exercise()
        self.assertEqual(ops, [f'rmmod:{m}' for m in MODULES[:-1]] +
                         ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs'])

    def test_no_bound_gpu_still_removes_core(self):
        ops, _ = self.exercise(modules=[CORE], devices=())
        self.assertEqual(ops, ['rmmod:nvidia_rs'])

    def test_unload_opt_out_does_not_unbind_or_remove_modules(self):
        ops, _ = self.exercise(unload='0')
        self.assertEqual(ops, [])

    def test_absent_core_does_not_unbind_devices(self):
        ops, _ = self.exercise(modules=['nvidia_rs_drm', 'nvidia'])
        self.assertEqual(ops, ['rmmod:nvidia_rs_drm'])

    def test_failed_unbind_still_attempts_remaining_devices_and_removal(self):
        ops, _ = self.exercise(modules=[CORE], fail_unbind='1')
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs'])

    def test_failed_removal_keeps_reference_count_diagnostic(self):
        ops, stderr = self.exercise(modules=[CORE], fail_rmmod=CORE)
        self.assertIn('rmmod:nvidia_rs', ops)
        self.assertIn('cat /sys/module/nvidia_rs/refcnt', stderr)

    def test_failed_removal_rebinds_the_unbound_gpus(self):
        ops, _ = self.exercise(modules=[CORE], fail_rmmod=CORE)
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs',
                               'bind:0000:01:00.0', 'bind:0000:02:00.0'])

    def test_partial_unbind_rebinds_only_the_gpus_it_unbound(self):
        ops, _ = self.exercise(modules=[CORE], fail_unbind='0000:02:00.0', fail_rmmod=CORE)
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs',
                               'bind:0000:01:00.0'])

    def test_failed_rebind_names_the_gpu_and_the_command(self):
        _, stderr = self.exercise(modules=[CORE], fail_rmmod=CORE, fail_bind='1')
        for bdf in ('0000:01:00.0', '0000:02:00.0'):
            self.assertIn(f'echo {bdf} | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind', stderr)

    def test_open_clients_leave_gpus_bound_and_core_loaded(self):
        ops, stderr = self.exercise(modules=[CORE], fuser_busy='1')
        self.assertEqual(ops, [])
        self.assertIn('nvidia_rs has open clients', stderr)

    def test_missing_client_scanner_leaves_gpus_bound_and_core_loaded(self):
        ops, stderr = self.exercise(modules=[CORE], fuser_missing='1')
        self.assertEqual(ops, [])
        self.assertIn('fuser is missing or cannot see open files', stderr)

    def test_client_opening_after_the_check_is_named(self):
        ops, stderr = self.exercise(modules=[CORE], fuser_late='1')
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'unbind:0000:02:00.0', 'rmmod:nvidia_rs'])
        self.assertIn('opened a GPU node during uninstall and has lost its GPU', stderr)

    def test_no_late_client_warning_without_one(self):
        _, stderr = self.exercise(modules=[CORE])
        self.assertNotIn('has lost its GPU', stderr)

    def test_dangling_device_entry_is_not_unbound(self):
        ops, _ = self.exercise(modules=[CORE], devices=('0000:01:00.0',), dangling=True)
        self.assertEqual(ops, ['unbind:0000:01:00.0', 'rmmod:nvidia_rs'])


INSTALL_HOOKS = r'''
make() {
    mkdir -p kernel-open kernel-open/uvm_bridge kernel-open/modeset_bridge
    touch kernel-open/nvidia_rs.ko
    printf 'make:%s\n' "$*" >> /work/events
}
mokutil() { return 1; }
lsmod() { cat /work/modules; }
mountpoint() {
    if [ "${MOUNTED_DEV_NODES:-0}" = "1" ]; then
        return 0
    fi
    return 1
}
modinfo() {
    case "$*" in
        "-n nvidia_rs") echo /lib/modules/fake/updates/nvdriver/nvidia_rs.ko ;;
        "-F srcversion kernel-open/nvidia_rs.ko") echo deadbeef01234567 ;;
        *) return 0 ;;
    esac
}
sudo() {
    case "$1" in
        systemctl) printf 'service:%s\n' "$*" >> /work/events ;;
        tee)
            local data; data=$(cat)
            case "$2" in
                /sys/bus/pci/drivers/nvidia_rs/unbind)
                    printf 'unbind:%s\n' "$data" >> /work/events
                    if [ "${FAIL_UNBIND:-}" = "1" ] || [ "${FAIL_UNBIND:-}" = "$data" ]; then
                        return 1
                    fi ;;
                /sys/bus/pci/drivers/nvidia_rs/bind)
                    printf 'bind:%s\n' "$data" >> /work/events
                    if [ "${FAIL_BIND:-}" = "1" ] || [ "${FAIL_BIND:-}" = "$data" ]; then
                        return 1
                    fi ;;
                *) printf 'tee:%s\n' "$2" >> /work/events ;;
            esac ;;
        rmmod)
            printf 'rmmod:%s\n' "$2" >> /work/events
            if [ "${FAIL_RMMOD:-}" = "$2" ]; then
                return 1
            fi
            grep -v "^$2 " /work/modules > /work/modules.next || true
            mv /work/modules.next /work/modules ;;
        install)
            if [ "$2" = "-d" ]; then
                return 0
            fi
            printf 'install:%s->%s\n' "$4" "$5" >> /work/events ;;
        depmod|modprobe|udevadm|bash|umount)
            printf 'cmd:%s\n' "$*" >> /work/events ;;
        *) printf 'unexpected:%s\n' "$*" >> /work/events; return 98 ;;
    esac
}
'''


def _load_fw_extractor():
    spec = importlib.util.spec_from_file_location(
        'extract_gv100_firmware', ROOT / 'tools/extract_gv100_firmware.py'
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_valid_gm107_netlist() -> bytes:
    regions = [
        (0, b'\x11' * 4),
        (1, b'\x22' * 4),
        (2, b'\x33' * 4),
        (3, b'\x44' * 4),
        (4, b'\x55' * 8),
        (5, b'\x66' * 12),
        (6, b'\x77' * 8),
        (7, b'\x88' * 8),
    ]
    hdr = bytearray(struct.pack('<II', 0, len(regions)))
    data = bytearray()
    base = 8 + 12 * len(regions)
    for rid, payload in regions:
        hdr += struct.pack('<III', rid, len(payload), base + len(data))
        data += payload
    return bytes(hdr + data)


def _make_fw_pack_with_gm107_payload(
    payload: bytes | None,
    compressed: bool = False,
    has_gm20x_acr: bool = True,
    raw_gm107_stored: tuple[int, bytes] | None = None,
) -> bytes:
    mod = _load_fw_extractor()
    recs = []
    if has_gm20x_acr:
        acr_img = b'\x01' * 256
        acr_hdr = struct.pack('<9I', 0, 64, 64, 64, 1, 128, 64, 0, 0)
        recs.extend([
            {
                'descriptor': 0x114F000,
                'bundle': mod.GM20X_ACR_BUNDLE,
                'tag': mod.GM20X_ACR_IMAGE_TAG,
                'decoded_size': len(acr_img),
                'stored_bytes': len(acr_img),
                'flags': 0,
                'stored': acr_img,
            },
            {
                'descriptor': 0x114F018,
                'bundle': mod.GM20X_ACR_BUNDLE,
                'tag': mod.GM20X_ACR_HEADER_TAG,
                'decoded_size': len(acr_hdr),
                'stored_bytes': len(acr_hdr),
                'flags': 0,
                'stored': acr_hdr,
            },
        ])
    else:
        recs.append({
            'descriptor': 0x11432B8,
            'bundle': 0,
            'tag': 0,
            'decoded_size': 16,
            'stored_bytes': 16,
            'flags': 0,
            'stored': b'\x01' * 16,
        })
    if raw_gm107_stored is not None:
        decoded_size, stored = raw_gm107_stored
        recs.append({
            'descriptor': mod.GM107_NETLIST_DESCRIPTOR,
            'bundle': 0,
            'tag': 0,
            'decoded_size': decoded_size,
            'stored_bytes': len(stored),
            'flags': 1,
            'stored': stored,
        })
    elif payload is not None:
        if compressed:
            comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
            stored = comp.compress(payload) + comp.flush()
            flags = 1
        else:
            stored = payload
            flags = 0
        recs.append({
            'descriptor': mod.GM107_NETLIST_DESCRIPTOR,
            'bundle': 0,
            'tag': 0,
            'decoded_size': len(payload),
            'stored_bytes': len(stored),
            'flags': flags,
            'stored': stored,
        })
    return mod.pack_container(recs)


def _make_fw_pack(
    has_gm107_netlist: bool,
    compressed: bool = False,
    has_gm20x_acr: bool = True,
) -> bytes:
    payload = _make_valid_gm107_netlist() if has_gm107_netlist else None
    return _make_fw_pack_with_gm107_payload(
        payload, compressed=compressed, has_gm20x_acr=has_gm20x_acr
    )


@unittest.skipUnless(sandbox_works(), 'requires bubblewrap and unprivileged user namespaces')
class InstallGm107FirmwareOrder(unittest.TestCase):
    def exercise(self, pci_device_id='0x1380', stage_gm20x=None, sys_gm20x=None,
                 stage_gv100=True, has_source=False, refresh_ok=True,
                 modprobe_args=None, extra_devices=(), modprobe_confs=None,
                 configure_modprobe='0', proc_cmdline='',
                 loaded_modules=('nvidia_rs',), fail_rmmod='',
                 fail_unbind='', fail_bind='', mounted_dev_nodes=False):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / 'proc_cmdline').write_text(proc_cmdline)
            # Fake sysfs PCI devices + bound nvidia_rs driver + loaded module srcversion.
            drv_dir = work / 'sys/bus/pci/drivers/nvidia_rs'
            drv_dir.mkdir(parents=True)
            all_devs = [('0000:01:00.0', pci_device_id), *extra_devices]
            for bdf, dev_id in all_devs:
                dev_dir = work / 'sys/bus/pci/devices' / bdf
                dev_dir.mkdir(parents=True)
                (dev_dir / 'vendor').write_text('0x10de\n')
                (dev_dir / 'device').write_text(f'{dev_id}\n')
                (drv_dir / bdf).mkdir()
            mod_dir = work / 'sys/module/nvidia_rs'
            mod_dir.mkdir(parents=True)
            (mod_dir / 'srcversion').write_text('deadbeef01234567\n')

            etc_modprobe = work / 'etc/modprobe.d'
            etc_modprobe.mkdir(parents=True)
            if modprobe_confs:
                for fname, text in modprobe_confs.items():
                    (etc_modprobe / fname).write_text(text)

            fw_stage = work / 'target/firmware/nvidia-rs/580.178.04'
            fw_stage.mkdir(parents=True)
            if stage_gv100:
                (fw_stage / 'gv100.fw').write_bytes(_make_fw_pack(False))
            if stage_gm20x is not None:
                (fw_stage / 'gm20x.fw').write_bytes(stage_gm20x)

            sys_fw_root = work / 'lib_firmware'
            sys_fw_dir = sys_fw_root / 'nvidia-rs/580.178.04'
            sys_fw_dir.mkdir(parents=True)
            if sys_gm20x is not None:
                (sys_fw_dir / 'gm20x.fw').write_bytes(sys_gm20x)

            src_root = work / 'usr_src'
            src_root.mkdir()
            if has_source:
                cand_dir = src_root / 'nvidia-580.178.04/nvidia'
                cand_dir.mkdir(parents=True)
                (cand_dir / 'nv-kernel.o_binary').write_bytes(b'stub-rm-object')

            (work / 'valid_gm20x.fw').write_bytes(_make_fw_pack(True, compressed=True))
            (work / 'modules').write_text(''.join(f'{m} 4096 0\n' for m in loaded_modules))
            (work / 'hooks.sh').write_text(INSTALL_HOOKS)
            (work / 'events').touch()
            shutil.copyfile(ROOT / 'install.sh', work / 'install.sh')
            (work / 'tools').mkdir()
            shutil.copyfile(ROOT / 'tools/extract_gv100_firmware.py',
                            work / 'tools/real_extract.py')
            wrapper = (
                '#!/usr/bin/env python3\n'
                'import os, shutil, subprocess, sys\n'
                'if any(f in sys.argv for f in ("--has-descriptor", "--validate-gm107-netlist", "--validate-gm20x-acr")):\n'
                '    raise SystemExit(subprocess.call([sys.executable, '
                '"/work/tools/real_extract.py", *sys.argv[1:]]))\n'
                'family = sys.argv[sys.argv.index("--family") + 1] if "--family" in sys.argv else "gv100"\n'
                'cand = sys.argv[sys.argv.index("--rm-object") + 1]\n'
                'with open("/work/events", "a") as fh:\n'
                '    fh.write(f"extract:{family}:{cand}\\n")\n'
                'if os.environ.get("REFRESH_OK") != "1":\n'
                '    raise SystemExit(1)\n'
                'os.makedirs("/work/target/firmware/nvidia-rs/580.178.04", exist_ok=True)\n'
                'if family in ("all", "gm20x"):\n'
                '    shutil.copyfile("/work/valid_gm20x.fw", '
                '"/work/target/firmware/nvidia-rs/580.178.04/gm20x.fw")\n'
            )
            (work / 'tools/extract_gv100_firmware.py').write_text(wrapper)

            extra_env = []
            if modprobe_args is not None:
                extra_env += ['--setenv', 'MODPROBE_ARGS', modprobe_args]

            command = [
                shutil.which('bwrap'), '--unshare-all', '--die-with-parent',
                '--cap-drop', 'ALL', '--ro-bind', '/usr', '/usr',
                '--ro-bind', str(src_root), '/usr/src',
                '--ro-bind', str(sys_fw_root), '/usr/lib/firmware',
                '--tmpfs', '/usr/lib/modprobe.d',
                '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/sbin', '/sbin',
                '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
                '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp', '--tmpfs', '/run',
                '--bind', str(work), '/work',
                '--ro-bind', str(work / 'sys'), '/sys',
                '--ro-bind', str(work / 'etc'), '/etc',
                '--chdir', '/work',
                '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
                '--setenv', 'BASH_ENV', '/work/hooks.sh',
                '--setenv', 'BUILD_BRIDGES', '0',
                '--setenv', 'CONFIGURE_MODPROBE', configure_modprobe,
                '--setenv', 'CONFIGURE_UDEV', '0',
                '--setenv', 'BIND_DEV_NODES', '0',
                '--setenv', 'UNLOAD_STOCK', '0',
                '--setenv', 'SKIP_VOLTA_FOREVER', '1',
                '--setenv', 'REFRESH_OK', '1' if refresh_ok else '0',
                '--setenv', 'PROC_CMDLINE_PATH', '/work/proc_cmdline',
                '--setenv', 'FAIL_RMMOD', fail_rmmod,
                '--setenv', 'FAIL_UNBIND', fail_unbind,
                '--setenv', 'FAIL_BIND', fail_bind,
                '--setenv', 'MOUNTED_DEV_NODES', '1' if mounted_dev_nodes else '0',
                *extra_env,
                '/bin/bash', '/work/install.sh',
            ]
            proc = subprocess.run(command, capture_output=True, text=True, timeout=15)
            events = (work / 'events').read_text().splitlines()
            self.assertFalse([e for e in events if e.startswith('unexpected:')], events)
            return proc.returncode, events, proc.stderr

    def test_gm107_stale_firmware_without_source_aborts_before_unbind(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertIn('Existing driver was left untouched', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_gm107_malformed_netlist_payload_aborts_before_unbind(self):
        for compressed in (False, True):
            with self.subTest(compressed=compressed):
                malformed = _make_fw_pack_with_gm107_payload(b'\x02' * 32, compressed=compressed)
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    stage_gm20x=malformed,
                    sys_gm20x=malformed,
                    has_source=False,
                )
                self.assertNotEqual(rc, 0)
                self.assertIn('0x1147e08', stderr)
                self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_gm107_stale_firmware_with_failed_refresh_aborts_before_unbind(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x13bd',
            stage_gm20x=_make_fw_pack(False),
            has_source=True,
            refresh_ok=False,
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertTrue(any(e.startswith('extract:gm20x:') for e in events), events)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_gm107_stale_firmware_refreshes_before_unbind_and_installs(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            stage_gm20x=_make_fw_pack(False),
            has_source=True,
            refresh_ok=True,
        )
        self.assertEqual(rc, 0, stderr)
        ext_idx = next(i for i, e in enumerate(events) if e.startswith('extract:gm20x:'))
        unbind_idx = events.index('unbind:0000:01:00.0')
        rmmod_idx = events.index('rmmod:nvidia_rs')
        self.assertLess(ext_idx, unbind_idx)
        self.assertLess(unbind_idx, rmmod_idx)
        self.assertIn(
            'install:target/firmware/nvidia-rs/580.178.04/gm20x.fw->/lib/firmware/nvidia-rs/580.178.04/gm20x.fw',
            events,
        )

    def test_gm107_valid_system_firmware_preserves_it_over_stale_stage(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            stage_gm20x=_make_fw_pack(False),
            sys_gm20x=_make_fw_pack(True),
            has_source=False,
        )
        self.assertEqual(rc, 0, stderr)
        self.assertFalse(any('gm20x.fw' in e and e.startswith('install:') for e in events), events)

    def test_non_gm107_host_installs_stale_gm20x_pack_when_no_system_pack(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x13c2',
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn(
            'install:target/firmware/nvidia-rs/580.178.04/gv100.fw->/lib/firmware/nvidia-rs/580.178.04/gv100.fw',
            events,
        )
        self.assertIn(
            'install:target/firmware/nvidia-rs/580.178.04/gm20x.fw->/lib/firmware/nvidia-rs/580.178.04/gm20x.fw',
            events,
        )

    def test_non_gm107_host_preserves_valid_system_gm20x_pack_over_stale_stage(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1db5',
            stage_gm20x=_make_fw_pack(False),
            sys_gm20x=_make_fw_pack(True),
            has_source=False,
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn(
            'install:target/firmware/nvidia-rs/580.178.04/gv100.fw->/lib/firmware/nvidia-rs/580.178.04/gv100.fw',
            events,
        )
        self.assertFalse(any('gm20x.fw' in e and e.startswith('install:') for e in events), events)

    def test_gm107_pci_target_other_bdf_proceeds_without_abort(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1 pci_target=0000:02:00.0',
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn('rmmod:nvidia_rs', events)

    def test_gm107_pci_target_matching_bdf_aborts_before_unbind(self):
        for args in (
            'pci_target=0000:01:00.0',
            'runtime_engines=1 pci_target=0000:02:00.0,0000:01:00.0',
            'pci_target=0000:02:00.0 pci_target=0000:01:00.0',
            'runtime_engines=1',
        ):
            with self.subTest(modprobe_args=args):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x1db5')],
                    stage_gm20x=_make_fw_pack(False),
                    has_source=False,
                    modprobe_args=args,
                )
                self.assertNotEqual(rc, 0)
                self.assertIn('0x1147e08', stderr)
                self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_gm107_pci_target_empty_or_overridden_proceeds_without_abort(self):
        for args in (
            'pci_target=',
            'runtime_engines=1 pci_target=',
            'pci_target=0000:01:00.0 pci_target=0000:02:00.0',
            'pci_target=* pci_target=',
        ):
            with self.subTest(modprobe_args=args):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x1db5')],
                    stage_gm20x=_make_fw_pack(False),
                    has_source=False,
                    modprobe_args=args,
                )
                self.assertEqual(rc, 0, stderr)
                self.assertIn('rmmod:nvidia_rs', events)

    def test_modprobe_conf_pci_target_excludes_unselected_gm107(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1',
            modprobe_confs={
                'nvdriver.conf': 'options nvidia_rs runtime_engines=1 pci_target=0000:02:00.0\n',
            },
            configure_modprobe='0',
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn('rmmod:nvidia_rs', events)

    def test_modprobe_conf_hyphen_alias_selects_gm107_and_aborts_before_unbind(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1',
            modprobe_confs={
                'nvdriver.conf': 'options nvidia-rs pci_target=0000:01:00.0\n',
            },
            configure_modprobe='0',
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_modprobe_args_overrides_modprobe_conf_pci_target(self):
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='pci_target=0000:01:00.0',
            modprobe_confs={
                'nvdriver.conf': 'options nvidia_rs pci_target=0000:02:00.0\n',
            },
            configure_modprobe='0',
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_configure_modprobe_ignores_stale_nvdriver_conf(self):
        # With CONFIGURE_MODPROBE=1, install.sh overwrites /etc/modprobe.d/nvdriver.conf
        # with MODPROBE_ARGS, so a stale pci_target=0000:02:00.0 in nvdriver.conf must NOT
        # mask the GM107 at 0000:01:00.0 when MODPROBE_ARGS omits pci_target.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1',
            modprobe_confs={
                'nvdriver.conf': 'options nvidia_rs pci_target=0000:02:00.0\n',
            },
            configure_modprobe='1',
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_non_gm107_host_replaces_damaged_system_gm20x_pack_missing_acr(self):
        # Installed gm20x.fw has a valid GM107 netlist but lacks usable GM20x ACR records,
        # while the staged gm20x.fw carries valid GM20x ACR records (without GM107).
        # On a non-GM107 host, the installer MUST NOT preserve the damaged installed pack.
        rc, events, stderr = self.exercise(
            pci_device_id='0x13c2',
            stage_gm20x=_make_fw_pack(False, has_gm20x_acr=True),
            sys_gm20x=_make_fw_pack(True, has_gm20x_acr=False),
            has_source=False,
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn('lacks usable GM20x ACR data', stderr)
        self.assertIn(
            'install:target/firmware/nvidia-rs/580.178.04/gm20x.fw->/lib/firmware/nvidia-rs/580.178.04/gm20x.fw',
            events,
        )

    def test_gm107_over_block_budget_netlist_aborts_before_unbind(self):
        valid_payload = _make_valid_gm107_netlist()
        stored_4097 = (
            b'\x00\x00\x00\xff\xff' * 4096
            + struct.pack('<BHH', 0x01, len(valid_payload), len(valid_payload) ^ 0xFFFF)
            + valid_payload
        )
        bad_pack = _make_fw_pack_with_gm107_payload(
            None, raw_gm107_stored=(len(valid_payload), stored_4097)
        )
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            stage_gm20x=bad_pack,
            sys_gm20x=bad_pack,
            has_source=False,
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

    def test_quoted_whole_token_pci_target_is_recognized_across_all_parsers(self):
        # modprobe.d whole-token quoted option excluding GM107 proceeds.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1',
            modprobe_confs={
                'nvdriver.conf': 'options nvidia_rs "pci_target=0000:02:00.0"\n',
            },
            configure_modprobe='0',
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn('rmmod:nvidia_rs', events)

        # MODPROBE_ARGS whole-token quoted option excluding GM107 proceeds (both configure=0 and 1).
        for cfg in ('0', '1'):
            with self.subTest(configure_modprobe=cfg):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x1db5')],
                    stage_gm20x=_make_fw_pack(False),
                    has_source=False,
                    modprobe_args='runtime_engines=1 "pci_target=0000:02:00.0"',
                    configure_modprobe=cfg,
                )
                self.assertEqual(rc, 0, stderr)
                self.assertIn('rmmod:nvidia_rs', events)

    def test_hyphenated_pci_target_spelling_matches_kernel_precedence(self):
        # Last token wins even when switching between pci_target= and pci-target=.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1',
            modprobe_confs={
                'nvdriver.conf': (
                    'options nvidia_rs pci_target=0000:02:00.0 pci-target=0000:01:00.0\n'
                ),
            },
            configure_modprobe='0',
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('0x1147e08', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))], events)

        # Quoted hyphenated option in MODPROBE_ARGS overrides stale modprobe.d target.
        for cfg in ('0', '1'):
            with self.subTest(configure_modprobe=cfg):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x1db5')],
                    stage_gm20x=_make_fw_pack(False),
                    has_source=False,
                    modprobe_args='pci_target=0000:01:00.0 "pci-target=0000:02:00.0"',
                    modprobe_confs={
                        'nvdriver.conf': 'options nvidia_rs pci_target=0000:01:00.0\n',
                    },
                    configure_modprobe=cfg,
                )
                self.assertEqual(rc, 0, stderr)
                self.assertIn('rmmod:nvidia_rs', events)

    def test_gm107_and_gm204_selected_requires_single_pack_with_both_records(self):
        gm107_only = _make_fw_pack(True, has_gm20x_acr=False)
        acr_only = _make_fw_pack(False, has_gm20x_acr=True)
        combined = _make_fw_pack(True, has_gm20x_acr=True)

        # Split packs (installed GM107-only + staged ACR-only, or reversed) must abort before unbind.
        for label, stage_fw, sys_fw in (
            ('sys_gm107_stage_acr', acr_only, gm107_only),
            ('sys_acr_stage_gm107', gm107_only, acr_only),
            ('sys_gm107_no_stage', None, gm107_only),
        ):
            with self.subTest(case=label):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x13c2')],
                    stage_gm20x=stage_fw,
                    sys_gm20x=sys_fw,
                    has_source=False,
                )
                self.assertNotEqual(rc, 0)
                self.assertIn('Existing driver was left untouched', stderr)
                self.assertFalse(
                    [e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))],
                    events,
                )

        # Combined installed pack survives partial staged packs.
        for label, stage_fw in (('stage_acr_only', acr_only), ('stage_gm107_only', gm107_only)):
            with self.subTest(case=f'combined_sys_{label}'):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x13c2')],
                    stage_gm20x=stage_fw,
                    sys_gm20x=combined,
                    has_source=False,
                )
                self.assertEqual(rc, 0, stderr)
                self.assertFalse(
                    any('gm20x.fw' in e and e.startswith('install:') for e in events),
                    events,
                )

        # Combined staged pack installs cleanly even if installed pack is partial.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x13c2')],
            stage_gm20x=combined,
            sys_gm20x=gm107_only,
            has_source=False,
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn(
            'install:target/firmware/nvidia-rs/580.178.04/gm20x.fw->/lib/firmware/nvidia-rs/580.178.04/gm20x.fw',
            events,
        )

        # Extraction can refresh both a stale staged pack and a missing staged pack into one
        # combined pack strictly BEFORE unbinding any active device.
        for label, stage_fw in (('stale_stage_acr_only', acr_only), ('missing_stage', None)):
            with self.subTest(case=f'refresh_before_unbind_{label}'):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x13c2')],
                    stage_gm20x=stage_fw,
                    sys_gm20x=gm107_only,
                    has_source=True,
                    refresh_ok=True,
                )
                self.assertEqual(rc, 0, stderr)
                ext_idx = next(i for i, e in enumerate(events) if e.startswith('extract:gm20x:'))
                first_unbind_idx = next(i for i, e in enumerate(events) if e.startswith('unbind:'))
                self.assertLess(ext_idx, first_unbind_idx, events)
                self.assertIn(
                    'install:target/firmware/nvidia-rs/580.178.04/gm20x.fw->/lib/firmware/nvidia-rs/580.178.04/gm20x.fw',
                    events,
                )

    def test_quoted_pci_target_list_with_spaces_enforces_gm107_gate(self):
        # Quoted lists containing spaces where the GM107 BDF (0000:01:00.0) is NOT first must
        # preserve the complete value after stripping quotes so the GM107 firmware gate stays armed.
        extra = [('0000:02:00.0', '0x1db5'), ('0000:03:00.0', '0x1db5')]
        for label, conf_line in (
            ('value_quoted_hyphen', 'options nvidia_rs pci-target="0000:02:00.0, 0000:03:00.0,0000:01:00.0"\n'),
            ('whole_token_quoted', 'options nvidia_rs "pci_target=0000:02:00.0, 0000:03:00.0,0000:01:00.0"\n'),
        ):
            with self.subTest(source='modprobe.d', case=label):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=extra,
                    stage_gm20x=_make_fw_pack(False),
                    has_source=False,
                    modprobe_args='runtime_engines=1',
                    modprobe_confs={'nvdriver.conf': conf_line},
                    configure_modprobe='0',
                )
                self.assertNotEqual(rc, 0)
                self.assertIn('0x1147e08', stderr)
                self.assertFalse(
                    [e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))],
                    events,
                )

        for args in (
            'runtime_engines=1 pci-target="0000:02:00.0, 0000:03:00.0,0000:01:00.0"',
            'runtime_engines=1 "pci_target=0000:02:00.0, 0000:03:00.0,0000:01:00.0"',
        ):
            for cfg in ('0', '1'):
                with self.subTest(source='MODPROBE_ARGS', modprobe_args=args, configure_modprobe=cfg):
                    rc, events, stderr = self.exercise(
                        pci_device_id='0x1380',
                        extra_devices=extra,
                        stage_gm20x=_make_fw_pack(False),
                        has_source=False,
                        modprobe_args=args,
                        configure_modprobe=cfg,
                    )
                    self.assertNotEqual(rc, 0)
                    self.assertIn('0x1147e08', stderr)
                    self.assertFalse(
                        [e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))],
                        events,
                    )

        # Quoted list with spaces excluding GM107 (0000:01:00.0 not an exact comma element) proceeds.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=extra,
            stage_gm20x=_make_fw_pack(False),
            has_source=False,
            modprobe_args='runtime_engines=1',
            modprobe_confs={
                'nvdriver.conf': 'options nvidia_rs pci-target="0000:02:00.0, 0000:03:00.0"\n',
            },
            configure_modprobe='0',
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn('rmmod:nvidia_rs', events)

    def test_mixed_gm107_gm204_acr_preflight_respects_runtime_engines_and_bringup(self):
        gm107_only = _make_fw_pack(True, has_gm20x_acr=False)

        # With runtime_engines=0 and bringup=0 (default), pre-GSP firmware (GM107 netlist
        # and GM20x ACR) is not loaded (level 0 early return), so neither mixed GM107+GM204
        # with GM107-only firmware nor GM107-only with no firmware pack aborts.
        for label, args, confs, cmdline in (
            ('modprobe_args_runtime_0', 'runtime_engines=0', None, ''),
            (
                'modprobe_conf_runtime_0',
                'pci_target=*',
                {'nvdriver.conf': 'options nvidia_rs runtime-engines=0\n'},
                '',
            ),
            ('kcmdline_runtime_0', 'pci_target=*', None, 'quiet nvidia_rs.runtime_engines=0'),
            (
                'modprobe_args_overrides_kcmdline_bringup',
                'runtime_engines=0 bringup=0',
                None,
                'nvidia_rs.bringup=1',
            ),
            ('bringup_hex_overflow_rejected', 'runtime_engines=0 bringup=0x100000000', None, ''),
            ('bringup_dec_overflow_rejected', 'runtime_engines=0 bringup=4294967296', None, ''),
            ('bringup_oct_overflow_rejected', 'runtime_engines=0 bringup=040000000000', None, ''),
        ):
            with self.subTest(case=label):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x13c2')],
                    stage_gm20x=None,
                    sys_gm20x=gm107_only,
                    has_source=False,
                    modprobe_args=args,
                    modprobe_confs=confs,
                    configure_modprobe='0',
                    proc_cmdline=cmdline,
                )
                self.assertEqual(rc, 0, stderr)
                self.assertIn('exit at level 0', stderr)
                self.assertIn('rmmod:nvidia_rs', events)

        # Level-0 install on a GM107-only host with no firmware pack also succeeds.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            stage_gm20x=None,
            sys_gm20x=None,
            has_source=False,
            modprobe_args='runtime_engines=0 bringup=+0',
        )
        self.assertEqual(rc, 0, stderr)
        self.assertIn('rmmod:nvidia_rs', events)

        # With runtime_engines=1 (default) or bringup >= 1 (including leading '+' or
        # /proc/cmdline nvidia_rs.bringup=1), GM20x ACR IS loaded, so mixed GM107 + GM204
        # with only a GM107 netlist must abort before unbind.
        for label, args, confs, cmdline in (
            ('runtime_1', 'runtime_engines=1', None, ''),
            ('runtime_0_bringup_1', 'runtime_engines=0 bringup=1', None, ''),
            ('runtime_0_bringup_plus_1', 'runtime_engines=0 bringup=+1', None, ''),
            ('runtime_0_bringup_hex_leading_zeros', 'runtime_engines=0 bringup=0x000000001', None, ''),
            ('runtime_0_bringup_oct_leading_zeros', 'runtime_engines=0 bringup=000000000001', None, ''),
            ('runtime_0_bringup_plus_hex_max_u32', 'runtime_engines=0 bringup=+0x0000ffffffff', None, ''),
            ('kcmdline_bringup_1', 'runtime_engines=0', None, 'root=/dev/sda1 nvidia_rs.bringup=1'),
            (
                'kcmdline_hyphen_bringup_plus_1',
                'runtime_engines=0',
                None,
                'nvidia-rs.bringup=+1',
            ),
            (
                'kcmdline_overrides_modprobe_conf',
                'pci_target=*',
                {'nvdriver.conf': 'options nvidia_rs runtime_engines=0\n'},
                'nvidia_rs.runtime-engines=1',
            ),
            (
                'kcmdline_quoted_pci_target_with_spaces',
                'runtime_engines=1',
                None,
                '"nvidia_rs.pci_target=0000:02:00.0, 0000:03:00.0,0000:01:00.0"',
            ),
        ):
            with self.subTest(case=label):
                rc, events, stderr = self.exercise(
                    pci_device_id='0x1380',
                    extra_devices=[('0000:02:00.0', '0x13c2')],
                    stage_gm20x=None,
                    sys_gm20x=gm107_only,
                    has_source=False,
                    modprobe_args=args,
                    modprobe_confs=confs,
                    configure_modprobe='0',
                    proc_cmdline=cmdline,
                )
                self.assertNotEqual(rc, 0)
                self.assertIn('Existing driver was left untouched', stderr)
                self.assertFalse(
                    [e for e in events if e.startswith(('unbind:', 'rmmod:', 'install:'))],
                    events,
                )

    def test_gv100_only_selection_preserves_installed_gm107_pack_over_acr_only_stage(self):
        # When pci_target selects only GV100, do not overwrite an installed valid GM107 pack
        # with an ACR-only staged pack even though the installed pack lacks GM20x ACR.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(False, has_gm20x_acr=True),
            sys_gm20x=_make_fw_pack(True, has_gm20x_acr=False),
            has_source=False,
            modprobe_args='runtime_engines=1 pci_target=0000:02:00.0',
        )
        self.assertEqual(rc, 0, stderr)
        self.assertFalse(
            any('gm20x.fw' in e and e.startswith('install:') for e in events),
            events,
        )

    def test_failed_nvidia_rs_rmmod_rebinds_unbound_gpus_and_reloads_children(self):
        # Immediate rollback bind success: install.sh rebinds every GPU it unbound,
        # reloads dependent modules (including nvidia_rs_drm) in reverse order,
        # restores unmounted /dev/nvidia* bind mounts, avoids installing new files,
        # and exits non-zero.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(True),
            loaded_modules=('nvidia_rs_drm', 'nvidia_rs_uvm_bridge', 'nvidia_rs'),
            fail_rmmod='nvidia_rs',
            mounted_dev_nodes=True,
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('cat /sys/module/nvidia_rs/refcnt', stderr)
        self.assertFalse([e for e in events if e.startswith('install:')], events)
        unload_ops = [
            e for e in events
            if e.startswith(('rmmod:', 'unbind:', 'bind:', 'cmd:modprobe ', 'cmd:bash '))
        ]
        self.assertEqual(
            unload_ops,
            [
                'rmmod:nvidia_rs_drm',
                'rmmod:nvidia_rs_uvm_bridge',
                'unbind:0000:01:00.0',
                'unbind:0000:02:00.0',
                'rmmod:nvidia_rs',
                'bind:0000:01:00.0',
                'bind:0000:02:00.0',
                'cmd:modprobe nvidia_rs_uvm_bridge',
                'cmd:modprobe nvidia_rs_drm',
                'cmd:bash tools/bind_dev_nodes.sh --bind',
            ],
        )

    def test_failed_nvidia_rs_rmmod_rebinds_only_gpus_actually_unbound_and_tolerates_deferred_bind(self):
        # Partial unbind + deferred bind (e.g. -EPROBE_DEFER while detached teardown
        # is still active) must attempt every unbound GPU, reload non-DRM children,
        # skip premature nvidia_rs_drm reload and premature bind_dev_nodes.sh --bind,
        # and instruct the operator on rebind, DRM reload, and device-node binding.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            extra_devices=[('0000:02:00.0', '0x1db5'), ('0000:03:00.0', '0x1db5')],
            stage_gm20x=_make_fw_pack(True),
            loaded_modules=('nvidia_rs_drm', 'nvidia_rs_uvm_bridge', 'nvidia_rs'),
            fail_unbind='0000:02:00.0',
            fail_rmmod='nvidia_rs',
            fail_bind='1',
            mounted_dev_nodes=True,
        )
        self.assertNotEqual(rc, 0)
        bind_ops = [e for e in events if e.startswith('bind:')]
        self.assertEqual(bind_ops, ['bind:0000:01:00.0', 'bind:0000:03:00.0'])
        self.assertIn('cmd:modprobe nvidia_rs_uvm_bridge', events)
        self.assertNotIn('cmd:modprobe nvidia_rs_drm', events)
        self.assertNotIn('cmd:bash tools/bind_dev_nodes.sh --bind', events)
        self.assertIn('echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind', stderr)
        self.assertIn('echo 0000:03:00.0 | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind', stderr)
        self.assertIn('sudo modprobe nvidia_rs_drm', stderr)
        self.assertIn('sudo bash tools/bind_dev_nodes.sh --bind', stderr)

    def test_failed_child_module_rmmod_aborts_before_unbinding_gpus_and_reloads_earlier_children(self):
        # A busy dependent module must abort before unbinding nvidia_rs GPUs and reload
        # any dependent modules already removed earlier in the loop.
        rc, events, stderr = self.exercise(
            pci_device_id='0x1380',
            stage_gm20x=_make_fw_pack(True),
            loaded_modules=('nvidia_rs_drm', 'nvidia_rs_uvm_bridge', 'nvidia_rs'),
            fail_rmmod='nvidia_rs_uvm_bridge',
        )
        self.assertNotEqual(rc, 0)
        self.assertIn('failed to unload nvidia_rs_uvm_bridge', stderr)
        self.assertFalse([e for e in events if e.startswith(('unbind:', 'bind:', 'install:'))], events)
        self.assertEqual(
            [e for e in events if e.startswith(('rmmod:', 'cmd:modprobe '))],
            ['rmmod:nvidia_rs_drm', 'rmmod:nvidia_rs_uvm_bridge', 'cmd:modprobe nvidia_rs_drm'],
        )


if __name__ == '__main__':
    unittest.main()
