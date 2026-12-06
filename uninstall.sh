#!/bin/bash
# Undo ./install.sh: unload nvdriver, remove its modules and the host configuration it
# wrote (modprobe.d, modules-load.d, udev rule, /dev/nvidia* bind-mount service, CDI patch).
#
# Left in place: /lib/firmware/nvidia/<ver>/gsp_*.bin (install.sh only copies those when
# missing, so they may belong to a stock driver package) and volta-forever (it has its own
# uninstaller). Set REMOVE_FIRMWARE=1 to also remove the extracted packs under
# /lib/firmware/nvidia-rs. Set UNLOAD=0 to leave the running modules loaded until the next boot.
set -euo pipefail

UNLOAD=${UNLOAD:-1}
REMOVE_FIRMWARE=${REMOVE_FIRMWARE:-0}

have_systemd() { command -v systemctl >/dev/null 2>&1; }

if [ "$UNLOAD" = "1" ]; then
  echo "== unload =="
  if have_systemd; then
    sudo systemctl stop nvidia-persistenced 2>/dev/null || true
    sudo systemctl stop nvdriver-devnodes.service 2>/dev/null || true
  fi
  # bind mounts the service did not own (e.g. from install.sh's own --bind)
  for f in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset; do
    if mountpoint -q "$f" 2>/dev/null; then
      sudo umount "$f" 2>/dev/null || true
    fi
    # Remove regular-file placeholders created by bind_dev_nodes.sh (including
    # those already unmounted by nvdriver-devnodes.service); preserve real char
    # devices, symlinks, and anything still mounted.
    if ! mountpoint -q "$f" 2>/dev/null && [ -f "$f" ] && [ ! -c "$f" ] && [ ! -L "$f" ]; then
      sudo rm -f -- "$f"
    fi
  done
  for m in nvidia_rs_drm nvidia_rs_modeset nvidia_rs_peermem nvidia_rs_modeset_bridge nvidia_rs_uvm_bridge nvidia_rs; do
    # A short-circuiting grep can give lsmod SIGPIPE under pipefail.
    module_list=$(lsmod)
    if grep -q "^$m " <<<"$module_list"; then
      if [ "$m" = nvidia_rs ]; then
        # fuser exits 1 both for "no clients" and for a scanner that cannot run, so prove it
        # works first: this shell holds /dev/null open, and a working fuser must see that.
        exec 9</dev/null
        if ! sudo fuser -s /dev/null 2>/dev/null; then
          echo "WARN: fuser is missing or cannot see open files, so open clients cannot be checked; $m stays loaded and its GPUs stay bound until the next boot (install psmisc and run ./uninstall.sh again)." >&2
          continue
        fi
        # A process with a device node open is a real client: leave its GPUs bound.
        if sudo fuser -s /dev/nvidia* 2>/dev/null; then
          echo "WARN: $m has open clients and stays loaded until the next boot (sudo fuser -v /dev/nvidia*)." >&2
          continue
        fi
        # GSP-RM and the runtime engines hold module references until the GPU
        # is removed; unbinding runs that teardown (docs/GPU_BRINGUP_GUIDE.md).
        unbound=()
        for d in /sys/bus/pci/drivers/nvidia_rs/*:*:*.*; do
          [ -e "$d" ] || continue
          if echo "${d##*/}" | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null; then
            unbound+=("${d##*/}")
          fi
        done
        # The check above and the unbind are separate steps, so a program can open a GPU node
        # between them; the unbind then removes that GPU under it. Name that loss.
        if [ ${#unbound[@]} -gt 0 ] && sudo fuser -s /dev/nvidia* 2>/dev/null; then
          echo "WARN: a program opened a GPU node during uninstall and has lost its GPU (sudo fuser -v /dev/nvidia*); restart it after the module is reloaded." >&2
        fi
        if ! sudo rmmod "$m" 2>/dev/null; then
          echo "WARN: $m is in use and stays loaded until the next boot (sudo fuser -v /dev/nvidia*; cat /sys/module/$m/refcnt)." >&2
          # The module stays loaded, so it takes back the GPUs this run unbound.
          for bdf in ${unbound[@]+"${unbound[@]}"}; do
            echo "$bdf" | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind >/dev/null ||
              echo "WARN: $bdf has no driver; rebind it with: echo $bdf | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind" >&2
          done
        fi
        continue
      fi
      sudo rmmod "$m" 2>/dev/null || echo "WARN: $m is in use and stays loaded until the next boot (sudo fuser -v /dev/nvidia*; cat /sys/module/$m/refcnt)." >&2
    fi
  done
fi

echo "== remove modules =="
if command -v dkms >/dev/null 2>&1 && [ -n "$(dkms status -m nvdriver 2>/dev/null || true)" ]; then
  echo "WARN: nvdriver is registered with DKMS; leaving its modules to DKMS." >&2
  echo "      Remove them with: sudo dkms remove nvdriver/<version> --all" >&2
else
  for dir in /lib/modules/*/updates/nvdriver; do
    [ -d "$dir" ] || continue
    krel=${dir#/lib/modules/}
    krel=${krel%%/*}
    sudo rm -rf -- "$dir"
    sudo depmod -a "$krel"
    echo "removed $dir"
  done
fi

echo "== remove host configuration =="
for f in \
  /etc/modprobe.d/nvdriver.conf \
  /etc/modules-load.d/nvdriver.conf \
  /etc/udev/rules.d/70-nvdriver.rules \
  /usr/local/sbin/nvdriver-bind-dev-nodes \
  /usr/local/sbin/nvdriver-cdi-patch \
  /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf; do
  if [ -e "$f" ]; then
    sudo rm -f -- "$f"
    echo "removed $f"
  fi
done
sudo rmdir /etc/systemd/system/nvidia-cdi-refresh.service.d 2>/dev/null || true
if [ -e /etc/systemd/system/nvdriver-devnodes.service ]; then
  if have_systemd; then
    sudo systemctl disable nvdriver-devnodes.service 2>/dev/null || true
  fi
  sudo rm -f /etc/systemd/system/nvdriver-devnodes.service
  echo "removed /etc/systemd/system/nvdriver-devnodes.service"
fi
if have_systemd; then
  sudo systemctl daemon-reload 2>/dev/null || true
fi
if command -v udevadm >/dev/null 2>&1; then
  sudo udevadm control --reload-rules 2>/dev/null || true
fi

if [ "$REMOVE_FIRMWARE" = "1" ] && [ -d /lib/firmware/nvidia-rs ]; then
  sudo rm -rf /lib/firmware/nvidia-rs
  echo "removed /lib/firmware/nvidia-rs"
fi

echo "nvdriver uninstalled. The stock nvidia blacklist is gone; reinstall or re-enable your stock driver"
echo "package if you want it back, and rebuild the initramfs if your distribution keeps modprobe.d there."
