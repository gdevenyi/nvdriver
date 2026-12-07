#!/bin/bash
# Build, sign (when Secure Boot needs it), install and reload nvdriver
# (standalone nvidia_rs.ko + nvidia_rs_modeset.ko + nvidia_rs_drm.ko, plus
# optional UVM/modeset bridge modules).
#
# Order matters: build first, so a build failure leaves the running driver
# untouched; unload only once there is something to install; never report
# success while the old modules are still loaded.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

RUNNING_KREL=$(uname -r)
KREL=${KREL:-$RUNNING_KREL}
if [[ "$KREL" != "$RUNNING_KREL" ]]; then
  printf 'KREL=%s does not match running kernel %s. Use make modules_install with KERNEL_UNAME and INSTALL_MOD_PATH to stage for another kernel.\n' "$KREL" "$RUNNING_KREL" >&2
  exit 2
fi
SIGN_FILE=/lib/modules/$KREL/build/scripts/sign-file
MOK_PRIV=${MOK_PRIV:-/var/lib/shim-signed/mok/MOK.priv}
MOK_DER=${MOK_DER:-/var/lib/shim-signed/mok/MOK.der}
INSTALL_DIR=/lib/modules/$KREL/updates/nvdriver
STANDALONE_DESKTOP=${STANDALONE_DESKTOP:-1}
LOAD_DESKTOP_KMS=${LOAD_DESKTOP_KMS:-$STANDALONE_DESKTOP}
BUILD_BRIDGES=${BUILD_BRIDGES:-1}
BIND_DEV_NODES=${BIND_DEV_NODES:-1}
CONFIGURE_MODPROBE=${CONFIGURE_MODPROBE:-1}
CONFIGURE_UDEV=${CONFIGURE_UDEV:-1}
# Keep stock NVIDIA modules loaded by default when the user opted into side-by-side mode
# (BIND_DEV_NODES=0 CONFIGURE_MODPROBE=0) so another GPU retains its stock driver.
if [ -z "${UNLOAD_STOCK+x}" ]; then
  if [ "$BIND_DEV_NODES" = "0" ] && [ "$CONFIGURE_MODPROBE" = "0" ]; then
    UNLOAD_STOCK=0
  else
    UNLOAD_STOCK=1
  fi
fi
EXTRACT_FIRMWARE=${EXTRACT_FIRMWARE:-1}
MODPROBE_ARGS=${MODPROBE_ARGS:-"runtime_engines=1 pci_target=*"}
INSTALL_VOLTA_FOREVER=${INSTALL_VOLTA_FOREVER:-auto}
SKIP_VOLTA_FOREVER=${SKIP_VOLTA_FOREVER:-0}
VOLTA_FOREVER_VERSION=${VOLTA_FOREVER_VERSION:-0.1.6}
VOLTA_FOREVER_DEFAULT_VERSION=0.1.6
VOLTA_FOREVER_DEFAULT_INSTALLER_SHA256=c71507aada55892087bce2df05621533ba9edf60cd805ac12bc0e6f55c5b52e1

sb_enabled() { mokutil --sb-state 2>/dev/null | grep -q 'SecureBoot enabled'; }
# mokutil exits non-zero when the key IS enrolled; under pipefail a plain pipeline would read as "not enrolled"
mok_enrolled() { local out; out=$(mokutil --test-key "$MOK_DER" 2>/dev/null || true); grep -q 'is already enrolled' <<<"$out"; }

GM107_NETLIST_DESC=0x1147e08
GM20X_STAGE_FW=target/firmware/nvidia-rs/580.178.04/gm20x.fw
GM20X_SYS_FW=/lib/firmware/nvidia-rs/580.178.04/gm20x.fw

has_volta_gpu() {
  local dev vendor id
  for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(<"$dev/vendor")
    [ "$vendor" = "0x10de" ] || continue
    id=$(<"$dev/device")
    case "${id,,}" in
      0x1d81|0x1db1|0x1db2|0x1db3|0x1db4|0x1db5|0x1db6|0x1db7|0x1db8|0x1dba|0x1df0|0x1df2|0x1df5|0x1df6)
        return 0
        ;;
    esac
  done
  return 1
}

apply_nvidia_rs_kv() {
  local key=$1 has_eq=$2 val=$3 val_lower val_u hex_digits oct_digits
  if [ "$has_eq" = "1" ] && [[ "$val" == \"* ]]; then
    val=${val#\"}
    if [ "${val%\"}" != "$val" ]; then
      val=${val%\"}
    fi
  fi
  # Linux `parameq()` treats '-' and '_' identically in module parameter names.
  key=${key//-/_}
  case "$key" in
    pci_target)
      if [ "$has_eq" = "1" ]; then
        opt_pci_target=$val
        opt_pci_target_set=1
      fi
      ;;
    runtime_engines)
      if [ "$has_eq" = "0" ]; then
        opt_runtime_engines=1
      else
        val_lower=${val,,}
        case "$val_lower" in
          0|n|no|f|false|off) opt_runtime_engines=0 ;;
          1|y|yes|t|true|on) opt_runtime_engines=1 ;;
        esac
      fi
      ;;
    bringup)
      # Match Linux kernel `param_set_uint()` / `kstrtouint(s, 0, &val)`:
      # optional leading '+', base-0 (hex 0x/0X, octal 0..., decimal), arbitrary
      # leading zeros, exact 32-bit unsigned int range [0, 4294967295].
      if [ "$has_eq" = "1" ]; then
        val_u=${val#+}
        if [[ "$val_u" =~ ^0[xX]([0-9a-fA-F]+)$ ]]; then
          hex_digits=${BASH_REMATCH[1]}
          hex_digits=${hex_digits#"${hex_digits%%[!0]*}"}
          if [ -z "$hex_digits" ]; then
            opt_bringup=0
          elif [ "${#hex_digits}" -le 8 ]; then
            opt_bringup=$((16#$hex_digits))
          fi
        elif [[ "$val_u" =~ ^0([0-7]*)$ ]]; then
          oct_digits=${BASH_REMATCH[1]}
          oct_digits=${oct_digits#"${oct_digits%%[!0]*}"}
          if [ -z "$oct_digits" ]; then
            opt_bringup=0
          elif [ "${#oct_digits}" -le 11 ] && [ $((8#$oct_digits)) -le 4294967295 ]; then
            opt_bringup=$((8#$oct_digits))
          fi
        elif [[ "$val_u" =~ ^[1-9][0-9]*$ ]]; then
          if [ "${#val_u}" -le 10 ] && [ $((10#$val_u)) -le 4294967295 ]; then
            opt_bringup=$((10#$val_u))
          fi
        fi
      fi
      ;;
  esac
}

apply_nvidia_rs_options_str() {
  # Tokenize a module-option string using Linux kernel `next_arg()` double-quote rules
  # (lib/cmdline.c) so quoted values containing spaces (e.g.
  # `pci-target="0000:02:00.0, 0000:03:00.0,0000:01:00.0"` or
  # `"pci_target=0000:02:00.0, 0000:01:00.0"`) are never truncated at whitespace.
  # Updates caller-scoped `opt_pci_target`, `opt_pci_target_set`,
  # `opt_runtime_engines`, and `opt_bringup`.
  local s=$1
  local len=${#s} i=0 ch tok in_quote whole_quoted has_eq key val
  while [ "$i" -lt "$len" ]; do
    while [ "$i" -lt "$len" ]; do
      ch=${s:i:1}
      case "$ch" in
        ' '|$'\t') i=$((i + 1)) ;;
        *) break ;;
      esac
    done
    [ "$i" -lt "$len" ] || break

    tok=""
    in_quote=0
    whole_quoted=0
    if [ "${s:i:1}" = '"' ]; then
      whole_quoted=1
      in_quote=1
      i=$((i + 1))
    fi
    while [ "$i" -lt "$len" ]; do
      ch=${s:i:1}
      if [ "$in_quote" = "0" ]; then
        case "$ch" in
          ' '|$'\t') break ;;
        esac
      fi
      if [ "$ch" = '"' ]; then
        if [ "$in_quote" = "1" ]; then
          in_quote=0
        else
          in_quote=1
        fi
      fi
      tok+="$ch"
      i=$((i + 1))
    done

    if [ "$whole_quoted" = "1" ] && [ "${tok%\"}" != "$tok" ]; then
      tok=${tok%\"}
    fi

    has_eq=0
    if [[ "$tok" == *=* ]]; then
      has_eq=1
      key=${tok%%=*}
      val=${tok#*=}
    else
      key=$tok
      val=""
    fi

    apply_nvidia_rs_kv "$key" "$has_eq" "$val"
  done
}

apply_kcmdline_nvidia_rs_options() {
  # Parse Linux /proc/cmdline `nvidia_rs.<param>` / `nvidia-rs.<param>` entries using the
  # same quote-aware tokenization as `lib/cmdline.c:next_arg()` and forward matching
  # parameters directly to `apply_nvidia_rs_kv` without re-splitting quoted spaces.
  local cmdline_path="${PROC_CMDLINE_PATH:-/proc/cmdline}"
  [ -r "$cmdline_path" ] || return 0
  local s="" len i=0 tok ch in_quote whole_quoted has_eq key val mod_part param_part
  IFS= read -r s < "$cmdline_path" || [ -n "$s" ] || return 0
  s=${s%$'\r'}
  len=${#s}
  while [ "$i" -lt "$len" ]; do
    while [ "$i" -lt "$len" ]; do
      ch=${s:i:1}
      case "$ch" in
        ' '|$'\t') i=$((i + 1)) ;;
        *) break ;;
      esac
    done
    [ "$i" -lt "$len" ] || break

    tok=""
    in_quote=0
    whole_quoted=0
    if [ "${s:i:1}" = '"' ]; then
      whole_quoted=1
      in_quote=1
      i=$((i + 1))
    fi
    while [ "$i" -lt "$len" ]; do
      ch=${s:i:1}
      if [ "$in_quote" = "0" ]; then
        case "$ch" in
          ' '|$'\t') break ;;
        esac
      fi
      if [ "$ch" = '"' ]; then
        if [ "$in_quote" = "1" ]; then
          in_quote=0
        else
          in_quote=1
        fi
      fi
      tok+="$ch"
      i=$((i + 1))
    done

    if [ "$whole_quoted" = "1" ] && [ "${tok%\"}" != "$tok" ]; then
      tok=${tok%\"}
    fi

    has_eq=0
    if [[ "$tok" == *=* ]]; then
      has_eq=1
      key=${tok%%=*}
      val=${tok#*=}
    else
      key=$tok
      val=""
    fi
    if [[ "$key" != *.* ]]; then
      continue
    fi
    mod_part=${key%%.*}
    param_part=${key#*.}
    if [ "${mod_part//-/_}" != "nvidia_rs" ] || [ -z "$param_part" ]; then
      continue
    fi
    apply_nvidia_rs_kv "$param_part" "$has_eq" "$val"
  done
}

resolve_nvidia_rs_options() {
  # Match Linux kmod modprobe.d(5) + /proc/cmdline + modprobe command-line precedence for
  # `nvidia_rs` (`pci_target`, `runtime_engines`, `bringup`):
  # 1. Deduplicate *.conf basenames across kmod search directories (first dir wins)
  #    and apply `options nvidia_rs` / `options nvidia-rs` in lexicographic basename
  #    order. When CONFIGURE_MODPROBE=1, /etc/modprobe.d/nvdriver.conf is rewritten
  #    with `options nvidia_rs $MODPROBE_ARGS` before module load, so substitute that
  #    generated content in place of any stale pre-existing nvdriver.conf.
  # 2. Apply `nvidia_rs.*` / `nvidia-rs.*` options from /proc/cmdline (kmod appends
  #    kernel command-line options after modprobe.d).
  # 3. Apply MODPROBE_ARGS last (explicit `modprobe nvidia_rs $MODPROBE_ARGS` arguments
  #    follow both modprobe.d and /proc/cmdline).
  # 4. Module defaults match `pci_driver.c` (`pci_target="*"`) and `gpu_owner.c`
  #    (`runtime_engines=1`, `bringup=0`).
  local opt_pci_target="*" opt_pci_target_set=0
  local opt_runtime_engines=1 opt_bringup=0 noglob_was_set=0
  local dir file base name line full_line kw mod rest
  local -A seen_conf=()
  local -a names=()
  case "$-" in *f*) noglob_was_set=1 ;; esac
  set +f

  for dir in /etc/modprobe.d /run/modprobe.d /usr/local/lib/modprobe.d /usr/lib/modprobe.d /lib/modprobe.d; do
    [ -d "$dir" ] || continue
    for file in "$dir"/*.conf; do
      [ -r "$file" ] || continue
      base=$(basename "$file")
      if [ -z "${seen_conf[$base]+x}" ]; then
        seen_conf[$base]=$file
        names+=("$base")
      fi
    done
  done
  if [ "$CONFIGURE_MODPROBE" = "1" ] && [ -z "${seen_conf[nvdriver.conf]+x}" ]; then
    seen_conf[nvdriver.conf]="__NVDRIVER_GENERATED__"
    names+=("nvdriver.conf")
  fi

  set -f
  if [ "${#names[@]}" -gt 0 ]; then
    local -a sorted_names=()
    mapfile -t sorted_names < <(printf '%s\n' "${names[@]}" | LC_ALL=C sort)
    for name in "${sorted_names[@]}"; do
      if [ "$CONFIGURE_MODPROBE" = "1" ] && [ "$name" = "nvdriver.conf" ]; then
        apply_nvidia_rs_options_str "$MODPROBE_ARGS"
        continue
      fi
      file=${seen_conf[$name]}
      full_line=""
      while IFS= read -r line || [ -n "$line" ]; do
        line=${line%$'\r'}
        if [[ "$line" == *\\ ]]; then
          full_line+="${line%\\}"
          continue
        fi
        full_line+="$line"
        full_line="${full_line#"${full_line%%[![:space:]]*}"}"
        if [ -z "$full_line" ] || [[ "$full_line" == \#* ]]; then
          full_line=""
          continue
        fi
        full_line=${full_line%%#*}
        rest=""
        read -r kw mod rest <<< "$full_line"
        full_line=""
        if [ "$kw" = "options" ] && [ "${mod//-/_}" = "nvidia_rs" ]; then
          apply_nvidia_rs_options_str "$rest"
        fi
      done < "$file"
    done
  fi

  apply_kcmdline_nvidia_rs_options
  apply_nvidia_rs_options_str "$MODPROBE_ARGS"
  if [ "$noglob_was_set" = "0" ]; then
    set +f
  fi
  if [ "$opt_pci_target_set" = "0" ]; then
    opt_pci_target="*"
  fi
  SELECTED_PCI_TARGET=$opt_pci_target
  EFFECTIVE_RUNTIME_ENGINES=$opt_runtime_engines
  EFFECTIVE_BRINGUP=$opt_bringup
  # Matches `resolve_bringup_mode()` + `boot_maxwell_pascal_pre_gsp_inner()` in
  # `src/nvidia/kernel/adapter_start.rs`: pre-GSP firmware (GM107 netlist and GM20x ACR)
  # is loaded whenever `bringup > 0` or `runtime_engines != 0`; when both are 0, legacy
  # engine init returns at level 0 before requesting firmware.
  if [ "$opt_bringup" -gt 0 ] || [ "$opt_runtime_engines" != "0" ]; then
    EFFECTIVE_LOADS_PRE_GSP_FW=1
  else
    EFFECTIVE_LOADS_PRE_GSP_FW=0
  fi
}

pci_target_matches() {
  # Exact same matching semantics as nv_rs_pci_target_matches in pci_driver.c:
  # "*" selects all devices, "" selects none, comma-separated BDF list selects exact listed BDFs.
  local target=$1 bdf=$2 item
  local -a items
  if [ -z "$target" ] || [ -z "$bdf" ]; then
    return 1
  fi
  if [ "$target" = "*" ]; then
    return 0
  fi
  IFS=',' read -r -a items <<< "$target"
  for item in "${items[@]}"; do
    if [ "$item" = "$bdf" ]; then
      return 0
    fi
  done
  return 1
}

has_gm107_gpu() {
  local target=${1-*} dev vendor id bdf
  for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(<"$dev/vendor")
    [ "$vendor" = "0x10de" ] || continue
    id=$(<"$dev/device")
    case "${id,,}" in
      0x1380|0x1381|0x1382|0x1390|0x1391|0x1392|0x1393|0x1398|0x1399|0x139a|0x139b|0x139c|0x139d|0x13b0|0x13b1|0x13b2|0x13b3|0x13b4|0x13b6|0x13b9|0x13ba|0x13bb|0x13bc|0x13bd)
        bdf=$(basename "$dev")
        if pci_target_matches "$target" "$bdf"; then
          return 0
        fi
        ;;
    esac
  done
  return 1
}

has_gm20x_acr_gpu() {
  # Maxwell 2nd-gen (GM200 / GM204 / GM206) PCI IDs requiring gm20x.fw ACR bundle.
  local target=${1-*} dev vendor id bdf
  for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] || continue
    vendor=$(<"$dev/vendor")
    [ "$vendor" = "0x10de" ] || continue
    id=$(<"$dev/device")
    case "${id,,}" in
      0x13c0|0x13c2|0x13d7|0x13d8|0x13d9|0x13da|0x13f0|0x13f1|0x13f2|0x13f3|0x13f8|0x13f9|0x13fa|0x13fb|0x1401|0x1402|0x1406|0x1407|0x1427|0x1430|0x1431|0x1436|0x1613|0x1617|0x1618|0x1619|0x161a|0x1667|0x1676|0x17c2|0x17c8|0x17f0|0x17f1|0x17fd)
        bdf=$(basename "$dev")
        if pci_target_matches "$target" "$bdf"; then
          return 0
        fi
        ;;
    esac
  done
  return 1
}

gm107_fw_valid() {
  [ -f "$1" ] && [ -f tools/extract_gv100_firmware.py ] && \
    python3 tools/extract_gv100_firmware.py --validate-gm107-netlist "$1" >/dev/null 2>&1
}

gm20x_acr_valid() {
  [ -f "$1" ] && [ -f tools/extract_gv100_firmware.py ] && \
    python3 tools/extract_gv100_firmware.py --validate-gm20x-acr "$1" >/dev/null 2>&1
}

gm20x_pack_satisfies_selected() {
  local path=$1 need_gm107=$2 need_gm20x_acr=$3
  if [ "$need_gm107" = "1" ] && ! gm107_fw_valid "$path"; then
    return 1
  fi
  if [ "$need_gm20x_acr" = "1" ] && ! gm20x_acr_valid "$path"; then
    return 1
  fi
  return 0
}

extract_pre_gsp_family() {
  local family=$1 label=$2 cand
  for cand in \
    /usr/src/nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary \
    /usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary \
    /usr/src/nvidia*/nvidia/nv-kernel.o_binary; do
    if [ -r "$cand" ]; then
      echo "$label from $cand ..."
      if python3 tools/extract_gv100_firmware.py --rm-object "$cand" --family "$family"; then
        return 0
      fi
      echo "WARN: firmware extraction from $cand did not match 580.178.04 digest; continuing." >&2
    fi
  done
  return 1
}

install_volta_forever() {
  if [ "$SKIP_VOLTA_FOREVER" = "1" ] || [ "$INSTALL_VOLTA_FOREVER" = "0" ]; then
    return 0
  fi
  if [ "$INSTALL_VOLTA_FOREVER" = "auto" ]; then
    if ! has_volta_gpu; then
      return 0
    fi
  elif [ "$INSTALL_VOLTA_FOREVER" != "1" ]; then
    echo "WARN: unknown INSTALL_VOLTA_FOREVER=$INSTALL_VOLTA_FOREVER (expected auto, 1, or 0); skipping volta-forever." >&2
    return 0
  fi

  local vf_prefix vf_bin vf_url vf_script expected_sha got_sha
  if [ "$(id -u)" = "0" ]; then
    vf_prefix=${VF_PREFIX:-/opt/volta-forever}
    vf_bin=${VF_BIN:-/usr/local/bin}
  else
    vf_prefix=${VF_PREFIX:-${XDG_DATA_HOME:-$HOME/.local/share}/volta-forever}
    vf_bin=${VF_BIN:-$HOME/.local/bin}
  fi

  if [ -x "$vf_bin/vf" ] && [ -f "$vf_prefix/volta-forever-$VOLTA_FOREVER_VERSION-linux-x86_64/VERSION" ]; then
    echo "== volta-forever =="
    echo "volta-forever v$VOLTA_FOREVER_VERSION already installed at $vf_bin/vf (set SKIP_VOLTA_FOREVER=1 to skip)."
    return 0
  fi

  echo "== volta-forever (CUDA 13 compatibility for Volta / V100) =="
  echo "Volta GPU detected; installing pinned volta-forever v$VOLTA_FOREVER_VERSION (set SKIP_VOLTA_FOREVER=1 to opt out)."
  vf_url="https://raw.githubusercontent.com/nbald/volta-forever/v${VOLTA_FOREVER_VERSION}/install.sh"
  vf_script=$(mktemp "${TMPDIR:-/tmp}/nvdriver-vf-install.XXXXXX")

  if command -v curl >/dev/null 2>&1; then
    if ! curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 -o "$vf_script" "$vf_url"; then
      rm -f "$vf_script"
      echo "WARN: failed to download volta-forever installer ($vf_url); skipping (nvdriver itself is installed)." >&2
      return 0
    fi
  elif command -v wget >/dev/null 2>&1; then
    if ! wget -q --https-only -O "$vf_script" "$vf_url"; then
      rm -f "$vf_script"
      echo "WARN: failed to download volta-forever installer ($vf_url); skipping (nvdriver itself is installed)." >&2
      return 0
    fi
  else
    rm -f "$vf_script"
    echo "WARN: neither curl nor wget found; skipping volta-forever install." >&2
    return 0
  fi

  expected_sha=${VOLTA_FOREVER_INSTALLER_SHA256:-}
  if [ -z "$expected_sha" ] && [ "$VOLTA_FOREVER_VERSION" = "$VOLTA_FOREVER_DEFAULT_VERSION" ]; then
    expected_sha=$VOLTA_FOREVER_DEFAULT_INSTALLER_SHA256
  fi
  if [ -n "$expected_sha" ]; then
    got_sha=$(sha256sum "$vf_script" | awk '{print $1}')
    if [ "$got_sha" != "$expected_sha" ]; then
      rm -f "$vf_script"
      echo "WARN: volta-forever installer SHA-256 mismatch (got $got_sha, expected $expected_sha); refusing to run it." >&2
      return 0
    fi
  fi

  if ! VF_VERSION="$VOLTA_FOREVER_VERSION" sh "$vf_script"; then
    echo "WARN: volta-forever install did not complete; nvdriver itself is installed and verified." >&2
  fi
  rm -f "$vf_script"
}

echo "== build =="
make modules
KO_FILES=(kernel-open/nvidia_rs.ko)
HAS_MODESET_KO=0
HAS_DRM_KO=0
for opt_ko in kernel-open/nvidia_rs_modeset.ko kernel-open/nvidia_rs_drm.ko kernel-open/nvidia_rs_peermem.ko; do
  if [ -f "$opt_ko" ]; then
    KO_FILES+=("$opt_ko")
  fi
done
if [ -f kernel-open/nvidia_rs_modeset.ko ]; then HAS_MODESET_KO=1; fi
if [ -f kernel-open/nvidia_rs_drm.ko ]; then HAS_DRM_KO=1; fi
if [ "$BUILD_BRIDGES" = "1" ]; then
  make uvm-bridge
  make modeset-bridge
  KO_FILES+=(
    kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko
    kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko
  )
fi

if sb_enabled; then
  echo "== Secure Boot is enabled: signing =="
  if [ ! -r "$MOK_PRIV" ] && ! sudo test -r "$MOK_PRIV"; then
    echo "ABORT: Secure Boot is on and no MOK private key at $MOK_PRIV." >&2
    echo "       Unsigned modules will not load; the box would come up GPU-less." >&2
    echo "       Create one (e.g. 'sudo update-secureboot-policy --new-key') or set MOK_PRIV/MOK_DER." >&2
    exit 1
  fi
  if ! mok_enrolled; then
    echo "ABORT: $MOK_DER is not enrolled in the firmware; signed modules would still be rejected." >&2
    echo "       Run: sudo mokutil --import $MOK_DER ; reboot ; 'Enroll MOK' in MokManager. Then rerun." >&2
    exit 1
  fi
  for ko in "${KO_FILES[@]}"; do
    sudo "$SIGN_FILE" sha256 "$MOK_PRIV" "$MOK_DER" "$ko"
    modinfo -F signer "$ko" | grep -q . || { echo "ABORT: signing $ko failed" >&2; exit 1; }
  done
fi

echo "== prepare firmware =="
# Extract/refresh packed pre-GSP firmware (GV100 / Maxwell / Pascal) BEFORE unbinding or
# unloading the running driver so a missing or stale GM107/GM20x pack fails cleanly without
# disrupting the live GPU driver.
# Effective `nvidia_rs` options (`pci_target`, `runtime_engines`, `bringup`) are derived
# from modprobe.d, /proc/cmdline (`nvidia_rs.*`), and MODPROBE_ARGS.
SELECTED_PCI_TARGET="*"
EFFECTIVE_RUNTIME_ENGINES=1
EFFECTIVE_BRINGUP=0
EFFECTIVE_LOADS_PRE_GSP_FW=1
resolve_nvidia_rs_options
NEED_GM107_FW=0
NEED_GM20X_ACR_FW=0
if has_gm107_gpu "$SELECTED_PCI_TARGET"; then
  if [ "$EFFECTIVE_LOADS_PRE_GSP_FW" = "1" ]; then
    NEED_GM107_FW=1
  else
    echo "NOTE: GM107 netlist requirement skipped because effective options (runtime_engines=$EFFECTIVE_RUNTIME_ENGINES bringup=$EFFECTIVE_BRINGUP) exit at level 0 before loading firmware." >&2
  fi
fi
if has_gm20x_acr_gpu "$SELECTED_PCI_TARGET"; then
  if [ "$EFFECTIVE_LOADS_PRE_GSP_FW" = "1" ]; then
    NEED_GM20X_ACR_FW=1
  else
    echo "NOTE: GM20x ACR requirement skipped because effective options (runtime_engines=$EFFECTIVE_RUNTIME_ENGINES bringup=$EFFECTIVE_BRINGUP) exit at level 0 before loading ACR." >&2
  fi
fi
SKIP_STALE_GM20X_COPY=0
PRESERVE_SYS_GM20X=0
if [ "$EXTRACT_FIRMWARE" = "1" ] && [ -f tools/extract_gv100_firmware.py ]; then
  if [ ! -f target/firmware/nvidia-rs/580.178.04/gv100.fw ]; then
    extract_pre_gsp_family all "Extracting pre-GSP firmware packs (GV100 + Maxwell/Pascal)" || true
  fi
  if [ -f "$GM20X_STAGE_FW" ] && { ! gm107_fw_valid "$GM20X_STAGE_FW" || { [ "$NEED_GM20X_ACR_FW" = "1" ] && ! gm20x_acr_valid "$GM20X_STAGE_FW"; }; }; then
    extract_pre_gsp_family gm20x "Refreshing stale gm20x.fw (missing valid GM107 netlist $GM107_NETLIST_DESC or GM20x ACR)" || true
  elif { [ "$NEED_GM107_FW" = "1" ] || [ "$NEED_GM20X_ACR_FW" = "1" ]; } && \
       ! gm20x_pack_satisfies_selected "$GM20X_STAGE_FW" "$NEED_GM107_FW" "$NEED_GM20X_ACR_FW" && \
       ! gm20x_pack_satisfies_selected "$GM20X_SYS_FW" "$NEED_GM107_FW" "$NEED_GM20X_ACR_FW"; then
    extract_pre_gsp_family gm20x "Extracting gm20x.fw (with GM107 netlist $GM107_NETLIST_DESC and GM20x ACR)" || true
  fi
fi
if [ -f "$GM20X_STAGE_FW" ] && ! gm107_fw_valid "$GM20X_STAGE_FW"; then
  SKIP_STALE_GM20X_COPY=1
fi
if [ "$NEED_GM107_FW" = "1" ] && [ "$NEED_GM20X_ACR_FW" = "1" ]; then
  if gm20x_pack_satisfies_selected "$GM20X_STAGE_FW" 1 1; then
    PRESERVE_SYS_GM20X=0
  elif gm20x_pack_satisfies_selected "$GM20X_SYS_FW" 1 1; then
    PRESERVE_SYS_GM20X=1
    if [ -f "$GM20X_STAGE_FW" ]; then
      echo "WARN: staged $GM20X_STAGE_FW does not satisfy both GM107 netlist $GM107_NETLIST_DESC and GM20x ACR; preserving valid $GM20X_SYS_FW." >&2
    fi
  else
    echo "ABORT: both GM107 and GM20x GPUs are selected (pci_target=$SELECTED_PCI_TARGET, runtime_engines=$EFFECTIVE_RUNTIME_ENGINES, bringup=$EFFECTIVE_BRINGUP), but no single gm20x.fw pack contains both a valid GM107 nonsecure FECS/GPCCS netlist ($GM107_NETLIST_DESC) and valid GM20x ACR records." >&2
    echo "       Existing driver was left untouched. Provide the 580.178.04 nv-kernel.o_binary and run:" >&2
    echo "       python3 tools/extract_gv100_firmware.py --rm-object /path/to/580.178.04/nv-kernel.o_binary --family gm20x" >&2
    echo "       (or place it under /usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary and rerun ./install.sh)." >&2
    exit 1
  fi
elif [ "$NEED_GM107_FW" = "1" ]; then
  gm107_ready=0
  if [ "$SKIP_STALE_GM20X_COPY" = "0" ] && gm107_fw_valid "$GM20X_STAGE_FW"; then
    gm107_ready=1
  elif gm107_fw_valid "$GM20X_SYS_FW"; then
    gm107_ready=1
  fi
  if [ "$gm107_ready" != "1" ]; then
    echo "ABORT: GM107 GPU detected (selected by pci_target=$SELECTED_PCI_TARGET), but gm20x.fw is missing or invalid (requires valid GM107 nonsecure FECS/GPCCS netlist descriptor $GM107_NETLIST_DESC)." >&2
    echo "       Existing driver was left untouched. Provide the 580.178.04 nv-kernel.o_binary and run:" >&2
    echo "       python3 tools/extract_gv100_firmware.py --rm-object /path/to/580.178.04/nv-kernel.o_binary --family gm20x" >&2
    echo "       (or place it under /usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary and rerun ./install.sh)." >&2
    exit 1
  fi
  if [ "$SKIP_STALE_GM20X_COPY" = "1" ]; then
    PRESERVE_SYS_GM20X=1
    echo "WARN: staged $GM20X_STAGE_FW lacks a valid GM107 netlist $GM107_NETLIST_DESC; preserving valid $GM20X_SYS_FW." >&2
  fi
elif [ "$NEED_GM20X_ACR_FW" = "1" ]; then
  if [ -f "$GM20X_STAGE_FW" ] && ! gm20x_acr_valid "$GM20X_STAGE_FW" && gm20x_acr_valid "$GM20X_SYS_FW"; then
    PRESERVE_SYS_GM20X=1
    echo "WARN: staged $GM20X_STAGE_FW lacks usable GM20x ACR data; preserving valid $GM20X_SYS_FW." >&2
  elif [ "$SKIP_STALE_GM20X_COPY" = "1" ]; then
    if gm107_fw_valid "$GM20X_SYS_FW"; then
      if gm20x_acr_valid "$GM20X_SYS_FW" || ! gm20x_acr_valid "$GM20X_STAGE_FW"; then
        PRESERVE_SYS_GM20X=1
        echo "WARN: staged $GM20X_STAGE_FW lacks a valid GM107 netlist $GM107_NETLIST_DESC; preserving valid $GM20X_SYS_FW." >&2
      else
        echo "WARN: installed $GM20X_SYS_FW lacks usable GM20x ACR data; installing staged $GM20X_STAGE_FW for non-GM107 GPUs." >&2
      fi
    else
      echo "WARN: staged $GM20X_STAGE_FW lacks a valid GM107 netlist $GM107_NETLIST_DESC and could not be refreshed; installing staged gm20x.fw for non-GM107 GPUs." >&2
    fi
  fi
elif [ "$SKIP_STALE_GM20X_COPY" = "1" ]; then
  if gm107_fw_valid "$GM20X_SYS_FW"; then
    PRESERVE_SYS_GM20X=1
    echo "WARN: staged $GM20X_STAGE_FW lacks a valid GM107 netlist $GM107_NETLIST_DESC; preserving valid $GM20X_SYS_FW." >&2
  else
    echo "WARN: staged $GM20X_STAGE_FW lacks a valid GM107 netlist $GM107_NETLIST_DESC and could not be refreshed; installing staged gm20x.fw for non-GM107 GPUs." >&2
  fi
fi

echo "== unload =="
PERSISTENCED_WAS_ACTIVE=0
if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
  PERSISTENCED_WAS_ACTIVE=1
fi
sudo systemctl stop nvidia-persistenced 2>/dev/null || true
UNMOUNTED_DEV_NODES=0
for f in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset; do
  if mountpoint -q "$f" 2>/dev/null; then
    if sudo umount "$f" 2>/dev/null; then
      UNMOUNTED_DEV_NODES=1
    fi
  fi
done
if [ "$UNLOAD_STOCK" = "1" ]; then
  for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
    # Stock DRM/modeset modules can remain pinned by fbdev/DRM registration with no /dev/nvidia* holders (#178);
    # unload base nvidia last (#133, #177) and tolerate rmmod failure so install can proceed cleanly.
    module_list=$(lsmod)
    if grep -q "^$m " <<<"$module_list"; then
      if [ "$CONFIGURE_MODPROBE" = "1" ]; then
        sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; modprobe blacklist will keep it out after reboot." >&2
      else
        sudo rmmod "$m" 2>/dev/null || echo "WARN: stock $m is still pinned; CONFIGURE_MODPROBE=0, so configure a modprobe blacklist separately to keep it out after reboot." >&2
      fi
    fi
  done
else
  echo "Keeping stock NVIDIA modules loaded (UNLOAD_STOCK=0 / side-by-side mode)."
fi

UNBOUND_NVRS_BDFS=()
UNLOADED_NVRS_MODS=()
rollback_nvidia_rs_unload() {
  local bdf i mod deferred_drm=0
  local -a deferred_bdfs=()
  for bdf in ${UNBOUND_NVRS_BDFS[@]+"${UNBOUND_NVRS_BDFS[@]}"}; do
    # Writing to nvidia_rs/bind either immediately rebinds the device or—if a
    # retained detached-teardown lease is still pinning nvidia_rs—registers the
    # deferred reattach request so retained-lease release restores it once safe.
    if ! echo "$bdf" | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind >/dev/null 2>&1 || \
       [ ! -e "/sys/bus/pci/drivers/nvidia_rs/$bdf" ]; then
      deferred_bdfs+=("$bdf")
      echo "WARN: rollback bind for $bdf did not attach immediately (if detached teardown is still active, reattachment was queued automatically); verify /sys/bus/pci/drivers/nvidia_rs/$bdf or rebind with: echo $bdf | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind" >&2
    fi
  done
  for ((i = ${#UNLOADED_NVRS_MODS[@]} - 1; i >= 0; i--)); do
    mod=${UNLOADED_NVRS_MODS[i]}
    if [ "$mod" = "nvidia_rs_drm" ] && [ "${#deferred_bdfs[@]}" -gt 0 ]; then
      # Defer nvidia_rs_drm reload while any GPU attachment is still pending so DRM
      # init does not create a synthetic card (rm_open=false) that blocks the real GPU.
      deferred_drm=1
      continue
    fi
    sudo modprobe "$mod" 2>/dev/null || true
  done
  if [ "${#deferred_bdfs[@]}" -gt 0 ]; then
    echo "WARN: deferred GPU attachment pending for: ${deferred_bdfs[*]}." >&2
    if [ "$deferred_drm" = "1" ]; then
      echo "WARN: deferred reloading nvidia_rs_drm until GPU reattachment completes; once all GPUs appear under /sys/bus/pci/drivers/nvidia_rs, run: sudo modprobe nvidia_rs_drm" >&2
    fi
    if [ "$UNMOUNTED_DEV_NODES" = "1" ] && ! { [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; }; then
      echo "WARN: /dev/nvidia* bind mounts were not restored while GPU nodes are missing; once all GPUs reappear under /sys/bus/pci/drivers/nvidia_rs, run: sudo bash tools/bind_dev_nodes.sh --bind" >&2
    fi
    if [ "$PERSISTENCED_WAS_ACTIVE" = "1" ]; then
      echo "WARN: nvidia-persistenced was not restarted while GPU attachment is deferred; once GPUs and /dev/nvidia* nodes are restored, run: sudo systemctl start nvidia-persistenced" >&2
    fi
    return 0
  fi
  if [ "$UNMOUNTED_DEV_NODES" = "1" ]; then
    if ! { [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; }; then
      sudo bash tools/bind_dev_nodes.sh --bind >/dev/null 2>&1 || true
    fi
  fi
  if [ "$PERSISTENCED_WAS_ACTIVE" = "1" ]; then
    sudo systemctl start nvidia-persistenced 2>/dev/null || true
  fi
}

# Unload dependent nvidia_rs_* modules before unbinding nvidia_rs so a busy child
# module fails cleanly without unbinding active GPUs.
for m in nvidia_rs_drm nvidia_rs_modeset nvidia_rs_peermem nvidia_rs_modeset_bridge nvidia_rs_uvm_bridge; do
  # A short-circuiting grep can give lsmod SIGPIPE under pipefail.
  module_list=$(lsmod)
  if grep -q "^$m " <<<"$module_list"; then
    if ! sudo rmmod "$m"; then
      rollback_nvidia_rs_unload
      echo "ABORT: failed to unload $m (something still holds it). Stop GPU users and rerun." >&2
      echo "       sudo fuser -v /dev/nvidia*; cat /sys/module/$m/refcnt" >&2
      exit 1
    fi
    UNLOADED_NVRS_MODS+=("$m")
  fi
done
if [ -d /sys/bus/pci/drivers/nvidia_rs ]; then
  for dev in /sys/bus/pci/drivers/nvidia_rs/[0-9a-f][0-9a-f][0-9a-f][0-9a-f]:*; do
    [ -e "$dev" ] || continue
    bdf=$(basename "$dev")
    if echo "$bdf" | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null 2>&1; then
      UNBOUND_NVRS_BDFS+=("$bdf")
    fi
  done
fi
module_list=$(lsmod)
if grep -q '^nvidia_rs ' <<<"$module_list"; then
  if ! sudo rmmod nvidia_rs; then
    rollback_nvidia_rs_unload
    echo "ABORT: failed to unload nvidia_rs (something holds /dev/nvidia* or detached teardown is still pinning it). Stop GPU users / wait for cleanup and rerun." >&2
    echo "       sudo fuser -v /dev/nvidia*; cat /sys/module/nvidia_rs/refcnt" >&2
    exit 1
  fi
fi
module_list=$(lsmod)
if grep -q '^nvidia_rs ' <<<"$module_list"; then
  rollback_nvidia_rs_unload
  echo "ABORT: nvidia_rs is still loaded (something holds /dev/nvidia* or detached teardown is still pinning it). Stop GPU users / wait for cleanup and rerun." >&2
  echo "       sudo fuser -v /dev/nvidia*; cat /sys/module/nvidia_rs/refcnt" >&2
  exit 1
fi

echo "== install =="
# Install any extracted ROM/firmware packs (tools/extract_gv100_firmware.py writes
# under target/firmware) so first-open PMU/SEC2 bring-up finds them.
if [ -d target/firmware/nvidia-rs ]; then
  for fw in target/firmware/nvidia-rs/*/*.fw; do
    [ -e "$fw" ] || continue
    if [ "$PRESERVE_SYS_GM20X" = "1" ] && [ "$fw" = "$GM20X_STAGE_FW" ]; then
      continue
    fi
    rel=${fw#target/firmware/}
    sudo install -d -m 0755 "/lib/firmware/$(dirname "$rel")"
    sudo install -m 0644 "$fw" "/lib/firmware/$rel"
  done
fi
# Copy GSP firmware blobs into /lib/firmware/nvidia/<ver>/ if found under /usr/src/nvidia*
# and not already installed.
for fwdir in /usr/src/nvidia*/firmware; do
  [ -d "$fwdir" ] || continue
  for gsp in "$fwdir"/gsp_*.bin; do
    [ -r "$gsp" ] || continue
    ver=$(basename "$(dirname "$fwdir")" | sed -E 's/^nvidia(-srv)?-//')
    if [ -n "$ver" ] && [ ! -f "/lib/firmware/nvidia/$ver/$(basename "$gsp")" ]; then
      sudo install -d -m 0755 "/lib/firmware/nvidia/$ver"
      sudo install -m 0644 "$gsp" "/lib/firmware/nvidia/$ver/$(basename "$gsp")"
    fi
  done
done
# Warn early when a host has non-580 stock GSP firmware (e.g. 595/620) but lacks the
# 580.178.04 / 580.196.07 GSP-RM blobs required by default ga10x_gsp=1 (#501).
if [ ! -f /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin ] && \
   [ ! -f /lib/firmware/nvidia/580.196.07/gsp_ga10x.bin ]; then
  other_gsp=$(ls /lib/firmware/nvidia/*/gsp_ga10x.bin 2>/dev/null | head -n 1 || true)
  if [ -n "$other_gsp" ]; then
    echo "WARN: /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin not found (only found $other_gsp)." >&2
    echo "      Do NOT copy a 595/620 blob into 580.178.04/; extract genuine 580.178.04 gsp_ga10x.bin" >&2
    echo "      (or gsp_tu10x.bin for Turing/GA100) from NVIDIA-Linux-x86_64-580.178.04.run." >&2
  fi
fi
sudo install -d -m 0755 "$INSTALL_DIR"
for ko in "${KO_FILES[@]}"; do
  sudo install -m 0644 "$ko" "$INSTALL_DIR/"
done
sudo depmod -a "$KREL"

if [ "$CONFIGURE_MODPROBE" = "1" ]; then
  echo "== configure modprobe & autoload =="
  {
    cat <<'EOF'
# Managed by nvdriver ./install.sh (set CONFIGURE_MODPROBE=0 to opt out)
blacklist nouveau
blacklist nvidia
blacklist nvidia_drm
blacklist nvidia_modeset
blacklist nvidia_uvm
install nvidia /bin/false
install nvidia_drm /bin/false
install nvidia_modeset /bin/false
install nvidia_uvm /bin/false
alias char-major-195-* nvidia_rs
EOF
    printf 'options nvidia_rs %s\n' "$MODPROBE_ARGS"
    if [ "$LOAD_DESKTOP_KMS" = "1" ] && [ "$HAS_DRM_KO" = "1" ]; then
      echo "options nvidia_rs_drm modeset=1"
    fi
  } | sudo tee /etc/modprobe.d/nvdriver.conf >/dev/null
  {
    echo "nvidia_rs"
    if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
      if [ "$HAS_MODESET_KO" = "1" ]; then
        echo "nvidia_rs_modeset"
      fi
      if [ "$HAS_DRM_KO" = "1" ]; then
        echo "nvidia_rs_drm"
      fi
    fi
    if [ "$BUILD_BRIDGES" = "1" ]; then
      echo "nvidia_rs_uvm_bridge"
      echo "nvidia_rs_modeset_bridge"
    fi
  } | sudo tee /etc/modules-load.d/nvdriver.conf >/dev/null
fi

if [ "$CONFIGURE_UDEV" = "1" ]; then
  echo "== configure udev permissions (real bind-mounted /dev/nvidia* nodes via systemd) =="
  sudo tee /etc/udev/rules.d/70-nvdriver.rules >/dev/null <<'EOF'
# Managed by nvdriver ./install.sh (set CONFIGURE_UDEV=0 to opt out)
# Note: /dev/nvidia* symlinks are intentionally omitted because nvidia-ctk cdi generate skips
# symlinks (#158); nvdriver-devnodes.service creates real bind mounts at boot.
# /dev/char/195:* symlinks are published so NVML char-major-195 lookups succeed (#178).
KERNEL=="nvidia-rs-rmapi-ctl", MODE="0666", SYMLINK+="char/195:255"
KERNEL=="nvidia-rs-uvm", MODE="0666", SYMLINK+="char/504:0"
KERNEL=="nvidia-rs-modeset", MODE="0666", SYMLINK+="char/195:254"
KERNEL=="nvidia-rs-rmapi-gpu[0-9]*", MODE="0666", SYMLINK+="char/195:%n"
# Standalone DRM KMS/render nodes exposed by nvidia_rs_drm
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", DRIVERS=="nvidia_rs", MODE="0660"
SUBSYSTEM=="drm", KERNEL=="renderD[0-9]*", DRIVERS=="nvidia_rs", MODE="0666"
SUBSYSTEM=="drm", KERNEL=="card[0-9]*|renderD[0-9]*", DRIVERS=="nvidia_rs", TEST!="/etc/udev/rules.d/62-nvdriver-dev.rules", TEST!="/run/udev/rules.d/62-nvdriver-dev.rules", TAG+="uaccess"
EOF
  sudo udevadm control --reload-rules 2>/dev/null || true
fi

if [ "$BIND_DEV_NODES" = "1" ] && command -v systemctl >/dev/null 2>&1; then
  echo "== install boot-time /dev/nvidia* bind-mount service (Docker/CDI compatible) =="
  sudo install -m 0755 tools/bind_dev_nodes.sh /usr/local/sbin/nvdriver-bind-dev-nodes
  sudo tee /etc/systemd/system/nvdriver-devnodes.service >/dev/null <<'EOF'
[Unit]
Description=Bind-mount nvidia_rs character devices onto /dev/nvidia*
After=systemd-modules-load.service systemd-udev-trigger.service
Before=docker.service containerd.service nvidia-cdi-refresh.service nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=/bin/sh -c 'for i in $(seq 1 60); do [ -c /dev/nvidia-rs-rmapi-ctl ] && exit 0; sleep 1; done; exit 1'
ExecStart=/usr/local/sbin/nvdriver-bind-dev-nodes --bind
ExecStop=/usr/local/sbin/nvdriver-bind-dev-nodes --unbind

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload 2>/dev/null || true
  sudo systemctl enable nvdriver-devnodes.service 2>/dev/null || true

  # If NVIDIA Container Toolkit's nvidia-cdi-refresh.service is present, ensure the
  # generated CDI spec includes a read-only /dev/char bind mount so NVML inside
  # containers can resolve misc-major nvidia_rs nodes (#159).
  if systemctl list-unit-files nvidia-cdi-refresh.service 2>/dev/null | grep -q nvidia-cdi-refresh; then
    if ! python3 -c 'import yaml' >/dev/null 2>&1; then
      echo "WARN: NVIDIA CDI integration requires PyYAML for python3. Install it and restart nvidia-cdi-refresh.service." >&2
    fi
    sudo install -m 0755 tools/patch_cdi.py /usr/local/sbin/nvdriver-cdi-patch
    sudo install -d -m 0755 /etc/systemd/system/nvidia-cdi-refresh.service.d
    sudo tee /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf >/dev/null <<'EOF'
[Unit]
After=nvdriver-devnodes.service
[Service]
ExecStartPost=-/usr/local/sbin/nvdriver-cdi-patch /var/run/cdi/nvidia.yaml
EOF
    sudo systemctl daemon-reload 2>/dev/null || true
  fi
fi

echo "== reload =="
# shellcheck disable=SC2086
sudo modprobe nvidia_rs $MODPROBE_ARGS
if [ "$LOAD_DESKTOP_KMS" = "1" ]; then
  if [ "$HAS_MODESET_KO" = "1" ]; then
    sudo modprobe nvidia_rs_modeset
  fi
  if [ "$HAS_DRM_KO" = "1" ]; then
    sudo modprobe nvidia_rs_drm modeset=1
  fi
fi
if [ "$BUILD_BRIDGES" = "1" ]; then
  sudo modprobe nvidia_rs_uvm_bridge || true
  sudo modprobe nvidia_rs_modeset_bridge || true
fi
if [ "$BIND_DEV_NODES" = "1" ]; then
  if [ -d /sys/module/nvidia ] && [ ! -L /sys/module/nvidia ]; then
    # bind_dev_nodes.sh refuses to cover the stock driver's nodes; failing here under set -e would skip
    # the verify step after the host configuration above has already been written.
    echo "WARN: stock nvidia is still loaded; /dev/nvidia* not bound now; nvdriver-devnodes.service binds them on the next boot, once the blacklist keeps stock nvidia out." >&2
    echo "      On a host that keeps stock nvidia for another GPU, run ./uninstall.sh (or remove /etc/modprobe.d/nvdriver.conf and disable nvdriver-devnodes.service) before rerunning with BIND_DEV_NODES=0 CONFIGURE_MODPROBE=0." >&2
  else
    sudo bash tools/bind_dev_nodes.sh --bind
  fi
fi

echo "== verify =="
loaded=$(modinfo -n nvidia_rs)
built_src=$(modinfo -F srcversion kernel-open/nvidia_rs.ko)
loaded_src=$(cat /sys/module/nvidia_rs/srcversion 2>/dev/null || true)
echo "module file: $loaded"
echo "built srcversion: $built_src, loaded: $loaded_src"
[ -n "$loaded_src" ] && [ "$built_src" = "$loaded_src" ] || {
  echo "ABORT: loaded nvidia_rs srcversion differs from freshly built module" >&2
  exit 1
}
echo "nvdriver installed and verified."
if [ "$PERSISTENCED_WAS_ACTIVE" = "1" ]; then
  sudo systemctl start nvidia-persistenced 2>/dev/null || echo "WARN: nvidia-persistenced did not restart; check 'systemctl status nvidia-persistenced'." >&2
fi

install_volta_forever
