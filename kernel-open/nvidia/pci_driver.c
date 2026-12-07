// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/notifier.h>
#include <linux/pm.h>
#include <linux/pm_runtime.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include "pci_adapter.h"
#include "pci_driver.h"
#include "platform_driver.h"
#include "sriov_reveal.h"
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "hwmon_adapter.h"
extern bool nv_rs_pci_admitted(u8 class, u32 subclass, u16 vendor, u16 device,
                               u16 subvendor, u16 subdevice);
extern int nv_rs_gpu_pm_suspend_begin(void *storage, u32 action,
                                      bool runtime_was_active, u32 *out_gpu_id);
extern void nv_rs_gpu_pm_suspend_rollback(void *storage);
extern int nv_rs_gpu_pm_resume_begin(void *storage, u32 *out_flags,
                                     u32 *out_gpu_id);
extern void nv_rs_gpu_pm_resume_fail(void *storage);
extern void nv_rs_gpu_pm_resume_finish(void *storage);
extern int nv_rs_gpu_pm_runtime_suspend(void *storage, bool runtime_was_active);
extern int nv_rs_gpu_pm_runtime_resume(void *storage, u32 *out_flags);
extern void nv_rs_gpu_pm_runtime_resume_finish(void *storage);
extern bool nv_rs_gpu_pm_is_suspended(const void *storage);
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);
#ifndef NV_RS_PCI_TEST_EDU
extern bool nv_rs_uvm_bridge_gpu_uuid_by_id(u32 gpu_id, uintptr_t pci_dev_cookie, u8 *uuid_out);
extern int nv_rs_rmapi_mark_gpu_quiesced(u32 gpu_id, u64 incarnation, bool disconnected);
extern int nv_rs_rmapi_bind_gpu_incarnation(u32 gpu_id, u64 incarnation, bool allow_adopt,
                                            u64 adopted_old_incarnation);
extern int nv_rs_rmapi_retry_pending_teardown(struct nv_rs_pci *pci);
extern bool nv_rs_rmapi_gpu_has_pending_teardown(u32 gpu_id, u64 incarnation);
extern bool nv_rs_rmapi_gpu_has_quarantined_dma(u32 gpu_id);
extern bool nv_rs_rmapi_freeze_quarantined_dma(u32 gpu_id, u64 incarnation);
extern void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid, u64 incarnation);
extern void *nv_rs_uvm_freeze_slot_alloc(void);
extern void nv_rs_uvm_freeze_slot_free(void *slot);
extern void nv_rs_uvm_freeze_cleanup_all(void);
extern bool nv_rs_uvm_backing_is_frozen(const u8 *uuid, u64 incarnation);
extern void nv_rs_uvm_freeze_retained_backing_uuid_slot(const u8 *uuid, u64 incarnation,
                                                        void **slot_inout);
extern bool nv_rs_uvm_try_release_retained_backing_uuid(u32 gpu_id, const u8 *uuid,
                                                        u64 incarnation);
void nv_rs_pci_release_adopted_quiesced_uuids(u32 gpu_id);

/* Tracks GPUs unbound with unconfirmed PCI DMA drain or pending RMAPI teardown so a
 * subsequent physical disconnect / hot-remove or DMA drain retry still confirms
 * quiescence and releases any module-pinned backing, while allowing ONLY the exact same
 * `struct pci_dev *` to adopt pending teardown on rebind and permanently freezing
 * unconfirmed or non-adoptable old backing per entry without blocking replacements. */
#define NV_RS_MAX_UNBOUND_UVM_GPUS 32

struct nv_rs_unbound_uvm_gpu {
    bool used;
    bool disconnected;
    bool bus_deleted;
    bool has_uuid;
    bool pci_dma_quiesced;
    bool module_pinned;
    struct pci_dev *pdev;
    u32 gpu_id;
    u64 incarnation;
    u8 uuid[16];
    void *freeze_slot;
};

struct nv_rs_adopted_uvm_backing {
    struct list_head node;
    bool has_uuid;
    bool retry_pending;
    u32 gpu_id;
    u64 incarnation;
    u32 module_pins;
    u8 uuid[16];
    void *freeze_slot;
};

struct nv_rs_deferred_probe {
    bool used;
    u32 gpu_id;
    unsigned long not_before;
    struct pci_dev *pdev;
};

static u32 nv_rs_pdev_gpu_id(struct pci_dev *pdev)
{
    if (!pdev || !pdev->bus)
        return U32_MAX;
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) |
           (u32)PCI_SLOT(pdev->devfn);
}

static DEFINE_MUTEX(nv_rs_unbound_uvm_work_lock);
static DEFINE_MUTEX(nv_rs_unbound_uvm_lock);
static struct nv_rs_unbound_uvm_gpu nv_rs_unbound_uvm_gpus[NV_RS_MAX_UNBOUND_UVM_GPUS];
static LIST_HEAD(nv_rs_adopted_uvm_backings);
static struct nv_rs_deferred_probe nv_rs_deferred_probes[NV_RS_MAX_UNBOUND_UVM_GPUS];
static struct pci_dev *nv_rs_reprobing_pdev;
static atomic_t nv_rs_frozen_dma_pinned = ATOMIC_INIT(0);
static atomic_t nv_rs_driver_exiting = ATOMIC_INIT(0);
static bool nv_rs_pci_bus_nb_registered;

/* Acquires at most one module reference to keep nvidia_rs.ko pinned whenever any
 * permanently frozen RM/UVM DMA quarantine entry exists, without any fixed-size table
 * that could overflow. */
static void nv_rs_pin_frozen_dma_once(void)
{
    if (atomic_read(&nv_rs_driver_exiting))
        return;
    if (atomic_cmpxchg(&nv_rs_frozen_dma_pinned, 0, 1) == 0) {
        if (!try_module_get(THIS_MODULE))
            atomic_set(&nv_rs_frozen_dma_pinned, 0);
    }
}

static void nv_rs_unbound_uvm_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_unbound_uvm_work, nv_rs_unbound_uvm_work_fn);

/* Requires permanent disconnection established by the PCI core so a transient
 * config-space error or 0xffff read on a still-present GPU cannot discard
 * pending teardown or release quarantined backing prematurely. */
static bool nv_rs_pci_confirmed_disconnected(struct pci_dev *pdev)
{
    return pdev && pci_dev_is_disconnected(pdev);
}

static bool nv_rs_unbound_slot_matches_locked(int idx, const struct pci_dev *pdev,
                                              u64 incarnation)
{
    return nv_rs_unbound_uvm_gpus[idx].used &&
           nv_rs_unbound_uvm_gpus[idx].pdev == pdev &&
           nv_rs_unbound_uvm_gpus[idx].incarnation == incarnation;
}

static void nv_rs_deferred_probe_add_locked(struct pci_dev *pdev, u32 gpu_id,
                                            unsigned long delay_jiffies)
{
    int i, free_slot = -1;
    unsigned long not_before = delay_jiffies ? ((jiffies + delay_jiffies) ?: 1UL) : 0;

    if (!pdev || gpu_id == U32_MAX || atomic_read(&nv_rs_driver_exiting))
        return;
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_deferred_probes[i].used && nv_rs_deferred_probes[i].pdev == pdev) {
            nv_rs_deferred_probes[i].gpu_id = gpu_id;
            nv_rs_deferred_probes[i].not_before = not_before;
            return;
        }
        if (free_slot < 0 && !nv_rs_deferred_probes[i].used)
            free_slot = i;
    }
    if (free_slot >= 0) {
        nv_rs_deferred_probes[free_slot].used = true;
        nv_rs_deferred_probes[free_slot].gpu_id = gpu_id;
        nv_rs_deferred_probes[free_slot].not_before = not_before;
        nv_rs_deferred_probes[free_slot].pdev = pci_dev_get(pdev);
    }
}

static void nv_rs_deferred_probe_add(struct pci_dev *pdev, u32 gpu_id)
{
    if (!pdev || gpu_id == U32_MAX || atomic_read(&nv_rs_driver_exiting))
        return;
    mutex_lock(&nv_rs_unbound_uvm_lock);
    nv_rs_deferred_probe_add_locked(pdev, gpu_id, 0);
    mutex_unlock(&nv_rs_unbound_uvm_lock);
}

static void nv_rs_deferred_probe_requeue_oom(struct pci_dev *pdev)
{
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);
    unsigned long backoff = msecs_to_jiffies(100);

    if (!pdev || gpu_id == U32_MAX || atomic_read(&nv_rs_driver_exiting))
        return;
    mutex_lock(&nv_rs_unbound_uvm_lock);
    nv_rs_deferred_probe_add_locked(pdev, gpu_id, backoff);
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (!atomic_read(&nv_rs_driver_exiting))
        mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, backoff);
}

static void nv_rs_deferred_probe_clear_pdev(struct pci_dev *pdev)
{
    struct pci_dev *dropped = NULL;
    int i;

    if (!pdev)
        return;
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_deferred_probes[i].used && nv_rs_deferred_probes[i].pdev == pdev) {
            dropped = nv_rs_deferred_probes[i].pdev;
            memset(&nv_rs_deferred_probes[i], 0, sizeof(nv_rs_deferred_probes[i]));
            break;
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (dropped)
        pci_dev_put(dropped);
}

static bool nv_rs_adopted_backing_matches(const struct nv_rs_adopted_uvm_backing *slot,
                                          u32 gpu_id, u64 incarnation, bool has_uuid,
                                          const u8 *uuid)
{
    return slot->gpu_id == gpu_id &&
           slot->incarnation == incarnation &&
           slot->has_uuid == has_uuid &&
           (!has_uuid || memcmp(slot->uuid, uuid, sizeof(slot->uuid)) == 0);
}

static bool nv_rs_deferred_probe_has_other_blocking_locked(const struct pci_dev *pdev, u32 gpu_id)
{
    int i;

    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        const struct nv_rs_unbound_uvm_gpu *rec = &nv_rs_unbound_uvm_gpus[i];
        if (!rec->used || rec->pdev == pdev || rec->gpu_id != gpu_id)
            continue;
        return true;
    }
    return false;
}

static bool nv_rs_deferred_probe_is_blocked_locked(const struct pci_dev *pdev, u32 gpu_id)
{
    return nv_rs_deferred_probe_has_other_blocking_locked(pdev, gpu_id);
}

static bool nv_rs_has_waiting_replacement_locked(const struct pci_dev *pdev, u32 gpu_id)
{
    int i;

    if (gpu_id == U32_MAX)
        return false;
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        const struct nv_rs_deferred_probe *dp = &nv_rs_deferred_probes[i];
        if (dp->used && dp->pdev != pdev && dp->gpu_id == gpu_id)
            return true;
    }
    return false;
}

static void nv_rs_wake_unblocked_deferred_probes(void)
{
    bool any_ready = false;
    bool any_backoff = false;
    unsigned long min_delay = 0;
    unsigned long now = jiffies;
    int i;

    if (atomic_read(&nv_rs_driver_exiting))
        return;
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        const struct nv_rs_deferred_probe *dp = &nv_rs_deferred_probes[i];
        if (!dp->used || nv_rs_deferred_probe_is_blocked_locked(dp->pdev, dp->gpu_id))
            continue;
        if (!dp->not_before || time_after_eq(now, dp->not_before)) {
            any_ready = true;
            break;
        }
        if (!any_backoff || (dp->not_before - now) < min_delay) {
            min_delay = dp->not_before - now;
            any_backoff = true;
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (!atomic_read(&nv_rs_driver_exiting)) {
        if (any_ready)
            mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, 0);
        else if (any_backoff)
            schedule_delayed_work(&nv_rs_unbound_uvm_work, min_delay);
    }
}

/* Records or merges an adopted UVM backing entry in the dynamically grown list
 * `nv_rs_adopted_uvm_backings` so repeated rebinds with pending teardown never hit a
 * fixed table limit. Caller MUST hold `nv_rs_unbound_uvm_lock` and supply a pre-allocated
 * `*node_inout` (consumed only when inserting a new entry). */
static void nv_rs_adopted_backing_add_locked(u32 gpu_id, u64 incarnation, bool has_uuid,
                                             const u8 *uuid, bool module_pinned,
                                             void **freeze_slot_inout,
                                             struct nv_rs_adopted_uvm_backing **node_inout)
{
    struct nv_rs_adopted_uvm_backing *slot;

    if (!has_uuid && !module_pinned)
        return;
    list_for_each_entry(slot, &nv_rs_adopted_uvm_backings, node) {
        if (nv_rs_adopted_backing_matches(slot, gpu_id, incarnation, has_uuid, uuid)) {
            if (module_pinned)
                slot->module_pins++;
            if (!slot->freeze_slot && freeze_slot_inout && *freeze_slot_inout) {
                slot->freeze_slot = *freeze_slot_inout;
                *freeze_slot_inout = NULL;
            }
            return;
        }
    }
    if (!node_inout || !*node_inout)
        return;
    slot = *node_inout;
    *node_inout = NULL;
    INIT_LIST_HEAD(&slot->node);
    slot->has_uuid = has_uuid;
    slot->retry_pending = false;
    slot->gpu_id = gpu_id;
    slot->incarnation = incarnation;
    slot->module_pins = module_pinned ? 1u : 0u;
    if (has_uuid)
        memcpy(slot->uuid, uuid, sizeof(slot->uuid));
    else
        memset(slot->uuid, 0, sizeof(slot->uuid));
    if (freeze_slot_inout && *freeze_slot_inout) {
        slot->freeze_slot = *freeze_slot_inout;
        *freeze_slot_inout = NULL;
    } else {
        slot->freeze_slot = NULL;
    }
    list_add_tail(&slot->node, &nv_rs_adopted_uvm_backings);
}

/* Releases non-frozen adopted UVM UUID backing and per-record RM DMA quarantine pins
 * for `gpu_id` (or all GPUs when `gpu_id == U32_MAX`). Keeps any record whose UVM
 * reclamation is not yet acknowledged so PCI can retry or freeze it with its reserved
 * freeze slot and module pins intact. Caller MUST hold `nv_rs_unbound_uvm_work_lock`. */
static void nv_rs_pci_release_adopted_quiesced_uuids_locked(u32 gpu_id, bool wake_deferred,
                                                            bool retry_only)
{
    LIST_HEAD(candidates);
    LIST_HEAD(keep);
    struct nv_rs_adopted_uvm_backing *slot, *tmp;
    bool freed_any = false;
    bool kept_any = false;

    mutex_lock(&nv_rs_unbound_uvm_lock);
    list_for_each_entry_safe(slot, tmp, &nv_rs_adopted_uvm_backings, node) {
        if ((gpu_id == U32_MAX || slot->gpu_id == gpu_id) &&
            (!retry_only || slot->retry_pending))
            list_move_tail(&slot->node, &candidates);
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);

    list_for_each_entry_safe(slot, tmp, &candidates, node) {
        bool released = true;

        list_del_init(&slot->node);
        if (slot->has_uuid)
            released = nv_rs_uvm_try_release_retained_backing_uuid(slot->gpu_id, slot->uuid,
                                                                   slot->incarnation);
        if (released) {
            u32 pins = slot->module_pins;
            void *freeze_slot = slot->freeze_slot;

            kfree(slot);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
            while (pins--)
                module_put(THIS_MODULE);
            freed_any = true;
        } else if (slot->has_uuid &&
                   nv_rs_uvm_backing_is_frozen(slot->uuid, slot->incarnation)) {
            u32 slot_gpu_id = slot->gpu_id;
            u64 inc = slot->incarnation;
            u8 uuid[16];
            u32 pins = slot->module_pins;
            void *freeze_slot = slot->freeze_slot;

            memcpy(uuid, slot->uuid, sizeof(uuid));
            kfree(slot);
            if (nv_rs_rmapi_freeze_quarantined_dma(slot_gpu_id, inc))
                nv_rs_pin_frozen_dma_once();
            nv_rs_uvm_freeze_retained_backing_uuid_slot(uuid, inc, &freeze_slot);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
            while (pins--)
                module_put(THIS_MODULE);
            freed_any = true;
        } else {
            /* UVM refused reclamation (or still holds unconfirmed non-frozen backing):
             * keep the adopted recovery record, its reserved freeze slot, and its
             * module pins so PCI can retry reclamation or permanently freeze it later. */
            slot->retry_pending = true;
            list_add_tail(&slot->node, &keep);
            kept_any = true;
        }
    }

    if (kept_any) {
        mutex_lock(&nv_rs_unbound_uvm_lock);
        list_splice_tail(&keep, &nv_rs_adopted_uvm_backings);
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!retry_only && !atomic_read(&nv_rs_driver_exiting))
            schedule_delayed_work(&nv_rs_unbound_uvm_work, msecs_to_jiffies(1000));
    }
    if (freed_any && wake_deferred)
        nv_rs_wake_unblocked_deferred_probes();
}

/* Called outside RMAPI/UVM locks once `gpu_id` confirms hardware quiescence to release
 * any prior incarnation's non-frozen adopted UVM UUID backing and RM DMA quarantine pins. */
void nv_rs_pci_release_adopted_quiesced_uuids(u32 gpu_id)
{
    mutex_lock(&nv_rs_unbound_uvm_work_lock);
    nv_rs_pci_release_adopted_quiesced_uuids_locked(gpu_id, true, false);
    mutex_unlock(&nv_rs_unbound_uvm_work_lock);
}

/* Permanently freezes any adopted UVM UUID backing for `gpu_id` and releases its extra
 * per-record pins AFTER the permanent frozen-DMA pin is already held.
 * Caller MUST hold `nv_rs_unbound_uvm_work_lock`. */
static void nv_rs_freeze_adopted_backings_locked(u32 gpu_id, bool wake_deferred)
{
    bool freed_any = false;

    for (;;) {
        struct nv_rs_adopted_uvm_backing *slot = NULL;
        struct nv_rs_adopted_uvm_backing *cur;
        u8 uuid[16];
        u64 inc = 0;
        bool has_uuid = false;
        u32 pins = 0;
        void *freeze_slot = NULL;

        mutex_lock(&nv_rs_unbound_uvm_lock);
        list_for_each_entry(cur, &nv_rs_adopted_uvm_backings, node) {
            if (cur->gpu_id == gpu_id) {
                list_del(&cur->node);
                slot = cur;
                break;
            }
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!slot)
            break;
        freed_any = true;
        has_uuid = slot->has_uuid;
        inc = slot->incarnation;
        if (has_uuid)
            memcpy(uuid, slot->uuid, sizeof(uuid));
        pins = slot->module_pins;
        freeze_slot = slot->freeze_slot;
        kfree(slot);
        if (nv_rs_rmapi_freeze_quarantined_dma(gpu_id, inc))
            nv_rs_pin_frozen_dma_once();
        if (has_uuid)
            nv_rs_uvm_freeze_retained_backing_uuid_slot(uuid, inc, &freeze_slot);
        nv_rs_uvm_freeze_slot_free(freeze_slot);
        while (pins--)
            module_put(THIS_MODULE);
    }
    if (freed_any && wake_deferred)
        nv_rs_wake_unblocked_deferred_probes();
}

/* Permanently freezes ONLY the existing RM DMA and UVM backing belonging to an
 * unconfirmed or non-adoptable unbound incarnation at slot `idx`, takes the single
 * permanent frozen-DMA module pin when RM/UVM DMA state was frozen, and clears slot
 * `idx` so replacement devices can bind and later clean up their own resources.
 * Caller MUST hold `nv_rs_unbound_uvm_work_lock` and MUST NOT hold `nv_rs_unbound_uvm_lock`. */
static bool nv_rs_freeze_and_retire_unbound_slot_locked(int idx, struct pci_dev *pdev,
                                                        u32 gpu_id, u64 incarnation,
                                                        bool has_uuid, const u8 *uuid,
                                                        bool wake_deferred,
                                                        struct pci_dev **out_released,
                                                        bool *out_drop_pin)
{
    bool present = false;
    void *freeze_slot = NULL;
    void *extra_freeze_slot = NULL;

    *out_released = NULL;
    *out_drop_pin = false;

    mutex_lock(&nv_rs_unbound_uvm_lock);
    if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation)) {
        present = true;
        freeze_slot = nv_rs_unbound_uvm_gpus[idx].freeze_slot;
        nv_rs_unbound_uvm_gpus[idx].freeze_slot = NULL;
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (!present)
        return false;

    if (nv_rs_rmapi_freeze_quarantined_dma(gpu_id, incarnation))
        nv_rs_pin_frozen_dma_once();
    if (has_uuid)
        nv_rs_uvm_freeze_retained_backing_uuid_slot(uuid, incarnation, &freeze_slot);
    nv_rs_uvm_freeze_slot_free(freeze_slot);
    nv_rs_freeze_adopted_backings_locked(gpu_id, wake_deferred);

    mutex_lock(&nv_rs_unbound_uvm_lock);
    if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation)) {
        *out_released = nv_rs_unbound_uvm_gpus[idx].pdev;
        *out_drop_pin = nv_rs_unbound_uvm_gpus[idx].module_pinned;
        extra_freeze_slot = nv_rs_unbound_uvm_gpus[idx].freeze_slot;
        memset(&nv_rs_unbound_uvm_gpus[idx], 0, sizeof(nv_rs_unbound_uvm_gpus[idx]));
        present = true;
    } else {
        present = false;
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    nv_rs_uvm_freeze_slot_free(extra_freeze_slot);
    return present;
}

/* Attempts to finish UVM backing release and retire unbound slot `idx` after RMAPI has
 * confirmed quiescence (`qrc > 0`) for `(gpu_id, incarnation)`.
 * Caller MUST hold `nv_rs_unbound_uvm_work_lock` and MUST NOT hold `nv_rs_unbound_uvm_lock`.
 * `probing_replacement` is true ONLY when called directly from a distinct replacement GPU's
 * probe reconciliation; otherwise this helper decides under `nv_rs_unbound_uvm_lock` at the
 * moment of UVM refusal whether a distinct replacement is currently waiting in
 * `nv_rs_deferred_probes`, avoiding any stale pre-lock decision.
 * Returns true if slot `idx` was retired (either UVM acknowledged release, UVM already
 * permanently froze `(uuid, incarnation)`, or a distinct replacement is probing/waiting and
 * we completed freeze+retire), or false if UVM refused release with no replacement waiting
 * and the record (plus its freeze slot and module pin) must be retained for retry. */
static bool nv_rs_retire_quiesced_unbound_slot_locked(int idx, struct pci_dev *pdev,
                                                      u32 gpu_id, u64 incarnation,
                                                      bool has_uuid, const u8 *uuid,
                                                      bool wake_deferred,
                                                      bool mark_pci_dma_quiesced,
                                                      bool probing_replacement,
                                                      struct pci_dev **out_released,
                                                      bool *out_drop_pin,
                                                      void **out_freeze_slot)
{
    bool uvm_released = !has_uuid ||
                        nv_rs_uvm_try_release_retained_backing_uuid(gpu_id, uuid, incarnation);

    *out_released = NULL;
    *out_drop_pin = false;
    *out_freeze_slot = NULL;
    nv_rs_pci_release_adopted_quiesced_uuids_locked(gpu_id, wake_deferred, false);
    if (uvm_released) {
        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation)) {
            *out_released = nv_rs_unbound_uvm_gpus[idx].pdev;
            *out_drop_pin = nv_rs_unbound_uvm_gpus[idx].module_pinned;
            *out_freeze_slot = nv_rs_unbound_uvm_gpus[idx].freeze_slot;
            memset(&nv_rs_unbound_uvm_gpus[idx], 0, sizeof(nv_rs_unbound_uvm_gpus[idx]));
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        return true;
    }
    if (has_uuid) {
        bool should_freeze = probing_replacement ||
                             nv_rs_uvm_backing_is_frozen(uuid, incarnation);
        if (!should_freeze) {
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation)) {
                if (nv_rs_has_waiting_replacement_locked(pdev, gpu_id)) {
                    should_freeze = true;
                } else {
                    /* UVM refused release and no distinct replacement is waiting right now:
                     * keep the unbound record, its reserved freeze slot, and a module pin
                     * intact so the worker retries release and rebind/replacement can still
                     * adopt or freeze it cleanly. */
                    if (mark_pci_dma_quiesced)
                        nv_rs_unbound_uvm_gpus[idx].pci_dma_quiesced = true;
                    if (!nv_rs_unbound_uvm_gpus[idx].module_pinned &&
                        !atomic_read(&nv_rs_driver_exiting) &&
                        try_module_get(THIS_MODULE))
                        nv_rs_unbound_uvm_gpus[idx].module_pinned = true;
                }
            }
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }
        if (should_freeze) {
            (void)nv_rs_freeze_and_retire_unbound_slot_locked(
                idx, pdev, gpu_id, incarnation, has_uuid, uuid, wake_deferred,
                out_released, out_drop_pin);
            return true;
        }
    }
    return false;
}

/* Attempts to verify DMA drain and retire a still-registered unbound `pdev` atomically
 * while holding `device_lock(&pdev->dev)` across `nv_rs_rmapi_mark_gpu_quiesced` and
 * backing release so no concurrent driver bind can re-enable Bus Master in between.
 * Lock order is strictly: device_lock(&pdev->dev) -> nv_rs_unbound_uvm_work_lock ->
 * nv_rs_unbound_uvm_lock. Caller MUST NOT hold either unbound mutex.
 * Returns 1 if the slot was retired (or no longer matches), 0 otherwise. */
static int nv_rs_unbound_try_quiesce_live_slot(int idx, struct pci_dev *pdev, u32 gpu_id,
                                               u64 incarnation, bool has_uuid, const u8 *uuid,
                                               bool wake_deferred, bool probing_replacement,
                                               bool *out_disc, bool *out_bus_deleted,
                                               bool *out_retry_oom)
{
    int drc = nv_rs_pci_trylock_quiesce_unbound_pdev(pdev);

    if (drc == 0) {
        struct pci_dev *released = NULL;
        bool drop_pin = false;
        void *freeze_slot = NULL;
        bool still_matches = false;
        int qrc;

        /* device_lock(&pdev->dev) is HELD here; no driver can bind pdev until unlock. */
        mutex_lock(&nv_rs_unbound_uvm_work_lock);
        mutex_lock(&nv_rs_unbound_uvm_lock);
        still_matches = nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation);
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!still_matches) {
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            device_unlock(&pdev->dev);
            return 1;
        }
        qrc = nv_rs_rmapi_mark_gpu_quiesced(gpu_id, incarnation, false);
        if (qrc > 0) {
            bool retired = nv_rs_retire_quiesced_unbound_slot_locked(
                idx, pdev, gpu_id, incarnation, has_uuid, uuid, wake_deferred, true,
                probing_replacement, &released, &drop_pin, &freeze_slot);
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            device_unlock(&pdev->dev);
            if (released)
                pci_dev_put(released);
            if (drop_pin)
                module_put(THIS_MODULE);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
            return retired ? 1 : 0;
        }
        if (qrc < 0) {
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation))
                nv_rs_unbound_uvm_gpus[idx].pci_dma_quiesced = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
            *out_retry_oom = true;
        } else if (nv_rs_rmapi_gpu_has_pending_teardown(gpu_id, incarnation)) {
            /* Record self-drain proof while unbound (invalidated on any driver bind via
             * BUS_NOTIFY_BIND_DRIVER) in case pdev is later bus-deleted before rebind. */
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation))
                nv_rs_unbound_uvm_gpus[idx].pci_dma_quiesced = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }
        mutex_unlock(&nv_rs_unbound_uvm_work_lock);
        device_unlock(&pdev->dev);
        return 0;
    }

    if (nv_rs_pci_confirmed_disconnected(pdev)) {
        *out_disc = true;
        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation))
            nv_rs_unbound_uvm_gpus[idx].disconnected = true;
        mutex_unlock(&nv_rs_unbound_uvm_lock);
    } else if (!device_is_registered(&pdev->dev)) {
        *out_bus_deleted = true;
        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_slot_matches_locked(idx, pdev, incarnation))
            nv_rs_unbound_uvm_gpus[idx].bus_deleted = true;
        mutex_unlock(&nv_rs_unbound_uvm_lock);
    }
    /* Do NOT clear `pci_dma_quiesced` merely because `pdev->driver != NULL`: while the
     * current `nv_rs_remove()` callback is still unwinding, the driver core has not
     * cleared `pdev->driver` yet. Subsequent driver binds are invalidated reliably via
     * `BUS_NOTIFY_BIND_DRIVER` / `BUS_NOTIFY_BOUND_DRIVER` in `nv_rs_pci_bus_notify`. */
    return 0;
}

static void nv_rs_unbound_uvm_work_fn(struct work_struct *work)
{
    struct pci_dev *reprobe[8];
    int reprobe_cnt = 0;
    bool reprobe_more = false;
    bool retry_oom = false;
    bool any_remaining = false;
    int i;

    (void)work;
    if (atomic_read(&nv_rs_driver_exiting))
        return;

    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        struct pci_dev *pdev = NULL;
        u32 gpu_id = U32_MAX;
        u64 incarnation = 0;
        u8 uuid[16];
        bool has_uuid = false;
        bool disc = false;
        bool bus_deleted = false;

        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_uvm_gpus[i].used) {
            pdev = pci_dev_get(nv_rs_unbound_uvm_gpus[i].pdev);
            gpu_id = nv_rs_unbound_uvm_gpus[i].gpu_id;
            incarnation = nv_rs_unbound_uvm_gpus[i].incarnation;
            has_uuid = nv_rs_unbound_uvm_gpus[i].has_uuid;
            if (has_uuid)
                memcpy(uuid, nv_rs_unbound_uvm_gpus[i].uuid, sizeof(uuid));
            disc = nv_rs_unbound_uvm_gpus[i].disconnected;
            bus_deleted = nv_rs_unbound_uvm_gpus[i].bus_deleted;
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!pdev)
            continue;

        if (!disc && nv_rs_pci_confirmed_disconnected(pdev)) {
            disc = true;
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(i, pdev, incarnation))
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }
        if (!bus_deleted && !device_is_registered(&pdev->dev)) {
            bus_deleted = true;
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(i, pdev, incarnation))
                nv_rs_unbound_uvm_gpus[i].bus_deleted = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }

        if (!disc && !bus_deleted) {
            /* Still-registered device: ALWAYS re-verify unbound + DMA quiesce while
             * holding device_lock(&pdev->dev) across backing release. Never rely on a
             * cached pci_dma_quiesced flag that could outlive a later driver bind. */
            if (nv_rs_unbound_try_quiesce_live_slot(i, pdev, gpu_id, incarnation, has_uuid,
                                                    uuid, false, false, &disc,
                                                    &bus_deleted, &retry_oom) > 0) {
                pci_dev_put(pdev);
                continue;
            }
            if (!disc && !bus_deleted) {
                pci_dev_put(pdev);
                continue;
            }
        }

        if (disc) {
            struct pci_dev *released = NULL;
            bool drop_pin = false;
            void *freeze_slot = NULL;
            bool still_matches = false;

            mutex_lock(&nv_rs_unbound_uvm_work_lock);
            mutex_lock(&nv_rs_unbound_uvm_lock);
            still_matches = nv_rs_unbound_slot_matches_locked(i, pdev, incarnation);
            mutex_unlock(&nv_rs_unbound_uvm_lock);
            if (still_matches) {
                int qrc = nv_rs_rmapi_mark_gpu_quiesced(gpu_id, incarnation, true);
                if (qrc > 0) {
                    (void)nv_rs_retire_quiesced_unbound_slot_locked(
                        i, pdev, gpu_id, incarnation, has_uuid, uuid, false, false,
                        false, &released, &drop_pin, &freeze_slot);
                } else if (qrc < 0) {
                    retry_oom = true;
                }
            }
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            if (released)
                pci_dev_put(released);
            if (drop_pin)
                module_put(THIS_MODULE);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
        } else if (bus_deleted) {
            struct pci_dev *released = NULL;
            bool drop_pin = false;
            void *freeze_slot = NULL;
            bool still_matches = false;
            bool still_dma_quiesced = false;

            mutex_lock(&nv_rs_unbound_uvm_work_lock);
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(i, pdev, incarnation)) {
                still_matches = true;
                still_dma_quiesced = nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced;
            }
            mutex_unlock(&nv_rs_unbound_uvm_lock);
            if (still_matches && still_dma_quiesced) {
                /* DMA drain was confirmed on `pdev` itself while registered and never
                 * invalidated by a subsequent driver bind before bus deletion. If engine
                 * teardown already completed (`qrc > 0`), retire cleanly; if unfinished
                 * engine teardown remains (`qrc == 0`), NEVER transfer it to a different
                 * replacement `pci_dev` — freeze existing backing and retire non-adoptable
                 * engine state cleanly instead. */
                int qrc = nv_rs_rmapi_mark_gpu_quiesced(gpu_id, incarnation, false);
                if (qrc > 0) {
                    (void)nv_rs_retire_quiesced_unbound_slot_locked(
                        i, pdev, gpu_id, incarnation, has_uuid, uuid, false, false,
                        false, &released, &drop_pin, &freeze_slot);
                } else if (qrc < 0) {
                    retry_oom = true;
                } else {
                    (void)nv_rs_freeze_and_retire_unbound_slot_locked(
                        i, pdev, gpu_id, incarnation, has_uuid, uuid, false, &released, &drop_pin);
                }
            } else if (still_matches) {
                /* Old pci_dev was removed from the PCI bus without confirmed disconnect
                 * or self-drain proof. Never test a replacement device as proof for old
                 * DMA; permanently freeze only existing backing and retire this record
                 * so replacement devices are unblocked cleanly. */
                (void)nv_rs_freeze_and_retire_unbound_slot_locked(
                    i, pdev, gpu_id, incarnation, has_uuid, uuid, false, &released, &drop_pin);
            }
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            if (released)
                pci_dev_put(released);
            if (drop_pin)
                module_put(THIS_MODULE);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
        }
        pci_dev_put(pdev);
    }

    {
        unsigned long now = jiffies;
        unsigned long backoff_delay = 0;
        bool has_backoff = false;
        struct nv_rs_adopted_uvm_backing *adopted;

        mutex_lock(&nv_rs_unbound_uvm_work_lock);
        nv_rs_pci_release_adopted_quiesced_uuids_locked(U32_MAX, false, true);
        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (!atomic_read(&nv_rs_driver_exiting)) {
            for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
                struct nv_rs_deferred_probe *dp = &nv_rs_deferred_probes[i];
                if (!dp->used)
                    continue;
                if (!nv_rs_deferred_probe_is_blocked_locked(dp->pdev, dp->gpu_id)) {
                    if (dp->not_before && time_before(now, dp->not_before)) {
                        unsigned long rem = dp->not_before - now;
                        if (!has_backoff || rem < backoff_delay) {
                            backoff_delay = rem;
                            has_backoff = true;
                        }
                        continue;
                    }
                    if (reprobe_cnt < (int)ARRAY_SIZE(reprobe)) {
                        reprobe[reprobe_cnt++] = dp->pdev;
                        memset(dp, 0, sizeof(*dp));
                    } else {
                        reprobe_more = true;
                        break;
                    }
                }
            }
        }
        for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
            if (nv_rs_unbound_uvm_gpus[i].used) {
                any_remaining = true;
                break;
            }
        }
        if (!any_remaining) {
            list_for_each_entry(adopted, &nv_rs_adopted_uvm_backings, node) {
                if (adopted->retry_pending) {
                    any_remaining = true;
                    break;
                }
            }
        }
        if (!any_remaining) {
            for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
                const struct nv_rs_deferred_probe *dp = &nv_rs_deferred_probes[i];
                if (dp->used) {
                    any_remaining = true;
                    break;
                }
            }
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        mutex_unlock(&nv_rs_unbound_uvm_work_lock);

        /* Re-attach waiting replacement devices strictly outside all driver locks so
         * device_attach() -> device_lock() -> nv_rs_probe() cannot invert lock order. */
        for (i = 0; i < reprobe_cnt; i++) {
            if (!atomic_read(&nv_rs_driver_exiting) &&
                device_is_registered(&reprobe[i]->dev) &&
                !pci_dev_is_disconnected(reprobe[i])) {
                int attach_rc;

                WRITE_ONCE(nv_rs_reprobing_pdev, reprobe[i]);
                attach_rc = device_attach(&reprobe[i]->dev);
                WRITE_ONCE(nv_rs_reprobing_pdev, NULL);
                if (attach_rc < 0 && attach_rc != -EBUSY)
                    dev_warn(&reprobe[i]->dev,
                             "nvidia_rs: deferred probe re-attach failed: %d\n",
                             attach_rc);
            }
            pci_dev_put(reprobe[i]);
        }

        if (!atomic_read(&nv_rs_driver_exiting)) {
            if (reprobe_more) {
                mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, 0);
            } else if (any_remaining || has_backoff) {
                unsigned long delay = msecs_to_jiffies(retry_oom ? 100 : 1000);
                if (has_backoff && backoff_delay < delay)
                    delay = backoff_delay;
                schedule_delayed_work(&nv_rs_unbound_uvm_work, delay);
            }
        }
    }
}

static int nv_rs_pci_bus_notify(struct notifier_block *nb, unsigned long action, void *data)
{
    struct device *dev = data;
    struct pci_dev *dropped_dp = NULL;
    bool matched_del = false;
    int i;

    (void)nb;
    if (!dev)
        return NOTIFY_DONE;

    if (action == BUS_NOTIFY_BIND_DRIVER || action == BUS_NOTIFY_BOUND_DRIVER) {
        /* Any subsequent driver bind invalidates prior DMA-drain proof for this
         * pci_dev so a pre-bind drain check can never authorize backing release
         * after another driver may have re-enabled Bus Master. */
        mutex_lock(&nv_rs_unbound_uvm_lock);
        for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
            if (nv_rs_unbound_uvm_gpus[i].used && &nv_rs_unbound_uvm_gpus[i].pdev->dev == dev)
                nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced = false;
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        return NOTIFY_DONE;
    }

    if (action != BUS_NOTIFY_DEL_DEVICE && action != BUS_NOTIFY_REMOVED_DEVICE)
        return NOTIFY_DONE;

    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_unbound_uvm_gpus[i].used && &nv_rs_unbound_uvm_gpus[i].pdev->dev == dev) {
            nv_rs_unbound_uvm_gpus[i].bus_deleted = true;
            if (pci_dev_is_disconnected(nv_rs_unbound_uvm_gpus[i].pdev))
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            matched_del = true;
        }
        if (nv_rs_deferred_probes[i].used && &nv_rs_deferred_probes[i].pdev->dev == dev) {
            dropped_dp = nv_rs_deferred_probes[i].pdev;
            memset(&nv_rs_deferred_probes[i], 0, sizeof(nv_rs_deferred_probes[i]));
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (dropped_dp)
        pci_dev_put(dropped_dp);
    if (matched_del && !atomic_read(&nv_rs_driver_exiting))
        mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, 0);
    return NOTIFY_DONE;
}

static struct notifier_block nv_rs_pci_bus_nb = {
    .notifier_call = nv_rs_pci_bus_notify,
};

/* Publishes or updates an unbound recovery record for `pdev` while caller already holds
 * `nv_rs_unbound_uvm_work_lock` (and MUST NOT hold `nv_rs_unbound_uvm_lock`), preserving
 * strict lock order `nv_rs_unbound_uvm_work_lock -> nv_rs_unbound_uvm_lock` and ensuring
 * `nv_rs_unbound_uvm_adopt_on_probe()` cannot race between quiesce/release refusal and
 * record publication. Returns true if the caller should arm `nv_rs_unbound_uvm_work` with
 * `*out_delay` after dropping `nv_rs_unbound_uvm_work_lock`. */
static bool nv_rs_unbound_uvm_track_locked(struct pci_dev *pdev, u32 gpu_id, u64 incarnation,
                                           const u8 *uuid, bool pci_dma_quiesced, bool oom_retry,
                                           bool disc_already_tried, bool has_quarantined_dma,
                                           void *freeze_slot, unsigned long *out_delay,
                                           bool *out_drop_pin, void **out_free_slot1,
                                           void **out_free_slot2)
{
    int i, free_slot = -1;
    bool tracked = false;
    bool disc;
    bool bus_deleted;
    bool took_pin = false;
    void *extra_freeze_slot = NULL;

    *out_delay = 0;
    *out_drop_pin = false;
    *out_free_slot1 = NULL;
    *out_free_slot2 = NULL;

    if (!pdev || gpu_id == U32_MAX) {
        *out_free_slot1 = freeze_slot;
        return false;
    }
    disc = nv_rs_pci_confirmed_disconnected(pdev);
    bus_deleted = !device_is_registered(&pdev->dev);
    if (has_quarantined_dma && !atomic_read(&nv_rs_driver_exiting))
        took_pin = try_module_get(THIS_MODULE);
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_unbound_uvm_gpus[i].used && nv_rs_unbound_uvm_gpus[i].pdev == pdev) {
            nv_rs_unbound_uvm_gpus[i].gpu_id = gpu_id;
            nv_rs_unbound_uvm_gpus[i].incarnation = incarnation;
            if (uuid) {
                memcpy(nv_rs_unbound_uvm_gpus[i].uuid, uuid,
                       sizeof(nv_rs_unbound_uvm_gpus[i].uuid));
                nv_rs_unbound_uvm_gpus[i].has_uuid = true;
            }
            nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced = pci_dma_quiesced;
            if (disc)
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            if (bus_deleted)
                nv_rs_unbound_uvm_gpus[i].bus_deleted = true;
            if (took_pin && !nv_rs_unbound_uvm_gpus[i].module_pinned) {
                nv_rs_unbound_uvm_gpus[i].module_pinned = true;
                took_pin = false;
            }
            if (freeze_slot) {
                if (!nv_rs_unbound_uvm_gpus[i].freeze_slot)
                    nv_rs_unbound_uvm_gpus[i].freeze_slot = freeze_slot;
                else
                    extra_freeze_slot = freeze_slot;
                freeze_slot = NULL;
            }
            disc = nv_rs_unbound_uvm_gpus[i].disconnected;
            tracked = true;
            break;
        }
        if (free_slot < 0 && !nv_rs_unbound_uvm_gpus[i].used)
            free_slot = i;
    }
    if (!tracked && free_slot >= 0) {
        nv_rs_unbound_uvm_gpus[free_slot].used = true;
        nv_rs_unbound_uvm_gpus[free_slot].disconnected = disc;
        nv_rs_unbound_uvm_gpus[free_slot].bus_deleted = bus_deleted;
        nv_rs_unbound_uvm_gpus[free_slot].has_uuid = uuid != NULL;
        nv_rs_unbound_uvm_gpus[free_slot].pci_dma_quiesced = pci_dma_quiesced;
        nv_rs_unbound_uvm_gpus[free_slot].module_pinned = took_pin;
        nv_rs_unbound_uvm_gpus[free_slot].pdev = pci_dev_get(pdev);
        nv_rs_unbound_uvm_gpus[free_slot].gpu_id = gpu_id;
        nv_rs_unbound_uvm_gpus[free_slot].incarnation = incarnation;
        nv_rs_unbound_uvm_gpus[free_slot].freeze_slot = freeze_slot;
        freeze_slot = NULL;
        if (uuid)
            memcpy(nv_rs_unbound_uvm_gpus[free_slot].uuid, uuid,
                   sizeof(nv_rs_unbound_uvm_gpus[free_slot].uuid));
        else
            memset(nv_rs_unbound_uvm_gpus[free_slot].uuid, 0,
                   sizeof(nv_rs_unbound_uvm_gpus[free_slot].uuid));
        took_pin = false;
        tracked = true;
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (!tracked) {
        /* Unbound table is full: transfer existing quarantined RM DMA and UVM
         * backing for this incarnation to permanent per-entry freeze and acquire
         * the permanent frozen-DMA module pin BEFORE releasing any extra per-record
         * pin so backing remains protected without impacting unrelated GPUs.
         * Caller already holds `nv_rs_unbound_uvm_work_lock`. */
        if (nv_rs_rmapi_freeze_quarantined_dma(gpu_id, incarnation))
            nv_rs_pin_frozen_dma_once();
        if (uuid)
            nv_rs_uvm_freeze_retained_backing_uuid_slot(uuid, incarnation, &freeze_slot);
        nv_rs_freeze_adopted_backings_locked(gpu_id, true);
        dev_warn(&pdev->dev,
                 "unbound recovery table full for slot 0x%08x; permanently freezing existing quarantined backing\n",
                 gpu_id);
    }
    *out_free_slot1 = extra_freeze_slot;
    *out_free_slot2 = freeze_slot;
    *out_drop_pin = took_pin;
    if (tracked && !atomic_read(&nv_rs_driver_exiting)) {
        if (oom_retry)
            *out_delay = msecs_to_jiffies(100);
        else if (disc && !disc_already_tried)
            *out_delay = 0;
        else
            *out_delay = msecs_to_jiffies(1000);
        return true;
    }
    return false;
}

/* Reconciles any older unbound pci_dev at the same BDF (`gpu_id`) BEFORE probing a
 * replacement device:
 * - Retires confirmed-disconnected or self-DMA-drained records cleanly (holding
 *   device_lock(&old_pdev->dev) across backing release for live devices).
 * - Never tests the replacement `pdev` as DMA-drain proof for a bus-deleted `old_pdev`
 *   and NEVER transfers unfinished engine teardown to a different `struct pci_dev *`;
 *   instead permanently freezes ONLY `old_pdev`'s existing backing and retires its
 *   non-adoptable engine state so the replacement can probe immediately without old
 *   BAR0 recovery writes touching replacement hardware.
 * - When returning -EBUSY, records `pdev` so the recovery worker automatically re-attaches
 *   it once the blocking record retires. */
static int nv_rs_unbound_uvm_reconcile_slot_on_probe(struct pci_dev *pdev, u32 gpu_id)
{
    bool busy = false;
    bool retry_oom = false;
    int i;

    if (!pdev || gpu_id == U32_MAX)
        return 0;
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        struct pci_dev *old_pdev = NULL;
        u32 old_gpu_id = U32_MAX;
        u64 old_incarnation = 0;
        u8 old_uuid[16];
        bool old_has_uuid = false;
        bool old_disconnected = false;
        bool old_bus_deleted = false;

        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_uvm_gpus[i].used &&
            nv_rs_unbound_uvm_gpus[i].pdev != pdev &&
            nv_rs_unbound_uvm_gpus[i].gpu_id == gpu_id) {
            old_pdev = pci_dev_get(nv_rs_unbound_uvm_gpus[i].pdev);
            old_gpu_id = nv_rs_unbound_uvm_gpus[i].gpu_id;
            old_incarnation = nv_rs_unbound_uvm_gpus[i].incarnation;
            old_has_uuid = nv_rs_unbound_uvm_gpus[i].has_uuid;
            if (old_has_uuid)
                memcpy(old_uuid, nv_rs_unbound_uvm_gpus[i].uuid, sizeof(old_uuid));
            old_disconnected = nv_rs_unbound_uvm_gpus[i].disconnected;
            old_bus_deleted = nv_rs_unbound_uvm_gpus[i].bus_deleted;
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!old_pdev)
            continue;
        if (!old_disconnected && nv_rs_pci_confirmed_disconnected(old_pdev)) {
            old_disconnected = true;
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(i, old_pdev, old_incarnation))
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }
        if (!old_bus_deleted && !device_is_registered(&old_pdev->dev)) {
            old_bus_deleted = true;
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(i, old_pdev, old_incarnation))
                nv_rs_unbound_uvm_gpus[i].bus_deleted = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }

        if (!old_disconnected && !old_bus_deleted) {
            if (nv_rs_unbound_try_quiesce_live_slot(i, old_pdev, old_gpu_id, old_incarnation,
                                                    old_has_uuid, old_uuid, true, true,
                                                    &old_disconnected, &old_bus_deleted,
                                                    &retry_oom) > 0) {
                pci_dev_put(old_pdev);
                continue;
            }
            if (!old_disconnected && !old_bus_deleted) {
                busy = true;
                pci_dev_put(old_pdev);
                continue;
            }
        }

        if (old_disconnected) {
            struct pci_dev *released = NULL;
            bool drop_pin = false;
            void *freeze_slot = NULL;
            bool still_matches = false;

            mutex_lock(&nv_rs_unbound_uvm_work_lock);
            mutex_lock(&nv_rs_unbound_uvm_lock);
            still_matches = nv_rs_unbound_slot_matches_locked(i, old_pdev, old_incarnation);
            mutex_unlock(&nv_rs_unbound_uvm_lock);
            if (still_matches) {
                int qrc = nv_rs_rmapi_mark_gpu_quiesced(old_gpu_id, old_incarnation, true);
                if (qrc > 0) {
                    if (!nv_rs_retire_quiesced_unbound_slot_locked(
                            i, old_pdev, old_gpu_id, old_incarnation, old_has_uuid, old_uuid,
                            true, false, true, &released, &drop_pin, &freeze_slot))
                        busy = true;
                } else if (qrc < 0) {
                    busy = true;
                    retry_oom = true;
                } else {
                    busy = true;
                }
            }
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            if (released)
                pci_dev_put(released);
            if (drop_pin)
                module_put(THIS_MODULE);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
        } else if (old_bus_deleted) {
            struct pci_dev *released = NULL;
            bool drop_pin = false;
            void *freeze_slot = NULL;
            bool still_matches = false;
            bool still_dma_quiesced = false;

            mutex_lock(&nv_rs_unbound_uvm_work_lock);
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_slot_matches_locked(i, old_pdev, old_incarnation)) {
                still_matches = true;
                still_dma_quiesced = nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced;
            }
            mutex_unlock(&nv_rs_unbound_uvm_lock);
            if (still_matches && still_dma_quiesced) {
                int qrc = nv_rs_rmapi_mark_gpu_quiesced(old_gpu_id, old_incarnation, false);
                if (qrc > 0) {
                    if (!nv_rs_retire_quiesced_unbound_slot_locked(
                            i, old_pdev, old_gpu_id, old_incarnation, old_has_uuid, old_uuid,
                            true, false, true, &released, &drop_pin, &freeze_slot))
                        busy = true;
                } else if (qrc < 0) {
                    busy = true;
                    retry_oom = true;
                } else {
                    /* Old pci_dev was deleted from the PCI bus while engine teardown
                     * remained unfinished. NEVER transfer unfinished engine teardown to a
                     * different replacement `struct pci_dev *`; freeze existing backing
                     * and retire the old non-adoptable engine so the replacement probes
                     * cleanly without receiving old BAR0 recovery writes. */
                    if (nv_rs_freeze_and_retire_unbound_slot_locked(
                            i, old_pdev, old_gpu_id, old_incarnation, old_has_uuid, old_uuid, true,
                            &released, &drop_pin)) {
                        dev_warn(&pdev->dev,
                                 "prior bus-deleted GPU incarnation at slot 0x%08x retained unfinished engine teardown; retiring non-adoptable engine and freezing existing quarantined backing while allowing replacement probe\n",
                                 gpu_id);
                    }
                }
            } else if (still_matches) {
                /* Never probe the replacement `pdev` as proof that bus-deleted `old_pdev`
                 * drained DMA. Permanently freeze ONLY `old_pdev`'s existing backing and
                 * retire its record so the replacement can bind immediately. */
                if (nv_rs_freeze_and_retire_unbound_slot_locked(
                        i, old_pdev, old_gpu_id, old_incarnation, old_has_uuid, old_uuid, true,
                        &released, &drop_pin)) {
                    dev_warn(&pdev->dev,
                             "prior unbound GPU incarnation at slot 0x%08x was removed from PCI bus without confirmed DMA drain/disconnect; permanently freezing its existing quarantined backing while allowing replacement probe\n",
                             gpu_id);
                }
            }
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            if (released)
                pci_dev_put(released);
            if (drop_pin)
                module_put(THIS_MODULE);
            nv_rs_uvm_freeze_slot_free(freeze_slot);
        }
        pci_dev_put(old_pdev);
    }
    if (busy) {
        nv_rs_deferred_probe_add(pdev, gpu_id);
        if (!atomic_read(&nv_rs_driver_exiting))
            mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work,
                             msecs_to_jiffies(retry_oom ? 100 : 1000));
        return -EBUSY;
    }
    nv_rs_deferred_probe_clear_pdev(pdev);
    return 0;
}

/* Binds the new probe incarnation into RMAPI, adopting pending BAR0 teardown ONLY for
 * the exact same `struct pci_dev *` across unbind/rebind. Never transfers unfinished
 * engine teardown to a different `struct pci_dev *` merely because BDF matches. */
static int nv_rs_unbound_uvm_adopt_on_probe(struct pci_dev *pdev, u32 gpu_id, u64 incarnation)
{
    struct nv_rs_adopted_uvm_backing *spare_node = NULL;
    struct pci_dev *released = NULL;
    void *extra_freeze_slot = NULL;
    u64 adopted_old_inc = 0;
    bool same_pdev = false;
    bool need_adopted_node = false;
    bool other_blocking = false;
    int i, rc;

    if (!pdev || gpu_id == U32_MAX)
        return 0;

    mutex_lock(&nv_rs_unbound_uvm_work_lock);
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        const struct nv_rs_unbound_uvm_gpu *rec = &nv_rs_unbound_uvm_gpus[i];

        if (!rec->used)
            continue;
        if (rec->pdev == pdev) {
            same_pdev = true;
            if (rec->incarnation != 0)
                adopted_old_inc = rec->incarnation;
            if (rec->has_uuid || rec->module_pinned)
                need_adopted_node = true;
        } else if (rec->gpu_id == gpu_id) {
            other_blocking = true;
        }
    }
    if (other_blocking) {
        nv_rs_deferred_probe_add_locked(pdev, gpu_id, 0);
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        mutex_unlock(&nv_rs_unbound_uvm_work_lock);
        if (!atomic_read(&nv_rs_driver_exiting))
            mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, 0);
        return -EBUSY;
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);

    /* Allocate a dynamic adopted-backing node ONLY when this same-device rebind
     * actually has retired UUID backing or a module pin to adopt; clean replacements
     * skip allocation completely. On -ENOMEM, restore the deferred probe entry with
     * backoff so the recovery worker retries instead of leaving the GPU unbound. */
    if (need_adopted_node) {
        spare_node = kzalloc(sizeof(*spare_node), GFP_KERNEL);
        if (!spare_node) {
            unsigned long backoff = msecs_to_jiffies(100);

            mutex_lock(&nv_rs_unbound_uvm_lock);
            nv_rs_deferred_probe_add_locked(pdev, gpu_id, backoff);
            mutex_unlock(&nv_rs_unbound_uvm_lock);
            mutex_unlock(&nv_rs_unbound_uvm_work_lock);
            if (!atomic_read(&nv_rs_driver_exiting))
                mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, backoff);
            return -ENOMEM;
        }
    }

    rc = nv_rs_rmapi_bind_gpu_incarnation(gpu_id, incarnation, same_pdev,
                                          same_pdev ? adopted_old_inc : 0);
    if (rc == 0) {
        mutex_lock(&nv_rs_unbound_uvm_lock);
        for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
            struct nv_rs_unbound_uvm_gpu *rec = &nv_rs_unbound_uvm_gpus[i];
            if (!rec->used || rec->pdev != pdev)
                continue;
            extra_freeze_slot = rec->freeze_slot;
            rec->freeze_slot = NULL;
            if (rec->has_uuid || rec->module_pinned)
                nv_rs_adopted_backing_add_locked(gpu_id, rec->incarnation,
                                                 rec->has_uuid, rec->uuid,
                                                 rec->module_pinned, &extra_freeze_slot,
                                                 &spare_node);
            released = rec->pdev;
            memset(rec, 0, sizeof(*rec));
            break;
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
    } else if (rc == -ENOMEM) {
        unsigned long backoff = msecs_to_jiffies(100);

        mutex_lock(&nv_rs_unbound_uvm_lock);
        nv_rs_deferred_probe_add_locked(pdev, gpu_id, backoff);
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        mutex_unlock(&nv_rs_unbound_uvm_work_lock);
        kfree(spare_node);
        if (!atomic_read(&nv_rs_driver_exiting))
            mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, backoff);
        return rc;
    }
    mutex_unlock(&nv_rs_unbound_uvm_work_lock);
    kfree(spare_node);
    nv_rs_uvm_freeze_slot_free(extra_freeze_slot);
    if (released)
        pci_dev_put(released);
    return rc;
}

static void nv_rs_pci_finish_remove_quiesce(struct pci_dev *pdev, u32 gpu_id, u64 incarnation,
                                            const u8 *gpu_uuid, int pci_quiesce,
                                            void *freeze_slot)
{
    if (gpu_id != U32_MAX) {
        int qrc;
        bool arm_work = false;
        unsigned long work_delay = 0;
        bool drop_pin = false;
        void *free_slot1 = NULL;
        void *free_slot2 = NULL;

        /* Serialize quiesce marking, retained UVM backing release, and any unbound
         * recovery record publication under `nv_rs_unbound_uvm_work_lock` so no
         * replacement incarnation can bind or record teardown state in between, and
         * call the `_locked` adopted backing release helper to avoid reacquiring the
         * work lock. */
        mutex_lock(&nv_rs_unbound_uvm_work_lock);
        qrc = (pci_quiesce > 0)
                  ? nv_rs_rmapi_mark_gpu_quiesced(gpu_id, incarnation, pci_quiesce == 2)
                  : 0;
        if (qrc > 0) {
            bool uvm_released = !gpu_uuid ||
                                nv_rs_uvm_try_release_retained_backing_uuid(gpu_id, gpu_uuid,
                                                                            incarnation);
            nv_rs_pci_release_adopted_quiesced_uuids_locked(gpu_id, true, false);
            if (uvm_released) {
                free_slot1 = freeze_slot;
            } else if (gpu_uuid && nv_rs_uvm_backing_is_frozen(gpu_uuid, incarnation)) {
                if (nv_rs_rmapi_freeze_quarantined_dma(gpu_id, incarnation))
                    nv_rs_pin_frozen_dma_once();
                nv_rs_uvm_freeze_retained_backing_uuid_slot(gpu_uuid, incarnation, &freeze_slot);
                nv_rs_freeze_adopted_backings_locked(gpu_id, true);
                free_slot1 = freeze_slot;
            } else {
                /* RMAPI confirmed quiescence, but UVM refused release (e.g., UUID/incarnation
                 * could not be revalidated or bridge still holds matching unfrozen backing):
                 * publish the unbound recovery record BEFORE dropping `nv_rs_unbound_uvm_work_lock`,
                 * retaining `freeze_slot` and a module pin so no replacement can slip in ahead
                 * of publication and the worker retries release or rebind/replacement can still
                 * adopt or freeze it cleanly. */
                arm_work = nv_rs_unbound_uvm_track_locked(
                    pdev, gpu_id, incarnation, gpu_uuid, pci_quiesce == 1, false,
                    pci_quiesce == 2, true, freeze_slot, &work_delay, &drop_pin,
                    &free_slot1, &free_slot2);
            }
        } else {
            bool has_quarantined_dma = nv_rs_rmapi_gpu_has_quarantined_dma(gpu_id);
            arm_work = nv_rs_unbound_uvm_track_locked(
                pdev, gpu_id, incarnation, gpu_uuid, pci_quiesce == 1, qrc < 0,
                pci_quiesce == 2, has_quarantined_dma, freeze_slot, &work_delay, &drop_pin,
                &free_slot1, &free_slot2);
        }
        mutex_unlock(&nv_rs_unbound_uvm_work_lock);
        nv_rs_uvm_freeze_slot_free(free_slot1);
        nv_rs_uvm_freeze_slot_free(free_slot2);
        if (drop_pin)
            module_put(THIS_MODULE);
        if (arm_work && !atomic_read(&nv_rs_driver_exiting))
            mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, work_delay);
    } else {
        nv_rs_uvm_freeze_slot_free(freeze_slot);
    }
}

static void nv_rs_unbound_uvm_cleanup_all(void)
{
    struct pci_dev *dropped[NV_RS_MAX_UNBOUND_UVM_GPUS];
    void *dropped_slots[NV_RS_MAX_UNBOUND_UVM_GPUS];
    LIST_HEAD(adopted_free);
    struct nv_rs_adopted_uvm_backing *adopted, *tmp;
    int dropped_cnt = 0;
    int i;

    atomic_set(&nv_rs_driver_exiting, 1);
    if (nv_rs_pci_bus_nb_registered) {
        bus_unregister_notifier(&pci_bus_type, &nv_rs_pci_bus_nb);
        nv_rs_pci_bus_nb_registered = false;
    }
    cancel_delayed_work_sync(&nv_rs_unbound_uvm_work);
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_unbound_uvm_gpus[i].used) {
            dropped[dropped_cnt] = nv_rs_unbound_uvm_gpus[i].pdev;
            dropped_slots[dropped_cnt] = nv_rs_unbound_uvm_gpus[i].freeze_slot;
            dropped_cnt++;
            memset(&nv_rs_unbound_uvm_gpus[i], 0, sizeof(nv_rs_unbound_uvm_gpus[i]));
        }
    }
    list_splice_init(&nv_rs_adopted_uvm_backings, &adopted_free);
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < dropped_cnt; i++) {
        pci_dev_put(dropped[i]);
        nv_rs_uvm_freeze_slot_free(dropped_slots[i]);
    }
    list_for_each_entry_safe(adopted, tmp, &adopted_free, node) {
        list_del(&adopted->node);
        nv_rs_uvm_freeze_slot_free(adopted->freeze_slot);
        kfree(adopted);
    }

    dropped_cnt = 0;
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_deferred_probes[i].used) {
            dropped[dropped_cnt++] = nv_rs_deferred_probes[i].pdev;
            memset(&nv_rs_deferred_probes[i], 0, sizeof(nv_rs_deferred_probes[i]));
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < dropped_cnt; i++)
        pci_dev_put(dropped[i]);
    nv_rs_uvm_freeze_cleanup_all();
}
#endif

#define NV_RS_PM_ACTION_HIBERNATE 0u
#define NV_RS_PM_ACTION_STANDBY   1u
#define NV_RS_PM_RESUME_RESTART_RUNTIME (1u << 1)
#ifdef NV_RS_PCI_TEST_EDU
static char *pci_target = "";
#else
static char *pci_target = "*";
#endif
module_param(pci_target, charp, 0400);
MODULE_PARM_DESC(pci_target, "Explicit BDF (or comma-separated BDF list, or * [default]) for ownership/bring-up; empty acquires no GPUs");

static bool nv_rs_pci_target_matches(const char *target, const char *bdf)
{
    size_t bdf_len;
    const char *p;

    if (!target || !target[0] || !bdf)
        return false;
    if (target[0] == '*' && target[1] == '\0')
        return true;
    bdf_len = strlen(bdf);
    p = target;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t tok_len = comma ? (size_t)(comma - p) : strlen(p);
        if (tok_len == bdf_len && strncmp(p, bdf, bdf_len) == 0)
            return true;
        if (!comma)
            break;
        p = comma + 1;
    }
    return false;
}
/* Register reads for the RM API device node: the locked BAR0 read of the PCI lease. The
 * node only reads (rmapi_node.h); the lease reference taken at probe is dropped by it. */
static int nv_rs_rmapi_read32(void *cookie, u64 offset, u32 *value)
{
    return nv_rs_pci_read32(cookie, offset, value);
}
static void nv_rs_rmapi_release(void *cookie)
{
    nv_rs_pci_put(cookie);
}
#ifdef CONFIG_PCI_IOV
static struct pci_driver nv_rs_driver;
static struct workqueue_struct *nv_rs_sriov_wq;
static DEFINE_MUTEX(nv_rs_sriov_guard_lock);
static LIST_HEAD(nv_rs_sriov_disabling_list);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_sriov_drain_wq);

struct nv_rs_sriov_disable_work {
    struct delayed_work dwork;
    struct list_head node;
    struct pci_dev *pdev;
};

static bool nv_rs_sriov_disabling_empty(void)
{
    bool empty;

    mutex_lock(&nv_rs_sriov_guard_lock);
    empty = list_empty(&nv_rs_sriov_disabling_list);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return empty;
}

static void nv_rs_sriov_drain_and_destroy_wq(void)
{
    if (!nv_rs_sriov_wq)
        return;
    /* Wait for all tracked deferred VF teardowns (including any armed 10 ms
     * delayed_work retry timers) to complete and unlink themselves before
     * calling destroy_workqueue(), since destroy_workqueue() on Linux 6.6
     * does not drain timer-pending delayed work. */
    wait_event(nv_rs_sriov_drain_wq, nv_rs_sriov_disabling_empty());
    destroy_workqueue(nv_rs_sriov_wq);
    nv_rs_sriov_wq = NULL;
}

static bool nv_rs_sriov_teardown_pending(const struct pci_dev *pdev)
{
    struct nv_rs_sriov_disable_work *dw;
    bool pending = false;

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_for_each_entry(dw, &nv_rs_sriov_disabling_list, node) {
        if (dw->pdev == pdev) {
            pending = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return pending;
}
#endif

#ifdef CONFIG_PM
static int nv_rs_pci_recover_runtime_pm(struct nv_rs_gpu_owner *owner);
#endif

static int nv_rs_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    struct nv_rs_gpu_owner *owner;
    struct nv_rs_pci *lease;
    struct nv_rs_probe_info info;
    int error;
    (void)id;
    if (!nv_rs_pci_target_matches(pci_target, pci_name(pdev))) return -ENODEV;
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_teardown_pending(pdev)) {
        dev_info(&pdev->dev,
                 "deferring PF probe while prior deferred SR-IOV teardown is in progress\n");
        return -EBUSY;
    }
#endif
    if (!nv_rs_pci_admitted((pdev->class >> 16) & 0xff,
            (pdev->class >> 8) & 0xff, pdev->vendor, pdev->device,
            pdev->subsystem_vendor, pdev->subsystem_device)) {
        dev_info(&pdev->dev,
                 "nvdriver: pci_admitted rejected class=0x%02x subclass=0x%02x vendor=0x%04x device=0x%04x subsys=0x%04x:0x%04x\n",
                 (pdev->class >> 16) & 0xff, (pdev->class >> 8) & 0xff,
                 pdev->vendor, pdev->device,
                 pdev->subsystem_vendor, pdev->subsystem_device);
        return -ENODEV;
    }
#ifndef NV_RS_PCI_TEST_EDU
    /* Refuse same-slot reuse until any older unbound incarnation at this BDF
     * has retired its recovery record cleanly. */
    error = nv_rs_unbound_uvm_reconcile_slot_on_probe(pdev, nv_rs_pdev_gpu_id(pdev));
    if (error) {
        dev_warn(&pdev->dev,
                 "deferring probe while prior unbound GPU incarnation at this slot has pending recovery (%d)\n",
                 error);
        return error;
    }
#endif
    error = nv_rs_pci_open(pdev, &lease);
    if (error) return error;
    nv_rs_sriov_maybe_unhide_msix(pdev);
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_is_armed() && nv_rs_sriov_is_target_dev(pdev) && !pdev->is_physfn) {
        dev_warn(&pdev->dev,
                 "sriov_reveal: SR-IOV is uninitialized on this device (is_physfn=0); "
                 "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
    }
#endif
    error = nv_rs_pci_read32(lease, 0, &info.boot0);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 4, &info.boot1);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 0xa00, &info.boot42);
    if (error) goto fail_lease;
    if (info.boot0 == U32_MAX || info.boot42 == U32_MAX) {
        error = -ENODEV; goto fail_lease;
    }
    info.vendor = pdev->vendor; info.device = pdev->device;
    info.subvendor = pdev->subsystem_vendor; info.subdevice = pdev->subsystem_device;
    error = nv_rs_gpu_owner_create(lease, &info, &owner);
    if (error) goto fail_lease;
#ifdef CONFIG_PM
    nv_rs_gpu_owner_set_rpm_recover_cb(owner, nv_rs_pci_recover_runtime_pm);
#endif
#ifndef NV_RS_PCI_TEST_EDU
    {
        void *freeze_slot = nv_rs_uvm_freeze_slot_alloc();
        if (!freeze_slot) {
            nv_rs_gpu_owner_remove(owner);
            if (READ_ONCE(nv_rs_reprobing_pdev) == pdev)
                nv_rs_deferred_probe_requeue_oom(pdev);
            return -ENOMEM;
        }
        nv_rs_gpu_owner_set_freeze_slot(owner, freeze_slot);
    }
    /* Complete incarnation binding and any same-device pending-teardown adoption
     * BEFORE publishing the GPU misc device so first open cannot observe the new
     * incarnation before prior pending engines are retagged into it. */
    error = nv_rs_unbound_uvm_adopt_on_probe(pdev, nv_rs_pci_gpu_id(lease),
                                             nv_rs_pci_incarnation(lease));
    if (error) {
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
#endif
    pci_set_drvdata(pdev, owner);
    error = nv_rs_gpu_owner_register_open(owner);
    if (error) {
        pci_set_drvdata(pdev, NULL);
#ifndef NV_RS_PCI_TEST_EDU
        {
            u32 gpu_id = nv_rs_pci_gpu_id(lease);
            u64 incarnation = nv_rs_pci_incarnation(lease);
            u8 gpu_uuid[16];
            bool has_uuid = (gpu_id != U32_MAX) &&
                            nv_rs_uvm_bridge_gpu_uuid_by_id(gpu_id, (uintptr_t)pdev, gpu_uuid);
            void *freeze_slot = nv_rs_gpu_owner_take_freeze_slot(owner);
            int pci_quiesce;

            if (has_uuid)
                nv_rs_uvm_notify_gpu_remove_uuid(gpu_uuid, incarnation);
            pci_quiesce = nv_rs_gpu_owner_remove_quiesce(owner, gpu_id != U32_MAX);
            nv_rs_pci_finish_remove_quiesce(pdev, gpu_id, incarnation,
                                            has_uuid ? gpu_uuid : NULL,
                                            pci_quiesce, freeze_slot);
        }
#else
        nv_rs_gpu_owner_remove(owner);
#endif
        return error;
    }
    /* RM API inventory (NV_ESC_CARD_INFO, probed ids). Failure only hides the GPU there. */
    error = nv_rs_rmapi_node_gpu_add(pdev, info.boot0);
    if (error < 0)
        dev_warn(&pdev->dev, "not listed on the RM API control node (%d)\n", error);
    else {
        if (nv_rs_pci_get(lease) &&
            nv_rs_rmapi_node_gpu_reader(pdev, nv_rs_rmapi_read32, nv_rs_rmapi_release, lease))
            nv_rs_pci_put(lease);
        nv_rs_rmapi_node_gpu_runtime(pdev, owner);
    }
    if (nv_rs_hwmon_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register /sys/class/hwmon sensor node\n");
    dev_info(&pdev->dev,
             nv_rs_runtime_engines()
                 ? "Rust PCI/DMA preparation complete; runtime engines armed for first open\n"
                 : "Rust PCI/DMA preparation complete; runtime_engines=0 (engine initialization and CUDA disabled)\n");
    return 0;
fail_lease:
    nv_rs_pci_mark_removed(lease);
    nv_rs_pci_put(lease);
    return error;
}
#ifdef CONFIG_PCI_IOV
static void nv_rs_sriov_disable_work_fn(struct work_struct *work)
{
    struct nv_rs_sriov_disable_work *dw =
        container_of(to_delayed_work(work), struct nv_rs_sriov_disable_work, dwork);
    struct pci_dev *pdev = dw->pdev;
    bool should_disable;

    /* Acquire device_lock without blocking so we never stall the workqueue or
     * ABBA-deadlock with concurrent PF removal (pci_rescan_remove_lock ->
     * device_lock). If device_lock is busy (e.g., nv_rs_remove() is still
     * unwinding inside device_release_driver() after clearing pdev->driver),
     * requeue this work item and keep dw->node on nv_rs_sriov_disabling_list
     * until we acquire device_lock and decide whether disable is needed.
     * Never hold device_lock across pci_disable_sriov()/sriov_del_vfs(). */
    if (!device_trylock(&pdev->dev)) {
        queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, msecs_to_jiffies(10));
        return;
    }

    should_disable = !pdev->driver && pdev->is_physfn && pci_num_vf(pdev) > 0;
    device_unlock(&pdev->dev);

    if (should_disable) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "leaving %d assigned SR-IOV VF(s) enabled after PF unbind\n",
                     pci_num_vf(pdev));
        } else {
            pci_disable_sriov(pdev);
        }
    }

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_del(&dw->node);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    wake_up_all(&nv_rs_sriov_drain_wq);

    pci_dev_put(pdev);
    kfree(dw);
}
#endif

static void nv_rs_remove(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
#ifndef NV_RS_PCI_TEST_EDU
    struct nv_rs_pci *pci = NULL;
    u32 gpu_id = U32_MAX;
    u64 incarnation = 0;
    u8 gpu_uuid[16];
    bool has_uuid = false;
    int pci_quiesce = 0;
    void *freeze_slot = NULL;
#endif
    if (!owner) return;
#ifndef NV_RS_PCI_TEST_EDU
    freeze_slot = nv_rs_gpu_owner_take_freeze_slot(owner);
    pci = nv_rs_gpu_owner_pci_get(owner);
    if (pci) {
        gpu_id = nv_rs_pci_gpu_id(pci);
        incarnation = nv_rs_pci_incarnation(pci);
        if (gpu_id != U32_MAX)
            has_uuid = nv_rs_uvm_bridge_gpu_uuid_by_id(gpu_id, (uintptr_t)pdev, gpu_uuid);
        nv_rs_pci_put(pci);
    }
#endif
#ifdef CONFIG_PCI_IOV
    if (pdev->is_physfn && pci_num_vf(pdev) > 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "removing PF with %d assigned VFs enabled; leaving assigned VFs intact\n",
                     pci_num_vf(pdev));
        } else if (nv_rs_sriov_wq) {
            /* Defer pci_disable_sriov() to nv_rs_sriov_wq while recording pdev on
             * nv_rs_sriov_disabling_list BEFORE returning so rebind cannot race
             * teardown and neither .remove() nor the worker holds device_lock
             * across pci_disable_sriov()/sriov_del_vfs(). */
            struct nv_rs_sriov_disable_work *dw = kzalloc(sizeof(*dw), GFP_KERNEL);
            if (dw) {
                INIT_DELAYED_WORK(&dw->dwork, nv_rs_sriov_disable_work_fn);
                INIT_LIST_HEAD(&dw->node);
                dw->pdev = pci_dev_get(pdev);
                mutex_lock(&nv_rs_sriov_guard_lock);
                list_add_tail(&dw->node, &nv_rs_sriov_disabling_list);
                queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, 0);
                mutex_unlock(&nv_rs_sriov_guard_lock);
            } else {
                dev_warn(&pdev->dev,
                         "failed to queue deferred SR-IOV disable for %d unassigned VFs; disable via sriov_numvfs=0 after rebind\n",
                         pci_num_vf(pdev));
            }
        }
    }
#endif
    /* No engines/IRQs are active during current preparation. Future runtime
     * must quiesce them before this final driver-reference handoff. */
    nv_rs_open_trace("remove-enter");
    nv_rs_gpu_owner_cancel_rpm_recovery(owner);
    nv_rs_hwmon_unregister(pdev);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
#ifndef NV_RS_PCI_TEST_EDU
    /* Stop and drain any bridge BAR0 poller targeting this GPU BEFORE
     * nv_rs_gpu_owner_remove_quiesce drops the PCI lease and unmaps BAR0. */
    if (has_uuid)
        nv_rs_uvm_notify_gpu_remove_uuid(gpu_uuid, incarnation);
    pci_quiesce = nv_rs_gpu_owner_remove_quiesce(owner, gpu_id != U32_MAX);
    nv_rs_pci_finish_remove_quiesce(pdev, gpu_id, incarnation,
                                    has_uuid ? gpu_uuid : NULL,
                                    pci_quiesce, freeze_slot);
#else
    nv_rs_gpu_owner_remove(owner);
#endif
    nv_rs_open_trace("remove-exit");
}

#ifdef CONFIG_PCI_IOV
static int nv_rs_sriov_configure(struct pci_dev *pdev, int num_vfs)
{
    int error;
    int max_vfs;

    if (num_vfs < 0)
        return -EINVAL;
    if (num_vfs == 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev, "cannot disable SR-IOV while VFs are assigned\n");
            return -EBUSY;
        }
        pci_disable_sriov(pdev);
        return 0;
    }

    if (!pdev->is_physfn) {
        dev_err(&pdev->dev,
                "SR-IOV is uninitialized on this device (is_physfn=0); "
                "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
        return -ENODEV;
    }

    max_vfs = nv_rs_sriov_effective_limit(pdev);
    if (max_vfs < 0) {
        dev_err(&pdev->dev,
                "failed to verify SR-IOV capability layout/InitialVFs (%d); refusing to enable VFs\n",
                max_vfs);
        return max_vfs;
    }
    if (max_vfs > 0 && num_vfs > max_vfs) {
        dev_err(&pdev->dev,
                "requested %d VFs exceeds effective SR-IOV limit %d (ARI=%d)\n",
                num_vfs, max_vfs,
                (pdev->bus && pci_ari_enabled(pdev->bus)) ? 1 : 0);
        return -ERANGE;
    }

    error = pci_enable_sriov(pdev, num_vfs);
    if (error)
        return error;
    return pci_num_vf(pdev);
}
#endif

#ifdef CONFIG_PM
/* Faithful 580.178.04 S3/S4 & RTD3 power-management lifecycle matching
 * nvidia/nv.c (nv_pmops_*, nvidia_suspend/resume, nvidia_transition_dynamic_power)
 * and nv-kernel.o_binary (rm_power_management @ 0x6ee4bd0,
 * rm_transition_dynamic_power @ 0x6ee4ee0). */
static int nv_rs_pm_suspend_rollback_pci(struct pci_dev *pdev, bool disable_dev)
{
    pci_clear_master(pdev);
    pci_save_state(pdev);
    if (disable_dev)
        pci_disable_device(pdev);
    return pci_set_power_state(pdev, PCI_D3hot);
}

/* Direct runtime-PM recovery path used when a prior runtime-resume failure
 * (e.g., pending teardown retry failure) latched Linux's dev->power.runtime_error.
 * Caller holds owner->rpm_recover_lock and is outside any PM resume callback.
 * Keeps Bus Master disabled throughout recovery and clears Linux's PM error
 * latch ONLY after PCI power/enable state, Rust PM state, and Linux PM status
 * strictly agree. */
static int nv_rs_pci_recover_runtime_pm(struct nv_rs_gpu_owner *owner)
{
    struct nv_rs_pci *lease;
    struct device *dev;
    struct pci_dev *pdev;
    void *gpu;
    u32 flags = 0;
    int decision, error = 0;

    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease)
        return -ENODEV;
    if (nv_rs_pci_is_removed(lease)) {
        nv_rs_pci_put(lease);
        return -ENODEV;
    }
    dev = nv_rs_pci_device(lease);
    if (!dev) {
        nv_rs_pci_put(lease);
        return -ENODEV;
    }
    pdev = to_pci_dev(dev);
    gpu = nv_rs_gpu_owner_state(owner);

    /* Disable runtime PM without triggering a resume so any in-flight RPM
     * callback finishes before we inspect or modify PCI/PM state. */
    __pm_runtime_disable(dev, false);
    if (READ_ONCE(dev->power.runtime_error) == 0) {
        nv_rs_gpu_owner_clear_rpm_recovery(owner);
        pm_runtime_enable(dev);
        nv_rs_pci_put(lease);
        return 0;
    }
    if (nv_rs_gpu_pm_is_suspended(gpu)) {
        pm_runtime_enable(dev);
        nv_rs_pci_put(lease);
        return -EBUSY;
    }

    decision = nv_rs_gpu_pm_runtime_resume(gpu, &flags);
    if (decision < 0) {
        error = -EIO;
    } else if (decision == 0) {
        if (!pm_runtime_status_suspended(dev) &&
            READ_ONCE(pdev->current_state) == PCI_D0) {
            error = pm_runtime_set_active(dev);
            if (!error)
                nv_rs_gpu_owner_clear_rpm_recovery(owner);
        } else {
            error = -EIO;
        }
    } else {
        pci_set_power_state(pdev, PCI_D0);
        pci_restore_state(pdev);
        pci_clear_master(pdev);
        error = pci_enable_device_mem(pdev);
        if (error) {
            nv_rs_pm_suspend_rollback_pci(pdev, false);
            error = -EIO;
        } else {
            pci_clear_master(pdev);
            if (nv_rs_gpu_pm_verify_alive(gpu)) {
                nv_rs_pm_suspend_rollback_pci(pdev, true);
                error = -EIO;
            } else {
#ifndef NV_RS_PCI_TEST_EDU
                error = nv_rs_rmapi_retry_pending_teardown(lease);
#else
                error = 0;
#endif
                if (error) {
                    dev_err(dev,
                            "pending teardown retry failed during runtime PM recovery (%d); keeping bus master off\n",
                            error);
                    nv_rs_pm_suspend_rollback_pci(pdev, true);
                    error = -EIO;
                } else {
                    /* Teardown is now confirmed clear (or none pending).
                     * First try returning PCI cleanly to D3hot/disabled with Bus Master off
                     * so hardware state, Rust PM state (RUNTIME_SUSPENDED), and Linux PM
                     * status (RPM_SUSPENDED) agree before clearing dev->power.runtime_error.
                     * If the device cannot complete the D3hot round trip (e.g.
                     * PCI_DEV_FLAGS_NO_D3 or D3hot refused), complete active D0 recovery
                     * instead so the device is not permanently stuck with runtime_error
                     * latched after teardown has cleared, while keeping the fail-closed DMA
                     * gate intact on any failure. */
                    if (!nv_rs_pm_suspend_rollback_pci(pdev, true) &&
                        READ_ONCE(pdev->current_state) == PCI_D3hot) {
                        error = pm_runtime_set_suspended(dev);
                        if (!error)
                            nv_rs_gpu_owner_clear_rpm_recovery(owner);
                    } else {
                        bool restarted_runtime = false;

                        pci_set_power_state(pdev, PCI_D0);
                        pci_restore_state(pdev);
                        pci_clear_master(pdev);
                        error = pci_enable_device_mem(pdev);
                        if (error) {
                            nv_rs_pm_suspend_rollback_pci(pdev, false);
                            error = -EIO;
                        } else {
                            pci_clear_master(pdev);
                            if (READ_ONCE(pdev->current_state) != PCI_D0 ||
                                nv_rs_gpu_pm_verify_alive(gpu)) {
                                nv_rs_pm_suspend_rollback_pci(pdev, true);
                                error = -EIO;
                            } else {
                                pci_set_master(pdev);
                                if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) &&
                                    nv_rs_runtime_engines()) {
                                    nv_rs_gpu_owner_pm_resume_enter(owner);
                                    nv_rs_pci_pm_resume_enter(lease);
                                    error = nv_rs_gpu_owner_runtime_start(owner);
                                    nv_rs_pci_pm_resume_leave(lease);
                                    nv_rs_gpu_owner_pm_resume_leave(owner);
                                    if (!error)
                                        restarted_runtime = true;
                                }
                                if (error) {
                                    nv_rs_pm_suspend_rollback_pci(pdev, true);
                                    error = -EIO;
                                } else {
                                    error = pm_runtime_set_active(dev);
                                    if (!error) {
                                        nv_rs_gpu_pm_runtime_resume_finish(gpu);
                                        nv_rs_gpu_owner_clear_rpm_recovery(owner);
                                    } else {
                                        if (restarted_runtime)
                                            nv_rs_gpu_owner_runtime_stop(owner);
                                        nv_rs_pm_suspend_rollback_pci(pdev, true);
                                        error = -EIO;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    pm_runtime_enable(dev);
    nv_rs_pci_put(lease);
    return error;
}

static int nv_rs_pm_do_suspend(struct device *dev, u32 action)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 gpu_id = 0;
    int decision;
    bool lost;

    if (!owner)
        return 0;
    nv_rs_gpu_owner_pause_rpm_recovery(owner);
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_suspend_begin(gpu, action,
                                          nv_rs_gpu_owner_runtime_active(owner), &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0) {
        if (action == NV_RS_PM_ACTION_STANDBY) {
            pci_clear_master(pdev);
            pci_save_state(pdev);
        }
        return 0;
    }
    if (decision == 2) {
        /* Prior system resume failed before recovery completed; do not count this as a
         * nested suspension (suspend_count stays 0) so the next resume performs full
         * BAR0 verification, pending teardown retry, and engine restart. */
        pci_clear_master(pdev);
        pci_save_state(pdev);
        pci_set_power_state(pdev, PCI_D3hot);
        return 0;
    }

    /* Notify modeset first (nv.c:4527), then quiesce runtime engines/channels. */
    nv_rs_modeset_notify_suspend(gpu_id);
    lost = nv_rs_gpu_pm_verify_alive(gpu) != 0;
    nv_rs_rmapi_revoke_runtime_userd(gpu_id, lost);
    if (!lost)
        /* Wait for worker retirement before disabling PCI / entering D3hot:
         * modeset suspend and USERD VMA revocation have already occurred, so
         * entering D3hot with a live worker is unsafe and mid-teardown cannot
         * be rolled back without first retiring the worker. */
        nv_rs_gpu_owner_runtime_stop(owner);
    else
        dev_warn(dev, "GPU appears lost during PM suspend; skipping engine teardown\n");

    /* Clear Bus Master BEFORE saving PCI state so pci_restore_state() on resume
     * never transiently re-enables DMA before BAR0 liveness and pending teardown
     * retry confirm hardware quiescence. */
    pci_clear_master(pdev);
    pci_save_state(pdev);
    pci_disable_device(pdev);
    pci_set_power_state(pdev, PCI_D3hot);
    return 0;
}

static int nv_rs_pm_do_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id = 0;
    int decision, error;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_resume_begin(gpu, &flags, &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0)
        return 0;

    pci_set_power_state(pdev, PCI_D0);
    pci_restore_state(pdev);
    /* Defense-in-depth: keep Bus Master disabled across memory enable, BAR0
     * liveness verification, and any pending teardown retry. */
    pci_clear_master(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) {
        dev_err(dev, "pci_enable_device_mem failed on PM resume (%d)\n", error);
        nv_rs_gpu_pm_resume_fail(gpu);
        return -EIO;
    }
    pci_clear_master(pdev);

    error = nv_rs_gpu_pm_verify_alive(gpu);
    if (error) {
        dev_err(dev, "GPU BAR0 PMC_BOOT_0 verification failed on PM resume (%d)\n", error);
        pci_disable_device(pdev);
        nv_rs_gpu_pm_resume_fail(gpu);
        return -EIO;
    }
#ifndef NV_RS_PCI_TEST_EDU
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        error = lease ? nv_rs_rmapi_retry_pending_teardown(lease) : -ENODEV;
        if (lease)
            nv_rs_pci_put(lease);
        if (error) {
            dev_err(dev, "pending teardown retry failed on PM resume (%d); keeping bus master off\n",
                    error);
            pci_disable_device(pdev);
            nv_rs_gpu_pm_resume_fail(gpu);
            return -EIO;
        }
    }
#endif
    pci_set_master(pdev);
    nv_rs_rmapi_runtime_userd_ready(gpu_id, true);
    {
        bool restarted_runtime = false;

        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            nv_rs_gpu_owner_pm_resume_enter(owner);
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start(owner);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            nv_rs_gpu_owner_pm_resume_leave(owner);
            if (error) {
                dev_err(dev, "runtime engine bring-up failed on PM resume (%d)\n", error);
                nv_rs_rmapi_revoke_runtime_userd(gpu_id, false);
                pci_clear_master(pdev);
                pci_disable_device(pdev);
                nv_rs_gpu_pm_resume_fail(gpu);
                return -EIO;
            }
            restarted_runtime = true;
        }

        if (READ_ONCE(dev->power.runtime_error) != 0 ||
            nv_rs_gpu_owner_rpm_recovery_needed(owner)) {
            __pm_runtime_disable(dev, false);
            error = pm_runtime_set_active(dev);
            if (!error) {
                nv_rs_gpu_pm_resume_finish(gpu);
                nv_rs_gpu_owner_clear_rpm_recovery(owner);
                pm_runtime_enable(dev);
            } else {
                dev_err(dev,
                        "pm_runtime_set_active failed during system PM resume (%d); rolling back\n",
                        error);
                if (restarted_runtime)
                    nv_rs_gpu_owner_runtime_stop(owner);
                nv_rs_rmapi_revoke_runtime_userd(gpu_id, false);
                pci_clear_master(pdev);
                pci_disable_device(pdev);
                nv_rs_gpu_pm_resume_fail(gpu);
                pm_runtime_enable(dev);
                return -EIO;
            }
        } else {
            nv_rs_gpu_pm_resume_finish(gpu);
        }
    }
    /* Notify modeset after GPU and runtime engines are restored (nv.c:4590). */
    nv_rs_modeset_notify_resume(gpu_id);
    return 0;
}

static int nv_rs_pmops_suspend(struct device *dev)
{
    int error = nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY);
    if (error) {
        struct nv_rs_gpu_owner *owner = pci_get_drvdata(to_pci_dev(dev));
        if (owner)
            nv_rs_gpu_pm_suspend_rollback(nv_rs_gpu_owner_state(owner));
        nv_rs_pm_do_resume(dev);
    }
    return error ? -EIO : 0;
}

static int nv_rs_pmops_resume(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_freeze(struct device *dev)
{
    int error = nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_HIBERNATE);
    if (error) {
        struct nv_rs_gpu_owner *owner = pci_get_drvdata(to_pci_dev(dev));
        if (owner)
            nv_rs_gpu_pm_suspend_rollback(nv_rs_gpu_owner_state(owner));
        nv_rs_pm_do_resume(dev);
    }
    return error ? -EIO : 0;
}

static int nv_rs_pmops_thaw(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_poweroff(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_restore(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_runtime_suspend(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    int decision;

    if (!owner)
        return 0;
    decision = nv_rs_gpu_pm_runtime_suspend(nv_rs_gpu_owner_state(owner),
                                            nv_rs_gpu_owner_runtime_active(owner));
    if (decision == -EAGAIN)
        return -EAGAIN;
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        nv_rs_gpu_owner_runtime_stop(owner);
        /* Clear Bus Master BEFORE saving PCI state so pci_restore_state() on
         * runtime resume cannot transiently re-enable DMA before quiescence checks. */
        pci_clear_master(pdev);
        pci_save_state(pdev);
        pci_disable_device(pdev);
        pci_set_power_state(pdev, PCI_D3hot);
    }
    return 0;
}

static int nv_rs_pmops_runtime_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    int decision, error;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_runtime_resume(gpu, &flags);
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        pci_set_power_state(pdev, PCI_D0);
        pci_restore_state(pdev);
        pci_clear_master(pdev);
        error = pci_enable_device_mem(pdev);
        if (error) {
            nv_rs_pm_suspend_rollback_pci(pdev, false);
            nv_rs_gpu_owner_schedule_rpm_recovery(owner);
            return -EIO;
        }
        pci_clear_master(pdev);
        if (nv_rs_gpu_pm_verify_alive(gpu)) {
            nv_rs_pm_suspend_rollback_pci(pdev, true);
            nv_rs_gpu_owner_schedule_rpm_recovery(owner);
            return -EIO;
        }
#ifndef NV_RS_PCI_TEST_EDU
        {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            error = lease ? nv_rs_rmapi_retry_pending_teardown(lease) : -ENODEV;
            if (lease)
                nv_rs_pci_put(lease);
            if (error) {
                dev_err(dev,
                        "pending teardown retry failed on runtime PM resume (%d); keeping bus master off\n",
                        error);
                nv_rs_pm_suspend_rollback_pci(pdev, true);
                nv_rs_gpu_owner_schedule_rpm_recovery(owner);
                return -EIO;
            }
        }
#endif
        pci_set_master(pdev);
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            nv_rs_gpu_owner_pm_resume_enter(owner);
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start(owner);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            nv_rs_gpu_owner_pm_resume_leave(owner);
            if (error) {
                nv_rs_pm_suspend_rollback_pci(pdev, true);
                nv_rs_gpu_owner_schedule_rpm_recovery(owner);
                return -EIO;
            }
        }
        nv_rs_gpu_pm_runtime_resume_finish(gpu);
        nv_rs_gpu_owner_clear_rpm_recovery(owner);
    }
    return 0;
}

static const struct dev_pm_ops nv_rs_pm_ops = {
    .suspend         = nv_rs_pmops_suspend,
    .resume          = nv_rs_pmops_resume,
    .freeze          = nv_rs_pmops_freeze,
    .thaw            = nv_rs_pmops_thaw,
    .poweroff        = nv_rs_pmops_poweroff,
    .restore         = nv_rs_pmops_restore,
    .runtime_suspend = nv_rs_pmops_runtime_suspend,
    .runtime_resume  = nv_rs_pmops_runtime_resume,
};
#endif /* CONFIG_PM */

/* Match stock 580.178.04 nv_pci_shutdown (nvidia/nv-pci.c:786-816): keep Bus
 * Master enabled while the bounded runtime-worker stop cleanly unloads any
 * active GSP session (which requires DMA for the unload RPC), then clear Bus
 * Master Enable once the stop completes or its deadline expires. */
static void nv_rs_shutdown(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner)
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
    pci_clear_master(pdev);
    udelay(1);
}

static pci_ers_result_t nv_rs_aer_error_detected(struct pci_dev *pdev,
                                                 pci_channel_state_t state)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    bool worker_stopped = true;
    dev_err(&pdev->dev, "nvidia_rs: PCIe AER error detected (state=%d)\n", state);
    /* Contain DMA immediately before waiting on the runtime worker, bound the
     * wait so PCIe AER receives the recovery decision promptly, and reassert
     * Bus Master clear afterward in case an in-flight bring-up re-enabled it. */
    pci_clear_master(pdev);
    if (owner) {
        nv_rs_gpu_owner_set_aer_recovering(owner, true);
        worker_stopped = nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
    }
    pci_clear_master(pdev);
    if (state == pci_channel_io_perm_failure)
        return PCI_ERS_RESULT_DISCONNECT;
    /* Refuse slot reset if the runtime worker did not retire before the
     * deadline so the PCI core never resets the device while the worker can
     * still issue MMIO or re-enable Bus Master. */
    if (!worker_stopped) {
        dev_err(&pdev->dev,
                "nvidia_rs: runtime worker did not retire during AER; disconnecting device\n");
        return PCI_ERS_RESULT_DISCONNECT;
    }
    return PCI_ERS_RESULT_NEED_RESET;
}

static pci_ers_result_t nv_rs_aer_slot_reset(struct pci_dev *pdev)
{
    if (pci_enable_device_mem(pdev))
        return PCI_ERS_RESULT_DISCONNECT;
    pci_set_master(pdev);
    return PCI_ERS_RESULT_RECOVERED;
}

static void nv_rs_aer_resume(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner) {
        /* Reclaim any runtime worker whose stop timed out during error_detected
         * and retired while the PCIe slot was being reset. */
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
        nv_rs_gpu_owner_set_aer_recovering(owner, false);
    }
    dev_info(&pdev->dev, "nvidia_rs: PCIe AER resume complete\n");
}

static const struct pci_error_handlers nv_rs_err_handlers = {
    .error_detected = nv_rs_aer_error_detected,
    .slot_reset     = nv_rs_aer_slot_reset,
    .resume         = nv_rs_aer_resume,
};

static const struct pci_device_id nv_rs_ids[] = {
    { .vendor = 0x10de, .device = PCI_ANY_ID, .subvendor = PCI_ANY_ID,
      .subdevice = PCI_ANY_ID, .class = PCI_BASE_CLASS_DISPLAY << 16,
      .class_mask = 0xff0000 },
    {0}
};
/* No MODULE_DEVICE_TABLE: do not autoload/compete for devices by product list. */
static struct pci_driver nv_rs_driver = {
    .name = "nvidia_rs", .id_table = nv_rs_ids,
    .probe = nv_rs_probe, .remove = nv_rs_remove,
#ifdef CONFIG_PCI_IOV
    .sriov_configure = nv_rs_sriov_configure,
#endif
    .shutdown = nv_rs_shutdown,
    .err_handler = &nv_rs_err_handlers,
#ifdef CONFIG_PM
    .driver.pm = &nv_rs_pm_ops,
#endif
};
int nv_rs_pci_driver_register(void)
{
    int error;
#ifndef NV_RS_PCI_TEST_EDU
    atomic_set(&nv_rs_driver_exiting, 0);
#endif
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_wq = alloc_ordered_workqueue("nv_rs_sriov", 0);
    if (!nv_rs_sriov_wq)
        return -ENOMEM;
#endif
    error = nv_rs_gpu_owner_queue_init();
    if (error) {
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        return error;
    }
#ifndef NV_RS_PCI_TEST_EDU
    if (bus_register_notifier(&pci_bus_type, &nv_rs_pci_bus_nb) == 0)
        nv_rs_pci_bus_nb_registered = true;
#endif
    error = pci_register_driver(&nv_rs_driver);
    if (error) {
#ifndef NV_RS_PCI_TEST_EDU
        if (nv_rs_pci_bus_nb_registered) {
            bus_unregister_notifier(&pci_bus_type, &nv_rs_pci_bus_nb);
            nv_rs_pci_bus_nb_registered = false;
        }
#endif
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
    error = nv_rs_platform_driver_register();
    if (error) {
#ifndef NV_RS_PCI_TEST_EDU
        atomic_set(&nv_rs_driver_exiting, 1);
        cancel_delayed_work_sync(&nv_rs_unbound_uvm_work);
#endif
        pci_unregister_driver(&nv_rs_driver);
#ifndef NV_RS_PCI_TEST_EDU
        nv_rs_unbound_uvm_cleanup_all();
#endif
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
    return 0;
}
void nv_rs_pci_driver_unregister(void)
{
#ifndef NV_RS_PCI_TEST_EDU
    atomic_set(&nv_rs_driver_exiting, 1);
    cancel_delayed_work_sync(&nv_rs_unbound_uvm_work);
#endif
    nv_rs_platform_driver_unregister();
    pci_unregister_driver(&nv_rs_driver);
#ifndef NV_RS_PCI_TEST_EDU
    nv_rs_unbound_uvm_cleanup_all();
#endif
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_drain_and_destroy_wq();
#endif
    /* External GPU leases pin the module. Base-only removal may queue cleanup
     * during exit; the owner queue waits for every pending timer/worker owner. */
    nv_rs_gpu_owner_queue_destroy();
}
