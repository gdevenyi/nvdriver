// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/notifier.h>
#include <linux/pm.h>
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
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);
#ifndef NV_RS_PCI_TEST_EDU
extern bool nv_rs_uvm_bridge_gpu_uuid_by_id(u32 gpu_id, uintptr_t pci_dev_cookie, u8 *uuid_out);
extern int nv_rs_rmapi_mark_gpu_quiesced(u32 gpu_id, u64 incarnation, bool disconnected);
extern int nv_rs_rmapi_bind_gpu_incarnation(u32 gpu_id, u64 incarnation, bool adopt_pending);
extern int nv_rs_rmapi_retry_pending_teardown(struct nv_rs_pci *pci);
extern void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid);
extern void nv_rs_uvm_release_retained_backing_uuid(const u8 *uuid);

/* Tracks GPUs unbound with unconfirmed PCI DMA drain or pending RMAPI teardown so a
 * subsequent physical disconnect / hot-remove of the already-unbound pci_dev still
 * confirms quiescence and releases any module-pinned UVM host backing. */
#define NV_RS_MAX_UNBOUND_UVM_GPUS 32

struct nv_rs_unbound_uvm_gpu {
    bool used;
    bool disconnected;
    bool has_uuid;
    bool pci_dma_quiesced;
    struct pci_dev *pdev;
    u32 gpu_id;
    u64 incarnation;
    u8 uuid[16];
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
static bool nv_rs_pci_bus_nb_registered;

static void nv_rs_unbound_uvm_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_unbound_uvm_work, nv_rs_unbound_uvm_work_fn);

/* Requires permanent disconnection established by the PCI core so a transient
 * config-space error or 0xffff read on a still-present GPU cannot discard
 * pending teardown or release quarantined backing prematurely. */
static bool nv_rs_pci_confirmed_disconnected(struct pci_dev *pdev)
{
    return pdev && pci_dev_is_disconnected(pdev);
}

static void nv_rs_unbound_uvm_work_fn(struct work_struct *work)
{
    bool retry_oom = false;
    bool any_remaining = false;
    int i;

    (void)work;
    mutex_lock(&nv_rs_unbound_uvm_work_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        struct pci_dev *pdev = NULL;
        u32 gpu_id = U32_MAX;
        u64 incarnation = 0;
        u8 uuid[16];
        bool has_uuid = false;
        bool disc = false;
        bool dma_quiesced = false;

        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_uvm_gpus[i].used) {
            pdev = pci_dev_get(nv_rs_unbound_uvm_gpus[i].pdev);
            gpu_id = nv_rs_unbound_uvm_gpus[i].gpu_id;
            incarnation = nv_rs_unbound_uvm_gpus[i].incarnation;
            has_uuid = nv_rs_unbound_uvm_gpus[i].has_uuid;
            if (has_uuid)
                memcpy(uuid, nv_rs_unbound_uvm_gpus[i].uuid, sizeof(uuid));
            disc = nv_rs_unbound_uvm_gpus[i].disconnected;
            dma_quiesced = nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced;
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!pdev)
            continue;

        if (!disc && nv_rs_pci_confirmed_disconnected(pdev)) {
            disc = true;
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_uvm_gpus[i].used && nv_rs_unbound_uvm_gpus[i].pdev == pdev)
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }

        if (disc || dma_quiesced) {
            int qrc = nv_rs_rmapi_mark_gpu_quiesced(gpu_id, incarnation, disc);
            if (qrc > 0) {
                struct pci_dev *released = NULL;

                if (has_uuid)
                    nv_rs_uvm_release_retained_backing_uuid(uuid);
                mutex_lock(&nv_rs_unbound_uvm_lock);
                if (nv_rs_unbound_uvm_gpus[i].used && nv_rs_unbound_uvm_gpus[i].pdev == pdev) {
                    released = nv_rs_unbound_uvm_gpus[i].pdev;
                    memset(&nv_rs_unbound_uvm_gpus[i], 0, sizeof(nv_rs_unbound_uvm_gpus[i]));
                }
                mutex_unlock(&nv_rs_unbound_uvm_lock);
                if (released)
                    pci_dev_put(released);
            } else if (qrc < 0) {
                /* Only allocation failures in record_quiesced use the short 100 ms retry. */
                retry_oom = true;
            }
        }
        pci_dev_put(pdev);
    }

    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_unbound_uvm_gpus[i].used) {
            any_remaining = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    mutex_unlock(&nv_rs_unbound_uvm_work_lock);

    if (any_remaining)
        schedule_delayed_work(&nv_rs_unbound_uvm_work,
                              msecs_to_jiffies(retry_oom ? 100 : 1000));
}

static int nv_rs_pci_bus_notify(struct notifier_block *nb, unsigned long action, void *data)
{
    struct device *dev = data;
    bool matched = false;
    int i;

    (void)nb;
    if (!dev || (action != BUS_NOTIFY_DEL_DEVICE && action != BUS_NOTIFY_REMOVED_DEVICE))
        return NOTIFY_DONE;

    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_unbound_uvm_gpus[i].used && &nv_rs_unbound_uvm_gpus[i].pdev->dev == dev) {
            if (pci_dev_is_disconnected(nv_rs_unbound_uvm_gpus[i].pdev))
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            matched = true;
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (matched)
        mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, 0);
    return NOTIFY_DONE;
}

static struct notifier_block nv_rs_pci_bus_nb = {
    .notifier_call = nv_rs_pci_bus_notify,
};

static void nv_rs_unbound_uvm_track(struct pci_dev *pdev, u32 gpu_id, u64 incarnation,
                                    const u8 *uuid, bool pci_dma_quiesced, bool oom_retry,
                                    bool disc_already_tried)
{
    int i, free_slot = -1;
    bool tracked = false;
    bool disc;

    if (!pdev || gpu_id == U32_MAX)
        return;
    disc = nv_rs_pci_confirmed_disconnected(pdev);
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
            if (pci_dma_quiesced)
                nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced = true;
            if (disc)
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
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
        nv_rs_unbound_uvm_gpus[free_slot].has_uuid = uuid != NULL;
        nv_rs_unbound_uvm_gpus[free_slot].pci_dma_quiesced = pci_dma_quiesced;
        nv_rs_unbound_uvm_gpus[free_slot].pdev = pci_dev_get(pdev);
        nv_rs_unbound_uvm_gpus[free_slot].gpu_id = gpu_id;
        nv_rs_unbound_uvm_gpus[free_slot].incarnation = incarnation;
        if (uuid)
            memcpy(nv_rs_unbound_uvm_gpus[free_slot].uuid, uuid,
                   sizeof(nv_rs_unbound_uvm_gpus[free_slot].uuid));
        else
            memset(nv_rs_unbound_uvm_gpus[free_slot].uuid, 0,
                   sizeof(nv_rs_unbound_uvm_gpus[free_slot].uuid));
        tracked = true;
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (tracked) {
        unsigned long delay;
        if (oom_retry)
            delay = msecs_to_jiffies(100);
        else if (disc && !disc_already_tried)
            delay = 0;
        else
            delay = msecs_to_jiffies(1000);
        mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work, delay);
    }
}

/* Reconciles any older unbound pci_dev at the same BDF (`gpu_id`) BEFORE probing a
 * replacement device. Returns 0 only when no older incarnation at `gpu_id` remains
 * unretired; returns -EBUSY otherwise so slot reuse cannot proceed while an older
 * recovery record is still pending. */
static int nv_rs_unbound_uvm_reconcile_slot_on_probe(struct pci_dev *pdev, u32 gpu_id)
{
    bool busy = false;
    bool retry_oom = false;
    int i;

    if (!pdev || gpu_id == U32_MAX)
        return 0;
    mutex_lock(&nv_rs_unbound_uvm_work_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        struct pci_dev *old_pdev = NULL;
        u32 old_gpu_id = U32_MAX;
        u64 old_incarnation = 0;
        u8 old_uuid[16];
        bool old_has_uuid = false;
        bool old_disconnected = false;
        bool old_dma_quiesced = false;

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
            old_dma_quiesced = nv_rs_unbound_uvm_gpus[i].pci_dma_quiesced;
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
        if (!old_pdev)
            continue;
        if (!old_disconnected && nv_rs_pci_confirmed_disconnected(old_pdev)) {
            old_disconnected = true;
            mutex_lock(&nv_rs_unbound_uvm_lock);
            if (nv_rs_unbound_uvm_gpus[i].used && nv_rs_unbound_uvm_gpus[i].pdev == old_pdev)
                nv_rs_unbound_uvm_gpus[i].disconnected = true;
            mutex_unlock(&nv_rs_unbound_uvm_lock);
        }
        if (old_disconnected || old_dma_quiesced) {
            int qrc = nv_rs_rmapi_mark_gpu_quiesced(old_gpu_id, old_incarnation, old_disconnected);
            if (qrc > 0) {
                struct pci_dev *released = NULL;

                if (old_has_uuid)
                    nv_rs_uvm_release_retained_backing_uuid(old_uuid);
                mutex_lock(&nv_rs_unbound_uvm_lock);
                if (nv_rs_unbound_uvm_gpus[i].used && nv_rs_unbound_uvm_gpus[i].pdev == old_pdev) {
                    released = nv_rs_unbound_uvm_gpus[i].pdev;
                    memset(&nv_rs_unbound_uvm_gpus[i], 0, sizeof(nv_rs_unbound_uvm_gpus[i]));
                }
                mutex_unlock(&nv_rs_unbound_uvm_lock);
                if (released)
                    pci_dev_put(released);
            } else {
                busy = true;
                if (qrc < 0)
                    retry_oom = true;
            }
        } else {
            busy = true;
        }
        pci_dev_put(old_pdev);
    }
    mutex_unlock(&nv_rs_unbound_uvm_work_lock);
    if (busy) {
        mod_delayed_work(system_wq, &nv_rs_unbound_uvm_work,
                         msecs_to_jiffies(retry_oom ? 100 : 1000));
        return -EBUSY;
    }
    return 0;
}

/* Binds the new probe incarnation into RMAPI and clears any same-pdev unbound entry. */
static int nv_rs_unbound_uvm_adopt_on_probe(struct pci_dev *pdev, u32 gpu_id, u64 incarnation)
{
    struct pci_dev *released = NULL;
    bool same_pdev = false;
    bool other_pending = false;
    int same_idx = -1;
    int i, rc;

    if (!pdev || gpu_id == U32_MAX)
        return 0;
    mutex_lock(&nv_rs_unbound_uvm_work_lock);
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (!nv_rs_unbound_uvm_gpus[i].used)
            continue;
        if (nv_rs_unbound_uvm_gpus[i].pdev == pdev) {
            same_pdev = true;
            same_idx = i;
        } else if (nv_rs_unbound_uvm_gpus[i].gpu_id == gpu_id) {
            other_pending = true;
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
    if (other_pending) {
        mutex_unlock(&nv_rs_unbound_uvm_work_lock);
        return -EBUSY;
    }
    rc = nv_rs_rmapi_bind_gpu_incarnation(gpu_id, incarnation, same_pdev);
    if (rc == 0 && same_idx >= 0) {
        mutex_lock(&nv_rs_unbound_uvm_lock);
        if (nv_rs_unbound_uvm_gpus[same_idx].used &&
            nv_rs_unbound_uvm_gpus[same_idx].pdev == pdev) {
            released = nv_rs_unbound_uvm_gpus[same_idx].pdev;
            memset(&nv_rs_unbound_uvm_gpus[same_idx], 0,
                   sizeof(nv_rs_unbound_uvm_gpus[same_idx]));
        }
        mutex_unlock(&nv_rs_unbound_uvm_lock);
    }
    mutex_unlock(&nv_rs_unbound_uvm_work_lock);
    if (released)
        pci_dev_put(released);
    return rc;
}

static void nv_rs_unbound_uvm_cleanup_all(void)
{
    int i;

    if (nv_rs_pci_bus_nb_registered) {
        bus_unregister_notifier(&pci_bus_type, &nv_rs_pci_bus_nb);
        nv_rs_pci_bus_nb_registered = false;
    }
    cancel_delayed_work_sync(&nv_rs_unbound_uvm_work);
    mutex_lock(&nv_rs_unbound_uvm_lock);
    for (i = 0; i < NV_RS_MAX_UNBOUND_UVM_GPUS; i++) {
        if (nv_rs_unbound_uvm_gpus[i].used) {
            struct pci_dev *pdev = nv_rs_unbound_uvm_gpus[i].pdev;
            memset(&nv_rs_unbound_uvm_gpus[i], 0, sizeof(nv_rs_unbound_uvm_gpus[i]));
            pci_dev_put(pdev);
        }
    }
    mutex_unlock(&nv_rs_unbound_uvm_lock);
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
    error = nv_rs_gpu_owner_register_open(owner);
    if (error) {
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
    pci_set_drvdata(pdev, owner);
#ifndef NV_RS_PCI_TEST_EDU
    error = nv_rs_unbound_uvm_adopt_on_probe(pdev, nv_rs_pci_gpu_id(lease),
                                             nv_rs_pci_incarnation(lease));
    if (error) {
        pci_set_drvdata(pdev, NULL);
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
#endif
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
#endif
    if (!owner) return;
#ifndef NV_RS_PCI_TEST_EDU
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
    nv_rs_hwmon_unregister(pdev);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
#ifndef NV_RS_PCI_TEST_EDU
    /* Stop and drain any bridge BAR0 poller targeting this GPU BEFORE
     * nv_rs_gpu_owner_remove_quiesce drops the PCI lease and unmaps BAR0. */
    if (has_uuid)
        nv_rs_uvm_notify_gpu_remove_uuid(gpu_uuid);
    pci_quiesce = nv_rs_gpu_owner_remove_quiesce(owner, gpu_id != U32_MAX);
    if (gpu_id != U32_MAX) {
        int qrc = (pci_quiesce > 0)
                      ? nv_rs_rmapi_mark_gpu_quiesced(gpu_id, incarnation, pci_quiesce == 2)
                      : 0;
        if (qrc > 0) {
            if (has_uuid)
                nv_rs_uvm_release_retained_backing_uuid(gpu_uuid);
        } else {
            nv_rs_unbound_uvm_track(pdev, gpu_id, incarnation, has_uuid ? gpu_uuid : NULL,
                                    pci_quiesce == 1, qrc < 0, pci_quiesce == 2);
        }
    }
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
    if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        if (lease)
            nv_rs_pci_pm_resume_enter(lease);
        error = nv_rs_gpu_owner_runtime_start(owner);
        if (lease) {
            nv_rs_pci_pm_resume_leave(lease);
            nv_rs_pci_put(lease);
        }
        if (error) {
            dev_err(dev, "runtime engine bring-up failed on PM resume (%d)\n", error);
            pci_clear_master(pdev);
            pci_disable_device(pdev);
            nv_rs_gpu_pm_resume_fail(gpu);
            return -EIO;
        }
    }

    nv_rs_gpu_pm_resume_finish(gpu);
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
        if (error)
            return -EIO;
        pci_clear_master(pdev);
        if (nv_rs_gpu_pm_verify_alive(gpu)) {
            pci_disable_device(pdev);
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
                pci_disable_device(pdev);
                return -EIO;
            }
        }
#endif
        pci_set_master(pdev);
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start(owner);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            if (error) {
                pci_clear_master(pdev);
                pci_disable_device(pdev);
                return -EIO;
            }
        }
        nv_rs_gpu_pm_runtime_resume_finish(gpu);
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
    error = pci_register_driver(&nv_rs_driver);
    if (error) {
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
    error = nv_rs_platform_driver_register();
    if (error) {
        pci_unregister_driver(&nv_rs_driver);
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
#ifndef NV_RS_PCI_TEST_EDU
    if (bus_register_notifier(&pci_bus_type, &nv_rs_pci_bus_nb) == 0)
        nv_rs_pci_bus_nb_registered = true;
#endif
    return 0;
}
void nv_rs_pci_driver_unregister(void)
{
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
