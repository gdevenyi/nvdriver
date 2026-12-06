// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/atomic.h>
#include <linux/delay.h>
#include <linux/pm.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/string.h>
#include "pci_adapter.h"
#include "pci_driver.h"
#include "platform_driver.h"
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
extern void nv_rs_gpu_pm_resume_finish(void *storage);
extern int nv_rs_gpu_pm_runtime_suspend(void *storage, bool runtime_was_active);
extern int nv_rs_gpu_pm_runtime_resume(void *storage, u32 *out_flags);
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);
#ifndef NV_RS_PCI_TEST_EDU
extern bool nv_rs_uvm_bridge_gpu_uuid_by_id(u32 gpu_id, u8 *uuid_out);
extern bool nv_rs_rmapi_mark_gpu_quiesced(u32 gpu_id);
extern void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid);
extern void nv_rs_uvm_release_retained_backing_uuid(const u8 *uuid);
extern bool nv_rs_uvm_has_retained_backing_uuid(const u8 *uuid);
extern bool nv_rs_uvm_has_unscoped_retained_backing(void);

static struct pci_driver nv_rs_driver;
static bool nv_rs_driver_registered;

/* Kernel-enforced open-admission drain gate & retained-pin accounting so
 * uninstall can prove zero open clients/holders exist without TOCTOU races. */
static atomic_t nv_rs_draining = ATOMIC_INIT(0);
static DEFINE_SPINLOCK(nv_rs_retained_pin_lock);
static int nv_rs_retained_pin_count;

#define NV_RS_MAX_PENDING_UVM_PCI 32
struct nv_rs_pending_uvm_pci_entry {
    bool used;
    struct pci_dev *pdev;
    u32 gpu_id;
    u8 uuid[16];
};
static DEFINE_MUTEX(nv_rs_pending_uvm_lock);
static struct nv_rs_pending_uvm_pci_entry nv_rs_pending_uvm_pci[NV_RS_MAX_PENDING_UVM_PCI];

bool nv_rs_module_is_draining(void)
{
    smp_mb();
    return atomic_read(&nv_rs_draining) != 0;
}

void nv_rs_retained_pin_get(void)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_retained_pin_lock, flags);
    __module_get(THIS_MODULE);
    nv_rs_retained_pin_count++;
    spin_unlock_irqrestore(&nv_rs_retained_pin_lock, flags);
}

void nv_rs_retained_pin_put(void)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_retained_pin_lock, flags);
    if (!WARN_ON_ONCE(nv_rs_retained_pin_count <= 0))
        nv_rs_retained_pin_count--;
    module_put(THIS_MODULE);
    spin_unlock_irqrestore(&nv_rs_retained_pin_lock, flags);
}

static void nv_rs_pci_record_pending_uvm(struct pci_dev *pdev, u32 gpu_id, const u8 *uuid)
{
    int i, free_idx = -1;

    if (!pdev || !uuid)
        return;
    mutex_lock(&nv_rs_pending_uvm_lock);
    for (i = 0; i < NV_RS_MAX_PENDING_UVM_PCI; i++) {
        if (nv_rs_pending_uvm_pci[i].used && nv_rs_pending_uvm_pci[i].pdev == pdev) {
            nv_rs_pending_uvm_pci[i].gpu_id = gpu_id;
            memcpy(nv_rs_pending_uvm_pci[i].uuid, uuid, 16);
            mutex_unlock(&nv_rs_pending_uvm_lock);
            return;
        }
        if (!nv_rs_pending_uvm_pci[i].used && free_idx < 0)
            free_idx = i;
    }
    if (free_idx >= 0) {
        nv_rs_pending_uvm_pci[free_idx].used = true;
        nv_rs_pending_uvm_pci[free_idx].pdev = pci_dev_get(pdev);
        nv_rs_pending_uvm_pci[free_idx].gpu_id = gpu_id;
        memcpy(nv_rs_pending_uvm_pci[free_idx].uuid, uuid, 16);
    }
    mutex_unlock(&nv_rs_pending_uvm_lock);
}

void nv_rs_pci_clear_pending_uvm_uuid(const u8 *uuid)
{
    int i;

    if (!uuid)
        return;
    for (i = 0; i < NV_RS_MAX_PENDING_UVM_PCI; i++) {
        struct pci_dev *put_dev = NULL;

        mutex_lock(&nv_rs_pending_uvm_lock);
        if (nv_rs_pending_uvm_pci[i].used &&
            memcmp(nv_rs_pending_uvm_pci[i].uuid, uuid, 16) == 0) {
            put_dev = nv_rs_pending_uvm_pci[i].pdev;
            memset(&nv_rs_pending_uvm_pci[i], 0, sizeof(nv_rs_pending_uvm_pci[i]));
        }
        mutex_unlock(&nv_rs_pending_uvm_lock);
        if (put_dev)
            pci_dev_put(put_dev);
    }
}

static void nv_rs_pci_clear_all_pending_uvm(void)
{
    int i;

    for (i = 0; i < NV_RS_MAX_PENDING_UVM_PCI; i++) {
        struct pci_dev *put_dev = NULL;

        mutex_lock(&nv_rs_pending_uvm_lock);
        if (nv_rs_pending_uvm_pci[i].used) {
            put_dev = nv_rs_pending_uvm_pci[i].pdev;
            memset(&nv_rs_pending_uvm_pci[i], 0, sizeof(nv_rs_pending_uvm_pci[i]));
        }
        mutex_unlock(&nv_rs_pending_uvm_lock);
        if (put_dev)
            pci_dev_put(put_dev);
    }
}

static int nv_rs_pci_recover_pending_uvm(struct pci_dev *pdev)
{
    int i;
    bool found = false;
    u32 gpu_id = U32_MAX;
    u8 uuid[16];

    mutex_lock(&nv_rs_pending_uvm_lock);
    for (i = 0; i < NV_RS_MAX_PENDING_UVM_PCI; i++) {
        if (nv_rs_pending_uvm_pci[i].used && nv_rs_pending_uvm_pci[i].pdev == pdev) {
            found = true;
            gpu_id = nv_rs_pending_uvm_pci[i].gpu_id;
            memcpy(uuid, nv_rs_pending_uvm_pci[i].uuid, sizeof(uuid));
            break;
        }
    }
    mutex_unlock(&nv_rs_pending_uvm_lock);
    if (!found)
        return 0;
    if (nv_rs_pci_quiesce_dma_pdev_locked(pdev) != 0)
        return -EAGAIN;
    if (!nv_rs_rmapi_mark_gpu_quiesced(gpu_id))
        return -EAGAIN;
    nv_rs_uvm_release_retained_backing_uuid(uuid);
    nv_rs_pci_clear_pending_uvm_uuid(uuid);
    return 0;
}

static void nv_rs_pci_retry_pending_uvm_drain(void)
{
    int i;

    for (i = 0; i < NV_RS_MAX_PENDING_UVM_PCI; i++) {
        struct pci_dev *pdev = NULL;
        u32 gpu_id = U32_MAX;
        u8 uuid[16];

        mutex_lock(&nv_rs_pending_uvm_lock);
        if (nv_rs_pending_uvm_pci[i].used && nv_rs_pending_uvm_pci[i].pdev) {
            pdev = pci_dev_get(nv_rs_pending_uvm_pci[i].pdev);
            gpu_id = nv_rs_pending_uvm_pci[i].gpu_id;
            memcpy(uuid, nv_rs_pending_uvm_pci[i].uuid, sizeof(uuid));
        }
        mutex_unlock(&nv_rs_pending_uvm_lock);
        if (!pdev)
            continue;
        if (nv_rs_pci_try_drain_unbound_pdev(pdev) == 0 &&
            nv_rs_rmapi_mark_gpu_quiesced(gpu_id)) {
            nv_rs_uvm_release_retained_backing_uuid(uuid);
            nv_rs_pci_clear_pending_uvm_uuid(uuid);
        }
        pci_dev_put(pdev);
    }
}

static int nv_rs_draining_set(const char *val, const struct kernel_param *kp)
{
    bool v = false;
    int rc = kstrtobool(val, &v);

    (void)kp;
    if (rc)
        return rc;
    atomic_set(&nv_rs_draining, v ? 1 : 0);
    smp_mb();
    return 0;
}

static int nv_rs_draining_get(char *buf, const struct kernel_param *kp)
{
    (void)kp;
    return scnprintf(buf, PAGE_SIZE, "%d\n", atomic_read(&nv_rs_draining) ? 1 : 0);
}

static const struct kernel_param_ops nv_rs_draining_ops = {
    .set = nv_rs_draining_set,
    .get = nv_rs_draining_get,
};
module_param_cb(draining, &nv_rs_draining_ops, NULL, 0644);
MODULE_PARM_DESC(draining, "When 1, reject new device opens with -EBUSY while draining retained pins for unload");

static int nv_rs_retained_only_get(char *buf, const struct kernel_param *kp)
{
    unsigned long flags;
    int pins, refs;

    (void)kp;
    if (!nv_rs_module_is_draining())
        return scnprintf(buf, PAGE_SIZE, "0\n");
    spin_lock_irqsave(&nv_rs_retained_pin_lock, flags);
    pins = nv_rs_retained_pin_count;
    refs = module_refcount(THIS_MODULE);
    spin_unlock_irqrestore(&nv_rs_retained_pin_lock, flags);
    return scnprintf(buf, PAGE_SIZE, "%d\n", (pins > 0 && refs == pins) ? 1 : 0);
}

static const struct kernel_param_ops nv_rs_retained_only_ops = {
    .get = nv_rs_retained_only_get,
};
module_param_cb(retained_only, &nv_rs_retained_only_ops, NULL, 0444);
MODULE_PARM_DESC(retained_only, "1 iff draining=1, retained pins > 0, and every module refcount is accounted for by internal retained pins");

struct nv_rs_retained_bdf_ctx {
    char *buf;
    int pos;
    bool unscoped;
};

static int nv_rs_retained_bdf_cb(struct device *dev, void *data)
{
    struct nv_rs_retained_bdf_ctx *ctx = data;
    struct pci_dev *pdev = to_pci_dev(dev);
    u32 gpu_id;
    u8 uuid[16];
    bool match = ctx->unscoped || nv_rs_pci_has_retained_devinit(pdev);

    if (!match) {
        gpu_id = (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
                 ((u32)pdev->bus->number << 8) |
                 (u32)PCI_SLOT(pdev->devfn);
        if (nv_rs_uvm_bridge_gpu_uuid_by_id(gpu_id, uuid) &&
            nv_rs_uvm_has_retained_backing_uuid(uuid))
            match = true;
    }
    if (match && ctx->pos < (int)PAGE_SIZE - 1)
        ctx->pos += scnprintf(ctx->buf + ctx->pos, PAGE_SIZE - (size_t)ctx->pos,
                              "%s\n", pci_name(pdev));
    return 0;
}

static int nv_rs_retained_bdfs_get(char *buf, const struct kernel_param *kp)
{
    struct nv_rs_retained_bdf_ctx ctx = {
        .buf = buf,
        .pos = 0,
        .unscoped = nv_rs_uvm_has_unscoped_retained_backing(),
    };

    (void)kp;
    if (READ_ONCE(nv_rs_driver_registered))
        (void)driver_for_each_device(&nv_rs_driver.driver, NULL, &ctx, nv_rs_retained_bdf_cb);
    if (ctx.pos == 0)
        buf[0] = '\0';
    return ctx.pos;
}

static const struct kernel_param_ops nv_rs_retained_bdfs_ops = {
    .get = nv_rs_retained_bdfs_get,
};
module_param_cb(retained_bdfs, &nv_rs_retained_bdfs_ops, NULL, 0444);
MODULE_PARM_DESC(retained_bdfs, "Newline-separated PCI BDFs currently bound to nvidia_rs that hold retained devinit/UVM DMA pins");

static int nv_rs_retry_retained_drain_set(const char *val, const struct kernel_param *kp)
{
    bool v = false;
    int rc = kstrtobool(val, &v);

    (void)kp;
    if (rc)
        return rc;
    if (v)
        nv_rs_pci_retry_pending_uvm_drain();
    return 0;
}

static const struct kernel_param_ops nv_rs_retry_retained_drain_ops = {
    .set = nv_rs_retry_retained_drain_set,
};
module_param_cb(retry_retained_drain, &nv_rs_retry_retained_drain_ops, NULL, 0200);
MODULE_PARM_DESC(retry_retained_drain, "Write 1 to retry PCI DMA drain on previously unbound GPUs with retained UVM backing");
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
static int nv_rs_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    struct nv_rs_gpu_owner *owner;
    struct nv_rs_pci *lease;
    struct nv_rs_probe_info info;
    int error;
    (void)id;
    if (!nv_rs_pci_target_matches(pci_target, pci_name(pdev))) return -ENODEV;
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
    error = nv_rs_pci_recover_pending_uvm(pdev);
    if (error) return error;
#endif
    error = nv_rs_pci_open(pdev, &lease);
    if (error) return error;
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
static void nv_rs_remove(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
#ifndef NV_RS_PCI_TEST_EDU
    struct nv_rs_pci *pci = NULL;
    u32 gpu_id = U32_MAX;
    u8 gpu_uuid[16];
    bool has_uuid = false;
    bool pci_dma_safe = false;
#endif
    if (!owner) return;
#ifndef NV_RS_PCI_TEST_EDU
    pci = nv_rs_gpu_owner_pci_get(owner);
    if (pci) {
        gpu_id = nv_rs_pci_gpu_id(pci);
        if (gpu_id != U32_MAX)
            has_uuid = nv_rs_uvm_bridge_gpu_uuid_by_id(gpu_id, gpu_uuid);
        nv_rs_pci_put(pci);
    }
#endif
    /* No engines/IRQs are active during current preparation. Future runtime
     * must quiesce them before this final driver-reference handoff. */
    nv_rs_hwmon_unregister(pdev);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
#ifndef NV_RS_PCI_TEST_EDU
    /* Stop and drain any bridge BAR0 poller targeting this GPU BEFORE
     * nv_rs_gpu_owner_remove_quiesce drops the PCI lease and unmaps BAR0. */
    if (has_uuid)
        nv_rs_uvm_notify_gpu_remove_uuid(gpu_uuid);
    pci_dma_safe = nv_rs_gpu_owner_remove_quiesce(owner, has_uuid);
    if (pci_dma_safe && has_uuid && nv_rs_rmapi_mark_gpu_quiesced(gpu_id))
        nv_rs_uvm_release_retained_backing_uuid(gpu_uuid);
    else if (has_uuid)
        nv_rs_pci_record_pending_uvm(pdev, gpu_id, gpu_uuid);
#else
    nv_rs_gpu_owner_remove(owner);
#endif
}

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
        if (action == NV_RS_PM_ACTION_STANDBY)
            pci_save_state(pdev);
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
    error = pci_enable_device_mem(pdev);
    if (error) {
        dev_err(dev, "pci_enable_device_mem failed on PM resume (%d)\n", error);
        nv_rs_gpu_pm_resume_finish(gpu);
        return -EIO;
    }
    pci_set_master(pdev);

    error = nv_rs_gpu_pm_verify_alive(gpu);
    if (error) {
        dev_err(dev, "GPU BAR0 PMC_BOOT_0 verification failed on PM resume (%d)\n", error);
        nv_rs_gpu_pm_resume_finish(gpu);
        return -EIO;
    }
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
            nv_rs_gpu_pm_resume_finish(gpu);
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
        error = pci_enable_device_mem(pdev);
        if (error)
            return -EIO;
        pci_set_master(pdev);
        if (nv_rs_gpu_pm_verify_alive(gpu))
            return -EIO;
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start(owner);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            if (error)
                return -EIO;
        }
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
    .shutdown = nv_rs_shutdown,
    .err_handler = &nv_rs_err_handlers,
#ifdef CONFIG_PM
    .driver.pm = &nv_rs_pm_ops,
#endif
};
int nv_rs_pci_driver_register(void)
{
    int error;
    error = nv_rs_gpu_owner_queue_init();
    if (error) return error;
    error = pci_register_driver(&nv_rs_driver);
    if (error) {
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
#ifndef NV_RS_PCI_TEST_EDU
    WRITE_ONCE(nv_rs_driver_registered, true);
#endif
    error = nv_rs_platform_driver_register();
    if (error) {
#ifndef NV_RS_PCI_TEST_EDU
        WRITE_ONCE(nv_rs_driver_registered, false);
#endif
        pci_unregister_driver(&nv_rs_driver);
        nv_rs_gpu_owner_queue_destroy();
    }
    return error;
}
void nv_rs_pci_driver_unregister(void)
{
    nv_rs_platform_driver_unregister();
#ifndef NV_RS_PCI_TEST_EDU
    WRITE_ONCE(nv_rs_driver_registered, false);
#endif
    pci_unregister_driver(&nv_rs_driver);
    /* External GPU leases pin the module. Base-only removal may queue cleanup
     * during exit; the owner queue waits for every pending timer/worker owner. */
    nv_rs_gpu_owner_queue_destroy();
#ifndef NV_RS_PCI_TEST_EDU
    nv_rs_pci_clear_all_pending_uvm();
#endif
}
