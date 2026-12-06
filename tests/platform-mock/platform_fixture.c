// SPDX-License-Identifier: MIT
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NV_RS_PLATFORM_HOST_FIXTURE 1
#include "platform_driver.c"

static inline int nv_rs_mock_fire_irq(unsigned int idx)
{
    irqreturn_t rc;
    if (idx >= 2 || !nv_rs_mock_irqs[idx].active || !nv_rs_mock_irqs[idx].top)
        return -ENOENT;
    rc = nv_rs_mock_irqs[idx].top(nv_rs_mock_irqs[idx].irq, nv_rs_mock_irqs[idx].dev_id);
    if (rc == IRQ_WAKE_THREAD && nv_rs_mock_irqs[idx].thread)
        return nv_rs_mock_irqs[idx].thread(nv_rs_mock_irqs[idx].irq, nv_rs_mock_irqs[idx].dev_id);
    return rc;
}

/* Host shims for testing rmapi_plat_io.h directly alongside platform_driver.c. */
typedef int64_t loff_t;
typedef unsigned int vm_fault_t;
#define PAGE_SHIFT 12
#define PAGE_SIZE (1ULL << PAGE_SHIFT)
#define MAX_LFS_FILESIZE ((loff_t)0x7fffffffffffffffLL)
#define VM_FAULT_NOPAGE 0x0100U
#define VM_FAULT_SIGBUS 0x0002U
#define NV_RS_RMAPI_MAX_GPUS 32
#define DEFINE_MUTEX(name) struct mutex name = { 0 }

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void list_add_tail(struct list_head *new_entry, struct list_head *head)
{
    struct list_head *prev = head->prev;
    prev->next = new_entry;
    new_entry->prev = prev;
    new_entry->next = head;
    head->prev = new_entry;
}
static inline void list_del_init(struct list_head *entry)
{
    entry->prev->next = entry->next;
    entry->next->prev = entry->prev;
    entry->next = entry;
    entry->prev = entry;
}
static inline int list_empty(const struct list_head *head) { return head->next == head; }
#define list_for_each_entry(pos, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = container_of(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member), \
         n = container_of(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = n, n = container_of(n->member.next, __typeof__(*pos), member))

struct address_space { int dummy; };
struct file { struct address_space *f_mapping; int refs; };
static inline struct file *nv_rs_plat_io_try_get_file(struct file *f)
{
    if (f->refs <= 0)
        return NULL;
    f->refs++;
    return f;
}
static inline void fput(struct file *f) { f->refs--; }

struct vm_area_struct;
struct vm_fault { struct vm_area_struct *vma; unsigned long address; unsigned long pgoff; };
struct vm_operations_struct {
    void (*open)(struct vm_area_struct *);
    void (*close)(struct vm_area_struct *);
    vm_fault_t (*fault)(struct vm_fault *);
};
struct vm_area_struct {
    unsigned long vm_start;
    unsigned long vm_end;
    unsigned long vm_pgoff;
    unsigned long vm_page_prot;
    void *vm_private_data;
    const struct vm_operations_struct *vm_ops;
};

static int nv_rs_mock_vma_allocs;
static void *nv_rs_mock_vma_alloc(size_t sz)
{
    nv_rs_mock_vma_allocs++;
    return calloc(1, sz);
}
static void nv_rs_mock_vma_free(void *p)
{
    if (p) {
        nv_rs_mock_vma_allocs--;
        free(p);
    }
}
#undef kzalloc
#undef kfree
#define kzalloc(sz, flags) ((void)(flags), nv_rs_mock_vma_alloc(sz))
#define kfree(p) nv_rs_mock_vma_free(p)

static int nv_rs_mock_pfn_inserts;
static unsigned long nv_rs_mock_last_pfn;
static vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
                                      unsigned long pfn, unsigned long prot)
{
    (void)vma;
    (void)addr;
    (void)prot;
    nv_rs_mock_pfn_inserts++;
    nv_rs_mock_last_pfn = pfn;
    return VM_FAULT_NOPAGE;
}

static struct {
    struct address_space *mapping;
    loff_t start;
    loff_t len;
} nv_rs_mock_zaps[8];
static int nv_rs_mock_zap_count;
static void unmap_mapping_range(struct address_space *mapping, loff_t holebegin,
                                loff_t holelen, int even_cows)
{
    (void)even_cows;
    assert(nv_rs_mock_zap_count < 8);
    nv_rs_mock_zaps[nv_rs_mock_zap_count].mapping = mapping;
    nv_rs_mock_zaps[nv_rs_mock_zap_count].start = holebegin;
    nv_rs_mock_zaps[nv_rs_mock_zap_count].len = holelen;
    nv_rs_mock_zap_count++;
}

static bool nv_rs_mock_plat_node_is_live;
static unsigned int nv_rs_mock_plat_node_gen = 1;
static bool nv_rs_rmapi_plat_node_live(int gpu, unsigned int generation)
{
    return gpu == 0 && nv_rs_mock_plat_node_is_live && generation == nv_rs_mock_plat_node_gen;
}

#include "rmapi_plat_io.h"

static void test_platform_io_vma_revocation(void)
{
    struct address_space mapping = { 0 };
    struct file f = { .f_mapping = &mapping, .refs = 1 };
    struct vm_area_struct vma1 = { .vm_start = 0x10000, .vm_end = 0x12000 };
    struct vm_area_struct vma2 = { .vm_start = 0x20000, .vm_end = 0x21000 };
    struct vm_area_struct vma1_copy;
    struct vm_fault vmf;

    nv_rs_mock_plat_node_is_live = true;
    nv_rs_mock_plat_node_gen = 7;

    /* Map platform IO and touch page 1 while live. */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma1, 0, 7, 0x17000000ULL, 0x2000) == 0);
    assert(vma1.vm_pgoff >= (1UL << 20));
    assert(vma1.vm_ops == &nv_rs_rmapi_plat_io_vm_operations);
    vmf = (struct vm_fault){ .vma = &vma1, .address = vma1.vm_start + PAGE_SIZE, .pgoff = vma1.vm_pgoff + 1 };
    assert(vma1.vm_ops->fault(&vmf) == VM_FAULT_NOPAGE);
    assert(nv_rs_mock_pfn_inserts == 1);
    assert(nv_rs_mock_last_pfn == ((0x17000000ULL + PAGE_SIZE) >> PAGE_SHIFT));

    /* Fork/copy VMA then close original: copied VMA stays active while live. */
    vma1_copy = vma1;
    vma1_copy.vm_ops->open(&vma1_copy);
    vma1.vm_ops->close(&vma1);
    vmf = (struct vm_fault){ .vma = &vma1_copy, .address = vma1_copy.vm_start, .pgoff = vma1_copy.vm_pgoff };
    assert(vma1_copy.vm_ops->fault(&vmf) == VM_FAULT_NOPAGE);
    assert(nv_rs_mock_pfn_inserts == 2);
    assert(nv_rs_mock_last_pfn == (0x17000000ULL >> PAGE_SHIFT));

    /* Second mapping admitted just before removal (never faulted yet, racing remove). */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma2, 0, 7, 0x17004000ULL, 0x1000) == 0);

    /* Remove device and revoke platform IO VMAs before quiesce. */
    nv_rs_mock_plat_node_is_live = false;
    nv_rs_rmapi_revoke_gpu_plat_io(0, 7);
    assert(f.refs == 1);
    assert(nv_rs_mock_zap_count == 2);
    assert(nv_rs_mock_zaps[0].mapping == &mapping &&
           nv_rs_mock_zaps[0].start == (loff_t)vma1_copy.vm_pgoff * (loff_t)PAGE_SIZE &&
           nv_rs_mock_zaps[0].len == 0x2000);
    assert(nv_rs_mock_zaps[1].mapping == &mapping &&
           nv_rs_mock_zaps[1].start == (loff_t)vma2.vm_pgoff * (loff_t)PAGE_SIZE &&
           nv_rs_mock_zaps[1].len == 0x1000);

    /* Existing copied mapping and unfaulted racing mapping both lose access on fault. */
    vmf = (struct vm_fault){ .vma = &vma1_copy, .address = vma1_copy.vm_start, .pgoff = vma1_copy.vm_pgoff };
    assert(vma1_copy.vm_ops->fault(&vmf) == VM_FAULT_SIGBUS);
    vmf = (struct vm_fault){ .vma = &vma2, .address = vma2.vm_start, .pgoff = vma2.vm_pgoff };
    assert(vma2.vm_ops->fault(&vmf) == VM_FAULT_SIGBUS);
    assert(nv_rs_mock_pfn_inserts == 2);

    /* New mmap fails after removal or with stale generation without leaking tracking state. */
    struct vm_area_struct vma_bad = { .vm_start = 0x30000, .vm_end = 0x31000 };
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma_bad, 0, 7, 0x17000000ULL, 0x1000) == -ENODEV);
    nv_rs_mock_plat_node_is_live = true;
    nv_rs_mock_plat_node_gen = 8;
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma_bad, 0, 7, 0x17000000ULL, 0x1000) == -ENODEV);

    /* Close remaining VMAs and confirm complete list & allocation cleanup. */
    vma1_copy.vm_ops->close(&vma1_copy);
    vma2.vm_ops->close(&vma2);
    assert(list_empty(&nv_rs_rmapi_plat_io_vmas));
    assert(nv_rs_mock_vma_allocs == 0);

    /* Simulate a pre-rework mmap failure freeing the VMA without vm_ops->close:
     * revoke skips the dying file (refs == 0) safely, and ->release cleans up. */
    struct file f_orphan = { .f_mapping = &mapping, .refs = 1 };
    struct vm_area_struct vma_orphan = { .vm_start = 0x40000, .vm_end = 0x41000 };
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f_orphan, &vma_orphan, 0, 8, 0x17008000ULL, 0x1000) == 0);
    assert(nv_rs_mock_vma_allocs == 1);
    f_orphan.refs = 0;
    int zaps_before = nv_rs_mock_zap_count;
    nv_rs_rmapi_revoke_gpu_plat_io(0, 8);
    assert(f_orphan.refs == 0);
    assert(nv_rs_mock_zap_count == zaps_before);
    nv_rs_rmapi_plat_io_release_file(&f_orphan);
    assert(list_empty(&nv_rs_rmapi_plat_io_vmas));
    assert(nv_rs_mock_vma_allocs == 0);
}

static const u32 *nv_rs_mock_bar2_addr;
static u32 nv_rs_mock_bar2_read_mask = 0xffffffffU;
static u32 nv_rs_mock_bar2_read_set;
static const struct device *nv_rs_mock_pm_guard_dev;
static u32 nv_rs_mock_test_readl(const volatile void *addr, u32 raw)
{
    if (nv_rs_mock_pm_guard_dev)
        assert(nv_rs_mock_pm_guard_dev->pm_enabled && nv_rs_mock_pm_guard_dev->pm_usage > 0);
    if (addr == (const volatile void *)nv_rs_mock_bar2_addr)
        return (raw & nv_rs_mock_bar2_read_mask) | nv_rs_mock_bar2_read_set;
    return raw;
}

static void put32(u8 *b, size_t off, u32 v) {
    b[off] = (u8)(v & 0xffU);
    b[off + 1] = (u8)((v >> 8) & 0xffU);
    b[off + 2] = (u8)((v >> 16) & 0xffU);
    b[off + 3] = (u8)((v >> 24) & 0xffU);
}

int main(void) {
    static u32 bar0[0x2000 / 4];
    struct platform_device pdev;
    struct clk c_gpu = { .rate_hz = 675000000UL }, c_pwr = {0}, c_fuse = {0};
    struct reset_control rst = {0};
    struct nv_rs_platform_gpu *g;
    u32 val = 0;
    u64 phys = 0, len = 0;

    memset(&pdev, 0, sizeof(pdev));
    pdev.name = "17000000.gpu";
    pdev.res[0].start = 0x17000000ULL;
    pdev.res[0].end = 0x17001fffULL;
    pdev.res[0].flags = IORESOURCE_MEM;
    pdev.num_resources = 1;
    pdev.irqs[0] = 70;
    pdev.irqs[1] = 71;
    pdev.num_irqs = 2;
    pdev.clk_gpu = &c_gpu;
    pdev.clk_pwr = &c_pwr;
    pdev.clk_fuse = &c_fuse;
    pdev.rst_gpu = &rst;
    pdev.mmio_bar0 = bar0;

    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x15b000a2U;

    /* Default opt-in off: must neither register nor bind. */
    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_mock_plat_registered == 0);
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);

    /* Enable tegra_gv11b=1; reject out-of-range bringup levels (> 2) before binding. */
    tegra_gv11b = true;
    tegra_gv11b_bringup = 3U;
    assert(nv_rs_platform_driver_register() == -EINVAL);
    assert(nv_rs_mock_plat_registered == 0);
    assert(nv_rs_platform_probe(&pdev) == -EINVAL);
    tegra_gv11b_bringup = 0U;

    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_mock_plat_registered == 1);
    assert(nv_rs_platform_probe(&pdev) == 0);
    g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
    assert(g != NULL);
    assert(nv_rs_platform_boot0(g) == 0x15b000a2U);
    assert(nv_rs_platform_boot42(g) == 0x15b000a2U);
    assert(nv_rs_platform_is_gv11b(nv_rs_platform_boot42(g)));
    assert(nv_rs_platform_dma_bits(g) == 40U);
    assert(nv_rs_platform_irq_stall(g) == 70);
    assert(nv_rs_platform_irq_nonstall(g) == 71);
    assert(c_gpu.enabled == 1 && c_pwr.enabled == 1 && c_fuse.enabled == 1);
    assert(rst.deasserted == 1);
    assert(pdev.dev.pm_enabled && pdev.dev.pm_usage == 1);
    assert(nv_rs_platform_bar0_info(g, &phys, &len) == 0);
    assert(phys == 0x17000000ULL && len == 0x2000ULL);
#ifndef ENOSPC
#define ENOSPC 28
#endif
    assert(nv_rs_mock_rmapi_registered == 1);
    assert(nv_rs_mock_hwmon_registered == 1);
    assert(nv_rs_mock_hwmon_gpu_id == NV_RS_PLAT_GPU_ID);
    assert(nv_rs_mock_hwmon_cap_mw == 15000U && nv_rs_mock_hwmon_tmax == 95U && nv_rs_mock_hwmon_tcrit == 105U);
    assert(nv_rs_mock_rmapi_early_read_rc == 0 && nv_rs_mock_rmapi_early_boot42 == 0x15b000a2U);
    assert(nv_rs_mock_rmapi_desc.domain == NV_RS_PLAT_DOMAIN);
    assert(nv_rs_mock_rmapi_desc.device == NV_RS_GV11B_PCI_DEVICE);
    assert(nv_rs_mock_rmapi_desc.boot0 == 0x15b000a2U);
    assert(nv_rs_mock_rmapi_desc.dma_bits == 40U);
    assert(nv_rs_mock_rmapi_desc.bar0 == 0x17000000ULL);
    assert(nv_rs_mock_rmapi_read32 != NULL);
    assert(nv_rs_mock_rmapi_read32(nv_rs_mock_rmapi_cookie, 0xa00, &val) == 0 && val == 0x15b000a2U);
    assert(nv_rs_platform_write32(g, 0x100, 0x1234abcdU) == 0);
    assert(nv_rs_platform_read32(g, 0x100, &val) == 0 && val == 0x1234abcdU);
    assert(nv_rs_platform_read32(g, 0x101, &val) == -EINVAL);
    assert(nv_rs_platform_read32(g, 0x2000, &val) == -ERANGE);

    bar0[NV_RS_PMC_INTR_EN_0_OFF / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] = 0U;
    nv_rs_platform_remove(&pdev);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(nv_rs_mock_hwmon_registered == 0);
    assert(nv_rs_mock_rmapi_read32 == NULL);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && c_pwr.enabled == 0 && c_fuse.enabled == 0);
    assert(rst.deasserted == 0);
    assert(!pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);
    assert(bar0[NV_RS_PMC_INTR_EN_0_OFF / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] == 0U);
    assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0U);

    /* RMAPI add failure must roll back the reader kref cleanly without leaking g. */
    nv_rs_mock_rmapi_add_fail = -ENOSPC;
    assert(nv_rs_platform_probe(&pdev) == 0);
    assert(nv_rs_mock_rmapi_registered == 0);
    nv_rs_platform_remove(&pdev);
    nv_rs_mock_rmapi_add_fail = 0;
    assert(!nv_rs_mock_gpu_in_use);

    /* Deferred optional nonstall IRQ does not block level-0 discovery, but defers bringup >= 1. */
    pdev.irqs[1] = -EPROBE_DEFER;
    tegra_gv11b_bringup = 0U;
    assert(nv_rs_platform_probe(&pdev) == 0);
    assert(nv_rs_mock_rmapi_registered == 1);
    nv_rs_platform_remove(&pdev);
    assert(!nv_rs_mock_gpu_in_use);

    tegra_gv11b_bringup = 1U;
    assert(nv_rs_platform_probe(&pdev) == -EPROBE_DEFER);
    tegra_gv11b_bringup = 0U;
    pdev.irqs[1] = 71;
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && c_pwr.enabled == 0 && c_fuse.enabled == 0);
    assert(rst.deasserted == 0 && !pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);

    /* All-ones BOOT_0 read must fail probe cleanly even if BOOT_42 looks valid, without touching PMC IRQ regs. */
    bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] = 0U;
    bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] = 0U;
    bar0[0] = U32_MAX;
    bar0[0xa00 / 4] = 0x15b000a2U;
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);
    assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0U);

    /* Non-GV11B chip tuple must fail probe cleanly with full rollback and no PMC IRQ writes. */
    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x140000a1U;
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);
    assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0U);

    /* Tegra genpd (pm_domain != NULL) owns GPU reset via MRQ_PG; direct reset_control is skipped. */
    {
        int dummy_genpd = 1;
        bar0[0] = 0x15b000a2U;
        bar0[0xa00 / 4] = 0x15b000a2U;
        pdev.dev.pm_domain = &dummy_genpd;
        rst.deasserted = 0;
        assert(nv_rs_platform_probe(&pdev) == 0);
        assert(rst.deasserted == 0);
        nv_rs_platform_remove(&pdev);
        pdev.dev.pm_domain = NULL;
        assert(!nv_rs_mock_gpu_in_use);
    }

    /* GV11B firmware bundle load/rollback, sysmem BAR2 bind, and platform IRQs. */
    {
        static u8 acr_buf[24832];
        static u8 pmu_bl_buf[1280];
        static u8 sig_buf[108];
        static u8 pmu_desc_buf[0x290];
        static u8 pmu_img_buf[0x500];
        static u8 fecs_buf[528];
        static u8 gpccs_buf[528];
        static u8 net_buf[24];
        static u8 inst_page[4096];
        static struct firmware fw_objs[NV_RS_GV11B_FW_COUNT];
        u64 inst_dma = 0;
        u32 bar2_reg = 0;
        unsigned int i;

        put32(acr_buf, 0x00, 0x10deU);
        put32(acr_buf, 0x04, 1U);
        put32(acr_buf, 0x08, 0x6100U);
        put32(acr_buf, 0x0c, 0x100U);
        put32(acr_buf, 0x10, 0x200U);
        put32(acr_buf, 0x14, 0x5f00U);

        put32(pmu_bl_buf, 0x00, 0x10deU);
        put32(pmu_bl_buf, 0x04, 1U);
        put32(pmu_bl_buf, 0x08, 0x500U);
        put32(pmu_bl_buf, 0x0c, 0x100U);
        put32(pmu_bl_buf, 0x10, 0x200U);
        put32(pmu_bl_buf, 0x14, 0x300U);

        put32(pmu_desc_buf, 0x00, 0x290U);
        put32(pmu_desc_buf, 0x04, 0x400U);
        put32(pmu_desc_buf, 0x54, 0x100U);
        put32(pmu_desc_buf, 0x58, 0x5e00U);
        put32(pmu_desc_buf, 0x5c, 0x5e00U);
        put32(pmu_desc_buf, 0x64, 0x400U);

        put32(fecs_buf, 0x04, 0x100U);
        put32(fecs_buf, 0x08, 0x7e00U);
        put32(fecs_buf, 0x0c, 0x7e00U);

        put32(gpccs_buf, 0x04, 0x100U);
        put32(gpccs_buf, 0x08, 0x3400U);
        put32(gpccs_buf, 0x0c, 0x3400U);

        put32(net_buf, 0x04, 1U);
        put32(net_buf, 0x08, 1U);
        put32(net_buf, 0x0c, 4U);
        put32(net_buf, 0x10, 20U);

        fw_objs[0] = (struct firmware){ .size = sizeof(acr_buf), .data = acr_buf };
        fw_objs[1] = (struct firmware){ .size = sizeof(pmu_bl_buf), .data = pmu_bl_buf };
        fw_objs[2] = (struct firmware){ .size = sizeof(sig_buf), .data = sig_buf };
        fw_objs[3] = (struct firmware){ .size = sizeof(pmu_desc_buf), .data = pmu_desc_buf };
        fw_objs[4] = (struct firmware){ .size = sizeof(pmu_img_buf), .data = pmu_img_buf };
        fw_objs[5] = (struct firmware){ .size = sizeof(fecs_buf), .data = fecs_buf };
        fw_objs[6] = (struct firmware){ .size = sizeof(sig_buf), .data = sig_buf };
        fw_objs[7] = (struct firmware){ .size = sizeof(gpccs_buf), .data = gpccs_buf };
        fw_objs[8] = (struct firmware){ .size = sizeof(sig_buf), .data = sig_buf };
        fw_objs[9] = (struct firmware){ .size = sizeof(net_buf), .data = net_buf };
        for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++)
            nv_rs_mock_fw_table[i] = &fw_objs[i];

        bar0[0] = 0x15b000a2U;
        bar0[0xa00 / 4] = 0x15b000a2U;
        assert(nv_rs_platform_probe(&pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);

        /* Partial request_firmware failure must release earlier blobs (0 held). */
        nv_rs_mock_fw_fail_idx = 5;
        assert(nv_rs_platform_load_gv11b_fw(g) == -ENOENT);
        assert(nv_rs_mock_fw_held == 0);
        nv_rs_mock_fw_fail_idx = -1;

        /* Validation failure must also release all 10 blobs cleanly. */
        fw_objs[2].size = 64U;
        assert(nv_rs_platform_load_gv11b_fw(g) == -EINVAL);
        assert(nv_rs_mock_fw_held == 0);
        fw_objs[2].size = sizeof(sig_buf);

        /* Valid bundle loads cleanly and is idempotent. */
        assert(nv_rs_platform_load_gv11b_fw(g) == 0);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);
        assert(nv_rs_platform_load_gv11b_fw(g) == 0);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);

        /* Sysmem BAR2 bind rejects >= 1ULL << 40 DMA addresses without leaking. */
        memset(inst_page, 0xaa, sizeof(inst_page));
        pdev.dev.mock_inst_cpu = inst_page;
        pdev.dev.mock_inst_dma = (1ULL << 40);
        assert(nv_rs_platform_alloc_inst_block(g, &inst_dma, &bar2_reg) == -EINVAL);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

        /* Valid 40-bit coherent sysmem DMA address succeeds and zeros page. */
        pdev.dev.mock_inst_dma = 0x123450000ULL;
        assert(nv_rs_platform_alloc_inst_block(g, &inst_dma, &bar2_reg) == 0);
        assert(inst_dma == 0x123450000ULL);
        assert(bar2_reg == (0xc0000000U | (2U << 28) | (u32)(inst_dma >> 12)));
        assert(inst_page[0] == 0 && inst_page[4095] == 0);

        /* Platform IRQs filter raw status against EN_{0,1}, mask EN_CLEAR (0x180/0x184) in
         * top-half, re-arm cleared sources via EN_SET (0x160/0x164), and quarantine stuck ones. */
        assert(nv_rs_platform_irq_register(g) == 0);
        assert(nv_rs_mock_irqs[0].active && nv_rs_mock_irqs[1].active);
        bar0[NV_RS_PMC_INTR_EN_0_OFF / 4] = 0x00000101U;
        bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] = 0x00000020U;
        bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] = 0;
        bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] = 0;
        bar0[NV_RS_PMC_INTR_EN_SET_0 / 4] = 0;
        bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] = 0;

        /* Disabled status bit on shared IRQ line must return IRQ_NONE without EN_CLEAR/EN_SET. */
        bar0[NV_RS_PMC_INTR_0_OFF / 4] = 0x80000000U;
        assert(nv_rs_mock_irqs[0].top(nv_rs_mock_irqs[0].irq, nv_rs_mock_irqs[0].dev_id) == IRQ_NONE);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0U && bar0[NV_RS_PMC_INTR_EN_SET_0 / 4] == 0U);
        assert(nv_rs_platform_irq_count(g) == 0UL);

        bar0[NV_RS_PMC_INTR_0_OFF / 4] = 0x00000101U;
        assert(nv_rs_mock_irqs[0].top(nv_rs_mock_irqs[0].irq, nv_rs_mock_irqs[0].dev_id) == IRQ_WAKE_THREAD);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == 0x00000101U);
        bar0[NV_RS_PMC_INTR_0_OFF / 4] = 0U;
        assert(nv_rs_mock_irqs[0].thread(nv_rs_mock_irqs[0].irq, nv_rs_mock_irqs[0].dev_id) == IRQ_HANDLED);
        assert(bar0[NV_RS_PMC_INTR_EN_SET_0 / 4] == 0x00000101U);
        assert(g->irq_stuck_stall == 0U);

        bar0[NV_RS_PMC_INTR_1_OFF / 4] = 0x00000020U;
        assert(nv_rs_mock_fire_irq(1) == IRQ_HANDLED);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == 0x00000020U);
        assert(bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] == 0U);
        assert(g->irq_stuck_nonstall == 0x00000020U);
        assert(nv_rs_platform_irq_count(g) == 2UL);

        /* A quarantined source is re-armed by the next thread run on its line once it has cleared,
         * while a newly pending source that stays asserted is quarantined in turn. */
        bar0[NV_RS_PMC_INTR_EN_1_OFF / 4] = 0x00000060U;
        bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] = 0U;
        bar0[NV_RS_PMC_INTR_1_OFF / 4] = 0x00000040U;
        assert(nv_rs_mock_fire_irq(1) == IRQ_HANDLED);
        assert(bar0[NV_RS_PMC_INTR_EN_SET_1 / 4] == 0x00000020U);
        assert(g->irq_stuck_nonstall == 0x00000040U);
        bar0[NV_RS_PMC_INTR_1_OFF / 4] = 0U;

        /* BAR2 bind rejects pending BIND_STATUS timeout and preserves DMA record when free cannot unbind. */
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
        assert(nv_rs_platform_bind_bar2(g) == -ETIMEDOUT);
        assert(!g->bar2_bound && g->bar2_hw_written);
        {
            int frees_before = pdev.dev.mock_inst_frees;
            nv_rs_platform_free_inst_block(g);
            assert(pdev.dev.mock_inst_frees == frees_before);
            assert(g->inst_cpu == inst_page && g->inst_dma == inst_dma);
        }
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;

        nv_rs_mock_bar2_addr = &bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4];
        nv_rs_mock_bar2_read_mask = 0x7fffffffU;
        nv_rs_mock_readl_hook = nv_rs_mock_test_readl;
        assert(nv_rs_platform_bind_bar2(g) == -EIO);
        assert(!g->bar2_bound && g->bar2_hw_written);
        nv_rs_mock_readl_hook = NULL;
        nv_rs_mock_bar2_read_mask = 0xffffffffU;
        nv_rs_mock_bar2_addr = NULL;

        /* remove() masks IRQs (0x180/0x184), unbinds BAR2 before dma_free_coherent + after PM off,
         * releases hwmon and all firmware blobs cleanly. */
        pdev.dev.mock_free_saw_bar2_unbound = false;
        pdev.dev.mock_free_saw_pm_off = false;
        nv_rs_platform_remove(&pdev);
        assert(!nv_rs_mock_gpu_in_use);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_0 / 4] == NV_RS_PMC_INTR_EN_CLEAR_ALL);
        assert(bar0[NV_RS_PMC_INTR_EN_CLEAR_1 / 4] == NV_RS_PMC_INTR_EN_CLEAR_ALL);
        assert((bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U);
        assert(pdev.dev.mock_free_saw_bar2_unbound && pdev.dev.mock_free_saw_pm_off);
        assert(nv_rs_mock_hwmon_registered == 0);
        assert(nv_rs_mock_fw_held == 0);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

        /* tegra_gv11b_bringup=1 loads FW + allocs inst block + registers IRQs without binding BAR2. */
        bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] = 0U;
        bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
        tegra_gv11b_bringup = 1U;
        assert(nv_rs_platform_probe(&pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
        assert(g != NULL && g->fw_loaded && !g->bar2_bound && !g->bar2_hw_written);
        assert(bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] == 0U);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);
        assert(nv_rs_mock_irqs[0].active && nv_rs_mock_irqs[1].active);
        nv_rs_platform_remove(&pdev);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && !nv_rs_mock_irqs[0].active);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

        /* tegra_gv11b_bringup=2 performs FW + sysmem BAR2 alloc/bind + IRQ during probe. */
        bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] = 0U;
        tegra_gv11b_bringup = 2U;
        pdev.dev.mock_free_saw_bar2_unbound = false;
        pdev.dev.mock_free_saw_pm_off = false;
        assert(nv_rs_platform_probe(&pdev) == 0);
        g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
        assert(g != NULL && g->fw_loaded && g->bar2_bound);
        assert(bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] == bar2_reg);
        assert(nv_rs_mock_fw_held == NV_RS_GV11B_FW_COUNT);
        assert(nv_rs_mock_hwmon_registered == 1 && nv_rs_mock_rmapi_registered == 1);
        assert(nv_rs_mock_irqs[0].active && nv_rs_mock_irqs[1].active);

        /* An unbind whose BAR2_BLOCK readback still reports virtual mode keeps DMA ownership. */
        {
            int frees_before = pdev.dev.mock_inst_frees;

            nv_rs_mock_bar2_addr = &bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4];
            nv_rs_mock_bar2_read_set = NV_RS_PBUS_BAR2_BLOCK_MODE_BIT;
            nv_rs_mock_readl_hook = nv_rs_mock_test_readl;
            assert(nv_rs_platform_unbind_bar2(g) == -EIO);
            assert(!g->bar2_bound && g->bar2_hw_written);
            nv_rs_platform_free_inst_block(g);
            assert(pdev.dev.mock_inst_frees == frees_before && g->inst_cpu == inst_page);
            nv_rs_mock_readl_hook = NULL;
            nv_rs_mock_bar2_read_set = 0U;
            nv_rs_mock_bar2_addr = NULL;
        }
        nv_rs_platform_remove(&pdev);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_fw_held == 0 && nv_rs_mock_hwmon_registered == 0);
        assert(nv_rs_mock_rmapi_registered == 0 && !nv_rs_mock_irqs[0].active);
        assert((bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U);
        assert(pdev.dev.mock_free_saw_bar2_unbound && pdev.dev.mock_free_saw_pm_off);

        /* A BAR2 bind failure during bringup=2 after FW + DMA + IRQ setup rolls back everything. */
        pdev.res[0].end = 0x17000fffULL;
        assert(nv_rs_platform_probe(&pdev) == -ERANGE);
        pdev.res[0].end = 0x17001fffULL;
        assert(nv_rs_mock_fw_held == 0);
        assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);
        assert(!nv_rs_mock_irqs[0].active && !nv_rs_mock_irqs[1].active);
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);

        /* A firmware load error during tegra_gv11b_bringup probe rolls back hwmon, RMAPI, power, and clocks cleanly. */
        nv_rs_mock_fw_fail_idx = 3;
        assert(nv_rs_platform_probe(&pdev) == -ENOENT);
        nv_rs_mock_fw_fail_idx = -1;
        tegra_gv11b_bringup = 0U;
        assert(!nv_rs_mock_gpu_in_use && nv_rs_mock_hwmon_registered == 0 && nv_rs_mock_rmapi_registered == 0);
        assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);

        /* Persistent BAR2 unbind failure + unconfirmed power-off: no MMIO after pm_runtime_disable,
         * and coherent DMA record is retained cleanly until suspend confirms DMA stop. */
        {
            int dummy_genpd = 1;
            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_mock_pm_guard_dev = &pdev.dev;
            nv_rs_mock_readl_hook = nv_rs_mock_test_readl;
            nv_rs_platform_remove(&pdev);
            nv_rs_mock_readl_hook = NULL;
            nv_rs_mock_pm_guard_dev = NULL;
            assert(!nv_rs_mock_gpu_in_use && !pdev.dev.pm_enabled);
            assert(pdev.dev.mock_dev_refs == 1 && nv_rs_mock_module_refs == 1 && nv_rs_mock_recs_live == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);

            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            pdev.dev.mock_pm_stay_active = false;
            nv_rs_platform_driver_unregister();
            assert(nv_rs_mock_plat_registered == 0);
            assert(pdev.dev.mock_dev_refs == 0 && nv_rs_mock_module_refs == 0 && nv_rs_mock_recs_live == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);
            pdev.dev.pm_domain = NULL;
            tegra_gv11b_bringup = 0U;
            assert(nv_rs_platform_driver_register() == 0);
        }

        /* A block retained after an unbind failure with unconfirmed suspension stays pinned across a
         * reprobe that fails before writing BAR2, until runtime suspend or reset confirms the stop. */
        {
            int dummy_genpd = 1;
            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_platform_remove(&pdev);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);

            /* Reprobe fails at firmware load, before BAR2 is written; no reset, PM stays active. */
            nv_rs_mock_fw_fail_idx = 3;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            assert(!nv_rs_mock_gpu_in_use && !pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);

            /* Same failure with confirmed runtime suspend frees the retained block. */
            pdev.dev.mock_pm_stay_active = false;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            assert(!nv_rs_mock_gpu_in_use);
            assert(pdev.dev.mock_dev_refs == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

            /* Retain again, then a confirmed reset (PM still active) frees it on the failing reprobe. */
            pdev.dev.mock_pm_stay_active = true;
            nv_rs_mock_fw_fail_idx = -1;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_platform_remove(&pdev);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);
            pdev.dev.pm_domain = NULL;
            nv_rs_mock_fw_fail_idx = 3;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            assert(!nv_rs_mock_gpu_in_use && rst.deasserted == 0);
            assert(pdev.dev.mock_dev_refs == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);

            nv_rs_mock_fw_fail_idx = -1;
            pdev.dev.mock_pm_stay_active = false;
            tegra_gv11b_bringup = 0U;
        }

        /* More retained blocks than a fixed table would hold each keep their record and a module
         * reference, so unload is refused until a confirmed stop releases them all. */
        {
            int dummy_genpd = 1;
            unsigned int n;

            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            for (n = 0; n < 10U; n++) {
                assert(nv_rs_platform_probe(&pdev) == 0);
                bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
                nv_rs_platform_remove(&pdev);
                bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            }
            assert(!nv_rs_mock_gpu_in_use && pdev.dev.mock_dev_refs == 10);
            assert(nv_rs_mock_module_refs == 10 && nv_rs_mock_recs_live == 10);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 10);

            pdev.dev.mock_pm_stay_active = false;
            nv_rs_mock_fw_fail_idx = 3;
            assert(nv_rs_platform_probe(&pdev) == -ENOENT);
            nv_rs_mock_fw_fail_idx = -1;
            assert(pdev.dev.mock_dev_refs == 0 && nv_rs_mock_module_refs == 0 && nv_rs_mock_recs_live == 0);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees);
        }

        /* A block first retained while the module exits cannot pin the module: the final sweep keeps
         * it pinned with its device reference and drops only the record. Runs last: it leaks by design. */
        {
            int dummy_genpd = 1;

            pdev.dev.pm_domain = &dummy_genpd;
            pdev.dev.mock_pm_stay_active = true;
            tegra_gv11b_bringup = 2U;
            assert(nv_rs_platform_probe(&pdev) == 0);
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = NV_RS_PBUS_BIND_STATUS_BAR2_MASK;
            nv_rs_mock_module_going = true;
            nv_rs_platform_remove(&pdev);
            assert(nv_rs_mock_module_refs == 0 && nv_rs_mock_recs_live == 1);
            nv_rs_platform_driver_unregister();
            assert(nv_rs_mock_plat_registered == 0 && nv_rs_mock_recs_live == 0);
            assert(pdev.dev.mock_dev_refs == 1);
            assert(pdev.dev.mock_inst_allocs == pdev.dev.mock_inst_frees + 1);
            nv_rs_mock_module_going = false;
            bar0[NV_RS_PBUS_BIND_STATUS_OFF / 4] = 0U;
            pdev.dev.mock_pm_stay_active = false;
            pdev.dev.pm_domain = NULL;
            tegra_gv11b_bringup = 0U;
        }
    }

    nv_rs_platform_driver_unregister();
    assert(nv_rs_mock_plat_registered == 0);
    test_platform_io_vma_revocation();
    printf("platform_driver.c host fixture: PASS\n");
    return 0;
}
