// SPDX-License-Identifier: MIT
/* Opt-in Tegra194 internal GV11B (0x15b, nvidia,gv11b) platform driver shim. */
#ifdef NV_RS_PLATFORM_HOST_FIXTURE
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef int32_t s32;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint64_t resource_size_t;
#define __iomem
#define __init
#define __exit
#ifndef ENOENT
#define ENOENT 2
#endif
#ifndef EIO
#define EIO 5
#endif
#ifndef ENXIO
#define ENXIO 6
#endif
#ifndef ENOMEM
#define ENOMEM 12
#endif
#ifndef ENODEV
#define ENODEV 19
#endif
#ifndef EINVAL
#define EINVAL 22
#endif
#ifndef ENOSPC
#define ENOSPC 28
#endif
#ifndef ERANGE
#define ERANGE 34
#endif
#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
#ifndef EPROBE_DEFER
#define EPROBE_DEFER 517
#endif
#ifndef U32_MAX
#define U32_MAX UINT32_MAX
#endif
#ifndef GFP_KERNEL
#define GFP_KERNEL 0
#endif
#ifndef IORESOURCE_MEM
#define IORESOURCE_MEM 0x00000200U
#endif
#define DMA_BIT_MASK(bits) ((bits) == 64 ? UINT64_MAX : ((1ULL << (bits)) - 1ULL))
#define READ_ONCE(v) (v)
#define WRITE_ONCE(v, n) ((v) = (n))
#define IS_ERR(ptr) ((uintptr_t)(ptr) >= (uintptr_t)-4095L)
#define PTR_ERR(ptr) ((int)(intptr_t)(ptr))
#define ERR_PTR(err) ((void *)(intptr_t)(err))
#ifndef container_of
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#endif
#define module_param(name, type, perm)
#define MODULE_PARM_DESC(name, desc)
#define dev_info(dev, fmt, ...) ((void)(dev))
#define dev_warn(dev, fmt, ...) ((void)(dev))
#define dev_err(dev, fmt, ...) ((void)(dev))
#define pr_info(fmt, ...) ((void)0)
#define pr_err(fmt, ...) ((void)0)
#define LINUX_VERSION_CODE 0x070306
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
typedef uint8_t u8;
typedef uint16_t u16;
typedef u64 dma_addr_t;
typedef int irqreturn_t;
#define IRQ_NONE        0
#define IRQ_HANDLED     1
#define IRQ_WAKE_THREAD 2
#define IRQF_SHARED     0x00000080UL
typedef irqreturn_t (*irq_handler_t)(int, void *);
typedef struct { int counter; } atomic_t;
static inline int atomic_read(const atomic_t *v) { return v->counter; }
static inline void atomic_inc(atomic_t *v) { v->counter++; }
#include "platform_driver.h"
#include "rmapi_node.h"

struct kref { unsigned int count; };
static inline void kref_init(struct kref *k) { k->count = 1; }
static inline void kref_get(struct kref *k) { k->count++; }
static inline int kref_put(struct kref *k, void (*release)(struct kref *))
{
    if (k->count > 0 && --k->count == 0) {
        release(k);
        return 1;
    }
    return 0;
}

struct module;
#define THIS_MODULE ((struct module *)0)
static int nv_rs_mock_module_refs;
static bool nv_rs_mock_module_going;
static inline bool try_module_get(struct module *m)
{
    (void)m;
    if (nv_rs_mock_module_going)
        return false;
    nv_rs_mock_module_refs++;
    return true;
}
static inline void module_put(struct module *m)
{
    (void)m;
    if (nv_rs_mock_module_refs > 0)
        nv_rs_mock_module_refs--;
}

struct mutex { int locked; };
#ifndef DEFINE_MUTEX
#define DEFINE_MUTEX(name) struct mutex name = { 0 }
#endif
static inline void mutex_init(struct mutex *m) { m->locked = 0; }
static inline void mutex_lock(struct mutex *m) { m->locked = 1; }
static inline void mutex_unlock(struct mutex *m) { m->locked = 0; }
typedef struct { int locked; } spinlock_t;
static inline void spin_lock_init(spinlock_t *l) { l->locked = 0; }
#define spin_lock_irqsave(lock, flags) \
    do { (flags) = 0; (lock)->locked = 1; } while (0)
#define spin_unlock_irqrestore(lock, flags) \
    do { (void)(flags); (lock)->locked = 0; } while (0)
static inline void usleep_range(unsigned long min, unsigned long max)
{
    (void)min;
    (void)max;
}

struct of_device_id { const char *compatible; };
struct resource { resource_size_t start; resource_size_t end; unsigned long flags; };
static inline resource_size_t resource_size(const struct resource *r)
{
    return (r && r->end >= r->start) ? (r->end - r->start + 1) : 0;
}
struct device {
    u64 dma_mask;
    bool pm_enabled;
    int pm_usage;
    bool mock_pm_stay_active;
    int mock_dev_refs;
    void *pm_domain;
    void *mock_inst_cpu;
    dma_addr_t mock_inst_dma;
    int mock_inst_allocs;
    int mock_inst_frees;
    bool mock_free_saw_bar2_unbound;
    bool mock_free_saw_pm_off;
};
static inline struct device *get_device(struct device *dev)
{
    if (dev)
        dev->mock_dev_refs++;
    return dev;
}
static inline void put_device(struct device *dev)
{
    if (dev && dev->mock_dev_refs > 0)
        dev->mock_dev_refs--;
}
static void nv_rs_mock_record_dma_free(struct device *dev);
struct firmware {
    size_t size;
    const u8 *data;
};
static int nv_rs_mock_fw_fail_idx = -1;
static int nv_rs_mock_fw_held;
static const struct firmware *nv_rs_mock_fw_table[NV_RS_GV11B_FW_COUNT];
static const char *nv_rs_gv11b_fw_path(unsigned int idx);
static int request_firmware(const struct firmware **fw_out, const char *name, struct device *dev)
{
    unsigned int i;
    (void)dev;
    if (!fw_out || !name)
        return -EINVAL;
    for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++) {
        const char *expected = nv_rs_gv11b_fw_path(i);
        if (expected && strcmp(name, expected) == 0) {
            if ((int)i == nv_rs_mock_fw_fail_idx || !nv_rs_mock_fw_table[i])
                return -ENOENT;
            *fw_out = nv_rs_mock_fw_table[i];
            nv_rs_mock_fw_held++;
            return 0;
        }
    }
    return -ENOENT;
}
static void release_firmware(const struct firmware *fw)
{
    if (fw && nv_rs_mock_fw_held > 0)
        nv_rs_mock_fw_held--;
}
static void *dma_alloc_coherent(struct device *dev, size_t size, dma_addr_t *dma_handle, int gfp)
{
    (void)gfp;
    if (!dev || !dma_handle || !dev->mock_inst_cpu || size > NV_RS_GV11B_INST_BLOCK_BYTES)
        return NULL;
    *dma_handle = dev->mock_inst_dma;
    dev->mock_inst_allocs++;
    return dev->mock_inst_cpu;
}
static void dma_free_coherent(struct device *dev, size_t size, void *cpu_addr, dma_addr_t dma_handle)
{
    (void)size;
    (void)dma_handle;
    if (dev && cpu_addr && dev->mock_inst_frees < dev->mock_inst_allocs) {
        nv_rs_mock_record_dma_free(dev);
        dev->mock_inst_frees++;
    }
}
struct nv_rs_mock_irq_slot {
    bool active;
    int irq;
    irq_handler_t top;
    irq_handler_t thread;
    void *dev_id;
};
static struct nv_rs_mock_irq_slot nv_rs_mock_irqs[2];
static int request_threaded_irq(unsigned int irq, irq_handler_t handler, irq_handler_t thread_fn,
                                unsigned long flags, const char *name, void *dev)
{
    unsigned int idx;
    (void)flags;
    (void)name;
    for (idx = 0; idx < 2; idx++) {
        if (!nv_rs_mock_irqs[idx].active) {
            nv_rs_mock_irqs[idx].active = true;
            nv_rs_mock_irqs[idx].irq = (int)irq;
            nv_rs_mock_irqs[idx].top = handler;
            nv_rs_mock_irqs[idx].thread = thread_fn;
            nv_rs_mock_irqs[idx].dev_id = dev;
            return 0;
        }
    }
    return -ENOSPC;
}
static void free_irq(unsigned int irq, void *dev_id)
{
    unsigned int idx;
    for (idx = 0; idx < 2; idx++) {
        if (nv_rs_mock_irqs[idx].active &&
            nv_rs_mock_irqs[idx].irq == (int)irq &&
            nv_rs_mock_irqs[idx].dev_id == dev_id) {
            nv_rs_mock_irqs[idx].active = false;
            nv_rs_mock_irqs[idx].top = NULL;
            nv_rs_mock_irqs[idx].thread = NULL;
            nv_rs_mock_irqs[idx].dev_id = NULL;
        }
    }
}
/* Host-fixture stand-ins for the Rust validators in src/nvidia/kernel/gv11b_platform.rs;
 * limits mirror the constants of src/nvidia/src/gpu/gv11b_fw.rs and mmu/bar2.rs. */
#define NV_RS_MOCK_NVFW_BIN_MAGIC         0x10deU
#define NV_RS_MOCK_NVFW_BIN_HDR_VERSION   1U
#define NV_RS_MOCK_NVFW_BIN_HDR_BYTES     24U
#define NV_RS_MOCK_CTXSW_DESC_FILE_BYTES  528U
#define NV_RS_MOCK_CTXSW_DESC_HDR_BYTES   16U
#define NV_RS_MOCK_PMU_UCODE_DESC_BYTES   0x290U
#define NV_RS_MOCK_NETLIST_HDR_BYTES      8U
#define NV_RS_MOCK_NETLIST_MAX_BYTES      (256U * 1024U)
#define NV_RS_MOCK_NETLIST_MAX_REGIONS    64U
#define NV_RS_MOCK_BAR2_INST_ALIGN_MASK   (NV_RS_GV11B_INST_BLOCK_BYTES - 1U)
#define NV_RS_MOCK_BAR2_DMA_BITS          40U
#define NV_RS_MOCK_BAR2_PTR_SHIFT         12U
#define NV_RS_MOCK_BAR2_BIND_VIRTUAL      0xc0000000U
#define NV_RS_MOCK_BAR2_TARGET_SYS_COH    (2U << 28)
static u32 nv_rs_mock_rd32_le(const u8 *p)
{
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
static int nv_rs_gv11b_validate_acr(const u8 *b, size_t len, u32 *out_off, u32 *out_sz)
{
    u32 bin_sz, hdr_off, d_off, d_sz;
    if (!b || len < NV_RS_MOCK_NVFW_BIN_HDR_BYTES ||
        nv_rs_mock_rd32_le(b) != NV_RS_MOCK_NVFW_BIN_MAGIC)
        return -EINVAL;
    if (nv_rs_mock_rd32_le(b + 4) != NV_RS_MOCK_NVFW_BIN_HDR_VERSION)
        return -EINVAL;
    bin_sz = nv_rs_mock_rd32_le(b + 8);
    hdr_off = nv_rs_mock_rd32_le(b + 12);
    d_off = nv_rs_mock_rd32_le(b + 16);
    d_sz = nv_rs_mock_rd32_le(b + 20);
    if (bin_sz < NV_RS_MOCK_NVFW_BIN_HDR_BYTES || bin_sz > len ||
        hdr_off < NV_RS_MOCK_NVFW_BIN_HDR_BYTES || hdr_off > d_off || d_sz == 0 ||
        d_off + d_sz > bin_sz)
        return -EINVAL;
    if (out_off) *out_off = d_off;
    if (out_sz) *out_sz = d_sz;
    return 0;
}
static int nv_rs_gv11b_validate_falcon_desc(const u8 *b, size_t len, u32 *out_imem, u32 *out_entry)
{
    u32 start, sz, imem, entry;
    if (!b || len < NV_RS_MOCK_CTXSW_DESC_FILE_BYTES)
        return -EINVAL;
    start = nv_rs_mock_rd32_le(b);
    sz = nv_rs_mock_rd32_le(b + 4);
    imem = nv_rs_mock_rd32_le(b + 8);
    entry = nv_rs_mock_rd32_le(b + 12);
    if (sz == 0 || (sz & 3U) != 0 || NV_RS_MOCK_CTXSW_DESC_HDR_BYTES + start + sz > len ||
        entry < imem || entry >= imem + sz)
        return -EINVAL;
    if (out_imem) *out_imem = imem;
    if (out_entry) *out_entry = entry;
    return 0;
}
static int nv_rs_gv11b_validate_pmu_desc(const u8 *b, size_t len, size_t img_len, u32 *out_img_sz)
{
    u32 d_sz, img_sz;
    if (!b || len < NV_RS_MOCK_PMU_UCODE_DESC_BYTES)
        return -EINVAL;
    d_sz = nv_rs_mock_rd32_le(b);
    img_sz = nv_rs_mock_rd32_le(b + 4);
    if (d_sz != NV_RS_MOCK_PMU_UCODE_DESC_BYTES || img_sz == 0 || img_len < img_sz || (img_len & 3U) != 0)
        return -EINVAL;
    if (out_img_sz) *out_img_sz = img_sz;
    return 0;
}
static int nv_rs_gv11b_validate_netlist(const u8 *b, size_t len, u32 *out_regions)
{
    u32 regions;
    if (!b || len < NV_RS_MOCK_NETLIST_HDR_BYTES || len > NV_RS_MOCK_NETLIST_MAX_BYTES)
        return -EINVAL;
    regions = nv_rs_mock_rd32_le(b + 4);
    if (regions == 0 || regions > NV_RS_MOCK_NETLIST_MAX_REGIONS)
        return -EINVAL;
    if (out_regions) *out_regions = regions;
    return 0;
}
static int nv_rs_gv11b_encode_bar2_bind(u64 dma_addr, u32 *out_reg)
{
    if (!out_reg || dma_addr == 0 || (dma_addr & NV_RS_MOCK_BAR2_INST_ALIGN_MASK) != 0 ||
        (dma_addr >> NV_RS_MOCK_BAR2_DMA_BITS) != 0)
        return -EINVAL;
    *out_reg = NV_RS_MOCK_BAR2_BIND_VIRTUAL | NV_RS_MOCK_BAR2_TARGET_SYS_COH |
               (u32)(dma_addr >> NV_RS_MOCK_BAR2_PTR_SHIFT);
    return 0;
}
struct clk { int enabled; unsigned long rate_hz; };
struct reset_control { int deasserted; };
struct platform_device {
    const char *name;
    struct device dev;
    struct resource res[2];
    int num_resources;
    int irqs[2];
    int num_irqs;
    void *drvdata;
    struct clk *clk_gpu;
    struct clk *clk_pwr;
    struct clk *clk_fuse;
    struct reset_control *rst_gpu;
    void *mmio_bar0;
    void *mmio_bar1;
    int fail_dma_bits_gt;
};
struct device_driver {
    const char *name;
    const struct of_device_id *of_match_table;
};
struct platform_driver {
    int (*probe)(struct platform_device *);
    void (*remove)(struct platform_device *);
    struct device_driver driver;
};

static void *nv_rs_mock_alloc(size_t sz);
static void nv_rs_mock_free(void *p);
#define kzalloc(sz, flags) ((void)(flags), nv_rs_mock_alloc(sz))
#define kfree(p) nv_rs_mock_free(p)
static inline void *platform_get_drvdata(const struct platform_device *pdev) { return pdev->drvdata; }
static inline void platform_set_drvdata(struct platform_device *pdev, void *d) { pdev->drvdata = d; }
static inline struct resource *platform_get_resource(struct platform_device *pdev,
                                                     unsigned int type, unsigned int num)
{
    if ((int)num >= pdev->num_resources)
        return NULL;
    if ((pdev->res[num].flags & type) != type)
        return NULL;
    return &pdev->res[num];
}
static inline void __iomem *devm_ioremap_resource(struct device *dev, const struct resource *r)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    if (!r)
        return ERR_PTR(-EINVAL);
    if (r == &pdev->res[0])
        return pdev->mmio_bar0 ? pdev->mmio_bar0 : ERR_PTR(-ENOMEM);
    if (r == &pdev->res[1])
        return pdev->mmio_bar1 ? pdev->mmio_bar1 : ERR_PTR(-ENOMEM);
    return ERR_PTR(-EINVAL);
}
static inline int dma_set_mask_and_coherent(struct device *dev, u64 mask)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    if (pdev->fail_dma_bits_gt > 0 && mask > DMA_BIT_MASK(pdev->fail_dma_bits_gt))
        return -EIO;
    dev->dma_mask = mask;
    return 0;
}
static inline struct clk *devm_clk_get_optional(struct device *dev, const char *id)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    if (!id)
        return NULL;
    if (id[0] == 'g') return pdev->clk_gpu;
    if (id[0] == 'p') return pdev->clk_pwr;
    if (id[0] == 'f') return pdev->clk_fuse;
    return NULL;
}
static inline int clk_prepare_enable(struct clk *c) { if (c) c->enabled++; return 0; }
static inline void clk_disable_unprepare(struct clk *c) { if (c && c->enabled > 0) c->enabled--; }
static inline struct reset_control *devm_reset_control_get_optional(struct device *dev, const char *id)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    (void)id;
    return pdev->rst_gpu;
}
static inline int reset_control_deassert(struct reset_control *r) { if (r) r->deasserted = 1; return 0; }
static inline int reset_control_assert(struct reset_control *r) { if (r) r->deasserted = 0; return 0; }
static inline void pm_runtime_enable(struct device *dev) { dev->pm_enabled = true; }
static inline void pm_runtime_disable(struct device *dev) { dev->pm_enabled = false; }
static inline int pm_runtime_resume_and_get(struct device *dev) { dev->pm_usage++; return 0; }
static inline void pm_runtime_put_sync(struct device *dev) { if (dev->pm_usage > 0) dev->pm_usage--; }
static inline bool pm_runtime_status_suspended(struct device *dev)
{
    return dev && dev->pm_usage == 0 && !dev->mock_pm_stay_active;
}
static inline int platform_get_irq(struct platform_device *pdev, unsigned int num)
{
    if ((int)num >= pdev->num_irqs) return -ENXIO;
    return pdev->irqs[num];
}
static inline int platform_get_irq_optional(struct platform_device *pdev, unsigned int num)
{
    if ((int)num >= pdev->num_irqs) return -ENXIO;
    return pdev->irqs[num];
}
static u32 (*nv_rs_mock_readl_hook)(const volatile void *addr, u32 raw);
static inline u32 readl(const volatile void __iomem *addr)
{
    u32 raw = *(const volatile u32 *)addr;
    return nv_rs_mock_readl_hook ? nv_rs_mock_readl_hook(addr, raw) : raw;
}
static inline void writel(u32 val, volatile void __iomem *addr)
{
    *(volatile u32 *)addr = val;
}
static void nv_rs_mock_record_dma_free(struct device *dev)
{
    struct platform_device *pdev = (struct platform_device *)((char *)dev - offsetof(struct platform_device, dev));
    const u32 *bar0 = (const u32 *)pdev->mmio_bar0;
    bool unbound = true;

    if (bar0 && pdev->num_resources > 0 &&
        resource_size(&pdev->res[0]) >= NV_RS_PBUS_BAR2_BLOCK_OFF + 4U)
        unbound = (bar0[NV_RS_PBUS_BAR2_BLOCK_OFF / 4U] & NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) == 0U;
    dev->mock_free_saw_bar2_unbound = unbound;
    dev->mock_free_saw_pm_off = (dev->pm_usage == 0);
}
static int nv_rs_mock_plat_registered;
static inline int platform_driver_register(struct platform_driver *drv)
{
    (void)drv;
    nv_rs_mock_plat_registered++;
    return 0;
}
static inline void platform_driver_unregister(struct platform_driver *drv)
{
    (void)drv;
    if (nv_rs_mock_plat_registered > 0)
        nv_rs_mock_plat_registered--;
}
static int nv_rs_mock_rmapi_registered;
static int nv_rs_mock_rmapi_add_fail;
static int nv_rs_mock_rmapi_early_read_rc;
static u32 nv_rs_mock_rmapi_early_boot42;
static struct nv_rs_rmapi_gpu_desc nv_rs_mock_rmapi_desc;
static int (*nv_rs_mock_rmapi_read32)(void *cookie, u64 offset, u32 *value);
static void (*nv_rs_mock_rmapi_release)(void *cookie);
static void *nv_rs_mock_rmapi_cookie;
int nv_rs_rmapi_node_gpu_add_desc(const struct nv_rs_rmapi_gpu_desc *desc)
{
    if (!desc)
        return -EINVAL;
    if (nv_rs_mock_rmapi_add_fail < 0)
        return nv_rs_mock_rmapi_add_fail;
    nv_rs_mock_rmapi_desc = *desc;
    nv_rs_mock_rmapi_read32 = desc->read32;
    nv_rs_mock_rmapi_release = desc->release;
    nv_rs_mock_rmapi_cookie = desc->cookie;
    nv_rs_mock_rmapi_early_read_rc = -ENOENT;
    nv_rs_mock_rmapi_early_boot42 = 0U;
    if (desc->read32)
        nv_rs_mock_rmapi_early_read_rc =
            desc->read32(desc->cookie, 0xa00U, &nv_rs_mock_rmapi_early_boot42);
    nv_rs_mock_rmapi_registered++;
    return 0;
}
int nv_rs_rmapi_node_gpu_reader_by_bdf(u32 domain, u8 bus, u8 slot,
                                       int (*read32)(void *cookie, u64 offset, u32 *value),
                                       void (*release)(void *cookie), void *cookie)
{
    if (!nv_rs_mock_rmapi_registered || domain != NV_RS_PLAT_DOMAIN ||
        bus != NV_RS_PLAT_BUS || slot != NV_RS_PLAT_SLOT)
        return -ENOENT;
    nv_rs_mock_rmapi_read32 = read32;
    nv_rs_mock_rmapi_release = release;
    nv_rs_mock_rmapi_cookie = cookie;
    return 0;
}
void nv_rs_rmapi_node_gpu_remove_by_bdf(u32 domain, u8 bus, u8 slot)
{
    void (*rel)(void *) = nv_rs_mock_rmapi_release;
    void *cookie = nv_rs_mock_rmapi_cookie;
    if (domain != NV_RS_PLAT_DOMAIN || bus != NV_RS_PLAT_BUS || slot != NV_RS_PLAT_SLOT)
        return;
    nv_rs_mock_rmapi_read32 = NULL;
    nv_rs_mock_rmapi_release = NULL;
    nv_rs_mock_rmapi_cookie = NULL;
    if (nv_rs_mock_rmapi_registered > 0)
        nv_rs_mock_rmapi_registered--;
    if (rel)
        rel(cookie);
}
static int nv_rs_mock_hwmon_registered;
static int nv_rs_mock_hwmon_fail;
static u32 nv_rs_mock_hwmon_gpu_id;
static u32 nv_rs_mock_hwmon_cap_mw, nv_rs_mock_hwmon_tmax, nv_rs_mock_hwmon_tcrit;
static int nv_rs_hwmon_register_dev(struct device *dev, u32 gpu_id)
{
    (void)dev;
    if (nv_rs_mock_hwmon_fail < 0)
        return nv_rs_mock_hwmon_fail;
    nv_rs_mock_hwmon_registered++;
    nv_rs_mock_hwmon_gpu_id = gpu_id;
    return 0;
}
static void nv_rs_hwmon_unregister_dev(struct device *dev)
{
    (void)dev;
    if (nv_rs_mock_hwmon_registered > 0)
        nv_rs_mock_hwmon_registered--;
}
static void nv_rs_hwmon_set_limits(u32 gpu_id, u32 cap_mw, u32 tmax, u32 tcrit)
{
    if (gpu_id == nv_rs_mock_hwmon_gpu_id) {
        nv_rs_mock_hwmon_cap_mw = cap_mw;
        nv_rs_mock_hwmon_tmax = tmax;
        nv_rs_mock_hwmon_tcrit = tcrit;
    }
}
#else
#include <linux/atomic.h>
#include <linux/clk.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/firmware.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/kernel.h>
#include <linux/kref.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/pm_runtime.h>
#include <linux/reset.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/version.h>
#include "hwmon_adapter.h"
#include "platform_driver.h"
#include "rmapi_node.h"

extern int nv_rs_gv11b_validate_acr(const u8 *bytes, size_t len, u32 *out_data_offset, u32 *out_data_size);
extern int nv_rs_gv11b_validate_falcon_desc(const u8 *bytes, size_t len, u32 *out_imem_offset, u32 *out_entry);
extern int nv_rs_gv11b_validate_pmu_desc(const u8 *bytes, size_t len, size_t image_len, u32 *out_image_size);
extern int nv_rs_gv11b_validate_netlist(const u8 *bytes, size_t len, u32 *out_regions);
extern int nv_rs_gv11b_encode_bar2_bind(u64 inst_dma, u32 *out_reg);

#define NV_RS_GV11B_FW_MODULE_FIRMWARE(path) MODULE_FIRMWARE(path);
NV_RS_GV11B_FW_FILES(NV_RS_GV11B_FW_MODULE_FIRMWARE)
#undef NV_RS_GV11B_FW_MODULE_FIRMWARE
#endif

static const char *nv_rs_gv11b_fw_path(unsigned int idx)
{
#define NV_RS_GV11B_FW_PATH_ENTRY(path) path,
    static const char *const paths[] = { NV_RS_GV11B_FW_FILES(NV_RS_GV11B_FW_PATH_ENTRY) };
#undef NV_RS_GV11B_FW_PATH_ENTRY
    _Static_assert(sizeof(paths) / sizeof(paths[0]) == NV_RS_GV11B_FW_COUNT,
                   "NV_RS_GV11B_FW_FILES must list NV_RS_GV11B_FW_COUNT entries");

    return (idx < NV_RS_GV11B_FW_COUNT) ? paths[idx] : NULL;
}

#define NV_RS_PMC_BOOT_0_OFF   0x0U
#define NV_RS_PMC_BOOT_42_OFF  0xa00U
#define NV_RS_PLAT_MIN_BAR0    0xa04U
#define NV_RS_GV11B_SIG_BYTES  108U
#define NV_RS_GV11B_PMU_BL_MAX (64U * 1024U)
#define NV_RS_PBUS_BIND_POLL_LIMIT 1000U
#define NV_RS_GV11B_BRINGUP_MAX    2U
#define NV_RS_GV11B_HWMON_POWER_CAP_MW 15000U
#define NV_RS_GV11B_HWMON_TEMP_MAX_C   95U
#define NV_RS_GV11B_HWMON_TEMP_CRIT_C  105U

static bool tegra_gv11b = false;
module_param(tegra_gv11b, bool, 0400);
MODULE_PARM_DESC(tegra_gv11b,
                 "Opt-in Tegra194 internal GV11B (nvidia,gv11b) platform device binding (default: 0)");

static unsigned int tegra_gv11b_bringup = 0;
module_param(tegra_gv11b_bringup, uint, 0400);
MODULE_PARM_DESC(tegra_gv11b_bringup,
                 "Tegra194 GV11B bring-up level (0=probe+rmapi+hwmon, 1=+fw+bar2_inst+irq, 2=+bar2_bind; default: 0)");

/* Bookkeeping for a BAR2 instance block kept pinned until a GPU stop is confirmed. */
struct nv_rs_retained_inst {
    struct nv_rs_retained_inst *next;
    struct device *dev;
    void *cpu;
    dma_addr_t dma;
    bool module_ref;
};

struct nv_rs_platform_gpu {
    struct kref refcount;
    struct platform_device *pdev;
    void __iomem *bar0;
    resource_size_t bar0_phys;
    resource_size_t bar0_len;
    void __iomem *bar1;
    resource_size_t bar1_phys;
    resource_size_t bar1_len;
    struct clk *clk_gpu;
    struct clk *clk_pwr;
    struct clk *clk_fuse;
    struct reset_control *rst_gpu;
    int irq_stall;
    int irq_nonstall;
    unsigned int dma_bits;
    u32 boot0;
    u32 boot42;
    struct mutex access;
    const struct firmware *fw_blobs[NV_RS_GV11B_FW_COUNT];
    bool fw_loaded;
    void *inst_cpu;
    dma_addr_t inst_dma;
    /* Allocated with the instance block so retaining it after a failed unbind cannot fail. */
    struct nv_rs_retained_inst *inst_rec;
    u32 bar2_block_reg;
    bool bar2_hw_written;
    bool bar2_bound;
    bool irq_hw_owned;
    bool irq_stopping;
    bool irq_stall_registered;
    bool irq_nonstall_registered;
    spinlock_t irq_lock;
    u32 irq_masked_stall;
    u32 irq_masked_nonstall;
    u32 irq_stuck_stall;
    u32 irq_stuck_nonstall;
    atomic_t irq_events;
    bool pm_active;
    bool clk_gpu_on;
    bool clk_pwr_on;
    bool clk_fuse_on;
    bool reset_deasserted;
    bool rmapi_registered;
    bool hwmon_registered;
    bool removed;
};

#ifdef NV_RS_PLATFORM_HOST_FIXTURE
static struct nv_rs_platform_gpu nv_rs_mock_gpu_slot;
static bool nv_rs_mock_gpu_in_use;
#define NV_RS_MOCK_REC_POOL 16U
static struct nv_rs_retained_inst nv_rs_mock_rec_pool[NV_RS_MOCK_REC_POOL];
static bool nv_rs_mock_rec_used[NV_RS_MOCK_REC_POOL];
static int nv_rs_mock_recs_live;
static void *nv_rs_mock_alloc(size_t sz)
{
    unsigned char *p = (unsigned char *)&nv_rs_mock_gpu_slot;
    size_t i;

    if (sz == sizeof(struct nv_rs_retained_inst)) {
        for (i = 0; i < NV_RS_MOCK_REC_POOL; i++) {
            if (!nv_rs_mock_rec_used[i]) {
                memset(&nv_rs_mock_rec_pool[i], 0, sizeof(nv_rs_mock_rec_pool[i]));
                nv_rs_mock_rec_used[i] = true;
                nv_rs_mock_recs_live++;
                return &nv_rs_mock_rec_pool[i];
            }
        }
        return NULL;
    }
    if (nv_rs_mock_gpu_in_use || sz > sizeof(nv_rs_mock_gpu_slot))
        return NULL;
    for (i = 0; i < sizeof(nv_rs_mock_gpu_slot); i++)
        p[i] = 0;
    nv_rs_mock_gpu_in_use = true;
    return &nv_rs_mock_gpu_slot;
}
static void nv_rs_mock_free(void *p)
{
    size_t i;

    if (p == &nv_rs_mock_gpu_slot)
        nv_rs_mock_gpu_in_use = false;
    for (i = 0; i < NV_RS_MOCK_REC_POOL; i++) {
        if (p == &nv_rs_mock_rec_pool[i] && nv_rs_mock_rec_used[i]) {
            nv_rs_mock_rec_used[i] = false;
            nv_rs_mock_recs_live--;
        }
    }
}
#endif

static bool platform_driver_registered;

static void nv_rs_platform_free(struct kref *ref)
{
    struct nv_rs_platform_gpu *g = container_of(ref, struct nv_rs_platform_gpu, refcount);
    kfree(g);
}

static int nv_rs_platform_rmapi_read32(void *cookie, u64 offset, u32 *value)
{
    return nv_rs_platform_read32((struct nv_rs_platform_gpu *)cookie, offset, value);
}

static void nv_rs_platform_rmapi_release(void *cookie)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    if (g)
        kref_put(&g->refcount, nv_rs_platform_free);
}

static int nv_rs_platform_wait_bar2_bind_raw(struct nv_rs_platform_gpu *g)
{
    unsigned int i;

    if (!g || !g->bar0 || g->bar0_len < NV_RS_PBUS_BAR2_BLOCK_OFF + 4U)
        return -ERANGE;
    for (i = 0; i < NV_RS_PBUS_BIND_POLL_LIMIT; i++) {
        u32 status = readl((const volatile char __iomem *)g->bar0 + NV_RS_PBUS_BIND_STATUS_OFF);
        if ((status & NV_RS_PBUS_BIND_STATUS_BAR2_MASK) == 0U)
            return 0;
        usleep_range(10U, 20U);
    }
    return -ETIMEDOUT;
}

static int nv_rs_platform_unbind_bar2(struct nv_rs_platform_gpu *g)
{
    u32 val;
    int err;

    if (!g || (!g->bar2_bound && !g->bar2_hw_written))
        return 0;
    if (!g->bar0 || g->bar0_len < NV_RS_PBUS_BAR2_BLOCK_OFF + 4U)
        return -ERANGE;

    val = readl((const volatile char __iomem *)g->bar0 + NV_RS_PBUS_BAR2_BLOCK_OFF);
    writel(val & ~NV_RS_PBUS_BAR2_BLOCK_MODE_BIT,
           (volatile char __iomem *)g->bar0 + NV_RS_PBUS_BAR2_BLOCK_OFF);
    err = nv_rs_platform_wait_bar2_bind_raw(g);
    /* BAR2_BLOCK_MODE is read/write: like the bind readback, require physical mode before releasing DMA. */
    if (err == 0 &&
        (readl((const volatile char __iomem *)g->bar0 + NV_RS_PBUS_BAR2_BLOCK_OFF) &
         NV_RS_PBUS_BAR2_BLOCK_MODE_BIT) != 0U)
        err = -EIO;
    g->bar2_bound = false;
    if (err == 0)
        g->bar2_hw_written = false;
    else if (g->pdev)
        dev_warn(&g->pdev->dev, "nvidia_rs: GV11B BAR2 unbind incomplete (%d)\n", err);
    return err;
}

static DEFINE_MUTEX(nv_rs_retained_lock);
static struct nv_rs_retained_inst *nv_rs_retained_head;

/* Moves g's instance block into the retained list; g->inst_rec is always allocated with the block. */
static void nv_rs_platform_retain_inst(struct nv_rs_platform_gpu *g)
{
    struct nv_rs_retained_inst *e = g->inst_rec;

    e->dev = get_device(&g->pdev->dev);
    e->cpu = g->inst_cpu;
    e->dma = g->inst_dma;
    /*
     * Pin the module so unload cannot drop the record before a confirmed stop releases it. This only
     * fails once module exit has begun; nv_rs_platform_driver_unregister() then makes the final call.
     */
    e->module_ref = try_module_get(THIS_MODULE);
    mutex_lock(&nv_rs_retained_lock);
    e->next = nv_rs_retained_head;
    nv_rs_retained_head = e;
    mutex_unlock(&nv_rs_retained_lock);
    g->inst_rec = NULL;
    g->inst_cpu = NULL;
    g->inst_dma = 0;
    g->bar2_block_reg = 0;
    g->bar2_bound = false;
}

static void nv_rs_platform_reclaim_retained_for(struct device *dev, bool force_stopped)
{
    struct nv_rs_retained_inst **link;

    mutex_lock(&nv_rs_retained_lock);
    link = &nv_rs_retained_head;
    while (*link) {
        struct nv_rs_retained_inst *e = *link;

        if ((dev && e->dev != dev) ||
            (!force_stopped && !pm_runtime_status_suspended(e->dev))) {
            link = &e->next;
            continue;
        }
        *link = e->next;
        dma_free_coherent(e->dev, NV_RS_GV11B_INST_BLOCK_BYTES, e->cpu, e->dma);
        put_device(e->dev);
        if (e->module_ref)
            module_put(THIS_MODULE);
        kfree(e);
    }
    mutex_unlock(&nv_rs_retained_lock);
}

static void nv_rs_platform_quiesce(struct nv_rs_platform_gpu *g)
{
    struct device *dev;
    bool reset_asserted_ok = false;
    bool pm_suspended = false;
    bool device_stopped;

    if (!g || !g->pdev)
        return;
    dev = &g->pdev->dev;

    nv_rs_platform_irq_unregister(g);
    nv_rs_platform_unbind_bar2(g);
    nv_rs_platform_release_gv11b_fw(g);

    if (g->reset_deasserted && g->rst_gpu) {
        reset_asserted_ok = reset_control_assert(g->rst_gpu) == 0;
        g->reset_deasserted = false;
    }
    if (g->clk_fuse_on) {
        clk_disable_unprepare(g->clk_fuse);
        g->clk_fuse_on = false;
    }
    if (g->clk_pwr_on) {
        clk_disable_unprepare(g->clk_pwr);
        g->clk_pwr_on = false;
    }
    if (g->clk_gpu_on) {
        clk_disable_unprepare(g->clk_gpu);
        g->clk_gpu_on = false;
    }
    if (g->pm_active) {
        pm_runtime_put_sync(dev);
        pm_suspended = pm_runtime_status_suspended(dev);
    }
    /*
     * Retained instance blocks from earlier unbinds may still be the GPU's BAR2 target even when this
     * binding never wrote BAR2, so free them only once reset or runtime suspend confirms the GPU stopped.
     */
    device_stopped = reset_asserted_ok || pm_suspended;
    if (device_stopped) {
        g->bar2_hw_written = false;
        nv_rs_platform_reclaim_retained_for(dev, true);
    }
    if (g->pm_active) {
        pm_runtime_disable(dev);
        g->pm_active = false;
    }
    nv_rs_platform_free_inst_block(g);
}

void nv_rs_platform_release_gv11b_fw(struct nv_rs_platform_gpu *g)
{
    unsigned int i;

    if (!g)
        return;
    for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++) {
        if (g->fw_blobs[i]) {
            release_firmware(g->fw_blobs[i]);
            g->fw_blobs[i] = NULL;
        }
    }
    g->fw_loaded = false;
}

int nv_rs_platform_load_gv11b_fw(struct nv_rs_platform_gpu *g)
{
    const struct firmware *const *fw;
    u32 tmp_a = 0, tmp_b = 0;
    unsigned int i;
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->fw_loaded)
        return 0;

    for (i = 0; i < NV_RS_GV11B_FW_COUNT; i++) {
        const char *fw_path = nv_rs_gv11b_fw_path(i);

        if (!fw_path) {
            nv_rs_platform_release_gv11b_fw(g);
            return -EINVAL;
        }
        err = request_firmware(&g->fw_blobs[i], fw_path, &g->pdev->dev);
        if (err < 0 || !g->fw_blobs[i]) {
            nv_rs_platform_release_gv11b_fw(g);
            return err < 0 ? err : -ENOENT;
        }
    }

    fw = g->fw_blobs;
    if (nv_rs_gv11b_validate_acr(fw[NV_RS_GV11B_FW_ACR]->data, fw[NV_RS_GV11B_FW_ACR]->size,
                                 &tmp_a, &tmp_b) != 0)
        goto fail_val;
    if (fw[NV_RS_GV11B_FW_PMU_BL]->size > NV_RS_GV11B_PMU_BL_MAX ||
        nv_rs_gv11b_validate_acr(fw[NV_RS_GV11B_FW_PMU_BL]->data, fw[NV_RS_GV11B_FW_PMU_BL]->size,
                                 &tmp_a, &tmp_b) != 0 ||
        (tmp_b & 3U) != 0)
        goto fail_val;
    if (fw[NV_RS_GV11B_FW_PMU_SIG]->size != NV_RS_GV11B_SIG_BYTES ||
        fw[NV_RS_GV11B_FW_FECS_SIG]->size != NV_RS_GV11B_SIG_BYTES ||
        fw[NV_RS_GV11B_FW_GPCCS_SIG]->size != NV_RS_GV11B_SIG_BYTES)
        goto fail_val;
    if (nv_rs_gv11b_validate_pmu_desc(fw[NV_RS_GV11B_FW_PMU_DESC]->data,
                                      fw[NV_RS_GV11B_FW_PMU_DESC]->size,
                                      fw[NV_RS_GV11B_FW_PMU_IMAGE]->size, &tmp_a) != 0)
        goto fail_val;
    if (nv_rs_gv11b_validate_falcon_desc(fw[NV_RS_GV11B_FW_FECS]->data, fw[NV_RS_GV11B_FW_FECS]->size,
                                         &tmp_a, &tmp_b) != 0)
        goto fail_val;
    if (nv_rs_gv11b_validate_falcon_desc(fw[NV_RS_GV11B_FW_GPCCS]->data, fw[NV_RS_GV11B_FW_GPCCS]->size,
                                         &tmp_a, &tmp_b) != 0)
        goto fail_val;
    if (nv_rs_gv11b_validate_netlist(fw[NV_RS_GV11B_FW_NETLIST]->data, fw[NV_RS_GV11B_FW_NETLIST]->size,
                                     &tmp_a) != 0)
        goto fail_val;

    g->fw_loaded = true;
    return 0;

fail_val:
    nv_rs_platform_release_gv11b_fw(g);
    return -EINVAL;
}

void nv_rs_platform_free_inst_block(struct nv_rs_platform_gpu *g)
{
    if (!g || !g->pdev)
        return;
    /* Only unbind via MMIO while runtime PM is still active; quiesce() must not touch MMIO after power-down. */
    if ((g->bar2_bound || g->bar2_hw_written) && g->pm_active)
        (void)nv_rs_platform_unbind_bar2(g);
    if (g->bar2_hw_written) {
        if (g->pm_active || !g->inst_cpu) {
            dev_warn(&g->pdev->dev,
                     "nvidia_rs: keeping GV11B BAR2 instance block pinned after unbind failure\n");
            return;
        }
        nv_rs_platform_retain_inst(g);
        dev_warn(&g->pdev->dev,
                 "nvidia_rs: retained GV11B BAR2 instance block until GPU suspend/reset stops DMA\n");
        return;
    }
    if (g->inst_cpu) {
        dma_free_coherent(&g->pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES,
                          g->inst_cpu, g->inst_dma);
        g->inst_cpu = NULL;
    }
    kfree(g->inst_rec);
    g->inst_rec = NULL;
    g->inst_dma = 0;
    g->bar2_block_reg = 0;
    g->bar2_bound = false;
}

int nv_rs_platform_alloc_inst_block(struct nv_rs_platform_gpu *g, u64 *dma_out, u32 *bar2_reg_out)
{
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (!g->inst_cpu) {
        void *cpu;
        dma_addr_t dma = 0;
        u32 reg = 0;

        if (!g->inst_rec) {
            g->inst_rec = kzalloc(sizeof(*g->inst_rec), GFP_KERNEL);
            if (!g->inst_rec)
                return -ENOMEM;
        }
        cpu = dma_alloc_coherent(&g->pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES,
                                 &dma, GFP_KERNEL);
        if (!cpu)
            return -ENOMEM;
        memset(cpu, 0, NV_RS_GV11B_INST_BLOCK_BYTES);
        err = nv_rs_gv11b_encode_bar2_bind((u64)dma, &reg);
        if (err < 0) {
            dma_free_coherent(&g->pdev->dev, NV_RS_GV11B_INST_BLOCK_BYTES, cpu, dma);
            return err;
        }
        g->inst_cpu = cpu;
        g->inst_dma = dma;
        g->bar2_block_reg = reg;
    }
    if (dma_out)
        *dma_out = (u64)g->inst_dma;
    if (bar2_reg_out)
        *bar2_reg_out = g->bar2_block_reg;
    return 0;
}

int nv_rs_platform_bind_bar2(struct nv_rs_platform_gpu *g)
{
    u32 readback = 0;
    u32 status = 0;
    unsigned int i;
    int err;

    if (!g || !g->pdev || !g->bar2_block_reg)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    err = nv_rs_platform_write32(g, NV_RS_PBUS_BAR2_BLOCK_OFF, g->bar2_block_reg);
    if (err < 0)
        return err;
    g->bar2_hw_written = true;

    for (i = 0; i < NV_RS_PBUS_BIND_POLL_LIMIT; i++) {
        err = nv_rs_platform_read32(g, NV_RS_PBUS_BIND_STATUS_OFF, &status);
        if (err < 0)
            return err;
        if ((status & NV_RS_PBUS_BIND_STATUS_BAR2_MASK) == 0U)
            break;
        usleep_range(10U, 20U);
    }
    if ((status & NV_RS_PBUS_BIND_STATUS_BAR2_MASK) != 0U) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B BAR2 bind timeout status=0x%08x\n", status);
        return -ETIMEDOUT;
    }

    err = nv_rs_platform_read32(g, NV_RS_PBUS_BAR2_BLOCK_OFF, &readback);
    if (err < 0)
        return err;
    if (readback != g->bar2_block_reg) {
        dev_err(&g->pdev->dev,
                "nvidia_rs: GV11B BAR2 bind mismatch wrote=0x%08x read=0x%08x\n",
                g->bar2_block_reg, readback);
        return -EIO;
    }
    g->bar2_bound = true;
    return 0;
}

static void nv_rs_platform_mask_all_irqs(struct nv_rs_platform_gpu *g)
{
    if (!g || !g->bar0 || g->bar0_len < NV_RS_PMC_INTR_EN_CLEAR_1 + 4U)
        return;
    writel(NV_RS_PMC_INTR_EN_CLEAR_ALL,
           (volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_CLEAR_0);
    writel(NV_RS_PMC_INTR_EN_CLEAR_ALL,
           (volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_CLEAR_1);
    (void)readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_0_OFF);
    (void)readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_INTR_EN_1_OFF);
}

/* Platform IRQ top-half: reads NV_PMC_INTR_{0,1} and masks EN_CLEAR without touching PCIe XVE. */
static irqreturn_t nv_rs_platform_irq_top(int irq, void *cookie)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    u32 intr_off, en_off, clear_off, enabled, pending;
    u32 *masked_ptr;
    unsigned long flags;

    if (!g || READ_ONCE(g->removed) || READ_ONCE(g->irq_stopping) || !g->bar0)
        return IRQ_NONE;
    if (g->bar0_len < NV_RS_PMC_INTR_EN_CLEAR_1 + 4U)
        return IRQ_NONE;
    if (irq == g->irq_nonstall && g->irq_nonstall > 0) {
        intr_off = NV_RS_PMC_INTR_1_OFF;
        en_off = NV_RS_PMC_INTR_EN_1_OFF;
        clear_off = NV_RS_PMC_INTR_EN_CLEAR_1;
        masked_ptr = &g->irq_masked_nonstall;
    } else {
        intr_off = NV_RS_PMC_INTR_0_OFF;
        en_off = NV_RS_PMC_INTR_EN_0_OFF;
        clear_off = NV_RS_PMC_INTR_EN_CLEAR_0;
        masked_ptr = &g->irq_masked_stall;
    }
    enabled = readl((const volatile char __iomem *)g->bar0 + en_off);
    pending = readl((const volatile char __iomem *)g->bar0 + intr_off) & enabled;
    if (!pending)
        return IRQ_NONE;
    writel(pending, (volatile char __iomem *)g->bar0 + clear_off);
    (void)readl((const volatile char __iomem *)g->bar0 + en_off);
    spin_lock_irqsave(&g->irq_lock, flags);
    *masked_ptr |= pending;
    spin_unlock_irqrestore(&g->irq_lock, flags);
    atomic_inc(&g->irq_events);
    return IRQ_WAKE_THREAD;
}

/*
 * Re-arm cleared sources via EN_SET. This driver has no unit handlers to service a source that stays
 * asserted, so it stays masked (re-enabling a level source would storm) and the next thread run on
 * the same line re-arms it once its status has cleared.
 */
static irqreturn_t nv_rs_platform_irq_thread(int irq, void *cookie)
{
    struct nv_rs_platform_gpu *g = (struct nv_rs_platform_gpu *)cookie;
    u32 intr_off, en_off, set_off;
    u32 *masked_ptr;
    u32 *stuck_ptr;
    u32 masked, still_pending, rearm;
    unsigned long flags;

    if (!g || READ_ONCE(g->removed) || READ_ONCE(g->irq_stopping) || !g->bar0)
        return IRQ_HANDLED;
    if (g->bar0_len < NV_RS_PMC_INTR_EN_CLEAR_1 + 4U)
        return IRQ_HANDLED;
    if (irq == g->irq_nonstall && g->irq_nonstall > 0) {
        intr_off = NV_RS_PMC_INTR_1_OFF;
        en_off = NV_RS_PMC_INTR_EN_1_OFF;
        set_off = NV_RS_PMC_INTR_EN_SET_1;
        masked_ptr = &g->irq_masked_nonstall;
        stuck_ptr = &g->irq_stuck_nonstall;
    } else {
        intr_off = NV_RS_PMC_INTR_0_OFF;
        en_off = NV_RS_PMC_INTR_EN_0_OFF;
        set_off = NV_RS_PMC_INTR_EN_SET_0;
        masked_ptr = &g->irq_masked_stall;
        stuck_ptr = &g->irq_stuck_stall;
    }

    spin_lock_irqsave(&g->irq_lock, flags);
    masked = *masked_ptr | *stuck_ptr;
    *masked_ptr = 0U;
    *stuck_ptr = 0U;
    spin_unlock_irqrestore(&g->irq_lock, flags);
    if (!masked)
        return IRQ_HANDLED;

    still_pending = readl((const volatile char __iomem *)g->bar0 + intr_off) & masked;
    rearm = masked & ~still_pending;

    spin_lock_irqsave(&g->irq_lock, flags);
    if (still_pending)
        *stuck_ptr |= still_pending;
    if (rearm && !READ_ONCE(g->removed) && !READ_ONCE(g->irq_stopping)) {
        writel(rearm, (volatile char __iomem *)g->bar0 + set_off);
        (void)readl((const volatile char __iomem *)g->bar0 + en_off);
    }
    spin_unlock_irqrestore(&g->irq_lock, flags);
    return IRQ_HANDLED;
}

void nv_rs_platform_irq_unregister(struct nv_rs_platform_gpu *g)
{
    unsigned long flags;

    if (!g)
        return;
    spin_lock_irqsave(&g->irq_lock, flags);
    WRITE_ONCE(g->irq_stopping, true);
    g->irq_masked_stall = 0U;
    g->irq_masked_nonstall = 0U;
    spin_unlock_irqrestore(&g->irq_lock, flags);

    if (g->irq_hw_owned)
        nv_rs_platform_mask_all_irqs(g);
    if (g->irq_nonstall_registered && g->irq_nonstall > 0) {
        free_irq((unsigned int)g->irq_nonstall, g);
        g->irq_nonstall_registered = false;
    }
    if (g->irq_stall_registered && g->irq_stall > 0) {
        free_irq((unsigned int)g->irq_stall, g);
        g->irq_stall_registered = false;
    }
    if (g->irq_hw_owned) {
        nv_rs_platform_mask_all_irqs(g);
        g->irq_hw_owned = false;
    }
}

int nv_rs_platform_irq_register(struct nv_rs_platform_gpu *g)
{
    int err;

    if (!g || !g->pdev)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    if (g->irq_stall <= 0)
        return -ENXIO;
    WRITE_ONCE(g->irq_stopping, false);
    if (!g->irq_stall_registered) {
        err = request_threaded_irq((unsigned int)g->irq_stall,
                                   nv_rs_platform_irq_top,
                                   nv_rs_platform_irq_thread,
                                   IRQF_SHARED,
                                   "nvidia_rs_gv11b_stall",
                                   g);
        if (err < 0)
            return err;
        g->irq_stall_registered = true;
        g->irq_hw_owned = true;
    }
    if (g->irq_nonstall > 0 && !g->irq_nonstall_registered) {
        err = request_threaded_irq((unsigned int)g->irq_nonstall,
                                   nv_rs_platform_irq_top,
                                   nv_rs_platform_irq_thread,
                                   IRQF_SHARED,
                                   "nvidia_rs_gv11b_nonstall",
                                   g);
        if (err < 0) {
            nv_rs_platform_irq_unregister(g);
            return err;
        }
        g->irq_nonstall_registered = true;
    }
    return 0;
}

unsigned long nv_rs_platform_irq_count(const struct nv_rs_platform_gpu *g)
{
    return g ? (unsigned long)atomic_read(&g->irq_events) : 0UL;
}

bool nv_rs_platform_is_removed(struct nv_rs_platform_gpu *g)
{
    return !g || READ_ONCE(g->removed);
}

int nv_rs_platform_read32(struct nv_rs_platform_gpu *g, u64 offset, u32 *value)
{
    int err = 0;

    if (!g || !value)
        return -EINVAL;
    if ((offset & 3ULL) != 0)
        return -EINVAL;
    if (g->bar0_len < 4 || offset > (u64)(g->bar0_len - 4))
        return -ERANGE;

    mutex_lock(&g->access);
    if (nv_rs_platform_is_removed(g))
        err = -ENODEV;
    else
        *value = readl((const volatile char __iomem *)g->bar0 + offset);
    mutex_unlock(&g->access);
    return err;
}

int nv_rs_platform_write32(struct nv_rs_platform_gpu *g, u64 offset, u32 value)
{
    int err = 0;

    if (!g)
        return -EINVAL;
    if ((offset & 3ULL) != 0)
        return -EINVAL;
    if (g->bar0_len < 4 || offset > (u64)(g->bar0_len - 4))
        return -ERANGE;

    mutex_lock(&g->access);
    if (nv_rs_platform_is_removed(g))
        err = -ENODEV;
    else
        writel(value, (volatile char __iomem *)g->bar0 + offset);
    mutex_unlock(&g->access);
    return err;
}

int nv_rs_platform_bar0_info(struct nv_rs_platform_gpu *g, u64 *physical, u64 *bytes)
{
    if (!g || !physical || !bytes)
        return -EINVAL;
    if (nv_rs_platform_is_removed(g))
        return -ENODEV;
    *physical = (u64)g->bar0_phys;
    *bytes = (u64)g->bar0_len;
    return 0;
}

u32 nv_rs_platform_boot0(const struct nv_rs_platform_gpu *g)
{
    return g ? g->boot0 : 0U;
}

u32 nv_rs_platform_boot42(const struct nv_rs_platform_gpu *g)
{
    return g ? g->boot42 : 0U;
}

int nv_rs_platform_irq_stall(const struct nv_rs_platform_gpu *g)
{
    return g ? g->irq_stall : -ENODEV;
}

int nv_rs_platform_irq_nonstall(const struct nv_rs_platform_gpu *g)
{
    return g ? g->irq_nonstall : -ENODEV;
}

unsigned int nv_rs_platform_dma_bits(const struct nv_rs_platform_gpu *g)
{
    return g ? g->dma_bits : 0U;
}

static void nv_rs_platform_hwmon_init(struct nv_rs_platform_gpu *g)
{
    struct device *dev = &g->pdev->dev;

    if (nv_rs_hwmon_register_dev(dev, NV_RS_PLAT_GPU_ID) != 0)
        return;
    g->hwmon_registered = true;
    /* Static thermal/power limits remain valid across polls; live GPC clock telemetry is
     * omitted until an on-demand platform refresh path exists (mirror samples expire in 2 s). */
    nv_rs_hwmon_set_limits(NV_RS_PLAT_GPU_ID, NV_RS_GV11B_HWMON_POWER_CAP_MW,
                           NV_RS_GV11B_HWMON_TEMP_MAX_C, NV_RS_GV11B_HWMON_TEMP_CRIT_C);
}

static void nv_rs_platform_teardown_interfaces(struct nv_rs_platform_gpu *g)
{
    if (g->hwmon_registered) {
        nv_rs_hwmon_unregister_dev(&g->pdev->dev);
        g->hwmon_registered = false;
    }
    if (g->rmapi_registered) {
        nv_rs_rmapi_node_gpu_remove_by_bdf(NV_RS_PLAT_DOMAIN, NV_RS_PLAT_BUS,
                                           NV_RS_PLAT_SLOT);
        g->rmapi_registered = false;
    }
}

static int nv_rs_platform_probe(struct platform_device *pdev)
{
    struct device *dev = &pdev->dev;
    struct nv_rs_platform_gpu *g;
    struct resource *res0;
    struct resource *res1;
    int err;

    if (!tegra_gv11b)
        return -ENODEV;
    if (tegra_gv11b_bringup > NV_RS_GV11B_BRINGUP_MAX) {
        dev_err(dev, "nvidia_rs: invalid tegra_gv11b_bringup=%u (max %u)\n",
                tegra_gv11b_bringup, NV_RS_GV11B_BRINGUP_MAX);
        return -EINVAL;
    }

    res0 = platform_get_resource(pdev, IORESOURCE_MEM, 0);
    if (!res0 || resource_size(res0) < NV_RS_PLAT_MIN_BAR0)
        return -ENXIO;

    g = kzalloc(sizeof(*g), GFP_KERNEL);
    if (!g)
        return -ENOMEM;

    kref_init(&g->refcount);
    g->pdev = pdev;
    mutex_init(&g->access);
    spin_lock_init(&g->irq_lock);
    g->bar0_phys = res0->start;
    g->bar0_len = resource_size(res0);
    g->bar0 = devm_ioremap_resource(dev, res0);
    if (IS_ERR(g->bar0)) {
        err = PTR_ERR(g->bar0);
        dev_err(dev, "nvidia_rs: GV11B bar0 ioremap failed (%d)\n", err);
        goto fail_alloc;
    }

    res1 = platform_get_resource(pdev, IORESOURCE_MEM, 1);
    if (res1 && resource_size(res1) > 0) {
        g->bar1_phys = res1->start;
        g->bar1_len = resource_size(res1);
        g->bar1 = devm_ioremap_resource(dev, res1);
        if (IS_ERR(g->bar1)) {
            err = PTR_ERR(g->bar1);
            dev_err(dev, "nvidia_rs: GV11B bar1 ioremap failed (%d)\n", err);
            goto fail_alloc;
        }
    }

    if (!dma_set_mask_and_coherent(dev, DMA_BIT_MASK(40)))
        g->dma_bits = 40;
    else if (!dma_set_mask_and_coherent(dev, DMA_BIT_MASK(36)))
        g->dma_bits = 36;
    else if (!dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32)))
        g->dma_bits = 32;
    else {
        err = -EIO;
        dev_err(dev, "nvidia_rs: GV11B dma_set_mask failed (%d)\n", err);
        goto fail_alloc;
    }

    g->clk_gpu = devm_clk_get_optional(dev, "gpu");
    if (IS_ERR(g->clk_gpu)) {
        err = PTR_ERR(g->clk_gpu);
        dev_err(dev, "nvidia_rs: GV11B clk_get gpu failed (%d)\n", err);
        goto fail_alloc;
    }
    g->clk_pwr = devm_clk_get_optional(dev, "pwr");
    if (IS_ERR(g->clk_pwr)) {
        err = PTR_ERR(g->clk_pwr);
        dev_err(dev, "nvidia_rs: GV11B clk_get pwr failed (%d)\n", err);
        goto fail_alloc;
    }
    g->clk_fuse = devm_clk_get_optional(dev, "fuse");
    if (IS_ERR(g->clk_fuse)) {
        err = PTR_ERR(g->clk_fuse);
        dev_err(dev, "nvidia_rs: GV11B clk_get fuse failed (%d)\n", err);
        goto fail_alloc;
    }
    /* Tegra194 BPMP genpd (dev->pm_domain) owns GPU reset via MRQ_PG; direct MRQ_RESET returns -EINVAL. */
    if (!dev->pm_domain) {
        g->rst_gpu = devm_reset_control_get_optional(dev, "gpu");
        if (IS_ERR(g->rst_gpu)) {
            err = PTR_ERR(g->rst_gpu);
            dev_err(dev, "nvidia_rs: GV11B reset_get gpu failed (%d)\n", err);
            goto fail_alloc;
        }
    }

    pm_runtime_enable(dev);
    err = pm_runtime_resume_and_get(dev);
    if (err < 0) {
        dev_err(dev, "nvidia_rs: GV11B pm_runtime_resume_and_get failed (%d)\n", err);
        pm_runtime_disable(dev);
        goto fail_alloc;
    }
    g->pm_active = true;

    if (g->clk_gpu) {
        err = clk_prepare_enable(g->clk_gpu);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B clk_enable gpu failed (%d)\n", err);
            goto fail_power;
        }
        g->clk_gpu_on = true;
    }
    if (g->clk_pwr) {
        err = clk_prepare_enable(g->clk_pwr);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B clk_enable pwr failed (%d)\n", err);
            goto fail_power;
        }
        g->clk_pwr_on = true;
    }
    if (g->clk_fuse) {
        err = clk_prepare_enable(g->clk_fuse);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B clk_enable fuse failed (%d)\n", err);
            goto fail_power;
        }
        g->clk_fuse_on = true;
    }
    if (g->rst_gpu) {
        err = reset_control_deassert(g->rst_gpu);
        if (err) {
            dev_err(dev, "nvidia_rs: GV11B reset_deassert gpu failed (%d)\n", err);
            goto fail_power;
        }
        g->reset_deasserted = true;
    }

    g->irq_stall = platform_get_irq(pdev, 0);
    if (g->irq_stall < 0) {
        err = g->irq_stall;
        dev_err(dev, "nvidia_rs: GV11B platform_get_irq(0) failed (%d)\n", err);
        goto fail_power;
    }
    g->irq_nonstall = platform_get_irq_optional(pdev, 1);
    if (g->irq_nonstall == -EPROBE_DEFER && tegra_gv11b_bringup >= 1U) {
        err = -EPROBE_DEFER;
        goto fail_power;
    }

    g->boot0 = readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_BOOT_0_OFF);
    g->boot42 = readl((const volatile char __iomem *)g->bar0 + NV_RS_PMC_BOOT_42_OFF);
    if (g->boot0 == U32_MAX || g->boot42 == U32_MAX ||
        !nv_rs_platform_is_gv11b(g->boot42)) {
        dev_err(dev, "unexpected platform GPU identity boot0=0x%08x boot42=0x%08x\n",
                g->boot0, g->boot42);
        err = -ENODEV;
        goto fail_power;
    }

    platform_set_drvdata(pdev, g);
    {
        u16 chip_dev = (u16)((g->boot42 >> 20) & NV_RS_GV11B_BOOT42_CHIP_MASK);
        struct nv_rs_rmapi_gpu_desc rmapi_desc = {
            .dev = dev,
            .domain = NV_RS_PLAT_DOMAIN,
            .bus = NV_RS_PLAT_BUS,
            .slot = NV_RS_PLAT_SLOT,
            .function = NV_RS_PLAT_FUNC,
            .vendor = NV_RS_GV11B_PCI_VENDOR,
            .device = chip_dev ? chip_dev : NV_RS_GV11B_PCI_DEVICE,
            .subsystem_vendor = NV_RS_GV11B_PCI_VENDOR,
            .subsystem = chip_dev ? chip_dev : NV_RS_GV11B_PCI_DEVICE,
            .revision = (u8)(g->boot0 & 0xffU),
            .irq = (g->irq_stall > 0) ? (u32)g->irq_stall : 0U,
            .bar0 = (u64)g->bar0_phys,
            .bar0_size = (u64)g->bar0_len,
            .bar1 = (u64)g->bar1_phys,
            .bar1_size = (u64)g->bar1_len,
            .boot0 = g->boot0,
            .dma_bits = (u8)g->dma_bits,
            .read32 = nv_rs_platform_rmapi_read32,
            .release = nv_rs_platform_rmapi_release,
            .cookie = g,
        };
        int rmapi_err;

        kref_get(&g->refcount);
        rmapi_err = nv_rs_rmapi_node_gpu_add_desc(&rmapi_desc);
        if (rmapi_err < 0) {
            kref_put(&g->refcount, nv_rs_platform_free);
            dev_warn(dev, "nvidia_rs: GV11B not listed on RM API control node (%d)\n",
                     rmapi_err);
        } else {
            g->rmapi_registered = true;
        }
    }
    nv_rs_platform_hwmon_init(g);
    if (tegra_gv11b_bringup >= 1U) {
        err = nv_rs_platform_load_gv11b_fw(g);
        if (err < 0)
            goto fail_bringup;
        err = nv_rs_platform_alloc_inst_block(g, NULL, NULL);
        if (err < 0)
            goto fail_bringup;
        err = nv_rs_platform_irq_register(g);
        if (err < 0)
            goto fail_bringup;
    }
    if (tegra_gv11b_bringup >= 2U) {
        err = nv_rs_platform_bind_bar2(g);
        if (err < 0)
            goto fail_bringup;
    }
    dev_info(dev,
             "nvidia_rs: GV11B platform probe boot0=0x%08x boot42=0x%08x dma=%u-bit irq=%d bringup=%u fw=%u bar2=0x%08x hwmon=%u\n",
             g->boot0, g->boot42, g->dma_bits, g->irq_stall, tegra_gv11b_bringup,
             g->fw_loaded ? 1U : 0U, g->bar2_block_reg, g->hwmon_registered ? 1U : 0U);
    return 0;

fail_bringup:
    platform_set_drvdata(pdev, NULL);
    nv_rs_platform_teardown_interfaces(g);
fail_power:
    nv_rs_platform_quiesce(g);
fail_alloc:
    kref_put(&g->refcount, nv_rs_platform_free);
    return err;
}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
static void nv_rs_platform_remove(struct platform_device *pdev)
#else
static int nv_rs_platform_remove(struct platform_device *pdev)
#endif
{
    struct nv_rs_platform_gpu *g = platform_get_drvdata(pdev);

    if (g) {
        mutex_lock(&g->access);
        WRITE_ONCE(g->removed, true);
        mutex_unlock(&g->access);
        platform_set_drvdata(pdev, NULL);
        nv_rs_platform_teardown_interfaces(g);
        nv_rs_platform_quiesce(g);
        kref_put(&g->refcount, nv_rs_platform_free);
    }
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 11, 0)
    return 0;
#endif
}

static const struct of_device_id nv_rs_platform_of_match[] = {
    { .compatible = "nvidia,gv11b" },
    { /* sentinel */ }
};
/* No MODULE_DEVICE_TABLE(of, ...): opt-in only (tegra_gv11b=1), never competes with nvgpu. */

static struct platform_driver nv_rs_platform_driver = {
    .probe = nv_rs_platform_probe,
    .remove = nv_rs_platform_remove,
    .driver = {
        .name = "nvidia_rs_gv11b",
        .of_match_table = nv_rs_platform_of_match,
    },
};

int nv_rs_platform_driver_register(void)
{
    int err;

    if (!tegra_gv11b)
        return 0;
    if (tegra_gv11b_bringup > NV_RS_GV11B_BRINGUP_MAX) {
        pr_err("nvidia_rs: invalid tegra_gv11b_bringup=%u (max %u)\n",
               tegra_gv11b_bringup, NV_RS_GV11B_BRINGUP_MAX);
        return -EINVAL;
    }

    err = platform_driver_register(&nv_rs_platform_driver);
    if (!err)
        platform_driver_registered = true;
    return err;
}

void nv_rs_platform_driver_unregister(void)
{
    struct nv_rs_retained_inst *e;

    if (platform_driver_registered) {
        platform_driver_unregister(&nv_rs_platform_driver);
        platform_driver_registered = false;
    }
    nv_rs_platform_reclaim_retained_for(NULL, false);
    /*
     * Module exit cannot be refused, and blocks retained earlier hold a module reference, so what is
     * left was retained by this unregister with no confirmed stop: keep each block pinned with its
     * device reference so DMA can never target freed memory, and drop only the bookkeeping.
     */
    mutex_lock(&nv_rs_retained_lock);
    while ((e = nv_rs_retained_head) != NULL) {
        nv_rs_retained_head = e->next;
        dev_warn(e->dev, "nvidia_rs: leaving GV11B BAR2 instance block pinned at unload (DMA stop unconfirmed)\n");
        kfree(e);
    }
    mutex_unlock(&nv_rs_retained_lock);
}
