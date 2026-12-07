// SPDX-License-Identifier: MIT
/* Standalone RM<->UVM symbol bridge module (`nvidia_rs_uvm_bridge.ko`).
 *
 * Exports all 76 `nvUvmInterface*` symbols with exact 580.178.04 C prototypes
 * and Linux CONFIG_MODVERSIONS CRCs, forwarding every call into `nvidia_rs.ko`'s
 * Rust `nv_rs_uvm_iface_*` state machine. */
#include <linux/dma-mapping.h>
#include <linux/io.h>
#include <linux/list.h>
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/overflow.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/types.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>

#include "nv_uvm_abi.h"

/* Imported from nvidia_rs.ko (all 76 Rust UVM interface handlers). */
extern u32 nv_rs_uvm_iface_register_uvm_callbacks(size_t ops_cookie);
extern void nv_rs_uvm_iface_deregister_uvm_ops(void);
extern u32 nv_rs_uvm_iface_register_gpu(const u8 *uuid, void *out_info);
extern void nv_rs_uvm_iface_unregister_gpu(const u8 *uuid);
extern u64 nv_rs_uvm_bridge_gpu_incarnation(const u8 *uuid);
extern bool nv_rs_uvm_bridge_gpu_is_quiesced(const u8 *uuid, u64 incarnation);
extern bool nv_rs_uvm_bridge_gpu_is_quiesced_for_gpu(u32 gpu_id, const u8 *uuid, u64 incarnation);
extern bool nv_rs_uvm_bridge_purge_quiesced_channels(const u8 *uuid, u64 incarnation);
extern bool nv_rs_uvm_bridge_purge_quiesced_channels_for_gpu(u32 gpu_id, const u8 *uuid,
							     u64 incarnation);
extern bool nv_rs_uvm_bridge_channel_is_retained(u64 channel);
extern bool nv_rs_uvm_bridge_channel_is_live(u64 channel, u64 tsg);
extern void nv_rs_uvm_freeze_check_lock(void);
extern void nv_rs_uvm_freeze_check_unlock(void);
extern bool nv_rs_uvm_backing_is_frozen_held(const u8 *uuid, u64 incarnation);
extern bool nv_rs_uvm_backing_is_frozen(const u8 *uuid, u64 incarnation);
extern void nv_rs_uvm_bridge_register_quiesce_cb(bool (*cb)(u32 gpu_id, const u8 *uuid,
							    u64 incarnation));
extern void nv_rs_uvm_bridge_register_remove_cb(void (*cb)(const u8 *uuid, u64 incarnation));
extern void nv_rs_uvm_bridge_register_freeze_cb(void (*cb)(const u8 *uuid, u64 incarnation));
extern u64 nv_rs_uvm_bridge_pop_reclaimed_vas(void);
extern u64 nv_rs_uvm_bridge_pop_unconfirmed_vas(void);
extern bool nv_rs_uvm_bridge_vas_gpu_identity(u64 va_space, u8 *uuid_out, u64 *incarnation_out);
extern bool nv_rs_uvm_bridge_tsg_gpu_identity(u64 tsg, u8 *uuid_out, u64 *incarnation_out);
extern void *nv_rs_uvm_retain_alloc(void);
extern void nv_rs_uvm_retain_free(void *handle);
extern void nv_rs_uvm_retain_commit(void *handle, const u8 *uuid, u64 incarnation, void *cpu_ptr,
				    size_t alloc_size, bool pages_exact);
extern void nv_rs_uvm_retain_commit_frozen(void *handle, const u8 *uuid, u64 incarnation,
					   void *cpu_ptr, size_t alloc_size, bool pages_exact);
extern u32 nv_rs_uvm_iface_session_create(u64 *session_out, void *platform_out);
extern u32 nv_rs_uvm_iface_session_destroy(u64 session);
extern u32 nv_rs_uvm_iface_device_create(u64 session, const u8 *uuid, u64 *device_out);
extern u32 nv_rs_uvm_iface_device_destroy(u64 device);
extern u32 nv_rs_uvm_iface_get_gpu_info(const u8 *uuid, const void *client_info, void *out_info);
extern u32 nv_rs_uvm_iface_get_fb_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_get_ecc_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_get_nvlink_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_query_caps(u64 device, void *out_caps);
extern u32 nv_rs_uvm_iface_query_copy_engines_caps(u64 device, void *out_caps);
extern u32 nv_rs_uvm_iface_memory_alloc_fb(u64 va_space, u64 length, u64 *gpu_va_out, void *alloc_info);
extern u32 nv_rs_uvm_iface_memory_alloc_sys(u64 va_space, u64 length, const u64 *page_phys_list, u64 page_count, u64 *gpu_va_out, void *alloc_info);
extern u32 nv_rs_uvm_iface_memory_free(u64 va_space, u64 gpu_va);
extern u32 nv_rs_uvm_iface_service_device_interrupts_rm(u64 device);
extern u32 nv_rs_uvm_iface_own_page_fault_intr(u64 device, bool own);
extern u32 nv_rs_uvm_iface_address_space_create(u64 device, u64 va_base, u64 va_size, bool enable_ats, u64 *va_space_out, void *info_out);
extern u32 nv_rs_uvm_iface_address_space_destroy(u64 va_space);
extern u32 nv_rs_uvm_iface_set_page_directory(u64 va_space, u64 phys_address, u32 num_entries, bool vidmem_aperture, u32 pasid, u64 *dma_addr_out);
extern u32 nv_rs_uvm_iface_unset_page_directory(u64 va_space);
extern u32 nv_rs_uvm_iface_p2p_object_create(u64 dev1, u64 dev2, u32 *p2p_handle_out);
extern u32 nv_rs_uvm_iface_p2p_object_destroy(u64 session, u32 p2p_handle);
extern u32 nv_rs_uvm_iface_tsg_allocate(u64 va_space, const void *params, u64 *tsg_out);
extern u32 nv_rs_uvm_iface_tsg_destroy(u64 tsg);
extern u32 nv_rs_uvm_iface_channel_allocate(u64 tsg, const void *params, u64 userd_phys, u64 gpfifo_phys, u64 gpfifo_bytes, u64 *channel_out, u32 *hw_runlist_out, u32 *hw_chid_out, u64 *bar0_vaddr_out, u32 *host_class_out);
extern u32 nv_rs_uvm_iface_channel_destroy(u64 channel);
extern u32 nv_rs_uvm_iface_paging_channel_allocate(u64 device, const void *params, u64 *channel_out);
extern u32 nv_rs_uvm_iface_paging_channel_destroy(u64 channel);
extern u32 nv_rs_uvm_iface_toggle_prefetch_faults(u64 device, bool enable);
extern void nv_rs_uvm_iface_report_fatal_error(u32 error);
extern u32 nv_rs_uvm_iface_init_access_cntr_info(u64 device, void *out_info);
extern u32 nv_rs_uvm_iface_destroy_access_cntr_info(u64 device, u32 handle);
extern u32 nv_rs_uvm_iface_enable_access_cntr(u64 device, u32 handle, const void *config);
extern u32 nv_rs_uvm_iface_disable_access_cntr(u64 device, u32 handle);
extern u32 nv_rs_uvm_iface_flush_replayable_fault_buffer(u64 device);
extern u32 nv_rs_uvm_iface_has_pending_non_replayable_faults(u64 device, bool *out_pending);
extern u32 nv_rs_uvm_iface_dup_address_space(u64 device, u32 user_client, u32 user_va_space, u64 *va_space_out, void *info_out);
extern u32 nv_rs_uvm_iface_dup_allocation(u64 src_va_space, u64 src_address, u64 dst_va_space, u64 dst_va_alignment, u64 *dst_address_out);
extern u32 nv_rs_uvm_iface_dup_memory(u64 device, u32 user_client, u32 user_memory, u32 *duped_handle_out, u32 *kind_out, u8 *sysmem_out, u8 *dev_desc_out, u8 *contig_out, u64 *page_size_out, u64 *phys_addr_out, u64 *size_out, u8 *uuid_out);
extern u32 nv_rs_uvm_iface_free_duped_handle(u64 device, u32 duped_handle);
extern u32 nv_rs_uvm_iface_memory_cpu_map(u64 va_space, u64 gpu_va, u64 length, u64 *cpu_ptr_out);
extern u32 nv_rs_uvm_iface_memory_cpu_unmap(u64 va_space, u64 cpu_ptr);
extern u32 nv_rs_uvm_iface_retain_channel(u64 va_space, u32 user_client, u32 user_channel, u64 *retained_out, u64 *inst_base_out, u32 *runlist_out, u32 *chid_out, u32 *tsg_id_out, u32 *engine_type_out, u64 *ctx_vram_out, u64 *ctx_size_out, u8 *uuid_out);
extern u32 nv_rs_uvm_iface_bind_channel_resources(u64 retained_channel, const u32 *resource_ids, const u64 *resource_vas, u32 count);
extern u32 nv_rs_uvm_iface_stop_channel(u64 retained_channel, bool immediate);
extern u32 nv_rs_uvm_iface_release_channel(u64 retained_channel);
extern u32 nv_rs_uvm_iface_paging_channels_map(u64 src_va_space, u64 src_address, u64 device, u64 *dst_address_out);
extern u32 nv_rs_uvm_iface_paging_channels_unmap(u64 src_va_space, u64 device);
extern u32 nv_rs_uvm_iface_paging_channel_push_stream(u64 channel, const u8 *method_stream, size_t method_stream_size);
extern u32 nv_rs_uvm_iface_report_non_replayable_fault(u64 device);
extern u32 nv_rs_uvm_iface_get_non_replayable_faults(u64 device, u32 *count_out);
extern u32 nv_rs_uvm_iface_get_pma_object(u64 device, u64 *pma_out);
extern u32 nv_rs_uvm_iface_pma_register_eviction_callbacks(size_t cookie);
extern void nv_rs_uvm_iface_pma_unregister_eviction_callbacks(void);
extern u32 nv_rs_uvm_iface_init_fault_info(u64 device, u32 *replayable_sz_out, u32 *non_replayable_sz_out, u64 *bar0_vaddr_out, u64 *ring_cpu_out, u32 *handle_out);
extern u32 nv_rs_uvm_iface_destroy_fault_info(u64 device);
extern u32 nv_rs_uvm_iface_get_external_alloc_ptes(u64 va_space, u32 duped_handle, u64 offset, u64 size, u32 caching_type, u32 mapping_type, u32 format_type, u64 mapping_page_size, u64 *pte_buf, u64 pte_buf_bytes, u64 *num_written_out, u64 *num_remaining_out);
extern u32 nv_rs_uvm_iface_get_external_alloc_phys_addrs(u64 va_space, u32 duped_handle, u64 offset, u64 size, u64 mapping_page_size, u64 *phys_buf, u64 phys_buf_bytes, u64 *num_written_out, u64 *num_remaining_out);
extern u32 nv_rs_uvm_iface_get_channel_resource_ptes(u64 va_space, u64 resource_descriptor, u64 offset, u64 size, u64 mapping_page_size, u64 *pte_buf, u64 pte_buf_bytes, u64 *num_written_out, u64 *num_remaining_out);
extern u32 nv_rs_uvm_iface_pma_alloc_pages(u64 pma, u64 page_size, u64 *out_pages, size_t page_count);
extern u32 nv_rs_uvm_iface_pma_pin_pages(u64 pma, const u64 *pages_ptr, size_t page_count, u64 page_size);
extern u32 nv_rs_uvm_iface_pma_free_pages(u64 pma, const u64 *pages_ptr, size_t page_count, u64 page_size);
extern u32 nv_rs_uvm_iface_csl_init_context(u64 channel, u64 *csl_ctx_out);
extern u32 nv_rs_uvm_iface_deinit_csl_context(u64 csl_ctx);
extern u32 nv_rs_uvm_iface_csl_rotate_key(const u64 *ctx_handles, size_t count);
extern u32 nv_rs_uvm_iface_csl_rotate_iv(u64 csl_ctx);
extern u32 nv_rs_uvm_iface_csl_increment_iv(u64 csl_ctx, u64 increment, u64 *new_iv_out);
extern u32 nv_rs_uvm_iface_csl_query_message_pool(u64 csl_ctx, u64 *remaining_out);
extern u32 nv_rs_uvm_iface_csl_log_encryption(u64 csl_ctx, u32 buffer_size);
extern u32 nv_rs_uvm_iface_csl_encrypt(u64 csl_ctx, const u8 *input, u8 *output, size_t len);
extern u32 nv_rs_uvm_iface_csl_decrypt(u64 csl_ctx, const u8 *input, u8 *output, size_t len);
extern u32 nv_rs_uvm_iface_get_p2p_caps(u64 dev_a, u64 dev_b, void *out_caps);
extern u32 nv_rs_uvm_iface_csl_sign(u64 csl_ctx, const u8 *input, size_t len, u8 *auth_tag_out);
/* R620 nvUvmInterface* extensions (5 new symbols). */
extern u32 nv_rs_uvm_iface_access_bits_buf_alloc(u64 device, u64 *handle_out,
						 u8 *dirty_out, u32 *granularity_out,
						 u64 *enabled_mask_out);
extern u32 nv_rs_uvm_iface_access_bits_buf_free(u64 device, u64 handle);
extern u32 nv_rs_uvm_iface_access_bits_buf_dump(u64 device, u64 handle, u32 mode,
						u64 *current_bits_out, u32 *count_out);
extern u32 nv_rs_uvm_iface_register_uvm_events(size_t cookie);
extern void nv_rs_uvm_iface_deregister_uvm_events(void);

static UvmPmaStatistics g_pma_stats;
static bool debug_trace;
module_param(debug_trace, bool, 0644);
#define UVM_TRACE(fmt, ...) do { if (debug_trace) pr_info("uvm_bridge: " fmt "\n", ##__VA_ARGS__); } while (0)

#define MAX_BRIDGE_GPUS             32
#define NV_RS_BRIDGE_MAX_DEVS       64
#define NV_RS_BRIDGE_MAX_VAS        64
#define NV_RS_BRIDGE_MAX_TSGS       128
#define NV_RS_BRIDGE_MAX_MEM_ALLOCS 1024
#define NV_RS_BRIDGE_MAX_CHANNELS   256

struct nv_rs_bridge_gpu {
	bool registered;
	bool bar0_removed;
	bool retired;
	u32 refcount;
	u64 gen;
	u64 gpu_incarnation;
	NvProcessorUuid uuid;
	u64 bar0_vaddr;
	u32 last_pi0[16];
};

struct nv_rs_bridge_handle_gpu {
	bool used;
	u64 handle;
	u64 parent_handle;
	int gpu_idx;
	u64 gpu_gen;
	u64 gpu_incarnation;
	NvProcessorUuid gpu_uuid;
	bool has_uuid;
};

struct nv_rs_bridge_mem {
	bool used;
	bool reserved;
	bool freeing;
	bool quarantined;
	bool permanently_frozen;
	bool pci_retired;
	bool vas_drained;
	bool vas_quarantined;
	bool pages_exact;
	u64 gen;
	int gpu_idx;
	u64 gpu_gen;
	u64 gpu_incarnation;
	NvProcessorUuid gpu_uuid;
	bool has_uuid;
	u64 va_space;
	u64 gpu_va;
	void *cpu_ptr;
	size_t alloc_size;
	void *retain_rec;
};

struct nv_rs_bridge_chan {
	bool used;
	bool reserved;
	bool quarantined;
	bool permanently_frozen;
	bool pci_retired;
	bool publishing;
	bool destroy_pending;
	bool destroy_force_quarantine;
	int gpu_idx;
	u64 gpu_gen;
	u64 gpu_incarnation;
	NvProcessorUuid gpu_uuid;
	bool has_uuid;
	u64 va_space;
	u64 tsg_handle;
	u64 handle;
	u32 work_submit;
	NvNotification error_notifier;
	void *userd_cpu;
	size_t userd_size;
	void *userd_retain;
	void *gpfifo_cpu;
	size_t gpfifo_size;
	void *gpfifo_retain;
};

#define NV_RS_BRIDGE_STATIC_QUARANTINE 64

struct nv_rs_bridge_quarantine {
	struct list_head node;
	bool from_static_pool;
	bool used;
	bool reserved;
	bool permanently_frozen;
	int gpu_idx;
	u64 gpu_gen;
	u64 gpu_incarnation;
	NvProcessorUuid gpu_uuid;
	bool has_uuid;
	u64 va_space;
	void *cpu_ptr;
	size_t alloc_size;
	bool pages_exact;
	void *retain_rec;
};

static DEFINE_MUTEX(g_bridge_lock);
static u64 g_bridge_gpu_gen;
static u64 g_bridge_mem_gen;
static struct nv_rs_bridge_gpu g_bridge_gpus[MAX_BRIDGE_GPUS];
static struct nv_rs_bridge_handle_gpu g_bridge_devs[NV_RS_BRIDGE_MAX_DEVS];
static struct nv_rs_bridge_handle_gpu g_bridge_vas[NV_RS_BRIDGE_MAX_VAS];
static struct nv_rs_bridge_handle_gpu g_bridge_tsgs[NV_RS_BRIDGE_MAX_TSGS];
static struct nv_rs_bridge_mem g_bridge_mems[NV_RS_BRIDGE_MAX_MEM_ALLOCS];
static struct nv_rs_bridge_chan g_bridge_chans[NV_RS_BRIDGE_MAX_CHANNELS];
static struct nv_rs_bridge_quarantine g_bridge_quarantine_pool[NV_RS_BRIDGE_STATIC_QUARANTINE];
static LIST_HEAD(g_bridge_quarantine);

static atomic_t g_pbdma_poll_active = ATOMIC_INIT(0);
static struct UvmOpsUvmEvents g_uvm_ops;
static atomic_t g_uvm_ops_valid = ATOMIC_INIT(0);

static void bridge_pbdma_poll_fn(struct work_struct *w);
static DECLARE_DELAYED_WORK(g_pbdma_work, bridge_pbdma_poll_fn);

static int bridge_gpu_find_locked(const NvProcessorUuid *uuid)
{
	int i;

	for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
		if (g_bridge_gpus[i].registered &&
		    memcmp(g_bridge_gpus[i].uuid.uuid, uuid->uuid, sizeof(uuid->uuid)) == 0)
			return i;
	}
	return -1;
}

static bool bridge_handle_map_set(struct nv_rs_bridge_handle_gpu *tbl, int cap, u64 handle,
				  u64 parent_handle, int gpu_idx, u64 gpu_gen,
				  const NvProcessorUuid *uuid, u64 gpu_incarnation)
{
	int i;

	if (gpu_idx < 0 || gpu_idx >= MAX_BRIDGE_GPUS || gpu_gen == 0)
		return false;
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			tbl[i].parent_handle = parent_handle;
			tbl[i].gpu_idx = gpu_idx;
			tbl[i].gpu_gen = gpu_gen;
			tbl[i].gpu_incarnation = gpu_incarnation;
			if (uuid) {
				tbl[i].gpu_uuid = *uuid;
				tbl[i].has_uuid = true;
			} else {
				memset(&tbl[i].gpu_uuid, 0, sizeof(tbl[i].gpu_uuid));
				tbl[i].has_uuid = false;
			}
			mutex_unlock(&g_bridge_lock);
			return true;
		}
	}
	for (i = 0; i < cap; i++) {
		if (!tbl[i].used) {
			tbl[i].used = true;
			tbl[i].handle = handle;
			tbl[i].parent_handle = parent_handle;
			tbl[i].gpu_idx = gpu_idx;
			tbl[i].gpu_gen = gpu_gen;
			tbl[i].gpu_incarnation = gpu_incarnation;
			if (uuid) {
				tbl[i].gpu_uuid = *uuid;
				tbl[i].has_uuid = true;
			} else {
				memset(&tbl[i].gpu_uuid, 0, sizeof(tbl[i].gpu_uuid));
				tbl[i].has_uuid = false;
			}
			mutex_unlock(&g_bridge_lock);
			return true;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return false;
}

static int bridge_handle_map_get_full(const struct nv_rs_bridge_handle_gpu *tbl, int cap, u64 handle,
				      u64 *gpu_gen_out, NvProcessorUuid *uuid_out,
				      bool *has_uuid_out, u64 *gpu_incarnation_out)
{
	int i, idx = -1;
	u64 gen = 0;
	u64 inc = 0;
	NvProcessorUuid uuid;
	bool has_uuid = false;

	memset(&uuid, 0, sizeof(uuid));
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			idx = tbl[i].gpu_idx;
			gen = tbl[i].gpu_gen;
			inc = tbl[i].gpu_incarnation;
			uuid = tbl[i].gpu_uuid;
			has_uuid = tbl[i].has_uuid;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	if (gpu_gen_out)
		*gpu_gen_out = gen;
	if (uuid_out)
		*uuid_out = uuid;
	if (has_uuid_out)
		*has_uuid_out = has_uuid;
	if (gpu_incarnation_out)
		*gpu_incarnation_out = inc;
	return idx;
}

static bool bridge_handle_map_find_parent_locked(const struct nv_rs_bridge_handle_gpu *tbl, int cap,
						 u64 handle, u64 *parent_out)
{
	int i;

	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			if (parent_out)
				*parent_out = tbl[i].parent_handle;
			return true;
		}
	}
	return false;
}

static void bridge_handle_map_del(struct nv_rs_bridge_handle_gpu *tbl, int cap, u64 handle)
{
	int i;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < cap; i++) {
		if (tbl[i].used && tbl[i].handle == handle) {
			tbl[i].used = false;
			tbl[i].handle = 0;
			tbl[i].parent_handle = 0;
			tbl[i].gpu_idx = -1;
			tbl[i].gpu_gen = 0;
			tbl[i].gpu_incarnation = 0;
			memset(&tbl[i].gpu_uuid, 0, sizeof(tbl[i].gpu_uuid));
			tbl[i].has_uuid = false;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
}

static void bridge_handle_map_del_vas_cascade(u64 vas)
{
	int i;

	if (!vas)
		return;
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_VAS; i++) {
		if (g_bridge_vas[i].used && g_bridge_vas[i].handle == vas) {
			memset(&g_bridge_vas[i], 0, sizeof(g_bridge_vas[i]));
			g_bridge_vas[i].gpu_idx = -1;
		}
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_TSGS; i++) {
		if (g_bridge_tsgs[i].used && g_bridge_tsgs[i].parent_handle == vas) {
			memset(&g_bridge_tsgs[i], 0, sizeof(g_bridge_tsgs[i]));
			g_bridge_tsgs[i].gpu_idx = -1;
		}
	}
	mutex_unlock(&g_bridge_lock);
}

static void bridge_handle_map_del_device_cascade(u64 device)
{
	int i, j;

	if (!device)
		return;
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_DEVS; i++) {
		if (g_bridge_devs[i].used && g_bridge_devs[i].handle == device) {
			memset(&g_bridge_devs[i], 0, sizeof(g_bridge_devs[i]));
			g_bridge_devs[i].gpu_idx = -1;
		}
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_VAS; i++) {
		if (g_bridge_vas[i].used && g_bridge_vas[i].parent_handle == device) {
			u64 vas = g_bridge_vas[i].handle;

			for (j = 0; j < NV_RS_BRIDGE_MAX_TSGS; j++) {
				if (g_bridge_tsgs[j].used && g_bridge_tsgs[j].parent_handle == vas) {
					memset(&g_bridge_tsgs[j], 0, sizeof(g_bridge_tsgs[j]));
					g_bridge_tsgs[j].gpu_idx = -1;
				}
			}
			memset(&g_bridge_vas[i], 0, sizeof(g_bridge_vas[i]));
			g_bridge_vas[i].gpu_idx = -1;
		}
	}
	mutex_unlock(&g_bridge_lock);
}

static void bridge_handle_map_del_session_cascade(u64 session)
{
	int i, j, k;

	if (!session)
		return;
	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_DEVS; i++) {
		if (g_bridge_devs[i].used && g_bridge_devs[i].parent_handle == session) {
			u64 dev = g_bridge_devs[i].handle;

			for (j = 0; j < NV_RS_BRIDGE_MAX_VAS; j++) {
				if (g_bridge_vas[j].used && g_bridge_vas[j].parent_handle == dev) {
					u64 vas = g_bridge_vas[j].handle;

					for (k = 0; k < NV_RS_BRIDGE_MAX_TSGS; k++) {
						if (g_bridge_tsgs[k].used &&
						    g_bridge_tsgs[k].parent_handle == vas) {
							memset(&g_bridge_tsgs[k], 0,
							       sizeof(g_bridge_tsgs[k]));
							g_bridge_tsgs[k].gpu_idx = -1;
						}
					}
					memset(&g_bridge_vas[j], 0, sizeof(g_bridge_vas[j]));
					g_bridge_vas[j].gpu_idx = -1;
				}
			}
			memset(&g_bridge_devs[i], 0, sizeof(g_bridge_devs[i]));
			g_bridge_devs[i].gpu_idx = -1;
		}
	}
	mutex_unlock(&g_bridge_lock);
}

static void bridge_gpu_set_bar0_locked(int gpu_idx, u64 gpu_gen, u64 gpu_inc, u64 bar0_vaddr)
{
	if (bar0_vaddr == 0 || gpu_idx < 0 || gpu_idx >= MAX_BRIDGE_GPUS || gpu_gen == 0)
		return;
	if (g_bridge_gpus[gpu_idx].registered &&
	    !g_bridge_gpus[gpu_idx].bar0_removed &&
	    !g_bridge_gpus[gpu_idx].retired &&
	    g_bridge_gpus[gpu_idx].gen == gpu_gen &&
	    (g_bridge_gpus[gpu_idx].gpu_incarnation == 0 ||
	     (gpu_inc != 0 && g_bridge_gpus[gpu_idx].gpu_incarnation == gpu_inc))) {
		g_bridge_gpus[gpu_idx].bar0_vaddr = bar0_vaddr;
		atomic_set(&g_pbdma_poll_active, 1);
		schedule_delayed_work(&g_pbdma_work, 1);
	}
}

static void bridge_gpu_set_bar0(int gpu_idx, u64 gpu_gen, u64 gpu_inc, u64 bar0_vaddr)
{
	if (bar0_vaddr == 0 || gpu_idx < 0 || gpu_idx >= MAX_BRIDGE_GPUS || gpu_gen == 0)
		return;
	mutex_lock(&g_bridge_lock);
	bridge_gpu_set_bar0_locked(gpu_idx, gpu_gen, gpu_inc, bar0_vaddr);
	mutex_unlock(&g_bridge_lock);
}

/* Coordinates BAR0 poller stop/flush with concurrent BAR0 publications as a single
 * stop/start protocol. `g_bridge_lock` is released across `cancel_delayed_work_sync`
 * and `flush_delayed_work` (since `bridge_pbdma_poll_fn` acquires `g_bridge_lock`),
 * and surviving published BAR0 mappings are rechecked under `g_bridge_lock` afterward
 * so a concurrent publication can never be left unpolled. */
static void bridge_pbdma_drain_and_sync(bool allow_stop)
{
	int i;
	bool any_active = false;
	bool stop_worker = false;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
		if (g_bridge_gpus[i].registered && g_bridge_gpus[i].bar0_vaddr != 0) {
			any_active = true;
			break;
		}
	}
	if (!any_active && allow_stop) {
		atomic_set(&g_pbdma_poll_active, 0);
		stop_worker = true;
	}
	mutex_unlock(&g_bridge_lock);

	if (stop_worker)
		cancel_delayed_work_sync(&g_pbdma_work);
	else
		flush_delayed_work(&g_pbdma_work);

	mutex_lock(&g_bridge_lock);
	any_active = false;
	for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
		if (g_bridge_gpus[i].registered && g_bridge_gpus[i].bar0_vaddr != 0) {
			any_active = true;
			break;
		}
	}
	if (any_active) {
		atomic_set(&g_pbdma_poll_active, 1);
		schedule_delayed_work(&g_pbdma_work, 1);
	}
	mutex_unlock(&g_bridge_lock);
}

/* Dedicated scratch list for the single non-reentrant delayed_work poller so
 * bridge_pbdma_poll_fn stays well within the 1024-byte kernel stack budget. */
static struct {
	NvProcessorUuid uuid;
	u64 bar0;
	int idx;
} g_pbdma_poll_active_gpus[MAX_BRIDGE_GPUS];

static void bridge_pbdma_poll_fn(struct work_struct *w)
{
	int count = 0;
	int k;

	(void)w;
	if (!atomic_read(&g_pbdma_poll_active))
		return;

	mutex_lock(&g_bridge_lock);
	for (k = 0; k < MAX_BRIDGE_GPUS; k++) {
		if (g_bridge_gpus[k].registered && g_bridge_gpus[k].bar0_vaddr != 0) {
			g_pbdma_poll_active_gpus[count].uuid = g_bridge_gpus[k].uuid;
			g_pbdma_poll_active_gpus[count].bar0 = g_bridge_gpus[k].bar0_vaddr;
			g_pbdma_poll_active_gpus[count].idx = k;
			count++;
		}
	}
	mutex_unlock(&g_bridge_lock);

	for (k = 0; k < count; k++) {
		void __iomem *b = (void __iomem *)(uintptr_t)g_pbdma_poll_active_gpus[k].bar0;
		u32 pbdma_id = readl(b + 0x25a0);
		u32 i;

		if (pbdma_id == U32_MAX)
			continue;
		if (pbdma_id) {
			for (i = 0; i < 16; i++) {
				if (pbdma_id & (1u << i)) {
					u32 pi0 = readl(b + 0x40108 + i * 0x2000);
					if (pi0 == U32_MAX)
						continue;
					if (pi0 & 0x00800000u) {
						/* Acknowledge PBDMA SW_METHOD (e.g. GP100_UVM_SW 0xc076
						 * SET_OBJECT on subchannel 5) by clearing METHOD0.VALID
						 * and W1Cing NV_PPBDMA_INTR_0_DEVICE (bit 23). */
						u32 pm0 = readl(b + 0x400c0 + i * 0x2000);
						if (pm0 != U32_MAX) {
							writel(pm0 & ~0x80000000u, b + 0x400c0 + i * 0x2000);
							writel(0x00800000u, b + 0x40108 + i * 0x2000);
						}
					} else if (pi0 && debug_trace) {
						if (pi0 != READ_ONCE(g_bridge_gpus[g_pbdma_poll_active_gpus[k].idx].last_pi0[i])) {
							WRITE_ONCE(g_bridge_gpus[g_pbdma_poll_active_gpus[k].idx].last_pi0[i], pi0);
							pr_info("uvm_bridge: GPU[%d] PBDMA[%u] intr0=0x%x fifo_intr=0x%x m0=0x%x d0=0x%x\n",
								g_pbdma_poll_active_gpus[k].idx, i, pi0, readl(b + 0x2100),
								readl(b + 0x400c0 + i * 0x2000),
								readl(b + 0x400c4 + i * 0x2000));
						}
					}
				}
			}
		}
		/* Dispatch GV100 replayable MMU page fault notifications to stock nvidia-uvm.ko's
		 * registered isrTopHalf callback whenever fault buffer GET != PUT or the replayable
		 * fault interrupt bit (0x08000000 in 0x100a20) is asserted. */
		if (atomic_read(&g_uvm_ops_valid)) {
			smp_rmb();
			if (g_uvm_ops.isrTopHalf) {
				u32 fget = readl(b + 0x100e40);
				u32 fput = readl(b + 0x100e44);
				u32 pmc_mmu = readl(b + 0x100a20);
				if (fget != U32_MAX && fput != U32_MAX && pmc_mmu != U32_MAX &&
				    (fget != fput || (pmc_mmu & 0x08000000u))) {
					g_uvm_ops.isrTopHalf(&g_pbdma_poll_active_gpus[k].uuid);
				}
			}
		}
	}
	mutex_lock(&g_bridge_lock);
	if (atomic_read(&g_pbdma_poll_active)) {
		bool still_active = false;

		for (k = 0; k < MAX_BRIDGE_GPUS; k++) {
			if (g_bridge_gpus[k].registered && g_bridge_gpus[k].bar0_vaddr != 0) {
				still_active = true;
				break;
			}
		}
		if (still_active)
			schedule_delayed_work(&g_pbdma_work, 1);
		else
			atomic_set(&g_pbdma_poll_active, 0);
	}
	mutex_unlock(&g_bridge_lock);
}

static struct nv_rs_bridge_quarantine *bridge_quarantine_reserve(void)
{
	struct nv_rs_bridge_quarantine *q = NULL;
	int i;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_STATIC_QUARANTINE; i++) {
		if (!g_bridge_quarantine_pool[i].used && !g_bridge_quarantine_pool[i].reserved) {
			q = &g_bridge_quarantine_pool[i];
			q->from_static_pool = true;
			q->reserved = true;
			q->used = false;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	if (q)
		return q;
	q = kzalloc(sizeof(*q), GFP_KERNEL);
	if (!q)
		return NULL;
	q->from_static_pool = false;
	q->reserved = true;
	q->used = false;
	return q;
}

static void bridge_quarantine_release_reserved(struct nv_rs_bridge_quarantine *q)
{
	if (!q)
		return;
	if (q->from_static_pool) {
		mutex_lock(&g_bridge_lock);
		q->reserved = false;
		q->used = false;
		mutex_unlock(&g_bridge_lock);
	} else {
		kfree(q);
	}
}

static bool bridge_incarnation_matches_freeze(u64 entry_inc, u64 freeze_inc)
{
	return freeze_inc == 0 || entry_inc == 0 || entry_inc <= freeze_inc;
}

static bool bridge_entry_is_frozen_locked(bool permanently_frozen, bool has_uuid,
					  const NvProcessorUuid *uuid, u64 gpu_inc)
{
	if (permanently_frozen)
		return true;
	return has_uuid && uuid && nv_rs_uvm_backing_is_frozen(uuid->uuid, gpu_inc);
}

/* Variant for callers already holding `nv_rs_uvm_freeze_check_lock()` (strictly inside
 * `g_bridge_lock`), making freeze check + ownership transfer atomic with freeze cutoff
 * publication under `nv_rs_retained_uvm_lock`. */
static bool bridge_entry_is_frozen_held(bool permanently_frozen, bool has_uuid,
					const NvProcessorUuid *uuid, u64 gpu_inc)
{
	if (permanently_frozen)
		return true;
	return has_uuid && uuid && nv_rs_uvm_backing_is_frozen_held(uuid->uuid, gpu_inc);
}

static bool bridge_gpu_is_retired_locked(int gpu_idx, u64 gpu_gen, u64 gpu_inc)
{
	if (gpu_idx < 0 || gpu_idx >= MAX_BRIDGE_GPUS || gpu_gen == 0)
		return false;
	if (!g_bridge_gpus[gpu_idx].registered || g_bridge_gpus[gpu_idx].gen != gpu_gen)
		return false;
	if (gpu_inc != 0 && g_bridge_gpus[gpu_idx].gpu_incarnation != 0 &&
	    gpu_inc < g_bridge_gpus[gpu_idx].gpu_incarnation)
		return true;
	if (!g_bridge_gpus[gpu_idx].retired)
		return false;
	return gpu_inc == 0 || g_bridge_gpus[gpu_idx].gpu_incarnation == 0 ||
	       gpu_inc <= g_bridge_gpus[gpu_idx].gpu_incarnation;
}

static void bridge_quarantine_commit_locked(struct nv_rs_bridge_quarantine *q, int gpu_idx,
					    u64 gpu_gen, const NvProcessorUuid *uuid, u64 gpu_inc,
					    u64 va_space, void *cpu_ptr, size_t alloc_size,
					    bool pages_exact, bool permanently_frozen,
					    void *retain_rec)
{
	q->reserved = false;
	q->used = true;
	q->permanently_frozen = permanently_frozen;
	q->gpu_idx = gpu_idx;
	q->gpu_gen = gpu_gen;
	q->gpu_incarnation = gpu_inc;
	if (uuid) {
		q->gpu_uuid = *uuid;
		q->has_uuid = true;
	} else {
		memset(&q->gpu_uuid, 0, sizeof(q->gpu_uuid));
		q->has_uuid = false;
	}
	q->va_space = va_space;
	q->cpu_ptr = cpu_ptr;
	q->alloc_size = alloc_size;
	q->pages_exact = pages_exact;
	q->retain_rec = retain_rec;
	list_add_tail(&q->node, &g_bridge_quarantine);
}

static void bridge_quarantine_commit(struct nv_rs_bridge_quarantine *q, int gpu_idx, u64 gpu_gen,
				     const NvProcessorUuid *uuid, u64 gpu_inc, u64 va_space,
				     void *cpu_ptr, size_t alloc_size, bool pages_exact,
				     bool permanently_frozen, void *retain_rec)
{
	bool frozen;

	if (!cpu_ptr) {
		nv_rs_uvm_retain_free(retain_rec);
		bridge_quarantine_release_reserved(q);
		return;
	}
	if (!q) {
		frozen = bridge_entry_is_frozen_locked(permanently_frozen, uuid != NULL, uuid,
						       gpu_inc);
		if (frozen)
			nv_rs_uvm_retain_commit_frozen(retain_rec, uuid ? uuid->uuid : NULL,
						       gpu_inc, cpu_ptr, alloc_size, pages_exact);
		else
			nv_rs_uvm_retain_commit(retain_rec, uuid ? uuid->uuid : NULL, gpu_inc,
						cpu_ptr, alloc_size, pages_exact);
		return;
	}
	mutex_lock(&g_bridge_lock);
	nv_rs_uvm_freeze_check_lock();
	frozen = bridge_entry_is_frozen_held(permanently_frozen, uuid != NULL, uuid, gpu_inc);
	if (!frozen && uuid && nv_rs_uvm_bridge_gpu_is_quiesced(uuid->uuid, gpu_inc)) {
		if (q->from_static_pool) {
			q->reserved = false;
			q->used = false;
		}
		nv_rs_uvm_freeze_check_unlock();
		mutex_unlock(&g_bridge_lock);
		nv_rs_uvm_retain_free(retain_rec);
		if (pages_exact)
			free_pages_exact(cpu_ptr, alloc_size);
		else
			kvfree(cpu_ptr);
		if (!q->from_static_pool)
			kfree(q);
		return;
	}
	bridge_quarantine_commit_locked(q, gpu_idx, gpu_gen, uuid, gpu_inc, va_space, cpu_ptr,
					alloc_size, pages_exact, frozen, retain_rec);
	nv_rs_uvm_freeze_check_unlock();
	mutex_unlock(&g_bridge_lock);
}

static int bridge_mem_reserve(u64 va_space, int gpu_idx, u64 gpu_gen, const NvProcessorUuid *uuid,
			      u64 gpu_inc)
{
	int i;

	mutex_lock(&g_bridge_lock);
	if (bridge_gpu_is_retired_locked(gpu_idx, gpu_gen, gpu_inc)) {
		mutex_unlock(&g_bridge_lock);
		return -ENODEV;
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (!g_bridge_mems[i].used) {
			memset(&g_bridge_mems[i], 0, sizeof(g_bridge_mems[i]));
			g_bridge_mems[i].used = true;
			g_bridge_mems[i].reserved = true;
			g_bridge_mems[i].va_space = va_space;
			g_bridge_mems[i].gpu_idx = gpu_idx;
			g_bridge_mems[i].gpu_gen = gpu_gen;
			g_bridge_mems[i].gpu_incarnation = gpu_inc;
			if (uuid) {
				g_bridge_mems[i].gpu_uuid = *uuid;
				g_bridge_mems[i].has_uuid = true;
			}
			g_bridge_mems[i].permanently_frozen = bridge_entry_is_frozen_locked(
				false, uuid != NULL, uuid, gpu_inc);
			mutex_unlock(&g_bridge_lock);
			return i;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return -ENOMEM;
}

static void bridge_mem_release_reserved(int slot)
{
	if (slot < 0 || slot >= NV_RS_BRIDGE_MAX_MEM_ALLOCS)
		return;
	mutex_lock(&g_bridge_lock);
	if (g_bridge_mems[slot].used && g_bridge_mems[slot].reserved) {
		memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
		g_bridge_mems[slot].gpu_idx = -1;
	}
	mutex_unlock(&g_bridge_lock);
}

static bool bridge_mem_commit(int slot, u64 va_space, u64 gpu_va, int gpu_idx, u64 gpu_gen,
			      const NvProcessorUuid *uuid, u64 gpu_inc, void *cpu_ptr,
			      size_t alloc_size, bool pages_exact, void *retain_rec)
{
	bool free_now = false;
	bool committed = false;

	if (slot < 0 || slot >= NV_RS_BRIDGE_MAX_MEM_ALLOCS) {
		nv_rs_uvm_retain_free(retain_rec);
		if (cpu_ptr) {
			if (pages_exact)
				free_pages_exact(cpu_ptr, alloc_size);
			else
				kvfree(cpu_ptr);
		}
		return false;
	}
	mutex_lock(&g_bridge_lock);
	nv_rs_uvm_freeze_check_lock();
	{
		bool frozen = bridge_entry_is_frozen_held(g_bridge_mems[slot].permanently_frozen,
							  uuid != NULL, uuid, gpu_inc);
		/* Track PCI attachment retirement separately from backing freeze so a
		 * retirement winning before commit retains backing and exposes no GPU VA,
		 * while a still-live attachment is never rejected merely due to a freeze flag. */
		bool retired = g_bridge_mems[slot].pci_retired ||
			       bridge_gpu_is_retired_locked(gpu_idx, gpu_gen, gpu_inc);

		if (g_bridge_mems[slot].vas_drained && !frozen && !retired) {
			/* VA space teardown already reclaimed & confirmed invalidation while this
			 * allocation was in flight: release backing immediately instead of
			 * publishing an orphan record after teardown. */
			memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
			g_bridge_mems[slot].gpu_idx = -1;
			free_now = true;
		} else if (retired || g_bridge_mems[slot].vas_drained ||
			   g_bridge_mems[slot].vas_quarantined) {
			if (!cpu_ptr ||
			    (!frozen && uuid &&
			     nv_rs_uvm_bridge_gpu_is_quiesced(uuid->uuid, gpu_inc))) {
				memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
				g_bridge_mems[slot].gpu_idx = -1;
				free_now = true;
			} else {
				g_bridge_mems[slot].used = true;
				g_bridge_mems[slot].reserved = false;
				g_bridge_mems[slot].freeing = false;
				g_bridge_mems[slot].quarantined = true;
				g_bridge_mems[slot].permanently_frozen = frozen;
				g_bridge_mems[slot].pci_retired = retired;
				g_bridge_mems[slot].vas_drained = false;
				g_bridge_mems[slot].vas_quarantined = false;
				g_bridge_mems[slot].pages_exact = pages_exact;
				g_bridge_mems[slot].gen = ++g_bridge_mem_gen;
				g_bridge_mems[slot].gpu_idx = gpu_idx;
				g_bridge_mems[slot].gpu_gen = gpu_gen;
				g_bridge_mems[slot].gpu_incarnation = gpu_inc;
				if (uuid) {
					g_bridge_mems[slot].gpu_uuid = *uuid;
					g_bridge_mems[slot].has_uuid = true;
				} else {
					memset(&g_bridge_mems[slot].gpu_uuid, 0,
					       sizeof(g_bridge_mems[slot].gpu_uuid));
					g_bridge_mems[slot].has_uuid = false;
				}
				g_bridge_mems[slot].va_space = 0;
				g_bridge_mems[slot].gpu_va = 0;
				g_bridge_mems[slot].cpu_ptr = cpu_ptr;
				g_bridge_mems[slot].alloc_size = alloc_size;
				g_bridge_mems[slot].retain_rec = retain_rec;
			}
		} else {
			g_bridge_mems[slot].used = true;
			g_bridge_mems[slot].reserved = false;
			g_bridge_mems[slot].freeing = false;
			g_bridge_mems[slot].quarantined = false;
			g_bridge_mems[slot].permanently_frozen = frozen;
			g_bridge_mems[slot].pci_retired = false;
			g_bridge_mems[slot].vas_drained = false;
			g_bridge_mems[slot].vas_quarantined = false;
			g_bridge_mems[slot].pages_exact = pages_exact;
			g_bridge_mems[slot].gen = ++g_bridge_mem_gen;
			g_bridge_mems[slot].gpu_idx = gpu_idx;
			g_bridge_mems[slot].gpu_gen = gpu_gen;
			g_bridge_mems[slot].gpu_incarnation = gpu_inc;
			if (uuid) {
				g_bridge_mems[slot].gpu_uuid = *uuid;
				g_bridge_mems[slot].has_uuid = true;
			} else {
				memset(&g_bridge_mems[slot].gpu_uuid, 0,
				       sizeof(g_bridge_mems[slot].gpu_uuid));
				g_bridge_mems[slot].has_uuid = false;
			}
			g_bridge_mems[slot].va_space = va_space;
			g_bridge_mems[slot].gpu_va = gpu_va;
			g_bridge_mems[slot].cpu_ptr = cpu_ptr;
			g_bridge_mems[slot].alloc_size = alloc_size;
			g_bridge_mems[slot].retain_rec = retain_rec;
			committed = true;
		}
	}
	nv_rs_uvm_freeze_check_unlock();
	mutex_unlock(&g_bridge_lock);
	if (free_now) {
		nv_rs_uvm_retain_free(retain_rec);
		if (cpu_ptr) {
			if (pages_exact)
				free_pages_exact(cpu_ptr, alloc_size);
			else
				kvfree(cpu_ptr);
		}
	}
	return committed;
}

static void bridge_mem_quarantine_reserved_timeout(int slot, struct nv_rs_bridge_quarantine *q,
						   int gpu_idx, u64 gpu_gen,
						   const NvProcessorUuid *uuid, u64 gpu_inc,
						   u64 va_space, void *cpu_ptr, size_t alloc_size,
						   bool pages_exact, void *retain_rec)
{
	bool free_now = false;
	bool free_q = false;
	bool vas_drained = false;
	bool vas_quarantined = false;
	bool retired = false;
	bool frozen = false;

	mutex_lock(&g_bridge_lock);
	nv_rs_uvm_freeze_check_lock();
	if (slot >= 0 && slot < NV_RS_BRIDGE_MAX_MEM_ALLOCS &&
	    g_bridge_mems[slot].used && g_bridge_mems[slot].reserved) {
		vas_drained = g_bridge_mems[slot].vas_drained;
		vas_quarantined = g_bridge_mems[slot].vas_quarantined;
		retired = g_bridge_mems[slot].pci_retired ||
			  bridge_gpu_is_retired_locked(gpu_idx, gpu_gen, gpu_inc);
		frozen = bridge_entry_is_frozen_held(g_bridge_mems[slot].permanently_frozen,
						     uuid != NULL, uuid, gpu_inc);
		if ((frozen || retired || !vas_drained) && !q && cpu_ptr &&
		    (frozen || !(uuid && nv_rs_uvm_bridge_gpu_is_quiesced(uuid->uuid, gpu_inc)))) {
			g_bridge_mems[slot].reserved = false;
			g_bridge_mems[slot].freeing = false;
			g_bridge_mems[slot].quarantined = true;
			g_bridge_mems[slot].permanently_frozen = frozen;
			g_bridge_mems[slot].pci_retired = retired;
			g_bridge_mems[slot].vas_drained = false;
			g_bridge_mems[slot].vas_quarantined = false;
			g_bridge_mems[slot].pages_exact = pages_exact;
			g_bridge_mems[slot].gen = ++g_bridge_mem_gen;
			g_bridge_mems[slot].gpu_idx = gpu_idx;
			g_bridge_mems[slot].gpu_gen = gpu_gen;
			g_bridge_mems[slot].gpu_incarnation = gpu_inc;
			if (uuid) {
				g_bridge_mems[slot].gpu_uuid = *uuid;
				g_bridge_mems[slot].has_uuid = true;
			} else {
				memset(&g_bridge_mems[slot].gpu_uuid, 0,
				       sizeof(g_bridge_mems[slot].gpu_uuid));
				g_bridge_mems[slot].has_uuid = false;
			}
			g_bridge_mems[slot].va_space =
				(vas_quarantined || frozen || retired) ? 0 : va_space;
			g_bridge_mems[slot].gpu_va = 0;
			g_bridge_mems[slot].cpu_ptr = cpu_ptr;
			g_bridge_mems[slot].alloc_size = alloc_size;
			g_bridge_mems[slot].retain_rec = retain_rec;
			nv_rs_uvm_freeze_check_unlock();
			mutex_unlock(&g_bridge_lock);
			return;
		}
		memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
		g_bridge_mems[slot].gpu_idx = -1;
	} else {
		retired = bridge_gpu_is_retired_locked(gpu_idx, gpu_gen, gpu_inc);
		frozen = bridge_entry_is_frozen_held(false, uuid != NULL, uuid, gpu_inc);
	}
	if (!cpu_ptr || (!frozen && !retired && vas_drained) ||
	    (!frozen && uuid && nv_rs_uvm_bridge_gpu_is_quiesced(uuid->uuid, gpu_inc))) {
		free_now = true;
		if (q) {
			if (q->from_static_pool) {
				q->reserved = false;
				q->used = false;
			} else {
				free_q = true;
			}
		}
	} else if (q) {
		bridge_quarantine_commit_locked(q, gpu_idx, gpu_gen, uuid, gpu_inc,
						(vas_quarantined || frozen || retired) ? 0
										       : va_space,
						cpu_ptr, alloc_size, pages_exact, frozen,
						retain_rec);
	}
	nv_rs_uvm_freeze_check_unlock();
	mutex_unlock(&g_bridge_lock);
	if (free_q)
		kfree(q);
	if (free_now) {
		nv_rs_uvm_retain_free(retain_rec);
		if (cpu_ptr) {
			if (pages_exact)
				free_pages_exact(cpu_ptr, alloc_size);
			else
				kvfree(cpu_ptr);
		}
	} else if (!q) {
		if (frozen)
			nv_rs_uvm_retain_commit_frozen(retain_rec, uuid ? uuid->uuid : NULL,
						       gpu_inc, cpu_ptr, alloc_size, pages_exact);
		else
			nv_rs_uvm_retain_commit(retain_rec, uuid ? uuid->uuid : NULL, gpu_inc,
						cpu_ptr, alloc_size, pages_exact);
	}
}

enum bridge_mem_lookup_state {
	BRIDGE_MEM_NONE = 0,
	BRIDGE_MEM_LIVE = 1,
	BRIDGE_MEM_UNAVAILABLE = 2,
};

static enum bridge_mem_lookup_state bridge_mem_lookup_for_cpu_map(u64 va_space, u64 gpu_va,
								  void **cpu_ptr_out)
{
	int i;
	void *ptr = NULL;
	u64 best_gen = 0;
	bool saw_live = false;
	bool saw_unavailable = false;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (!g_bridge_mems[i].used ||
		    g_bridge_mems[i].reserved ||
		    g_bridge_mems[i].va_space != va_space ||
		    g_bridge_mems[i].gpu_va != gpu_va)
			continue;
		if (!g_bridge_mems[i].freeing && !g_bridge_mems[i].quarantined) {
			if (!saw_live || g_bridge_mems[i].gen >= best_gen) {
				best_gen = g_bridge_mems[i].gen;
				ptr = g_bridge_mems[i].cpu_ptr;
				saw_live = true;
			}
		} else {
			saw_unavailable = true;
		}
	}
	mutex_unlock(&g_bridge_lock);
	if (saw_live) {
		if (cpu_ptr_out)
			*cpu_ptr_out = ptr;
		return BRIDGE_MEM_LIVE;
	}
	if (saw_unavailable)
		return BRIDGE_MEM_UNAVAILABLE;
	return BRIDGE_MEM_NONE;
}

/* Claims the exact live backing slot + generation for an in-flight MemoryFree BEFORE
 * releasing the VA in Rust so a concurrent replacement allocation reusing (va_space, gpu_va)
 * can never be matched or removed by this free. */
static int bridge_mem_begin_free(u64 va_space, u64 gpu_va, u64 *gen_out)
{
	int i, slot = -1;
	u64 gen = 0;

	mutex_lock(&g_bridge_lock);
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (g_bridge_mems[i].used &&
		    !g_bridge_mems[i].reserved &&
		    !g_bridge_mems[i].freeing &&
		    !g_bridge_mems[i].quarantined &&
		    g_bridge_mems[i].va_space == va_space &&
		    g_bridge_mems[i].gpu_va == gpu_va) {
			g_bridge_mems[i].freeing = true;
			slot = i;
			gen = g_bridge_mems[i].gen;
			break;
		}
	}
	mutex_unlock(&g_bridge_lock);
	if (gen_out)
		*gen_out = gen;
	return slot;
}

static void bridge_mem_remove_gen(int slot, u64 gen)
{
	void *ptr = NULL;
	void *retain_rec = NULL;
	size_t sz = 0;
	bool exact = false;

	if (slot < 0 || slot >= NV_RS_BRIDGE_MAX_MEM_ALLOCS || gen == 0)
		return;
	mutex_lock(&g_bridge_lock);
	nv_rs_uvm_freeze_check_lock();
	if (g_bridge_mems[slot].used &&
	    !g_bridge_mems[slot].reserved &&
	    !g_bridge_mems[slot].quarantined &&
	    g_bridge_mems[slot].gen == gen) {
		const NvProcessorUuid *uuid =
			g_bridge_mems[slot].has_uuid ? &g_bridge_mems[slot].gpu_uuid : NULL;
		bool frozen = bridge_entry_is_frozen_held(
			g_bridge_mems[slot].permanently_frozen, g_bridge_mems[slot].has_uuid, uuid,
			g_bridge_mems[slot].gpu_incarnation);

		if (frozen && g_bridge_mems[slot].cpu_ptr) {
			g_bridge_mems[slot].freeing = false;
			g_bridge_mems[slot].quarantined = true;
			g_bridge_mems[slot].permanently_frozen = true;
			g_bridge_mems[slot].va_space = 0;
			g_bridge_mems[slot].gpu_va = 0;
		} else {
			ptr = g_bridge_mems[slot].cpu_ptr;
			retain_rec = g_bridge_mems[slot].retain_rec;
			sz = g_bridge_mems[slot].alloc_size;
			exact = g_bridge_mems[slot].pages_exact;
			memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
			g_bridge_mems[slot].gpu_idx = -1;
		}
	}
	nv_rs_uvm_freeze_check_unlock();
	mutex_unlock(&g_bridge_lock);
	nv_rs_uvm_retain_free(retain_rec);
	if (ptr) {
		if (exact)
			free_pages_exact(ptr, sz);
		else
			kvfree(ptr);
	}
}

/* Forward-declared for bridge_vas_drain_confirmed(). */
static void bridge_quarantine_free_list(struct list_head *to_free);

/* Atomically drains every non-frozen live, in-place-quarantined, and list-quarantined backing
 * entry for a confirmed-destroyed VA space while marking any in-flight reserved slots
 * `vas_drained` (or `vas_quarantined` + `permanently_frozen` if frozen) in the same final
 * `g_bridge_lock -> nv_rs_retained_uvm_lock` critical section that splices `g_bridge_quarantine`
 * to `to_free`, making freeze check and ownership transfer strictly atomic with freeze cutoff
 * publication. */
static void bridge_vas_drain_confirmed(u64 va_space)
{
	LIST_HEAD(to_free);
	struct nv_rs_bridge_quarantine *q, *tmp;

	if (!va_space)
		return;
	for (;;) {
		int i;
		bool found = false;
		void *ptr = NULL;
		void *retain_rec = NULL;
		size_t sz = 0;
		bool exact = false;

		mutex_lock(&g_bridge_lock);
		nv_rs_uvm_freeze_check_lock();
		for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
			if (g_bridge_mems[i].used &&
			    g_bridge_mems[i].reserved &&
			    g_bridge_mems[i].va_space == va_space) {
				const NvProcessorUuid *uuid = g_bridge_mems[i].has_uuid
					? &g_bridge_mems[i].gpu_uuid
					: NULL;
				if (bridge_entry_is_frozen_held(
					    g_bridge_mems[i].permanently_frozen,
					    g_bridge_mems[i].has_uuid, uuid,
					    g_bridge_mems[i].gpu_incarnation)) {
					g_bridge_mems[i].permanently_frozen = true;
					g_bridge_mems[i].vas_quarantined = true;
				} else {
					g_bridge_mems[i].vas_drained = true;
				}
			} else if (g_bridge_mems[i].used &&
				   !g_bridge_mems[i].reserved &&
				   g_bridge_mems[i].va_space == va_space) {
				const NvProcessorUuid *uuid = g_bridge_mems[i].has_uuid
					? &g_bridge_mems[i].gpu_uuid
					: NULL;

				if (bridge_entry_is_frozen_held(
					    g_bridge_mems[i].permanently_frozen,
					    g_bridge_mems[i].has_uuid, uuid,
					    g_bridge_mems[i].gpu_incarnation)) {
					g_bridge_mems[i].permanently_frozen = true;
					g_bridge_mems[i].quarantined = true;
					g_bridge_mems[i].freeing = false;
					g_bridge_mems[i].va_space = 0;
					g_bridge_mems[i].gpu_va = 0;
					continue;
				}
				ptr = g_bridge_mems[i].cpu_ptr;
				retain_rec = g_bridge_mems[i].retain_rec;
				sz = g_bridge_mems[i].alloc_size;
				exact = g_bridge_mems[i].pages_exact;
				memset(&g_bridge_mems[i], 0, sizeof(g_bridge_mems[i]));
				g_bridge_mems[i].gpu_idx = -1;
				found = true;
				break;
			}
		}
		if (!found) {
			list_for_each_entry_safe(q, tmp, &g_bridge_quarantine, node) {
				if (q->va_space != va_space)
					continue;
				if (bridge_entry_is_frozen_held(
					    q->permanently_frozen, q->has_uuid,
					    q->has_uuid ? &q->gpu_uuid : NULL,
					    q->gpu_incarnation)) {
					q->permanently_frozen = true;
					q->va_space = 0;
					continue;
				}
				list_move_tail(&q->node, &to_free);
			}
		}
		nv_rs_uvm_freeze_check_unlock();
		mutex_unlock(&g_bridge_lock);
		if (!found)
			break;
		nv_rs_uvm_retain_free(retain_rec);
		if (ptr) {
			if (exact)
				free_pages_exact(ptr, sz);
			else
				kvfree(ptr);
		}
	}
	bridge_quarantine_free_list(&to_free);
}

static void bridge_mem_quarantine_gen(int slot, u64 gen)
{
	struct nv_rs_bridge_quarantine *q;
	bool consumed = false;
	void *free_ptr = NULL;
	void *free_retain = NULL;
	size_t free_sz = 0;
	bool free_exact = false;

	if (slot < 0 || slot >= NV_RS_BRIDGE_MAX_MEM_ALLOCS || gen == 0)
		return;
	q = bridge_quarantine_reserve();
	mutex_lock(&g_bridge_lock);
	nv_rs_uvm_freeze_check_lock();
	if (g_bridge_mems[slot].used &&
	    !g_bridge_mems[slot].reserved &&
	    !g_bridge_mems[slot].quarantined &&
	    g_bridge_mems[slot].gen == gen) {
		const NvProcessorUuid *uuid =
			g_bridge_mems[slot].has_uuid ? &g_bridge_mems[slot].gpu_uuid : NULL;
		u64 gpu_inc = g_bridge_mems[slot].gpu_incarnation;
		bool frozen = bridge_entry_is_frozen_held(
			g_bridge_mems[slot].permanently_frozen, g_bridge_mems[slot].has_uuid, uuid,
			gpu_inc);

		if (!g_bridge_mems[slot].cpu_ptr ||
		    (!frozen && uuid && nv_rs_uvm_bridge_gpu_is_quiesced(uuid->uuid, gpu_inc))) {
			free_ptr = g_bridge_mems[slot].cpu_ptr;
			free_retain = g_bridge_mems[slot].retain_rec;
			free_sz = g_bridge_mems[slot].alloc_size;
			free_exact = g_bridge_mems[slot].pages_exact;
			memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
			g_bridge_mems[slot].gpu_idx = -1;
		} else if (q) {
			bridge_quarantine_commit_locked(
				q, g_bridge_mems[slot].gpu_idx, g_bridge_mems[slot].gpu_gen,
				uuid, gpu_inc, frozen ? 0 : g_bridge_mems[slot].va_space,
				g_bridge_mems[slot].cpu_ptr, g_bridge_mems[slot].alloc_size,
				g_bridge_mems[slot].pages_exact, frozen,
				g_bridge_mems[slot].retain_rec);
			consumed = true;
			memset(&g_bridge_mems[slot], 0, sizeof(g_bridge_mems[slot]));
			g_bridge_mems[slot].gpu_idx = -1;
		} else {
			/* Retain backing + retain_rec in-place so drain/unload never loses it. */
			g_bridge_mems[slot].freeing = false;
			g_bridge_mems[slot].quarantined = true;
			g_bridge_mems[slot].permanently_frozen = frozen;
			if (frozen)
				g_bridge_mems[slot].va_space = 0;
			g_bridge_mems[slot].gpu_va = 0;
		}
	}
	nv_rs_uvm_freeze_check_unlock();
	mutex_unlock(&g_bridge_lock);
	nv_rs_uvm_retain_free(free_retain);
	if (free_ptr) {
		if (free_exact)
			free_pages_exact(free_ptr, free_sz);
		else
			kvfree(free_ptr);
	}
	if (q && !consumed)
		bridge_quarantine_release_reserved(q);
}

static void bridge_mem_quarantine_vas(u64 va_space)
{
	if (!va_space)
		return;
	for (;;) {
		struct nv_rs_bridge_quarantine *q = bridge_quarantine_reserve();
		bool consumed = false;
		bool found = false;
		void *free_ptr = NULL;
		void *free_retain = NULL;
		size_t free_sz = 0;
		bool free_exact = false;
		int i;

		mutex_lock(&g_bridge_lock);
		nv_rs_uvm_freeze_check_lock();
		for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
			if (g_bridge_mems[i].used &&
			    g_bridge_mems[i].reserved &&
			    g_bridge_mems[i].va_space == va_space) {
				const NvProcessorUuid *uuid = g_bridge_mems[i].has_uuid
					? &g_bridge_mems[i].gpu_uuid
					: NULL;

				g_bridge_mems[i].vas_quarantined = true;
				if (bridge_entry_is_frozen_held(
					    g_bridge_mems[i].permanently_frozen,
					    g_bridge_mems[i].has_uuid, uuid,
					    g_bridge_mems[i].gpu_incarnation))
					g_bridge_mems[i].permanently_frozen = true;
			} else if (g_bridge_mems[i].used &&
				   !g_bridge_mems[i].reserved &&
				   !g_bridge_mems[i].quarantined &&
				   g_bridge_mems[i].va_space == va_space) {
				const NvProcessorUuid *uuid = g_bridge_mems[i].has_uuid
					? &g_bridge_mems[i].gpu_uuid
					: NULL;
				u64 gpu_inc = g_bridge_mems[i].gpu_incarnation;
				bool frozen = bridge_entry_is_frozen_held(
					g_bridge_mems[i].permanently_frozen,
					g_bridge_mems[i].has_uuid, uuid, gpu_inc);

				found = true;
				if (!g_bridge_mems[i].cpu_ptr ||
				    (!frozen && uuid &&
				     nv_rs_uvm_bridge_gpu_is_quiesced(uuid->uuid, gpu_inc))) {
					free_ptr = g_bridge_mems[i].cpu_ptr;
					free_retain = g_bridge_mems[i].retain_rec;
					free_sz = g_bridge_mems[i].alloc_size;
					free_exact = g_bridge_mems[i].pages_exact;
					memset(&g_bridge_mems[i], 0, sizeof(g_bridge_mems[i]));
					g_bridge_mems[i].gpu_idx = -1;
				} else if (q) {
					bridge_quarantine_commit_locked(
						q, g_bridge_mems[i].gpu_idx,
						g_bridge_mems[i].gpu_gen,
						uuid, gpu_inc,
						0, g_bridge_mems[i].cpu_ptr,
						g_bridge_mems[i].alloc_size,
						g_bridge_mems[i].pages_exact,
						frozen, g_bridge_mems[i].retain_rec);
					consumed = true;
					memset(&g_bridge_mems[i], 0, sizeof(g_bridge_mems[i]));
					g_bridge_mems[i].gpu_idx = -1;
				} else {
					g_bridge_mems[i].quarantined = true;
					g_bridge_mems[i].permanently_frozen = frozen;
					g_bridge_mems[i].va_space = 0;
					g_bridge_mems[i].gpu_va = 0;
				}
				break;
			}
		}
		nv_rs_uvm_freeze_check_unlock();
		mutex_unlock(&g_bridge_lock);
		nv_rs_uvm_retain_free(free_retain);
		if (free_ptr) {
			if (free_exact)
				free_pages_exact(free_ptr, free_sz);
			else
				kvfree(free_ptr);
		}
		if (q && !consumed)
			bridge_quarantine_release_reserved(q);
		if (!found)
			break;
	}
}

static void bridge_quarantine_free_list(struct list_head *to_free)
{
	struct nv_rs_bridge_quarantine *q, *tmp;

	list_for_each_entry_safe(q, tmp, to_free, node) {
		void *ptr = q->cpu_ptr;
		void *retain_rec = q->retain_rec;
		size_t sz = q->alloc_size;
		bool exact = q->pages_exact;

		list_del(&q->node);
		if (q->from_static_pool) {
			mutex_lock(&g_bridge_lock);
			q->cpu_ptr = NULL;
			q->retain_rec = NULL;
			q->alloc_size = 0;
			q->gpu_idx = -1;
			q->gpu_gen = 0;
			q->gpu_incarnation = 0;
			memset(&q->gpu_uuid, 0, sizeof(q->gpu_uuid));
			q->has_uuid = false;
			q->va_space = 0;
			q->reserved = false;
			q->permanently_frozen = false;
			q->used = false;
			mutex_unlock(&g_bridge_lock);
		} else {
			kfree(q);
		}
		nv_rs_uvm_retain_free(retain_rec);
		if (ptr) {
			if (exact)
				free_pages_exact(ptr, sz);
			else
				kvfree(ptr);
		}
	}
}

static bool bridge_gpu_matches_quiesced_gen_held(int entry_idx, u64 entry_gen, bool entry_has_uuid,
						 const NvProcessorUuid *entry_uuid, u64 entry_inc,
						 int gpu_idx, u64 max_gen,
						 const NvProcessorUuid *uuid, u64 quiesced_inc,
						 u32 quiesced_gpu_id)
{
	bool id_match = false;

	if (max_gen == 0 || entry_gen == 0 || entry_gen > max_gen)
		return false;
	if (entry_has_uuid && uuid &&
	    memcmp(entry_uuid->uuid, uuid->uuid, sizeof(uuid->uuid)) == 0)
		id_match = true;
	else if (gpu_idx >= 0 && entry_idx == gpu_idx && entry_gen == max_gen)
		id_match = true;
	if (!id_match)
		return false;
	if (bridge_entry_is_frozen_held(false, entry_has_uuid, entry_uuid, entry_inc))
		return false;
	if (entry_inc == quiesced_inc)
		return true;
	/* Never let a different or unspecified incarnation drain an attachment's backing unless
	 * RM explicitly verified same-device adoption or independent quiescence for `entry_inc`. */
	return entry_has_uuid &&
	       nv_rs_uvm_bridge_gpu_is_quiesced_for_gpu(quiesced_gpu_id, entry_uuid->uuid,
							entry_inc);
}

/* Drains all non-frozen quarantined backing for a GPU up to `max_gen` whose attachment
 * incarnation matches `quiesced_inc` (or was independently confirmed/adopted). Caller MUST
 * hold `g_bridge_lock` and MUST have confirmed hardware quiescence via
 * `nv_rs_uvm_bridge_purge_quiesced_channels[_for_gpu]()` while holding `g_bridge_lock`. */
static void bridge_quarantine_drain_locked(int gpu_idx, u64 max_gen, const NvProcessorUuid *uuid,
					   u64 quiesced_inc, u32 quiesced_gpu_id)
{
	LIST_HEAD(q_free);
	struct nv_rs_bridge_quarantine *q, *tmp;
	int i;

	nv_rs_uvm_freeze_check_lock();
	list_for_each_entry_safe(q, tmp, &g_bridge_quarantine, node) {
		if (q->permanently_frozen ||
		    !bridge_gpu_matches_quiesced_gen_held(q->gpu_idx, q->gpu_gen, q->has_uuid,
							  &q->gpu_uuid, q->gpu_incarnation,
							  gpu_idx, max_gen, uuid, quiesced_inc,
							  quiesced_gpu_id))
			continue;
		list_move_tail(&q->node, &q_free);
	}
	nv_rs_uvm_freeze_check_unlock();

	list_for_each_entry_safe(q, tmp, &q_free, node) {
		void *ptr = q->cpu_ptr;
		void *retain_rec = q->retain_rec;
		size_t sz = q->alloc_size;
		bool exact = q->pages_exact;

		list_del(&q->node);
		if (q->from_static_pool) {
			q->cpu_ptr = NULL;
			q->retain_rec = NULL;
			q->alloc_size = 0;
			q->gpu_idx = -1;
			q->gpu_gen = 0;
			q->gpu_incarnation = 0;
			memset(&q->gpu_uuid, 0, sizeof(q->gpu_uuid));
			q->has_uuid = false;
			q->va_space = 0;
			q->reserved = false;
			q->permanently_frozen = false;
			q->used = false;
		} else {
			kfree(q);
		}
		nv_rs_uvm_retain_free(retain_rec);
		if (ptr) {
			if (exact)
				free_pages_exact(ptr, sz);
			else
				kvfree(ptr);
		}
	}

	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		void *ptr = NULL;
		void *retain_rec = NULL;
		size_t sz = 0;
		bool exact = false;
		bool matched = false;

		if (!g_bridge_mems[i].used || !g_bridge_mems[i].quarantined ||
		    g_bridge_mems[i].permanently_frozen)
			continue;
		nv_rs_uvm_freeze_check_lock();
		if (bridge_gpu_matches_quiesced_gen_held(g_bridge_mems[i].gpu_idx,
							 g_bridge_mems[i].gpu_gen,
							 g_bridge_mems[i].has_uuid,
							 &g_bridge_mems[i].gpu_uuid,
							 g_bridge_mems[i].gpu_incarnation,
							 gpu_idx, max_gen, uuid, quiesced_inc,
							 quiesced_gpu_id)) {
			ptr = g_bridge_mems[i].cpu_ptr;
			retain_rec = g_bridge_mems[i].retain_rec;
			sz = g_bridge_mems[i].alloc_size;
			exact = g_bridge_mems[i].pages_exact;
			memset(&g_bridge_mems[i], 0, sizeof(g_bridge_mems[i]));
			g_bridge_mems[i].gpu_idx = -1;
			matched = true;
		}
		nv_rs_uvm_freeze_check_unlock();
		if (matched) {
			nv_rs_uvm_retain_free(retain_rec);
			if (ptr) {
				if (exact)
					free_pages_exact(ptr, sz);
				else
					kvfree(ptr);
			}
		}
	}

	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		void *userd = NULL;
		size_t userd_sz = 0;
		void *userd_retain = NULL;
		void *gpfifo = NULL;
		size_t gpfifo_sz = 0;
		void *gpfifo_retain = NULL;
		bool matched = false;

		if (!g_bridge_chans[i].used || !g_bridge_chans[i].quarantined ||
		    g_bridge_chans[i].permanently_frozen)
			continue;
		nv_rs_uvm_freeze_check_lock();
		if (bridge_gpu_matches_quiesced_gen_held(g_bridge_chans[i].gpu_idx,
							 g_bridge_chans[i].gpu_gen,
							 g_bridge_chans[i].has_uuid,
							 &g_bridge_chans[i].gpu_uuid,
							 g_bridge_chans[i].gpu_incarnation,
							 gpu_idx, max_gen, uuid, quiesced_inc,
							 quiesced_gpu_id)) {
			userd = g_bridge_chans[i].userd_cpu;
			userd_sz = g_bridge_chans[i].userd_size;
			userd_retain = g_bridge_chans[i].userd_retain;
			gpfifo = g_bridge_chans[i].gpfifo_cpu;
			gpfifo_sz = g_bridge_chans[i].gpfifo_size;
			gpfifo_retain = g_bridge_chans[i].gpfifo_retain;
			memset(&g_bridge_chans[i], 0, sizeof(g_bridge_chans[i]));
			g_bridge_chans[i].gpu_idx = -1;
			matched = true;
		}
		nv_rs_uvm_freeze_check_unlock();
		if (matched) {
			nv_rs_uvm_retain_free(userd_retain);
			nv_rs_uvm_retain_free(gpfifo_retain);
			if (userd)
				free_pages_exact(userd, userd_sz);
			if (gpfifo)
				free_pages_exact(gpfifo, gpfifo_sz);
		}
	}
}

/* Callback registered into nvidia_rs.ko so retiring an unconfirmed prior GPU
 * incarnation permanently freezes ALL bridge backing records (live, reserved,
 * freeing, publishing, and quarantined) belonging to `(uuid, <= incarnation)`,
 * without blocking later incarnations' confirmed cleanups. */
static void bridge_on_gpu_freeze(const u8 *uuid, u64 incarnation)
{
	struct nv_rs_bridge_quarantine *q;
	int i;

	if (!uuid)
		return;
	mutex_lock(&g_bridge_lock);
	list_for_each_entry(q, &g_bridge_quarantine, node) {
		if (q->has_uuid &&
		    memcmp(q->gpu_uuid.uuid, uuid, sizeof(q->gpu_uuid.uuid)) == 0 &&
		    bridge_incarnation_matches_freeze(q->gpu_incarnation, incarnation))
			q->permanently_frozen = true;
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (g_bridge_mems[i].used && g_bridge_mems[i].has_uuid &&
		    memcmp(g_bridge_mems[i].gpu_uuid.uuid, uuid,
			   sizeof(g_bridge_mems[i].gpu_uuid.uuid)) == 0 &&
		    bridge_incarnation_matches_freeze(g_bridge_mems[i].gpu_incarnation,
						      incarnation))
			g_bridge_mems[i].permanently_frozen = true;
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		if (g_bridge_chans[i].used && g_bridge_chans[i].has_uuid &&
		    memcmp(g_bridge_chans[i].gpu_uuid.uuid, uuid,
			   sizeof(g_bridge_chans[i].gpu_uuid.uuid)) == 0 &&
		    bridge_incarnation_matches_freeze(g_bridge_chans[i].gpu_incarnation,
						      incarnation))
			g_bridge_chans[i].permanently_frozen = true;
	}
	mutex_unlock(&g_bridge_lock);
}

static bool bridge_has_unfrozen_backing_locked(const NvProcessorUuid *uuid, u64 incarnation)
{
	struct nv_rs_bridge_quarantine *q;
	bool found = false;
	int i;

	nv_rs_uvm_freeze_check_lock();
	list_for_each_entry(q, &g_bridge_quarantine, node) {
		if (q->permanently_frozen || !q->has_uuid ||
		    memcmp(q->gpu_uuid.uuid, uuid->uuid, sizeof(uuid->uuid)) != 0)
			continue;
		if (bridge_entry_is_frozen_held(false, true, &q->gpu_uuid, q->gpu_incarnation)) {
			q->permanently_frozen = true;
			continue;
		}
		if (incarnation == 0 || q->gpu_incarnation == 0 ||
		    q->gpu_incarnation == incarnation) {
			found = true;
			goto out_unlock;
		}
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (!g_bridge_mems[i].used || !g_bridge_mems[i].quarantined ||
		    g_bridge_mems[i].permanently_frozen || !g_bridge_mems[i].has_uuid ||
		    memcmp(g_bridge_mems[i].gpu_uuid.uuid, uuid->uuid, sizeof(uuid->uuid)) != 0)
			continue;
		if (bridge_entry_is_frozen_held(false, true, &g_bridge_mems[i].gpu_uuid,
						g_bridge_mems[i].gpu_incarnation)) {
			g_bridge_mems[i].permanently_frozen = true;
			continue;
		}
		if (incarnation == 0 || g_bridge_mems[i].gpu_incarnation == 0 ||
		    g_bridge_mems[i].gpu_incarnation == incarnation) {
			found = true;
			goto out_unlock;
		}
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		if (!g_bridge_chans[i].used || !g_bridge_chans[i].quarantined ||
		    g_bridge_chans[i].permanently_frozen || !g_bridge_chans[i].has_uuid ||
		    memcmp(g_bridge_chans[i].gpu_uuid.uuid, uuid->uuid, sizeof(uuid->uuid)) != 0)
			continue;
		if (bridge_entry_is_frozen_held(false, true, &g_bridge_chans[i].gpu_uuid,
						g_bridge_chans[i].gpu_incarnation)) {
			g_bridge_chans[i].permanently_frozen = true;
			continue;
		}
		if (incarnation == 0 || g_bridge_chans[i].gpu_incarnation == 0 ||
		    g_bridge_chans[i].gpu_incarnation == incarnation) {
			found = true;
			goto out_unlock;
		}
	}
out_unlock:
	nv_rs_uvm_freeze_check_unlock();
	return found;
}

/* Callback registered into nvidia_rs.ko so a later confirmed deactivate_runtime()
 * releases GPU-scoped quarantine records owned by `(uuid, incarnation)` after unregister.
 * Returns true only when reclamation is confirmed (or UUID is absent from UVM with no
 * retained bridge backing); returns false when UVM/bridge refused or still holds backing. */
static bool bridge_on_gpu_quiesced(u32 gpu_id, const u8 *uuid, u64 incarnation)
{
	NvProcessorUuid u;
	bool ok = false;

	if (!uuid)
		return true;
	memcpy(u.uuid, uuid, sizeof(u.uuid));
	mutex_lock(&g_bridge_lock);
	if (nv_rs_uvm_bridge_purge_quiesced_channels_for_gpu(gpu_id, u.uuid, incarnation)) {
		bridge_quarantine_drain_locked(-1, g_bridge_gpu_gen, &u, incarnation, gpu_id);
		ok = !bridge_has_unfrozen_backing_locked(&u, incarnation);
	} else {
		bool is_frozen;

		nv_rs_uvm_freeze_check_lock();
		is_frozen = nv_rs_uvm_backing_is_frozen_held(u.uuid, incarnation);
		nv_rs_uvm_freeze_check_unlock();
		ok = !is_frozen &&
		     !bridge_has_unfrozen_backing_locked(&u, incarnation) &&
		     nv_rs_uvm_bridge_gpu_incarnation(u.uuid) == 0;
	}
	mutex_unlock(&g_bridge_lock);
	return ok;
}

static void bridge_on_gpu_remove(const u8 *uuid, u64 incarnation)
{
	NvProcessorUuid u;
	int i, idx;

	if (!uuid)
		return;
	memcpy(u.uuid, uuid, sizeof(u.uuid));
	mutex_lock(&g_bridge_lock);
	idx = bridge_gpu_find_locked(&u);
	if (idx >= 0 &&
	    bridge_incarnation_matches_freeze(g_bridge_gpus[idx].gpu_incarnation, incarnation)) {
		g_bridge_gpus[idx].retired = true;
		g_bridge_gpus[idx].bar0_removed = true;
		g_bridge_gpus[idx].bar0_vaddr = 0;
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
		if (g_bridge_mems[i].used && g_bridge_mems[i].has_uuid &&
		    memcmp(g_bridge_mems[i].gpu_uuid.uuid, uuid,
			   sizeof(g_bridge_mems[i].gpu_uuid.uuid)) == 0 &&
		    bridge_incarnation_matches_freeze(g_bridge_mems[i].gpu_incarnation,
						      incarnation))
			g_bridge_mems[i].pci_retired = true;
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		if (g_bridge_chans[i].used && g_bridge_chans[i].has_uuid &&
		    memcmp(g_bridge_chans[i].gpu_uuid.uuid, uuid,
			   sizeof(g_bridge_chans[i].gpu_uuid.uuid)) == 0 &&
		    bridge_incarnation_matches_freeze(g_bridge_chans[i].gpu_incarnation,
						      incarnation))
			g_bridge_chans[i].pci_retired = true;
	}
	mutex_unlock(&g_bridge_lock);

	/* Always drain any in-flight BAR0 poller snapshot before PCI remove unmaps BAR0,
	 * even if nvUvmInterfaceUnregisterGpu already cleared the slot. */
	bridge_pbdma_drain_and_sync(true);
}

static int bridge_chan_reserve(int gpu_idx, u64 gpu_gen, const NvProcessorUuid *uuid, u64 gpu_inc)
{
	int i;

	mutex_lock(&g_bridge_lock);
	if (bridge_gpu_is_retired_locked(gpu_idx, gpu_gen, gpu_inc)) {
		mutex_unlock(&g_bridge_lock);
		return -ENODEV;
	}
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		if (!g_bridge_chans[i].used) {
			memset(&g_bridge_chans[i], 0, sizeof(g_bridge_chans[i]));
			g_bridge_chans[i].used = true;
			g_bridge_chans[i].reserved = true;
			g_bridge_chans[i].gpu_idx = gpu_idx;
			g_bridge_chans[i].gpu_gen = gpu_gen;
			g_bridge_chans[i].gpu_incarnation = gpu_inc;
			if (uuid) {
				g_bridge_chans[i].gpu_uuid = *uuid;
				g_bridge_chans[i].has_uuid = true;
			}
			g_bridge_chans[i].permanently_frozen = bridge_entry_is_frozen_locked(
				false, uuid != NULL, uuid, gpu_inc);
			mutex_unlock(&g_bridge_lock);
			return i;
		}
	}
	mutex_unlock(&g_bridge_lock);
	return -ENOMEM;
}

static void bridge_chan_release_reserved(int slot)
{
	if (slot < 0 || slot >= NV_RS_BRIDGE_MAX_CHANNELS)
		return;
	mutex_lock(&g_bridge_lock);
	if (g_bridge_chans[slot].used && g_bridge_chans[slot].reserved) {
		memset(&g_bridge_chans[slot], 0, sizeof(g_bridge_chans[slot]));
		g_bridge_chans[slot].gpu_idx = -1;
	}
	mutex_unlock(&g_bridge_lock);
}

static struct nv_rs_bridge_chan *bridge_chan_commit(int slot, int gpu_idx, u64 gpu_gen,
						    const NvProcessorUuid *uuid, u64 gpu_inc,
						    u64 tsg_handle, u64 handle, void *userd_cpu,
						    size_t userd_size, void *userd_retain,
						    void *gpfifo_cpu, size_t gpfifo_size,
						    void *gpfifo_retain, bool *pci_retired_out)
{
	u64 va_space = 0;
	bool was_frozen;
	bool retired;

	if (pci_retired_out)
		*pci_retired_out = false;
	if (slot < 0 || slot >= NV_RS_BRIDGE_MAX_CHANNELS)
		return NULL;
	mutex_lock(&g_bridge_lock);
	was_frozen = g_bridge_chans[slot].permanently_frozen;
	retired = g_bridge_chans[slot].pci_retired ||
		  bridge_gpu_is_retired_locked(gpu_idx, gpu_gen, gpu_inc);
	if (retired ||
	    !bridge_handle_map_find_parent_locked(g_bridge_tsgs, NV_RS_BRIDGE_MAX_TSGS,
						  tsg_handle, &va_space) ||
	    !nv_rs_uvm_bridge_channel_is_live(handle, tsg_handle)) {
		if (pci_retired_out)
			*pci_retired_out = retired;
		memset(&g_bridge_chans[slot], 0, sizeof(g_bridge_chans[slot]));
		g_bridge_chans[slot].gpu_idx = -1;
		mutex_unlock(&g_bridge_lock);
		return NULL;
	}
	memset(&g_bridge_chans[slot], 0, sizeof(g_bridge_chans[slot]));
	g_bridge_chans[slot].used = true;
	g_bridge_chans[slot].reserved = false;
	g_bridge_chans[slot].quarantined = false;
	g_bridge_chans[slot].permanently_frozen = bridge_entry_is_frozen_locked(
		was_frozen, uuid != NULL, uuid, gpu_inc);
	g_bridge_chans[slot].publishing = true;
	g_bridge_chans[slot].destroy_pending = false;
	g_bridge_chans[slot].destroy_force_quarantine = false;
	g_bridge_chans[slot].gpu_idx = gpu_idx;
	g_bridge_chans[slot].gpu_gen = gpu_gen;
	g_bridge_chans[slot].gpu_incarnation = gpu_inc;
	if (uuid) {
		g_bridge_chans[slot].gpu_uuid = *uuid;
		g_bridge_chans[slot].has_uuid = true;
	}
	g_bridge_chans[slot].va_space = va_space;
	g_bridge_chans[slot].tsg_handle = tsg_handle;
	g_bridge_chans[slot].handle = handle;
	g_bridge_chans[slot].userd_cpu = userd_cpu;
	g_bridge_chans[slot].userd_size = userd_size;
	g_bridge_chans[slot].userd_retain = userd_retain;
	g_bridge_chans[slot].gpfifo_cpu = gpfifo_cpu;
	g_bridge_chans[slot].gpfifo_size = gpfifo_size;
	g_bridge_chans[slot].gpfifo_retain = gpfifo_retain;
	mutex_unlock(&g_bridge_lock);
	return &g_bridge_chans[slot];
}

static bool bridge_chan_finish_publish(struct nv_rs_bridge_chan *bc, u64 handle,
				       u64 bar0_vaddr, bool *force_quarantine_out)
{
	bool aborted = false;

	if (force_quarantine_out)
		*force_quarantine_out = false;
	mutex_lock(&g_bridge_lock);
	if (bc->used && !bc->reserved && bc->handle == handle) {
		if (!bc->destroy_pending &&
		    (bc->pci_retired ||
		     bridge_gpu_is_retired_locked(bc->gpu_idx, bc->gpu_gen,
						  bc->gpu_incarnation))) {
			bc->destroy_pending = true;
			bc->destroy_force_quarantine = true;
		}
		if (!bc->destroy_pending &&
		    !nv_rs_uvm_bridge_channel_is_live(handle, bc->tsg_handle)) {
			bc->destroy_pending = true;
			if (bc->permanently_frozen ||
			    nv_rs_uvm_bridge_channel_is_retained(handle))
				bc->destroy_force_quarantine = true;
		}
		bc->publishing = false;
		aborted = bc->destroy_pending;
		if (!aborted && bar0_vaddr != 0)
			bridge_gpu_set_bar0_locked(bc->gpu_idx, bc->gpu_gen,
						   bc->gpu_incarnation, bar0_vaddr);
		if (force_quarantine_out)
			*force_quarantine_out = bc->destroy_force_quarantine ||
						bc->permanently_frozen;
	} else {
		aborted = true;
	}
	mutex_unlock(&g_bridge_lock);
	return !aborted;
}

/* Releases or quarantines a single channel slot based on per-channel Rust teardown truth.
 * Channels confirmed retired by RM are freed immediately (unless their attachment was
 * permanently frozen); channels still retained in Rust (`teardown_failed` or live under
 * concurrent destroy) or owned by a frozen attachment are quarantined. */
static void bridge_chan_release(u64 handle, bool force_quarantine)
{
	struct nv_rs_bridge_quarantine *q_userd = NULL, *q_gpfifo = NULL;
	bool used_q_userd = false, used_q_gpfifo = false;
	bool pre_quarantine;
	int i;
	void *userd = NULL, *gpfifo = NULL;
	void *userd_retain = NULL, *gpfifo_retain = NULL;
	size_t userd_sz = 0, gpfifo_sz = 0;

	pre_quarantine = force_quarantine || nv_rs_uvm_bridge_channel_is_retained(handle);
	if (pre_quarantine) {
		q_userd = bridge_quarantine_reserve();
		q_gpfifo = bridge_quarantine_reserve();
	}
	mutex_lock(&g_bridge_lock);
	nv_rs_uvm_freeze_check_lock();
	for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
		if (g_bridge_chans[i].used &&
		    !g_bridge_chans[i].reserved &&
		    !g_bridge_chans[i].quarantined &&
		    g_bridge_chans[i].handle == handle) {
			const NvProcessorUuid *uuid = g_bridge_chans[i].has_uuid
				? &g_bridge_chans[i].gpu_uuid
				: NULL;
			u64 gpu_inc = g_bridge_chans[i].gpu_incarnation;
			bool frozen = bridge_entry_is_frozen_held(
				g_bridge_chans[i].permanently_frozen, g_bridge_chans[i].has_uuid,
				uuid, gpu_inc);
			bool must_quarantine;
			bool already_quiesced;

			if (g_bridge_chans[i].publishing) {
				g_bridge_chans[i].destroy_pending = true;
				if (frozen)
					g_bridge_chans[i].permanently_frozen = true;
				if (frozen || force_quarantine ||
				    nv_rs_uvm_bridge_channel_is_retained(handle))
					g_bridge_chans[i].destroy_force_quarantine = true;
				break;
			}
			must_quarantine = frozen || force_quarantine ||
					  g_bridge_chans[i].destroy_force_quarantine ||
					  nv_rs_uvm_bridge_channel_is_retained(handle);
			already_quiesced = !frozen && must_quarantine && uuid &&
				nv_rs_uvm_bridge_purge_quiesced_channels(uuid->uuid, gpu_inc);

			if (must_quarantine && !already_quiesced) {
				bool need_userd = g_bridge_chans[i].userd_cpu != NULL;
				bool need_gpfifo = g_bridge_chans[i].gpfifo_cpu != NULL;

				if ((!need_userd || q_userd) && (!need_gpfifo || q_gpfifo)) {
					if (need_userd) {
						bridge_quarantine_commit_locked(
							q_userd, g_bridge_chans[i].gpu_idx,
							g_bridge_chans[i].gpu_gen, uuid, gpu_inc, 0,
							g_bridge_chans[i].userd_cpu,
							g_bridge_chans[i].userd_size, true, frozen,
							g_bridge_chans[i].userd_retain);
						used_q_userd = true;
					} else {
						userd_retain = g_bridge_chans[i].userd_retain;
					}
					if (need_gpfifo) {
						bridge_quarantine_commit_locked(
							q_gpfifo, g_bridge_chans[i].gpu_idx,
							g_bridge_chans[i].gpu_gen, uuid, gpu_inc, 0,
							g_bridge_chans[i].gpfifo_cpu,
							g_bridge_chans[i].gpfifo_size, true, frozen,
							g_bridge_chans[i].gpfifo_retain);
						used_q_gpfifo = true;
					} else {
						gpfifo_retain = g_bridge_chans[i].gpfifo_retain;
					}
					memset(&g_bridge_chans[i], 0, sizeof(g_bridge_chans[i]));
					g_bridge_chans[i].gpu_idx = -1;
				} else {
					/* Retain channel record + retain_recs in-place. */
					g_bridge_chans[i].quarantined = true;
					g_bridge_chans[i].permanently_frozen = frozen;
					g_bridge_chans[i].handle = 0;
				}
			} else {
				userd = g_bridge_chans[i].userd_cpu;
				userd_sz = g_bridge_chans[i].userd_size;
				userd_retain = g_bridge_chans[i].userd_retain;
				gpfifo = g_bridge_chans[i].gpfifo_cpu;
				gpfifo_sz = g_bridge_chans[i].gpfifo_size;
				gpfifo_retain = g_bridge_chans[i].gpfifo_retain;
				memset(&g_bridge_chans[i], 0, sizeof(g_bridge_chans[i]));
				g_bridge_chans[i].gpu_idx = -1;
			}
			break;
		}
	}
	nv_rs_uvm_freeze_check_unlock();
	mutex_unlock(&g_bridge_lock);
	if (q_userd && !used_q_userd)
		bridge_quarantine_release_reserved(q_userd);
	if (q_gpfifo && !used_q_gpfifo)
		bridge_quarantine_release_reserved(q_gpfifo);
	nv_rs_uvm_retain_free(userd_retain);
	nv_rs_uvm_retain_free(gpfifo_retain);
	if (userd)
		free_pages_exact(userd, userd_sz);
	if (gpfifo)
		free_pages_exact(gpfifo, gpfifo_sz);
}

static void bridge_chan_release_vas(u64 va_space)
{
	if (!va_space)
		return;
	for (;;) {
		u64 ch_handle = 0;
		int i;

		mutex_lock(&g_bridge_lock);
		for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
			if (g_bridge_chans[i].used &&
			    !g_bridge_chans[i].reserved &&
			    !g_bridge_chans[i].quarantined &&
			    g_bridge_chans[i].va_space == va_space &&
			    g_bridge_chans[i].handle != 0) {
				if (g_bridge_chans[i].publishing) {
					if (!g_bridge_chans[i].destroy_pending) {
						g_bridge_chans[i].destroy_pending = true;
						if (nv_rs_uvm_bridge_channel_is_retained(
							    g_bridge_chans[i].handle))
							g_bridge_chans[i].destroy_force_quarantine =
								true;
					}
					continue;
				}
				ch_handle = g_bridge_chans[i].handle;
				break;
			}
		}
		mutex_unlock(&g_bridge_lock);
		if (!ch_handle)
			break;
		bridge_chan_release(ch_handle, false);
	}
}

static void bridge_chan_release_tsg(u64 tsg)
{
	if (!tsg)
		return;
	for (;;) {
		u64 ch_handle = 0;
		int i;

		mutex_lock(&g_bridge_lock);
		for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
			if (g_bridge_chans[i].used &&
			    !g_bridge_chans[i].reserved &&
			    !g_bridge_chans[i].quarantined &&
			    g_bridge_chans[i].tsg_handle == tsg &&
			    g_bridge_chans[i].handle != 0) {
				if (g_bridge_chans[i].publishing) {
					if (!g_bridge_chans[i].destroy_pending) {
						g_bridge_chans[i].destroy_pending = true;
						if (nv_rs_uvm_bridge_channel_is_retained(
							    g_bridge_chans[i].handle))
							g_bridge_chans[i].destroy_force_quarantine =
								true;
					}
					continue;
				}
				ch_handle = g_bridge_chans[i].handle;
				break;
			}
		}
		mutex_unlock(&g_bridge_lock);
		if (!ch_handle)
			break;
		bridge_chan_release(ch_handle, false);
	}
}

static void bridge_drain_parent_vas_queues(void)
{
	u64 vas;

	while ((vas = nv_rs_uvm_bridge_pop_reclaimed_vas()) != 0) {
		bridge_handle_map_del_vas_cascade(vas);
		bridge_vas_drain_confirmed(vas);
		bridge_chan_release_vas(vas);
	}
	while ((vas = nv_rs_uvm_bridge_pop_unconfirmed_vas()) != 0) {
		bridge_handle_map_del_vas_cascade(vas);
		bridge_mem_quarantine_vas(vas);
		bridge_chan_release_vas(vas);
	}
}

static inline u64 h2u(const void *p) { return (u64)(uintptr_t)p; }
static inline void *u2h(u64 v) { return (void *)(uintptr_t)v; }

#include "uvm_bridge_exports.h"

NV_STATUS nvUvmInterfaceRegisterUvmCallbacks(struct UvmOpsUvmEvents *importedUvmOps)
{
	NV_STATUS st;

	if (!importedUvmOps)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_register_uvm_callbacks((size_t)(uintptr_t)importedUvmOps);
	if (st == NV_OK) {
		g_uvm_ops = *importedUvmOps;
		smp_wmb();
		atomic_set(&g_uvm_ops_valid, 1);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRegisterUvmCallbacks);

void nvUvmInterfaceDeRegisterUvmOps(void)
{
	atomic_set(&g_uvm_ops_valid, 0);
	atomic_set(&g_pbdma_poll_active, 0);
	cancel_delayed_work_sync(&g_pbdma_work);
	memset(&g_uvm_ops, 0, sizeof(g_uvm_ops));
	nv_rs_uvm_iface_deregister_uvm_ops();
}
EXPORT_SYMBOL(nvUvmInterfaceDeRegisterUvmOps);

NV_STATUS nvUvmInterfaceRegisterGpu(const NvProcessorUuid *gpuUuid, UvmGpuPlatformInfo *gpuInfo)
{
	NV_STATUS st;
	int i, idx;

	if (!gpuUuid || !gpuInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_register_gpu(gpuUuid->uuid, gpuInfo);
	if (st == NV_OK) {
		u64 gpu_inc = nv_rs_uvm_bridge_gpu_incarnation(gpuUuid->uuid);

		if (gpuInfo->pci_dev && gpuInfo->dma_addressable_limit > DMA_BIT_MASK(32))
			(void)dma_set_mask_and_coherent(&gpuInfo->pci_dev->dev,
							gpuInfo->dma_addressable_limit);
		mutex_lock(&g_bridge_lock);
		idx = bridge_gpu_find_locked(gpuUuid);
		if (idx >= 0) {
			bool cleared_bar0 = false;

			if (g_bridge_gpus[idx].refcount < U32_MAX)
				g_bridge_gpus[idx].refcount++;
			if (gpu_inc != 0) {
				if (g_bridge_gpus[idx].gpu_incarnation != gpu_inc) {
					g_bridge_gpus[idx].retired = false;
					g_bridge_gpus[idx].bar0_removed = false;
					if (g_bridge_gpus[idx].bar0_vaddr != 0) {
						g_bridge_gpus[idx].bar0_vaddr = 0;
						cleared_bar0 = true;
					}
				}
				g_bridge_gpus[idx].gpu_incarnation = gpu_inc;
			}
			mutex_unlock(&g_bridge_lock);
			if (cleared_bar0)
				bridge_pbdma_drain_and_sync(false);
		} else {
			for (i = 0; i < MAX_BRIDGE_GPUS; i++) {
				if (!g_bridge_gpus[i].registered) {
					memset(&g_bridge_gpus[i], 0, sizeof(g_bridge_gpus[i]));
					g_bridge_gpus[i].registered = true;
					g_bridge_gpus[i].refcount = 1;
					g_bridge_gpus[i].gen = ++g_bridge_gpu_gen;
					g_bridge_gpus[i].gpu_incarnation = gpu_inc;
					g_bridge_gpus[i].uuid = *gpuUuid;
					break;
				}
			}
			mutex_unlock(&g_bridge_lock);
		}
	}
	UVM_TRACE("RegisterGpu -> st=0x%x", st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRegisterGpu);

void nvUvmInterfaceUnregisterGpu(const NvProcessorUuid *gpuUuid)
{
	int idx;
	u64 gpu_gen = 0;
	u64 gpu_inc = 0;
	bool became_inactive = false;

	if (!gpuUuid)
		return;
	UVM_TRACE("UnregisterGpu");
	mutex_lock(&g_bridge_lock);
	idx = bridge_gpu_find_locked(gpuUuid);
	if (idx >= 0) {
		if (g_bridge_gpus[idx].refcount > 1) {
			g_bridge_gpus[idx].refcount--;
		} else {
			gpu_gen = g_bridge_gpus[idx].gen;
			gpu_inc = g_bridge_gpus[idx].gpu_incarnation;
			g_bridge_gpus[idx].refcount = 0;
			g_bridge_gpus[idx].registered = false;
			g_bridge_gpus[idx].bar0_vaddr = 0;
			became_inactive = true;
		}
	}
	mutex_unlock(&g_bridge_lock);

	if (became_inactive)
		bridge_pbdma_drain_and_sync(true);
	nv_rs_uvm_iface_unregister_gpu(gpuUuid->uuid);
	if (became_inactive && idx >= 0 && gpu_gen != 0) {
		mutex_lock(&g_bridge_lock);
		if (nv_rs_uvm_bridge_purge_quiesced_channels(gpuUuid->uuid, gpu_inc))
			bridge_quarantine_drain_locked(idx, gpu_gen, gpuUuid, gpu_inc, U32_MAX);
		mutex_unlock(&g_bridge_lock);
	}
}
EXPORT_SYMBOL(nvUvmInterfaceUnregisterGpu);

NV_STATUS nvUvmInterfaceSessionCreate(uvmGpuSessionHandle *session, UvmPlatformInfo *platformInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!session || !platformInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_session_create(&h, platformInfo);
	if (st == NV_OK)
		*session = (uvmGpuSessionHandle)u2h(h);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceSessionCreate);

NV_STATUS nvUvmInterfaceSessionDestroy(uvmGpuSessionHandle session)
{
	NV_STATUS st;

	do {
		st = nv_rs_uvm_iface_session_destroy(h2u(session));
		bridge_drain_parent_vas_queues();
	} while (st == 0x0cU); /* NV_ERR_BUSY_RETRY */
	if (st == NV_OK)
		bridge_handle_map_del_session_cascade(h2u(session));
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceSessionDestroy);

NV_STATUS nvUvmInterfaceDeviceCreate(uvmGpuSessionHandle session,
				     const UvmGpuInfo *pGpuInfo,
				     const NvProcessorUuid *gpuUuid,
				     uvmGpuDeviceHandle *device,
				     NvBool bCreateSmcPartition)
{
	u64 h = 0;
	NV_STATUS st;

	(void)pGpuInfo;
	(void)bCreateSmcPartition;
	if (!gpuUuid || !device)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_device_create(h2u(session), gpuUuid->uuid, &h);
	if (st == NV_OK) {
		int gpu_idx;
		u64 gpu_gen = 0;
		u64 gpu_inc = nv_rs_uvm_bridge_gpu_incarnation(gpuUuid->uuid);

		mutex_lock(&g_bridge_lock);
		gpu_idx = bridge_gpu_find_locked(gpuUuid);
		if (gpu_idx >= 0) {
			gpu_gen = g_bridge_gpus[gpu_idx].gen;
			if (gpu_inc == 0)
				gpu_inc = g_bridge_gpus[gpu_idx].gpu_incarnation;
		}
		mutex_unlock(&g_bridge_lock);
		if (!bridge_handle_map_set(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS, h, h2u(session),
					   gpu_idx, gpu_gen, gpuUuid, gpu_inc)) {
			(void)nv_rs_uvm_iface_device_destroy(h);
			return (gpu_idx < 0 || gpu_gen == 0) ? 0x33U : 0x51U;
		}
		*device = (uvmGpuDeviceHandle)u2h(h);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceDeviceCreate);

void nvUvmInterfaceDeviceDestroy(uvmGpuDeviceHandle device)
{
	NV_STATUS st;

	do {
		st = nv_rs_uvm_iface_device_destroy(h2u(device));
		bridge_drain_parent_vas_queues();
	} while (st == 0x0cU); /* NV_ERR_BUSY_RETRY */
	if (st == NV_OK)
		bridge_handle_map_del_device_cascade(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceDeviceDestroy);

NV_STATUS nvUvmInterfaceDupAddressSpace(uvmGpuDeviceHandle device,
					NvHandle hUserClient,
					NvHandle hUserVASpace,
					uvmGpuAddressSpaceHandle *vaSpace,
					UvmGpuAddressSpaceInfo *vaSpaceInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!vaSpace || !vaSpaceInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_dup_address_space(h2u(device), hUserClient, hUserVASpace, &h, vaSpaceInfo);
	if (st == NV_OK) {
		u64 gpu_gen = 0;
		u64 gpu_inc = 0;
		NvProcessorUuid gpu_uuid;
		bool has_uuid = false;
		int gpu_idx = bridge_handle_map_get_full(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS,
							 h2u(device), &gpu_gen, &gpu_uuid,
							 &has_uuid, &gpu_inc);

		if (!bridge_handle_map_set(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS, h, h2u(device),
					   gpu_idx, gpu_gen, has_uuid ? &gpu_uuid : NULL,
					   gpu_inc)) {
			(void)nv_rs_uvm_iface_address_space_destroy(h);
			return (gpu_idx < 0 || gpu_gen == 0) ? 0x33U : 0x51U;
		}
		*vaSpace = (uvmGpuAddressSpaceHandle)u2h(h);
	}
	UVM_TRACE("DupAddressSpace(dev=0x%llx, cli=0x%x, vas=0x%x) -> st=0x%x h=0x%llx",
		  h2u(device), hUserClient, hUserVASpace, st, h);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceDupAddressSpace);

NV_STATUS nvUvmInterfaceAddressSpaceCreate(uvmGpuDeviceHandle device,
					   unsigned long long vaBase,
					   unsigned long long vaSize,
					   NvBool enableAts,
					   uvmGpuAddressSpaceHandle *vaSpace,
					   UvmGpuAddressSpaceInfo *vaSpaceInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!vaSpace || !vaSpaceInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_address_space_create(h2u(device), vaBase, vaSize, !!enableAts, &h, vaSpaceInfo);
	if (st == NV_OK) {
		u64 gpu_gen = 0;
		u64 gpu_inc = 0;
		NvProcessorUuid gpu_uuid;
		bool has_uuid = false;
		int gpu_idx = bridge_handle_map_get_full(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS,
							 h2u(device), &gpu_gen, &gpu_uuid,
							 &has_uuid, &gpu_inc);

		if (!bridge_handle_map_set(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS, h, h2u(device),
					   gpu_idx, gpu_gen, has_uuid ? &gpu_uuid : NULL,
					   gpu_inc)) {
			(void)nv_rs_uvm_iface_address_space_destroy(h);
			return (gpu_idx < 0 || gpu_gen == 0) ? 0x33U : 0x51U;
		}
		*vaSpace = (uvmGpuAddressSpaceHandle)u2h(h);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceAddressSpaceCreate);

void nvUvmInterfaceAddressSpaceDestroy(uvmGpuAddressSpaceHandle vaSpace)
{
	u64 vas = h2u(vaSpace);
	NV_STATUS st;

	st = nv_rs_uvm_iface_address_space_destroy(vas);
	bridge_handle_map_del_vas_cascade(vas);
	if (st == NV_OK) {
		bridge_vas_drain_confirmed(vas);
		bridge_chan_release_vas(vas);
	} else {
		bridge_mem_quarantine_vas(vas);
		bridge_chan_release_vas(vas);
	}
}
EXPORT_SYMBOL(nvUvmInterfaceAddressSpaceDestroy);

NV_STATUS nvUvmInterfaceMemoryAllocFB(uvmGpuAddressSpaceHandle vaSpace,
				      NvLength length,
				      UvmGpuPointer *gpuPointer,
				      UvmGpuAllocInfo *allocInfo)
{
	NV_STATUS st;
	void *cpu_ptr = NULL;
	void *retain_rec = NULL;
	int mem_slot = -1;
	int gpu_idx = -1;
	u64 gpu_gen = 0;
	u64 gpu_inc = 0;
	NvProcessorUuid gpu_uuid;

	if (!gpuPointer || !allocInfo)
		return NV_ERR_INVALID_ARGUMENT;
	if (length > 0) {
		if (!nv_rs_uvm_bridge_vas_gpu_identity(h2u(vaSpace), gpu_uuid.uuid, &gpu_inc))
			return 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
		mutex_lock(&g_bridge_lock);
		gpu_idx = bridge_gpu_find_locked(&gpu_uuid);
		if (gpu_idx >= 0) {
			gpu_gen = g_bridge_gpus[gpu_idx].gen;
			if (gpu_inc == 0)
				gpu_inc = g_bridge_gpus[gpu_idx].gpu_incarnation;
		}
		mutex_unlock(&g_bridge_lock);
		if (gpu_idx < 0 || gpu_gen == 0)
			return 0x33U; /* NV_ERR_INVALID_OBJECT_PARENT */
		mem_slot = bridge_mem_reserve(h2u(vaSpace), gpu_idx, gpu_gen, &gpu_uuid, gpu_inc);
		if (mem_slot < 0)
			return (mem_slot == -ENODEV) ? 0x33U : 0x51U; /* NV_ERR_INVALID_OBJECT_PARENT / NV_ERR_NO_MEMORY */
		retain_rec = nv_rs_uvm_retain_alloc();
		if (!retain_rec) {
			bridge_mem_release_reserved(mem_slot);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
		cpu_ptr = kvzalloc((size_t)length, GFP_KERNEL);
		if (!cpu_ptr) {
			nv_rs_uvm_retain_free(retain_rec);
			bridge_mem_release_reserved(mem_slot);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
	}
	st = nv_rs_uvm_iface_memory_alloc_fb(h2u(vaSpace), length, gpuPointer, allocInfo);
	if (st == NV_OK) {
		if (mem_slot >= 0 &&
		    !bridge_mem_commit(mem_slot, h2u(vaSpace), *gpuPointer, gpu_idx, gpu_gen,
				       &gpu_uuid, gpu_inc, cpu_ptr, (size_t)length, false,
				       retain_rec)) {
			(void)nv_rs_uvm_iface_memory_free(h2u(vaSpace), *gpuPointer);
			*gpuPointer = 0;
			st = 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
		}
	} else {
		nv_rs_uvm_retain_free(retain_rec);
		bridge_mem_release_reserved(mem_slot);
		kvfree(cpu_ptr);
	}
	UVM_TRACE("MemoryAllocFB(vas=0x%llx, len=0x%llx) -> st=0x%x va=0x%llx",
		  h2u(vaSpace), (u64)length, st, *gpuPointer);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryAllocFB);

NV_STATUS nvUvmInterfaceMemoryAllocSys(uvmGpuAddressSpaceHandle vaSpace,
				       NvLength length,
				       UvmGpuPointer *gpuPointer,
				       UvmGpuAllocInfo *allocInfo)
{
	NV_STATUS st;
	void *cpu_ptr = NULL;
	void *retain_rec = NULL;
	u64 *phys_arr = NULL;
	size_t alloc_sz = 0;
	u64 num_pages = 0;
	u64 i;
	int mem_slot = -1;
	struct nv_rs_bridge_quarantine *q_res = NULL;
	int gpu_idx = -1;
	u64 gpu_gen = 0;
	u64 gpu_inc = 0;
	NvProcessorUuid gpu_uuid;

	if (!gpuPointer || !allocInfo)
		return NV_ERR_INVALID_ARGUMENT;
	if (length > 0) {
		if ((u64)length > (u64)(SIZE_MAX - PAGE_SIZE + 1))
			return NV_ERR_INVALID_ARGUMENT;
		alloc_sz = PAGE_ALIGN((size_t)length);
		if (alloc_sz == 0)
			return NV_ERR_INVALID_ARGUMENT;
		num_pages = (u64)(alloc_sz >> PAGE_SHIFT);
		if (!nv_rs_uvm_bridge_vas_gpu_identity(h2u(vaSpace), gpu_uuid.uuid, &gpu_inc))
			return 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
		mutex_lock(&g_bridge_lock);
		gpu_idx = bridge_gpu_find_locked(&gpu_uuid);
		if (gpu_idx >= 0) {
			gpu_gen = g_bridge_gpus[gpu_idx].gen;
			if (gpu_inc == 0)
				gpu_inc = g_bridge_gpus[gpu_idx].gpu_incarnation;
		}
		mutex_unlock(&g_bridge_lock);
		if (gpu_idx < 0 || gpu_gen == 0)
			return 0x33U; /* NV_ERR_INVALID_OBJECT_PARENT */
		mem_slot = bridge_mem_reserve(h2u(vaSpace), gpu_idx, gpu_gen, &gpu_uuid, gpu_inc);
		if (mem_slot < 0)
			return (mem_slot == -ENODEV) ? 0x33U : 0x51U; /* NV_ERR_INVALID_OBJECT_PARENT / NV_ERR_NO_MEMORY */
		q_res = bridge_quarantine_reserve();
		if (!q_res) {
			bridge_mem_release_reserved(mem_slot);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
		retain_rec = nv_rs_uvm_retain_alloc();
		if (!retain_rec) {
			bridge_quarantine_release_reserved(q_res);
			bridge_mem_release_reserved(mem_slot);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
		cpu_ptr = kvzalloc(alloc_sz, GFP_KERNEL);
		if (!cpu_ptr) {
			nv_rs_uvm_retain_free(retain_rec);
			bridge_quarantine_release_reserved(q_res);
			bridge_mem_release_reserved(mem_slot);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
		phys_arr = kvmalloc_array((size_t)num_pages, sizeof(u64), GFP_KERNEL);
		if (!phys_arr) {
			kvfree(cpu_ptr);
			nv_rs_uvm_retain_free(retain_rec);
			bridge_quarantine_release_reserved(q_res);
			bridge_mem_release_reserved(mem_slot);
			return 0x51U; /* NV_ERR_NO_MEMORY */
		}
		for (i = 0; i < num_pages; i++) {
			void *p = (u8 *)cpu_ptr + (i << PAGE_SHIFT);
			phys_arr[i] = is_vmalloc_addr(p)
				? (u64)PFN_PHYS(vmalloc_to_pfn(p))
				: (u64)virt_to_phys(p);
		}
	}

	st = nv_rs_uvm_iface_memory_alloc_sys(h2u(vaSpace), length, phys_arr, num_pages, gpuPointer, allocInfo);
	kvfree(phys_arr);
	if (st != NV_OK) {
		/* NV_ERR_TIMEOUT (0x65) signals unconfirmed GPU TLB rollback: keep the slot
		 * reservation until checking vas_drained/vas_quarantined atomically under
		 * g_bridge_lock so confirmed VA teardown releases pages immediately instead
		 * of publishing into an already-drained quarantine list. */
		if (st == 0x65U && cpu_ptr) {
			bridge_mem_quarantine_reserved_timeout(mem_slot, q_res, gpu_idx, gpu_gen,
							       &gpu_uuid, gpu_inc, h2u(vaSpace),
							       cpu_ptr, alloc_sz, false,
							       retain_rec);
		} else {
			bridge_mem_release_reserved(mem_slot);
			nv_rs_uvm_retain_free(retain_rec);
			bridge_quarantine_release_reserved(q_res);
			kvfree(cpu_ptr);
		}
		return st;
	}
	bridge_quarantine_release_reserved(q_res);
	if (mem_slot >= 0 &&
	    !bridge_mem_commit(mem_slot, h2u(vaSpace), *gpuPointer, gpu_idx, gpu_gen, &gpu_uuid,
			       gpu_inc, cpu_ptr, alloc_sz, false, retain_rec)) {
		(void)nv_rs_uvm_iface_memory_free(h2u(vaSpace), *gpuPointer);
		*gpuPointer = 0;
		st = 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
	}
	UVM_TRACE("MemoryAllocSys(vas=0x%llx, len=0x%llx) -> st=0x%x va=0x%llx",
		  h2u(vaSpace), (u64)length, st, *gpuPointer);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryAllocSys);

NV_STATUS nvUvmInterfaceGetP2PCaps(uvmGpuDeviceHandle device1,
				   uvmGpuDeviceHandle device2,
				   UvmGpuP2PCapsParams *p2pCapsParams)
{
	return nv_rs_uvm_iface_get_p2p_caps(h2u(device1), h2u(device2), p2pCapsParams);
}
EXPORT_SYMBOL(nvUvmInterfaceGetP2PCaps);

NV_STATUS nvUvmInterfaceGetPmaObject(uvmGpuDeviceHandle device,
				     void **pPma,
				     const UvmPmaStatistics **pPmaPubStats)
{
	u64 pma = 0;
	NV_STATUS st;

	if (!pPma || !pPmaPubStats)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_pma_object(h2u(device), &pma);
	if (st == NV_OK) {
		*pPma = u2h(pma);
		*pPmaPubStats = &g_pma_stats;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetPmaObject);

NV_STATUS nvUvmInterfacePmaRegisterEvictionCallbacks(void *pPma,
						     uvmPmaEvictPagesCallback evictPages,
						     uvmPmaEvictRangeCallback evictRange,
						     void *callbackData)
{
	(void)pPma;
	(void)evictRange;
	(void)callbackData;
	return nv_rs_uvm_iface_pma_register_eviction_callbacks((size_t)(uintptr_t)evictPages);
}
EXPORT_SYMBOL(nvUvmInterfacePmaRegisterEvictionCallbacks);

void nvUvmInterfacePmaUnregisterEvictionCallbacks(void *pPma)
{
	(void)pPma;
	nv_rs_uvm_iface_pma_unregister_eviction_callbacks();
}
EXPORT_SYMBOL(nvUvmInterfacePmaUnregisterEvictionCallbacks);

NV_STATUS nvUvmInterfacePmaAllocPages(void *pPma,
				      NvLength pageCount,
				      NvU64 pageSize,
				      UvmPmaAllocationOptions *pPmaAllocOptions,
				      NvU64 *pPages)
{
	NV_STATUS st = nv_rs_uvm_iface_pma_alloc_pages(h2u(pPma), pageSize, pPages, (size_t)pageCount);

	if (st == NV_OK && pPmaAllocOptions)
		pPmaAllocOptions->numPagesAllocated = pageCount;
	return st;
}
EXPORT_SYMBOL(nvUvmInterfacePmaAllocPages);

NV_STATUS nvUvmInterfacePmaPinPages(void *pPma,
				    NvU64 *pPages,
				    NvLength pageCount,
				    NvU64 pageSize,
				    NvU32 flags)
{
	(void)flags;
	return nv_rs_uvm_iface_pma_pin_pages(h2u(pPma), pPages, (size_t)pageCount, pageSize);
}
EXPORT_SYMBOL(nvUvmInterfacePmaPinPages);

void nvUvmInterfaceMemoryFree(uvmGpuAddressSpaceHandle vaSpace, UvmGpuPointer gpuPointer)
{
	u64 mem_gen = 0;
	int slot = bridge_mem_begin_free(h2u(vaSpace), gpuPointer, &mem_gen);
	NV_STATUS st = nv_rs_uvm_iface_memory_free(h2u(vaSpace), gpuPointer);

	if (st == NV_OK)
		bridge_mem_remove_gen(slot, mem_gen);
	else
		bridge_mem_quarantine_gen(slot, mem_gen);
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryFree);

void nvUvmInterfacePmaFreePages(void *pPma,
				NvU64 *pPages,
				NvLength pageCount,
				NvU64 pageSize,
				NvU32 flags)
{
	u32 st;

	(void)flags;
	st = nv_rs_uvm_iface_pma_free_pages(h2u(pPma), pPages, (size_t)pageCount, pageSize);
	if (st != NV_OK)
		pr_warn_ratelimited("nvidia_rs_uvm_bridge: PmaFreePages failed: status=0x%x count=%llu page_size=0x%llx\n",
				    st, (unsigned long long)pageCount,
				    (unsigned long long)pageSize);
}
EXPORT_SYMBOL(nvUvmInterfacePmaFreePages);

NV_STATUS nvUvmInterfaceMemoryCpuMap(uvmGpuAddressSpaceHandle vaSpace,
				     UvmGpuPointer gpuPointer,
				     NvLength length,
				     void **cpuPtr,
				     NvU64 pageSize)
{
	enum bridge_mem_lookup_state pre_state, post_state;
	u64 ptr_val = 0;
	NV_STATUS st;
	void *real_ptr = NULL;

	(void)pageSize;
	if (!cpuPtr)
		return NV_ERR_INVALID_ARGUMENT;
	pre_state = bridge_mem_lookup_for_cpu_map(h2u(vaSpace), gpuPointer, NULL);
	if (pre_state == BRIDGE_MEM_UNAVAILABLE)
		return 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
	st = nv_rs_uvm_iface_memory_cpu_map(h2u(vaSpace), gpuPointer, length, &ptr_val);
	if (st == NV_OK) {
		post_state = bridge_mem_lookup_for_cpu_map(h2u(vaSpace), gpuPointer, &real_ptr);
		if (post_state == BRIDGE_MEM_LIVE) {
			*cpuPtr = real_ptr;
		} else if (post_state == BRIDGE_MEM_UNAVAILABLE ||
			   pre_state == BRIDGE_MEM_LIVE) {
			/* Pending-free, quarantined, or concurrently freed sysmem record:
			 * never fall through to u2h(ptr_val) (which is a GPU VA). */
			return 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
		} else {
			/* FB allocation (not tracked in g_bridge_mems). */
			*cpuPtr = u2h(ptr_val);
		}
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryCpuMap);

void nvUvmInterfaceMemoryCpuUnMap(uvmGpuAddressSpaceHandle vaSpace, void *cpuPtr)
{
	(void)nv_rs_uvm_iface_memory_cpu_unmap(h2u(vaSpace), h2u(cpuPtr));
}
EXPORT_SYMBOL(nvUvmInterfaceMemoryCpuUnMap);

NV_STATUS nvUvmInterfaceTsgAllocate(uvmGpuAddressSpaceHandle vaSpace,
				    const UvmGpuTsgAllocParams *allocParams,
				    uvmGpuTsgHandle *tsg)
{
	u64 h = 0;
	NV_STATUS st;

	if (!allocParams || !tsg)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_tsg_allocate(h2u(vaSpace), allocParams, &h);
	if (st == NV_OK) {
		u64 gpu_gen = 0;
		u64 gpu_inc = 0;
		NvProcessorUuid gpu_uuid;
		bool has_uuid = false;
		int gpu_idx = bridge_handle_map_get_full(g_bridge_vas, NV_RS_BRIDGE_MAX_VAS,
							 h2u(vaSpace), &gpu_gen, &gpu_uuid,
							 &has_uuid, &gpu_inc);

		if (!bridge_handle_map_set(g_bridge_tsgs, NV_RS_BRIDGE_MAX_TSGS, h, h2u(vaSpace),
					   gpu_idx, gpu_gen, has_uuid ? &gpu_uuid : NULL,
					   gpu_inc)) {
			(void)nv_rs_uvm_iface_tsg_destroy(h);
			return (gpu_idx < 0 || gpu_gen == 0) ? 0x33U : 0x51U;
		}
		*tsg = (uvmGpuTsgHandle)u2h(h);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceTsgAllocate);

void nvUvmInterfaceTsgDestroy(uvmGpuTsgHandle tsg)
{
	NV_STATUS st = nv_rs_uvm_iface_tsg_destroy(h2u(tsg));

	if (st == NV_OK || st == 0x65U) {
		bridge_handle_map_del(g_bridge_tsgs, NV_RS_BRIDGE_MAX_TSGS, h2u(tsg));
		bridge_chan_release_tsg(h2u(tsg));
	}
}
EXPORT_SYMBOL(nvUvmInterfaceTsgDestroy);

NV_STATUS nvUvmInterfaceChannelAllocate(const uvmGpuTsgHandle tsg,
					const UvmGpuChannelAllocParams *allocParams,
					uvmGpuChannelHandle *channel,
					UvmGpuChannelInfo *channelInfo)
{
	u64 h = 0, bar0_vaddr = 0;
	u32 hw_runlist = 1, hw_chid = 0, host_class = 0xc36fU;
	NV_STATUS st;
	void *userd_cpu = NULL, *gpfifo_cpu = NULL;
	void *userd_retain = NULL, *gpfifo_retain = NULL;
	size_t userd_sz = PAGE_SIZE;
	size_t gpfifo_raw, gpfifo_sz, entries;
	u64 userd_phys, gpfifo_phys;
	int chan_slot;
	struct nv_rs_bridge_quarantine *q_userd = NULL, *q_gpfifo = NULL;
	int gpu_idx;
	u64 gpu_gen = 0;
	u64 gpu_inc = 0;
	NvProcessorUuid gpu_uuid;
	struct nv_rs_bridge_chan *bc;

	if (!allocParams || !channel || !channelInfo)
		return NV_ERR_INVALID_ARGUMENT;
	entries = allocParams->numGpFifoEntries ? (size_t)allocParams->numGpFifoEntries : 1;
	if (check_mul_overflow(entries, sizeof(UvmGpuPointer), &gpfifo_raw) ||
	    gpfifo_raw > SIZE_MAX - PAGE_SIZE + 1)
		return NV_ERR_INVALID_ARGUMENT;
	gpfifo_sz = PAGE_ALIGN(gpfifo_raw);
	if (gpfifo_sz == 0)
		return NV_ERR_INVALID_ARGUMENT;
	if (!nv_rs_uvm_bridge_tsg_gpu_identity(h2u(tsg), gpu_uuid.uuid, &gpu_inc))
		return 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
	mutex_lock(&g_bridge_lock);
	gpu_idx = bridge_gpu_find_locked(&gpu_uuid);
	if (gpu_idx >= 0) {
		gpu_gen = g_bridge_gpus[gpu_idx].gen;
		if (gpu_inc == 0)
			gpu_inc = g_bridge_gpus[gpu_idx].gpu_incarnation;
	}
	mutex_unlock(&g_bridge_lock);
	if (gpu_idx < 0 || gpu_gen == 0)
		return 0x33U; /* NV_ERR_INVALID_OBJECT_PARENT */
	chan_slot = bridge_chan_reserve(gpu_idx, gpu_gen, &gpu_uuid, gpu_inc);
	if (chan_slot < 0)
		return (chan_slot == -ENODEV) ? 0x33U : 0x51U; /* NV_ERR_INVALID_OBJECT_PARENT / NV_ERR_NO_MEMORY */
	q_userd = bridge_quarantine_reserve();
	q_gpfifo = bridge_quarantine_reserve();
	if (!q_userd || !q_gpfifo) {
		bridge_quarantine_release_reserved(q_userd);
		bridge_quarantine_release_reserved(q_gpfifo);
		bridge_chan_release_reserved(chan_slot);
		return 0x51U; /* NV_ERR_NO_MEMORY */
	}
	userd_retain = nv_rs_uvm_retain_alloc();
	gpfifo_retain = nv_rs_uvm_retain_alloc();
	if (!userd_retain || !gpfifo_retain) {
		nv_rs_uvm_retain_free(userd_retain);
		nv_rs_uvm_retain_free(gpfifo_retain);
		bridge_quarantine_release_reserved(q_userd);
		bridge_quarantine_release_reserved(q_gpfifo);
		bridge_chan_release_reserved(chan_slot);
		return 0x51U; /* NV_ERR_NO_MEMORY */
	}
	userd_cpu = alloc_pages_exact(userd_sz, GFP_KERNEL | __GFP_ZERO);
	gpfifo_cpu = alloc_pages_exact(gpfifo_sz, GFP_KERNEL | __GFP_ZERO);
	if (!userd_cpu || !gpfifo_cpu) {
		if (userd_cpu)
			free_pages_exact(userd_cpu, userd_sz);
		if (gpfifo_cpu)
			free_pages_exact(gpfifo_cpu, gpfifo_sz);
		nv_rs_uvm_retain_free(userd_retain);
		nv_rs_uvm_retain_free(gpfifo_retain);
		bridge_quarantine_release_reserved(q_userd);
		bridge_quarantine_release_reserved(q_gpfifo);
		bridge_chan_release_reserved(chan_slot);
		return 0x51U; /* NV_ERR_NO_MEMORY */
	}
	userd_phys = (u64)virt_to_phys(userd_cpu);
	gpfifo_phys = (u64)virt_to_phys(gpfifo_cpu);

	st = nv_rs_uvm_iface_channel_allocate(h2u(tsg), allocParams, userd_phys, gpfifo_phys,
					      gpfifo_sz, &h, &hw_runlist, &hw_chid, &bar0_vaddr,
					      &host_class);
	if (st != NV_OK) {
		bool slot_frozen = false;

		mutex_lock(&g_bridge_lock);
		if (chan_slot >= 0 && chan_slot < NV_RS_BRIDGE_MAX_CHANNELS &&
		    g_bridge_chans[chan_slot].used && g_bridge_chans[chan_slot].reserved)
			slot_frozen = g_bridge_chans[chan_slot].permanently_frozen;
		mutex_unlock(&g_bridge_lock);
		bridge_chan_release_reserved(chan_slot);
		/* NV_ERR_TIMEOUT (0x65) signals unconfirmed GPFIFO TLB/bind rollback: retain
		 * backing in quarantine rather than releasing pages while GPU PTEs may remain. */
		if (st == 0x65U) {
			bool frozen = bridge_entry_is_frozen_locked(slot_frozen, true, &gpu_uuid,
								    gpu_inc);
			bridge_quarantine_commit(q_userd, gpu_idx, gpu_gen, &gpu_uuid, gpu_inc, 0,
						 userd_cpu, userd_sz, true, frozen, userd_retain);
			bridge_quarantine_commit(q_gpfifo, gpu_idx, gpu_gen, &gpu_uuid, gpu_inc, 0,
						 gpfifo_cpu, gpfifo_sz, true, frozen,
						 gpfifo_retain);
		} else {
			nv_rs_uvm_retain_free(userd_retain);
			nv_rs_uvm_retain_free(gpfifo_retain);
			bridge_quarantine_release_reserved(q_userd);
			bridge_quarantine_release_reserved(q_gpfifo);
			free_pages_exact(userd_cpu, userd_sz);
			free_pages_exact(gpfifo_cpu, gpfifo_sz);
		}
		return st;
	}
	{
		bool pci_retired = false;

		bc = bridge_chan_commit(chan_slot, gpu_idx, gpu_gen, &gpu_uuid, gpu_inc,
					h2u(tsg), h, userd_cpu, userd_sz, userd_retain, gpfifo_cpu,
					gpfifo_sz, gpfifo_retain, &pci_retired);
		if (!bc) {
			/* A concurrent TSG destroy or PCI attachment retirement won before this
			 * channel could be published. Destroy the Rust channel and infallibly
			 * quarantine or free both DMA buffers. */
			NV_STATUS dst = nv_rs_uvm_iface_channel_destroy(h);
			bool frozen = bridge_entry_is_frozen_locked(false, true, &gpu_uuid, gpu_inc);

			if (pci_retired || frozen || dst == 0x65U ||
			    nv_rs_uvm_bridge_channel_is_retained(h)) {
				bridge_quarantine_commit(q_userd, gpu_idx, gpu_gen, &gpu_uuid,
							 gpu_inc, 0, userd_cpu, userd_sz, true,
							 frozen, userd_retain);
				bridge_quarantine_commit(q_gpfifo, gpu_idx, gpu_gen, &gpu_uuid,
							 gpu_inc, 0, gpfifo_cpu, gpfifo_sz, true,
							 frozen, gpfifo_retain);
				return (pci_retired && !frozen && dst != 0x65U) ? 0x33U : 0x65U;
			}
			nv_rs_uvm_retain_free(userd_retain);
			nv_rs_uvm_retain_free(gpfifo_retain);
			bridge_quarantine_release_reserved(q_userd);
			bridge_quarantine_release_reserved(q_gpfifo);
			free_pages_exact(userd_cpu, userd_sz);
			free_pages_exact(gpfifo_cpu, gpfifo_sz);
			return 0x33U; /* NV_ERR_INVALID_OBJECT_HANDLE */
		}
	}
	bridge_quarantine_release_reserved(q_userd);
	bridge_quarantine_release_reserved(q_gpfifo);
	memset(channelInfo, 0, sizeof(*channelInfo));
	channelInfo->gpGet = (volatile unsigned *)((u8 *)userd_cpu + 0x88);
	channelInfo->gpPut = (volatile unsigned *)((u8 *)userd_cpu + 0x8c);
	channelInfo->gpFifoEntries = (UvmGpuPointer *)gpfifo_cpu;
	channelInfo->numGpFifoEntries = allocParams->numGpFifoEntries;
	channelInfo->channelClassNum = host_class;
	channelInfo->errorNotifier = &bc->error_notifier;
	channelInfo->hwRunlistId = hw_runlist;
	channelInfo->hwChannelId = hw_chid;
	/* Pre-Volta (Maxwell 0xa16f/0xb06f, Pascal 0xc06f) has no BAR0 + 0x810090
	 * usermode doorbell (kfifoGetUsermodeDoorbell_GM107 -> NV_ERR_NOT_SUPPORTED);
	 * leave workSubmissionOffset NULL and workSubmissionToken 0 so UVM submits
	 * via USERD GP_PUT. Volta+ (0xc36f+) keeps the BAR0 + 0x810090 doorbell. */
	if (host_class >= 0xc36fU) {
		channelInfo->workSubmissionOffset = (bar0_vaddr != 0)
			? (volatile NvU32 *)((u8 *)(uintptr_t)bar0_vaddr + 0x810090)
			: &bc->work_submit;
		channelInfo->workSubmissionToken = hw_chid;
	}
	{
		bool force_quarantine = false;

		if (!bridge_chan_finish_publish(bc, h, bar0_vaddr, &force_quarantine)) {
			NV_STATUS dst = nv_rs_uvm_iface_channel_destroy(h);

			*channel = NULL;
			memset(channelInfo, 0, sizeof(*channelInfo));
			bridge_chan_release(h, force_quarantine || dst == 0x65U);
			return (force_quarantine || dst == 0x65U ||
				nv_rs_uvm_bridge_channel_is_retained(h))
				? 0x65U
				: 0x33U;
		}
	}
	*channel = (uvmGpuChannelHandle)u2h(h);
	UVM_TRACE("ChannelAllocate(tsg=0x%llx, ch=0x%llx, rl=%u, chid=%u, cls=0x%x) -> st=0x%x",
		  h2u(tsg), h, hw_runlist, hw_chid, host_class, st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceChannelAllocate);

void nvUvmInterfaceChannelDestroy(uvmGpuChannelHandle channel)
{
	NV_STATUS st;

	UVM_TRACE("ChannelDestroy(ch=0x%llx)", h2u(channel));
	st = nv_rs_uvm_iface_channel_destroy(h2u(channel));
	bridge_chan_release(h2u(channel), st == 0x65U);
}
EXPORT_SYMBOL(nvUvmInterfaceChannelDestroy);

NV_STATUS nvUvmInterfaceQueryCaps(uvmGpuDeviceHandle device, UvmGpuCaps *caps)
{
	return nv_rs_uvm_iface_query_caps(h2u(device), caps);
}
EXPORT_SYMBOL(nvUvmInterfaceQueryCaps);

NV_STATUS nvUvmInterfaceQueryCopyEnginesCaps(uvmGpuDeviceHandle device, UvmGpuCopyEnginesCaps *caps)
{
	return nv_rs_uvm_iface_query_copy_engines_caps(h2u(device), caps);
}
EXPORT_SYMBOL(nvUvmInterfaceQueryCopyEnginesCaps);

NV_STATUS nvUvmInterfaceGetGpuInfo(const NvProcessorUuid *gpuUuid,
				   const UvmGpuClientInfo *pGpuClientInfo,
				   UvmGpuInfo *pGpuInfo)
{
	if (!gpuUuid || !pGpuClientInfo || !pGpuInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_get_gpu_info(gpuUuid->uuid, pGpuClientInfo, pGpuInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetGpuInfo);

NV_STATUS nvUvmInterfaceServiceDeviceInterruptsRM(uvmGpuDeviceHandle device)
{
	return nv_rs_uvm_iface_service_device_interrupts_rm(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceServiceDeviceInterruptsRM);

NV_STATUS nvUvmInterfaceSetPageDirectory(uvmGpuAddressSpaceHandle vaSpace,
					 NvU64 physAddress,
					 unsigned numEntries,
					 NvBool bVidMemAperture,
					 NvU32 pasid,
					 NvU64 *dmaAddress)
{
	NV_STATUS st = nv_rs_uvm_iface_set_page_directory(h2u(vaSpace), physAddress, numEntries,
							  !!bVidMemAperture, pasid, dmaAddress);

	UVM_TRACE("SetPageDirectory(vas=0x%llx, phys=0x%llx, n=%u, vid=%u) -> st=0x%x",
		  h2u(vaSpace), physAddress, numEntries, (unsigned)bVidMemAperture, st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceSetPageDirectory);

NV_STATUS nvUvmInterfaceUnsetPageDirectory(uvmGpuAddressSpaceHandle vaSpace)
{
	return nv_rs_uvm_iface_unset_page_directory(h2u(vaSpace));
}
EXPORT_SYMBOL(nvUvmInterfaceUnsetPageDirectory);

NV_STATUS nvUvmInterfaceDupAllocation(uvmGpuAddressSpaceHandle srcVaSpace,
				      NvU64 srcAddress,
				      uvmGpuAddressSpaceHandle dstVaSpace,
				      NvU64 dstVaAlignment,
				      NvU64 *dstAddress)
{
	return nv_rs_uvm_iface_dup_allocation(h2u(srcVaSpace), srcAddress, h2u(dstVaSpace),
					      dstVaAlignment, dstAddress);
}
EXPORT_SYMBOL(nvUvmInterfaceDupAllocation);

NV_STATUS nvUvmInterfaceDupMemory(uvmGpuDeviceHandle device,
				  NvHandle hClient,
				  NvHandle hPhysMemory,
				  NvHandle *hDupMemory,
				  UvmGpuMemoryInfo *pGpuMemoryInfo)
{
	NV_STATUS st;
	u32 kind = 0;
	u8 sysmem = 0, dev_desc = 1, contig = 0;
	u64 page_size = 4096, phys_addr = 0, size = 0;
	u8 uuid[16] = { 0 };

	if (!hDupMemory)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_dup_memory(h2u(device), hClient, hPhysMemory, hDupMemory,
					&kind, &sysmem, &dev_desc, &contig,
					&page_size, &phys_addr, &size, uuid);
	if (st == NV_OK && pGpuMemoryInfo) {
		memset(pGpuMemoryInfo, 0, sizeof(*pGpuMemoryInfo));
		pGpuMemoryInfo->kind = kind;
		pGpuMemoryInfo->sysmem = sysmem;
		pGpuMemoryInfo->egm = 0;
		pGpuMemoryInfo->deviceDescendant = dev_desc;
		pGpuMemoryInfo->pageSize = page_size;
		pGpuMemoryInfo->contig = contig;
		pGpuMemoryInfo->physAddr = phys_addr;
		pGpuMemoryInfo->size = size;
		memcpy(pGpuMemoryInfo->uuid.uuid, uuid, 16);
	}
	UVM_TRACE("DupMemory(dev=0x%llx, cli=0x%x, mem=0x%x) -> st=0x%x dup=0x%x sys=%u sz=0x%llx phys=0x%llx",
		  h2u(device), hClient, hPhysMemory, st, st == NV_OK ? *hDupMemory : 0U,
		  (unsigned)sysmem, size, phys_addr);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceDupMemory);

NV_STATUS nvUvmInterfaceFreeDupedHandle(uvmGpuDeviceHandle device, NvHandle hPhysHandle)
{
	return nv_rs_uvm_iface_free_duped_handle(h2u(device), hPhysHandle);
}
EXPORT_SYMBOL(nvUvmInterfaceFreeDupedHandle);

NV_STATUS nvUvmInterfaceGetFbInfo(uvmGpuDeviceHandle device, UvmGpuFbInfo *fbInfo)
{
	return nv_rs_uvm_iface_get_fb_info(h2u(device), fbInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetFbInfo);

NV_STATUS nvUvmInterfaceGetEccInfo(uvmGpuDeviceHandle device, UvmGpuEccInfo *eccInfo)
{
	return nv_rs_uvm_iface_get_ecc_info(h2u(device), eccInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetEccInfo);

NV_STATUS nvUvmInterfaceOwnPageFaultIntr(uvmGpuDeviceHandle device, NvBool bOwnInterrupts)
{
	return nv_rs_uvm_iface_own_page_fault_intr(h2u(device), !!bOwnInterrupts);
}
EXPORT_SYMBOL(nvUvmInterfaceOwnPageFaultIntr);

NV_STATUS nvUvmInterfaceInitFaultInfo(uvmGpuDeviceHandle device, UvmGpuFaultInfo *pFaultInfo)
{
	u32 rep_sz = 0, non_rep_sz = 0, handle = 0;
	u64 bar0_vaddr = 0, ring_cpu = 0, gpu_gen = 0, gpu_inc = 0;
	int gpu_idx;
	NV_STATUS st;

	if (!pFaultInfo)
		return NV_ERR_INVALID_ARGUMENT;
	gpu_idx = bridge_handle_map_get_full(g_bridge_devs, NV_RS_BRIDGE_MAX_DEVS,
					     h2u(device), &gpu_gen, NULL, NULL, &gpu_inc);
	st = nv_rs_uvm_iface_init_fault_info(h2u(device), &rep_sz, &non_rep_sz,
					     &bar0_vaddr, &ring_cpu, &handle);
	if (st == NV_OK) {
		memset(pFaultInfo, 0, sizeof(*pFaultInfo));
		if (bar0_vaddr != 0) {
			u8 *bar0 = (u8 *)(uintptr_t)bar0_vaddr;

			bridge_gpu_set_bar0(gpu_idx, gpu_gen, gpu_inc, bar0_vaddr);
			/* Exact GV100 register mappings verified via REA _nv040801rm
			 * (kmmufaultbufferGetRegisterMappings_GV100). */
			pFaultInfo->replayable.pFaultBufferGet = (volatile NvU32 *)(bar0 + 0x100e40);
			pFaultInfo->replayable.pFaultBufferPut = (volatile NvU32 *)(bar0 + 0x100e44);
			pFaultInfo->replayable.pFaultBufferInfo = NULL;
			pFaultInfo->replayable.pPmcIntr = (volatile NvU32 *)(bar0 + 0x100a20);
			pFaultInfo->replayable.pPmcIntrEnSet = (volatile NvU32 *)(bar0 + 0x100a2c);
			pFaultInfo->replayable.pPmcIntrEnClear = (volatile NvU32 *)(bar0 + 0x100a34);
			pFaultInfo->replayable.pPrefetchCtrl = (volatile NvU32 *)(bar0 + 0x100cf8);
			pFaultInfo->replayable.replayableFaultMask = 0x08000000U;
			pFaultInfo->nonReplayable.pFaultBufferPut = (volatile NvU32 *)(bar0 + 0x100e30);
		}
		pFaultInfo->replayable.bufferAddress = (void *)(uintptr_t)ring_cpu;
		pFaultInfo->replayable.bufferSize = rep_sz;
		pFaultInfo->nonReplayable.bufferSize = non_rep_sz;
		pFaultInfo->faultBufferHandle = handle;
		pFaultInfo->pDevice = (struct Device *)device;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceInitFaultInfo);

NV_STATUS nvUvmInterfaceInitAccessCntrInfo(uvmGpuDeviceHandle device,
					   UvmGpuAccessCntrInfo *pAccessCntrInfo,
					   NvU32 accessCntrIndex)
{
	(void)accessCntrIndex;
	return nv_rs_uvm_iface_init_access_cntr_info(h2u(device), pAccessCntrInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceInitAccessCntrInfo);

NV_STATUS nvUvmInterfaceEnableAccessCntr(uvmGpuDeviceHandle device,
					 UvmGpuAccessCntrInfo *pAccessCntrInfo,
					 const UvmGpuAccessCntrConfig *pAccessCntrConfig)
{
	if (!pAccessCntrInfo || !pAccessCntrConfig)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_enable_access_cntr(h2u(device),
						  pAccessCntrInfo->accessCntrBufferHandle,
						  pAccessCntrConfig);
}
EXPORT_SYMBOL(nvUvmInterfaceEnableAccessCntr);

NV_STATUS nvUvmInterfaceDestroyFaultInfo(uvmGpuDeviceHandle device, UvmGpuFaultInfo *pFaultInfo)
{
	(void)pFaultInfo;
	return nv_rs_uvm_iface_destroy_fault_info(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceDestroyFaultInfo);

NV_STATUS nvUvmInterfaceHasPendingNonReplayableFaults(UvmGpuFaultInfo *pFaultInfo,
						      NvBool *hasPendingFaults)
{
	bool pending = false;
	NV_STATUS st;

	if (!pFaultInfo || !hasPendingFaults)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_has_pending_non_replayable_faults(h2u(pFaultInfo->pDevice), &pending);
	if (st == NV_OK)
		*hasPendingFaults = pending ? 1 : 0;
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceHasPendingNonReplayableFaults);

NV_STATUS nvUvmInterfaceGetNonReplayableFaults(UvmGpuFaultInfo *pFaultInfo,
					       void *pFaultBuffer,
					       NvU32 *numFaults)
{
	(void)pFaultBuffer;
	if (!pFaultInfo || !numFaults)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_get_non_replayable_faults(h2u(pFaultInfo->pDevice), numFaults);
}
EXPORT_SYMBOL(nvUvmInterfaceGetNonReplayableFaults);

NV_STATUS nvUvmInterfaceFlushReplayableFaultBuffer(UvmGpuFaultInfo *pFaultInfo, NvBool bCopyAndFlush)
{
	(void)bCopyAndFlush;
	if (!pFaultInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_flush_replayable_fault_buffer(h2u(pFaultInfo->pDevice));
}
EXPORT_SYMBOL(nvUvmInterfaceFlushReplayableFaultBuffer);

NV_STATUS nvUvmInterfaceTogglePrefetchFaults(UvmGpuFaultInfo *pFaultInfo, NvBool bEnable)
{
	if (!pFaultInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_toggle_prefetch_faults(h2u(pFaultInfo->pDevice), !!bEnable);
}
EXPORT_SYMBOL(nvUvmInterfaceTogglePrefetchFaults);

NV_STATUS nvUvmInterfaceDestroyAccessCntrInfo(uvmGpuDeviceHandle device,
					      UvmGpuAccessCntrInfo *pAccessCntrInfo)
{
	if (!pAccessCntrInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_destroy_access_cntr_info(h2u(device),
							pAccessCntrInfo->accessCntrBufferHandle);
}
EXPORT_SYMBOL(nvUvmInterfaceDestroyAccessCntrInfo);

NV_STATUS nvUvmInterfaceDisableAccessCntr(uvmGpuDeviceHandle device,
					  UvmGpuAccessCntrInfo *pAccessCntrInfo)
{
	if (!pAccessCntrInfo)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_disable_access_cntr(h2u(device),
						   pAccessCntrInfo->accessCntrBufferHandle);
}
EXPORT_SYMBOL(nvUvmInterfaceDisableAccessCntr);

/*
 * Access-bits buffer interface (R620 nv_gpu_ops.c:nvGpuOpsAccessBitsBufAlloc/Free/Dump).
 * Wired to Rust UvmInterfaceRegistry NVC763 access-bits state machine (AGGREGATE/DIFF/CURRENT).
 */
NV_STATUS nvUvmInterfaceAccessBitsBufAlloc(uvmGpuDeviceHandle device,
					   UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo)
{
	u64 handle = 0;
	u8 dirty = 0;
	u32 gran = 0;
	NV_STATUS st;

	if (!device || !pAccessBitsInfo)
		return NV_ERR_INVALID_ARGUMENT;
	pAccessBitsInfo->accessBitsBufferHandle = 0;
	st = nv_rs_uvm_iface_access_bits_buf_alloc(h2u(device), &handle,
						   &dirty, &gran,
						   pAccessBitsInfo->enabledMask);
	if (st != NV_OK)
		return st;
	pAccessBitsInfo->accessBitsBufferHandle = (NvHandle)handle;
	pAccessBitsInfo->bDirtyBits = dirty;
	pAccessBitsInfo->granularity = gran;
	memset(pAccessBitsInfo->currentBits, 0, sizeof(pAccessBitsInfo->currentBits));
	return NV_OK;
}
EXPORT_SYMBOL(nvUvmInterfaceAccessBitsBufAlloc);

NV_STATUS nvUvmInterfaceAccessBitsBufFree(uvmGpuDeviceHandle device,
					  UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo)
{
	NV_STATUS st;

	if (!device || !pAccessBitsInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_access_bits_buf_free(h2u(device),
						  pAccessBitsInfo->accessBitsBufferHandle);
	if (st == NV_OK)
		pAccessBitsInfo->accessBitsBufferHandle = 0;
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceAccessBitsBufFree);

NV_STATUS nvUvmInterfaceAccessBitsDump(uvmGpuDeviceHandle device,
				       UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo,
				       UVM_ACCESS_BITS_DUMP_MODE mode)
{
	if (!device || !pAccessBitsInfo || (unsigned int)mode > UVM_ACCESS_BITS_DUMP_MODE_CURRENT)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_access_bits_buf_dump(h2u(device),
						    pAccessBitsInfo->accessBitsBufferHandle,
						    (u32)mode,
						    pAccessBitsInfo->currentBits,
						    NULL);
}
EXPORT_SYMBOL(nvUvmInterfaceAccessBitsDump);

/*
 * 620 event registration. Stock (seen): NULL -> NV_ERR_INVALID_ARGUMENT; a
 * second registration -> NV_ERR_IN_USE; otherwise store the pointer. Here the
 * events are mapped onto the existing 580-style callback path (startDevice and
 * stopDevice are absent from UvmEventsLinux, left NULL; inferred equivalent).
 */
static DEFINE_MUTEX(g_uvm_events_lock);
static bool g_uvm_events_registered;

NV_STATUS nvUvmInterfaceRegisterUvmEvents(struct UvmEventsLinux *importedEvents)
{
	struct UvmOpsUvmEvents ops;
	NV_STATUS st;

	if (!importedEvents)
		return NV_ERR_INVALID_ARGUMENT;
	mutex_lock(&g_uvm_events_lock);
	if (g_uvm_events_registered) {
		mutex_unlock(&g_uvm_events_lock);
		return NV_ERR_IN_USE;
	}
	memset(&ops, 0, sizeof(ops));
	ops.isrTopHalf = importedEvents->isrTopHalf;
	ops.suspend = importedEvents->suspend;
	ops.resume = importedEvents->resume;
	ops.drainP2P = importedEvents->drainP2P;
	ops.resumeP2P = importedEvents->resumeP2P;
	st = nvUvmInterfaceRegisterUvmCallbacks(&ops);
	if (st == NV_OK)
		g_uvm_events_registered = true;
	mutex_unlock(&g_uvm_events_lock);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRegisterUvmEvents);

void nvUvmInterfaceDeRegisterUvmEvents(void)
{
	mutex_lock(&g_uvm_events_lock);
	nvUvmInterfaceDeRegisterUvmOps();
	g_uvm_events_registered = false;
	mutex_unlock(&g_uvm_events_lock);
}
EXPORT_SYMBOL(nvUvmInterfaceDeRegisterUvmEvents);

NV_STATUS nvUvmInterfaceGetNvlinkInfo(uvmGpuDeviceHandle device, UvmGpuNvlinkInfo *nvlinkInfo)
{
	return nv_rs_uvm_iface_get_nvlink_info(h2u(device), nvlinkInfo);
}
EXPORT_SYMBOL(nvUvmInterfaceGetNvlinkInfo);

NV_STATUS nvUvmInterfaceP2pObjectCreate(uvmGpuDeviceHandle device1,
					uvmGpuDeviceHandle device2,
					NvHandle *hP2pObject)
{
	return nv_rs_uvm_iface_p2p_object_create(h2u(device1), h2u(device2), hP2pObject);
}
EXPORT_SYMBOL(nvUvmInterfaceP2pObjectCreate);

void nvUvmInterfaceP2pObjectDestroy(uvmGpuSessionHandle session, NvHandle hP2pObject)
{
	(void)nv_rs_uvm_iface_p2p_object_destroy(h2u(session), hP2pObject);
}
EXPORT_SYMBOL(nvUvmInterfaceP2pObjectDestroy);

NV_STATUS nvUvmInterfaceGetExternalAllocPtes(uvmGpuAddressSpaceHandle vaSpace,
					     NvHandle hDupedMemory,
					     NvU64 offset,
					     NvU64 size,
					     UvmGpuExternalMappingInfo *gpuExternalMappingInfo)
{
	u64 num_written = 0, num_remaining = 0;
	NV_STATUS st;

	if (!gpuExternalMappingInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_external_alloc_ptes(h2u(vaSpace), hDupedMemory, offset, size,
						     (u32)gpuExternalMappingInfo->cachingType,
						     (u32)gpuExternalMappingInfo->mappingType,
						     (u32)gpuExternalMappingInfo->formatType,
						     gpuExternalMappingInfo->mappingPageSize,
						     gpuExternalMappingInfo->pteBuffer,
						     gpuExternalMappingInfo->pteBufferSize,
						     &num_written, &num_remaining);
	if (st == NV_OK) {
		gpuExternalMappingInfo->numWrittenPtes = num_written;
		gpuExternalMappingInfo->numRemainingPtes = num_remaining;
		gpuExternalMappingInfo->pteSize = sizeof(NvU64);
		gpuExternalMappingInfo->bNeedL2InvalidateAtUnmap = 0;
	}
	UVM_TRACE("GetExternalAllocPtes(vas=0x%llx, dup=0x%x, off=0x%llx, sz=0x%llx) -> st=0x%x w=%llu r=%llu",
		  h2u(vaSpace), hDupedMemory, offset, size, st, num_written, num_remaining);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetExternalAllocPtes);

NV_STATUS nvUvmInterfaceGetExternalAllocPhysAddrs(uvmGpuAddressSpaceHandle vaSpace,
						  NvHandle hDupedMemory,
						  NvU64 offset,
						  NvU64 size,
						  UvmGpuExternalPhysAddrInfo *gpuExternalPhysAddrInfo)
{
	u64 num_written = 0, num_remaining = 0;
	NV_STATUS st;

	if (!gpuExternalPhysAddrInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_external_alloc_phys_addrs(h2u(vaSpace), hDupedMemory, offset, size,
							   gpuExternalPhysAddrInfo->mappingPageSize,
							   gpuExternalPhysAddrInfo->physAddrBuffer,
							   gpuExternalPhysAddrInfo->physAddrBufferSize,
							   &num_written, &num_remaining);
	if (st == NV_OK) {
		gpuExternalPhysAddrInfo->numWrittenPhysAddrs = num_written;
		gpuExternalPhysAddrInfo->numRemainingPhysAddrs = num_remaining;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetExternalAllocPhysAddrs);

NV_STATUS nvUvmInterfaceRetainChannel(uvmGpuAddressSpaceHandle vaSpace,
				      NvHandle hClient,
				      NvHandle hChannel,
				      void **retainedChannel,
				      UvmGpuChannelInstanceInfo *channelInstanceInfo)
{
	u64 h = 0, inst_base = 0, ctx_vram = 0, ctx_size = 0;
	u32 runlist = 0, chid = 0, tsg_id = 0, engine_type = 1;
	u8 uuid[16] = { 0 };
	NV_STATUS st;

	if (!retainedChannel || !channelInstanceInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_retain_channel(h2u(vaSpace), hClient, hChannel, &h,
					    &inst_base, &runlist, &chid, &tsg_id,
					    &engine_type, &ctx_vram, &ctx_size, uuid);
	if (st == NV_OK) {
		*retainedChannel = u2h(h);
		memset(channelInstanceInfo, 0, sizeof(*channelInstanceInfo));
		channelInstanceInfo->base = inst_base;
		channelInstanceInfo->sysmem = 0;
		channelInstanceInfo->runlistId = runlist;
		channelInstanceInfo->chId = chid;
		channelInstanceInfo->bInSubctx = 0;
		channelInstanceInfo->subctxId = 0;
		channelInstanceInfo->bTsgChannel = 1;
		channelInstanceInfo->tsgId = tsg_id;
		channelInstanceInfo->tsgMaxSubctxCount = 64;
		channelInstanceInfo->channelEngineType = engine_type;
		if (ctx_vram != 0 && ctx_size != 0) {
			UvmGpuChannelResourceInfo *r = &channelInstanceInfo->resourceInfo[0];

			r->resourceDescriptor = (NvP64)(uintptr_t)ctx_vram;
			r->resourceId = 0;
			r->alignment = 4096;
			r->resourceInfo.kind = 0;
			r->resourceInfo.sysmem = 0;
			r->resourceInfo.egm = 0;
			r->resourceInfo.deviceDescendant = 1;
			r->resourceInfo.pageSize = 4096;
			r->resourceInfo.contig = 1;
			r->resourceInfo.physAddr = ctx_vram;
			r->resourceInfo.size = ctx_size;
			memcpy(r->resourceInfo.uuid.uuid, uuid, 16);
			channelInstanceInfo->resourceCount = 1;
		}
	}
	UVM_TRACE("RetainChannel(vas=0x%llx, cli=0x%x, ch=0x%x) -> st=0x%x h=0x%llx inst=0x%llx rl=%u chid=%u ctx=0x%llx/0x%llx",
		  h2u(vaSpace), hClient, hChannel, st, h, inst_base, runlist, chid, ctx_vram, ctx_size);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceRetainChannel);

NV_STATUS nvUvmInterfaceBindChannelResources(void *retainedChannel,
					     UvmGpuChannelResourceBindParams *channelResourceBindParams)
{
	u32 res_id = 0, count = 0;
	u64 res_va = 0;
	NV_STATUS st;

	if (!ZERO_OR_NULL_PTR(channelResourceBindParams)) {
		res_id = channelResourceBindParams[0].resourceId;
		res_va = channelResourceBindParams[0].resourceVa;
		count = 1;
	}
	st = nv_rs_uvm_iface_bind_channel_resources(h2u(retainedChannel), &res_id, &res_va, count);
	UVM_TRACE("BindChannelResources(ch=0x%llx, cnt=%u, id=%u, va=0x%llx) -> st=0x%x",
		  h2u(retainedChannel), count, res_id, res_va, st);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceBindChannelResources);

void nvUvmInterfaceReleaseChannel(void *retainedChannel)
{
	(void)nv_rs_uvm_iface_release_channel(h2u(retainedChannel));
}
EXPORT_SYMBOL(nvUvmInterfaceReleaseChannel);

void nvUvmInterfaceStopChannel(void *retainedChannel, NvBool bImmediate)
{
	(void)nv_rs_uvm_iface_stop_channel(h2u(retainedChannel), !!bImmediate);
}
EXPORT_SYMBOL(nvUvmInterfaceStopChannel);

NV_STATUS nvUvmInterfaceGetChannelResourcePtes(uvmGpuAddressSpaceHandle vaSpace,
					       NvP64 resourceDescriptor,
					       NvU64 offset,
					       NvU64 size,
					       UvmGpuExternalMappingInfo *externalMappingInfo)
{
	u64 num_written = 0, num_remaining = 0;
	NV_STATUS st;

	if (!externalMappingInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_get_channel_resource_ptes(h2u(vaSpace), h2u(resourceDescriptor),
						       offset, size,
						       externalMappingInfo->mappingPageSize,
						       externalMappingInfo->pteBuffer,
						       externalMappingInfo->pteBufferSize,
						       &num_written, &num_remaining);
	if (st == NV_OK) {
		externalMappingInfo->numWrittenPtes = num_written;
		externalMappingInfo->numRemainingPtes = num_remaining;
		externalMappingInfo->pteSize = sizeof(NvU64);
		externalMappingInfo->bNeedL2InvalidateAtUnmap = 0;
	}
	UVM_TRACE("GetChannelResourcePtes(vas=0x%llx, desc=0x%llx, off=0x%llx, sz=0x%llx) -> st=0x%x w=%llu r=%llu",
		  h2u(vaSpace), h2u(resourceDescriptor), offset, size, st, num_written, num_remaining);
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceGetChannelResourcePtes);

NV_STATUS nvUvmInterfaceReportNonReplayableFault(uvmGpuDeviceHandle device, const void *pFaultPacket)
{
	(void)pFaultPacket;
	return nv_rs_uvm_iface_report_non_replayable_fault(h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfaceReportNonReplayableFault);

NV_STATUS nvUvmInterfacePagingChannelAllocate(uvmGpuDeviceHandle device,
					      const UvmGpuPagingChannelAllocParams *allocParams,
					      UvmGpuPagingChannelHandle *channel,
					      UvmGpuPagingChannelInfo *channelInfo)
{
	u64 h = 0;
	NV_STATUS st;

	if (!allocParams || !channel || !channelInfo)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_paging_channel_allocate(h2u(device), allocParams, &h);
	if (st == NV_OK) {
		*channel = (UvmGpuPagingChannelHandle)u2h(h);
		memset(channelInfo, 0, sizeof(*channelInfo));
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelAllocate);

void nvUvmInterfacePagingChannelDestroy(UvmGpuPagingChannelHandle channel)
{
	(void)nv_rs_uvm_iface_paging_channel_destroy(h2u(channel));
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelDestroy);

NV_STATUS nvUvmInterfacePagingChannelsMap(uvmGpuAddressSpaceHandle srcVaSpace,
					  UvmGpuPointer srcAddress,
					  uvmGpuDeviceHandle device,
					  NvU64 *dstAddress)
{
	return nv_rs_uvm_iface_paging_channels_map(h2u(srcVaSpace), srcAddress, h2u(device), dstAddress);
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelsMap);

void nvUvmInterfacePagingChannelsUnmap(uvmGpuAddressSpaceHandle srcVaSpace,
				       UvmGpuPointer srcAddress,
				       uvmGpuDeviceHandle device)
{
	(void)srcAddress;
	(void)nv_rs_uvm_iface_paging_channels_unmap(h2u(srcVaSpace), h2u(device));
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelsUnmap);

NV_STATUS nvUvmInterfacePagingChannelPushStream(UvmGpuPagingChannelHandle channel,
						char *methodStream,
						NvU32 methodStreamSize)
{
	return nv_rs_uvm_iface_paging_channel_push_stream(h2u(channel),
							  (const u8 *)methodStream,
							  methodStreamSize);
}
EXPORT_SYMBOL(nvUvmInterfacePagingChannelPushStream);

void nvUvmInterfaceReportFatalError(NV_STATUS error)
{
	nv_rs_uvm_iface_report_fatal_error(error);
}
EXPORT_SYMBOL(nvUvmInterfaceReportFatalError);

NV_STATUS nvUvmInterfaceCslInitContext(UvmCslContext *uvmCslContext, uvmGpuChannelHandle channel)
{
	u64 h = 0;
	NV_STATUS st;

	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_init_context(h2u(channel), &h);
	if (st == NV_OK) {
		uvmCslContext->ctx = (struct ccslContext_t *)u2h(h);
		uvmCslContext->nvidia_stack = NULL;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslInitContext);

void nvUvmInterfaceDeinitCslContext(UvmCslContext *uvmCslContext)
{
	if (!uvmCslContext)
		return;
	(void)nv_rs_uvm_iface_deinit_csl_context(h2u(uvmCslContext->ctx));
	uvmCslContext->ctx = NULL;
}
EXPORT_SYMBOL(nvUvmInterfaceDeinitCslContext);

NV_STATUS nvUvmInterfaceCslRotateKey(UvmCslContext *contextList[], NvU32 contextListCount)
{
	u64 handles[32];
	u32 i;

	if (!contextList && contextListCount != 0)
		return NV_ERR_INVALID_ARGUMENT;
	if (contextListCount > 32)
		return NV_ERR_INVALID_ARGUMENT;
	for (i = 0; i < contextListCount; i++)
		handles[i] = contextList[i] ? h2u(contextList[i]->ctx) : 0;
	return nv_rs_uvm_iface_csl_rotate_key(handles, contextListCount);
}
EXPORT_SYMBOL(nvUvmInterfaceCslRotateKey);

NV_STATUS nvUvmInterfaceCslRotateIv(UvmCslContext *uvmCslContext, UvmCslOperation operation)
{
	(void)operation;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_rotate_iv(h2u(uvmCslContext->ctx));
}
EXPORT_SYMBOL(nvUvmInterfaceCslRotateIv);

NV_STATUS nvUvmInterfaceCslEncrypt(UvmCslContext *uvmCslContext,
				   NvU32 bufferSize,
				   NvU8 const *inputBuffer,
				   UvmCslIv *encryptIv,
				   NvU8 *outputBuffer,
				   NvU8 *authTagBuffer)
{
	NV_STATUS st;

	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_encrypt(h2u(uvmCslContext->ctx), inputBuffer, outputBuffer, bufferSize);
	if (st == NV_OK) {
		if (encryptIv) {
			memset(encryptIv, 0, sizeof(*encryptIv));
			encryptIv->fresh = 1;
		}
		if (authTagBuffer)
			memset(authTagBuffer, 0, UVM_CSL_CRYPT_AUTH_TAG_SIZE_BYTES);
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslEncrypt);

NV_STATUS nvUvmInterfaceCslDecrypt(UvmCslContext *uvmCslContext,
				   NvU32 bufferSize,
				   NvU8 const *inputBuffer,
				   UvmCslIv const *decryptIv,
				   NvU32 keyRotationId,
				   NvU8 *outputBuffer,
				   NvU8 const *addAuthData,
				   NvU32 addAuthDataSize,
				   NvU8 const *authTagBuffer)
{
	(void)decryptIv;
	(void)keyRotationId;
	(void)addAuthData;
	(void)addAuthDataSize;
	(void)authTagBuffer;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_decrypt(h2u(uvmCslContext->ctx), inputBuffer, outputBuffer, bufferSize);
}
EXPORT_SYMBOL(nvUvmInterfaceCslDecrypt);

NV_STATUS nvUvmInterfaceCslSign(UvmCslContext *uvmCslContext,
				NvU32 bufferSize,
				NvU8 const *inputBuffer,
				NvU8 *authTagBuffer)
{
	u8 tag[16];
	NV_STATUS st;

	if (!uvmCslContext || !authTagBuffer)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_sign(h2u(uvmCslContext->ctx), inputBuffer, bufferSize, tag);
	if (st == NV_OK) {
		memcpy(authTagBuffer, tag, sizeof(tag));
		memset(authTagBuffer + sizeof(tag), 0, UVM_CSL_SIGN_AUTH_TAG_SIZE_BYTES - sizeof(tag));
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslSign);

NV_STATUS nvUvmInterfaceCslQueryMessagePool(UvmCslContext *uvmCslContext,
					    UvmCslOperation operation,
					    NvU64 *messageNum)
{
	(void)operation;
	if (!uvmCslContext || !messageNum)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_query_message_pool(h2u(uvmCslContext->ctx), messageNum);
}
EXPORT_SYMBOL(nvUvmInterfaceCslQueryMessagePool);

NV_STATUS nvUvmInterfaceCslIncrementIv(UvmCslContext *uvmCslContext,
				       UvmCslOperation operation,
				       NvU64 increment,
				       UvmCslIv *iv)
{
	u64 new_iv = 0;
	NV_STATUS st;

	(void)operation;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	st = nv_rs_uvm_iface_csl_increment_iv(h2u(uvmCslContext->ctx), increment, &new_iv);
	if (st == NV_OK && iv) {
		memset(iv, 0, sizeof(*iv));
		memcpy(iv->iv, &new_iv, sizeof(new_iv));
		iv->fresh = 1;
	}
	return st;
}
EXPORT_SYMBOL(nvUvmInterfaceCslIncrementIv);

NV_STATUS nvUvmInterfaceCslLogEncryption(UvmCslContext *uvmCslContext,
					 UvmCslOperation operation,
					 NvU32 bufferSize)
{
	(void)operation;
	if (!uvmCslContext)
		return NV_ERR_INVALID_ARGUMENT;
	return nv_rs_uvm_iface_csl_log_encryption(h2u(uvmCslContext->ctx), bufferSize);
}
EXPORT_SYMBOL(nvUvmInterfaceCslLogEncryption);

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0)
/* Stock 580.178.04+ exports nv_vma_start_write() from nvidia.ko when the kernel's
 * __vma_start_write() is GPL-only (Linux 6.19+/7.0). Both stock nvidia-uvm.ko
 * and stock nvidia-drm.ko import it. Exported here once so uvm_bridge and
 * modeset_bridge can stay loaded together without duplicate symbols. */
void nv_vma_start_write(struct vm_area_struct *vma)
{
	vma_start_write(vma);
}
EXPORT_SYMBOL(nv_vma_start_write);
#endif

static void __exit nv_rs_uvm_bridge_exit(void)
{
	nv_rs_uvm_bridge_register_remove_cb(NULL);
	nv_rs_uvm_bridge_register_quiesce_cb(NULL);
	atomic_set(&g_pbdma_poll_active, 0);
	cancel_delayed_work_sync(&g_pbdma_work);

	/* Transfer every remaining live or quarantined host backing record to nvidia_rs.ko
	 * using its pre-allocated retain_rec (zero allocation during unload), holding
	 * g_bridge_lock across each commit while freeze_cb remains registered so a
	 * concurrent freeze can never miss an in-flight handoff record. */
	for (;;) {
		int i;
		bool found = false;

		mutex_lock(&g_bridge_lock);
		for (i = 0; i < NV_RS_BRIDGE_MAX_MEM_ALLOCS; i++) {
			if (g_bridge_mems[i].used && g_bridge_mems[i].cpu_ptr) {
				void *ptr = g_bridge_mems[i].cpu_ptr;
				void *retain_rec = g_bridge_mems[i].retain_rec;
				size_t sz = g_bridge_mems[i].alloc_size;
				bool exact = g_bridge_mems[i].pages_exact;
				NvProcessorUuid uuid = g_bridge_mems[i].gpu_uuid;
				bool has_uuid = g_bridge_mems[i].has_uuid;
				u64 gpu_inc = g_bridge_mems[i].gpu_incarnation;
				bool frozen = bridge_entry_is_frozen_locked(
					g_bridge_mems[i].permanently_frozen, has_uuid,
					has_uuid ? &uuid : NULL, gpu_inc);

				memset(&g_bridge_mems[i], 0, sizeof(g_bridge_mems[i]));
				g_bridge_mems[i].gpu_idx = -1;
				if (frozen)
					nv_rs_uvm_retain_commit_frozen(
						retain_rec, has_uuid ? uuid.uuid : NULL, gpu_inc,
						ptr, sz, exact);
				else
					nv_rs_uvm_retain_commit(
						retain_rec, has_uuid ? uuid.uuid : NULL, gpu_inc,
						ptr, sz, exact);
				found = true;
				break;
			}
		}
		mutex_unlock(&g_bridge_lock);
		if (!found)
			break;
	}

	for (;;) {
		int i;
		bool found = false;
		void *free_userd = NULL, *free_gpfifo = NULL;
		void *free_userd_retain = NULL, *free_gpfifo_retain = NULL;
		size_t free_userd_sz = 0, free_gpfifo_sz = 0;

		mutex_lock(&g_bridge_lock);
		for (i = 0; i < NV_RS_BRIDGE_MAX_CHANNELS; i++) {
			if (g_bridge_chans[i].used) {
				u64 ch_handle = g_bridge_chans[i].handle;
				NvProcessorUuid uuid = g_bridge_chans[i].gpu_uuid;
				bool has_uuid = g_bridge_chans[i].has_uuid;
				u64 gpu_inc = g_bridge_chans[i].gpu_incarnation;
				bool frozen;
				bool retain_ch;
				void *userd;
				size_t userd_sz;
				void *userd_retain;
				void *gpfifo;
				size_t gpfifo_sz;
				void *gpfifo_retain;

				nv_rs_uvm_freeze_check_lock();
				frozen = bridge_entry_is_frozen_held(
					g_bridge_chans[i].permanently_frozen, has_uuid,
					has_uuid ? &uuid : NULL, gpu_inc);
				retain_ch = frozen || g_bridge_chans[i].quarantined ||
					    (ch_handle != 0 &&
					     nv_rs_uvm_bridge_channel_is_retained(ch_handle));
				userd = g_bridge_chans[i].userd_cpu;
				userd_sz = g_bridge_chans[i].userd_size;
				userd_retain = g_bridge_chans[i].userd_retain;
				gpfifo = g_bridge_chans[i].gpfifo_cpu;
				gpfifo_sz = g_bridge_chans[i].gpfifo_size;
				gpfifo_retain = g_bridge_chans[i].gpfifo_retain;

				memset(&g_bridge_chans[i], 0, sizeof(g_bridge_chans[i]));
				g_bridge_chans[i].gpu_idx = -1;
				nv_rs_uvm_freeze_check_unlock();
				if (retain_ch) {
					if (userd) {
						if (frozen)
							nv_rs_uvm_retain_commit_frozen(
								userd_retain,
								has_uuid ? uuid.uuid : NULL,
								gpu_inc, userd, userd_sz, true);
						else
							nv_rs_uvm_retain_commit(
								userd_retain,
								has_uuid ? uuid.uuid : NULL,
								gpu_inc, userd, userd_sz, true);
					} else {
						free_userd_retain = userd_retain;
					}
					if (gpfifo) {
						if (frozen)
							nv_rs_uvm_retain_commit_frozen(
								gpfifo_retain,
								has_uuid ? uuid.uuid : NULL,
								gpu_inc, gpfifo, gpfifo_sz, true);
						else
							nv_rs_uvm_retain_commit(
								gpfifo_retain,
								has_uuid ? uuid.uuid : NULL,
								gpu_inc, gpfifo, gpfifo_sz, true);
					} else {
						free_gpfifo_retain = gpfifo_retain;
					}
				} else {
					free_userd = userd;
					free_userd_sz = userd_sz;
					free_userd_retain = userd_retain;
					free_gpfifo = gpfifo;
					free_gpfifo_sz = gpfifo_sz;
					free_gpfifo_retain = gpfifo_retain;
				}
				found = true;
				break;
			}
		}
		mutex_unlock(&g_bridge_lock);
		if (!found)
			break;
		nv_rs_uvm_retain_free(free_userd_retain);
		nv_rs_uvm_retain_free(free_gpfifo_retain);
		if (free_userd)
			free_pages_exact(free_userd, free_userd_sz);
		if (free_gpfifo)
			free_pages_exact(free_gpfifo, free_gpfifo_sz);
	}

	for (;;) {
		struct nv_rs_bridge_quarantine *q = NULL;
		void *free_retain = NULL;
		bool from_static = false;

		mutex_lock(&g_bridge_lock);
		if (!list_empty(&g_bridge_quarantine)) {
			void *ptr;
			void *retain_rec;
			size_t sz;
			bool exact;
			bool frozen;
			NvProcessorUuid uuid;
			bool has_uuid;
			u64 gpu_inc;

			q = list_first_entry(&g_bridge_quarantine, struct nv_rs_bridge_quarantine,
					     node);
			list_del(&q->node);
			ptr = q->cpu_ptr;
			retain_rec = q->retain_rec;
			sz = q->alloc_size;
			exact = q->pages_exact;
			uuid = q->gpu_uuid;
			has_uuid = q->has_uuid;
			gpu_inc = q->gpu_incarnation;
			frozen = bridge_entry_is_frozen_locked(
				q->permanently_frozen, has_uuid, has_uuid ? &uuid : NULL, gpu_inc);
			from_static = q->from_static_pool;
			if (from_static) {
				q->cpu_ptr = NULL;
				q->retain_rec = NULL;
				q->alloc_size = 0;
				q->gpu_idx = -1;
				q->gpu_gen = 0;
				q->gpu_incarnation = 0;
				memset(&q->gpu_uuid, 0, sizeof(q->gpu_uuid));
				q->has_uuid = false;
				q->va_space = 0;
				q->reserved = false;
				q->permanently_frozen = false;
				q->used = false;
			}
			if (ptr) {
				if (frozen)
					nv_rs_uvm_retain_commit_frozen(
						retain_rec, has_uuid ? uuid.uuid : NULL, gpu_inc,
						ptr, sz, exact);
				else
					nv_rs_uvm_retain_commit(
						retain_rec, has_uuid ? uuid.uuid : NULL, gpu_inc,
						ptr, sz, exact);
			} else {
				free_retain = retain_rec;
			}
		}
		mutex_unlock(&g_bridge_lock);
		if (!q)
			break;
		if (!from_static)
			kfree(q);
		nv_rs_uvm_retain_free(free_retain);
	}

	nv_rs_uvm_bridge_register_freeze_cb(NULL);

	mutex_lock(&g_bridge_lock);
	memset(g_bridge_gpus, 0, sizeof(g_bridge_gpus));
	memset(g_bridge_devs, 0, sizeof(g_bridge_devs));
	memset(g_bridge_vas, 0, sizeof(g_bridge_vas));
	memset(g_bridge_tsgs, 0, sizeof(g_bridge_tsgs));
	mutex_unlock(&g_bridge_lock);
}

static int __init nv_rs_uvm_bridge_init(void)
{
	nv_rs_uvm_bridge_register_quiesce_cb(bridge_on_gpu_quiesced);
	nv_rs_uvm_bridge_register_remove_cb(bridge_on_gpu_remove);
	nv_rs_uvm_bridge_register_freeze_cb(bridge_on_gpu_freeze);
	return 0;
}

module_init(nv_rs_uvm_bridge_init);
module_exit(nv_rs_uvm_bridge_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("nvidia-driver-rs");
MODULE_DESCRIPTION("RM<->UVM nvUvmInterface* 580.178.04 symbol bridge for nvidia_rs.ko");
