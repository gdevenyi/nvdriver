// SPDX-License-Identifier: MIT
/* Export all 76 nv_rs_uvm_iface_* Rust FFI entry points from nvidia_rs.ko.
 *
 * Keeping these in the nv_rs_* namespace avoids colliding with stock nvidia.ko's
 * nvUvmInterface* exports during host Dual-GPU Parity runs, while allowing the
 * standalone nvidia_rs_uvm_bridge.ko module to expose all 76 nvUvmInterface*
 * symbols with exact 580.178.04 C prototypes and modversions CRCs to stock
 * nvidia-uvm.ko. */
#include <linux/atomic.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/types.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>

extern u32 nv_rs_uvm_iface_register_uvm_callbacks(size_t ops_cookie);
extern void nv_rs_uvm_iface_deregister_uvm_ops(void);
extern u32 nv_rs_uvm_iface_register_gpu(const u8 *uuid, void *out_info);
extern void nv_rs_uvm_iface_unregister_gpu(const u8 *uuid);
extern bool nv_rs_uvm_bridge_gpu_is_quiesced(const u8 *uuid);
extern bool nv_rs_uvm_bridge_purge_quiesced_channels(const u8 *uuid);
extern bool nv_rs_uvm_bridge_channel_is_retained(u64 channel);
extern bool nv_rs_uvm_bridge_channel_is_live(u64 channel, u64 tsg);
extern void nv_rs_uvm_bridge_mark_gpu_removing(const u8 *uuid);
extern u64 nv_rs_uvm_bridge_gpu_bar0_epoch(const u8 *uuid, u64 bar0_vaddr);
extern bool nv_rs_uvm_bridge_vas_gpu_uuid(u64 va_space, u8 *uuid_out);
extern bool nv_rs_uvm_bridge_tsg_gpu_uuid(u64 tsg, u8 *uuid_out);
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
extern u32 nv_rs_uvm_iface_access_bits_buf_alloc(u64 device, u64 *handle_out,
						 u8 *dirty_out, u32 *granularity_out,
						 u64 *enabled_mask_out);
extern u32 nv_rs_uvm_iface_access_bits_buf_free(u64 device, u64 handle);
extern u32 nv_rs_uvm_iface_access_bits_buf_dump(u64 device, u64 handle, u32 mode,
						u64 *current_bits_out, u32 *count_out);
extern u32 nv_rs_uvm_iface_access_bits_buf_push_hw_word(u64 device, u64 handle,
							u32 word_idx, u64 bits);
extern u32 nv_rs_uvm_iface_register_uvm_events(size_t cookie);
extern void nv_rs_uvm_iface_deregister_uvm_events(void);

EXPORT_SYMBOL(nv_rs_uvm_iface_register_uvm_callbacks);
EXPORT_SYMBOL(nv_rs_uvm_iface_deregister_uvm_ops);
EXPORT_SYMBOL(nv_rs_uvm_iface_register_gpu);
EXPORT_SYMBOL(nv_rs_uvm_iface_unregister_gpu);
EXPORT_SYMBOL(nv_rs_uvm_bridge_gpu_is_quiesced);
EXPORT_SYMBOL(nv_rs_uvm_bridge_purge_quiesced_channels);
EXPORT_SYMBOL(nv_rs_uvm_bridge_channel_is_retained);
EXPORT_SYMBOL(nv_rs_uvm_bridge_channel_is_live);
EXPORT_SYMBOL(nv_rs_uvm_bridge_gpu_bar0_epoch);
EXPORT_SYMBOL(nv_rs_uvm_bridge_vas_gpu_uuid);
EXPORT_SYMBOL(nv_rs_uvm_bridge_tsg_gpu_uuid);
EXPORT_SYMBOL(nv_rs_uvm_iface_session_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_session_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_device_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_device_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_gpu_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_fb_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_ecc_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_nvlink_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_query_caps);
EXPORT_SYMBOL(nv_rs_uvm_iface_query_copy_engines_caps);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_alloc_fb);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_alloc_sys);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_free);
EXPORT_SYMBOL(nv_rs_uvm_iface_service_device_interrupts_rm);
EXPORT_SYMBOL(nv_rs_uvm_iface_own_page_fault_intr);
EXPORT_SYMBOL(nv_rs_uvm_iface_address_space_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_address_space_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_set_page_directory);
EXPORT_SYMBOL(nv_rs_uvm_iface_unset_page_directory);
EXPORT_SYMBOL(nv_rs_uvm_iface_p2p_object_create);
EXPORT_SYMBOL(nv_rs_uvm_iface_p2p_object_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_tsg_allocate);
EXPORT_SYMBOL(nv_rs_uvm_iface_tsg_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_channel_allocate);
EXPORT_SYMBOL(nv_rs_uvm_iface_channel_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channel_allocate);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channel_destroy);
EXPORT_SYMBOL(nv_rs_uvm_iface_toggle_prefetch_faults);
EXPORT_SYMBOL(nv_rs_uvm_iface_report_fatal_error);
EXPORT_SYMBOL(nv_rs_uvm_iface_init_access_cntr_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_destroy_access_cntr_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_enable_access_cntr);
EXPORT_SYMBOL(nv_rs_uvm_iface_disable_access_cntr);
EXPORT_SYMBOL(nv_rs_uvm_iface_flush_replayable_fault_buffer);
EXPORT_SYMBOL(nv_rs_uvm_iface_has_pending_non_replayable_faults);
EXPORT_SYMBOL(nv_rs_uvm_iface_dup_address_space);
EXPORT_SYMBOL(nv_rs_uvm_iface_dup_allocation);
EXPORT_SYMBOL(nv_rs_uvm_iface_dup_memory);
EXPORT_SYMBOL(nv_rs_uvm_iface_free_duped_handle);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_cpu_map);
EXPORT_SYMBOL(nv_rs_uvm_iface_memory_cpu_unmap);
EXPORT_SYMBOL(nv_rs_uvm_iface_retain_channel);
EXPORT_SYMBOL(nv_rs_uvm_iface_bind_channel_resources);
EXPORT_SYMBOL(nv_rs_uvm_iface_stop_channel);
EXPORT_SYMBOL(nv_rs_uvm_iface_release_channel);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channels_map);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channels_unmap);
EXPORT_SYMBOL(nv_rs_uvm_iface_paging_channel_push_stream);
EXPORT_SYMBOL(nv_rs_uvm_iface_report_non_replayable_fault);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_non_replayable_faults);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_pma_object);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_register_eviction_callbacks);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_unregister_eviction_callbacks);
EXPORT_SYMBOL(nv_rs_uvm_iface_init_fault_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_destroy_fault_info);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_external_alloc_ptes);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_external_alloc_phys_addrs);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_channel_resource_ptes);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_alloc_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_pin_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_pma_free_pages);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_init_context);
EXPORT_SYMBOL(nv_rs_uvm_iface_deinit_csl_context);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_rotate_key);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_rotate_iv);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_increment_iv);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_query_message_pool);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_log_encryption);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_encrypt);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_decrypt);
EXPORT_SYMBOL(nv_rs_uvm_iface_get_p2p_caps);
EXPORT_SYMBOL(nv_rs_uvm_iface_csl_sign);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_alloc);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_free);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_dump);
EXPORT_SYMBOL(nv_rs_uvm_iface_access_bits_buf_push_hw_word);
EXPORT_SYMBOL(nv_rs_uvm_iface_register_uvm_events);
EXPORT_SYMBOL(nv_rs_uvm_iface_deregister_uvm_events);

/* Quarantine handoff owner that survives nvidia_rs_uvm_bridge.ko unload: records are
 * pre-allocated via nv_rs_uvm_retain_alloc() BEFORE host backing becomes GPU-visible,
 * so nv_rs_uvm_retain_commit() performs zero allocation during unload and can never lose
 * ownership under memory pressure. */
struct nv_rs_retained_uvm_backing {
	struct list_head node;
	u8 uuid[16];
	bool has_uuid;
	bool release_requested;
	void *cpu_ptr;
	size_t alloc_size;
	bool pages_exact;
};

#define NV_RS_UVM_UUID_RETRY_SLOTS 32
struct nv_rs_uvm_uuid_retry {
	bool in_use;
	u8 uuid[16];
};

typedef void (*nv_rs_uvm_quiesce_cb_t)(const u8 *uuid);

static DEFINE_MUTEX(nv_rs_retained_uvm_lock);
static LIST_HEAD(nv_rs_retained_uvm_list);
static struct nv_rs_uvm_uuid_retry nv_rs_uvm_retry_uuids[NV_RS_UVM_UUID_RETRY_SLOTS];
static atomic_t nv_rs_retained_uvm_exiting = ATOMIC_INIT(0);
static atomic_t nv_rs_uvm_quiesce_cb_present = ATOMIC_INIT(0);
static DEFINE_MUTEX(nv_rs_quiesce_cb_lock);
static nv_rs_uvm_quiesce_cb_t nv_rs_uvm_quiesce_cb;
static nv_rs_uvm_quiesce_cb_t nv_rs_uvm_remove_cb;
static void nv_rs_retained_uvm_retry_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_retained_uvm_retry_work, nv_rs_retained_uvm_retry_fn);

void nv_rs_uvm_retained_backing_init(void);
void nv_rs_uvm_retained_backing_init(void)
{
	atomic_set(&nv_rs_retained_uvm_exiting, 0);
	mutex_lock(&nv_rs_retained_uvm_lock);
	memset(nv_rs_uvm_retry_uuids, 0, sizeof(nv_rs_uvm_retry_uuids));
	mutex_unlock(&nv_rs_retained_uvm_lock);
}

void nv_rs_uvm_retained_backing_exit(void);
void nv_rs_uvm_retained_backing_exit(void)
{
	atomic_set(&nv_rs_retained_uvm_exiting, 1);
	cancel_delayed_work_sync(&nv_rs_retained_uvm_retry_work);
	mutex_lock(&nv_rs_retained_uvm_lock);
	memset(nv_rs_uvm_retry_uuids, 0, sizeof(nv_rs_uvm_retry_uuids));
	mutex_unlock(&nv_rs_retained_uvm_lock);
}

void nv_rs_uvm_bridge_register_quiesce_cb(nv_rs_uvm_quiesce_cb_t cb);
void nv_rs_uvm_bridge_register_quiesce_cb(nv_rs_uvm_quiesce_cb_t cb)
{
	mutex_lock(&nv_rs_quiesce_cb_lock);
	nv_rs_uvm_quiesce_cb = cb;
	atomic_set(&nv_rs_uvm_quiesce_cb_present, cb ? 1 : 0);
	mutex_unlock(&nv_rs_quiesce_cb_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_bridge_register_quiesce_cb);

void nv_rs_uvm_bridge_register_remove_cb(nv_rs_uvm_quiesce_cb_t cb);
void nv_rs_uvm_bridge_register_remove_cb(nv_rs_uvm_quiesce_cb_t cb)
{
	mutex_lock(&nv_rs_quiesce_cb_lock);
	nv_rs_uvm_remove_cb = cb;
	mutex_unlock(&nv_rs_quiesce_cb_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_bridge_register_remove_cb);

void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid);
void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid)
{
	if (!uuid)
		return;
	/* Mark GPU removing in Rust UVM state FIRST so concurrent registrations or
	 * BAR0 publications fail closed before draining the bridge poller. */
	nv_rs_uvm_bridge_mark_gpu_removing(uuid);
	mutex_lock(&nv_rs_quiesce_cb_lock);
	if (nv_rs_uvm_remove_cb)
		nv_rs_uvm_remove_cb(uuid);
	mutex_unlock(&nv_rs_quiesce_cb_lock);
}

void *nv_rs_uvm_retain_alloc(void);
void *nv_rs_uvm_retain_alloc(void)
{
	return kzalloc(sizeof(struct nv_rs_retained_uvm_backing), GFP_KERNEL);
}
EXPORT_SYMBOL(nv_rs_uvm_retain_alloc);

void nv_rs_uvm_retain_free(void *handle);
void nv_rs_uvm_retain_free(void *handle)
{
	kfree(handle);
}
EXPORT_SYMBOL(nv_rs_uvm_retain_free);

extern unsigned int nv_rs_gpu_owner_pending(void);
extern bool nv_rs_rmapi_all_gpus_quiesced(void);

static bool nv_rs_uvm_all_gpus_quiesced_locked(void)
{
	return nv_rs_gpu_owner_pending() == 0 && nv_rs_rmapi_all_gpus_quiesced();
}

static void nv_rs_uvm_free_retained_list(struct list_head *to_free)
{
	struct nv_rs_retained_uvm_backing *entry, *tmp;

	list_for_each_entry_safe(entry, tmp, to_free, node) {
		list_del(&entry->node);
		if (entry->cpu_ptr) {
			if (entry->pages_exact)
				free_pages_exact(entry->cpu_ptr, entry->alloc_size);
			else
				kvfree(entry->cpu_ptr);
		}
		kfree(entry);
		module_put(THIS_MODULE);
	}
}

void nv_rs_uvm_release_anonymous_retained_if_all_quiesced(void);
void nv_rs_uvm_release_anonymous_retained_if_all_quiesced(void)
{
	LIST_HEAD(to_free);
	struct nv_rs_retained_uvm_backing *entry, *tmp;

	mutex_lock(&nv_rs_retained_uvm_lock);
	if (nv_rs_uvm_all_gpus_quiesced_locked()) {
		list_for_each_entry_safe(entry, tmp, &nv_rs_retained_uvm_list, node) {
			if (!entry->has_uuid)
				list_move_tail(&entry->node, &to_free);
		}
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
	nv_rs_uvm_free_retained_list(&to_free);
}

static bool nv_rs_uvm_retry_uuid_has_locked(const u8 *uuid)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(nv_rs_uvm_retry_uuids); i++) {
		if (nv_rs_uvm_retry_uuids[i].in_use &&
		    memcmp(nv_rs_uvm_retry_uuids[i].uuid, uuid, 16) == 0)
			return true;
	}
	return false;
}

static void nv_rs_uvm_retry_uuid_record_locked(const u8 *uuid)
{
	size_t i, empty = ARRAY_SIZE(nv_rs_uvm_retry_uuids);

	for (i = 0; i < ARRAY_SIZE(nv_rs_uvm_retry_uuids); i++) {
		if (nv_rs_uvm_retry_uuids[i].in_use) {
			if (memcmp(nv_rs_uvm_retry_uuids[i].uuid, uuid, 16) == 0)
				return;
		} else if (empty == ARRAY_SIZE(nv_rs_uvm_retry_uuids)) {
			empty = i;
		}
	}
	if (empty == ARRAY_SIZE(nv_rs_uvm_retry_uuids)) {
		/* Reclaim a slot that currently has no retained entry on nv_rs_retained_uvm_list. */
		for (i = 0; i < ARRAY_SIZE(nv_rs_uvm_retry_uuids); i++) {
			struct nv_rs_retained_uvm_backing *entry;
			bool used = false;

			list_for_each_entry(entry, &nv_rs_retained_uvm_list, node) {
				if (entry->has_uuid &&
				    memcmp(entry->uuid, nv_rs_uvm_retry_uuids[i].uuid, 16) == 0) {
					used = true;
					break;
				}
			}
			if (!used) {
				empty = i;
				break;
			}
		}
	}
	if (empty < ARRAY_SIZE(nv_rs_uvm_retry_uuids)) {
		memcpy(nv_rs_uvm_retry_uuids[empty].uuid, uuid, 16);
		nv_rs_uvm_retry_uuids[empty].in_use = true;
	}
}

static void nv_rs_uvm_retry_uuid_clear_locked(const u8 *uuid)
{
	size_t i;

	for (i = 0; i < ARRAY_SIZE(nv_rs_uvm_retry_uuids); i++) {
		if (nv_rs_uvm_retry_uuids[i].in_use &&
		    memcmp(nv_rs_uvm_retry_uuids[i].uuid, uuid, 16) == 0)
			nv_rs_uvm_retry_uuids[i].in_use = false;
	}
}

static size_t nv_rs_uvm_retry_cursor;

static void nv_rs_retained_uvm_retry_fn(struct work_struct *work)
{
	LIST_HEAD(to_free);
	u8 cand[8][16];
	u8 cb_uuids[8][16];
	size_t n_cand = 0, n_cb = 0, i;
	size_t start;
	bool still_pending = false;
	bool release_anon;
	bool cb_present = atomic_read(&nv_rs_uvm_quiesce_cb_present) != 0;
	struct nv_rs_retained_uvm_backing *entry, *tmp;

	(void)work;
	mutex_lock(&nv_rs_retained_uvm_lock);
	start = nv_rs_uvm_retry_cursor % ARRAY_SIZE(nv_rs_uvm_retry_uuids);
	for (i = 0; i < ARRAY_SIZE(nv_rs_uvm_retry_uuids); i++) {
		size_t idx = (start + i) % ARRAY_SIZE(nv_rs_uvm_retry_uuids);

		if (!nv_rs_uvm_retry_uuids[idx].in_use)
			continue;
		if (n_cand < ARRAY_SIZE(cand)) {
			memcpy(cand[n_cand], nv_rs_uvm_retry_uuids[idx].uuid, 16);
			n_cand++;
			nv_rs_uvm_retry_cursor = (idx + 1) % ARRAY_SIZE(nv_rs_uvm_retry_uuids);
		} else {
			still_pending = true;
		}
	}
	list_for_each_entry(entry, &nv_rs_retained_uvm_list, node) {
		bool dup = false;

		if (!entry->has_uuid || !entry->release_requested)
			continue;
		for (i = 0; i < n_cand; i++) {
			if (memcmp(cand[i], entry->uuid, 16) == 0) {
				dup = true;
				break;
			}
		}
		if (dup)
			continue;
		if (n_cand < ARRAY_SIZE(cand)) {
			memcpy(cand[n_cand], entry->uuid, 16);
			n_cand++;
		} else {
			still_pending = true;
		}
	}
	for (i = 0; i < n_cand; i++) {
		bool purged = nv_rs_uvm_bridge_purge_quiesced_channels(cand[i]);
		bool has_matching = false;

		list_for_each_entry_safe(entry, tmp, &nv_rs_retained_uvm_list, node) {
			if (!entry->has_uuid || memcmp(entry->uuid, cand[i], 16) != 0)
				continue;
			if (purged) {
				list_move_tail(&entry->node, &to_free);
			} else {
				entry->release_requested = true;
				has_matching = true;
			}
		}
		if (purged) {
			nv_rs_uvm_retry_uuid_clear_locked(cand[i]);
			if (n_cb < ARRAY_SIZE(cb_uuids)) {
				memcpy(cb_uuids[n_cb], cand[i], 16);
				n_cb++;
			}
		} else if (has_matching || cb_present) {
			still_pending = true;
		}
	}
	release_anon = nv_rs_uvm_all_gpus_quiesced_locked();
	if (release_anon) {
		list_for_each_entry_safe(entry, tmp, &nv_rs_retained_uvm_list, node) {
			if (!entry->has_uuid)
				list_move_tail(&entry->node, &to_free);
		}
	}
	if (still_pending && !atomic_read(&nv_rs_retained_uvm_exiting))
		schedule_delayed_work(&nv_rs_retained_uvm_retry_work, msecs_to_jiffies(200));
	mutex_unlock(&nv_rs_retained_uvm_lock);

	for (i = 0; i < n_cb; i++) {
		mutex_lock(&nv_rs_quiesce_cb_lock);
		if (nv_rs_uvm_quiesce_cb)
			nv_rs_uvm_quiesce_cb(cb_uuids[i]);
		mutex_unlock(&nv_rs_quiesce_cb_lock);
	}
	nv_rs_uvm_free_retained_list(&to_free);
}

static bool nv_rs_uvm_release_retained_list_uuid(const u8 *uuid)
{
	LIST_HEAD(to_free);
	struct nv_rs_retained_uvm_backing *entry, *tmp;
	bool release_uuid;
	bool release_anon;
	bool has_matching = false;

	if (!uuid)
		return false;
	/* Hold nv_rs_retained_uvm_lock continuously across the atomic quiescence check,
	 * stale teardown-failed channel purge, and list detach so no newly activated
	 * runtime's record can be detached by an earlier quiescence notification. */
	mutex_lock(&nv_rs_retained_uvm_lock);
	release_uuid = nv_rs_uvm_bridge_purge_quiesced_channels(uuid);
	release_anon = nv_rs_uvm_all_gpus_quiesced_locked();
	list_for_each_entry_safe(entry, tmp, &nv_rs_retained_uvm_list, node) {
		if (entry->has_uuid && memcmp(entry->uuid, uuid, sizeof(entry->uuid)) == 0) {
			if (release_uuid) {
				list_move_tail(&entry->node, &to_free);
			} else {
				entry->release_requested = true;
				has_matching = true;
			}
		} else if (release_anon && !entry->has_uuid) {
			list_move_tail(&entry->node, &to_free);
		}
	}
	if (release_uuid) {
		nv_rs_uvm_retry_uuid_clear_locked(uuid);
	} else {
		nv_rs_uvm_retry_uuid_record_locked(uuid);
		if ((has_matching || atomic_read(&nv_rs_uvm_quiesce_cb_present) != 0) &&
		    !atomic_read(&nv_rs_retained_uvm_exiting))
			schedule_delayed_work(&nv_rs_retained_uvm_retry_work,
					      msecs_to_jiffies(200));
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
	nv_rs_uvm_free_retained_list(&to_free);
	return release_uuid;
}

bool nv_rs_uvm_release_retained_backing_uuid(const u8 *uuid);
bool nv_rs_uvm_release_retained_backing_uuid(const u8 *uuid)
{
	bool purged;

	if (!uuid)
		return false;
	purged = nv_rs_uvm_release_retained_list_uuid(uuid);
	mutex_lock(&nv_rs_quiesce_cb_lock);
	if (nv_rs_uvm_quiesce_cb)
		nv_rs_uvm_quiesce_cb(uuid);
	mutex_unlock(&nv_rs_quiesce_cb_lock);
	return purged;
}

void nv_rs_uvm_retain_commit(void *handle, const u8 *uuid, void *cpu_ptr, size_t alloc_size,
			     bool pages_exact);
void nv_rs_uvm_retain_commit(void *handle, const u8 *uuid, void *cpu_ptr, size_t alloc_size,
			     bool pages_exact)
{
	struct nv_rs_retained_uvm_backing *entry = handle;
	bool quiesced = false;

	if (!cpu_ptr) {
		kfree(entry);
		return;
	}
	mutex_lock(&nv_rs_retained_uvm_lock);
	if ((uuid && nv_rs_uvm_bridge_purge_quiesced_channels(uuid)) ||
	    (!uuid && nv_rs_uvm_all_gpus_quiesced_locked())) {
		quiesced = true;
	} else if (entry) {
		if (uuid) {
			memcpy(entry->uuid, uuid, sizeof(entry->uuid));
			entry->has_uuid = true;
			entry->release_requested = nv_rs_uvm_retry_uuid_has_locked(uuid);
		} else {
			memset(entry->uuid, 0, sizeof(entry->uuid));
			entry->has_uuid = false;
			entry->release_requested = false;
		}
		entry->cpu_ptr = cpu_ptr;
		entry->alloc_size = alloc_size;
		entry->pages_exact = pages_exact;
		/* Pin nvidia_rs.ko while unconfirmed host DMA backing remains retained so
		 * rmmod returns -EBUSY instead of unloading and leaking DMA-visible pages
		 * before RM confirms quiescence or PCI disconnect/drain. */
		__module_get(THIS_MODULE);
		list_add_tail(&entry->node, &nv_rs_retained_uvm_list);
		if (entry->release_requested && !atomic_read(&nv_rs_retained_uvm_exiting))
			schedule_delayed_work(&nv_rs_retained_uvm_retry_work,
					      msecs_to_jiffies(200));
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
	if (quiesced) {
		if (pages_exact)
			free_pages_exact(cpu_ptr, alloc_size);
		else
			kvfree(cpu_ptr);
		kfree(entry);
	}
}
EXPORT_SYMBOL(nv_rs_uvm_retain_commit);
