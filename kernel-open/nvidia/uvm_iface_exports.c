// SPDX-License-Identifier: MIT
/* Export all 76 nv_rs_uvm_iface_* Rust FFI entry points from nvidia_rs.ko.
 *
 * Keeping these in the nv_rs_* namespace avoids colliding with stock nvidia.ko's
 * nvUvmInterface* exports during host Dual-GPU Parity runs, while allowing the
 * standalone nvidia_rs_uvm_bridge.ko module to expose all 76 nvUvmInterface*
 * symbols with exact 580.178.04 C prototypes and modversions CRCs to stock
 * nvidia-uvm.ko. */
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/types.h>
#include <linux/vmalloc.h>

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
extern u64 nv_rs_uvm_bridge_pop_reclaimed_vas(void);
extern u64 nv_rs_uvm_bridge_pop_unconfirmed_vas(void);
extern bool nv_rs_uvm_bridge_vas_gpu_identity(u64 va_space, u8 *uuid_out, u64 *incarnation_out);
extern bool nv_rs_uvm_bridge_tsg_gpu_identity(u64 tsg, u8 *uuid_out, u64 *incarnation_out);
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
EXPORT_SYMBOL(nv_rs_uvm_bridge_gpu_incarnation);
EXPORT_SYMBOL(nv_rs_uvm_bridge_gpu_is_quiesced);
EXPORT_SYMBOL(nv_rs_uvm_bridge_gpu_is_quiesced_for_gpu);
EXPORT_SYMBOL(nv_rs_uvm_bridge_purge_quiesced_channels);
EXPORT_SYMBOL(nv_rs_uvm_bridge_purge_quiesced_channels_for_gpu);
EXPORT_SYMBOL(nv_rs_uvm_bridge_channel_is_retained);
EXPORT_SYMBOL(nv_rs_uvm_bridge_channel_is_live);
EXPORT_SYMBOL(nv_rs_uvm_bridge_pop_reclaimed_vas);
EXPORT_SYMBOL(nv_rs_uvm_bridge_pop_unconfirmed_vas);
EXPORT_SYMBOL(nv_rs_uvm_bridge_vas_gpu_identity);
EXPORT_SYMBOL(nv_rs_uvm_bridge_tsg_gpu_identity);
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
 * ownership under memory pressure. Each record preserves the owning PCI attachment
 * `incarnation` so a later attachment reusing the same GPU UUID can never release a
 * frozen or unconfirmed prior attachment's backing. */
struct nv_rs_retained_uvm_backing {
	struct list_head node;
	u8 uuid[16];
	bool has_uuid;
	bool permanently_frozen;
	u64 incarnation;
	void *cpu_ptr;
	size_t alloc_size;
	bool pages_exact;
};

struct nv_rs_frozen_uvm_uuid {
	struct list_head node;
	bool freeze_unspecified;
	u8 uuid[16];
	u64 max_frozen_incarnation;
};

typedef void (*nv_rs_uvm_remove_cb_t)(const u8 *uuid, u64 incarnation);
typedef void (*nv_rs_uvm_incarnation_cb_t)(const u8 *uuid, u64 incarnation);
typedef bool (*nv_rs_uvm_quiesce_cb_t)(u32 gpu_id, const u8 *uuid, u64 incarnation);

static DEFINE_MUTEX(nv_rs_retained_uvm_lock);
static LIST_HEAD(nv_rs_retained_uvm_list);
static LIST_HEAD(nv_rs_frozen_uvm_list);
static DEFINE_MUTEX(nv_rs_quiesce_cb_lock);
static nv_rs_uvm_quiesce_cb_t nv_rs_uvm_quiesce_cb;
static nv_rs_uvm_remove_cb_t nv_rs_uvm_remove_cb;
static nv_rs_uvm_incarnation_cb_t nv_rs_uvm_freeze_cb;

void *nv_rs_uvm_freeze_slot_alloc(void);
void *nv_rs_uvm_freeze_slot_alloc(void)
{
	return kzalloc(sizeof(struct nv_rs_frozen_uvm_uuid), GFP_KERNEL);
}

void nv_rs_uvm_freeze_slot_free(void *slot);
void nv_rs_uvm_freeze_slot_free(void *slot)
{
	kfree(slot);
}

void nv_rs_uvm_freeze_cleanup_all(void);
void nv_rs_uvm_freeze_cleanup_all(void)
{
	struct nv_rs_frozen_uvm_uuid *slot, *tmp;

	mutex_lock(&nv_rs_retained_uvm_lock);
	list_for_each_entry_safe(slot, tmp, &nv_rs_frozen_uvm_list, node) {
		list_del(&slot->node);
		kfree(slot);
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
}

/* Records a per-UUID frozen incarnation cutoff strictly scoped to `uuid` (never affecting
 * unrelated GPUs). Consumes `*slot_inout` only when inserting a new UUID entry; callers
 * pre-allocate a slot before an attachment can publish DMA backing so freeze never overflows. */
static void nv_rs_uvm_record_frozen_locked(const u8 *uuid, u64 incarnation,
					   struct nv_rs_frozen_uvm_uuid **slot_inout)
{
	struct nv_rs_frozen_uvm_uuid *slot;

	if (!uuid)
		return;
	list_for_each_entry(slot, &nv_rs_frozen_uvm_list, node) {
		if (memcmp(slot->uuid, uuid, sizeof(slot->uuid)) == 0) {
			if (incarnation == 0)
				slot->freeze_unspecified = true;
			else if (incarnation > slot->max_frozen_incarnation)
				slot->max_frozen_incarnation = incarnation;
			return;
		}
	}
	if (slot_inout && *slot_inout) {
		slot = *slot_inout;
		*slot_inout = NULL;
		INIT_LIST_HEAD(&slot->node);
		slot->freeze_unspecified = (incarnation == 0);
		memcpy(slot->uuid, uuid, sizeof(slot->uuid));
		slot->max_frozen_incarnation = incarnation;
		list_add_tail(&slot->node, &nv_rs_frozen_uvm_list);
	}
}

static bool nv_rs_uvm_backing_is_frozen_locked(const u8 *uuid, u64 incarnation)
{
	const struct nv_rs_frozen_uvm_uuid *slot;

	if (!uuid)
		return false;
	list_for_each_entry(slot, &nv_rs_frozen_uvm_list, node) {
		if (memcmp(slot->uuid, uuid, sizeof(slot->uuid)) != 0)
			continue;
		if (incarnation == 0)
			return slot->freeze_unspecified || slot->max_frozen_incarnation != 0;
		return slot->freeze_unspecified || incarnation <= slot->max_frozen_incarnation;
	}
	return false;
}

/* Serializes bridge confirmed-cleanup freeze check + record ownership transfer atomically
 * with freeze cutoff publication under `nv_rs_retained_uvm_lock` (strict lock order:
 * `g_bridge_lock` -> `nv_rs_retained_uvm_lock`). */
void nv_rs_uvm_freeze_check_lock(void);
void nv_rs_uvm_freeze_check_lock(void)
{
	mutex_lock(&nv_rs_retained_uvm_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_freeze_check_lock);

void nv_rs_uvm_freeze_check_unlock(void);
void nv_rs_uvm_freeze_check_unlock(void)
{
	mutex_unlock(&nv_rs_retained_uvm_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_freeze_check_unlock);

bool nv_rs_uvm_backing_is_frozen_held(const u8 *uuid, u64 incarnation);
bool nv_rs_uvm_backing_is_frozen_held(const u8 *uuid, u64 incarnation)
{
	return nv_rs_uvm_backing_is_frozen_locked(uuid, incarnation);
}
EXPORT_SYMBOL(nv_rs_uvm_backing_is_frozen_held);

bool nv_rs_uvm_backing_is_frozen(const u8 *uuid, u64 incarnation);
bool nv_rs_uvm_backing_is_frozen(const u8 *uuid, u64 incarnation)
{
	bool frozen;

	if (!uuid)
		return false;
	mutex_lock(&nv_rs_retained_uvm_lock);
	frozen = nv_rs_uvm_backing_is_frozen_locked(uuid, incarnation);
	mutex_unlock(&nv_rs_retained_uvm_lock);
	return frozen;
}
EXPORT_SYMBOL(nv_rs_uvm_backing_is_frozen);

void nv_rs_uvm_bridge_register_quiesce_cb(nv_rs_uvm_quiesce_cb_t cb);
void nv_rs_uvm_bridge_register_quiesce_cb(nv_rs_uvm_quiesce_cb_t cb)
{
	mutex_lock(&nv_rs_quiesce_cb_lock);
	nv_rs_uvm_quiesce_cb = cb;
	mutex_unlock(&nv_rs_quiesce_cb_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_bridge_register_quiesce_cb);

void nv_rs_uvm_bridge_register_remove_cb(nv_rs_uvm_remove_cb_t cb);
void nv_rs_uvm_bridge_register_remove_cb(nv_rs_uvm_remove_cb_t cb)
{
	mutex_lock(&nv_rs_quiesce_cb_lock);
	nv_rs_uvm_remove_cb = cb;
	mutex_unlock(&nv_rs_quiesce_cb_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_bridge_register_remove_cb);

void nv_rs_uvm_bridge_register_freeze_cb(nv_rs_uvm_incarnation_cb_t cb);
void nv_rs_uvm_bridge_register_freeze_cb(nv_rs_uvm_incarnation_cb_t cb)
{
	mutex_lock(&nv_rs_quiesce_cb_lock);
	nv_rs_uvm_freeze_cb = cb;
	mutex_unlock(&nv_rs_quiesce_cb_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_bridge_register_freeze_cb);

void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid, u64 incarnation);
void nv_rs_uvm_notify_gpu_remove_uuid(const u8 *uuid, u64 incarnation)
{
	if (!uuid)
		return;
	mutex_lock(&nv_rs_quiesce_cb_lock);
	if (nv_rs_uvm_remove_cb)
		nv_rs_uvm_remove_cb(uuid, incarnation);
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

static bool nv_rs_uvm_has_unfrozen_retained_locked(const u8 *uuid, u64 incarnation)
{
	struct nv_rs_retained_uvm_backing *entry;

	list_for_each_entry(entry, &nv_rs_retained_uvm_list, node) {
		if (entry->permanently_frozen || !entry->has_uuid ||
		    memcmp(entry->uuid, uuid, sizeof(entry->uuid)) != 0)
			continue;
		if (nv_rs_uvm_backing_is_frozen_locked(entry->uuid, entry->incarnation)) {
			entry->permanently_frozen = true;
			continue;
		}
		if (incarnation == 0 || entry->incarnation == 0 ||
		    entry->incarnation == incarnation)
			return true;
	}
	return false;
}

static bool nv_rs_uvm_release_retained_list_uuid(u32 gpu_id, const u8 *uuid, u64 incarnation)
{
	LIST_HEAD(to_free);
	struct nv_rs_retained_uvm_backing *entry, *tmp;
	bool ok = false;

	if (!uuid)
		return true;
	/* Hold nv_rs_retained_uvm_lock continuously across the incarnation-scoped quiescence
	 * check, stale teardown-failed channel purge, and list detach so a newer attachment
	 * reusing the same UUID can never detach an unconfirmed or frozen older attachment's
	 * retained backing. */
	mutex_lock(&nv_rs_retained_uvm_lock);
	if (nv_rs_uvm_bridge_purge_quiesced_channels_for_gpu(gpu_id, uuid, incarnation)) {
		list_for_each_entry_safe(entry, tmp, &nv_rs_retained_uvm_list, node) {
			bool inc_ok;

			if (entry->permanently_frozen || !entry->has_uuid ||
			    memcmp(entry->uuid, uuid, sizeof(entry->uuid)) != 0)
				continue;
			if (nv_rs_uvm_backing_is_frozen_locked(entry->uuid, entry->incarnation)) {
				entry->permanently_frozen = true;
				continue;
			}
			if (entry->incarnation == incarnation) {
				inc_ok = true;
			} else {
				/* Allow release of another incarnation ONLY if RM verified
				 * same-PCI-device adoption or independent quiescence for it. */
				inc_ok = nv_rs_uvm_bridge_gpu_is_quiesced_for_gpu(
					gpu_id, entry->uuid, entry->incarnation);
			}
			if (inc_ok)
				list_move_tail(&entry->node, &to_free);
		}
		ok = !nv_rs_uvm_has_unfrozen_retained_locked(uuid, incarnation);
	} else if (!nv_rs_uvm_backing_is_frozen_locked(uuid, incarnation) &&
		   !nv_rs_uvm_has_unfrozen_retained_locked(uuid, incarnation) &&
		   nv_rs_uvm_bridge_gpu_incarnation(uuid) == 0) {
		ok = true;
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
	list_for_each_entry_safe(entry, tmp, &to_free, node) {
		void *ptr = entry->cpu_ptr;
		size_t sz = entry->alloc_size;
		bool exact = entry->pages_exact;

		list_del(&entry->node);
		kfree(entry);
		if (ptr) {
			if (exact)
				free_pages_exact(ptr, sz);
			else
				kvfree(ptr);
		}
		module_put(THIS_MODULE);
	}
	return ok;
}

void nv_rs_uvm_freeze_retained_backing_uuid_slot(const u8 *uuid, u64 incarnation,
						 void **slot_inout);
void nv_rs_uvm_freeze_retained_backing_uuid_slot(const u8 *uuid, u64 incarnation,
						 void **slot_inout)
{
	struct nv_rs_retained_uvm_backing *entry;
	struct nv_rs_frozen_uvm_uuid *fresh = NULL;
	struct nv_rs_frozen_uvm_uuid *cand = NULL;
	bool from_caller = false;

	if (!uuid)
		return;
	if (slot_inout && *slot_inout) {
		cand = *slot_inout;
		from_caller = true;
	} else {
		fresh = kzalloc(sizeof(*fresh), GFP_KERNEL);
		cand = fresh;
	}
	/* Record the frozen incarnation cutoff FIRST under nv_rs_retained_uvm_lock so any
	 * concurrent retain_commit or bridge quarantine/free check immediately sees this
	 * attachment as frozen, then notify the bridge under nv_rs_quiesce_cb_lock (strict
	 * lock order: never hold nv_rs_retained_uvm_lock across nv_rs_quiesce_cb_lock), then
	 * re-scan nv_rs_retained_uvm_list for any concurrent handoffs. */
	mutex_lock(&nv_rs_retained_uvm_lock);
	nv_rs_uvm_record_frozen_locked(uuid, incarnation, &cand);
	list_for_each_entry(entry, &nv_rs_retained_uvm_list, node) {
		if (entry->has_uuid &&
		    memcmp(entry->uuid, uuid, sizeof(entry->uuid)) == 0 &&
		    (incarnation == 0 || entry->incarnation == 0 ||
		     entry->incarnation <= incarnation))
			entry->permanently_frozen = true;
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
	if (from_caller) {
		if (!cand)
			*slot_inout = NULL;
	} else {
		kfree(cand);
	}

	mutex_lock(&nv_rs_quiesce_cb_lock);
	if (nv_rs_uvm_freeze_cb)
		nv_rs_uvm_freeze_cb(uuid, incarnation);
	mutex_unlock(&nv_rs_quiesce_cb_lock);

	mutex_lock(&nv_rs_retained_uvm_lock);
	list_for_each_entry(entry, &nv_rs_retained_uvm_list, node) {
		if (entry->has_uuid &&
		    memcmp(entry->uuid, uuid, sizeof(entry->uuid)) == 0 &&
		    (incarnation == 0 || entry->incarnation == 0 ||
		     entry->incarnation <= incarnation))
			entry->permanently_frozen = true;
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
}

void nv_rs_uvm_freeze_retained_backing_uuid(const u8 *uuid, u64 incarnation);
void nv_rs_uvm_freeze_retained_backing_uuid(const u8 *uuid, u64 incarnation)
{
	nv_rs_uvm_freeze_retained_backing_uuid_slot(uuid, incarnation, NULL);
}

bool nv_rs_uvm_try_release_retained_backing_uuid(u32 gpu_id, const u8 *uuid, u64 incarnation);
bool nv_rs_uvm_try_release_retained_backing_uuid(u32 gpu_id, const u8 *uuid, u64 incarnation)
{
	bool list_ok;
	bool cb_ok = true;

	if (!uuid)
		return true;
	list_ok = nv_rs_uvm_release_retained_list_uuid(gpu_id, uuid, incarnation);
	mutex_lock(&nv_rs_quiesce_cb_lock);
	if (nv_rs_uvm_quiesce_cb)
		cb_ok = nv_rs_uvm_quiesce_cb(gpu_id, uuid, incarnation);
	mutex_unlock(&nv_rs_quiesce_cb_lock);
	return list_ok && cb_ok;
}

void nv_rs_uvm_release_retained_backing_uuid(u32 gpu_id, const u8 *uuid, u64 incarnation);
void nv_rs_uvm_release_retained_backing_uuid(u32 gpu_id, const u8 *uuid, u64 incarnation)
{
	(void)nv_rs_uvm_try_release_retained_backing_uuid(gpu_id, uuid, incarnation);
}

void nv_rs_uvm_retain_commit(void *handle, const u8 *uuid, u64 incarnation, void *cpu_ptr,
			     size_t alloc_size, bool pages_exact);
void nv_rs_uvm_retain_commit(void *handle, const u8 *uuid, u64 incarnation, void *cpu_ptr,
			     size_t alloc_size, bool pages_exact)
{
	struct nv_rs_retained_uvm_backing *entry = handle;
	bool quiesced = false;

	if (!cpu_ptr) {
		kfree(entry);
		return;
	}
	mutex_lock(&nv_rs_retained_uvm_lock);
	if (uuid && !nv_rs_uvm_backing_is_frozen_locked(uuid, incarnation) &&
	    nv_rs_uvm_bridge_purge_quiesced_channels(uuid, incarnation)) {
		quiesced = true;
	} else if (entry) {
		bool is_frozen = uuid && nv_rs_uvm_backing_is_frozen_locked(uuid, incarnation);

		if (uuid) {
			memcpy(entry->uuid, uuid, sizeof(entry->uuid));
			entry->has_uuid = true;
		} else {
			memset(entry->uuid, 0, sizeof(entry->uuid));
			entry->has_uuid = false;
		}
		entry->incarnation = incarnation;
		entry->permanently_frozen = is_frozen;
		entry->cpu_ptr = cpu_ptr;
		entry->alloc_size = alloc_size;
		entry->pages_exact = pages_exact;
		/* Pin nvidia_rs.ko while unconfirmed host DMA backing remains retained so
		 * rmmod returns -EBUSY instead of unloading and leaking DMA-visible pages
		 * before RM confirms quiescence or PCI disconnect/drain. */
		__module_get(THIS_MODULE);
		list_add_tail(&entry->node, &nv_rs_retained_uvm_list);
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

void nv_rs_uvm_retain_commit_frozen(void *handle, const u8 *uuid, u64 incarnation, void *cpu_ptr,
				    size_t alloc_size, bool pages_exact);
void nv_rs_uvm_retain_commit_frozen(void *handle, const u8 *uuid, u64 incarnation, void *cpu_ptr,
				    size_t alloc_size, bool pages_exact)
{
	struct nv_rs_retained_uvm_backing *entry = handle;

	if (!cpu_ptr) {
		kfree(entry);
		return;
	}
	mutex_lock(&nv_rs_retained_uvm_lock);
	if (entry) {
		if (uuid) {
			memcpy(entry->uuid, uuid, sizeof(entry->uuid));
			entry->has_uuid = true;
		} else {
			memset(entry->uuid, 0, sizeof(entry->uuid));
			entry->has_uuid = false;
		}
		entry->incarnation = incarnation;
		entry->permanently_frozen = true;
		entry->cpu_ptr = cpu_ptr;
		entry->alloc_size = alloc_size;
		entry->pages_exact = pages_exact;
		__module_get(THIS_MODULE);
		list_add_tail(&entry->node, &nv_rs_retained_uvm_list);
	}
	mutex_unlock(&nv_rs_retained_uvm_lock);
}
EXPORT_SYMBOL(nv_rs_uvm_retain_commit_frozen);
