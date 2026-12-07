/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_UVM_NODE_H
#define NV_RS_UVM_NODE_H
struct device;
int nv_rs_uvm_node_init(void);
void nv_rs_uvm_node_exit(void);
void nv_rs_uvm_unmap_gpu_dev(struct device *dev);
void nv_rs_uvm_schedule_deferred_drain(void);
void nv_rs_uvm_reclaim_kept_trees_rmapi_locked(void);
#endif
