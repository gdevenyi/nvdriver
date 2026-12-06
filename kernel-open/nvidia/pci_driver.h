/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PCI_DRIVER_H
#define NV_RS_PCI_DRIVER_H
#include <linux/types.h>
int nv_rs_pci_driver_register(void);
void nv_rs_pci_driver_unregister(void);
#ifdef NV_RS_PCI_TEST_EDU
static inline bool nv_rs_module_is_draining(void) { return false; }
static inline void nv_rs_retained_pin_get(void) {}
static inline void nv_rs_retained_pin_put(void) {}
static inline void nv_rs_pci_clear_pending_uvm_uuid(const u8 *uuid) { (void)uuid; }
#else
bool nv_rs_module_is_draining(void);
void nv_rs_retained_pin_get(void);
void nv_rs_retained_pin_put(void);
void nv_rs_pci_clear_pending_uvm_uuid(const u8 *uuid);
#endif
#endif
