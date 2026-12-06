/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PCI_DRIVER_H
#define NV_RS_PCI_DRIVER_H
#include <linux/types.h>
struct pci_dev;
int nv_rs_pci_driver_register(void);
void nv_rs_pci_driver_unregister(void);
u64 nv_rs_pci_reattach_capture_seq(struct pci_dev *pdev);
void nv_rs_pci_schedule_reattach(struct pci_dev *pdev, u64 expected_seq);
#endif
