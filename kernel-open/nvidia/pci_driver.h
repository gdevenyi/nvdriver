/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PCI_DRIVER_H
#define NV_RS_PCI_DRIVER_H
struct pci_dev;
int nv_rs_pci_driver_register(void);
void nv_rs_pci_driver_unregister(void);
void nv_rs_pci_schedule_reattach(struct pci_dev *pdev);
#endif
