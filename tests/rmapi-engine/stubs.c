/* Host test stubs and programmable BAR0/PRAMIN/VRAM mock for `src/nvidia/kernel/rmapi_engine.rs`. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MOCK_VRAM_BYTES (4u * 1024u * 1024u)
#define MOCK_WRITE_LOG_CAP 128u
#define MOCK_READ_LOG_CAP 256u

static uint8_t mock_vram[MOCK_VRAM_BYTES];
static uint32_t mock_pramin_win;
static uint32_t mock_mmu_ctrl = 0x00ff8000u;
static int mock_fail_bus_flush;
static uint64_t mock_fail_vram_read_addr;
static uint32_t mock_fail_vram_read_skip;
static uint32_t mock_fail_vram_read_remaining;
static uint64_t mock_fail_vram_write_addr;
static uint32_t mock_fail_vram_write_skip;
static uint32_t mock_fail_vram_write_remaining;
static uint64_t mock_fail_vram_write2_addr;
static uint32_t mock_fail_vram_write2_skip;
static uint32_t mock_fail_vram_write2_remaining;
static uint64_t mock_vram_write_log[MOCK_WRITE_LOG_CAP];
static uint32_t mock_vram_write_log_len;
static uint64_t mock_vram_read_log[MOCK_READ_LOG_CAP];
static uint32_t mock_vram_read_log_len;
static uint32_t mock_vram_read_log_overflow;

void nv_rs_test_mock_reset(void) {
    memset(mock_vram, 0, sizeof(mock_vram));
    mock_pramin_win = 0;
    mock_mmu_ctrl = 0x00ff8000u;
    mock_fail_bus_flush = 0;
    mock_fail_vram_read_addr = UINT64_MAX;
    mock_fail_vram_read_skip = 0;
    mock_fail_vram_read_remaining = 0;
    mock_fail_vram_write_addr = UINT64_MAX;
    mock_fail_vram_write_skip = 0;
    mock_fail_vram_write_remaining = 0;
    mock_fail_vram_write2_addr = UINT64_MAX;
    mock_fail_vram_write2_skip = 0;
    mock_fail_vram_write2_remaining = 0;
    mock_vram_write_log_len = 0;
    mock_vram_read_log_len = 0;
    mock_vram_read_log_overflow = 0;
}

void nv_rs_test_mock_set_fail_bus_flush(int fail) {
    mock_fail_bus_flush = fail;
}

void nv_rs_test_mock_set_mmu_ctrl(uint32_t val) {
    mock_mmu_ctrl = val;
}

void nv_rs_test_mock_fail_vram_read(uint64_t vram_addr, uint32_t skip_hits, uint32_t fail_count) {
    mock_fail_vram_read_addr = vram_addr;
    mock_fail_vram_read_skip = skip_hits;
    mock_fail_vram_read_remaining = fail_count;
}

void nv_rs_test_mock_fail_vram_write(uint64_t vram_addr, uint32_t skip_hits, uint32_t fail_count) {
    mock_fail_vram_write_addr = vram_addr;
    mock_fail_vram_write_skip = skip_hits;
    mock_fail_vram_write_remaining = fail_count;
}

void nv_rs_test_mock_fail_vram_write2(uint64_t vram_addr, uint32_t skip_hits, uint32_t fail_count) {
    mock_fail_vram_write2_addr = vram_addr;
    mock_fail_vram_write2_skip = skip_hits;
    mock_fail_vram_write2_remaining = fail_count;
}

void nv_rs_test_mock_clear_write_log(void) {
    mock_vram_write_log_len = 0;
}

uint32_t nv_rs_test_mock_write_log_len(void) {
    return mock_vram_write_log_len;
}

uint64_t nv_rs_test_mock_write_log_get(uint32_t idx) {
    return idx < mock_vram_write_log_len ? mock_vram_write_log[idx] : UINT64_MAX;
}

void nv_rs_test_mock_clear_read_log(void) {
    mock_vram_read_log_len = 0;
    mock_vram_read_log_overflow = 0;
}

uint32_t nv_rs_test_mock_read_log_len(void) {
    return mock_vram_read_log_len;
}

bool nv_rs_test_mock_read_log_overflowed(void) {
    return mock_vram_read_log_overflow != 0;
}

uint64_t nv_rs_test_mock_read_log_get(uint32_t idx) {
    return idx < mock_vram_read_log_len ? mock_vram_read_log[idx] : UINT64_MAX;
}

uint32_t nv_rs_test_mock_vram_read32(uint64_t phys) {
    if (phys + 4u > MOCK_VRAM_BYTES) {
        return 0;
    }
    uint32_t v = 0;
    memcpy(&v, &mock_vram[phys], sizeof(v));
    return v;
}

uint64_t nv_rs_test_mock_vram_read64(uint64_t phys) {
    if (phys + 8u > MOCK_VRAM_BYTES) {
        return 0;
    }
    uint64_t v = 0;
    memcpy(&v, &mock_vram[phys], sizeof(v));
    return v;
}

void nv_rs_test_mock_vram_write32(uint64_t phys, uint32_t val) {
    if (phys + 4u <= MOCK_VRAM_BYTES) {
        memcpy(&mock_vram[phys], &val, sizeof(val));
    }
}

void nv_rs_test_mock_vram_write64(uint64_t phys, uint64_t val) {
    if (phys + 8u <= MOCK_VRAM_BYTES) {
        memcpy(&mock_vram[phys], &val, sizeof(val));
    }
}

static int mock_bar0_read32(uint64_t offset, uint32_t *value) {
    if (!value) {
        return -22;
    }
    if (offset == 0x1700u) {
        *value = mock_pramin_win;
        return 0;
    }
    if (offset >= 0x700000u && offset < 0x800000u) {
        uint64_t phys = ((uint64_t)mock_pramin_win << 16) + (offset - 0x700000u);
        if (mock_vram_read_log_len < MOCK_READ_LOG_CAP) {
            mock_vram_read_log[mock_vram_read_log_len++] = phys;
        } else {
            mock_vram_read_log_overflow = 1;
        }
        if (phys == mock_fail_vram_read_addr) {
            if (mock_fail_vram_read_skip > 0) {
                mock_fail_vram_read_skip--;
            } else if (mock_fail_vram_read_remaining > 0) {
                mock_fail_vram_read_remaining--;
                return -5;
            }
        }
        *value = nv_rs_test_mock_vram_read32(phys);
        return 0;
    }
    if (offset == 0x70000u) {
        if (mock_fail_bus_flush) {
            return -5;
        }
        *value = 0;
        return 0;
    }
    if (offset == 0x100c80u) {
        *value = mock_mmu_ctrl;
        return 0;
    }
    *value = 0;
    return 0;
}

static int mock_bar0_write32(uint64_t offset, uint32_t value) {
    if (offset == 0x1700u) {
        mock_pramin_win = value;
        return 0;
    }
    if (offset >= 0x700000u && offset < 0x800000u) {
        uint64_t phys = ((uint64_t)mock_pramin_win << 16) + (offset - 0x700000u);
        if (mock_vram_write_log_len < MOCK_WRITE_LOG_CAP) {
            mock_vram_write_log[mock_vram_write_log_len++] = phys;
        }
        if (phys == mock_fail_vram_write_addr) {
            if (mock_fail_vram_write_skip > 0) {
                mock_fail_vram_write_skip--;
            } else if (mock_fail_vram_write_remaining > 0) {
                mock_fail_vram_write_remaining--;
                return -5;
            }
        }
        if (phys == mock_fail_vram_write2_addr) {
            if (mock_fail_vram_write2_skip > 0) {
                mock_fail_vram_write2_skip--;
            } else if (mock_fail_vram_write2_remaining > 0) {
                mock_fail_vram_write2_remaining--;
                return -5;
            }
        }
        nv_rs_test_mock_vram_write32(phys, value);
        return 0;
    }
    if (offset == 0x70000u && mock_fail_bus_flush) {
        return -5;
    }
    return 0;
}

int nv_rs_pci_read32(void *pci, uint64_t offset, uint32_t *value) {
    (void)pci;
    return mock_bar0_read32(offset, value);
}

int nv_rs_pci_write32(void *pci, uint64_t offset, uint32_t value) {
    (void)pci;
    return mock_bar0_write32(offset, value);
}

int nv_rs_pci_read32_removed(void *pci, uint64_t offset, uint32_t *value) {
    (void)pci;
    return mock_bar0_read32(offset, value);
}

int nv_rs_pci_write32_removed(void *pci, uint64_t offset, uint32_t value) {
    (void)pci;
    return mock_bar0_write32(offset, value);
}

bool nv_rs_pci_is_disconnected(void *pci) {
    (void)pci;
    return false;
}

int nv_rs_pci_read32_irq(void *pci, uint64_t offset, uint32_t *value) {
    (void)pci;
    return mock_bar0_read32(offset, value);
}

int nv_rs_pci_write32_irq(void *pci, uint64_t offset, uint32_t value) {
    (void)pci;
    return mock_bar0_write32(offset, value);
}

int nv_rs_pci_bar1_map(void *pci, uint64_t offset, uint64_t bytes) {
    (void)pci;
    (void)offset;
    (void)bytes;
    return -95;
}

void nv_rs_pci_bar1_unmap(void *pci) {
    (void)pci;
}

int nv_rs_pci_bar1_read32(void *pci, uint64_t offset, uint32_t *value) {
    (void)pci;
    (void)offset;
    if (value) {
        *value = 0;
    }
    return -95;
}

int nv_rs_pci_bar1_write32(void *pci, uint64_t offset, uint32_t value) {
    (void)pci;
    (void)offset;
    (void)value;
    return -95;
}

bool nv_rs_rmapi_userd_block_available(uint32_t gpu_id, uint32_t block, uint64_t owner) {
    (void)gpu_id;
    (void)block;
    (void)owner;
    return true;
}

int nv_rs_pci_bar1_bytes(void *pci, uint64_t *bytes) {
    (void)pci;
    if (bytes) {
        *bytes = 0;
    }
    return 0;
}

void nv_rs_bringup_note(void *pci, uint32_t code, uint32_t value) {
    (void)pci;
    (void)code;
    (void)value;
}

void nv_rs_os_busy_us(uint32_t microseconds) {
    (void)microseconds;
}

void nv_rs_os_schedule_tick(void) {}

bool nv_rs_live_pci_irq(void) {
    return false;
}

int nv_rs_irq_bind(void *irq, const void *ops, void *context) {
    (void)irq;
    (void)ops;
    (void)context;
    return 0;
}

int nv_rs_irq_arm(void *irq) {
    (void)irq;
    return 0;
}

int nv_rs_irq_quiesce(void *irq) {
    (void)irq;
    return 0;
}

int nv_rs_uvm_alloc_fault_ring(
    uint32_t gpu_id,
    uint64_t *dma_out,
    void **cpu_out,
    void **dev_out,
    uint32_t *entries_out
) {
    (void)gpu_id;
    (void)dma_out;
    (void)cpu_out;
    (void)dev_out;
    (void)entries_out;
    return -95;
}

void nv_rs_uvm_free_fault_ring(void *dev_ptr, void *cpu_ptr, uint64_t dma_addr) {
    (void)dev_ptr;
    (void)cpu_ptr;
    (void)dma_addr;
}

void nv_rs_uvm_fault_poll_start(void) {}

void nv_rs_uvm_fault_poll_stop(void) {}

int nv_rs_runtime_request_gr_reset(void *pci) {
    (void)pci;
    return -95;
}

int nv_rs_runtime_request_hshub_update(
    void *pci,
    uint32_t cfg0,
    uint32_t cfg1,
    uint32_t cfg2,
    uint32_t cfg6
) {
    (void)pci;
    (void)cfg0;
    (void)cfg1;
    (void)cfg2;
    (void)cfg6;
    return -95;
}

uint32_t nv_rs_rmapi_os_page_dma(
    uint32_t gpu_id,
    uint64_t token,
    uint64_t page_index,
    uint64_t *dma_out
) {
    (void)gpu_id;
    (void)token;
    (void)page_index;
    (void)dma_out;
    return 0x56u;
}

void nv_rs_nvlink_link_log(
    uint32_t gpu_a,
    uint32_t link_a,
    uint32_t gpu_b,
    uint32_t link_b,
    uint32_t state_a,
    uint32_t state_b
) {
    (void)gpu_a;
    (void)link_a;
    (void)gpu_b;
    (void)link_b;
    (void)state_a;
    (void)state_b;
}

void nv_rs_nvlink_hshub_log(
    uint32_t gpu_id,
    uint32_t peer_id,
    uint32_t link_mask,
    uint32_t cfg0,
    uint32_t cfg1,
    uint32_t cfg2
) {
    (void)gpu_id;
    (void)peer_id;
    (void)link_mask;
    (void)cfg0;
    (void)cfg1;
    (void)cfg2;
}
