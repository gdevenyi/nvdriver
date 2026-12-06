#define NV_RS_PCI_HOST_FIXTURE
#define NV_RS_PCI_MOCK_MMIO_DWORDS (0x420000u / 4u)
#define NV_RS_PCI_FIXTURE_REATTACH_HOOK
#include "pci_mock.h"
static unsigned int fixture_reattach_calls;
static struct pci_dev *fixture_reattach_last_pdev;
static u64 fixture_reattach_seq = 1u;
static u64 fixture_reattach_last_seq;
static u64 nv_rs_pci_reattach_capture_seq(struct pci_dev *pdev)
{
    (void)pdev;
    return fixture_reattach_seq;
}
static void nv_rs_pci_schedule_reattach(struct pci_dev *pdev, u64 expected_seq)
{
    /* BAR0, region 0, and PCI enable MUST already be released before reattach runs. */
    assert(pdev && pdev->region == 0 && pdev->mappings == 0 && pdev->enables == 0);
    fixture_reattach_calls++;
    fixture_reattach_last_pdev = pdev;
    fixture_reattach_last_seq = expected_seq;
}
#include "../../../kernel-open/nvidia/pci_adapter.c"
#include <stdio.h>
static struct pci_driver own={"nvidia_rs"},other={"nvidia"};
static unsigned int checks;
#define CHECK(v) do{assert(v);checks++;}while(0)
static struct pci_dev initial(void){struct pci_dev p={0};p.driver=&own;p.vendor=0x10de;p.class=0x030200;p.references=1;p.start=0x100000;p.length=sizeof mmio;p.flags=IORESOURCE_MEM;return p;}
static void clean(struct pci_dev*p){CHECK(p->references==1&&p->enables==0&&p->region==0&&p->mappings==0&&allocations==0);}
int main(void){
 struct pci_dev p=initial();struct nv_rs_pci *lease=(void*)1;current=&p;(void)current;
 p.driver=&other;CHECK(nv_rs_pci_open(&p,&lease)==-EPERM&&lease==NULL);clean(&p);
 p=initial();p.class=0x030100;CHECK(nv_rs_pci_open(&p,&lease)==-ENODEV);clean(&p);
 p=initial();p.length=0xa00;CHECK(nv_rs_pci_open(&p,&lease)==-ENXIO);clean(&p);
 for(fail_at=1;fail_at<=5;fail_at++){p=initial();lease=(void*)1;CHECK(nv_rs_pci_open(&p,&lease)!=0&&lease==NULL);clean(&p);}fail_at=0;
 p=initial();CHECK(!nv_rs_pci_open(&p,&lease));CHECK(p.references==2&&p.region&&p.enables==1&&p.mappings==1);CHECK(p.dev.mask==UINT32_MAX);
 struct pci_dev second=initial();
 struct nv_rs_pci *second_lease=NULL;
 CHECK(!nv_rs_pci_open(&second,&second_lease));
 unsigned long first_flags=nv_rs_pci_timer_irq_lock(lease);
 CHECK(lease->timer_irq.held&&!second_lease->timer_irq.held);
 unsigned long fifo_flags=nv_rs_pci_fifo_irq_lock(lease);
 CHECK(lease->fifo_irq.held&&!second_lease->fifo_irq.held);
 nv_rs_pci_fifo_irq_unlock(lease,fifo_flags);
 CHECK(!lease->fifo_irq.held&&lease->timer_irq.held);
 unsigned long second_flags=nv_rs_pci_timer_irq_lock(second_lease);
 nv_rs_pci_timer_irq_unlock(lease,first_flags);
 CHECK(!lease->timer_irq.held&&second_lease->timer_irq.held);
 nv_rs_pci_timer_irq_unlock(second_lease,second_flags);
 CHECK(!second_lease->timer_irq.held);
 nv_rs_pci_put(second_lease);
 CHECK(second.references==1&&!second.enables&&!second.region&&!second.mappings&&allocations==1);
 u64 mapped=1,physical=2,extent=3;
 CHECK(!nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent));
 CHECK(mapped==(u64)(unsigned long)mmio&&physical==p.start&&extent==p.length);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(nv_rs_pci_bar0_info(lease,NULL,&physical,&extent)==-EINVAL);
 CHECK(nv_rs_pci_bar0_info(NULL,&mapped,&physical,&extent)==-EINVAL);
 p.disconnected=true;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);p.disconnected=false;
 /* Lookup never acquires resources or changes another driver's device. */
 struct pci_dev target=initial();target.driver=&other;target.domain=0x12345;target.bus=255;target.slot=31;target.function=7;lookup_device=&target;
 bool present=true;unsigned int queries=lookup_calls;
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);
 CHECK(target.references==1&&lookup_gets==1&&lookup_puts==1&&target.enables==0&&target.region==0&&target.mappings==0&&target.driver==&other);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,6,&present)&&!present);CHECK(lookup_calls==queries+2&&lookup_gets==1&&lookup_puts==1);
 target.disconnected=true;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&!present);CHECK(target.references==1&&lookup_gets==lookup_puts);target.disconnected=false;
 queries=lookup_calls;
 const u32 bad[][4]={{0x80000000u,0,0,0},{UINT32_MAX,0,0,0},{0,256,0,0},{0,0,32,0},{0,0,0,8}};
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++){present=true;CHECK(nv_rs_pci_function_present(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],&present)==-EINVAL&&!present);}
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_function_present(lease,0,0,0,0,NULL)==-EINVAL);CHECK(nv_rs_pci_function_present(NULL,0,0,0,0,&present)==-EINVAL&&!present);
 target.domain=INT_MAX;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);CHECK(target.references==1&&lookup_gets==lookup_puts);
 /* Config reads are separate from presence and preserve absent/error values. */
 u32 cfg=0;config_space[0xffc/4]=UINT32_MAX;
 CHECK(!nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0xffc,&cfg)&&cfg==UINT32_MAX);
 CHECK(target.references==1&&lookup_gets==lookup_puts&&config_reads==1);
 cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,6,0,&cfg)==-ENOENT&&cfg==0);
 target.disconnected=true;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-ENODEV&&cfg==0);target.disconnected=false;
 config_read_error=0x86;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-EIO&&cfg==0);config_read_error=0;
 CHECK(target.references==1&&lookup_gets==lookup_puts);
 queries=lookup_calls;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,1,&cfg)==-EINVAL);CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0x1000,&cfg)==-ERANGE);
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++)CHECK(nv_rs_pci_read_config32(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],0,&cfg)==-EINVAL);
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_read_config32(lease,0,0,0,0,0,NULL)==-EINVAL);
 CHECK(!mmio_reads&&!mmio_writes&&target.enables==0&&target.region==0&&target.mappings==0);
 /* Looking up our own owned device balances its extra temporary reference too. */
 lookup_device=&p;CHECK(!nv_rs_pci_function_present(lease,0,0,0,0,&present)&&present);CHECK(p.references==2);
 lookup_device=NULL;
 u32 v=0xabcdef;CHECK(nv_rs_pci_read32(lease,1,&v)==-EINVAL&&v==0xabcdef);CHECK(nv_rs_pci_read32(lease,sizeof mmio,&v)==-ERANGE);
 CHECK(!nv_rs_pci_write32(lease,4,0x12345678));CHECK(!nv_rs_pci_read32(lease,4,&v)&&v==0x12345678);CHECK(!nv_rs_pci_flush32(lease,4,&v));
 CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);CHECK(nv_rs_pci_dma_acquire(lease,32)==-EBUSY);CHECK(p.dev.mask==((1ULL<<48)-1));
 nv_rs_pci_dma_release(lease);CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);nv_rs_pci_dma_release(lease);CHECK(!nv_rs_pci_negotiate_dma(lease,32));
 CHECK(nv_rs_pci_negotiate_dma(lease,0)==-EINVAL);CHECK(nv_rs_pci_negotiate_dma(lease,65)==-EINVAL);
 /* Widening raises only the streaming mask: 32-bit leases, old and new, and the coherent mask stay. */
 CHECK(!nv_rs_pci_dma_acquire(lease,32));CHECK(!nv_rs_pci_widen_dma(lease,47));CHECK(p.dev.stream==((1ULL<<47)-1)&&p.dev.mask==UINT32_MAX);
 CHECK(!nv_rs_pci_dma_acquire(lease,32));CHECK(!nv_rs_pci_widen_dma(lease,40));CHECK(p.dev.stream==((1ULL<<47)-1));CHECK(nv_rs_pci_widen_dma(lease,65)==-EINVAL);
 /* One log line when the mask is raised; a refused raise keeps the mask and warns once per device. */
 CHECK(dev_infos==1&&dev_warns==0);fail_at=6;CHECK(nv_rs_pci_widen_dma(lease,64)==-EIO);CHECK(nv_rs_pci_widen_dma(lease,64)==-EIO);fail_at=0;
 CHECK(dev_warns==1&&dev_infos==1&&p.dev.stream==((1ULL<<47)-1));
 nv_rs_pci_dma_release(lease);nv_rs_pci_dma_release(lease);
 p.pcie = true;
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 CHECK(!nv_rs_pci_quiesce_dma(lease) && !p.master);
 p.command_read_error = -EIO;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.command_read_error = 0;
 p.pending_timeout = true;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -ETIMEDOUT);
 p.pending_timeout = false;
 p.device_status = PCI_EXP_DEVSTA_TRPND;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status = U16_MAX;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status = 0;
 p.device_status_read_error = -EIO;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status_read_error = 0;
 p.pcie = false;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -ENODEV);
 CHECK(!nv_rs_pci_bus_master(lease,true)&&p.master);CHECK(nv_rs_pci_get(lease));nv_rs_pci_mark_removed(lease);CHECK(nv_rs_pci_is_removed(lease));CHECK(nv_rs_pci_read32(lease,0,&v)==-ENODEV);CHECK(nv_rs_pci_write32(lease,0,0)==-ENODEV);CHECK(nv_rs_pci_dma_acquire(lease,32)==-ENODEV);CHECK(nv_rs_pci_bus_master(lease,true)==-ENODEV);
 queries=lookup_calls;present=true;CHECK(nv_rs_pci_function_present(lease,0,0,0,0,&present)==-ENODEV&&!present&&lookup_calls==queries);
 mapped=11;physical=22;extent=33;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);
 CHECK(mapped==11&&physical==22&&extent==33);
 nv_rs_pci_put(lease);CHECK(p.references==2&&p.region==1);nv_rs_pci_put(lease);clean(&p);CHECK(!p.master);CHECK(warnings==0);
 /* Exercise the real remove and deferred-drain paths. */
 p=initial();p.pcie=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);
 nv_rs_pci_retain_devinit_dma(lease);
 CHECK(fixture_pci_module_refs==1);
 p.pending_timeout=true;
 nv_rs_pci_mark_removed(lease);
 p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-ETIMEDOUT);
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-ETIMEDOUT);
 p.pending_timeout=false;p.master=true;p.dev.locked=true;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EBUSY&&p.master);
 p.dev.locked=false;p.driver=&other;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EBUSY&&p.master);
 p.driver=NULL;
 CHECK(!nv_rs_pci_drain_removed_dma(lease)&&!p.master);
 /* A new driver can enable DMA before the drained owner's last put. */
 p.driver=&other;
 CHECK(!pci_enable_device_mem(&p));
 pci_set_master(&p);
 nv_rs_pci_put(lease);
 CHECK(p.master&&p.enables==1);
 pci_disable_device(&p);clean(&p);
 CHECK(fixture_pci_module_refs==0);

 /* A rebinding probe owns the device lock. It can drain the old binding
  * before BAR setup, even though the unbound worker cannot take that lock. */
 p=initial();p.pcie=true;p.pending_timeout=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);
 nv_rs_pci_mark_removed(lease);
 p.dev.locked=true;
 CHECK(nv_rs_pci_open(&p,&second_lease)==-ETIMEDOUT&&!second_lease);
 CHECK(fixture_pci_module_refs==1&&p.region==1&&p.mappings==1);
 p.pending_timeout=false;
 CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN&&!second_lease);
 CHECK(!nv_rs_pci_drain_removed_dma(lease));
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 CHECK(!nv_rs_pci_open(&p,&second_lease));
 nv_rs_pci_mark_removed(second_lease);nv_rs_pci_put(second_lease);clean(&p);

 /* A permanent config error must keep the pin and mappings until disconnect. */
 p=initial();p.pcie=true;p.command_read_error=-EIO;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);nv_rs_pci_mark_removed(lease);p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EIO&&fixture_pci_module_refs==1);
 p.disconnected=true;
 CHECK(!nv_rs_pci_drain_removed_dma(lease));
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);

 /* A retained Pascal flush page stays pinned through remove(), blocks premature
  * reclaim while locked/bound/unready, reclaims on disconnect, and releases BAR0
  * so a later probe of the same PCI function succeeds cleanly. */
 p=initial();p.pcie=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_pascal_flush(lease,0x100c10u,0x100u,false,true);
 CHECK(fixture_pci_module_refs==1);
 nv_rs_pci_mark_removed(lease);
 p.dev.locked=true;
 CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,0x100u,false,true)==-EBUSY);
 p.dev.locked=false;
 CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,0x100u,false,true)==-EBUSY);
 p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,0x100u,false,false)==-EBUSY);
 p.disconnected=true;
 CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,0x100u,false,false)==2);
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 p.disconnected=false;p.driver=&own;
 CHECK(!nv_rs_pci_open(&p,&second_lease));
 nv_rs_pci_mark_removed(second_lease);nv_rs_pci_put(second_lease);clean(&p);

 /* Post-unbind engine teardown retry on a removed PCI lease:
  * - Initially retains flush page with teardown_ready=false;
  * - Removed BAR0 accessors work ONLY inside begin/end_and_drain while ordinary
  *   nv_rs_pci_read32/write32 continue returning -ENODEV;
  * - GM107 halt-GR path refuses to clear the flush page until FECS/GPCCS CPUCTL
  *   both report HALTED (bit 4) and NV_PMC_ENABLE clears;
  * - Once teardown succeeds and halt/reset/flush clear confirm, BAR0 and module
  *   pin release cleanly and rebind succeeds. */
 p=initial();p.pcie=true;p.master=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 {
  const u32 gm107_mask=(1u<<12)|(1u<<8);
  u32 rv=0;
  mmio[0x200u/4u]=gm107_mask|(1u<<16);
  mmio[0x88004u/4u]=0u;
  mmio[0x100c10u/4u]=0x1234u;
  mmio[0x409614u/4u]=0x770u;
  mmio[0x409100u/4u]=0u;
  mmio[0x41a100u/4u]=0u;
  nv_rs_pci_retain_pascal_flush(lease,0x100c10u,gm107_mask,true,false);
  CHECK(fixture_pci_module_refs==1);
  nv_rs_pci_mark_removed(lease);
  CHECK(nv_rs_pci_read32(lease,0x200u,&rv)==-ENODEV);
  CHECK(nv_rs_pci_read32_removed(lease,0x200u,&rv)==-ENODEV);
  CHECK(nv_rs_pci_write32_removed(lease,0x4u,0x55u)==-ENODEV);
  /* Locked or still bound refuses teardown begin. */
  p.dev.locked=true;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EBUSY);
  p.dev.locked=false;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EBUSY);
  p.driver=NULL;
  /* Simulate Linux pci_device_remove() setting cached current_state=PCI_UNKNOWN
   * while hardware PMCSR remains in D0 with MEM decode enabled. */
  p.pm_cap=0x60;
  p.current_state=PCI_UNKNOWN;
  p.pmcsr=0;
  /* Refusal checks when unbound D0 / MEM decode cannot be confirmed. */
  p.pmcsr=PCI_D3hot;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.pmcsr=U16_MAX;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.pmcsr=0;p.pmcsr_read_error=-EIO;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.pmcsr_read_error=0;p.mem_disabled=true;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.mem_disabled=false;p.current_state=PCI_D3cold;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.current_state=PCI_D3hot;p.pm_cap=0;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.current_state=PCI_UNKNOWN;p.vendor_read_error=-EIO;
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==-EIO && !p.dev.locked);
  p.vendor_read_error=0;p.pm_cap=0x60;
  /* Retry 1: engine teardown still fails -> stays retained, unlocks cleanly. */
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==0 && p.dev.locked);
  CHECK(nv_rs_pci_read32(lease,0x200u,&rv)==-ENODEV);
  CHECK(nv_rs_pci_read32_removed(lease,0x200u,&rv)==0 && rv==(gm107_mask|(1u<<16)));
  CHECK(nv_rs_pci_write32_removed(lease,0x4u,0xdeadbeefu)==0 && mmio[1]==0xdeadbeefu);
  /* Dropping MEM decode or D0 mid-teardown refuses removed MMIO with -EIO. */
  p.mem_disabled=true;
  CHECK(nv_rs_pci_read32_removed(lease,0x200u,&rv)==-EIO);
  p.mem_disabled=false;
  p.pmcsr=PCI_D3hot;
  CHECK(nv_rs_pci_write32_removed(lease,0x4u,0x11223344u)==-EIO && mmio[1]==0xdeadbeefu);
  p.pmcsr=0;
  CHECK(nv_rs_pci_removed_teardown_end_and_drain(lease,0x100c10u,gm107_mask,true,false)==-EBUSY);
  CHECK(!p.dev.locked && nv_rs_pci_read32_removed(lease,0x200u,&rv)==-ENODEV);
  CHECK(mmio[0x100c10u/4u]==0x1234u && p.master);
  /* Rebind attempt while teardown is still unready fails -EBUSY. */
  p.driver=&own;
  CHECK(nv_rs_pci_open(&p,&second_lease)==-EBUSY && !second_lease);
  p.driver=NULL;
  /* Retry 2: engine teardown succeeds (teardown_ready=true), but neither FECS nor
   * GPCCS reports HALTED -> must fail -EIO and leave flush register and PMC reset
   * bits untouched. */
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==0);
  CHECK(nv_rs_pci_removed_teardown_end_and_drain(lease,0x100c10u,gm107_mask,true,true)==-EIO);
  CHECK(!p.dev.locked && mmio[0x409614u/4u]==0x70u && mmio[0x100c10u/4u]==0x1234u);
  CHECK((mmio[0x200u/4u]&gm107_mask)==gm107_mask);
  /* Direct drain must also refuse non-D0 / disabled MEM decode on an unbound device. */
  p.pmcsr=PCI_D3hot;
  CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,gm107_mask,true,true)==-EIO);
  p.pmcsr=0;p.mem_disabled=true;
  CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,gm107_mask,true,true)==-EIO);
  p.mem_disabled=false;
  /* Retry 2b: only FECS reports HALTED (bit 4) -> must still fail -EIO and leave
   * flush register and PMC reset bits unchanged. */
  mmio[0x409100u/4u]=0x10u;
  mmio[0x41a100u/4u]=0x00u;
  CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,gm107_mask,true,true)==-EIO);
  CHECK(mmio[0x100c10u/4u]==0x1234u && (mmio[0x200u/4u]&gm107_mask)==gm107_mask);
  /* Retry 2c: only GPCCS reports HALTED (bit 4) -> must still fail -EIO and leave
   * flush register and PMC reset bits unchanged. */
  mmio[0x409100u/4u]=0x00u;
  mmio[0x41a100u/4u]=0x10u;
  CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,gm107_mask,true,true)==-EIO);
  CHECK(mmio[0x100c10u/4u]==0x1234u && (mmio[0x200u/4u]&gm107_mask)==gm107_mask);
  /* Retry 3: both FECS and GPCCS report HALTED -> drain confirms halt + PMC reset
   * + DMA quiesce + flush clear while current_state==PCI_UNKNOWN, and releases cleanly. */
  mmio[0x409100u/4u]=0x50u;
  mmio[0x41a100u/4u]=0x50u;
  CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0x100c10u,gm107_mask,true,true)==0);
  CHECK((mmio[0x200u/4u]&gm107_mask)==0u && mmio[0x100c10u/4u]==0u && !p.master);
  nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
  p.driver=&own;p.current_state=PCI_D0;
  CHECK(!nv_rs_pci_open(&p,&second_lease));
  nv_rs_pci_mark_removed(second_lease);nv_rs_pci_put(second_lease);clean(&p);
 }
 /* Non-flush-page detached teardown retry (e.g. GV100 runlist drain timeout on
  * remove with no Pascal flush page): retains BAR0/module pin, blocks premature
  * rebind until teardown completes, retries via removed BAR0 accessors, confirms
  * DMA quiesce without touching Pascal flush registers, and releases cleanly. */
 p=initial();p.pcie=true;p.master=true;p.pm_cap=0x60;
 CHECK(!nv_rs_pci_open(&p,&lease));
 {
  u32 rv=0;
  mmio[0x100c10u/4u]=0x5678u;
  mmio[0x2630u/4u]=0x1u;
  nv_rs_pci_retain_detached_teardown(lease,0u,false,false);
  CHECK(fixture_pci_module_refs==1);
  nv_rs_pci_mark_removed(lease);
  p.driver=&own;
  CHECK(nv_rs_pci_open(&p,&second_lease)==-EBUSY && !second_lease);
  p.driver=NULL;
  p.current_state=PCI_UNKNOWN;
  /* Retry 1: teardown still incomplete -> unlocks cleanly and stays retained. */
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==0 && p.dev.locked);
  CHECK(nv_rs_pci_read32_removed(lease,0x2630u,&rv)==0 && rv==0x1u);
  CHECK(nv_rs_pci_write32_removed(lease,0x2630u,0u)==0 && mmio[0x2630u/4u]==0u);
  CHECK(nv_rs_pci_removed_teardown_end_and_drain(lease,0u,0u,false,false)==-EBUSY);
  CHECK(!p.dev.locked && p.master && mmio[0x100c10u/4u]==0x5678u);
  /* Retry 2: teardown completes, DMA quiesce confirms (!p.master) while leaving
   * the Pascal flush register completely untouched. */
  CHECK(nv_rs_pci_removed_teardown_begin(lease)==0);
  CHECK(nv_rs_pci_removed_teardown_end_and_drain(lease,0u,0u,false,true)==0);
  CHECK(!p.dev.locked && !p.master && mmio[0x100c10u/4u]==0x5678u);
  nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
  p.driver=&own;p.current_state=PCI_D0;
  CHECK(!nv_rs_pci_open(&p,&second_lease));
  nv_rs_pci_mark_removed(second_lease);nv_rs_pci_put(second_lease);clean(&p);
 }
 /* Rebind recovery and disconnect completion for non-flush-page detached teardown. */
 p=initial();p.pcie=true;p.master=true;p.pm_cap=0x60;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_detached_teardown(lease,0u,false,true);
 nv_rs_pci_mark_removed(lease);
 p.driver=&own;p.current_state=PCI_UNKNOWN;
 /* Probe's nv_rs_pci_recover_retained drains DMA and returns -EAGAIN so worker finishes. */
 CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN && !second_lease && !p.master);
 CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0u,0u,false,true)==0);
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 p.current_state=PCI_D0;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_detached_teardown(lease,0u,false,false);
 nv_rs_pci_mark_removed(lease);
 p.driver=NULL;p.disconnected=true;
 CHECK(nv_rs_pci_removed_teardown_begin(lease)==2);
 CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0u,0u,false,false)==2);
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 /* Deferred auto-reattach contract:
  * 1. Normal unbind + cleanup with no deferred probe does NOT trigger reattach.
  * 2. A deferred probe (-EBUSY / -EAGAIN) records reattach intent and fires
  *    nv_rs_pci_schedule_reattach(&p) once BAR0/region/enable are released.
  * 3. nv_rs_pci_cancel_retained_reattach(&p) suppresses reattach (hot-remove).
  * 4. nv_rs_pci_retain_quiesce_mark defers rebind with -EAGAIN and reattaches on release. */
 {
  unsigned int before = fixture_reattach_calls;
  p=initial();p.pcie=true;p.master=true;p.pm_cap=0x60;
  CHECK(!nv_rs_pci_open(&p,&lease));
  nv_rs_pci_retain_detached_teardown(lease,0u,false,true);
  nv_rs_pci_mark_removed(lease);
  p.driver=NULL;p.current_state=PCI_UNKNOWN;
  CHECK(nv_rs_pci_drain_removed_pascal_flush(lease,0u,0u,false,true)==0);
  nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
  CHECK(fixture_reattach_calls==before);

  p=initial();p.pcie=true;p.master=true;p.pm_cap=0x60;
  CHECK(!nv_rs_pci_open(&p,&lease));
  nv_rs_pci_retain_detached_teardown(lease,0u,false,true);
  nv_rs_pci_mark_removed(lease);
  p.driver=&own;p.current_state=PCI_UNKNOWN;
  CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN && !second_lease);
  CHECK(fixture_reattach_calls==before);
  nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
  CHECK(fixture_reattach_calls==before+1 && fixture_reattach_last_pdev==&p);

  /* Cancel on BUS_NOTIFY_DEL_DEVICE suppresses reattach even after deferred probe. */
  before = fixture_reattach_calls;
  p=initial();p.pcie=true;p.master=true;p.pm_cap=0x60;
  CHECK(!nv_rs_pci_open(&p,&lease));
  nv_rs_pci_retain_detached_teardown(lease,0u,false,true);
  nv_rs_pci_mark_removed(lease);
  p.driver=&own;p.current_state=PCI_UNKNOWN;
  CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN && !second_lease);
  nv_rs_pci_cancel_retained_reattach(&p);
  nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
  CHECK(fixture_reattach_calls==before);

  /* Stage-2 RM quiescence mark retention defers probe and schedules reattach on release. */
  before = fixture_reattach_calls;
  fixture_reattach_seq = 42u;
  p=initial();p.pcie=true;p.master=false;p.pm_cap=0x60;
  CHECK(!nv_rs_pci_open(&p,&lease));
  nv_rs_pci_mark_removed(lease);
  CHECK(nv_rs_pci_retain_quiesce_mark(lease));
  CHECK(fixture_pci_module_refs==1);
  p.driver=&own;
  CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN && !second_lease);
  nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
  CHECK(fixture_reattach_calls==before+1 && fixture_reattach_last_pdev==&p && fixture_reattach_last_seq==42u);
 }
 printf("{\"production_pci_mock_checks\":%u,\"physical_device_access\":false}\n",checks);return 0;
}
