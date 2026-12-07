//! Tests of the channel classes and the events (`rmapi::channel`, `rmapi::event`).
//!
//! [`RecordingEngine`] is the hardware side for every test: it writes each call down in
//! order and keeps the words written to each instance block, so that sequences and images
//! can be compared. `compare_original_channel` replays the record of the original
//! (`tools/check_rmapi_channel_binary.py`, `target/rmapi/original-rmapi-channel.txt`).
//!
//! The images are compared with the words of the three traced kernel channels (fifo.md
//! 3.5) where the layout is common: those channels are privileged (HCE_CTRL 0x20), which a
//! client channel is not, and the trace artifact about GP_PUT and GP_GET applies (both are
//! stored as 0).
use super::channel::{
    self, ContextBuffer, Engine, GrObject, Instance, KernelIds, MemoryInfo, PageDir, Phase,
    RamfcPolicy, Resolver, RunlistOwner, SpaceInfo, Table, CONTEXT_BUFFERS, RUNQUEUES,
};
use super::channel_image as image;
use super::client::UserWrites;
use super::escape;
use super::event;
use super::gpu::{self, GpuFacts};
use super::memory::{self, Backing, MappingContext, OsMemory, OsToken, VideoRegion};
use super::node::{Call, ControlNode, Step};
use super::providers::class_db::DisplayFuse;
use super::providers::kernel_ce::{self, CeMapping};
use super::server::Caller;
use super::status;
use super::system::Gpu;
use super::vaspace::{self, VaSpace};
use crate::fifo::{self, RamfcParameters, RamfcServices, RunlistChannel};
use crate::mmu::ramin::Aperture;
use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
extern crate std;
use std::{boxed::Box, collections::BTreeMap, format, string::String, vec, vec::Vec};

type Node = ControlNode<8, 256>;

const GPU: u32 = 0xb300;
/// Runlists of the test engine table: graphics and the two graphics copy engines on 0,
/// copy engine n on n.
fn test_runlist(engine: u32) -> Option<u32> {
    match engine {
        1 | 9 | 10 => Some(0),
        11..=16 => Some(engine - 9),
        _ => None,
    }
}

/// The hardware side for tests: a log of every effect, in order.
pub(super) struct RecordingEngine {
    pub present: bool,
    pub kernel: KernelIds,
    pub policy: RamfcPolicy,
    pub time: u64,
    pub log: Vec<String>,
    /// Words of each instance block, by (address, offset).
    pub words: BTreeMap<(u64, u32), u32>,
    pub buffers: Vec<ContextBuffer>,
    /// The call with this name fails with the status.
    pub fail: Option<(&'static str, NvStatus)>,
    /// Optional second failing call name for rollback tests (e.g. `runlist-begin` + `unbind`).
    pub fail_extra: Option<(&'static str, NvStatus)>,
    /// Optional per-group failure for `preempt_group(group == target)`.
    pub fail_preempt_group: Option<(u32, NvStatus)>,
    /// Optional per-channel failure for `disable(channel == target)`.
    pub fail_disable_channel: Option<(u32, NvStatus)>,
    pub scrub_rebuild_runlist: Option<u32>,
    pub runlist_prefix: usize,
    pub timeslice: Option<(u8, u8)>,
    pub dummy: Option<u64>,
    pascal_pool: Option<u64>,
    ce2_runlist: Option<u32>,
    nvdec0_runlist: Option<u32>,
    unavailable_userd_block: Option<u32>,
    pub maxwell_big_page_64k: bool,
    instances: u64,
}

impl Default for RecordingEngine {
    fn default() -> Self {
        Self {
            present: true,
            kernel: KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0x1000,
            },
            policy: RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: None,
                subdevice: 0,
            },
            time: 0x1122_3344_5566_7788,
            log: Vec::new(),
            words: BTreeMap::new(),
            buffers: Vec::new(),
            fail: None,
            fail_extra: None,
            fail_preempt_group: None,
            fail_disable_channel: None,
            scrub_rebuild_runlist: None,
            runlist_prefix: 0,
            timeslice: None,
            dummy: None,
            pascal_pool: None,
            ce2_runlist: None,
            nvdec0_runlist: None,
            unavailable_userd_block: None,
            maxwell_big_page_64k: false,
            instances: 0,
        }
    }
}

impl RecordingEngine {
    fn result(&self, name: &str) -> NvStatus {
        if let Some((failing, status)) = self.fail {
            if failing == name {
                return status;
            }
        }
        if let Some((failing, status)) = self.fail_extra {
            if failing == name {
                return status;
            }
        }
        status::OK
    }
    pub fn word(&self, instance: u64, offset: u32) -> Option<u32> {
        self.words.get(&(instance, offset)).copied()
    }
    pub fn take(&mut self) -> Vec<String> {
        std::mem::take(&mut self.log)
    }
}

impl Engine for RecordingEngine {
    fn present(&self, _: u32) -> bool {
        self.present
    }
    fn maxwell_pdb_big_page_64k(&self, _: u32) -> bool {
        self.maxwell_big_page_64k
    }
    fn kernel_ids(&mut self, _: u32) -> KernelIds {
        self.kernel
    }
    fn engine_runlist(&mut self, _: u32, engine: u32) -> Option<u32> {
        self.ce2_runlist
            .filter(|_| engine == channel::ENGINE_COPY0 + 2)
            .or_else(|| {
                self.nvdec0_runlist
                    .filter(|_| engine == channel::ENGINE_NVDEC0)
            })
            .or_else(|| test_runlist(engine))
    }
    fn ramfc_policy(&mut self, _: u32) -> RamfcPolicy {
        self.policy
    }
    fn timestamp(&mut self, _: u32) -> [u32; 2] {
        [(self.time >> 32) as u32, self.time as u32]
    }
    fn dummy_page(&mut self, _: u32) -> Option<u64> {
        self.dummy
    }
    fn instance_begin(&mut self, _: u32, instance: Instance, phase: Phase) -> NvStatus {
        self.log
            .push(format!("begin {:x} {phase:?}", instance.address));
        self.result("begin")
    }
    fn instance_end(&mut self, _: u32, instance: Instance, phase: Phase) {
        self.log
            .push(format!("end {:x} {phase:?}", instance.address));
    }
    fn instance_flush(&mut self, _: u32, _: Instance) {}
    fn instance_write64(
        &mut self,
        _: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        self.log.push(format!(
            "write64 {:x}+{offset:x} = {value:x}",
            instance.address
        ));
        self.words.insert((instance.address, offset), value as u32);
        self.words
            .insert((instance.address, offset + 4), (value >> 32) as u32);
        self.result("write")
    }
    fn bus_flush(&mut self, _: u32) {
        self.log.push("bus-flush".into());
    }
    fn runlist_flush(&mut self, _: u32) {
        self.log.push("runlist-flush".into());
    }
    fn method_buffers_alloc(&mut self, _: u32, group: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        let result = self.result("method-buffers-alloc");
        if result != status::OK {
            return Err(result);
        }
        let base = 0x204_1000 + 0x1_0000 * u64::from(group);
        self.log
            .push(format!("method-buffers-alloc group={group:x}"));
        Ok([base, base + 0x8000])
    }
    fn method_buffers_free(&mut self, _: u32, group: u32) {
        self.log
            .push(format!("method-buffers-free group={group:x}"));
    }
    fn instance_alloc(&mut self, _: u32, channel: u32) -> Result<Instance, NvStatus> {
        let result = self.result("instance-alloc");
        if result != status::OK {
            return Err(result);
        }
        let address = 0x7_fdb9_6000 - 0x1000 * self.instances;
        self.instances += 1;
        self.log
            .push(format!("instance-alloc ch={channel:x} = {address:x}"));
        Ok(Instance {
            address,
            aperture: Aperture::Video,
        })
    }
    fn instance_free(&mut self, _: u32, channel: u32, instance: Instance) {
        self.log.push(format!(
            "instance-free ch={channel:x} {:x}",
            instance.address
        ));
    }
    fn instance_zero(&mut self, _: u32, instance: Instance, offset: u32, bytes: u32) -> NvStatus {
        self.log
            .push(format!("zero {:x}+{offset:x} {bytes:x}", instance.address));
        for word in (offset..offset + bytes).step_by(4) {
            self.words.insert((instance.address, word), 0);
        }
        self.result("zero")
    }
    fn instance_write(&mut self, _: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        for (offset, value) in words {
            self.log.push(format!(
                "write {:x}+{offset:x} = {value:x}",
                instance.address
            ));
            self.words.insert((instance.address, *offset), *value);
        }
        self.result("write")
    }
    fn instance_modify(
        &mut self,
        _: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        self.log.push(format!(
            "modify {:x}+{offset:x} clear={clear:x} set={set:x}",
            instance.address
        ));
        let word = self.words.entry((instance.address, offset)).or_insert(0);
        *word = *word & !clear | set;
        self.result("modify")
    }
    fn userd_block_available(&self, _: u32, block: u32, _: u64) -> bool {
        self.unavailable_userd_block != Some(block)
    }

    fn pascal_userd_slot(&self, _: u32, id: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        Ok(self
            .pascal_pool
            .map(|base| (base, base + u64::from(id) * 0x200)))
    }

    fn clear_pascal_userd_block(&mut self, _: u32, address: u64) -> NvStatus {
        self.log.push(format!("userd-scrub {address:x}"));
        self.result("userd-scrub")
    }

    fn userd_clear(&mut self, _: u32, address: u64, bytes: u32) -> NvStatus {
        self.log.push(format!("userd-clear {address:x} {bytes:x}"));
        self.result("userd-clear")
    }
    fn bind(&mut self, _: u32, channel: u32, word: u32) -> NvStatus {
        self.log.push(format!("bind ch={channel:x} {word:x}"));
        self.result("bind")
    }
    fn enable(&mut self, _: u32, channel: u32) -> NvStatus {
        self.log.push(format!("enable ch={channel:x}"));
        self.result("enable")
    }
    fn disable(&mut self, _: u32, channel: u32) -> NvStatus {
        self.log.push(format!("disable ch={channel:x}"));
        if let Some((target, status)) = self.fail_disable_channel {
            if target == channel {
                return status;
            }
        }
        self.result("disable")
    }
    fn channel_idle(&mut self, _: u32, channel: u32) {
        self.log.push(format!("idle ch={channel:x}"));
    }
    fn unbind(&mut self, _: u32, channel: u32) -> NvStatus {
        self.log.push(format!("unbind ch={channel:x}"));
        self.result("unbind")
    }
    fn channel_status(&mut self, _: u32, channel: u32) -> u32 {
        self.log.push(format!("status ch={channel:x}"));
        0
    }
    fn runlist_begin(&mut self, _: u32, runlist: u32) -> NvStatus {
        self.log.push(format!("runlist-begin rl={runlist:x}"));
        self.result("runlist-begin")
    }
    fn runlist_prefix_entries(&self, _: u32, _: u32) -> usize {
        self.runlist_prefix
    }
    fn runlist_group(&mut self, _: u32, header: [u32; 4]) -> NvStatus {
        self.log.push(format!(
            "runlist-group {:x} {:x} {:x} {:x}",
            header[0], header[1], header[2], header[3]
        ));
        status::OK
    }
    fn runlist_channel(&mut self, _: u32, entry: [u32; 4]) -> NvStatus {
        self.log.push(format!(
            "runlist-channel {:x} {:x} {:x} {:x}",
            entry[0], entry[1], entry[2], entry[3]
        ));
        status::OK
    }
    fn runlist_submit(&mut self, _: u32, runlist: u32) -> NvStatus {
        self.log.push(format!("runlist-submit rl={runlist:x}"));
        self.result("runlist-submit")
    }
    fn timeslice_fields(&mut self, _: u32, _: u64) -> Result<(u8, u8), NvStatus> {
        self.timeslice.ok_or(status::NOT_SUPPORTED)
    }
    fn set_timeslice(
        &mut self,
        _: u32,
        runlist: Option<u32>,
        group: u32,
        microseconds: u64,
    ) -> NvStatus {
        self.log.push(format!(
            "set-timeslice rl={runlist:x?} group={group:x} us={microseconds:x}"
        ));
        self.result("set-timeslice")
    }
    fn preempt_group(
        &mut self,
        _: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        self.log.push(format!(
            "preempt group={group:x} wait={} timeout={timeout_us:x?}",
            u8::from(wait)
        ));
        if let Some((target, status)) = self.fail_preempt_group {
            if group == target {
                return status;
            }
        }
        self.result("preempt")
    }
    fn video_object_alloc(
        &mut self,
        _: u32,
        group: u32,
        channel: u32,
        runlist: u32,
        _: Instance,
        class: u32,
    ) -> NvStatus {
        self.log.push(format!(
            "video-alloc group={group:x} ch={channel:x} rl={runlist:x} class={class:x}"
        ));
        self.result("video-alloc")
    }
    fn gr_object_alloc(&mut self, _: u32, object: &GrObject) -> NvStatus {
        self.log.push(format!(
            "gr-alloc group={:x} ch={:x} veid={:x} external={} first={}",
            object.group,
            object.channel,
            object.veid,
            u8::from(object.external_space),
            u8::from(object.first_in_group)
        ));
        self.result("gr-alloc")
    }
    fn gr_object_free(&mut self, _: u32, object: &GrObject) {
        self.log.push(format!(
            "gr-free group={:x} ch={:x} last={}",
            object.group,
            object.channel,
            u8::from(object.first_in_group)
        ));
    }
    fn gr_context_buffers(
        &mut self,
        _: u32,
        _: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        if self.buffers.is_empty() {
            return Err(status::INVALID_STATE);
        }
        buffers[..self.buffers.len()].copy_from_slice(&self.buffers);
        Ok(self.buffers.len())
    }
    fn scrub_video_memory(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &mut dyn RunlistOwner,
    ) -> NvStatus {
        if let Some(rl) = self.scrub_rebuild_runlist {
            self.log.push(format!("scrub {offset:x} {bytes:x}"));
            let _ = runlists.submit_runlist(self, gpu, rl);
        }
        self.result("scrub")
    }
}

/// The operating-system side for tests: page allocations are numbered, and what the
/// channel code stores through a kernel mapping is kept.
#[derive(Default)]
pub(super) struct TestOs {
    tokens: u64,
    pub stored: BTreeMap<(OsToken, u64), Vec<u8>>,
    /// Where the doorbell page is in BAR1; `None`: only in BAR0.
    pub bar1_doorbell: Option<u64>,
    pub freed: Vec<OsToken>,
    userd_calls: Vec<String>,
}

impl OsMemory for TestOs {
    fn alloc_pages(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: bool,
        _: u32,
        _: i32,
    ) -> Result<OsToken, NvStatus> {
        self.tokens += 1;
        Ok(self.tokens)
    }
    fn free_pages(&mut self, _: u32, pages: OsToken, _: u64, _: bool, _: u32) {
        self.freed.push(pages);
    }
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        Ok(())
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        Ok(0x7000_0000)
    }
    fn user_unmap(&mut self, _: OsToken, _: u64) {}
    fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
        Some(0)
    }
    fn add_context(&mut self, _: &MappingContext) -> NvStatus {
        status::OK
    }
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        _: OsToken,
        _: u64,
        _: bool,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        status::OK
    }
    fn flush_gpu_cache(&mut self, _: u32) {}
    fn map_video(&mut self, _: u32, offset: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Ok(0xd000_0000 + offset)
    }
    fn map_pascal_userd(
        &mut self,
        gpu: u32,
        address: u64,
        length: u64,
        fd: i32,
        owner: u64,
        block: u32,
    ) -> Result<(u64, u64), NvStatus> {
        self.userd_calls.push(format!(
            "map {gpu:x} {address:x} {length:x} {fd} {owner:x} {block}"
        ));
        Ok((0xbe20_0000 + (address & 0xfff), 1))
    }

    fn unmap_pascal_userd(&mut self, cookie: u64) {
        self.userd_calls.push(format!("revoke {cookie}"));
    }

    fn unmap_video(&mut self, _: u32, _: u64) {}
    fn map_register(
        &mut self,
        _: u32,
        offset: u64,
        _length: u64,
        _write_only: bool,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Ok(0xec00_0000 + offset)
    }
    fn map_doorbell(
        &mut self,
        _: u32,
        offset: u64,
        _length: u64,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        self.bar1_doorbell
            .map(|base| base + offset)
            .ok_or(status::NOT_SUPPORTED)
    }
    fn kernel_write(&mut self, _: u32, pages: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
        self.stored.insert((pages, offset), bytes.to_vec());
        status::OK
    }
    fn page_dma(&mut self, _: u32, pages: OsToken, page_index: u64) -> Result<u64, NvStatus> {
        0x8000_0000u64
            .checked_add(
                pages
                    .checked_mul(0x0100_0000)
                    .ok_or(status::INVALID_ADDRESS)?,
            )
            .and_then(|base| base.checked_add(page_index.checked_mul(0x1000)?))
            .ok_or(status::INVALID_ADDRESS)
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}

fn group_params(error: u32, space: u32, engine: u32) -> Vec<u8> {
    let mut params = vec![0u8; channel::GROUP_PARAMS];
    put(&mut params, 0, error);
    put(&mut params, 8, space);
    put(&mut params, 12, engine);
    params
}
fn share_params(space: u32, flags: u32, id: u32) -> Vec<u8> {
    let mut params = vec![0u8; channel::SHARE_PARAMS];
    put(&mut params, 0, space);
    put(&mut params, 4, flags);
    put(&mut params, 8, id);
    params
}
struct ChannelParams {
    error: u32,
    gpfifo: u64,
    flags: u32,
    share: u32,
    space: u32,
    userd: u32,
    userd_offset: u64,
}
impl ChannelParams {
    /// Channel n of the workload: GPFIFO at 0x200400000 + 0x3000 n, USERD one page after
    /// it inside the 2 MiB block, 1,024 entries.
    fn workload(n: u64, error: u32, share: u32) -> Self {
        Self {
            error,
            gpfifo: 0x2_0040_0000 + 0x3000 * n,
            flags: 0,
            share,
            space: 0,
            userd: USERD,
            userd_offset: 0x2000 + 0x3000 * n,
        }
    }
    fn bytes(&self) -> Vec<u8> {
        let mut params = vec![0u8; channel::CHANNEL_PARAMS];
        put(&mut params, 0, self.error);
        put(&mut params, 4, self.userd);
        params[8..16].copy_from_slice(&self.gpfifo.to_le_bytes());
        put(&mut params, 0x10, 0x400);
        put(&mut params, 0x14, self.flags);
        put(&mut params, 0x18, self.share);
        put(&mut params, 0x1c, self.space);
        put(&mut params, 0x20, self.userd);
        params[0x40..0x48].copy_from_slice(&self.userd_offset.to_le_bytes());
        params
    }
}

const DEVICE: u32 = 0x5c00_0001;
const SUBDEVICE: u32 = 0x5c00_0002;
const SPACE: u32 = 0x5c00_0003;
const USERD: u32 = 0x5c00_0004;
const NOTIFIER: u32 = 0x5c00_0005;
/// The page directory the tests register for the channel address space.
const DIRECTORY: PageDir = PageDir {
    address: 0x7_fdf6_4000,
    entries: 4,
    sysmem: false,
};

/// A node with one attached V100 and one client that holds what libcuda holds before its
/// first channel group: device (VA mode 2), subdevice, the externally owned address space
/// with its directory registered, the 2 MiB GPFIFO/USERD block and one 4 KiB notifier.
struct World {
    node: Box<Node>,
    engine: RecordingEngine,
    os: TestOs,
    who: Caller,
    client: u32,
}

fn v100() -> Gpu {
    let mut facts = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
    facts.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 1 });
    facts.video = Some(VideoRegion {
        base: 0,
        last: 0x7_eef5_ffff,
    });
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: 0xb3,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: GPU,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x8_0000_0000,
            minor_number: 0,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(facts),
        opens: 0,
    }
}

impl World {
    fn bare() -> Self {
        let mut node = Box::new(Node::new());
        node.gpus.add(v100()).unwrap();
        node.gpu_open(0).unwrap();
        let mut world = Self {
            node,
            engine: RecordingEngine::default(),
            os: TestOs::default(),
            who: Caller {
                owner: 0x1000,
                pid: 0,
                admin: false,
                gpu_access: 1,
                pinned: false,
            },
            client: 0,
        };
        world.client = world.root(0x1000);
        world
    }

    fn new() -> Self {
        let mut world = Self::bare();
        let client = world.client;
        world.populate(client);
        world
    }

    /// Device, subdevice, address space, USERD block and notifier under `client`.
    fn populate(&mut self, client: u32) {
        let mut device = [0u8; 56];
        put(&mut device, 4, client);
        device[48] = 2;
        assert_eq!(self.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
        assert_eq!(
            self.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
            0
        );
        // The workload's address space: externally owned, replayable faults.
        let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
        assert_eq!(
            self.alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
                .0,
            0
        );
        assert_eq!(
            self.node
                .classes
                .set_page_directory(client, SPACE, Some(DIRECTORY)),
            status::OK
        );
        // The workload's 2 MiB video memory request (capture record 724).
        let mut video = hex("6303d0c10000000001c101000000000000000000000000000000001800000000000000000000000000000000000000000000000000000000000000000000000000002000000000000000200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
        put(&mut video, 0, client);
        assert_eq!(
            self.alloc_in(client, DEVICE, USERD, memory::CLASS_VIDEO, &video)
                .0,
            0
        );
        assert_eq!(self.notifier(client, NOTIFIER, 0x1000), 0);
    }

    /// A system memory object of `size` bytes as libcuda allocates its error notifiers
    /// (capture record 735).
    fn notifier(&mut self, client: u32, handle: u32, size: u64) -> u32 {
        let mut params = hex("3300005c0d00000001c000000000000000000000000000000000003a00000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
        put(&mut params, 0, DEVICE);
        params[64..72].copy_from_slice(&size.to_le_bytes());
        self.alloc_in(client, DEVICE, handle, memory::CLASS_SYSTEM, &params)
            .0
    }

    fn call(
        &mut self,
        who: &Caller,
        escape: u32,
        control_node: bool,
        top: &[u8],
        params: &[u8],
        nested: &mut [u8],
    ) -> (i32, Vec<u8>, Vec<u8>) {
        let call = Call {
            caller: *who,
            escape,
            control_node,
        };
        let mut top = top.to_vec();
        let mut params = params.to_vec();
        let mut writes = UserWrites::default();
        let result = match self.node.prepare(&call, &mut top) {
            Step::Finish(result) => result,
            Step::Copy { len, .. } => {
                params.resize(params.len().max(len), 0);
                self.node.execute_full(
                    &mut self.os,
                    &mut self.engine,
                    &call,
                    &mut top,
                    &mut params[..len],
                    nested,
                    &mut writes,
                )
            }
        };
        (result, top, params)
    }

    fn root(&mut self, owner: u64) -> u32 {
        let who = Caller { owner, ..self.who };
        let (result, top, _) = self.call(&who, escape::RM_ALLOC, true, &[0u8; 0x30], &[], &mut []);
        assert_eq!((result, word(&top, 40)), (0, 0));
        word(&top, 8)
    }

    /// An allocation under `client` by the file that owns it; returns the status and the
    /// parameter block afterwards.
    fn alloc_in(
        &mut self,
        client: u32,
        parent: u32,
        handle: u32,
        class: u32,
        params: &[u8],
    ) -> (u32, Vec<u8>) {
        let owner = self.node.server.client_owner(client).unwrap();
        let who = Caller { owner, ..self.who };
        let mut top = [0u8; 0x30];
        put(&mut top, 0, client);
        put(&mut top, 4, parent);
        put(&mut top, 8, handle);
        put(&mut top, 12, class);
        if !params.is_empty() {
            top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        }
        let (result, top, params) = self.call(&who, escape::RM_ALLOC, true, &top, params, &mut []);
        assert_eq!(result, 0);
        (word(&top, 40), params)
    }
    fn alloc(&mut self, parent: u32, handle: u32, class: u32, params: &[u8]) -> (u32, Vec<u8>) {
        self.alloc_in(self.client, parent, handle, class, params)
    }

    fn control_nested(
        &mut self,
        object: u32,
        cmd: u32,
        params: &[u8],
        nested: &mut [u8],
    ) -> (u32, Vec<u8>) {
        let mut top = [0u8; 0x20];
        put(&mut top, 0, self.client);
        put(&mut top, 4, object);
        put(&mut top, 8, cmd);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        put(&mut top, 24, params.len() as u32);
        let who = self.who;
        let (result, top, params) = self.call(&who, escape::RM_CONTROL, true, &top, params, nested);
        assert_eq!(result, 0);
        (word(&top, 28), params)
    }
    fn control(&mut self, object: u32, cmd: u32, params: &[u8]) -> (u32, Vec<u8>) {
        self.control_nested(object, cmd, params, &mut [])
    }

    fn free(&mut self, object: u32) -> u32 {
        let mut top = [0u8; 0x10];
        put(&mut top, 0, self.client);
        put(&mut top, 8, object);
        let who = self.who;
        let (result, top, _) = self.call(&who, escape::RM_FREE, true, &top, &[], &mut []);
        assert_eq!(result, 0);
        word(&top, 12)
    }

    /// A compute-style group: no address space on the group, one ASYNC context share.
    fn compute_group(&mut self, group: u32, share: u32) {
        assert_eq!(
            self.alloc(DEVICE, group, channel::CLASS_GROUP, &group_params(0, 0, 1))
                .0,
            0
        );
        assert_eq!(
            self.alloc(
                group,
                share,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
            0
        );
    }
    fn channel(&mut self, group: u32, handle: u32, params: &ChannelParams) -> (u32, Vec<u8>) {
        self.alloc(group, handle, channel::CLASS_CHANNEL, &params.bytes())
    }
    fn id(&self, handle: u32) -> u32 {
        self.node
            .classes
            .channels
            .channel(self.client, handle)
            .unwrap()
            .id
    }
}

const TSG: u32 = 0x5c00_0010;
const SHARE: u32 = 0x5c00_0011;
const CH0: u32 = 0x5c00_0020;
const CH1: u32 = 0x5c00_0021;
const COPY_TSG: u32 = 0x5c00_0030;

#[test]
fn group_validation_and_ids() {
    let mut world = World::new();
    world.engine.kernel.groups = 0b1011;
    // A graphics engine other than GR0.
    for engine in 2..=8 {
        assert_eq!(
            world
                .alloc(
                    DEVICE,
                    TSG,
                    channel::CLASS_GROUP,
                    &group_params(0, 0, engine)
                )
                .0,
            status::INVALID_ARGUMENT.0
        );
    }
    // A handle that names no address space.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, USERD, 1)
            )
            .0,
        status::INVALID_OBJECT_HANDLE.0
    );
    assert!(world.engine.log.is_empty());
    // The first group gets the least id no kernel group holds, and the first unique id.
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        0
    );
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    assert_eq!(
        (
            group.id,
            group.unique_id,
            group.space,
            group.runlist_assigned
        ),
        (2, 1, None, false)
    );
    assert_eq!(group.timeslice_us, 1024);
    assert_eq!(world.engine.take(), ["method-buffers-alloc group=2"]);
    // A copy group names its address space; an invalid engine type is not looked at on a
    // GV100.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0x7777)
            )
            .0,
        0
    );
    let copy = world
        .node
        .classes
        .channels
        .group(world.client, COPY_TSG)
        .unwrap();
    assert_eq!((copy.id, copy.unique_id, copy.space), (4, 2, Some(SPACE)));
    // Freeing returns the id.
    assert_eq!(world.free(TSG), 0);
    assert_eq!(world.engine.take()[1], "method-buffers-free group=2");
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        0
    );
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    assert_eq!((group.id, group.unique_id), (2, 3));
}

#[test]
fn share_ids_and_the_page_directory_precondition() {
    let mut world = World::new();
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        0
    );
    // An externally owned space without a registered directory.
    world
        .node
        .classes
        .set_page_directory(world.client, SPACE, None);
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 1, 0))
            .0,
        status::INVALID_STATE.0
    );
    // No handle and a device without a default space.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(0, 1, 0))
            .0,
        status::INVALID_STATE.0
    );
    world
        .node
        .classes
        .set_page_directory(world.client, SPACE, Some(DIRECTORY));
    // Unknown flags.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 4, 0))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // ASYNC grows down from 0x3f (the captured reply), SYNC is 0, SPECIFIED is its input.
    let mut handle = SHARE;
    let mut share = |world: &mut World, flags: u32, id: u32| {
        handle += 1;
        let (result, params) = world.alloc(
            TSG,
            handle,
            channel::CLASS_SHARE,
            &share_params(SPACE, flags, id),
        );
        (result, word(&params, 8), handle)
    };
    assert_eq!(share(&mut world, 1, 0), (0, 0x3f, SHARE + 1));
    assert_eq!(share(&mut world, 1, 0), (0, 0x3e, SHARE + 2));
    let (result, id, first_sync) = share(&mut world, 0, 0x55);
    assert_eq!((result, id), (0, 0));
    assert_eq!(share(&mut world, 0, 0).0, status::NO_MEMORY.0);
    assert_eq!(share(&mut world, 2, 5).1, 5);
    assert_eq!(share(&mut world, 2, 5).0, status::NO_MEMORY.0);
    assert_eq!(share(&mut world, 2, 0x40).0, status::NO_MEMORY.0);
    assert_eq!(share(&mut world, 1, 0).1, 0x3d);
    // ASYNC_PREFER_LOWER: lowest free non-zero VEID with bit 31 set.
    assert_eq!(share(&mut world, 3, 0).1, 0x8000_0001);
    // A freed id is available again.
    assert_eq!(world.free(first_sync), 0);
    assert_eq!(share(&mut world, 0, 0).1, 0);
    assert!(world.engine.take().len() == 1);
}

#[test]
fn channel_validation_order() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    world.engine.take();
    let good = || ChannelParams::workload(0, NOTIFIER, SHARE);
    // Not a physical channel: before the unique id is taken.
    let (result, params) = world.channel(TSG, CH0, &ChannelParams { flags: 1, ..good() });
    assert_eq!((result, word(&params, 0x84)), (status::NOT_SUPPORTED.0, 0));
    assert_eq!(world.node.classes.channels.unique, 1);
    // From here on every attempt consumes a unique id (device-parented also allocates an
    // internal group); cid is only written back on NV_OK.
    let attempt = |world: &mut World, parent: u32, params: ChannelParams| {
        let before = world.node.classes.channels.unique;
        let (result, reply) = world.channel(parent, CH0, &params);
        assert!(world.node.classes.channels.unique > before);
        assert_eq!(word(&reply, 0x84), if result == 0 { before + 1 } else { 0 });
        result
    };
    // A context share and an address space together.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                space: SPACE,
                ..good()
            }
        ),
        status::INVALID_ARGUMENT.0
    );
    // Under a device with a context share; without one RM allocates an internal group,
    // which needs a VA space on a device with vaMode == 2.
    assert_eq!(
        attempt(&mut world, DEVICE, good()),
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        attempt(&mut world, DEVICE, ChannelParams { share: 0, ..good() }),
        status::INVALID_STATE.0
    );
    // An address space under a group.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                share: 0,
                space: SPACE,
                ..good()
            }
        ),
        status::INVALID_ARGUMENT.0
    );
    // SCG THREAD_ONE (compute) requires runqueue 1 (kfifoValidateSCGTypeAndRunqueue_GP102).
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                flags: 1 << 28,
                ..good()
            }
        ),
        status::INVALID_ARGUMENT.0
    );
    // A context share that does not exist, and one of another group.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                share: 0x1234,
                ..good()
            }
        ),
        status::OBJECT_NOT_FOUND.0
    );
    world.compute_group(COPY_TSG, 0x5c00_0031);
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                share: 0x5c00_0031,
                ..good()
            }
        ),
        status::INVALID_OBJECT_PARENT.0
    );
    // USERD: a handle that is no memory object, and an offset outside the object.
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                userd: SPACE,
                ..good()
            }
        ),
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(
        attempt(
            &mut world,
            TSG,
            ChannelParams {
                userd_offset: 0x20_0000,
                ..good()
            }
        ),
        status::INVALID_ADDRESS.0
    );
    // Nothing reached the hardware side so far (the RM-group probe and second group's buffers aside).
    let log = world.engine.take();
    assert!(log.iter().all(|entry| entry.starts_with("method-buffers-")));
    assert_eq!(attempt(&mut world, TSG, good()), 0);
    let made = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    assert_eq!((made.veid, made.share, made.space), (0x3f, SHARE, SPACE));
    assert_eq!((made.gpfifo, made.entries), (0x2_0040_0000, 0x400));
    assert!(made.notifier.is_some() && !made.context_bound);
    // A missing notifier does not fail the allocation.
    let (result, _) = world.channel(
        TSG,
        CH1,
        &ChannelParams {
            error: 0x4444,
            ..ChannelParams::workload(1, 0, SHARE)
        },
    );
    assert_eq!(result, 0);
    assert!(world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap()
        .notifier
        .is_none());
}

#[test]
fn channel_ids_keep_blocks_of_eight_per_owner() {
    let mut world = World::new();
    // Kernel channels hold the first two blocks, as in the capture (first token 0x10).
    world.engine.kernel.channel_blocks = 0b11;
    world.compute_group(TSG, SHARE);
    // A second client of another file, with the same objects.
    let other = world.root(0x2000);
    world.populate(other);
    assert_eq!(
        world
            .alloc_in(
                other,
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, 0, 1)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .alloc_in(
                other,
                TSG,
                SHARE,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        0
    );
    let mut mine = Vec::new();
    let mut theirs = Vec::new();
    for n in 0..10u32 {
        let params = ChannelParams::workload(u64::from(n), 0, SHARE).bytes();
        assert_eq!(
            world.alloc(TSG, CH0 + n, channel::CLASS_CHANNEL, &params).0,
            0
        );
        mine.push(world.id(CH0 + n));
        if n < 3 {
            assert_eq!(
                world
                    .alloc_in(other, TSG, CH0 + n, channel::CLASS_CHANNEL, &params)
                    .0,
                0
            );
            theirs.push(
                world
                    .node
                    .classes
                    .channels
                    .channel(other, CH0 + n)
                    .unwrap()
                    .id,
            );
        }
    }
    // The first client fills 0x10..0x17, the second owns 0x18..0x1f, so the first
    // continues in the next free block.
    assert_eq!(
        mine,
        [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x20, 0x21]
    );
    assert_eq!(theirs, [0x18, 0x19, 0x1a]);
    // The lowest free id of an own block is reused.
    assert_eq!(world.free(CH0 + 2), 0);
    let params = ChannelParams::workload(10, 0, SHARE).bytes();
    assert_eq!(
        world
            .alloc(TSG, CH0 + 10, channel::CLASS_CHANNEL, &params)
            .0,
        0
    );
    assert_eq!(world.id(CH0 + 10), 0x12);
    // The unique ids come from one counter for groups and channels of both clients.
    assert_eq!(world.node.classes.channels.unique, 2 + 13 + 1);
}

/// The other objects for tests that drive the channel table directly.
struct Fixed {
    space: SpaceInfo,
    memory: MemoryInfo,
}
impl Resolver for Fixed {
    fn space(&self, _: u32, handle: u32) -> Result<SpaceInfo, NvStatus> {
        if handle == self.space.handle {
            Ok(self.space)
        } else {
            Err(status::OBJECT_NOT_FOUND)
        }
    }
    fn memory(&self, _: u32, _: u32) -> Option<MemoryInfo> {
        Some(self.memory)
    }
}

/// Kernel channel 1 of the transcript (fifo.md 3.5): instance block 0x7fdb96000, page
/// directory 0x7fdf64000 in video memory, GPFIFO at 0x1_00064000 with 4,096 entries,
/// USERD 0x7eee30000, method buffer 0x2049000, VEID 0 in a legacy-mode group.
#[test]
fn image_has_the_words_of_the_traced_kernel_channel() {
    let mut table = Table::new();
    let mut engine = RecordingEngine {
        policy: RamfcPolicy {
            flag_3f9: true,
            engine_mode_84c: Some(2),
            subdevice: 0,
        },
        ..Default::default()
    };
    let resolver = Fixed {
        space: SpaceInfo {
            handle: 7,
            space: VaSpace {
                externally_owned: true,
                ..VaSpace::DEVICE_DEFAULT
            },
            directory: Some(DIRECTORY),
        },
        memory: MemoryInfo {
            handle: 9,
            size: 0x20_0000,
            backing: Backing::Video {
                offset: 0x7_eee0_0000,
                bytes: 0x20_0000,
                page: 0x20_0000,
                pte_kind: 0,
                scatter_id: 0,
            },
        },
    };
    // A kernel group holds id 0, so this group is 1.
    engine.kernel.groups = 1;
    assert_eq!(
        table.group_alloc(
            &mut engine,
            &resolver,
            &channel::GroupRequest {
                client: 1,
                handle: 0x10,
                gpu: GPU,
                va_mode: 2,
                params: &group_params(0, 7, 0),
                internal: &generated,
            },
        ),
        status::OK
    );
    let owner_of = |_: u32| Some(1u64);
    let build = |table: &mut Table, engine: &mut RecordingEngine, handle: u32, n: u64| {
        let mut params = ChannelParams {
            error: 0,
            gpfifo: 0x1_0006_4000,
            flags: 0,
            share: 0,
            space: 0,
            userd: 9,
            userd_offset: 0x2_0000 + 0x1_0000 * n,
        }
        .bytes();
        put(&mut params, 0x10, 0x1000);
        let mut os = TestOs::default();
        table.channel_alloc(
            engine,
            &mut os,
            &resolver,
            &owner_of,
            &mut channel::ChannelRequest {
                class: channel::CLASS_CHANNEL,
                client: 1,
                handle,
                parent: 0x10,
                parent_is_group: true,
                va_mode: 0,
                gpu: GPU,
                admin: false,
                allow_sysmem_userd: false,
                owner: 1,
                params: &mut params,
                internal: &generated,
            },
        )
    };
    engine.instances = 1;
    assert_eq!(build(&mut table, &mut engine, 0x20, 0), status::OK);
    engine.instances = 0;
    engine.take();
    assert_eq!(build(&mut table, &mut engine, 0x21, 1), status::OK);
    let made = table.channel(1, 0x21).unwrap();
    assert_eq!((made.id, made.veid, made.userd), (1, 0, 0x7_eee3_0000));
    let block = 0x7_fdb9_6000;
    let traced: [(u32, u32); 28] = [
        (0x200, 0xfdf6_4c00),
        (0x204, 7),
        (0x208, 0xffff_ffff),
        (0x20c, 0x1_ffff),
        (0x2a0, 0xfdf6_4c00),
        (0x2a4, 7),
        (0x2b0, 0xfdf6_4c00),
        (0x2b4, 7),
        (0x2c0, 1),
        (0x2c4, 1),
        (0x690, 1),
        (0x694, 1),
        (0x298, 3),
        (0x29c, 0),
        (0x48, 0x6_4000),
        (0x4c, 0xc_0001),
        (0x00, 0),
        (0x14, 0),
        (0x10, 0xface),
        (0x84, 0x2040_0000),
        (0x94, 0x3000_0001),
        (0x30, 0x7fff_f902),
        (0xf8, 0x1000_3080),
        (0xe8, 1),
        (0xfc, 0),
        (0xf4, 0x1120),
        (0xac, 0x2_0000),
        (0x08, 0xeee3_0000),
    ];
    for (offset, value) in traced {
        assert_eq!(engine.word(block, offset), Some(value), "word {offset:#x}");
    }
    assert_eq!(engine.word(block, 0x0c), Some(7));
    assert_eq!(engine.word(block, 0x218), Some(0));
    // The method buffer of the group, runqueue 0.
    assert_eq!(engine.word(block, 0x220), Some(0x205_1000));
    assert_eq!(engine.word(block, 0x224), Some(0));
    // The one field that differs from the kernel channels: a client channel is not
    // privileged.
    assert_eq!(engine.word(block, 0xe4), Some(0));
    // Order of the construction: directory words, subcontext table, RAMFC, USERD.
    let log = engine.take();
    assert_eq!(log[0], "instance-alloc ch=1 = 7fdb96000");
    assert_eq!(
        log[1..5],
        [
            "begin 7fdb96000 Directory",
            "write64 7fdb96000+208 = 1ffffffffffff",
            "write 7fdb96000+204 = 7",
            "write 7fdb96000+200 = fdf64c00",
        ]
    );
    let position = |line: &str| log.iter().position(|entry| entry == line).unwrap();
    let zero = position("zero 7fdb96000+0 200");
    assert!(position("write 7fdb96000+298 = 3") < zero);
    assert_eq!(log[zero + 1], "write 7fdb96000+48 = 64000");
    let config: Vec<&String> = log.iter().filter(|line| line.contains("+f4 =")).collect();
    assert_eq!(
        config,
        [
            "write 7fdb96000+f4 = 100",
            "write 7fdb96000+f4 = 1100",
            "write 7fdb96000+f4 = 1120"
        ]
    );
    let clear = position("userd-clear 7eee30000 200");
    assert!(position("write 7fdb96000+ac = 20000") < clear);
    assert_eq!(
        log[clear + 1..],
        [
            "begin 7fdb96000 Userd",
            "write 7fdb96000+8 = eee30000",
            "write 7fdb96000+c = 7",
            "end 7fdb96000 Userd",
        ]
    );
    // Schedule: the bind word and the runlist entry of the transcript
    // (`eee30000 7 fdb96001 7` after the header `80030001 n tsgid`).
    assert_eq!(
        table.schedule(&mut engine, &resolver, 1, 0x10, &[1, 0, 0]),
        status::INVALID_STATE,
        "no engine object: the default runlist is the graphics one, which needs UVM's bind"
    );
    assert!(table.set_context_bound(1, 0x20, true) && table.set_context_bound(1, 0x21, true));
    assert_eq!(
        table.schedule(&mut engine, &resolver, 1, 0x10, &[1, 0, 0]),
        status::OK
    );
    assert_eq!(
        engine.take(),
        [
            "bind ch=0 807fdb95",
            "enable ch=0",
            "bind ch=1 807fdb96",
            "enable ch=1",
            "runlist-begin rl=0",
            "runlist-group 80030001 2 1 0",
            "runlist-channel eee20000 7 fdb95000 7",
            "runlist-channel eee30000 7 fdb96001 7",
            "runlist-submit rl=0"
        ]
    );
}

#[test]
fn compute_channel_image_carries_its_subcontext() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    world.engine.take();
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    let made = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    let block = made.instance.address;
    // The space takes replayable faults: both fault-replay bits beside the format bits.
    let lo = 0xfdf6_4c30;
    assert_eq!(world.engine.word(block, 0x200), Some(lo));
    assert_eq!(world.engine.word(block, 0x2a0 + 16 * 0x3f), Some(lo));
    assert_eq!(world.engine.word(block, 0x2a4 + 16 * 0x3f), Some(7));
    assert_eq!(world.engine.word(block, 0x2a0), Some(1));
    assert_eq!(world.engine.word(block, 0x298), Some(0));
    assert_eq!(world.engine.word(block, 0x29c), Some(0x8000_0000));
    // GP_BASE of the workload: 0x2_00400000, 1,024 entries; the VEID in both words.
    assert_eq!(world.engine.word(block, 0x48), Some(0x40_0000));
    assert_eq!(world.engine.word(block, 0x4c), Some(0xa_0002));
    assert_eq!(world.engine.word(block, 0xfc), Some(0x3f00));
    assert_eq!(world.engine.word(block, 0x218), Some(0x3f));
    assert_eq!(world.engine.word(block, 0xe8), Some(made.id));
    // The address limit of the space the client asked for.
    let limit = world.node.classes.space(world.client, SPACE).unwrap().limit;
    assert_eq!(world.engine.word(block, 0x208), Some(limit as u32 | 0xfff));
    assert_eq!(world.engine.word(block, 0x20c), Some((limit >> 32) as u32));
    // USERD is cleared at its framebuffer address: the block's offset plus 0x2000.
    let base = match world
        .node
        .classes
        .memory
        .find(world.client, USERD)
        .unwrap()
        .backing
    {
        Backing::Video { offset, .. } => offset,
        _ => unreachable!(),
    };
    assert!(world
        .engine
        .log
        .contains(&format!("userd-clear {:x} 200", base + 0x2000)));
}

#[test]
fn legacy_and_subcontext_modes_do_not_mix() {
    let mut world = World::new();
    // A copy-style group: its own address space, channels without a context share.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0, &ChannelParams::workload(0, 0, 0))
            .0,
        0
    );
    let group = world
        .node
        .classes
        .channels
        .group(world.client, COPY_TSG)
        .unwrap();
    assert!(group.legacy && group.subcontexts == 3);
    let first = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    assert_eq!((first.veid, first.share), (0, group.legacy_shares[0]));
    // Both legacy subcontexts are valid in the instance block.
    assert_eq!(world.engine.word(first.instance.address, 0x298), Some(3));
    // Thread 1 (compute) with runqueue 1 selects the ASYNC share.
    assert_eq!(
        world
            .channel(
                COPY_TSG,
                CH1,
                &ChannelParams {
                    flags: (1 << 28) | (1 << 4),
                    ..ChannelParams::workload(1, 0, 0)
                }
            )
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(world.client, CH1)
            .unwrap()
            .veid,
        1
    );
    // A context share in a legacy-mode group finds its heap full, and a channel may not
    // name one.
    assert_eq!(
        world
            .alloc(
                COPY_TSG,
                SHARE,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        status::NO_MEMORY.0
    );
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 5, &ChannelParams::workload(2, 0, SHARE))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // A group with a context share but no channel cannot enter legacy mode; one with
    // channels in subcontext mode refuses a channel without a share first.
    assert_eq!(
        world
            .channel(TSG, CH0 + 6, &ChannelParams::workload(3, 0, 0))
            .0,
        status::INVALID_STATE.0
    );
    assert_eq!(
        world
            .channel(TSG, CH0 + 6, &ChannelParams::workload(3, 0, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG, CH0 + 7, &ChannelParams::workload(4, 0, 0))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // A group without an address space has nowhere to put legacy shares.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                0x5c00_0040,
                channel::CLASS_GROUP,
                &group_params(0, 0, 1)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(0x5c00_0040, CH0 + 8, &ChannelParams::workload(5, 0, 0))
            .0,
        status::INVALID_STATE.0
    );
}

fn copy_params(version: u32, value: u32) -> Vec<u8> {
    let mut params = vec![0u8; 8];
    put(&mut params, 0, version);
    put(&mut params, 4, value);
    params
}

#[test]
fn engine_objects_fix_the_runlist() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
    }
    world.engine.take();
    let state = |world: &World, handle: u32| {
        let channel = world
            .node
            .classes
            .channels
            .channel(world.client, handle)
            .unwrap();
        let group = world
            .node
            .classes
            .channels
            .group(world.client, channel.group)
            .unwrap();
        (
            channel.runlist,
            channel.runlist_set,
            group.runlist,
            group.runlist_assigned,
        )
    };
    assert_eq!(state(&world, CH0), (0, false, 0, false));
    // 0xc3c0: the uninitialised size and caps words of libcuda are not looked at.
    let compute = hex("000000000000000070c8d168fd7f0000");
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &compute)
            .0,
        0
    );
    assert_eq!(state(&world, CH0), (0, true, 0, true));
    assert_eq!(
        world.engine.take(),
        ["gr-alloc group=0 ch=0 veid=3f external=1 first=1"]
    );
    // 0xc3b5 version 0: the field is the copy-engine index. Index 1 shares runlist 0.
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0051, channel::CLASS_COPY, &copy_params(0, 1))
            .0,
        0
    );
    // An engine on another runlist (and non-GR on a subcontext-mode group).
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0052, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // 0x906f0101: class in both words, the NV2080 engine type.
    let query = |world: &mut World, channel: u32, object: u32| {
        let mut params = vec![0u8; 16];
        put(&mut params, 0, object);
        let (result, reply) = world.control(channel, channel::CMD_CLASS_ENGINE_ID, &params);
        (result, word(&reply, 4), word(&reply, 8), word(&reply, 12))
    };
    assert_eq!(query(&mut world, CH0, 0x5c00_0050), (0, 0xc3c0, 0xc3c0, 1));
    assert_eq!(
        query(&mut world, CH0, 0x5c00_0051),
        (0, 0xc3b5, 0xc3b5, 0xa)
    );
    assert_eq!(query(&mut world, CH0, 0).0, status::OBJECT_NOT_FOUND.0);
    let client = world.client;
    assert_eq!(query(&mut world, CH0, client).0, status::INVALID_ARGUMENT.0);
    // An object of another channel is no child of this one.
    assert_eq!(
        query(&mut world, CH1, 0x5c00_0050).0,
        status::OBJECT_NOT_FOUND.0
    );
    // The second channel of the group: a copy engine of another runlist conflicts with
    // the group's.
    assert_eq!(state(&world, CH1), (0, false, 0, true));
    assert_eq!(
        world
            .alloc(CH1, 0x5c00_0053, channel::CLASS_COPY, &copy_params(0, 3))
            .0,
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        world
            .alloc(CH1, 0x5c00_0053, channel::CLASS_COMPUTE, &compute)
            .0,
        0
    );
    assert_eq!(
        world.engine.take(),
        ["gr-alloc group=0 ch=1 veid=3f external=1 first=0"]
    );
    // A copy group: the first object fixes runlist 2; a later channel inherits it.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 8, &ChannelParams::workload(8, 0, 0))
            .0,
        0
    );
    // Version 1: the field is an NV2080 engine type (0xb = COPY2).
    assert_eq!(
        world
            .alloc(
                CH0 + 8,
                0x5c00_0060,
                channel::CLASS_COPY,
                &copy_params(1, 0xb)
            )
            .0,
        0
    );
    assert_eq!(query(&mut world, CH0 + 8, 0x5c00_0060).3, 0xb);
    assert_eq!(state(&world, CH0 + 8), (2, true, 2, true));
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 9, &ChannelParams::workload(9, 0, 0))
            .0,
        0
    );
    assert_eq!(state(&world, CH0 + 9), (2, true, 2, true));
    assert_eq!(
        world
            .alloc(CH0 + 9, 0x5c00_0061, channel::CLASS_COMPUTE, &compute)
            .0,
        status::INVALID_STATE.0
    );
    // A stubbed copy engine has no class record: INVALID_CLASS.
    let mut mapping = CeMapping {
        pce2lce: [0xf; kernel_ce::PCE_COUNT],
        grce: [0; kernel_ce::GRCE_COUNT],
    };
    mapping.pce2lce[0] = 2;
    world.node.gpus.facts_mut(GPU).unwrap().ce = gpu::CeState::Loaded(mapping);
    assert_eq!(
        world
            .alloc(
                CH0 + 9,
                0x5c00_0061,
                channel::CLASS_COPY,
                &copy_params(0, 3)
            )
            .0,
        status::INVALID_CLASS.0
    );
    assert_eq!(
        world
            .alloc(
                CH0 + 9,
                0x5c00_0061,
                channel::CLASS_COPY,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    // An empty group loses its runlist.
    assert_eq!(world.free(CH0 + 9), 0);
    assert_eq!(world.free(CH0 + 8), 0);
    assert!(
        !world
            .node
            .classes
            .channels
            .group(world.client, COPY_TSG)
            .unwrap()
            .runlist_assigned
    );
}

#[test]
fn schedule_needs_bound_graphics_channels() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(CH0 + n, 0x5c00_0050 + n, channel::CLASS_COMPUTE, &[0; 16])
                .0,
            0
        );
    }
    world.engine.take();
    // Not one register access before every graphics channel is context-bound.
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    assert!(world.engine.log.is_empty());
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH1, true));
    // Both skips with an enable.
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 1, 1]).0,
        status::INVALID_ARGUMENT.0
    );
    let (result, reply) = world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]);
    assert_eq!((result, reply), (0, vec![1, 0, 0]));
    let log = world.engine.take();
    assert_eq!(
        log[..5],
        [
            "bind ch=0 807fdb96",
            "enable ch=0",
            "bind ch=1 807fdb95",
            "enable ch=1",
            "runlist-begin rl=0"
        ]
    );
    assert_eq!(log[5], "runlist-group 80030001 2 0 0");
    assert_eq!(log.len(), 9);
    assert_eq!(log[8], "runlist-submit rl=0");
    // stop_channel clears the flag again.
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, false));
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    assert!(!world
        .node
        .classes
        .channels
        .set_context_bound(client, 0x999, true));
    // A copy group needs no bind: its runlist is not the graphics one.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0 + 8, &ChannelParams::workload(8, 0, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(
                CH0 + 8,
                0x5c00_0060,
                channel::CLASS_COPY,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    world.engine.take();
    assert_eq!(
        world.control(COPY_TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let log = world.engine.take();
    assert_eq!(log[2], "runlist-begin rl=2");
    assert_eq!(log[3], "runlist-group 80030001 1 1 0");
    // What UVM's retain reads.
    let info = world
        .node
        .classes
        .channels
        .channel_info(client, CH0 + 8)
        .unwrap();
    assert_eq!(
        (
            info.id,
            info.runlist,
            info.runlist_set,
            info.group_id,
            info.veid
        ),
        (2, 2, true, 1, 0)
    );
    let copy_group = world.node.classes.channels.group(client, COPY_TSG).unwrap();
    assert_eq!(
        (info.share, info.space, info.context_bound),
        (copy_group.legacy_shares[0], SPACE, false)
    );
}

#[test]
fn work_submit_token_writes_the_notifier() {
    let mut world = World::new();
    world.engine.kernel.channel_blocks = 0b11;
    world.compute_group(TSG, SHARE);
    // A notifier of one record is too small for record 1.
    assert_eq!(world.notifier(world.client, 0x5c00_0006, 0x1000), 0);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG, CH1, &ChannelParams::workload(1, 0, SHARE))
            .0,
        0
    );
    let (result, reply) = world.control(CH0, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((result, word(&reply, 0)), (0, 0x10));
    let pages = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .notifier
        .unwrap()
        .pages;
    // Record 1: timestamp (0x10, 0x14), info32 = token (0x18), info16 = 0 (0x1c), status = 0xffff (0x1e).
    assert_eq!(
        world.os.stored[&(pages, 0x10)],
        0x1122_3344u32.to_le_bytes()
    );
    assert_eq!(
        world.os.stored[&(pages, 0x14)],
        0x5566_7788u32.to_le_bytes()
    );
    assert_eq!(world.os.stored[&(pages, 0x18)], 0x10u32.to_le_bytes());
    assert_eq!(world.os.stored[&(pages, 0x1c)], 0u16.to_le_bytes());
    assert_eq!(world.os.stored[&(pages, 0x1e)], 0xffffu16.to_le_bytes());
    assert_eq!(world.os.stored.len(), 5);
    // No notifier: the token alone.
    let (result, reply) = world.control(CH1, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((result, word(&reply, 0)), (0, 0x11));
    assert_eq!(world.os.stored.len(), 5);
    // A notifier that cannot hold record 1 is skipped silently.
    let mut table = Table::new();
    let mut engine = RecordingEngine::default();
    let resolver = Fixed {
        space: SpaceInfo {
            handle: 7,
            space: VaSpace {
                externally_owned: true,
                ..VaSpace::DEVICE_DEFAULT
            },
            directory: Some(DIRECTORY),
        },
        memory: MemoryInfo {
            handle: 9,
            size: 0x18,
            backing: Backing::System {
                pages: 9,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: true,
                shared: false,
            },
        },
    };
    assert_eq!(
        table.group_alloc(
            &mut engine,
            &resolver,
            &channel::GroupRequest {
                client: 1,
                handle: 0x10,
                gpu: GPU,
                va_mode: 2,
                params: &group_params(5, 7, 0),
                internal: &generated,
            },
        ),
        status::OK
    );
    // The channel names no notifier of its own and takes the group's; its USERD handle
    // resolves to system memory here, which is not established.
    let mut params = ChannelParams::workload(0, 0, 0).bytes();
    assert_eq!(
        table.channel_alloc(
            &mut engine,
            &mut TestOs::default(),
            &resolver,
            &|_| Some(1),
            &mut channel::ChannelRequest {
                class: channel::CLASS_CHANNEL,
                client: 1,
                handle: 0x20,
                parent: 0x10,
                parent_is_group: true,
                va_mode: 0,
                gpu: GPU,
                admin: false,
                allow_sysmem_userd: false,
                owner: 1,
                params: &mut params,
                internal: &generated,
            },
        ),
        status::NOT_SUPPORTED
    );
    // The stores of one record: info16, info32, the two time words, status.
    assert_eq!(
        image::notification(0x10, [1, 2], 3, 4, 5),
        [
            (0x1c, 4, 2),
            (0x18, 3, 4),
            (0x10, 1, 4),
            (0x14, 2, 4),
            (0x1e, 5, 2)
        ]
    );
}

#[test]
fn channel_list_and_context_buffer_size() {
    let mut world = World::new();
    world.engine.kernel.channel_blocks = 0b11;
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
    }
    let request = |count: u32| {
        let mut params = vec![0u8; 24];
        put(&mut params, 0, count);
        params[8..16].copy_from_slice(&0x7ffd_68d1_c84cu64.to_le_bytes());
        params[16..24].copy_from_slice(&0x7f8e_005a_9098u64.to_le_bytes());
        params
    };
    // The adapter's plan: numChannels words in and out at the two pointers.
    let mut top = [0u8; 0x20];
    put(&mut top, 8, channel::CMD_CHANNEL_LIST);
    let plan = Node::nested_plan(&top, &request(3)).unwrap();
    assert_eq!(
        (plan.input, plan.output, plan.len),
        (0x7ffd_68d1_c84c, 0x7f8e_005a_9098, 12)
    );
    assert!(Node::nested_plan(&top, &request(0)).is_none());
    let mut nested = Vec::new();
    for handle in [CH1, 0x1234, CH0] {
        nested.extend_from_slice(&handle.to_le_bytes());
    }
    let (result, reply) =
        world.control_nested(DEVICE, channel::CMD_CHANNEL_LIST, &request(3), &mut nested);
    // The top-level block is unchanged, pointers included.
    assert_eq!((result, reply), (0, request(3)));
    assert_eq!(
        (word(&nested, 0), word(&nested, 4), word(&nested, 8)),
        (0x11, 0xffff_ffff, 0x10)
    );
    assert_eq!(
        world
            .control(DEVICE, channel::CMD_CHANNEL_LIST, &request(0))
            .0,
        status::INVALID_ARGUMENT.0
    );
    // Without the nested buffers the request cannot be answered.
    assert_eq!(
        world
            .control(DEVICE, channel::CMD_CHANNEL_LIST, &request(1))
            .0,
        status::NOT_SUPPORTED.0
    );
    // 0x20801218: the provider's buffer list, summed by the original's rule.
    let mut params = vec![0u8; 16];
    put(&mut params, 0, CH0);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params)
            .0,
        status::INVALID_STATE.0
    );
    world.engine.buffers = vec![
        ContextBuffer {
            size: 0x11_1800,
            alignment: 0x1000,
        },
        ContextBuffer {
            size: 0xb300,
            alignment: 0x1000,
        },
        ContextBuffer {
            size: 0x2_0000,
            alignment: 0x1_0000,
        },
        ContextBuffer {
            size: 0x123,
            alignment: 0,
        },
    ];
    let (result, reply) = world.control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params);
    assert_eq!(result, 0);
    assert_eq!(
        u64::from_le_bytes(reply[8..16].try_into().unwrap()),
        0x1000 + 0x11_2000 + 0xc000 + 0x1_0000 + 0x2_0000 + 0x123
    );
    put(&mut params, 0, TSG);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params)
            .0,
        status::INVALID_CHANNEL.0
    );
    put(&mut params, 0, 0x1234);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &params)
            .0,
        status::OBJECT_NOT_FOUND.0
    );
}

#[test]
fn timeslice_and_preempt() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    world.engine.take();
    let (result, reply) = world.control(TSG, channel::CMD_SET_TIMESLICE, &0x800u64.to_le_bytes());
    assert_eq!((result, reply), (0, 0x800u64.to_le_bytes().to_vec()));
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(world.client, TSG)
            .unwrap()
            .timeslice_us,
        0x800
    );
    // bWait = 1, no manual timeout: the captured request.
    assert_eq!(
        world
            .control(TSG, channel::CMD_PREEMPT, &[1, 0, 0, 0, 0, 0, 0, 0])
            .0,
        0
    );
    // A manual timeout above one second.
    let mut params = vec![0u8, 1, 0, 0, 0, 0, 0, 0];
    put(&mut params, 4, 1_000_001);
    assert_eq!(
        world.control(TSG, channel::CMD_PREEMPT, &params).0,
        status::INVALID_ARGUMENT.0
    );
    put(&mut params, 4, 500);
    assert_eq!(world.control(TSG, channel::CMD_PREEMPT, &params).0, 0);
    assert_eq!(
        world.engine.take(),
        [
            "preempt group=0 wait=1 timeout=None",
            "preempt group=0 wait=0 timeout=Some(1f4)"
        ]
    );
    // Scheduling encodes the updated timeslice (0x800 us -> timeout=0x80, scale=4) into the TSG header.
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    let client = world.client;
    world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true);
    world.engine.take();
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    assert!(world
        .engine
        .log
        .contains(&String::from("runlist-group 80040001 1 0 0")));
    // Updating timeslice while scheduled resubmits the runlist with the new encoding.
    world.engine.take();
    assert_eq!(
        world
            .control(TSG, channel::CMD_SET_TIMESLICE, &0x1000u64.to_le_bytes())
            .0,
        0
    );
    assert!(world
        .engine
        .log
        .contains(&String::from("runlist-group 80050001 1 0 0")));
    // Updating scheduling (timeslice + interleave) resubmits runlist ordered by interleave (HIGH -> MED -> LOW).
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG, 0x1000, 2)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .interleave_level,
        2
    );
    // The commands of the group without a body.
    for cmd in [0xa06c_0102u32, 0xa06c_0104, 0xa06c_0106, 0xa06c_0107] {
        let size = super::server::control_info(cmd).unwrap().param_size as usize;
        assert_eq!(
            world.control(TSG, cmd, &vec![0u8; size]).0,
            status::NOT_SUPPORTED.0
        );
    }
}

#[test]
fn runlist_interleave_preserves_default_order_and_applies_weighted_frequency() {
    let mut world = World::new();
    const TSG_LOW: u32 = 0x5c00_0021;
    const TSG_MED: u32 = 0x5c00_0022;
    const TSG_HIGH: u32 = 0x5c00_0023;
    const CH_LOW: u32 = 0x5c00_0031;
    const CH_MED: u32 = 0x5c00_0032;
    const CH_HIGH: u32 = 0x5c00_0033;

    for (tsg, ch, off) in [
        (TSG_LOW, CH_LOW, 0u64),
        (TSG_MED, CH_MED, 1),
        (TSG_HIGH, CH_HIGH, 2),
    ] {
        world.compute_group(tsg, SHARE + off as u32);
        assert_eq!(
            world
                .channel(
                    tsg,
                    ch,
                    &ChannelParams::workload(off, 0, SHARE + off as u32)
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(
                    ch,
                    0x5c00_0050 + off as u32,
                    channel::CLASS_COMPUTE,
                    &[0; 16]
                )
                .0,
            0
        );
        let client = world.client;
        world
            .node
            .classes
            .channels
            .set_context_bound(client, ch, true);
        assert_eq!(world.control(tsg, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    }

    let client = world.client;
    let grp_low = world.node.classes.channels.group(client, TSG_LOW).unwrap();
    let gpu = grp_low.gpu;
    let id_low = grp_low.id;
    let rl = grp_low.runlist;
    let id_med = world
        .node
        .classes
        .channels
        .group(client, TSG_MED)
        .unwrap()
        .id;
    let id_high = world
        .node
        .classes
        .channels
        .group(client, TSG_HIGH)
        .unwrap()
        .id;

    // 1. Default uniform MED level -> each TSG emitted once in ascending group.id order
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist_with_capacity(&mut world.engine, gpu, rl, 64),
        status::OK
    );
    let default_groups: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    assert_eq!(default_groups, vec![id_low, id_med, id_high]);

    // 2. Mixed levels with 0 LOW, 1 MED, 1 HIGH -> stock emits each once (HIGH then MED).
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_LOW, 1024, 1),
        status::OK
    );
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_HIGH, 4000, 2),
        status::OK
    );
    let med_high_groups: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    // 2 MED (TSG_LOW temporarily MED + TSG_MED) + 1 HIGH -> HIGH=2, each MED=1
    assert_eq!(med_high_groups, vec![id_high, id_low, id_med, id_high]);

    // 2b. Single MED + single HIGH (0 LOW, 1 MED, 1 HIGH) -> emits each once
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_LOW, 4000, 2),
        status::OK
    );
    // Now 2 HIGH, 1 MED, 0 LOW -> each emitted once
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist_with_capacity(&mut world.engine, gpu, rl, 64),
        status::OK
    );
    let single_med_two_high: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    assert_eq!(single_med_two_high, vec![id_low, id_high, id_med]);

    // 2c. Mixed levels (1 LOW, 1 MED, 1 HIGH) -> stock 580.178.04 emits HIGH 2x, MED 1x, LOW 1x
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_LOW, 256, 0),
        status::OK
    );
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist_with_capacity(&mut world.engine, gpu, rl, 64),
        status::OK
    );
    let weighted_groups: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    assert_eq!(weighted_groups, vec![id_high, id_med, id_low, id_high]);
    assert_eq!(
        weighted_groups.iter().filter(|&&id| id == id_high).count(),
        2
    );
    assert_eq!(
        weighted_groups.iter().filter(|&&id| id == id_med).count(),
        1
    );
    assert_eq!(
        weighted_groups.iter().filter(|&&id| id == id_low).count(),
        1
    );

    // 3. Capacity-bounded fallback -> falls back cleanly to 1x ascending group.id order
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist_with_capacity(&mut world.engine, gpu, rl, 6),
        status::OK
    );
    let capped_groups: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    assert_eq!(capped_groups, vec![id_low, id_med, id_high]);

    // 4. `runlist_begin` prefix entries count toward mixed-weight and uniform capacity checks
    world.engine.runlist_prefix = 2;
    world.engine.take();
    // Weighted table (1 LOW, 1 MED, 1 HIGH) = 8 entries; +2 prefix = 10 > 9 -> falls back to uniform (2 + 6 = 8 <= 9)
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist_with_capacity(&mut world.engine, gpu, rl, 9),
        status::OK
    );
    let prefix_fallback: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    assert_eq!(prefix_fallback, vec![id_low, id_med, id_high]);

    // When prefix + uniform (2 + 6 = 8) exceeds capacity (7), reject before emitting any groups
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist_with_capacity(&mut world.engine, gpu, rl, 7),
        status::INSUFFICIENT_RESOURCES
    );
    assert!(!world
        .engine
        .log
        .iter()
        .any(|line| line.starts_with("runlist-group ") || line.starts_with("runlist-submit")));
    world.engine.runlist_prefix = 0;

    // 5. Failed `set_scheduling` on an in-use group rolls back staged timeslice/interleave,
    // while an idle group keeps its staged policy for its first submit.
    let before_low = world.node.classes.channels.group(client, TSG_LOW).unwrap();
    world.engine.fail = Some(("runlist-submit", NvStatus(0x65)));
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_LOW, 4000, 2),
        NvStatus(0x65)
    );
    let after_fail = world.node.classes.channels.group(client, TSG_LOW).unwrap();
    assert_eq!(after_fail.timeslice_us, before_low.timeslice_us);
    assert_eq!(after_fail.interleave_level, before_low.interleave_level);
    // Failed `set_timeslice` on an in-use group also rolls back staged `timeslice_us`.
    assert_eq!(
        world.node.classes.channels.set_timeslice(
            &mut world.engine,
            client,
            TSG_LOW,
            &4000u64.to_le_bytes()
        ),
        NvStatus(0x65)
    );
    let after_ts_fail = world.node.classes.channels.group(client, TSG_LOW).unwrap();
    assert_eq!(after_ts_fail.timeslice_us, before_low.timeslice_us);
    world.engine.fail = None;

    const TSG_IDLE: u32 = 0x5c00_0024;
    world.compute_group(TSG_IDLE, SHARE + 10);
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_IDLE, 256, 0),
        status::OK
    );
    let idle_grp = world.node.classes.channels.group(client, TSG_IDLE).unwrap();
    assert_eq!(idle_grp.timeslice_us, 256);
    assert_eq!(idle_grp.interleave_level, 0);
    assert_eq!(
        world.node.classes.channels.set_timeslice(
            &mut world.engine,
            client,
            TSG_IDLE,
            &512u64.to_le_bytes()
        ),
        status::OK
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_IDLE)
            .unwrap()
            .timeslice_us,
        512
    );

    // 6. Capacity rejection during `schedule` rolls back bound/enabled/on_runlist/in_use so a
    //    retry resubmits instead of falsely reporting OK.
    assert_eq!(
        world
            .channel(
                TSG_IDLE,
                0x5c00_0034,
                &ChannelParams::workload(3, 0, SHARE + 10)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(0x5c00_0034, 0x5c00_0054, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    world
        .node
        .classes
        .channels
        .set_context_bound(client, 0x5c00_0034, true);
    world.engine.runlist_prefix = channel::Table::<super::slab::DefaultAlloc>::MAX_RUNLIST_ENTRIES;
    assert_eq!(
        world.control(TSG_IDLE, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INSUFFICIENT_RESOURCES.0
    );
    let failed_grp = world.node.classes.channels.group(client, TSG_IDLE).unwrap();
    assert!(!failed_grp.in_use);
    let failed_ch = world
        .node
        .classes
        .channels
        .channel(client, 0x5c00_0034)
        .unwrap();
    assert!(!failed_ch.bound);
    assert!(!failed_ch.enabled);
    assert!(!failed_ch.on_runlist);

    // Retry while prefix still overflows must return INSUFFICIENT_RESOURCES again (not OK).
    assert_eq!(
        world.control(TSG_IDLE, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INSUFFICIENT_RESOURCES.0
    );
    // Clearing prefix overflow allows the retry to submit and succeed.
    world.engine.runlist_prefix = 0;
    assert_eq!(
        world.control(TSG_IDLE, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_IDLE)
            .unwrap()
            .in_use
    );

    // 7. Capacity-forced uniform fallback is reported separately and cleared once weighted fits.
    world.engine.take();
    let (st_fb, mode_fb) = world
        .node
        .classes
        .channels
        .submit_runlist_with_capacity_report(&mut world.engine, gpu, rl, 8);
    assert_eq!(st_fb, status::OK);
    assert_eq!(mode_fb, channel::RunlistInterleaveMode::UniformFallback);
    assert!(world
        .node
        .classes
        .channels
        .runlist_interleave_fallback(gpu, rl));

    let (st_ok, mode_ok) = world
        .node
        .classes
        .channels
        .submit_runlist_with_capacity_report(&mut world.engine, gpu, rl, 64);
    assert_eq!(st_ok, status::OK);
    assert_eq!(mode_ok, channel::RunlistInterleaveMode::Weighted);
    assert!(!world
        .node
        .classes
        .channels
        .runlist_interleave_fallback(gpu, rl));

    // 8. Mixed LOW + MED with 0 HIGH skips empty slots while preserving emission order/counts.
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_HIGH, 1024, 1),
        status::OK
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .set_scheduling(&mut world.engine, client, TSG_IDLE, 256, 0),
        status::OK
    );
    world.engine.take();
    let (st_no_high, mode_no_high) = world
        .node
        .classes
        .channels
        .submit_runlist_with_capacity_report(&mut world.engine, gpu, rl, 64);
    assert_eq!(st_no_high, status::OK);
    assert_eq!(mode_no_high, channel::RunlistInterleaveMode::Weighted);
    let no_high_groups: Vec<u32> = world
        .engine
        .log
        .iter()
        .filter_map(|line| {
            line.strip_prefix("runlist-group ")
                .and_then(|rest| rest.split_whitespace().nth(2))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        })
        .collect();
    let id_idle = world
        .node
        .classes
        .channels
        .group(client, TSG_IDLE)
        .unwrap()
        .id;
    // L=2 (TSG_LOW, TSG_IDLE), M=2 (TSG_MED, TSG_HIGH) -> MED=2x, LOW=1x in slot order
    assert_eq!(
        no_high_groups,
        vec![id_med, id_high, id_low, id_idle, id_med, id_high]
    );
}

#[test]
fn schedule_pending_submission_timeout_keeps_bindings_until_recovery() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let client = world.client;
    world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true);

    // Timeout during runlist_submit (hardware command already written): must NOT unbind!
    world.engine.take();
    world.engine.fail = Some(("runlist-submit", NvStatus(0x65)));
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0x65
    );
    let log_fail = world.engine.take();
    assert!(
        !log_fail.iter().any(|l| l.starts_with("unbind")),
        "must not unbind on pending runlist_submit timeout: {log_fail:?}"
    );
    let ch = world.node.classes.channels.channel(client, CH0).unwrap();
    assert!(ch.bound);
    assert!(ch.enabled);
    assert!(ch.on_runlist);
    let grp = world.node.classes.channels.group(client, TSG).unwrap();
    assert!(grp.in_use);
    assert!(grp.schedule_pending);

    // Retry while hardware is still pending (runlist-begin returns 0x65) must NOT return OK or unbind.
    world.engine.fail = Some(("runlist-begin", NvStatus(0x65)));
    assert_eq!(
        world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0x65
    );
    let log_pending = world.engine.take();
    assert!(!log_pending.iter().any(|l| l.starts_with("unbind")));
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH0)
            .unwrap()
            .bound
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .schedule_pending
    );

    // Once hardware retires/replaces the image, retry succeeds and clears schedule_pending.
    world.engine.fail = None;
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    assert!(
        !world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .schedule_pending
    );
    let log_recover = world.engine.take();
    assert!(log_recover.iter().any(|l| l.starts_with("runlist-submit")));
    // Retry did not re-bind or re-enable already bound channel.
    assert!(!log_recover.iter().any(|l| l.starts_with("bind")));
}

#[test]
fn teardown_follows_the_original_order() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(u64::from(n), 0, SHARE)
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(CH0 + n, 0x5c00_0050 + n, channel::CLASS_COMPUTE, &[0; 16])
                .0,
            0
        );
        let client = world.client;
        world
            .node
            .classes
            .channels
            .set_context_bound(client, CH0 + n, true);
    }
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    world.engine.take();
    world.node.classes.destroyed.clear();
    let ch0_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .physical;
    let other = world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap();
    let ch1_phys = other.physical;
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    let (ctx_93, gr_90) = (group.context, group.graphics_context);
    let entry = image::runlist_entry(other.userd, other.instance, other.id, 0).unwrap();
    // A channel free: its engine objects first, then its physical channel (0xc572), then the channel.
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.node.classes.destroyed, [0x5c00_0050, ch0_phys, CH0]);
    let log = world.engine.take();
    assert_eq!(log[0], "gr-free group=0 ch=0 last=0");
    let expected_entry = format!(
        "runlist-channel {:x} {:x} {:x} {:x}",
        entry[0], entry[1], entry[2], entry[3]
    );
    for step in [
        "disable ch=0",
        "preempt group=0 wait=1 timeout=None",
        "runlist-begin rl=0",
        "runlist-group 80030001 1 0 0",
        expected_entry.as_str(),
        "runlist-submit rl=0",
        "unbind ch=0",
        "instance-free ch=0 7fdb96000",
    ] {
        assert!(log.iter().any(|l| l == step), "missing {step} in {log:?}");
    }
    // A group free takes its remaining channel (and objects + physical), context share,
    // internal context objects, then the group.
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(TSG), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [
            ch0_phys,
            0x5c00_0051,
            ch1_phys,
            CH1,
            SHARE,
            ctx_93,
            gr_90,
            TSG
        ]
    );
    let log = world.engine.take();
    assert_eq!(log[0], "gr-free group=0 ch=1 last=1");
    // The last member leaves an empty runlist, which is still submitted.
    let rl = log.iter().position(|l| l == "runlist-begin rl=0").unwrap();
    assert_eq!(log[rl + 1], "runlist-submit rl=0");
    assert_eq!(log.last().unwrap(), "method-buffers-free group=0");
    assert_eq!(world.node.classes.len(), 5);
}

#[test]
fn client_free_destroys_channels_and_groups_first() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let ch0_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .physical;
    let group = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap();
    let (ctx_93, gr_90) = (group.context, group.graphics_context);
    world.node.classes.destroyed.clear();
    let client = world.client;
    assert_eq!(world.free(client), 0);
    let order = world.node.classes.destroyed.clone();
    let position = |handle: u32| order.iter().position(|entry| *entry == handle).unwrap();
    // freePriority 1 (0xa06c, 0xc36f, 0xc572): the channel with its object and physical
    // channel, then the group with its context share and internal contexts, before priority-0 objects.
    assert_eq!(
        order[..7],
        [0x5c00_0050, ch0_phys, CH0, SHARE, ctx_93, gr_90, TSG]
    );
    for other in [NOTIFIER, USERD, SPACE, SUBDEVICE, DEVICE] {
        assert!(position(other) > position(TSG));
    }
    assert_eq!(*order.last().unwrap(), client);
    assert_eq!(world.node.classes.len(), 0);
    assert!(world.node.classes.channels.channel(client, CH0).is_none());
}

#[test]
fn dependants_are_invalidated_with_their_subtrees() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for n in 0..2 {
        assert_eq!(
            world
                .channel(
                    TSG,
                    CH0 + n,
                    &ChannelParams::workload(
                        u64::from(n),
                        if n == 0 { NOTIFIER } else { 0 },
                        SHARE
                    )
                )
                .0,
            0
        );
        assert_eq!(
            world
                .alloc(CH0 + n, 0x5c00_0050 + n, channel::CLASS_COMPUTE, &[0; 16])
                .0,
            0
        );
    }
    let ch0_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .physical;
    let ch1_phys = world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap()
        .physical;
    world.engine.take();
    world.node.classes.destroyed.clear();
    // The notifier goes first: its channel is torn down, object and physical first, and keeps its handle.
    assert_eq!(world.free(NOTIFIER), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [0x5c00_0050, ch0_phys, CH0, NOTIFIER]
    );
    assert_eq!(world.engine.log[0], "gr-free group=0 ch=0 last=0");
    assert!(world.engine.log.contains(&String::from("unbind ch=0")));
    assert_eq!(
        world
            .control(CH0, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4])
            .0,
        status::RESOURCE_LOST.0
    );
    // The handle is still assigned, and the channel list no longer knows it.
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(5, 0, SHARE))
            .0,
        status::INSERT_DUPLICATE_NAME.0
    );
    let mut nested = CH0.to_le_bytes().to_vec();
    let mut request = vec![0u8; 24];
    put(&mut request, 0, 1);
    world.control_nested(DEVICE, channel::CMD_CHANNEL_LIST, &request, &mut nested);
    assert_eq!(word(&nested, 0), channel::INVALID_CHANNEL);
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.node.classes.destroyed, [0x5c00_0050, CH0]);
    // The context share goes: the channel that uses it is invalidated.
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(SHARE), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [0x5c00_0051, ch1_phys, CH1, SHARE]
    );
    // The address space goes: a context share and a group bound to it are invalidated.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 0, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    let copy_group = world
        .node
        .classes
        .channels
        .group(world.client, COPY_TSG)
        .unwrap();
    let (copy_ctx, copy_gr) = (copy_group.context, copy_group.graphics_context);
    world.node.classes.destroyed.clear();
    assert_eq!(world.free(SPACE), 0);
    assert_eq!(
        world.node.classes.destroyed,
        [copy_ctx, copy_gr, COPY_TSG, SHARE, SPACE]
    );
    assert_eq!(
        world.control(COPY_TSG, channel::CMD_PREEMPT, &[0; 8]).0,
        status::RESOURCE_LOST.0
    );
    assert!(world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .is_some());
}

#[test]
fn userd_frames_outlive_their_memory_object() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    let extents = |world: &World| {
        (0..8)
            .filter_map(|index| world.node.classes.memory.video_extent(GPU, index))
            .count()
    };
    assert_eq!(extents(&world), 1);
    // Freeing the USERD memory object immediately returns its frames (chan-channel-free line 38818).
    assert_eq!(world.free(USERD), 0);
    assert!(world.node.classes.find(world.client, USERD).is_none());
    assert_eq!(extents(&world), 0);
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(world.client, CH0)
            .unwrap()
            .userd_memory,
        0
    );
    assert_eq!(world.free(CH0), 0);
    assert_eq!(extents(&world), 0);
}

fn os_event(client: u32, fd: u32) -> [u8; 16] {
    let mut top = [0u8; 16];
    put(&mut top, 0, client);
    put(&mut top, 4, SUBDEVICE);
    put(&mut top, 8, fd);
    top
}
fn event_params(client: u32, index: u32, fd: u32) -> Vec<u8> {
    let mut params = vec![0u8; event::PARAMS];
    put(&mut params, 0, client);
    put(&mut params, 8, 0x79);
    put(&mut params, 12, index);
    put(&mut params, 16, fd);
    params
}

#[test]
fn os_event_escapes() {
    let mut world = World::new();
    let client = world.client;
    // The record remembers the file of the request (a device file here).
    let file = Caller {
        owner: 0x3000,
        ..world.who
    };
    let escape = |world: &mut World, number: u32, top: &[u8]| {
        let (result, top, _) = world.call(&file, number, false, top, &[], &mut []);
        (result, top)
    };
    let (result, top) = escape(
        &mut world,
        event::ESC_ALLOC_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0));
    // The same (client, descriptor) again.
    let (result, top) = escape(
        &mut world,
        event::ESC_ALLOC_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0x1a));
    // Another descriptor of the same file; a client handle nobody checks.
    assert_eq!(
        word(
            &escape(
                &mut world,
                event::ESC_ALLOC_OS_EVENT,
                &os_event(client, 0x25)
            )
            .1,
            12
        ),
        0
    );
    assert_eq!(
        word(
            &escape(
                &mut world,
                event::ESC_ALLOC_OS_EVENT,
                &os_event(0x1234, 0x24)
            )
            .1,
            12
        ),
        0
    );
    assert_eq!(world.node.classes.events.os_event_count(), 3);
    // A wrong size fails the ioctl and leaves the block alone.
    assert_eq!(
        escape(&mut world, event::ESC_ALLOC_OS_EVENT, &[0u8; 12]),
        (-22, vec![0u8; 12])
    );
    assert_eq!(
        escape(&mut world, event::ESC_FREE_OS_EVENT, &[0u8; 20]).0,
        -22
    );
    // Free: found once, then INVALID_EVENT.
    let (result, top) = escape(
        &mut world,
        event::ESC_FREE_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0));
    let (result, top) = escape(
        &mut world,
        event::ESC_FREE_OS_EVENT,
        &os_event(client, 0x24),
    );
    assert_eq!((result, word(&top, 12)), (0, 0x28));
    // Closing the file purges its records; freeing a client purges that client's.
    assert_eq!(world.node.classes.events.os_event_count(), 2);
    let control = world.who;
    world.call(
        &control,
        event::ESC_ALLOC_OS_EVENT,
        true,
        &os_event(client, 0x30),
        &[],
        &mut [],
    );
    world
        .node
        .close_full(&mut world.os, &mut world.engine, 0x3000);
    assert_eq!(world.node.classes.events.os_event_count(), 1);
    assert_eq!(world.free(client), 0);
    assert_eq!(world.node.classes.events.os_event_count(), 0);
}

#[test]
fn event_class_rules() {
    let mut world = World::new();
    let client = world.client;
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    // The request arrives on a device file that registered the control file: the adapter
    // passes the control file as the owner, so the client check passes.
    let who = world.who;
    let event = |world: &mut World, parent: u32, handle: u32, class: u32, params: &[u8]| {
        let mut top = [0u8; 0x30];
        put(&mut top, 0, client);
        put(&mut top, 4, parent);
        put(&mut top, 8, handle);
        put(&mut top, 12, class);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let (result, top, params) =
            world.call(&who, escape::RM_ALLOC, false, &top, params, &mut []);
        assert_eq!(result, 0);
        (word(&top, 40), word(&top, 12), params)
    };
    let graphics = 0x3800_000c;
    // No OS event record for the descriptor: hSrcResource is still written back.
    let (result, _, reply) = event(
        &mut world,
        SUBDEVICE,
        0x5c00_0070,
        0x79,
        &event_params(client, graphics, 0x24),
    );
    assert_eq!(
        (result, word(&reply, 4)),
        (status::OBJECT_NOT_FOUND.0, SUBDEVICE)
    );
    world.call(
        &who,
        event::ESC_ALLOC_OS_EVENT,
        false,
        &os_event(client, 0x24),
        &[],
        &mut [],
    );
    // The workload's subdevice event: NONSTALL, index 12 (graphics).
    let (result, class, reply) = event(
        &mut world,
        SUBDEVICE,
        0x5c00_0070,
        0x79,
        &event_params(client, graphics, 0x24),
    );
    assert_eq!((result, class, word(&reply, 4)), (0, 0x79, SUBDEVICE));
    // `data` comes back as an opaque non-zero cookie, not the descriptor.
    let cookie = u64::from_le_bytes(reply[16..24].try_into().unwrap());
    assert!(cookie != 0 && cookie != 0x24);
    assert_eq!(&reply[..4], &client.to_le_bytes());
    assert_eq!((word(&reply, 8), word(&reply, 12)), (0x79, graphics));
    let registered = world
        .node
        .classes
        .events
        .event(client, 0x5c00_0070)
        .unwrap();
    assert!(registered.nonstall && registered.source == SUBDEVICE);
    // The copy-engine indexes of the workload (25..30) and class 0x05 naming 0x79.
    for (n, index) in (25..=30).enumerate() {
        let (result, class, _) = event(
            &mut world,
            SUBDEVICE,
            0x5c00_0071 + n as u32,
            if n == 0 { 0x05 } else { 0x79 },
            &event_params(client, 0x3800_0000 | index, 0x24),
        );
        assert_eq!((result, class), (0, if n == 0 { 0x05 } else { 0x79 }));
    }
    // An index that names no engine; NONSTALL on something that is no subdevice.
    assert_eq!(
        event(
            &mut world,
            SUBDEVICE,
            0x5c00_0080,
            0x79,
            &event_params(client, 0x3800_0001, 0x24)
        )
        .0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        event(
            &mut world,
            0x5c00_0050,
            0x5c00_0080,
            0x79,
            &event_params(client, graphics, 0x24)
        )
        .0,
        status::INVALID_ARGUMENT.0
    );
    // The workload's object events: indexes 1..4 on the compute object, no NONSTALL.
    for index in 1..=4u32 {
        let (result, _, reply) = event(
            &mut world,
            0x5c00_0050,
            0x5c00_0080 + index,
            0x79,
            &event_params(client, 0x3000_0000 | index, 0x24),
        );
        assert_eq!((result, word(&reply, 4)), (0, 0x5c00_0050));
    }
    assert_eq!(
        event(
            &mut world,
            CH0,
            0x5c00_0090,
            0x79,
            &event_params(client, 0x3000_0001, 0x24)
        )
        .0,
        0
    );
    // A source that implements no notifier interface.
    for source in [DEVICE, TSG, SHARE, USERD, SPACE] {
        assert_eq!(
            event(
                &mut world,
                source,
                0x5c00_0091,
                0x79,
                &event_params(client, 0x3000_0001, 0x24)
            )
            .0,
            status::INVALID_OBJECT.0,
            "source {source:#x}"
        );
    }
    // A parent that does not exist; kernel callbacks; a class 0x05 that names no event
    // class.
    assert_eq!(
        event(
            &mut world,
            0x4321,
            0x5c00_0091,
            0x79,
            &event_params(client, graphics, 0x24)
        )
        .0,
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(
        event(
            &mut world,
            SUBDEVICE,
            0x5c00_0091,
            0x78,
            &event_params(client, graphics, 0x24)
        )
        .0,
        status::ILLEGAL_ACTION.0
    );
    let mut wrong = event_params(client, graphics, 0x24);
    put(&mut wrong, 8, 0x80);
    assert_eq!(
        event(&mut world, SUBDEVICE, 0x5c00_0091, 0x05, &wrong).0,
        status::INVALID_CLASS.0
    );
    // hParentClient 0: the object is re-parented under the client itself.
    let (result, _, reply) = event(
        &mut world,
        SUBDEVICE,
        0x5c00_0092,
        0x79,
        &event_params(0, graphics, 0x24),
    );
    assert_eq!((result, word(&reply, 4)), (0, SUBDEVICE));
    assert_eq!(
        world
            .node
            .server
            .object(client, 0x5c00_0092)
            .unwrap()
            .parent,
        client
    );
    let count = world.node.classes.events.event_count();
    assert_eq!(count, 1 + 6 + 4 + 1 + 1);
    // Events go with their own free and with the object they hang under.
    assert_eq!(world.free(0x5c00_0070), 0);
    assert_eq!(world.node.classes.events.event_count(), count - 1);
    assert_eq!(world.free(0x5c00_0050), 0);
    assert_eq!(world.node.classes.events.event_count(), count - 5);
    // Freeing the OS event record leaves registered events alone.
    world.call(
        &who,
        event::ESC_FREE_OS_EVENT,
        false,
        &os_event(client, 0x24),
        &[],
        &mut [],
    );
    assert_eq!(world.node.classes.events.event_count(), count - 5);
    assert_eq!(world.free(client), 0);
    assert_eq!(world.node.classes.events.event_count(), 0);
}

/// The kernel node has no hardware side: after their parameter checks the channel classes
/// answer NOT_SUPPORTED and leave nothing behind.
#[test]
fn without_an_engine_the_classes_are_unavailable() {
    let mut world = World::new();
    world.engine.present = false;
    let before = world.node.server.resource_count();
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 2))
            .0,
        status::INVALID_ARGUMENT.0
    );
    assert_eq!(
        world
            .alloc(DEVICE, TSG, channel::CLASS_GROUP, &group_params(0, 0, 1))
            .0,
        status::NOT_SUPPORTED.0
    );
    // A channel directly under the device: unique id advances, cid is not written on failure.
    let (result, reply) = world.channel(DEVICE, CH0, &ChannelParams::workload(0, 0, 0));
    assert_eq!((result, word(&reply, 0x84)), (status::NOT_SUPPORTED.0, 0));
    assert_eq!(world.node.classes.channels.unique, 1);
    // The classes below a group or a channel find no parent.
    assert_eq!(
        world
            .alloc(TSG, SHARE, channel::CLASS_SHARE, &share_params(SPACE, 1, 0))
            .0,
        status::OBJECT_NOT_FOUND.0
    );
    assert_eq!(
        world
            .alloc(
                DEVICE,
                SHARE,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        status::INVALID_OBJECT_PARENT.0
    );
    for class in [channel::CLASS_COMPUTE, channel::CLASS_COPY] {
        assert_eq!(
            world.alloc(DEVICE, 0x5c00_0050, class, &[0; 8]).0,
            status::INVALID_OBJECT_PARENT.0
        );
    }
    assert!(world.engine.log.is_empty());
    assert_eq!(world.node.server.resource_count(), before);
    assert_eq!(
        world.node.classes.channels.groups.iter().flatten().count(),
        0
    );
    // The plain entry points of the node use no engine at all.
    let mut top = [0u8; 0x30];
    put(&mut top, 0, world.client);
    put(&mut top, 4, DEVICE);
    put(&mut top, 8, TSG);
    put(&mut top, 12, channel::CLASS_GROUP);
    top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    let call = Call {
        caller: world.who,
        escape: escape::RM_ALLOC,
        control_node: true,
    };
    let mut params = group_params(0, 0, 1);
    let mut writes = UserWrites::default();
    assert_eq!(
        world
            .node
            .execute_with(&mut world.os, &call, &mut top, &mut params, &mut writes),
        0
    );
    assert_eq!(word(&top, 40), status::NOT_SUPPORTED.0);
}

#[test]
fn provider_failures_leave_no_object() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    for (name, failure) in [
        ("instance-alloc", status::NO_MEMORY),
        ("write", status::INVALID_STATE),
        ("zero", status::INVALID_STATE),
        ("modify", status::INVALID_STATE),
        ("userd-clear", status::NOT_SUPPORTED),
    ] {
        world.engine.fail = Some((name, failure));
        assert_eq!(
            world
                .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
                .0,
            failure.0,
            "{name}"
        );
        assert!(world
            .node
            .classes
            .channels
            .channel(world.client, CH0)
            .is_none());
        if name != "instance-alloc" {
            assert!(world
                .engine
                .log
                .last()
                .unwrap()
                .starts_with("instance-free"));
        }
    }
    world.engine.fail = Some(("method-buffers-alloc", status::NO_MEMORY));
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0)
            )
            .0,
        status::NO_MEMORY.0
    );
    world.engine.fail = None;
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, 0, SHARE))
            .0,
        0
    );
    // A graphics object the provider refuses.
    world.engine.fail = Some(("gr-alloc", status::NOT_SUPPORTED));
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        status::NOT_SUPPORTED.0
    );
    assert!(world
        .node
        .classes
        .channels
        .object(world.client, 0x5c00_0050)
        .is_none());
}

/// Rules taken from the REA notes (Q3.1, Q3.3, Q4.2, Q4.4).
#[test]
fn rules_of_the_physical_side() {
    let mut world = World::new();
    // A copy group that is scheduled: a channel that joins it is bound, enabled and put
    // on the runlist by its own allocation.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                COPY_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(COPY_TSG, CH0, &ChannelParams::workload(0, 0, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0060, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(COPY_TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    world.engine.take();
    assert_eq!(
        world
            .channel(COPY_TSG, CH1, &ChannelParams::workload(1, 0, 0))
            .0,
        0
    );
    let log = world.engine.take();
    let bind = log
        .iter()
        .position(|line| line.starts_with("bind ch=1"))
        .unwrap();
    assert!(log[bind - 1].starts_with("end ") && log[bind + 1] == "enable ch=1");
    assert_eq!(log[bind + 2], "runlist-begin rl=2");
    assert_eq!(log[bind + 3], "runlist-group 80030001 2 0 0");
    assert_eq!(log.last().unwrap(), "runlist-submit rl=2");
    // Flags bit 6 (physical channel +0x3b0): accepted and skips schedule_joined.
    world.engine.take();
    assert_eq!(
        world
            .channel(
                COPY_TSG,
                CH0 + 2,
                &ChannelParams {
                    flags: 1 << 6,
                    ..ChannelParams::workload(2, 0, 0)
                }
            )
            .0,
        0
    );
    assert!(!world
        .engine
        .take()
        .iter()
        .any(|line| line.starts_with("bind ")));
    // A copy object that goes waits for its channel to idle; the channel free follows.
    world.engine.take();
    assert_eq!(world.free(0x5c00_0060), 0);
    assert_eq!(world.engine.take(), ["idle ch=0"]);
    // A graphics channel that joins a scheduled group: not established, refused, and
    // nothing of it is left.
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0 + 3, &ChannelParams::workload(3, 0, SHARE))
            .0,
        0
    );
    let client = world.client;
    world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0 + 3, true);
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    assert_eq!(
        world
            .channel(TSG, CH0 + 4, &ChannelParams::workload(4, 0, SHARE))
            .0,
        status::NOT_SUPPORTED.0
    );
    assert!(world
        .node
        .classes
        .channels
        .channel(client, CH0 + 4)
        .is_none());
    assert_eq!(world.node.classes.channels.member_count(client, TSG), 1);
    // A context share for a group that already has channels would rewrite their instance
    // blocks: not implemented, and its subcontext id is not consumed.
    assert_eq!(
        world
            .alloc(
                TSG,
                0x5c00_0012,
                channel::CLASS_SHARE,
                &share_params(SPACE, 1, 0)
            )
            .0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .subcontexts,
        1 << 0x3f
    );
    // No group id left: 0x4f.
    world.engine.kernel.channels = 2;
    assert_eq!(
        world
            .alloc(
                DEVICE,
                0x5c00_0041,
                channel::CLASS_GROUP,
                &group_params(0, 0, 1)
            )
            .0,
        status::NO_FREE_FIFOS.0
    );
}

/// The sequence of the guest test (`tests/vm/rmapi_user_test.c`, slice 6 block): what the
/// kernel node answers without an engine side, statuses in the same order.
#[test]
fn kernel_node_exposure_sequence() {
    let mut world = World::new();
    world.engine.present = false;
    let client = world.client;
    let who = world.who;
    let mut tsg = group_params(0, 0, 1);
    let group = |world: &mut World, parent: u32, params: &[u8]| {
        world
            .alloc(parent, 0x5c00_0030, channel::CLASS_GROUP, params)
            .0
    };
    assert_eq!(group(&mut world, DEVICE, &tsg), 0x56);
    put(&mut tsg, 12, 2);
    assert_eq!(group(&mut world, DEVICE, &tsg), 0x1f);
    put(&mut tsg, 12, 1);
    put(&mut tsg, 8, SUBDEVICE);
    assert_eq!(group(&mut world, DEVICE, &tsg), 0x33);
    put(&mut tsg, 8, 0);
    assert_eq!(group(&mut world, SUBDEVICE, &tsg), 0x36);
    assert_eq!(group(&mut world, DEVICE, &[]), 0x1f);
    assert_eq!(
        world
            .alloc(
                DEVICE,
                0x5c00_0031,
                channel::CLASS_SHARE,
                &share_params(0, 1, 0)
            )
            .0,
        0x36
    );
    let mut chan = vec![0u8; channel::CHANNEL_PARAMS];
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x56, 0));
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x56, 0));
    put(&mut chan, 0x14, 1);
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x56, 0));
    put(&mut chan, 0x14, 0);
    put(&mut chan, 0x18, 1);
    put(&mut chan, 0x1c, 1);
    let (result, reply) = world.alloc(DEVICE, 0x5c00_0032, channel::CLASS_CHANNEL, &chan);
    assert_eq!((result, word(&reply, 0x84)), (0x1f, 0));
    for class in [channel::CLASS_COMPUTE, channel::CLASS_COPY] {
        assert_eq!(world.alloc(DEVICE, 0x5c00_0033, class, &[0; 16]).0, 0x36);
    }
    let mut listing = vec![0u8; 24];
    assert_eq!(
        world.control(DEVICE, channel::CMD_CHANNEL_LIST, &listing).0,
        0x1f
    );
    put(&mut listing, 0, 1);
    assert_eq!(
        world.control(DEVICE, channel::CMD_CHANNEL_LIST, &listing).0,
        0x56
    );
    let mut query = vec![0u8; 16];
    put(&mut query, 0, 0x1234);
    assert_eq!(
        world
            .control(SUBDEVICE, channel::CMD_CTX_BUFFER_SIZE, &query)
            .0,
        0x57
    );
    assert_eq!(
        world.control(DEVICE, channel::CMD_SCHEDULE, &[0; 3]).0,
        0x56
    );
    // Events through a device file. The file that issues the OS event escapes is the
    // device file itself; the class requests arrive with the control file as owner.
    let device_file = Caller {
        owner: 0x7000,
        ..who
    };
    let fd = 5;
    let os = |world: &mut World, number: u32, top: &[u8]| {
        let (result, top, _) = world.call(&device_file, number, false, top, &[], &mut []);
        (result, if top.len() == 16 { word(&top, 12) } else { 0 })
    };
    let record = os_event(client, fd);
    assert_eq!(os(&mut world, event::ESC_ALLOC_OS_EVENT, &record), (0, 0));
    assert_eq!(
        os(&mut world, event::ESC_ALLOC_OS_EVENT, &record),
        (0, 0x1a)
    );
    assert_eq!(
        os(&mut world, event::ESC_ALLOC_OS_EVENT, &record[..12]).0,
        -22
    );
    let make = |world: &mut World,
                control_node: bool,
                parent: u32,
                handle: u32,
                class: u32,
                params: &[u8]| {
        let mut top = [0u8; 0x30];
        put(&mut top, 0, client);
        put(&mut top, 4, parent);
        put(&mut top, 8, handle);
        put(&mut top, 12, class);
        top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let (result, top, params) =
            world.call(&who, escape::RM_ALLOC, control_node, &top, params, &mut []);
        assert_eq!(result, 0);
        (
            word(&top, 40),
            word(&params, 4),
            u64::from_le_bytes(params[16..24].try_into().unwrap()),
        )
    };
    let hev = 0x5c00_0040;
    let (result, source, data) = make(
        &mut world,
        false,
        SUBDEVICE,
        hev,
        0x79,
        &event_params(client, 0x3800_000c, fd),
    );
    assert!(result == 0 && source == SUBDEVICE && data != 0 && data != u64::from(fd));
    assert_eq!(
        make(
            &mut world,
            false,
            SUBDEVICE,
            hev + 1,
            0x79,
            &event_params(client, 0x3800_000c, 9999)
        ),
        (0x57, SUBDEVICE, 9999)
    );
    assert_eq!(
        make(
            &mut world,
            false,
            SUBDEVICE,
            hev + 1,
            0x79,
            &event_params(client, 0x3800_0001, fd)
        )
        .0,
        0x56
    );
    let (result, source, _) = make(
        &mut world,
        false,
        DEVICE,
        hev + 1,
        0x79,
        &event_params(client, 0x3000_000c, fd),
    );
    assert_eq!((result, source), (0x31, DEVICE));
    let (result, _, data) = make(
        &mut world,
        true,
        SUBDEVICE,
        hev + 1,
        0x05,
        &event_params(client, 0x3800_0019, fd),
    );
    assert!(result == 0 && data != u64::from(fd));
    assert_eq!(os(&mut world, event::ESC_FREE_OS_EVENT, &record), (0, 0));
    assert_eq!(os(&mut world, event::ESC_FREE_OS_EVENT, &record), (0, 0x28));
    assert_eq!(
        make(
            &mut world,
            false,
            SUBDEVICE,
            hev + 2,
            0x79,
            &event_params(client, 0x3800_000c, fd)
        )
        .0,
        0x57
    );
    assert_eq!(world.free(hev), 0);
    assert_eq!(
        os(&mut world, event::ESC_ALLOC_OS_EVENT, &os_event(client, 77)),
        (0, 0)
    );
    // The device file closes with a record left; then the GPU goes with an event left.
    world.node.close_with(&mut world.os, 0x7000);
    assert_eq!(world.node.classes.events.os_event_count(), 0);
    assert_eq!(world.node.classes.events.event_count(), 1);
    world.node.gpu_release_with(&mut world.os, 0);
    assert_eq!(world.node.classes.events.event_count(), 0);
    assert!(world.engine.log.is_empty());
}

#[test]
fn gpu_release_full_stops_and_unbinds_scheduled_channel() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    world.engine.log.clear();

    let freed = world
        .node
        .gpu_release_full(&mut world.os, &mut world.engine, 0);
    assert!(freed > 0);
    assert!(
        world.engine.log.iter().any(|e| e.contains("disable ch=0")),
        "gpu_release_full must disable scheduled channel hardware on last device-node close: {:?}",
        world.engine.log
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.contains("preempt group=0")),
        "gpu_release_full must preempt scheduled group on last device-node close: {:?}",
        world.engine.log
    );
    assert!(
        world.engine.log.iter().any(|e| e.contains("unbind ch=0")),
        "gpu_release_full must unbind scheduled channel hardware on last device-node close: {:?}",
        world.engine.log
    );
}

/// Generated handles for tests that drive the channel table without a resource server.
fn generated(_: u32, _: u32) -> Option<u32> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0xcaf0_0000);
    Some(NEXT.fetch_add(1, Ordering::Relaxed))
}

struct NoServices;
impl RamfcServices for NoServices {
    fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
    fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
    fn flush_system_memory(&mut self, _: &[u8]) -> Result<NvStatus, NvStatus> {
        Ok(status::OK)
    }
}

/// Applying the RAMFC write list to zeroed memory gives the image of the verified
/// encoder, for every combination of the optional inputs.
#[test]
fn ramfc_write_list_reproduces_the_encoder() {
    for (flag_3f9, mode, buffer, veid) in [
        (false, None, None, 0u8),
        (true, Some(2), Some(0x2_0490_0000u64), 0x3f),
        (true, Some(1), Some(0x204_1000), 1),
        (false, Some(2), None, 7),
    ] {
        let parameters = RamfcParameters {
            gpfifo_va: 0x2_0040_3000,
            gpfifo_entries: 0x400,
            channel_id: 0x2f,
            veid,
            device_mask: 0,
            default_device: 0,
            acquire_timeout_ms: 0,
            acquire_timeout_enabled: false,
            privileged: false,
            flag_3f9,
            engine_mode_84c: mode,
            method_buffer: buffer,
        };
        let mut expected = [0u8; image::RAMFC_IMAGE_BYTES];
        fifo::initialize_ramfc(&mut expected, parameters, &mut NoServices).unwrap();
        let mut built = [0u8; image::RAMFC_IMAGE_BYTES];
        let mut order = Vec::new();
        let result = image::ramfc_words(&expected, &parameters, &mut |op| {
            match op {
                image::Op::Write(words) => {
                    for (offset, value) in words {
                        order.push(*offset);
                        built[*offset as usize..*offset as usize + 4]
                            .copy_from_slice(&value.to_le_bytes());
                    }
                }
                image::Op::Write64 { .. } | image::Op::Flush => unreachable!(),
                image::Op::Modify { offset, clear, set } => {
                    order.push(offset);
                    let at = offset as usize;
                    let old = word(&built, at);
                    put(&mut built, at, old & !clear | set);
                }
            }
            status::OK
        });
        assert_eq!(result, status::OK);
        assert_eq!(built[..], expected[..]);
        // The slot order of `_nv028300rm`.
        let mut slots = vec![
            0x48, 0x4c, 0x00, 0x14, 0x10, 0x84, 0x94, 0x30, 0xf8, 0xe8, 0xe4, 0xfc, 0x218, 0xf4,
        ];
        if buffer.is_some() {
            slots.extend([0x220, 0x224]);
        }
        slots.extend([0xf4, 0xf4, 0xac]);
        assert_eq!(order, slots);
    }
}

#[test]
fn runlist_words_match_the_fifo_encoder() {
    let instance = Instance {
        address: 0x7_fdb9_6000,
        aperture: Aperture::Video,
    };
    let whole = fifo::single_channel_runlist(RunlistChannel {
        tsg: 5,
        channel: 1,
        runqueue: 1,
        instance_address: instance.address,
        instance_aperture: instance.aperture,
        userd_address: 0x7_eee3_0000,
        userd_aperture: Aperture::Video,
        timeslice_scale: 3,
        timeslice_timeout: 0x80,
    })
    .unwrap();
    assert_eq!(image::runlist_header(0x80, 3, 1, 5), whole[..4]);
    assert_eq!(
        image::runlist_entry(0x7_eee3_0000, instance, 1, 1).unwrap(),
        whole[4..]
    );
    assert_eq!(image::runlist_header(0x80, 3, 1, 0)[0], 0x8003_0001);
    // An instance block that is not page-aligned has no entry.
    assert!(image::runlist_entry(
        0x7_eee3_0000,
        Instance {
            address: 0x123,
            aperture: Aperture::Video
        },
        1,
        0
    )
    .is_none());
}

#[test]
fn context_buffer_total_rule() {
    let buffer = |size, alignment| ContextBuffer { size, alignment };
    assert_eq!(image::context_buffer_total(&[]), 0);
    // The workload's reply 0xea7000 from one buffer list that sums to it.
    assert_eq!(
        image::context_buffer_total(&[buffer(0xea_5800, 0x1000)]),
        0xea_7000
    );
    // One extra alignment at every change, none for a repeat.
    assert_eq!(
        image::context_buffer_total(&[
            buffer(0x1000, 0x1000),
            buffer(0x1001, 0x1000),
            buffer(0x10, 0x2_0000),
            buffer(0x10, 0x1000)
        ]),
        0x1000 + 0x1000 + 0x2000 + 0x2_0000 + 0x2_0000 + 0x1000 + 0x1000
    );
}

#[test]
fn nonstall_indexes() {
    for index in [12, 23, 25, 30, 32, 35, 146, 153, 166, 175, 180, 183] {
        assert!(event::nonstall_engine_exists(index), "{index}");
    }
    for index in [
        0, 1, 11, 33, 34, 36, 37, 41, 114, 134, 145, 154, 165, 176, 0xffff,
    ] {
        assert!(!event::nonstall_engine_exists(index), "{index}");
    }
}

#[test]
fn pascal_channel_reports_framebuffer_userd_address_space() {
    let mut world = World::bare();
    let mut facts = GpuFacts::new(0x1300_00a1, 0x15f8_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    world.node.gpus.set_facts(GPU, facts).unwrap();
    let client = world.client;
    world.populate(client);
    world.compute_group(TSG, SHARE);
    let mut params = ChannelParams::workload(0, NOTIFIER, SHARE);
    params.userd = 0;
    params.userd_offset = 0;
    assert_eq!(
        world
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_PASCAL, &params.bytes())
            .0,
        0
    );
    let mut info = [0u8; 12];
    put(&mut info, 0, CH0);
    let (result, reply) = world.control(client, memory::CMD_ADDR_SPACE_TYPE, &info);
    assert_eq!((result, word(&reply, 8)), (0, memory::ADDR_SPACE_FBMEM));
    world
        .node
        .gpus
        .set_facts(GPU, v100().facts.unwrap())
        .unwrap();
    assert_eq!(
        world.control(client, memory::CMD_ADDR_SPACE_TYPE, &info).0,
        status::NOT_SUPPORTED.0
    );
}

#[test]
fn pascal_group_refuses_the_sixty_fourth_channel_before_touching_the_engine() {
    let mut world = World::bare();
    let mut facts = GpuFacts::new(0x1300_00a1, 0x15f8_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    world.node.gpus.set_facts(GPU, facts).unwrap();
    world.populate(world.client);
    world.compute_group(TSG, SHARE);
    let mut params = ChannelParams::workload(0, NOTIFIER, SHARE);
    params.userd = 0;
    params.userd_offset = 0;
    let params = params.bytes();
    for index in 0..63 {
        assert_eq!(
            world
                .alloc(TSG, CH0 + index, channel::CLASS_CHANNEL_PASCAL, &params)
                .0,
            0
        );
    }
    world.engine.take();
    assert_eq!(
        world
            .alloc(TSG, CH0 + 63, channel::CLASS_CHANNEL_PASCAL, &params)
            .0,
        status::INSUFFICIENT_RESOURCES.0
    );
    assert!(world.engine.take().is_empty());
    assert_eq!(world.free(CH0), 0);
    assert_eq!(
        world
            .alloc(TSG, CH0 + 63, channel::CLASS_CHANNEL_PASCAL, &params)
            .0,
        0
    );
}

#[test]
fn gp100_ce2_allocation_preserves_the_compute_channel_runlist() {
    let mut world = World::bare();
    let mut facts = GpuFacts::new(0x1300_00a1, 0x15f8_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    world.node.gpus.set_facts(GPU, facts).unwrap();
    world.populate(world.client);
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0xb)
            )
            .0,
        0
    );
    let mut params = ChannelParams::workload(0, 0, 0);
    params.userd = 0;
    params.userd_offset = 0;
    assert_eq!(
        world
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_PASCAL, &params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, CH0 + 1, channel::CLASS_COMPUTE_PASCAL_A, &[])
            .0,
        0
    );

    let mut ce_params = [0; 8];
    put(&mut ce_params, 4, 2);
    world.engine.ce2_runlist = Some(6);
    assert_eq!(
        world
            .alloc(CH0, CH0 + 2, channel::CLASS_COPY_PASCAL_A, &ce_params)
            .0,
        status::INVALID_STATE.0
    );

    world.engine.ce2_runlist = Some(0);
    assert_eq!(
        world
            .alloc(CH0, CH0 + 2, channel::CLASS_COPY_PASCAL_A, &ce_params)
            .0,
        0
    );
    let channel = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap();
    assert!(channel.runlist_set);
    assert_eq!(channel.runlist, 0);
}

#[test]
fn pascal_userd_map_requires_owned_backing_and_revokes_the_mapping_cookie() {
    for boot0 in [0x1300_00a1, 0x1340_00a1] {
        let mut world = World::bare();
        let mut facts = GpuFacts::new(boot0, 0x15f8_10de, 0x0000_10de, 0xa1);
        facts.video = v100().facts.unwrap().video;
        world.node.gpus.set_facts(GPU, facts).unwrap();
        let client = world.client;
        let who = world.who;
        world.populate(client);
        world.compute_group(TSG, SHARE);
        let mut params = ChannelParams::workload(0, NOTIFIER, SHARE);
        params.userd = 0;
        params.userd_offset = 0;
        let allocate = |world: &mut World| {
            world
                .alloc(TSG, CH0, channel::CLASS_CHANNEL_PASCAL, &params.bytes())
                .0
        };

        let mut map = [0u8; 0x38];
        put(&mut map, 0, client);
        put(&mut map, 4, DEVICE);
        put(&mut map, 8, CH0);
        put(&mut map, 24, 0x200);
        put(&mut map, 48, 17);
        let map_userd = |world: &mut World, map: &[u8]| {
            let (rc, reply, _) = world.call(&who, escape::RM_MAP_MEMORY, true, map, &[], &mut []);
            assert_eq!(rc, 0);
            word(&reply, 40)
        };

        world.engine.unavailable_userd_block = Some(0);
        assert_eq!(allocate(&mut world), 0);
        assert_eq!(map_userd(&mut world, &map), status::NOT_SUPPORTED.0);
        assert!(world.os.userd_calls.is_empty());
        assert_eq!(world.free(CH0), 0);

        world.engine.pascal_pool = Some(0x3_fce0_0000);
        assert_eq!(allocate(&mut world), 0);
        let channel = world.node.classes.channels.channel(client, CH0).unwrap();
        assert_eq!(channel.id, channel::CHID_BLOCK);
        assert_eq!(channel.userd, 0x3_fce0_1000);
        assert!(world
            .engine
            .log
            .iter()
            .any(|entry| entry == "userd-scrub 3fce01000"));
        put(&mut map, 16, 1);
        assert_ne!(map_userd(&mut world, &map), 0);
        assert!(world.os.userd_calls.is_empty());
        put(&mut map, 16, 0);
        let mut foreign = who;
        foreign.owner += 1;
        let (rc, reply, _) = world.call(&foreign, escape::RM_MAP_MEMORY, true, &map, &[], &mut []);
        assert_eq!((rc, word(&reply, 40)), (0, status::INVALID_CLIENT.0));
        assert!(world.os.userd_calls.is_empty());
        assert_eq!(map_userd(&mut world, &map), 0);
        assert_eq!(
            world.os.userd_calls,
            [format!("map {GPU:x} 3fce01000 200 17 1000 1")]
        );

        let mut unmap = [0u8; 0x20];
        put(&mut unmap, 0, client);
        put(&mut unmap, 4, DEVICE);
        put(&mut unmap, 8, CH0);
        put(&mut unmap, 16, 0xbe20_0000);
        let (rc, reply, _) = world.call(&who, escape::RM_UNMAP_MEMORY, true, &unmap, &[], &mut []);
        assert_eq!((rc, word(&reply, 24)), (0, 0));
        assert_eq!(world.os.userd_calls.last().unwrap(), "revoke 1");

        // Eight distinct channel handles on a single page and GPU fd. The OS
        // returns one page cookie with a different address for each slot.
        for slot in 0..channel::CHID_BLOCK {
            let handle = CH0 + slot;
            if slot != 0 {
                assert_eq!(
                    world
                        .alloc(TSG, handle, channel::CLASS_CHANNEL_PASCAL, &params.bytes())
                        .0,
                    0
                );
            }
            put(&mut map, 8, handle);
            assert_eq!(map_userd(&mut world, &map), 0);
        }
        let release_start = world.os.userd_calls.len();
        // One explicit unmap, including the slot's nonzero page displacement.
        put(&mut unmap, 8, CH0 + 1);
        put(&mut unmap, 16, 0xbe20_0200);
        let (rc, reply, _) = world.call(&who, escape::RM_UNMAP_MEMORY, true, &unmap, &[], &mut []);
        assert_eq!((rc, word(&reply, 24)), (0, 0));
        for slot in 0..channel::CHID_BLOCK {
            assert_eq!(world.free(CH0 + slot), 0);
        }
        assert_eq!(&world.os.userd_calls[release_start..], ["revoke 1"; 8]);
    }
}

#[test]
fn gp102_channel_zero_maps_userd_with_default_flags() {
    let mut world = World::bare();
    let mut facts = GpuFacts::new(0x1320_00a1, 0x1b06_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    world.node.gpus.set_facts(GPU, facts).unwrap();
    let client = world.client;
    let who = world.who;
    world.populate(client);
    world.compute_group(TSG, SHARE);

    let mut params = ChannelParams::workload(0, NOTIFIER, SHARE);
    params.userd = 0;
    params.userd_offset = 0;
    assert_eq!(
        world
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_PASCAL, &params.bytes())
            .0,
        0
    );
    let ch0 = world.node.classes.channels.channel(client, CH0).unwrap();
    assert_eq!((ch0.id, ch0.userd, ch0.pascal_bar1_userd), (0, 0, false));

    let mut info = [0u8; 12];
    put(&mut info, 0, CH0);
    let (rc, reply) = world.control(client, memory::CMD_ADDR_SPACE_TYPE, &info);
    assert_eq!((rc, word(&reply, 8)), (0, memory::ADDR_SPACE_FBMEM));

    let mut map = [0u8; 0x38];
    put(&mut map, 0, client);
    put(&mut map, 4, DEVICE);
    put(&mut map, 8, CH0);
    put(&mut map, 24, fifo::USERD_BYTES as u32);
    put(&mut map, 48, 17);
    let (rc, reply, _) = world.call(&who, escape::RM_MAP_MEMORY, true, &map, &[], &mut []);
    assert_eq!(
        (rc, word(&reply, 40), word(&reply, 44)),
        (0, 0, 0x0300_0000)
    );
    let mapped = u64::from_le_bytes(reply[32..40].try_into().unwrap());
    assert_eq!(mapped, 0xd000_0000);

    let mut oversize = map;
    put(&mut oversize, 24, fifo::USERD_BYTES as u32 + 1);
    let (rc, reply, _) = world.call(&who, escape::RM_MAP_MEMORY, true, &oversize, &[], &mut []);
    assert_eq!((rc, word(&reply, 40)), (0, status::INVALID_LIMIT.0));

    let mut update = [0u8; 0x28];
    put(&mut update, 0, client);
    put(&mut update, 4, DEVICE);
    put(&mut update, 8, CH0);
    update[16..24].copy_from_slice(&mapped.to_le_bytes());
    let moved = 0x7f00_0000_1000u64;
    update[24..32].copy_from_slice(&moved.to_le_bytes());
    let (rc, reply, _) = world.call(
        &who,
        escape::RM_UPDATE_DEVICE_MAPPING_INFO,
        true,
        &update,
        &[],
        &mut [],
    );
    assert_eq!((rc, word(&reply, 32)), (0, 0));

    let mut unmap = [0u8; 0x20];
    put(&mut unmap, 0, client);
    put(&mut unmap, 4, DEVICE);
    put(&mut unmap, 8, CH0);
    unmap[16..24].copy_from_slice(&moved.to_le_bytes());
    let (rc, reply, _) = world.call(&who, escape::RM_UNMAP_MEMORY, true, &unmap, &[], &mut []);
    assert_eq!((rc, word(&reply, 24)), (0, 0));

    let mut fifo_map = [0u8; 0x38];
    put(&mut fifo_map, 0, client);
    put(&mut fifo_map, 4, DEVICE);
    put(&mut fifo_map, 8, CH0);
    put(&mut fifo_map, 44, 1 << 17);
    put(&mut fifo_map, 48, 17);
    let (rc, reply, _) = world.call(&who, escape::RM_MAP_MEMORY, true, &fifo_map, &[], &mut []);
    assert_eq!(
        (rc, word(&reply, 40), word(&reply, 44)),
        (0, 0, 0x0302_0000)
    );
    let fifo_mapped = u64::from_le_bytes(reply[32..40].try_into().unwrap());
    assert_eq!(fifo_mapped, 0xd000_0000);

    unmap[16..24].copy_from_slice(&fifo_mapped.to_le_bytes());
    let (rc, reply, _) = world.call(&who, escape::RM_UNMAP_MEMORY, true, &unmap, &[], &mut []);
    assert_eq!((rc, word(&reply, 24)), (0, 0));
}

#[test]
fn gp102_allocates_pascal_dma_copy_a_under_grouped_and_direct_channels() {
    use crate::rmapi::providers::class_db::DisplayFuse;
    use crate::rmapi::providers::kernel_ce::CeMapping;

    let mut world = World::bare();
    let mut facts = GpuFacts::new(0x1320_00a1, 0x1b06_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    facts.swept = true;
    facts.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 0 });
    facts.ce = gpu::CeState::Loaded(CeMapping::default_for_arch([0x130, 2, 0xa1]).unwrap());
    world.node.gpus.set_facts(GPU, facts).unwrap();
    let client = world.client;
    world.populate(client);

    let (rc, reply) = world.control(DEVICE, gpu::CMD_CLASS_LIST, &[0u8; 804]);
    assert_eq!(rc, 0);
    let count = word(&reply, 0) as usize;
    let classes: Vec<u32> = (0..count).map(|i| word(&reply, 4 + i * 4)).collect();
    assert_eq!(classes.iter().filter(|&&c| c == 0xc0b5).count(), 1);
    assert_eq!(classes.iter().filter(|&&c| c == 0xc1b5).count(), 1);

    // Grouped 0xc06f channel under 0xa06c: 0xc1c0 compute + 0xc0b5 GRCE0 (#369, #424).
    world.compute_group(TSG, SHARE);
    let mut params = ChannelParams::workload(0, NOTIFIER, SHARE);
    params.userd = 0;
    params.userd_offset = 0;
    assert_eq!(
        world
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_PASCAL, &params.bytes())
            .0,
        0
    );
    let compute_obj = 0x5c00_0018;
    let copy_obj = 0x5c00_0019;
    assert_eq!(
        world
            .alloc(CH0, compute_obj, channel::CLASS_COMPUTE_PASCAL_B, &[0; 16])
            .0,
        0
    );
    let mut query = vec![0u8; 16];
    put(&mut query, 0, compute_obj);
    let (rc, reply) = world.control(CH0, channel::CMD_CLASS_ENGINE_ID, &query);
    assert_eq!(
        (rc, word(&reply, 4), word(&reply, 8), word(&reply, 12)),
        (0, 0xc1c0, 0xc1c0, 1)
    );
    assert_eq!(
        world
            .alloc(
                CH0,
                copy_obj,
                channel::CLASS_COPY_PASCAL_A,
                &copy_params(0, 0)
            )
            .0,
        0
    );
    put(&mut query, 0, copy_obj);
    let (rc, reply) = world.control(CH0, channel::CMD_CLASS_ENGINE_ID, &query);
    assert_eq!(
        (rc, word(&reply, 4), word(&reply, 8), word(&reply, 12)),
        (0, 0xc0b5, 0xc0b5, 9)
    );

    // Direct 0xc06f channel under DEVICE: 0xc0b5 on async CE2 (runlist 5 on GP102) (#424).
    let direct_ch = CH0 + 1;
    let direct_copy = 0x5c00_0030;
    let stubbed_copy = 0x5c00_0031;
    world.engine.ce2_runlist = Some(5);
    let mut direct_params = ChannelParams::workload(1, NOTIFIER, 0);
    direct_params.space = SPACE;
    direct_params.userd = 0;
    direct_params.userd_offset = 0;
    assert_eq!(
        world
            .alloc(
                DEVICE,
                direct_ch,
                channel::CLASS_CHANNEL_PASCAL,
                &direct_params.bytes()
            )
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(
                direct_ch,
                direct_copy,
                channel::CLASS_COPY_PASCAL_A,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    let ch = world
        .node
        .classes
        .channels
        .channel(client, direct_ch)
        .unwrap();
    assert!(ch.runlist_set);
    assert_eq!(ch.runlist, 5);
    put(&mut query, 0, direct_copy);
    let (rc, reply) = world.control(direct_ch, channel::CMD_CLASS_ENGINE_ID, &query);
    assert_eq!(
        (rc, word(&reply, 4), word(&reply, 8), word(&reply, 12)),
        (0, 0xc0b5, 0xc0b5, 11)
    );

    // Stubbed CE4 must still be rejected with NV_ERR_INVALID_CLASS (0x22).
    assert_eq!(
        world
            .alloc(
                direct_ch,
                stubbed_copy,
                channel::CLASS_COPY_PASCAL_A,
                &copy_params(0, 4)
            )
            .0,
        status::INVALID_CLASS.0
    );
}

#[test]
fn register_windows_usermode_and_subdevice_master() {
    let mut world = World::new();
    let client = world.client;
    let usermode = 0x5c00_0080;
    let master = 0x5c00_0081;
    // 0xc361 VOLTA_USERMODE_A and 0x90e6 GF100_SUBDEVICE_MASTER under subdevice.
    assert_eq!(
        world
            .alloc(SUBDEVICE, usermode, memory::CLASS_USERMODE, &[])
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(SUBDEVICE, master, memory::CLASS_SUBDEVICE_MASTER, &[])
            .0,
        0
    );
    // 0xd01 reports ADDR_SPACE_REGMEM (3) for both.
    for handle in [usermode, master] {
        let mut params = [0u8; 12];
        put(&mut params, 0, handle);
        let (result, reply) = world.control(client, memory::CMD_ADDR_SPACE_TYPE, &params);
        assert_eq!((result, word(&reply, 8)), (0, memory::ADDR_SPACE_REGMEM));
    }
    // 0x90e60101 returns NV_PMC_INTR_0 (0x100), ECC mask (0x0200_3000), NVLINK mask (0x0040_0000).
    let (result, reply) = world.control(master, memory::CMD_MASTER_ERROR_INTR, &[0u8; 16]);
    assert_eq!(
        (
            result,
            word(&reply, 0),
            word(&reply, 4),
            word(&reply, 8),
            word(&reply, 12)
        ),
        (0, 0x100, 0x0200_3000, 0x0200_3000, 0x0040_0000)
    );
    // RM_MAP_MEMORY and RM_UNMAP_MEMORY for 0xc361 (BAR0+0x810000, 64 KiB) and 0x90e6 (BAR0+0, 4 KiB).
    for (handle, len, expected_addr) in [
        (usermode, 0x1_0000u64, 0xec81_0000u64),
        (master, 0x1000u64, 0xec00_0000u64),
    ] {
        let mut map = [0u8; 0x38];
        put(&mut map, 0, client);
        put(&mut map, 4, SUBDEVICE);
        put(&mut map, 8, handle);
        map[24..32].copy_from_slice(&len.to_le_bytes());
        put(&mut map, 48, 5);
        let (rc, out, _) = world.call(
            &world.who.clone(),
            escape::RM_MAP_MEMORY,
            true,
            &map,
            &[],
            &mut [],
        );
        assert_eq!(rc, 0);
        assert_eq!(word(&out, 40), 0);
        assert_eq!(
            u64::from_le_bytes(out[32..40].try_into().unwrap()),
            expected_addr
        );
        assert_eq!((word(&out, 44) >> 23) & 7, 6);
        let mut unmap = [0u8; 0x20];
        put(&mut unmap, 0, client);
        put(&mut unmap, 4, SUBDEVICE);
        put(&mut unmap, 8, handle);
        unmap[16..24].copy_from_slice(&expected_addr.to_le_bytes());
        let (rc, out, _) = world.call(
            &world.who.clone(),
            escape::RM_UNMAP_MEMORY,
            true,
            &unmap,
            &[],
            &mut [],
        );
        assert_eq!((rc, word(&out, 24)), (0, 0));
    }
}

/// `NV_HOPPER_USERMODE_A_PARAMS.bBar1Mapping`: the doorbell is mapped from BAR1 where there is one, else from BAR0.
#[test]
fn usermode_doorbell_in_bar1() {
    for (bar1_mapping, bar1_doorbell, expected) in [
        (1u8, Some(0xd000_0000u64), 0xd000_0000u64),
        (0, Some(0xd000_0000), 0xec81_0000),
        (1, None, 0xec81_0000),
    ] {
        let mut world = World::new();
        world.os.bar1_doorbell = bar1_doorbell;
        let usermode = 0x5c00_0080;
        assert_eq!(
            world
                .alloc(SUBDEVICE, usermode, 0xc761, &[bar1_mapping, 0])
                .0,
            0
        );
        let mut map = [0u8; 0x38];
        put(&mut map, 0, world.client);
        put(&mut map, 4, SUBDEVICE);
        put(&mut map, 8, usermode);
        map[24..32].copy_from_slice(&0x1_0000u64.to_le_bytes());
        put(&mut map, 48, 5);
        let (rc, out, _) = world.call(
            &world.who.clone(),
            escape::RM_MAP_MEMORY,
            true,
            &map,
            &[],
            &mut [],
        );
        assert_eq!((rc, word(&out, 40)), (0, 0));
        assert_eq!(
            u64::from_le_bytes(out[32..40].try_into().unwrap()),
            expected
        );
        // a register mapping either way: uncached
        assert_eq!((word(&out, 44) >> 23) & 7, 6);
    }
}

/// When CE scrubbing times out during `NV01_MEMORY_LOCAL_USER` (`0x40`) allocation,
/// rebuilding the shared CE3 runlist through `RunlistOwner` preserves already-scheduled RM
/// CE3 channels (keeping `on_runlist` / `group.in_use` consistent), and `video_memory`
/// fails closed without registering the memory object.
#[test]
fn scrub_teardown_preserves_scheduled_rm_ce3_channel_and_fails_closed() {
    let mut world = World::new();
    let client = world.client;
    // Engine 12 = CE3 -> runlist 3 in `test_runlist`.
    let ce3_rl = test_runlist(12).unwrap();
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 12)
            )
            .0,
        0
    );
    assert_eq!(
        world.channel(TSG, CH0, &ChannelParams::workload(0, 0, 0)).0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0060, channel::CLASS_COPY, &copy_params(1, 0xc))
            .0,
        0
    );
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    let sched_log = world.engine.take();
    let expected_group = sched_log
        .iter()
        .find(|line| line.starts_with("runlist-group "))
        .cloned()
        .expect("scheduled CE3 group entry");
    let expected_channel = sched_log
        .iter()
        .find(|line| line.starts_with("runlist-channel "))
        .cloned()
        .expect("scheduled CE3 channel entry");

    // Simulate a CE scrub timeout that rebuilds the shared CE3 runlist through RunlistOwner.
    world.engine.scrub_rebuild_runlist = Some(ce3_rl);
    world.engine.fail = Some(("scrub", NvStatus(0x65)));
    let mut video = hex("6303d0c10000000001c101000000000000000000000000000000001800000000000000000000000000000000000000000000000000000000000000000000000000002000000000000000200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
    put(&mut video, 0, client);
    let scrub_handle = 0x5555_0040;
    assert_eq!(
        world
            .alloc_in(client, DEVICE, scrub_handle, memory::CLASS_VIDEO, &video)
            .0,
        0x65
    );
    // The failed allocation must not have registered a memory object.
    assert!(world
        .node
        .classes
        .memory
        .find(client, scrub_handle)
        .is_none());
    // The rebuilt runlist must still include the scheduled RM CE3 group & channel.
    let rebuild_log = world.engine.take();
    assert_eq!(
        rebuild_log[1..],
        [
            format!("runlist-begin rl={ce3_rl:x}"),
            expected_group,
            expected_channel,
            format!("runlist-submit rl={ce3_rl:x}"),
        ]
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG)
            .unwrap()
            .in_use
    );
}

fn gv11b() -> Gpu {
    let mut facts = GpuFacts::new(0x15b0_00a2, 0x15b0_10de, 0x15b0_10de, 0xa2);
    facts.video = Some(VideoRegion {
        base: 0,
        last: 0x7_ffff_ffff,
    });
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: 0xb3,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x15b0,
            },
            gpu_id: GPU,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0,
            fb_size: 0x8_0000_0000,
            minor_number: 0,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(facts),
        opens: 0,
    }
}

#[test]
fn gv11b_channel_and_engine_lifecycle_succeeds() {
    let mut node = Box::new(Node::new());
    node.gpus.add(gv11b()).unwrap();
    node.gpu_open(0).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.populate(client);
    world.engine.kernel.channel_blocks = 0b11;

    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG, CH1, &ChannelParams::workload(1, 0, SHARE))
            .0,
        0
    );

    let compute_obj = 0x5c00_0050;
    let copy_obj = 0x5c00_0051;
    let usermode_obj = 0x5c00_0080;
    assert_eq!(
        world
            .alloc(CH0, compute_obj, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH1, copy_obj, channel::CLASS_COPY, &copy_params(0, 1))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(SUBDEVICE, usermode_obj, memory::CLASS_USERMODE, &[])
            .0,
        0
    );

    let mut q_comp = vec![0u8; 16];
    put(&mut q_comp, 0, compute_obj);
    let (rc, reply) = world.control(CH0, channel::CMD_CLASS_ENGINE_ID, &q_comp);
    assert_eq!(
        (rc, word(&reply, 4), word(&reply, 8), word(&reply, 12)),
        (0, 0xc3c0, 0xc3c0, 1)
    );

    let mut q_copy = vec![0u8; 16];
    put(&mut q_copy, 0, copy_obj);
    let (rc, reply) = world.control(CH1, channel::CMD_CLASS_ENGINE_ID, &q_copy);
    assert_eq!(
        (rc, word(&reply, 4), word(&reply, 8), word(&reply, 12)),
        (0, 0xc3b5, 0xc3b5, 0xa)
    );

    let (rc, tok0) = world.control(CH0, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((rc, word(&tok0, 0)), (0, 0x10));
    let (rc, tok1) = world.control(CH1, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((rc, word(&tok1, 0)), (0, 0x11));

    assert_eq!(world.free(usermode_obj), 0);
    assert_eq!(world.free(copy_obj), 0);
    assert_eq!(world.free(compute_obj), 0);
    assert_eq!(world.free(CH1), 0);
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.free(TSG), 0);
}

#[test]
fn gv11b_3d_and_twod_gr_classes_share_group_lifecycle() {
    let mut node = Box::new(Node::new());
    node.gpus.add(gv11b()).unwrap();
    node.gpu_open(0).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.populate(client);
    world.engine.kernel.channel_blocks = 0b11;

    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG, CH1, &ChannelParams::workload(1, 0, SHARE))
            .0,
        0
    );

    let obj_3d = 0x5c00_0060;
    let obj_2d = 0x5c00_0061;
    let obj_comp = 0x5c00_0062;
    let obj_bad = 0x5c00_0063;
    assert_eq!(world.alloc(CH0, obj_3d, channel::CLASS_3D_VOLTA, &[]).0, 0);
    assert_eq!(world.alloc(CH0, obj_2d, channel::CLASS_TWOD, &[]).0, 0);
    assert_eq!(
        world
            .alloc(CH1, obj_comp, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    assert_eq!(
        world.alloc(CH0, obj_bad, 0xc097, &[]).0,
        status::NOT_SUPPORTED.0
    );

    let gr_allocs: Vec<bool> = world
        .engine
        .take()
        .into_iter()
        .filter(|s| s.starts_with("gr-alloc "))
        .map(|s| s.ends_with("first=1"))
        .collect();
    assert_eq!(gr_allocs, vec![true, false, false]);

    assert_eq!(world.free(obj_3d), 0);
    assert_eq!(world.free(obj_2d), 0);
    assert_eq!(world.free(obj_comp), 0);
    let gr_frees: Vec<bool> = world
        .engine
        .take()
        .into_iter()
        .filter(|s| s.starts_with("gr-free "))
        .map(|s| s.ends_with("last=1"))
        .collect();
    assert_eq!(gr_frees, vec![false, false, true]);

    assert_eq!(world.free(CH1), 0);
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.free(TSG), 0);
}

#[test]
fn gv11b_sysmem_userd_channel_lifecycle_succeeds() {
    let mut gpu = gv11b();
    gpu.card.fb_size = 0;
    gpu.facts.as_mut().unwrap().video = None;

    let mut node = Box::new(Node::new());
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.engine.kernel.channel_blocks = 0b11;

    let mut device = [0u8; 56];
    put(&mut device, 4, client);
    device[48] = 2;
    assert_eq!(world.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
    assert_eq!(
        world.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
        0
    );
    let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
    assert_eq!(
        world
            .alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .set_page_directory(client, SPACE, Some(DIRECTORY)),
        status::OK
    );
    // GV11B has no dedicated VRAM: USERD and notifier both come from CLASS_SYSTEM.
    assert_eq!(world.notifier(client, USERD, 0x20_0000), 0);
    assert_eq!(world.notifier(client, NOTIFIER, 0x1000), 0);

    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        0
    );
    let compute_obj = 0x5c00_0050;
    let usermode_obj = 0x5c00_0080;
    assert_eq!(
        world
            .alloc(CH0, compute_obj, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(SUBDEVICE, usermode_obj, memory::CLASS_USERMODE, &[])
            .0,
        0
    );
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    let ch = world.node.classes.channels.channel(client, CH0).unwrap();
    let expected_userd = 0x8100_2000u64;
    assert_eq!(ch.userd, expected_userd);
    assert_eq!(ch.userd_aperture, Aperture::SystemCoherent);
    assert_eq!(ch.userd_pages, 1);

    let expected_words = fifo::userd_words(expected_userd, Aperture::SystemCoherent).unwrap();
    assert_eq!(
        world.engine.word(ch.instance.address, 0x08),
        Some(expected_words[0])
    );
    assert_eq!(
        world.engine.word(ch.instance.address, 0x0c),
        Some(expected_words[1])
    );
    assert_eq!(
        world.os.stored.get(&(1, 0x2000)).map(Vec::as_slice),
        Some([0u8; fifo::USERD_BYTES].as_slice()),
        "GV11B sysmem USERD slot must be zeroed via OsMemory kernel mapping"
    );

    let (rc, tok0) = world.control(CH0, channel::CMD_WORK_SUBMIT_TOKEN, &[0; 4]);
    assert_eq!((rc, word(&tok0, 0)), (0, 0x10));

    let log = world.engine.take();
    assert!(
        log.iter().all(|line| !line.starts_with("userd-clear")),
        "GV11B sysmem USERD must not invoke BAR2 userd_clear: {log:?}"
    );
    let rl_line = log
        .iter()
        .find(|line| line.starts_with("runlist-channel "))
        .expect("runlist-channel entry recorded");
    let word0 = u32::from_str_radix(rl_line.split_whitespace().nth(1).unwrap(), 16).unwrap();
    assert_eq!(
        word0 & 0xc0,
        0x80,
        "expected SystemCoherent USERD aperture bits"
    );

    // Direct NV_ESC_RM_MAP_MEMORY on a sysmem USERD channel handle must fail cleanly
    // instead of synthesizing a bogus Backing::Video BAR1 mapping.
    let mut map = [0u8; 0x38];
    put(&mut map, 0, client);
    put(&mut map, 4, SUBDEVICE);
    put(&mut map, 8, CH0);
    map[24..32].copy_from_slice(&(fifo::USERD_BYTES as u64).to_le_bytes());
    let (rc, out, _) = world.call(
        &world.who.clone(),
        escape::RM_MAP_MEMORY,
        true,
        &map,
        &[],
        &mut [],
    );
    assert_eq!(rc, 0);
    assert_eq!(word(&out, 40), status::NOT_SUPPORTED.0);

    assert_eq!(world.free(usermode_obj), 0);
    assert_eq!(world.free(compute_obj), 0);
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.free(TSG), 0);
}

#[test]
fn gv11b_sysmem_userd_resolves_distinct_dma_and_retains_pages_until_channel_free() {
    let mut gpu = gv11b();
    gpu.card.fb_size = 0;
    gpu.facts.as_mut().unwrap().video = None;

    let mut node = Box::new(Node::new());
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.engine.kernel.channel_blocks = 0b11;

    let mut device = [0u8; 56];
    put(&mut device, 4, client);
    device[48] = 2;
    assert_eq!(world.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
    assert_eq!(
        world.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
        0
    );
    let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
    assert_eq!(
        world
            .alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .set_page_directory(client, SPACE, Some(DIRECTORY)),
        status::OK
    );

    const USERD_B: u32 = 0x5c00_0099;
    assert_eq!(world.notifier(client, USERD, 0x4000), 0); // token 1
    assert_eq!(world.notifier(client, USERD_B, 0x4000), 0); // token 2
    assert_eq!(world.notifier(client, NOTIFIER, 0x1000), 0); // token 3

    world.compute_group(TSG, SHARE);

    let p0 = ChannelParams {
        error: 0,
        gpfifo: 0x1_0000_0000,
        flags: 0,
        share: SHARE,
        space: 0,
        userd: USERD,
        userd_offset: 0x2000,
    }
    .bytes();
    let p1 = ChannelParams {
        error: 0,
        gpfifo: 0x1_0002_0000,
        flags: 0,
        share: SHARE,
        space: 0,
        userd: USERD_B,
        userd_offset: 0x2000,
    }
    .bytes();
    let p2 = ChannelParams {
        error: 0,
        gpfifo: 0x1_0004_0000,
        flags: 0,
        share: SHARE,
        space: 0,
        userd: USERD,
        userd_offset: 0x2200,
    }
    .bytes();

    assert_eq!(world.alloc(TSG, CH0, channel::CLASS_CHANNEL, &p0).0, 0);
    assert_eq!(world.alloc(TSG, CH1, channel::CLASS_CHANNEL, &p1).0, 0);
    const CH2: u32 = CH1 + 1;
    assert_eq!(world.alloc(TSG, CH2, channel::CLASS_CHANNEL, &p2).0, 0);

    let c0 = world.node.classes.channels.channel(client, CH0).unwrap();
    let c1 = world.node.classes.channels.channel(client, CH1).unwrap();
    let c2 = world.node.classes.channels.channel(client, CH2).unwrap();
    assert_eq!(c0.userd, 0x8100_2000);
    assert_eq!(c1.userd, 0x8200_2000);
    assert_eq!(c2.userd, 0x8100_2200);
    assert_ne!(c0.userd, c1.userd);
    assert_eq!(
        world.os.stored.get(&(1, 0x2000)).map(Vec::as_slice),
        Some([0u8; fifo::USERD_BYTES].as_slice())
    );
    assert_eq!(
        world.os.stored.get(&(2, 0x2000)).map(Vec::as_slice),
        Some([0u8; fifo::USERD_BYTES].as_slice())
    );

    // Freeing USERD while CH0 and CH2 are still alive must retain token 1 as an orphan.
    assert_eq!(world.free(USERD), 0);
    assert!(!world.os.freed.contains(&1));

    // Freeing CH0 still leaves CH2 holding token 1.
    assert_eq!(world.free(CH0), 0);
    assert!(!world.os.freed.contains(&1));

    // Freeing CH2 releases the retained orphan pages for token 1 once.
    assert_eq!(world.free(CH2), 0);
    assert_eq!(world.os.freed.iter().filter(|&&t| t == 1).count(), 1);

    assert_eq!(world.free(CH1), 0);
    assert_eq!(world.free(TSG), 0);
}

#[test]
fn gv11b_sysmem_userd_fails_when_page_dma_is_unsupported() {
    let mut table = Table::new();
    let mut engine = RecordingEngine::default();
    let resolver = Fixed {
        space: SpaceInfo {
            handle: SPACE,
            space: VaSpace {
                externally_owned: true,
                ..VaSpace::DEVICE_DEFAULT
            },
            directory: Some(DIRECTORY),
        },
        memory: MemoryInfo {
            handle: USERD,
            size: 0x4000,
            backing: Backing::System {
                pages: 7,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
            },
        },
    };
    let group_params = group_params(0, SPACE, channel::ENGINE_GR0);
    let generated = |_: u32, class: u32| Some(0x9900_0000 + class);
    assert_eq!(
        table.group_alloc(
            &mut engine,
            &resolver,
            &channel::GroupRequest {
                client: 1,
                handle: 0x10,
                gpu: GPU,
                va_mode: 2,
                params: &group_params,
                internal: &generated,
            },
        ),
        status::OK
    );

    let mut params = ChannelParams {
        error: 0,
        gpfifo: 0x1_0000_0000,
        flags: 0,
        share: 0,
        space: 0,
        userd: USERD,
        userd_offset: 0,
    }
    .bytes();
    let mut no_os = memory::NoOs;
    assert_eq!(
        table.channel_alloc(
            &mut engine,
            &mut no_os,
            &resolver,
            &|_| Some(1),
            &mut channel::ChannelRequest {
                class: channel::CLASS_CHANNEL,
                client: 1,
                handle: 0x20,
                parent: 0x10,
                parent_is_group: true,
                va_mode: 0,
                gpu: GPU,
                admin: false,
                allow_sysmem_userd: true,
                owner: 1,
                params: &mut params,
                internal: &generated,
            },
        ),
        status::NOT_SUPPORTED
    );
}

#[test]
fn gv11b_sysmem_userd_context_dma_alias_retains_pages_until_channel_free() {
    let mut gpu = gv11b();
    gpu.card.fb_size = 0;
    gpu.facts.as_mut().unwrap().video = None;

    let mut node = Box::new(Node::new());
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.engine.kernel.channel_blocks = 0b11;

    let mut device = [0u8; 56];
    put(&mut device, 4, client);
    device[48] = 2;
    assert_eq!(world.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
    assert_eq!(
        world.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
        0
    );
    let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
    assert_eq!(
        world
            .alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .set_page_directory(client, SPACE, Some(DIRECTORY)),
        status::OK
    );

    assert_eq!(world.notifier(client, USERD, 0x4000), 0); // token 1
    assert_eq!(world.notifier(client, NOTIFIER, 0x1000), 0); // token 2

    // Bind a ContextDma (class 0x2) alias pointing to USERD and pass the alias to the channel.
    const CTX_DMA: u32 = 0x5c00_0077;
    let mut ctx_params = [0u8; 16];
    put(&mut ctx_params, 8, USERD);
    assert_eq!(world.alloc(DEVICE, CTX_DMA, 0x2, &ctx_params).0, 0);

    world.compute_group(TSG, SHARE);
    let ch_params = ChannelParams {
        error: 0,
        gpfifo: 0x1_0000_0000,
        flags: 0,
        share: SHARE,
        space: 0,
        userd: CTX_DMA,
        userd_offset: 0x2000,
    }
    .bytes();
    assert_eq!(
        world.alloc(TSG, CH0, channel::CLASS_CHANNEL, &ch_params).0,
        0
    );
    let ch = world.node.classes.channels.channel(client, CH0).unwrap();
    assert_eq!(ch.userd_memory, USERD);
    assert_eq!(ch.userd, 0x8100_2000);

    // Freeing the underlying USERD object directly (while CTX_DMA and CH0 exist) must retain token 1.
    assert_eq!(world.free(USERD), 0);
    assert!(!world.os.freed.contains(&1));

    // Freeing CTX_DMA must still keep token 1 alive for CH0.
    assert_eq!(world.free(CTX_DMA), 0);
    assert!(!world.os.freed.contains(&1));

    // Freeing CH0 releases token 1 once.
    assert_eq!(world.free(CH0), 0);
    assert_eq!(world.os.freed.iter().filter(|&&t| t == 1).count(), 1);
    assert_eq!(world.free(TSG), 0);
}

#[test]
fn gv11b_sysmem_userd_cross_gpu_orphan_releases_on_channel_free() {
    let mut gpu0 = v100();
    gpu0.card.minor_number = 0;

    let mut gpu1 = gv11b();
    gpu1.card.gpu_id = GPU + 1;
    gpu1.card.pci_info.bus = 0xb4;
    gpu1.card.minor_number = 1;
    gpu1.card.fb_size = 0;
    gpu1.facts.as_mut().unwrap().video = None;

    let mut node = Box::new(Node::new());
    node.gpus.add(gpu0).unwrap();
    node.gpus.add(gpu1).unwrap();
    node.gpu_open(0).unwrap();
    node.gpu_open(1).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 0b11,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.engine.kernel.channel_blocks = 0b11;

    // GPU 0 (V100): device + sysmem USERD allocation.
    let mut device0 = [0u8; 56];
    put(&mut device0, 4, client);
    device0[48] = 2;
    assert_eq!(world.alloc_in(client, client, DEVICE, 0x80, &device0).0, 0);
    assert_eq!(world.notifier(client, USERD, 0x4000), 0); // token 1 (gpu0)

    // GPU 1 (GV11B): device, subdevice, space, TSG, share, and channel using GPU 0's sysmem USERD.
    const DEVICE_B: u32 = 0x5c00_0101;
    const SUBDEVICE_B: u32 = 0x5c00_0102;
    const SPACE_B: u32 = 0x5c00_0103;
    const TSG_B: u32 = 0x5c00_0110;
    const SHARE_B: u32 = 0x5c00_0111;
    const CH_B: u32 = 0x5c00_0120;

    let mut device1 = [0u8; 56];
    put(&mut device1, 0, 1);
    put(&mut device1, 4, client);
    device1[48] = 2;
    assert_eq!(
        world.alloc_in(client, client, DEVICE_B, 0x80, &device1).0,
        0
    );
    assert_eq!(
        world
            .alloc_in(client, DEVICE_B, SUBDEVICE_B, 0x2080, &[0; 4])
            .0,
        0
    );
    let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
    assert_eq!(
        world
            .alloc_in(client, DEVICE_B, SPACE_B, vaspace::CLASS_VASPACE, &space)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .set_page_directory(client, SPACE_B, Some(DIRECTORY)),
        status::OK
    );

    let gp = group_params(0, SPACE_B, channel::ENGINE_GR0);
    assert_eq!(world.alloc(DEVICE_B, TSG_B, channel::CLASS_GROUP, &gp).0, 0);
    let sp = share_params(SPACE_B, 0, 0);
    assert_eq!(world.alloc(TSG_B, SHARE_B, channel::CLASS_SHARE, &sp).0, 0);

    let ch_params = ChannelParams {
        error: 0,
        gpfifo: 0x1_0000_0000,
        flags: 0,
        share: SHARE_B,
        space: 0,
        userd: USERD,
        userd_offset: 0x2000,
    }
    .bytes();
    assert_eq!(
        world
            .alloc(TSG_B, CH_B, channel::CLASS_CHANNEL, &ch_params)
            .0,
        0
    );

    // Freeing GPU 0's USERD retains the orphan across GPUs while GPU 1's channel is live.
    assert_eq!(world.free(USERD), 0);
    assert!(!world.os.freed.contains(&1));

    // Freeing GPU 1's channel releases token 1 once cleanly.
    assert_eq!(world.free(CH_B), 0);
    assert_eq!(world.os.freed.iter().filter(|&&t| t == 1).count(), 1);
    assert_eq!(world.free(TSG_B), 0);
}

#[test]
fn gv100_rejects_sysmem_userd() {
    let mut world = World::bare();
    let client = world.client;
    world.engine.kernel.channel_blocks = 0b11;

    let mut device = [0u8; 56];
    put(&mut device, 4, client);
    device[48] = 2;
    assert_eq!(world.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
    assert_eq!(
        world.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
        0
    );
    let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
    assert_eq!(
        world
            .alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .set_page_directory(client, SPACE, Some(DIRECTORY)),
        status::OK
    );
    assert_eq!(world.notifier(client, USERD, 0x20_0000), 0);
    assert_eq!(world.notifier(client, NOTIFIER, 0x1000), 0);

    world.compute_group(TSG, SHARE);
    assert_eq!(
        world
            .channel(TSG, CH0, &ChannelParams::workload(0, NOTIFIER, SHARE))
            .0,
        status::NOT_SUPPORTED.0
    );
}

#[test]
fn gv11b_sysmem_userd_orphan_retained_while_retire_pending_and_released_on_recovery() {
    let mut gpu = gv11b();
    gpu.card.fb_size = 0;
    gpu.facts.as_mut().unwrap().video = None;

    let mut node = Box::new(Node::new());
    node.gpus.add(gpu).unwrap();
    node.gpu_open(0).unwrap();
    let mut world = World {
        node,
        engine: RecordingEngine::default(),
        os: TestOs::default(),
        who: Caller {
            owner: 0x1000,
            pid: 0,
            admin: false,
            gpu_access: 1,
            pinned: false,
        },
        client: 0,
    };
    world.client = world.root(0x1000);
    let client = world.client;
    world.engine.kernel.channel_blocks = 0b11;

    let mut device = [0u8; 56];
    put(&mut device, 4, client);
    device[48] = 2;
    assert_eq!(world.alloc_in(client, client, DEVICE, 0x80, &device).0, 0);
    assert_eq!(
        world.alloc_in(client, DEVICE, SUBDEVICE, 0x2080, &[0; 4]).0,
        0
    );
    let space = hex("0000000048000000000000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000");
    assert_eq!(
        world
            .alloc_in(client, DEVICE, SPACE, vaspace::CLASS_VASPACE, &space)
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .set_page_directory(client, SPACE, Some(DIRECTORY)),
        status::OK
    );

    assert_eq!(world.notifier(client, USERD, 0x4000), 0); // token 1
    assert_eq!(world.notifier(client, NOTIFIER, 0x1000), 0); // token 2

    world.compute_group(TSG, SHARE);
    let p0 = ChannelParams {
        error: 0,
        gpfifo: 0x1_0000_0000,
        flags: 0,
        share: SHARE,
        space: 0,
        userd: USERD,
        userd_offset: 0x2000,
    }
    .bytes();
    assert_eq!(world.alloc(TSG, CH0, channel::CLASS_CHANNEL, &p0).0, 0);
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    // Free USERD before channel teardown; orphan pages for token 1 stay retained.
    assert_eq!(world.free(USERD), 0);
    assert!(world.node.classes.memory.has_system_orphan(1));
    assert!(!world.os.freed.contains(&1));

    // Pending runlist blocks confirmation during channel teardown -> channel becomes retire_pending.
    world.engine.fail = Some(("runlist-begin", NvStatus(0x65)));
    assert_eq!(world.free(CH0), 0);
    assert!(world
        .node
        .classes
        .channels
        .channels
        .iter()
        .flatten()
        .any(|c| c.retire_pending && c.userd_pages == 1));
    assert!(world.node.classes.memory.has_system_orphan(1));
    assert!(!world.os.freed.contains(&1));

    // Once pending runlist clears, reaping via subsequent control drains the orphaned USERD.
    world.engine.fail = None;
    let mut timeslice = [0u8; 8];
    timeslice[..8].copy_from_slice(&1024u64.to_le_bytes());
    assert_eq!(
        world.control(TSG, channel::CMD_SET_TIMESLICE, &timeslice).0,
        0
    );
    assert!(
        world
            .node
            .classes
            .channels
            .channels
            .iter()
            .flatten()
            .count()
            == 0
    );
    assert!(!world.node.classes.memory.has_system_orphan(1));
    assert_eq!(world.os.freed.iter().filter(|&&t| t == 1).count(), 1);
}

#[test]
fn maxwell_pdb_v1_and_ramfc_words_match_580_rea() {
    use crate::fifo::RamfcParameters;
    use crate::rmapi::channel::PageDir;
    use crate::rmapi::channel_image::{ramfc_words_maxwell, Op, PdbWords, RAMFC_IMAGE_BYTES};

    // `_nv040835rm`: MMU v1 PDB leaves bit 10/11 clear (unlike v2 NEW_FORMAT), sets sysmem
    // coherent aperture (2) and VOL (bit 2) when in system memory.
    let vid_dir = PageDir {
        address: 0x0000_0000_3f80_0000,
        entries: 0,
        sysmem: false,
    };
    let vid_pdb = PdbWords::new_v1(&vid_dir, false);
    assert_eq!(vid_pdb.lo, 0x3f80_0000);
    assert_eq!(vid_pdb.hi, 0);

    let sys_dir = PageDir {
        address: 0x0000_0001_2345_6000,
        entries: 0,
        sysmem: true,
    };
    let sys_pdb = PdbWords::new_v1(&sys_dir, true);
    assert_eq!(sys_pdb.lo, 0x2345_6006 | (1 << 11));
    assert_eq!(sys_pdb.hi, 1);

    // `_nv028300rm`: writes 12 RAMFC words including `0x9c = 0x100` (FEATURE_ENABLE),
    // and never writes Volta/Pascal-only `0xac`, `0xf4`, `0xfc`, `0x218`, `0x220`.
    let mut mem = [0u8; RAMFC_IMAGE_BYTES];
    for &(off, val) in &[
        (0x48usize, 0x1111_0000u32),
        (0x4c, 0x0004_0001),
        (0x10, 0x0000_face),
        (0x84, 0x2040_0000),
        (0x94, 0x3000_0001),
        (0x30, 0x7fff_f902),
        (0xf8, 0x1000_3080),
        (0xe8, 5),
        (0xe4, 0),
    ] {
        mem[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    let params = RamfcParameters {
        gpfifo_va: 0x1_1111_0000,
        gpfifo_entries: 16,
        channel_id: 5,
        veid: 0,
        device_mask: 0,
        default_device: 0,
        acquire_timeout_ms: 0,
        acquire_timeout_enabled: false,
        privileged: false,
        flag_3f9: false,
        engine_mode_84c: None,
        method_buffer: None,
    };
    let mut writes = Vec::new();
    let rc = ramfc_words_maxwell(&mem, &params, &mut |op| {
        if let Op::Write(slice) = op {
            writes.extend_from_slice(slice);
        }
        status::OK
    });
    assert_eq!(rc, status::OK);
    assert!(writes.contains(&(0x9c, 0x100)));
    assert!(writes.contains(&(0x10, 0x0000_face)));
    assert!(writes.contains(&(0x48, 0x1111_0000)));
    for forbidden in [0xac, 0xf4, 0xfc, 0x218, 0x220, 0x224] {
        assert!(!writes.iter().any(|&(off, _)| off == forbidden));
    }

    assert!(channel::is_maxwell_channel_class(
        channel::CLASS_CHANNEL_KEPLER_B
    ));
    assert!(channel::is_maxwell_channel_class(
        channel::CLASS_CHANNEL_MAXWELL
    ));
    assert!(!channel::is_maxwell_channel_class(
        channel::CLASS_CHANNEL_PASCAL
    ));
    assert!(channel::is_legacy_8b_channel_class(
        channel::CLASS_CHANNEL_KEPLER_B
    ));
    assert!(channel::is_legacy_8b_channel_class(
        channel::CLASS_CHANNEL_PASCAL
    ));
    assert!(!channel::is_legacy_8b_channel_class(channel::CLASS_CHANNEL));
}

#[test]
fn maxwell_channel_class_mismatch_is_rejected_and_pdb_propagates_big_page_size() {
    // 1. GV100 must reject Maxwell channel classes (0xa16f, 0xb06f).
    let mut gv100 = World::new();
    gv100.compute_group(TSG, SHARE);
    let params = ChannelParams::workload(0, NOTIFIER, SHARE);
    assert_eq!(
        gv100
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_MAXWELL, &params.bytes())
            .0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        gv100
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_KEPLER_B, &params.bytes())
            .0,
        status::NOT_SUPPORTED.0
    );

    // 2. GM200 (0x120:0) accepts 0xb06f, rejects 0xa16f / 0xc36f, and propagates 64 KiB
    // big-page selection (entries == 16384) into PDB word 0x200 bit 11 (`PDB_BIG_PAGE_64K`).
    let mut gm200 = World::bare();
    let mut facts = GpuFacts::new(0x1200_80a1, 0x17c8_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    facts.swept = true;
    facts.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 0 });
    facts.ce = gpu::CeState::Loaded(CeMapping::default_for_arch([0x120, 0, 0xa1]).unwrap());
    gm200.node.gpus.set_facts(GPU, facts).unwrap();
    let client = gm200.client;
    gm200.populate(client);
    gm200.compute_group(TSG, SHARE);
    assert_eq!(
        gm200
            .alloc(TSG, CH0, channel::CLASS_CHANNEL, &params.bytes())
            .0,
        status::NOT_SUPPORTED.0
    );
    assert_eq!(
        gm200
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_KEPLER_B, &params.bytes())
            .0,
        status::NOT_SUPPORTED.0
    );
    let _ = gm200.node.classes.set_page_directory(
        client,
        SPACE,
        Some(PageDir {
            address: 0x0000_0001_2000_0000,
            entries: 16_384,
            sysmem: true,
        }),
    );
    let mut gm200_params = ChannelParams::workload(0, NOTIFIER, SHARE);
    gm200_params.userd = 0;
    gm200_params.userd_offset = 0;
    assert_eq!(
        gm200
            .alloc(
                TSG,
                CH0,
                channel::CLASS_CHANNEL_MAXWELL,
                &gm200_params.bytes()
            )
            .0,
        0
    );
    let inst_word_200 = gm200
        .engine
        .words
        .iter()
        .find_map(|(&(_, offset), &value)| (offset == 0x200).then_some(value))
        .expect("GM200 PDB word 0x200 written");
    assert_ne!(
        inst_word_200 & (1 << 11),
        0,
        "GM20x 64 KiB page directory must set PDB_BIG_PAGE_64K (bit 11)"
    );

    // 3. GM107 (0x110:7) accepts 0xa16f, rejects 0xb06f, and keeps PDB bit 11 clear.
    let mut gm107 = World::bare();
    let mut facts107 = GpuFacts::new(0x1170_00a2, 0x1381_10de, 0x0000_10de, 0xa2);
    facts107.video = v100().facts.unwrap().video;
    facts107.swept = true;
    facts107.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 0 });
    facts107.ce = gpu::CeState::Loaded(CeMapping::default_for_arch([0x110, 7, 0xa2]).unwrap());
    gm107.node.gpus.set_facts(GPU, facts107).unwrap();
    let client107 = gm107.client;
    gm107.populate(client107);
    gm107.compute_group(TSG, SHARE);
    assert_eq!(
        gm107
            .alloc(TSG, CH0, channel::CLASS_CHANNEL_MAXWELL, &params.bytes())
            .0,
        status::NOT_SUPPORTED.0
    );
    let replacement_pdb = 0x0000_0001_2000_0000u64;
    assert_eq!(
        gm107.node.classes.set_page_directory(
            client107,
            SPACE,
            Some(PageDir {
                address: replacement_pdb,
                entries: 16_384,
                sysmem: true,
            }),
        ),
        status::OK
    );
    assert_eq!(
        gm107
            .alloc(
                TSG,
                CH0,
                channel::CLASS_CHANNEL_KEPLER_B,
                &gm200_params.bytes()
            )
            .0,
        0
    );
    let gm107_word_200 = gm107
        .engine
        .words
        .iter()
        .find_map(|(&(_, offset), &value)| (offset == 0x200).then_some(value))
        .expect("GM107 PDB word 0x200 written");
    let gm107_word_204 = gm107
        .engine
        .words
        .iter()
        .find_map(|(&(_, offset), &value)| (offset == 0x204).then_some(value))
        .expect("GM107 PDB word 0x204 written");
    let gm107_pdb_addr =
        u64::from(gm107_word_200 & !0xfff) | (u64::from(gm107_word_204 & 0xff) << 32);
    assert_eq!(
        gm107_pdb_addr, replacement_pdb,
        "GM107 channel instance must use the replacement page directory rather than World::populate's DIRECTORY"
    );
    assert_eq!(
        gm107_word_200 & 0x3,
        0x2,
        "GM107 replacement sysmem page directory must encode coherent sysmem aperture"
    );
    assert_eq!(
        gm107_word_200 & (1 << 11),
        0,
        "GM10x PDB must retain bit 11 clear"
    );
}

#[test]
fn channel_teardown_defers_retirement_when_preempt_group_times_out() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    let params = ChannelParams::workload(0, NOTIFIER, SHARE);
    assert_eq!(
        world
            .alloc(TSG, CH0, channel::CLASS_CHANNEL, &params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    let old_tsg_id = world
        .node
        .classes
        .channels
        .group(world.client, TSG)
        .unwrap()
        .id;
    world.engine.take();
    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH0), 0);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|entry| entry.starts_with("preempt ")),
        "expected preempt_group call on teardown: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|entry| entry.starts_with("unbind ") || entry.starts_with("instance-free ")),
        "channel must not unbind or free its instance when TSG preempt timed out: {:?}",
        world.engine.log
    );

    // Freeing the owning TSG while deferred preemption is pending must keep its hardware
    // ID and engine method-buffer/TSG tracking reserved so a new group cannot hijack it.
    world.engine.take();
    assert_eq!(world.free(TSG), 0);
    let free_marker = format!("method-buffers-free group={old_tsg_id:x}");
    assert!(
        !world.engine.log.iter().any(|e| e == &free_marker),
        "method_buffers_free must be deferred while TSG preempt is pending: {:?}",
        world.engine.log
    );
    const TSG_NEXT: u32 = 0x5c00_0055;
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_NEXT,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0x1),
            )
            .0,
        0
    );
    let next_tsg_id = world
        .node
        .classes
        .channels
        .group(world.client, TSG_NEXT)
        .unwrap()
        .id;
    assert_ne!(
        next_tsg_id, old_tsg_id,
        "allocate_group_id must not reuse TSG ID while deferred preemption is pending"
    );

    // Recovery while TSG preemption still fails must retry preempt and MUST NOT unbind/free.
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|entry| entry.starts_with("preempt ")),
        "recovery must retry TSG preempt before finalizing: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|entry| entry.starts_with("unbind ")
                || entry.starts_with("instance-free ")
                || entry == &free_marker),
        "recovery must not unbind, free instance, or free TSG tracking while preempt still fails: {:?}",
        world.engine.log
    );

    // Once TSG preemption succeeds, recovery confirms preemption, releases deferred TSG
    // tracking, and finalizes unbind/free (making `old_tsg_id` reusable again).
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|entry| entry.starts_with("preempt ")),
        "expected final preempt_group retry on recovery: {:?}",
        world.engine.log
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|entry| entry.starts_with("unbind "))
            && world
                .engine
                .log
                .iter()
                .any(|entry| entry.starts_with("instance-free "))
            && world.engine.log.iter().any(|entry| entry == &free_marker),
        "recovery must finalize unbind, instance-free, and deferred method_buffers_free once TSG preempt succeeds: {:?}",
        world.engine.log
    );
    const TSG_REUSED: u32 = 0x5c00_0056;
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_REUSED,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, 0x1),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(world.client, TSG_REUSED)
            .unwrap()
            .id,
        old_tsg_id,
        "TSG ID must become reusable once deferred preemption completes"
    );
}

#[test]
fn shared_runlist5_video_object_passes_group_id_and_ce_does_not() {
    let mut world = World::new();
    // Simulate GP104 runlist 5 shared by NVDEC0 and CE2.
    world.engine.nvdec0_runlist = Some(5);
    world.engine.ce2_runlist = Some(5);

    const VIDEO_TSG: u32 = 0x5c00_0080;
    const VIDEO_CH: u32 = 0x5c00_0081;
    const CE_TSG: u32 = 0x5c00_0082;
    const CE_CH: u32 = 0x5c00_0083;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                VIDEO_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_NVDEC0),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(
                DEVICE,
                CE_TSG,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let video_ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(
                VIDEO_TSG,
                VIDEO_CH,
                channel::CLASS_CHANNEL,
                &video_ch_params.bytes(),
            )
            .0,
        0
    );
    let ce_ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(CE_TSG, CE_CH, channel::CLASS_CHANNEL, &ce_ch_params.bytes())
            .0,
        0
    );

    let video_group_id = world
        .node
        .classes
        .channels
        .group(world.client, VIDEO_TSG)
        .unwrap()
        .id;
    let ce_group_id = world
        .node
        .classes
        .channels
        .group(world.client, CE_TSG)
        .unwrap()
        .id;
    assert_ne!(video_group_id, ce_group_id);

    world.engine.take();
    assert_eq!(
        world
            .alloc(VIDEO_CH, 0x5c00_0084, channel::CLASS_NVDEC, &[0; 12])
            .0,
        0
    );
    let video_prefix = format!("video-alloc group={video_group_id:x} ");
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&video_prefix) && e.contains(" rl=5 class=c3b0")),
        "expected video-alloc with video group id on runlist 5, got: {:?}",
        world.engine.log
    );
    world.engine.take();
    assert_eq!(
        world
            .alloc(CE_CH, 0x5c00_0085, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("video-alloc ")),
        "CE TSG on shared runlist 5 must not emit video-alloc for any group: {:?}",
        world.engine.log
    );
}

/// Outside-diff #3: When a retired channel on runlist 0 still fails TSG preemption,
/// GPU-wide `recover_retired_channels` must continue to visit and reap retired channels
/// on other runlists (e.g. runlist 5) instead of aborting the pass early.
#[test]
fn recover_retired_channels_continues_past_failed_runlist_to_other_runlists() {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    const TSG_RL0: u32 = 0x5c00_0090;
    const TSG_RL5: u32 = 0x5c00_0091;
    const CH_RL0: u32 = 0x5c00_0092;
    const CH_RL5: u32 = 0x5c00_0093;

    // Group + channel on runlist 0 (GR/compute).
    world.compute_group(TSG_RL0, SHARE);
    let ch0_params = ChannelParams::workload(0, NOTIFIER, SHARE);
    assert_eq!(
        world
            .alloc(TSG_RL0, CH_RL0, channel::CLASS_CHANNEL, &ch0_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_RL0, 0x5c00_0094, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH_RL0, true));
    assert_eq!(
        world.control(TSG_RL0, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );

    // Group + channel on runlist 5 (CE2).
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_RL5,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ch5_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_RL5, CH_RL5, channel::CLASS_CHANNEL, &ch5_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_RL5, 0x5c00_0095, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG_RL5, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );

    let grp0_id = world
        .node
        .classes
        .channels
        .group(client, TSG_RL0)
        .unwrap()
        .id;
    let ch0_hw_id = world
        .node
        .classes
        .channels
        .channel(client, CH_RL0)
        .unwrap()
        .id;
    let ch5_hw_id = world
        .node
        .classes
        .channels
        .channel(client, CH_RL5)
        .unwrap()
        .id;

    // Both channels fail preemption on teardown and become `retire_pending`.
    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH_RL0), 0);
    assert_eq!(world.free(CH_RL5), 0);

    // Now runlist 0's group STILL fails preemption, while runlist 5's group succeeds.
    world.engine.fail = None;
    world.engine.fail_preempt_group = Some((grp0_id, NvStatus(0x65)));
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);

    let unbind_rl0 = format!("unbind ch={ch0_hw_id:x}");
    let unbind_rl5 = format!("unbind ch={ch5_hw_id:x}");
    assert!(
        world.engine.log.iter().any(|e| e == &unbind_rl5),
        "runlist 5 retired channel must be finalized even when runlist 0 still fails preempt: {:?}",
        world.engine.log
    );
    assert!(
        !world.engine.log.iter().any(|e| e == &unbind_rl0),
        "runlist 0 retired channel must stay reserved while its preempt fails: {:?}",
        world.engine.log
    );

    // Once runlist 0 recovers, the next pass finalizes it too.
    world.engine.fail_preempt_group = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world.engine.log.iter().any(|e| e == &unbind_rl0),
        "runlist 0 retired channel must finalize once its preempt succeeds: {:?}",
        world.engine.log
    );
}

/// Inline #13: A TSG whose last CE channel failed `preempt_group` must retain its runlist
/// lock and refuse video reclassification (`CLASS_NVDEC`/`CLASS_NVENC`) until hardware
/// preemption confirms the original CE channel stopped.
#[test]
fn tsg_with_pending_ce_preempt_rejects_video_reclassification() {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    world.engine.nvdec0_runlist = Some(5);
    const TSG_H: u32 = 0x5c00_00a0;
    const CH_CE: u32 = 0x5c00_00a1;
    const CH_VID: u32 = 0x5c00_00a2;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_H, CH_CE, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_CE, 0x5c00_00a3, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    // CE channel teardown fails TSG preempt and remains retired/pending on `TSG_H`'s HW group ID.
    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH_CE), 0);

    let client = world.client;
    let grp = world.node.classes.channels.group(client, TSG_H).unwrap();
    assert!(
        !grp.runlist_assigned && grp.retiring_runlist.is_some(),
        "group must clear runlist_assigned and hold retiring_runlist while a retired CE channel still awaits preemption"
    );

    // Joining an already-scheduled retiring TSG without `flag_3b0` must be rejected with a
    // retryable status (`NV_ERR_BUSY_RETRY` / `0x03`) BEFORE allocating or writing an instance.
    world.engine.take();
    assert_eq!(
        world
            .alloc(TSG_H, CH_VID, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        channel::NV_ERR_BUSY_RETRY.0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-alloc ")),
        "NV_ERR_BUSY_RETRY on a retiring TSG must not allocate a replacement instance: {:?}",
        world.engine.log
    );
    // Allocating a `flag_3b0` channel on the same TSG succeeds with `runlist_set == false`,
    // and attempting NVDEC allocation must still be rejected with `IN_USE` without invoking
    // `video_object_alloc`.
    let mut deferred_ch_bytes = ch_params.bytes();
    let orig_flags = u32::from_le_bytes(deferred_ch_bytes[0x14..0x18].try_into().unwrap());
    deferred_ch_bytes[0x14..0x18].copy_from_slice(&(orig_flags | (1 << 6)).to_le_bytes());
    assert_eq!(
        world
            .alloc(TSG_H, CH_VID, channel::CLASS_CHANNEL, &deferred_ch_bytes)
            .0,
        0
    );
    assert!(
        !world
            .node
            .classes
            .channels
            .channel(client, CH_VID)
            .unwrap()
            .runlist_set,
        "replacement channel must not inherit runlist_set from a temporary retiring reservation"
    );
    world.engine.take();
    assert_eq!(
        world
            .alloc(CH_VID, 0x5c00_00a4, channel::CLASS_NVDEC, &[0; 12])
            .0,
        status::IN_USE.0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("video-alloc ")),
        "must not invoke video_object_alloc while CE preemption is still pending: {:?}",
        world.engine.log
    );

    // Once preemption recovers, the retired CE channel finalizes cleanly.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world.engine.log.iter().any(|e| e.starts_with("unbind "))
            && world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-free ")),
        "retired CE channel must finalize once real preemption confirms: {:?}",
        world.engine.log
    );
}

#[test]
fn deferred_preempt_channel_join_reaps_and_succeeds_on_retry_without_manual_recovery() {
    let mut world = World::new();
    const TSG_H: u32 = 0x5c00_00b0;
    const CH_CE: u32 = 0x5c00_00b1;
    const CH_RETRY: u32 = 0x5c00_00b2;
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_H, CH_CE, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_CE, 0x5c00_00b3, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    // Inject preempt failure on CH_CE free so TSG_H enters retiring_runlist.
    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH_CE), 0);

    // While preempt still fails, ordinary channel join returns NV_ERR_BUSY_RETRY without
    // allocating any channel instance.
    world.engine.take();
    assert_eq!(
        world
            .alloc(TSG_H, CH_RETRY, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        channel::NV_ERR_BUSY_RETRY.0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-alloc ")),
        "failed retry must not allocate an instance: {:?}",
        world.engine.log
    );

    // Clear the injected fault and retry the allocation directly (WITHOUT calling
    // recover_retired_channels): channel_alloc must reap the retired channel and succeed.
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world
            .alloc(TSG_H, CH_RETRY, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        0
    );
    let client = world.client;
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_H)
            .unwrap()
            .retiring_runlist,
        None
    );
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_RETRY)
            .unwrap()
            .enabled
    );
    assert!(
        world.engine.log.iter().any(|e| e.starts_with("unbind "))
            && world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-alloc ")),
        "direct retry must reap the retired channel and then allocate/schedule the replacement: {:?}",
        world.engine.log
    );
}

#[test]
fn schedule_retries_retiring_runlist_before_rejecting_mismatch_and_blocks_matching_unconfirmed_preempt(
) {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    const TSG_H: u32 = 0x5c00_00c0;
    const CH_CE: u32 = 0x5c00_00c1;
    const CH_3B0: u32 = 0x5c00_00c2;
    const COPY_OBJ: u32 = 0x5c00_00c3;
    const COPY_OBJ2: u32 = 0x5c00_00c4;
    const CH_ORD: u32 = 0x5c00_00c5;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_H, CH_CE, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_CE, COPY_OBJ, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    // Initial schedule fails runlist-submit so `schedule_pending` remains set.
    world.engine.fail = Some(("runlist-submit", NvStatus(0x65)));
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0x65
    );
    let client = world.client;
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_H)
            .unwrap()
            .schedule_pending
    );

    // Retire CH_CE with preempt failing -> TSG_H holds `retiring_runlist = Some(5)`.
    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH_CE), 0);
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_H)
            .unwrap()
            .retiring_runlist,
        Some(5)
    );

    // Join a `flag_3b0` replacement without a runlist assignment.
    let mut deferred_ch_bytes = ch_params.bytes();
    let orig_flags = u32::from_le_bytes(deferred_ch_bytes[0x14..0x18].try_into().unwrap());
    deferred_ch_bytes[0x14..0x18].copy_from_slice(&(orig_flags | (1 << 6)).to_le_bytes());
    assert_eq!(
        world
            .alloc(TSG_H, CH_3B0, channel::CLASS_CHANNEL, &deferred_ch_bytes)
            .0,
        0
    );
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(world.client, CH_3B0, true));

    // 1. Mismatched default GR0 runlist (0 != 5): schedule must retry runlist 5 FIRST,
    //    and return INVALID_STATE only because preemption remains pending.
    world.engine.take();
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == "runlist-submit rl=5" || e.starts_with("preempt group=")),
        "schedule must attempt recovery on retiring_runlist 5 before rejecting mismatch: {:?}",
        world.engine.log
    );

    // 2. Bind `CH_3B0` explicitly to matching retiring runlist 5 (`group.runlist_assigned = true`).
    assert_eq!(
        world
            .alloc(CH_3B0, COPY_OBJ2, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_H)
            .unwrap()
            .runlist_assigned
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_H)
            .unwrap()
            .retiring_runlist,
        Some(5)
    );

    // 3. Even after `flag_3b0` set `group.runlist_assigned = true`, an ordinary join
    //    must still attempt recovery and return `NV_ERR_BUSY_RETRY` (0x03) without allocating an
    //    instance while preemption remains unconfirmed.
    world.engine.take();
    assert_eq!(
        world
            .alloc(TSG_H, CH_ORD, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        channel::NV_ERR_BUSY_RETRY.0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-alloc ")),
        "ordinary join must not allocate while retiring_runlist preemption is unconfirmed: {:?}",
        world.engine.log
    );

    // 4. Matching runlist 5 alone must NOT allow `CMD_SCHEDULE` to bind, enable, or
    //    submit `CH_3B0` while TSG preemption remains unconfirmed.
    world.engine.take();
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        channel::NV_ERR_BUSY_RETRY.0
    );
    assert!(
        !world.engine.log.iter().any(|e| e.starts_with("bind "))
            && !world.engine.log.iter().any(|e| e.starts_with("enable ")),
        "schedule must not bind or enable replacement while preempt is unconfirmed: {:?}",
        world.engine.log
    );
    let ch_3b0 = world.node.classes.channels.channel(client, CH_3B0).unwrap();
    assert!(!ch_3b0.bound && !ch_3b0.enabled);

    // 5. Once the fault clears, `CMD_SCHEDULE` retries runlist 5, confirms retirement, and
    //    binds/enables/submits `CH_3B0`.
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_H)
            .unwrap()
            .retiring_runlist,
        None
    );
    let ch_3b0 = world.node.classes.channels.channel(client, CH_3B0).unwrap();
    assert!(ch_3b0.bound && ch_3b0.enabled);
}

#[test]
fn schedule_confirmed_retiring_retry_allows_replacement_default_runlist() {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    const TSG_H: u32 = 0x5c00_00d0;
    const CH_CE: u32 = 0x5c00_00d1;
    const CH_3B0: u32 = 0x5c00_00d2;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_H, CH_CE, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_CE, 0x5c00_00d3, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH_CE), 0);

    let mut deferred_ch_bytes = ch_params.bytes();
    let orig_flags = u32::from_le_bytes(deferred_ch_bytes[0x14..0x18].try_into().unwrap());
    deferred_ch_bytes[0x14..0x18].copy_from_slice(&(orig_flags | (1 << 6)).to_le_bytes());
    assert_eq!(
        world
            .alloc(TSG_H, CH_3B0, channel::CLASS_CHANNEL, &deferred_ch_bytes)
            .0,
        0
    );
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(world.client, CH_3B0, true));

    // Clear fault without manual recovery: `CMD_SCHEDULE` must retry runlist 5 first, confirm
    // retirement, and then let `CH_3B0` proceed with its default GR0 runlist (0).
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    let client = world.client;
    let grp = world.node.classes.channels.group(client, TSG_H).unwrap();
    assert_eq!(grp.retiring_runlist, None);
    assert_eq!(grp.runlist, 0);
    let ch_3b0 = world.node.classes.channels.channel(client, CH_3B0).unwrap();
    assert_eq!(ch_3b0.runlist, 0);
    assert!(ch_3b0.runlist_set);
    assert!(
        ch_3b0.bound && ch_3b0.on_runlist && ch_3b0.enabled && ch_3b0.enable_staged,
        "confirmed retirement retry must bind, enable, and stage replacement CH_3B0"
    );
    assert!(
        world.engine.log.iter().any(|e| e.starts_with("unbind "))
            && world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-free ")),
        "schedule must finalize retiring CE channel on runlist 5 before selecting GR0: {:?}",
        world.engine.log
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("bind ch={:x} ", ch_3b0.id)))
            && world
                .engine
                .log
                .iter()
                .any(|e| e == &format!("enable ch={:x}", ch_3b0.id))
            && world.engine.log.iter().any(|e| e == "runlist-submit rl=0"),
        "schedule must bind, enable, and submit replacement CH_3B0 on runlist 0: {:?}",
        world.engine.log
    );
}

#[test]
fn retired_channel_reap_does_not_match_reused_hw_tsg_id_pending_preempt() {
    let mut world = World::new();
    const TSG_A: u32 = 0x5c00_00e0;
    const CH_A: u32 = 0x5c00_00e1;
    const OBJ_A: u32 = 0x5c00_00e2;
    const TSG_B: u32 = 0x5c00_00e3;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_A,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let client = world.client;
    let hw_tsg_a = world.node.classes.channels.group(client, TSG_A).unwrap().id;
    let gen_a = world
        .node
        .classes
        .channels
        .group(client, TSG_A)
        .unwrap()
        .generation;
    let ch_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_A, CH_A, channel::CLASS_CHANNEL, &ch_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_A, OBJ_A, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_A, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    // Channel A retires because `unbind` fails AFTER `preempt` succeeds (`pending_preempt_group == None`).
    world.engine.fail = Some(("unbind", status::RESOURCE_LOST));
    assert_eq!(world.free(CH_A), 0);
    // Free Group A -> hw TSG ID is released.
    world.engine.fail = None;
    assert_eq!(world.free(TSG_A), 0);

    // Group B reuses the same hw TSG ID with a distinct generation and records a preempt failure.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_B,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let grp_b = world.node.classes.channels.group(client, TSG_B).unwrap();
    assert_eq!(grp_b.id, hw_tsg_a);
    assert_ne!(grp_b.generation, gen_a);

    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(
        world
            .control(TSG_B, channel::CMD_PREEMPT, &[1, 0, 0, 0, 0, 0, 0, 0])
            .0,
        0x65
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_B)
            .unwrap()
            .pending_preempt
    );

    // Reaping Channel A must unbind & free A WITHOUT preempting Group B or clearing B's pending_preempt.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("preempt group={hw_tsg_a:x}"))),
        "reaping channel A must not preempt newer group B reusing hw TSG ID: {:?}",
        world.engine.log
    );
    assert!(
        world.engine.log.iter().any(|e| e.starts_with("unbind "))
            && world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-free ")),
        "channel A must unbind and free its instance: {:?}",
        world.engine.log
    );
    assert!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_B)
            .unwrap()
            .pending_preempt,
        "reaping channel A must preserve group B's pending_preempt state"
    );
}

#[test]
fn checked_unbind_failure_retains_channel_and_userd_until_recovery_succeeds() {
    let mut world = World::new();
    world.compute_group(TSG, SHARE);
    let params = ChannelParams::workload(0, NOTIFIER, SHARE);
    assert_eq!(
        world
            .alloc(TSG, CH0, channel::CLASS_CHANNEL, &params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH0, 0x5c00_0050, channel::CLASS_COMPUTE, &[0; 16])
            .0,
        0
    );
    let first_chid = world
        .node
        .classes
        .channels
        .channel(world.client, CH0)
        .unwrap()
        .id;
    let client = world.client;
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH0, true));
    assert_eq!(world.control(TSG, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    // 1. Immediate retirement path (`stop_channel`): `unbind` returns RESOURCE_LOST.
    //    Channel must stay bound + retire_pending (ChID occupied, instance not freed).
    world.engine.take();
    world.engine.fail = Some(("unbind", status::RESOURCE_LOST));
    assert_eq!(world.free(CH0), 0);
    assert!(
        world.engine.log.iter().any(|e| e.starts_with("unbind ")),
        "expected unbind attempt on immediate free: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-free ")),
        "must not free instance when checked unbind failed: {:?}",
        world.engine.log
    );
    // Allocating a fresh channel must NOT reuse `first_chid` while unbind is unconfirmed.
    const TSG2: u32 = 0x5c00_0051;
    const SHARE2: u32 = 0x5c00_0052;
    world.compute_group(TSG2, SHARE2);
    let params2 = ChannelParams::workload(1, NOTIFIER, SHARE2);
    assert_eq!(
        world
            .alloc(TSG2, CH1, channel::CLASS_CHANNEL, &params2.bytes())
            .0,
        0
    );
    let second_chid = world
        .node
        .classes
        .channels
        .channel(world.client, CH1)
        .unwrap()
        .id;
    assert_ne!(
        second_chid, first_chid,
        "ChID must not be reused while prior channel's checked unbind failed"
    );

    // 2. Deferred retirement path (`finalize_retired_on_runlist_with`): `unbind` still fails.
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world.engine.log.iter().any(|e| e.starts_with("unbind ")),
        "recovery must retry unbind on deferred retired channel: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-free ")),
        "deferred retirement must retain channel while unbind still fails: {:?}",
        world.engine.log
    );

    // 3. Once `unbind` succeeds, recovery detaches and frees the retained channel cleanly.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("unbind ch={first_chid:x}"))
            && world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-free ")),
        "recovery must finalize retired channel once unbind succeeds: {:?}",
        world.engine.log
    );
}

#[test]
fn group_free_with_channel_preempt_retains_group_for_sibling_channel_unbind() {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    const TSG_H: u32 = 0x5c00_00f0;
    const CH_B: u32 = 0x5c00_00f1;
    const CH_A: u32 = 0x5c00_00f2;
    const COPY_OBJ: u32 = 0x5c00_00f3;
    const COPY_OBJ_B: u32 = 0x5c00_00f5;
    const TSG_NEXT: u32 = 0x5c00_00f4;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let client = world.client;
    let hw_tsg = world.node.classes.channels.group(client, TSG_H).unwrap().id;

    // Allocate `flag_3b0` sibling `CH_B` first (slot 0) and ordinary `CH_A` second (slot 1)
    // so recovery visits `CH_B` (which relies on the group-level pending-preempt record) first.
    let mut ch_b_bytes = ChannelParams::workload(0, NOTIFIER, 0).bytes();
    let orig_flags = u32::from_le_bytes(ch_b_bytes[0x14..0x18].try_into().unwrap());
    ch_b_bytes[0x14..0x18].copy_from_slice(&(orig_flags | (1 << 6)).to_le_bytes());
    assert_eq!(
        world
            .alloc(TSG_H, CH_B, channel::CLASS_CHANNEL, &ch_b_bytes)
            .0,
        0
    );
    let ch_a_params = ChannelParams::workload(1, NOTIFIER, 0);
    assert_eq!(
        world
            .alloc(TSG_H, CH_A, channel::CLASS_CHANNEL, &ch_a_params.bytes())
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_A, COPY_OBJ, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_B, COPY_OBJ_B, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    let ch_b_id = world
        .node
        .classes
        .channels
        .channel(client, CH_B)
        .unwrap()
        .id;
    let ch_a_id = world
        .node
        .classes
        .channels
        .channel(client, CH_A)
        .unwrap()
        .id;
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_B)
            .unwrap()
            .bound
    );
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_A)
            .unwrap()
            .bound
    );

    // Retire `CH_A` with preempt failing (sets `CH_A.pending_preempt_group = Some(hw_tsg)`),
    // then retire `CH_B` (`flag_3b0`, so `CH_B` stays bound with `pending_preempt_group == None`),
    // then free `TSG_H` (`has_channel_preempt == true`).
    world.engine.fail = Some(("preempt", NvStatus(0x65)));
    assert_eq!(world.free(CH_A), 0);
    assert_eq!(world.free(CH_B), 0);
    assert_eq!(world.free(TSG_H), 0);

    // While TSG preempt still fails, recovery MUST retain the group record so `CH_B` also
    // retries preemption and is NEVER unbound before TSG preemption is confirmed.
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("preempt group={hw_tsg:x} "))),
        "expected preempt retry on retained group: {:?}",
        world.engine.log
    );
    assert!(
        !world.engine.log.iter().any(|e| e.starts_with("unbind "))
            && !world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-free "))
            && !world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("method-buffers-free ")),
        "sibling bound channel must NOT unbind or free while TSG preempt remains unconfirmed: {:?}",
        world.engine.log
    );

    // Once preempt succeeds, recovery unbinds and frees BOTH channels and frees the group once.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("unbind ch={ch_b_id:x}"))
            && world
                .engine
                .log
                .iter()
                .any(|e| e == &format!("unbind ch={ch_a_id:x}")),
        "recovery must unbind both retired sibling channels once preempt confirms: {:?}",
        world.engine.log
    );
    assert_eq!(
        world
            .engine
            .log
            .iter()
            .filter(|e| e.starts_with("instance-free "))
            .count(),
        2
    );
    assert_eq!(
        world
            .engine
            .log
            .iter()
            .filter(|e| *e == &format!("method-buffers-free group={hw_tsg:x}"))
            .count(),
        1
    );

    // Hardware TSG ID is now cleanly reusable.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_NEXT,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG_NEXT)
            .unwrap()
            .id,
        hw_tsg
    );
}

#[test]
fn schedule_rejects_flag_3b0_replacement_with_stale_runlist_resolving_to_gr0() {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    let client = world.client;
    const TSG_GR: u32 = 0x5c00_0100;
    const CH_OLD: u32 = 0x5c00_0101;
    const COPY_OLD: u32 = 0x5c00_0102;
    const CH_REP: u32 = 0x5c00_0103;
    const TSG_CE: u32 = 0x5c00_0104;
    const CH_CE_OLD: u32 = 0x5c00_0105;
    const COPY_CE_OLD: u32 = 0x5c00_0106;
    const CH_CE_REP: u32 = 0x5c00_0107;
    const CH_CE_SIB: u32 = 0x5c00_0108;
    const COPY_CE_SIB: u32 = 0x5c00_0109;

    // 1. Schedule on non-GR runlist 5, then free the sole channel so `group.runlist_assigned`
    //    resets to `false` while `group.runlist` still holds stale `5`.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_GR,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let old_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(world.channel(TSG_GR, CH_OLD, &old_params).0, 0);
    assert_eq!(
        world
            .alloc(CH_OLD, COPY_OLD, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG_GR, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    assert_eq!(world.free(CH_OLD), 0);

    // Allocate an unbound external-VA `flag_3b0` replacement: inherits stale `runlist == 5`
    // with `runlist_set == false` and `context_bound == false`.
    let mut rep_params = ChannelParams::workload(1, NOTIFIER, 0);
    rep_params.flags |= 1 << 6;
    assert_eq!(world.channel(TSG_GR, CH_REP, &rep_params).0, 0);
    let rep_before = world.node.classes.channels.channel(client, CH_REP).unwrap();
    assert!(rep_before.flag_3b0);
    assert_eq!(rep_before.runlist, 5);
    assert!(!rep_before.runlist_set);
    assert!(!rep_before.context_bound);

    // `schedule()` resolves the group's effective runlist to GR0 (0) BEFORE the
    // `kchannelIsSchedulable` preflight and must reject with `INVALID_STATE` before
    // binding, enabling, or submitting any member.
    world.engine.take();
    assert_eq!(
        world.control(TSG_GR, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::INVALID_STATE.0
    );
    assert!(
        !world.engine.log.iter().any(|e| {
            e.starts_with("bind ") || e.starts_with("enable ") || e.starts_with("runlist-submit ")
        }),
        "preflight must reject unbound GR0 replacement before staging: {:?}",
        world.engine.log
    );
    let rep_rejected = world.node.classes.channels.channel(client, CH_REP).unwrap();
    assert!(!rep_rejected.bound && !rep_rejected.enabled && !rep_rejected.on_runlist);

    // Once `context_bound` is set, `schedule()` stages and submits cleanly on GR0.
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH_REP, true));
    world.engine.take();
    assert_eq!(
        world.control(TSG_GR, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let rep_sched = world.node.classes.channels.channel(client, CH_REP).unwrap();
    assert_eq!(rep_sched.runlist, 0);
    assert!(rep_sched.runlist_set && rep_sched.bound && rep_sched.enabled);
    assert!(
        world.engine.log.iter().any(|e| e == "runlist-submit rl=0"),
        "expected GR0 runlist submit after context bind: {:?}",
        world.engine.log
    );

    // 2. When the group's effective runlist resolves to non-GR runlist 5 (e.g. via a copy
    //    sibling), an external-VA `flag_3b0` replacement with `runlist_set == false` and
    //    `context_bound == false` still stages and schedules cleanly.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_CE,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ce_old = ChannelParams::workload(2, NOTIFIER, 0);
    assert_eq!(world.channel(TSG_CE, CH_CE_OLD, &ce_old).0, 0);
    assert_eq!(
        world
            .alloc(
                CH_CE_OLD,
                COPY_CE_OLD,
                channel::CLASS_COPY,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    assert_eq!(
        world.control(TSG_CE, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    assert_eq!(world.free(CH_CE_OLD), 0);

    let mut ce_rep = ChannelParams::workload(3, NOTIFIER, 0);
    ce_rep.flags |= 1 << 6;
    assert_eq!(world.channel(TSG_CE, CH_CE_REP, &ce_rep).0, 0);
    let mut ce_sib = ChannelParams::workload(4, NOTIFIER, 0);
    ce_sib.flags |= 1 << 6;
    assert_eq!(world.channel(TSG_CE, CH_CE_SIB, &ce_sib).0, 0);
    assert_eq!(
        world
            .alloc(
                CH_CE_SIB,
                COPY_CE_SIB,
                channel::CLASS_COPY,
                &copy_params(0, 2)
            )
            .0,
        0
    );
    let ce_rep_before = world
        .node
        .classes
        .channels
        .channel(client, CH_CE_REP)
        .unwrap();
    assert!(!ce_rep_before.runlist_set && !ce_rep_before.context_bound);

    world.engine.take();
    assert_eq!(
        world.control(TSG_CE, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let ce_rep_after = world
        .node
        .classes
        .channels
        .channel(client, CH_CE_REP)
        .unwrap();
    assert_eq!(ce_rep_after.runlist, 5);
    assert!(ce_rep_after.runlist_set && ce_rep_after.bound && ce_rep_after.enabled);
    assert!(
        world.engine.log.iter().any(|e| e == "runlist-submit rl=5"),
        "expected copy runlist submit without context_bound: {:?}",
        world.engine.log
    );
}

#[test]
fn schedule_rollback_unbind_and_disable_failure_retains_flag_3b0_channel_until_recovery() {
    let mut world = World::new();
    world.engine.ce2_runlist = Some(5);
    let client = world.client;
    const TSG_H: u32 = 0x5c00_0110;
    const CH_A: u32 = 0x5c00_0111;
    const COPY_A: u32 = 0x5c00_0112;
    const CH_B: u32 = 0x5c00_0113;
    const CH_C: u32 = 0x5c00_0114;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    let ch_a_params = ChannelParams::workload(0, NOTIFIER, 0);
    assert_eq!(world.channel(TSG_H, CH_A, &ch_a_params).0, 0);
    assert_eq!(
        world
            .alloc(CH_A, COPY_A, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    // 1. Newly staged `flag_3b0` replacement `CH_B` fails runlist preparation AND fails
    //    `unbind` during rollback -> must keep `bound == true` so `channel_free` retains it
    //    as `retire_pending` without freeing its instance block until recovery succeeds.
    let mut ch_b_params = ChannelParams::workload(1, NOTIFIER, 0);
    ch_b_params.flags |= 1 << 6;
    assert_eq!(world.channel(TSG_H, CH_B, &ch_b_params).0, 0);
    let ch_b_id = world.id(CH_B);

    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.fail_extra = Some(("unbind", status::RESOURCE_LOST));
    world.engine.take();
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    let ch_b_after = world.node.classes.channels.channel(client, CH_B).unwrap();
    assert!(
        ch_b_after.bound && !ch_b_after.enabled && !ch_b_after.on_runlist,
        "failed rollback unbind must preserve bound=true on flag_3b0 channel"
    );

    // Freeing `CH_B` skips HW stop (`flag_3b0`) and must retain it as `retire_pending`
    // without calling `instance-free`.
    world.engine.fail = Some(("unbind", status::RESOURCE_LOST));
    world.engine.fail_extra = None;
    world.engine.take();
    assert_eq!(world.free(CH_B), 0);
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-free ")),
        "freeing flag_3b0 channel with failed rollback unbind must not free instance: {:?}",
        world.engine.log
    );

    // Recovery while `unbind` still fails must keep the instance retained.
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("unbind ch={ch_b_id:x}")),
        "expected deferred unbind retry: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-free ")),
        "deferred recovery must not free instance while unbind fails: {:?}",
        world.engine.log
    );

    // Once `unbind` succeeds, recovery unbinds and frees `CH_B`'s instance.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("unbind ch={ch_b_id:x}"))
            && world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with(&format!("instance-free ch={ch_b_id:x} "))),
        "recovery must unbind and free flag_3b0 instance once unbind succeeds: {:?}",
        world.engine.log
    );

    // 2. If rollback `disable` ALSO fails on a newly staged `flag_3b0` replacement `CH_C`,
    //    both `enabled` and `bound` remain set and deferred recovery disables before unbinding
    //    and freeing the instance.
    let mut ch_c_params = ChannelParams::workload(2, NOTIFIER, 0);
    ch_c_params.flags |= 1 << 6;
    assert_eq!(world.channel(TSG_H, CH_C, &ch_c_params).0, 0);
    let ch_c_id = world.id(CH_C);

    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.fail_extra = Some(("disable", status::RESOURCE_LOST));
    world.engine.take();
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    let ch_c_after = world.node.classes.channels.channel(client, CH_C).unwrap();
    assert!(
        ch_c_after.enabled && ch_c_after.bound,
        "failed rollback disable must keep enabled=true and bound=true"
    );

    world.engine.fail = Some(("disable", status::RESOURCE_LOST));
    world.engine.fail_extra = None;
    world.engine.take();
    assert_eq!(world.free(CH_C), 0);
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-free ")),
        "freeing flag_3b0 channel with failed rollback disable must not free instance: {:?}",
        world.engine.log
    );

    // Recovery while `disable` still fails must neither unbind nor free the instance.
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_c_id:x}")),
        "expected deferred disable retry: {:?}",
        world.engine.log
    );
    assert!(
        !world.engine.log.iter().any(|e| e.starts_with("unbind "))
            && !world
                .engine
                .log
                .iter()
                .any(|e| e.starts_with("instance-free ")),
        "deferred recovery must not unbind or free while disable fails: {:?}",
        world.engine.log
    );

    // Once `disable` succeeds, recovery disables, then unbinds, then frees the instance.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    let disable_pos = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("disable ch={ch_c_id:x}"))
        .expect("recovery must disable channel");
    let unbind_pos = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("unbind ch={ch_c_id:x}"))
        .expect("recovery must unbind channel");
    let free_pos = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with(&format!("instance-free ch={ch_c_id:x} ")))
        .expect("recovery must free channel instance");
    assert!(
        disable_pos < unbind_pos && unbind_pos < free_pos,
        "expected disable -> unbind -> instance-free order: {:?}",
        world.engine.log
    );
}

#[test]
fn schedule_retries_failed_rollback_disable_before_submit_only_retry() {
    let mut world = World::new();
    let client = world.client;
    const TSG_H: u32 = 0x5c00_2500;
    const CH_A: u32 = 0x5c00_2501;
    const TSG2_H: u32 = 0x5c00_2510;
    const CH_1: u32 = 0x5c00_2511;
    const CH_2: u32 = 0x5c00_2512;
    const TSG3_H: u32 = 0x5c00_2520;
    const CH_3: u32 = 0x5c00_2521;

    // 1. Single channel with `disables == 1` (e.g. after RC recovery):
    //    `[1, 0, 0]` consumes `disables` and enables the channel, then fails runlist prep and
    //    rollback `engine.disable` fails -> `enabled = true`, `rollback_disable_pending = true`,
    //    `disables = 1`. A subsequent `[1, 0, 1]` submit-only retry MUST confirm `engine.disable`
    //    before submitting and abort cleanly while `disable` keeps failing.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG_H, CH_A, &ChannelParams::workload(0, NOTIFIER, 0))
            .0,
        0
    );
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH_A, true));
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);
    let ch_a_id = world.id(CH_A);
    let ch_a_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_A)
        .unwrap()
        .instance
        .address;
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_a_inst, 31, 1)
        .is_some());
    {
        let ch = world.node.classes.channels.channel(client, CH_A).unwrap();
        assert_eq!(ch.disables, 1);
        assert!(!ch.enabled);
        assert!(!ch.rollback_disable_pending);
    }

    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.fail_extra = Some(("disable", status::TIMEOUT));
    world.engine.take();
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    {
        let ch = world.node.classes.channels.channel(client, CH_A).unwrap();
        assert_eq!(ch.disables, 1, "rollback must restore disable refcount");
        assert!(ch.enabled, "failed rollback disable leaves hw enabled");
        assert!(
            ch.rollback_disable_pending,
            "failed rollback disable must record rollback_disable_pending"
        );
        assert!(!ch.on_runlist);
    }

    // While `disable` still times out, `[1, 0, 1]` MUST fail without submitting the runlist.
    world.engine.fail = Some(("disable", status::TIMEOUT));
    world.engine.fail_extra = None;
    world.engine.take();
    assert_eq!(
        world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0,
        status::TIMEOUT.0
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_a_id:x}")),
        "submit-only retry must retry failed rollback disable: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-submit")),
        "failed disable retry must abort before submitting runlist: {:?}",
        world.engine.log
    );
    {
        let ch = world.node.classes.channels.channel(client, CH_A).unwrap();
        assert_eq!(ch.disables, 1);
        assert!(ch.enabled);
        assert!(ch.rollback_disable_pending);
        assert!(!ch.on_runlist);
    }

    // Once `disable` succeeds, `[1, 0, 1]` confirms disable BEFORE submitting, leaving
    // `enabled = false`, `rollback_disable_pending = false`, `disables = 1`.
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(world.control(TSG_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0, 0);
    let dis_pos = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("disable ch={ch_a_id:x}"))
        .expect("submit-only retry must confirm disable");
    let sub_pos = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with("runlist-submit"))
        .expect("submit-only retry must submit runlist after confirmed disable");
    assert!(
        dis_pos < sub_pos,
        "disable confirmation must precede runlist submission: {:?}",
        world.engine.log
    );
    {
        let ch = world.node.classes.channels.channel(client, CH_A).unwrap();
        assert_eq!(ch.disables, 1);
        assert!(!ch.enabled);
        assert!(!ch.rollback_disable_pending);
        assert!(ch.bound && ch.on_runlist);
    }

    // 2. Partial failure across 2 channels in one TSG: CH_1 disable succeeds while CH_2 times out;
    //    CH_1 clears `rollback_disable_pending`/`enabled`, CH_2 keeps it, runlist is NOT submitted,
    //    and once CH_2's fault clears the retry disables only CH_2 before submitting.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG2_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG2_H, CH_1, &ChannelParams::workload(1, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG2_H, CH_2, &ChannelParams::workload(2, NOTIFIER, 0))
            .0,
        0
    );
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH_1, true));
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH_2, true));
    let ch_1_id = world.id(CH_1);
    let ch_2_id = world.id(CH_2);
    assert_eq!(
        world.control(TSG2_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let ch_1_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_1)
        .unwrap()
        .instance
        .address;
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_1_inst, 31, 1)
        .is_some());

    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.fail_extra = Some(("disable", status::TIMEOUT));
    world.engine.take();
    assert_eq!(
        world.control(TSG2_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .rollback_disable_pending
    );
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_2)
            .unwrap()
            .rollback_disable_pending
    );

    world.engine.fail = None;
    world.engine.fail_extra = None;
    world.engine.fail_disable_channel = Some((ch_2_id, status::TIMEOUT));
    world.engine.take();
    assert_eq!(
        world.control(TSG2_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0,
        status::TIMEOUT.0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-submit")),
        "partial disable failure must not submit runlist: {:?}",
        world.engine.log
    );
    {
        let c1 = world.node.classes.channels.channel(client, CH_1).unwrap();
        let c2 = world.node.classes.channels.channel(client, CH_2).unwrap();
        assert!(!c1.enabled && !c1.rollback_disable_pending && c1.disables == 1);
        assert!(c2.enabled && c2.rollback_disable_pending && c2.disables == 1);
    }

    world.engine.fail_disable_channel = None;
    world.engine.take();
    assert_eq!(
        world.control(TSG2_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0,
        0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_1_id:x}")),
        "already-confirmed CH_1 must not be disabled twice: {:?}",
        world.engine.log
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_2_id:x}")),
        "pending CH_2 must be disabled before submit: {:?}",
        world.engine.log
    );
    {
        let c1 = world.node.classes.channels.channel(client, CH_1).unwrap();
        let c2 = world.node.classes.channels.channel(client, CH_2).unwrap();
        assert!(!c1.enabled && !c1.rollback_disable_pending && c1.disables == 1);
        assert!(!c2.enabled && !c2.rollback_disable_pending && c2.disables == 1);
    }

    // 3. Existing retry path is preserved when rollback `disable` succeeds cleanly.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG3_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG3_H, CH_3, &ChannelParams::workload(3, NOTIFIER, 0))
            .0,
        0
    );
    assert!(world
        .node
        .classes
        .channels
        .set_context_bound(client, CH_3, true));
    let ch_3_id = world.id(CH_3);
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let ch_3_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_3)
        .unwrap()
        .instance
        .address;
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_3_inst, 31, 1)
        .is_some());

    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.take();
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    {
        let c3 = world.node.classes.channels.channel(client, CH_3).unwrap();
        assert!(!c3.enabled && !c3.rollback_disable_pending && c3.disables == 1);
    }
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0,
        0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_3_id:x}")),
        "clean rollback must not emit an extra disable on submit-only retry: {:?}",
        world.engine.log
    );
}

#[test]
fn pending_rollback_disable_blocks_shared_runlist_image_until_confirmed() {
    let mut world = World::new();
    let client = world.client;
    const TSG1_H: u32 = 0x5c00_2600;
    const CH_1: u32 = 0x5c00_2601;
    const CE_1: u32 = 0x5c00_2602;
    const TSG2_H: u32 = 0x5c00_2610;
    const CH_2: u32 = 0x5c00_2611;
    const CE_2: u32 = 0x5c00_2612;
    const TSG3_H: u32 = 0x5c00_2620;
    const CH_3A: u32 = 0x5c00_2621;
    const CE_3A: u32 = 0x5c00_2623;
    const CH_3B: u32 = 0x5c00_2622;
    const CE_3B: u32 = 0x5c00_2624;

    // 1. Place CH_1 on runlist 2 (`ENGINE_COPY0 + 2`) with `disables == 1, on_runlist = true,
    //    enabled = false` via `[1, 0, 1]`, then trigger a failed `[1, 0, 0]` rollback whose
    //    `engine.disable` fails -> CH_1 keeps `on_runlist = true, enabled = true,
    //    rollback_disable_pending = true`.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG1_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG1_H, CH_1, &ChannelParams::workload(0, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_1, CE_1, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let ch_1_id = world.id(CH_1);
    let ch_1_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_1)
        .unwrap()
        .instance
        .address;
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_1_inst, 31, 1)
        .is_some());
    assert_eq!(
        world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0,
        0
    );
    let ch1_rl = world
        .node
        .classes
        .channels
        .channel(client, CH_1)
        .unwrap()
        .runlist;
    assert_eq!(ch1_rl, 2, "CH_1 must be bound to copy runlist 2");

    // Schedule sibling group TSG2 on the same runlist.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG2_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG2_H, CH_2, &ChannelParams::workload(1, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_2, CE_2, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG2_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_2)
            .unwrap()
            .runlist,
        2
    );

    // Fail runlist-begin + disable on TSG1 `[1, 0, 0]` -> CH_1 keeps `on_runlist = true` AND
    // `rollback_disable_pending = true`.
    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.fail_extra = Some(("disable", status::TIMEOUT));
    assert_eq!(
        world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    {
        let c1 = world.node.classes.channels.channel(client, CH_1).unwrap();
        assert!(c1.on_runlist && c1.enabled && c1.rollback_disable_pending && c1.disables == 1);
    }

    // (a) Direct shared image builder MUST refuse to build/submit while `rollback_disable_pending`
    //     is set on any `on_runlist` channel.
    world.engine.fail = Some(("disable", status::TIMEOUT));
    world.engine.fail_extra = None;
    world.engine.take();
    assert_eq!(
        world.node.classes.channels.submit_runlist_with_capacity(
            &mut world.engine,
            GPU,
            ch1_rl,
            64
        ),
        status::INVALID_STATE
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-begin")),
        "shared image builder must abort before runlist-begin: {:?}",
        world.engine.log
    );

    // (b) Timeslice update on sibling group TSG2 on the SAME runlist MUST retry `disable` on
    //     CH_1 and abort without submitting or updating timeslice while `disable` fails.
    let orig_ts = world
        .node
        .classes
        .channels
        .group(client, TSG2_H)
        .unwrap()
        .timeslice_us;
    let new_ts_bytes = 5000u64.to_le_bytes();
    world.engine.take();
    assert_eq!(
        world
            .control(TSG2_H, channel::CMD_SET_TIMESLICE, &new_ts_bytes)
            .0,
        status::TIMEOUT.0
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_1_id:x}")),
        "sibling timeslice update must attempt pending rollback disable: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-begin")),
        "sibling timeslice update must not build runlist while disable fails: {:?}",
        world.engine.log
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG2_H)
            .unwrap()
            .timeslice_us,
        orig_ts
    );

    // Once `disable` succeeds, TSG2's timeslice update confirms CH_1 disable BEFORE building
    // the runlist and completes cleanly!
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world
            .control(TSG2_H, channel::CMD_SET_TIMESLICE, &new_ts_bytes)
            .0,
        0
    );
    let dis_pos = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("disable ch={ch_1_id:x}"))
        .expect("sibling timeslice update must confirm pending disable");
    let begin_pos = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with("runlist-begin"))
        .expect("runlist must be built after disable confirms");
    assert!(dis_pos < begin_pos);
    {
        let c1 = world.node.classes.channels.channel(client, CH_1).unwrap();
        assert!(!c1.enabled && !c1.rollback_disable_pending && c1.disables == 1);
    }
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG2_H)
            .unwrap()
            .timeslice_us,
        5000
    );

    // 2. Retirement reap inside `schedule` (with `retiring_runlist` set) while a sibling
    //    `on_runlist` channel has `rollback_disable_pending = true`: reap refuses to submit while
    //    `disable` fails (returning BUSY_RETRY without building runlist), and once `disable`
    //    succeeds, reap confirms disable, finishes retirement, and `schedule` succeeds!
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG3_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG3_H, CH_3A, &ChannelParams::workload(2, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_3A, CE_3A, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    // Free CH_3A with preempt failing so TSG3 has `retiring_runlist = Some(ch1_rl)`.
    world.engine.fail = Some(("preempt", status::TIMEOUT));
    assert_eq!(world.free(CH_3A), 0);
    world.engine.fail = None;
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG3_H)
            .unwrap()
            .retiring_runlist,
        Some(ch1_rl)
    );
    let mut ch_3b_params = ChannelParams::workload(3, NOTIFIER, 0);
    ch_3b_params.flags |= 1 << 6;
    assert_eq!(world.channel(TSG3_H, CH_3B, &ch_3b_params).0, 0);
    assert_eq!(
        world
            .alloc(CH_3B, CE_3B, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );

    // Re-arm `rollback_disable_pending` on `on_runlist` CH_1.
    world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
    world.engine.fail_extra = Some(("disable", status::TIMEOUT));
    assert_eq!(
        world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::TIMEOUT.0
    );
    assert!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .rollback_disable_pending
    );

    // While `disable` still fails, scheduling TSG3 must NOT submit a runlist with CH_1 unconfirmed.
    world.engine.fail = Some(("disable", status::TIMEOUT));
    world.engine.fail_extra = None;
    world.engine.take();
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        channel::NV_ERR_BUSY_RETRY.0
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-begin")),
        "retirement reap must not build runlist while pending rollback disable fails: {:?}",
        world.engine.log
    );

    // Once `disable` succeeds, scheduling TSG3 confirms CH_1's disable inside retirement reap,
    // completes retirement, clears `retiring_runlist`, and schedules TSG3 without deadlocking!
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let reap_dis = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("disable ch={ch_1_id:x}"))
        .expect("retirement reap must confirm pending rollback disable on CH_1");
    let reap_begin = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with("runlist-begin"))
        .expect("retirement reap must build runlist after confirming disable");
    assert!(reap_dis < reap_begin);
    assert!(
        !world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .rollback_disable_pending
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .group(client, TSG3_H)
            .unwrap()
            .retiring_runlist,
        None
    );
}

#[test]
fn pending_rollback_disable_guards_join_ce_scrub_and_rc_recovery() {
    use super::channel::RunlistOwner as _;

    let mut world = World::new();
    let client = world.client;
    const TSG1_H: u32 = 0x5c00_2700;
    const CH_1: u32 = 0x5c00_2701;
    const CE_1: u32 = 0x5c00_2702;
    const TSG2_H: u32 = 0x5c00_2710;
    const CH_2A: u32 = 0x5c00_2711;
    const CE_2A: u32 = 0x5c00_2712;
    const CH_2B: u32 = 0x5c00_2713;
    const TSG3_H: u32 = 0x5c00_2720;
    const CH_3: u32 = 0x5c00_2721;
    const CE_3: u32 = 0x5c00_2722;
    const CH_4: u32 = 0x5c00_2731;

    // 1. Bind TSG1/CH_1 and TSG2/CH_2A to copy runlist 2 (`ENGINE_COPY0 + 2`).
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG1_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG1_H, CH_1, &ChannelParams::workload(0, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_1, CE_1, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let ch_1_id = world.id(CH_1);
    let ch_1_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_1)
        .unwrap()
        .instance
        .address;
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_1_inst, 31, 1)
        .is_some());
    assert_eq!(
        world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 1]).0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .runlist,
        2
    );

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG2_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG2_H, CH_2A, &ChannelParams::workload(1, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_2A, CE_2A, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG2_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    assert_eq!(
        world
            .node
            .classes
            .channels
            .channel(client, CH_2A)
            .unwrap()
            .runlist,
        2
    );

    let arm_pending_rollback = |world: &mut World| {
        world.engine.fail = Some(("runlist-begin", status::TIMEOUT));
        world.engine.fail_extra = Some(("disable", status::TIMEOUT));
        assert_eq!(
            world.control(TSG1_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
            status::TIMEOUT.0
        );
        world.engine.fail = Some(("disable", status::TIMEOUT));
        world.engine.fail_extra = None;
        assert!(
            world
                .node
                .classes
                .channels
                .channel(client, CH_1)
                .unwrap()
                .rollback_disable_pending
        );
    };

    // (a) Ordinary join into an already-active TSG2 on runlist 2 while CH_1's rollback disable
    //     fails MUST return the disable error BEFORE calling `instance-alloc` (no arena leak!).
    arm_pending_rollback(&mut world);
    world.engine.take();
    assert_eq!(
        world
            .channel(TSG2_H, CH_2B, &ChannelParams::workload(2, NOTIFIER, 0))
            .0,
        status::TIMEOUT.0
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_1_id:x}")),
        "join into active TSG must attempt pending rollback disable: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("instance-alloc")),
        "failed pre-join disable confirmation must abort before instance-alloc: {:?}",
        world.engine.log
    );
    assert!(world.node.classes.channels.channel(client, CH_2B).is_none());

    // Once disable recovers, the join confirms CH_1 disable BEFORE allocating CH_2B's instance
    // and submits the updated runlist cleanly.
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world
            .channel(TSG2_H, CH_2B, &ChannelParams::workload(2, NOTIFIER, 0))
            .0,
        0
    );
    let join_dis = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("disable ch={ch_1_id:x}"))
        .expect("join must confirm CH_1 rollback disable");
    let join_alloc = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with("instance-alloc"))
        .expect("join must allocate instance after disable confirms");
    assert!(join_dis < join_alloc);
    assert!(
        !world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .rollback_disable_pending
    );

    // (b) CE scrubber `RunlistOwner::submit_runlist` path retries pending rollback disables on
    //     runlist 2 before building the runlist image.
    arm_pending_rollback(&mut world);
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist(&mut world.engine, GPU, 2),
        status::TIMEOUT
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("disable ch={ch_1_id:x}")),
        "RunlistOwner::submit_runlist must retry pending rollback disable: {:?}",
        world.engine.log
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-begin")),
        "RunlistOwner::submit_runlist must abort before runlist-begin while disable fails: {:?}",
        world.engine.log
    );
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world
            .node
            .classes
            .channels
            .submit_runlist(&mut world.engine, GPU, 2),
        status::OK
    );
    let scrub_dis = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("disable ch={ch_1_id:x}"))
        .expect("RunlistOwner::submit_runlist must confirm pending disable");
    let scrub_begin = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with("runlist-begin"))
        .expect("RunlistOwner::submit_runlist must build runlist after disable confirms");
    assert!(scrub_dis < scrub_begin);
    assert!(
        !world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .rollback_disable_pending
    );

    // (c) RC recovery on a faulted TSG3/CH_3 on runlist 2 while CH_1's rollback disable fails
    //     skips rebuilding the runlist, marks CH_3 `runlist_removal_pending = true`, keeps CH_3's
    //     ChID and instance reserved across `free(CH_3)` until CH_1's disable recovers and a
    //     replacement runlist confirms removal.
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG3_H,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG3_H, CH_3, &ChannelParams::workload(3, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_3, CE_3, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG3_H, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let ch_3_id = world.id(CH_3);
    let ch_3_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_3)
        .unwrap()
        .instance
        .address;

    arm_pending_rollback(&mut world);
    // Fail ONLY sibling CH_1's disable so faulting CH_3 disables cleanly while CH_1's unconfirmed
    // rollback disable still blocks replacement runlist submission.
    world.engine.fail = None;
    world.engine.fail_disable_channel = Some((ch_1_id, status::TIMEOUT));
    world.engine.take();
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_3_inst, 31, 1)
        .is_some());
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with("runlist-begin")),
        "RC recovery must skip runlist rebuild while sibling disable fails: {:?}",
        world.engine.log
    );
    {
        let c3 = world.node.classes.channels.channel(client, CH_3).unwrap();
        assert!(
            !c3.enabled && c3.runlist_removal_pending && !c3.on_runlist && c3.bound,
            "RC recovery with skipped runlist rebuild must disable CH_3 yet keep it removal-pending and bound"
        );
    }

    // Freeing CH_3 while sibling disable still fails keeps its ChID and instance reserved as
    // `retire_pending` and MUST NOT free its instance or reuse `ch_3_id`.
    world.engine.take();
    assert_eq!(world.free(CH_3), 0);
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("instance-free ch={ch_3_id:x}"))),
        "freeing CH_3 with pending runlist removal must not free its instance: {:?}",
        world.engine.log
    );
    let mut ch4_params = ChannelParams::workload(4, NOTIFIER, 0);
    ch4_params.flags |= 1 << 6;
    assert_eq!(world.channel(TSG3_H, CH_4, &ch4_params).0, 0);
    assert_ne!(
        world.id(CH_4),
        ch_3_id,
        "faulted CH_3's ChID must stay reserved until replacement runlist confirms"
    );

    // Clear sibling disable failure, but inject a one-time `runlist-submit` failure first:
    // CH_1's pending disable confirms, yet CH_3 MUST remain retired (no unbind/instance-free)
    // until a subsequent retry successfully submits `runlist-submit rl=2`.
    world.engine.fail_disable_channel = None;
    world.engine.fail = Some(("runlist-submit", status::TIMEOUT));
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        !world
            .node
            .classes
            .channels
            .channel(client, CH_1)
            .unwrap()
            .rollback_disable_pending,
        "CH_1 pending disable should confirm before runlist-submit attempt"
    );
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e == &format!("unbind ch={ch_3_id:x}")
                || e.starts_with(&format!("instance-free ch={ch_3_id:x}"))),
        "failed runlist-submit must keep CH_3 retired without unbind or instance-free: {:?}",
        world.engine.log
    );

    // Retry once `runlist-submit` succeeds: `runlist-submit rl=2` MUST precede BOTH
    // `unbind ch={ch_3_id:x}` and `instance-free ch={ch_3_id:x}`.
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    let rc_submit = world
        .engine
        .log
        .iter()
        .position(|e| e == "runlist-submit rl=2")
        .expect("retirement recovery must submit replacement runlist rl=2");
    let rc_unbind = world
        .engine
        .log
        .iter()
        .position(|e| e == &format!("unbind ch={ch_3_id:x}"))
        .expect("retirement recovery must unbind CH_3 after replacement runlist submit");
    let rc_free = world
        .engine
        .log
        .iter()
        .position(|e| e.starts_with(&format!("instance-free ch={ch_3_id:x}")))
        .expect("retirement recovery must free CH_3 instance after replacement runlist submit");
    assert!(
        rc_submit < rc_unbind && rc_submit < rc_free,
        "runlist-submit rl=2 must precede both unbind and instance-free: {:?}",
        world.engine.log
    );
}

#[test]
fn rc_recovery_on_retired_instance_does_not_corrupt_sibling_retired_preempt_records() {
    let mut world = World::new();
    let client = world.client;
    const TSG_A: u32 = 0x5c00_2800;
    const CH_A: u32 = 0x5c00_2801;
    const CE_A: u32 = 0x5c00_2802;
    const TSG_B: u32 = 0x5c00_2810;
    const CH_B: u32 = 0x5c00_2811;
    const CE_B: u32 = 0x5c00_2812;

    // Schedule two distinct TSGs on runlist 2 (`TSG_A` with non-zero hw group_id and `TSG_B`).
    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_A,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG_A, CH_A, &ChannelParams::workload(0, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_A, CE_A, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_A, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_B,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG_B, CH_B, &ChannelParams::workload(1, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_B, CE_B, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(world.control(TSG_B, channel::CMD_SCHEDULE, &[1, 0, 0]).0, 0);

    let tsg_a_id = world.node.classes.channels.group(client, TSG_A).unwrap().id;
    let tsg_b_id = world.node.classes.channels.group(client, TSG_B).unwrap().id;
    assert_ne!(tsg_a_id, tsg_b_id);
    let ch_b_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_B)
        .unwrap()
        .instance
        .address;
    assert_ne!(tsg_b_id, 0, "CH_B must have non-zero saved TSG ID");

    // Retire BOTH channels with `preempt` failing so each retired record has `client == 0,
    // group == 0` AND its own distinct `pending_preempt_group` (`tsg_a_id` vs `tsg_b_id`).
    world.engine.fail = Some(("preempt", status::TIMEOUT));
    assert_eq!(world.free(CH_A), 0);
    assert_eq!(world.free(CH_B), 0);

    // Fault arrives on already-retired CH_B (`tsg_b_id != 0`) while preempt still fails: RC
    // recovery must preempt `tsg_b_id` (not fallback 0) and MUST NOT overwrite retired CH_A's
    // `pending_preempt_group` (`tsg_a_id`)!
    world.engine.take();
    let res = world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, ch_b_inst, 31, 1)
        .expect("RC recovery must locate retired instance");
    assert_eq!(res.1, tsg_b_id, "must use retired channel's saved group_id");
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("preempt group={tsg_b_id:x} wait=1"))),
        "RC on retired CH_B must preempt saved TSG {tsg_b_id:x}: {:?}",
        world.engine.log
    );

    // Clear preempt failure and run `recover_retired_channels`: BOTH `tsg_a_id` AND `tsg_b_id`
    // must be preempted cleanly before unbind/free (proving CH_A's saved group was preserved).
    world.engine.fail = None;
    world.engine.take();
    world
        .node
        .classes
        .channels
        .recover_retired_channels(&mut world.engine, GPU);
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("preempt group={tsg_a_id:x} wait=1"))),
        "retired CH_A must preserve its own pending_preempt_group tsg_a_id: {:?}",
        world.engine.log
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("preempt group={tsg_b_id:x} wait=1"))),
        "retired CH_B must still preempt tsg_b_id: {:?}",
        world.engine.log
    );
}

#[test]
fn retired_channel_unbind_only_fault_does_not_preempt_reused_tsg_and_live_pending_preempt_blocks_schedule(
) {
    // Part 1: A retired channel whose preemption already succeeded (waiting ONLY on unbind)
    // must NOT preempt a replacement TSG that later reused its hardware TSG ID if a late RC
    // fault arrives on the retired instance.
    let mut world = World::new();
    let client = world.client;
    const TSG_OLD: u32 = 0x51a0;
    const CH_OLD: u32 = 0x51a1;
    const CE_OLD: u32 = 0x51a2;
    const TSG_NEW: u32 = 0x51b0;
    const CH_NEW: u32 = 0x51b1;
    const CE_NEW: u32 = 0x51b2;

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_OLD,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG_OLD, CH_OLD, &ChannelParams::workload(0, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_OLD, CE_OLD, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG_OLD, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let old_tsg_id = world
        .node
        .classes
        .channels
        .group(client, TSG_OLD)
        .unwrap()
        .id;
    let old_ch_inst = world
        .node
        .classes
        .channels
        .channel(client, CH_OLD)
        .unwrap()
        .instance
        .address;

    // Retire CH_OLD with `unbind` failing (preempt succeeds cleanly, so `pending_preempt_group`
    // is `None`!), then free TSG_OLD so `old_tsg_id` is freed and reused by TSG_NEW while CH_OLD
    // remains retired awaiting unbind.
    world.engine.fail = Some(("unbind", status::TIMEOUT));
    assert_eq!(world.free(CH_OLD), 0);
    assert_eq!(world.free(TSG_OLD), 0);

    assert_eq!(
        world
            .alloc(
                DEVICE,
                TSG_NEW,
                channel::CLASS_GROUP,
                &group_params(0, SPACE, channel::ENGINE_COPY0 + 2),
            )
            .0,
        0
    );
    assert_eq!(
        world
            .channel(TSG_NEW, CH_NEW, &ChannelParams::workload(1, NOTIFIER, 0))
            .0,
        0
    );
    assert_eq!(
        world
            .alloc(CH_NEW, CE_NEW, channel::CLASS_COPY, &copy_params(0, 2))
            .0,
        0
    );
    assert_eq!(
        world.control(TSG_NEW, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0
    );
    let new_tsg_id = world
        .node
        .classes
        .channels
        .group(client, TSG_NEW)
        .unwrap()
        .id;
    assert_eq!(
        new_tsg_id, old_tsg_id,
        "replacement TSG must reuse freed hardware TSG ID"
    );

    // Late RC fault on retired CH_OLD (waiting only on unbind) must NOT preempt TSG_NEW!
    world.engine.take();
    let res = world.node.classes.channels.rc_recover_by_instance(
        &mut world.engine,
        &mut world.os,
        GPU,
        old_ch_inst,
        31,
        1,
    );
    assert!(res.is_some());
    assert!(
        !world.engine.log.iter().any(|e| e.starts_with("preempt ")),
        "unbind-only retired channel fault must never preempt replacement TSG: {:?}",
        world.engine.log
    );

    // Part 2: If live-group RC preemption fails, `TSG_NEW` cannot be re-scheduled while its
    // pending preemption remains unresolved (returns `BUSY_RETRY`), and once preemption succeeds
    // the retry clears the pending state and allows re-scheduling.
    let (new_ch_hw_id, new_ch_inst) = {
        let ch = world.node.classes.channels.channel(client, CH_NEW).unwrap();
        (ch.id, ch.instance.address)
    };
    world.engine.fail = Some(("preempt", status::TIMEOUT));
    assert!(world
        .node
        .classes
        .channels
        .rc_recover_by_instance(&mut world.engine, &mut world.os, GPU, new_ch_inst, 31, 1)
        .is_some());

    // Re-scheduling TSG_NEW while `preempt` still fails must return BUSY_RETRY without
    // binding or enabling the replacement channel (reaping retired channels on the shared
    // runlist is still allowed).
    world.engine.take();
    assert_eq!(
        world.control(TSG_NEW, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        status::BUSY_RETRY.0,
        "group with unresolved pending preemption must not re-schedule"
    );
    let bind_new = format!("bind ch={new_ch_hw_id:x}");
    let enable_new = format!("enable ch={new_ch_hw_id:x}");
    assert!(
        !world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&bind_new) || e.starts_with(&enable_new)),
        "refused schedule must not bind or enable replacement channel {new_ch_hw_id:#x}: {:?}",
        world.engine.log
    );

    // Once preemption clears, re-scheduling retries `preempt`, confirms it, and succeeds.
    world.engine.fail = None;
    world.engine.take();
    assert_eq!(
        world.control(TSG_NEW, channel::CMD_SCHEDULE, &[1, 0, 0]).0,
        0,
        "group must re-schedule cleanly once pending preemption confirms"
    );
    assert!(
        world
            .engine
            .log
            .iter()
            .any(|e| e.starts_with(&format!("preempt group={new_tsg_id:x} wait=1"))),
        "schedule must confirm pending preempt before re-staging: {:?}",
        world.engine.log
    );
}

#[test]
fn gm20x_32768_entry_root_in_64k_mode_agrees_between_switch_and_new_channel() {
    use crate::gpu::legacy_hal::chip::ChipId;
    use crate::gpu::legacy_hal::mmu_v1;

    let mut gm200 = World::bare();
    let mut facts = GpuFacts::new(0x1200_80a1, 0x17c8_10de, 0x0000_10de, 0xa1);
    facts.video = v100().facts.unwrap().video;
    facts.swept = true;
    facts.display_fuse = Some(DisplayFuse { jtag: 0xa, fuse: 0 });
    facts.ce = gpu::CeState::Loaded(CeMapping::default_for_arch([0x120, 0, 0xa1]).unwrap());
    gm200.node.gpus.set_facts(GPU, facts).unwrap();
    gm200.engine.maxwell_big_page_64k = true;
    let client = gm200.client;
    gm200.populate(client);
    gm200.compute_group(TSG, SHARE);

    // Oversized 32,768-entry VRAM root in 64 KiB engine mode.
    let root_addr = 0x0000_0001_2000_0000u64;
    let num_entries = 32_768u32;
    assert_eq!(
        gm200.node.classes.set_page_directory(
            client,
            SPACE,
            Some(PageDir {
                address: root_addr,
                entries: num_entries,
                sysmem: false,
            }),
        ),
        status::OK
    );

    // Encoding produced by the root-switch path (`uvm_set_page_directory`).
    let switch_big_64k = channel::gm20x_big_page_64k_for_entries(num_entries, true);
    assert!(switch_big_64k);
    let rewritten_pdb = mmu_v1::encode_inst_pdb(
        ChipId::Gm200,
        root_addr,
        mmu_v1::PdeAperture::VideoMemory,
        false,
        switch_big_64k,
        0,
        (1u64 << 40) - 1,
    );
    assert_ne!(
        rewritten_pdb.word_200 & (1 << 11),
        0,
        "rewritten GM20x channel in 64 KiB mode must set PDB bit 11"
    );

    // Newly constructed GM20x channel from the same 32,768-entry root must agree on bit 11.
    let mut gm200_params = ChannelParams::workload(0, NOTIFIER, SHARE);
    gm200_params.userd = 0;
    gm200_params.userd_offset = 0;
    assert_eq!(
        gm200
            .alloc(
                TSG,
                CH0,
                channel::CLASS_CHANNEL_MAXWELL,
                &gm200_params.bytes()
            )
            .0,
        0
    );
    let new_ch_inst = gm200
        .node
        .classes
        .channels
        .channel(client, CH0)
        .unwrap()
        .instance
        .address;
    let new_word_200 = gm200
        .engine
        .word(new_ch_inst, 0x200)
        .expect("GM200 PDB word 0x200 written");
    assert_eq!(
        new_word_200 & (1 << 11),
        rewritten_pdb.word_200 & (1 << 11),
        "new GM20x channel and rewritten channel must agree on PDB bit 11 for a 32,768-entry root"
    );

    // Explicit 8,192-entry root conflicts with 64 KiB mode and yields false (`128 KiB`),
    // while 32,768 entries in 128 KiB mode keeps bit 11 clear on both paths.
    assert!(!channel::gm20x_big_page_64k_for_entries(8_192, true));
    assert!(!channel::gm20x_big_page_64k_for_entries(num_entries, false));
}

/// The record of the original (`tools/check_rmapi_channel_binary.py`). Until that record
/// exists this only checks that the path is given.
#[test]
#[ignore = "needs NV_RS_RMAPI_CHANNEL_ORACLE (target/rmapi/original-rmapi-channel.txt)"]
fn compare_original_channel() {
    let path = std::env::var("NV_RS_RMAPI_CHANNEL_ORACLE").expect("NV_RS_RMAPI_CHANNEL_ORACLE");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.is_empty(), "{path} is empty");
    panic!(
        "the record at {path} exists but its replay is not written yet: see \
         rmapi-implementation-notes.md 11.8"
    );
}
