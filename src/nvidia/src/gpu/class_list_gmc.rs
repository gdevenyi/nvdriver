//! `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` as the 615.71.09 CPU-RM answers it on an AD10x GPU run by GSP-RM
//! (`deviceCtrlCmdGpuGetClasslistV2_IMPL` -> `gpuGetClassList(pGpu, .., ENG_INVALID)`, device_ctrl.c,
//! gpu_resource_desc.c), from the chip's class database ([`super::class_db_615`]).
//!
//! What the RM removes from the database before anyone asks, for a GSP client (`IS_FW_CLIENT`):
//! * an engine with no engine state in CPU-RM keeps its classes only when `gpuCheckEngineWithOrderList_KERNEL`
//!   (gpu.c) says GSP-RM has it: GR0 always, other GR and CE instances when FIFO knows them (`kfifoCheckEngine`,
//!   the device info table), NVDEC / NVENC / NVJPEG / OFA when their bit is set in the static info's engine caps,
//!   KERNEL_DISPLAY always on a GSP client; an engine of the default branch (HDACODEC) is not supported. The
//!   removal is per engine instance (`gpuDeleteClassFromClassDBByEngTag`), so a class stays while one of its
//!   instances does;
//! * `NVA083_GRID_DISPLAYLESS` unless `gpuIsGridDisplaylessClassSupported` (GRID boards without display: never on
//!   the GeForce boards this path serves);
//! * `RM_USER_SHARED_DATA` only under vGPU (not here).
//!
//! The list then skips consecutive duplicates of a class id (the database keeps the instances of one class
//! together) and fails with INVALID_PARAM_STRUCT when it does not fit, the count still reported.

/// The engine descriptor of a class database entry; indexed engines carry their NV2080 engine type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eng {
    Gpu,
    KernelFifo,
    Dma,
    Bus,
    Sw,
    HdaCodec,
    KernelMemorySystem,
    KernelDisplay,
    ConfCompute,
    Gr(u32),
    Ce(u32),
    Nvdec(u32),
    Nvenc(u32),
    Nvjpeg(u32),
    Ofa(u32),
}

/// `NVA083_GRID_DISPLAYLESS`.
pub const GRID_DISPLAYLESS: u32 = 0xa083;
/// `NV2080_ENGINE_TYPE_GR0`.
const GR0: u32 = 1;
/// `NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE`.
pub const CLASSLIST_MAX: usize = 200;

/// What GSP-RM reported about the GPU's engines.
pub trait Engines {
    /// The engine of this NV2080 type is in FIFO's device info table (`kfifoCheckEngine`).
    fn in_fifo(&self, engine_type: u32) -> bool;
    /// The engine caps of the static info have the bit of this NV2080 engine type. The reference converts the
    /// caps to an RM-engine-type mask (`gpuGetRmEngineTypeCapMask`) and tests `RM_ENGINE_TYPE_NVDEC(i)` etc.;
    /// that conversion maps each NV2080 instance to its RM instance one to one, so testing the NV2080 bit of
    /// `NV2080_ENGINE_TYPE_NVDEC(i)` (the database's engine type) is the same test.
    fn in_caps(&self, engine_type: u32) -> bool;
}

/// Whether the RM keeps a database entry of `eng`.
pub fn kept(eng: Eng, engines: &impl Engines) -> bool {
    match eng {
        Eng::Gpu
        | Eng::KernelFifo
        | Eng::Dma
        | Eng::Bus
        | Eng::Sw
        | Eng::KernelMemorySystem
        | Eng::ConfCompute
        | Eng::KernelDisplay => true,
        Eng::HdaCodec => false,
        Eng::Gr(t) => t == GR0 || engines.in_fifo(t),
        Eng::Ce(t) => engines.in_fifo(t),
        Eng::Nvdec(t) | Eng::Nvenc(t) | Eng::Nvjpeg(t) | Eng::Ofa(t) => engines.in_caps(t),
    }
}

/// `gpuGetClassList(.., ENG_INVALID)` over `db` with the removals above, into `out`. Returns the number of
/// classes; `Err(count)` when they do not fit (INVALID_PARAM_STRUCT, `out` filled as far as it goes).
pub fn class_list(
    db: &[(u32, Eng)],
    engines: &impl Engines,
    out: &mut [u32],
) -> Result<usize, usize> {
    let max = out.len();
    class_list_into(db, engines, max, |i, class| out[i] = class)
}

/// [`class_list`] handing each class to `put(index, class)` (indices below `max`), for a caller that writes the
/// list straight into a parameter block.
pub fn class_list_into(
    db: &[(u32, Eng)],
    engines: &impl Engines,
    max: usize,
    mut put: impl FnMut(usize, u32),
) -> Result<usize, usize> {
    let mut count = 0usize;
    let mut last = 0u32;
    for &(class, eng) in db {
        if class == GRID_DISPLAYLESS || !kept(eng, engines) || class == last {
            continue;
        }
        if count < max {
            put(count, class);
        }
        count += 1;
        last = class;
    }
    if count > max {
        Err(count)
    } else {
        Ok(count)
    }
}

/// The class database of an AD10x chip by its PMC_BOOT_42 implementation (`0x190` architecture: AD102 0x2,
/// AD103 0x3, AD104 0x4, AD106 0x6, AD107 0x7), from the active driver profile (`crate::profile`).
pub fn ad10x_db(implementation: u32) -> Option<&'static [(u32, Eng)]> {
    let chip = 0x190 | implementation;
    crate::profile::current()
        .class_db
        .iter()
        .find(|c| c.chip_id == chip)
        .map(|c| c.classes)
}

#[cfg(test)]
#[path = "class_list_gmc_tests.rs"]
mod tests;
