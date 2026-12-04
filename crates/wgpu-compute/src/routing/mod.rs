//! Routing-switch resolvers for the wgpu backend: every
//! env-named switch that steers the kernel ladder lives in
//! one of the modules below, split along the seams the
//! resolvers already drew in `crate::compute`.

pub mod flash_coopmat;
pub mod head_storage;
pub mod ladder_switches;
pub mod mmv_bands;
pub mod mmv_ceiling;
pub mod splitk;

pub use flash_coopmat::{
    COOPMAT_ENV, DEFAULT_COOPMAT, FLASH_STAGED_ENV, K23_MMQ_ENV,
};
pub use head_storage::{
    COOPMAT_V2_ENV, DEFAULT_COOPMAT_V2, DEFAULT_K21F_HEAD, K21F_HEAD_ENV, KV_F16_ENV,
};
pub use ladder_switches::{
    CHUNKED_GEMV_MAX_ROWS_ENV, DEFAULT_CHUNKED_GEMV_MAX_ROWS, K22_MMQ_ENV,
};
pub use mmv_ceiling::{
    DEFAULT_MMV_MAX_ROWS, DEFAULT_SMALL_BATCH_MAX_ROWS, DEFAULT_WIDE_MIN_ROWS, MMV_MAX_ROWS_ENV,
    SMALL_BATCH_MAX_ROWS_ENV, WIDE_MIN_ROWS_ENV,
};
pub use splitk::MMQ_SPLITK_ENV;
