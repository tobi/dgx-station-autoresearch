//! DeepSeek-V4.1-Flash-1214 inference engine: prefix-cached paged MLA KV allocator,
//! GB300 SM103 GPU model runner, and continuous-batching scheduler.

pub mod alined;
pub mod dspark_control;
pub mod image_prefix;
pub mod kv_block;
pub mod kv_cache;
pub mod lane;
pub mod metrics;
pub mod model;
pub mod nums;
pub mod prefix_policy;
pub mod scheduler;
pub mod structured;
pub mod suffix_draft;
pub mod trace_dump;
pub mod vision;

pub use kv_block::{Effect, Event, FreeList, Phase, State, perform, step};
pub use kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, PrefixHash};
pub use ds_cuda::{NumaNodeMemInfo, read_numa_node_meminfo};
pub use metrics::{
    BootDiagnostics, Degradation, DegradationSeverity, EngineMetrics,
    evaluate_degradations_with_numa,
};
pub use model::{GB300_ACTUAL_MAX_CONTEXT_TOKENS, Gb300ModelRunner, MAX_RUNNER_TOKENS};
pub use scheduler::{
    EngineHandle, EngineMode, GenerationRequest, RequestStats, StreamEvent,
    actual_max_context_tokens, available_output_tokens, validate_admission_bounds,
};
pub use trace_dump::{
    StepTraceEvent, TraceToggleResult, active_trace_dir, is_trace_active, record_engine_step,
    record_http_request, toggle_trace_capture, trace_elapsed_ms,
};
pub use vision::{EncodedImage, VisionState};
