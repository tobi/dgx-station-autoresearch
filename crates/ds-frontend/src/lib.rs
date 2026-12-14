//! Direct DeepSeek-V4.1 frontend: Responses API types, arena-backed hardcoded template
//! formatter (no template parser), streaming `<think>` + DSML parser, and tokenizer.

pub mod parser;
pub mod template;
pub mod tokenizer;
pub mod types;
pub mod vision;

pub use deepseek_recipe_encoding::RenderedPrompt;
pub use parser::{DeepSeekV41OutputParser, ParsedEvent, Thinking};
pub use template::{format_deepseek_v41_prompt, render_deepseek_v41_prompt};
pub use tokenizer::{DeepSeekTokenizer, IncrementalDecoder, SpecialTok};
pub use types::*;
pub use vision::{PreparedImage, decode_image_url, preprocess_image_bytes};
