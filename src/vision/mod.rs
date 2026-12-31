//! Multimodal image support: CLIP projector loading, image preprocessing, the Qwen3-VL encoder and prompt
//! position assignment.

pub mod image;
pub mod mmproj;
pub mod projector;
pub mod prompt;
pub mod video;

pub use image::{PreprocessedImage, Rgb, decode_bytes, decode_path, dimensions_from_bytes, image_dimensions, load_bytes, load_image, load_image_on_white, load_remote_bytes, smart_resize};
pub use mmproj::{ClipConfig, ClipModel, FfnKind, MergeKind, ProjectorKind, embedded, find_sibling, is_mmproj, validate_projection};
pub use projector::{audio, VisionProjector, encode_image, close_gpu, gpu_enabled, use_gpu};
pub use prompt::{ImageSpan, Prompt, expand_image, expand_images, feed_prompt, next_text_position};
pub use video::{VideoGroup, VideoInput, VideoSource, encode_video};
