// crates/mid-geom/src/d3/shapes/mod.rs

pub mod aabb;
pub mod sphere;
pub mod capsule;
pub mod obb;

pub use aabb::AABB;
pub use sphere::Sphere;
pub use capsule::Capsule;
pub use obb::{capsule_intersects_aabb, OBB};
