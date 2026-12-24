// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "DynamicBvh (bvh.rs)"
// ============================================================================
// crates/mid-geom/src/d3/bvh.rs
//! Dynamic AABB Bounding Volume Hierarchy (BVH) for broadphase collision
//! detection and accelerated spatial queries.
//!
//! Zero external dependencies, deterministic traversal order (fixed left/right
//! child order, caller sorts emitted pairs canonically by `(min_id, max_id)`),
//! and zero steady-state allocations when callers reuse scratch buffers.
//!
//! Modeled after Erin Catto's Box2D dynamic tree (fattened AABBs + surface-area
//! heuristic insertion + AVL-style tree rotations).

use mid_math::Vec3;

use crate::d3::shapes::AABB;

/// Sentinel index meaning "no node".
pub const NULL_NODE: u32 = u32::MAX;

/// Fatten factor applied to moving body AABBs so small motions avoid
/// triggering tree remove/reinsert every tick.
pub const DEFAULT_AABB_MARGIN: f32 = 0.10;

/// Velocity prediction multiplier used when inflating moving body AABBs.
pub const DEFAULT_VELOCITY_MULTIPLIER: f32 = 2.0;

/// A single node in the flat-array [`DynamicBvh`].
#[derive(Debug, Clone, Copy)]
pub struct BvhNode {
    /// Fattened world-space bounds (for leaves) or union of children (internal).
    pub aabb: AABB,
    /// User payload stored on leaves (typically a body index or entity slot).
    pub user_id: u32,
    /// Parent index or [`NULL_NODE`] for the root.
    pub parent: u32,
    /// Left child index (leaves store [`NULL_NODE`]).
    pub left: u32,
    /// Right child index (leaves store [`NULL_NODE`]).
    pub right: u32,
    /// Height in the tree (`0` for leaves, `-1` for free-list nodes).
    pub height: i32,
    /// Next node in the internal free list when `height == -1`.
    pub next_free: u32,
}

impl BvhNode {
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }

    fn empty(next_free: u32) -> Self {
        Self {
            aabb: AABB::ZERO,
            user_id: NULL_NODE,
            parent: NULL_NODE,
            left: NULL_NODE,
            right: NULL_NODE,
            height: -1,
            next_free,
        }
    }
}

/// Flat-array dynamic AABB tree with O(log n) insert, update, remove, and
/// overlap queries.
///
/// Designed for **zero steady-state heap allocations**: callers pass reusable
/// `stack: &mut Vec<u32>` and `out_pairs: &mut Vec<(u32, u32)>` buffers.
#[derive(Debug, Clone)]
pub struct DynamicBvh {
    nodes: Vec<BvhNode>,
    root: u32,
    free_list: u32,
    leaf_count: u32,
    margin: f32,
    velocity_multiplier: f32,
}

impl Default for DynamicBvh {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBvh {
    /// Creates an empty BVH with default AABB fattening parameters.
    pub fn new() -> Self {
        Self::with_params(DEFAULT_AABB_MARGIN, DEFAULT_VELOCITY_MULTIPLIER)
    }

    /// Creates an empty BVH with explicit fattening margin and velocity lead.
    pub fn with_params(margin: f32, velocity_multiplier: f32) -> Self {
        Self {
            nodes: Vec::new(),
            root: NULL_NODE,
            free_list: NULL_NODE,
            leaf_count: 0,
            margin: margin.max(0.0),
            velocity_multiplier: velocity_multiplier.max(0.0),
        }
    }

    /// Pre-allocates node capacity for `leaf_capacity` leaves (`~2n` nodes).
    pub fn reserve(&mut self, leaf_capacity: usize) {
        let target = leaf_capacity.saturating_mul(2);
        if self.nodes.len() < target {
            self.nodes.reserve(target - self.nodes.len());
        }
    }

    /// Clears all nodes while retaining allocated backing storage.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = NULL_NODE;
        self.free_list = NULL_NODE;
        self.leaf_count = 0;
    }

    /// Returns the number of live leaves stored in the tree.
    #[inline]
    pub fn leaf_count(&self) -> u32 {
        self.leaf_count
    }

    /// Returns the root node index or [`NULL_NODE`] when empty.
    #[inline]
    pub fn root(&self) -> u32 {
        self.root
    }

    /// Returns the node slice for debug rendering or diagnostics.
    #[inline]
    pub fn nodes(&self) -> &[BvhNode] {
        &self.nodes
    }

    /// Returns the fattened AABB stored on a live leaf handle.
    #[inline]
    pub fn fat_aabb(&self, proxy: u32) -> Option<AABB> {
        self.nodes
            .get(proxy as usize)
            .filter(|n| n.height == 0)
            .map(|n| n.aabb)
    }

    /// Inserts a leaf with `tight_aabb` and `user_id`, returning its proxy handle.
    pub fn insert(&mut self, tight_aabb: AABB, user_id: u32) -> u32 {
        let leaf = self.alloc_node();
        let pad = Vec3::splat(self.margin);
        self.nodes[leaf as usize].aabb = AABB::new(tight_aabb.min - pad, tight_aabb.max + pad);
        self.nodes[leaf as usize].user_id = user_id;
        self.nodes[leaf as usize].height = 0;
        self.nodes[leaf as usize].left = NULL_NODE;
        self.nodes[leaf as usize].right = NULL_NODE;
        self.leaf_count += 1;

        self.insert_leaf(leaf);
        leaf
    }

    /// Removes a previously inserted leaf proxy.
    pub fn remove(&mut self, proxy: u32) {
        debug_assert!(self.nodes[proxy as usize].is_leaf());
        self.remove_leaf(proxy);
        self.free_node(proxy);
        self.leaf_count = self.leaf_count.saturating_sub(1);
    }

    /// Updates a leaf proxy with a new tight AABB and displacement vector
    /// (`velocity * dt`). Returns `true` if the leaf had to be reinserted.
    pub fn update(&mut self, proxy: u32, tight_aabb: AABB, displacement: Vec3) -> bool {
        debug_assert!(self.nodes[proxy as usize].is_leaf());

        if self.nodes[proxy as usize].aabb.contains_aabb(tight_aabb) {
            return false;
        }

        let pad = Vec3::splat(self.margin);
        let mut min = tight_aabb.min - pad;
        let mut max = tight_aabb.max + pad;

        let d = displacement * self.velocity_multiplier;
        if d.x < 0.0 {
            min.x += d.x;
        } else {
            max.x += d.x;
        }
        if d.y < 0.0 {
            min.y += d.y;
        } else {
            max.y += d.y;
        }
        if d.z < 0.0 {
            min.z += d.z;
        } else {
            max.z += d.z;
        }

        self.remove_leaf(proxy);
        self.nodes[proxy as usize].aabb = AABB::new(min, max);
        self.insert_leaf(proxy);
        true
    }

    /// Queries all leaves whose fattened AABBs overlap `region`.
    /// Calls `visitor(user_id)` in deterministic depth-first order.
    pub fn query_aabb<F>(&self, region: &AABB, stack: &mut Vec<u32>, mut visitor: F)
    where
        F: FnMut(u32),
    {
        if self.root == NULL_NODE {
            return;
        }
        stack.clear();
        stack.push(self.root);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if !node.aabb.intersects_aabb(region) {
                continue;
            }
            if node.is_leaf() {
                visitor(node.user_id);
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
    }

    /// Emits all overlapping unique leaf pairs as canonically sorted
    /// `(min_user_id, max_user_id)` tuples, sorted and deduplicated so downstream
    /// narrowphase and solvers remain 100% deterministic.
    pub fn compute_overlap_pairs(
        &self,
        proxies: &[u32],
        stack: &mut Vec<u32>,
        out_pairs: &mut Vec<(u32, u32)>,
    ) {
        out_pairs.clear();
        if self.root == NULL_NODE {
            return;
        }

        for &proxy in proxies {
            let leaf = &self.nodes[proxy as usize];
            if leaf.height != 0 {
                continue;
            }
            let a_id = leaf.user_id;
            let a_box = leaf.aabb;

            stack.clear();
            stack.push(self.root);
            while let Some(idx) = stack.pop() {
                let node = &self.nodes[idx as usize];
                if !node.aabb.intersects_aabb(&a_box) {
                    continue;
                }
                if node.is_leaf() {
                    let b_id = node.user_id;
                    if a_id < b_id {
                        out_pairs.push((a_id, b_id));
                    }
                } else {
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
        }

        out_pairs.sort_unstable();
        out_pairs.dedup();
    }

    fn alloc_node(&mut self) -> u32 {
        if self.free_list != NULL_NODE {
            let idx = self.free_list;
            self.free_list = self.nodes[idx as usize].next_free;
            self.nodes[idx as usize] = BvhNode::empty(NULL_NODE);
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(BvhNode::empty(NULL_NODE));
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize] = BvhNode::empty(self.free_list);
        self.free_list = idx;
    }

    fn insert_leaf(&mut self, leaf: u32) {
        if self.root == NULL_NODE {
            self.root = leaf;
            self.nodes[leaf as usize].parent = NULL_NODE;
            return;
        }

        let leaf_aabb = self.nodes[leaf as usize].aabb;
        let leaf_area = leaf_aabb.surface_area();

        // SAH descent to pick best sibling.
        let mut idx = self.root;
        while !self.nodes[idx as usize].is_leaf() {
            let left = self.nodes[idx as usize].left;
            let right = self.nodes[idx as usize].right;
            let area = self.nodes[idx as usize].aabb.surface_area();

            let combined = self.nodes[idx as usize].aabb.merge(leaf_aabb);
            let combined_area = combined.surface_area();

            let cost_here = 2.0 * combined_area;
            let inheritance_cost = 2.0 * (combined_area - area);

            let left_node = &self.nodes[left as usize];
            let left_merged = left_node.aabb.merge(leaf_aabb).surface_area();
            let cost_left = if left_node.is_leaf() {
                left_merged + inheritance_cost
            } else {
                (left_merged - left_node.aabb.surface_area()) + inheritance_cost
            };

            let right_node = &self.nodes[right as usize];
            let right_merged = right_node.aabb.merge(leaf_aabb).surface_area();
            let cost_right = if right_node.is_leaf() {
                right_merged + inheritance_cost
            } else {
                (right_merged - right_node.aabb.surface_area()) + inheritance_cost
            };

            // Tie-break deterministically toward `left`.
            if cost_here < cost_left && cost_here < cost_right && cost_here <= cost_here + leaf_area {
                break;
            }
            idx = if cost_left <= cost_right { left } else { right };
        }

        let sibling = idx;
        let old_parent = self.nodes[sibling as usize].parent;
        let new_parent = self.alloc_node();
        self.nodes[new_parent as usize].parent = old_parent;
        self.nodes[new_parent as usize].aabb =
            self.nodes[sibling as usize].aabb.merge(leaf_aabb);
        self.nodes[new_parent as usize].height = self.nodes[sibling as usize].height + 1;
        self.nodes[new_parent as usize].left = sibling;
        self.nodes[new_parent as usize].right = leaf;

        self.nodes[sibling as usize].parent = new_parent;
        self.nodes[leaf as usize].parent = new_parent;

        if old_parent != NULL_NODE {
            if self.nodes[old_parent as usize].left == sibling {
                self.nodes[old_parent as usize].left = new_parent;
            } else {
                self.nodes[old_parent as usize].right = new_parent;
            }
        } else {
            self.root = new_parent;
        }

        self.refit_and_balance_up(new_parent);
    }

    fn remove_leaf(&mut self, leaf: u32) {
        if leaf == self.root {
            self.root = NULL_NODE;
            return;
        }

        let parent = self.nodes[leaf as usize].parent;
        let grand_parent = self.nodes[parent as usize].parent;
        let sibling = if self.nodes[parent as usize].left == leaf {
            self.nodes[parent as usize].right
        } else {
            self.nodes[parent as usize].left
        };

        if grand_parent != NULL_NODE {
            if self.nodes[grand_parent as usize].left == parent {
                self.nodes[grand_parent as usize].left = sibling;
            } else {
                self.nodes[grand_parent as usize].right = sibling;
            }
            self.nodes[sibling as usize].parent = grand_parent;
            self.free_node(parent);
            self.refit_and_balance_up(grand_parent);
        } else {
            self.root = sibling;
            self.nodes[sibling as usize].parent = NULL_NODE;
            self.free_node(parent);
        }
    }

    fn refit_and_balance_up(&mut self, mut idx: u32) {
        while idx != NULL_NODE {
            idx = self.balance(idx);
            let left = self.nodes[idx as usize].left;
            let right = self.nodes[idx as usize].right;
            self.nodes[idx as usize].height =
                1 + self.nodes[left as usize].height.max(self.nodes[right as usize].height);
            self.nodes[idx as usize].aabb =
                self.nodes[left as usize].aabb.merge(self.nodes[right as usize].aabb);
            idx = self.nodes[idx as usize].parent;
        }
    }

    fn balance(&mut self, i_a: u32) -> u32 {
        if self.nodes[i_a as usize].is_leaf() || self.nodes[i_a as usize].height < 2 {
            return i_a;
        }

        let i_b = self.nodes[i_a as usize].left;
        let i_c = self.nodes[i_a as usize].right;
        let bal = self.nodes[i_c as usize].height - self.nodes[i_b as usize].height;

        if bal > 1 {
            let i_f = self.nodes[i_c as usize].left;
            let i_g = self.nodes[i_c as usize].right;
            self.nodes[i_c as usize].left = i_a;
            self.nodes[i_c as usize].parent = self.nodes[i_a as usize].parent;
            self.nodes[i_a as usize].parent = i_c;

            let c_parent = self.nodes[i_c as usize].parent;
            if c_parent != NULL_NODE {
                if self.nodes[c_parent as usize].left == i_a {
                    self.nodes[c_parent as usize].left = i_c;
                } else {
                    self.nodes[c_parent as usize].right = i_c;
                }
            } else {
                self.root = i_c;
            }

            if self.nodes[i_f as usize].height > self.nodes[i_g as usize].height {
                self.nodes[i_c as usize].right = i_f;
                self.nodes[i_a as usize].right = i_g;
                self.nodes[i_g as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_b as usize].aabb.merge(self.nodes[i_g as usize].aabb);
                self.nodes[i_c as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(self.nodes[i_f as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_b as usize].height.max(self.nodes[i_g as usize].height);
                self.nodes[i_c as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_f as usize].height);
            } else {
                self.nodes[i_c as usize].right = i_g;
                self.nodes[i_a as usize].right = i_f;
                self.nodes[i_f as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_b as usize].aabb.merge(self.nodes[i_f as usize].aabb);
                self.nodes[i_c as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(self.nodes[i_g as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_b as usize].height.max(self.nodes[i_f as usize].height);
                self.nodes[i_c as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_g as usize].height);
            }
            return i_c;
        }

        if bal < -1 {
            let i_d = self.nodes[i_b as usize].left;
            let i_e = self.nodes[i_b as usize].right;
            self.nodes[i_b as usize].left = i_a;
            self.nodes[i_b as usize].parent = self.nodes[i_a as usize].parent;
            self.nodes[i_a as usize].parent = i_b;

            let b_parent = self.nodes[i_b as usize].parent;
            if b_parent != NULL_NODE {
                if self.nodes[b_parent as usize].left == i_a {
                    self.nodes[b_parent as usize].left = i_b;
                } else {
                    self.nodes[b_parent as usize].right = i_b;
                }
            } else {
                self.root = i_b;
            }

            if self.nodes[i_d as usize].height > self.nodes[i_e as usize].height {
                self.nodes[i_b as usize].right = i_d;
                self.nodes[i_a as usize].left = i_e;
                self.nodes[i_e as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_c as usize].aabb.merge(self.nodes[i_e as usize].aabb);
                self.nodes[i_b as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(self.nodes[i_d as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_c as usize].height.max(self.nodes[i_e as usize].height);
                self.nodes[i_b as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_d as usize].height);
            } else {
                self.nodes[i_b as usize].right = i_e;
                self.nodes[i_a as usize].left = i_d;
                self.nodes[i_d as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_c as usize].aabb.merge(self.nodes[i_d as usize].aabb);
                self.nodes[i_b as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(self.nodes[i_e as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_c as usize].height.max(self.nodes[i_d as usize].height);
                self.nodes[i_b as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_e as usize].height);
            }
            return i_b;
        }

        i_a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_matches_brute_force_pairs() {
        let boxes = [
            AABB::from_center_half_extents(Vec3::new(0.0, 0.0, 0.0), Vec3::splat(1.0)),
            AABB::from_center_half_extents(Vec3::new(1.5, 0.0, 0.0), Vec3::splat(1.0)),
            AABB::from_center_half_extents(Vec3::new(5.0, 0.0, 0.0), Vec3::splat(0.5)),
            AABB::from_center_half_extents(Vec3::new(5.4, 0.2, 0.0), Vec3::splat(0.5)),
            AABB::from_center_half_extents(Vec3::new(-3.0, 2.0, 0.0), Vec3::splat(0.75)),
        ];

        let mut bvh = DynamicBvh::with_params(0.0, 0.0);
        let mut proxies = Vec::new();
        for (i, b) in boxes.iter().enumerate() {
            proxies.push(bvh.insert(*b, i as u32));
        }

        let mut stack = Vec::new();
        let mut bvh_pairs = Vec::new();
        bvh.compute_overlap_pairs(&proxies, &mut stack, &mut bvh_pairs);

        let mut brute = Vec::new();
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                if boxes[i].intersects_aabb(&boxes[j]) {
                    brute.push((i as u32, j as u32));
                }
            }
        }
        assert_eq!(bvh_pairs, brute);
    }

    #[test]
    fn bvh_update_keeps_overlapping_pair() {
        let mut bvh = DynamicBvh::new();
        let p0 = bvh.insert(
            AABB::from_center_half_extents(Vec3::ZERO, Vec3::splat(0.5)),
            0,
        );
        let p1 = bvh.insert(
            AABB::from_center_half_extents(Vec3::new(4.0, 0.0, 0.0), Vec3::splat(0.5)),
            1,
        );

        let mut stack = Vec::new();
        let mut pairs = Vec::new();
        bvh.compute_overlap_pairs(&[p0, p1], &mut stack, &mut pairs);
        assert!(pairs.is_empty());

        bvh.update(
            p1,
            AABB::from_center_half_extents(Vec3::new(0.8, 0.0, 0.0), Vec3::splat(0.5)),
            Vec3::new(-0.2, 0.0, 0.0),
        );
        bvh.compute_overlap_pairs(&[p0, p1], &mut stack, &mut pairs);
        assert_eq!(pairs, vec![(0, 1)]);
    }
}
