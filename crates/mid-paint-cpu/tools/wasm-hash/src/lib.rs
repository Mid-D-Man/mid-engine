//! The golden hashes of `mid-paint-cpu`, exported for a wasm32 host.

#[path = "../../../tests/golden/scenes.rs"]
mod scenes;

/// How many scenes there are.
#[no_mangle]
pub extern "C" fn scene_count() -> u32 {
    scenes::HASHES.len() as u32
}

/// The hash of scene `i`, rendered here.
#[no_mangle]
pub extern "C" fn scene_hash(i: u32) -> u64 {
    let all = scenes::scenes();
    let (_, build) = all[i as usize];
    scenes::fnv1a(scenes::draw(&build()).0.bytes())
}

/// The pinned hash of scene `i`.
#[no_mangle]
pub extern "C" fn expected_hash(i: u32) -> u64 {
    scenes::HASHES[i as usize]
}

/// 1 when scene `i` must hash exactly the same on every target, 0 when it only
/// has to have a close signature (see `scenes::EXACT`).
#[no_mangle]
pub extern "C" fn scene_exact(i: u32) -> u32 {
    scenes::EXACT[i as usize] as u32
}

/// Component `k` of the signature of scene `i`, rendered here.
#[no_mangle]
pub extern "C" fn scene_sig(i: u32, k: u32) -> u64 {
    let all = scenes::scenes();
    let (_, build) = all[i as usize];
    scenes::signature(scenes::draw(&build()).0.bytes())[k as usize]
}

/// Component `k` of the pinned signature of scene `i`.
#[no_mangle]
pub extern "C" fn expected_sig(i: u32, k: u32) -> u64 {
    scenes::SIGNATURES[i as usize][k as usize]
}

/// How far component `k` of a signature may be from the pinned one, in parts
/// per million.
#[no_mangle]
pub extern "C" fn tolerance_ppm(k: u32) -> u32 {
    scenes::TOLERANCE_PPM[k as usize] as u32
}
