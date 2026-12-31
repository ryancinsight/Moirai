//! Owner-only shared-memory segments: `create` must leave no group/other
//! bits behind, and `open` must refuse anything that carries them, or a local
//! user could read, tamper with or squat IPC segments. Raw `libc` calls below
//! forge the attacker's side; this module is Unix-only because POSIX shared
//! memory does not exist on Windows.

use std::ffi::CString;

use super::queue::{QUEUE_META_SIZE, SharedQueue};
use super::tests::segment_name;
use super::{IpcError, SharedMemory};

/// `shm_open` a live segment without creating it, for inspection.
unsafe fn attach_fd(name: &CString) -> libc::c_int {
    // SAFETY: `name` is NUL-terminated; no flags that create or truncate.
    unsafe { libc::shm_open(name.as_ptr(), libc::O_RDWR, 0) }
}

#[test]
fn created_segments_are_owner_read_write_only() {
    // `0o600` survives every umask that leaves owner access alone (a umask
    // only clears bits), so the created object must be exactly `0o600`.
    let name = segment_name();
    let _creator = SharedMemory::create(&name, 4096).expect("create must succeed");
    let c_name = CString::new(name).expect("generated names contain no interior NUL");

    // SAFETY: `attach_fd` opens the segment this test just created.
    let (mode, uid) = unsafe {
        let fd = attach_fd(&c_name);
        assert!(
            fd >= 0,
            "the created segment must be openable for inspection"
        );
        let mut status = core::mem::MaybeUninit::<libc::stat>::uninit();
        assert_eq!(libc::fstat(fd, status.as_mut_ptr()), 0);
        let status = status.assume_init();
        libc::close(fd);
        (status.st_mode & 0o777, status.st_uid)
    };
    assert_eq!(mode, 0o600, "created segments must be owner-only");
    assert_eq!(
        // SAFETY: reading the caller's own effective user id is infallible.
        uid,
        unsafe { libc::geteuid() },
        "created segments must belong to the creator"
    );
}

#[test]
fn create_with_mode_opt_in_round_trips_at_0600() {
    // The explicit opt-in with the default mode behaves exactly like `create`:
    // the segment opens for the creator.
    let name = segment_name();
    let creator = SharedMemory::create_with_mode(&name, 4096, 0o600).expect("explicit 0600 create");
    let opener = SharedMemory::open(&name, 4096).expect("open must succeed");
    // SAFETY: nothing writes the segment.
    assert_eq!(unsafe { opener.as_slice() }.len(), 4096);
    drop(creator);
}

/// Ensure `fd` carries at least one group/other permission bit.
///
/// On Linux and BSDs that support `fchmod` on POSIX shared-memory descriptors,
/// `fchmod(fd, 0o666)` overrides any restrictive process umask. On Darwin/XNU,
/// `pshm` descriptors reject `fchmod` with `EINVAL`; the caller must create
/// the object with `0o666` directly and we verify via `fstat` that group/other
/// bits survived the process umask.
unsafe fn ensure_group_or_other_accessible(fd: libc::c_int) {
    // SAFETY: `fd` is a valid open shared-memory descriptor owned by this test.
    let rc = unsafe { libc::fchmod(fd, 0o666) };
    if rc == 0 {
        return;
    }
    let err = std::io::Error::last_os_error();
    assert_eq!(
        err.raw_os_error(),
        Some(libc::EINVAL),
        "unexpected fchmod error on shared-memory descriptor: {err}"
    );
    let mut status = core::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `fd` is valid and `status` is a writable `stat` buffer.
    assert_eq!(unsafe { libc::fstat(fd, status.as_mut_ptr()) }, 0);
    // SAFETY: `fstat` succeeded above and initialized `status`.
    let mode = unsafe { status.assume_init() }.st_mode & 0o777;
    assert_ne!(
        mode & 0o077,
        0,
        "platform rejects fchmod on shm_open descriptors and process umask stripped all group/other bits (mode={mode:#o})"
    );
}

#[test]
fn open_rejects_group_or_other_accessible_segments() {
    // A segment carrying group/other bits — what `create` used to leave behind
    // under a permissive umask — must be refused even though its size is fine,
    // so the size check cannot be mistaken for an ownership check. Create with
    // `0o666` so Darwin (which rejects `fchmod` on `shm_open` descriptors with
    // `EINVAL`) still produces group/other bits, and pin via `fchmod` where
    // supported so a restrictive umask cannot launder them away.
    let name = segment_name();
    let _creator = SharedMemory::create_with_mode(&name, 4096, 0o666).expect("create must succeed");
    let c_name = CString::new(name).expect("generated names contain no interior NUL");

    // SAFETY: `attach_fd` opens the segment this test just created, and
    // `ensure_group_or_other_accessible` touches only that test object.
    unsafe {
        let fd = attach_fd(&c_name);
        assert!(fd >= 0, "the created segment must be openable for chmod");
        ensure_group_or_other_accessible(fd);
        libc::close(fd);
    }

    let result = SharedMemory::open(&c_name.to_string_lossy(), 4096);
    assert!(
        matches!(result, Err(IpcError::PermissionDenied)),
        "a group/other-accessible segment must be refused"
    );
}

#[test]
fn open_rejects_a_squatted_queue_segment() {
    // The squat: another local user pre-creates the predictable queue name
    // with a world-accessible mode and a plausible header (recorded capacity
    // at offset 8, after the 8-byte head). The size and capacity checks both
    // pass on it, so only the ownership check stands between the victim and
    // the attacker's object.
    let name = segment_name();
    let capacity = 4usize;
    let total = QUEUE_META_SIZE + capacity * core::mem::size_of::<u32>();
    let c_name = CString::new(name.clone()).expect("generated names contain no interior NUL");

    // SAFETY: every call below operates on the test's own fresh name with
    // checked lengths; the mapping is unmapped and the descriptor closed
    // before returning, and the name is unlinked at the end so no other test
    // — or a later run — can observe it.
    unsafe {
        let fd = libc::shm_open(
            c_name.as_ptr(),
            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
            0o666,
        );
        assert!(fd >= 0, "squat setup must create the segment");
        // Pin world-accessible bits where `fchmod` on shm fds is supported,
        // and verify group/other bits survived on platforms (Darwin) that
        // reject `fchmod` on `shm_open` descriptors with `EINVAL`.
        ensure_group_or_other_accessible(fd);
        assert_eq!(
            libc::ftruncate(fd, libc::off_t::try_from(total).expect("test size fits")),
            0
        );
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            total,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        assert!(ptr != libc::MAP_FAILED, "squat setup must map the segment");
        // Plausible header: zeroed head/tail, recorded capacity.
        let bytes = ptr as *mut u8;
        core::ptr::write_bytes(bytes, 0, total);
        core::ptr::write_unaligned(bytes.add(8) as *mut usize, capacity);
        assert_eq!(libc::munmap(ptr, total), 0);
        assert_eq!(libc::close(fd), 0);
    }

    let queue = SharedQueue::<u32>::open(&name, capacity);
    assert!(
        matches!(queue, Err(IpcError::PermissionDenied)),
        "opening a squatted queue segment must be refused"
    );
    let memory = SharedMemory::open(&name, total);
    assert!(
        matches!(memory, Err(IpcError::PermissionDenied)),
        "opening a squatted raw segment must be refused"
    );

    // SAFETY: `name` is the NUL-free test name created above.
    unsafe {
        libc::shm_unlink(c_name.as_ptr());
    }
}
