//! POSIX admission contracts in a dedicated test executable. A process-wide
//! creation mask must never leak to unrelated unit tests. Darwin shared
//! memory descriptors do not support the previous fchmod fixture.
#![cfg(all(unix, feature = "std"))]

use moirai_core::bytes::byte_size;
use moirai_core::ipc::{IpcError, SharedMemory, SharedQueue};
use std::{
    ffi::CString,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    sync::Mutex,
};

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

/// Serialize the constructors in this binary under libtest. Nextest
/// already isolates each case. Restore before any assertions or opens.
fn create<T>(build: impl FnOnce() -> Result<T, IpcError>) -> T {
    static MASK: Mutex<()> = Mutex::new(());
    struct Restore(libc::mode_t);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: still inside the serialized creation scope.
            unsafe { libc::umask(self.0) };
        }
    }
    let result = {
        let _lock = MASK.lock().expect("fixture creation lock");
        // SAFETY: this dedicated process only creates the synthetic
        // segments below. The guard restores the old mask on unwind.
        let _restore = Restore(unsafe { libc::umask(0) });
        build()
    };
    result.expect("create exclusive test segment")
}

fn inspect(name: &str) -> std::io::Result<libc::stat> {
    let name = CString::new(name).expect("valid segment name");
    // SAFETY: the CString is live and O_RDWR opens without creating.
    let raw = unsafe { libc::shm_open(name.as_ptr(), libc::O_RDWR, 0) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the successful open returns one new owned descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let mut status = std::mem::MaybeUninit::uninit();
    // SAFETY: fstat receives a live descriptor and writable stat storage.
    if unsafe { libc::fstat(fd.as_raw_fd(), status.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: fstat initialized the full record on success.
    Ok(unsafe { status.assume_init() })
}

fn verify_mode(name: &str, mode: u32) -> usize {
    let status = inspect(name).expect("the creator's segment is live");
    assert_eq!(u64::from(status.st_mode & 0o777), u64::from(mode));
    usize::try_from(status.st_size).expect("nonnegative segment length")
}

fn verify_cleanup(name: &str) {
    let Err(error) = inspect(name) else {
        panic!("creator drop must unlink the test segment");
    };
    assert_eq!(error.raw_os_error(), Some(libc::ENOENT));
}

#[test]
fn created_segments_are_owner_read_write_only() {
    let _trace = trace();
    let name = format!("/moi_{:x}_owner", std::process::id());
    let creator = tracing::info_span!("arrange")
        .in_scope(|| create(|| SharedMemory::create_sized(&name, byte_size(4096))));
    let status = tracing::info_span!("act").in_scope(|| inspect(&name).expect("live segment"));
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(status.st_mode & 0o777, 0o600);
        // SAFETY: get the effective identity of this process.
        assert_eq!(status.st_uid, unsafe { libc::geteuid() });
        drop(creator);
        verify_cleanup(&name);
    });
}

#[test]
fn create_with_mode_opt_in_round_trips_at_0600() {
    let _trace = trace();
    let name = format!("/moi_{:x}_explicit", std::process::id());
    let creator = tracing::info_span!("arrange").in_scope(|| {
        create(|| SharedMemory::create_with_mode_sized(&name, byte_size(4096), 0o600))
    });
    let opener = tracing::info_span!("act")
        .in_scope(|| SharedMemory::open_sized(&name, byte_size(4096)).expect("owner can open"));
    tracing::info_span!("assert").in_scope(|| {
        // SAFETY: neither handle writes during the shared borrow.
        assert_eq!(unsafe { opener.as_slice() }.len(), 4096);
        drop(opener);
        drop(creator);
        verify_cleanup(&name);
    });
}

#[test]
fn open_rejects_group_or_other_accessible_segments() {
    let _trace = trace();
    let name = format!("/moi_{:x}_raw", std::process::id());
    for mode in [0o640, 0o604, 0o666] {
        let creator = tracing::info_span!("arrange", mode).in_scope(|| {
            let creator =
                create(|| SharedMemory::create_with_mode_sized(&name, byte_size(4096), mode));
            assert!(verify_mode(&name, mode) >= 4096);
            creator
        });
        let result = tracing::info_span!("act")
            .in_scope(|| SharedMemory::open_sized(&name, byte_size(4096)));
        tracing::info_span!("assert").in_scope(|| {
            assert!(matches!(result, Err(IpcError::PermissionDenied)));
            drop(creator);
            verify_cleanup(&name);
        });
    }
}

#[test]
fn open_rejects_a_squatted_queue_segment() {
    let _trace = trace();
    let name = format!("/moi_{:x}_queue", std::process::id());
    // Use a real initialized queue so a header or capacity mismatch
    // cannot account for a refusal. Read the mapping extent from the OS.
    let (creator, total) = tracing::info_span!("arrange").in_scope(|| {
        let creator = create(|| SharedQueue::<u32>::create_with_mode(&name, 4, 0o666));
        let total = verify_mode(&name, 0o666);
        assert!(total > 0);
        (creator, total)
    });
    let (queue, memory) = tracing::info_span!("act").in_scope(|| {
        (
            SharedQueue::<u32>::open(&name, 4),
            SharedMemory::open_sized(&name, byte_size(total)),
        )
    });
    tracing::info_span!("assert").in_scope(|| {
        assert!(matches!(queue, Err(IpcError::PermissionDenied)));
        assert!(matches!(memory, Err(IpcError::PermissionDenied)));
        drop(creator);
        verify_cleanup(&name);
    });
}
