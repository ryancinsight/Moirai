//! OS shared-memory segments: POSIX `shm_open`/`mmap` and Win32 file mappings.
//!
//! [`SharedMemory`] owns one mapping of `size` bytes at `ptr`, valid until
//! `Drop` unmaps it. It is the raw substrate under
//! [`SharedQueue`](super::SharedQueue); the two contracts below are what make
//! its safe API sound.
//!
//! # Every mapped byte must be backed
//!
//! `as_slice`/`as_mut_slice` build a slice of exactly `size` bytes, so all of
//! them have to be backed. Two independent things can leave the mapping short,
//! and either one raises `SIGBUS` on first touch inside those safe accessors.
//!
//! ## The object must be at least `size` bytes
//!
//! The two platforms differ in who enforces that, and the difference is why
//! `open` is written the way it is:
//!
//! - **Windows** enforces it. `MapViewOfFile` requires the requested view to lie
//!   within the mapping object, and fails otherwise, so an oversized `open` is
//!   rejected by the OS.
//! - **POSIX does not.** `mmap` accepts a length running past the end of the
//!   object; the pages beyond it simply are not backed. `open` therefore
//!   `fstat`s the descriptor and rejects a segment smaller than `size` itself —
//!   without that check a caller could open an existing segment under a
//!   too-large `size` and get a slice that faults on read. `create` needs no
//!   such check because its `ftruncate` sets the object to exactly `size`.
//!
//! The POSIX check reads the size from the descriptor it goes on to map, so it
//! cannot be defeated by re-resolving the name. It does not cover a process that
//! *shrinks* the object with `ftruncate` after the check — an act that already
//! invalidates every existing mapping of that segment, and which POSIX gives no
//! way to exclude.
//!
//! ## The object's pages must exist
//!
//! A correctly sized object is not automatically a backed one. Linux puts POSIX
//! shared memory on tmpfs, where `ftruncate` sets the length and nothing else:
//! the pages stay sparse and are allocated on first touch. A segment can pass
//! every size check above and still fault, when tmpfs — or the RAM and swap
//! behind it — cannot produce a page at the moment one is written.
//!
//! `create` closes that by asking for the store up front with `posix_fallocate`,
//! so a segment too large to back is refused at creation with the kernel's
//! `ENOSPC` rather than killing whichever process later writes it. That is a
//! Linux guarantee rather than a POSIX one; `reserve_backing_store` documents
//! what the other Unix targets do and do not get. `open` needs no counterpart,
//! since it maps an object whose creator already reserved it.
//!
//! # Names are created exclusively
//!
//! `create` fails with [`IpcError::AlreadyExists`] when the name is taken, on
//! both platforms. A second `create` would otherwise `ftruncate` a live POSIX
//! object to its own size and shrink every mapping already open on it, and a
//! Win32 create would silently attach to the existing object at *its* size.
//! `open` is the only way to reach an existing name.
//!
//! # Cross-process aliasing is the caller's contract
//!
//! A segment is shared by construction: another process holding the same name
//! may write it at any time. `&[u8]` and `&mut [u8]` promise Rust that no such
//! concurrent write happens, and no OS primitive here can enforce that. Two
//! handles in one process are the same hazard: they map the same pages through
//! addresses the borrow checker cannot relate. The accessors are therefore
//! `unsafe fn`s whose caller must uphold the contract — be the only party
//! touching the bytes for the borrow, or coordinate externally.
//! [`SharedQueue`](super::SharedQueue) is the coordinated wrapper: it never hands
//! out a slice, reaching the bytes through raw pointers with the atomic head/tail
//! protocol in its metadata header instead.
//!
//! Ownership is separate from mapping: `owner` records who created the segment,
//! so only the creator `shm_unlink`s the name on drop. Every handle unmaps its
//! own view and closes its own descriptor regardless.

use super::error::{IpcError, last_os_error};
use crate::bytes::{ByteSize, byte_count};
use core::slice;

#[cfg(unix)]
use super::backing_store::reserve_backing_store;
#[cfg(unix)]
use std::os::unix::io::RawFd;

/// Raw Win32 file-mapping bindings
#[cfg(windows)]
mod win {
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    pub const INVALID_HANDLE_VALUE: usize = usize::MAX;
    pub const ERROR_ALREADY_EXISTS: i32 = 183;

    // SAFETY: Signatures match the Win32 `kernel32` file-mapping C ABI from
    // the Windows SDK; all callers validate handles, pointers, and byte spans
    // before invoking these foreign functions.
    unsafe extern "system" {
        pub fn CreateFileMappingW(
            file: usize,
            attributes: *mut core::ffi::c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> usize;
        pub fn OpenFileMappingW(desired_access: u32, inherit: i32, name: *const u16) -> usize;
        pub fn MapViewOfFile(
            mapping: usize,
            desired_access: u32,
            offset_high: u32,
            offset_low: u32,
            size: usize,
        ) -> *mut core::ffi::c_void;
        pub fn UnmapViewOfFile(address: *const core::ffi::c_void) -> i32;
        pub fn CloseHandle(handle: usize) -> i32;
        pub fn SetLastError(code: u32);
    }

    pub fn wide_name(name: &str) -> Vec<u16> {
        name.trim_start_matches('/')
            .encode_utf16()
            .chain(core::iter::once(0))
            .collect()
    }
}

/// Shared memory segment for zero-copy IPC
pub struct SharedMemory {
    /// Memory-mapped region
    pub(crate) ptr: *mut u8,
    /// Size of the shared memory
    pub(crate) size: usize,
    /// File descriptor (Unix) or handle (Windows)
    #[cfg(unix)]
    fd: RawFd,
    #[cfg(windows)]
    handle: usize,
    /// Whether this instance owns the memory
    #[cfg_attr(windows, allow(dead_code))]
    owner: bool,
    /// Name of the segment (Unix only, to allow `shm_unlink` on drop)
    #[cfg(unix)]
    name: Option<std::ffi::CString>,
}

/// Default POSIX creation mode: owner read/write only. A umask only clears
/// bits, so `0o600` reaches the object intact; only the explicit
/// [`SharedMemory::create_with_mode_sized`] opt-in adds group/other bits.
#[cfg(unix)]
const DEFAULT_SEGMENT_MODE: u32 = 0o600;

#[cfg(unix)]
fn unix_mapping_length(size: usize) -> Result<libc::off_t, IpcError> {
    if size == 0 {
        return Err(IpcError::InvalidArgument);
    }

    libc::off_t::try_from(size).map_err(|_| IpcError::InvalidArgument)
}

// SAFETY: the mapping is process-wide, not thread-owned — `ptr` stays valid on
// any thread for the lifetime of this handle, and neither the descriptor nor the
// handle is thread-affine. `Send` therefore moves a still-valid mapping.
unsafe impl Send for SharedMemory {}

// SAFETY: `&SharedMemory` reaches the bytes only through the `unsafe fn`
// `as_slice`, whose caller vouches that no other handle writes the segment, so
// sharing the handle across threads adds no access the caller has not already
// taken responsibility for. `SharedQueue` reads and writes through raw pointers
// under its own atomic protocol.
unsafe impl Sync for SharedMemory {}

impl SharedMemory {
    /// Create a new shared memory segment, visible only to the creating user.
    ///
    /// The object is created mode `0o600`, so no other user can read or write
    /// it however permissive the umask is. [`SharedMemory::open_sized`] refuses any
    /// segment that is not owned by the current effective user or that carries
    /// group/other permission bits, which is what stops another local user
    /// from pre-creating (squatting) a predictable queue name and then reading
    /// or injecting everything sent to it.
    ///
    /// Sizes the object with `ftruncate` and then reserves its backing store, so
    /// a segment larger than the store can hold fails here — as the kernel's
    /// `ENOSPC` — instead of raising `SIGBUS` in whichever process first writes
    /// an unbacked page. `reserve_backing_store` covers the Unix targets that
    /// cannot make that reservation.
    #[cfg(unix)]
    pub(crate) fn create_bytes(name: &str, size: usize) -> Result<Self, IpcError> {
        Self::create_with_mode_bytes(name, size, DEFAULT_SEGMENT_MODE)
    }

    /// Create a new shared memory segment with an explicit POSIX mode.
    ///
    /// This is the opt-in for callers that manage access out of band (for
    /// example a broker that hands the name to a known peer and polices reads
    /// itself). Only the low nine bits of `mode` reach `shm_open`; the umask
    /// still applies on top of them. Note that [`SharedMemory::open_sized`] only
    /// attaches to segments owned by the current effective user with no
    /// group/other permission bits, so a segment created with such bits set
    /// cannot be reopened through `open` — by design, since widening the mode
    /// reopens the squatting and eavesdropping attacks `create` closes.
    #[cfg(unix)]
    pub(crate) fn create_with_mode_bytes(
        name: &str,
        size: usize,
        mode: u32,
    ) -> Result<Self, IpcError> {
        use std::ffi::CString;

        let mapping_length = unix_mapping_length(size)?;
        let c_name = CString::new(name).map_err(|_| IpcError::InvalidArgument)?;

        // SAFETY: `c_name` is NUL-terminated, `mapping_length` is positive and
        // representable as `off_t`, and every failed descriptor/mapping path is
        // closed before returning. The successful mapping owns `size` bytes
        // until `Drop` unmaps it.
        unsafe {
            use std::ptr::null_mut;
            let fd = libc::shm_open(
                c_name.as_ptr(),
                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                mode & 0o777,
            );

            if fd < 0 {
                return Err(match last_os_error() {
                    IpcError::SystemError(libc::EEXIST) => IpcError::AlreadyExists,
                    other => other,
                });
            }

            if libc::ftruncate(fd, mapping_length) < 0 {
                let error = last_os_error();
                libc::close(fd);
                libc::shm_unlink(c_name.as_ptr());
                return Err(error);
            }

            if let Err(error) = reserve_backing_store(fd, mapping_length) {
                // Unlike the paths around it, this one has to take the name down
                // with the descriptor. What it would otherwise leave behind is
                // precisely the trap the reservation exists to remove: an object
                // of exactly `size` bytes, which `open`'s `fstat` check waves
                // through, over pages the store was just proven unable to hold.
                libc::close(fd);
                libc::shm_unlink(c_name.as_ptr());
                return Err(error);
            }

            let ptr = libc::mmap(
                null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );

            if ptr == libc::MAP_FAILED {
                let error = last_os_error();
                libc::close(fd);
                libc::shm_unlink(c_name.as_ptr());
                return Err(error);
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                fd,
                owner: true,
                name: Some(c_name),
            })
        }
    }

    /// Open an existing shared memory segment.
    ///
    /// Fails with [`IpcError::InvalidArgument`] if the segment is smaller than
    /// `size`. `mmap` accepts a length past the end of the object, but the pages
    /// beyond it are not backed: reading them raises `SIGBUS`, so an unchecked
    /// mapping would hand out an `as_slice` that faults instead of reading.
    ///
    /// Fails with [`IpcError::PermissionDenied`] for a segment owned by
    /// another user or carrying group/other bits — otherwise a local user
    /// could squat a predictable queue name and read or inject its messages.
    #[cfg(unix)]
    pub(crate) fn open_bytes(name: &str, size: usize) -> Result<Self, IpcError> {
        use std::ffi::CString;

        let mapping_length = unix_mapping_length(size)?;
        let c_name = CString::new(name).map_err(|_| IpcError::InvalidArgument)?;

        // SAFETY: `c_name` is NUL-terminated and `mapping_length` is positive and
        // representable as `off_t`. The descriptor is closed on every failure
        // path, and the mapping is only kept once `fstat` proves the object
        // covers all `size` bytes.
        unsafe {
            use std::ptr::null_mut;
            let fd = libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0);

            if fd < 0 {
                return Err(last_os_error());
            }

            let mut segment = core::mem::MaybeUninit::<libc::stat>::uninit();
            if libc::fstat(fd, segment.as_mut_ptr()) < 0 {
                let error = last_os_error();
                libc::close(fd);
                return Err(error);
            }

            // `fstat` succeeded, so the OS initialized the struct. Ownership
            // and mode are read from the mapped descriptor itself, so no
            // re-resolution (or attacker name swap) can intervene. A segment
            // owned by another user, or reachable by group/other, is refused:
            // `create` makes `0o600` segments, so this rejects no legitimate
            // peer and stops squatted objects at the size check's blind spot.
            let status = segment.assume_init();
            if status.st_size < mapping_length {
                libc::close(fd);
                return Err(IpcError::InvalidArgument);
            }
            if status.st_uid != libc::geteuid() || status.st_mode & 0o077 != 0 {
                libc::close(fd);
                return Err(IpcError::PermissionDenied);
            }

            let ptr = libc::mmap(
                null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );

            if ptr == libc::MAP_FAILED {
                let error = last_os_error();
                libc::close(fd);
                return Err(error);
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                fd,
                owner: false,
                name: None,
            })
        }
    }

    /// Create a new shared memory segment
    #[cfg(windows)]
    pub(crate) fn create_bytes(name: &str, size: usize) -> Result<Self, IpcError> {
        if size == 0 {
            return Err(IpcError::InvalidArgument);
        }
        let wide = win::wide_name(name);

        // justification: Win32 `CreateFileMappingW` takes the mapping size as a
        // (high DWORD, low DWORD) pair. `size_high` carries the top 32 bits and
        // `size_low` the bottom 32; the `as u32` truncation on `size_low` is the
        // API contract, not a lossy conversion.
        #[allow(clippy::cast_possible_truncation)]
        let size_low = size as u32;
        let size_high = (size as u64 >> 32) as u32;
        // SAFETY: `wide` is a NUL-terminated UTF-16 name that outlives the call,
        // and the size pair describes `size` bytes. The handle is closed if the
        // view fails to map, so no failure path leaks it.
        unsafe {
            // Clear the last-error slot so a stale `ERROR_ALREADY_EXISTS` from an
            // earlier call cannot be mistaken for this one's answer.
            win::SetLastError(0);
            let handle = win::CreateFileMappingW(
                win::INVALID_HANDLE_VALUE,
                core::ptr::null_mut(),
                win::PAGE_READWRITE,
                size_high,
                size_low,
                wide.as_ptr(),
            );
            if handle == 0 {
                return Err(last_os_error());
            }

            // `CreateFileMappingW` succeeds on an existing name and hands back
            // the live object at its own size, reporting the fact only through
            // the last-error code. Read it before any other call resets it.
            if matches!(
                last_os_error(),
                IpcError::SystemError(win::ERROR_ALREADY_EXISTS)
            ) {
                win::CloseHandle(handle);
                return Err(IpcError::AlreadyExists);
            }

            let ptr = win::MapViewOfFile(handle, win::FILE_MAP_ALL_ACCESS, 0, 0, size);
            if ptr.is_null() {
                let error = last_os_error();
                win::CloseHandle(handle);
                return Err(error);
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                handle,
                owner: true,
            })
        }
    }

    /// Open an existing shared memory segment
    #[cfg(windows)]
    pub(crate) fn open_bytes(name: &str, size: usize) -> Result<Self, IpcError> {
        if size == 0 {
            return Err(IpcError::InvalidArgument);
        }
        let wide = win::wide_name(name);

        // SAFETY: `wide` is a NUL-terminated UTF-16 name that outlives the call.
        // `MapViewOfFile` rejects a view larger than the mapping object, so a
        // successful return proves all `size` bytes are backed; the handle is
        // closed on the failure path.
        unsafe {
            let handle = win::OpenFileMappingW(win::FILE_MAP_ALL_ACCESS, 0, wide.as_ptr());
            if handle == 0 {
                return Err(last_os_error());
            }

            let ptr = win::MapViewOfFile(handle, win::FILE_MAP_ALL_ACCESS, 0, 0, size);
            if ptr.is_null() {
                let error = last_os_error();
                win::CloseHandle(handle);
                return Err(error);
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                handle,
                owner: false,
            })
        }
    }

    /// Get a slice of the shared memory.
    ///
    /// # Safety
    ///
    /// For as long as the returned slice lives, no other handle to this segment
    /// -- in this process or another -- may write it. A second handle maps the
    /// same pages through an address the borrow checker cannot connect to this
    /// one, so the exclusion is the caller's to arrange (see the module docs).
    /// Use [`SharedQueue`](super::SharedQueue) when another party is an active
    /// writer.
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is a live mapping of `size` bytes — `create` sizes the
        // object with `ftruncate` and reserves its backing store, `open` rejects
        // a segment smaller than `size` — so every byte is readable, and `u8`
        // needs no alignment beyond the page-aligned base. The residual backing
        // hazard on Unix targets that cannot preallocate, and the absence of a
        // concurrent cross-process writer, are the module docs' two contracts.
        unsafe { slice::from_raw_parts(self.ptr, self.size) }
    }

    /// Get a mutable slice of the shared memory.
    ///
    /// # Safety
    ///
    /// For as long as the returned slice lives, no other handle to this segment
    /// -- in this process or another -- may read or write it (see
    /// [`as_slice`](Self::as_slice) and the module docs).
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, and `&mut self` excludes any other in-process
        // borrow of the same mapping for the lifetime of the returned slice.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.size) }
    }
}

impl SharedMemory {
    /// Create a new shared memory segment of `size` bytes.
    ///
    /// # Errors
    /// As [`SharedMemory::create_sized`].
    #[deprecated(
        since = "0.16.0",
        note = "use `SharedMemory::create_sized` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn create(name: &str, size: usize) -> Result<Self, IpcError> {
        Self::create_bytes(name, size)
    }

    /// Create a new shared memory segment of `size` bytes with an explicit
    /// POSIX mode.
    ///
    /// # Errors
    /// As [`SharedMemory::create_with_mode_sized`].
    #[cfg(unix)]
    #[deprecated(
        since = "0.16.0",
        note = "use `SharedMemory::create_with_mode_sized` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn create_with_mode(name: &str, size: usize, mode: u32) -> Result<Self, IpcError> {
        Self::create_with_mode_bytes(name, size, mode)
    }

    /// Open an existing shared memory segment of at least `size` bytes.
    ///
    /// # Errors
    /// As [`SharedMemory::open_sized`].
    #[deprecated(
        since = "0.16.0",
        note = "use `SharedMemory::open_sized` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn open(name: &str, size: usize) -> Result<Self, IpcError> {
        Self::open_bytes(name, size)
    }
}

/// A typed segment size as the raw byte length the platform calls take.
fn segment_length(size: ByteSize) -> Result<usize, IpcError> {
    byte_count(size).map_err(|_| IpcError::InvalidArgument)
}

impl SharedMemory {
    /// Create a new shared memory segment of `size`, visible only to the
    /// creating user.
    ///
    /// On Unix the object is created mode `0o600` whatever the umask, and
    /// [`SharedMemory::open_sized`] refuses a segment owned by another user or
    /// carrying group/other bits, so another local user cannot squat a
    /// predictable name. The object's backing store is reserved here, so a
    /// segment larger than the store fails with the kernel's `ENOSPC` instead
    /// of raising `SIGBUS` on the first write to an unbacked page.
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use moirai_core::bytes::byte_size;
    /// use moirai_core::ipc::SharedMemory;
    ///
    /// let name = format!("/mdcs_{:x}", std::process::id());
    /// let mut segment = SharedMemory::create_sized(&name, byte_size(4096)).expect("segment");
    /// // SAFETY: no other handle to this fresh segment exists.
    /// assert_eq!(unsafe { segment.as_mut_slice() }.len(), 4096);
    /// # }
    /// ```
    ///
    /// # Errors
    /// Returns [`IpcError::InvalidArgument`] when `size` is not a whole number
    /// of bytes, does not fit in `usize`, or is zero, and otherwise the
    /// platform's error for the name or the mapping.
    pub fn create_sized(name: &str, size: ByteSize) -> Result<Self, IpcError> {
        Self::create_bytes(name, segment_length(size)?)
    }

    /// Create a new shared memory segment of `size` with an explicit POSIX
    /// mode.
    ///
    /// The opt-in for callers that manage access out of band. Only the low
    /// nine bits of `mode` reach `shm_open`, and the umask still applies.
    /// [`SharedMemory::open_sized`] attaches only to segments owned by the
    /// current effective user with no group/other bits, so a segment created
    /// with such bits cannot be reopened through it.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_core::ipc::SharedMemory;
    ///
    /// let name = format!("/mdcm_{:x}", std::process::id());
    /// let segment = SharedMemory::create_with_mode_sized(&name, byte_size(4096), 0o600);
    /// assert!(segment.is_ok());
    /// ```
    ///
    /// # Errors
    /// Returns [`IpcError::InvalidArgument`] when `size` is not a whole number
    /// of bytes, does not fit in `usize`, or is zero, and otherwise the
    /// platform's error for the name or the mapping.
    #[cfg(unix)]
    pub fn create_with_mode_sized(name: &str, size: ByteSize, mode: u32) -> Result<Self, IpcError> {
        Self::create_with_mode_bytes(name, segment_length(size)?, mode)
    }

    /// Open an existing shared memory segment of at least `size`.
    ///
    /// A segment smaller than `size` is rejected, since the pages past its end
    /// are not backed. On Unix a segment owned by another user or carrying
    /// group/other bits is rejected with [`IpcError::PermissionDenied`].
    ///
    /// ```
    /// # #[cfg(unix)] {
    /// use moirai_core::bytes::byte_size;
    /// use moirai_core::ipc::SharedMemory;
    ///
    /// let name = format!("/mdos_{:x}", std::process::id());
    /// let _creator = SharedMemory::create_sized(&name, byte_size(4096)).expect("segment");
    /// assert!(SharedMemory::open_sized(&name, byte_size(4096)).is_ok());
    /// # }
    /// ```
    ///
    /// # Errors
    /// Returns [`IpcError::InvalidArgument`] when `size` is not a whole number
    /// of bytes, does not fit in `usize`, or is zero, or the segment is
    /// smaller than `size`, and otherwise the platform's error.
    pub fn open_sized(name: &str, size: ByteSize) -> Result<Self, IpcError> {
        Self::open_bytes(name, segment_length(size)?)
    }
}

impl Drop for SharedMemory {
    fn drop(&mut self) {
        // SAFETY: `&mut self` in `drop` is exclusive, and `ptr`/`size` are the
        // exact base and length this handle mapped, so `munmap` releases its own
        // view and nothing else. The name is unlinked only by the creator, so a
        // handle from `open` never removes a segment others still use.
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.size);
            libc::close(self.fd);
            if self.owner
                && let Some(ref name) = self.name
            {
                libc::shm_unlink(name.as_ptr());
            }
        }
        // SAFETY: `&mut self` in `drop` is exclusive; `ptr` is the base this
        // handle received from `MapViewOfFile` and `handle` the mapping it came
        // from, so each is released exactly once. The mapping object outlives
        // this close while any other process still holds it open.
        #[cfg(windows)]
        unsafe {
            win::UnmapViewOfFile(self.ptr as *const core::ffi::c_void);
            win::CloseHandle(self.handle);
        }
    }
}
