//! Windows file link/stream inspection using a borrowed standard file handle.

use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    FileStreamInfo, GetFileInformationByHandle, GetFileInformationByHandleEx,
    GetFinalPathNameByHandleW, GetVolumeInformationByHandleW, VOLUME_NAME_GUID,
};

/// Link and data-stream profile of a regular Windows file.
///
/// A successful result includes the unnamed stream; errors are never interpreted
/// as absence of additional streams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowsFileStreamProfile {
    /// Number of file names referring to this file.
    pub hard_link_count: u32,
    /// Whether a named data stream exists in addition to the unnamed stream.
    pub has_named_streams: bool,
}

/// Inspect the link count and data streams of an already-open regular Windows file.
///
/// This is a blocking syscall and does not change the file or its cursor. The
/// local NTFS volume and stream queries use bounded stack scratch. Remote or
/// other filesystems, oversized metadata, non-regular/reparse files, and
/// malformed records return an error. A caller doing replacement must enforce
/// the necessary exclusive filesystem ownership independently.
///
/// # Errors
///
/// Returns the underlying system I/O error or an invalid/unsupported-data error.
pub fn windows_file_stream_profile(file: &File) -> io::Result<WindowsFileStreamProfile> {
    let handle = HANDLE(file.as_raw_handle());
    let mut information = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: file owns a valid borrowed HANDLE throughout the call; the
    // output points to initialized, writable storage of exactly the API type.
    unsafe { GetFileInformationByHandle(handle, &mut information) }.map_err(io::Error::from)?;
    if information.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY.0 | FILE_ATTRIBUTE_REPARSE_POINT.0)
        != 0
        || information.nNumberOfLinks == 0
    {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "not an ordinary linked file",
        ));
    }

    verify_local_ntfs(handle)?;

    // FILE_STREAM_INFO contains two LARGE_INTEGER fields (8-byte alignment)
    // and a variable-length name. Parse from bytes, rather than casting records.
    #[repr(align(8))]
    struct StreamScratch([u8; 1024]);
    let mut scratch = StreamScratch([0; 1024]);
    // SAFETY: handle remains borrowed; scratch has 8-byte alignment and
    // contains the exact writable byte capacity (1024) passed to Win32.
    unsafe {
        GetFileInformationByHandleEx(handle, FileStreamInfo, scratch.0.as_mut_ptr().cast(), 1024)
    }
    .map_err(io::Error::from)?;

    Ok(WindowsFileStreamProfile {
        hard_link_count: information.nNumberOfLinks,
        has_named_streams: parse_stream_profile(&scratch.0)?,
    })
}

// Microsoft documents VOLUME_NAME_GUID as unavailable for network shares;
// a filesystem name alone is not a sufficient local-volume check.
fn verify_local_ntfs(handle: HANDLE) -> io::Result<()> {
    let mut path = [0u16; 1024];
    // SAFETY: both calls borrow the caller's valid file handle and receive
    // initialized writable buffers of their declared lengths.
    let len = unsafe { GetFinalPathNameByHandleW(handle, &mut path, VOLUME_NAME_GUID) } as usize;
    if len == 0 {
        return Err(io::Error::last_os_error());
    }
    // A successful return excludes the terminating NUL. An insufficient
    // buffer returns the required length including that NUL.
    if len >= path.len() {
        return Err(unsupported_volume());
    }
    let mut filesystem = [0u16; 32];
    let mut flags = 0u32;
    // SAFETY: filesystem and flags have writable storage; unneeded outputs
    // are omitted. The borrowed handle remains valid throughout.
    unsafe {
        GetVolumeInformationByHandleW(
            handle,
            None,
            None,
            None,
            Some(&mut flags),
            Some(&mut filesystem),
        )
    }
    .map_err(io::Error::from)?;
    if !supported_volume(&path[..len], &filesystem, flags) {
        return Err(unsupported_volume());
    }
    Ok(())
}

fn unsupported_volume() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "file link/stream inspection requires a local NTFS volume with both capabilities",
    )
}

fn supported_volume(path: &[u16], filesystem: &[u16], flags: u32) -> bool {
    // FILE_NAMED_STREAMS | FILE_SUPPORTS_HARD_LINKS (Win32 file-system flags).
    const REQUIRED: u32 = 0x0004_0000 | 0x0040_0000;
    let prefix = r"\\?\Volume{";
    let prefix_len = prefix.len();
    let Some(volume) = path.get(prefix_len..prefix_len + 36) else {
        return false;
    };
    path[..prefix_len].iter().copied().eq(prefix.encode_utf16())
        && volume.iter().copied().enumerate().all(|(i, unit)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                unit == u16::from(b'-')
            } else {
                matches!(unit, 0x30..=0x39 | 0x41..=0x46 | 0x61..=0x66)
            }
        })
        && path.get(prefix_len + 36..prefix_len + 38) == Some(&[u16::from(b'}'), u16::from(b'\\')])
        && filesystem.starts_with(&[0x4e, 0x54, 0x46, 0x53, 0])
        && flags & REQUIRED == REQUIRED
}

fn malformed() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid Windows stream metadata",
    )
}

/// FILE_STREAM_INFO: two DWORDs, two LARGE_INTEGERs, then UTF-16 name bytes.
/// NextEntryOffset is byte-relative and a zero offset terminates the list.
fn parse_stream_profile(mut records: &[u8]) -> io::Result<bool> {
    const HEADER: usize = 24;
    const UNNAMED: &[u8] = b":\0:\0$\0D\0A\0T\0A\0";
    let mut unnamed = false;
    let mut named = false;
    loop {
        let header = records.get(..HEADER).ok_or_else(malformed)?;
        let next = u32::from_le_bytes(header[..4].try_into().map_err(|_| malformed())?) as usize;
        let name_len =
            u32::from_le_bytes(header[4..8].try_into().map_err(|_| malformed())?) as usize;
        if name_len == 0 || !name_len.is_multiple_of(2) {
            return Err(malformed());
        }
        let name_end = HEADER.checked_add(name_len).ok_or_else(malformed)?;
        let name = records.get(HEADER..name_end).ok_or_else(malformed)?;
        if !name.starts_with(b":\0")
            || !name.ends_with(b":\0$\0D\0A\0T\0A\0")
            || name.chunks_exact(2).any(|unit| unit == [0, 0])
        {
            return Err(malformed());
        }
        if name == UNNAMED {
            if unnamed {
                return Err(malformed());
            }
            unnamed = true;
        } else {
            named = true;
        }
        if next == 0 {
            return if unnamed { Ok(named) } else { Err(malformed()) };
        }
        if next < name_end || !next.is_multiple_of(8) {
            return Err(malformed());
        }
        records = records.get(next..).ok_or_else(malformed)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_local_ntfs_with_both_capabilities_is_admitted() {
        let local: Vec<u16> = r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\file"
            .encode_utf16()
            .collect();
        let remote: Vec<u16> = r"\\?\UNC\server\share\file".encode_utf16().collect();
        let malformed: Vec<u16> = r"\\?\Volume{invalid}\file".encode_utf16().collect();
        let ntfs = [0x4e, 0x54, 0x46, 0x53, 0];
        let refs = [0x52, 0x65, 0x46, 0x53, 0];
        let capabilities = 0x0044_0000;
        assert!(supported_volume(&local, &ntfs, capabilities));
        assert!(!supported_volume(&remote, &ntfs, capabilities));
        assert!(!supported_volume(&malformed, &ntfs, capabilities));
        assert!(!supported_volume(&local, &refs, capabilities));
        assert!(!supported_volume(&local, &ntfs, 0x0040_0000));
        assert!(!supported_volume(&local, &ntfs, 0x0004_0000));
        assert!(!supported_volume(&local[..30], &ntfs, capabilities));
    }

    #[test]
    fn ordinary_empty_and_nonempty_files_have_only_default_stream() {
        let dir = tempfile::tempdir().expect("create isolated test directory");
        let path = dir.path().join("synthetic.bin");
        let empty = File::create_new(&path).expect("create empty synthetic file");
        assert_eq!(
            windows_file_stream_profile(&empty)
                .expect("synthetic fixture I/O or profile query must succeed"),
            WindowsFileStreamProfile {
                hard_link_count: 1,
                has_named_streams: false
            }
        );
        drop(empty);
        std::fs::write(&path, b"data")
            .expect("synthetic fixture I/O or profile query must succeed");
        let file = File::open(&path).expect("open synthetic file");
        assert_eq!(
            windows_file_stream_profile(&file)
                .expect("synthetic fixture I/O or profile query must succeed"),
            WindowsFileStreamProfile {
                hard_link_count: 1,
                has_named_streams: false
            }
        );
    }

    #[test]
    fn alternate_stream_and_hard_link_are_observed() {
        let dir = tempfile::tempdir().expect("create isolated test directory");
        let path = dir.path().join("synthetic.bin");
        std::fs::write(&path, b"default")
            .expect("synthetic fixture I/O or profile query must succeed");
        let mut stream = path.as_os_str().to_os_string();
        stream.push(":test-meta");
        std::fs::write(&stream, b"metadata")
            .expect("synthetic fixture I/O or profile query must succeed");
        assert_eq!(
            windows_file_stream_profile(&File::open(&path).expect("open synthetic file"))
                .expect("synthetic fixture I/O or profile query must succeed"),
            WindowsFileStreamProfile {
                hard_link_count: 1,
                has_named_streams: true
            }
        );
        let alias = dir.path().join("alias.bin");
        std::fs::hard_link(&path, &alias).expect("create synthetic hard link");

        let file = File::open(&path).expect("open synthetic file");
        assert_eq!(
            windows_file_stream_profile(&file)
                .expect("synthetic fixture I/O or profile query must succeed"),
            WindowsFileStreamProfile {
                hard_link_count: 2,
                has_named_streams: true
            }
        );
        assert_eq!(
            std::fs::read(&path).expect("read unchanged default stream"),
            b"default"
        );
        assert_eq!(
            std::fs::read(&stream).expect("read unchanged named stream"),
            b"metadata"
        );
    }

    #[test]
    fn hard_link_without_named_stream_reports_two_links() {
        let dir = tempfile::tempdir().expect("create isolated test directory");
        let path = dir.path().join("synthetic.bin");
        let alias = dir.path().join("alias.bin");
        std::fs::write(&path, b"default")
            .expect("synthetic fixture I/O or profile query must succeed");
        std::fs::hard_link(&path, &alias).expect("create synthetic hard link");
        assert_eq!(
            windows_file_stream_profile(&File::open(&path).expect("open synthetic file"))
                .expect("synthetic fixture I/O or profile query must succeed"),
            WindowsFileStreamProfile {
                hard_link_count: 2,
                has_named_streams: false
            }
        );
    }

    #[test]
    fn a_directory_is_rejected() {
        use std::os::windows::fs::OpenOptionsExt;
        use windows::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS;
        let dir = tempfile::tempdir().expect("create isolated test directory");
        let handle = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0)
            .open(dir.path())
            .expect("synthetic fixture I/O or profile query must succeed");
        assert!(windows_file_stream_profile(&handle).is_err());
    }

    #[test]
    fn oversized_stream_metadata_never_reports_absence() {
        let dir = tempfile::tempdir().expect("create isolated test directory");
        let path = dir.path().join("synthetic.bin");
        std::fs::write(&path, b"default")
            .expect("synthetic fixture I/O or profile query must succeed");
        for index in 0..80 {
            let mut stream = path.as_os_str().to_os_string();
            stream.push(format!(":synthetic-stream-{index:03}"));
            std::fs::write(&stream, b"x")
                .expect("synthetic fixture I/O or profile query must succeed");
        }
        let file = File::open(&path).expect("open synthetic file");
        assert!(windows_file_stream_profile(&file).is_err());
    }

    #[test]
    fn malformed_stream_records_fail_closed() {
        let mut record = [0u8; 64];
        assert!(parse_stream_profile(&record).is_err());
        record[4..8].copy_from_slice(&14u32.to_le_bytes());
        record[24..38].copy_from_slice(b":\0:\0$\0D\0A\0T\0A\0");
        assert!(!parse_stream_profile(&record).expect("parse valid fixture"));
        record[..4].copy_from_slice(&2u32.to_le_bytes());
        assert!(parse_stream_profile(&record).is_err());
        record[..4].fill(0);
        record[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_stream_profile(&record).is_err());
        record[4..8].copy_from_slice(&14u32.to_le_bytes());
        record[24] = b'x';
        assert!(parse_stream_profile(&record).is_err());
    }
}
