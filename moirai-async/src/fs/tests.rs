use super::*;

mod blocking;
mod ordering;
use crate::blocking::test_hooks::{self, PoolScope};
use crate::io::{AsyncLength, AsyncReadAt};
use moirai_core::bytes::byte_size;
use std::io::SeekFrom;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn test_path(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after unix epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "moirai_async_fs_{name}_{}_{}",
        std::process::id(),
        nonce
    ));
    // Nonce-named yet created without `create_new`: pid reuse plus a stale
    // entry from a crashed run can collide, so remove any leftover first —
    // best-effort, since a passed run must not fail on a contended temp dir.
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&path);
    path
}

/// RAII owner for a test file/tree and its exclusive shared-pool scope.
/// Every operation test uses this fixture, including those that do not
/// directly inspect hooks, so their jobs cannot corrupt another baseline.
struct TestEntry {
    path: PathBuf,
    scope: PoolScope,
}

impl TestEntry {
    fn create(name: &str) -> Self {
        let scope = test_hooks::exclusive(pool());
        Self {
            path: test_path(name),
            scope,
        }
    }
}

impl Drop for TestEntry {
    fn drop(&mut self) {
        // Stream-request hooks are global too; release an injected hold even
        // if the test unwinds before its usual reset.
        file::request::test_hooks::set_hold_after_run(false);
        file::request::test_hooks::cap_single_writes(0);
        if std::thread::panicking() {
            pool().hooks().set_gate_closed(false);
            pool().hooks().inject_panics(0);
        }
        self.scope.settle();
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn test_file_options() {
    let options = FileOpenOptions::read_only();
    assert!(options.read);
    assert!(!options.write);

    let options = FileOpenOptions::write_only();
    assert!(!options.read);
    assert!(options.write);

    let options = FileOpenOptions::append_only();
    assert!(!options.read);
    assert!(options.write);
    assert!(options.append);
}

#[test]
fn test_file_stats() {
    let stats = FileStats::default();
    assert_eq!(stats.data_read(), Ok(byte_size(0)));
    assert_eq!(stats.data_written(), Ok(byte_size(0)));
    assert_eq!(stats.read_operations, 0);
    assert_eq!(stats.write_operations, 0);
    assert_eq!(stats.seek_operations, 0);
}

#[test]
fn test_file_write_read_append_and_stats_values() {
    let owned = TestEntry::create("roundtrip.txt");
    let path = &owned.path;
    futures::executor::block_on(async {
        write_str(&path, "alpha")
            .await
            .expect("write_str must succeed");
        append_str(&path, "-beta")
            .await
            .expect("append_str must succeed");

        let contents = read_to_string(&path)
            .await
            .expect("read_to_string must succeed");
        assert_eq!(contents, "alpha-beta");

        let mut file = File::open(&path).await.expect("open must succeed");
        let mut prefix = [0_u8; 5];
        let bytes_read = file.read(&mut prefix).await.expect("read must succeed");
        assert_eq!(bytes_read, 5);
        assert_eq!(&prefix, b"alpha");
        assert_eq!(file.stats().data_read(), Ok(byte_size(5)));
        assert_eq!(file.stats().read_operations, 1);

        let position = file
            .stream_position()
            .await
            .expect("stream_position must succeed");
        assert_eq!(position, 5);
        let new_position = file
            .seek(SeekFrom::Start(6))
            .await
            .expect("seek must succeed");
        assert_eq!(new_position, 6);
        assert_eq!(file.stats().seek_operations, 1);
    });
}

#[test]
fn test_file_positioned_read_preserves_cursor_length_and_stream_stats() {
    let owned = TestEntry::create("positioned.bin");
    let path = &owned.path;
    let expected = b"0123456789";
    std::fs::write(path, expected).expect("positioned source write must succeed");

    futures::executor::block_on(async {
        let mut file = File::open(&path).await.expect("open must succeed");
        let mut prefix = [0_u8; 2];
        let prefix_read = file
            .read(&mut prefix)
            .await
            .expect("stream read must succeed");
        assert_eq!(prefix_read, prefix.len());
        assert_eq!(&prefix, b"01");

        let mut positioned = [0_u8; 4];
        file.read_at(6, &mut positioned)
            .await
            .expect("positioned read must succeed");
        assert_eq!(&positioned, b"6789");
        assert_eq!(
            file.stream_position().await.expect("position must succeed"),
            2
        );
        assert_eq!(
            file.len().await.expect("length must succeed"),
            u64::try_from(expected.len()).expect("fixture length fits u64")
        );
        assert!(!file.is_empty().await.expect("empty query must succeed"));
        assert_eq!(file.stats().data_read(), Ok(byte_size(2)));
        assert_eq!(file.stats().read_operations, 1);
    });
}

#[test]
fn test_file_positioned_read_reports_short_source() {
    let owned = TestEntry::create("positioned-short.bin");
    let path = &owned.path;
    std::fs::write(path, b"0123456789").expect("short positioned source write must succeed");

    futures::executor::block_on(async {
        let file = File::open(&path).await.expect("open must succeed");
        let mut output = [0_u8; 4];
        let error = file
            .read_at(8, &mut output)
            .await
            .expect_err("positioned read must reject a short source");
        assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
        assert_eq!(&output[..2], b"89");
    });
}

#[test]
fn test_file_positioned_read_validates_empty_and_overflow_ranges() {
    let owned = TestEntry::create("positioned-range.bin");
    let path = &owned.path;
    std::fs::write(path, b"").expect("positioned source write must succeed");

    futures::executor::block_on(async {
        let file = File::open(&path).await.expect("open must succeed");
        assert_eq!(file.len().await.expect("length must succeed"), 0);
        assert!(file.is_empty().await.expect("empty query must succeed"));

        let mut empty = [];
        file.read_at(u64::MAX, &mut empty)
            .await
            .expect("empty positioned read must not inspect its offset");

        let mut output = [0xA5_u8; 1];
        let error = file
            .read_at(u64::MAX, &mut output)
            .await
            .expect_err("overflowing range must fail before I/O");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(output, [0xA5]);
    });
}

#[test]
fn test_file_copy_and_directory_values() {
    let owned = TestEntry::create("dir");
    let dir = &owned.path;
    let source = dir.join("source.bin");
    let dest = dir.join("dest.bin");
    let renamed = dir.join("renamed.bin");
    futures::executor::block_on(async {
        create_dir(&dir).await.expect("create_dir must succeed");
        assert!(dir.is_dir());
        write(&source, b"0123456789")
            .await
            .expect("source write must succeed");
        let copied = copy(&source, &dest).await.expect("copy must succeed");
        assert_eq!(copied, 10);
        let dest_bytes = read(&dest).await.expect("read copied file must succeed");
        assert_eq!(dest_bytes, b"0123456789");
        let dest_metadata = metadata(&dest).await.expect("metadata must succeed");
        assert!(dest_metadata.is_file());
        assert_eq!(dest_metadata.len(), 10);
        rename(&dest, &renamed).await.expect("rename must succeed");
        assert!(!dest.exists());
        let renamed_bytes = read(&renamed)
            .await
            .expect("read renamed file must succeed");
        assert_eq!(renamed_bytes, b"0123456789");
        remove_file(&source)
            .await
            .expect("remove source must succeed");
        assert!(!source.exists());
        remove_file(&renamed)
            .await
            .expect("remove renamed dest must succeed");
        assert!(!renamed.exists());
        remove_dir(&dir).await.expect("remove dir must succeed");
        assert!(!dir.exists());
    });
}

#[test]
fn test_recursive_directory_values() {
    let owned = TestEntry::create("recursive-dir");
    let root = &owned.path;
    let leaf = root.join("a").join("b").join("c");
    let marker = leaf.join("marker.bin");
    let expected: Vec<u8> = (0_u8..=63).map(|value| value.wrapping_mul(29)).collect();

    futures::executor::block_on(async {
        create_dir_all(&leaf)
            .await
            .expect("create_dir_all must succeed");
        assert!(leaf.is_dir());
        write(&marker, &expected)
            .await
            .expect("nested marker write must succeed");
        let actual = read(&marker)
            .await
            .expect("nested marker read must succeed");
        assert_eq!(actual, expected);
        remove_dir_all(&root)
            .await
            .expect("remove_dir_all must succeed");
        assert!(!root.exists());
    });
}

#[test]
fn file_stats_typed_sizes_reject_counters_above_the_byte_budget() {
    use moirai_core::bytes::{ByteSizeError, MAX_BYTES};

    // No typed form builds a counter above MAX_BYTES; only the raw fields can.
    #[allow(deprecated)]
    let stats = FileStats {
        bytes_read: MAX_BYTES + 1,
        bytes_written: 2048,
        ..FileStats::default()
    };
    assert_eq!(stats.data_read(), Err(ByteSizeError::TooLarge));
    assert_eq!(stats.data_written(), Ok(byte_size(2048)));
}

#[test]
fn file_stats_from_data_rejects_partial_bytes() {
    use moirai_core::bytes::{ByteSize, ByteSizeError};

    let stats = FileStats::from_data(byte_size(7), byte_size(9), 1, 2, 3).expect("whole bytes");
    assert_eq!(
        (stats.data_read(), stats.data_written()),
        (Ok(byte_size(7)), Ok(byte_size(9)))
    );
    // One and a half bytes is not a byte count.
    let partial = ByteSize::from_base(byte_size(1).into_base() + 4);
    assert!(matches!(
        FileStats::from_data(byte_size(1), partial, 0, 0, 0),
        Err(ByteSizeError::NotWholeBytes)
    ));
}
