//! Append-only JSONL file writer with partial-line rollback on write failure.

use crate::Error;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub(crate) struct JsonlWriter {
    path: PathBuf,
    file: std::fs::File,
}

impl JsonlWriter {
    pub(crate) fn open(path: PathBuf) -> crate::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| Error::Io(format!("Failed to open {}: {e}", path.display())))?;
        Ok(Self { path, file })
    }

    fn try_create_new(path: PathBuf) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(true)
            .open(&path)?;
        Ok(Self { path, file })
    }

    /// Create a new uniquely named JSONL file in `dir` (`{prefix}-{timestamp}.jsonl`,
    /// or `{prefix}-{timestamp}-2.jsonl`, `-3.jsonl`, ... on collision) using
    /// exclusive creation so concurrent or same-second runs never share an
    /// automatically named file.
    pub(crate) fn create_unique(dir: &Path, prefix: &str, timestamp: u64) -> crate::Result<Self> {
        for attempt in 1usize.. {
            let path = unique_jsonl_path(dir, prefix, timestamp, attempt);
            match Self::try_create_new(path.clone()) {
                Ok(writer) => return Ok(writer),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(Error::Io(format!("Failed to create {}: {e}", path.display())));
                }
            }
        }
        unreachable!("usize attempt loop exhausted")
    }

    /// Create a pair of uniquely named JSONL files that share the same collision
    /// suffix (`{prefix1}-{timestamp}[-{n}].jsonl` and `{prefix2}-{timestamp}[-{n}].jsonl`).
    /// If the second name is already taken, the first file is removed and both
    /// advance to the next suffix so a run's two files stay matched by name.
    pub(crate) fn create_unique_pair(
        dir1: &Path,
        prefix1: &str,
        dir2: &Path,
        prefix2: &str,
        timestamp: u64,
    ) -> crate::Result<(Self, Self)> {
        for attempt in 1usize.. {
            let path1 = unique_jsonl_path(dir1, prefix1, timestamp, attempt);
            let writer1 = match Self::try_create_new(path1.clone()) {
                Ok(writer) => writer,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(Error::Io(format!("Failed to create {}: {e}", path1.display())));
                }
            };

            let path2 = unique_jsonl_path(dir2, prefix2, timestamp, attempt);
            match Self::try_create_new(path2.clone()) {
                Ok(writer2) => return Ok((writer1, writer2)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let path1 = writer1.path;
                    drop(writer1.file);
                    std::fs::remove_file(&path1).map_err(|remove_err| {
                        Error::Io(format!(
                            "Failed to remove {} while retrying collision on {}: {remove_err}",
                            path1.display(),
                            path2.display()
                        ))
                    })?;
                    continue;
                }
                Err(e) => {
                    let cause = Error::Io(format!("Failed to create {}: {e}", path2.display()));
                    return Err(writer1.remove_after_error(cause));
                }
            }
        }
        unreachable!("usize attempt loop exhausted")
    }

    /// Close and delete this newly created file, appending any removal failure
    /// to `cause` so cleanup errors are never silently dropped.
    pub(crate) fn remove_after_error(self, cause: Error) -> Error {
        let path = self.path;
        drop(self.file);
        match std::fs::remove_file(&path) {
            Ok(()) => cause,
            Err(remove_err) => Error::Io(format!(
                "{cause}. Removing the empty {} also failed: {remove_err}",
                path.display()
            )),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn append(&mut self, value: &serde_json::Value) -> crate::Result<()> {
        append_jsonl_line(&mut self.file, &self.path, value).map_err(Error::Io)
    }
}

fn unique_jsonl_path(dir: &Path, prefix: &str, timestamp: u64, attempt: usize) -> PathBuf {
    let name = if attempt == 1 {
        format!("{prefix}-{timestamp}.jsonl")
    } else {
        format!("{prefix}-{timestamp}-{attempt}.jsonl")
    };
    dir.join(name)
}

/// A file that can inspect its end and be cut back to an earlier length, so a
/// missing trailing newline is repaired before appending and a failed append
/// removes the separator and partial line it left behind.
trait TruncatableWrite: Write {
    fn current_len(&self) -> std::io::Result<u64>;
    fn byte_at(&mut self, offset: u64) -> std::io::Result<u8>;
    fn truncate_to(&mut self, len: u64) -> std::io::Result<()>;
}

impl TruncatableWrite for std::fs::File {
    fn current_len(&self) -> std::io::Result<u64> {
        Ok(self.metadata()?.len())
    }

    fn byte_at(&mut self, offset: u64) -> std::io::Result<u8> {
        self.seek(SeekFrom::Start(offset))?;
        let mut byte = [0u8; 1];
        self.read_exact(&mut byte)?;
        Ok(byte[0])
    }

    fn truncate_to(&mut self, len: u64) -> std::io::Result<()> {
        self.set_len(len)
    }
}

/// Append one record as a single line. If a non-empty file does not end with
/// `\n`, a separating `\n` is prepended in the same write. If the write fails,
/// the file is cut back to its length before the write so neither the separator
/// nor a partial line is left behind.
fn append_jsonl_line(
    file: &mut impl TruncatableWrite,
    path: &Path,
    value: &serde_json::Value,
) -> Result<(), String> {
    let json = serde_json::to_string(value)
        .map_err(|e| format!("Failed to serialize JSON record for {}: {e}", path.display()))?;
    let len_before = file
        .current_len()
        .map_err(|e| format!("Failed to read the length of {}: {e}", path.display()))?;
    let needs_leading_newline = len_before > 0
        && file
            .byte_at(len_before - 1)
            .map_err(|e| format!("Failed to inspect the end of {}: {e}", path.display()))?
            != b'\n';
    let mut line = String::with_capacity(json.len() + 1 + usize::from(needs_leading_newline));
    if needs_leading_newline {
        line.push('\n');
    }
    line.push_str(&json);
    line.push('\n');
    let Err(write_err) = file.write_all(line.as_bytes()).and_then(|()| file.flush()) else {
        return Ok(());
    };
    match file.truncate_to(len_before) {
        Ok(()) => Err(format!("Failed to write {}: {write_err}", path.display())),
        Err(truncate_err) => Err(format!(
            "Failed to write {}: {write_err}. Removing the partially written line also failed \
             ({truncate_err}), so the file's last line may be incomplete and should be removed \
             before reading it again",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_append_jsonl_line_removes_partial_line_on_write_error() {
        /// In-memory file that accepts `write_budget` bytes, then fails.
        struct FakeFile {
            data: Vec<u8>,
            write_budget: usize,
            fail_flush: bool,
            fail_truncate: bool,
        }
        impl FakeFile {
            fn with_data(data: &[u8], write_budget: usize) -> Self {
                Self {
                    data: data.to_vec(),
                    write_budget,
                    fail_flush: false,
                    fail_truncate: false,
                }
            }
            fn new(write_budget: usize) -> Self {
                Self::with_data(b"{\"old\":1}\n", write_budget)
            }
        }
        impl Write for FakeFile {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.write_budget == 0 {
                    return Err(std::io::Error::other("disk full"));
                }
                let n = buf.len().min(self.write_budget);
                self.data.extend_from_slice(&buf[..n]);
                self.write_budget -= n;
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                if self.fail_flush {
                    return Err(std::io::Error::other("flush failed"));
                }
                Ok(())
            }
        }
        impl TruncatableWrite for FakeFile {
            fn current_len(&self) -> std::io::Result<u64> {
                Ok(self.data.len() as u64)
            }
            fn byte_at(&mut self, offset: u64) -> std::io::Result<u8> {
                self.data
                    .get(offset as usize)
                    .copied()
                    .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof"))
            }
            fn truncate_to(&mut self, len: u64) -> std::io::Result<()> {
                if self.fail_truncate {
                    return Err(std::io::Error::other("truncate failed"));
                }
                self.data.truncate(len as usize);
                Ok(())
            }
        }

        let val = serde_json::json!({"ok": true});
        let path = Path::new("judgements.jsonl");
        let old = "{\"old\":1}\n";

        // Success appends the full line.
        let mut file = FakeFile::new(usize::MAX);
        append_jsonl_line(&mut file, path, &val).unwrap();
        assert_eq!(String::from_utf8(file.data).unwrap(), format!("{old}{{\"ok\":true}}\n"));

        // A write that fails partway leaves the file exactly as it was.
        let mut file = FakeFile::new(4);
        let err = append_jsonl_line(&mut file, path, &val).unwrap_err();
        assert!(err.contains("judgements.jsonl") && err.contains("disk full"), "{err}");
        assert!(!err.contains("may be incomplete"), "{err}");
        assert_eq!(String::from_utf8(file.data).unwrap(), old);

        // A failed flush after a full write also removes the line.
        let mut file = FakeFile::new(usize::MAX);
        file.fail_flush = true;
        let err = append_jsonl_line(&mut file, path, &val).unwrap_err();
        assert!(err.contains("judgements.jsonl") && err.contains("flush failed"), "{err}");
        assert_eq!(String::from_utf8(file.data).unwrap(), old);

        // If removing the partial line fails too, the error says so.
        let mut file = FakeFile::new(4);
        file.fail_truncate = true;
        let err = append_jsonl_line(&mut file, path, &val).unwrap_err();
        assert!(err.contains("disk full") && err.contains("truncate failed"), "{err}");
        assert!(err.contains("may be incomplete"), "{err}");
        assert_eq!(String::from_utf8(file.data).unwrap(), format!("{old}{{\"ok"));

        // Unterminated input: a write that fails after the separator rolls back
        // the separator too, and a subsequent retry still prepends it cleanly.
        let unterminated = "{\"old\":1}";
        let mut file = FakeFile::with_data(unterminated.as_bytes(), 1);
        let err = append_jsonl_line(&mut file, path, &val).unwrap_err();
        assert!(err.contains("disk full"), "{err}");
        assert_eq!(String::from_utf8(file.data.clone()).unwrap(), unterminated);

        file.write_budget = usize::MAX;
        append_jsonl_line(&mut file, path, &val).unwrap();
        assert_eq!(String::from_utf8(file.data).unwrap(), format!("{unterminated}\n{{\"ok\":true}}\n"));
    }

    #[test]
    fn test_jsonl_writer_handles_empty_terminated_and_unterminated_files() {
        let dir = tempfile::tempdir().unwrap();

        // Empty file: no leading blank line.
        let empty_path = dir.path().join("empty.jsonl");
        let mut w = JsonlWriter::open(empty_path.clone()).unwrap();
        w.append(&serde_json::json!({"a": 1})).unwrap();
        assert_eq!(std::fs::read_to_string(&empty_path).unwrap(), "{\"a\":1}\n");

        // Newline-terminated file (LF and CRLF): no extra blank line.
        let lf_path = dir.path().join("lf.jsonl");
        std::fs::write(&lf_path, "{\"a\":1}\n").unwrap();
        let mut w = JsonlWriter::open(lf_path.clone()).unwrap();
        w.append(&serde_json::json!({"b": 2})).unwrap();
        assert_eq!(std::fs::read_to_string(&lf_path).unwrap(), "{\"a\":1}\n{\"b\":2}\n");

        let crlf_path = dir.path().join("crlf.jsonl");
        std::fs::write(&crlf_path, "{\"a\":1}\r\n").unwrap();
        let mut w = JsonlWriter::open(crlf_path.clone()).unwrap();
        w.append(&serde_json::json!({"b": 2})).unwrap();
        assert_eq!(std::fs::read_to_string(&crlf_path).unwrap(), "{\"a\":1}\r\n{\"b\":2}\n");

        // Unterminated file (and lone CR): separator inserted before first append,
        // none before the second, and every resulting line parses as valid JSON.
        let unterminated_path = dir.path().join("unterminated.jsonl");
        std::fs::write(&unterminated_path, "{\"a\":1}\n{\"b\":2}").unwrap();
        let mut w = JsonlWriter::open(unterminated_path.clone()).unwrap();
        w.append(&serde_json::json!({"c": 3})).unwrap();
        w.append(&serde_json::json!({"d": 4})).unwrap();
        let contents = std::fs::read_to_string(&unterminated_path).unwrap();
        assert_eq!(contents, "{\"a\":1}\n{\"b\":2}\n{\"c\":3}\n{\"d\":4}\n");
        let parsed: Vec<serde_json::Value> = contents
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(parsed.len(), 4);

        let cr_path = dir.path().join("cr.jsonl");
        std::fs::write(&cr_path, "{\"a\":1}\r").unwrap();
        let mut w = JsonlWriter::open(cr_path.clone()).unwrap();
        w.append(&serde_json::json!({"b": 2})).unwrap();
        assert_eq!(std::fs::read_to_string(&cr_path).unwrap(), "{\"a\":1}\r\n{\"b\":2}\n");
    }

    #[test]
    fn test_jsonl_writer_truncates_and_keeps_appending_on_real_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("judgements.jsonl");
        let mut writer = JsonlWriter::open(path.clone()).unwrap();
        writer.append(&serde_json::json!({"a": 1})).unwrap();

        // Simulate a partial line, then cut it back as a failed append would.
        let len_before = writer.file.current_len().unwrap();
        writer.file.write_all(b"{\"b\"").unwrap();
        writer.file.truncate_to(len_before).unwrap();

        // Append mode writes at the new end of the file, not the old one.
        writer.append(&serde_json::json!({"c": 3})).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\":1}\n{\"c\":3}\n");
    }

    #[test]
    fn test_jsonl_writer_create_unique_avoids_collisions_and_keeps_append_semantics() {
        let dir = tempfile::tempdir().unwrap();
        let ts = 1_700_000_000;

        let mut w1 = JsonlWriter::create_unique(dir.path(), "judgements", ts).unwrap();
        let mut w2 = JsonlWriter::create_unique(dir.path(), "judgements", ts).unwrap();
        let mut w3 = JsonlWriter::create_unique(dir.path(), "judgements", ts).unwrap();

        assert_eq!(w1.path(), dir.path().join("judgements-1700000000.jsonl"));
        assert_eq!(w2.path(), dir.path().join("judgements-1700000000-2.jsonl"));
        assert_eq!(w3.path(), dir.path().join("judgements-1700000000-3.jsonl"));

        w1.append(&serde_json::json!({"run": 1})).unwrap();
        w2.append(&serde_json::json!({"run": 2})).unwrap();
        w3.append(&serde_json::json!({"run": 3})).unwrap();

        assert_eq!(std::fs::read_to_string(w1.path()).unwrap(), "{\"run\":1}\n");
        assert_eq!(std::fs::read_to_string(w2.path()).unwrap(), "{\"run\":2}\n");
        assert_eq!(std::fs::read_to_string(w3.path()).unwrap(), "{\"run\":3}\n");

        // Verify append-mode truncation recovery works on create_unique files too.
        let len_before = w1.file.current_len().unwrap();
        w1.file.write_all(b"{\"partial\"").unwrap();
        w1.file.truncate_to(len_before).unwrap();
        w1.append(&serde_json::json!({"run": 4})).unwrap();
        assert_eq!(
            std::fs::read_to_string(w1.path()).unwrap(),
            "{\"run\":1}\n{\"run\":4}\n"
        );

        // Concurrent calls with the same timestamp must all reserve distinct files.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let b = barrier.clone();
                let d = dir.path().to_path_buf();
                std::thread::spawn(move || {
                    b.wait();
                    let mut w = JsonlWriter::create_unique(&d, "failures", ts).unwrap();
                    w.append(&serde_json::json!({"worker": i})).unwrap();
                    w.path().to_path_buf()
                })
            })
            .collect();
        let paths: std::collections::HashSet<PathBuf> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(paths.len(), 8);
        for p in &paths {
            assert_eq!(std::fs::read_to_string(p).unwrap().lines().count(), 1);
        }
    }

    #[test]
    fn test_jsonl_writer_create_unique_pair_shares_suffix_and_cleans_up_on_collision() {
        let dir = tempfile::tempdir().unwrap();
        let ts = 1_700_000_000;

        // Pre-existing judgements file only: pair skips suffix 1 and gets -2 for both.
        let _solo = JsonlWriter::create_unique(dir.path(), "judgements", ts).unwrap();
        let (j1, f1) =
            JsonlWriter::create_unique_pair(dir.path(), "judgements", dir.path(), "failures", ts)
                .unwrap();
        assert_eq!(j1.path(), dir.path().join("judgements-1700000000-2.jsonl"));
        assert_eq!(f1.path(), dir.path().join("failures-1700000000-2.jsonl"));
        assert!(!dir.path().join("failures-1700000000.jsonl").exists());

        // Pre-existing failures file only (separate dir): attempt 1 creates judgements-ts,
        // collides on failures-ts, removes judgements-ts, and gets -2 for both.
        let dir2 = tempfile::tempdir().unwrap();
        let _solo_fail = JsonlWriter::create_unique(dir2.path(), "failures", ts).unwrap();
        let (j2, f2) =
            JsonlWriter::create_unique_pair(dir2.path(), "judgements", dir2.path(), "failures", ts)
                .unwrap();
        assert_eq!(j2.path(), dir2.path().join("judgements-1700000000-2.jsonl"));
        assert_eq!(f2.path(), dir2.path().join("failures-1700000000-2.jsonl"));
        assert!(!dir2.path().join("judgements-1700000000.jsonl").exists());

        // Concurrent paired reservations must each get matching suffixes.
        let dir3 = tempfile::tempdir().unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let b = barrier.clone();
                let d = dir3.path().to_path_buf();
                std::thread::spawn(move || {
                    b.wait();
                    let (j, f) = JsonlWriter::create_unique_pair(&d, "judgements", &d, "failures", ts)
                        .unwrap();
                    let j_name = j.path().file_name().unwrap().to_str().unwrap().to_string();
                    let f_name = f.path().file_name().unwrap().to_str().unwrap().to_string();
                    (j_name, f_name)
                })
            })
            .collect();
        let pairs: std::collections::HashSet<(String, String)> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(pairs.len(), 8);
        for (j_name, f_name) in &pairs {
            assert_eq!(
                j_name.strip_prefix("judgements"),
                f_name.strip_prefix("failures"),
                "mismatched pair: {j_name} vs {f_name}"
            );
        }

        // Non-collision error on the second directory removes the empty first file.
        let good_dir = dir.path().join("good");
        std::fs::create_dir(&good_dir).unwrap();
        let missing_dir = dir.path().join("no-such-dir");
        let err = JsonlWriter::create_unique_pair(&good_dir, "judgements", &missing_dir, "failures", ts)
            .err()
            .expect("nonexistent second dir must fail");
        assert!(matches!(err, Error::Io(_)), "{err:?}");
        assert!(
            std::fs::read_dir(&good_dir).unwrap().next().is_none(),
            "empty judgements file must be removed when creating failures file fails"
        );

        // If removing the empty file also fails, remove_after_error reports both errors.
        let orphan = JsonlWriter::create_unique(&good_dir, "judgements", ts).unwrap();
        let orphan_path = orphan.path().to_path_buf();
        std::fs::remove_file(&orphan_path).unwrap();
        let combined = orphan.remove_after_error(Error::Io("outer failure".into()));
        assert!(
            combined.to_string().contains("outer failure")
                && combined.to_string().contains("Removing the empty"),
            "{combined}"
        );
    }
}
