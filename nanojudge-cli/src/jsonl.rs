//! Append-only JSONL file writer with partial-line rollback on write failure.

use crate::Error;
use std::io::Write;
use std::path::{Path, PathBuf};

pub(crate) struct JsonlWriter {
    path: PathBuf,
    file: std::fs::File,
}

impl JsonlWriter {
    pub(crate) fn open(path: PathBuf) -> crate::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| Error::Io(format!("Failed to open {}: {e}", path.display())))?;
        Ok(Self { path, file })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn append(&mut self, value: &serde_json::Value) -> crate::Result<()> {
        append_jsonl_line(&mut self.file, &self.path, value).map_err(Error::Io)
    }
}

/// A file that can be cut back to an earlier length, so a failed append can
/// remove the partial line it left behind.
trait TruncatableWrite: Write {
    fn current_len(&self) -> std::io::Result<u64>;
    fn truncate_to(&mut self, len: u64) -> std::io::Result<()>;
}

impl TruncatableWrite for std::fs::File {
    fn current_len(&self) -> std::io::Result<u64> {
        Ok(self.metadata()?.len())
    }

    fn truncate_to(&mut self, len: u64) -> std::io::Result<()> {
        self.set_len(len)
    }
}

/// Append one record as a single line. If the write fails, the file is cut
/// back to its length before the write so it never ends in a partial line.
fn append_jsonl_line(
    file: &mut impl TruncatableWrite,
    path: &Path,
    value: &serde_json::Value,
) -> Result<(), String> {
    let mut line = serde_json::to_string(value)
        .map_err(|e| format!("Failed to serialize JSON record for {}: {e}", path.display()))?;
    line.push('\n');
    let len_before = file
        .current_len()
        .map_err(|e| format!("Failed to read the length of {}: {e}", path.display()))?;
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
            fn new(write_budget: usize) -> Self {
                Self {
                    data: b"{\"old\":1}\n".to_vec(),
                    write_budget,
                    fail_flush: false,
                    fail_truncate: false,
                }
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
}
