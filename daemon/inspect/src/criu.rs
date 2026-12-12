//! Minimal pure-Rust reader for CRIU protobuf image files (`*.img`).
//!
//! CRIU image format:
//! ```text
//! [u32 magic_0]                 (IMG_COMMON_MAGIC or IMG_SERVICE_MAGIC, or direct type magic)
//! [u32 magic_1]                 (present when magic_0 is IMG_COMMON_MAGIC or IMG_SERVICE_MAGIC)
//! repeated:
//!   [u32 little-endian size]
//!   [size bytes of protobuf message]
//! ```
//!
//! Unknown protobuf fields are ignored automatically by `prost`, making this
//! resilient across CRIU versions.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use prost::Message;

pub const IMG_COMMON_MAGIC: u32 = 0x5456_4319;
pub const IMG_SERVICE_MAGIC: u32 = 0x5510_5940;

pub const PSTREE_MAGIC: u32 = 0x5027_3030;
pub const CORE_MAGIC: u32 = 0x5505_3847;
pub const MM_MAGIC: u32 = 0x574d_3030;
pub const PAGEMAP_MAGIC: u32 = 0x5608_4025;
pub const FILES_MAGIC: u32 = 0x5714_0123;
pub const REG_FILES_MAGIC: u32 = 0x5011_3131;
pub const FDINFO_MAGIC: u32 = 0x5608_4026;
pub const MNTS_MAGIC: u32 = 0x5556_5655;
pub const STATS_MAGIC: u32 = 0x5709_3306;

/// VMA status bitflags from CRIU's `images/vma.proto` / `criu/include/vma.h`.
pub mod vma_status {
    pub const AREA_REGULAR: u32 = 1 << 0;
    pub const AREA_STACK: u32 = 1 << 1;
    pub const AREA_VSYSCALL: u32 = 1 << 2;
    pub const AREA_VDSO: u32 = 1 << 3;
    pub const AREA_HEAP: u32 = 1 << 5;
    pub const FILE_PRIVATE: u32 = 1 << 6;
    pub const FILE_SHARED: u32 = 1 << 7;
    pub const ANON_SHARED: u32 = 1 << 8;
    pub const ANON_PRIVATE: u32 = 1 << 9;
    pub const AREA_SYSVIPC: u32 = 1 << 10;
    pub const AREA_SOCKET: u32 = 1 << 11;
    pub const AREA_VVAR: u32 = 1 << 12;
    pub const AREA_AIORING: u32 = 1 << 13;
    pub const AREA_MEMFD: u32 = 1 << 14;
}

/// CRIU `fd_types` enum values from `images/fdinfo.proto`.
pub mod fd_types {
    pub const REG: u32 = 1;
    pub const PIPE: u32 = 2;
    pub const FIFO: u32 = 3;
    pub const INETSK: u32 = 4;
    pub const UNIXSK: u32 = 5;
    pub const PACKETSK: u32 = 6;
    pub const NETLINKSK: u32 = 7;
    pub const EVENTFD: u32 = 8;
    pub const EVENTPOLL: u32 = 9;
    pub const INOTIFY: u32 = 10;
    pub const SIGNALFD: u32 = 11;
    pub const TUNF: u32 = 12;
    pub const NS: u32 = 13;
    pub const TIMERFD: u32 = 14;
    pub const MEMFD: u32 = 15;
    pub const PIDFD: u32 = 16;

    pub fn name(kind: u32) -> &'static str {
        match kind {
            REG => "file",
            PIPE => "pipe",
            FIFO => "fifo",
            INETSK => "inet-socket",
            UNIXSK => "unix-socket",
            PACKETSK => "packet-socket",
            NETLINKSK => "netlink-socket",
            EVENTFD => "eventfd",
            EVENTPOLL => "epoll",
            INOTIFY => "inotify",
            SIGNALFD => "signalfd",
            TUNF => "tun",
            NS => "ns",
            TIMERFD => "timerfd",
            MEMFD => "memfd",
            PIDFD => "pidfd",
            _ => "other",
        }
    }
}

pub const PAGE_SIZE: u64 = 4096;

#[derive(Clone, PartialEq, Message)]
pub struct PstreeEntry {
    #[prost(uint32, tag = "1")]
    pub pid: u32,
    #[prost(uint32, tag = "2")]
    pub ppid: u32,
    #[prost(uint32, tag = "3")]
    pub pgid: u32,
    #[prost(uint32, tag = "4")]
    pub sid: u32,
    #[prost(uint32, repeated, packed = "false", tag = "5")]
    pub threads: Vec<u32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TaskCoreEntry {
    #[prost(uint32, tag = "1")]
    pub task_state: u32,
    #[prost(uint32, tag = "2")]
    pub exit_code: u32,
    #[prost(uint32, tag = "3")]
    pub personality: u32,
    #[prost(uint32, tag = "4")]
    pub flags: u32,
    #[prost(string, tag = "6")]
    pub comm: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct CoreEntry {
    #[prost(uint32, tag = "1")]
    pub mtype: u32,
    #[prost(message, optional, tag = "3")]
    pub tc: Option<TaskCoreEntry>,
}

/// `ids-<pid>.img`: maps a task to its kernel object IDs (e.g. `files_id`
/// names `fdinfo-<files_id>.img`).
#[derive(Clone, PartialEq, Message)]
pub struct TaskKobjIdsEntry {
    #[prost(uint32, tag = "1")]
    pub vm_id: u32,
    #[prost(uint32, tag = "2")]
    pub files_id: u32,
    #[prost(uint32, tag = "3")]
    pub fs_id: u32,
    #[prost(uint32, tag = "4")]
    pub sighand_id: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct VmaEntry {
    #[prost(uint64, tag = "1")]
    pub start: u64,
    #[prost(uint64, tag = "2")]
    pub end: u64,
    #[prost(uint64, tag = "3")]
    pub pgoff: u64,
    #[prost(uint64, tag = "4")]
    pub shmid: u64,
    #[prost(uint32, tag = "5")]
    pub prot: u32,
    #[prost(uint32, tag = "6")]
    pub flags: u32,
    #[prost(uint32, tag = "7")]
    pub status: u32,
    #[prost(uint64, tag = "8")]
    pub fd: u64,
}

#[derive(Clone, PartialEq, Message)]
pub struct MmEntry {
    #[prost(uint64, tag = "5")]
    pub start_stack: u64,
    #[prost(uint32, tag = "12")]
    pub exe_file_id: u32,
    #[prost(message, repeated, tag = "14")]
    pub vmas: Vec<VmaEntry>,
}

#[derive(Clone, PartialEq, Message)]
pub struct PagemapHead {
    #[prost(uint32, tag = "1")]
    pub pages_id: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct PagemapEntry {
    #[prost(uint64, tag = "1")]
    pub vaddr: u64,
    /// Legacy 32-bit page count (0 in CRIU 4.x when `nr_pages_64` is used).
    #[prost(uint32, tag = "2")]
    pub nr_pages: u32,
    #[prost(bool, optional, tag = "3")]
    pub in_parent: Option<bool>,
    #[prost(uint32, optional, tag = "4")]
    pub flags: Option<u32>,
    /// 64-bit page count used by modern CRIU (`nr_pages` extension).
    #[prost(uint64, optional, tag = "5")]
    pub nr_pages_64: Option<u64>,
}

impl PagemapEntry {
    pub fn page_count(&self) -> u64 {
        match self.nr_pages_64 {
            Some(n) if n > 0 => n,
            _ => u64::from(self.nr_pages),
        }
    }
}

#[derive(Clone, PartialEq, Message)]
pub struct RegFileEntry {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(uint32, tag = "2")]
    pub flags: u32,
    #[prost(uint64, tag = "3")]
    pub pos: u64,
    #[prost(string, tag = "6")]
    pub name: String,
    #[prost(sint32, optional, tag = "7")]
    pub mnt_id: Option<i32>,
    #[prost(uint64, optional, tag = "8")]
    pub size: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct UnixSkEntry {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(uint32, tag = "2")]
    pub ino: u32,
    #[prost(uint32, tag = "3")]
    pub r#type: u32,
    #[prost(uint32, tag = "4")]
    pub state: u32,
    #[prost(uint32, tag = "8")]
    pub peer: u32,
    #[prost(bytes = "vec", optional, tag = "10")]
    pub name: Option<Vec<u8>>,
}

#[derive(Clone, PartialEq, Message)]
pub struct InetSkEntry {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(uint32, tag = "2")]
    pub ino: u32,
    #[prost(uint32, tag = "3")]
    pub family: u32,
    #[prost(uint32, tag = "4")]
    pub r#type: u32,
    #[prost(uint32, tag = "5")]
    pub proto: u32,
    #[prost(uint32, tag = "6")]
    pub state: u32,
    #[prost(uint32, tag = "7")]
    pub src_port: u32,
    #[prost(uint32, tag = "8")]
    pub dst_port: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct MemfdFileEntry {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(uint32, tag = "2")]
    pub flags: u32,
    #[prost(uint64, tag = "3")]
    pub pos: u64,
    #[prost(uint32, tag = "6")]
    pub inode_id: u32,
    #[prost(string, optional, tag = "7")]
    pub name: Option<String>,
    #[prost(uint64, optional, tag = "8")]
    pub size: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct FileEntry {
    #[prost(uint32, tag = "1")]
    pub r#type: u32,
    #[prost(uint32, tag = "2")]
    pub id: u32,
    #[prost(message, optional, tag = "3")]
    pub reg: Option<RegFileEntry>,
    #[prost(message, optional, tag = "4")]
    pub isk: Option<InetSkEntry>,
    #[prost(message, optional, tag = "16")]
    pub usk: Option<UnixSkEntry>,
    #[prost(message, optional, tag = "20")]
    pub memfd: Option<MemfdFileEntry>,
}

#[derive(Clone, PartialEq, Message)]
pub struct FdinfoEntry {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(uint32, tag = "2")]
    pub flags: u32,
    #[prost(uint32, tag = "3")]
    pub r#type: u32,
    #[prost(uint32, tag = "4")]
    pub fd: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct MntEntry {
    #[prost(uint32, tag = "1")]
    pub fstype: u32,
    #[prost(uint32, tag = "2")]
    pub parent_mnt_id: u32,
    #[prost(string, tag = "3")]
    pub root: String,
    #[prost(string, tag = "4")]
    pub mountpoint: String,
    #[prost(string, tag = "5")]
    pub source: String,
    #[prost(string, tag = "6")]
    pub options: String,
    #[prost(uint32, optional, tag = "9")]
    pub mnt_id: Option<u32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct DumpStatsEntry {
    #[prost(uint32, tag = "1")]
    pub freezing_time: u32,
    #[prost(uint32, tag = "2")]
    pub frozen_time: u32,
    #[prost(uint32, tag = "3")]
    pub memdump_time: u32,
    #[prost(uint32, tag = "4")]
    pub memwrite_time: u32,
    #[prost(uint64, tag = "5")]
    pub pages_scanned: u64,
    #[prost(uint64, tag = "6")]
    pub pages_skipped_parent: u64,
    #[prost(uint64, tag = "7")]
    pub pages_written: u64,
    #[prost(uint32, optional, tag = "8")]
    pub irmap_resolve: Option<u32>,
    #[prost(uint64, tag = "9")]
    pub pages_lazy: u64,
}

#[derive(Clone, PartialEq, Message)]
pub struct RestoreStatsEntry {
    #[prost(uint64, tag = "1")]
    pub pages_compared: u64,
    #[prost(uint64, tag = "2")]
    pub pages_skipped_cow: u64,
    #[prost(uint32, tag = "3")]
    pub forking_time: u32,
    #[prost(uint32, tag = "4")]
    pub restore_time: u32,
    #[prost(uint64, optional, tag = "5")]
    pub pages_restored: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct StatsEntry {
    #[prost(message, optional, tag = "1")]
    pub dump: Option<DumpStatsEntry>,
    #[prost(message, optional, tag = "2")]
    pub restore: Option<RestoreStatsEntry>,
}

fn read_u32_le(reader: &mut impl Read) -> Result<Option<u32>> {
    let mut buf = [0u8; 4];
    let mut read = 0;
    while read < 4 {
        let n = reader.read(&mut buf[read..])?;
        if n == 0 {
            if read == 0 {
                return Ok(None);
            }
            bail!("unexpected EOF while reading u32 header");
        }
        read += n;
    }
    Ok(Some(u32::from_le_bytes(buf)))
}

fn open_image(path: &Path) -> Result<Option<BufReader<File>>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("open {}", path.display())),
    };
    let mut reader = BufReader::new(file);
    let Some(magic) = read_u32_le(&mut reader)? else {
        return Ok(None);
    };
    if magic == IMG_COMMON_MAGIC || magic == IMG_SERVICE_MAGIC {
        let _type_magic = read_u32_le(&mut reader)?
            .with_context(|| format!("{}: missing CRIU type magic", path.display()))?;
    }
    Ok(Some(reader))
}

fn read_next_payload(reader: &mut impl Read, path: &Path) -> Result<Option<Vec<u8>>> {
    let Some(len) = read_u32_le(reader)? else {
        return Ok(None);
    };
    let len = usize::try_from(len).context("CRIU message length overflows usize")?;
    // Guard against corrupt files claiming multi-gigabyte protobuf records.
    if len > 256 * 1024 * 1024 {
        bail!(
            "{}: implausible protobuf message length {len}",
            path.display()
        );
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).with_context(|| {
        format!(
            "{}: truncated protobuf payload ({len} bytes)",
            path.display()
        )
    })?;
    Ok(Some(payload))
}

/// Read all protobuf messages of type `M` from a CRIU `.img` file.
/// Returns an empty `Vec` if the file does not exist.
pub fn read_messages<M: Message + Default>(path: &Path) -> Result<Vec<M>> {
    let Some(mut reader) = open_image(path)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    while let Some(payload) = read_next_payload(&mut reader, path)? {
        let msg = M::decode(payload.as_slice())
            .with_context(|| format!("{}: decode protobuf message", path.display()))?;
        out.push(msg);
    }
    Ok(out)
}

/// Read a CRIU `pagemap-<pid>.img` file, whose first message is `PagemapHead`
/// and subsequent messages are `PagemapEntry`.
pub fn read_pagemap(path: &Path) -> Result<Option<(PagemapHead, Vec<PagemapEntry>)>> {
    let Some(mut reader) = open_image(path)? else {
        return Ok(None);
    };
    let Some(head_bytes) = read_next_payload(&mut reader, path)? else {
        return Ok(None);
    };
    let head = PagemapHead::decode(head_bytes.as_slice())
        .with_context(|| format!("{}: decode pagemap_head", path.display()))?;
    let mut entries = Vec::new();
    while let Some(payload) = read_next_payload(&mut reader, path)? {
        let entry = PagemapEntry::decode(payload.as_slice())
            .with_context(|| format!("{}: decode pagemap_entry", path.display()))?;
        entries.push(entry);
    }
    Ok(Some((head, entries)))
}

/// Helper to write a CRIU-framed image file (used by tests and demo fixtures).
pub fn write_messages<M: Message>(
    path: &Path,
    common_magic: u32,
    type_magic: u32,
    messages: &[M],
) -> Result<()> {
    let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    file.write_all(&common_magic.to_le_bytes())?;
    file.write_all(&type_magic.to_le_bytes())?;
    for msg in messages {
        let encoded = msg.encode_to_vec();
        let len = u32::try_from(encoded.len()).context("message exceeds u32")?;
        file.write_all(&len.to_le_bytes())?;
        file.write_all(&encoded)?;
    }
    Ok(())
}

/// Helper to write a CRIU `pagemap-<pid>.img` file (used by tests and demo fixtures).
pub fn write_pagemap(path: &Path, head: &PagemapHead, entries: &[PagemapEntry]) -> Result<()> {
    let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    file.write_all(&IMG_COMMON_MAGIC.to_le_bytes())?;
    file.write_all(&PAGEMAP_MAGIC.to_le_bytes())?;
    let head_bytes = head.encode_to_vec();
    file.write_all(&(head_bytes.len() as u32).to_le_bytes())?;
    file.write_all(&head_bytes)?;
    for entry in entries {
        let encoded = entry.encode_to_vec();
        file.write_all(&(encoded.len() as u32).to_le_bytes())?;
        file.write_all(&encoded)?;
    }
    Ok(())
}
