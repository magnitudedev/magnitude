use super::*;
use crate::accounting::{Book, Wait};
#[cfg(unix)]
use crate::disk::drop_pages;
use crate::disk::{full_rate, grid, Request, Shape, VolumeLines, VolumeReads, LEAST_READ, WIDEST_WINDOW};
use crate::scheduler::{pieces, Engine, Part, Piece, Queue, Queued, RequestState, Span, Standing};
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A volume's curve is the process's one, shared by every reader of the
/// volume: a test that probes or adopts one on the temporary directory's
/// volume shapes every reader opened there after it. A test that probes
/// or adopts, or reads the bulk it depends on, holds the volume.
static TEMPORARY_VOLUME: Mutex<()> = Mutex::new(());

/// Hold [`TEMPORARY_VOLUME`] for this test.
fn temporary_volume() -> std::sync::MutexGuard<'static, ()> {
    TEMPORARY_VOLUME.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Read ahead.
fn ahead() -> Want {
    Want::expected(0, 0.)
}

fn temporary(name: &str, bytes: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "magnitude-reader-{name}-{}.bin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// A due read beside bulk from other readers of its volume (two loads
/// keeping 4 MiB requests queued and an urgent reader keeping its reads
/// ahead queued) waits behind at most the pieces in flight, never behind
/// the bulk queued: within 0.5 s each, on any device a test runs on (a
/// 4 KiB read behind a few MiB in flight). On an RTX 3090 host: p50
/// 0.16 ms, max 0.41; beside 136 busy threads on its 34 cores, max 9.8.
#[test]
fn a_due_read_beside_bulk_waits_only_for_the_pieces_in_flight() {
    let _volume = temporary_volume();
    let path = temporary("demand-beside-bulk", &vec![5u8; 16 << 20]);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let urgent = Urgent { parts: vec![4096], records: 1 };
    let flood = |reader: Reader, want: fn() -> Want, length: usize| {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let sink = Arc::new(Buffer::new(length));
            let mut at = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let range = Range { offset: at, length, into: sink.clone(), at: 0 };
                // SAFETY: the sink is this thread's alone, one request at a time, waited for here.
                let ended = unsafe { reader.request(vec![range], want()) }.unwrap().wait();
                assert!(matches!(ended, Ended::Read { ref failed } if failed.is_empty()), "{ended:?}");
                at = (at + length as u64) % (reader.size() - length as u64);
            }
        })
    };
    let floods = [
        flood(Reader::open(&path, CachePolicy::Uncached).unwrap(), || Want::undated(0.), 4 << 20),
        flood(Reader::open(&path, CachePolicy::Uncached).unwrap(), || Want::undated(0.), 4 << 20),
        flood(Reader::open_urgent(&path, CachePolicy::Uncached, &urgent).unwrap(), ahead, 1 << 20),
    ];
    let reader = Reader::open_urgent(&path, CachePolicy::Uncached, &urgent).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    let sink = Arc::new(Buffer::new(4096));
    let longest = (0..100u64)
        .map(|sample| {
            let range = Range { offset: (sample * 7919 * 4096) % (reader.size() - 4096), length: 4096, into: sink.clone(), at: 0 };
            let began = Instant::now();
            // SAFETY: the sink is read by one request at a time, waited for here.
            let ended = unsafe { reader.request(vec![range], Want::now()) }.unwrap().wait();
            assert!(matches!(ended, Ended::Read { ref failed } if failed.is_empty()), "{ended:?}");
            began.elapsed().as_secs_f64() * 1e3
        })
        .fold(0., f64::max);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for thread in floods {
        thread.join().unwrap();
    }
    std::fs::remove_file(path).unwrap();
    assert!(longest < 500., "a due read waited {longest:.1} ms behind bulk");
}

/// Each range of `ranges`, `(offset, length)`, read as one due request
/// into a buffer of its own: its bytes, or the error that kept them
/// from landing.
fn read(source: &Reader, ranges: &[(u64, usize)]) -> Vec<Result<Vec<u8>, String>> {
    let buffers = ranges
        .iter()
        .map(|(_, length)| Arc::new(Buffer::new(*length)))
        .collect::<Vec<_>>();
    let landing = ranges
        .iter()
        .zip(&buffers)
        .map(|((offset, length), buffer)| Range {
            offset: *offset,
            length: *length,
            into: buffer.clone(),
            at: 0,
        })
        .collect();
    let ended = unsafe { source.request(landing, Want::now()) }.unwrap().wait();
    let Ended::Read { failed } = ended else {
        panic!("the request ended {ended:?}")
    };
    let failed = failed.into_iter().collect::<HashMap<_, _>>();
    buffers
        .into_iter()
        .enumerate()
        .map(|(index, buffer)| match failed.get(&index) {
            Some(error) => Err(error.to_string()),
            // SAFETY: the request has ended.
            None => Ok(unsafe { buffer.bytes() }.to_vec()),
        })
        .collect()
}

/// Under either policy every range lands exactly as stored: through a
/// cached reader's worker buffers, and an uncached one's straight reads
/// where they align.
#[test]
fn ranges_read_as_stored_whatever_their_alignment_and_order() {
    // A file whose size is no multiple of the block, nor of a piece.
    let bytes = (0..3 * LEAST_READ as usize + 777)
        .map(|index| (index * 31 % 251) as u8)
        .collect::<Vec<_>>();
    let path = temporary("ranges", &bytes);
    for policy in [CachePolicy::Uncached, CachePolicy::Cached] {
        let source = Reader::open(&path, policy).unwrap();
        assert_eq!(source.size(), bytes.len() as u64);
        let ranges = [
            (5000u64, 90usize),
            (3, 90),
            (4090, 90),
            (bytes.len() as u64 - 90, 90),
            (5000, 90),
            (0, bytes.len()),
            (2 * ALIGNMENT, 0),
            (LEAST_READ - 10, 2 * LEAST_READ as usize + 20),
        ];
        let read = read(&source, &ranges);
        for (index, (offset, length)) in ranges.iter().enumerate() {
            let offset = *offset as usize;
            assert_eq!(
                read[index],
                Ok(bytes[offset..offset + length].to_vec()),
                "{policy:?} range {index}"
            );
        }
    }
    std::fs::remove_file(path).unwrap();
}

/// A read's end is its volume's last, whoever reads next: what a waiter on
/// a read judges the volume's progress by.
#[test]
fn the_engines_work_shows_each_volumes_last_end() {
    let path = temporary("last-end", &vec![4u8; 4 * LEAST_READ as usize]);
    let reader = Reader::open(&path, CachePolicy::Cached).unwrap();
    let began = Instant::now();
    let sink = Arc::new(Buffer::new(LEAST_READ as usize));
    let range = Range { offset: 0, length: LEAST_READ as usize, into: sink, at: 0 };
    // SAFETY: the sink is this request's alone, waited for here.
    let ended = unsafe { reader.request(vec![range], Want::now()) }.unwrap().wait();
    assert!(matches!(ended, Ended::Read { ref failed } if failed.is_empty()), "{ended:?}");
    let last = *engine_work().last_ended.get(&reader.volume()).expect("the volume ended a piece");
    assert!(last >= began && last <= Instant::now(), "the end is the read's");
    std::fs::remove_file(&path).unwrap();
}

/// A request's hook runs once, with how it ended: registered before it
/// ends, on the thread that ends it; registered after, at once. A request
/// of no piece ends at its submission. Each hook is waited for through
/// what it sends, never through time.
#[test]
fn a_requests_hook_runs_once_with_how_it_ended() {
    let path = temporary("hook", &vec![3u8; 4 * LEAST_READ as usize]);
    let reader = Reader::open(&path, CachePolicy::Uncached).unwrap();
    let sink = Arc::new(Buffer::new(3 * LEAST_READ as usize));
    let range = Range { offset: 0, length: 3 * LEAST_READ as usize, into: sink.clone(), at: 0 };
    let (sent, ran) = std::sync::mpsc::channel::<Ended>();
    let job = unsafe { reader.request(vec![range], Want::now()) }.unwrap();
    let send = sent.clone();
    job.on_end(move |ended| send.send(ended.clone()).unwrap());
    assert!(matches!(job.wait(), Ended::Read { .. }));
    assert!(matches!(ran.recv().unwrap(), Ended::Read { failed } if failed.is_empty()));
    let send = sent.clone();
    job.on_end(move |ended| send.send(ended.clone()).unwrap());
    assert!(ran.try_recv().is_ok(), "a hook after the end runs at once");
    let outside = Range { offset: 8 * LEAST_READ, length: 1, into: sink, at: 0 };
    let failed = unsafe { reader.request(vec![outside], Want::now()) }.unwrap();
    failed.on_end(move |ended| sent.send(ended.clone()).unwrap());
    assert!(matches!(ran.try_recv().unwrap(), Ended::Read { failed } if failed.len() == 1), "a request of no piece ended at its submission");
    assert!(ran.try_recv().is_err(), "each hook ran once");
    drop((job, failed));
    std::fs::remove_file(path).unwrap();
}

/// The request's end is set before its hook is announced: whatever a
/// hook wakes finds the request ended. The interleaving that hung the
/// suite (residency woken by a conveyor read's hook, finding the read still
/// in flight and staying asked, with no event left to wake it) is driven
/// by construction: the hook itself asks whether the request runs, the
/// question a woken `Conveyor::quiet` asks through `Ticket::running`. It
/// finds it ended, for a request a worker ends, for one of no piece, and
/// for one cancelled (asked through its reader's requests outstanding, as
/// the handle is being dropped).
#[test]
fn a_hook_finds_its_request_ended() {
    let path = temporary("ended-first", &vec![4u8; 4 * LEAST_READ as usize]);
    let reader = Reader::open(&path, CachePolicy::Uncached).unwrap();
    let sink = Arc::new(Buffer::new(LEAST_READ as usize));
    let (sent, ran) = std::sync::mpsc::channel::<bool>();
    // Whether the request runs, asked from inside its hook.
    let ask = |request: Arc<Handle>, sent: std::sync::mpsc::Sender<bool>| {
        let asked = request.clone();
        request.on_end(move |_| sent.send(asked.wait_until(Instant::now()).is_none()).unwrap());
    };
    let range = |sink: &Arc<Buffer>, offset| Range { offset, length: LEAST_READ as usize, into: sink.clone(), at: 0 };
    // Ended by the worker that reads its piece.
    let read = Arc::new(unsafe { reader.request(vec![range(&sink, 0)], Want::now()) }.unwrap());
    ask(read.clone(), sent.clone());
    assert!(!ran.recv().unwrap(), "a hook saw its read still running");
    // Ended at its submission (no piece in the file).
    let outside = Arc::new(unsafe { reader.request(vec![range(&sink, 8 * LEAST_READ)], Want::now()) }.unwrap());
    ask(outside.clone(), sent.clone());
    assert!(!ran.recv().unwrap());
    // Ended by its cancellation, its hook registered first.
    let late = Arc::new(Buffer::new(LEAST_READ as usize));
    let cancelled = unsafe { reader.request(vec![range(&late, LEAST_READ)], Want::undated(0.)) }.unwrap();
    let outstanding = reader.outstanding();
    cancelled.on_end(move |_| sent.send(outstanding.requests() > 0).unwrap());
    drop(cancelled);
    assert!(!ran.recv().unwrap());
    drop((read, outside));
    std::fs::remove_file(path).unwrap();
}

/// A cached piece lands through its worker's buffer even where it could
/// be read straight into its sink; an uncached one is read straight.
#[test]
fn a_cached_piece_lands_through_the_buffer() {
    let path = temporary("straight", &vec![1u8; 2 * LEAST_READ as usize]);
    let mut sink = Buffer::new(LEAST_READ as usize);
    let piece = Piece {
        start: 0,
        end: LEAST_READ,
        parts: vec![Part {
            range: 0,
            from: 0,
            length: LEAST_READ as usize,
            sink: NonNull::new(sink.bytes_mut().as_mut_ptr()).unwrap(),
        }],
    };
    let lands_straight = |policy| {
        let reader = Reader::open(&path, policy).unwrap();
        reader.file.lands_straight(&piece)
    };
    assert!(lands_straight(CachePolicy::Uncached));
    assert!(!lands_straight(CachePolicy::Cached));
    std::fs::remove_file(path).unwrap();
}

/// Whether every page of `length` bytes at `offset` of the file at
/// `path` is in the file cache.
#[cfg(unix)]
fn resident(path: &Path, offset: u64, length: usize) -> bool {
    let (cached, pages) = cached_pages(path, offset, length as u64).unwrap();
    cached == pages
}

/// A cached read keeps the pages it read in the file cache, from a file
/// written without leaving them there.
#[cfg(unix)]
#[test]
fn a_cached_read_keeps_its_pages() {
    let path = temporary("pages", &vec![7u8; 8 * LEAST_READ as usize]);
    let written = File::open(&path).unwrap();
    written.sync_all().unwrap();
    drop_pages(&written, 0, 8 * LEAST_READ).unwrap();
    let reader = Reader::open(&path, CachePolicy::Cached).unwrap();
    let (offset, length) = (LEAST_READ + 100, 3 * LEAST_READ as usize);
    // Linux drops a synced file's pages.
    #[cfg(target_os = "linux")]
    assert!(!resident(&path, offset, length));
    assert!(read(&reader, &[(offset, length)])[0].is_ok());
    assert!(resident(&path, offset, length));
    std::fs::remove_file(path).unwrap();
}

/// A file the cache holds whole is evicted, and the uncached reads after
/// leave none of it cached: they reach storage, as a probe timing them
/// needs.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn an_evicted_file_is_read_from_storage() {
    let length = 8 * LEAST_READ;
    let path = temporary("evicted", &vec![5u8; length as usize]);
    // Written back first: a page not yet on storage cannot be dropped,
    // and a model file's never are.
    File::open(&path).unwrap().sync_all().unwrap();
    std::fs::read(&path).unwrap();
    assert!(resident(&path, 0, length as usize), "a file just written and read is cached");
    let reader = Reader::open(&path, CachePolicy::Uncached).unwrap();
    reader.evict_cached().unwrap();
    assert_eq!(cached_pages(&path, 0, length).unwrap().0, 0);
    assert!(read(&reader, &[(LEAST_READ, 2 * LEAST_READ as usize)])[0].is_ok());
    assert_eq!(cached_pages(&path, 0, length).unwrap().0, 0, "an uncached read caches nothing");
    std::fs::remove_file(path).unwrap();
}

/// A range that cannot be read fails alone: the ranges of other reads
/// are read, whether the range lies outside the file as opened or the
/// file was cut short under the open source.
#[test]
fn a_failed_read_fails_only_the_ranges_it_serves() {
    let bytes = (0..256 * ALIGNMENT as usize)
        .map(|index| (index * 7 % 253) as u8)
        .collect::<Vec<_>>();
    let path = temporary("failed", &bytes);
    let source = Reader::open(&path, CachePolicy::Uncached).unwrap();
    // Cut the file to its first half: reads of the second half end
    // short. The ranges each side lie farther apart than reads join.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(128 * ALIGNMENT)
        .unwrap();
    let ranges = [
        (100u64, 90usize),
        (192 * ALIGNMENT, 90),
        (bytes.len() as u64 - 1, 2),
        (16 * ALIGNMENT, 90),
    ];
    let read = read(&source, &ranges);
    assert_eq!(read[0], Ok(bytes[100..190].to_vec()));
    assert!(read[1].is_err());
    assert!(read[2].is_err());
    let at = 16 * ALIGNMENT as usize;
    assert_eq!(read[3], Ok(bytes[at..at + 90].to_vec()));
    std::fs::remove_file(path).unwrap();
}

/// A request whose piece fails ends with its ranges failed; a request made
/// beside it lands every range.
#[test]
fn a_failed_piece_fails_only_its_request() {
    let bytes = (0..16 * LEAST_READ as usize)
        .map(|index| (index * 13 % 241) as u8)
        .collect::<Vec<_>>();
    let path = temporary("job", &bytes);
    let source = Reader::open(&path, CachePolicy::Uncached).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(8 * LEAST_READ)
        .unwrap();
    let short = Arc::new(Buffer::new(2 * LEAST_READ as usize));
    let whole = Arc::new(Buffer::new(3 * LEAST_READ as usize));
    let range = |offset: u64, sink: &Arc<Buffer>| Range {
        offset,
        length: sink.region().1,
        into: sink.clone(),
        at: 0,
    };
    let (failing, landing) = unsafe {
        (
            source
                .request(vec![range(10 * LEAST_READ, &short)], Want::now())
                .unwrap(),
            source
                .request(vec![range(LEAST_READ + 5, &whole)], Want::now())
                .unwrap(),
        )
    };
    assert!(matches!(failing.wait(), Ended::Read { failed } if failed.len() == 1));
    assert!(matches!(landing.wait(), Ended::Read { failed } if failed.is_empty()));
    drop((failing, landing));
    let at = LEAST_READ as usize + 5;
    // SAFETY: both requests have ended.
    let whole = unsafe { whole.bytes() };
    assert_eq!(whole, &bytes[at..at + whole.len()]);
    std::fs::remove_file(path).unwrap();
}

fn sink() -> NonNull<u8> {
    NonNull::dangling()
}

/// A coalesced piece's parts, each alone, are read over their own aligned
/// bytes within the piece: a failure the piece read can be told apart by
/// part, and one in a gap between them fails neither.
#[test]
fn a_coalesced_pieces_parts_read_alone_over_their_own_blocks() {
    let range = |offset: u64, length: usize| Span { offset, length, sink: sink() };
    let ranges = [range(0, 90), range(ALIGNMENT + 100, 90)];
    let pieces = pieces(&[(0, ranges[0]), (1, ranges[1])], 10_000_000, LEAST_READ, LEAST_READ);
    assert_eq!(pieces.len(), 1, "near ranges share one piece");
    let alone = pieces[0]
        .parts_alone()
        .map(|piece| (piece.start, piece.end, piece.parts.iter().map(|part| (part.range, part.from, part.length)).collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    assert_eq!(alone, [(0, ALIGNMENT, vec![(0, 0, 90)]), (ALIGNMENT, 2 * ALIGNMENT, vec![(1, 100, 90)])]);
}

/// Near ranges share a read and far ones do not; a read is split into
/// pieces of at most `LEAST_READ`, each serving the parts of the ranges it
/// covers.
#[test]
fn reads_coalesce_then_split_into_pieces() {
    let range = |offset: u64, length: usize| Span {
        offset,
        length,
        sink: sink(),
    };
    let second = ALIGNMENT + 100;
    let ranges = [
        range(0, 90),
        range(second, 90),
        range(2_000_000, 90),
        range(1_000_000, 3 * LEAST_READ as usize),
    ];
    let pieces = pieces(&[0, 1, 3, 2].map(|index| (index, ranges[index])), 10_000_000, LEAST_READ, LEAST_READ);
    let spans = pieces
        .iter()
        .map(|piece| (piece.start, piece.end))
        .collect::<Vec<_>>();
    let start = 1_000_000 - 1_000_000 % ALIGNMENT;
    let end = (1_000_000 + 3 * LEAST_READ).div_ceil(ALIGNMENT) * ALIGNMENT;
    let far = 2_000_000 - 2_000_000 % ALIGNMENT;
    assert_eq!(
        spans,
        [
            (0, 2 * ALIGNMENT),
            (start, start + LEAST_READ),
            (start + LEAST_READ, start + 2 * LEAST_READ),
            (start + 2 * LEAST_READ, start + 3 * LEAST_READ),
            (start + 3 * LEAST_READ, end),
            (far, far + ALIGNMENT),
        ]
    );
    let parts = |piece: &Piece| {
        piece
            .parts
            .iter()
            .map(|part| (part.range, part.from, part.length))
            .collect::<Vec<_>>()
    };
    assert_eq!(parts(&pieces[0]), [(0, 0, 90), (1, second as usize, 90)]);
    let skip = (1_000_000 - start) as usize;
    assert_eq!(parts(&pieces[1]), [(3, skip, LEAST_READ as usize - skip)]);
    assert_eq!(parts(&pieces[2]), [(3, 0, LEAST_READ as usize)]);
    assert_eq!(parts(&pieces[4]), [(3, 0, skip)]);
}

/// A link of its own, sharing nothing: due depth and knee `(due, knee)`,
/// its pieces cut at `read`.
fn volume(device: u64, (due, knee): (u64, u64), read: u64) -> VolumeReads {
    VolumeReads { id: Volume(device), shape: Shape { due, stream_due: due, knee, ahead_read: read, due_read: read, cores: 0. } }
}

/// A queued request of its own, `pieces` pieces long, on a link of no
/// bound.
fn queued(pieces: usize) -> (Queued, Arc<RequestState>) {
    let state = RequestState::new(pieces, Vec::new(), Arc::default(), Vec::new());
    let path = std::env::current_exe().unwrap();
    let file = Reader::open(path, CachePolicy::Uncached)
        .unwrap()
        .file;
    let volume = volume(0, (u64::MAX, u64::MAX), LEAST_READ);
    let mut request = Queued::new(
        state.clone(),
        file,
        volume.clone(),
        crate::scheduler::need(&volume),
        (0..pieces as u64)
            .map(|index| Piece {
                start: index,
                end: index + 1,
                parts: Vec::new(),
            })
            .collect(),
    );
    request.need.submitted(request.pieces.make_contiguous()).unwrap();
    (request, state)
}

/// A queued request on `volume`'s link of pieces `[start, end)`.
fn queued_on(volume: &VolumeReads, spans: &[(u64, u64)]) -> Queued {
    let (request, _) = queued(0);
    let mut request = Queued::new(
        request.state,
        request.file,
        volume.clone(),
        crate::scheduler::need(volume),
        spans
            .iter()
            .map(|&(start, end)| Piece { start, end, parts: Vec::new() })
            .collect(),
    );
    request.need.submitted(request.pieces.make_contiguous()).unwrap();
    request
}

/// Pieces are taken by want (due first; of reads ahead, a dated one before
/// every undated one, of the dated the sooner step, then the greater value,
/// the likelier used), then by submission, then in their request's order; a
/// reprice moves a request ahead, or behind. Each piece ends as it is
/// taken, so none waits on a parked one in flight.
#[test]
fn pieces_are_taken_most_urgent_first() {
    let mut queue = Queue::default();
    let mut states = Vec::new();
    let push = |queue: &mut Queue, states: &mut Vec<Arc<RequestState>>, want, pieces| {
        let (request, state) = queued(pieces);
        states.push(state);
        queue.push(request, want).0
    };
    // A load's request, though submitted first, is read behind every
    // expected one.
    push(&mut queue, &mut states, Want::undated(0.), 1);
    push(&mut queue, &mut states, Want::expected(1, 0.), 1);
    push(&mut queue, &mut states, Want::expected(1, 0.3), 2);
    push(&mut queue, &mut states, Want::expected(1, 0.5), 1);
    push(&mut queue, &mut states, Want::now(), 1);
    let last = push(&mut queue, &mut states, Want::expected(1, 0.), 1);
    let demoted = push(&mut queue, &mut states, Want::expected(1, 0.), 1);
    push(&mut queue, &mut states, Want::expected(1, 0.9), 1);
    push(&mut queue, &mut states, Want::expected(2, 1.), 1);
    push(&mut queue, &mut states, Want::expected(0, 0.1), 1);
    // Each take as (the request's index in submission, the piece), ended.
    let take = |queue: &mut Queue, states: &[Arc<RequestState>]| {
        let taken = queue.take().unwrap();
        queue.ended(taken.returned(Instant::now(), true));
        let request = states.iter().position(|known| Arc::ptr_eq(known, &taken.state));
        (request.unwrap(), taken.piece.start)
    };
    assert_eq!(take(&mut queue, &states), (4, 0), "due first");
    queue.reprice(last, Want::now());
    queue.reprice(demoted, Want::undated(0.));
    assert_eq!(take(&mut queue, &states), (5, 0), "repriced to now: due");
    assert_eq!(take(&mut queue, &states), (9, 0), "the soonest step's read ahead, though the least likely and submitted last");
    assert_eq!(take(&mut queue, &states), (7, 0), "then the next step's likeliest, though submitted last of it");
    assert_eq!(take(&mut queue, &states), (3, 0), "then the likelier");
    assert_eq!(take(&mut queue, &states), (2, 0));
    assert_eq!(take(&mut queue, &states), (2, 1));
    assert_eq!(take(&mut queue, &states), (1, 0), "of one step and value, the first submitted");
    assert_eq!(take(&mut queue, &states), (8, 0), "a later step's, though certain");
    assert_eq!(take(&mut queue, &states), (0, 0));
    assert_eq!(take(&mut queue, &states), (6, 0), "repriced undated: behind the earlier undated one");
    assert!(queue.take().is_none());
}

/// A certain read ahead stays read ahead ("Order and depth"): a step parked
/// on a read submitted after it reads first, and the read ahead is then
/// taken as one, counted against the knee, not the due depth.
#[test]
fn a_certain_expectation_stays_read_ahead() {
    let mut queue = Queue::default();
    let (expected, _) = queued(1);
    queue.push(expected, Want::expected(0, 1.));
    let (parked, parked_state) = queued(1);
    queue.push(parked, Want::now());
    let first = queue.take().unwrap();
    assert!(Arc::ptr_eq(&first.state, &parked_state) && first.standing.due(), "the parked read first");
    queue.ended(first.returned(Instant::now(), true));
    assert!(!queue.take().unwrap().standing.due(), "an expectation parks nothing");
}

/// A cancelled request gives up the pieces no worker took, a started one
/// too, once; and a request with no piece ends at once.
#[test]
fn a_cancel_gives_up_the_pieces_no_worker_took() {
    let mut queue = Queue::default();
    let (started, _) = queue.push(queued(3).0, Want::now());
    let (untouched, _) = queued(2);
    let (untouched, _) = queue.push(untouched, Want::now());
    queue.take().unwrap();
    assert_eq!(queue.cancel(started).unwrap().0.pieces.len(), 2);
    assert!(queue.cancel(started).is_none());
    assert_eq!(queue.cancel(untouched).unwrap().0.pieces.len(), 2);
    assert!(queue.cancel(untouched).is_none());
    assert!(queue.take().is_none());
    let (empty, state) = queued(0);
    queue.push(empty, Want::now());
    assert!(matches!(
        state.progress.lock().unwrap().ended,
        Some(Ended::Read { ref failed }) if failed.is_empty()
    ));
}

/// A range past the host's file domain is refused, not wrapped.
#[cfg(unix)]
#[test]
fn cached_pages_refuses_a_range_past_the_file_domain() {
    let path = temporary("domain", &[0u8; 16]);
    for (offset, length) in [(u64::MAX - 8, 16), (u64::MAX - 8, 0), (1 << 63, 1 << 62)] {
        assert!(matches!(cached_pages(&path, offset, length), Err(Error::Invalid(_))));
    }
    std::fs::remove_file(path).unwrap();
}

/// A reader of a source reads the file the source has open, by either
/// policy, after its path names another: never the replacement's bytes.
#[test]
fn a_reader_reads_its_sources_file_after_the_path_is_replaced() {
    let original = vec![3u8; 2 * ALIGNMENT as usize];
    let path = temporary("replaced", &original);
    let source = OpenFile::open(&path).unwrap();
    let replacement = temporary("replacement", &vec![9u8; original.len()]);
    std::fs::rename(&replacement, &path).unwrap();
    for policy in [CachePolicy::Cached, CachePolicy::Uncached] {
        let reader = Reader::of(&source, policy).unwrap();
        assert_eq!(read(&reader, &[(0, original.len())]), [Ok(original.clone())], "{policy:?}");
    }
    std::fs::remove_file(path).unwrap();
}

/// A dropped handle's pieces no worker took never read: the ranges they
/// served, exactly those, end cancelled, and no worker takes them; a piece
/// in flight reads on, and its end ends the request. Driven on an engine
/// of its own with no worker, so which pieces are in flight is the test's:
/// of four pieces, one taken (as a worker takes it), three cancelled.
#[test]
fn a_dropped_handles_unstarted_pieces_never_read() {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    let engine = ENGINE.get_or_init(Engine::new);
    let (mut queued, state) = queued(4);
    let piece = |start: u64, range: usize| Piece {
        start,
        end: start + LEAST_READ,
        parts: vec![Part { range, from: 0, length: LEAST_READ as usize, sink: NonNull::dangling() }],
    };
    queued.pieces = (0..4).map(|at| piece(at * 3 * LEAST_READ, at as usize)).collect();
    let (id, _) = engine.queue().push(queued, Want::undated(0.));
    let handle = Handle { id, ending: crate::scheduler::Ending(state.clone()), engine };
    let taken = engine.queue().take().expect("a piece to take");
    drop(handle);
    assert!(engine.queue().take().is_none(), "a cancelled piece was taken");
    assert!(state.progress.lock().unwrap().ended.is_none(), "the taken piece reads on");
    // The taken piece's end, as its worker ends it.
    taken.state.pieces_ended(1, [], None);
    let Some(Ended::Read { failed }) = state.progress.lock().unwrap().ended.clone() else { panic!("a cancelled request reads on") };
    assert_eq!(failed.iter().map(|(range, _)| *range).collect::<Vec<_>>(), [1, 2, 3], "the ranges that ended cancelled");
    assert!(failed.iter().all(|(_, error)| matches!(**error, Error::Cancelled)));
}

/// A read returning while a worker holds `engine.queue()` and enters
/// `engine.work.wait(queue)` must never lose its wakeup: `read_returned`
/// synchronizes on `engine.queue()` so the freed flight slot wakes the
/// waiting worker to take the next queued piece.
#[test]
fn read_returned_never_loses_condvar_wakeup_under_contention() {
    let engine = Arc::new(Engine::new());
    let (mut first_req, _s1) = queued(1);
    first_req.pieces = [Piece { start: 0, end: LEAST_READ, parts: vec![Part { range: 0, from: 0, length: LEAST_READ as usize, sink: NonNull::dangling() }] }].into();
    let (mut second_req, _s2) = queued(1);
    second_req.pieces = [Piece { start: LEAST_READ, end: 2 * LEAST_READ, parts: vec![Part { range: 0, from: 0, length: LEAST_READ as usize, sink: NonNull::dangling() }] }].into();

    // Limit knee to 1 piece so second_req waits until first_req returns.
    let mut shape = first_req.volume.shape;
    shape.knee = LEAST_READ;
    shape.due = LEAST_READ;
    let volume = crate::disk::VolumeReads { id: first_req.volume.id, shape };
    first_req.volume = volume.clone();
    second_req.volume = volume;

    {
        let mut q = engine.queue();
        q.push(first_req, Want::undated(0.));
        q.push(second_req, Want::undated(1.));
    }
    let taken = engine.queue().take().expect("first piece to take");
    assert!(engine.queue().take().is_none(), "second piece blocked while first is in flight");

    // Hold `engine.queue()` as a worker about to sleep on `engine.work.wait`,
    // spawn a thread calling `read_returned`, then enter `wait`.
    let held = engine.queue();
    let returned = taken.returned(Instant::now(), true);
    let engine_bg = engine.clone();
    let bg = std::thread::spawn(move || {
        engine_bg.read_returned(returned);
    });
    // Give the background thread a moment to contend on `engine.queue()` before
    // we release it atomically inside `work.wait`.
    std::thread::sleep(Duration::from_millis(10));
    let (mut q, timed_out) = engine.work.wait_timeout(held, Duration::from_secs(2)).unwrap();
    assert!(!timed_out.timed_out(), "read_returned lost its condvar wakeup");
    let next = q.take().expect("second piece must be ready after wakeup");
    assert_ne!(next.piece.start, taken.piece.start, "must take the remaining queued piece");
    let link = &q.links[&taken.volume.id];
    assert_eq!(link.book.requests(), 1);
    drop(q);
    bg.join().unwrap();
}

/// Repricing a queued request to its exact current `Want` must be a no-op
/// returning 0 wakes (avoiding spurious worker wakeups and BTreeMap churn).
#[test]
fn noop_reprice_returns_zero_wakes() {
    let mut queue = Queue::default();
    let (mut req, _state) = queued(1);
    req.pieces = [Piece { start: 0, end: LEAST_READ, parts: vec![Part { range: 0, from: 0, length: LEAST_READ as usize, sink: NonNull::dangling() }] }].into();
    let want = Want::undated(1.0);
    let (id, woken) = queue.push(req, want);
    assert!(woken > 0, "initial push should admit the piece");
    assert_eq!(queue.reprice(id, want), 0, "no-op reprice must not wake workers");
    assert!(queue.reprice(id, Want::undated(0.5)) > 0, "actual priority change should still return room");
}

/// A request whose handle drops before it is waited for is cancelled or
/// finishes, and lands nothing past its end: what a worker had taken
/// reads on, whole.
#[test]
fn a_dropped_request_is_cancelled_or_finishes() {
    let bytes = vec![7u8; 4 * LEAST_READ as usize];
    let path = temporary("cancel", &bytes);
    let source = Reader::open(&path, CachePolicy::Uncached).unwrap();
    let sink = Arc::new(Buffer::new(LEAST_READ as usize));
    let range = Range { offset: 0, length: LEAST_READ as usize, into: sink.clone(), at: 0 };
    let request = unsafe { source.request(vec![range], ahead()) }.unwrap();
    let (sent, ended) = std::sync::mpsc::channel();
    request.on_end(move |_| sent.send(()).unwrap());
    drop(request);
    ended.recv().unwrap();
    // Cancelled before a worker took its one piece, or read whole by
    // then.
    // SAFETY: the request has ended.
    let sink = unsafe { sink.bytes() };
    assert!(sink.iter().all(|byte| *byte == 0) || sink.iter().all(|byte| *byte == 7));
    std::fs::remove_file(path).unwrap();
}

/// A request's reader reads by the rule before's figures where only those
/// are adopted for it (whatever curve its volume holds for other requests),
/// and by the curve once it holds the request's lone times.
#[test]
fn a_reader_reads_by_the_earlier_choice_until_the_curve_holds_its_request() {
    let _volume = temporary_volume();
    let path = temporary("adopted", &[5u8; 4096]);
    let source = OpenFile::open(&path).unwrap();
    // A key its own, as a volume's other tests choose for `None`.
    let urgent = Urgent { parts: vec![4096, 8192, 12288], records: 3 };
    let earlier = EarlierChoice { window: 4 << 20, demand: 8 << 20, read: 256 << 10, demand_read: 1 << 20, cores: 1.5 };
    adopt_earlier(&source, Some(&urgent), earlier).unwrap();
    let adopted = Reader::open_urgent(&path, CachePolicy::Uncached, &urgent).unwrap().volume.shape;
    assert_eq!((adopted.due, adopted.knee, adopted.ahead_read, adopted.due_read), (8 << 20, 4 << 20, 256 << 10, 1 << 20));
    assert_eq!(read_cores([&source], &urgent).unwrap(), 1.5);
    let point = |window: u64, rate: f64| Point { read: LEAST_READ, window, rate: rate * 1e9, spread: 0.01e9, cores: 2. };
    let ranges = vec![Curve::range_point(&urgent, 1, 0.5e9, 0.01e9, 1.), Curve::range_point(&urgent, 2, 0.9e9, 0.01e9, 1.)];
    let curve = Curve { points: vec![point(LEAST_READ, 0.4), point(4 * LEAST_READ, 1.5), point(16 * LEAST_READ, 3.)], lone: vec![Lone { read: LEAST_READ, seconds: 1e-3, error: 1e-5 }], ranges };
    adopt_volume(&source, Some(&urgent), &curve).unwrap();
    let probed = Reader::open_urgent(&path, CachePolicy::Uncached, &urgent).unwrap().volume.shape;
    let request = Request { urgent: &urgent, lone: &curve.lone, ranges: &curve.ranges };
    assert_eq!(probed, Shape::of(&curve.points, Some(request)), "the curve, once it holds the request");
    assert_eq!(read_cores([&source], &urgent).unwrap(), 2.);
    std::fs::remove_file(path).unwrap();
}

/// A read ahead cancelled behind a due one ends with what it had in
/// flight, its range failed `Cancelled` unless every piece of it was taken,
/// and the due read ahead of it lands whole.
#[test]
fn a_cancelled_read_ahead_ends_with_what_it_had_in_flight_and_the_due_one_lands() {
    let _volume = temporary_volume();
    let probed = temporary("cancel-knee", &[5u8; 4096]);
    probe_volume(&OpenFile::open(&probed).unwrap(), None).unwrap();
    let knee = Reader::open(&probed, CachePolicy::Uncached).unwrap().knee();
    std::fs::remove_file(probed).unwrap();
    let bytes = vec![5u8; 4 * knee as usize];
    let path = temporary("cancel-ahead", &bytes);
    let source = Reader::open(&path, CachePolicy::Uncached).unwrap();
    let due = Arc::new(Buffer::new(bytes.len()));
    let read_ahead = Arc::new(Buffer::new(2 * LEAST_READ as usize));
    let range = |sink: &Arc<Buffer>| Range { offset: 0, length: sink.region().1, into: sink.clone(), at: 0 };
    // SAFETY: each sink is its request's alone, which ends before it is read.
    let demanded = unsafe { source.request(vec![range(&due)], Want::now()) }.unwrap();
    let ahead = unsafe { source.request(vec![range(&read_ahead)], ahead()) }.unwrap();
    let (sent, ended) = std::sync::mpsc::channel();
    ahead.on_end(move |ended| sent.send(ended.clone()).unwrap());
    drop(ahead);
    match ended.recv().unwrap() {
        // SAFETY: the request has ended.
        Ended::Read { failed } if failed.is_empty() => assert!(unsafe { read_ahead.bytes() }.iter().all(|byte| *byte == 5)),
        Ended::Read { failed } => assert!(failed.len() == 1 && matches!(*failed[0].1, Error::Cancelled)),
        Ended::Panicked(panic) => panic.resume(),
    }
    assert!(matches!(demanded.wait(), Ended::Read { failed } if failed.is_empty()));
    // SAFETY: the request has ended.
    assert!(unsafe { due.bytes() }.iter().all(|byte| *byte == 5));
    std::fs::remove_file(path).unwrap();
}

/// An unprobed volume falls back to `Shape::PENDING` with modern NVMe/SSD
/// defaults: 1 MiB reads (scaling to `urgent.whole_range().clamp(1 MiB, 4 MiB)`
/// for larger experts), a `WIDEST_WINDOW` (64 MiB) knee (scaling to
/// `4 * expert_bytes` when that exceeds `WIDEST_WINDOW`), and a `WIDEST_WINDOW`
/// due depth (`queue_depth() == 129` at 1 MiB reads).
#[test]
fn unprobed_volume_uses_sane_pending_shape() {
    const MIB: u64 = 1024 * 1024;
    let lines = VolumeLines::default();
    let urgent = Urgent { parts: vec![460 * 1024; 3], records: 8 };
    for shape in [Shape::PENDING, lines.shape(None), lines.shape(Some(&urgent))] {
        assert_eq!(shape, Shape::PENDING);
        assert_eq!(shape.due, WIDEST_WINDOW);
        assert_eq!(shape.knee, WIDEST_WINDOW);
        assert_eq!(shape.due_read, MIB);
        assert_eq!(shape.ahead_read, MIB);
        assert_eq!(shape.queue_depth(), 129);
    }
    // Large 8.66 MiB DeepSeek-like expert scales pending piece size to 4 MiB
    // while fitting 4 full experts inside WIDEST_WINDOW (64 MiB).
    let deepseek = Urgent { parts: vec![3 * MIB; 3], records: 8 };
    let ds_shape = lines.shape(Some(&deepseek));
    assert_eq!(ds_shape.due_read, 4 * MIB);
    assert_eq!(ds_shape.ahead_read, 4 * MIB);
    assert_eq!(ds_shape.knee, WIDEST_WINDOW);
    assert_eq!(ds_shape.due, WIDEST_WINDOW);
    // Experts larger than 16 MiB scale knee/due to 4 * expert_bytes, keeping
    // piece size clamped at 4 MiB.
    let huge = Urgent { parts: vec![6 * MIB; 3], records: 8 };
    let huge_shape = lines.shape(Some(&huge));
    assert_eq!(huge_shape.due_read, 4 * MIB);
    assert_eq!(huge_shape.ahead_read, 4 * MIB);
    assert_eq!(huge_shape.knee, 72 * MIB);
    assert_eq!(huge_shape.due, 72 * MIB);
}

/// `Standing::Streamed` (prompt conveyor) cuts pieces at `Shape::stream_read()`
/// (`ahead_read.max(4 MiB)`) rather than decode's latency-tuned `due_read`
/// (256 KiB–1 MiB), keeping sequential prefill reads bulk-sized.
#[test]
fn streamed_requests_use_bulk_stream_read_piece_size() {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    let decode_shape = Shape {
        due: 64 * MIB,
        stream_due: 128 * MIB,
        knee: 16 * MIB,
        ahead_read: MIB,
        due_read: 256 * KIB,
        cores: 0.5,
    };
    assert_eq!(decode_shape.stream_read(), 4 * MIB);
    assert_eq!(decode_shape.read(Standing::Parked), 256 * KIB);
    assert_eq!(decode_shape.read(Standing::Ahead), MIB);
    assert_eq!(decode_shape.read(Standing::Streamed), 4 * MIB);

    // When ahead_read already exceeds 4 MiB, stream_read preserves ahead_read.
    let wide_shape = Shape { ahead_read: 8 * MIB, ..decode_shape };
    assert_eq!(wide_shape.stream_read(), 8 * MIB);
    assert_eq!(wide_shape.read(Standing::Streamed), 8 * MIB);

    // An 8 MiB contiguous transfer splits into 2 bulk pieces for Streamed vs
    // 32 fragmented pieces for Parked at 256 KiB due_read.
    let span = Span { offset: 0, length: (8 * MIB) as usize, sink: NonNull::dangling() };
    let streamed_pieces = pieces(&[(0, span)], 8 * MIB, decode_shape.read(Standing::Streamed), decode_shape.coalesce_gap());
    let parked_pieces = pieces(&[(0, span)], 8 * MIB, decode_shape.read(Standing::Parked), decode_shape.coalesce_gap());
    assert_eq!(streamed_pieces.len(), 2);
    assert_eq!(parked_pieces.len(), 32);
}

/// Due reads hold the widest window at the full rate of their line: past
/// the knee a wider one costs a read alone nothing, and serving needs it
/// (GB10's medians: 9.66 GB/s at 4 MiB, then flat through 32); a narrower
/// window short of the rate, or a wider one slower past its noise, is not
/// taken.
#[test]
fn due_reads_hold_the_widest_window_at_the_full_rate() {
    let mib = 1024 * 1024;
    let point = |window: u64, rate: f64| Point { read: LEAST_READ, window, rate: rate * 1e9, spread: 0.05e9, cores: 1. };
    let line = [point(4 * mib, 9.66), point(8 * mib, 10.09), point(16 * mib, 10.12), point(32 * mib, 10.10)];
    assert_eq!(full_rate(&line).window, 32 * mib);
    let falling = [point(8 * mib, 10.09), point(16 * mib, 10.12), point(32 * mib, 9.2)];
    assert_eq!(full_rate(&falling).window, 16 * mib);
}

/// A recorded curve's lines at each depth, GB/s, as (read, window) points
/// with a spread of 2% (a few percent past the knee, "A volume's curve").
fn recorded(lines: &[(u64, &[(u64, f64)])]) -> Vec<Point> {
    lines
        .iter()
        .flat_map(|&(read, line)| line.iter().map(move |&(depth, rate)| Point { read, window: depth * read, rate: rate * 1e9, spread: 0.02 * rate * 1e9, cores: 1. }))
        .collect()
}

/// The link's depths and read sizes from recorded curves (uncached reads at
/// random offsets of Qwen3.6 35B's file, by depth): the M4 Max's internal
/// drive reaches its best (6.73 GB/s) only 64 deep in 256 KiB reads and 128
/// deep in 128 KiB ones, 16 MiB either way, so it reads ahead 16 MiB deep in
/// the wider. The M4 Pro's flattens at 4.02 GB/s 8 deep in 256 KiB reads,
/// 128 KiB ones never reach it: 2 MiB ahead. GB10's 128 KiB line reaches
/// 10.09 GB/s at 8 MiB and is flat after: with no request it reads ahead
/// 8 MiB deep; a request's knee is its range line's (10.0 GB/s at best, 1.2
/// one range deep: 9 ranges), and its due depth the 128 KiB line's widest,
/// 32 MiB.
#[test]
fn a_links_depths_come_from_its_curve() {
    let mib = 1024 * 1024;
    let max = recorded(&[
        (LEAST_READ, &[(1, 0.71), (2, 1.37), (4, 2.41), (8, 3.70), (16, 5.11), (32, 5.99), (64, 6.38), (128, 6.58)]),
        (2 * LEAST_READ, &[(1, 1.12), (2, 2.01), (4, 3.30), (8, 4.70), (16, 5.86), (32, 6.41), (64, 6.68), (128, 6.73)]),
    ]);
    let shape = Shape::of(&max, None);
    assert_eq!((shape.ahead_read, shape.knee, shape.due_read), (2 * LEAST_READ, 16 * mib, 2 * LEAST_READ));
    let pro = recorded(&[
        (LEAST_READ, &[(1, 1.01), (2, 1.86), (4, 2.66), (8, 3.30), (16, 3.67), (32, 3.69), (128, 3.66)]),
        (2 * LEAST_READ, &[(1, 1.60), (2, 2.65), (4, 3.23), (8, 4.02), (16, 4.05), (32, 4.08), (128, 4.08)]),
    ]);
    let shape = Shape::of(&pro, None);
    assert_eq!((shape.ahead_read, shape.knee), (2 * LEAST_READ, 2 * mib));
    let gb10 = recorded(&[(LEAST_READ, &[(1, 0.438), (16, 6.02), (32, 9.66), (64, 10.09), (128, 10.12), (256, 10.10)])]);
    let lone = [Lone { read: LEAST_READ, seconds: 0.634e-3, error: 0.02e-3 }];
    let shape = Shape::of(&gb10, None);
    assert_eq!((shape.ahead_read, shape.knee), (LEAST_READ, 8 * mib));
    let expert = Urgent { parts: vec![589_824, 589_824, 720_896], records: 1 };
    let ranges = range_line(&expert, &[(1, 1.2), (2, 2.3), (4, 4.2), (8, 7.0), (16, 9.9), (32, 10.0)]);
    let shape = Shape::of(&gb10, Some(Request { urgent: &expert, lone: &lone, ranges: &ranges }));
    assert_eq!((shape.ahead_read, shape.knee, shape.due_read, shape.due), (8 * LEAST_READ, 16 * expert.span(), LEAST_READ, 32 * mib));
}

/// A due depth holds a step's whole request: where the due size's line
/// peaks shallower (an M4 Pro's internal drive, 1 MiB reads at 4 MiB), the
/// request's pieces are in flight at once, never waiting on the host for
/// another to end; one smaller than the line's full-rate window keeps that.
#[test]
fn a_due_depth_holds_a_steps_whole_request() {
    let mib = 1024 * 1024;
    let read = 8 * LEAST_READ;
    let internal = recorded(&[(read, &[(1, 2.1), (2, 3.6), (4, 5.05), (8, 4.6), (16, 4.5), (32, 4.5)])]);
    let lone = [Lone { read, seconds: 3.1e-3, error: 0.05e-3 }];
    let step = Urgent { parts: vec![589_824, 589_824, 720_896], records: 8 };
    let ranges = range_line(&step, &[(1, 1.9), (2, 3.2), (4, 3.9), (8, 3.95), (16, 3.9), (32, 3.9)]);
    assert_eq!(Shape::of(&internal, Some(Request { urgent: &step, lone: &lone, ranges: &ranges })).due, 16 * mib, "eight experts' 15.2 MB whole");
    let one = Urgent { records: 1, ..step };
    assert_eq!(Shape::of(&internal, Some(Request { urgent: &one, lone: &lone, ranges: &ranges })).due, 4 * mib, "the line's full-rate window holds one");
}

/// A request's knee is its range line's measured knee: the narrowest window
/// whose measured rate reaches within the noise of the line's best rate.
/// On sublinear multi-channel NVMe drives (e.g. Gen5 NVMe with 2.2 MiB ranges
/// reaching 11.27 GB/s at 12 ranges vs 3.8 GB/s alone), the measured knee
/// picks 12 ranges rather than the linear `⌈D/R₁⌉ = 3` ranges (which only
/// reaches ~7.2 GB/s). Its reads ahead are cut whole, each range one piece,
/// as the line read them.
#[test]
fn a_requests_knee_matches_its_measured_range_line() {
    let mib = 1024 * 1024;
    let read = 8 * LEAST_READ;
    let internal = recorded(&[(read, &[(1, 2.1), (2, 3.6), (4, 5.05), (8, 4.6), (16, 4.5), (32, 4.5)])]);
    let lone = [Lone { read, seconds: 3.1e-3, error: 0.05e-3 }];
    let step = Urgent { parts: vec![589_824, 589_824, 720_896], records: 8 };
    assert_eq!(Shape::of(&internal, None).knee, 4 * mib, "the 1 MiB reads' knee");
    let ranges = range_line(&step, &[(1, 1.9), (2, 3.2), (4, 3.9), (8, 3.95), (16, 3.9), (32, 3.9)]);
    let shape = Shape::of(&internal, Some(Request { urgent: &step, lone: &lone, ranges: &ranges }));
    assert_eq!((shape.knee, shape.ahead_read), (4 * step.span(), read), "four ranges reach within noise of 3.95 GB/s");
    let quick = range_line(&step, &[(1, 2.2), (2, 3.9), (3, 4.0), (4, 4.05), (5, 4.05)]);
    let shape = Shape::of(&internal, Some(Request { urgent: &step, lone: &lone, ranges: &quick }));
    assert_eq!(shape.knee, 2 * step.span(), "two ranges already reach within noise of 4.05 GB/s");
    // Gen5 NVMe sublinear scaling with 2.2 MiB ranges: R(1) = 3.8 GB/s,
    // R(3) = 7.2 GB/s, saturating at 11.27 GB/s by 12 ranges.
    let gen5_step = Urgent { parts: vec![2_260_000; 3], records: 8 };
    let gen5_points = recorded(&[
        (LEAST_READ, &[(1, 0.9), (8, 5.2), (32, 9.5), (64, 11.1), (128, 11.25), (256, 11.27)]),
        (8 * LEAST_READ, &[(1, 2.8), (4, 7.6), (8, 10.2), (16, 11.20), (32, 11.27)]),
    ]);
    let gen5_lone = [
        Lone { read: LEAST_READ, seconds: 4.80e-3, error: 0.08e-3 },
        Lone { read: 8 * LEAST_READ, seconds: 4.83e-3, error: 0.08e-3 },
    ];
    let gen5_ranges = range_line(&gen5_step, &[(1, 3.8), (2, 5.9), (3, 7.2), (4, 8.2), (6, 9.6), (8, 10.4), (10, 10.8), (12, 11.27), (15, 11.25)]);
    let gen5_shape = Shape::of(&gen5_points, Some(Request { urgent: &gen5_step, lone: &gen5_lone, ranges: &gen5_ranges }));
    assert_eq!(gen5_shape.knee, 12 * gen5_step.span(), "measured knee reaches within noise of 11.27 GB/s instead of linear ceil(11.27/3.8)=3");
    assert_eq!(gen5_shape.due_read, 8 * LEAST_READ, "widest lone read size within measurement error avoids 128 KiB fragmentation");
    assert_eq!(step.depths(), vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 22, 27, 33, 41, 51, 63, 78], "every depth to 8, a quarter more past it, to 64 MiB of 704 KiB ranges");
}

/// A request reads by the curve it adopted, whatever another request of
/// the volume adopts after it: a load's reads keep their shape when the
/// bank's request adopts its own curve of the same volume, and a second load
/// in the process reads as the first did.
#[test]
fn a_requests_shape_is_its_own_curves() {
    let step = Urgent { parts: vec![589_824, 589_824, 720_896], records: 8 };
    let loads = Curve { points: recorded(&[(LEAST_READ, &[(1, 1.2), (2, 2.3), (4, 3.6), (8, 4.4), (16, 4.5), (32, 4.5)])]), lone: Vec::new(), ranges: Vec::new() };
    let decode = Curve {
        points: recorded(&[(LEAST_READ, &[(1, 1.1), (2, 2.0), (4, 3.0), (8, 4.0), (16, 4.4), (32, 4.6), (64, 4.7)]), (8 * LEAST_READ, &[(1, 2.1), (2, 3.6), (4, 5.05), (8, 5.1)])]),
        lone: vec![Lone { read: 8 * LEAST_READ, seconds: 3.1e-3, error: 0.05e-3 }],
        ranges: range_line(&step, &[(1, 1.9), (2, 3.2), (4, 3.9), (8, 3.95), (16, 3.9)]),
    };
    let mut volume = VolumeLines::default();
    volume.adopt(None, &loads, 1 << 34);
    let alone = volume.shape(None);
    volume.adopt(Some(&step), &decode, 1 << 34);
    let bank = volume.shape(Some(&step));
    assert_eq!(volume.shape(None), alone, "the bank's curve leaves the loads' reads as they were");
    volume.adopt(None, &loads, 1 << 34);
    assert_eq!((volume.shape(None), volume.shape(Some(&step))), (alone, bank), "a second load reads as the first");
    assert_eq!(alone, Shape::of(&loads.points, None));
}

/// An unprobed request always uses `Shape::pending_for(urgent)` and never
/// borrows curves adopted by other requests on the same volume:
/// - adopted 128 KiB `loads` must not poison unprobed `decode` into 128 KiB
///   reads, a narrow knee, or `loads`'s `cores` (Issue #333);
/// - adopted small `decode` must not poison unprobed large `decode` out of its
///   `pending_for` piece size (up to 4 MiB) and `4 * expert_bytes` knee;
/// - adopted `decode` must not poison unprobed `loads` out of `Shape::PENDING`;
/// - each adopted request itself still uses its own adopted curve.
#[test]
fn unprobed_requests_ignore_other_requests_adopted_curves() {
    const MIB: u64 = 1024 * 1024;
    let loads_curve = Curve {
        points: vec![
            Point { read: LEAST_READ, window: LEAST_READ, rate: 0.9e9, spread: 0.02e9, cores: 0.3 },
            Point { read: LEAST_READ, window: 2 * LEAST_READ, rate: 4.5e9, spread: 0.05e9, cores: 0.55 },
            Point { read: LEAST_READ, window: 32 * MIB, rate: 4.55e9, spread: 0.05e9, cores: 0.55 },
        ],
        lone: Vec::new(),
        ranges: Vec::new(),
    };
    let small_decode = Urgent { parts: vec![589_824, 589_824, 720_896], records: 8 };
    let large_decode = Urgent { parts: vec![6 * MIB; 3], records: 8 };

    // 1. Adopted loads (128 KiB, 256 KiB knee, 0.55 cores) + unprobed decode -> pending_for(decode).
    let mut volume = VolumeLines::default();
    volume.adopt(None, &loads_curve, 1 << 34);
    let loads_shape = volume.shape(None);
    assert_eq!(loads_shape.due_read, LEAST_READ);
    assert_eq!(loads_shape.ahead_read, LEAST_READ);
    assert_eq!(loads_shape.knee, 2 * LEAST_READ);
    assert_eq!(loads_shape.cores, 0.55);

    let unprobed_small = volume.shape(Some(&small_decode));
    assert_eq!(unprobed_small, Shape::pending_for(Some(&small_decode)));
    assert_eq!(unprobed_small.due_read, MIB);
    assert_eq!(unprobed_small.ahead_read, MIB);
    assert_eq!(unprobed_small.knee, WIDEST_WINDOW);
    assert_eq!(unprobed_small.cores, 0.);

    let unprobed_large = volume.shape(Some(&large_decode));
    assert_eq!(unprobed_large, Shape::pending_for(Some(&large_decode)));
    assert_eq!(unprobed_large.due_read, 4 * MIB);
    assert_eq!(unprobed_large.ahead_read, 4 * MIB);
    assert_eq!(unprobed_large.knee, 72 * MIB);
    assert_eq!(unprobed_large.cores, 0.);

    // 2. Adopted small decode + unprobed large decode + unprobed loads.
    let small_curve = Curve {
        points: recorded(&[
            (LEAST_READ, &[(1, 1.1), (2, 2.0), (4, 3.0), (8, 4.0), (16, 4.4), (32, 4.6)]),
            (8 * LEAST_READ, &[(1, 2.1), (2, 3.6), (4, 5.05), (8, 5.1)]),
        ]),
        lone: vec![Lone { read: 8 * LEAST_READ, seconds: 3.1e-3, error: 0.05e-3 }],
        ranges: range_line(&small_decode, &[(1, 1.9), (2, 3.2), (4, 3.9), (8, 3.95), (16, 3.9)]),
    };
    let mut decode_only = VolumeLines::default();
    decode_only.adopt(Some(&small_decode), &small_curve, 1 << 34);
    assert_eq!(
        decode_only.shape(Some(&small_decode)),
        Shape::of(&small_curve.points, Some(Request { urgent: &small_decode, lone: &small_curve.lone, ranges: &small_curve.ranges })),
        "adopted decode request uses its own curve"
    );
    assert_eq!(
        decode_only.shape(Some(&large_decode)),
        Shape::pending_for(Some(&large_decode)),
        "unprobed large decode keeps its own pending_for shape"
    );
    assert_eq!(
        decode_only.shape(None),
        Shape::PENDING,
        "unprobed loads keeps Shape::PENDING"
    );

    // 3. Public volume API: adopting loads must not affect link_shape or read_cores
    //    for an unprobed decode request on the same volume.
    let _volume = temporary_volume();
    let path = temporary("loads-isolated", &[5u8; 4096]);
    let source = OpenFile::open(&path).unwrap();
    adopt_volume(&source, None, &loads_curve).unwrap();
    let unique_decode = Urgent { parts: vec![614_400, 614_400, 737_280], records: 8 };
    assert_eq!(link_shape(&source, Some(&unique_decode)).unwrap(), Shape::pending_for(Some(&unique_decode)));
    assert_eq!(read_cores([&source], &unique_decode).unwrap(), 0.);
    std::fs::remove_file(path).unwrap();
}

/// A request's probe reads its range line through the engine at each of
/// its depths, and its link reads ahead to that line's knee, whole ranges.
#[cfg(unix)]
#[test]
fn a_requests_probe_reads_its_range_line() {
    let _volume = temporary_volume();
    let path = temporary("range-line", &vec![7u8; 1 << 20]);
    let source = OpenFile::open(&path).unwrap();
    let urgent = Urgent { parts: vec![40_000, 24_000, 64_000], records: 2 };
    let curve = probe_volume(&source, Some(&urgent)).unwrap();
    let depths = curve.ranges.iter().map(|point| point.window / point.read).collect::<Vec<_>>();
    assert!(urgent.depths().starts_with(&depths) && !depths.is_empty(), "{depths:?}: its depths in order, to its first flat one");
    assert!(curve.ranges.iter().all(|point| point.rate > 0.), "{:?}", curve.ranges);
    let shape = link_shape(&source, Some(&urgent)).unwrap();
    assert_eq!(shape.knee % urgent.span(), 0, "a knee of whole ranges");
    assert_eq!(shape.ahead_read, LEAST_READ, "the least read holding the widest range");
    std::fs::remove_file(path).unwrap();
}

/// Probing succeeds when each individual part fits in the file even if their
/// sum exceeds `file.size`, and returns `Error::Invalid` (never panicking)
/// when a single part exceeds `file.size` or the file is empty.
#[cfg(unix)]
#[test]
fn probe_handles_small_files_without_panicking() {
    let _volume = temporary_volume();
    let urgent = Urgent { parts: vec![64 * 1024; 3], records: 2 };

    // Record sum (192 KiB) > file (128 KiB), but every part (64 KiB) fits.
    let fits_parts = temporary("probe-fits-parts", &vec![3u8; 128 * 1024]);
    let curve = probe_volume(&OpenFile::open(&fits_parts).unwrap(), Some(&urgent)).unwrap();
    assert!(!curve.points.is_empty());
    assert!(!curve.lone.is_empty());
    assert!(!curve.ranges.is_empty());
    std::fs::remove_file(fits_parts).unwrap();

    // Widest part (64 KiB) > file (32 KiB): returns Invalid instead of panicking.
    let too_small = temporary("probe-too-small", &vec![5u8; 32 * 1024]);
    assert!(matches!(probe_volume(&OpenFile::open(&too_small).unwrap(), Some(&urgent)), Err(Error::Invalid(_))));
    std::fs::remove_file(too_small).unwrap();

    // Empty file: returns Invalid instead of panicking.
    let empty = temporary("probe-empty", &[]);
    let empty_source = OpenFile::open(&empty).unwrap();
    assert!(matches!(probe_volume(&empty_source, None), Err(Error::Invalid(_))));
    assert!(matches!(probe_volume(&empty_source, Some(&urgent)), Err(Error::Invalid(_))));
    std::fs::remove_file(empty).unwrap();
}

/// A request's range line at each depth, GB/s, with a spread of 2%.
fn range_line(urgent: &Urgent, line: &[(u64, f64)]) -> Vec<Point> {
    line.iter().map(|&(depth, rate)| Curve::range_point(urgent, depth, rate * 1e9, 0.02 * rate * 1e9, 1.)).collect()
}

/// A request's due pieces are cut at the size its lone record is served
/// soonest at, whatever the size read ahead; read sizes run to the least
/// holding the widest range.
#[test]
fn due_pieces_are_cut_at_the_size_a_lone_request_is_soonest() {
    let points = recorded(&[
        (LEAST_READ, &[(1, 0.5), (8, 3.), (64, 6.)]),
        (8 * LEAST_READ, &[(1, 2.), (8, 6.)]),
    ]);
    let lone = [Lone { read: LEAST_READ, seconds: 0.7e-3, error: 1e-5 }, Lone { read: 8 * LEAST_READ, seconds: 0.6e-3, error: 1e-5 }];
    let request = Urgent { parts: vec![589_824, 589_824, 720_896], records: 8 };
    let ranges = range_line(&request, &[(1, 2.), (8, 6.)]);
    let shape = Shape::of(&points, Some(Request { urgent: &request, lone: &lone, ranges: &ranges }));
    assert_eq!((shape.ahead_read, shape.due_read), (8 * LEAST_READ, 8 * LEAST_READ));
    let lone = [Lone { read: LEAST_READ, seconds: 0.5e-3, error: 1e-5 }, Lone { read: 8 * LEAST_READ, seconds: 0.6e-3, error: 1e-5 }];
    assert_eq!(Shape::of(&points, Some(Request { urgent: &request, lone: &lone, ranges: &ranges })).due_read, LEAST_READ);
    assert_eq!(request.reads(), vec![LEAST_READ, 2 * LEAST_READ, 4 * LEAST_READ, 8 * LEAST_READ]);
    assert_eq!(Urgent { parts: vec![4096], records: 1 }.reads(), vec![LEAST_READ]);
}

/// A stored range wider than the widest window is read in pieces of
/// that window: every read size probed has points of its line.
#[test]
fn a_range_past_the_widest_window_probes_only_sizes_a_window_holds() {
    let reads = Urgent { parts: vec![WIDEST_WINDOW + 1], records: 1 }.reads();
    assert_eq!(reads.last(), Some(&WIDEST_WINDOW));
    let grid = grid(reads.iter().copied());
    assert!(reads.iter().all(|read| grid.iter().any(|(probed, _)| probed == read)));
}

/// Nothing read ahead starts while a parked piece is queued, however much
/// room the knee leaves, and a read ahead may start beside parked pieces
/// already in flight: behind a due piece in flight at the due depth (4 of
/// 4), a second due piece waits, and a read ahead of 2 waits behind it
/// though the knee (8) holds it; once the first ends the second due piece
/// goes, nothing parked is queued, and the read ahead starts beside it
/// (4 + 2 within the knee).
#[test]
fn a_read_ahead_overlaps_parked_pieces_in_flight_but_never_starts_while_one_is_queued() {
    let link = volume(9, (4, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 4), (4, 8)]), Want::now());
    queue.push(queued_on(&link, &[(8, 10)]), ahead());
    let first = queue.take().expect("a due piece");
    assert!(first.standing.due());
    assert!(queue.take().is_none(), "a read ahead started while a due piece was queued");
    queue.ended(first.returned(Instant::now(), true));
    let second = queue.take().expect("the second due piece");
    assert_eq!((second.piece.start, second.standing.due()), (4, true));
    let ahead = queue.take().expect("the read ahead, beside the parked piece in flight within the knee");
    assert_eq!((ahead.piece.start, ahead.standing.due()), (8, false));
}

/// As a park's pieces drain, the reads ahead queued refill the link to its
/// knee at each end, the soonest wanted step first whatever its value:
/// with the parked bytes at the knee (8 of 8) none starts; the first parked
/// piece's end leaves room for step 1's two pieces (4 + 2 + 2), though
/// step 2's and step 3's are likelier; the second's, for step 2's and
/// step 3's (4 + 2 + 2). So the drive never idles while a named read is
/// queued, and no parked bytes wait behind more than the knee.
#[test]
fn a_draining_park_refills_the_knee_from_reads_ahead_soonest_step_first() {
    let link = volume(17, (8, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 4), (4, 8)]), Want::now());
    let parked = [queue.take().unwrap(), queue.take().unwrap()];
    queue.push(queued_on(&link, &[(20, 22)]), Want::expected(3, 0.9));
    queue.push(queued_on(&link, &[(10, 12), (12, 14)]), Want::expected(1, 0.3));
    queue.push(queued_on(&link, &[(16, 18)]), Want::expected(2, 0.8));
    assert!(queue.take().is_none(), "the parked bytes fill the knee");
    let [first, second] = parked;
    queue.ended(first.returned(Instant::now(), true));
    let taken = [(); 3].map(|_| queue.take().map(|taken| (taken.piece.start, taken.standing)));
    assert_eq!(taken, [Some((10, Standing::Ahead)), Some((12, Standing::Ahead)), None], "step 1's, to the knee");
    queue.ended(second.returned(Instant::now(), true));
    let taken = [(); 3].map(|_| queue.take().map(|taken| taken.piece.start));
    assert_eq!(taken, [Some(16), Some(20), None], "step 2's then step 3's, to the knee");
}

/// A parked request preempts the unbegun pieces of a read ahead and shares
/// the knee with those begun: they run on, the parked one starts at once
/// beside them (4 parked and 4 ahead fill the knee of 8), and the read
/// ahead resumes beside the parked one in flight as its begun pieces end,
/// to the knee again.
#[test]
fn a_parked_read_preempts_the_unbegun_pieces_of_a_read_ahead() {
    let link = volume(16, (8, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]), ahead());
    let begun = [queue.take().unwrap(), queue.take().unwrap()];
    queue.push(queued_on(&link, &[(16, 20)]), Want::now());
    let parked = queue.take().expect("the parked piece, beside the reads ahead begun");
    assert_eq!((parked.piece.start, parked.standing), (16, Standing::Parked));
    assert!(queue.take().is_none(), "an unbegun piece read ahead started past the knee");
    for piece in begun {
        queue.ended(piece.returned(Instant::now(), true));
    }
    let taken = [(); 2].map(|_| queue.take().map(|taken| (taken.piece.start, taken.standing)));
    assert_eq!(taken, [Some((4, Standing::Ahead)), Some((6, Standing::Ahead))], "the read ahead resumes beside the parked piece in flight");
    assert!(queue.take().is_none(), "4 parked and 4 ahead fill the knee");
}

/// Any depth-blocked due head (streamed or parked) holds back read-ahead work:
/// while a streamed request has another piece queued behind the due depth,
/// `Link::next()` returns `None` instead of falling through to `Standing::Ahead`.
#[test]
fn a_streams_due_reads_hold_back_ahead_while_depth_blocked() {
    let link = volume(14, (4, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 4), (4, 8)]), Want::streamed());
    queue.push(queued_on(&link, &[(8, 12), (12, 16)]), Want::undated(0.));
    let streamed = queue.take().expect("a streamed piece");
    assert_eq!(streamed.standing, Standing::Streamed);
    assert!(queue.take().is_none(), "depth-blocked streamed head must not fall through to Ahead");
    queue.ended(streamed.returned(Instant::now(), true));
    let second = queue.take().expect("remaining due streamed piece");
    assert_eq!((second.piece.start, second.standing), (4, Standing::Streamed), "due first");
    // Once no due piece remains queued, read-ahead can start within the knee.
    let fill = queue.take().expect("ahead starts once no due piece is queued");
    assert_eq!((fill.piece.start, fill.standing), (8, Standing::Ahead));
}

/// Strict deadline total order: `Deadline::Parked` (class 0) strictly preempts
/// an earlier `Deadline::Streamed` (class 1), which strictly preempts
/// `Deadline::Expected` (class 2) and `Deadline::None` (class 3).
#[test]
fn parked_strictly_preempts_earlier_streamed() {
    let earlier = Want::streamed();
    let later_parked = Want::now();
    let expected = Want::expected(1, 1.0);
    let undated = Want::undated(1.0);
    assert!(later_parked < earlier, "Parked must strictly outrank earlier Streamed");
    assert!(earlier < expected, "Streamed must strictly outrank Expected");
    assert!(expected < undated, "Expected must strictly outrank None");
}

/// A parked step's due read still holds back everything read ahead beside
/// a stream: once a parked piece is queued behind the stream's at the due
/// depth, no fill piece starts, though the knee holds it; once it starts,
/// the fill starts beside it within the knee.
#[test]
fn a_parked_read_holds_the_fill_back_beside_a_stream() {
    let link = volume(15, (4, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 4)]), Want::streamed());
    let streamed = queue.take().expect("a streamed piece");
    queue.push(queued_on(&link, &[(4, 8)]), Want::now());
    queue.push(queued_on(&link, &[(8, 10)]), Want::undated(0.));
    assert!(queue.take().is_none(), "a fill started while a parked piece was queued");
    queue.ended(streamed.returned(Instant::now(), true));
    assert_eq!(queue.take().map(|taken| (taken.piece.start, taken.standing)), Some((4, Standing::Parked)));
    assert_eq!(queue.take().map(|taken| (taken.piece.start, taken.standing)), Some((8, Standing::Ahead)), "within the knee once nothing parked is queued");
}

/// A piece read ahead starts only while everything in flight, parked and
/// ahead, leaves it room under the knee: beside a parked piece of 4 (knee
/// 8), two reads ahead of 2 start and a third waits; once the parked piece
/// ends, two more start. Another link is held by none of it.
#[test]
fn a_piece_read_ahead_starts_only_while_everything_in_flight_fits_the_knee() {
    let link = volume(10, (8, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 4)]), Want::now());
    let due = queue.take().unwrap();
    queue.push(queued_on(&link, &[(4, 6), (6, 8), (8, 10), (10, 12), (12, 14)]), ahead());
    assert_eq!(queue.take().map(|taken| taken.piece.start), Some(4), "4 + 2 is within the knee");
    assert_eq!(queue.take().map(|taken| taken.piece.start), Some(6), "4 + 4 is the knee");
    assert!(queue.take().is_none(), "4 + 4 + 2 passes the knee");
    let other = volume(11, (8, 8), 4);
    queue.push(queued_on(&other, &[(0, 2)]), ahead());
    assert_eq!(queue.take().map(|taken| (taken.volume.id, taken.piece.start)), Some((Volume(11), 0)), "another link's room is its own");
    queue.ended(due.returned(Instant::now(), true));
    assert_eq!(queue.take().map(|taken| taken.piece.start), Some(8));
    assert_eq!(queue.take().map(|taken| taken.piece.start), Some(10), "8 of 8 read ahead");
    assert!(queue.take().is_none(), "past the knee");
}

/// Tail-phase `Standing::Ahead` fill across layer boundaries:
/// 1. While any `Parked` piece is still queued, `Ahead` is strictly held back.
/// 2. Once all `Parked` pieces of layer `L` are in flight (ready `due` queue
///    empty) and `flight.parked` drains below `shape.knee`, `Link::next()`
///    immediately dispatches `Standing::Ahead` pieces up to `shape.knee` so
///    the drive stays saturated across the layer boundary instead of draining
///    to QD = 0.
/// 3. The instant a new `Parked` demand piece arrives (layer `L+1`),
///    `Link::next()` strictly prioritizes it ahead of any queued `Ahead`
///    pieces and starts it immediately beside in-flight `Ahead` pieces.
/// 4. On discrete PCIe (`IoPlane::default_fabric()`), a `Blocking` H2D DMA op
///    on `LINK_COPY_H2D` does not falsely block `Standing::Ahead` on
///    `LINK_STORAGE_NVME`.
#[test]
fn ahead_fills_parked_tail_while_strictly_prioritizing_new_parked_and_ignoring_uncoupled_h2d_blocking() {
    use crate::{
        BatchCompatibility, BufferLease, GlobalUrgency, IoPlane, PlacementRequirement, ScheduleKey,
        TransferRequest, DOMAIN_DEVICE_VRAM, LINK_COPY_H2D, LINK_STORAGE_NVME,
    };

    let plane = IoPlane::new_default();
    // Submit a Blocking H2D DMA op on LINK_COPY_H2D: on discrete PCIe, H2D
    // full-duplex lanes are independent of NVMe D2H and Host DDR (31 < 60 GB/s)
    // is unsaturated, so NVMe Ahead must NOT be coupled-blocked.
    let _h2d_handle = plane
        .submit(TransferRequest {
            link: LINK_COPY_H2D,
            key: ScheduleKey::blocking(GlobalUrgency(0), 0, 0, 1),
            bytes: 4 * 1024 * 1024,
            content_key: None,
            placement: PlacementRequirement::FixedDestination,
            compatibility: BatchCompatibility::Isolated,
            src_lease: None,
            dst_lease: BufferLease::unmanaged(
                DOMAIN_DEVICE_VRAM,
                NonNull::dangling(),
                0,
                0,
                4 * 1024 * 1024,
                256,
                0,
            ),
            direct: true,
        })
        .expect("submit blocking H2D op");
    assert!(
        !plane.has_coupled_blocking_waiting(LINK_STORAGE_NVME),
        "independent discrete H2D Blocking op must not couple-block LINK_STORAGE_NVME"
    );

    // Link with due = 16, knee = 8, piece size = 2: layer L submits 6 Parked
    // pieces (12 bytes > knee = 8, <= due = 16).
    let link = volume(22, (16, 8), 2);
    let mut queue = Queue::with_plane(plane);
    queue.push(
        queued_on(&link, &[(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]),
        Want::now(),
    );
    queue.push(
        queued_on(&link, &[(20, 22), (22, 24), (24, 26), (26, 28), (28, 30)]),
        Want::expected(1, 0.85),
    );

    // Dispatch all 6 Parked pieces of layer L: Ahead is never taken while any
    // Parked piece remains queued.
    let mut parked = Vec::new();
    for expected_start in [0, 2, 4, 6, 8, 10] {
        let taken = queue.take().expect("parked piece");
        assert_eq!((taken.piece.start, taken.standing), (expected_start, Standing::Parked));
        parked.push(taken);
    }
    // flight.parked = 12 > knee = 8 -> no Ahead yet.
    assert!(queue.take().is_none(), "12 parked in flight exceeds knee 8");

    // Drain 3 Parked pieces -> flight.parked drops 12 -> 10 -> 8 -> 6 (< knee 8).
    queue.ended(parked.remove(0).returned(Instant::now(), true)); // parked = 10
    assert!(queue.take().is_none(), "10 + 2 > knee 8");
    queue.ended(parked.remove(0).returned(Instant::now(), true)); // parked = 8
    assert!(queue.take().is_none(), "8 + 2 > knee 8");
    queue.ended(parked.remove(0).returned(Instant::now(), true)); // parked = 6

    // Tail phase: 6 + 2 == knee (8) -> Ahead piece 20 immediately fills the tail!
    let ahead_0 = queue.take().expect("Ahead must fill parked tail once flight.parked < knee");
    assert_eq!((ahead_0.piece.start, ahead_0.standing), (20, Standing::Ahead));
    assert!(queue.take().is_none(), "6 parked + 2 ahead == knee 8");

    // Drain another Parked piece (parked = 4, ahead = 2) -> Ahead piece 22 fills!
    queue.ended(parked.remove(0).returned(Instant::now(), true));
    let ahead_1 = queue.take().expect("second Ahead piece fills tail");
    assert_eq!((ahead_1.piece.start, ahead_1.standing), (22, Standing::Ahead));

    // Layer L+1 demand arrives while Ahead pieces 20, 22 are in flight and
    // 24, 26, 28 remain queued: new Parked piece MUST preempt queued Ahead
    // immediately and start beside in-flight Ahead pieces.
    queue.push(queued_on(&link, &[(40, 42)]), Want::now());
    let next_parked = queue.take().expect("new Parked demand must immediately preempt queued Ahead");
    assert_eq!((next_parked.piece.start, next_parked.standing), (40, Standing::Parked));
}

/// Due pieces join the due bytes in flight up to the due depth, whatever
/// is read ahead: a due piece arriving at a link full of reads ahead starts
/// at once, which bounds its wait by what was in flight.
#[test]
fn a_due_piece_starts_beside_a_full_knee() {
    let link = volume(12, (4, 8), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 4), (4, 8), (8, 12)]), ahead());
    assert!(queue.take().is_some() && queue.take().is_some());
    assert!(queue.take().is_none(), "8 of 8 read ahead");
    queue.push(queued_on(&link, &[(12, 16), (16, 20)]), Want::now());
    assert_eq!(queue.take().map(|taken| (taken.piece.start, taken.standing.due())), Some((12, true)));
    assert!(queue.take().is_none(), "4 of 4 due, and a due piece queued");
}

/// A read ahead a consumer comes to wait on starts as due once repriced:
/// held back beside a parked piece past the knee, it starts at the due
/// depth from its reprice, and a worker is woken for it.
#[test]
fn a_repriced_request_starts_at_its_new_depth() {
    let link = volume(13, (8, 4), 4);
    let mut queue = Queue::default();
    queue.push(queued_on(&link, &[(0, 2)]), Want::now());
    assert!(queue.take().is_some());
    let (id, woken) = queue.push(queued_on(&link, &[(2, 6)]), ahead());
    assert_eq!(woken, 0);
    assert!(queue.take().is_none(), "past the knee");
    assert_eq!(queue.reprice(id, Want::now()), 1);
    assert!(queue.take().is_some_and(|taken| taken.standing.due()), "within the due depth");
}

/// A request wakes a worker for each of its pieces its link may start:
/// none where its depth is full, one where nothing is in flight even for a
/// piece past it.
#[test]
fn a_request_wakes_a_worker_for_each_piece_its_link_may_start() {
    let link = volume(7, (4, 4), 2);
    let mut queue = Queue::default();
    assert_eq!(queue.push(queued_on(&link, &[(0, 2), (2, 4), (4, 6)]), Want::now()).1, 2);
    let mut other = Queue::default();
    assert_eq!(other.push(queued_on(&link, &[(0, 9)]), Want::now()).1, 1, "a piece past the depth is taken alone");
    queue.take().unwrap();
    queue.take().unwrap();
    assert_eq!(queue.push(queued_on(&link, &[(6, 8)]), Want::now()).1, 0, "a full depth wakes none");
}

/// Whether two counts of seconds agree, to rounding.
fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

/// A volume's book counts, for due pieces and pieces read ahead, the time
/// a piece of the kind was in flight (the union of overlapping pieces'
/// spans), its pieces in flight integrated over time (their sum), and each
/// piece's bytes at its end; the device's busy time is the union over both,
/// none while idle, and its shared time their intersection. A look counts
/// the time running to its instant and consumes nothing: a later look
/// counts it again, with what followed.
#[test]
fn a_volumes_book_counts_busy_time_depth_and_bytes_due_and_ahead() {
    let at = Instant::now();
    let mut book = Book::new(at);
    let ms = |ms: u64| at + Duration::from_millis(ms);
    book.began(true, ms(0));
    book.began(false, ms(2));
    book.ended(true, 1_000_000, true, ms(4));
    // A look while the piece read ahead is in flight: counted to 5 ms.
    let middle = book.totals_at(ms(5));
    assert!(close(middle.busy, 0.005) && close(middle.depth, 0.007), "{middle:?}");
    assert!(close(middle.shared, 0.002), "due and ahead in flight from 2 to 4 ms: {middle:?}");
    let due = middle.due;
    assert_eq!((due.bytes, due.requests), (1_000_000, 1));
    assert!(close(due.busy, 0.004) && close(due.depth, 0.004), "{due:?}");
    let ahead = middle.ahead;
    assert_eq!((ahead.bytes, ahead.requests), (0, 0), "a piece's bytes count at its end");
    assert!(close(ahead.busy, 0.003) && close(ahead.depth, 0.003), "{ahead:?}");
    book.ended(false, 500_000, false, ms(8));
    // Idle 8 to 30 ms: no busy time.
    book.began(false, ms(30));
    book.ended(false, 250_000, true, ms(34));
    let later = book.totals_at(ms(40));
    assert!(close(later.busy, 0.012) && close(later.depth, 0.014), "{later:?}");
    assert_eq!((later.bytes(), later.requests()), (1_750_000, 3));
    assert!(close(later.ahead.busy, 0.010) && close(later.due.busy, 0.004), "{later:?}");
    let span = later.since(&middle);
    assert!(close(span.busy, 0.007) && span.bytes() == 750_000, "{span:?}");
    assert!(close(span.shared, 0.), "reads ahead alone after 4 ms: {span:?}");
    assert_eq!(book.totals_at(ms(40)), later, "a look takes nothing");
}

/// A due request's wait from its submission to its last piece's end is
/// its device time (a piece of it in flight) and its time waiting, split by
/// what the device held meanwhile: behind a piece read ahead while one was
/// in flight, behind due pieces otherwise; counted as due once its last
/// piece has ended.
#[test]
fn a_due_requests_wait_splits_by_what_it_waited_behind() {
    let at = Instant::now();
    let mut book = Book::new(at);
    let ms = |ms: u64| at + Duration::from_millis(ms);
    // A piece read ahead in flight, then another request's due piece.
    book.began(false, ms(0));
    let mut wait = Wait::new(2, true, &mut book, ms(0));
    book.ended(false, 1, true, ms(3));
    book.began(true, ms(3));
    // Its first piece: 3 ms behind the read ahead, 2 behind the due piece.
    book.began(true, ms(5));
    wait.taken(true, &mut book, ms(5));
    book.ended(true, 1, true, ms(7));
    assert!(!wait.ended(&mut book, ms(7)), "a request with a piece queued has not ended");
    assert_eq!(book.totals_at(ms(7)).due.waits.requests, 0, "a request with a piece queued has not ended");
    // Its second piece, behind due pieces alone.
    book.began(true, ms(9));
    wait.taken(true, &mut book, ms(9));
    book.ended(true, 1, true, ms(10));
    book.ended(true, 1, false, ms(12));
    assert!(wait.ended(&mut book, ms(12)), "its last piece ended it");
    let waits = book.totals_at(ms(12)).due.waits;
    assert_eq!(waits.requests, 1);
    assert!(close(waits.behind_ahead, 0.003) && close(waits.behind_due, 0.004) && close(waits.device, 0.005), "{waits:?}");
}

/// A link holds at most its due depth of due bytes in flight, or one piece
/// past it: its most urgent piece that would pass it holds back the link's
/// others, even smaller ones, while another link's less urgent pieces are
/// taken; one ending says the link has a piece that may now be.
#[test]
fn a_link_holds_at_most_its_due_depth_in_flight() {
    let narrow = volume(1, (3, 3), 2);
    let mut queue = Queue::default();
    let urgent = queued_on(&narrow, &[(0, 2), (2, 4)]);
    let urgent_state = urgent.state.clone();
    queue.push(urgent, Want::now());
    queue.push(queued_on(&narrow, &[(8, 9)]), Want::now());
    let (other, _) = queued(1);
    queue.push(other, Want::undated(0.));
    // Each piece taken, with its link and start.
    let taken = |queue: &mut Queue| queue.take().map(|taken| ((taken.volume.id, taken.piece.start), taken));
    let (first, urgent_first) = taken(&mut queue).unwrap();
    assert_eq!(first, (Volume(1), 0));
    let (other, other_piece) = taken(&mut queue).unwrap();
    assert_eq!(other, (Volume(0), 0), "2 + 2 passes the due depth; 2 + 1 would not, but waits");
    assert!(taken(&mut queue).is_none());
    assert!(urgent_state.started.get().is_some(), "its first piece was taken");
    assert!(queue.ended(urgent_first.returned(Instant::now(), true)).0, "a piece was held back");
    assert_eq!(taken(&mut queue).map(|taken| taken.0), Some((Volume(1), 2)));
    assert_eq!(taken(&mut queue).map(|taken| taken.0), Some((Volume(1), 8)), "2 + 1 is within the due depth");
    assert!(!queue.ended(other_piece.returned(Instant::now(), true)).0);
    // A piece wider than the depth is read alone.
    queue.push(queued_on(&VolumeReads { id: Volume(2), ..narrow }, &[(0, 5)]), Want::now());
    assert_eq!(taken(&mut queue).map(|taken| taken.0), Some((Volume(2), 0)));
}

/// A burst of pieces much smaller than the link's measured read size never
/// admits more pieces in flight (or wakes more workers) than the link's
/// `Shape::queue_depth()`, matching the per-device worker cap in
/// `Device::workers`.
#[test]
fn a_burst_of_small_pieces_never_admits_past_the_links_queue_depth() {
    let link = volume(21, (1024, 512), 256);
    let depth = link.shape.queue_depth() as usize;
    assert_eq!(depth, 7);
    let mut queue = Queue::default();
    let spans: Vec<(u64, u64)> = (0..20).map(|i| (i * 4, i * 4 + 4)).collect();
    let (_, woken) = queue.push(queued_on(&link, &spans), Want::now());
    assert_eq!(woken, depth, "Link::room caps woken workers at shape.queue_depth()");
    let mut in_flight = Vec::new();
    while let Some(taken) = queue.take() {
        in_flight.push(taken);
    }
    assert_eq!(in_flight.len(), depth);
    assert_eq!(queue.taken(), depth);
    assert_eq!(queue.push(queued_on(&link, &[(200, 204)]), ahead()).1, 0);
    assert!(queue.take().is_none(), "no further piece is admitted at queue_depth");
    queue.ended(in_flight.pop().unwrap().returned(Instant::now(), true));
    assert_eq!(queue.taken(), depth - 1);
    assert!(queue.take().is_some(), "ending one piece frees one queue_depth slot");
    assert_eq!(queue.taken(), depth);
}

/// `Reader::stream` rejects an overflowing `offset + length` with
/// `InvalidInput` instead of panicking in debug or wrapping in release.
#[test]
fn stream_rejects_offset_overflow_with_invalid_input() {
    let path = temporary("stream-overflow", &[0u8; 4096]);
    let reader = Reader::open(&path, CachePolicy::Cached).unwrap();
    for (offset, length) in [(u64::MAX - 8, 16), (u64::MAX - LEAST_READ + 1, 2 * LEAST_READ)] {
        let err = reader
            .stream::<std::io::Error>(offset, length, Want::now(), |_, _| {
                panic!("sink must not be called on overflow")
            })
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
    reader
        .stream::<std::io::Error>(u64::MAX, 0, Want::now(), |_, _| {
            panic!("sink must not be called for zero-length stream")
        })
        .unwrap();
    std::fs::remove_file(path).unwrap();
}

/// `ALIGNMENT` matches the platform's direct-read alignment (16 KiB VM page
/// size on Apple Silicon macOS, 4 KiB elsewhere) and `Buffer::new` returns
/// allocations aligned to `ALIGNMENT`.
#[test]
fn alignment_and_buffer_match_platform_direct_read_alignment() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(ALIGNMENT, 16384);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    assert_eq!(ALIGNMENT, 4096);

    for length in [0, 1, 4096, ALIGNMENT as usize, ALIGNMENT as usize + 7] {
        let buffer = Buffer::new(length);
        let (base, region_len) = buffer.region();
        assert_eq!(region_len, length);
        assert_eq!(base.as_ptr() as usize % ALIGNMENT as usize, 0);
    }
}

/// Concurrent workers reading unaligned 32-byte-grain GGUF-like expert ranges
/// of varying sizes (exercising worker-local `scratch` reuse and growth across
/// both demand and read-ahead requests) land every byte identically.
#[test]
fn concurrent_unaligned_gguf_reads_land_byte_exact_across_worker_scratch_reuse() {
    let _volume = temporary_volume();
    let total = 3 * 1024 * 1024 + 97;
    let payload: Vec<u8> = (0..total).map(|i| ((i * 131 + (i >> 8) * 17) & 0xff) as u8).collect();
    let path = temporary("unaligned-gguf-concurrent", &payload);
    let reader = Reader::open(&path, CachePolicy::Uncached).unwrap();

    // Mix of unaligned 32-byte offsets and varying lengths (from 64 KiB up to
    // 512 KiB) so workers reuse and grow their local bounce buffers under load.
    let specs: Vec<(u64, usize, bool)> = (0..24)
        .map(|i| {
            let offset = (i as u64 * 97_280 + 32 * (i as u64 % 17 + 1)) % (total as u64 - 524_288);
            let length = match i % 4 {
                0 => 64 * 1024 + 32,
                1 => 192 * 1024 + 96,
                2 => 384 * 1024 + 64,
                _ => 512 * 1024 - 32,
            };
            let due = i % 3 == 0;
            (offset, length, due)
        })
        .collect();

    let mut handles = Vec::with_capacity(specs.len());
    for (index, &(offset, length, due)) in specs.iter().enumerate() {
        let sink = Arc::new(Buffer::new(length));
        let want = if due { Want::now() } else { Want::expected(index as u64 + 1, 0.9) };
        let range = Range { offset, length, into: sink.clone(), at: 0 };
        // SAFETY: `sink` is exclusively owned by this request until `wait()`.
        let handle = unsafe { reader.request(vec![range], want) }.unwrap();
        handles.push((handle, sink, offset, length));
    }

    for (handle, sink, offset, length) in handles {
        let Ended::Read { failed } = handle.wait() else {
            panic!("concurrent unaligned read panicked");
        };
        assert!(failed.is_empty(), "unexpected read failure: {failed:?}");
        // SAFETY: the request has ended.
        let got = unsafe { sink.bytes() };
        assert_eq!(got, &payload[offset as usize..offset as usize + length], "mismatch at offset {offset} len {length}");
    }

    drop(reader);
    std::fs::remove_file(path).unwrap();
}

/// `AlignedRange` + `Buffer::with_headroom` lands unaligned GGUF-like offsets
/// directly with 0% bounce rate and exact byte equality, while unaligned
/// `Range`s into `Buffer::new` bounce 100%.
#[test]
fn aligned_range_with_headroom_eliminates_bounce_copies() {
    let _volume = temporary_volume();
    let total = (2 * 1024 * 1024) + ALIGNMENT as usize;
    let payload: Vec<u8> = (0..total).map(|i| ((i * 73 + (i >> 9) * 29) & 0xff) as u8).collect();
    let path = temporary("zero-bounce-aligned-range", &payload);
    let reader = Reader::open(&path, CachePolicy::Uncached).unwrap();
    let volume = reader.volume();

    // Unaligned 32-byte-grain offsets and lengths inside the aligned body of the file.
    let specs = [
        (32u64, 64 * 1024 + 96),
        (ALIGNMENT + 128, 128 * 1024 + 64),
        (5 * ALIGNMENT + 4095, 256 * 1024 + 33),
        (17 * ALIGNMENT + 3, 512 * 1024 - 19),
    ];

    // 1) Baseline: unaligned Range into Buffer::new -> bounces 100%.
    let before = accounting::totals(volume);
    for &(offset, length) in &specs {
        let sink = Arc::new(Buffer::new(length));
        let range = Range { offset, length, into: sink.clone(), at: 0 };
        let handle = unsafe { reader.request(vec![range], Want::now()) }.unwrap();
        assert!(matches!(handle.wait(), Ended::Read { failed } if failed.is_empty()));
        assert_eq!(unsafe { sink.bytes() }, &payload[offset as usize..offset as usize + length]);
    }
    let bounced_span = accounting::totals(volume).since(&before);
    assert_eq!(bounced_span.direct_bytes + bounced_span.bounced_bytes, bounced_span.bytes());
    assert_eq!(bounced_span.direct_bytes, 0, "unaligned Range must bounce: {bounced_span:?}");
    assert_eq!(bounced_span.bounce_rate(), Some(1.0));

    // 2) Zero-bounce: AlignedRange + Buffer::with_headroom -> lands 100% direct.
    let before = accounting::totals(volume);
    for &(offset, length) in &specs {
        let sink = Arc::new(Buffer::with_headroom(length));
        let aligned = reader.aligned_range(offset, length, sink.clone(), 0);
        let handle = unsafe { reader.request(vec![aligned.range.clone()], Want::now()) }.unwrap();
        assert!(matches!(handle.wait(), Ended::Read { failed } if failed.is_empty()));
        assert_eq!(
            aligned.slice(unsafe { sink.bytes() }),
            &payload[offset as usize..offset as usize + length],
            "AlignedRange byte mismatch at offset {offset} len {length}"
        );
    }
    let direct_span = accounting::totals(volume).since(&before);
    assert_eq!(direct_span.direct_bytes + direct_span.bounced_bytes, direct_span.bytes());
    assert_eq!(direct_span.bounced_bytes, 0, "AlignedRange must land 100% direct: {direct_span:?}");
    assert!(direct_span.direct_bytes > 0);
    assert_eq!(direct_span.bounce_rate(), Some(0.0));

    // 3) Reader::stream on an unaligned offset also lands 100% direct.
    let stream_offset = 1024 + 37;
    let stream_len = 1024 * 1024 + 123;
    let before = accounting::totals(volume);
    let mut streamed = vec![0u8; stream_len];
    reader
        .stream::<std::io::Error>(stream_offset, stream_len as u64, Want::undated(1.0), |at, bytes| {
            streamed[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
        .unwrap();
    let stream_span = accounting::totals(volume).since(&before);
    assert_eq!(streamed, payload[stream_offset as usize..stream_offset as usize + stream_len]);
    assert_eq!(stream_span.bounced_bytes, 0, "Reader::stream must land 100% direct: {stream_span:?}");
    assert_eq!(stream_span.bounce_rate(), Some(0.0));

    // 4) Edge cases: empty range and out-of-bounds range via AlignedRange.
    let sink = Arc::new(Buffer::with_headroom(64));
    let empty = reader.aligned_range(32, 0, sink.clone(), 0);
    assert!(empty.slice(unsafe { sink.bytes() }).is_empty());
    let oob = reader.aligned_range(total as u64 - 16, 64, sink, 0);
    let handle = unsafe { reader.request(vec![oob.range], Want::now()) }.unwrap();
    assert!(matches!(handle.wait(), Ended::Read { failed } if failed.len() == 1));

    drop(reader);
    std::fs::remove_file(path).unwrap();
}

/// Multiple contiguous aligned ranges coalesced into a single piece land
/// directly via scatter-gather `preadv` on Unix (0% bounce), while overlapping
/// or gapped ranges fall back to the bounce buffer and still land exact bytes.
#[cfg(unix)]
#[test]
fn contiguous_aligned_multipart_piece_lands_direct_via_preadv() {
    let _volume = temporary_volume();
    let part_len = (4 * ALIGNMENT) as usize;
    let total = 8 * part_len;
    let payload: Vec<u8> = (0..total).map(|i| ((i * 53 + (i >> 7) * 11) & 0xff) as u8).collect();
    let path = temporary("zero-bounce-preadv", &payload);
    let reader = Reader::open(&path, CachePolicy::Uncached).unwrap();
    let volume = reader.volume();

    // Four separate aligned buffers receiving four contiguous aligned file ranges
    // in one request -> coalesced into one piece, served by direct `preadv`.
    let sinks: Vec<Arc<Buffer>> = (0..4).map(|_| Arc::new(Buffer::new(part_len))).collect();
    let ranges: Vec<Range> = sinks
        .iter()
        .enumerate()
        .map(|(i, sink)| Range {
            offset: (i * part_len) as u64,
            length: part_len,
            into: sink.clone(),
            at: 0,
        })
        .collect();
    let before = accounting::totals(volume);
    let handle = unsafe { reader.request(ranges, Want::now()) }.unwrap();
    assert!(matches!(handle.wait(), Ended::Read { failed } if failed.is_empty()));
    let span = accounting::totals(volume).since(&before);
    for (i, sink) in sinks.iter().enumerate() {
        assert_eq!(unsafe { sink.bytes() }, &payload[i * part_len..(i + 1) * part_len]);
    }
    assert_eq!(span.bounced_bytes, 0, "contiguous aligned multi-part piece must land direct: {span:?}");
    assert_eq!(span.direct_bytes, (4 * part_len) as u64);

    // Gapped ranges within COALESCE_GAP coalesce into one piece with a hole -> must bounce safely.
    let gap_sinks = [Arc::new(Buffer::new(part_len)), Arc::new(Buffer::new(part_len))];
    let gap_ranges = vec![
        Range { offset: 0, length: part_len, into: gap_sinks[0].clone(), at: 0 },
        Range { offset: part_len as u64 + ALIGNMENT, length: part_len, into: gap_sinks[1].clone(), at: 0 },
    ];
    let before = accounting::totals(volume);
    let handle = unsafe { reader.request(gap_ranges, Want::now()) }.unwrap();
    assert!(matches!(handle.wait(), Ended::Read { failed } if failed.is_empty()));
    let gap_span = accounting::totals(volume).since(&before);
    assert_eq!(unsafe { gap_sinks[0].bytes() }, &payload[..part_len]);
    assert_eq!(
        unsafe { gap_sinks[1].bytes() },
        &payload[part_len + ALIGNMENT as usize..2 * part_len + ALIGNMENT as usize]
    );
    assert!(gap_span.bounced_bytes > 0, "gapped coalesced piece must bounce safely: {gap_span:?}");

    drop(reader);
    std::fs::remove_file(path).unwrap();
}

/// Dropping a queued `Handle` releases `engine.queue()` before running its
/// synchronous `on_end` callback (and before dropping `Need`), so a callback
/// that re-enters the read queue via `Reader::request` never deadlocks.
#[test]
fn dropping_queued_handle_runs_on_end_callback_outside_queue_lock() {
    let _volume = temporary_volume();
    let piece_bytes = LEAST_READ as usize;
    let payload = vec![0xABu8; 32 * piece_bytes];
    let path = temporary("drop-reenter-queue", &payload);
    let reader = Arc::new(Reader::open(&path, CachePolicy::Cached).unwrap());
    let sink = Arc::new(Buffer::new(32 * piece_bytes));
    let ranges: Vec<Range> = (0..32)
        .map(|i| Range {
            offset: (i * piece_bytes) as u64,
            length: piece_bytes,
            into: sink.clone(),
            at: i * piece_bytes,
        })
        .collect();
    let cancelled = unsafe { reader.request(ranges, Want::undated(0.)) }.unwrap();
    let ending = cancelled.ending();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader_cb = Arc::clone(&reader);
    let sink_cb = Arc::new(Buffer::new(piece_bytes));
    cancelled.on_end(move |_| {
        // Re-entering `engine.queue()` via `Reader::request` inside `on_end`
        // during `Handle::drop` would deadlock immediately if `Handle::drop`
        // held the queue lock across `pieces_ended`.
        let follow = unsafe {
            reader_cb.request(
                vec![Range {
                    offset: 0,
                    length: piece_bytes,
                    into: sink_cb,
                    at: 0,
                }],
                Want::undated(0.),
            )
        }
        .unwrap();
        drop(follow);
        tx.send(()).unwrap();
    });
    drop(cancelled);
    let _ = ending.wait();
    rx.recv_timeout(Duration::from_secs(5))
        .expect("on_end callback must run and re-enter engine.queue() without deadlocking");
    drop(reader);
    std::fs::remove_file(path).unwrap();
}

/// Concurrent multi-thread reads through both uncached and cached `Reader`s
/// (sharing one `SourceFile` handle) return exact bytes across interior
/// blocks, unaligned spans, and an unaligned EOF tail.
#[test]
fn concurrent_multi_thread_reads_and_unaligned_eof_tail() {
    let align = ALIGNMENT as usize;
    let blocks = 32usize;
    let tail = 137usize;
    let total = blocks * align + tail;
    let payload: Vec<u8> = (0..total)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 6)) & 0xff) as u8)
        .collect();
    let path = temporary("concurrent-eof", &payload);

    for policy in [CachePolicy::Uncached, CachePolicy::Cached] {
        let reader = Arc::new(Reader::open(&path, policy).unwrap());
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for tid in 0..16usize {
                let reader = Arc::clone(&reader);
                let payload = &payload;
                workers.push(scope.spawn(move || {
                    for round in 0..8usize {
                        let start = ((tid * 7 + round * 5) % (blocks - 1)) * align + (round * 19) % 251;
                        let len = (align + 333).min(payload.len() - start);
                        let mut out = vec![0u8; len];
                        reader.read_at([(start as u64, &mut out[..])], Want::now()).unwrap();
                        assert_eq!(&out[..], &payload[start..start + len]);
                    }
                    // Also read the unaligned EOF tail concurrently from every thread.
                    let tail_start = blocks * align - 29;
                    let mut eof_out = vec![0u8; 29 + tail];
                    reader.read_at([(tail_start as u64, &mut eof_out[..])], Want::now()).unwrap();
                    assert_eq!(&eof_out[..], &payload[tail_start..]);
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
    }

    std::fs::remove_file(path).unwrap();
}
