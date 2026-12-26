//! Threads that only copy memory, for copies one thread is too slow for.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex};

/// One copy, claimed piece by piece by its caller and the crew. The pieces end on page borders of the source.
struct Job { src: *const u8, dst: *mut u8, len: usize, piece: usize, skew: usize, next: AtomicUsize, left: AtomicUsize, caller: std::thread::Thread }
// SAFETY: every piece is claimed once, and the caller keeps both sides until `left` is 0: nobody touches them after that.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}
impl Job {
    fn claimed(&self) -> bool { self.next.load(Relaxed) >= self.skew + self.len }
    /// Copy pieces until all are claimed.
    fn work(&self) {
        loop {
            let at = self.next.fetch_add(self.piece, Relaxed);
            let (a, b) = (at.max(self.skew) - self.skew, (at + self.piece).min(self.skew + self.len).saturating_sub(self.skew));
            if a >= b { return; }
            // SAFETY: inside both sides (`Crew::copy`), and this piece is this thread's alone.
            unsafe { std::ptr::copy_nonoverlapping(self.src.add(a), self.dst.add(a), b - a) };
            if self.left.fetch_sub(b - a, Release) == b - a { self.caller.unpark(); }
        }
    }
}

type Jobs = (Mutex<(VecDeque<Arc<Job>>, bool)>, Condvar);

/// The threads. They take no lock but the list's own and never run anything else, so a copy waits for nothing but its own pieces: the caller copies too,
/// whatever locks it holds and whichever pool it is a thread of.
struct Crew { jobs: Arc<Jobs>, threads: Vec<std::thread::JoinHandle<()>> }

impl Crew {
    /// Up to `helpers` threads, fewer where some don't start.
    fn new(helpers: usize) -> Crew {
        let jobs = Arc::new(Jobs::default());
        let threads = (0..helpers).map_while(|i| {
            let jobs = jobs.clone();
            std::thread::Builder::new().name(format!("strata-copy-{i}")).spawn(move || {
                let mut list = jobs.0.lock().unwrap();
                loop {
                    while list.0.front().is_some_and(|j| j.claimed()) { list.0.pop_front(); }
                    if let Some(job) = list.0.front().cloned() {
                        drop(list);
                        job.work();
                        list = jobs.0.lock().unwrap();
                    } else if list.1 { return; } else { list = jobs.1.wait(list).unwrap(); }
                }
            }).ok()
        }).collect();
        Crew { jobs, threads }
    }

    /// Copy `src` to `dst` in pieces of `piece` bytes, and return when all of it is there.
    ///
    /// # Safety
    /// `dst` is good for writing `src.len()` bytes, does not overlap `src`, and nobody else uses it meanwhile. It need not be initialised.
    unsafe fn copy(&self, src: &[u8], dst: *mut u8, piece: usize) {
        // The first piece ends on a page border: a smaller one could be empty, and end the work.
        debug_assert!(piece >= 4096);
        if self.threads.is_empty() || src.len() <= piece { return unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) }; }
        let skew = src.as_ptr() as usize % 4096;
        let job = Arc::new(Job { src: src.as_ptr(), dst, len: src.len(), piece, skew, next: 0.into(), left: src.len().into(), caller: std::thread::current() });
        self.jobs.0.lock().unwrap().0.push_back(job.clone());
        self.jobs.1.notify_all();
        job.work();
        // Others may still be at pieces they have claimed.
        while job.left.load(Acquire) > 0 { std::thread::park(); }
    }
}
impl Drop for Crew {
    fn drop(&mut self) {
        self.jobs.0.lock().unwrap().1 = true;
        self.jobs.1.notify_all();
        for t in self.threads.drain(..) { let _ = t.join(); }
    }
}

/// `Crew::copy` with the process's crew: as many threads as the engine computes with, the caller included, but at most four. Three or four write as much as
/// one GPU's bus takes, and more get in each other's way. Smaller copies are done here.
///
/// # Safety
/// As `Crew::copy`.
pub(crate) unsafe fn copy(src: &[u8], dst: *mut u8) {
    const WIDTH: usize = 4;
    const LEAST: usize = 256 << 10;
    const PIECE: usize = 64 << 10;
    if src.len() < LEAST { return unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) }; }
    static CREW: std::sync::LazyLock<Crew> = std::sync::LazyLock::new(|| Crew::new(rayon::current_num_threads().min(WIDTH) - 1));
    unsafe { CREW.copy(src, dst, PIECE) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize) -> Vec<u8> { (0..n).map(|i| (i * 31 + (i >> 13)) as u8).collect() }
    /// The copy, and that nothing beside it was written.
    fn same(crew: &Crew, src: &[u8], piece: usize) -> bool {
        let mut dst = vec![0xa5u8; src.len() + 128];
        unsafe { crew.copy(src, dst.as_mut_ptr().add(64), piece) };
        dst[64..64 + src.len()] == *src && dst[..64].iter().chain(&dst[64 + src.len()..]).all(|&b| b == 0xa5)
    }

    #[test]
    fn every_byte_once_for_all_sizes_offsets_and_widths() {
        let src = bytes((3 << 20) + 9000);
        for helpers in [0, 1, 3, 7] {
            let crew = Crew::new(helpers);
            for piece in [4096, 64 << 10, 256 << 10, 1 << 20] {
                for at in [0, 1, 4095, 5000] {
                    for n in [0, 1, piece - 1, piece, piece + 1, 2 * piece + 77, src.len() - at] { assert!(same(&crew, &src[at..(at + n).min(src.len())], piece), "{helpers} helpers, piece {piece}, {n} bytes at {at}"); }
                }
            }
        }
    }

    /// Many callers at once, from threads of rayon's pool too.
    #[test]
    fn callers_share_the_crew() {
        use rayon::prelude::*;
        let (crew, src) = (Crew::new(3), bytes(5 << 20));
        assert!((0..64).into_par_iter().all(|i| same(&crew, &src[i * 777..][..(1 << 20) + i * 4001], 128 << 10)));
        std::thread::scope(|sc| {
            let t: Vec<_> = (0..8).map(|i| sc.spawn({ let (crew, src) = (&crew, &src); move || (0..50).all(|k| same(crew, &src[i * 99 + k..][..(2 << 20) - k], 256 << 10)) })).collect();
            assert!(t.into_iter().all(|t| t.join().unwrap()));
        });
    }

    /// Every thread of rayon's pool waits for a lock the caller holds, or the caller is one of them: the copy ends all the same.
    #[test]
    fn a_copy_waits_for_nobody_elses_lock() {
        let (src, lock, n) = (bytes(4 << 20), Mutex::new(()), 3);
        let (pool, waiting) = (rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap(), AtomicUsize::new(0));
        let good = |src: &[u8]| { let mut dst = vec![0u8; src.len()]; unsafe { copy(src, dst.as_mut_ptr()) }; dst == src };
        let held = lock.lock().unwrap();
        pool.in_place_scope(|sc| {
            for _ in 0..n { sc.spawn(|_| { waiting.fetch_add(1, Release); drop(lock.lock().unwrap()); }); }
            while waiting.load(Acquire) < n { std::thread::yield_now(); }
            assert!(good(&src));
            drop(held);
        });
        // A pool's thread holds the lock while it copies, and the pool's next task wants it: it must not be taken up by this thread meanwhile.
        pool.install(|| rayon::join(|| { let _held = lock.lock().unwrap(); assert!((0..50).all(|_| good(&src))) }, || drop(lock.lock().unwrap())));
    }
}
