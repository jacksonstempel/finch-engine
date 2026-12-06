//! Several devices as one: a thread per device, each taking the next job from one shared queue as soon as it is
//! free (so a slower device, or a job that takes longer, does not hold the others back), and the results handed on
//! in the order the jobs were made. gpus.rs runs the NVIDIA cards with it; it knows nothing of them, so the tests
//! drive it with stand-in workers.
//!
//! - A worker is made on its own thread (a CUDA context belongs to the thread that made it) and stays there until the
//!   pool is dropped, which stops and joins every thread.
//! - At most `window` jobs of a run are unfinished at a time: queued, running, or done but waiting for an earlier
//!   one. That bounds the memory of the queue and of the reorder buffer.
//! - A worker whose job fails (an Err, or a panic) stops for good; its job goes to the front of the queue for the
//!   others. If every worker has failed, `run` returns how far it got and the caller finishes the rest.
//! - Each run has a number: if a run is left early (the GUI's cancel unwinds out of `done`), its queued jobs are
//!   dropped and the results of its running jobs are recognized and dropped when they arrive.
use std::collections::{BTreeMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// What a worker does with a job.
pub type Work<J, R> = Box<dyn FnMut(&J) -> Result<R, String>>;
/// Makes worker `w` on its own thread: the work, and what the caller wants to know about the device (name, ...).
pub type Make<J, R, I> = Arc<dyn Fn(usize) -> Result<(Work<J, R>, I), String> + Send + Sync>;

struct Task<J> {
    run: u64,
    index: usize,
    only: Option<usize>, // this worker only (`each`, `retire`)
    job: Option<J>,      // None: stop
}

struct Queue<J> {
    tasks: VecDeque<Task<J>>,
    closed: bool,
}

struct Shared<J> {
    queue: Mutex<Queue<J>>,
    ready: Condvar,
}

impl<J> Shared<J> {
    fn push(&self, task: Task<J>, front: bool) {
        let mut q = self.queue.lock().unwrap();
        if front { q.tasks.push_front(task) } else { q.tasks.push_back(task) }
        drop(q);
        self.ready.notify_all();
    }
}

struct Done<J, R> {
    run: u64,
    worker: usize,
    index: usize,
    job: J,
    result: Result<R, String>,
}

pub struct Pool<J, R> {
    shared: Arc<Shared<J>>,
    results: Receiver<Done<J, R>>,
    alive: Vec<Arc<AtomicBool>>,
    exited: Arc<AtomicUsize>,
    threads: Vec<JoinHandle<()>>,
    pub names: Vec<String>, // per worker, for messages
    run: u64,
}

struct AliveGuard {
    flag: Arc<AtomicBool>,
    exited: Arc<AtomicUsize>,
}

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
        self.exited.fetch_add(1, Ordering::SeqCst);
    }
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "internal error".into())
}

/// Drops the queued jobs of a run when the run ends, also by unwinding.
struct Clear<J>(Arc<Shared<J>>, u64);

impl<J> Drop for Clear<J> {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap_or_else(|e| e.into_inner()).tasks.retain(|t| t.run != self.1);
    }
}

impl<J: Send + 'static, R: Send + 'static> Pool<J, R> {
    /// Starts `n` workers, made in parallel, each on its own thread by `make(w)`. `fail_at[w] = Some(k)`: worker w
    /// fails its k-th job (counted from 1) as a device would (FINCH_CUDA_FAIL, for testing). Returns once every
    /// worker is made or has failed to be: per worker, what `make` said about its device, or why it could not.
    pub fn start<I: Send + 'static>(n: usize, fail_at: Vec<Option<usize>>, make: Make<J, R, I>) -> (Pool<J, R>, Vec<Result<I, String>>) {
        let shared = Arc::new(Shared { queue: Mutex::new(Queue { tasks: VecDeque::new(), closed: false }), ready: Condvar::new() });
        let (tx, results) = channel();
        let (open_tx, open_rx) = channel();
        let (mut alive, mut threads) = (Vec::new(), Vec::new());
        let exited = Arc::new(AtomicUsize::new(0));
        for w in 0..n {
            let (shared, tx, open_tx, make) = (shared.clone(), tx.clone(), open_tx.clone(), make.clone());
            let flag = Arc::new(AtomicBool::new(true));
            let exited_w = exited.clone();
            let fail_at = fail_at.get(w).copied().flatten();
            alive.push(flag.clone());
            threads.push(std::thread::spawn(move || {
                let _guard = AliveGuard { flag: flag.clone(), exited: exited_w };
                let made = catch_unwind(AssertUnwindSafe(|| make(w))).unwrap_or_else(|p| Err(panic_text(&*p)));
                drop(make);
                let mut work = match made {
                    Ok((work, info)) => {
                        let _ = open_tx.send((w, Ok(info)));
                        work
                    }
                    Err(e) => {
                        flag.store(false, Ordering::SeqCst);
                        let _ = open_tx.send((w, Err(e)));
                        return;
                    }
                };
                drop(open_tx);
                let mut count = 0;
                loop {
                    let task = {
                        let mut q = shared.queue.lock().unwrap();
                        loop {
                            if q.closed {
                                return; // drops `work` (the device) on this thread
                            }
                            if let Some(i) = q.tasks.iter().position(|t| t.only.map_or(true, |o| o == w)) {
                                break q.tasks.remove(i).unwrap();
                            }
                            q = shared.ready.wait(q).unwrap();
                        }
                    };
                    let Some(job) = task.job else {
                        flag.store(false, Ordering::SeqCst);
                        return;
                    };
                    count += 1;
                    let result = if fail_at == Some(count) {
                        Err(format!("failure injected at its batch {count} (FINCH_CUDA_FAIL)"))
                    } else {
                        catch_unwind(AssertUnwindSafe(|| work(&job))).unwrap_or_else(|p| Err(panic_text(&*p)))
                    };
                    let failed = result.is_err();
                    if failed {
                        flag.store(false, Ordering::SeqCst); // before the message: whoever reads it sees the worker gone
                    }
                    if tx.send(Done { run: task.run, worker: w, index: task.index, job, result }).is_err() || failed {
                        return;
                    }
                }
            }));
        }
        drop(open_tx);
        let mut infos: Vec<Option<Result<I, String>>> = (0..n).map(|_| None).collect();
        for (w, info) in open_rx.iter() {
            infos[w] = Some(info);
        }
        let infos = infos.into_iter().map(|i| i.unwrap_or_else(|| Err("its thread stopped".into()))).collect();
        (Pool { shared, results, alive, exited, threads, names: (0..n).map(|w| format!("device {w}")).collect(), run: 0 }, infos)
    }

    pub fn is_alive(&self, w: usize) -> bool {
        self.alive[w].load(Ordering::SeqCst)
    }

    pub fn alive(&self) -> usize {
        (0..self.alive.len()).filter(|&w| self.is_alive(w)).count()
    }

    /// Stops worker `w` (its device is closed on its thread).
    pub fn retire(&mut self, w: usize) {
        if self.alive[w].swap(false, Ordering::SeqCst) {
            self.shared.push(Task { run: 0, index: 0, only: Some(w), job: None }, true);
        }
    }

    /// Runs the jobs `next` makes, in the order it makes them (None: no more), with at most `window` unfinished at a
    /// time, and hands each job with its result to `done` in that order. A job whose worker fails is given to
    /// another. Returns false if every worker failed: the jobs not yet handed to `done` are dropped.
    pub fn run(&mut self, window: usize, mut next: impl FnMut() -> Option<J>, mut done: impl FnMut(J, R)) -> bool {
        self.run += 1;
        let run = self.run;
        let _clear = Clear(self.shared.clone(), run);
        let (mut made, mut handed, mut more) = (0usize, 0usize, true);
        let mut finished: BTreeMap<usize, (J, R)> = BTreeMap::new();
        loop {
            while more && made - handed < window.max(1) {
                match next() {
                    Some(job) => {
                        self.shared.push(Task { run, index: made, only: None, job: Some(job) }, false);
                        made += 1;
                    }
                    None => more = false,
                }
            }
            if !more && handed == made {
                return true;
            }
            if self.alive() == 0 {
                // Wait until all workers have exited (after sending their final Done message), then drain errors.
                while self.exited.load(Ordering::SeqCst) < self.alive.len() {
                    match self.results.recv_timeout(Duration::from_millis(10)) {
                        Ok(d) => {
                            if let Err(e) = d.result {
                                eprintln!("{}: {e}; no card left", self.names[d.worker]);
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
                while let Ok(d) = self.results.try_recv() {
                    if let Err(e) = d.result {
                        eprintln!("{}: {e}; no card left", self.names[d.worker]);
                    }
                }
                return false;
            }
            match self.results.recv_timeout(Duration::from_millis(100)) {
                Ok(d) if d.run == run => match d.result {
                    Ok(r) => {
                        finished.insert(d.index, (d.job, r));
                    }
                    Err(e) => {
                        let left = self.alive();
                        eprintln!("{}: {e}; {}", self.names[d.worker], if left > 0 { "the other cards take over its work" } else { "no card left" });
                        self.shared.push(Task { run, index: d.index, only: None, job: Some(d.job) }, true);
                    }
                },
                Ok(d) => {
                    if let Err(e) = d.result {
                        eprintln!("{}: {e}", self.names[d.worker]); // a job of a run that was left early
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return false,
            }
            while let Some(entry) = finished.first_entry() {
                if *entry.key() != handed {
                    break;
                }
                let (job, r) = entry.remove();
                handed += 1;
                done(job, r);
            }
        }
    }

    /// The same job on every working worker at once. Per worker: its result, or None for one that had stopped.
    pub fn each(&mut self, job: &J) -> Vec<Option<Result<R, String>>>
    where
        J: Clone,
    {
        self.run += 1;
        let run = self.run;
        let _clear = Clear(self.shared.clone(), run);
        let n = self.alive.len();
        let mut out: Vec<Option<Result<R, String>>> = (0..n).map(|_| None).collect();
        let mut waiting: Vec<bool> = (0..n).map(|w| self.is_alive(w)).collect();
        for w in (0..n).filter(|&w| waiting[w]) {
            self.shared.push(Task { run, index: 0, only: Some(w), job: Some(job.clone()) }, false);
        }
        while waiting.iter().any(|&x| x) {
            match self.results.recv_timeout(Duration::from_millis(100)) {
                Ok(d) if d.run == run && waiting[d.worker] => {
                    waiting[d.worker] = false;
                    out[d.worker] = Some(d.result);
                }
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => {
                    // a worker that stopped before taking its job (a job of an earlier run failed it) never answers
                    let mut q = self.shared.queue.lock().unwrap();
                    for w in 0..n {
                        if waiting[w] && !self.is_alive(w) {
                            if let Some(i) = q.tasks.iter().position(|t| t.run == run && t.only == Some(w)) {
                                q.tasks.remove(i);
                                waiting[w] = false;
                                out[w] = Some(Err("the card stopped".into()));
                            }
                        }
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        out
    }
}

impl<J, R> Drop for Pool<J, R> {
    fn drop(&mut self) {
        self.shared.queue.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.shared.ready.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Workers that return the job's square after a delay that depends on the worker and the job.
    fn pool(n: usize, fail_at: Vec<Option<usize>>, broken: Option<usize>) -> Pool<u64, u64> {
        let make: Make<u64, u64, String> = Arc::new(move |w| {
            if Some(w) == broken {
                return Err("does not open".into());
            }
            let mut calls = 0u64;
            let work: Work<u64, u64> = Box::new(move |&j| {
                calls += 1;
                std::thread::sleep(Duration::from_micros(((j * 7919 + w as u64 * 104729 + calls) % 13) * 150 * (w as u64 + 1)));
                if j == 999_999 {
                    panic!("a bug");
                }
                Ok(j * j)
            });
            Ok((work, format!("worker {w}")))
        });
        let (p, infos) = Pool::start(n, fail_at, make);
        assert_eq!(infos.iter().filter(|i| i.is_err()).count(), usize::from(broken.is_some()));
        p
    }

    fn run_all(p: &mut Pool<u64, u64>, jobs: u64, window: usize) -> (bool, Vec<(u64, u64)>) {
        let (mut k, mut seen) = (0u64, Vec::new());
        let ok = p.run(window, || (k < jobs).then(|| { k += 1; k - 1 }), |j, r| seen.push((j, r)));
        (ok, seen)
    }

    #[test]
    fn in_order_and_complete() {
        for n in [1, 2, 4] {
            let mut p = pool(n, vec![], None);
            let (ok, seen) = run_all(&mut p, 300, 3 * n);
            assert!(ok);
            assert_eq!(seen, (0..300).map(|j| (j, j * j)).collect::<Vec<_>>());
            // the pool is reused: a second run starts over
            let (ok, seen) = run_all(&mut p, 17, 2);
            assert!(ok && seen.len() == 17 && seen[16] == (16, 256));
        }
    }

    #[test]
    fn a_failed_worker_loses_nothing() {
        // worker 1 fails at its 5th job, worker 2 at its 1st: the other two finish everything, once, in order
        let mut p = pool(4, vec![None, Some(5), Some(1), None], None);
        let (ok, seen) = run_all(&mut p, 200, 8);
        assert!(ok);
        assert_eq!(seen, (0..200).map(|j| (j, j * j)).collect::<Vec<_>>());
        assert_eq!(p.alive(), 2);
        // a worker that would not open, and a panicking job
        let mut p = pool(3, vec![], Some(0));
        assert_eq!(p.alive(), 2);
        let (mut k, mut seen) = (0u64, Vec::new());
        let jobs = [1, 2, 999_999, 4, 5];
        let ok = p.run(4, || jobs.get(k as usize).map(|&j| { k += 1; j }), |j, _| seen.push(j));
        // the panicking job fails every worker it reaches, so the run ends; what came before it is complete, in order
        assert!(!ok && p.alive() == 0);
        assert_eq!(seen, [1, 2]);
    }

    #[test]
    fn every_worker_failing_stops_the_run() {
        let mut p = pool(2, vec![Some(3), Some(4)], None);
        let (ok, seen) = run_all(&mut p, 100, 4);
        assert!(!ok);
        assert!(seen.len() < 100);
        assert_eq!(seen, (0..seen.len() as u64).map(|j| (j, j * j)).collect::<Vec<_>>());
        assert_eq!(p.alive(), 0);
    }

    #[test]
    fn a_run_left_early_does_not_leak_into_the_next() {
        let mut p = pool(3, vec![], None);
        let r = catch_unwind(AssertUnwindSafe(|| {
            let mut k = 0u64;
            p.run(9, || { k += 1; Some(k + 1000) }, |j, _| if j == 1010 { panic!("cancel") })
        }));
        assert!(r.is_err());
        let (ok, seen) = run_all(&mut p, 50, 6);
        assert!(ok);
        assert_eq!(seen, (0..50).map(|j| (j, j * j)).collect::<Vec<_>>());
    }

    #[test]
    fn each_and_retire() {
        let mut p = pool(3, vec![None, Some(1), None], None);
        let r = p.each(&6);
        assert!(matches!(r[0], Some(Ok(36))) && matches!(r[1], Some(Err(_))) && matches!(r[2], Some(Ok(36))));
        p.retire(2);
        let r = p.each(&3);
        assert!(matches!(r[0], Some(Ok(9))) && r[1].is_none() && r[2].is_none());
        assert_eq!(p.alive(), 1);
        let (ok, seen) = run_all(&mut p, 20, 3);
        assert!(ok && seen.len() == 20);
    }
}
