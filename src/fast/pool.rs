//! A small persistent thread pool. `run(n, f)` calls f(0) .. f(n - 1), each once, on the pool's threads and the
//! calling thread, and returns when all are done. Items are handed out from one atomic counter, so a faster core
//! simply takes more of them (Intel P and E cores balance themselves). Persistent because the engine starts
//! hundreds of short parallel sections per batch: starting threads each time would cost more than a short protein.
use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Work<'a> = dyn Fn(usize) + Sync + 'a;

#[derive(Clone, Copy)]
struct Job(*const Work<'static>, usize); // the function and the number of items

// SAFETY: the function is Sync, and `run` keeps it alive until every worker has finished with it.
unsafe impl Send for Job {}

struct State {
    job: Option<Job>,
    epoch: u64,     // counts jobs, so that a worker takes part in each job at most once
    busy: usize,    // workers inside the current job
    panic: Option<Box<dyn Any + Send>>,
    quit: bool,
}

#[repr(align(64))]
struct Counter(AtomicUsize);

struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
    next: Counter, // own cache line to avoid false sharing with state/condvars
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    caller: Mutex<()>, // one `run` at a time
}

fn drain(next: &AtomicUsize, n: usize, f: &Work<'_>) {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    }
}

/// Ensures `st.busy` is always decremented and `done` notified, even if unwinding.
struct WorkerGuard<'a> {
    shared: &'a Shared,
    panic: Option<Box<dyn Any + Send>>,
    completed: bool,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        st.busy -= 1;
        if let Some(p) = self.panic.take() {
            if st.panic.is_none() {
                st.panic = Some(p);
            }
        } else if !self.completed && st.panic.is_none() {
            st.panic = Some(Box::new("a kernel thread panicked".to_string()));
        }
        if st.busy == 0 {
            self.shared.done.notify_one();
        }
    }
}

/// Ensures `st.job` is cleared and all workers finish before `run()` returns or unwinds (prevents UAF).
struct RunGuard<'a> {
    shared: &'a Shared,
    finished: bool,
}

impl RunGuard<'_> {
    fn wait_all(&mut self) -> Option<Box<dyn Any + Send>> {
        self.finished = true;
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        st.job = None; // a worker that wakes up only now stays out
        while st.busy > 0 {
            st = self.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.panic.take()
    }
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.wait_all();
        }
    }
}

fn worker(shared: Arc<Shared>) {
    let mut seen = 0;
    loop {
        let job = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.quit {
                    return;
                }
                if let (Some(job), true) = (st.job, st.epoch != seen) {
                    seen = st.epoch;
                    st.busy += 1;
                    break job;
                }
                st = shared.start.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        let mut guard = WorkerGuard { shared: &shared, panic: None, completed: false };
        // SAFETY: `RunGuard` keeps `run` from returning or unwinding while `busy` is not zero.
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| drain(&shared.next.0, job.1, unsafe { &*job.0 }))) {
            guard.panic = Some(p);
        } else {
            guard.completed = true;
        }
        drop(guard);
    }
}

impl Pool {
    /// `threads` threads in total: the caller of `run` and threads - 1 workers.
    pub fn new(threads: usize) -> Pool {
        let state = State { job: None, epoch: 0, busy: 0, panic: None, quit: false };
        let shared = Arc::new(Shared { state: Mutex::new(state), start: Condvar::new(), done: Condvar::new(), next: Counter(AtomicUsize::new(0)) });
        let workers = (1..threads).map(|_| {
            let shared = shared.clone();
            std::thread::spawn(move || worker(shared))
        }).collect();
        Pool { shared, workers, caller: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn run(&self, n: usize, f: &Work<'_>) {
        if n <= 1 || self.workers.is_empty() {
            return (0..n).for_each(f);
        }
        let _one = self.caller.lock().unwrap_or_else(|e| e.into_inner());
        let shared = &*self.shared;
        shared.next.0.store(0, Ordering::Relaxed);
        {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.panic = None;
            // SAFETY (lifetime erased): `RunGuard` waits until no worker uses `f` before returning or unwinding.
            st.job = Some(Job(unsafe { std::mem::transmute::<&Work<'_>, *const Work<'static>>(f) }, n));
            st.epoch += 1;
        }
        let mut guard = RunGuard { shared, finished: false };
        shared.start.notify_all();
        let caller_err = catch_unwind(AssertUnwindSafe(|| drain(&shared.next.0, n, f))).err();
        let worker_err = guard.wait_all();
        if let Some(p) = caller_err.or(worker_err) {
            resume_unwind(p);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner()).quit = true;
        self.shared.start.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_all_items_once_and_recovers_after_panic() {
        let pool = Pool::new(4);
        let counts: Vec<AtomicUsize> = (0..257).map(|_| AtomicUsize::new(0)).collect();
        pool.run(counts.len(), &|i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));

        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.run(64, &|i| {
                if i == 17 {
                    panic!("boom-17");
                }
            });
        }));
        let msg = res.unwrap_err().downcast::<&str>().map(|s| *s).unwrap_or("");
        assert_eq!(msg, "boom-17");

        // Pool remains healthy and reusable after panic.
        let sum = AtomicUsize::new(0);
        pool.run(100, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 4950);
    }
}
