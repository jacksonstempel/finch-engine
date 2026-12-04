//! A small persistent thread pool. `run(n, f)` calls f(0) .. f(n - 1), each once, on the pool's threads and the
//! calling thread, and returns when all are done. Items are handed out from one atomic counter, so a faster core
//! simply takes more of them (Intel P and E cores balance themselves). Persistent because the engine starts
//! hundreds of short parallel sections per batch: starting threads each time would cost more than a short protein.
use std::panic::{catch_unwind, AssertUnwindSafe};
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
    panicked: bool,
    quit: bool,
}

struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
    next: AtomicUsize, // the next item to hand out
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

fn worker(shared: Arc<Shared>) {
    let mut seen = 0;
    loop {
        let job = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if let (Some(job), true) = (st.job, st.epoch != seen) {
                    seen = st.epoch;
                    st.busy += 1;
                    break job;
                }
                st = shared.start.wait(st).unwrap();
            }
        };
        // SAFETY: `run` does not return (and so the function stays alive) while `busy` is not zero.
        let ok = catch_unwind(AssertUnwindSafe(|| drain(&shared.next, job.1, unsafe { &*job.0 }))).is_ok();
        let mut st = shared.state.lock().unwrap();
        st.busy -= 1;
        st.panicked |= !ok;
        if st.busy == 0 {
            shared.done.notify_one();
        }
    }
}

impl Pool {
    /// `threads` threads in total: the caller of `run` and threads - 1 workers.
    pub fn new(threads: usize) -> Pool {
        let state = State { job: None, epoch: 0, busy: 0, panicked: false, quit: false };
        let shared = Arc::new(Shared { state: Mutex::new(state), start: Condvar::new(), done: Condvar::new(), next: AtomicUsize::new(0) });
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
        shared.next.store(0, Ordering::Relaxed);
        {
            let mut st = shared.state.lock().unwrap();
            // SAFETY (lifetime erased): this function waits below until no worker uses `f` any more.
            st.job = Some(Job(unsafe { std::mem::transmute::<&Work<'_>, *const Work<'static>>(f) }, n));
            st.epoch += 1;
        }
        shared.start.notify_all();
        let ok = catch_unwind(AssertUnwindSafe(|| drain(&shared.next, n, f))).is_ok();
        let mut st = shared.state.lock().unwrap();
        st.job = None; // a worker that wakes up only now stays out
        while st.busy > 0 {
            st = shared.done.wait(st).unwrap();
        }
        let failed = !ok || std::mem::take(&mut st.panicked);
        drop(st);
        assert!(!failed, "a kernel thread panicked");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().quit = true;
        self.shared.start.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
