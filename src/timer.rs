//! Wall-clock timers per named phase, summed over the run. `FINCH_TIMERS=1` prints `TIMER <name> <ms>` lines on
//! stderr at exit (dev.sh bench tabulates them).
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: OnceLock<bool> = OnceLock::new();
static TOTALS: Mutex<Vec<(&'static str, f64)>> = Mutex::new(Vec::new());

fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("FINCH_TIMERS").is_some())
}

pub struct Timer {
    name: &'static str,
    start: Option<Instant>,
}

impl Timer {
    pub fn start(name: &'static str) -> Timer {
        Timer { name, start: enabled().then(Instant::now) }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        match totals.iter_mut().find(|(n, _)| *n == self.name) {
            Some((_, t)) => *t += ms,
            None => totals.push((self.name, ms)),
        }
    }
}

pub fn report() {
    if enabled() {
        for (name, ms) in TOTALS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            eprintln!("TIMER {name} {ms:.3}");
        }
    }
}
