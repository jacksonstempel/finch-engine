//! Wall-clock timers per named phase, summed over the run. `FINCH_TIMERS=1` prints `TIMER <name> <ms>` lines on
//! stderr at exit (dev.sh bench tabulates them).
use std::sync::Mutex;
use std::time::Instant;

static TOTALS: Mutex<Vec<(&'static str, f64)>> = Mutex::new(Vec::new());

pub struct Timer {
    name: &'static str,
    start: Instant,
}

impl Timer {
    pub fn start(name: &'static str) -> Timer {
        Timer { name, start: Instant::now() }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1e3;
        let mut totals = TOTALS.lock().unwrap();
        match totals.iter_mut().find(|(n, _)| *n == self.name) {
            Some((_, t)) => *t += ms,
            None => totals.push((self.name, ms)),
        }
    }
}

pub fn report() {
    if std::env::var_os("FINCH_TIMERS").is_some() {
        for (name, ms) in TOTALS.lock().unwrap().iter() {
            eprintln!("TIMER {name} {ms:.3}");
        }
    }
}
