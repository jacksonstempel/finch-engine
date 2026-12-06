//! Several NVIDIA cards at once (`--gpus`): a pool.rs worker per card, each with its own context, kernels, weights
//! and buffers (cuda::Gpu, opened on the worker's thread), all fed batches from one queue. The batches are the ones
//! the one-card path makes (`cuda_batch` in main.rs), so each protein's scores are those that card computes on its
//! own; main.rs `run_gpus` hands them on in input order.
//!
//! A card that runs out of memory on a batch halves it (and the halves, as needed) and lowers the tokens of the
//! batches made after it (`limit`), as the one-card path does; a protein that does not fit on its own is handed back
//! (`Out::unfit`) and computed on the CPU by `run_gpus`. The card keeps working either way.
use crate::cuda::{self, Gpu};
use crate::ops::Batch;
use crate::pool::{Make, Pool, Work};
use crate::weights::Model;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// A job: the batch of proteins from index `.0` on, and whether per-residue focus is requested.
pub type Job = (usize, Arc<Batch>, bool);

/// A batch's result: the scores of its proteins (proteins x terms), optional per-protein focus vectors, and the
/// proteins (indices in the batch) that do not fit on the card even alone: their scores are zeros here, the CPU
/// computes them.
pub struct Out {
    pub scores: Vec<f32>,
    pub focus: Vec<Vec<f32>>,
    pub unfit: Vec<usize>,
}

/// `g.forward` of batch `b` (proteins `first`.. of the job's batch), appended to `out`; on running out of memory the
/// batch is halved and each half run the same way, and `limit` lowered to half the tokens that did not fit.
fn fitted(g: &mut Gpu, b: &Batch, first: usize, terms: usize, limit: &AtomicUsize, focus_model: Option<&Model>, out: &mut Out) -> Result<(), String> {
    match g.forward(b, focus_model) {
        Ok((s, f)) => {
            out.scores.extend_from_slice(&s);
            out.focus.extend(f);
            Ok(())
        }
        Err(e) if e.contains("out of GPU memory") && b.proteins() > 1 => {
            let half = (b.ids.len() / 2).max(1);
            if limit.fetch_min(half, Ordering::SeqCst) > half {
                eprintln!("{}: {e}; going on with batches of {half} tokens", g.name);
            }
            let h = b.proteins() / 2;
            fitted(g, &b.part(0..h), first, terms, limit, focus_model, out)?;
            fitted(g, &b.part(h..b.proteins()), first + h, terms, limit, focus_model, out)
        }
        Err(e) if e.contains("out of GPU memory") => {
            out.unfit.push(first);
            out.scores.resize(out.scores.len() + terms, 0.0);
            if focus_model.is_some() {
                out.focus.push(Vec::new());
            }
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// Batches a run keeps unfinished per working card (queued, on the card, or waiting for an earlier batch to be
/// written): enough that a card never waits for the next and that a batch of long proteins does not stall the
/// others; at most 3 x 18 MB per card of scores waiting (512 proteins x 8,739 terms), usually a tenth of that.
pub const WINDOW_PER_CARD: usize = 3;

pub struct Gpus {
    pub pool: Pool<Job, Out>,
    pub name: String,    // "4 x NVIDIA H100 80GB HBM3 (CUDA)"
    pub startup: String, // the slowest card's start-up
    pub budget: usize,   // tokens per batch: the smallest working card's
    pub limit: Arc<AtomicUsize>, // fewer tokens per batch after a card ran out of memory (run_gpus resets it)
    cards: Vec<String>,  // per worker: the card's name
    budgets: Vec<usize>, // per worker: each card's batch_tokens()
}

/// What a worker reports when its card is open.
struct Opened {
    name: String,
    startup: String,
    budget: usize,
    seconds: f64,
}

/// A card's work, for FINCH_DEBUG when the card is closed: batches, proteins, seconds in `forward` (uploads, the
/// pass, the scores' download) and since the card opened; a card busy for less than the run took waited for work.
struct Busy {
    card: usize,
    batches: usize,
    proteins: usize,
    seconds: f64,
    since: Instant,
}

impl Drop for Busy {
    fn drop(&mut self) {
        if std::env::var_os("FINCH_DEBUG").is_some() {
            eprintln!("card {}: {} batches, {} proteins, {:.2} s busy of {:.2} s open", self.card, self.batches, self.proteins, self.seconds, self.since.elapsed().as_secs_f64());
        }
    }
}

/// FINCH_CUDA_FAIL=W:K[,W:K...] (testing): the W-th card finch uses (0 = the first on the start-up line, the only one
/// with one card) fails its K-th batch as a card that stops would. Per card: the batch, if any.
pub fn injected(cards: usize) -> Vec<Option<usize>> {
    let mut at = vec![None; cards];
    for pair in std::env::var("FINCH_CUDA_FAIL").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
        match pair.split_once(':').and_then(|(w, k)| Some((w.trim().parse::<usize>().ok()?, k.trim().parse::<usize>().ok()?))) {
            Some((w, k)) if w < cards => at[w] = Some(k),
            Some(_) => {}
            None => eprintln!("FINCH_CUDA_FAIL: {pair}: expected CARD:BATCH, e.g. 1:3"),
        }
    }
    at
}

impl Gpus {
    /// Opens the cards (CUDA indices), in parallel, each with the weights in `m`. Cards that fail to open are left
    /// out with a message; Err if none opens.
    pub fn open(m: &Arc<Model>, indices: &[usize]) -> Result<Gpus, String> {
        if indices.is_empty() {
            return Err("no CUDA devices requested".into());
        }
        let (model, list) = (m.clone(), indices.to_vec());
        let limit = Arc::new(AtomicUsize::new(usize::MAX));
        let shared = limit.clone();
        let make: Make<Job, Out, Opened> = Arc::new(move |w| {
            let t = Instant::now();
            let mut g = Gpu::open_index(&model, list[w])?;
            let opened = Opened { name: g.name.clone(), startup: g.startup.clone(), budget: g.batch_tokens(), seconds: t.elapsed().as_secs_f64() };
            let mut busy = Busy { card: list[w], batches: 0, proteins: 0, seconds: 0.0, since: Instant::now() };
            let (terms, limit, model_w) = (model.terms.len(), shared.clone(), model.clone());
            let work: Work<Job, Out> = Box::new(move |job: &Job| {
                let (t, b) = (Instant::now(), &mut busy); // the whole of `busy` moves in (not copies of its fields)
                let focus_model = job.2.then_some(model_w.as_ref());
                let mut out = Out {
                    scores: Vec::with_capacity(job.1.proteins() * terms),
                    focus: if job.2 { Vec::with_capacity(job.1.proteins()) } else { Vec::new() },
                    unfit: Vec::new(),
                };
                let r = fitted(&mut g, &job.1, 0, terms, &limit, focus_model, &mut out);
                (b.batches, b.proteins, b.seconds) = (b.batches + 1, b.proteins + job.1.proteins(), b.seconds + t.elapsed().as_secs_f64());
                r.map(|()| out)
            });
            Ok((work, opened))
        });
        let (mut pool, infos) = Pool::start(indices.len(), injected(indices.len()), make);
        let (mut cards, mut budgets, mut errors, mut slowest) = (Vec::new(), Vec::new(), Vec::new(), None::<Opened>);
        for (w, info) in infos.into_iter().enumerate() {
            match info {
                Ok(o) => {
                    cards.push(o.name.clone());
                    budgets.push(o.budget);
                    if slowest.as_ref().map_or(true, |s| o.seconds > s.seconds) {
                        slowest = Some(o);
                    }
                }
                Err(e) => {
                    cards.push(format!("CUDA device {}", indices[w]));
                    budgets.push(cuda::BATCH_TOKENS);
                    errors.push(format!("CUDA device {}: {e}", indices[w]));
                }
            }
        }
        let Some(slowest) = slowest else { return Err(errors.join("; ")) };
        for e in &errors {
            eprintln!("{e}; not using it");
        }
        pool.names = cards.iter().zip(indices).map(|(n, i)| format!("{n} [card {i}]")).collect();
        let mut g = Gpus { pool, name: String::new(), startup: format!("cards in parallel, the slowest {:.2} s: {}", slowest.seconds, slowest.startup), budget: cuda::BATCH_TOKENS, limit, cards, budgets };
        g.rename();
        Ok(g)
    }

    /// Stops a card that is not to be used (it failed the check against the reference scores).
    pub fn retire(&mut self, w: usize) {
        self.pool.retire(w);
        self.rename();
    }

    /// The name of the cards still working: "4 x NAME (CUDA)", or the names joined by " + " when they differ.
    pub fn rename(&mut self) {
        let alive: Vec<&str> = (0..self.cards.len()).filter(|&w| self.pool.is_alive(w)).map(|w| self.cards[w].trim_end_matches(" (CUDA)")).collect();
        self.budget = (0..self.cards.len()).filter(|&w| self.pool.is_alive(w)).map(|w| self.budgets[w]).min().unwrap_or(cuda::BATCH_TOKENS);
        self.name = match alive.first() {
            None => "no CUDA device".to_string(),
            Some(first) if alive.len() == 1 => format!("{first} (CUDA)"),
            Some(first) if alive.iter().all(|n| n == first) => format!("{} x {first} (CUDA)", alive.len()),
            Some(_) => format!("{} (CUDA)", alive.join(" + ")),
        };
    }

    /// The card names, per worker, as the start-up and the self-test name them.
    pub fn card_name(&self, w: usize) -> &str {
        &self.pool.names[w]
    }

    pub fn cards(&self) -> usize {
        self.cards.len()
    }

    /// Batches a run may have unfinished.
    pub fn window(&self) -> usize {
        WINDOW_PER_CARD * self.pool.alive().max(1)
    }
}
