//! GO ontology: max-propagation over is_a edges, and the choice of terms to report.
use crate::weights::Model;

pub struct Ontology {
    steps: Vec<(u32, u32)>, // (child, parent), every child's own incoming steps come before its outgoing ones
}

impl Ontology {
    pub fn new(m: &Model) -> Result<Ontology, String> {
        let n = m.terms.len();
        let mut parents = vec![Vec::new(); n];
        let mut pending = vec![0u32; n];
        for &(c, p) in &m.edges {
            parents[c as usize].push(p);
            pending[p as usize] += 1;
        }
        let mut frontier: Vec<u32> = (0..n as u32).filter(|&j| pending[j as usize] == 0).collect();
        let (mut steps, mut seen) = (Vec::with_capacity(m.edges.len()), 0);
        while let Some(j) = frontier.pop() {
            seen += 1;
            for &p in &parents[j as usize] {
                steps.push((j, p));
                pending[p as usize] -= 1;
                if pending[p as usize] == 0 {
                    frontier.push(p);
                }
            }
        }
        if seen != n {
            return Err("the is_a graph has a cycle".to_string());
        }
        Ok(Ontology { steps })
    }

    /// Each term gets the maximum score over itself and its is_a descendants.
    pub fn propagate(&self, raw: &[f32]) -> Vec<f32> {
        let mut out = raw.to_vec();
        for &(c, p) in &self.steps {
            if out[c as usize] > out[p as usize] {
                out[p as usize] = out[c as usize];
            }
        }
        out
    }

    /// For each term, the largest propagated score among its more specific terms (-inf if it has none, so that it
    /// is always the most specific there is, whatever the cutoff).
    pub fn best_descendant(&self, prop: &[f32]) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; prop.len()];
        for &(c, p) in &self.steps {
            out[p as usize] = out[p as usize].max(prop[c as usize]);
        }
        out
    }
}

pub struct Report {
    pub top: usize,       // at most this many terms per protein (usize::MAX: all)
    pub min_score: f32,   // only terms scoring at least this
    pub no_parents: bool, // hide a term when a more specific term also reaches min_score
}

impl Report {
    /// Indices of the terms to report, best first (ties: higher raw score, then vocabulary order).
    pub fn select(&self, ontology: &Ontology, prop: &[f32], raw: &[f32]) -> Vec<usize> {
        let below = if self.no_parents { ontology.best_descendant(prop) } else { Vec::new() };
        let mut keep: Vec<usize> = (0..prop.len())
            .filter(|&j| prop[j] >= self.min_score && !(self.no_parents && below[j] >= self.min_score))
            .collect();
        let order = |&a: &usize, &b: &usize| prop[b].total_cmp(&prop[a]).then(raw[b].total_cmp(&raw[a])).then(a.cmp(&b));
        // the top N first, then only those sorted: the same list as sorting all (a total order), and printing 20 of
        // 8,739 terms this way keeps up with several GPUs
        if self.top < keep.len() {
            if self.top == 0 {
                return Vec::new();
            }
            keep.select_nth_unstable_by(self.top - 1, order);
            keep.truncate(self.top);
        }
        keep.sort_by(order);
        keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_terms_are_those_of_a_full_sort() {
        // scores on a coarse grid, so that ties (in both scores) are common
        let (mut state, n) = (7u64, 3000);
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 50) as f32 / 50.0
        };
        let (prop, raw): (Vec<f32>, Vec<f32>) = (0..n).map(|_| (next(), next())).unzip();
        let ontology = Ontology { steps: Vec::new() };
        let mut all: Vec<usize> = (0..n).filter(|&j| prop[j] >= 0.1).collect();
        all.sort_by(|&a, &b| prop[b].total_cmp(&prop[a]).then(raw[b].total_cmp(&raw[a])).then(a.cmp(&b)));
        for top in [0, 1, 20, 500, all.len() - 1, all.len(), usize::MAX] {
            let got = Report { top, min_score: 0.1, no_parents: false }.select(&ontology, &prop, &raw);
            assert_eq!(got, all[..top.min(all.len())], "top {top}");
        }
    }
}
