//! GO ontology: max-propagation over is_a edges, and the choice of terms to report.
use crate::weights::Model;

pub struct Ontology {
    steps: Vec<(u32, u32)>,  // (child, parent), every child's incoming steps come before its outgoing ones
    parents: Vec<Vec<u32>>,  // direct is_a parents of each term
    dist_to_root: Vec<usize>, // shortest distance from each term to a root (0 for roots)
}

impl Ontology {
    fn from_parents(parents: Vec<Vec<u32>>, steps: Vec<(u32, u32)>) -> Ontology {
        // Compute shortest distance to a root in reverse topological order (parents before children).
        let n = parents.len();
        let mut dist = vec![usize::MAX; n];
        for (i, ps) in parents.iter().enumerate() {
            if ps.is_empty() {
                dist[i] = 0;
            }
        }
        for &(c, p) in steps.iter().rev() {
            let dp = dist[p as usize];
            if dp != usize::MAX && dp + 1 < dist[c as usize] {
                dist[c as usize] = dp + 1;
            }
        }
        Ontology { steps, parents, dist_to_root: dist }
    }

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
        Ok(Ontology::from_parents(parents, steps))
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

    /// Specific -> broader lineage of term `j`: `(chain, extra)`.
    /// `chain` is the shortest path from `j` up to a root (excluding `j` itself), breaking ties by highest
    /// propagated score (then term index). `extra` is any other ancestor of `j` with `prop[a] >= min_score`
    /// not in `chain`, ordered descending by `prop` (then term index).
    pub fn lineage(&self, j: usize, prop: &[f32], min_score: f32) -> (Vec<usize>, Vec<usize>) {
        if j >= self.parents.len() || self.parents[j].is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut ancestors = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        let mut seen = std::collections::HashSet::new();
        for &p in &self.parents[j] {
            let pu = p as usize;
            if seen.insert(pu) {
                queue.push_back(pu);
            }
        }
        while let Some(u) = queue.pop_front() {
            ancestors.push(u);
            for &p in &self.parents[u] {
                let pu = p as usize;
                if seen.insert(pu) {
                    queue.push_back(pu);
                }
            }
        }
        let score = |u: usize| prop.get(u).copied().unwrap_or(0.0);
        let mut chain = Vec::new();
        let mut in_chain = std::collections::HashSet::new();
        let mut cur = j;
        while let Some(&best) = self.parents[cur].iter().min_by(|&&a, &&b| {
            let (au, bu) = (a as usize, b as usize);
            self.dist_to_root[au].cmp(&self.dist_to_root[bu])
                .then_with(|| score(bu).total_cmp(&score(au)))
                .then_with(|| au.cmp(&bu))
        }) {
            let bu = best as usize;
            if !in_chain.insert(bu) {
                break;
            }
            chain.push(bu);
            cur = bu;
        }
        let mut extra: Vec<usize> = ancestors.into_iter()
            .filter(|&a| !in_chain.contains(&a) && score(a) >= min_score)
            .collect();
        extra.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        (chain, extra)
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
        let ontology = Ontology { steps: Vec::new(), parents: Vec::new(), dist_to_root: Vec::new() };
        let mut all: Vec<usize> = (0..n).filter(|&j| prop[j] >= 0.1).collect();
        all.sort_by(|&a, &b| prop[b].total_cmp(&prop[a]).then(raw[b].total_cmp(&raw[a])).then(a.cmp(&b)));
        for top in [0, 1, 20, 500, all.len() - 1, all.len(), usize::MAX] {
            let got = Report { top, min_score: 0.1, no_parents: false }.select(&ontology, &prop, &raw);
            assert_eq!(got, all[..top.min(all.len())], "top {top}");
        }
    }

    #[test]
    fn lineage_returns_shortest_highest_scoring_chain_and_extra_ancestors() {
        // DAG:
        //   0 (root)
        //   1 -> 0,  2 -> 0
        //   3 -> 1,  3 -> 2   (two shortest paths of length 2 to root 0)
        //   4 -> 3,  4 -> 5,  5 -> 1   (4->3->2->0 length 3; 4->5->1->0 length 3)
        //   6 -> 4,  6 -> 7,  7 -> 8, 8 -> 0  (6->7->8->0 length 3 vs 6->4->... length 4)
        let parents = vec![
            vec![],     // 0: root
            vec![0],    // 1
            vec![0],    // 2
            vec![1, 2], // 3
            vec![3, 5], // 4
            vec![1],    // 5
            vec![4, 7], // 6
            vec![8],    // 7
            vec![0],    // 8
        ];
        let edges: Vec<(u32, u32)> = parents.iter().enumerate()
            .flat_map(|(c, ps)| ps.iter().map(move |&p| (c as u32, p)))
            .collect();
        let mut pending = vec![0u32; parents.len()];
        for &(_, p) in &edges { pending[p as usize] += 1; }
        let mut frontier: Vec<u32> = (0..parents.len() as u32).filter(|&j| pending[j as usize] == 0).collect();
        let mut steps = Vec::new();
        while let Some(j) = frontier.pop() {
            for &p in &parents[j as usize] {
                steps.push((j, p));
                pending[p as usize] -= 1;
                if pending[p as usize] == 0 { frontier.push(p); }
            }
        }
        let ontology = Ontology::from_parents(parents, steps);
        let prop = [0.99, 0.70, 0.90, 0.65, 0.60, 0.55, 0.50, 0.52, 0.54];
        // Root has empty lineage
        assert_eq!(ontology.lineage(0, &prop, 0.5), (vec![], vec![]));
        // Node 3: paths [1, 0] and [2, 0] tie in length; node 2 scores higher (0.90 > 0.70)
        assert_eq!(ontology.lineage(3, &prop, 0.5), (vec![2, 0], vec![1]));
        // Node 6: shortest path is [7, 8, 0] (len 3); extra ancestors >= 0.55 sorted desc by prop
        let (chain, extra) = ontology.lineage(6, &prop, 0.55);
        assert_eq!(chain, vec![7, 8, 0]);
        assert_eq!(extra, vec![2, 1, 3, 4, 5]);
        // Higher min_score filters extra ancestors
        let (chain2, extra2) = ontology.lineage(6, &prop, 0.65);
        assert_eq!(chain2, vec![7, 8, 0]);
        assert_eq!(extra2, vec![2, 1, 3]);
    }
}
