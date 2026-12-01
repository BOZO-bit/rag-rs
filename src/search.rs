use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Entry {
    pub source: String,
    pub text: String,
    /// Unit-length embedding, so cosine similarity is a plain dot product.
    pub vector: Vec<f32>,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Index {
    pub embed_model: String,
    pub entries: Vec<Entry>,
}

pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Return the `k` entries most similar to `query` (unit-length), best first,
/// with their scores.
pub fn top_k<'a>(index: &'a Index, query: &[f32], k: usize) -> Vec<(f32, &'a Entry)> {
    let mut scored: Vec<(f32, &Entry)> = index
        .entries
        .iter()
        .filter(|e| e.vector.len() == query.len())
        .map(|e| (dot(&e.vector, query), e))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, mut v: Vec<f32>) -> Entry {
        normalize(&mut v);
        Entry { source: name.into(), text: name.into(), vector: v }
    }

    #[test]
    fn normalize_gives_unit_length() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn zero_vector_is_left_alone() {
        let mut v = vec![0.0, 0.0];
        normalize(&mut v);
        assert_eq!(v, vec![0.0, 0.0]);
    }

    #[test]
    fn top_k_ranks_by_similarity_and_truncates() {
        let index = Index {
            embed_model: "m".into(),
            entries: vec![entry("x", vec![1.0, 0.0]), entry("y", vec![0.0, 1.0]), entry("xy", vec![1.0, 1.0])],
        };
        let mut q = vec![1.0, 0.1];
        normalize(&mut q);
        let hits = top_k(&index, &q, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].1.source, "x");
        assert_eq!(hits[1].1.source, "xy");
    }

    #[test]
    fn mismatched_dimensions_are_skipped() {
        let index = Index { embed_model: "m".into(), entries: vec![entry("a", vec![1.0, 0.0, 0.0])] };
        assert!(top_k(&index, &[1.0, 0.0], 3).is_empty());
    }
}
