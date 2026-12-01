use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

pub struct Ollama {
    base: String,
}

impl Ollama {
    pub fn new(base: &str) -> Self {
        Self { base: base.trim_end_matches('/').to_string() }
    }

    pub fn embed(&self, model: &str, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let resp: Value = ureq::post(&format!("{}/api/embed", self.base))
            .send_json(json!({ "model": model, "input": inputs }))
            .with_context(|| format!("could not reach Ollama at {} (is it running, and is '{model}' pulled?)", self.base))?
            .into_json()?;
        let arr = resp["embeddings"].as_array().context("Ollama reply had no 'embeddings'")?;
        let vectors: Vec<Vec<f32>> = arr
            .iter()
            .map(|v| v.as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect()).unwrap_or_default())
            .collect();
        if vectors.len() != inputs.len() || vectors.iter().any(|v| v.is_empty()) {
            bail!("Ollama returned {} embeddings for {} inputs", vectors.len(), inputs.len());
        }
        Ok(vectors)
    }

    pub fn chat(&self, model: &str, system: &str, user: &str) -> Result<String> {
        let resp: Value = ureq::post(&format!("{}/api/chat", self.base))
            .timeout(std::time::Duration::from_secs(300))
            .send_json(json!({
                "model": model,
                "stream": false,
                "options": { "temperature": 0.1 },
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user }
                ]
            }))
            .with_context(|| format!("could not reach Ollama at {} (is '{model}' pulled?)", self.base))?
            .into_json()?;
        Ok(resp["message"]["content"].as_str().context("Ollama reply had no message")?.trim().to_string())
    }
}
