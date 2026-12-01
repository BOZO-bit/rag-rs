mod chunk;
mod ollama;
mod search;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

use ollama::Ollama;
use search::{normalize, top_k, Entry, Index};

#[derive(Parser)]
#[command(about = "A small local RAG system built on Ollama")]
struct Cli {
    /// Where the index is stored
    #[arg(long, default_value = "index.json", global = true)]
    index: PathBuf,
    /// Ollama server address
    #[arg(long, default_value = "http://localhost:11434", global = true)]
    host: String,
    /// Embedding model
    #[arg(long, default_value = "nomic-embed-text", global = true)]
    embed_model: String,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Read .txt and .md files in a folder and build the index
    Ingest {
        folder: PathBuf,
        /// Maximum characters per chunk
        #[arg(long, default_value_t = 800)]
        chunk_size: usize,
    },
    /// Ask a question; the answer cites the files it used
    Ask {
        question: String,
        /// Model that writes the answer
        #[arg(long, default_value = "llama3.2:3b")]
        chat_model: String,
        /// Number of chunks to retrieve
        #[arg(long, default_value_t = 4)]
        top_k: usize,
        /// Print exactly what is sent to the model before the answer
        #[arg(long)]
        show_prompt: bool,
        /// Drop chunks whose similarity is below this; if none are left, refuse without calling the model
        #[arg(long, default_value_t = 0.0)]
        min_score: f32,
    },
}

const SYSTEM: &str = "You answer questions using only the numbered excerpts provided. \
Read every excerpt carefully before deciding. \
Answer in one or two plain sentences that state the specific fact asked for (the number, name or steps), \
then put the excerpt number in brackets, for example: \"The office opens at 9 a.m. [2]\". \
Never reply with only an excerpt number. \
Do not use outside knowledge. \
If no excerpt contains the answer, say exactly: \"I could not find that in the documents.\"";

fn main() -> Result<()> {
    let cli = Cli::parse();
    let ollama = Ollama::new(&cli.host);
    match cli.command {
        Command::Ingest { folder, chunk_size } => ingest(&ollama, &cli.embed_model, &cli.index, &folder, chunk_size),
        Command::Ask { question, chat_model, top_k, show_prompt, min_score } => {
            ask(&ollama, &cli.embed_model, &cli.index, &question, &chat_model, top_k, show_prompt, min_score)
        }
    }
}

fn ingest(ollama: &Ollama, embed_model: &str, index_path: &Path, folder: &Path, chunk_size: usize) -> Result<()> {
    let mut pieces: Vec<(String, String)> = Vec::new();
    for entry in walkdir::WalkDir::new(folder).sort_by_file_name().into_iter().filter_map(|e| e.ok()) {
        let path = entry.path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if !entry.file_type().is_file() || !(ext == "txt" || ext == "md") {
            continue;
        }
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let name = path.strip_prefix(folder).unwrap_or(path).display().to_string();
        for c in chunk::chunk_text(&text, chunk_size) {
            pieces.push((name.clone(), c));
        }
    }
    if pieces.is_empty() {
        bail!("no .txt or .md text found in {}", folder.display());
    }

    let mut entries = Vec::with_capacity(pieces.len());
    for batch in pieces.chunks(32) {
        let texts: Vec<String> = batch.iter().map(|(_, t)| t.clone()).collect();
        let vectors = ollama.embed(embed_model, &texts)?;
        for ((source, text), mut vector) in batch.iter().cloned().zip(vectors) {
            normalize(&mut vector);
            entries.push(Entry { source, text, vector });
        }
    }
    let files = pieces.iter().map(|(s, _)| s).collect::<std::collections::BTreeSet<_>>().len();
    let index = Index { embed_model: embed_model.to_string(), entries };
    std::fs::write(index_path, serde_json::to_string(&index)?)?;
    println!("Indexed {} chunks from {} files into {}", index.entries.len(), files, index_path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ask(ollama: &Ollama, embed_model: &str, index_path: &Path, question: &str, chat_model: &str, k: usize, show_prompt: bool, min_score: f32) -> Result<()> {
    let raw = std::fs::read_to_string(index_path)
        .with_context(|| format!("no index at {} (run `ingest <folder>` first)", index_path.display()))?;
    let index: Index = serde_json::from_str(&raw).context("index file is damaged; run ingest again")?;
    if index.embed_model != embed_model {
        bail!("index was built with '{}' but you asked for '{}'; run ingest again", index.embed_model, embed_model);
    }

    let mut q = ollama.embed(embed_model, &[question.to_string()])?.remove(0);
    normalize(&mut q);
    let hits = top_k(&index, &q, k);
    if hits.is_empty() {
        bail!("the index has no usable entries; run ingest again");
    }
    let best = hits[0].0;
    let hits: Vec<_> = hits.into_iter().filter(|(score, _)| *score >= min_score).collect();
    if hits.is_empty() {
        println!("I could not find that in the documents.\n\nSources:\n  none above the minimum score {min_score:.2} (best was {best:.2})");
        return Ok(());
    }

    let context: String = hits
        .iter()
        .enumerate()
        .map(|(i, (_, e))| format!("[{}] (from {})\n{}", i + 1, e.source, e.text))
        .collect::<Vec<_>>()
        .join("\n\n");
    let user = format!("Excerpts:\n\n{context}\n\nQuestion: {question}");
    if show_prompt {
        println!("===== PROMPT SENT TO {chat_model} =====\n--- system (the rules) ---\n{SYSTEM}\n\n--- user (the material) ---\n{user}\n===== END PROMPT =====\n");
    }
    let answer = ollama.chat(chat_model, SYSTEM, &user)?;

    println!("{answer}\n\nSources:");
    for (i, (score, e)) in hits.iter().enumerate() {
        println!("  [{}] {} (similarity {:.2})", i + 1, e.source, score);
    }
    Ok(())
}
