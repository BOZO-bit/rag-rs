# rag-rs

A small question-answering tool over your own documents, written in Rust. It finds the passages that match a question, has a local AI model answer from those passages only, and lists the files it used. When the documents don't contain the answer, it says so instead of guessing.

Everything runs on your machine through [Ollama](https://ollama.com), so documents never leave it.

```
> rag-rs ask "How far from windows should a generator be used?"
Generators and fuel should always be used outdoors and at least 20 feet away from windows, doors and attached garages. [1]

Sources:
  [1] winter-weather.md (similarity 0.70)
  [2] power-outages.md (similarity 0.63)
  [3] home-fires.md (similarity 0.59)
  [4] power-outages.md (similarity 0.59)
```

## How it works

**Ingest (once):** each `.txt` or `.md` file is split into chunks of up to 800 characters. Each chunk is turned into 768 numbers (an embedding) by `nomic-embed-text`, and the results are saved to `index.json`.

**Ask (every question):** the question is embedded the same way and compared with every chunk using cosine similarity. The 4 closest chunks go to `llama3.2:3b` with rules: answer only from these excerpts, state the fact, cite the excerpt, and refuse if the answer isn't there.

| File | Role |
|---|---|
| `src/chunk.rs` | Splits text into chunks, keeping paragraphs together |
| `src/ollama.rs` | Calls Ollama for embeddings and answers |
| `src/search.rs` | Normalizes vectors and ranks chunks by similarity |
| `src/main.rs` | The `ingest` and `ask` commands, and the model's rules |
| `eval/` | Test questions and the script that scores them |
| `testdata/ready-gov/` | 16 public Ready.gov pages used for the evaluation |
| `docs/` | Two short made-up policies used for the first quick test |

## Run it

Needs a recent stable Rust (tested with 1.100) and Ollama.

```
ollama pull nomic-embed-text
ollama pull llama3.2:3b
cargo build --release
./target/release/rag-rs ingest testdata/ready-gov
./target/release/rag-rs ask "What should I do when an earthquake starts?"
```

Options for `ask`:
- `--show-prompt` prints exactly what the model receives
- `--top-k N` sets how many chunks to send (default 4)
- `--min-score X` drops chunks below a similarity score (default 0, off)
- `--chat-model NAME` uses a different Ollama model to answer

## How well it works

Tested on 16 public emergency-preparedness pages from Ready.gov (113 chunks; see `testdata/ready-gov/SOURCE.md`), with 30 questions in `eval/questions.json`:
- 25 have a single checkable answer in the documents.
- 5 have no answer in the documents, to test that it refuses.

Run `python eval/run_eval.py` to reproduce.

| Measure | Result |
|---|---|
| Right file retrieved | 25 / 25 |
| Correct answer | 22 / 25 (same in two runs) |
| Refused when the answer wasn't in the documents | 5 / 5 |

What the failures showed:
- **Retrieval is not the weak point.** In every failure, the correct fact was in the excerpts sent to the model. The errors came from the small 3B model misreading them: once it gave a nearby fact (freezer instead of refrigerator), and once it refused although the answer was there.
- **Clearer instructions helped.** With the first version of the rules, 18 of 25 answers were correct, and the model sometimes replied with only "[1]". Asking for the fact in a full sentence raised that to 22 of 25.
- **A minimum similarity score didn't help.** Real questions scored 0.61 to 0.86 and unanswerable ones 0.43 to 0.65. The ranges overlap, so a threshold can't separate them. The model's own refusals handled all 5.

### Limits
- The instructions were improved after seeing these test results, so the 22/25 may be slightly optimistic. A fresh set of questions would give a fairer number.
- The test set is small: 30 questions, one topic area.
- It reads only `.txt` and `.md` files.
- The answering model is small and occasionally misreads. A larger model would likely do better, but would be slower.
- The search compares the question with every chunk, which is fine for thousands of chunks but not for millions.

## Credits

Built by Ajay Pratap Singh with Claude Code. The test documents are U.S. government text from Ready.gov (FEMA).
