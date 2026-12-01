# rag-rs

A small question-answering tool over your own documents, written in Rust. It finds the passages that match a question, has a local AI model answer from those passages only, and lists the files it used. When the documents don't contain the answer, it says so instead of guessing.

Everything runs on your machine through [Ollama](https://ollama.com), so documents never leave it.

```
> rag-rs ask "How far from windows should a generator be used?"
Generators and fuel should always be used outdoors and at least 20 feet away from windows, doors and attached garages. [1]

Sources:
  [1] power-outages.md (similarity 0.69)
  [2] winter-weather.md (similarity 0.65)
  [3] home-fires.md (similarity 0.59)
  [4] winter-weather.md (similarity 0.59)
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
| `testdata/ready-gov/` | 16 public Ready.gov pages used for the evaluation (source and reuse terms in `testdata/READY-GOV-SOURCE.md`) |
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

Tested on 16 public emergency-preparedness pages from Ready.gov (124 chunks; see `testdata/READY-GOV-SOURCE.md`), with 30 questions in `eval/questions.json`:
- 25 have a single checkable answer in the documents.
- 5 have no answer in the documents, to test that it refuses.

Run `python eval/run_eval.py` to reproduce.

Results over two runs:

| Measure | Run 1 | Run 2 |
|---|---|---|
| Right file retrieved | 25 / 25 | 25 / 25 |
| Correct answer | 23 / 25 | 23 / 25 |
| Refused when the answer wasn't in the documents | 5 / 5 | 4 / 5 |

How it got here:

| Version | Correct answers |
|---|---|
| First rules for the model | 18 / 25 |
| Clearer rules (state the fact in a sentence, never reply with only "[1]") | 22 / 25 |
| Clearer rules + line-ending fix (below): two gained, one lost | 23 / 25 |

What the results show:
- **Retrieval is not the weak point.** The right file was found every time. In earlier failures, `--show-prompt` confirmed the correct fact was in the excerpts sent to the model; the small 3B model misread them.
- **The two remaining misses are incomplete, not invented.** For the landslide question it quoted "trees cracking or boulders knocking together" from the right page, not the "rumbling" sound asked about. For the pet question it said "ensure all animals have some form of identification" without mentioning the microchip.
- **The one refusal miss was a refusal in other words.** In run 2, asked what flood insurance costs, it said "The cost of flood insurance per year is not specified in the provided excerpts." It invented no price, but the grader requires the exact refusal sentence, so it counts as a miss.
- **A minimum similarity score didn't help.** The top chunk scored 0.61 to 0.86 for answerable questions and 0.44 to 0.65 for unanswerable ones. The ranges overlap, so a threshold can't separate them.

**Bug fixed:** the first version split paragraphs on `\n\n` only, so files with Windows line endings (`\r\n`) were never split into paragraphs: each page was cut every 800 characters, often mid-sentence. Line endings are now normalized first, with a test. On the same 16 pages this changed 113 mid-sentence chunks into 124 paragraph-based ones. The effect on answers was mixed: two wrong answers became right (refrigerator vs freezer, tsunami shelter height), one right answer became wrong (landslide sound), and refusals dropped from 5/5 to 4/5 on one of the two runs. A net gain of one answer is within normal run-to-run variation, so the fix is best described as a correctness fix, not an accuracy improvement.

### Limits
- The instructions were improved after seeing results on this same question set, so 23/25 may be slightly optimistic. A fresh set of questions would give a fairer number.
- "Right file retrieved" checks the file, not the exact passage.
- The test set is small: 30 questions, one topic area.
- It reads only `.txt` and `.md` files.
- The answering model is small and occasionally misreads. A larger model would likely do better, but would be slower.
- The search compares the question with every chunk, which is fine for thousands of chunks but not for millions.

## Credits

Built by Ajay Pratap Singh with Claude Code. The test documents are U.S. government text from Ready.gov (FEMA).
