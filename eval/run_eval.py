"""Score rag-rs against eval/questions.json.

Usage (from the repo root, after `rag-rs ingest testdata/ready-gov`):
    python eval/run_eval.py [--min-score 0.0] [--top-k 4] [--exe target/release/rag-rs.exe]

For each question it records:
  retrieved  - an expected source file is among the chunks sent to the model
  correct    - the answer contains every required fact ("a|b" means a or b)
  refused    - for questions with no answer in the documents, the system said so
"""
import argparse, json, pathlib, re, subprocess, sys

REFUSAL = "could not find that in the documents"
ROOT = pathlib.Path(__file__).resolve().parent.parent


def ask(exe, q, top_k, min_score):
    out = subprocess.run(
        [exe, "ask", q, "--top-k", str(top_k), "--min-score", str(min_score)],
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
    )
    if out.returncode != 0:
        sys.exit(f"rag-rs failed on {q!r}:\n{out.stderr}")
    answer, _, sources = out.stdout.partition("\n\nSources:")
    hits = re.findall(r"\[\d+\] (.+?) \(similarity (-?[\d.]+)\)", sources)
    best = re.search(r"best was (-?[\d.]+)", sources)
    top = float(hits[0][1]) if hits else (float(best.group(1)) if best else None)
    return answer.strip(), [h[0] for h in hits], top


def has_all(answer, must):
    a = answer.lower()
    return all(any(alt.lower() in a for alt in group.split("|")) for group in must)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--exe", default=str(ROOT / "target" / "release" / "rag-rs.exe"))
    args = p.parse_args()

    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    rows, ok_ret, ok_ans, n_ans, ok_ref, n_ref = [], 0, 0, 0, 0, 0
    for item in questions:
        answer, files, top = ask(args.exe, item["q"], args.top_k, args.min_score)
        refused = REFUSAL in answer.lower()
        if item.get("refuse"):
            n_ref += 1
            ok_ref += refused
            verdict = "PASS" if refused else "FAIL (answered)"
            ret = "-"
        else:
            n_ans += 1
            want = item["sources"]
            retrieved = "*" in want or any(f in want for f in files)
            correct = has_all(answer, item["must"])
            ok_ret += retrieved
            ok_ans += correct
            ret = "yes" if retrieved else "NO"
            verdict = "PASS" if correct else ("FAIL (refused)" if refused else "FAIL (wrong)")
        top_s = f"{top:.2f}" if top is not None else "  - "
        rows.append((verdict, ret, top_s, item["q"], answer.replace("\n", " ")[:110]))

    for v, r, t, q, a in rows:
        print(f"{v:<16} retrieved={r:<3} top={t}  {q}\n{'':>17}-> {a}")
    print("\n===== SUMMARY =====")
    print(f"settings: top_k={args.top_k} min_score={args.min_score}")
    print(f"answerable questions: right file retrieved {ok_ret}/{n_ans}, correct answer {ok_ans}/{n_ans}")
    print(f"unanswerable questions: correctly refused {ok_ref}/{n_ref}")


if __name__ == "__main__":
    main()
