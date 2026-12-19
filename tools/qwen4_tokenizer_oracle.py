#!/usr/bin/env python3
"""Compare the Mini-Strata Qwen4 tokenizer with llama-tokenize (vocab only)."""
import argparse
import json
from pathlib import Path
import subprocess
from strata_tokenizer import BYTE_TO_UNICODE, Tokenizer


def synthetic():
    # A vocabulary hit without any path of merges, then a miss with a merge.
    tokens = list(BYTE_TO_UNICODE.values()) + ["abc", "ab", "a" * 80]
    merges = ["a b"]
    q4 = Tokenizer(tokens, merges, pre="qwen4")
    q35 = Tokenizer(tokens, merges, pre="qwen35")
    assert q4.encode("abc") == [q4.ids["abc"]]
    assert q35.encode("abc") == [q35.ids["ab"], q35.ids["c"]]
    for tk in (q4, q35):
        assert tk.encode("abd") == [tk.ids["ab"], tk.ids["d"]]
        assert tk.decode(tk.encode("café 日本語")) == "café 日本語"
    assert q4.encode("a" * 80) == [q4.ids["a" * 80]]
    assert len(q35.encode("a" * 80)) == 80
    print("SYNTHETIC QWEN4 TOKENIZER: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--llama-tokenize", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    synthetic()
    if a.model is None and a.llama_tokenize is None:
        return 0
    if a.model is None or a.llama_tokenize is None:
        parser.error("--model and --llama-tokenize are required together")
    tk = Tokenizer.from_gguf(a.model)
    if tk.pre != "qwen4":
        parser.error("this oracle is for a tokenizer with GGUF pre=qwen4")
    samples = [
        "Hello world\n", "café, nai\u0308ve, français !",
        "日本語で書いてください。こんにちは！", "你好，世界。👋",
        "def f(x):\n\treturn x**2  # comment\n",
        "const x = {a: 12345, b: 'hello'};\n",
        "  leading\tspaces \n\n trailing  ",
        r"literal \n and \t and C:\path\file",
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
        "<think>test</think>\n<tool_call>{}</tool_call>",
        "a" * 128 + "日本" * 40,
    ]
    report = []
    for i, sample in enumerate(samples):
        for special in (False, True):
            command = [str(a.llama_tokenize.resolve()), "-m", str(a.model.resolve()),
                       "--stdin", "--ids", "--no-bos", "--no-escape"]
            # llama-tokenize b12974 parses special tokens by default.
            # --parse-special is reserved for llama-imatrix in this revision.
            if not special:
                command.append("--no-parse-special")
            result = subprocess.run(command, input=sample, text=True,
                                    capture_output=True, timeout=180)
            if result.returncode:
                raise RuntimeError(
                    f"llama-tokenize failed: case={i}, special={special}, "
                    f"exit={result.returncode}\n{result.stderr.strip()}\n"
                    f"stdout: {result.stdout.strip()}"
                )
            want = json.loads(result.stdout.strip())
            if not isinstance(want, list) or not all(type(t) is int for t in want):
                raise ValueError("unexpected llama-tokenize stdout: " + result.stdout)
            got = tk.encode(sample, parse_special=special)
            ok = got == want
            report.append({"case": i, "text": sample, "parse_special": special,
                           "expected": want, "actual": got, "match": ok})
            print(f"case {i:02d} special={special}: {'PASS' if ok else 'FAIL'} "
                  f"({len(got)}/{len(want)} tokens)", flush=True)
    count = sum(x["match"] for x in report)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"TOKENIZER PARITY: {count}/{len(report)}")
    return 0 if count == len(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
