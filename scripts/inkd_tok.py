#!/usr/bin/env python3
"""Tokenizer + Logit KL Verification Helper for inkd (Inkling-2-Small)."""
import argparse
import json
import os
import sys


def load_tokenizer(model_dir: str):
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_path):
        raise FileNotFoundError(
            f"tokenizer.json not found in {model_dir!r}. "
            "Pass --model /path/to/Inkling-2-Small-EXL3-2.55bpw or set INKD_MODEL_DIR."
        )
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        return ("tokenizers", tok)
    except Exception:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        return ("transformers", tok)


def format_chat(model_dir: str, prompt: str, system: str = "") -> str:
    jinja_path = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(jinja_path):
        try:
            import re, jinja2
            with open(jinja_path, "r", encoding="utf-8") as f:
                src = f.read()
            # Strip HF-specific {% generation %} / {% endgeneration %} tags for standard jinja2
            src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
            tmpl = jinja2.Template(src)
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": prompt})
            return tmpl.render(messages=msgs, add_generation_prompt=True)
        except Exception as e:
            sys.stderr.write(f"[inkd_tok] chat_template render fallback ({e})\n")
    return prompt


def encode_text(model_dir: str, text: str, use_chat: bool = True, system: str = ""):
    if use_chat:
        text = format_chat(model_dir, text, system=system)
    kind, tok = load_tokenizer(model_dir)
    if kind == "tokenizers":
        enc = tok.encode(text, add_special_tokens=False)
        return enc.ids, text
    else:
        ids = tok.encode(text, add_special_tokens=False)
        return ids, text


def decode_ids(model_dir: str, ids):
    kind, tok = load_tokenizer(model_dir)
    if kind == "tokenizers":
        return tok.decode(ids, skip_special_tokens=False)
    else:
        return tok.decode(ids, skip_special_tokens=False)


def compare_logits(ref_path: str, test_path: str):
    import numpy as np
    ref = np.fromfile(ref_path, dtype=np.float32)
    tst = np.fromfile(test_path, dtype=np.float32)
    assert ref.shape == tst.shape, f"Shape mismatch: {ref.shape} vs {tst.shape}"
    assert np.all(np.isfinite(ref)), "Non-finite values in ref logits!"
    assert np.all(np.isfinite(tst)), "Non-finite values in test logits!"

    def log_softmax(x):
        m = np.max(x)
        y = x - m
        return y - np.log(np.sum(np.exp(y)))

    lpr = log_softmax(ref.astype(np.float64))
    lpt = log_softmax(tst.astype(np.float64))
    pr = np.exp(lpr)
    kl = float(np.sum(pr * (lpr - lpt)))
    diff = np.abs(ref - tst)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    top1_r = int(np.argmax(ref))
    top1_t = int(np.argmax(tst))
    top5_r = np.argsort(ref)[-5:][::-1].tolist()
    top5_t = np.argsort(tst)[-5:][::-1].tolist()
    cos = float(np.dot(ref.astype(np.float64), tst.astype(np.float64)) /
                (np.linalg.norm(ref.astype(np.float64)) * np.linalg.norm(tst.astype(np.float64)) + 1e-12))

    res = {
        "n_vocab": int(ref.size),
        "kl_ref_to_test": kl,
        "max_abs_logit_diff": max_abs,
        "mean_abs_logit_diff": mean_abs,
        "cosine_sim": cos,
        "top1_match": top1_r == top1_t,
        "top1_ref": top1_r,
        "top1_test": top1_t,
        "top5_ref": top5_r,
        "top5_test": top5_t,
    }
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default=os.environ.get("INKD_MODEL_DIR", "./models/Inkling-2-Small-EXL3-2.55bpw"),
        help="Path to Inkling-2-Small EXL3 checkpoint directory (default: $INKD_MODEL_DIR)",
    )
    ap.add_argument("--encode", type=str, default=None)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--decode", type=str, default=None, help="Comma-separated IDs or 'GENERATED_IDS:...'")
    ap.add_argument("--kl", nargs=2, metavar=("REF_BIN", "TEST_BIN"))
    args = ap.parse_args()

    if args.kl:
        compare_logits(args.kl[0], args.kl[1])
        return
    if args.encode is not None:
        ids, rendered = encode_text(args.model, args.encode, use_chat=not args.raw)
        sys.stderr.write(f"[inkd_tok] encoded {len(ids)} tokens\n")
        print(",".join(str(x) for x in ids))
        return
    if args.decode is not None:
        s = args.decode.strip()
        if s.startswith("GENERATED_IDS:"):
            s = s[len("GENERATED_IDS:"):]
        ids = [int(x) for x in s.split(",") if x.strip()]
        print(decode_ids(args.model, ids))
        return


if __name__ == "__main__":
    main()
