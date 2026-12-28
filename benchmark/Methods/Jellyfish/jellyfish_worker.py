"""Detect and impute suspect feature values with Jellyfish and reference statistics."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MISSING = {"", "nan", "none", "<null>", "na", "n/a", "?", "-"}
MAX_VALUE_CHARS = 200          # bound the serialized record length
OPEN_DOMAIN_UNIQUE = 500       # Upper bound on vocabulary size for closed-domain columns.


def to_float(value):
    """Convert a value to a float or return NaN if conversion fails."""
    try:
        return float(str(value))
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def is_missing(value: str) -> bool:
    return value.strip().lower() in MISSING


def reference_stats(dirty_cols, reference: pd.DataFrame):
    """Compute column statistics from the reference frame."""
    stats = {}
    for c in dirty_cols:
        if c not in reference.columns:
            continue
        vals = reference[c].astype(str)
        numeric = vals.map(to_float)
        mode = str(vals.mode().iloc[0]) if len(vals) else ""
        if numeric.notna().mean() > 0.9 and vals.nunique() > 10:
            stats[c] = {"kind": "num", "min": float(numeric.min()), "max": float(numeric.max()),
                        "mode": mode}
        else:
            domain = set(vals.unique()) - {m for m in vals.unique() if is_missing(m)}
            open_domain = len(domain) > OPEN_DOMAIN_UNIQUE or len(domain) > 0.5 * max(len(vals), 1)
            stats[c] = {"kind": "cat", "domain": domain, "open": open_domain, "mode": mode}
    return stats


def reference_fd_maps(dirty_cols, reference: pd.DataFrame, fds):
    """Map each determinant to its most frequent dependent value in the reference frame."""
    fd_maps = {}
    for a, b in fds:
        if a in reference.columns and b in reference.columns and a in dirty_cols and b in dirty_cols:
            grp = reference.groupby(reference[a].astype(str))[b].agg(
                lambda s: str(s.astype(str).mode().iloc[0]))
            fd_maps[(a, b)] = grp.to_dict()
    return fd_maps


def serialize_record(row: dict, mask_col: str | None = None) -> str:
    parts = []
    for c, v in row.items():
        s = "nan" if (mask_col == c or is_missing(str(v))) else str(v)[:MAX_VALUE_CHARS]
        parts.append(f'{c}: "{s}"')
    return "[" + ", ".join(parts) + "]"


def column_knowledge(col: str, stats: dict, fd_maps, row: dict) -> str:
    """Format reference statistics for the prompt."""
    notes = []
    st = stats.get(col)
    if st is not None:
        if st["kind"] == "num":
            notes.append(f'Values of "{col}" typically range from {st["min"]:g} to {st["max"]:g}.')
        elif not st["open"]:
            sample = sorted(st["domain"])[:20]
            notes.append(f'"{col}" usually takes values such as: {", ".join(sample)}.')
    for (a, b), mapping in fd_maps.items():
        if b == col:
            examples = ", ".join(f'"{k}" -> "{v}"' for k, v in list(mapping.items())[:3])
            notes.append(f'The value of "{b}" is determined by "{a}" (e.g., {examples}).')
    return " ".join(notes)


GENERAL_ED_KNOWLEDGE = ("Errors can include, but are not limited to, spelling errors, "
                        "inconsistencies, missing values, or values that do not make sense "
                        "for that attribute.")


def ed_prompt(row: dict, col: str, stats, fd_maps) -> str:
    knowledge = " ".join(x for x in [GENERAL_ED_KNOWLEDGE,
                                     column_knowledge(col, stats, fd_maps, row)] if x)
    return (f"### Instruction:\nYou are an AI assistant that follows instruction extremely well. "
            f"{knowledge}\n"
            f"Record {serialize_record(row)}\n"
            f'Attribute for Verification: [{col}: "{row[col]}"]\n'
            f'Question: Is there an error in the value of the "{col}" attribute?\n'
            f"Choose your answer from: [Yes, No]\n### Response:")


def di_prompt(row: dict, col: str, stats, fd_maps) -> str:
    knowledge = column_knowledge(col, stats, fd_maps, row)
    prefix = f"You are an AI assistant that follows instruction extremely well. {knowledge}\n" \
        if knowledge else ""
    return (f"### Instruction:\n{prefix}"
            f"Record: {serialize_record(row, mask_col=col)}\n"
            f"Based on the provided record, what would you infer is the value for "
            f'the missing attribute "{col}"?\n'
            f"Answer the value of the {col} attribute.\n### Response:")


def prescreen(dirty: pd.DataFrame, cols, stats, fd_maps, label_col):
    """Order suspects as missing values, dependency, domain and range violations."""
    suspects = []   # (priority, row, col, kind)
    values = dirty.to_numpy(dtype=object)
    col_index = {c: j for j, c in enumerate(dirty.columns)}
    for i in range(values.shape[0]):
        row = {c: str(values[i, j]) for c, j in col_index.items()}
        for c in cols:
            if c == label_col:
                continue
            s = row[c]
            st = stats.get(c)
            if st is None:
                continue
            if is_missing(s):
                suspects.append((0, i, c, "missing"))
                continue
            violated = False
            for (a, b), mapping in fd_maps.items():
                if b == c and row[a] in mapping and mapping[row[a]] != s:
                    violated = True
                    break
            if violated:
                suspects.append((1, i, c, "fd"))
                continue
            if st["kind"] == "cat":
                if not st["open"] and s not in st["domain"]:
                    suspects.append((2, i, c, "ood"))
            else:
                fv = to_float(s)
                if not np.isfinite(fv) or fv < st["min"] or fv > st["max"]:
                    suspects.append((3, i, c, "range"))
    suspects.sort(key=lambda t: (t[0], t[1]))
    return suspects


def generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size):
    outputs = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=1800).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                       skip_special_tokens=True)
        outputs.extend(t.strip() for t in texts)
    return outputs


def generate_deduped(model, tokenizer, prompts, max_new_tokens, batch_size):
    """Evaluate each distinct prompt once and restore the original order."""
    unique = list(dict.fromkeys(prompts))
    answers = generate_batch(model, tokenizer, unique, max_new_tokens, batch_size)
    lookup = dict(zip(unique, answers))
    return [lookup[p] for p in prompts], len(unique)


def parse_ed(text: str) -> bool:
    return bool(re.match(r"\s*yes", text, re.IGNORECASE))


def parse_di(text: str) -> str:
    line = text.splitlines()[0].strip() if text.strip() else ""
    return line.strip().strip('"').strip()


def validate_di(value: str, col: str, row: dict, stats, fd_maps):
    """Check the proposed value against the reference domain and apply a fallback if needed."""
    def fallback():
        for (a, b), mapping in fd_maps.items():
            if b == col and row[a] in mapping:
                return mapping[row[a]]
        st = stats.get(col)
        return st["mode"] if st is not None else value

    if not value or is_missing(value):
        return fallback()
    st = stats.get(col)
    if st is None:
        return value
    if st["kind"] == "num":
        fv = to_float(value)
        if not np.isfinite(fv):
            return fallback()
        fv = min(max(fv, st["min"]), st["max"])
        return f"{fv:g}"
    if not st["open"] and value not in st["domain"]:
        match = [d for d in st["domain"] if d.lower() == value.lower()]
        return match[0] if match else fallback()
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Jellyfish error detection and imputation.")
    parser.add_argument("--work", required=True)
    parser.add_argument("--model", default="NECOUDBFM/Jellyfish-7B")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-ed", type=int, default=1200,
                        help="cap on LLM-verified cells per table; overflow is repaired "
                             "heuristically from the reference frame")
    args = parser.parse_args()

    work = Path(args.work)
    dirty = pd.read_csv(work / "dirty.csv", dtype=str, keep_default_na=False)
    reference = pd.read_csv(work / "reference.csv", dtype=str, keep_default_na=False)
    fds = [tuple(p) for p in json.loads((work / "fds.json").read_text())] \
        if (work / "fds.json").exists() else []
    meta = json.loads((work / "meta.json").read_text())
    label_col = meta.get("label_column")

    stats = reference_stats(list(dirty.columns), reference)
    fd_maps = reference_fd_maps(list(dirty.columns), reference, fds)
    suspects = prescreen(dirty, list(dirty.columns), stats, fd_maps, label_col)

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    load_seconds = time.perf_counter() - started

    flagged = np.zeros(dirty.shape, dtype=bool)
    repaired = dirty.to_numpy(dtype=object)
    col_index = {c: j for j, c in enumerate(dirty.columns)}
    rows_cache = {i: {c: str(repaired[i, j]) for c, j in col_index.items()}
                  for i in {s[1] for s in suspects}}

    # Send missing cells directly to imputation.
    llm_suspects, overflow = suspects[:args.max_ed], suspects[args.max_ed:]
    ed_cells = [(i, c) for _, i, c, kind in llm_suspects if kind != "missing"]
    di_cells = [(i, c) for _, i, c, kind in llm_suspects if kind == "missing"]

    started = time.perf_counter()
    ed_prompts = [ed_prompt(rows_cache[i], c, stats, fd_maps) for i, c in ed_cells]
    ed_out, n_ed_unique = generate_deduped(model, tokenizer, ed_prompts, max_new_tokens=4,
                                           batch_size=args.batch_size)
    ed_seconds = time.perf_counter() - started
    n_yes = 0
    for (i, c), text in zip(ed_cells, ed_out):
        if parse_ed(text):
            n_yes += 1
            di_cells.append((i, c))
            flagged[i, col_index[c]] = True
    for i, c in di_cells:
        flagged[i, col_index[c]] = True

    started = time.perf_counter()
    di_prompts = [di_prompt(rows_cache[i], c, stats, fd_maps) for i, c in di_cells]
    di_out, n_di_unique = generate_deduped(model, tokenizer, di_prompts, max_new_tokens=24,
                                           batch_size=args.batch_size)
    di_seconds = time.perf_counter() - started
    for (i, c), text in zip(di_cells, di_out):
        repaired[i, col_index[c]] = validate_di(parse_di(text), c, rows_cache[i], stats, fd_maps)

    # Use reference statistics for cells beyond the query budget.
    for _, i, c, kind in overflow:
        flagged[i, col_index[c]] = True
        repaired[i, col_index[c]] = validate_di("", c, rows_cache[i], stats, fd_maps)

    if label_col in col_index:    # Restore the input labels.
        flagged[:, col_index[label_col]] = False
        repaired[:, col_index[label_col]] = dirty.to_numpy(dtype=object)[:, col_index[label_col]]

    pd.DataFrame(repaired, columns=dirty.columns).to_csv(work / "repaired.csv", index=False)
    np.save(work / "flagged.npy", flagged)
    (work / "report.json").write_text(json.dumps({
        "n_rows": int(dirty.shape[0]), "n_suspicious": len(suspects),
        "n_ed_queries": len(ed_cells), "n_ed_unique_prompts": n_ed_unique, "n_ed_yes": n_yes,
        "n_di_queries": len(di_cells), "n_di_unique_prompts": n_di_unique,
        "n_overflow_heuristic": len(overflow),
        "n_flagged_cells": int(flagged.sum()),
        "load_seconds": round(load_seconds, 2), "ed_seconds": round(ed_seconds, 2),
        "di_seconds": round(di_seconds, 2), "model": args.model,
        "supervision": "reference-frame statistics and Jellyfish predictions"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
