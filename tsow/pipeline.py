"""Orchestration: load -> one LLM call (or 3) per source -> Python comparison -> saved JSON files."""
import json
import re
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from .config import RUNS_DIR, SOURCE_PRIORITY, EXTRACTION_PROFILE, FIELD_GUIDE_MODE
from .extractor import SOURCES, extract_source
from .loaders import read_any
from .compare import build_review, initial_values

LOGGER = logging.getLogger("tsow")


def run_extraction(inputs: dict, llm, profile=None, progress=None, save=True, max_workers=1) -> dict:
    """inputs: {source_name: (data, filename)} where data is str or bytes. Missing sources are skipped
    (no wasted LLM call). Returns the full run dict."""
    profile = profile or EXTRACTION_PROFILE
    progress = progress or (lambda m: None)
    texts, results = {}, {}
    jobs = {}
    # Read all source files first; model calls can then run concurrently.
    for name in SOURCE_PRIORITY:
        if name not in inputs or inputs[name] is None:
            continue
        data, filename = inputs[name]
        if data is None or (isinstance(data, str) and not data.strip()):
            continue
        try:
            text = data.strip() if isinstance(data, str) else read_any(data, filename).strip()
        except Exception as exc:
            results[name] = {"source": name, "label": SOURCES[name]["label"], "ok": False, "error": str(exc), "fields": {}, "meta": {}}
            continue
        if not text:
            results[name] = {"source": name, "label": SOURCES[name]["label"], "ok": False,
                             "error": f"No readable text in {filename or name} (scanned PDF? OCR is not included).",
                             "fields": {}, "meta": {}}
            continue
        texts[name] = text
        progress(f"{SOURCES[name]['label']}: loaded {len(text):,} characters")
        jobs[name] = text

    def run_one(name, text):
        """Run and log the extraction for one named source."""
        label = SOURCES[name]["label"]
        LOGGER.info("Starting %s extraction (%s characters)", label, len(text))
        progress(f"{label}: extraction started ({len(text):,} characters)")
        res = extract_source(name, text, "", llm, profile,
                             lambda message: (LOGGER.info("%s | %s", label, message), progress(f"{label}: {message}")))
        LOGGER.info("Finished %s extraction | ok=%s", label, res.get("ok"))
        progress(f"{label}: extraction finished · success={res.get('ok')}")
        return name, res

    workers = max(1, min(int(max_workers), len(jobs))) if jobs else 1
    if workers == 1:
        for name, text in jobs.items():
            try:
                _, results[name] = run_one(name, text)
            except Exception as exc:  # one failing source must not stop the others
                LOGGER.exception("Extraction failed for %s", name)
                results[name] = {"source": name, "label": SOURCES[name]["label"], "ok": False,
                                 "error": f"{type(exc).__name__}: {exc}", "fields": {}, "meta": {}}
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tsow-source") as pool:
            futures = {pool.submit(run_one, name, text): name
                       for name, text in jobs.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    _, results[name] = future.result()
                except Exception as exc:
                    LOGGER.exception("Extraction failed for %s", name)
                    results[name] = {"source": name, "label": name, "ok": False,
                                     "error": f"{type(exc).__name__}: {exc}", "fields": {}, "meta": {}}
    ok = {k: v for k, v in results.items() if v.get("fields")}
    review = build_review(ok)
    run = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "model": llm.model, "profile": profile, "guide_mode": FIELD_GUIDE_MODE, "version": "19.7.3", "max_workers": max_workers,
           "sources": results, "review": review, "initial_values": initial_values(review)}
    if save:
        run["run_dir"] = str(save_run(run, texts))
    return run


def save_run(run: dict, texts: dict):
    """Writes runs/<time>_<company>/{user_prompt,questionnaire,transcript,merged}.json + input texts."""
    company = run["initial_values"].get("company_name", "") or "run"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", company).strip("_")[:40] or "run"
    d = RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
    d.mkdir(parents=True, exist_ok=True)
    for name, res in run["sources"].items():
        (d / f"{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, t in texts.items():
        (d / f"{name}_input.txt").write_text(t, encoding="utf-8")
    merged = {k: {"status": v["status"], "preselect": v["preselect"],
                  "candidates": {s: c["value"] for s, c in v["candidates"].items()},
                  "rule_default": v["rule"]} for k, v in run["review"].items()}
    (d / "merged.json").write_text(json.dumps({"initial_values": run["initial_values"], "fields": merged},
                                              indent=2, ensure_ascii=False), encoding="utf-8")
    return d
