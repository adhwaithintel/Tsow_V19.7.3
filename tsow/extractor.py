"""Source extraction and prompt construction for user prompt, questionnaire and transcript."""
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from .llm import LLMError
from .loaders import read_any
from . import rules
from .config import FIELD_GUIDE_MODE, METRICS_FOLLOW_SUCCESS_CRITERIA, BU_PYTHON_FALLBACK, SPLIT_NARRATIVE_CALL

def _normalize_evidence_text(text: str) -> str:
    """Normalize typography, punctuation markers and whitespace for quote matching."""
    text = re.sub(r"[‘’]", "'", str(text or ""))
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"[•*_`>|]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def verify_evidence(quote: str, source_text: str) -> str:
    """Classify a model-provided quote as verified, partial, unverified or absent."""
    normalized_quote = _normalize_evidence_text(quote)
    if not normalized_quote:
        return "none"
    normalized_source = _normalize_evidence_text(source_text)
    if normalized_quote in normalized_source:
        return "verified"
    if len(normalized_quote) < 12:
        return "unverified"
    match = SequenceMatcher(
        None, normalized_quote, normalized_source, autojunk=False
    ).find_longest_match(0, len(normalized_quote), 0, len(normalized_source))
    return "partial" if match.size >= 0.8 * len(normalized_quote) else "unverified"



def _source_has_explicit_bu(text: str) -> tuple[bool, str]:
    """True + value only for an explicit Intel BU assignment (see rules.explicit_bu)."""
    value, _ = rules.explicit_bu(text)
    return bool(value), value


def _source_guard(key: str, value, source_text: str, source_name: str = None) -> tuple:
    """Reject unsupported values using THIS source's text only. Returns (value, actions)."""
    actions = []
    if key == "bu":
        explicit, note = rules.explicit_bu(source_text)
        normalized = rules._clean_bu(value)
        if explicit:
            acts = [note]
            if normalized and normalized != explicit:
                acts.append(f"Model returned {normalized}; replaced by the explicit assignment {explicit}")
            return explicit, acts
        if note:  # conflicting explicit assignments in this source: leave BU empty for human review
            return "", [note + "; BU left empty for human review"]
        if not normalized:
            if BU_PYTHON_FALLBACK and source_name == "questionnaire":
                fb, fb_note = rules.infer_bu_from_deployment(source_text)
                if fb:
                    return fb, [fb_note + " (model returned no BU)"]
            return "", actions + ["No supported BU classification returned by LLM"]
        return normalized, actions + ["Deployment-based BU classification by LLM (no explicit Intel BU assignment in this source)"]
    if key == "product_name" and value:
        ok, why = rules.product_name_supported(value, source_text)
        if not ok:
            return "", [f"Rejected product name: {why}"]
    if key in ("intel_contact", "isv_contact") and value:
        value, acts = rules.guard_contacts(value, source_text, intel=(key == "intel_contact"))
        actions.extend(acts)
    if key == "model_optimizations" and value:
        tokens = [re.sub(r"\s+", "", t).upper() for t in rules.PRECISION.findall(value)]
        kept = [t for t in dict.fromkeys(tokens) if rules.precision_in_source(t, source_text)]
        guarded = ", ".join(kept)
        if guarded != value:
            actions.append("Removed precision formats not explicitly present in this source")
        value = guarded
    if key == "intel_software_stack" and value:
        guarded = ", ".join(rules.software_items(value, source_text))
        if guarded != value:
            actions.append("Kept only Intel software products named in this source")
        value = guarded
    if key == "ai_workload" and value:
        value, acts = rules.guard_workload(value, source_text)
        actions.extend(acts)
    if key == "dependencies" and value:
        items = value if isinstance(value, list) else [x for x in str(value).split("\n") if x.strip()]
        value, acts = rules.guard_dependencies(items, source_text)
        actions.extend(acts)
    return value, actions


INSTRUCTIONS = json.loads((Path(__file__).parent / "assets" / "instructions.txt").read_text(encoding="utf-8"))
SECTIONS = INSTRUCTIONS["sections"]
FIELD_INFORMATION = INSTRUCTIONS["fields"]          # full 17-field reference (labels, owners, order)
BY_KEY = {f["key"]: f for f in FIELD_INFORMATION}
FIELD_ORDER = [f["key"] for f in FIELD_INFORMATION]
LLM_FIELDS = [f["key"] for f in FIELD_INFORMATION if f["owner"] == "llm"]
ARRAY_FIELDS = {"intel_contact", "isv_contact", "ai_workload", "intel_software_stack", "models", "model_optimizations", "intel_target_hardware", "performance_metrics", "success_criteria", "dependencies"}
SOURCES = INSTRUCTIONS["source_instructions"]
ASSETS_DIR = Path(__file__).parent / "assets"


def _folder(profile) -> str:
    return "7B_14B" if str(profile).lower() in {"7b", "14b", "7b/14b", "7b_14b", "full"} else "4B"


_PROFILE_CACHE = {}


def profile_doc(profile):
    """Model-size-specific field guide (assets/<profile>/field_instructions.json), or None if absent."""
    folder = _folder(profile)
    if folder not in _PROFILE_CACHE:
        path = ASSETS_DIR / folder / "field_instructions.json"
        _PROFILE_CACHE[folder] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return _PROFILE_CACHE[folder]


def source_notes(source_name, profile) -> str:
    doc = profile_doc(profile)
    if FIELD_GUIDE_MODE != "full" and doc:
        note = doc.get("source_instructions", {}).get(source_name, {}).get("notes")
        if note:
            return note
    return SOURCES[source_name]["notes"]


def system_prompt(profile="4B"):
    """Load the model-size-specific system prompt."""
    path = ASSETS_DIR / _folder(profile) / "system_prompt.txt"
    if not path.exists():
        path = ASSETS_DIR / "system_prompt.txt"
    return path.read_text(encoding="utf-8").strip()


def _render(fields_by_key, keys, use_aliases, examples=False):
    out = []
    for key in keys:
        f = fields_by_key[key]
        lines = [f'"{key}" ({f["label"]}): {f["definition"]}']
        lines.extend(f"  - {rule}" for rule in f["rules"])
        lines.append(f'  Format: {f["format"]}')
        if f.get("avoid"):
            lines.append("  Leave out: " + "; ".join(f["avoid"]))
        if use_aliases and f.get("aliases"):
            lines.append("  Form labels that mean this field: " + ", ".join(f["aliases"]))
        if examples and f.get("example"):
            lines.append("  Example (fictional, format only; never copy it): " + str(f["example"]))
        out.append("\n".join(lines))
    return "\n\n".join(out)


def render_field_guide(keys, profile="4B", use_aliases=False, mode=None):
    """Render the field guide once. mode: profile (default) | full | both.

    profile = the compact model-size guide only (recommended); full = the long reference file; both = full + profile
    (about 3x the tokens: only use with a large context window).
    """
    mode = mode or FIELD_GUIDE_MODE
    doc = profile_doc(profile)
    prof = {f["key"]: f for f in doc["fields"]} if doc else None
    if mode == "full" or not prof:
        return _render(BY_KEY, keys, use_aliases)
    if mode == "both":
        return _render(BY_KEY, keys, use_aliases) + "\n\nMODEL-SIZE FIELD INSTRUCTIONS (these win if they differ)\n" + _render(prof, keys, use_aliases, examples=True)
    return _render(prof, keys, use_aliases, examples=True)


def json_schema(keys):
    """Build the JSON response schema for the requested field keys."""
    props = {}
    for key in keys:
        value_type = {"type": "array", "items": {"type": "string"}} if key in ARRAY_FIELDS else {"type": "string"}
        props[key] = {"type": "object", "properties": {"value": value_type, "evidence": {"type": "string"}},
                      "required": ["value", "evidence"], "additionalProperties": False}
    return {"type": "object", "properties": props, "required": list(keys), "additionalProperties": False}


def build_messages(source_label, source_notes_text, document, keys=None, profile="4B", use_aliases=True):
    """Build the system and user messages for one source-specific extraction request."""
    keys = list(keys or LLM_FIELDS)
    user = (
        f"SOURCE TYPE: {source_label}\n{source_notes_text.strip()}\n\n"
        + ("This request has ONE field. Give it your full attention and write it completely.\n" if len(keys) == 1
           else "Extract every requested field in this one request. Do not skip a field because another is easier.\n") +
        "GROUNDING RULES (highest priority):\n"
        "- Use only the DOCUMENT below. The field guide explains categories and format; it is NOT source material.\n"
        "- Never copy a company, product, person, hardware, model, metric, target or any other fact from the guide.\n"
        "- If the DOCUMENT does not support a field, return an empty string or empty array. Do not use industry knowledge, assumptions or typical values.\n"
        "- CRM Contact is not requested; Python scans for it.\n"
        "- If you cannot copy an exact quote, leave evidence empty; never invent a quote.\n\n"
        f"FIELD GUIDE\n{render_field_guide(keys, profile=profile, use_aliases=use_aliases)}\n\n"
        f"DOCUMENT START\n{document.strip()}\nDOCUMENT END\n\n"
        "FINAL CHECK: every non-empty value must be supported by the text between DOCUMENT START and DOCUMENT END. "
        "If its only support is the field guide, return an empty value. "
        f"Return exactly these keys, in this order: {', '.join(keys)}. "
        'Each key holds {"value": <string or array as specified>, "evidence": "exact supporting quote or empty string"}. JSON only.'
    )
    return [{"role": "system", "content": system_prompt(profile)}, {"role": "user", "content": user}]


def extract_source(source_name, data, filename, llm, profile="4B", progress=None):
    """Extract all requested fields from ONE source, clean each value, verify evidence, then scan CRM in Python."""
    spec = SOURCES[source_name]
    text = data.strip() if isinstance(data, str) else read_any(data, filename).strip()
    if not text:
        raise ValueError(f"No readable text in {filename or source_name} (scanned PDF? OCR is not included).")
    result = {"source": source_name, "label": spec["label"], "ok": False, "error": None,
              "fields": {k: {"value": "", "evidence": "", "evidence_status": "none", "python_processing": {"raw_llm_value": "", "cleaned_value": "", "actions": []}} for k in FIELD_ORDER},
              "meta": {"calls": [], "chars": len(text), "warnings": [], "profile": _folder(profile), "guide_mode": FIELD_GUIDE_MODE}}
    groups = [LLM_FIELDS]
    if SPLIT_NARRATIVE_CALL and "value_proposition" in LLM_FIELDS:   # long narrative field gets its own call
        groups = [[k for k in LLM_FIELDS if k != "value_proposition"], ["value_proposition"]]
    errors = []
    notes = source_notes(source_name, profile)
    for gi, keys in enumerate(groups, 1):
        messages = build_messages(spec["label"], notes, text, keys, profile, spec["use_aliases"])
        estimate = sum(len(m["content"]) for m in messages) / 3.3 + llm.max_tokens
        result["meta"]["estimated_tokens"] = int(estimate)
        if estimate > llm.num_ctx:
            result["meta"]["warnings"].append(f"Call {gi}: estimated {int(estimate)} tokens > context {llm.num_ctx}. Raise the model context length or shorten the source.")
        if progress:
            progress(f"{spec['label']}: call {gi}/{len(groups)} ...")
        try:
            parsed, meta = llm.chat_json(messages, json_schema(keys))
            result["meta"]["calls"].append({"fields": keys, **meta})
        except LLMError as exc:
            errors.append(f"call {gi}: {exc}")
            result["meta"]["calls"].append({"fields": keys, "error": str(exc)})
            continue
        for key in keys:
            item = parsed.get(key, {})
            item = item if isinstance(item, dict) else {"value": str(item), "evidence": ""}
            raw_value = item.get("value", "")
            raw_display = "\n".join(str(x) for x in raw_value) if isinstance(raw_value, (list, tuple)) else str(raw_value or "")
            value = rules.clean_value(key, raw_value)
            value, guard_actions = _source_guard(key, value, text, source_name)
            if isinstance(value, list):
                value = "\n".join(f"- {x}" for x in value) if len(value) > 1 else (value[0] if value else "")
            actions = list(guard_actions)
            if raw_display.strip() != value.strip() and not actions:
                actions.append("Applied field cleaner / normalization")
            if key == "value_proposition" and value and len(value) < 200:
                actions.append(f"Value proposition is short ({len(value)} characters); expected a 3-5 sentence paragraph when the source supports it")
                result["meta"]["warnings"].append(f"value_proposition is short ({len(value)} characters).")
            quote = str(item.get("evidence", "") or "")
            status = verify_evidence(quote, text)
            if not value:
                quote, status = "", "none"
            if value and status != "verified":
                result["meta"]["warnings"].append(f"{key}: extracted value retained; evidence status is {status}.")
            if quote and status != "verified":
                actions.append(f"Evidence quote check: {status}; value retained for human review")
            result["fields"][key] = {"value": value, "evidence": quote, "evidence_status": status,
                "python_processing": {"raw_llm_value": raw_display, "cleaned_value": value, "actions": actions or ["No value change by Python cleaner"]},
                **({"bu_basis": "explicit" if _source_has_explicit_bu(text)[0] else "deployment_inferred"} if key == "bu" and value else {})}
    # Performance Metrics = the metric NAMES that appear in this source's Success Criteria (targets stay in Success Criteria).
    if METRICS_FOLLOW_SUCCESS_CRITERIA:
        pm = result["fields"]["performance_metrics"]
        before = pm["value"]
        new_value, acts = rules.align_metrics(result["fields"]["success_criteria"]["value"], before)
        if new_value != before or acts:
            if not new_value or not before:
                pm["evidence"], pm["evidence_status"] = "", "none"   # derived by Python: no model quote
            pm["value"] = new_value
            pm["python_processing"]["cleaned_value"] = new_value
            pm["python_processing"]["actions"] = [a for a in pm["python_processing"]["actions"] if not a.startswith("No value change")] + acts + ["Aligned with this source's Success Criteria (metric names only)"]
    crm = rules.scan_crm(text, allow_bare=(source_name == "user_prompt"))
    result["fields"]["crm_contact"] = {
        "value": crm, "evidence": crm, "evidence_status": "verified" if crm else "none",
        "python_processing": {"raw_llm_value": "", "cleaned_value": crm,
                              "actions": ["Found by Python scan (LLM not used)" if crm else "No Salesforce ID/URL found by Python scan"]}}
    result["ok"] = not errors
    result["error"] = "; ".join(errors) or None
    return result
