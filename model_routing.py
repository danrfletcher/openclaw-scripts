#!/usr/bin/env python3
"""
OpenClaw Routing Evolution Engine
Builds top-5 ranked model chains for each routing/model class using:
- OpenRouter model catalog
- Artificial Analysis benchmark matrix

Outputs:
- legacy FINAL_MODEL_LIST for background_free_iq
- per-class MODEL_CLASS_CHAIN lines
- final compact JSON blob for one-shot OpenClaw route updates
"""

import json
import math
import os
import re
import urllib.request
from datetime import datetime, timezone

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
ARTIFICIAL_ANALYSIS_URL = "https://artificialanalysis.ai/api/v2/data/llms/models"
TOP_N = 5

EXCLUDE_KEYWORDS = [
    "rerank", "embed", "embedding", "base", "whisper", "tts",
    "dall-e", "stable-diffusion", "upscale", "moderation"
]

# These are suffixes we strip when trying to match model families across providers/sources.
FAMILY_SUFFIXES = [
    "free", "low", "medium", "high", "xhigh",
    "preview", "experimental", "exp",
    "chat", "instruct", "thinking", "reasoning", "it"
]

# Use-case map for downstream routing updates
USE_CASE_TO_CLASS = {
    "heartbeat": "background_free_iq",
    "simple_status_check": "background_free_iq",
    "cron_light": "background_free_iq",
    "standard_chat": "fast_general",
    "agent_tool_orchestration": "tool_controller",
    "multi_step_planning": "deep_reasoning",
    "coding_light": "code_generalist",
    "debugging_advanced": "code_reasoner",
    "repo_architecture": "code_architect",
    "structured_json_schema": "structured_output",
    "long_document_analysis": "long_context_analyst",
    "vision_ui_troubleshooting": "vision_multimodal",
    "bulk_classification": "bulk_economy",
    "final_polished_response": "polished_writer",
    "multimodal_general_fallback": "multimodal_generalist"
}

# Per-class scoring weights over normalized features.
# All features are normalized to 0..1 before weighting.
CLASS_DEFINITIONS = {
    "background_free_iq": {
        "free_only": True,
        "multimodal_only": False,
        "weights": {
            "intelligence": 0.30,
            "coding": 0.08,
            "gpqa": 0.10,
            "hle": 0.10,
            "ifbench": 0.08,
            "tau2": 0.08,
            "context": 0.06,
            "speed": 0.06,
            "low_ttft": 0.07,
            "low_cost": 0.07
        }
    },
    "fast_general": {
        "weights": {
            "intelligence": 0.22,
            "mmlu_pro": 0.10,
            "gpqa": 0.08,
            "speed": 0.18,
            "low_ttft": 0.18,
            "low_cost": 0.14,
            "ifbench": 0.05,
            "lcr": 0.05
        }
    },
    "tool_controller": {
        "weights": {
            "ifbench": 0.24,
            "tau2": 0.22,
            "lcr": 0.18,
            "terminalbench_hard": 0.16,
            "intelligence": 0.08,
            "speed": 0.07,
            "low_ttft": 0.05
        }
    },
    "deep_reasoning": {
        "weights": {
            "intelligence": 0.24,
            "gpqa": 0.16,
            "hle": 0.15,
            "math": 0.10,
            "aime_25": 0.12,
            "tau2": 0.10,
            "lcr": 0.07,
            "mmlu_pro": 0.06
        }
    },
    "code_generalist": {
        "weights": {
            "coding": 0.26,
            "livecodebench": 0.20,
            "intelligence": 0.12,
            "speed": 0.12,
            "low_ttft": 0.10,
            "low_cost": 0.10,
            "scicode": 0.05,
            "terminalbench_hard": 0.05
        }
    },
    "code_reasoner": {
        "weights": {
            "coding": 0.24,
            "livecodebench": 0.20,
            "scicode": 0.14,
            "terminalbench_hard": 0.12,
            "tau2": 0.10,
            "intelligence": 0.10,
            "math": 0.05,
            "lcr": 0.05
        }
    },
    "code_architect": {
        "weights": {
            "coding": 0.20,
            "intelligence": 0.18,
            "lcr": 0.16,
            "tau2": 0.12,
            "context": 0.16,
            "terminalbench_hard": 0.08,
            "livecodebench": 0.05,
            "low_cost": 0.05
        }
    },
    "structured_output": {
        "weights": {
            "ifbench": 0.26,
            "lcr": 0.24,
            "tau2": 0.16,
            "intelligence": 0.10,
            "low_ttft": 0.08,
            "speed": 0.06,
            "low_cost": 0.10
        }
    },
    "long_context_analyst": {
        "weights": {
            "context": 0.32,
            "intelligence": 0.20,
            "gpqa": 0.10,
            "mmlu_pro": 0.08,
            "ifbench": 0.10,
            "lcr": 0.08,
            "speed": 0.06,
            "low_cost": 0.06
        }
    },
    "vision_multimodal": {
        "multimodal_only": True,
        "weights": {
            "intelligence": 0.22,
            "gpqa": 0.08,
            "ifbench": 0.10,
            "lcr": 0.08,
            "context": 0.12,
            "speed": 0.10,
            "low_ttft": 0.10,
            "coding": 0.06,
            "low_cost": 0.14
        }
    },
    "bulk_economy": {
        "weights": {
            "low_cost": 0.36,
            "speed": 0.24,
            "low_ttft": 0.18,
            "intelligence": 0.14,
            "ifbench": 0.04,
            "lcr": 0.04
        }
    },
    "polished_writer": {
        "weights": {
            "intelligence": 0.24,
            "mmlu_pro": 0.12,
            "gpqa": 0.10,
            "lcr": 0.14,
            "ifbench": 0.10,
            "speed": 0.08,
            "low_ttft": 0.08,
            "low_cost": 0.14
        }
    },
    "multimodal_generalist": {
        "multimodal_only": True,
        "weights": {
            "intelligence": 0.24,
            "coding": 0.10,
            "gpqa": 0.10,
            "ifbench": 0.08,
            "lcr": 0.08,
            "context": 0.10,
            "speed": 0.08,
            "low_ttft": 0.08,
            "low_cost": 0.14
        }
    }
}


def log(message):
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{timestamp}] {message}")


def fetch_json(url, headers=None):
    if headers is None:
        headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        log(f"Error fetching {url}: {e}")
        return None


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_text(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def family_key(text):
    t = normalize_text(text)
    if not t:
        return ""
    changed = True
    while changed:
        changed = False
        for suffix in FAMILY_SUFFIXES:
            if t.endswith(suffix) and len(t) > len(suffix) + 3:
                t = t[:-len(suffix)]
                changed = True
    return t


def strip_provider(model_id):
    if "/" in model_id:
        return model_id.split("/", 1)[1]
    return model_id


def looks_excluded(model_id):
    lid = (model_id or "").lower()
    return any(kw in lid for kw in EXCLUDE_KEYWORDS)


def is_free_model(model):
    pricing = model.get("pricing", {}) or {}
    prompt_price = safe_float(pricing.get("prompt"), None)
    completion_price = safe_float(pricing.get("completion"), None)

    if prompt_price is None and completion_price is None:
        return False

    if prompt_price == 0.0 and (completion_price is None or completion_price == 0.0):
        return True

    return False


def blended_cost(model):
    pricing = model.get("pricing", {}) or {}
    prompt_price = safe_float(pricing.get("prompt"), None)
    completion_price = safe_float(pricing.get("completion"), None)

    if prompt_price is None and completion_price is None:
        return None
    if prompt_price is None:
        return completion_price
    if completion_price is None:
        return prompt_price

    return (prompt_price * 0.75) + (completion_price * 0.25)


def detect_multimodal(model):
    blobs = []

    for key in ("id", "name", "description"):
        val = model.get(key)
        if val:
            blobs.append(str(val).lower())

    arch = model.get("architecture") or {}
    for key in ("modality", "input_modalities", "output_modalities"):
        val = arch.get(key)
        if isinstance(val, list):
            blobs.extend([str(x).lower() for x in val])
        elif val:
            blobs.append(str(val).lower())

    text = " ".join(blobs)

    if any(k in text for k in ["image", "vision", "multimodal", "omni"]):
        return True

    if re.search(r"(^|[^a-z])vl([^a-z]|$)", text):
        return True

    return False


def fetch_openrouter_models():
    log("Fetching OpenRouter models...")
    data = fetch_json(OPENROUTER_MODELS_URL)
    if not data or "data" not in data:
        return []

    models = []
    for m in data.get("data", []):
        model_id = m.get("id", "")
        if not model_id or looks_excluded(model_id):
            continue

        models.append({
            "id": model_id,
            "name": m.get("name", ""),
            "description": m.get("description", ""),
            "context_length": m.get("context_length", 0) or 0,
            "pricing": m.get("pricing", {}) or {},
            "architecture": m.get("architecture", {}) or {},
            "is_free": is_free_model(m),
            "is_multimodal": detect_multimodal(m),
            "blended_cost": blended_cost(m)
        })

    log(f"Found {len(models)} eligible OpenRouter models after exclusions.")
    return models


def fetch_aa_benchmarks(api_key):
    log("Fetching Artificial Analysis benchmarks...")
    headers = {"User-Agent": "Mozilla/5.0", "x-api-key": api_key}
    response = fetch_json(ARTIFICIAL_ANALYSIS_URL, headers=headers)

    if response and isinstance(response, dict) and "data" in response:
        log(f"Successfully retrieved {len(response['data'])} benchmarks from AA.")
        return response["data"]

    log("CRITICAL: AA API response format unexpected or empty.")
    return []


def aggregate_aa_families(aa_rows):
    eval_keys = [
        "artificial_analysis_intelligence_index",
        "artificial_analysis_coding_index",
        "artificial_analysis_math_index",
        "mmlu_pro",
        "gpqa",
        "hle",
        "livecodebench",
        "scicode",
        "math_500",
        "aime",
        "aime_25",
        "ifbench",
        "lcr",
        "terminalbench_hard",
        "tau2"
    ]

    families = {}

    for row in aa_rows:
        slug_key = family_key(row.get("slug", ""))
        name_key = family_key(row.get("name", ""))
        aliases = set(filter(None, [slug_key, name_key]))

        if not aliases:
            continue

        primary = max(aliases, key=len)

        if primary not in families:
            families[primary] = {
                "family_key": primary,
                "aliases": set(),
                "name": row.get("name", ""),
                "slug": row.get("slug", ""),
                "evaluations": {k: 0.0 for k in eval_keys},
                "median_output_tokens_per_second": None,
                "median_time_to_first_token_seconds": None
            }

        fam = families[primary]
        fam["aliases"].update(aliases)

        evals = row.get("evaluations", {}) or {}
        for key in eval_keys:
            val = safe_float(evals.get(key), 0.0)
            if val > fam["evaluations"][key]:
                fam["evaluations"][key] = val

        speed = safe_float(row.get("median_output_tokens_per_second"), None)
        if speed is not None and speed > 0:
            if fam["median_output_tokens_per_second"] is None or speed > fam["median_output_tokens_per_second"]:
                fam["median_output_tokens_per_second"] = speed

        ttft = safe_float(row.get("median_time_to_first_token_seconds"), None)
        if ttft is not None and ttft > 0:
            if fam["median_time_to_first_token_seconds"] is None or ttft < fam["median_time_to_first_token_seconds"]:
                fam["median_time_to_first_token_seconds"] = ttft

    return list(families.values())


def find_best_match(or_model, aa_families):
    raw_or_keys = set(filter(None, [
        normalize_text(strip_provider(or_model["id"]).replace(":free", "")),
        normalize_text(or_model["name"]),
    ]))

    family_or_keys = set(filter(None, [
        family_key(strip_provider(or_model["id"]).replace(":free", "")),
        family_key(or_model["name"]),
    ]))

    best = None
    best_score = -1

    for fam in aa_families:
        fam_aliases = fam["aliases"]
        score = 0

        for ok in raw_or_keys:
            for alias in fam_aliases:
                if ok == alias:
                    score = max(score, 100)
                elif alias in ok or ok in alias:
                    score = max(score, 80 - abs(len(alias) - len(ok)))

        for ok in family_or_keys:
            for alias in fam_aliases:
                if ok == alias:
                    score = max(score, 95)
                elif alias in ok or ok in alias:
                    score = max(score, 75 - abs(len(alias) - len(ok)))

        if score > best_score:
            best_score = score
            best = fam

    if best_score < 40:
        return None

    return best


def build_feature_record(or_model, aa_match):
    evals = aa_match["evaluations"]

    context_length = safe_float(or_model.get("context_length"), 0) or 0
    speed = aa_match.get("median_output_tokens_per_second")
    ttft = aa_match.get("median_time_to_first_token_seconds")
    cost = or_model.get("blended_cost")

    return {
        "id": or_model["id"],
        "name": or_model["name"],
        "is_free": or_model["is_free"],
        "is_multimodal": or_model["is_multimodal"],
        "context_length": int(context_length),
        "blended_cost": cost,
        "aa_family": aa_match.get("name") or aa_match.get("slug") or aa_match["family_key"],
        "raw": {
            "intelligence": safe_float(evals.get("artificial_analysis_intelligence_index"), 0.0),
            "coding": safe_float(evals.get("artificial_analysis_coding_index"), 0.0),
            "math": safe_float(evals.get("artificial_analysis_math_index"), 0.0),
            "mmlu_pro": safe_float(evals.get("mmlu_pro"), 0.0),
            "gpqa": safe_float(evals.get("gpqa"), 0.0),
            "hle": safe_float(evals.get("hle"), 0.0),
            "livecodebench": safe_float(evals.get("livecodebench"), 0.0),
            "scicode": safe_float(evals.get("scicode"), 0.0),
            "math_500": safe_float(evals.get("math_500"), 0.0),
            "aime": safe_float(evals.get("aime"), 0.0),
            "aime_25": safe_float(evals.get("aime_25"), 0.0),
            "ifbench": safe_float(evals.get("ifbench"), 0.0),
            "lcr": safe_float(evals.get("lcr"), 0.0),
            "terminalbench_hard": safe_float(evals.get("terminalbench_hard"), 0.0),
            "tau2": safe_float(evals.get("tau2"), 0.0),
            "context": math.log2(max(context_length, 1)),
            "speed": speed if speed and speed > 0 else None,
            "ttft": ttft if ttft and ttft > 0 else None,
            "cost": cost
        }
    }


def normalize_values(values, reverse=False):
    present = [v for v in values if v is not None]
    if not present:
        return [0.5 for _ in values]

    lo = min(present)
    hi = max(present)

    out = []
    for v in values:
        if v is None:
            out.append(0.5)
        elif hi == lo:
            out.append(0.5)
        else:
            n = (v - lo) / (hi - lo)
            out.append(1.0 - n if reverse else n)
    return out


def attach_normalized_features(records):
    raw_feature_names = [
        "intelligence", "coding", "math", "mmlu_pro", "gpqa", "hle",
        "livecodebench", "scicode", "math_500", "aime", "aime_25",
        "ifbench", "lcr", "terminalbench_hard", "tau2",
        "context", "speed", "ttft", "cost"
    ]

    values_by_feature = {
        feature: [r["raw"].get(feature) for r in records]
        for feature in raw_feature_names
    }

    normalized = {}
    for feature in raw_feature_names:
        normalized[feature] = normalize_values(
            values_by_feature[feature],
            reverse=(feature in ["ttft", "cost"])
        )

    for idx, r in enumerate(records):
        r["norm"] = {
            "intelligence": normalized["intelligence"][idx],
            "coding": normalized["coding"][idx],
            "math": normalized["math"][idx],
            "mmlu_pro": normalized["mmlu_pro"][idx],
            "gpqa": normalized["gpqa"][idx],
            "hle": normalized["hle"][idx],
            "livecodebench": normalized["livecodebench"][idx],
            "scicode": normalized["scicode"][idx],
            "math_500": normalized["math_500"][idx],
            "aime": normalized["aime"][idx],
            "aime_25": normalized["aime_25"][idx],
            "ifbench": normalized["ifbench"][idx],
            "lcr": normalized["lcr"][idx],
            "terminalbench_hard": normalized["terminalbench_hard"][idx],
            "tau2": normalized["tau2"][idx],
            "context": normalized["context"][idx],
            "speed": normalized["speed"][idx],
            "low_ttft": normalized["ttft"][idx],
            "low_cost": normalized["cost"][idx],
        }


def is_eligible(record, class_def):
    if class_def.get("free_only") and not record["is_free"]:
        return False
    if class_def.get("multimodal_only") and not record["is_multimodal"]:
        return False
    return True


def score_record_for_class(record, class_name, class_def):
    weights = class_def["weights"]
    score = 0.0
    breakdown = {}

    for feature, weight in weights.items():
        val = record["norm"].get(feature, 0.0)
        contribution = val * weight
        breakdown[feature] = round(contribution, 4)
        score += contribution

    return round(score * 100, 2), breakdown


def rank_classes(records):
    rankings = {}

    for class_name, class_def in CLASS_DEFINITIONS.items():
        eligible = [r for r in records if is_eligible(r, class_def)]

        scored = []
        for r in eligible:
            score, breakdown = score_record_for_class(r, class_name, class_def)
            scored.append({
                "id": r["id"],
                "name": r["name"],
                "score": score,
                "is_free": r["is_free"],
                "is_multimodal": r["is_multimodal"],
                "context_length": r["context_length"],
                "blended_cost": r["blended_cost"],
                "aa_family": r["aa_family"],
                "raw": {
                    "intelligence": r["raw"]["intelligence"],
                    "coding": r["raw"]["coding"],
                    "gpqa": r["raw"]["gpqa"],
                    "ifbench": r["raw"]["ifbench"],
                    "lcr": r["raw"]["lcr"],
                    "tau2": r["raw"]["tau2"],
                    "livecodebench": r["raw"]["livecodebench"],
                    "terminalbench_hard": r["raw"]["terminalbench_hard"],
                    "speed": r["raw"]["speed"],
                    "ttft": r["raw"]["ttft"]
                },
                "score_breakdown": breakdown
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        top = scored[:TOP_N]

        rankings[class_name] = {
            "winner": top[0]["id"] if top else None,
            "count": len(scored),
            "top_5": top
        }

    return rankings


def main():
    api_key = os.environ.get("ARTIFICIAL_ANALYSIS_API_KEY")
    if not api_key:
        log("CRITICAL: ARTIFICIAL_ANALYSIS_API_KEY environment variable not set.")
        return

    openrouter_models = fetch_openrouter_models()
    aa_benchmarks = fetch_aa_benchmarks(api_key)

    if not openrouter_models or not aa_benchmarks:
        log("CRITICAL: Could not retrieve necessary data.")
        return

    aa_families = aggregate_aa_families(aa_benchmarks)
    log(f"Collapsed AA benchmarks into {len(aa_families)} model families.")

    matched_records = []
    unmatched = 0

    for model in openrouter_models:
        match = find_best_match(model, aa_families)
        if not match:
            unmatched += 1
            continue

        record = build_feature_record(model, match)
        matched_records.append(record)

        log(
            f"Matched: {model['id']} -> {record['aa_family']} | "
            f"IQ={record['raw']['intelligence']} Coding={record['raw']['coding']} "
            f"Free={record['is_free']} Multimodal={record['is_multimodal']}"
        )

    log(f"Matched {len(matched_records)} models. Unmatched {unmatched} models.")

    if not matched_records:
        log("CRITICAL: No matched models after AA/OpenRouter reconciliation.")
        return

    attach_normalized_features(matched_records)
    rankings = rank_classes(matched_records)

    # Human-readable class outputs
    for class_name, payload in rankings.items():
        top = payload["top_5"]
        if not top:
            log(f"CLASS[{class_name}] -> no eligible models")
            print(f"MODEL_CLASS_CHAIN:{class_name}:")
            continue

        winner = top[0]
        chain = ",".join(item["id"] for item in top)

        log(f"CLASS WINNER [{class_name}]: {winner['id']} (Score: {winner['score']})")
        log(f"CLASS TOP {min(len(top), TOP_N)} [{class_name}]: {chain}")
        print(f"MODEL_CLASS_CHAIN:{class_name}:{chain}")

    # Legacy compatibility for your current heartbeat flow
    background_chain = rankings["background_free_iq"]["top_5"]
    if background_chain:
        legacy_chain = ",".join(item["id"] for item in background_chain)
        print(f"FINAL_MODEL_LIST: {legacy_chain}")
    else:
        print("FINAL_MODEL_LIST: google/gemini-flash-1.5")

    final_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "use_case_to_class": USE_CASE_TO_CLASS,
        "class_rankings": rankings
    }

    print("FINAL_MODEL_CLASS_CHAINS_JSON_START")
    print(json.dumps(final_payload, indent=2, sort_keys=True))
    print("FINAL_MODEL_CLASS_CHAINS_JSON_END")
    print("FINAL_MODEL_CLASS_CHAINS_JSON_COMPACT:" + json.dumps(final_payload, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()