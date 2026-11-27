"""Generate and freeze LLM trading hypotheses into `corpus/<model_slug>/`.

Usage:
    # Export blinded 30-slot prompt specification
    uv run python scripts/generate_corpus.py --export-spec

    # Query a local Ollama endpoint (with explicit non-thinking mode for fast code emission)
    uv run python scripts/generate_corpus.py \\
        --model-slug qwen3-8b \\
        --model qwen3:8b \\
        --base-url "$OLLAMA_URL" \\
        --ollama-no-think
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from alpha_eval.llm.prompts import PROMPT_SLOTS, SYSTEM_PROMPT, build_user_prompt, export_prompt_spec
from alpha_eval.llm.runner import query_ollama_chat, query_openai_compat

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate frozen LLM strategy corpus.")
    ap.add_argument("--corpus-dir", type=Path, default=ROOT / "corpus")
    ap.add_argument("--export-spec", action="store_true", help="Export prompt_spec.json and exit")
    ap.add_argument("--model-slug", help="Directory name under corpus/, e.g. qwen3-8b")
    ap.add_argument("--model", help="Model identifier sent to the endpoint")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "ollama"))
    ap.add_argument("--ollama-no-think", action="store_true", help="Use Ollama /api/chat with think=false")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    spec_path = export_prompt_spec(args.corpus_dir / "prompt_spec.json")
    if args.export_spec:
        print(f"Exported blinded 30-slot prompt specification -> {spec_path}")
        return

    if not args.model_slug or not args.model or not args.base_url:
        raise SystemExit("--model-slug, --model, and --base-url (or OPENAI_BASE_URL) are required.")

    out_dir = args.corpus_dir / args.model_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    if args.overwrite and manifest_path.exists():
        manifest_path.unlink()

    for idx, slot in enumerate(PROMPT_SLOTS, 1):
        py_path = out_dir / f"{slot.slot_id}.py"
        if py_path.exists() and not args.overwrite:
            print(
                f"[{idx:02d}/{len(PROMPT_SLOTS)}] {args.model_slug}/{slot.slot_id}: cached, skipping",
                flush=True,
            )
            continue
        user_prompt = build_user_prompt(slot)
        if args.ollama_no_think:
            res = query_ollama_chat(
                base_url=args.base_url,
                model=args.model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                think=False,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout,
            )
        else:
            res = query_openai_compat(
                base_url=args.base_url,
                model=args.model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                api_key=args.api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout,
            )
        py_path.write_text(str(res["code"]), encoding="utf-8")
        rec: dict[str, object] = {
            "model_slug": args.model_slug,
            "model": args.model,
            "slot_id": slot.slot_id,
            "family": slot.family,
            "elapsed_s": res["elapsed_s"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "code_chars": len(str(res["code"])),
        }
        with manifest_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"[{idx:02d}/{len(PROMPT_SLOTS)}] {args.model_slug}/{slot.slot_id}: "
            f"{rec['code_chars']} chars in {rec['elapsed_s']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
