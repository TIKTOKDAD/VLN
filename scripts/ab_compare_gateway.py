import argparse
import base64
import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
from PIL import Image

from src.serving.inference_engine import InferenceInput, JanusVLNInferenceEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare offline inference with gateway inference")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gateway_base", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--model_name", type=str, default="janusvln")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, default="ab_compare_result.jsonl")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--strict_single_turn",
        action="store_true",
        default=True,
        help="Whether gateway request uses strict single turn (default: true)",
    )
    parser.add_argument(
        "--show_mismatch_examples",
        type=int,
        default=10,
        help="Number of mismatched samples to print in terminal",
    )
    return parser.parse_args()


def load_samples(input_jsonl: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def image_to_data_url(path: str) -> str:
    data = Path(path).read_bytes()
    suffix = Path(path).suffix.lower().lstrip(".")
    fmt = suffix if suffix in {"png", "jpeg", "jpg", "webp"} else "png"
    b64 = base64.b64encode(data).decode("utf-8")
    if fmt == "jpg":
        fmt = "jpeg"
    return f"data:image/{fmt};base64,{b64}"


def build_gateway_payload(
    sample: Dict[str, Any],
    model_name: str,
    strict_single_turn: bool,
) -> Dict[str, Any]:
    content = [{"type": "text", "text": sample["task"]}]
    for image_path in sample.get("images", []):
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image_path)},
            }
        )

    gen_kwargs = sample.get("gen_kwargs", {})
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": gen_kwargs.get("temperature", 0),
        "top_p": gen_kwargs.get("top_p", None),
        "max_tokens": gen_kwargs.get("max_new_tokens", 24),
        "strict_single_turn": strict_single_turn,
        "n": 1,
        "stream": False,
    }


def infer_offline(engine: JanusVLNInferenceEngine, sample: Dict[str, Any]) -> str:
    images = [Image.open(path).convert("RGB") for path in sample.get("images", [])]
    req = InferenceInput(
        task=sample["task"],
        observations=images,
        gen_kwargs=sample.get("gen_kwargs", {}),
    )
    return engine.infer(req)


def infer_gateway(client: httpx.Client, url: str, payload: Dict[str, Any], timeout: float) -> str:
    resp = client.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def normalize_text(s: str) -> str:
    return " ".join(s.strip().split())


def main() -> None:
    args = parse_args()
    samples = load_samples(args.input_jsonl)
    if not samples:
        raise ValueError("input_jsonl is empty")

    engine = JanusVLNInferenceEngine(pretrained=args.model_path, device=args.device)
    url = f"{args.gateway_base.rstrip('/')}/v1/chat/completions"

    exact_match = 0
    normalized_match = 0
    total = len(samples)
    mismatches: List[Dict[str, Any]] = []

    with httpx.Client() as client, open(args.output_jsonl, "w", encoding="utf-8") as out_f:
        for i, sample in enumerate(samples):
            offline_text = infer_offline(engine, sample)
            payload = build_gateway_payload(
                sample,
                args.model_name,
                strict_single_turn=args.strict_single_turn,
            )
            gateway_text = infer_gateway(client, url, payload, args.timeout)

            is_exact = offline_text == gateway_text
            is_norm = normalize_text(offline_text) == normalize_text(gateway_text)
            exact_match += int(is_exact)
            normalized_match += int(is_norm)

            row = {
                "index": i,
                "task": sample["task"],
                "images": sample.get("images", []),
                "offline": offline_text,
                "gateway": gateway_text,
                "exact_match": is_exact,
                "normalized_match": is_norm,
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not is_exact:
                mismatches.append(row)

    print(f"Total: {total}")
    print(f"Exact match: {exact_match}/{total} = {exact_match / total:.4f}")
    print(f"Normalized match: {normalized_match}/{total} = {normalized_match / total:.4f}")
    print(f"Mismatch count: {len(mismatches)}")
    print(f"Details written to: {args.output_jsonl}")

    if mismatches:
        show_n = max(0, args.show_mismatch_examples)
        if show_n > 0:
            print(f"\nTop-{min(show_n, len(mismatches))} mismatches:")
            for row in mismatches[:show_n]:
                print("-" * 60)
                print(f"index={row['index']}")
                print(f"task={row['task']}")
                print(f"offline={row['offline']}")
                print(f"gateway={row['gateway']}")


if __name__ == "__main__":
    main()
