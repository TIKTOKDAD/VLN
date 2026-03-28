import argparse
from typing import Dict, List, Union

import uvicorn

from serving.inference_engine import JanusVLNInferenceEngine
from serving.openai_api import create_openai_app, create_openai_app_multi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JanusVLN OpenAI-compatible gateway")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="janusvln")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--devices",
        type=str,
        default="",
        help="Comma-separated devices for multi-GPU serving, e.g. cuda:0,cuda:1",
    )
    parser.add_argument(
        "--auto_shard",
        action="store_true",
        help="Enable single-model auto sharding across the devices set by --devices",
    )
    parser.add_argument(
        "--max_memory",
        type=str,
        default="",
        help="Per-device memory limit, e.g. cuda:0=14GiB,cuda:1=14GiB",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max_batch_size", type=int, default=8)
    parser.add_argument("--batch_wait_ms", type=int, default=8)
    parser.add_argument("--max_queue_size", type=int, default=2048)
    parser.add_argument(
        "--request_timeout_s",
        type=float,
        default=600.0,
        help="Per-request timeout in seconds inside gateway batcher",
    )
    return parser.parse_args()


def _parse_devices(device: str, devices: str) -> List[str]:
    if devices.strip():
        parsed = [x.strip() for x in devices.split(",") if x.strip()]
        if not parsed:
            raise ValueError("--devices is set but no valid device is found")
        return parsed
    return [device]


def _parse_max_memory(max_memory: str, devices: List[str]) -> Dict[Union[int, str], str]:
    if not max_memory.strip():
        return {}

    parsed: Dict[Union[int, str], str] = {}
    for item in max_memory.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --max_memory item: {item}")
        raw_key, raw_value = item.split("=", 1)
        key = raw_key.strip()
        value = raw_value.strip()
        if key.startswith("cuda:"):
            suffix = key.split(":", 1)[1].strip()
            if suffix.isdigit():
                parsed[int(suffix)] = value
                continue
        if key.isdigit():
            parsed[int(key)] = value
            continue
        parsed[key] = value

    if devices:
        allowed_gpu_ids = set()
        for dev in devices:
            if dev.startswith("cuda:"):
                suffix = dev.split(":", 1)[1].strip()
                if suffix.isdigit():
                    allowed_gpu_ids.add(int(suffix))

        filtered: Dict[Union[int, str], str] = {}
        for key, value in parsed.items():
            if isinstance(key, int):
                if key in allowed_gpu_ids:
                    filtered[key] = value
            else:
                filtered[key] = value
        return filtered
    return parsed


def main() -> None:
    args = parse_args()
    devices = _parse_devices(args.device, args.devices)
    max_memory = _parse_max_memory(args.max_memory, devices)

    if args.auto_shard:
        engine = JanusVLNInferenceEngine(
            pretrained=args.model_path,
            device=devices[0],
            device_map="auto",
            max_memory=max_memory if max_memory else None,
        )
        app = create_openai_app(
            engine=engine,
            served_model_name=args.model_name,
            max_batch_size=args.max_batch_size,
            batch_wait_ms=args.batch_wait_ms,
            max_queue_size=args.max_queue_size,
            request_timeout_s=args.request_timeout_s,
        )
    elif len(devices) == 1:
        engine = JanusVLNInferenceEngine(pretrained=args.model_path, device=devices[0])
        app = create_openai_app(
            engine=engine,
            served_model_name=args.model_name,
            max_batch_size=args.max_batch_size,
            batch_wait_ms=args.batch_wait_ms,
            max_queue_size=args.max_queue_size,
            request_timeout_s=args.request_timeout_s,
        )
    else:
        engines = [
            JanusVLNInferenceEngine(pretrained=args.model_path, device=device)
            for device in devices
        ]
        app = create_openai_app_multi(
            engines=engines,
            served_model_name=args.model_name,
            max_batch_size=args.max_batch_size,
            batch_wait_ms=args.batch_wait_ms,
            max_queue_size=args.max_queue_size,
            request_timeout_s=args.request_timeout_s,
        )

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
