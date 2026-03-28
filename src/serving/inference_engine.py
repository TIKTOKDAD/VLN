import base64
import copy
from dataclasses import dataclass, field
from io import BytesIO
from typing import Dict, List, Optional, Union

import torch
from PIL import Image
from qwen_vl_utils import extract_vision_info
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

from qwen_vl.model.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGenerationForJanusVLN,
)
from qwen_vl.model.vggt.utils.load_fn import load_and_preprocess_images

min_pixels: int = 28 * 28
max_pixels: int = 1605632


@dataclass
class InferenceInput:
    task: str
    request_id: str = ""
    observations: List[Image.Image] = field(default_factory=list)
    step_id: int = 0
    add_frame_index: bool = False
    gen_kwargs: Dict = field(default_factory=dict)


class JanusVLNInferenceEngine:
    def __init__(
        self,
        pretrained: str,
        device: str = "cuda:0",
        device_map: Optional[Union[str, Dict[str, str]]] = None,
        max_memory: Optional[Dict[Union[int, str], str]] = None,
    ) -> None:
        config = AutoConfig.from_pretrained(pretrained)
        torch_dtype = self._select_torch_dtype(device)
        attn_impl = self._select_attn_implementation(device)
        load_kwargs = {
            "config": config,
            "torch_dtype": torch_dtype,
            "attn_implementation": attn_impl,
            "mode": "evaluation",
        }
        if device_map is None:
            load_kwargs["device_map"] = {"": device}
        else:
            # `auto` may split attention internals (q/k/v) across devices in this model.
            # Use `sequential` for stable multi-GPU sharding in gateway serving.
            if device_map == "auto":
                load_kwargs["device_map"] = "sequential"
            else:
                load_kwargs["device_map"] = device_map
        if max_memory:
            load_kwargs["max_memory"] = max_memory

        self.model = Qwen2_5_VLForConditionalGenerationForJanusVLN.from_pretrained(
            pretrained,
            **load_kwargs,
        ).eval()
        print(f"[INFO] attention_impl={attn_impl}")
        # DynamicCache may mix device shards under auto device_map in some environments.
        # Keep gateway generation cacheless for stable multi-GPU serving.
        self.model.config.use_cache = False
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.use_cache = False
        self._log_attention_device_mismatches()
        self.input_device = self._resolve_input_device(fallback=device)

        self.tokenizer = AutoTokenizer.from_pretrained(pretrained, padding_side="left")
        self.processor = AutoProcessor.from_pretrained(
            pretrained,
            max_pixels=max_pixels,
            min_pixels=min_pixels,
            padding_side="left",
        )

    def _log_attention_device_mismatches(self) -> None:
        mismatches = []
        for name, module in self.model.named_modules():
            if not (hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj")):
                continue
            try:
                q_dev = next(module.q_proj.parameters()).device
                k_dev = next(module.k_proj.parameters()).device
                v_dev = next(module.v_proj.parameters()).device
            except StopIteration:
                continue
            if not (q_dev == k_dev == v_dev):
                mismatches.append((name, str(q_dev), str(k_dev), str(v_dev)))

        if not mismatches:
            print("[INFO] Attention projection devices are aligned (q/k/v on same device).")
            return

        print(f"[WARN] Found {len(mismatches)} attention projection device mismatch(es).")
        for name, q_dev, k_dev, v_dev in mismatches[:20]:
            print(
                f"[WARN] {name}: q_proj={q_dev}, k_proj={k_dev}, v_proj={v_dev}"
            )

    @staticmethod
    def _select_torch_dtype(device: str) -> torch.dtype:
        dev = str(device)
        if dev.startswith("cuda") and torch.cuda.is_available():
            gpu_index = 0
            if ":" in dev:
                suffix = dev.split(":", 1)[1].strip()
                if suffix.isdigit():
                    gpu_index = int(suffix)
            major, _minor = torch.cuda.get_device_capability(gpu_index)
            # V100 and earlier do not have native bf16 acceleration; fp16 is usually much faster.
            if major < 8:
                return torch.float16
            return torch.bfloat16
        return torch.float32

    @staticmethod
    def _select_attn_implementation(device: str) -> str:
        dev = str(device)
        if dev.startswith("cuda") and torch.cuda.is_available():
            gpu_index = 0
            if ":" in dev:
                suffix = dev.split(":", 1)[1].strip()
                if suffix.isdigit():
                    gpu_index = int(suffix)
            major, _minor = torch.cuda.get_device_capability(gpu_index)
            if major < 8:
                # FlashAttention2 requires Ampere+; use SDPA on V100/T4 and older GPUs.
                return "sdpa"
            return "flash_attention_2"
        return "sdpa"

    def _resolve_input_device(self, fallback: str) -> torch.device:
        hf_device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(hf_device_map, dict):
            for dev in hf_device_map.values():
                dev_str = str(dev)
                if dev_str.startswith("cuda"):
                    return torch.device(dev_str)
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device(fallback)

    def _build_messages(self, batch_inputs: List[InferenceInput]) -> List[List[Dict]]:
        messages = []
        for req in batch_inputs:
            message = [
                {
                    "role": "system",
                    "content": (
                        "You are a visual language navigation model, and your should go "
                        "to the locations to complete the given task. Compare the observation "
                        "and instruction to infer your current progress, and then select the "
                        "correct direction from the candidates to go to the target location "
                        "and finish the task."
                    ),
                }
            ]
            context = (
                "These images are your historical observations and your current observation.\n"
                f" Your task is to {req.task} \n"
                " You should take one of the following actions:\n"
                " MOVE_FORWARD\n TURN_LEFT\n TURN_RIGHT\n STOP."
            )

            if req.observations:
                image_content = []
                image_count = 0
                for image in req.observations:
                    if req.add_frame_index:
                        image_content.append({"type": "text", "text": f"Frame-{image_count}: "})
                    image_content.append({"type": "image", "image": image})
                    image_count += 1
                message.append(
                    {
                        "role": "user",
                        "content": image_content + [{"type": "text", "text": context}],
                    }
                )
            else:
                message.append(
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": context}],
                    }
                )

            messages.append(message)
        return messages

    def _prepare_inputs(self, messages: List[List[Dict]]):
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        patch_size = self.processor.image_processor.patch_size
        merge_size = self.processor.image_processor.merge_size
        images_vggt = []
        image_inputs = []

        for message in messages:
            vision_info = extract_vision_info(message)
            cur_images_vggt = []
            for i, ele in enumerate(vision_info):
                if "image" not in ele:
                    raise NotImplementedError("Unsupported vision info type")

                image = ele["image"]
                if isinstance(image, Image.Image):
                    pass
                elif isinstance(image, str) and "base64," in image:
                    _, base64_data = image.split("base64,", 1)
                    data = base64.b64decode(base64_data)
                    with BytesIO(data) as bio:
                        image = copy.deepcopy(Image.open(bio))
                else:
                    raise NotImplementedError("Unsupported image type")

                image = load_and_preprocess_images([image])[0]

                if i == len(vision_info) - 1:
                    cur_images_vggt.append(image)

                _, height, width = image.shape
                if (width // patch_size) % merge_size > 0:
                    width = width - (width // patch_size) % merge_size * patch_size
                if (height // patch_size) % merge_size > 0:
                    height = height - (height // patch_size) % merge_size * patch_size
                image = image[:, :height, :width]
                image_inputs.append(image)

            if cur_images_vggt:
                images_vggt.append(torch.stack(cur_images_vggt))
            else:
                # Keep per-sample alignment for text-only requests.
                images_vggt.append(None)

        inputs = self.processor(
            text=text,
            images=image_inputs if image_inputs else None,
            videos=None,
            padding=True,
            return_tensors="pt",
            do_rescale=False,
        )

        device = self.input_device
        packed_images_vggt = []
        for feat in images_vggt:
            if feat is None:
                packed_images_vggt.append(torch.empty(0, device=device))
            else:
                packed_images_vggt.append(feat.to(device))
        inputs["images_vggt"] = packed_images_vggt
        return inputs.to(device)

    @staticmethod
    def _normalize_gen_kwargs(raw: Optional[Dict]) -> Dict:
        gen_kwargs = dict(raw or {})
        if "max_new_tokens" not in gen_kwargs:
            gen_kwargs["max_new_tokens"] = 24
        if "temperature" not in gen_kwargs:
            gen_kwargs["temperature"] = 0
        if "top_p" not in gen_kwargs:
            gen_kwargs["top_p"] = None
        if "num_beams" not in gen_kwargs:
            gen_kwargs["num_beams"] = 1
        return gen_kwargs

    @torch.inference_mode()
    def infer_batch(self, batch_inputs: List[InferenceInput]) -> List[str]:
        if not batch_inputs:
            return []

        messages = self._build_messages(batch_inputs)
        inputs = self._prepare_inputs(messages)

        gen_kwargs = self._normalize_gen_kwargs(batch_inputs[0].gen_kwargs)
        pad_token_id = self.tokenizer.pad_token_id

        outputs = self.model.generate(
            **inputs,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=pad_token_id,
            use_cache=False,
            do_sample=True if gen_kwargs["temperature"] > 0 else False,
            temperature=gen_kwargs["temperature"],
            top_p=gen_kwargs["top_p"],
            num_beams=gen_kwargs["num_beams"],
            max_new_tokens=gen_kwargs["max_new_tokens"],
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, outputs)
        ]
        answers = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return answers

    @torch.inference_mode()
    def infer(self, req: InferenceInput) -> str:
        return self.infer_batch([req])[0]
