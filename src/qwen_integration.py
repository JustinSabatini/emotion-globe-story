from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
import torch

from src.vad_utils import (
    add_intensity,
    decode_vmf_guided_path,
    load_vad_data,
    load_vad_pairs,
    train_svae,
)


@dataclass
class StoryControlChunk:
    step_index: int
    source_emotion: str
    target_emotion: str
    vad: tuple[float, float, float]
    svae: tuple[float, float]
    vmf_mu: tuple[float, float, float]
    kappa: float

    def to_payload(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "source_emotion": self.source_emotion,
            "target_emotion": self.target_emotion,
            "vad": list(self.vad),
            "svae": list(self.svae),
            "vmf_mu": list(self.vmf_mu),
            "kappa": self.kappa,
        }


class QwenBackend(Protocol):
    def generate(self, prompt: str, max_new_tokens: int = 80) -> str:
        ...


class PromptEchoBackend:
    """Offline-safe backend for local testing without model downloads."""

    def generate(self, prompt: str, max_new_tokens: int = 80) -> str:
        lines = prompt.splitlines()
        last = lines[-1] if lines else prompt
        return (
            "[mock-qwen] "
            + last[: max_new_tokens]
            + " ...the narrator adapts tone to the current emotional control state."
        )


class TransformersQwenBackend:
    """Hugging Face backend for Qwen Instruct models.

    Requires `transformers` and a local/remote model checkpoint.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 80) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.92,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return text[len(prompt) :].strip() if text.startswith(prompt) else text.strip()


def _nearest_svae(vad_vector: np.ndarray, encoded_df: pd.DataFrame) -> tuple[float, float]:
    points = encoded_df[["valence", "arousal", "dominance"]].to_numpy(dtype=float)
    dists = np.linalg.norm(points - vad_vector, axis=1)
    nearest_idx = int(np.argmin(dists))
    return (
        float(encoded_df.iloc[nearest_idx]["svae_1"]),
        float(encoded_df.iloc[nearest_idx]["svae_2"]),
    )


def build_control_chunks(
    data_csv: str,
    pair_csv: str,
    steps_per_pair: int = 5,
    kappa: float = 8.0,
) -> list[StoryControlChunk]:
    base_df = add_intensity(load_vad_data(data_csv))
    model, encoded_df = train_svae(base_df, latent_dim=2)
    pair_df = load_vad_pairs(pair_csv)

    decoded = decode_vmf_guided_path(
        model=model,
        vad_df=encoded_df,
        pairs_df=pair_df,
        steps_per_pair=steps_per_pair,
        kappa=kappa,
    )

    chunks: list[StoryControlChunk] = []
    for row in decoded.itertuples(index=False):
        pair_row = pair_df[
            (pair_df["source_emotion"] == row.source_emotion)
            & (pair_df["target_emotion"] == row.target_emotion)
        ].iloc[0]

        vad = (float(row.valence), float(row.arousal), float(row.dominance))
        svae = _nearest_svae(np.array(vad, dtype=float), encoded_df)
        vmf_mu = (
            float(pair_row["vmf_mu_valence"]),
            float(pair_row["vmf_mu_arousal"]),
            float(pair_row["vmf_mu_dominance"]),
        )

        chunks.append(
            StoryControlChunk(
                step_index=int(row.step_index),
                source_emotion=str(row.source_emotion),
                target_emotion=str(row.target_emotion),
                vad=vad,
                svae=svae,
                vmf_mu=vmf_mu,
                kappa=float(kappa),
            )
        )

    return chunks


def render_qwen_prompt(memory: list[str], control: StoryControlChunk) -> str:
    memory_block = "\n".join(f"- {line}" for line in memory[-4:]) or "- The story has just begun."
    control_json = json.dumps(control.to_payload(), ensure_ascii=False)
    return (
        "You are a first-person story narrator. Continue the story in 2-4 sentences.\n"
        "Respect the emotional control payload for style and pacing.\n"
        f"Control payload: {control_json}\n"
        "Recent memory:\n"
        f"{memory_block}\n"
        "Next story chunk:"
    )


def run_story_loop(
    backend: QwenBackend,
    data_csv: str,
    pair_csv: str,
    max_chunks: int = 8,
    max_new_tokens: int = 80,
) -> list[str]:
    controls = build_control_chunks(data_csv=data_csv, pair_csv=pair_csv)
    memory: list[str] = []
    outputs: list[str] = []

    for control in controls[:max_chunks]:
        prompt = render_qwen_prompt(memory=memory, control=control)
        chunk = backend.generate(prompt=prompt, max_new_tokens=max_new_tokens).strip()
        if not chunk:
            chunk = "I paused, feeling the emotional current shift before moving onward."
        memory.append(chunk)
        outputs.append(chunk)

    return outputs
