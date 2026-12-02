"""Reusable wrapper for Google DeepMind's CellGemma (google/cellgemma-e4b).

Implements the two-stage CellGemma inference pipeline:
  Stage 1: CellGemma (Gemma 4 E4B) predicts ranked residual DEGs (+GENE / -GENE).
  Stage 2: Dataset-specific ExpressionDecoder MLP reconstructs continuous
           post-perturbation expression and log-fold change (LFC) vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Iterable

from huggingface_hub import hf_hub_download
import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"

AVAILABLE_DECODERS = (
    # Small molecules
    "tahoe",
    "l1000",
    "emeraldbay",
    "sciplex",
    # CRISPR genetic perturbations
    "hepg2",
    "jurkat",
    "k562",
    "rpe1",
    "vcc",
    "norman",
    # Cytokines & clinical
    "parse",
    "dong",
    "tisch",
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def load_hf_json(filename: str, model_id: str = MODEL_ID) -> dict:
    """Download and parse a JSON file from the CellGemma Hub repository."""
    path = hf_hub_download(model_id, filename)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts expression change relative to baseline.

    The raw output goes through an ELU-like activation scaled by the control
    expression so predicted expression (baseline + delta) is never negative.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        max_exp_arg: float = 88.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


@dataclass
class PredictionResult:
    """Structured output of a CellGemma two-stage perturbation prediction."""

    dataset: str
    perturbation_text: str
    raw_text: str
    up_genes: list[str]
    down_genes: list[str]
    genes: list[str]
    control_expr: np.ndarray
    baseline_expr: np.ndarray
    predicted_expr: np.ndarray
    predicted_lfc: np.ndarray

    def top_changes(self, n: int = 10) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Return top-n upregulated and top-n downregulated (gene, lfc) pairs."""
        order = np.argsort(self.predicted_lfc)
        top_down = [(self.genes[i], float(self.predicted_lfc[i])) for i in order[:n]]
        top_up = [(self.genes[i], float(self.predicted_lfc[i])) for i in order[-n:][::-1]]
        return top_up, top_down

    def to_dataframe(self):
        """Return a pandas DataFrame with per-gene control, baseline, predicted, and LFC."""
        import pandas as pd

        return pd.DataFrame(
            {
                "gene": self.genes,
                "control_expr": self.control_expr,
                "baseline_expr": self.baseline_expr,
                "predicted_expr": self.predicted_expr,
                "predicted_lfc": self.predicted_lfc,
            }
        )


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Format the top-k expressed genes (>0), highest first, as a space-separated string."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
) -> str:
    """Construct the exact prompt template expected by CellGemma."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """Split generated residual output into known upregulated and downregulated genes."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


class CellGemmaRunner:
    """High-level interface for running CellGemma and its ExpressionDecoders."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device_map: str = "auto",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.model_id = model_id
        self.device_map = device_map
        self.dtype = dtype

        self._tokenizer = None
        self._model = None
        self._controls_all: dict | None = None
        self._kg_sentences: dict[str, str] | None = None
        self._decoder_cache: dict[str, tuple[ExpressionDecoder, dict[str, float]]] = {}

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        return self._tokenizer

    @property
    def model(self):
        if self._model is None:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map=self.device_map,
                dtype=self.dtype,
            ).eval()
        return self._model

    @property
    def controls_all(self) -> dict:
        if self._controls_all is None:
            self._controls_all = load_hf_json("controls_sample.json", self.model_id)
        return self._controls_all

    @property
    def kg_sentences(self) -> dict[str, str]:
        if self._kg_sentences is None:
            self._kg_sentences = load_hf_json("kg_sentences.json", self.model_id)
        return self._kg_sentences

    def load_decoder(self, dataset: str) -> tuple[ExpressionDecoder, dict[str, float]]:
        """Load and cache the ExpressionDecoder and global mean deltas for a dataset."""
        name = dataset.lower()
        if name not in AVAILABLE_DECODERS:
            raise ValueError(
                f"Unknown decoder '{dataset}'. Choose from: {', '.join(AVAILABLE_DECODERS)}"
            )
        if name not in self._decoder_cache:
            cfg = load_hf_json(f"decoders/{name}/config.json", self.model_id)
            decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            weights_path = hf_hub_download(
                self.model_id, f"decoders/{name}/model.safetensors"
            )
            decoder.load_state_dict(safetensors.torch.load_file(weights_path))
            decoder.eval()
            mean_deltas = load_hf_json(
                f"decoders/{name}/mean_delta_global.json", self.model_id
            )
            mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
            self._decoder_cache[name] = (decoder, mean_deltas)
        return self._decoder_cache[name]

    def load_control_cell(
        self, dataset: str, cell_idx: int = 0
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return (genes, control_expr, mean_shift_baseline) from bundled sample controls."""
        name = dataset.lower()
        _, mean_deltas = self.load_decoder(name)
        controls = self.controls_all[name]
        genes = [g.upper() for g in controls["genes"]]
        cell = controls["cells"][cell_idx]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        return genes, ctrl_expr, baseline

    @staticmethod
    def format_drug_perturbation(
        name: str, smiles: str, concentration: str
    ) -> str:
        """Format a small-molecule perturbation block."""
        return (
            f"Drug name: {name}\n"
            f"Drug SMILES: {smiles}\n"
            f"Concentration: {concentration}"
        )

    def format_gene_knockdown(self, gene_symbol: str) -> str:
        """Format a genetic knockdown perturbation using its KG sentence."""
        gene = gene_symbol.upper()
        if gene not in self.kg_sentences:
            raise KeyError(
                f"Gene '{gene}' not found in kg_sentences.json. "
                "Provide a custom perturbation description instead."
            )
        return f"Gene knockdown: {self.kg_sentences[gene].strip()}"

    def format_cytokine_perturbation(self, gene_symbol: str) -> str:
        """Format a cytokine perturbation as gene symbol + KG sentence."""
        gene = gene_symbol.upper()
        if gene not in self.kg_sentences:
            raise KeyError(f"Cytokine gene '{gene}' not found in kg_sentences.json.")
        return f"{gene}: {self.kg_sentences[gene].strip()}"

    @staticmethod
    def format_combinatorial(perturbations: Iterable[str]) -> str:
        """Join multiple formatted perturbations sequentially."""
        return "\n".join(p.strip() for p in perturbations)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 8192,
        do_sample: bool = True,
    ) -> str:
        """Stage 1: generate ranked residual DEGs (+GENE / -GENE)."""
        formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.model.device)
        eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": [self.tokenizer.eos_token_id, eot_id],
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        return self.tokenizer.decode(
            outputs[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

    @staticmethod
    def reconstruct(
        text: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        decoder: ExpressionDecoder,
    ) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
        """Stage 2: map ranked residual genes into continuous expression and LFC."""
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        up, down = parse_genes(text, gene_to_idx)
        residual_vec = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append(
                        [is_up, float(rank), float(len(up)), float(len(down))]
                        + task_oh
                    )
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        predicted_expr = baseline + residual_vec
        return up, down, predicted_expr, predicted_expr - ctrl_expr

    def predict(
        self,
        dataset: str,
        perturbation_text: str,
        cell_idx: int = 0,
        temperature: float = 0.7,
        max_new_tokens: int = 8192,
        do_sample: bool = True,
    ) -> PredictionResult:
        """Run full two-stage prediction on a bundled control cell."""
        decoder, _ = self.load_decoder(dataset)
        genes, ctrl_expr, baseline = self.load_control_cell(dataset, cell_idx)
        prompt = build_prompt(perturbation_text, genes, ctrl_expr, baseline)
        text = self.generate(
            prompt,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
        up, down, predicted_expr, predicted_lfc = self.reconstruct(
            text, genes, ctrl_expr, baseline, decoder
        )
        return PredictionResult(
            dataset=dataset.lower(),
            perturbation_text=perturbation_text,
            raw_text=text,
            up_genes=up,
            down_genes=down,
            genes=genes,
            control_expr=ctrl_expr,
            baseline_expr=baseline,
            predicted_expr=predicted_expr,
            predicted_lfc=predicted_lfc,
        )

    def predict_custom(
        self,
        dataset: str,
        perturbation_text: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        temperature: float = 0.7,
        max_new_tokens: int = 8192,
        do_sample: bool = True,
    ) -> PredictionResult:
        """Run full two-stage prediction on your own pseudobulked log1p control profile."""
        decoder, mean_deltas = self.load_decoder(dataset)
        upper_genes = [g.upper() for g in genes]
        ctrl = np.asarray(ctrl_expr, dtype=np.float32)
        mean_vec = np.array(
            [mean_deltas.get(g, 0.0) for g in upper_genes], dtype=np.float32
        )
        baseline = np.maximum(0.0, ctrl + mean_vec)
        prompt = build_prompt(perturbation_text, upper_genes, ctrl, baseline)
        text = self.generate(
            prompt,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
        up, down, predicted_expr, predicted_lfc = self.reconstruct(
            text, upper_genes, ctrl, baseline, decoder
        )
        return PredictionResult(
            dataset=dataset.lower(),
            perturbation_text=perturbation_text,
            raw_text=text,
            up_genes=up,
            down_genes=down,
            genes=upper_genes,
            control_expr=ctrl,
            baseline_expr=baseline,
            predicted_expr=predicted_expr,
            predicted_lfc=predicted_lfc,
        )
