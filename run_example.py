"""CLI quickstart and example runner for CellGemma (google/cellgemma-e4b).

Examples:
  # Run default demo (Panobinostat on tahoe + MYC knockdown on k562):
  python run_example.py

  # Fast smoke test (fewer tokens):
  python run_example.py --smoke-test

  # Custom small-molecule screen:
  python run_example.py --dataset tahoe \
    --drug Panobinostat \
    --smiles "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1" \
    --concentration "0.5 uM" \
    --save-csv outputs/panobinostat.csv

  # Custom CRISPR knockdown (single or combinatorial):
  python run_example.py --dataset k562 --knockdown MYC
  python run_example.py --dataset norman --knockdown CEBPE KLF1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from cellgemma import AVAILABLE_DECODERS, CellGemmaRunner


def print_result(title: str, result, elapsed: float, top_n: int = 10) -> None:
    top_up, top_down = result.top_changes(top_n)
    print(f"\n=== {title} ({result.dataset}) [{elapsed:.1f}s] ===")
    print(
        f"Stage 1 residual genes parsed: {len(result.up_genes)} up, "
        f"{len(result.down_genes)} down"
    )
    print(f"Raw output preview: {result.raw_text[:200]}")
    print(f"Predicted expression shape: {result.predicted_expr.shape}")
    print(
        "Top upregulated (LFC):   "
        + ", ".join(f"{g} ({v:+.3f})" for g, v in top_up)
    )
    print(
        "Top downregulated (LFC): "
        + ", ".join(f"{g} ({v:+.3f})" for g, v in top_down)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CellGemma perturbation predictions.")
    parser.add_argument(
        "--dataset",
        choices=AVAILABLE_DECODERS,
        default=None,
        help="Target dataset decoder (e.g. tahoe, k562, norman, parse).",
    )
    parser.add_argument("--drug", help="Small-molecule drug name.")
    parser.add_argument("--smiles", help="Small-molecule SMILES string.")
    parser.add_argument(
        "--concentration", default="0.5 uM", help="Drug concentration with units."
    )
    parser.add_argument(
        "--knockdown",
        nargs="+",
        help="One or more HGNC gene symbols for CRISPR knockdown.",
    )
    parser.add_argument(
        "--cytokine",
        nargs="+",
        help="One or more HGNC cytokine gene symbols (e.g. IFNG).",
    )
    parser.add_argument(
        "--cell-idx",
        type=int,
        default=0,
        help="Index of the sample control cell in controls_sample.json.",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Sampling temperature."
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Maximum generated tokens (8192 matches official evaluation).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a quick 128-token verification on Panobinostat (tahoe).",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=None,
        help="Optional path to save full gene-level predictions as CSV.",
    )
    args = parser.parse_args()

    runner = CellGemmaRunner()

    if args.smoke_test:
        pert = runner.format_drug_perturbation(
            "Panobinostat",
            "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            "0.5 uM",
        )
        t0 = time.perf_counter()
        res = runner.predict(
            "tahoe",
            pert,
            cell_idx=args.cell_idx,
            temperature=args.temperature,
            max_new_tokens=128,
        )
        print_result("Smoke Test: Panobinostat", res, time.perf_counter() - t0)
        return

    if args.drug or args.knockdown or args.cytokine:
        parts = []
        if args.drug:
            if not args.smiles:
                parser.error("--smiles is required when using --drug.")
            parts.append(
                runner.format_drug_perturbation(
                    args.drug, args.smiles, args.concentration
                )
            )
        if args.knockdown:
            parts.extend(runner.format_gene_knockdown(g) for g in args.knockdown)
        if args.cytokine:
            parts.extend(runner.format_cytokine_perturbation(g) for g in args.cytokine)

        dataset = args.dataset
        if dataset is None:
            if args.drug:
                dataset = "tahoe"
            elif args.knockdown:
                dataset = "k562"
            else:
                dataset = "parse"

        pert_text = runner.format_combinatorial(parts)
        t0 = time.perf_counter()
        res = runner.predict(
            dataset,
            pert_text,
            cell_idx=args.cell_idx,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
        print_result("Custom Perturbation", res, time.perf_counter() - t0)
        if args.save_csv:
            args.save_csv.parent.mkdir(parents=True, exist_ok=True)
            res.to_dataframe().to_csv(args.save_csv, index=False)
            print(f"\nSaved gene-level predictions to {args.save_csv}")
        return

    # Default official demo: one small molecule (Tahoe) + one CRISPR knockdown (K562)
    drug_pert = runner.format_drug_perturbation(
        "Panobinostat",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "0.5 uM",
    )
    t0 = time.perf_counter()
    drug_res = runner.predict(
        "tahoe",
        drug_pert,
        cell_idx=args.cell_idx,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )
    print_result("Panobinostat (Small Molecule)", drug_res, time.perf_counter() - t0)

    ko_pert = runner.format_gene_knockdown("MYC")
    t0 = time.perf_counter()
    ko_res = runner.predict(
        "k562",
        ko_pert,
        cell_idx=args.cell_idx,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )
    print_result("MYC Knockdown (CRISPR)", ko_res, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
