"""Deterministic train/val/test split builder for CUAD_v1.

Generates and loads a frozen split stored in eval/splits.json containing only
contract titles (no contract text). Test contracts are never inspected during
schema selection, tuning, or prompt development.
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CUAD_DIR = REPO_ROOT / "data" / "CUAD_v1"
DEFAULT_CUAD_JSON = DEFAULT_CUAD_DIR / "CUAD_v1.json"
DEFAULT_SPLITS_PATH = Path(__file__).resolve().parent / "splits.json"

SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def _norm_stem(name: str) -> str:
    """Normalize a contract filename stem for NFC/NFD and punctuation matching."""
    return unicodedata.normalize("NFC", name).strip().rstrip(".").casefold()


def build_file_index(cuad_dir: Path = DEFAULT_CUAD_DIR) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Build normalized-stem lookup dicts for PDF and TXT files in CUAD_v1."""
    pdf_index: Dict[str, Path] = {}
    pdf_root = cuad_dir / "full_contract_pdf"
    if pdf_root.is_dir():
        for path in sorted(pdf_root.rglob("*")):
            if path.is_file() and path.suffix.lower() == ".pdf":
                pdf_index[_norm_stem(path.stem)] = path

    txt_index: Dict[str, Path] = {}
    txt_root = cuad_dir / "full_contract_txt"
    if txt_root.is_dir():
        for path in sorted(txt_root.glob("*.txt")):
            if path.is_file():
                txt_index[_norm_stem(path.stem)] = path

    return pdf_index, txt_index


def resolve_contract_paths(
    title: str,
    pdf_index: Dict[str, Path],
    txt_index: Dict[str, Path],
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve (pdf_path, txt_path) for a CUAD contract title."""
    key = _norm_stem(title)
    pdf_path = pdf_index.get(key)
    txt_path = txt_index.get(key)
    return pdf_path, txt_path


def create_split(
    cuad_json_path: Path = DEFAULT_CUAD_JSON,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    seed: int = SPLIT_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Create and persist a deterministic train/val/test split of CUAD titles."""
    if splits_path.exists() and not overwrite:
        return load_splits(splits_path)

    raw = json.loads(cuad_json_path.read_text(encoding="utf-8"))
    titles = sorted({entry["title"] for entry in raw["data"]})
    if not titles:
        raise ValueError(f"No contract titles found in {cuad_json_path}")

    rng = random.Random(seed)
    shuffled = list(titles)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_titles = sorted(shuffled[:n_train])
    val_titles = sorted(shuffled[n_train : n_train + n_val])
    test_titles = sorted(shuffled[n_train + n_val :])

    payload: Dict[str, object] = {
        "split_version": "1.0.0",
        "dataset": "CUAD_v1",
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": round(1.0 - train_ratio - val_ratio, 4),
        },
        "counts": {
            "total": n,
            "train": len(train_titles),
            "val": len(val_titles),
            "test": len(test_titles),
        },
        "train": train_titles,
        "val": val_titles,
        "test": test_titles,
    }
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_splits(splits_path: Path = DEFAULT_SPLITS_PATH) -> Dict[str, object]:
    """Load the frozen split manifest from disk."""
    return json.loads(splits_path.read_text(encoding="utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Create or inspect the frozen CUAD train/val/test split.")
    parser.add_argument("--cuad-json", type=Path, default=DEFAULT_CUAD_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    splits = create_split(
        cuad_json_path=args.cuad_json,
        splits_path=args.output,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(f"Split saved to {args.output}: {splits['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
