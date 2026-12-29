"""Deterministic train/val/test split builder for CUAD_v1.

When `official_test_titles_path` is provided (defaulting to
`data/CUAD_v1/official_test_titles.json` when present), `test` is locked to
CUAD's official 102 test.json titles and `train` / `val` are partitioned from
the remaining 408 contracts. Test contracts are never inspected.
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
DEFAULT_OFFICIAL_TEST_TITLES = DEFAULT_CUAD_DIR / "official_test_titles.json"
DEFAULT_SPLITS_PATH = Path(__file__).resolve().parent / "splits.json"

SPLIT_SEED = 42
VAL_RATIO_OF_TOTAL = 0.15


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
    return pdf_index.get(key), txt_index.get(key)


def create_split(
    cuad_json_path: Path = DEFAULT_CUAD_JSON,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    seed: int = SPLIT_SEED,
    val_ratio: float = VAL_RATIO_OF_TOTAL,
    official_test_titles_path: Optional[Path] = DEFAULT_OFFICIAL_TEST_TITLES,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Create and persist a deterministic train/val/test split of CUAD titles."""
    if splits_path.exists() and not overwrite:
        return load_splits(splits_path)

    raw = json.loads(cuad_json_path.read_text(encoding="utf-8"))
    all_titles = sorted({entry["title"] for entry in raw["data"]})
    if not all_titles:
        raise ValueError(f"No contract titles found in {cuad_json_path}")

    n = len(all_titles)
    rng = random.Random(seed)
    test_source = "seeded_random"

    if official_test_titles_path and official_test_titles_path.is_file():
        meta = json.loads(official_test_titles_path.read_text(encoding="utf-8"))
        official_set = set(meta["titles"])
        all_set = set(all_titles)
        missing = sorted(official_set - all_set)
        if missing:
            raise ValueError(
                f"Official test titles not found in {cuad_json_path}: {missing[:5]}"
            )
        test_titles = sorted(official_set)
        remaining = sorted(all_set - official_set)
        rng.shuffle(remaining)
        n_val = int(round(n * val_ratio))
        val_titles = sorted(remaining[:n_val])
        train_titles = sorted(remaining[n_val:])
        test_source = "TheAtticusProject/cuad data.zip test.json"
    else:
        shuffled = list(all_titles)
        rng.shuffle(shuffled)
        n_test = int(round(n * 0.15))
        n_val = int(round(n * val_ratio))
        n_train = n - n_val - n_test
        train_titles = sorted(shuffled[:n_train])
        val_titles = sorted(shuffled[n_train : n_train + n_val])
        test_titles = sorted(shuffled[n_train + n_val :])

    payload: Dict[str, object] = {
        "split_version": "2.0.0",
        "dataset": "CUAD_v1",
        "seed": seed,
        "test_source": test_source,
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
    parser.add_argument("--official-test-titles", type=Path, default=DEFAULT_OFFICIAL_TEST_TITLES)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    splits = create_split(
        cuad_json_path=args.cuad_json,
        splits_path=args.output,
        seed=args.seed,
        official_test_titles_path=args.official_test_titles,
        overwrite=args.overwrite,
    )
    print(f"Split saved to {args.output}: {splits['counts']} (test_source={splits['test_source']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
