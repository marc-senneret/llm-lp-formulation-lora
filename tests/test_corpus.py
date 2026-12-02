from copy import deepcopy
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pytest

from lp_llm.corpus import formulation_key, generate_splits, main, sense_pattern, validate_templates
from lp_llm.solver import solve_lp_problem


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.fixture
def candidates():
    return load("templates/corpus_v1_candidates.json")


def test_candidates_require_approval_for_final_corpus(candidates):
    validate_templates(candidates, preview=True)
    with pytest.raises(ValueError, match="not approved"):
        validate_templates(candidates, preview=False)


def test_lineage_cannot_cross_splits(candidates):
    train = next(row for row in candidates if row["split"] == "train")
    validation = next(row for row in candidates if row["split"] == "validation")
    validation["lineage_id"] = train["lineage_id"]
    with pytest.raises(ValueError, match="lineage assigned"):
        validate_templates(candidates, preview=True)


def test_missing_numeric_field_cannot_be_rendered(candidates):
    candidates[0]["text"] = candidates[0]["text"].replace("{rhs_1}", "")
    with pytest.raises(ValueError, match="invalid statement fields"):
        validate_templates(candidates, preview=True)


def test_corpus_key_for_reordered_scaled_inequalities():
    ref = json.loads(Path("data/human_test.jsonl").read_text(encoding="utf-8").splitlines()[0])["reference"]
    scaled = deepcopy(ref)
    scaled["objective"]["coefficients"] = [2*x for x in ref["objective"]["coefficients"]]
    scaled["constraints"].reverse()
    for row in scaled["constraints"]:
        row.update(coefficients=[-3*x for x in row["coefficients"]], sense=">=", rhs=-3*row["rhs"])
    assert formulation_key(ref) == formulation_key(scaled)
    scaled["constraints"][0]["rhs"] += 1
    assert formulation_key(ref) != formulation_key(scaled)


def test_attempt_limit_reports_the_group_and_seed(candidates, monkeypatch):
    config = load("configs/generate_v1.json")
    profile = load("configs/corpus_v1.json")
    config["generation"]["max_attempts_per_example"] = 1
    monkeypatch.setattr("lp_llm.corpus.solve_lp_problem", lambda raw: {"status": "infeasible"})
    with pytest.raises(ValueError, match=r"train/production/2 example 1: .*1000.*solver_infeasible"):
        generate_splits(config, profile, candidates, [])


def test_v3_corpus_reserves_blind_cases_and_draws_mixed_inequalities():
    profile = load("configs/corpus_v3.json")
    config = load("configs/generate_v1.json")
    blind_text = Path("data/v3_blind.jsonl").read_text(encoding="utf-8")
    assert sha256(blind_text.encode("utf-8")).hexdigest() == profile["blind_sha256_utf8_lf"]
    blind = [json.loads(line) for line in blind_text.splitlines()]
    assert len({case["id"] for case in blind}) == 20
    assert Counter((case["category"], case["family"]) for case in blind) == {
        (category, family): 2 for category in ("header", "by_variable", "reverse", "costs", "mixed")
        for family in ("production", "mixing")
    }
    assert all(solve_lp_problem(json.dumps(case["reference"]))["status"] == "optimal"
               for case in blind)

    templates = [row for row in load("templates/accepted.json") if row["split"] != "test"]
    templates += load("templates/corpus_v3_candidates.json")
    validate_templates(templates, preview=True, mixed=True)
    splits, _ = generate_splits(config, profile, templates, blind)
    assert {split: len(rows) for split, rows in splits.items()} == {"train": 300, "validation": 60}
    by_id = {row["template_id"]: row for row in templates}
    seen = {formulation_key(case["reference"]) for case in blind}
    assert len(seen) == len(blind)
    mixed = Counter()
    for split, rows in splits.items():
        for case in rows:
            reference = case["reference"]
            key = formulation_key(reference)
            assert key not in seen
            seen.add(key)
            senses = tuple(row["sense"] for row in reference["constraints"])
            assert senses == sense_pattern(by_id[case["template_id"]])
            if len(set(senses)) == 2:
                mixed[split, case["family"], len(senses)] += 1
    assert mixed == {
        (split, family, size): quota
        for split, quota in profile["mixed_per_family_and_size"].items()
        for family in ("production", "mixing") for size in (2, 3)
    }


def test_v4_extends_train_and_reserves_new_test_lineages(tmp_path, monkeypatch):
    def rows(path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]

    monkeypatch.setattr("sys.argv", ["corpus", "--version", "v4", "--output", str(tmp_path)])
    main()
    train = rows(tmp_path / "train.jsonl")
    validation = rows(tmp_path / "validation.jsonl")
    test = rows(tmp_path / "test.jsonl")
    assert train[:300] == rows("data/v3/train.jsonl")
    assert (tmp_path / "validation.jsonl").read_bytes() == Path("data/v3/validation.jsonl").read_bytes()
    assert (len(train), len(validation), len(test)) == (1200, 60, 64)
    assert {row["lineage_id"] for row in test}.isdisjoint(
        row["lineage_id"] for row in train + validation
    )
    all_rows = train + validation + test
    assert len({row["id"] for row in all_rows}) == len(all_rows)
    assert len({formulation_key(row["reference"]) for row in all_rows}) == len(all_rows)
    reserved = rows("data/v3_blind.jsonl") + rows("data/human_test.jsonl") + rows("data/test.jsonl")
    assert {formulation_key(row["reference"]) for row in train[300:] + test}.isdisjoint(
        formulation_key(row["reference"]) for row in reserved
    )
