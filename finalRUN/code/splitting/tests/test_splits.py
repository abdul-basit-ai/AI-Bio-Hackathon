import hashlib
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_splits
import validate
from common import distance_matrix, out_dir, write_json

FROZEN = out_dir()


def failed(res):
    return res[~res["pass"]]


@pytest.fixture(scope="module")
def frozen():
    if not (FROZEN / "split_config.json").exists():
        pytest.skip("frozen splits not generated")
    return FROZEN


@pytest.fixture()
def corruptible(frozen, tmp_path):
    dst = tmp_path / "v1"
    shutil.copytree(frozen, dst)
    return dst


def rewrite(od, name, fn):
    p = od / "manifests" / f"{name}.csv"
    m = pd.read_csv(p, keep_default_na=False)
    m = fn(m)
    m.to_csv(p, index=False)
    cfg = validate.read_json(od / "split_config.json")
    cfg["manifest_sha256"][name] = hashlib.sha256(p.read_bytes()).hexdigest()
    write_json(od / "split_config.json", cfg)


def test_frozen_splits_pass_all_checks(frozen):
    res = validate.run(frozen)
    assert failed(res).empty, failed(res).to_string()


def test_rebuild_is_bit_identical(frozen, tmp_path):
    od, cfg = make_splits.build(tmp_path)
    ref = validate.read_json(frozen / "split_config.json")
    assert cfg["manifest_sha256"] == ref["manifest_sha256"]


def test_detects_sequence_leak(corruptible):
    def leak(m):
        t = m[m["partition"] == "test"]
        sid = t["sequence_id"][t["sequence_id"].duplicated()].iloc[0]
        i = m.index[(m["sequence_id"] == sid)][0]
        m.loc[i, "partition"] = "train"
        return m
    rewrite(corruptible, "A_rna_site", leak)
    res = failed(validate.run(corruptible))
    assert res["check"].str.contains("no sequence_id shared").any()


def test_detects_neighbourhood_leak(corruptible):
    seqs = pd.read_csv(corruptible / "sequence_table.csv", keep_default_na=False)
    D = distance_matrix(seqs["aptamer_rna"].values)
    b = seqs["split_B"].values
    tr = np.flatnonzero(b == "train")
    ex = np.flatnonzero(b == "excluded")
    near = ex[(D[np.ix_(ex, tr)] <= 2).any(axis=1)][0]
    sid = seqs["sequence_id"].iloc[near]
    def leak(m):
        k = m["sequence_id"] == sid
        m.loc[k, "partition"] = "test"
        m.loc[k, "exclusion_reason"] = ""
        return m
    rewrite(corruptible, "B_rna_neighbourhood", leak)
    res = failed(validate.run(corruptible))
    assert res["check"].str.contains("min edit distance").any()


def test_detects_heldout_protein_in_training(corruptible):
    def leak(m):
        i = m.index[m["partition"] == "test"][0]
        m.loc[i, "partition"] = "train"
        return m
    rewrite(corruptible, "C_lopo_Qb", leak)
    res = failed(validate.run(corruptible))
    assert res["check"].str.contains("held-out protein absent").any()


def test_detects_missing_rows(corruptible):
    rewrite(corruptible, "E_wt_distance", lambda m: m.iloc[:-5])
    res = failed(validate.run(corruptible))
    assert res["check"].str.contains("every raw row assigned").any()


def test_detects_replicate_split(corruptible):
    def leak(m):
        g = m[m["replicate_group"] != ""].groupby("replicate_group").filter(lambda x: len(x) > 1)
        i = g.index[0]
        m.loc[i, "partition"] = "val" if m.loc[i, "partition"] != "val" else "test"
        return m
    rewrite(corruptible, "A_rna_site", leak)
    res = failed(validate.run(corruptible))
    assert res["check"].str.contains("replicate group").any()


def test_refuses_to_overwrite_frozen(frozen, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_splits.py"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(Path(make_splits.__file__)), run_name="__main__")
    assert "frozen" in str(e.value)
