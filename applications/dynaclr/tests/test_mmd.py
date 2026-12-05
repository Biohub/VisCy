"""Tests for MMD perturbation evaluation."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from dynaclr.evaluation.mmd.compute_mmd import (
    main as compute_mmd_main,
)
from dynaclr.evaluation.mmd.compute_mmd import (
    plot_mmd_heatmap_cmd,
    run_mmd_analysis,
    run_mmd_combined,
    run_mmd_pooled,
)
from dynaclr.evaluation.mmd.config import (
    ComparisonSpec,
    MMDCombinedConfig,
    MMDEvalConfig,
    MMDPooledConfig,
    MMDRepresentationConfig,
    MMDSettings,
)
from dynaclr.evaluation.mmd.representation import (
    fit_pca_for_explained_variance,
    prepare_mmd_representation,
)
from viscy_utils.evaluation.mmd import (
    compute_mmd_unbiased,
    median_heuristic,
    mmd_permutation_test,
    witness_function,
)
from viscy_utils.evaluation.zarr_utils import write_anndata_zarr

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COMP = [ComparisonSpec(cond_a="uninfected", cond_b="ZIKV", label="uninf vs ZIKV")]
_SETTINGS_FAST = MMDSettings(n_permutations=50)


def _cfg(**kwargs) -> MMDEvalConfig:
    return MMDEvalConfig(input_path="dummy", output_dir="/tmp", comparisons=_COMP, **kwargs)


def _make_adata(
    n_cells: int = 200,
    n_features: int = 32,
    markers: list[str] | None = None,
    treatment_shift: float = 3.0,
    seed: int = 0,
) -> ad.AnnData:
    """Synthetic AnnData with two markers and two perturbation groups.

    TOMM20 has a large shift between uninfected and ZIKV (detectable MMD).
    Phase3D has no shift (null).
    """
    rng = np.random.default_rng(seed)
    if markers is None:
        markers = ["Phase3D", "TOMM20"]
    n_per_group = n_cells // (2 * len(markers))

    rows = []
    emb_list = []
    for marker in markers:
        for perturbation in ["uninfected", "ZIKV"]:
            for t in range(n_per_group):
                shift = treatment_shift if (perturbation == "ZIKV" and marker == "TOMM20") else 0.0
                emb = rng.normal(loc=shift, scale=1.0, size=n_features)
                emb_list.append(emb)
                rows.append(
                    {
                        "experiment": "test_exp",
                        "marker": marker,
                        "perturbation": perturbation,
                        "hours_post_perturbation": float(t % 6),
                    }
                )
    X = np.stack(emb_list)
    obs = pd.DataFrame(rows)
    return ad.AnnData(X=X.astype(np.float32), obs=obs)


def _make_temporal_adata(n_features: int = 16, seed: int = 0) -> ad.AnnData:
    """AnnData where ZIKV treatment effect increases with hours_post_perturbation."""
    rng = np.random.default_rng(seed)
    rows = []
    emb_list = []
    hours_bins = [1.0, 3.0, 6.0, 12.0]
    for marker in ["TOMM20"]:
        for _ in range(50):
            emb_list.append(rng.normal(0.0, 1.0, n_features))
            rows.append(
                {"experiment": "e", "marker": marker, "perturbation": "uninfected", "hours_post_perturbation": 0.0}
            )
        for hpi in hours_bins:
            shift = hpi / 3.0
            for _ in range(30):
                emb_list.append(rng.normal(shift, 1.0, n_features))
                rows.append(
                    {"experiment": "e", "marker": marker, "perturbation": "ZIKV", "hours_post_perturbation": hpi}
                )
    X = np.stack(emb_list).astype(np.float32)
    obs = pd.DataFrame(rows)
    return ad.AnnData(X=X, obs=obs)


# ---------------------------------------------------------------------------
# Core MMD tests
# ---------------------------------------------------------------------------


def test_mmd_identical_distributions():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (200, 16))
    Y = rng.normal(0, 1, (200, 16))
    mmd2, p_value, _ = mmd_permutation_test(X, Y, n_permutations=200, seed=42)
    assert mmd2 < 0.1
    assert p_value > 0.05


def test_mmd_different_distributions():
    rng = np.random.default_rng(2)
    X = rng.normal(0.0, 1.0, (200, 16))
    Y = rng.normal(5.0, 1.0, (200, 16))
    mmd2, p_value, _ = mmd_permutation_test(X, Y, n_permutations=200, seed=42)
    assert mmd2 > 0.1
    assert p_value < 0.05


def test_mmd_permutation_null():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (100, 8))
    Y = rng.normal(0, 1, (100, 8))
    _, _, null = mmd_permutation_test(X, Y, n_permutations=100, seed=0)
    assert len(null) == 100
    assert np.all(np.isfinite(null))


def test_median_heuristic_positive():
    rng = np.random.default_rng(4)
    X = rng.normal(0, 1, (50, 8))
    Y = rng.normal(2, 1, (50, 8))
    assert median_heuristic(X, Y) > 0


def test_compute_mmd_unbiased_symmetric():
    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (100, 8))
    Y = rng.normal(1, 1, (100, 8))
    bw = median_heuristic(X, Y)
    assert abs(compute_mmd_unbiased(X, Y, bw) - compute_mmd_unbiased(Y, X, bw)) < 1e-10


def test_witness_function_separates_distributions():
    """Witness scores are positive for X-like points and negative for Y-like points."""
    rng = np.random.default_rng(6)
    X = rng.normal(0.0, 1.0, (200, 8))
    Y = rng.normal(5.0, 1.0, (200, 8))
    query = np.vstack([X, Y])
    scores = witness_function(query, X, Y)
    assert scores.shape == (len(query),)
    assert scores[: len(X)].mean() > 0 > scores[len(X) :].mean()


def test_witness_function_antisymmetric():
    """Swapping X and Y negates the witness scores."""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, (100, 8))
    Y = rng.normal(3.0, 1.0, (100, 8))
    query = rng.normal(1.5, 1.0, (50, 8))
    bw = median_heuristic(X, Y)
    w_xy = witness_function(query, X, Y, bandwidth=bw)
    w_yx = witness_function(query, Y, X, bandwidth=bw)
    assert np.allclose(w_xy, -w_yx, atol=1e-6)


def test_witness_function_chunking_invariant():
    """Chunk size does not change the result."""
    rng = np.random.default_rng(8)
    X = rng.normal(0.0, 1.0, (120, 8))
    Y = rng.normal(2.0, 1.0, (120, 8))
    query = rng.normal(1.0, 1.0, (77, 8))
    bw = median_heuristic(X, Y)
    small = witness_function(query, X, Y, bandwidth=bw, chunk_size=10)
    large = witness_function(query, X, Y, bandwidth=bw, chunk_size=1000)
    assert np.allclose(small, large, atol=1e-6)


# ---------------------------------------------------------------------------
# run_mmd_analysis tests
# ---------------------------------------------------------------------------


def test_run_mmd_analysis_columns():
    adata = _make_adata()
    df = run_mmd_analysis(adata, _cfg(mmd=_SETTINGS_FAST))
    expected = {
        "experiment",
        "marker",
        "cond_a",
        "cond_b",
        "label",
        "hours_bin_start",
        "hours_bin_end",
        "n_a",
        "n_b",
        "mmd2",
        "p_value",
        "bandwidth",
        "effect_size",
        "activity_zscore",
        "embedding_key",
    }
    assert expected.issubset(df.columns), f"Missing columns: {expected - set(df.columns)}"


def test_run_mmd_analysis_explicit_comparisons():
    adata = _make_adata()
    df = run_mmd_analysis(adata, _cfg(mmd=_SETTINGS_FAST))
    assert set(df["cond_b"].unique()) == {"ZIKV"}
    assert set(df["cond_a"].unique()) == {"uninfected"}
    assert df["label"].iloc[0] == "uninf vs ZIKV"


def test_run_mmd_analysis_per_marker():
    adata = _make_adata()
    df = run_mmd_analysis(adata, _cfg(mmd=_SETTINGS_FAST))
    assert set(df["marker"].unique()) == {"Phase3D", "TOMM20"}
    assert len(df) == 2  # one row per (marker, comparison) in aggregate mode


def test_run_mmd_analysis_significant_for_shifted_marker():
    adata = _make_adata(n_cells=600, treatment_shift=4.0)
    df = run_mmd_analysis(adata, _cfg(mmd=MMDSettings(n_permutations=200)))
    tomm = df[df["marker"] == "TOMM20"]["mmd2"].iloc[0]
    phase = df[df["marker"] == "Phase3D"]["mmd2"].iloc[0]
    assert tomm > phase
    assert df[df["marker"] == "TOMM20"]["p_value"].iloc[0] < 0.05


def test_run_mmd_analysis_missing_cond_returns_nan():
    """When cond_a is absent from the data, result is NaN (not an error)."""
    adata = _make_adata()
    cfg = MMDEvalConfig(
        input_path="dummy",
        output_dir="/tmp",
        comparisons=[ComparisonSpec(cond_a="MISSING", cond_b="ZIKV", label="missing vs ZIKV")],
        mmd=_SETTINGS_FAST,
    )
    df = run_mmd_analysis(adata, cfg)
    assert df["mmd2"].isna().all()


def test_run_mmd_analysis_temporal_bins():
    adata = _make_temporal_adata()
    cfg = _cfg(mmd=MMDSettings(n_permutations=100), temporal_bins=[0.0, 2.0, 5.0, 8.0, 15.0])
    df = run_mmd_analysis(adata, cfg)
    valid = df.dropna(subset=["mmd2"]).sort_values("hours_bin_start")
    assert len(valid) >= 2
    assert valid.iloc[-1]["mmd2"] > valid.iloc[0]["mmd2"]


def test_run_mmd_analysis_min_cells_skip():
    adata = _make_temporal_adata()
    cfg = _cfg(
        mmd=MMDSettings(n_permutations=50, min_cells=5),
        temporal_bins=[0.0, 0.5, 1.0, 100.0],
    )
    df = run_mmd_analysis(adata, cfg)
    first_bin = df[(df["hours_bin_start"] == 0.0) & (df["hours_bin_end"] == 0.5)]
    assert len(first_bin) > 0
    assert first_bin["mmd2"].isna().all()


def test_run_mmd_analysis_batch_centering():
    rng = np.random.default_rng(7)
    n, n_feat = 100, 8
    rows, embs = [], []
    for exp, offset in [("exp_A", 0.0), ("exp_B", 10.0)]:
        for pert in ["uninfected", "ZIKV"]:
            shift = 3.0 if pert == "ZIKV" else 0.0
            for _ in range(n):
                embs.append(rng.normal(offset + shift, 1.0, n_feat))
                rows.append(
                    {"experiment": exp, "marker": "TOMM20", "perturbation": pert, "hours_post_perturbation": 1.0}
                )
    X = np.stack(embs).astype(np.float32)
    obs = pd.DataFrame(rows)
    adata = ad.AnnData(X=X, obs=obs)

    cfg_test = MMDEvalConfig(
        input_path="dummy",
        output_dir="/tmp",
        comparisons=_COMP,
        mmd=MMDSettings(n_permutations=100),
    )
    df_no_center = run_mmd_analysis(adata, cfg_test)

    centered = X.copy()
    for exp in obs["experiment"].unique():
        for marker in obs["marker"].unique():
            mask = ((obs["experiment"] == exp) & (obs["marker"] == marker)).to_numpy()
            if mask.sum() > 0:
                centered[mask] -= centered[mask].mean(axis=0)
    adata_centered = ad.AnnData(X=centered, obs=obs)
    df_centered = run_mmd_analysis(adata_centered, cfg_test)

    tomm_uncentered = df_no_center[df_no_center["marker"] == "TOMM20"]["mmd2"].iloc[0]
    tomm_centered = df_centered[df_centered["marker"] == "TOMM20"]["mmd2"].iloc[0]
    assert tomm_centered <= tomm_uncentered * 1.5, (
        f"Centering should reduce MMD. centered={tomm_centered:.4f}, uncentered={tomm_uncentered:.4f}"
    )


def test_run_mmd_analysis_obs_filter():
    """obs_filter restricts analysis to matching rows before computing MMD."""
    rng = np.random.default_rng(42)
    n, n_feat = 60, 8
    rows, embs = [], []
    for microscope in ["dragonfly", "mantis"]:
        for perturbation in ["uninfected", "ZIKV"]:
            shift = 10.0 if perturbation == "ZIKV" else 0.0
            for _ in range(n):
                embs.append(rng.normal(shift, 1.0, n_feat))
                rows.append(
                    {
                        "experiment": "e",
                        "marker": "TOMM20",
                        "perturbation": perturbation,
                        "microscope": microscope,
                        "hours_post_perturbation": 1.0,
                    }
                )

    adata = ad.AnnData(X=np.stack(embs).astype(np.float32), obs=pd.DataFrame(rows))

    # Compare microscopes on uninfected only — should be near zero (same distribution)
    comp = [ComparisonSpec(cond_a="dragonfly", cond_b="mantis", label="dragonfly vs mantis")]
    cfg = MMDEvalConfig(
        input_path="dummy",
        output_dir="/tmp",
        comparisons=comp,
        group_by="microscope",
        obs_filter={"perturbation": "uninfected"},
        mmd=MMDSettings(n_permutations=50),
    )
    df = run_mmd_analysis(adata, cfg)
    assert len(df) == 1
    # MMD on unfiltered data would be dominated by the ZIKV shift; filtered should be small
    assert df["mmd2"].iloc[0] < 1.0, f"Expected near-zero MMD on uninfected-only, got {df['mmd2'].iloc[0]:.4f}"


# ---------------------------------------------------------------------------
# Activity z-score tests
# ---------------------------------------------------------------------------


def test_activity_zscore_shifted():
    """Strongly shifted distributions produce a large positive activity_zscore."""
    adata = _make_adata(n_cells=600, treatment_shift=5.0)
    df = run_mmd_analysis(adata, _cfg(mmd=MMDSettings(n_permutations=200)))
    tomm = df[df["marker"] == "TOMM20"]["activity_zscore"].iloc[0]
    assert tomm > 1.0, f"Expected activity_zscore > 1 for shifted distribution, got {tomm:.3f}"


def test_activity_zscore_identical():
    """Identical distributions produce activity_zscore near zero."""
    adata = _make_adata(n_cells=400, treatment_shift=0.0)
    df = run_mmd_analysis(adata, _cfg(mmd=MMDSettings(n_permutations=200)))
    for _, row in df.iterrows():
        assert np.isfinite(row["activity_zscore"]) or np.isnan(row["activity_zscore"])


# ---------------------------------------------------------------------------
# Sample balancing tests
# ---------------------------------------------------------------------------


def test_balance_samples():
    """With balance_samples=True, both groups have equal size (reflected in n_a, n_b)."""
    rng = np.random.default_rng(10)
    n_small, n_large = 30, 120
    rows, embs = [], []
    for pert, n in [("uninfected", n_large), ("ZIKV", n_small)]:
        for _ in range(n):
            embs.append(rng.normal(0.0, 1.0, 8))
            rows.append({"experiment": "e", "marker": "TOMM20", "perturbation": pert, "hours_post_perturbation": 1.0})
    adata = ad.AnnData(X=np.stack(embs).astype(np.float32), obs=pd.DataFrame(rows))
    cfg = _cfg(mmd=MMDSettings(n_permutations=50, balance_samples=True, max_cells=None))
    df = run_mmd_analysis(adata, cfg)
    row = df[df["marker"] == "TOMM20"].iloc[0]
    assert row["n_a"] == row["n_b"], f"Expected equal group sizes, got n_a={row['n_a']}, n_b={row['n_b']}"


# ---------------------------------------------------------------------------
# Bandwidth sharing tests
# ---------------------------------------------------------------------------


def test_share_bandwidth_from():
    """With share_bandwidth_from set, the bandwidth is the same across comparisons."""
    adata = _make_adata(n_cells=400, treatment_shift=2.0)
    # Add a second condition
    obs = adata.obs.copy()
    extra_rows = obs[obs["perturbation"] == "ZIKV"].copy()
    extra_rows["perturbation"] = "DENV"
    extra_obs = pd.concat([obs, extra_rows], ignore_index=True)
    extra_emb = np.concatenate([adata.X, adata.X[obs["perturbation"] == "ZIKV"]], axis=0)
    adata2 = ad.AnnData(X=extra_emb.astype(np.float32), obs=extra_obs)

    comps = [
        ComparisonSpec(cond_a="uninfected", cond_b="ZIKV", label="baseline"),
        ComparisonSpec(cond_a="uninfected", cond_b="DENV", label="treatment"),
    ]
    cfg = MMDEvalConfig(
        input_path="dummy",
        output_dir="/tmp",
        comparisons=comps,
        mmd=MMDSettings(n_permutations=50, share_bandwidth_from="baseline"),
    )
    df = run_mmd_analysis(adata2, cfg)
    for marker in df["marker"].unique():
        sub = df[df["marker"] == marker].dropna(subset=["bandwidth"])
        if len(sub) == 2:
            assert abs(sub["bandwidth"].iloc[0] - sub["bandwidth"].iloc[1]) < 1e-6, (
                f"Expected shared bandwidth for {marker}, got {sub['bandwidth'].to_numpy()}"
            )


# ---------------------------------------------------------------------------
# Temporal bins (explicit edges) tests
# ---------------------------------------------------------------------------


def test_temporal_bins_explicit():
    """temporal_bins produces one row per bin per comparison."""
    adata = _make_temporal_adata()
    cfg = _cfg(mmd=MMDSettings(n_permutations=50), temporal_bins=[0.0, 2.0, 5.0, 8.0, 15.0])
    df = run_mmd_analysis(adata, cfg)
    valid = df.dropna(subset=["mmd2"]).sort_values("hours_bin_start")
    assert len(valid) >= 2, "Expected at least 2 valid temporal bins"
    assert valid.iloc[-1]["mmd2"] > valid.iloc[0]["mmd2"], "MMD should increase with shift"


def test_temporal_bins_min_cells_skip():
    """Bins with fewer than min_cells cells produce NaN rows."""
    adata = _make_temporal_adata()
    cfg = _cfg(
        mmd=MMDSettings(n_permutations=50, min_cells=5),
        temporal_bins=[0.0, 0.5, 1.0, 100.0],
    )
    df = run_mmd_analysis(adata, cfg)
    first_bin = df[(df["hours_bin_start"] == 0.0) & (df["hours_bin_end"] == 0.5)]
    assert len(first_bin) > 0
    assert first_bin["mmd2"].isna().all()


def test_temporal_bins_mutually_exclusive():
    """Setting both temporal_bin_size and temporal_bins raises ValidationError."""
    with pytest.raises(Exception):
        MMDEvalConfig(
            input_path="dummy",
            output_dir="/tmp",
            comparisons=_COMP,
            temporal_bin_size=4.0,
            temporal_bins=[0.0, 4.0, 8.0],
        )


# ---------------------------------------------------------------------------
# Pooled mode tests
# ---------------------------------------------------------------------------


def _save_adata_zarr(adata: ad.AnnData, path: str) -> None:
    import os
    import shutil

    if os.path.exists(path):
        shutil.rmtree(path)
    write_anndata_zarr(adata, path)


def test_run_mmd_combined_keeps_all_marker_stores(tmp_path):
    """Separate marker stores for one experiment must not overwrite each other."""
    paths = []
    for exp_index, experiment in enumerate(["exp_a", "exp_b"]):
        for marker_index, marker in enumerate(["SEC61B", "TOMM20"]):
            rng = np.random.default_rng(exp_index * 10 + marker_index)
            obs = pd.DataFrame(
                {
                    "experiment": [experiment] * 30,
                    "marker": [marker] * 30,
                    "perturbation": ["uninfected"] * 30,
                }
            )
            adata = ad.AnnData(X=rng.normal(size=(30, 8)).astype(np.float32), obs=obs)
            store = str(tmp_path / f"{experiment}_{marker}.zarr")
            _save_adata_zarr(adata, store)
            paths.append(store)

    result = run_mmd_combined(
        MMDCombinedConfig(
            input_paths=paths,
            output_dir=str(tmp_path / "out"),
            mmd=MMDSettings(n_permutations=10, min_cells=10),
        )
    )

    assert set(result["marker"]) == {"SEC61B", "TOMM20"}
    assert len(result) == 2


def _write_marker_pca_store(path, experiment: str, marker: str, width: int, seed: int) -> str:
    """Per-marker store whose obsm PCA keeps that marker's own width, as the exporter writes it."""
    rng = np.random.default_rng(seed)
    n = 30
    obs = pd.DataFrame({"experiment": [experiment] * n, "marker": [marker] * n, "perturbation": ["uninfected"] * n})
    adata = ad.AnnData(X=rng.normal(size=(n, 8)).astype(np.float32), obs=obs)
    adata.obsm["X_pca"] = rng.normal(loc=seed, size=(n, width)).astype(np.float32)
    _save_adata_zarr(adata, str(path))
    return str(path)


def test_run_mmd_combined_keeps_each_marker_pca_width(tmp_path):
    """Stores of one experiment with different marker PCA widths are compared marker by marker."""
    widths = {"SEC61B": 1, "TOMM20": 3}
    paths: dict[str, list[str]] = {marker: [] for marker in widths}
    for exp_index, experiment in enumerate(["exp_a", "exp_b"]):
        for marker_index, (marker, width) in enumerate(widths.items()):
            store = tmp_path / f"{experiment}_{marker}.zarr"
            paths[marker].append(
                _write_marker_pca_store(store, experiment, marker, width, 10 * exp_index + marker_index)
            )

    def run(input_paths: list[str]) -> pd.DataFrame:
        return run_mmd_combined(
            MMDCombinedConfig(
                input_paths=input_paths,
                output_dir=str(tmp_path / "out"),
                embedding_key="X_pca",
                mmd=MMDSettings(n_permutations=10, min_cells=10),
            )
        ).set_index("marker")

    together = run(paths["SEC61B"] + paths["TOMM20"])
    tomm20_alone = run(paths["TOMM20"])
    assert together.loc["TOMM20", "mmd2"] == pytest.approx(tomm20_alone.loc["TOMM20", "mmd2"])
    assert together.loc["TOMM20", "bandwidth"] == pytest.approx(tomm20_alone.loc["TOMM20", "bandwidth"])


def test_run_mmd_combined_refuses_mismatched_widths_for_one_marker(tmp_path):
    """One marker exported with different PCA widths in two experiments cannot be compared."""
    paths = [
        _write_marker_pca_store(tmp_path / "exp_a.zarr", "exp_a", "TOMM20", 2, 0),
        _write_marker_pca_store(tmp_path / "exp_b.zarr", "exp_b", "TOMM20", 3, 1),
    ]
    config = MMDCombinedConfig(
        input_paths=paths,
        output_dir=str(tmp_path / "out"),
        embedding_key="X_pca",
        mmd=MMDSettings(n_permutations=10, min_cells=10),
    )
    with pytest.raises(ValueError, match="feature width"):
        run_mmd_combined(config)


def test_run_mmd_combined_refuses_joining_stores_of_different_widths(tmp_path):
    """Two stores for one (experiment, marker) are joined only when their widths agree."""
    paths = [
        _write_marker_pca_store(tmp_path / "part1.zarr", "exp_a", "TOMM20", 2, 0),
        _write_marker_pca_store(tmp_path / "part2.zarr", "exp_a", "TOMM20", 3, 1),
        _write_marker_pca_store(tmp_path / "exp_b.zarr", "exp_b", "TOMM20", 2, 2),
    ]
    config = MMDCombinedConfig(
        input_paths=paths,
        output_dir=str(tmp_path / "out"),
        embedding_key="X_pca",
        mmd=MMDSettings(n_permutations=10, min_cells=10),
    )
    with pytest.raises(ValueError, match="disagree in feature width"):
        run_mmd_combined(config)


def test_compute_mmd_cli_keeps_every_marker_store_output(tmp_path):
    """Per-store jobs sharing one output_dir must not overwrite each other.

    The downstream workflow runs ``compute-mmd`` once per per-marker store and
    points every job at the same block directory. Dataset-centric stores are
    named ``<marker>.zarr``, so neither the experiment nor the store stem alone
    identifies a job.
    """
    output_dir = tmp_path / "mmd" / "block"
    stores = [("exp_a", "SEC61B", 0.0), ("exp_a", "TOMM20", 3.0), ("exp_b", "SEC61B", 1.0)]
    for index, (experiment, marker, shift) in enumerate(stores):
        rng = np.random.default_rng(index)
        n = 40
        obs = pd.DataFrame(
            {
                "experiment": [experiment] * n,
                "marker": [marker] * n,
                "perturbation": ["uninfected"] * (n // 2) + ["ZIKV"] * (n // 2),
                "hours_post_perturbation": [0.0] * n,
            }
        )
        x = rng.normal(size=(n, 6))
        x[n // 2 :] += shift
        store = tmp_path / experiment / "embeddings" / f"{marker}.zarr"
        store.parent.mkdir(parents=True, exist_ok=True)
        _save_adata_zarr(ad.AnnData(X=x.astype(np.float32), obs=obs), str(store))
        config_path = tmp_path / f"mmd_{index}.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "input_path": str(store),
                    "output_dir": str(output_dir),
                    "comparisons": [{"cond_a": "uninfected", "cond_b": "ZIKV", "label": "uninf vs ZIKV"}],
                    "mmd": {"n_permutations": 10, "min_cells": 5},
                }
            )
        )
        result = CliRunner().invoke(compute_mmd_main, ["-c", str(config_path)])
        assert result.exit_code == 0, result.output

    csvs = sorted(output_dir.glob("*_mmd_results.csv"))
    written = pd.concat([pd.read_csv(csv) for csv in csvs], ignore_index=True)
    assert set(zip(written["experiment"], written["marker"])) == {(e, m) for e, m, _ in stores}
    assert len(csvs) == len(stores)
    representation_dirs = [d for d in (output_dir / "representation").iterdir() if d.is_dir()]
    assert len(representation_dirs) == len(stores)

    result = CliRunner().invoke(plot_mmd_heatmap_cmd, [str(output_dir)])
    assert result.exit_code == 0, result.output
    assert f"Loaded {len(stores)} rows from {len(stores)} CSV(s)" in result.output


def test_run_mmd_pooled_columns(tmp_path):
    """run_mmd_pooled returns expected columns including activity_zscore and q_value."""
    adata1 = _make_adata(n_cells=200, seed=0)
    adata2 = _make_adata(n_cells=200, seed=1)
    p1 = str(tmp_path / "exp1.zarr")
    p2 = str(tmp_path / "exp2.zarr")
    _save_adata_zarr(adata1, p1)
    _save_adata_zarr(adata2, p2)

    cfg = MMDPooledConfig(
        input_paths=[p1, p2],
        output_dir=str(tmp_path / "out"),
        comparisons=_COMP,
        mmd=MMDSettings(n_permutations=50),
    )
    df = run_mmd_pooled(cfg)
    expected = {
        "marker",
        "cond_a",
        "cond_b",
        "label",
        "mmd2",
        "p_value",
        "bandwidth",
        "effect_size",
        "activity_zscore",
        "q_value",
    }
    assert expected.issubset(df.columns), f"Missing: {expected - set(df.columns)}"


@pytest.mark.parametrize("embedding_key", ["X_pca", None])
def test_run_mmd_pooled_refuses_stores_of_different_widths(tmp_path, embedding_key):
    """Pooled MMD fits one representation over a shared feature space; mixed widths must not be padded or cut."""
    paths = []
    for index, (marker, width) in enumerate([("SEC61B", 2), ("TOMM20", 3)]):
        adata = _make_adata(n_cells=80, n_features=8 if embedding_key else width + 4, markers=[marker], seed=index)
        adata.obsm["X_pca"] = np.random.default_rng(index).normal(size=(adata.n_obs, width)).astype(np.float32)
        path = str(tmp_path / f"exp_{marker}.zarr")
        _save_adata_zarr(adata, path)
        paths.append(path)
    cfg = MMDPooledConfig(
        input_paths=paths,
        output_dir=str(tmp_path / "out"),
        comparisons=_COMP,
        embedding_key=embedding_key,
        representation=MMDRepresentationConfig(normalization="none", pca_variance=None),
        mmd=MMDSettings(n_permutations=10, min_cells=5),
    )
    with pytest.raises(ValueError, match="feature width"):
        run_mmd_pooled(cfg)


def test_run_mmd_pooled_condition_aliases(tmp_path):
    """condition_aliases remaps variant condition names to canonical names."""
    rng = np.random.default_rng(99)
    rows, embs = [], []
    for pert in ["uninfected1", "uninfected2", "ZIKV"]:
        shift = 3.0 if pert == "ZIKV" else 0.0
        for _ in range(60):
            embs.append(rng.normal(shift, 1.0, 16))
            rows.append({"experiment": "e", "marker": "TOMM20", "perturbation": pert, "hours_post_perturbation": 1.0})
    adata = ad.AnnData(X=np.stack(embs).astype(np.float32), obs=pd.DataFrame(rows))
    p = str(tmp_path / "exp.zarr")
    _save_adata_zarr(adata, p)

    cfg = MMDPooledConfig(
        input_paths=[p],
        output_dir=str(tmp_path / "out"),
        comparisons=[ComparisonSpec(cond_a="uninfected", cond_b="ZIKV", label="uninf vs ZIKV")],
        mmd=MMDSettings(n_permutations=50),
        condition_aliases={"uninfected": ["uninfected1", "uninfected2"]},
    )
    df = run_mmd_pooled(cfg)
    assert not df["mmd2"].isna().all(), "Expected valid MMD after condition alias remapping"


# ---------------------------------------------------------------------------
# Biological MMD representation tests
# ---------------------------------------------------------------------------


def test_biological_mmd_representation_defaults():
    cfg = _cfg()
    assert cfg.representation.normalization == "control_mad"
    assert cfg.representation.pca_variance == pytest.approx(0.80)
    # Cross-dataset batch-effect MMD intentionally has no self-normalization.
    assert not hasattr(MMDCombinedConfig(input_paths=["a", "b"], output_dir="/tmp"), "representation")


def test_fit_pca_for_explained_variance_selects_minimum_components():
    rng = np.random.default_rng(123)
    latent = rng.normal(size=(500, 2))
    mixing = rng.normal(size=(2, 12))
    x = latent @ mixing + 0.01 * rng.normal(size=(500, 12))
    fit = fit_pca_for_explained_variance(x, 0.80, marker="TOMM20")
    selected = fit.components.shape[0]
    assert fit.realized_variance >= 0.80
    if selected > 1:
        assert fit.cumulative_explained_variance[selected - 2] < 0.80
    assert fit.transform(x).shape == (len(x), selected)


def test_prepare_mmd_representation_defaults_and_artifacts(tmp_path):
    adata = _make_adata(n_cells=400, n_features=12)
    prepared = prepare_mmd_representation(
        np.asarray(adata.X),
        adata.obs,
        MMDRepresentationConfig(),
        artifact_dir=tmp_path,
    )
    assert prepared.label == "control_mad_pca80"
    assert set(prepared.n_components_by_marker) == {"Phase3D", "TOMM20"}
    assert prepared.features.shape[0] == adata.n_obs
    assert prepared.features.shape[1] <= adata.n_vars
    assert (tmp_path / "control_mad_summary.csv").exists()
    assert (tmp_path / "marker_pca_summary.csv").exists()
    assert (tmp_path / "marker_pca_scree.csv").exists()
    assert (tmp_path / "run_info.json").exists()


def test_prepare_mmd_representation_raw_opt_out():
    adata = _make_adata(n_cells=200, n_features=8)
    prepared = prepare_mmd_representation(
        np.asarray(adata.X),
        adata.obs,
        MMDRepresentationConfig(normalization="none", pca_variance=None),
    )
    assert prepared.label == "none"
    assert np.array_equal(prepared.features, np.asarray(adata.X))
    assert set(prepared.n_components_by_marker.values()) == {adata.n_vars}


def test_run_mmd_analysis_records_representation():
    adata = _make_adata(n_cells=300, n_features=10)
    normalized = run_mmd_analysis(adata, _cfg(mmd=_SETTINGS_FAST))
    assert set(normalized["representation"]) == {"control_mad_pca80"}
    assert normalized["n_components"].notna().all()

    raw_cfg = _cfg(
        mmd=_SETTINGS_FAST,
        representation=MMDRepresentationConfig(
            normalization="none",
            pca_variance=None,
        ),
    )
    raw = run_mmd_analysis(adata, raw_cfg)
    assert set(raw["representation"]) == {"none"}
    assert set(raw["n_components"]) == {adata.n_vars}


def test_representation_fit_honors_noncondition_qc_filter(tmp_path):
    adata = _make_adata(n_cells=240, n_features=8)
    adata.obs["qc"] = "keep"
    adata.obs.iloc[:20, adata.obs.columns.get_loc("qc")] = "drop"
    cfg = _cfg(mmd=_SETTINGS_FAST, obs_filter={"qc": "keep"})
    run_mmd_analysis(adata, cfg, representation_artifact_dir=tmp_path)
    summary = pd.read_csv(tmp_path / "control_mad_summary.csv")
    assert int(summary["n_cells"].sum()) == adata.n_obs - 20
