"""Tests for Zatom-2 (V) 10-epoch rebuttal continuation configs and summarizer."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_DIR = _REPO_ROOT / "models" / "zatom2" / "configs"
_SUMMARIZER_PATH = _REPO_ROOT / "scripts" / "summarize_rebuttal_v_continuations.py"


def _load_summarizer():
    spec = importlib.util.spec_from_file_location(
        "summarize_rebuttal_v_continuations", _SUMMARIZER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("experiment_name", "expected_leq_weight"),
    [
        ("paper-rebuttal-v-cont10-mat10-1-1", 0.1),
        ("paper-rebuttal-v-cont10-no-leq-mat10-1-1", 0.0),
    ],
)
def test_rebuttal_continuation_hydra_configs_compose(
    monkeypatch: pytest.MonkeyPatch,
    experiment_name: str,
    expected_leq_weight: float,
) -> None:
    """Verify both 10-epoch Zatom-2 (V) continuation configs resolve exact loss weights."""
    monkeypatch.setenv("PROJECT_ROOT", str(_REPO_ROOT))
    with initialize_config_dir(version_base="1.3", config_dir=str(_CONFIG_DIR)):
        cfg = compose(
            config_name="train",
            overrides=[f"experiment={experiment_name}"],
        )

    assert cfg.datasets.max_num_tokens == 3584
    assert cfg.trainer.max_epochs == 90
    assert cfg.trainer.n_examples_per_epoch == 4_996_604
    assert cfg.trainer.checkpoint_every_n_epochs == 1
    assert cfg.trainer.checkpoint_every_n_steps == 250
    assert cfg.trainer.log_shared_backbone_gradient_cosines is False

    mat_loss = cfg.trainer.loss.material_geometry_loss
    assert mat_loss.fractional_coord_weight == pytest.approx(10.0)
    assert mat_loss.lattice_lengths_weight == pytest.approx(1.0)
    assert mat_loss.lattice_angles_weight == pytest.approx(1.0)

    prop_loss = cfg.trainer.loss.atomistic_property_loss
    assert prop_loss._target_ == "nucleus.metrics.losses.AtomisticPropertyLoss"
    assert prop_loss.warmup_steps == 0
    assert prop_loss.energy_weight == pytest.approx(0.1)
    assert prop_loss.force_weight == pytest.approx(0.3)
    assert prop_loss.latent_equivariance_weight == pytest.approx(expected_leq_weight)

    # Keep head architecture identical to Zatom-2 (V) for warm optimizer resume.
    prop_head = cfg.model.net.diffusion_module.atomistic_property_head
    assert prop_head.enabled is True
    assert prop_head.latent_equivariance.enabled is True
    assert cfg.trainer.find_unused_parameters is (expected_leq_weight == 0.0)
    assert (
        cfg.datasets.global_transform_args.mean_force_norm_conditioning_probability
        == pytest.approx(0.8)
    )


def test_summarize_table9_directory_computes_median_and_outlier_shares(
    tmp_path: Path,
) -> None:
    """Verify OMat24/OMol25 Table 9 and Appendix E.1 outlier statistics."""
    mod = _load_summarizer()
    ep_dir = tmp_path / "epoch-0089"
    omat_cfg2 = ep_dir / "omat24_sp_cfg2"
    omat_nocfg = ep_dir / "omat24_sp_nocfg"
    omol_cfg2 = ep_dir / "omol25_sp_cfg2"
    for d in (omat_cfg2, omat_nocfg, omol_cfg2):
        d.mkdir(parents=True)

    (omat_cfg2 / "metrics.json").write_text(
        json.dumps(
            {
                "evaluation": {"num_samples": 4},
                "structure_prediction": {
                    "material_match_rate_top1": 0.45,
                    "material_normalized_rms_dist_median_top1": 0.22,
                },
                "uma": {"uma_mean_force_norm_mean": 4.0},
                "force_consistency": {"mae_eV_per_angstrom": 3.0, "auroc": 0.72},
            }
        )
    )
    with (omat_cfg2 / "uma_force_consistency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "uma_mean_force_norm_eV_per_angstrom",
                "absolute_error_eV_per_angstrom",
            ],
        )
        writer.writeheader()
        for f_norm, err in [(1.0, 0.5), (2.0, 1.5), (3.0, 2.5), (15.0, 14.5)]:
            writer.writerow(
                {
                    "uma_mean_force_norm_eV_per_angstrom": f_norm,
                    "absolute_error_eV_per_angstrom": err,
                }
            )

    (omat_nocfg / "metrics.json").write_text(
        json.dumps(
            {
                "evaluation": {"num_samples": 4},
                "structure_prediction": {"material_match_rate_top1": 0.40},
                "force_consistency": {"mae_eV_per_angstrom": 51.0},
            }
        )
    )
    with (omat_nocfg / "uma_force_consistency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "uma_mean_force_norm_eV_per_angstrom",
                "absolute_error_eV_per_angstrom",
            ],
        )
        writer.writeheader()
        for f_norm, err in [(1.0, 1.0), (1.0, 1.0), (12.0, 12.0), (190.0, 190.0)]:
            writer.writerow(
                {
                    "uma_mean_force_norm_eV_per_angstrom": f_norm,
                    "absolute_error_eV_per_angstrom": err,
                }
            )

    (omol_cfg2 / "metrics.json").write_text(
        json.dumps(
            {
                "evaluation": {"num_samples": 4},
                "structure_prediction": {
                    "molecule_best_rmsd_mean_top1": 1.70,
                    "molecule_best_rmsd_median_top1": 1.65,
                },
                "uma": {"uma_mean_force_norm_mean": 2.0},
                "force_consistency": {"mae_eV_per_angstrom": 0.65, "auroc": 0.80},
            }
        )
    )

    summary = mod.summarize_table9_directory(tmp_path)
    ckpt_summary = summary["checkpoints"]["epoch-0089"]
    assert ckpt_summary["omat24_cfg2"]["match_rate"] == pytest.approx(0.45)
    assert ckpt_summary["omat24_cfg2"]["median_mean_force_norm"] == pytest.approx(2.5)
    assert ckpt_summary["omat24_cfg2"]["target_median_ae"] == pytest.approx(2.0)

    nocfg = ckpt_summary["omat24_nocfg"]
    assert nocfg["target_median_ae"] == pytest.approx(6.5)
    assert nocfg["pct_gt_10"] == pytest.approx(0.5)
    assert nocfg["count_gt_100"] == 1
    assert nocfg["share_gt_100"] == pytest.approx(190.0 / 204.0)
    assert (tmp_path / "table9_continuation_summary.md").is_file()


def test_select_best_scope_checkpoint_applies_frozen_tiebreak_rule(
    tmp_path: Path,
) -> None:
    """Verify SCOPe checkpoint selection: designability DESC, nearest-train TM ASC, step ASC."""
    mod = _load_summarizer()
    ckpt_a = tmp_path / "step-00120000.ckpt"
    ckpt_b = tmp_path / "step-00130000.ckpt"
    ckpt_c = tmp_path / "step-00140000.ckpt"
    ckpt_ep = tmp_path / "epoch-0090.ckpt"
    ckpt_incomplete = tmp_path / "step-00150000.ckpt"
    for p in (ckpt_a, ckpt_b, ckpt_c, ckpt_ep, ckpt_incomplete):
        p.write_bytes(b"ckpt")

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    out_c = tmp_path / "out_c"
    out_ep = tmp_path / "out_ep"
    for d in (out_a, out_b, out_c, out_ep):
        d.mkdir()

    summary_csv = tmp_path / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "ckpt_path",
                "output_root",
                "complete",
                "n_backbones",
                "designability",
                "mean_min_scRMSD",
            ],
        )
        writer.writeheader()
        # ckpt_a and ckpt_b tie on designability (0.9375); ckpt_b has lower nearest_train_tm!
        writer.writerow(
            {
                "step": "120000",
                "ckpt_path": str(ckpt_a),
                "output_root": str(out_a),
                "complete": "1",
                "n_backbones": "96",
                "designability": "0.9375",
                "mean_min_scRMSD": "0.95",
            }
        )
        writer.writerow(
            {
                "step": "130000",
                "ckpt_path": str(ckpt_b),
                "output_root": str(out_b),
                "complete": "1",
                "n_backbones": "96",
                "designability": "0.9375",
                "mean_min_scRMSD": "0.92",
            }
        )
        writer.writerow(
            {
                "step": "140000",
                "ckpt_path": str(ckpt_c),
                "output_root": str(out_c),
                "complete": "1",
                "n_backbones": "96",
                "designability": "0.9375",
                "mean_min_scRMSD": "0.91",
            }
        )
        writer.writerow(
            {
                "step": "90",
                "ckpt_path": str(ckpt_ep),
                "output_root": str(out_ep),
                "complete": "1",
                "n_backbones": "96",
                "designability": "0.9375",
                "mean_min_scRMSD": "0.90",
            }
        )
        writer.writerow(
            {
                "step": "150000",
                "ckpt_path": str(ckpt_incomplete),
                "output_root": str(tmp_path / "out_inc"),
                "complete": "0",
                "n_backbones": "96",
                "designability": "0.9896",
                "mean_min_scRMSD": "0.80",
            }
        )

    paper_csv = tmp_path / "paper_metrics.csv"
    with paper_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["checkpoint", "output_root", "mean_nearest_train_tm"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "checkpoint": str(ckpt_a),
                "output_root": str(out_a),
                "mean_nearest_train_tm": "0.610",
            }
        )
        # ckpt_b and ckpt_c tie on both designability and mean_nearest_train_tm (0.585),
        # so earlier step (ckpt_b = 130000 < 140000) must win!
        writer.writerow(
            {
                "checkpoint": str(ckpt_b),
                "output_root": str(out_b),
                "mean_nearest_train_tm": "0.585",
            }
        )
        writer.writerow(
            {
                "checkpoint": str(ckpt_c),
                "output_root": str(out_c),
                "mean_nearest_train_tm": "0.585",
            }
        )
        writer.writerow(
            {
                "checkpoint": str(ckpt_ep),
                "output_root": str(out_ep),
                "mean_nearest_train_tm": "0.585",
            }
        )

    out_json = tmp_path / "selected.json"
    result = mod.select_best_scope_checkpoint(summary_csv, paper_csv, out_json)
    assert result["selected"]["checkpoint"] == str(ckpt_b.resolve())
    assert result["candidates"][2]["checkpoint"] == str(ckpt_ep.resolve())
    assert out_json.is_file()


def test_summarize_scope_3seed_results_aggregates_sample_std_and_bins(
    tmp_path: Path,
) -> None:
    """Verify 3-seed SCOPe aggregation uses ddof=1 sample std and computes length bins."""
    mod = _load_summarizer()
    repeats_root = tmp_path / "repeats"
    out_dir = tmp_path / "summary"

    rates = {42: 0.90, 43: 0.92, 44: 0.94}
    for seed, rate in rates.items():
        tag_dir = repeats_root / f"demo_model_id_samplingseed{seed}"
        pm_dir = tag_dir / "paper_metrics"
        pm_dir.mkdir(parents=True)
        with (pm_dir / "advanced_metrics_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "designability_best_of_8_rate",
                    "designability_per_sequence_success_rate",
                    "diversity_best_of_8_n_clusters_at_0_5",
                    "novelty_best_of_8_novel_rate_max_tm_geo_lt_0_5",
                    "novelty_best_of_8_novel_rate_max_tm_avg_lt_0_5",
                    "novelty_best_of_8_novel_rate_max_tm_lt_0_5",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "designability_best_of_8_rate": str(rate),
                    "designability_per_sequence_success_rate": "0.70",
                    "diversity_best_of_8_n_clusters_at_0_5": "550",
                    "novelty_best_of_8_novel_rate_max_tm_geo_lt_0_5": "0.10",
                    "novelty_best_of_8_novel_rate_max_tm_avg_lt_0_5": "0.08",
                    "novelty_best_of_8_novel_rate_max_tm_lt_0_5": "0.20",
                }
            )
        (tag_dir / "self_consistency_details.json").write_text(
            json.dumps(
                {
                    "per_backbone": [
                        {"length": 60, "min_scRMSD": 0.8},
                        {
                            "sample": "inputs_scope_len110_001_0_model_0",
                            "min_scRMSD": 1.2,
                        },
                    ]
                }
            )
        )

    agg = mod.summarize_scope_3seed_results(
        model_key="demo_model",
        repeats_root=repeats_root,
        summary_out_dir=out_dir,
        seeds=(42, 43, 44),
        cohorts=("id",),
    )
    id_stats = agg["cohorts"]["id"]["stats"]
    # Values [90.0, 92.0, 94.0] -> mean 92.0, sample std (ddof=1) = 2.0
    assert id_stats["designability_pct"]["mean"] == pytest.approx(92.0)
    assert id_stats["designability_pct"]["std"] == pytest.approx(2.0)
    assert id_stats["designability_lt_1p0_pct"]["mean"] == pytest.approx(50.0)
    assert id_stats["designability_bin_50_88_pct"]["mean"] == pytest.approx(100.0)
    assert id_stats["designability_bin_89_128_pct"]["mean"] == pytest.approx(100.0)
    assert (out_dir / "scope_3seed_summary.md").is_file()
