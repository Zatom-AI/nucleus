"""Missing scores, sequence selection and budgets in SPINDR metric exports."""

import json

import pytest

pytest.importorskip("gemmi")

from scripts.spindr_metrics.collect_metrics import collect_cohort
from scripts.spindr_metrics.score_ligand_pose import summarize, validate_layout


def tables():
    cohort = dict(model="model", method="LigandMPNN", optimizer_step="100")
    backbone = dict(cohort, sample_key="sample")
    candidates = [
        dict(
            backbone,
            seq_index=str(i),
            source_record="record.json",
            scrmsd_A=str(rmsd),
            ligand_pose_rmsd_A=pose,
            ligand_pose_status="ok",
        )
        for i, (rmsd, pose) in enumerate([(1.0, 5.0), (2.0, 0.5)])
    ]
    return candidates, [backbone], [cohort]


def test_best_protein_and_best_ligand_are_separate_candidates():
    rows, bb, cc = tables()
    backbones, cohorts = summarize(rows, bb, cc)
    assert backbones[0]["best_protein_seq_index"] == "0"
    assert backbones[0]["best_ligand_pose_seq_index"] == "1"
    assert cohorts[0]["mean_ligand_pose_rmsd_at_best_protein_A"] == 5.0
    assert cohorts[0]["mean_min_ligand_pose_rmsd_A"] == 0.5
    assert cohorts[0]["mean_all_candidate_ligand_pose_rmsd_A"] == 2.75


def test_failed_scores_remain_undefined_and_counted():
    rows, bb, cc = tables()
    for row in rows:
        row.update(scrmsd_A="", ligand_pose_rmsd_A=None, ligand_pose_status="failed")
    backbones, cohorts = summarize(rows, bb, cc)
    assert backbones[0]["best_protein_seq_index"] is None
    assert cohorts[0]["mean_ligand_pose_rmsd_at_best_protein_A"] is None
    assert cohorts[0]["mean_all_candidate_ligand_pose_rmsd_A"] is None
    assert cohorts[0]["ligand_pose_failed_candidates"] == 2
    assert cohorts[0]["ligand_pose_complete_backbones"] == 0


def test_missing_and_duplicate_candidate_budgets_are_rejected():
    rows, bb, cc = tables()
    validate_layout(rows, bb, cc, 1, 2)
    for bad in [rows[:1], rows + [rows[0]]]:
        with pytest.raises(ValueError, match="candidate indices"):
            validate_layout(bad, bb, cc, 1, 2)
    with pytest.raises(ValueError, match="backbone count"):
        validate_layout(rows, bb, cc, 2, 2)
    with pytest.raises(ValueError, match="unique cohorts"):
        validate_layout(rows, bb, cc + cc, 1, 2)


def test_collector_keeps_failure_denominator_and_native_interface_means(tmp_path):
    directory = tmp_path / "eval"
    (directory / "per_sample").mkdir(parents=True)
    structure = tmp_path / "fold.cif"
    structure.write_text("test placeholder")
    manifest = {}
    for index, rmsd, iptm, ipsae in [(0, 1.0, 0.8, 0.2), (1, None, None, None)]:
        key = f"sample{index}"
        manifest[key] = dict(
            sample_key=key, target_example_id=key, smiles="CC", protein_length=3
        )
        record = dict(
            manifest[key],
            num_sequences=1,
            sequence_method="direct_generated",
            min_scrmsd_A=rmsd,
            designable_lt_1_5A=index == 0,
            designable_lt_2_0A=index == 0,
            refolds=[
                dict(
                    seq_index=0,
                    sequence="AAA",
                    scrmsd_A=rmsd,
                    iptm=iptm,
                    ipsae2=ipsae,
                    ipsae2_A_to_L=ipsae,
                    refold_cif=str(structure),
                )
            ],
        )
        (directory / "per_sample" / f"{key}.json").write_text(json.dumps(record))
    (directory / "summary.json").write_text(
        json.dumps(
            dict(
                n_samples=2,
                protein_quality=dict(
                    designability_lt_1_5A_pct=50.0,
                    designability_lt_2_0A_pct=50.0,
                    mean_min_scrmsd_A=1.0,
                ),
            )
        )
    )
    cc, bb, rr = collect_cohort("model", "Direct", 100, directory, manifest, 1)
    assert cc["designability_lt_1_5A_pct"] == 50.0
    assert cc["mean_native_global_iptm"] == 0.8
    assert cc["undefined_native_global_iptm_count"] == 1
    assert cc["mean_ipsae2_A_to_L"] == 0.2
    assert len(rr) == len(bb) == 2
    (directory / "per_sample" / "sample1.json").unlink()
    with pytest.raises(ValueError, match="sample IDs"):
        collect_cohort("model", "Direct", 100, directory, manifest, 1)
