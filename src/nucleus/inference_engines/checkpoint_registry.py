"""Management of checkpoints"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import dotenv

PAPER_CHECKPOINT_REVISION = "d60e4f8607dee2f885f29889345e6428cd800ed9"

DEFAULT_CHECKPOINT_DIR = Path.home() / ".nucleus" / "checkpoints"


def _normalize_paths(paths: Iterable[Path]) -> list[Path]:
    """Return absolute, deduplicated paths in order."""
    seen = set()
    normalized: List[Path] = []
    for path in paths:
        resolved = path.expanduser().absolute()
        if resolved not in seen:
            normalized.append(resolved)
            seen.add(resolved)
    return normalized


def get_default_checkpoint_dirs() -> list[Path]:
    """Return checkpoint search paths.

    Always starts with the default ~/.nucleus/checkpoints directory and then
    appends any additional directories from the colon-separated
    NUCLEUS_CHECKPOINT_DIRS environment variable.
    """
    env_dirs = os.environ.get("NUCLEUS_CHECKPOINT_DIRS", "")

    # For backward compatibility, also check NUCLEUS_CHECKPOINTS_DIR
    if not env_dirs:
        env_dirs = os.environ.get("NUCLEUS_CHECKPOINTS_DIR", "")

    extra_dirs: list[Path] = []
    if env_dirs:
        extra_dirs = [Path(p.strip()) for p in env_dirs.split(":") if p.strip()]
    return _normalize_paths([*extra_dirs, DEFAULT_CHECKPOINT_DIR])


def get_default_checkpoint_dir() -> Path:
    """Backward-compatible helper returning the primary checkpoint directory."""
    return get_default_checkpoint_dirs()[0]


def append_checkpoint_to_env(checkpoint_dirs: list[Path]) -> bool:
    dotenv_path = dotenv.find_dotenv()
    if dotenv_path:
        checkpoint_dirs = _normalize_paths(checkpoint_dirs)
        dotenv.set_key(
            dotenv_path=dotenv_path,
            key_to_set="NUCLEUS_CHECKPOINT_DIRS",
            value_to_set=":".join(str(path) for path in checkpoint_dirs),
            export=False,
        )
        return True
    else:
        return False


@dataclass
class RegisteredCheckpoint:
    filename: str
    description: str
    url: str | None = None
    repo_id: str | None = None
    repo_filename: str | None = None
    sha256: str | None = None
    revision: str | None = None

    def get_default_path(self):
        checkpoint_dirs = get_default_checkpoint_dirs()
        for checkpoint_dir in checkpoint_dirs:
            candidate = checkpoint_dir / self.filename
            if candidate.exists():
                return candidate
        return checkpoint_dirs[0] / self.filename


REGISTERED_CHECKPOINTS = {
    "zatom2-table1-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table1-ablation-zatom2-s-omol25-joint-force-conditioned-"
            "epoch80.ckpt"
        ),
        description=(
            "Paper Table 1 ablation: Zatom-2-S, OMol25 joint force-conditioned, 80 "
            "epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table1-zatom2-s-omol25-joint-force-"
            "conditioned/step-00104250.ckpt"
        ),
        sha256="7a08a2df01b1d1a2176586a231aa0e0a19c707ee1c6be673ea35d2dda4a08ab5",
    ),
    "zatom2-table1-joint-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table1-ablation-omol25-omat24-joint-force-conditioned-epoch80.ckpt"
        ),
        description=(
            "Paper Table 1 ablation: Zatom-2, OMol25 + OMat24 joint force-conditioned, "
            "80 epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table1-omol25-omat24-joint-force-"
            "conditioned/step-00097500.ckpt"
        ),
        sha256="a47edf3608c30bcb4c9273b7a71bc81b0ef7a282d6c0aa4a741463176c8590c8",
    ),
    "zatom2-table1-joint-properties-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table1-ablation-omol25-omat24-joint-properties-force-conditioned-"
            "epoch80.ckpt"
        ),
        description=(
            "Paper Table 1 ablation: Zatom-2, OMol25 + OMat24 joint-properties force-"
            "conditioned, 80 epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table1-omol25-omat24-joint-properties-force-"
            "conditioned/step-00097500.ckpt"
        ),
        sha256="7e265ebdc8190af066f2165ea2d28a8aea92525438ddcd61a7b313d9a7056963",
    ),
    "zatom2-table1-unconditional-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table1-ablation-zatom2-s-omol25-unconditional-force-conditioned-"
            "epoch80.ckpt"
        ),
        description=(
            "Paper Table 1 ablation: Zatom-2-S, OMol25 unconditional force-"
            "conditioned, 80 epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table1-zatom2-s-omol25-unconditional-force-"
            "conditioned/step-00097500.ckpt"
        ),
        sha256="895d67fcc784fd14aadb00c7ad507ef4c37ce4b25ea1927c11521acbfacdb0d4",
    ),
    "zatom2-table1-unconditional-no-force-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table1-ablation-zatom2-s-omol25-unconditional-without-force-"
            "conditioning-epoch80.ckpt"
        ),
        description=(
            "Paper Table 1 ablation: Zatom-2-S, OMol25 unconditional without force "
            "conditioning, 80 epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table1-zatom2-s-omol25-unconditional-"
            "without-force-conditioning/step-00097500.ckpt"
        ),
        sha256="6f99f4cbec8a38439ca71d162c806e90950859f14130972a4ed18d05d526c3e3",
    ),
    "zatom2-table1-zatom2-l-joint-properties-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table1-ablation-zatom2-l-omol25-omat24-joint-properties-force-"
            "conditioned-epoch80.ckpt"
        ),
        description=(
            "Paper Table 1 final model VI: Zatom-2-L, OMol25 + OMat24 joint-properties "
            "force-conditioned, 80 epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table1-zatom2-l-omol25-omat24-joint-"
            "properties-force-conditioned/step-00096750.ckpt"
        ),
        sha256="ebaa4afa55b7ab4d51df819ad45a95182cf03435a05460a37d1e64242c79b386",
    ),
    "zatom2-table2-geom-drugs-unconditional": RegisteredCheckpoint(
        filename="zatom2-table2-geom-drugs-unconditional-step00057900.ckpt",
        description=(
            "Paper Table 2 benchmark: Zatom-2 GEOM-Drugs unconditional "
            "generation, global step 57,900"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table2-geom-drugs-unconditional/"
            "step-00057900.ckpt"
        ),
        sha256="bc604d83459812fc4994c3dcd96d6f474d58f9da492ad0a74bf6cbc5ad553fa8",
    ),
    "zatom2-table2-qm9-mp20-unconditional-no-force-ablation": RegisteredCheckpoint(
        filename=(
            "zatom2-table2-ablation-qm9-mp20-unconditional-without-force-conditioning-"
            "epoch9925.ckpt"
        ),
        description=(
            "Paper Table 2 ablation: QM9 + MP20 unconditional without force "
            "conditioning, epoch 9,925 of 10,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table2-qm9-mp20-unconditional-without-force-"
            "conditioning/epoch-9925.ckpt"
        ),
        sha256="412e14210ffe4bb7d50d87c64bdea658a767238ea87f56888dd6c06734d02e55",
    ),
    "zatom2-table3-scope-from-joint-force-conditioned": RegisteredCheckpoint(
        filename="zatom2-table3-scope-from-joint-force-conditioned-step00120000.ckpt",
        description=(
            "Paper Table 3 final: Zatom-2 SCOPe-2k, model IV with force conditioning, "
            "20,000 finetuning steps, global step 120,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table3-scope-from-joint-force-conditioned/"
            "step-00120000.ckpt"
        ),
        sha256="d146c9aa1c3270c6c976cbcdff0f77734c0bddfcdf1be8c53b2988699b63af00",
    ),
    "zatom2-table3-scope-from-joint-properties-force-conditioned": RegisteredCheckpoint(
        filename=(
            "zatom2-table3-scope-from-joint-properties-force-conditioned-"
            "step00130000.ckpt"
        ),
        description=(
            "Paper Table 3 final: Zatom-2 SCOPe-2k, model V with force conditioning, "
            "30,000 finetuning steps, global step 130,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table3-scope-from-joint-properties-force-"
            "conditioned/step-00130000.ckpt"
        ),
        sha256="803faeab28541bdae974d8f86cc9265bd74728c949e6b2e435504583d58e5563",
    ),
    "zatom2-table3-scope-from-joint-without-force-conditioning": RegisteredCheckpoint(
        filename=(
            "zatom2-table3-scope-from-joint-without-force-conditioning-"
            "step00125000.ckpt"
        ),
        description=(
            "Paper Table 3 final: Zatom-2 SCOPe-2k, model IV without force "
            "conditioning, 25,000 finetuning steps, global step 125,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table3-scope-from-joint-without-force-"
            "conditioning/step-00125000.ckpt"
        ),
        sha256="4dc8df979d7ef6aa205adf77a6d742cb304e1e22d8b7d808056f2d5296103ed6",
    ),
    "zatom2-table3-scope-no-pretraining": RegisteredCheckpoint(
        filename="zatom2-table3-scope-no-pretraining-step00025000.ckpt",
        description=(
            "Paper Table 3 final: Zatom-2 SCOPe-2k, scratch training, global step "
            "25,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table3-scope-no-pretraining/step-"
            "00025000.ckpt"
        ),
        sha256="a166d5a5917921c353164c8c69e3baf77f5af6a0b8b48b63e4750e100abb387d",
    ),
    "zatom2-table9-joint-properties-mat10-1-1": RegisteredCheckpoint(
        filename=(
            "zatom2-table9-omol25-omat24-joint-properties-force-conditioned-"
            "mat10-1-1-epoch90.ckpt"
        ),
        description=(
            "Paper Table 9 continuation: Zatom-2 model V with restored 10/1/1 "
            "periodic geometry weights, 80 + 10 epochs (raw epoch 89, step 108,416)"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table9-omol25-omat24-joint-properties-"
            "force-conditioned-mat10-1-1/epoch-0089.ckpt"
        ),
        sha256="faa92cb80c23516211fe5904d47c4b1c80cc316a92ea677644d7123f78b137df",
    ),
    "zatom2-table10-properties-finetune-from-joint": RegisteredCheckpoint(
        filename=(
            "zatom2-table10-finetune-properties-from-joint-force-conditioned-"
            "epoch120.ckpt"
        ),
        description=(
            "Paper Table 10 fine-tune: Zatom-2 properties from joint force-conditioned "
            "pretraining, 80 + 40 epochs"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table10-finetune-properties-from-joint-"
            "force-conditioned/epoch-0119.ckpt"
        ),
        sha256="5c12d4f631a4017ea5dacc3fe9704a34ef26c37ad46ebfa3b3a6c50f50e10bbf",
    ),
    "zatom2-table10-properties-finetune-from-joint-properties-epoch240": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-table10-finetune-properties-from-joint-properties-force-"
                "conditioned-epoch240.ckpt"
            ),
            description=(
                "Paper Table 10 MLIP fine-tune: Zatom-2 properties from joint-"
                "properties force-conditioned pretraining, nominal epoch 240 (raw "
                "epoch 236)"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-table10-finetune-properties-from-joint-"
                "properties-force-conditioned/epoch-0236.ckpt"
            ),
            sha256="f6bf4fb1ef5e1d88c2dc90de43216163db068a48b8304406ed2bf0b15edcac44",
        )
    ),
    "zatom2-table11-scope-from-joint-properties-force-conditioned-mat10-1-1": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-table11-scope-from-joint-properties-force-conditioned-"
                "mat10-1-1-step00155000.ckpt"
            ),
            description=(
                "Paper Table 11 final: Zatom-2 SCOPe-2k from 10/1/1-restored model V, "
                "global step 155,000"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-table11-scope-from-joint-properties-"
                "force-conditioned-mat10-1-1/step-00155000.ckpt"
            ),
            sha256="d758041f176b3d9a0c860fa226e0fed5fb1cbbfd0aa79543bda23cd6be9511d5",
        )
    ),
    "zatom2-table11-scope-zatom2-s-no-pretraining": RegisteredCheckpoint(
        filename="zatom2-table11-scope-zatom2-s-no-pretraining-step00035000.ckpt",
        description=(
            "Paper Table 11 final: Zatom-2-S (70M) SCOPe-2k, scratch training, "
            "global step 35,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table11-scope-zatom2-s-no-pretraining/"
            "step-00035000.ckpt"
        ),
        sha256="2d4deb8e9410300bdc2abee60f161037b65039b6e3fec4260a89249e075cae9d",
    ),
    "zatom2-table11-scope-zatom2-s-from-omol25-unconditional-without-force-conditioning": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-table11-scope-zatom2-s-from-omol25-unconditional-without-"
                "force-conditioning-step00145000.ckpt"
            ),
            description=(
                "Paper Table 11 final: Zatom-2-S (70M) SCOPe-2k from model I (OMol25 "
                "generation without force conditioning), global step 145,000"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-table11-scope-zatom2-s-from-omol25-"
                "unconditional-without-force-conditioning/step-00145000.ckpt"
            ),
            sha256="dff615701da6ff371e4ede9c29fd36630c454933f67aa0d49815149aca9b029e",
        )
    ),
    "zatom2-table11-scope-zatom2-s-from-omol25-unconditional-force-conditioned": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-table11-scope-zatom2-s-from-omol25-unconditional-force-"
                "conditioned-step00135000.ckpt"
            ),
            description=(
                "Paper Table 11 final: Zatom-2-S (70M) SCOPe-2k from model II (OMol25 "
                "generation with force conditioning), global step 135,000"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-table11-scope-zatom2-s-from-omol25-"
                "unconditional-force-conditioned/step-00135000.ckpt"
            ),
            sha256="8cf035df5cb2cd12c5c4d3842afecc4bb5d80a9ae01e2010bb98acf1109debab",
        )
    ),
    "zatom2-table11-scope-zatom2-s-from-omol25-joint-force-conditioned": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-table11-scope-zatom2-s-from-omol25-joint-force-conditioned-"
                "step00140000.ckpt"
            ),
            description=(
                "Paper Table 11 final: Zatom-2-S (70M) SCOPe-2k from model III "
                "(OMol25 joint generation + structure with force conditioning), "
                "global step 140,000"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-table11-scope-zatom2-s-from-omol25-"
                "joint-force-conditioned/step-00140000.ckpt"
            ),
            sha256="b5c69e9d2d77cd1243b6e33d71b9990a4556aa8964b2608ce10c0c30a42fb658",
        )
    ),
    "zatom2-table20-mp20-structure-prediction": RegisteredCheckpoint(
        filename="zatom2-table20-mp20-structure-prediction-step00021600.ckpt",
        description=(
            "Paper Table 20 benchmark: Zatom-2 MP20 crystal structure "
            "prediction, global step 21,600"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table20-mp20-structure-prediction/"
            "step-00021600.ckpt"
        ),
        sha256="588422fbcbe9e2a800357282e19265c7e776be794b268e8d9fe02cb87c186c37",
    ),
    "zatom2-table24-spindr-no-pretraining": RegisteredCheckpoint(
        filename="zatom2-table24-spindr-no-pretraining-step00035000.ckpt",
        description=(
            "Paper Table 24 final: Zatom-2 SPINDR ligand-conditioned binder design, "
            "scratch training, global step 35,000"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-table24-spindr-no-pretraining/"
            "step-00035000.ckpt"
        ),
        sha256="79cbcafd229985b56062a4e396be7ece248e3353ee9cf2824a9b143564053af3",
    ),
    "zatom2-table24-spindr-from-joint-properties-force-conditioned": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-table24-spindr-from-joint-properties-force-conditioned-"
                "step00145000.ckpt"
            ),
            description=(
                "Paper Table 24 final: Zatom-2 SPINDR ligand-conditioned binder "
                "design from model V, 47,400 finetuning steps, global step 145,000"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-table24-spindr-from-joint-properties-"
                "force-conditioned/step-00145000.ckpt"
            ),
            sha256="48777bf3863914619e28b6dfc0ca3c85e642a4e1b23a491d917fbab0c20119ae",
        )
    ),
    "zatom2-figure3-500k-joint-properties-ablation-epoch16": RegisteredCheckpoint(
        filename="zatom2-figure3-500k-joint-properties-ablation-epoch16.ckpt",
        description=(
            "Paper Figure 3 ablation: Zatom-2 base, OMol25 500k + OMat24 500k joint-"
            "properties force-conditioned, 16 epochs (raw epoch 15)"
        ),
        repo_id="Zatom-AI/Zatom-2",
        revision=PAPER_CHECKPOINT_REVISION,
        repo_filename=(
            "paper-ready-checkpoints/paper-figure3-zatom2-omol25-500k-omat24-500k-"
            "joint-properties-force-conditioned/epoch-0015.ckpt"
        ),
        sha256="b2aa388028d607847a580f4f89a06b10a9d386dd5109f09c0d13f0c6cee14ff3",
    ),
    "zatom2-figure3-zatom2-l-500k-joint-properties-ablation-epoch16": (
        RegisteredCheckpoint(
            filename=(
                "zatom2-figure3-zatom2-l-500k-joint-properties-ablation-epoch16.ckpt"
            ),
            description=(
                "Paper Figure 3 ablation: Zatom-2-L, OMol25 500k + OMat24 500k joint-"
                "properties force-conditioned, 16 epochs (raw epoch 15)"
            ),
            repo_id="Zatom-AI/Zatom-2",
            revision=PAPER_CHECKPOINT_REVISION,
            repo_filename=(
                "paper-ready-checkpoints/paper-figure3-zatom2-l-omol25-500k-omat24-"
                "500k-joint-properties-force-conditioned/epoch-0015.ckpt"
            ),
            sha256="96c0ae142abe1bc7812d4e1597ec515a7871723b350bc0d4cd4b8193f257ac2f",
        )
    ),
}

# The short public name selects configuration VI from the manuscript.
REGISTERED_CHECKPOINTS["zatom2"] = REGISTERED_CHECKPOINTS[
    "zatom2-table1-zatom2-l-joint-properties-ablation"
]
