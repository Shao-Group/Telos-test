from pathlib import Path

from telos_repro.registry import Experiment, PlotSpec, load_registry
from telos_repro.runner import build_experiment_argv, build_plot_argv


def _paths(repo_root: Path, tmp_path: Path) -> dict[str, str]:
    return {
        "repo_root": str(repo_root),
        "runs_root": str(tmp_path / "runs-on-other-disk"),
        "figures_root": str(tmp_path / "figures-on-other-disk"),
    }


def test_experiment_registry_run_paths_follow_configured_runs_root(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    paths = _paths(repo_root, tmp_path)
    exp = Experiment(
        id="mouse",
        description="",
        kind="experiment",
        module="experiments.mouse_cross_species_human_gencode_train",
        default_args=[
            "--human-root",
            "runs/cross_annotation_repro/_cross_annotation_shared_train",
        ],
        default_outdir="runs/mouse_cross_species_gencode",
    )

    argv = build_experiment_argv(exp, repo_root, paths)

    assert str(
        tmp_path
        / "runs-on-other-disk"
        / "cross_annotation_repro"
        / "_cross_annotation_shared_train"
    ) in argv
    assert str(tmp_path / "runs-on-other-disk" / "mouse_cross_species_gencode") in argv


def test_single_plot_uses_configured_input_and_figure_roots(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    paths = _paths(repo_root, tmp_path)
    plot = PlotSpec(
        id="mouse",
        description="",
        plot_mode="mouse",
        default_args=["--root", "runs/mouse_cross_species_gencode"],
        golden_figure_subdir="mouse_cross_species_gencode",
    )

    argv = build_plot_argv(plot, repo_root, paths)

    assert str(tmp_path / "runs-on-other-disk" / "mouse_cross_species_gencode") in argv
    assert str(tmp_path / "figures-on-other-disk" / "mouse_cross_species_gencode") in argv


def test_plot_all_uses_configured_figure_parent(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    paths = _paths(repo_root, tmp_path)
    _experiments, plots = load_registry(repo_root)

    argv = build_plot_argv(plots["all"], repo_root, paths)

    outdir_index = argv.index("--outdir") + 1
    assert argv[outdir_index] == str(tmp_path / "figures-on-other-disk")
    assert str(tmp_path / "runs-on-other-disk" / "cross_annotation_repro") in argv
    assert str(tmp_path / "runs-on-other-disk" / "refseq_novel_eval" / "reports") in argv
