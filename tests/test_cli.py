import json

from movierec.cli import main


def test_benchmark_command_writes_results(tmp_path):
    out = tmp_path / "res"
    code = main(
        [
            "benchmark",
            "--dataset",
            "synthetic",
            "--fast",
            "--no-neural",
            "--models",
            "popularity,item_knn,ease",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "results.csv").exists() and (out / "results.md").exists()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["dataset"] == "synthetic" and meta["k"] == 10
    assert (out / "ndcg.png").exists()


def test_recommend_and_similar_commands(capsys):
    assert main(["recommend", "--dataset", "synthetic", "--user", "3", "-n", "3", "--model", "item_knn"]) == 0
    assert "Top 3" in capsys.readouterr().out
    assert main(["similar", "--dataset", "synthetic", "Synthetic Film 7 ", "-n", "2"]) == 0


def test_tune_then_benchmark_with_params(tmp_path):
    from movierec.cli import main

    out = tmp_path / "tuning.json"
    assert main(["tune", "--dataset", "synthetic", "--models", "ease,item_knn", "--out", str(out)]) == 0
    import json

    best = json.loads(out.read_text())["best"]
    assert set(best) == {"ease", "item_knn"}
    res = tmp_path / "res"
    argv = ["benchmark", "--dataset", "synthetic", "--models", "ease,item_knn", "--params", str(out)]
    assert main([*argv, "--no-plots", "--out", str(res)]) == 0
    assert (res / "results.csv").exists()
