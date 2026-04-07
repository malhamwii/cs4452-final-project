from src.config import ProjectConfig
from src.evaluate import evaluate_model
from src.reporting import plot_robustness_summary
from src.utils import save_json


def run_robustness_suite(config: ProjectConfig | None = None) -> None:
    config = config or ProjectConfig()
    corruptions = ["blur", "noise", "resize"]

    results = {"basic": {}, "advanced": {}}
    for model_name in ["basic", "advanced"]:
        for corr in corruptions:
            results[model_name][corr] = evaluate_model(
                model_name=model_name,
                config=config,
                split="test",
                corruption=corr,
            )

    save_json(results, config.output_dir / "metrics" / "robustness_summary.json")
    plot_robustness_summary(results, config.output_dir / "figures" / "robustness_comparison.png")


if __name__ == "__main__":
    run_robustness_suite()
