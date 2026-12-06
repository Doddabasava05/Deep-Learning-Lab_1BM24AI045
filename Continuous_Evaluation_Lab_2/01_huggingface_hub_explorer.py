"""Explore the Hugging Face Hub, CIFAR-10 dataset card, and a model card.

This script only reads public Hub metadata and README cards. It does not
upload files or require a Hugging Face token.
"""

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_REPO_ID = "uoft-cs/cifar10"
MODEL_REPO_ID = "google/vit-base-patch16-224"


def read_card(repo_id: str, repo_type: str = "model") -> str:
    """Download and return a repository README/model or dataset card."""
    card_path = hf_hub_download(
        repo_id=repo_id,
        filename="README.md",
        repo_type=repo_type,
    )
    return Path(card_path).read_text(encoding="utf-8")


def main() -> None:
    api = HfApi()
    report_lines = ["HUGGING FACE HUB EXPLORATION", "=" * 60, ""]

    print("Exploring the Hugging Face Hub...")
    print("Dataset repository:", DATASET_REPO_ID)
    print("Model repository:", MODEL_REPO_ID)

    # ------------------------------------------------------------
    # 1. Dataset repository metadata
    # ------------------------------------------------------------
    try:
        dataset_info = api.dataset_info(DATASET_REPO_ID)
        dataset_text = (
            f"Dataset ID: {dataset_info.id}\n"
            f"Author: {dataset_info.author}\n"
            f"Downloads: {dataset_info.downloads}\n"
            f"Likes: {dataset_info.likes}\n"
            f"Last modified: {dataset_info.lastModified}\n"
        )
        print("\nDATASET HUB INFORMATION\n" + dataset_text)
        report_lines.extend(["DATASET HUB INFORMATION", dataset_text, ""])
    except Exception as exc:  # Network/rate-limit errors should be visible.
        message = f"Could not fetch dataset metadata: {type(exc).__name__}: {exc}"
        print(message)
        report_lines.extend([message, ""])

    # ------------------------------------------------------------
    # 2. Download and inspect the CIFAR-10 dataset card
    # ------------------------------------------------------------
    try:
        dataset_card = read_card(DATASET_REPO_ID, repo_type="dataset")
        print("DATASET CARD PREVIEW\n" + dataset_card[:1800])
        report_lines.extend([
            "DATASET CARD PREVIEW (first 1800 characters)",
            dataset_card[:1800],
            "",
        ])
        (OUTPUT_DIR / "cifar10_dataset_card.md").write_text(
            dataset_card, encoding="utf-8"
        )
    except Exception as exc:
        message = f"Could not download dataset card: {type(exc).__name__}: {exc}"
        print(message)
        report_lines.extend([message, ""])

    # ------------------------------------------------------------
    # 3. Model repository metadata and model card
    # ------------------------------------------------------------
    try:
        model_info = api.model_info(MODEL_REPO_ID)
        model_text = (
            f"Model ID: {model_info.id}\n"
            f"Author: {model_info.author}\n"
            f"Pipeline task: {model_info.pipeline_tag}\n"
            f"Downloads: {model_info.downloads}\n"
            f"Likes: {model_info.likes}\n"
        )
        print("\nMODEL HUB INFORMATION\n" + model_text)
        report_lines.extend(["MODEL HUB INFORMATION", model_text, ""])
    except Exception as exc:
        message = f"Could not fetch model metadata: {type(exc).__name__}: {exc}"
        print(message)
        report_lines.extend([message, ""])

    try:
        model_card = read_card(MODEL_REPO_ID, repo_type="model")
        print("MODEL CARD PREVIEW\n" + model_card[:1800])
        report_lines.extend([
            "MODEL CARD PREVIEW (first 1800 characters)",
            model_card[:1800],
            "",
        ])
        (OUTPUT_DIR / "example_model_card.md").write_text(
            model_card, encoding="utf-8"
        )
    except Exception as exc:
        message = f"Could not download model card: {type(exc).__name__}: {exc}"
        print(message)
        report_lines.extend([message, ""])

    report_path = OUTPUT_DIR / "huggingface_hub_exploration.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nExploration finished.")
    print("Report saved to:", report_path)
    print("Note: this script reads public Hub information; it does not upload anything.")


if __name__ == "__main__":
    main()
