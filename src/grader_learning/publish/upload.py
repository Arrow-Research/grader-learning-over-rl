"""Upload of a staged dataset repository to the Hugging Face Hub (publish package). Needs HF_TOKEN with write access to
the organisation. Dotfiles in the stage directory (the export state) are never uploaded."""
from __future__ import annotations

from pathlib import Path
from typing import Any

IGNORE_PATTERNS = [".*", "**/.*", "*.tmp"]


def staged_files(stage_directory: Path) -> list[Path]:
    """The files an upload would send (dotfiles and temporary files left out)."""
    return sorted(path for path in stage_directory.rglob("*") if path.is_file() and not path.name.startswith(".") and not path.name.endswith(".tmp"))


def upload_plan(repo_id: str, stage_directory: Path, private: bool) -> dict[str, Any]:
    """What `upload_repo` would do, without contacting the Hub."""
    files = staged_files(stage_directory)
    return {"repository": repo_id, "repository_type": "dataset", "visibility": "private" if private else "public",
            "stage_directory": str(stage_directory), "files": len(files), "bytes": sum(path.stat().st_size for path in files),
            "url": f"https://huggingface.co/datasets/{repo_id}"}


def upload_repo(repo_id: str, stage_directory: Path, private: bool = True) -> str:
    """Create the dataset repository if needed and upload the stage directory (resumable; unchanged files are skipped)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    if bool(api.dataset_info(repo_id).private) != private:
        api.update_repo_settings(repo_id, repo_type="dataset", private=private)
    api.upload_large_folder(repo_id=repo_id, folder_path=str(stage_directory), repo_type="dataset", ignore_patterns=IGNORE_PATTERNS)
    return f"https://huggingface.co/datasets/{repo_id}"
