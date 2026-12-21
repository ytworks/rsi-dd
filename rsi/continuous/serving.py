"""Paths shared by the host and read-only adapter consumers."""

from pathlib import Path


def export_ready(folder: Path) -> bool:
    """A directory alone can be a trainer-only snapshot or an incomplete export.

    Check availability here. The consumer still validates the content under
    its lease, and archival copies are hash-checked before being published.
    """
    return (
        folder.resolve() == folder
        and all(
            path.is_file() and not path.is_symlink()
            for path in (
                folder / ".export.lock",
                folder / "binding.json",
                folder / "vllm/adapter_config.json",
                folder / "vllm/adapter_model.safetensors",
            )
        )
        and not (folder / "vllm").is_symlink()
    )


def selection_folder(root: Path, key: str) -> Path:
    """A recovered teacher is never a resumable training checkpoint."""
    replay = root / ".selection-cache" / key
    return replay if replay.is_dir() and export_ready(replay) else root / key


def unseen(registry: dict, generation: int) -> bool:
    """A later available generation cannot acknowledge a missing earlier one."""
    head = registry.get("boundary_head") or registry.get("observed_generation") or 0
    return generation > head or generation in registry.get("boundary_gaps", ())
