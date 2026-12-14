"""Store clip paths relative to the local Mini Speech Commands folder."""

from pathlib import Path, PurePosixPath

from config import RAW_DATA_DIR


def portable_clip_path(value):
    """Keep the class and filename when migrating old project paths."""
    path = PurePosixPath(str(value).replace("\\", "/"))
    # Original manifests used absolute paths on the machine that ran training.
    if len(path.parts) >= 3 and path.parts[-3] == "speech_commands":
        return "/".join(path.parts[-2:])
    return path.as_posix()


def resolve_clip_path(value):
    """Resolve a manifest entry on this machine, preserving custom paths."""
    path = Path(portable_clip_path(value))
    if len(path.parts) == 2 and not path.is_absolute():
        return str(RAW_DATA_DIR / path)
    return str(path)
