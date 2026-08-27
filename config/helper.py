from pathlib import Path


def storage_p(path):
    path = Path("storage") / Path(path)
    path.absolute().mkdir(parents=True, exist_ok=True)
    return str(path.absolute())
