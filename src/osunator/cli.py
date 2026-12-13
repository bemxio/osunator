import hashlib
from argparse import ArgumentParser, ArgumentTypeError
from functools import reduce
from operator import or_
from pathlib import Path

from slider.beatmap import Beatmap

from osunator.config import load_norm_stats, ROOT
from osrparse.utils import Mod

MODEL_PATH = ROOT / "best_model.keras"
MOD_ACRONYMS = ("NF", "EZ", "TD", "HD", "HR", "SD", "DT", "RX", "HT", "NC", "FL", "AT", "SO", "AP", "PF")

def process_replay(filename: Path, temperature: float, username: str, mods: Mod, output_dir: Path) -> None:
    # TensorFlow is slow to import, so we do it here
    from osunator.generate import generate_replay, result_to_replay
    from tensorflow import keras

    stats = load_norm_stats()
    beatmap = Beatmap.from_path(filename)

    with open(filename, "rb") as file:
        beatmap_hash = hashlib.md5(file.read()).hexdigest()

    model = keras.models.load_model(MODEL_PATH, compile=False)
    prediction = generate_replay(model, beatmap, stats, temperature, mods)
    replay = result_to_replay(prediction, beatmap_hash, username, mods)

    replay.write_path(output_dir / f"{filename.stem}.osr")

def valid_file(arg: str) -> Path:
    path = Path(arg)

    if not path.exists():
        raise ArgumentTypeError(f"The file {path} does not exist")
    elif not path.is_file():
        raise ArgumentTypeError(f"The file {path} is not a file")
    elif not path.suffix == ".osu":
        raise ArgumentTypeError(f"The file {path} is not a .osu file")

    return path

def valid_temp(arg: str) -> float:
    temperature = float(arg)

    if temperature < 0:
        raise ArgumentTypeError(f"Temperature must be positive, got {temperature}")

    return temperature

def valid_dir(arg: str) -> Path:
    path = Path(arg)

    if not path.exists():
        raise ArgumentTypeError(f"The directory {path} does not exist")
    elif not path.is_dir():
        raise ArgumentTypeError(f"The directory {path} is not a directory")

    return path

def valid_mods(arg: str) -> Mod:
    acronyms = []

    for i in range(0, len(arg), 2):
        acronym = arg[i:i + 2]

        if acronym not in MOD_ACRONYMS:
            raise ArgumentTypeError(f"{acronym} is not a valid mod acronym")

        acronyms.append(acronym)

    return reduce(or_, (tuple(Mod)[MOD_ACRONYMS.index(acronym)] for acronym in acronyms), Mod.NoMod)

def main() -> None:
    parser = ArgumentParser(prog="osunator", description="osu! AI deteministic replay generator")

    parser.add_argument("filename", type=valid_file, help="Path to the .osu beatmap file.")
    parser.add_argument("-t", "--temperature",type=valid_temp, default=0.0, help="Amount of noise to add to the cursor. Recommended range is 0.0-0.3. Defaults to 0.0.")
    parser.add_argument("-u", "--username", type=str, default="Osunator", help="Username of the player in the replay. Defaults to 'Osunator'.")
    parser.add_argument("-m", "--mods", type=valid_mods, default="SO", help="Mods to apply to the replay, e.g. HDDTHR. Defaults to SO (Spun Out).")
    parser.add_argument("-o", "--output-dir", type=valid_dir, default="out/", help="Output directory for generated replays. Defaults to 'out'.")

    process_replay(**vars(parser.parse_args()))

if __name__ == "__main__":
    main()
