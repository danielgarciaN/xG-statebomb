"""
Build a clean shots dataset from StatsBomb Open Data for:
- FIFA World Cup 2018
- FIFA World Cup 2022

Expected input structure:

data/
  competitions.json
  matches/
    <competition_id>/
      <season_id>.json
  events/
    <match_id>.json

Output:
  world_cup_shots_2018_2022.csv

The resulting CSV is ready for Expected Goals (xG) modelling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DATA_DIR = Path("data")
OUTPUT_PATH = Path("world_cup_shots_2018_2022.csv")
TARGET_COMPETITION = "FIFA World Cup"
TARGET_SEASONS = {"2018", "2022"}

STATSBOMB_PITCH_LENGTH = 120
STATSBOMB_PITCH_WIDTH = 80
GOAL_X = 120
GOAL_Y = 40
LEFT_POST_Y = 36
RIGHT_POST_Y = 44


def find_data_directory(project_root: Path | str = ".") -> Path:
    """
    Find the StatsBomb Open Data directory automatically.

    The valid data directory is the folder that directly contains:
    - competitions.json
    - matches/
    - events/

    This supports common layouts such as:
    - data/competitions.json
    - data/open-data/data/competitions.json
    - open-data/data/competitions.json
    """
    project_root = Path(project_root).resolve()
    candidate_files = sorted(project_root.rglob("competitions.json"))

    if not candidate_files:
        raise FileNotFoundError(
            "competitions.json was not found inside the project.\n"
            f"Search root: {project_root}\n\n"
            "Expected one of these structures:\n"
            "  data/competitions.json\n"
            "  data/open-data/data/competitions.json\n"
            "  open-data/data/competitions.json\n\n"
            "The selected data directory must contain competitions.json, matches/ and events/."
        )

    valid_data_dirs = []
    invalid_data_dirs = []
    for competitions_path in candidate_files:
        data_dir = competitions_path.parent
        has_matches = (data_dir / "matches").is_dir()
        has_events = (data_dir / "events").is_dir()

        if has_matches and has_events:
            valid_data_dirs.append(data_dir)
        else:
            missing_parts = []
            if not has_matches:
                missing_parts.append("matches/")
            if not has_events:
                missing_parts.append("events/")
            invalid_data_dirs.append((data_dir, missing_parts))

    if not valid_data_dirs:
        details = "\n".join(
            f"  - {data_dir} missing: {', '.join(missing_parts)}"
            for data_dir, missing_parts in invalid_data_dirs
        )
        raise FileNotFoundError(
            "competitions.json was found, but no valid StatsBomb data directory was detected.\n"
            "A valid directory must contain competitions.json, matches/ and events/.\n\n"
            f"Candidates checked:\n{details}"
        )

    if len(valid_data_dirs) > 1:
        print("[info] Multiple valid StatsBomb data directories found. Using the shortest path:")
        for data_dir in valid_data_dirs:
            print(f"  - {data_dir}")

    data_dir = min(valid_data_dirs, key=lambda path: len(path.parts))
    print(f"competitions.json encontrado en: {data_dir / 'competitions.json'}")
    print(f"Directorio de datos configurado en: {data_dir}")
    return data_dir


def read_json(path: Path) -> list[dict]:
    """Read a StatsBomb JSON file with a clear error if the path is missing."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_competitions(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load competitions.json and filter FIFA World Cup 2018 and 2022."""
    competitions_path = data_dir / "competitions.json"
    competitions = pd.DataFrame(read_json(competitions_path))

    required_columns = {
        "competition_id",
        "season_id",
        "competition_name",
        "season_name",
    }
    missing = required_columns - set(competitions.columns)
    if missing:
        raise ValueError(f"competitions.json is missing columns: {sorted(missing)}")

    competitions["season_name"] = competitions["season_name"].astype(str)

    world_cups = competitions[
        (competitions["competition_name"] == TARGET_COMPETITION)
        & (competitions["season_name"].isin(TARGET_SEASONS))
    ].copy()

    if world_cups.empty:
        raise ValueError(
            'No competitions found for competition_name == "FIFA World Cup" '
            'and season_name in ["2018", "2022"].'
        )

    world_cups = world_cups.sort_values("season_name")
    print(f"[1/5] World Cups found: {len(world_cups)}")
    print(world_cups[["competition_id", "season_id", "season_name"]].to_string(index=False))
    return world_cups


def load_matches_for_competition(
    competition_id: int,
    season_id: int,
    world_cup: str,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Load matches for one competition/season pair."""
    matches_path = data_dir / "matches" / str(competition_id) / f"{season_id}.json"
    matches_raw = read_json(matches_path)
    matches = pd.json_normalize(matches_raw)

    required_columns = {
        "match_id",
        "match_date",
        "home_team.home_team_name",
        "away_team.away_team_name",
    }
    missing = required_columns - set(matches.columns)
    if missing:
        raise ValueError(f"{matches_path} is missing columns: {sorted(missing)}")

    matches_clean = matches[
        [
            "match_id",
            "match_date",
            "home_team.home_team_name",
            "away_team.away_team_name",
        ]
    ].rename(
        columns={
            "home_team.home_team_name": "home_team",
            "away_team.away_team_name": "away_team",
        }
    )

    matches_clean["competition_id"] = int(competition_id)
    matches_clean["season_id"] = int(season_id)
    matches_clean["world_cup"] = str(world_cup)
    matches_clean["match_date"] = pd.to_datetime(matches_clean["match_date"], errors="coerce")

    return matches_clean


def load_all_matches(world_cups: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load matches for all selected World Cups."""
    all_matches = []

    for row in world_cups.itertuples(index=False):
        matches = load_matches_for_competition(
            competition_id=row.competition_id,
            season_id=row.season_id,
            world_cup=row.season_name,
            data_dir=data_dir,
        )
        all_matches.append(matches)
        print(f"[2/5] Loaded {len(matches):>3} matches for World Cup {row.season_name}")

    matches_df = pd.concat(all_matches, ignore_index=True)
    print(f"[2/5] Total matches loaded: {len(matches_df)}")
    return matches_df


def load_events_for_match(match_id: int, world_cup: str, data_dir: Path = DATA_DIR) -> pd.DataFrame | None:
    """Load and normalize events for a single match. Missing files are skipped."""
    events_path = data_dir / "events" / f"{match_id}.json"

    try:
        events_raw = read_json(events_path)
    except FileNotFoundError:
        print(f"[warning] Events file not found, skipping match_id={match_id}: {events_path}")
        return None

    events = pd.json_normalize(events_raw)
    events["match_id"] = int(match_id)
    events["world_cup"] = str(world_cup)
    return events


def load_all_events(matches_df: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load events for every match in the matches dataframe."""
    event_frames = []
    skipped = 0

    for row in matches_df[["match_id", "world_cup"]].itertuples(index=False):
        events = load_events_for_match(row.match_id, row.world_cup, data_dir=data_dir)
        if events is None:
            skipped += 1
            continue
        event_frames.append(events)

    if not event_frames:
        raise ValueError("No events were loaded. Check that data/events/<match_id>.json exists.")

    events_df = pd.concat(event_frames, ignore_index=True, sort=False)
    print(f"[3/5] Event files loaded: {len(event_frames)}")
    print(f"[3/5] Event files skipped: {skipped}")
    print(f"[3/5] Total events loaded: {len(events_df):,}")
    return events_df


def filter_shots(events_df: pd.DataFrame) -> pd.DataFrame:
    """Filter shot events from a normalized StatsBomb events dataframe."""
    if "type.name" not in events_df.columns:
        raise ValueError('Expected column "type.name" not found in events dataframe.')

    shots = events_df[events_df["type.name"] == "Shot"].copy()
    print(f"[4/5] Shots found: {len(shots):,}")

    if shots.empty:
        raise ValueError("No shots found in the loaded events.")

    return shots


def extract_location_xy(shots_df: pd.DataFrame) -> pd.DataFrame:
    """Split StatsBomb location=[x, y] into numeric x and y columns."""
    shots = shots_df.copy()

    valid_location = shots["location"].apply(
        lambda value: isinstance(value, list) and len(value) >= 2
    )
    invalid_locations = int((~valid_location).sum())
    if invalid_locations:
        print(f"[cleaning] Removing shots with invalid location: {invalid_locations}")

    shots = shots[valid_location].copy()
    shots["x"] = shots["location"].str[0].astype(float)
    shots["y"] = shots["location"].str[1].astype(float)
    return shots


def calculate_distance_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    """Euclidean distance from shot location to the centre of the goal."""
    return np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2)


def calculate_angle_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    """
    Shooting angle in radians between both goal posts.

    StatsBomb coordinates use a 120 x 80 pitch. The attacking goal is assumed
    to be centred at (120, 40), with posts at y=36 and y=44.
    """
    angle_left_post = np.arctan2(LEFT_POST_Y - y, GOAL_X - x)
    angle_right_post = np.arctan2(RIGHT_POST_Y - y, GOAL_X - x)
    angle = np.abs(angle_left_post - angle_right_post)
    return np.where(angle > np.pi, 2 * np.pi - angle, angle)


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str], default: str | None = None) -> pd.Series:
    """Return the first available column among candidates or a default-valued Series."""
    for column in candidates:
        if column in df.columns:
            return df[column]

    if default is None:
        return pd.Series([np.nan] * len(df), index=df.index)
    return pd.Series([default] * len(df), index=df.index)


def build_shots_features(shots_df: pd.DataFrame) -> pd.DataFrame:
    """Create target, coordinates, xG features and clean categorical variables."""
    shots = extract_location_xy(shots_df)

    shots["is_goal"] = (shots["shot.outcome.name"] == "Goal").astype(int)
    shots["distance_to_goal"] = calculate_distance_to_goal(shots["x"], shots["y"])
    shots["angle_to_goal"] = calculate_angle_to_goal(shots["x"], shots["y"])

    shots["player"] = first_existing_column(shots, ["player.name"], default="Unknown player")
    shots["team"] = first_existing_column(shots, ["team.name"], default="Unknown team")
    shots["body_part"] = first_existing_column(shots, ["shot.body_part.name"], default="Unknown")
    shots["shot_type"] = first_existing_column(shots, ["shot.type.name"], default="Unknown")
    shots["play_pattern"] = first_existing_column(shots, ["play_pattern.name"], default="Unknown")
    shots["under_pressure"] = first_existing_column(shots, ["under_pressure"], default=False)
    shots["statsbomb_xg"] = first_existing_column(shots, ["shot.statsbomb_xg"])

    shots["under_pressure"] = shots["under_pressure"].fillna(False).astype(bool)
    shots["statsbomb_xg"] = pd.to_numeric(shots["statsbomb_xg"], errors="coerce")

    return shots


def clean_final_shots_dataset(shots_df: pd.DataFrame) -> pd.DataFrame:
    """Keep model-ready columns and remove records that cannot be modelled safely."""
    final_columns = [
        "match_id",
        "world_cup",
        "player",
        "team",
        "x",
        "y",
        "distance_to_goal",
        "angle_to_goal",
        "body_part",
        "shot_type",
        "play_pattern",
        "under_pressure",
        "statsbomb_xg",
        "is_goal",
    ]

    missing = set(final_columns) - set(shots_df.columns)
    if missing:
        raise ValueError(f"Shots dataframe is missing final columns: {sorted(missing)}")

    clean = shots_df[final_columns].copy()

    before = len(clean)
    clean = clean.dropna(
        subset=[
            "match_id",
            "world_cup",
            "player",
            "team",
            "x",
            "y",
            "distance_to_goal",
            "angle_to_goal",
            "body_part",
            "shot_type",
            "play_pattern",
            "is_goal",
        ]
    )
    removed_nulls = before - len(clean)

    before_coordinates = len(clean)
    clean = clean[
        clean["x"].between(0, STATSBOMB_PITCH_LENGTH)
        & clean["y"].between(0, STATSBOMB_PITCH_WIDTH)
        & np.isfinite(clean["distance_to_goal"])
        & np.isfinite(clean["angle_to_goal"])
    ].copy()
    removed_coordinates = before_coordinates - len(clean)

    clean["match_id"] = clean["match_id"].astype(int)
    clean["world_cup"] = clean["world_cup"].astype(str)
    clean["player"] = clean["player"].astype(str)
    clean["team"] = clean["team"].astype(str)
    clean["body_part"] = clean["body_part"].astype(str)
    clean["shot_type"] = clean["shot_type"].astype(str)
    clean["play_pattern"] = clean["play_pattern"].astype(str)
    clean["under_pressure"] = clean["under_pressure"].astype(bool)
    clean["is_goal"] = clean["is_goal"].astype(int)

    print(f"[cleaning] Removed rows with important nulls: {removed_nulls}")
    print(f"[cleaning] Removed rows with invalid coordinates/features: {removed_coordinates}")
    print(f"[5/5] Final shots dataset rows: {len(clean):,}")
    print(f"[5/5] Goals: {clean['is_goal'].sum():,}")
    print(f"[5/5] Goal rate: {clean['is_goal'].mean():.3f}")

    return clean.reset_index(drop=True)


def build_world_cup_shots_dataset(
    data_dir: Path | str | None = None,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Full pipeline: competitions -> matches -> events -> shots -> clean CSV."""
    data_dir = find_data_directory() if data_dir is None else find_data_directory(data_dir)
    output_path = Path(output_path)

    print("Building FIFA World Cup shots dataset from StatsBomb Open Data")
    print(f"Input data directory: {data_dir.resolve()}")
    print(f"Output file: {output_path.resolve()}")

    world_cups = load_competitions(data_dir=data_dir)
    matches_df = load_all_matches(world_cups, data_dir=data_dir)
    events_df = load_all_events(matches_df, data_dir=data_dir)
    shots_raw = filter_shots(events_df)
    shots_features = build_shots_features(shots_raw)
    final_shots = clean_final_shots_dataset(shots_features)

    final_shots.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved dataset: {output_path} ({len(final_shots):,} rows)")

    return final_shots


if __name__ == "__main__":
    try:
        build_world_cup_shots_dataset()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"[error] {error}") from None
