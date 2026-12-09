#!/usr/bin/env python3
"""Create (or update) the Label Studio project and load the tiles as tasks.

setup.sh runs this after reading .env. Every tile the tile server offers becomes one
task; a task only holds the tile's URL. If LABELSTUDIO_ASSIGNEE is set, only that
person's tiles from the assignment file (made once for the team with assign_tiles.py)
are loaded, with their tier, order, and reviewer, in order. LABELSTUDIO_MAX_TIER limits
loading to that tier and the ones before it.

Safe to re-run: it reuses an existing project and only adds tiles it hasn't added
before. Only the standard library is used, so any python3 (3.8+) can run it.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

TITLE = "Glacier crevasse segmentation"
DESCRIPTION = (
    "Hand-drawn crevasse masks, painted in three shades of orange for low, medium, "
    "and high confidence."
)
LABEL_CONFIG = Path(__file__).resolve().parent / "label_config.xml"

# These defaults must match the labelstudio service in ../docker-compose.yaml.
DEFAULT_URL = "http://localhost:8080"
DEFAULT_TOKEN = "clinic2026glaciersdevtoken"  # noqa: S105 (local dev token, preset in docker-compose.yaml)
DEFAULT_TILESERVER_URL = "http://localhost:8081"

API_TIMEOUT_SECONDS = 120
HEALTH_TIMEOUT_SECONDS = 5
HEALTH_ATTEMPTS = 90
HEALTH_WAIT_SECONDS = 2
# An hour: a big frame takes a minute or two to scan on a laptop, and there may be many.
INDEX_TIMEOUT_SECONDS = 3600
PAGE_SIZE = 500
IMPORT_BATCH_SIZE = 500


@dataclass(frozen=True)
class Settings:
    """Where Label Studio and the tile server are, and what to load."""

    url: str
    token: str
    image_path: str
    tiles: str
    assignee: str
    assignments: str
    max_tier: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        """Read the LABELSTUDIO_* and TILESERVER_URL settings, with their defaults.

        Args:
            env: Environment variables (os.environ when run by setup.sh).

        Returns:
            The settings for this run.
        """
        image_subdir = env.get("LABELSTUDIO_IMAGE_SUBDIR", "").strip("/")
        default_assignments = str(LABEL_CONFIG.parent / "tile_assignments.json")
        return cls(
            url=(env.get("LABELSTUDIO_URL") or DEFAULT_URL).rstrip("/"),
            token=env.get("LABELSTUDIO_TOKEN") or DEFAULT_TOKEN,
            image_path=f"$DATA_DIR/{image_subdir}" if image_subdir else "$DATA_DIR",
            # The tile server as your browser sees it. Tasks store image URLs under it.
            tiles=(env.get("TILESERVER_URL") or DEFAULT_TILESERVER_URL).rstrip("/"),
            assignee=env.get("LABELSTUDIO_ASSIGNEE", "").strip(),
            assignments=env.get("LABELSTUDIO_ASSIGNMENTS") or default_assignments,
            max_tier=env.get("LABELSTUDIO_MAX_TIER", "").strip(),
        )


def api(
    settings: Settings,
    path: str,
    payload: object = None,
    method: str | None = None,
) -> Any:  # noqa: ANN401
    """Call the Label Studio API and return the decoded JSON reply.

    Args:
        settings: Where Label Studio is and the API token.
        path: The API path, starting with /api/.
        payload: JSON body to send, or None for no body.
        method: HTTP method; defaults to POST with a body and GET without.

    Returns:
        The JSON reply, or None if the reply is empty. Exits with a message if the
        request fails.
    """
    data = json.dumps(payload).encode() if payload is not None else None
    verb = method or ("POST" if data else "GET")
    req = urllib.request.Request(f"{settings.url}{path}", data=data, method=verb)  # noqa: S310 (URL from settings)
    req.add_header("Authorization", f"Token {settings.token}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT_SECONDS) as response:  # noqa: S310
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        sys.exit(f"{verb} {path} failed with HTTP {exc.code}\n{detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"Could not reach Label Studio at {settings.url}: {exc.reason}")
    return json.loads(body) if body else None


def wait_for(name: str, url: str, service: str) -> None:
    """Wait up to three minutes for a service's /health page to answer.

    Args:
        name: The service's name, for messages.
        url: The service's base URL.
        service: The docker compose service name, for the hint if it never comes up.
    """
    print(f"Waiting for {name} at {url} ...")
    for _ in range(HEALTH_ATTEMPTS):
        try:
            with urllib.request.urlopen(  # noqa: S310 (URL from settings)
                f"{url}/health", timeout=HEALTH_TIMEOUT_SECONDS
            ):
                return
        except (OSError, ValueError, http.client.HTTPException):
            # Not up yet (connection refused, reset, timed out, or an HTTP error).
            time.sleep(HEALTH_WAIT_SECONDS)
    sys.exit(
        f"{name} did not come up in 3 minutes.\n"
        f"Check it with:  docker compose logs {service}"
    )


def tile_index(tiles_url: str) -> list[dict[str, Any]]:
    """Every tile with data. Slow the first time a frame is seen: it is scanned once.

    Args:
        tiles_url: The tile server's base URL.

    Returns:
        The tile server's /index list. Exits with a message if the request fails.
    """
    try:
        with urllib.request.urlopen(  # noqa: S310 (URL from settings)
            f"{tiles_url}/index", timeout=INDEX_TIMEOUT_SECONDS
        ) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        sys.exit(f"Tile server /index failed with HTTP {exc.code}\n{detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"Could not reach the tile server at {tiles_url}: {exc.reason}")


def existing_tasks(settings: Settings, pid: int) -> list[dict[str, Any]]:
    """Fetch every task in the project, page by page.

    Args:
        settings: Where Label Studio is.
        pid: The project ID.

    Returns:
        All tasks, with all fields.
    """
    found, page = [], 1
    while True:
        # fields=all includes draft_exists, which (unlike "drafts") counts every
        # user's drafts.
        response = api(
            settings,
            f"/api/tasks/?project={pid}&fields=all&page_size={PAGE_SIZE}&page={page}",
        )
        tasks = response if isinstance(response, list) else response.get("tasks", [])
        found.extend(tasks)
        total = None if isinstance(response, list) else response.get("total")
        if not tasks or total is None or len(found) >= total:
            return found
        page += 1


def untouched(task: dict[str, Any]) -> bool:
    """No annotation, skip, or draft by anyone. Missing fields count as touched, to be safe.

    Args:
        task: A task from the Label Studio API.

    Returns:
        True if nobody has worked on the task.
    """
    return (
        task.get("total_annotations", 1) == 0
        and task.get("cancelled_annotations", 1) == 0
        and task.get("draft_exists", True) is False
    )


def as_list(response: Any) -> list[Any]:  # noqa: ANN401
    """Unwrap a reply that is either a bare list or a paginated {'results': [...]} object.

    Args:
        response: A JSON reply from the Label Studio API.

    Returns:
        The list of results.
    """
    if isinstance(response, list):
        return response
    return response.get("results", [])


def tile_key(file: str, size: int, row: int, col: int) -> str:
    """Build the key (file|size|row|col) that identifies a tile.

    Args:
        file: The frame's path, as the tile server names it.
        size: The tile size in pixels.
        row: The tile's row in the frame.
        col: The tile's column in the frame.

    Returns:
        The tile key.
    """
    return f"{file}|{size}|{row}|{col}"


def load_assignment(
    assignee: str,
    path: str,
    max_tier: str,
    tiles: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """This person's tiles from the team assignment file: {tile_key: assignment}.

    Args:
        assignee: The person's name, as it appears in the assignment file.
        path: The assignment file (made with assign_tiles.py).
        max_tier: Load only this tier and the ones before it; empty for all tiers.
        tiles: The tile server's index.

    Returns:
        Each chosen tile's assignment (with its tier and order), by tile key. Exits
        with a message if the file, name, tier, or tile size does not fit.
    """
    file = Path(os.path.expandvars(path)).expanduser()
    if not file.is_file():
        sys.exit(
            f"LABELSTUDIO_ASSIGNEE is {assignee!r}, but the assignment file {file} "
            "does not exist.\n"
            "Create it once for the team with assign_tiles.py and share it, then point\n"
            "LABELSTUDIO_ASSIGNMENTS at it in .env. Leave LABELSTUDIO_ASSIGNEE unset to "
            "load every tile."
        )
    with file.open() as handle:
        spec = json.load(handle)
    mine = spec["assignments"].get(assignee)
    if mine is None:
        names_there = ", ".join(spec["assignments"])
        sys.exit(f"{assignee!r} is not in {file}. Names there: {names_there}")

    names = [t["name"] for t in spec["tiers"]]
    if len(set(names)) != len(names):
        sys.exit(
            f"{file} has repeated tier names ({', '.join(names)}), so a tier limit "
            "would also load later tiers. Make a new assignment file with unique "
            "--tier-names."
        )
    if max_tier:
        if max_tier not in names:
            sys.exit(
                f"LABELSTUDIO_MAX_TIER is {max_tier!r}; the tiers in {file} are: "
                f"{', '.join(names)}"
            )
        allowed = set(names[: names.index(max_tier) + 1])
    else:
        allowed = set(names)

    sizes = {t["tile_size"] for t in tiles}
    if sizes != {spec["tile_size"]}:
        sys.exit(
            f"{file} was made for {spec['tile_size']} px tiles, but the tile server is "
            f"offering {', '.join(str(s) for s in sorted(sizes))} px tiles. Set "
            f"TILESERVER_TILE_SIZE to {spec['tile_size']}, or make a new assignment "
            "file."
        )

    available = {tile_key(t["file"], t["tile_size"], t["row"], t["col"]) for t in tiles}
    everyone = {
        tile_key(a["file"], a["tile_size"], a["row"], a["col"])
        for person_tiles in spec["assignments"].values()
        for a in person_tiles
    }
    chosen, missing = {}, 0
    for a in mine:
        if a["tier"] not in allowed:
            continue
        key = tile_key(a["file"], a["tile_size"], a["row"], a["col"])
        if key in available:
            chosen[key] = a
        else:
            missing += 1
    if missing:
        print(
            f"WARNING: {missing} assigned tile(s) are not in the tile server's index "
            "(frame missing from your data folder?). They were skipped."
        )
    unassigned = len(available - everyone)
    if unassigned:
        print(
            f"WARNING: {unassigned} tile(s) in your data are not in the assignment file "
            "(new frames since it was made?). Nobody will label them until it is "
            "re-made."
        )
    print(
        f"Assignment: {assignee}, tier(s) {', '.join(n for n in names if n in allowed)}: "
        f"{len(chosen)} tile(s)"
    )
    return chosen


def find_or_create_project(settings: Settings, label_config: str) -> int:
    """Reuse the project with our title (updating its interface), or create it.

    Args:
        settings: Where Label Studio is.
        label_config: The labeling interface XML (label_config.xml).

    Returns:
        The project ID.
    """
    payload = {
        "title": TITLE,
        "description": DESCRIPTION,
        "label_config": label_config,
    }
    projects = as_list(api(settings, "/api/projects/?page_size=1000"))
    project = next((p for p in projects if p["title"] == TITLE), None)
    if project:
        pid = project["id"]
        print(f"Reusing project {pid}: {TITLE}")
        api(settings, f"/api/projects/{pid}/", payload, method="PATCH")
        print("Labeling interface updated from label_config.xml")
    else:
        pid = api(settings, "/api/projects/", payload)["id"]
        print(f"Created project {pid}: {TITLE}")
    return pid


def wanted_tasks(
    settings: Settings,
    tiles: list[dict[str, Any]],
    assigned: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Build the task data for every tile that should be loaded, by image URL.

    Args:
        settings: The tile server's URL and the assignee.
        tiles: The tile server's index.
        assigned: This person's assignment from load_assignment(), or None to load
            every tile.

    Returns:
        Task data for each tile to load, keyed by its image URL.
    """
    wanted = {}
    for t in tiles:
        extra = {}
        if assigned is not None:
            a = assigned.get(tile_key(t["file"], t["tile_size"], t["row"], t["col"]))
            if a is None:
                continue
            extra = {
                "tier": a["tier"],
                "order": a["order"],
                "reviewer": settings.assignee,
            }
        file = urllib.parse.quote(t["file"])
        image = (
            f"{settings.tiles}/tile/{file}/{t['tile_size']}/{t['row']}/{t['col']}.png"
        )
        granule = t["file"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        title = f"{granule}  ({t['tile_size']} px tile, row {t['row']}, col {t['col']})"
        if extra:
            title += f"  [{extra['tier']} #{extra['order']}]"
        wanted[image] = {
            "image": image,
            "title": title,
            "source_file": t["file"],
            "tile_size": t["tile_size"],
            "tile_row": t["row"],
            "tile_col": t["col"],
            "x0": t["x0"],
            "y0": t["y0"],
            **extra,
        }
    return wanted


def outdated(
    task: dict[str, Any],
    wanted: dict[str, dict[str, Any]],
    assigned: dict[str, dict[str, Any]] | None,
) -> bool:
    """Untouched task for a tile you should label, but with old or missing tier/order info.

    Args:
        task: An existing task.
        wanted: The task data that should be loaded, by image URL.
        assigned: This person's assignment, or None when loading every tile.

    Returns:
        True if the task should be deleted and loaded again.
    """
    if assigned is None or not untouched(task):
        return False
    new = wanted.get(task["data"].get("image"))
    return new is not None and any(
        task["data"].get(k) != new.get(k) for k in ("tier", "order", "reviewer")
    )


def sync_tasks(
    settings: Settings,
    pid: int,
    wanted: dict[str, dict[str, Any]],
    assigned: dict[str, dict[str, Any]] | None,
) -> None:
    """Make the project's tasks match `wanted`, never deleting work in progress.

    Tasks for tiles that are no longer wanted (from a different TILESERVER_TILE_SIZE,
    a removed frame, or another person's or tier's tiles) are deleted if untouched.
    Anything someone has worked on is kept, and still displays correctly, because its
    URL includes its own tile size.

    Args:
        settings: Where Label Studio is.
        pid: The project ID.
        wanted: The task data that should be loaded, by image URL.
        assigned: This person's assignment, or None when loading every tile.
    """
    existing = existing_tasks(settings, pid)
    stale = [t for t in existing if t["data"].get("image") not in wanted]
    stale_removed = [t for t in stale if untouched(t)]
    refresh = [t for t in existing if outdated(t, wanted, assigned)]
    for t in stale_removed + refresh:
        api(settings, f"/api/tasks/{t['id']}/", method="DELETE")
    if stale_removed:
        print(
            f"Removed {len(stale_removed)} unlabeled task(s) for tiles that are no "
            "longer offered or assigned"
        )
    if refresh:
        print(f"Refreshed {len(refresh)} unlabeled task(s) with their tier and order")
    if len(stale) > len(stale_removed):
        print(
            f"Kept {len(stale) - len(stale_removed)} older task(s) that have labels or "
            "drafts"
        )

    have = {t["data"].get("image") for t in existing} - {
        t["data"].get("image") for t in refresh
    }
    new_tasks = [{"data": data} for image, data in wanted.items() if image not in have]
    if assigned is not None:
        # Tasks get ascending IDs in the order they are added, which is the order
        # they are served.
        new_tasks.sort(key=lambda task: task["data"]["order"])
    for start in range(0, len(new_tasks), IMPORT_BATCH_SIZE):
        batch = new_tasks[start : start + IMPORT_BATCH_SIZE]
        api(settings, f"/api/projects/{pid}/import", batch)
    print(
        f"Added {len(new_tasks)} new tile(s); {len(wanted) - len(new_tasks)} were "
        "already loaded"
    )


def main(env: Mapping[str, str] | None = None) -> None:
    """Set up the project and load the tiles, then print where to label.

    Args:
        env: Settings to use instead of the environment variables (for tests).
    """
    settings = Settings.from_env(os.environ if env is None else env)
    wait_for("Label Studio", settings.url, "labelstudio")
    wait_for("the tile server", settings.tiles, "tileserver")

    pid = find_or_create_project(settings, LABEL_CONFIG.read_text())

    print(f"Indexing HDF5 frames in {settings.image_path} ...")
    print(
        "  (each new frame is scanned once to find its display range; ~10 s to a few minutes)"
    )
    tiles = tile_index(settings.tiles)
    frames = sorted({t["file"] for t in tiles})
    print(f"Found {len(tiles)} tiles with data in {len(frames)} frame(s)")

    assigned = (
        load_assignment(
            settings.assignee, settings.assignments, settings.max_tier, tiles
        )
        if settings.assignee
        else None
    )
    wanted = wanted_tasks(settings, tiles, assigned)
    sync_tasks(settings, pid, wanted, assigned)

    count = api(settings, f"/api/projects/{pid}/")["task_number"]
    print()
    print(f"Tiles to label: {count}")
    if not count:
        print()
        print(
            f"No HDF5 frames found. Put your .h5 files in {settings.image_path} and "
            "run this again."
        )
    print(f"Label here: {settings.url}/projects/{pid}/data")


if __name__ == "__main__":
    main()
