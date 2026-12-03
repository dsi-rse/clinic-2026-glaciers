"""Create (or update) the Label Studio project for glacier crevasse segmentation.

Every tile of every HDF5 frame in $DATA_DIR (or $DATA_DIR/$LABELSTUDIO_IMAGE_SUBDIR, if set,
and any subdirectories below it) becomes one task. The tiles themselves are rendered on
request by the tileserver container (tileserver/tileserver.py); a task only holds the tile's
URL.

Optional: if LABELSTUDIO_ASSIGNEE is set, only the tiles assigned to that person in the
assignment file (made once for the team with assign_tiles.py) become tasks. Each task then
also carries its `tier` (small/medium/large), `order`, and `reviewer`, and tasks are added
in `order`, so Label Studio's default sequential sampling serves them in that order.
LABELSTUDIO_MAX_TIER limits loading to that tier and the ones before it.

Safe to re-run: it reuses an existing project and only adds tiles it has not added before,
so `make labelstudio` calls it on every start. Run it again after you add frames to
$DATA_DIR or edit label_config.xml.

It is started by labelstudio/setup.sh, which first loads the variables of .env. Only the
standard library is used. The LABELSTUDIO_* defaults below must match the labelstudio
service in ../docker-compose.yaml.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TITLE = "Glacier crevasse segmentation"
DESCRIPTION = (
    "Hand-drawn crevasse masks, painted in three shades of orange for low, medium, "
    "and high confidence."
)
API_TIMEOUT_SECONDS = 120
INDEX_TIMEOUT_SECONDS = 3600  # a big frame takes a minute or two to scan on a laptop
HEALTH_TRIES = 90  # tries of 2 seconds each: 3 minutes
IMPORT_BATCH_SIZE = 500

Task = dict[str, Any]


@dataclass
class Settings:
    """What the script needs from the environment (the LABELSTUDIO_* variables of .env)."""

    url: str
    token: str
    image_subdir: str
    tileserver_url: str
    assignee: str
    assignments: str
    max_tier: str
    config_file: Path

    @property
    def image_path(self) -> str:
        """The folder with the frames, as shown in messages."""
        return f"$DATA_DIR/{self.image_subdir}" if self.image_subdir else "$DATA_DIR"


def read_settings(env: Mapping[str, str]) -> Settings:
    """Read the settings from the environment, with the defaults of docker-compose.yaml.

    Args:
        env: Environment variables, for example os.environ.

    Returns:
        The settings.
    """
    return Settings(
        url=env.get("LABELSTUDIO_URL", "http://localhost:8080").rstrip("/"),
        token=env.get("LABELSTUDIO_TOKEN", "clinic2026glaciersdevtoken"),
        image_subdir=env.get("LABELSTUDIO_IMAGE_SUBDIR", "").strip("/"),
        tileserver_url=env.get("TILESERVER_URL", "http://localhost:8081").rstrip("/"),
        assignee=env.get("LABELSTUDIO_ASSIGNEE", "").strip(),
        assignments=env.get(
            "LABELSTUDIO_ASSIGNMENTS", str(HERE / "tile_assignments.json")
        ),
        max_tier=env.get("LABELSTUDIO_MAX_TIER", "").strip(),
        config_file=HERE / "label_config.xml",
    )


def api(
    settings: Settings,
    path: str,
    payload: Any = None,  # noqa: ANN401
    method: str | None = None,
) -> Any:  # noqa: ANN401
    """Call the Label Studio API and return the decoded JSON (None if the body is empty).

    Args:
        settings: The settings (address and token of Label Studio).
        path: Path of the endpoint, for example "/api/projects/".
        payload: Data to send as JSON. None sends nothing.
        method: HTTP verb. By default POST with a payload and GET without.

    Returns:
        The decoded JSON of the response.

    Raises:
        SystemExit: If Label Studio cannot be reached or answers with an error.
    """
    data = json.dumps(payload).encode() if payload is not None else None
    verb = method or ("POST" if data else "GET")
    request = urllib.request.Request(  # noqa: S310
        f"{settings.url}{path}", data=data, method=verb
    )
    request.add_header("Authorization", f"Token {settings.token}")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:  # noqa: S310
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        sys.exit(f"{verb} {path} failed with HTTP {error.code}\n{detail}")
    except urllib.error.URLError as error:
        sys.exit(f"Could not reach Label Studio at {settings.url}: {error.reason}")
    return json.loads(body) if body else None


def wait_for(name: str, url: str, service: str) -> None:
    """Wait until a service answers on /health, or stop after 3 minutes.

    Args:
        name: Name of the service, for the messages.
        url: Address of the service.
        service: Name of its docker compose service, to show how to read its log.

    Raises:
        SystemExit: If the service does not come up.
    """
    print(f"Waiting for {name} at {url} ...")
    for _ in range(HEALTH_TRIES):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5):  # noqa: S310
                return
        except OSError:
            time.sleep(2)
    sys.exit(
        f"{name} did not come up in 3 minutes.\n"
        f"Check it with:  docker compose logs {service}"
    )


def tile_index(settings: Settings) -> list[Task]:
    """Every tile with data. Slow the first time a frame is seen: it is scanned once.

    Args:
        settings: The settings (address of the tile server).

    Returns:
        One dict per tile, as given by the /index endpoint of the tile server.

    Raises:
        SystemExit: If the tile server cannot be reached or answers with an error.
    """
    url = f"{settings.tileserver_url}/index"
    try:
        with urllib.request.urlopen(url, timeout=INDEX_TIMEOUT_SECONDS) as response:  # noqa: S310
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        sys.exit(f"Tile server /index failed with HTTP {error.code}\n{detail}")
    except urllib.error.URLError as error:
        sys.exit(
            f"Could not reach the tile server at {settings.tileserver_url}: {error.reason}"
        )


def existing_tasks(settings: Settings, project_id: int) -> list[Task]:
    """All the tasks that are already in the project, page by page.

    Args:
        settings: The settings.
        project_id: Id of the Label Studio project.

    Returns:
        The tasks, with all their fields.
    """
    found: list[Task] = []
    page = 1
    while True:
        # fields=all includes draft_exists, which (unlike "drafts") counts every user's drafts.
        response = api(
            settings,
            f"/api/tasks/?project={project_id}&fields=all&page_size=500&page={page}",
        )
        tasks = response if isinstance(response, list) else response.get("tasks", [])
        found.extend(tasks)
        total = None if isinstance(response, list) else response.get("total")
        if not tasks or total is None or len(found) >= total:
            return found
        page += 1


def is_untouched(task: Task) -> bool:
    """No annotation, skip, or draft by anyone. Missing fields count as touched, to be safe.

    Args:
        task: A task as returned by the API.

    Returns:
        True if nobody has worked on the task.
    """
    return (
        task.get("total_annotations", 1) == 0
        and task.get("cancelled_annotations", 1) == 0
        and task.get("draft_exists", True) is False
    )


def as_list(response: Any) -> list[Any]:  # noqa: ANN401
    """The API returns either a bare list or a paginated {'results': [...]} object.

    Args:
        response: The decoded JSON of the response.

    Returns:
        The list of items.
    """
    if isinstance(response, list):
        return response
    return response.get("results", [])


def tile_key(file: str, size: int, row: int, col: int) -> str:
    """One text that identifies a tile: its frame, tile size, row and column.

    Args:
        file: Frame path, relative to the data folder.
        size: Tile size in pixels.
        row: Tile row.
        col: Tile column.

    Returns:
        The key, for example "nisar_data/A.h5|4096|1|2".
    """
    return f"{file}|{size}|{row}|{col}"


def load_assignment(
    assignee: str, path: str, max_tier: str, tiles: list[Task]
) -> dict[str, Task]:
    """This person's tiles from the team assignment file.

    Args:
        assignee: Name of the person, as in the assignment file.
        path: Path of the assignment file made by assign_tiles.py.
        max_tier: Last tier to load ("" loads all of them).
        tiles: The tiles offered by the tile server.

    Returns:
        {tile_key: assignment} for the tiles of the person in the allowed tiers.

    Raises:
        SystemExit: If the file, the name, the tiers or the tile size do not fit.
    """
    file_path = Path(os.path.expandvars(path)).expanduser()
    if not file_path.is_file():
        sys.exit(
            f"LABELSTUDIO_ASSIGNEE is {assignee!r}, but the assignment file {file_path} does not exist.\n"
            "Create it once for the team with assign_tiles.py and share it, then point\n"
            "LABELSTUDIO_ASSIGNMENTS at it in .env. Leave LABELSTUDIO_ASSIGNEE unset to load every tile."
        )
    spec = json.loads(file_path.read_text())
    mine = spec["assignments"].get(assignee)
    if mine is None:
        sys.exit(
            f"{assignee!r} is not in {file_path}. Names there: {', '.join(spec['assignments'])}"
        )

    names = [tier["name"] for tier in spec["tiers"]]
    if len(set(names)) != len(names):
        sys.exit(
            f"{file_path} has repeated tier names ({', '.join(names)}), so a tier limit would "
            "also load later tiers. Make a new assignment file with unique --tier-names."
        )
    if max_tier:
        if max_tier not in names:
            sys.exit(
                f"LABELSTUDIO_MAX_TIER is {max_tier!r}; the tiers in {file_path} are: {', '.join(names)}"
            )
        allowed = set(names[: names.index(max_tier) + 1])
    else:
        allowed = set(names)

    sizes = {tile["tile_size"] for tile in tiles}
    if sizes != {spec["tile_size"]}:
        sys.exit(
            f"{file_path} was made for {spec['tile_size']} px tiles, but the tile server is offering "
            f"{', '.join(str(size) for size in sorted(sizes))} px tiles. Set TILESERVER_TILE_SIZE to "
            f"{spec['tile_size']}, or make a new assignment file."
        )

    available = {tile_key(t["file"], t["tile_size"], t["row"], t["col"]) for t in tiles}
    everyone = {
        tile_key(a["file"], a["tile_size"], a["row"], a["col"])
        for person_tiles in spec["assignments"].values()
        for a in person_tiles
    }
    chosen: dict[str, Task] = {}
    missing = 0
    for assignment in mine:
        if assignment["tier"] not in allowed:
            continue
        key = tile_key(
            assignment["file"],
            assignment["tile_size"],
            assignment["row"],
            assignment["col"],
        )
        if key in available:
            chosen[key] = assignment
        else:
            missing += 1
    if missing:
        print(
            f"WARNING: {missing} assigned tile(s) are not in the tile server's index (frame missing "
            "from your data folder?). They were skipped."
        )
    unassigned = len(available - everyone)
    if unassigned:
        print(
            f"WARNING: {unassigned} tile(s) in your data are not in the assignment file "
            "(new frames since it was made?). Nobody will label them until it is re-made."
        )
    print(
        f"Assignment: {assignee}, tier(s) {', '.join(n for n in names if n in allowed)}: "
        f"{len(chosen)} tile(s)"
    )
    return chosen


def ensure_project(settings: Settings) -> int:
    """Reuse the project if it exists (updating its labeling interface), else create it.

    Args:
        settings: The settings (the labeling interface is read from label_config.xml).

    Returns:
        The id of the project.
    """
    payload = {
        "title": TITLE,
        "description": DESCRIPTION,
        "label_config": settings.config_file.read_text(),
    }
    projects = as_list(api(settings, "/api/projects/?page_size=1000"))
    project = next((p for p in projects if p["title"] == TITLE), None)
    if project:
        project_id = project["id"]
        print(f"Reusing project {project_id}: {TITLE}")
        api(settings, f"/api/projects/{project_id}/", payload, method="PATCH")
        print("Labeling interface updated from label_config.xml")
    else:
        project_id = api(settings, "/api/projects/", payload)["id"]
        print(f"Created project {project_id}: {TITLE}")
    return project_id


def make_wanted_tasks(
    settings: Settings, tiles: list[Task], assigned: dict[str, Task] | None
) -> dict[str, Task]:
    """The task data of every tile that should be in the project, by image URL.

    Args:
        settings: The settings (address of the tile server, name of the assignee).
        tiles: The tiles offered by the tile server.
        assigned: The tiles of the assignee (None loads every tile).

    Returns:
        {image URL: task data}.
    """
    wanted: dict[str, Task] = {}
    for tile in tiles:
        extra: Task = {}
        if assigned is not None:
            assignment = assigned.get(
                tile_key(tile["file"], tile["tile_size"], tile["row"], tile["col"])
            )
            if assignment is None:
                continue
            extra = {
                "tier": assignment["tier"],
                "order": assignment["order"],
                "reviewer": settings.assignee,
            }
        image = (
            f"{settings.tileserver_url}/tile/{urllib.parse.quote(tile['file'])}"
            f"/{tile['tile_size']}/{tile['row']}/{tile['col']}.png"
        )
        granule = tile["file"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        title = f"{granule}  ({tile['tile_size']} px tile, row {tile['row']}, col {tile['col']})"
        if extra:
            title += f"  [{extra['tier']} #{extra['order']}]"
        wanted[image] = {
            "image": image,
            "title": title,
            "source_file": tile["file"],
            "tile_size": tile["tile_size"],
            "tile_row": tile["row"],
            "tile_col": tile["col"],
            "x0": tile["x0"],
            "y0": tile["y0"],
            **extra,
        }
    return wanted


def is_outdated(task: Task, wanted: dict[str, Task], has_assignment: bool) -> bool:  # noqa: FBT001
    """Untouched task for a tile you should label, but with old or missing tier/order info.

    Args:
        task: A task of the project.
        wanted: The task data that should be in the project, by image URL.
        has_assignment: True if the tiles come from an assignment file.

    Returns:
        True if the task should be deleted and added again with the new information.
    """
    if not has_assignment or not is_untouched(task):
        return False
    new = wanted.get(task["data"].get("image"))
    return new is not None and any(
        task["data"].get(key) != new.get(key) for key in ("tier", "order", "reviewer")
    )


def sync_tasks(
    settings: Settings,
    project_id: int,
    wanted: dict[str, Task],
    has_assignment: bool,  # noqa: FBT001
) -> None:
    """Remove the stale tasks, refresh the outdated ones, and add the new ones.

    Tasks for tiles the tile server no longer offers (or, with an assignment, tiles that are
    not yours or not in a tier you are loading) come from a different TILESERVER_TILE_SIZE, a
    frame that was removed, or an earlier unassigned load. Untouched ones are deleted;
    anything someone has worked on is kept, and still displays correctly, because its URL
    includes its own tile size.

    Args:
        settings: The settings.
        project_id: Id of the Label Studio project.
        wanted: The task data that should be in the project, by image URL.
        has_assignment: True if the tiles come from an assignment file.
    """
    existing = existing_tasks(settings, project_id)
    stale = [t for t in existing if t["data"].get("image") not in wanted]
    stale_removed = [t for t in stale if is_untouched(t)]
    refresh = [t for t in existing if is_outdated(t, wanted, has_assignment)]
    for task in stale_removed + refresh:
        api(settings, f"/api/tasks/{task['id']}/", method="DELETE")
    if stale_removed:
        print(
            f"Removed {len(stale_removed)} unlabeled task(s) for tiles that are no longer offered or assigned"
        )
    if refresh:
        print(f"Refreshed {len(refresh)} unlabeled task(s) with their tier and order")
    if len(stale) > len(stale_removed):
        print(
            f"Kept {len(stale) - len(stale_removed)} older task(s) that have labels or drafts"
        )

    have = {t["data"].get("image") for t in existing} - {
        t["data"].get("image") for t in refresh
    }
    new_tasks = [{"data": data} for image, data in wanted.items() if image not in have]
    if has_assignment:
        # Tasks get ascending IDs in the order they are added, which is the order they are served.
        new_tasks.sort(key=lambda task: task["data"]["order"])
    for start in range(0, len(new_tasks), IMPORT_BATCH_SIZE):
        batch = new_tasks[start : start + IMPORT_BATCH_SIZE]
        api(settings, f"/api/projects/{project_id}/import", batch)
    print(
        f"Added {len(new_tasks)} new tile(s); {len(wanted) - len(new_tasks)} were already loaded"
    )


def main(env: Mapping[str, str] | None = None) -> None:
    """Create or update the Label Studio project and load the tiles as tasks.

    Args:
        env: Environment variables to read the settings from. None uses os.environ.
    """
    settings = read_settings(os.environ if env is None else env)
    wait_for("Label Studio", settings.url, "labelstudio")
    wait_for("the tile server", settings.tileserver_url, "tileserver")
    project_id = ensure_project(settings)

    print(f"Indexing HDF5 frames in {settings.image_path} ...")
    print(
        "  (each new frame is scanned once to find its display range; ~10 s to a few minutes)"
    )
    tiles = tile_index(settings)
    frames = sorted({tile["file"] for tile in tiles})
    print(f"Found {len(tiles)} tiles with data in {len(frames)} frame(s)")

    assigned = (
        load_assignment(
            settings.assignee, settings.assignments, settings.max_tier, tiles
        )
        if settings.assignee
        else None
    )
    wanted = make_wanted_tasks(settings, tiles, assigned)
    sync_tasks(settings, project_id, wanted, has_assignment=assigned is not None)

    count = api(settings, f"/api/projects/{project_id}/")["task_number"]
    print()
    print(f"Tiles to label: {count}")
    if not count:
        print()
        print(
            f"No HDF5 frames found. Put your .h5 files in {settings.image_path} and run this again."
        )
    print(f"Label here: {settings.url}/projects/{project_id}/data")


if __name__ == "__main__":
    main()
