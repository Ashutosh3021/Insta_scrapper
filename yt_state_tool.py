#!/usr/bin/env python3
"""State helpers for the YouTube transcript workflow.

Commands:
    init  --links FILE --state FILE
    plan  --state FILE --chunks N --out-dir DIR
    apply --state FILE --chunks-dir DIR [--previous-done N] [--summary FILE]
    build --state FILE --chunks-dir DIR --out FILE

The state file is tab-separated:
    # yt state
    # links_file: youtubelinks.txt
    # id<TAB>status<TAB>url<TAB>title

status 1 = done (transcript saved, or no transcript exists)
status 2 = not finished yet (pending or a transient failure)
"""
import argparse
import json
import re
import sys
from pathlib import Path

URL_RE = re.compile(r"https?://\S+")
DONE = "1"
PENDING = "2"
TERMINAL = {"ok": DONE, "missing": DONE, "skipped": DONE}


def clean_title(value):
    return " ".join((value or "").split())


def video_id_from_url(url):
    import urllib.parse

    parts = urllib.parse.urlsplit(url)
    host = parts.netloc.lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        return parts.path.strip("/").split("/")[0] or None
    if not host.endswith("youtube.com"):
        return None
    if parts.path == "/watch":
        return urllib.parse.parse_qs(parts.query).get("v", [None])[0]
    match = re.match(r"^/(?:shorts|embed|live|v)/([^/?#]+)", parts.path)
    return match.group(1) if match else None


def read_links(path):
    items = []
    seen = set()
    for raw_line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = URL_RE.search(line)
        if not match:
            continue
        url = match.group(0).rstrip("),;.")
        video_id = video_id_from_url(url)
        if not video_id or video_id in seen:
            continue
        seen.add(video_id)

        prefix = line[: match.start()].strip()
        title = ""
        if prefix and not URL_RE.fullmatch(prefix):
            prefix = re.sub(r"\s*\|\s*$", "", prefix).strip()
            if prefix and not re.fullmatch(r"\d{1,3}%?", prefix):
                title = clean_title(prefix)

        items.append(
            {"id": video_id, "status": PENDING, "url": url, "title": title}
        )
    return items


def parse_state(path):
    links_file = ""
    rows = []
    for raw_line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.rstrip("\r\n")
        if line.startswith("# links_file:"):
            links_file = line.split(":", 1)[1].strip()
            continue
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t", 3)
        if len(fields) < 3:
            continue
        row = {
            "id": fields[0],
            "status": fields[1] if fields[1] in (DONE, PENDING) else PENDING,
            "url": fields[2],
            "title": fields[3] if len(fields) > 3 else "",
        }
        rows.append(row)
    return links_file, rows


def write_state(path, links_file, rows):
    path = Path(path)
    lines = [
        "# yt state",
        f"# links_file: {links_file}",
        "# id\tstatus\turl\ttitle",
    ]
    for row in rows:
        lines.append(
            "\t".join(
                [row["id"], row["status"], row["url"], row.get("title", "")]
            )
        )
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(path)


def output_name(links_file):
    if not links_file:
        return "youtubelinks_transcripts.txt"
    return f"{Path(links_file).stem}_transcripts.txt"


def emit(values):
    for key, value in values.items():
        print(f"{key}={value}")


def cmd_init(args):
    links = Path(args.links)
    if not links.is_file():
        sys.exit(f"Error: links file not found: {links}")
    rows = read_links(links)
    write_state(args.state, str(links), rows)
    print(f"Created {args.state} with {len(rows)} video(s) from {links}")


def cmd_plan(args):
    links_file, rows = parse_state(args.state)
    total = len(rows)
    done = sum(1 for row in rows if row["status"] == DONE)
    todo = total - done
    chunks = max(int(args.chunks), 1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    include = []
    if total:
        for index in range(chunks):
            start = index * total // chunks
            end = (index + 1) * total // chunks
            chunk_rows = rows[start:end]
            if not chunk_rows:
                continue
            number = len(include) + 1
            lines = []
            for row in chunk_rows:
                title = row.get("title", "")
                lines.append(
                    f"{title} | {row['url']}" if title else row["url"]
                )
            (out_dir / f"chunk_{number}_input.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            include.append({"chunk": str(number)})

    emit(
        {
            "matrix": json.dumps({"include": include}, separators=(",", ":")),
            "todo": todo,
            "total": total,
            "done": done,
            "links_file": links_file,
            "output": output_name(links_file),
        }
    )


def load_statuses(chunks_dir):
    statuses = {}
    for path in sorted(Path(chunks_dir).glob("chunk_*_status.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            statuses.update(data)
    return statuses


def cmd_apply(args):
    links_file, rows = parse_state(args.state)
    statuses = load_statuses(args.chunks_dir)
    previous_done = int(args.previous_done or 0)

    gained = 0
    for row in rows:
        outcome = statuses.get(row["id"])
        if outcome in TERMINAL:
            if row["status"] != DONE:
                gained += 1
            row["status"] = DONE
        elif outcome in ("failed", "pending") and row["status"] != DONE:
            row["status"] = PENDING

    write_state(args.state, links_file, rows)

    total = len(rows)
    done = sum(1 for row in rows if row["status"] == DONE)
    remaining = total - done
    progress = done > previous_done

    if args.summary:
        lines = [
            "## YouTube transcripts",
            "",
            f"- videos: {total}",
            f"- done: {done}",
            f"- remaining: {remaining}",
            f"- finished this run: {gained}",
            "",
        ]
        left = [row for row in rows if row["status"] != DONE]
        if left:
            lines.append("### Remaining")
            lines.append("")
            for row in left[:100]:
                title = row.get("title") or row["id"]
                lines.append(f"- {title} - {row['url']}")
            if len(left) > 100:
                lines.append(f"- ... and {len(left) - 100} more")
            lines.append("")
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text("\n".join(lines), encoding="utf-8")

    emit(
        {
            "done": done,
            "remaining": remaining,
            "progress": "true" if progress else "false",
            "gained": gained,
        }
    )


def build_key(path):
    match = re.search(r"chunk_(\d+)\.txt$", path.name)
    return int(match.group(1)) if match else 0


def cmd_build(args):
    chunks_dir = Path(args.chunks_dir)
    parts = []
    for path in sorted(chunks_dir.glob("chunk_*.txt"), key=build_key):
        try:
            text = path.read_text(encoding="utf-8-sig").strip()
        except OSError:
            continue
        if text:
            parts.append(text)

    target = Path(args.out)
    if not parts:
        print(f"No finished sections yet; leaving {target} unchanged.")
        return
    target.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"Merged {len(parts)} chunk file(s) into {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init")
    init.add_argument("--links", required=True)
    init.add_argument("--state", required=True)
    init.set_defaults(func=cmd_init)

    plan = sub.add_parser("plan")
    plan.add_argument("--state", required=True)
    plan.add_argument("--chunks", default="10")
    plan.add_argument("--out-dir", required=True)
    plan.set_defaults(func=cmd_plan)

    apply = sub.add_parser("apply")
    apply.add_argument("--state", required=True)
    apply.add_argument("--chunks-dir", required=True)
    apply.add_argument("--previous-done", default="0")
    apply.add_argument("--summary")
    apply.set_defaults(func=cmd_apply)

    build = sub.add_parser("build")
    build.add_argument("--state", required=True)
    build.add_argument("--chunks-dir", required=True)
    build.add_argument("--out", required=True)
    build.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
