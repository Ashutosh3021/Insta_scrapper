#!/usr/bin/env python3
"""
Download transcripts for every YouTube link in a .txt file and merge them into
one .txt, with each video separated by a [===[video title]===] header.

For every video the available transcript tracks are listed, including the
original-audio track. If a video has only one track it is downloaded
automatically. If it has several, choose one:
    Enter = default track        s = skip this video
    a     = auto for all         o = original-audio track
    1d    = use track 1 as the default language for every remaining video

Use --auto to skip all prompts and pick the preferred/first track for every
video (default preferred language: English).

Finished transcripts are cached so a run can resume after a failure. If
YouTube rate-limits the IP, the script stops, keeps what it has, and tells you
to rerun the same command to continue.

Input lines can be bare links or "title | link" lines (as written by
playlist.py --titles). Blank lines and lines starting with "#" are ignored.

Run with the project virtual environment:
    ..\\.venv\\Scripts\\python transcripts.py youtubelinks.txt
    ..\\.venv\\Scripts\\python transcripts.py links.txt -o merged.txt

The youtube-transcript-api package is required:
    ..\\.venv\\Scripts\\python -m pip install youtube-transcript-api
"""
import argparse
import json
import re
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    sys.exit(
        "Error: youtube-transcript-api is not installed.\n"
        "Install it in the project venv with:\n"
        "    ..\\.venv\\Scripts\\python -m pip install youtube-transcript-api"
    )

URL_RE = re.compile(r"https?://\S+")
SEPARATOR = "[===[{}]===]"
OEMBED_URL = "https://www.youtube.com/oembed?format=json&url={}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
DEFAULT_INPUTS = ("youtubelinks.txt", "youtube_links.txt", "links.txt")
CACHE_VERSION = 1
NON_RETRYABLE = {
    "NoTranscriptFound",
    "TranscriptsDisabled",
    "VideoUnavailable",
    "VideoUnplayable",
    "InvalidVideoId",
    "AgeRestricted",
    "PoTokenRequired",
}
BLOCKED_ERRORS = {"RequestBlocked", "IpBlocked"}
ERROR_LABELS = {
    "NoTranscriptFound": "No transcript available",
    "TranscriptsDisabled": "Transcripts disabled",
    "VideoUnavailable": "Video unavailable",
    "VideoUnplayable": "Video unplayable",
    "InvalidVideoId": "Invalid video",
    "AgeRestricted": "Age-restricted video",
    "PoTokenRequired": "Transcript blocked by YouTube",
}


def clean_title(value):
    return " ".join((value or "").split())


def base_language(code):
    return (code or "").split("-")[0].lower()


def language_matches(code, language):
    code = code.lower()
    language = language.lower()
    return code == language or code.startswith(language + "-")


def video_id_from_url(url):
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
            if line.startswith("#"):
                continue
            print(f"Skipping line without a link: {line}", file=sys.stderr)
            continue
        url = match.group(0).rstrip("),;.")
        video_id = video_id_from_url(url)
        if not video_id:
            print(f"Skipping unsupported URL: {url}", file=sys.stderr)
            continue
        if video_id in seen:
            continue
        seen.add(video_id)

        prefix = line[: match.start()].strip()
        title = None
        if prefix and not URL_RE.fullmatch(prefix):
            prefix = re.sub(r"\s*\|\s*$", "", prefix).strip()
            if prefix and not re.fullmatch(r"\d{1,3}%?", prefix):
                title = clean_title(prefix)

        items.append({"url": url, "id": video_id, "title": title})
    return items


def resolve_title(item):
    if item["title"]:
        return item["title"]
    for url in (item["url"], f"https://www.youtube.com/watch?v={item['id']}"):
        request = urllib.request.Request(
            OEMBED_URL.format(urllib.parse.quote(url, safe="")),
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                data = json.loads(response.read().decode("utf-8", "replace"))
        except (OSError, ValueError):
            continue
        title = clean_title(data.get("title"))
        if title:
            return title
    return f"YouTube video {item['id']}"


def transcript_label(transcript, original_code):
    name = transcript.language.strip()
    name = re.sub(r"\s*\((?:auto[- ]?generated|generated)\)\s*$", "", name, flags=re.I)
    is_original = bool(
        original_code
        and base_language(transcript.language_code) == base_language(original_code)
    )
    tags = []
    if is_original:
        tags.append("original audio")
    if transcript.is_generated:
        tags.append("auto-generated")
    elif not is_original:
        tags.append("manual")
    if tags:
        name = f"{name} ({', '.join(tags)})"
    return f"{name} [{transcript.language_code}]"


def order_transcripts(transcripts, preferred):
    preferred = preferred.lower()

    def sort_key(transcript):
        code = transcript.language_code.lower()
        matches = code == preferred or code.startswith(preferred + "-")
        return (not matches, transcript.is_generated, code, transcript.language.lower())

    return sorted(transcripts, key=sort_key)


def detect_language_with_ytdlp(video_id):
    try:
        from yt_dlp import YoutubeDL
    except ImportError:
        return None
    try:
        with YoutubeDL(
            {"skip_download": True, "quiet": True, "no_warnings": True}
        ) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={video_id}", download=False
            )
    except Exception:
        return None
    return (info or {}).get("language")


def infer_original_language(transcripts, video_id):
    manual = [t for t in transcripts if not t.is_generated]
    generated = [t for t in transcripts if t.is_generated]
    if (
        manual
        and generated
        and base_language(manual[0].language_code)
        != base_language(generated[0].language_code)
    ):
        return (
            detect_language_with_ytdlp(video_id)
            or generated[0].language_code
        )
    if manual:
        return manual[0].language_code
    if generated:
        return generated[0].language_code
    return None


def find_transcript_by_language(choices, language):
    if not language:
        return None
    for transcript in choices:
        if language_matches(transcript.language_code, language):
            return transcript
    return None


def ask_choice(prompt):
    sys.stderr.write(prompt)
    sys.stderr.flush()
    line = sys.stdin.readline()
    return line.strip() if line else None


def make_api(proxy_url):
    if proxy_url:
        from youtube_transcript_api.proxies import GenericProxyConfig

        return YouTubeTranscriptApi(
            proxy_config=GenericProxyConfig(https_url=proxy_url)
        )
    return YouTubeTranscriptApi()


def choose_transcript(transcripts, preferred, state, original_code):
    choices = order_transcripts(transcripts, preferred)
    if not choices:
        return None

    if state["default_lang"]:
        chosen = find_transcript_by_language(choices, state["default_lang"])
        if chosen:
            print(
                f"  Using default ({state['default_lang']}): "
                f"{transcript_label(chosen, original_code)}",
                file=sys.stderr,
            )
            return chosen
        chosen = choices[0]
        print(
            f"  Default language {state['default_lang']!r} not available; "
            f"using: {transcript_label(chosen, original_code)}",
            file=sys.stderr,
        )
        return chosen

    if len(choices) == 1:
        print(
            f"  Only transcript: {transcript_label(choices[0], original_code)}",
            file=sys.stderr,
        )
        return choices[0]
    if state["auto"]:
        print(
            f"  Using: {transcript_label(choices[0], original_code)}",
            file=sys.stderr,
        )
        return choices[0]

    print("  Available transcripts:", file=sys.stderr)
    for index, transcript in enumerate(choices, 1):
        print(
            f"    {index}. {transcript_label(transcript, original_code)}",
            file=sys.stderr,
        )

    prompt = (
        f"  Choose [1-{len(choices)}] (Enter=1, s=skip, a=auto, "
        f"o=original audio, 1d=default for all): "
    )
    while True:
        answer = ask_choice(prompt)
        if answer is None:
            print(
                "\n  End of input; switching to auto for remaining videos.",
                file=sys.stderr,
            )
            state["auto"] = True
            print(
                f"  Using: {transcript_label(choices[0], original_code)}",
                file=sys.stderr,
            )
            return choices[0]
        answer = answer.strip().lower()
        if not answer:
            print(
                f"  Using: {transcript_label(choices[0], original_code)}",
                file=sys.stderr,
            )
            return choices[0]
        if answer in ("s", "skip"):
            print("  Skipped.", file=sys.stderr)
            return None
        if answer in ("a", "auto"):
            state["auto"] = True
            print(
                f"  Using: {transcript_label(choices[0], original_code)} "
                "(auto for all remaining)",
                file=sys.stderr,
            )
            return choices[0]
        if answer in ("o", "orig", "original"):
            chosen = find_transcript_by_language(choices, original_code)
            if chosen:
                print(
                    f"  Using original audio: "
                    f"{transcript_label(chosen, original_code)}",
                    file=sys.stderr,
                )
                return chosen
            print(
                "  Original-audio track not available; using option 1.",
                file=sys.stderr,
            )
            return choices[0]
        default_match = re.fullmatch(r"(\d*)d", answer)
        if default_match:
            number = int(default_match.group(1) or "1")
            if 1 <= number <= len(choices):
                chosen = choices[number - 1]
                state["default_lang"] = base_language(chosen.language_code)
                print(
                    f"  Default for all remaining videos: "
                    f"{transcript_label(chosen, original_code)}",
                    file=sys.stderr,
                )
                return chosen
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            chosen = choices[int(answer) - 1]
            print(
                f"  Using: {transcript_label(chosen, original_code)}",
                file=sys.stderr,
            )
            return chosen
        print(
            f"  Please enter 1-{len(choices)}, s, a, o, or Nd.",
            file=sys.stderr,
        )


def join_snippets(fetched):
    parts = []
    for snippet in fetched:
        text = snippet.text.strip()
        if text:
            parts.append(text)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def is_blocked_error(exc):
    name = type(exc).__name__
    text = str(exc).lower()
    return (
        name in BLOCKED_ERRORS
        or "429" in text
        or "too many requests" in text
        or "blocking requests" in text
        or ("blocked" in text and "ip" in text)
    )


def brief_error(exc):
    message = str(exc).strip().splitlines()
    return (message[0] if message else type(exc).__name__)[:200]


def with_retries(action, retries):
    retries = max(int(retries), 1)
    for attempt in range(1, retries + 1):
        try:
            return action(attempt)
        except Exception as exc:
            name = type(exc).__name__
            if name in NON_RETRYABLE or attempt >= retries:
                raise
            if is_blocked_error(exc):
                wait = min(30 * (2 ** (attempt - 1)), 300)
                reason = "YouTube rate limit"
            else:
                wait = min(2 * (2 ** (attempt - 1)), 30)
                reason = name
            print(
                f"  {reason}; retrying in {wait}s "
                f"(attempt {attempt + 1}/{retries})...",
                file=sys.stderr,
            )
            time.sleep(wait)


def wrap_text(text, width):
    if width > 0:
        return textwrap.fill(
            text,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
        )
    return text


def cache_path(cache_dir, video_id):
    return cache_dir / f"{video_id}.json"


def load_cache(cache_dir, video_id):
    if cache_dir is None:
        return None
    try:
        data = json.loads(cache_path(cache_dir, video_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("version") != CACHE_VERSION
        or not data.get("text")
    ):
        return None
    return data


def save_cache(cache_dir, video_id, data):
    if cache_dir is None:
        return
    path = cache_path(cache_dir, video_id)
    temp_path = path.with_name(path.name + ".tmp")
    payload = {"version": CACHE_VERSION, **data}
    try:
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        temp_path.replace(path)
    except OSError as exc:
        print(f"  warning: could not write cache: {exc}", file=sys.stderr)


def write_status_file(status_path, statuses):
    if status_path is None:
        return
    try:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = status_path.with_name(status_path.name + ".tmp")
        temp_path.write_text(
            json.dumps(statuses, ensure_ascii=False, indent=0),
            encoding="utf-8",
        )
        temp_path.replace(status_path)
    except OSError as exc:
        print(f"  warning: could not write status file: {exc}", file=sys.stderr)


def write_section(output, index, title, body):
    if index > 1:
        output.write("\n")
    output.write(SEPARATOR.format(title) + "\n\n")
    output.write(body.rstrip() + "\n")
    output.flush()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Download transcripts for all YouTube links in a .txt file and "
            "merge them into one .txt."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="links .txt file (default: youtubelinks.txt)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="merged transcript .txt (default: <input>_transcripts.txt)",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help=(
            "preferred transcript language, used for the default choice and "
            "auto mode (default: en)"
        ),
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help=(
            "pick the preferred/first transcript for every video without "
            "prompting (falls back to the first available track)"
        ),
    )
    parser.add_argument(
        "--proxy",
        help="HTTP(S) proxy URL for YouTube requests (useful when your IP is blocked)",
    )
    parser.add_argument(
        "--cache-dir",
        help="cache directory for resuming (default: .transcript_cache next to the output)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "ignore cached transcripts (including videos marked as having "
            "none) and fetch everything again"
        ),
    )
    parser.add_argument(
        "--status-file",
        help=(
            "optional JSON file that records each video's outcome "
            "(ok/missing/skipped/failed/pending) for workflow state tracking"
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=100,
        help="wrap transcript lines at N characters; 0 disables wrapping (default: 100)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="seconds to wait between videos (default: 2.0)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="attempts per video for transient errors (default: 4)",
    )
    return parser.parse_args()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()

    input_path = args.input
    if not input_path:
        for candidate in DEFAULT_INPUTS:
            if Path(candidate).is_file():
                input_path = candidate
                break
    if not input_path:
        sys.exit(
            "Error: provide a links .txt file "
            "(e.g. python transcripts.py youtubelinks.txt)."
        )
    input_path = Path(input_path)
    if not input_path.is_file():
        sys.exit(f"Error: file not found: {input_path}")

    items = read_links(input_path)
    if not items:
        sys.exit(f"Error: no YouTube links found in {input_path}.")

    if args.output:
        output_path = Path(args.output)
        if output_path.suffix.lower() != ".txt":
            output_path = output_path.with_name(output_path.name + ".txt")
    else:
        output_path = input_path.with_name(input_path.stem + "_transcripts.txt")
    if output_path.resolve() == input_path.resolve():
        sys.exit("Error: the output file must be different from the input file.")

    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else output_path.parent / ".transcript_cache"
    )
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"Warning: cannot create cache directory {cache_dir}: {exc}", file=sys.stderr)
        cache_dir = None

    try:
        output = output_path.open("w", encoding="utf-8")
    except OSError as exc:
        sys.exit(f"Error: could not write {output_path}: {exc}")

    print(f"Found {len(items)} video(s) in {input_path}", file=sys.stderr)
    print(f"Writing merged transcripts to {output_path}", file=sys.stderr)
    if cache_dir:
        print(f"Cache: {cache_dir}", file=sys.stderr)

    state = {"auto": args.auto, "default_lang": None}
    counts = {"ok": 0, "cached": 0, "skipped": 0, "missing": 0, "failed": 0}
    stopped = False
    status_path = Path(args.status_file) if args.status_file else None
    statuses = {item["id"]: "pending" for item in items}
    write_status_file(status_path, statuses)

    def cache_missing(video_id, title, label, body):
        save_cache(
            cache_dir,
            video_id,
            {
                "title": title,
                "language_code": None,
                "label": label,
                "text": body,
                "status": "missing",
            },
        )

    with output:
        for index, item in enumerate(items, 1):
            cached = None if args.refresh else load_cache(cache_dir, item["id"])
            if cached:
                title = cached.get("title") or resolve_title(item)
                label = cached.get("label") or cached.get("language_code", "cached")
                print(f"[{index}/{len(items)}] {title}", file=sys.stderr)
                print(f"  Cached: {label}", file=sys.stderr)
                counts["cached"] += 1
                statuses[item["id"]] = cached.get("status") or "ok"
                write_status_file(status_path, statuses)
                write_section(
                    output,
                    index,
                    title,
                    wrap_text(cached["text"], args.width),
                )
                continue

            title = resolve_title(item)
            print(f"[{index}/{len(items)}] {title}", file=sys.stderr)
            body = None
            outcome = None
            chosen = None
            original_code = None

            try:
                transcripts = with_retries(
                    lambda _attempt: list(
                        make_api(args.proxy).list(item["id"])
                    ),
                    args.retries,
                )
            except Exception as exc:
                name = type(exc).__name__
                if name in NON_RETRYABLE:
                    counts["missing"] += 1
                    label = ERROR_LABELS.get(name, "No transcript available")
                    body = f"[{label}]"
                    outcome = "missing"
                    cache_missing(item["id"], title, label, body)
                else:
                    counts["failed"] += 1
                    body = f"[Transcript download failed: {name}]"
                    outcome = "failed"
                print(f"  {brief_error(exc)}", file=sys.stderr)
                if is_blocked_error(exc):
                    stopped = True
                    print(
                        "  Stopping to avoid making the YouTube block worse.",
                        file=sys.stderr,
                    )
            else:
                if not transcripts:
                    counts["missing"] += 1
                    label = "No transcript available"
                    body = f"[{label}]"
                    outcome = "missing"
                    cache_missing(item["id"], title, label, body)
                else:
                    original_code = infer_original_language(transcripts, item["id"])
                    chosen = choose_transcript(
                        transcripts, args.lang, state, original_code
                    )
                    if chosen is None:
                        counts["skipped"] += 1
                        body = "[Skipped]"
                        outcome = "skipped"
                    else:
                        def fetch_text(attempt):
                            if attempt == 1:
                                return join_snippets(chosen.fetch())
                            fresh = list(make_api(args.proxy).list(item["id"]))
                            matches = [
                                t
                                for t in fresh
                                if t.language_code == chosen.language_code
                            ]
                            same_kind = [
                                t
                                for t in matches
                                if t.is_generated == chosen.is_generated
                            ]
                            target = (same_kind or matches or [chosen])[0]
                            print(
                                "  Refreshed the transcript URL and retrying.",
                                file=sys.stderr,
                            )
                            return join_snippets(target.fetch())

                        try:
                            text = with_retries(fetch_text, args.retries)
                        except Exception as exc:
                            counts["failed"] += 1
                            body = (
                                "[Transcript download failed: "
                                f"{type(exc).__name__}]"
                            )
                            outcome = "failed"
                            print(
                                f"  failed: {brief_error(exc)}",
                                file=sys.stderr,
                            )
                            if is_blocked_error(exc):
                                stopped = True
                                print(
                                    "  Stopping to avoid making the YouTube "
                                    "block worse.",
                                    file=sys.stderr,
                                )
                        else:
                            counts["ok"] += 1
                            label = transcript_label(chosen, original_code)
                            if text:
                                body = wrap_text(text, args.width)
                                outcome = "ok"
                                save_cache(
                                    cache_dir,
                                    item["id"],
                                    {
                                        "title": title,
                                        "language_code": chosen.language_code,
                                        "label": label,
                                        "text": text,
                                        "status": "ok",
                                    },
                                )
                            else:
                                body = "[Empty transcript]"
                                outcome = "ok"
                                save_cache(
                                    cache_dir,
                                    item["id"],
                                    {
                                        "title": title,
                                        "language_code": chosen.language_code,
                                        "label": label,
                                        "text": body,
                                        "status": "ok",
                                    },
                                )

            write_section(output, index, title, body)
            statuses[item["id"]] = outcome or "pending"
            write_status_file(status_path, statuses)
            if stopped:
                break
            if args.delay > 0 and index < len(items):
                time.sleep(args.delay)

    print(
        f"Done: {counts['ok']} downloaded, {counts['cached']} cached, "
        f"{counts['skipped']} skipped, {counts['missing']} without transcripts, "
        f"{counts['failed']} failed. Saved to {output_path}",
        file=sys.stderr,
    )

    if stopped:
        print(
            "YouTube rate-limited this IP, so the run stopped early. "
            "Finished transcripts are cached. Rerun the same command later "
            "to continue where it stopped.",
            file=sys.stderr,
        )
    elif counts["failed"]:
        print(
            "Some videos failed. Rerun the same command to retry them; "
            "finished transcripts are cached and will be skipped.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
