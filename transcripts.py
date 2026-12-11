#!/usr/bin/env python3
"""
Transcribe every YouTube link in a .txt file with the whisper model and merge
everything into one .txt, with each video separated by a [===[video title]===]
header.

How it works, for every video:
    yt-dlp       downloads the audio track only
    ffmpeg       converts it to 16 kHz mono PCM
    whisper-cli  turns it into timestamped text (whisper.cpp, ggml model)

Every line must hold a YouTube link, optionally followed by its title.

Finished transcripts are cached so a run can resume after a failure. If YouTube
rate-limits the IP, the script stops, keeps what it has, and tells you to rerun
the same command to continue.

Input lines can be bare links or "title | link" lines (as written by
playlist.py --titles). Blank lines and lines starting with "#" are ignored.

Setup on your own computer:
    yt-dlp, ffmpeg, and whisper-cli (whisper.cpp) on PATH
    a multilingual ggml model in ~/.cache/whisper/ (e.g. ggml-small.bin)

Run:
    python transcripts.py youtubelinks.txt
    python transcripts.py links.txt -o merged.txt --model ~/.cache/whisper/ggml-large-v3.bin

On a cloud machine YouTube may answer "Sign in to confirm you're not a bot".
Pass --cookies cookies.txt (Netscape format, from a YouTube session) or a
--proxy to clear that block.

The --model, --threads and --whisper options choose the model, the CPU threads
and the whisper-cli program. --lang auto lets whisper detect the language.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL_RE = re.compile(r"https?://\S+")
SEPARATOR = "[===[{}]===]"
OEMBED_URL = "https://www.youtube.com/oembed?format=json&url={}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
DEFAULT_INPUTS = ("youtubelinks.txt", "youtube_links.txt", "links.txt")
CACHE_VERSION = 2
TS_RE = re.compile(
    r"\[(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+):(\d+):(\d+)[.,](\d+)\]\s*(.*)"
)
WHISPER_PROGRESS_RE = re.compile(r"progress\s*=\s*(\d+)\s*%")
NOISE_WORDS = {
    "music", "blank_audio", "silence", "applause", "laughter", "noise",
    "inaudible", "singing", "speaking in foreign language", "no speech",
}
BLOCKED_RE = re.compile(
    r"HTTP Error 429|too many requests|rate.?limit|not a bot"
    r"|blocking requests|IP.*blocked",
    re.I,
)
NO_AUDIO_RE = re.compile(
    r"requested format is not available|only images are available"
    r"|no video formats found|does not have any audio",
    re.I,
)
UNAVAILABLE_RE = re.compile(
    r"this content isn.t available|video unavailable|is not available"
    r"|private video|video is private|members.only|join this channel"
    r"|has been removed|no longer available|account.*terminated"
    r"|was deleted|does not exist",
    re.I,
)


class Blocked(Exception):
    """YouTube refuses this IP for a while - stop the whole run."""


class Missing(Exception):
    """Nothing can be transcribed for this video (no audio, gone, private)."""


class Failed(Exception):
    """Transient problem with this video; a rerun may work."""


def clean_title(value):
    return " ".join((value or "").split())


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


def find_tool(names, extra=()):
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    for path in extra:
        if Path(path).is_file():
            return str(Path(path).resolve())
    return None


def run(cmd):
    return subprocess.run(
        [str(part) for part in cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def brief_error(exc):
    message = str(exc).strip().splitlines()
    return (message[0] if message else type(exc).__name__)[:200]


def error_tail(prefix, result):
    lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    detail = " | ".join(lines[-2:]) if lines else f"exit code {result.returncode}"
    return f"{prefix}: {detail}"


def classify(error):
    """Turn a tool error into Missing, Blocked or Failed."""
    text = str(error)
    if BLOCKED_RE.search(text):
        return Blocked(text)
    if NO_AUDIO_RE.search(text) or UNAVAILABLE_RE.search(text):
        return Missing(text)
    return Failed(text)


# ----------------------------------------------------------------------------
# step 1: download the audio
# ----------------------------------------------------------------------------
def download_audio(source, workdir, yt_dlp, proxy, cookies=None):
    local = Path(source)
    if local.is_file():
        return local

    target = workdir / "audio.%(ext)s"
    cmd = [
        yt_dlp, "--no-playlist", "--no-warnings", "--no-progress",
        "--retries", "5", "--fragment-retries", "5",
        "-f", "bestaudio/best",
        "-o", str(target),
    ]
    if proxy:
        cmd += ["--proxy", proxy]
    if cookies:
        cmd += ["--cookies", cookies]
    cmd.append(source)

    result = run(cmd)
    files = [
        path for path in workdir.glob("audio.*")
        if path.suffix not in (".part", ".ytdl")
    ]
    if result.returncode != 0 or not files:
        raise classify(error_tail("download failed", result))
    return files[0]


def to_wav(media, wav):
    result = run([
        "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
        "-i", media, "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", wav,
    ])
    if result.returncode != 0 or not Path(wav).is_file():
        raise Missing(error_tail("no usable audio", result))
    return Path(wav)


# ----------------------------------------------------------------------------
# step 2: whisper
# ----------------------------------------------------------------------------
def is_noise(text):
    stripped = re.sub(r"[\[\]\(\)\*♪_\s\.\-]+", " ", text).strip().lower()
    if not stripped:
        return True
    return stripped.replace(" ", "_") in {
        word.replace(" ", "_") for word in NOISE_WORDS
    } or stripped in NOISE_WORDS


def parse_segments(text, lang):
    """Read whisper-cli's timestamped lines into (start, end, text) tuples."""
    segments = []
    language = lang
    for line in text.splitlines():
        found = re.search(r"auto-detected language:\s*(\w+)", line)
        if found:
            language = found.group(1)
            continue
        match = TS_RE.match(line.strip())
        if not match:
            continue
        h1, m1, s1, _, h2, m2, s2, _, spoken = match.groups()
        spoken = spoken.strip()
        if is_noise(spoken):
            continue
        start = int(h1) * 3600 + int(m1) * 60 + int(s1)
        end = int(h2) * 3600 + int(m2) * 60 + int(s2)
        segments.append((start, end, spoken))
    return segments, language


def transcribe(wav, whisper, model, lang, threads):
    cmd = [whisper, "-m", model, "-f", wav, "-l", lang, "-t", str(threads)]
    result = run(cmd)

    if result.returncode != 0:
        problems = [
            line.strip() for line in result.stderr.splitlines()
            if re.search(r"error|failed|assert|cannot|unable", line, re.I)
        ]
        message = " | ".join(problems[-2:]) if problems else (
            f"whisper failed (exit code {result.returncode})"
        )
        raise Failed(message)

    segments, detected = parse_segments(result.stdout + "\n" + result.stderr, lang)
    if not segments:
        raise Missing("no speech detected - music or sound only")
    return segments, detected


def fmt_time(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def wrap_text(text, width):
    if width > 0:
        return textwrap.fill(
            text,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
        )
    return text


def format_segments(segments, width):
    lines = []
    for start, end, spoken in segments:
        prefix = f"[{fmt_time(start)} - {fmt_time(end)}] "
        inner = max(width - len(prefix), 20) if width > 0 else 0
        body = wrap_text(spoken, inner)
        parts = body.splitlines() or [""]
        lines.append(prefix + parts[0])
        for extra in parts[1:]:
            lines.append(" " * len(prefix) + extra)
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# cache + output
# ----------------------------------------------------------------------------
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


def pick_model(requested):
    if requested:
        return requested
    cache = Path.home() / ".cache" / "whisper"
    for name in (
        "ggml-small.bin", "ggml-base.bin", "ggml-medium.bin", "ggml-large-v3.bin",
    ):
        if (cache / name).is_file():
            return str(cache / name)
    models = sorted(cache.glob("ggml-*.bin")) if cache.is_dir() else []
    return str(models[0]) if models else None


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Download the audio of every YouTube link in a .txt file, "
            "transcribe it with whisper, and merge everything into one .txt."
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
        default="auto",
        help="whisper language: auto, en, hi ... (default: auto)",
    )
    parser.add_argument(
        "--model",
        help="path to a multilingual ggml whisper model (default: first in ~/.cache/whisper)",
    )
    parser.add_argument(
        "--whisper",
        help="path to whisper-cli (default: whisper-cli on PATH or whisper.cpp/build/bin)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="whisper threads (default: 4)",
    )
    parser.add_argument(
        "--proxy",
        help="HTTP(S) proxy URL used by yt-dlp (useful when your IP is blocked)",
    )
    parser.add_argument(
        "--cookies",
        help=(
            "Netscape cookies.txt exported from a YouTube session; yt-dlp sends "
            "it, which clears the 'Sign in to confirm you're not a bot' block on "
            "cloud machines"
        ),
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
            "none) and transcribe everything again"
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
    parser.add_argument(
        "--auto",
        action="store_true",
        help="kept for compatibility - this tool never prompts",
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

    # ---- check the tools ----
    yt_dlp = find_tool(["yt-dlp", "yt_dlp"])
    whisper = args.whisper or find_tool(
        ["whisper-cli", "whisper-cpp", "main"],
        ["whisper.cpp/build/bin/whisper-cli"],
    )
    problems = []
    if not yt_dlp:
        problems.append("yt-dlp not found")
    if not find_tool(["ffmpeg"]):
        problems.append("ffmpeg not found")
    if not whisper:
        problems.append("whisper-cli not found (build whisper.cpp or set --whisper)")
    model = pick_model(args.model)
    if not model or not Path(model).is_file():
        problems.append(
            "whisper model not found (put a ggml-*.bin model in ~/.cache/whisper/ "
            "or pass --model)"
        )
    elif ".en." in Path(model).name and args.lang not in ("en", "auto"):
        problems.append(
            f"{Path(model).name} is English-only; use a multilingual model "
            f"(no '.en') for {args.lang}"
        )
    if problems:
        sys.exit("Setup problem:\n  - " + "\n  - ".join(problems))

    items = read_links(input_path)
    if not items:
        sys.exit(f"Error: no YouTube links found in {input_path}.")

    if args.cookies and not Path(args.cookies).is_file():
        sys.exit(f"Error: cookies file not found: {args.cookies}")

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

    model_name = Path(model).name
    print(f"Found {len(items)} video(s) in {input_path}", file=sys.stderr)
    print(f"Writing merged transcripts to {output_path}", file=sys.stderr)
    print(f"Whisper model: {model_name}   Language: {args.lang}", file=sys.stderr)
    if cache_dir:
        print(f"Cache: {cache_dir}", file=sys.stderr)

    counts = {"ok": 0, "cached": 0, "missing": 0, "failed": 0}
    stopped = False
    status_path = Path(args.status_file) if args.status_file else None
    statuses = {item["id"]: "pending" for item in items}
    write_status_file(status_path, statuses)

    def remember(video_id, title, label, body, status):
        save_cache(
            cache_dir,
            video_id,
            {
                "title": title,
                "label": label,
                "text": body,
                "status": status,
            },
        )

    def attempt(item, workdir):
        """Download and transcribe one video once."""
        media = download_audio(
            item["url"], workdir, yt_dlp, args.proxy, args.cookies
        )
        wav = to_wav(media, workdir / "audio.wav")
        return transcribe(wav, whisper, model, args.lang, args.threads)

    with output:
        for index, item in enumerate(items, 1):
            cached = None if args.refresh else load_cache(cache_dir, item["id"])
            if cached:
                title = cached.get("title") or resolve_title(item)
                label = cached.get("label") or "cached"
                print(f"[{index}/{len(items)}] {title}", file=sys.stderr)
                print(f"  Cached: {label}", file=sys.stderr)
                counts["cached"] += 1
                statuses[item["id"]] = cached.get("status") or "ok"
                write_status_file(status_path, statuses)
                write_section(output, index, title, cached["text"])
                continue

            title = resolve_title(item)
            print(f"[{index}/{len(items)}] {title}", file=sys.stderr)

            body = None
            outcome = None
            label = None
            retries = max(int(args.retries), 1)
            for attempt_number in range(1, retries + 1):
                workdir = Path(tempfile.mkdtemp(prefix="yt_whisper_"))
                try:
                    segments, detected = attempt(item, workdir)
                except Blocked as exc:
                    print(f"  {brief_error(exc)}", file=sys.stderr)
                    outcome = "failed"
                    body = "[Transcript download failed: YouTube blocked this IP]"
                    stopped = True
                    print(
                        "  Stopping to avoid making the YouTube block worse.",
                        file=sys.stderr,
                    )
                    break
                except Missing as exc:
                    print(f"  {brief_error(exc)}", file=sys.stderr)
                    outcome = "missing"
                    body = f"[{brief_error(exc)}]"
                    break
                except Failed as exc:
                    print(f"  {brief_error(exc)}", file=sys.stderr)
                    if attempt_number >= retries:
                        outcome = "failed"
                        body = f"[Transcription failed: {brief_error(exc)}]"
                        break
                    wait = min(10 * (2 ** (attempt_number - 1)), 120)
                    print(
                        f"  retrying in {wait}s "
                        f"(attempt {attempt_number + 1}/{retries})...",
                        file=sys.stderr,
                    )
                    time.sleep(wait)
                else:
                    body = format_segments(segments, args.width)
                    outcome = "ok"
                    label = f"whisper {model_name} [{detected}]"
                    counts["ok"] += 1
                    print(f"  Transcribed ({detected})", file=sys.stderr)
                    break
                finally:
                    shutil.rmtree(workdir, ignore_errors=True)

            if outcome == "missing":
                counts["missing"] += 1
                label = f"whisper {model_name}"
            elif outcome == "failed":
                counts["failed"] += 1
                label = f"whisper {model_name}"

            write_section(output, index, title, body or "[No transcript]")
            statuses[item["id"]] = outcome or "pending"
            write_status_file(status_path, statuses)
            if outcome in ("ok", "missing") and body:
                remember(item["id"], title, label, body, outcome)
            if stopped:
                break
            if args.delay > 0 and index < len(items):
                time.sleep(args.delay)

    print(
        f"Done: {counts['ok']} transcribed, {counts['cached']} cached, "
        f"{counts['missing']} without audio/speech, "
        f"{counts['failed']} failed. Saved to {output_path}",
        file=sys.stderr,
    )

    if stopped:
        print(
            "YouTube blocked this IP ('Sign in to confirm you're not a bot'), "
            "so the run stopped early. Finished transcripts are cached. "
            "Pass --cookies with a cookies.txt from a YouTube session, or use "
            "--proxy, then rerun the same command to continue.",
            file=sys.stderr,
        )
        if os.environ.get("GITHUB_ACTIONS"):
            print(
                "::error::YouTube blocked this runner's IP. Add the repository "
                "secret YT_COOKIES (a cookies.txt from a YouTube session) or "
                "YT_PROXY, then rerun."
            )
        sys.exit(2)
    elif counts["failed"]:
        print(
            "Some videos failed. Rerun the same command to retry them; "
            "finished transcripts are cached and will be skipped.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
