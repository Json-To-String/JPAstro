"""Download the independent Perseus test images. Try --limit 1 or --dry-run first."""

import argparse
import csv
import io
import math
import tempfile
import time
from contextlib import closing
from http.client import HTTPSConnection, HTTPException
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "Sheets/IndependentTestSet_Cleaned.csv"
OUTPUT = ROOT / "Images/TestImgsCleaned_5-9-24"
ENDPOINT = "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"


def cutout_url(row):
    ra, dec = float(row["ra"]), float(row["dec"])
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("Invalid sky coordinates")
    return ENDPOINT + "?" + urlencode(dict(ra=row["ra"], dec=row["dec"],
                                          scale=0.1, width=200, height=200))


def valid_image(path):
    try:
        with Image.open(path) as image:
            image.load()
            return image.format == "PNG" and image.size == (200, 200) and image.mode == "RGB"
    except (OSError, ValueError):
        return False


def fetch(connection, url):
    target = urlsplit(url)
    for attempt in range(4):
        try:
            connection.request("GET", f"{target.path}?{target.query}",
                               headers={"Accept": "image/jpeg"})
            with connection.getresponse() as response:
                # Consume the full body so the next GET can use this socket.
                body = response.read()
                if response.status == 200:
                    return body
                message = f"HTTP {response.status} {response.reason}"
                if response.status not in (408, 429, 500, 502, 503, 504):
                    raise ValueError(message)
                retry_after = response.getheader("Retry-After", "")
        except (OSError, HTTPException) as error:
            connection.close()
            message = str(error)
            retry_after = ""
        if attempt == 3:
            raise OSError(message)
        delay = 2 ** (attempt + 1)
        if retry_after.isdecimal():
            delay = max(delay, int(retry_after))
        print(f"{message}. Retrying in {delay}s ({attempt + 1}/3)", flush=True)
        time.sleep(delay)


def download(connection, url, path):
    with Image.open(io.BytesIO(fetch(connection, url))) as image:
        if image.size != (200, 200) or image.format != "JPEG":
            raise ValueError("Expected a 200 x 200 JPEG from SkyServer")
        rgb = image.convert("RGB")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        rgb.save(tmp, format="PNG")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, help="Process only the first N catalog rows")
    parser.add_argument("--dry-run", action="store_true", help="Preview URLs without downloading")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Seconds between downloads (default 0)")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with args.catalog.open(newline="") as source:
        rows = list(csv.DictReader(source))[:args.limit]
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)
    with closing(HTTPSConnection(urlsplit(ENDPOINT).hostname, timeout=20)) as connection:
        process_rows(connection, rows, args, parser)


def process_rows(connection, rows, args, parser):
    saved = skipped = failed = 0
    for i, row in enumerate(rows, 1):
        name = row["files"]
        if Path(name).name != name or not name.endswith(".png"):
            parser.error(f"Invalid filename {name!r}")
        path = args.output / name
        url = cutout_url(row)
        if args.dry_run:
            print(url, "->", path)
            continue
        if valid_image(path):
            skipped += 1
            continue
        if args.delay and (saved or failed):
            time.sleep(args.delay)
        try:
            download(connection, url, path)
            saved += 1
            print(f"[{i}/{len(rows)}] Saved {name}", flush=True)
        except (OSError, ValueError) as error:
            failed += 1
            print(f"[{i}/{len(rows)}] Failed {name} ({error})", flush=True)
            if failed == 3 and not saved:
                raise SystemExit("First three downloads failed. Check connectivity and the DR16 URL.")
    if not args.dry_run:
        print(f"Saved {saved}, skipped {skipped}, failed {failed}")
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
