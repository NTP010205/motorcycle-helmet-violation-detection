"""List or extract selected members from a remote Hugging Face ZIP.

The default operation is metadata-only. Extraction requires the explicit
``--extract`` flag and downloads only the compressed ranges for the requested
members, not the complete archive.
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


ARCHIVES = {
    "part1": "https://huggingface.co/datasets/DeepBug/RideSafe-400/resolve/main/videoset1_videos_part1.zip",
    "part2": "https://huggingface.co/datasets/DeepBug/RideSafe-400/resolve/main/videoset1_videos_part2.zip",
}


class HttpRangeFile(io.RawIOBase):
    """Small seekable HTTP reader backed by validated byte-range requests."""

    def __init__(self, url: str, *, timeout: float = 60.0) -> None:
        self.url = url
        self.timeout = timeout
        self.position = 0
        request = urllib.request.Request(
            url, method="HEAD", headers={"Accept-Encoding": "identity"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            self.length = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag", "")
            if response.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError("Remote server does not advertise byte ranges")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.position + offset
        elif whence == io.SEEK_END:
            target = self.length + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if target < 0:
            raise ValueError("Negative seek position")
        self.position = min(target, self.length)
        return self.position

    def readinto(self, buffer: bytearray | memoryview) -> int:
        if self.position >= self.length or len(buffer) == 0:
            return 0
        end = min(self.length - 1, self.position + len(buffer) - 1)
        request = urllib.request.Request(
            self.url,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes={self.position}-{end}",
                "User-Agent": "TV1-RideSafe-pilot/1.0",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise RuntimeError(
                    f"Expected HTTP 206 for range request, got {response.status}"
                )
            content_range = response.headers.get("Content-Range", "")
            expected_prefix = f"bytes {self.position}-{end}/"
            if not content_range.startswith(expected_prefix):
                raise RuntimeError(f"Unexpected Content-Range: {content_range}")
            data = response.read(len(buffer))
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def _resolve_members(
    archive: zipfile.ZipFile, requested: list[str]
) -> list[zipfile.ZipInfo]:
    infos = archive.infolist()
    if not requested:
        return infos
    selected: list[zipfile.ZipInfo] = []
    for name in requested:
        matches = [info for info in infos if info.filename == name]
        if not matches:
            matches = [info for info in infos if Path(info.filename).name == Path(name).name]
        if len(matches) != 1:
            raise RuntimeError(
                f"Member {name!r} resolved to {len(matches)} entries; exact membership required"
            )
        selected.append(matches[0])
    return selected


def _format_gib(value: int) -> str:
    return f"{value / (1024**3):.3f} GiB"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect or extract selected RideSafe ZIP members via HTTP Range"
    )
    parser.add_argument("--archive", choices=sorted(ARCHIVES), required=True)
    parser.add_argument(
        "--member",
        action="append",
        default=[],
        help="Exact path or basename in the ZIP; repeat for multiple MP4 files",
    )
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.extract and not args.member:
        raise SystemExit("--extract requires at least one --member")
    if args.extract and args.output_dir is None:
        raise SystemExit("--extract requires --output-dir")

    remote = HttpRangeFile(ARCHIVES[args.archive], timeout=args.timeout)
    buffered = io.BufferedReader(remote, buffer_size=1024 * 1024)
    with zipfile.ZipFile(buffered) as archive:
        infos = _resolve_members(archive, args.member)
        print(f"archive={args.archive} remote_size={remote.length} etag={remote.etag}")
        print("member,compressed_bytes,uncompressed_bytes,compression")
        for info in infos:
            print(
                f"{info.filename},{info.compress_size},{info.file_size},{info.compress_type}"
            )
        print(
            f"selected_members={len(infos)} "
            f"selected_compressed_bytes={sum(info.compress_size for info in infos)} "
            f"selected_uncompressed_bytes={sum(info.file_size for info in infos)}"
        )

        if not args.extract:
            print("metadata_only=true; no MP4 member was downloaded")
            return 0

        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        required = sum(info.file_size for info in infos)
        free = shutil.disk_usage(output_dir).free
        safety_required = int(required * 1.10) + 256 * 1024**2
        print(
            f"required_uncompressed={_format_gib(required)} "
            f"required_with_margin={_format_gib(safety_required)} "
            f"free={_format_gib(free)}"
        )
        if free < safety_required:
            raise RuntimeError("Insufficient free disk space for selected members")

        for info in infos:
            target = output_dir / Path(info.filename).name
            partial = target.with_suffix(target.suffix + ".part")
            if target.exists() or partial.exists():
                raise FileExistsError(f"Refusing to overwrite: {target}")
            with archive.open(info) as source, partial.open("xb") as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
            if partial.stat().st_size != info.file_size:
                raise RuntimeError(f"Size mismatch after extracting {info.filename}")
            partial.replace(target)
            print(f"extracted={target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
