#!/usr/bin/env python3
"""
slice_compressed.py - copy a range of lines out of a compressed file and write
them to a plain text file.

The input is decompressed in chunks and written line by line, so memory use stays
constant no matter how large the archive is.

Requires Python 3.8 or newer (developed and tested against 3.11).

Quick start
-----------
    python3 slice_compressed.py <compressed-file> <start-line> <lines> <output-file>
    python3 slice_compressed.py help        # detailed argument documentation
    python3 slice_compressed.py            # prompted mode (validates each answer)
"""

from __future__ import annotations

import argparse
import bz2
import codecs
import gzip
import logging
import lzma
import os
import sys
import tarfile
import time
import zipfile
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator, Optional, Tuple, TypeVar

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

PROGRAM = "slice_compressed.py"
VERSION = "2.0.0"
MIN_PYTHON = (3, 8)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

LOG = logging.getLogger(PROGRAM)

HEADER_PROBE = 512          # bytes read to identify the container (tar header @ 257)
CHUNK_SIZE = 64 * 1024      # decompression read chunk size
PROGRESS_INTERVAL = 50_000  # log a progress line this often

GZIP_MAGIC = b"\x1f\x8b"
BZ2_MAGIC = b"BZh"
XZ_MAGIC = b"\xfd7zXZ\x00"
ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
TAR_USTAR_OFFSET = 257
TAR_USTAR_MARKER = b"ustar"

#: Registry of single-stream decompressors. Each entry is (name, magic, opener)
#: where `opener(path)` returns a binary, chunk-readable, context-managed object.
#: Add a row here to teach the script about another format.
_COMPRESSED_OPENERS: Tuple[Tuple[str, bytes, Callable[[Path], object]], ...] = (
    ("gzip", GZIP_MAGIC, gzip.open),        # .gz / .gzip
    ("bzip2", BZ2_MAGIC, bz2.open),         # .bz2
    ("xz", XZ_MAGIC, lzma.open),            # .xz / .lzma / .tlz
)

OPENERS: dict = {name: fn for name, _, fn in _COMPRESSED_OPENERS}

FORMAT_LABELS = {
    "gzip": "gzip compressed",
    "bzip2": "bzip2 compressed",
    "xz": "xz/lzma compressed",
    "zip": "ZIP archive",
    "tar": "TAR archive",
    "plain": "uncompressed text",
}

T = TypeVar("T")           # PEP 695 inline generics (`def f[T]()`) need Python 3.12

DESCRIPTION = (
    f"{PROGRAM} {VERSION} - copy a range of lines from a compressed file into a\n"
    "plain (uncompressed) text file.  Input is decompressed in chunks and written\n"
    "line by line, so memory usage does not grow with the size of the archive."
)

EPILOG = f"""
ARGUMENTS (positional - supply all four together, or none at all)

  COMPRESSED_FILE
      Path and name of the file to read.  Recognised containers: gzip (.gz),
      bzip2 (.bz2), xz/lzma (.xz, .lzma), ZIP archives, TAR archives including
      .tar.gz / .tgz / .tar.bz2 / .tar.xz, and plain text files (accepted as a
      convenience).  '~' is expanded and enclosing quotes are stripped.  When an
      archive holds several files the first regular member is used unless
      --member names another one.

  START_LINE
      1-based number of the first line to copy; the very first line of the file
      is line 1.  Must be a positive integer.

  LINE_COUNT
      How many lines to copy, counting from START_LINE.  Either a positive
      integer or the word 'all' (meaning: from START_LINE to end of file).  If
      fewer lines than requested remain, only those are copied and a warning is
      logged.

  OUTPUT_FILE
      Path and name of the plain text file that receives the selected lines.
      Missing parent directories are created.  An existing output file is only
      replaced when --force is given (or after you confirm it in prompted mode).
      The output path must not be the same file as COMPRESSED_FILE.

FLAGS
  -m, --member NAME     Member to read inside a ZIP/TAR archive.
  -e, --encoding NAME   Text encoding used for input and output (default: utf-8).
      --errors POLICY   Decoding policy for input: strict | replace | ignore.
  -f, --force           Overwrite OUTPUT_FILE if it already exists.
  -v, --verbose         Repeat for more diagnostics (-vv for debug level).
  -q, --quiet           Errors only.
  -h, --help            Show this help (the bare word 'help' works too).

EXAMPLES
  # Copy lines 100-149 of a gzipped log into report.txt
  {PROGRAM} server.log.gz 100 50 report.txt

  # Print the documentation
  {PROGRAM} help

  # Prompted mode - no arguments at all, each answer is validated as it is typed
  {PROGRAM}

  # Everything from line 5000 onwards out of one member of a .tar.gz archive
  {PROGRAM} backup.tar.gz 5000 all /tmp/data.sql --member backup/sql/data.sql

  # Non-UTF-8 input, undecodable bytes replaced rather than raising
  {PROGRAM} notes.txt.bz2 1 100 out.txt --encoding cp1252 --errors replace

NOTES
  * Lines are never held in memory as a whole; the stream is read in 64 KiB
    chunks and split incrementally.
  * Compressed streams have no random access, so copying from line N still
    requires decompressing everything that precedes line N.
  * Input lines terminated by \\r\\n, \\r or \\n are all accepted and rewritten with
    Unix (\\n) endings; a missing final newline is added to the output.
  * --errors governs input decoding only.  Characters that cannot be encoded for
    the chosen output encoding are written as '?' rather than aborting the run.
  * Exit codes: 0 success, 1 run-time error, 2 argument/validation error,
    130 interrupted by the user (Ctrl-C / Ctrl-D).
"""

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class SliceError(Exception):
    """Base class for errors reported to the user without a traceback."""

    exit_code = EXIT_ERROR


class ValidationError(SliceError):
    """An argument (or prompted value) failed validation."""

    exit_code = EXIT_USAGE


class OverwriteRequested(ValidationError):
    """The output file already exists and overwriting was not confirmed."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"output file already exists: {path} (use --force to replace it)")
        self.path = path


class Cancelled(SliceError):
    """The user aborted while answering a prompt."""

    exit_code = EXIT_INTERRUPTED


# --------------------------------------------------------------------------- #
# Argument parsing / help
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser.

    All positional values are kept as raw strings so that the very same
    validators are used for command line mode and prompted mode.
    """
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("source", nargs="?", metavar="COMPRESSED_FILE",
                        help="path of the compressed file to read")
    parser.add_argument("start_line", nargs="?", metavar="START_LINE",
                        help="1-based number of the first line to copy")
    parser.add_argument("line_count", nargs="?", metavar="LINE_COUNT",
                        help="number of lines to copy, or 'all'")
    parser.add_argument("output", nargs="?", metavar="OUTPUT_FILE",
                        help="path of the plain text file to write")

    parser.add_argument("-m", "--member", metavar="NAME", default=None,
                        help="member to read inside a ZIP/TAR archive (default: first file)")
    parser.add_argument("-e", "--encoding", metavar="NAME", default="utf-8",
                        help="text encoding for input and output (default: utf-8)")
    parser.add_argument("--errors", choices=("strict", "replace", "ignore"),
                        default="replace",
                        help="how to handle undecodable input bytes (default: replace)")
    parser.add_argument("-f", "--force", action="store_true",
                        help="overwrite OUTPUT_FILE if it already exists")
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="show more information (repeatable)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="only report errors")
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {VERSION}")
    return parser


def print_detailed_help(parser: argparse.ArgumentParser) -> None:
    """Print the full usage/argument documentation."""
    print(parser.format_help().rstrip())


def help_requested(argv: list) -> bool:
    """True when the user asked for help by word ('help'), not by flag."""
    return any(token.casefold() in {"help", "?"} for token in argv if not token.startswith("-"))


# --------------------------------------------------------------------------- #
# Validation (shared by command line mode and prompted mode)
# --------------------------------------------------------------------------- #


def clean_path_argument(raw: Optional[str], required_message: str) -> Path:
    """Normalise a user supplied path (strip blanks/quotes, expand '~')."""
    text = (raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    if not text:
        raise ValidationError(required_message)
    return Path(os.path.expanduser(text))


def parse_start_line(raw: Optional[str]) -> int:
    """Validate the starting line number (1-based, positive integer)."""
    text = (raw or "").strip()
    if not text:
        raise ValidationError("a starting line number is required (1-based positive integer)")
    try:
        value = int(text, 10)
    except ValueError:
        raise ValidationError(
            f"'{text}' is not a valid line number; expected an integer such as 1 or 250") from None
    if value < 1:
        raise ValidationError(
            "the starting line number must be 1 or greater (counting starts at the first line)")
    return value


def parse_line_count(raw: Optional[str]) -> Optional[int]:
    """Validate the line count. Returns None when 'all' was given."""
    text = (raw or "").strip()
    if not text:
        raise ValidationError("a line count is required (a positive integer, or 'all')")
    if text.casefold() in {"all", "*"}:
        return None
    try:
        value = int(text, 10)
    except ValueError:
        raise ValidationError(
            f"'{text}' is not a valid line count; expected a positive integer or 'all'") from None
    if value < 1:
        raise ValidationError("the line count must be a positive integer, or the word 'all'")
    return value


def validate_encoding(raw: Optional[str]) -> str:
    """Validate an encoding name against Python's codec registry."""
    text = (raw or "").strip()
    if not text:
        raise ValidationError("an encoding name is required (for example utf-8)")
    try:
        return codecs.lookup(text).name
    except LookupError:
        raise ValidationError(
            f"'{text}' is not a known encoding; use a name from the 'encodings' package, "
            f"or utf-8") from None


def validate_source_path(raw: Optional[str], encoding: str = "utf-8") -> Path:
    """Validate the compressed input file: exists, is a file, readable, recognised."""
    path = clean_path_argument(raw, "the path of the compressed file to read is required")
    if not path.exists():
        raise ValidationError(f"input file does not exist: {path}")
    if path.is_dir():
        raise ValidationError(f"'{path}' is a directory; expected a compressed file")
    if not os.access(path, os.R_OK):
        raise ValidationError(f"input file is not readable: {path}")
    detect_format(path, encoding=encoding)  # raises ValidationError when unusable
    return path


def validate_output_path(raw: Optional[str], *, force: bool = False,
                         source: Optional[Path] = None) -> Path:
    """Validate the output path, creating missing parent directories."""
    path = clean_path_argument(raw, "the path of the output text file is required")
    if source is not None and is_same_file(path, source):
        raise ValidationError(
            f"the output file must differ from the input file ('{path}')")

    parent = path.parent if str(path.parent) else Path(".")
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValidationError(
            f"cannot create the output directory '{parent}': {exc.strerror or exc}") from None
    if not os.access(parent, os.W_OK):
        raise ValidationError(f"the output directory is not writable: {parent}")

    if path.exists():
        if path.is_dir():
            raise ValidationError(f"the output path is an existing directory: {path}")
        if not force:
            raise OverwriteRequested(path)
    LOG.debug("output validated: %s", path)
    return path


def is_same_file(left: Path, right: Path) -> bool:
    """True when two paths point at the same file."""
    try:
        return os.path.samefile(left, right)
    except OSError:
        norm = os.path.normcase
        return norm(os.path.abspath(str(left))) == norm(os.path.abspath(str(right)))


# --------------------------------------------------------------------------- #
# Prompted (interactive) input
# --------------------------------------------------------------------------- #


def read_line(prompt: str) -> str:
    """Read one line of user input, translating Ctrl-C/Ctrl-D into Cancelled."""
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        raise Cancelled(f"cancelled at the prompt '{prompt.strip()}'") from None


def prompt_validating(prompt: str, validate: Callable[[str], T]) -> T:
    """Ask `prompt` until `validate` accepts the answer."""
    while True:
        raw = read_line(prompt + ": ")
        try:
            value = validate(raw)
        except ValidationError as exc:
            print(f"  ! {exc}\n", file=sys.stderr)
            continue
        if isinstance(value, str) and not value.strip():
            print("  ! a value is required\n", file=sys.stderr)
            continue
        return value


def confirm_overwrite(path: Path) -> bool:
    answer = read_line(f"  ! '{path}' already exists. Overwrite it? [y/N]: ").strip().casefold()
    return answer in {"y", "yes"}


def prompt_output_path(source: Path, force: bool) -> Path:
    while True:
        raw = read_line("Output file path: ")
        try:
            return validate_output_path(raw, force=force, source=source)
        except OverwriteRequested as exc:
            if confirm_overwrite(exc.path):
                return validate_output_path(raw, force=True, source=source)
        except ValidationError as exc:
            print(f"  ! {exc}\n", file=sys.stderr)


def describe_source(request: "Request") -> str:
    """Best-effort human description of the container for the confirmation prompt."""
    try:
        info = detect_format(request.source, encoding=request.encoding)
        return f"{request.source} ({info.label})"
    except SliceError as exc:
        LOG.debug("source container not verified during confirmation: %s", exc)
        return f"{request.source} (container not verified)"


def confirm_plan(request: "Request") -> bool:
    """Show what will happen and ask for final confirmation."""
    count = "end of file" if request.line_count is None else f"{request.line_count} line(s)"
    member = f", member '{request.member}'" if request.member else ""
    print("\nPlan:")
    print(f"  read   : {describe_source(request)}{member}")
    print(f"  lines  : from line {request.start_line}, {count}")
    print(f"  write  : {request.output} (encoding {request.encoding})\n")
    answer = read_line("Proceed? [Y/n]: ").strip().casefold()
    return answer in {"", "y", "yes"}


# --------------------------------------------------------------------------- #
# Container detection and decompression
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SourceInfo:
    """What was found at the top of a file."""

    kind: str                     # gzip | bzip2 | xz | zip | tar | plain
    label: str                    # human readable description
    member: Optional[str] = None  # archive member actually read, if any


def read_header(path: Path, size: int = HEADER_PROBE) -> bytes:
    """Read the first `size` raw bytes of a file."""
    with path.open("rb") as handle:
        return handle.read(size)


def is_tar_header(data: bytes) -> bool:
    """Detect the 'ustar' magic field of a POSIX tar header."""
    end = TAR_USTAR_OFFSET + len(TAR_USTAR_MARKER)
    return len(data) >= end and data[TAR_USTAR_OFFSET:end] == TAR_USTAR_MARKER


def peek_decompressed(opener: Callable[[Path], object], path: Path,
                      size: int = HEADER_PROBE) -> bytes:
    """Best-effort decompression of the head of a file (sees through .tar.gz)."""
    try:
        with opener(path) as handle:
            return handle.read(size)
    except (EOFError, OSError) as exc:
        raise ValidationError(
            f"'{path}' could not be decompressed ({exc}); the file may be truncated or corrupt"
        ) from None


def looks_like_text(data: bytes, encoding: str) -> bool:
    """Heuristic: reject data containing NUL bytes or invalid text of `encoding`."""
    if b"\x00" in data:
        return False
    try:
        data.decode(encoding)
        return True
    except (UnicodeDecodeError, LookupError):
        return False


def detect_format(path: Path, *, encoding: str = "utf-8") -> SourceInfo:
    """Identify the container of `path`, raising ValidationError when unusable."""
    header = read_header(path)

    if header[:4] in ZIP_MAGICS:
        return SourceInfo("zip", FORMAT_LABELS["zip"])
    if is_tar_header(header):
        return SourceInfo("tar", FORMAT_LABELS["tar"])

    for kind, magic, opener in _COMPRESSED_OPENERS:
        if header.startswith(magic):
            inner = peek_decompressed(opener, path)
            if is_tar_header(inner):                      # e.g. .tar.gz / .tgz
                return SourceInfo("tar", FORMAT_LABELS["tar"])
            return SourceInfo(kind, FORMAT_LABELS[kind])

    if not looks_like_text(header, encoding):
        supported = ", ".join(sorted(set(FORMAT_LABELS.values())))
        raise ValidationError(
            f"'{path}' is not a recognised text container.\n"
            f"       Supported: {supported}.\n"
            f"       If the file is plain text in another character set, retry with --encoding."
        )
    LOG.info("no compression signature found; treating '%s' as plain text", path)
    return SourceInfo("plain", FORMAT_LABELS["plain"])


def close_quietly(stream: object) -> None:
    """Close a stream if possible, ignoring failures (works for every stream type used)."""
    try:
        stream.close()  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass


def normalise_member(name: str) -> str:
    """Strip leading '/' and './' so members can be named several ways."""
    text = (name or "").strip()
    while text.startswith("./"):
        text = text[2:]
    if text.startswith("/"):
        text = text[1:]
    return text


def select_member(available: list, requested: Optional[str], path: Path, kind_label: str) -> str:
    """Choose an archive member by name, or fall back to the first regular file."""
    if not available:
        raise SliceError(f"the {kind_label} '{path}' contains no regular files")

    if requested is None:
        chosen = available[0]
        if len(available) > 1:
            LOG.warning("%s contains %d files; reading '%s' (use --member to choose another)",
                        kind_label, len(available), chosen)
        return chosen

    wanted = normalise_member(requested)
    for name in available:                                    # pass 1: exact / normalised
        if normalise_member(name) == wanted:
            return name

    wanted_base = PurePosixPath(wanted).name                 # pass 2: basename, unambiguous only
    matches = [n for n in available if PurePosixPath(normalise_member(n)).name == wanted_base]
    if len(matches) == 1:
        LOG.debug("member '%s' matched by basename as '%s'", requested, matches[0])
        return matches[0]
    if matches:
        raise SliceError(f"'{requested}' is ambiguous inside the {kind_label} '{path}': "
                         f"{', '.join(matches[:5])}")

    preview = ", ".join(available[:5]) + (", ..." if len(available) > 5 else "")
    raise SliceError(f"'{requested}' is not a member of the {kind_label} '{path}'. Members: {preview}")


def _open_zip_archive(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise SliceError(f"cannot read ZIP archive '{path}': {exc}") from None


def _open_tar_archive(path: Path) -> tarfile.TarFile:
    try:
        return tarfile.open(path, "r:*")                     # transparent outer compression
    except (tarfile.TarError, OSError) as exc:
        raise SliceError(f"cannot read TAR archive '{path}': {exc}") from None


def open_binary_source(path: Path, info: SourceInfo, requested_member: Optional[str]):
    """Open the container and return (binary chunk-readable stream, resolved info).

    Ownership of the returned stream is transferred to the caller.  Anything opened
    on the way to it (the archive itself) is closed if a later step fails.
    """
    stack = ExitStack()
    try:
        if info.kind == "zip":
            archive = stack.enter_context(_open_zip_archive(path))
            names = [item.filename for item in archive.infolist() if not item.is_dir()]
            member = select_member(names, requested_member, path, FORMAT_LABELS["zip"])
            raw = stack.enter_context(archive.open(member))
            return raw, replace(info, member=member)

        if info.kind == "tar":
            archive = stack.enter_context(_open_tar_archive(path))
            names = [item.name for item in archive.getmembers() if item.isfile()]
            member = select_member(names, requested_member, path, FORMAT_LABELS["tar"])
            handle = archive.extractfile(member)
            if handle is None:
                raise SliceError(f"member '{member}' of '{path}' could not be extracted")
            stack.enter_context(closing(handle))             # ExFileObject has close() only
            return handle, replace(info, member=member)

        if info.kind == "plain":
            raw = stack.enter_context(path.open("rb"))
            return raw, info

        opener = OPENERS[info.kind]
        try:
            raw = stack.enter_context(opener(path))
        except (EOFError, OSError) as exc:
            raise SliceError(
                f"'{path}' could not be decompressed as {info.label}: {exc}") from None
        return raw, info

    except BaseException:
        stack.close()
        raise


class ChunkTextLines:
    """Decode a binary stream in chunks and hand back lines incrementally.

    Works with any readable binary object (gzip, bz2, xz, ZipExtFile, tar member),
    which is why no io.TextIOWrapper compatibility layer is needed.
    """

    def __init__(self, raw_stream: object, encoding: str = "utf-8", errors: str = "replace",
                 chunk_size: int = CHUNK_SIZE) -> None:
        self._raw = raw_stream
        self._encoding = encoding
        self._errors = errors
        self._chunk_size = chunk_size

    def __iter__(self) -> Iterator[str]:
        decoder = codecs.getincrementaldecoder(self._encoding)(errors=self._errors)
        pending = ""
        while True:
            chunk = self._raw.read(self._chunk_size)        # type: ignore[attr-defined]
            if not chunk:
                break
            pending += decoder.decode(chunk)
            if "\n" in pending:
                parts = pending.split("\n")
                pending = parts.pop()
                for piece in parts:
                    yield normalise_line(piece)
        remainder = pending + decoder.decode(b"", final=True)   # flush partial multi-byte chars
        if remainder:
            yield normalise_line(remainder)


def normalise_line(line: str) -> str:
    """Drop a CR (CRLF/CR input) and guarantee a single LF terminator."""
    if line.endswith("\r"):
        line = line[:-1]
    return line + "\n"


@contextmanager
def open_source(path: Path, *, encoding: str = "utf-8", errors: str = "replace",
                member: Optional[str] = None):
    """Open `path` for incremental line reading.

    Yields (line_iterator, SourceInfo).  All handles are closed deterministically,
    even when the caller abandons iteration part way through.
    """
    info = detect_format(path, encoding=encoding)
    raw_stream, resolved = open_binary_source(path, info, member)
    try:
        LOG.debug("opened %s as %s%s", path, resolved.label,
                  f" (member '{resolved.member}')" if resolved.member else "")
        yield iter(ChunkTextLines(raw_stream, encoding=encoding, errors=errors)), resolved
    finally:
        close_quietly(raw_stream)


# --------------------------------------------------------------------------- #
# Slicing and writing
# --------------------------------------------------------------------------- #


def slice_lines(lines: Iterator[str], start_line: int, count: Optional[int]) -> Iterator[tuple]:
    """Yield (line_number, text) for the requested window; lines stay lazy."""
    skip = start_line - 1
    stop = None if count is None else skip + count
    for number, text in enumerate(islice(lines, skip, stop), start=start_line):
        yield number, text


def write_lines(selected: Iterator[tuple], output_path: Path, encoding: str) -> int:
    """Write the selected lines to `output_path`, returning how many were written."""
    written = 0
    with output_path.open("w", encoding=encoding, errors="replace", newline="") as out:
        for _, text in selected:
            out.write(text if text.endswith("\n") else text + "\n")
            written += 1
            if written % PROGRESS_INTERVAL == 0:
                LOG.info("%d lines written ...", written)
    return written


# --------------------------------------------------------------------------- #
# Request / run orchestration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Request:
    source: Path
    start_line: int
    line_count: Optional[int]
    output: Path
    encoding: str
    errors: str
    member: Optional[str]
    interactive: bool = False


@dataclass(frozen=True)
class RunReport:
    source: Path
    label: str
    member: Optional[str]
    start_line: int
    requested: Optional[int]
    written: int
    output: Path
    output_bytes: int
    elapsed: float


def build_request(args: argparse.Namespace) -> Request:
    """Turn parsed arguments into a validated Request (or collect them by prompt)."""
    encoding = validate_encoding(args.encoding)
    supplied = [args.source, args.start_line, args.line_count, args.output]

    if all(value is None for value in supplied):
        return prompt_for_request(encoding=encoding, errors=args.errors,
                                 member=args.member, force=args.force)

    names = ("COMPRESSED_FILE", "START_LINE", "LINE_COUNT", "OUTPUT_FILE")
    missing = [name for name, value in zip(names, supplied) if value is None]
    if missing:
        raise ValidationError(
            "when some arguments are given on the command line all four are required; "
            f"missing: {', '.join(missing)}\n"
            f"       (Run '{PROGRAM}' with no arguments to be prompted instead.)")

    source = validate_source_path(args.source, encoding=encoding)
    return Request(
        source=source,
        start_line=parse_start_line(args.start_line),
        line_count=parse_line_count(args.line_count),
        output=validate_output_path(args.output, force=args.force, source=source),
        encoding=encoding,
        errors=args.errors,
        member=args.member,
        interactive=False,
    )


def prompt_for_request(*, encoding: str, errors: str, member: Optional[str], force: bool) -> Request:
    """Prompted mode: ask for each argument in turn and validate every answer."""
    print(f"{PROGRAM} {VERSION} - interactive mode")
    print("Enter a value for each item; invalid entries are rejected and re-asked.")
    print("Press Ctrl-C or Ctrl-D at any prompt to cancel.\n")

    while True:
        source = prompt_validating("Compressed file to read",
                                   lambda raw: validate_source_path(raw, encoding))
        start_line = prompt_validating("Starting line number (1-based)", parse_start_line)
        line_count = prompt_validating("Number of lines to copy (integer or 'all')", parse_line_count)
        output = prompt_output_path(source, force=force)

        request = Request(
            source=source, start_line=start_line, line_count=line_count, output=output,
            encoding=encoding, errors=errors, member=member, interactive=True,
        )
        if confirm_plan(request):
            return request
        print("  (discarded - starting over)\n", file=sys.stderr)


def process(request: Request) -> RunReport:
    """Decompress, slice and write; returns a summary of what happened."""
    started = time.perf_counter()
    with open_source(request.source, encoding=request.encoding, errors=request.errors,
                     member=request.member) as (lines, info):
        selected = slice_lines(lines, request.start_line, request.line_count)
        try:
            written = write_lines(selected, request.output, request.encoding)
        except OSError as exc:
            raise SliceError(
                f"could not write '{request.output}': {exc.strerror or exc}") from None

    if written == 0:
        LOG.warning("no lines copied - START_LINE (%d) is past the last line of '%s'",
                    request.start_line, request.source)
    return RunReport(
        source=request.source, label=info.label, member=info.member,
        start_line=request.start_line, requested=request.line_count, written=written,
        output=request.output, output_bytes=request.output.stat().st_size,
        elapsed=time.perf_counter() - started,
    )


def human_bytes(size: int) -> str:
    """Format a byte count for humans."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def format_report(report: RunReport) -> str:
    """Render the end-of-run summary."""
    where = report.label + (f", member '{report.member}'" if report.member else "")
    span = "to end of file" if report.requested is None else f"{report.requested} requested"
    return "\n".join((
        "Summary",
        f"  Input   : {report.source} ({where})",
        f"  Copied  : {report.written} line(s) from line {report.start_line} ({span})",
        f"  Output  : {report.output} ({human_bytes(report.output_bytes)})",
        f"  Elapsed : {report.elapsed:.3f} s",
    ))


def configure_logging(verbose: int, quiet: bool) -> None:
    """Map -v/-q onto a logging level."""
    levels = (logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG)
    if quiet:
        level = logging.ERROR
    elif verbose <= 0:
        level = logging.WARNING
    else:
        level = levels[min(verbose + 1, len(levels) - 1)]      # -v -> INFO, -vv -> DEBUG
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s",
                        stream=sys.stderr, force=True)


def check_interpreter() -> None:
    """Warn (rather than fail obscurely) on an ancient interpreter."""
    if sys.version_info < MIN_PYTHON:
        print(f"{PROGRAM}: warning - Python {'.'.join(map(str, MIN_PYTHON))} or newer "
              f"recommended; running on {sys.version.split()[0]}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    if help_requested(argv):                       # e.g. `slice_compressed.py help`
        print_detailed_help(parser)
        return EXIT_OK

    args = parser.parse_args(argv)                # bad flags -> exit 2 (argparse)
    check_interpreter()
    configure_logging(args.verbose, args.quiet)

    request: Optional[Request] = None
    try:
        request = build_request(args)
        report = process(request)
    except Cancelled as exc:
        print(f"{PROGRAM}: {exc}", file=sys.stderr)
        return exc.exit_code
    except ValidationError as exc:
        print(f"{PROGRAM}: error: {exc}", file=sys.stderr)
        print(f"Run '{PROGRAM} help' for a description of every argument.", file=sys.stderr)
        return exc.exit_code
    except SliceError as exc:
        print(f"{PROGRAM}: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        target = request.output if request else "the output file"
        print(f"\n{PROGRAM}: interrupted - '{target}' may be incomplete", file=sys.stderr)
        return EXIT_INTERRUPTED

    if not args.quiet:
        print(format_report(report))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

