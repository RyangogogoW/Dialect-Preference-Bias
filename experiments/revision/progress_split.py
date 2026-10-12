"""Split a program's output: progress bars to the terminal, everything else to the log.

Used by experiments/revision/_progress.sh (run_logged).  The program's stdout and
stderr are captured via --command (or piped in); every progress-bar refresh (tqdm, vLLM
"Processed prompts", Hugging Face "Loading weights": text terminated by '\\r' or
a line with a tqdm meter such as " 45%|####  | 9/20 [00:03<00:04, 2.6it/s]")
goes ONLY to the terminal (this process's stderr); all other text goes ONLY to
the log file (and also to the terminal with --echo).

  live  : bars are redrawn in place (interactive terminal, one job at a time)
  lines : each bar is printed as a normal line at most every --interval seconds
          and when it finishes (SLURM .out files, two jobs sharing one terminal)
Error lines (Traceback / ...Error: / CUDA out of memory) are always shown in the
terminal as well, so a crash is visible without opening the log.
"""
from __future__ import annotations

import argparse
import atexit
import os
import re
import signal
import subprocess
import sys
import time

PROGRESS = re.compile(rb"\d+%\|.*\||\|\s*\d+/\d+\s*\[|\d+(?:\.\d+)?(?:it|s|ba|tok)/s\]|s/it\]|\?it/s\]"
                      rb"|^\s*(?:Processed prompts|Loading|Loading safetensors|Writing model shards|Adding requests)[^\n]*\d+%")
ANSI = re.compile(rb"\x1b\[[0-9;]*[A-Za-z]")
ERROR = re.compile(rb"^(?:Traceback|\w*(?:Error|Exception)\b.*:|.*CUDA out of memory|.*Killed)", re.I)


def terminate_command(child):
    """Stop only the command/session created by this progress wrapper."""
    if child.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(child.pid, signal.SIGTERM)
        else:
            child.terminate()
        child.wait(timeout=10)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(child.pid, signal.SIGKILL)
        else:
            child.kill()
        child.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", choices=["live", "lines"], default="live")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--echo", action="store_true", help="also show non-progress output in the terminal")
    ap.add_argument("--command", nargs=argparse.REMAINDER,
                    help="run and supervise this command; terminate its process group on interruption")
    args = ap.parse_args()

    child, interrupted = None, []
    if args.command:
        child = subprocess.Popen(args.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 start_new_session=(os.name == "posix"))
        atexit.register(terminate_command, child)
        def stop(signum, _frame):
            interrupted.append(signum)
            terminate_command(child)
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)

    term = sys.stderr.buffer
    log = open(args.log, "ab", buffering=0)
    prefix = (f"[{args.tag}] ".encode() if args.tag else b"")
    last_emit = {}          # bar key -> time of the last printed line (lines mode)
    last_done = {}          # bar key -> time a "100%" line was printed (avoid printing the end twice)
    pending = {}            # bar key -> latest text not yet printed (lines mode)
    live_open = [False]     # the terminal cursor is not at the start of a line

    def bar_key(seg: bytes) -> bytes:
        s = ANSI.sub(b"", seg).strip()
        m = re.match(rb"^(.*?)(?::\s*)?\s*\d+%\|", s)
        return (m.group(1) if m else s[:20]).strip()

    def to_term(b: bytes):
        term.write(b)
        term.flush()
        if b:
            live_open[0] = not b.endswith(b"\n")

    def end_live():
        if live_open[0]:
            to_term(b"\n")

    def progress(seg: bytes, sep: bytes):
        if args.mode == "live":
            # pass the bar through unchanged (tqdm's own \r / cursor codes redraw it in place);
            # clear the rest of the line so a shorter refresh leaves no leftovers
            to_term(seg + b"\x1b[K" + sep)
            return
        clean = ANSI.sub(b"", seg).strip()
        if not clean:
            return
        key = bar_key(seg)
        now = time.time()
        done = b"100%" in clean
        if done and now - last_done.get(key, -1e9) < 2.0:      # the same end printed twice by tqdm
            pending.pop(key, None)
            return
        if done or now - last_emit.get(key, 0.0) >= args.interval:
            to_term(prefix + clean + b"\n")
            last_emit[key] = now
            if done:
                last_done[key] = now
            pending.pop(key, None)
        else:
            pending[key] = clean

    def other(line: bytes):
        if ANSI.search(line):                     # leftovers of a cleared bar ("    \x1b[A")
            line = ANSI.sub(b"", line).lstrip(b" ")
        log.write(line + b"\n")
        if args.echo or ERROR.search(line.strip()):
            end_live()
            to_term(prefix + line + b"\n")

    buf = b""
    fd = child.stdout.fileno() if child else sys.stdin.buffer.fileno()
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        buf += chunk
        while True:
            i_r, i_n = buf.find(b"\r"), buf.find(b"\n")
            if i_r < 0 and i_n < 0:
                break
            if i_r >= 0 and i_r + 1 == i_n:
                # A CRLF line ending is ordinary output, not a progress refresh.
                seg, sep, buf = buf[:i_r], b"\n", buf[i_n + 1:]
            elif i_r == len(buf) - 1:
                break  # wait for the next byte to distinguish CRLF from a refresh
            elif i_n < 0 or (0 <= i_r < i_n):
                seg, sep, buf = buf[:i_r], b"\r", buf[i_r + 1:]
            else:
                seg, sep, buf = buf[:i_n], b"\n", buf[i_n + 1:]
            if sep == b"\r" or PROGRESS.search(seg):
                progress(seg, sep)                 # a refresh, or a bar line ended by a newline
            else:
                other(seg)
        if len(buf) > 1 << 20:                      # pathological: no separator for 1 MB
            other(buf)
            buf = b""
    if buf:
        (progress(buf, b"\n") if PROGRESS.search(buf) else other(buf))
    for key, txt in pending.items():
        to_term(prefix + txt + b"\n")
    end_live()
    log.close()
    if child:
        code = child.wait()
        child.stdout.close()
        raise SystemExit(128 + interrupted[0] if interrupted else (128 - code if code < 0 else code))


if __name__ == "__main__":
    main()
