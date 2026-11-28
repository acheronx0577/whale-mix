#!/usr/bin/env python3
"""Whale-Mix pipeline: download an evenly spread 2016-2026 subset, score the MBARI teacher,
build the spec cache, then train on 2015-2026 data and finalize.

Paths come from the CLI. Working files live under --root. The MBARI teacher scorer is
external (--teacher-script). Set WHALEMIX_ACQ_DEADLINE (epoch seconds) to stop acquisition
early; unset means no deadline. WHALEMIX_TRAIN_TIMEOUT_H (default 6, 0 disables the wrapper)
limits training. WHALEMIX_WAIT_PID, if set, waits for that process before GPU work.
WHALEMIX_TRAINING_SRC points at app/training when this file is not next to that package.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://pacific-sound-2khz.s3.us-west-2.amazonaws.com/"
YEARS = list(range(2016, 2027))
PER_YEAR = 90
BATCH = 24
MIN_FREE_GB = 40
THIS = Path(__file__).resolve().parent

R = STAGE = STUBS = SPECDIR = TEACH = PW = LOG = STATUS = None
TSV = SEALED = OLD_SPEC = OLD_TEACH = RAW2015 = TRAIN_OUT = FINAL = None
BUNDLE = TEACHER_SCRIPT = PY = TEACHER_PY = None
ACQ_DEADLINE = 0
TRAIN_TIMEOUT_H = 6.0
WAIT_PID = 0
DELETE_RAW = False
T0 = time.time()


def log(message: str) -> None:
    line = f"[{time.strftime('%F %T')} PST] {message}"
    print(line, flush=True)
    with open(LOG, "a") as handle:
        handle.write(line + "\n")


def free_gb() -> float:
    return shutil.disk_usage(R).free / 1e9


def stem_of(key: str) -> str:
    return Path(key).stem


def select():
    sealed = set()
    for line in SEALED.read_text().splitlines():
        line = line.strip()
        if line:
            sealed.update({line, Path(line).stem, Path(line).name})
    by = {}
    for line in TSV.read_text().splitlines()[1:]:
        key, size, _ = line.split("\t")
        year = int(key.split("/")[0])
        if year in YEARS and stem_of(key) not in sealed and Path(key).name not in sealed:
            by.setdefault(year, []).append((key, int(size)))
    phi = 0.6180339887498949
    per = {}
    for year, files in by.items():
        files.sort()
        n = len(files)
        seen, used, k = [], set(), 1
        while len(seen) < min(PER_YEAR, n) and k < 100000:
            idx = int(((k * phi) % 1.0) * n)
            k += 1
            if idx not in used:
                used.add(idx)
                seen.append(files[idx])
        per[year] = seen
    order = []
    for k in range(PER_YEAR):
        for year in YEARS:
            if year in per and k < len(per[year]):
                order.append(per[year][k])
    return order


def is_done(stem: str) -> bool:
    return (TEACH / f"{stem}.npz").is_file() and (SPECDIR / f"{stem}.spec.json").is_file() and (STUBS / f"{stem}.wav").is_file()


def fetch(key, size, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size == size:
        return
    tmp = dest.with_suffix(".wav.part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(BASE_URL + key, headers={"User-Agent": "Whale-Mix/1.0"})
            with urllib.request.urlopen(req, timeout=300) as response, open(tmp, "wb") as out:
                while True:
                    chunk = response.read(8 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.stat().st_size != size:
                raise RuntimeError("size mismatch")
            os.replace(tmp, dest)
            return
        except Exception as exc:
            log(f"download retry {key}: {exc}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("download failed " + key)


def write_status(**kw) -> None:
    kw.update(updated=time.strftime("%F %T PST"), free_gb=round(free_gb(), 1), elapsed_min=round((time.time() - T0) / 60, 1))
    STATUS.write_text(json.dumps(kw, indent=2) + "\n")


def downloader(batches, work_q, stop) -> None:
    for bi, files in enumerate(batches):
        if stop.is_set():
            break
        if ACQ_DEADLINE and time.time() > ACQ_DEADLINE:
            log("downloader: acquisition deadline reached")
            break
        todo = [(key, size) for key, size in files if not is_done(stem_of(key))]
        if not todo:
            work_q.put((bi, []))
            continue
        while free_gb() < MIN_FREE_GB + 13:
            if stop.is_set():
                break
            log(f"downloader: free {free_gb():.0f}G < {MIN_FREE_GB + 13}G, waiting/ending")
            time.sleep(60)
            if free_gb() < MIN_FREE_GB + 13 and work_q.qsize() == 0:
                stop.set()
                break
        if stop.is_set():
            break
        dest = STAGE / f"b{bi:03d}"
        dest.mkdir(exist_ok=True)
        try:
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(lambda ks: fetch(ks[0], ks[1], dest / Path(ks[0]).name), todo))
            work_q.put((bi, [stem_of(key) for key, _ in todo]))
        except Exception as exc:
            log(f"downloader: batch {bi} failed: {exc}")
            shutil.rmtree(dest, ignore_errors=True)
    work_q.put(None)


def run(cmd, logf, env=None) -> int:
    with open(logf, "a") as handle:
        return subprocess.call(cmd, stdout=handle, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})


def teacher_env(teacher_python: str) -> dict:
    env = {
        "PYTHONUNBUFFERED": "1",
        "TF_CPP_MIN_LOG_LEVEL": "1",
        "CUDA_CACHE_PATH": str(R / "cuda-cache"),
        "CUDA_CACHE_MAXSIZE": "2147483647",
        "TF_FORCE_GPU_ALLOW_GROWTH": "true",
        "TEACH_IMG_DIR": os.environ.get("TEACH_IMG_DIR", "/dev/shm/mbari-imgs"),
        "TEACH_INFLIGHT": os.environ.get("TEACH_INFLIGHT", "10"),
    }
    if os.environ.get("OCEANSOUNDSCAPE_SPEC"):
        env["OCEANSOUNDSCAPE_SPEC"] = os.environ["OCEANSOUNDSCAPE_SPEC"]
    root = Path(teacher_python).resolve().parents[1]
    libs = sorted(str(path) for path in root.glob("lib/python*/site-packages/nvidia/*/lib") if path.is_dir())
    if libs:
        current = os.environ.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(libs + ([current] if current else []))
    return env


def process_batch(bi, stems):
    dest = STAGE / f"b{bi:03d}"
    out_dir = PW / f"teach-b{bi:03d}"
    env = teacher_env(TEACHER_PY)
    started = time.time()
    log_path = R / f"logs/pipeline-teach-b{bi:03d}.log"
    rc = run(
        [TEACHER_PY, "-u", str(TEACHER_SCRIPT), "--wav-dir", str(dest), "--out-dir", str(out_dir),
         "--light-scores", "/nonexistent", "--workers", os.environ.get("TEACH_WORKERS", "9")],
        log_path,
        env,
    )
    npzs = list(out_dir.glob("*.npz"))
    if log_path.is_file() and any("Skipping registering GPU" in line for line in log_path.read_text(errors="ignore").splitlines()):
        log(f"batch {bi}: WARNING teacher ran on CPU (GPU not registered)")
    log(f"batch {bi}: teacher rc={rc} npz={len(npzs)}/{len(stems)} in {time.time() - started:.0f}s")
    for npz in npzs:
        shutil.move(str(npz), TEACH / npz.name)
    shutil.rmtree(out_dir, ignore_errors=True)
    return stems


def spec_and_finish(bi, stems):
    dest = STAGE / f"b{bi:03d}"
    started = time.time()
    good = [stem for stem in stems if (TEACH / f"{stem}.npz").is_file()]
    rc = run([PY, "-u", str(THIS / "spec_batch.py"), str(dest), str(SPECDIR), str(BUNDLE)], R / f"logs/pipeline-spec-b{bi:03d}.log")
    log(f"batch {bi}: spec rc={rc} in {time.time() - started:.0f}s")
    n_ok = 0
    for stem in good:
        if (SPECDIR / f"{stem}.spec.json").is_file():
            (STUBS / f"{stem}.wav").touch()
            n_ok += 1
    if n_ok == len(stems) or True:
        for wav in dest.glob("*.wav"):
            if is_done(wav.stem):
                wav.unlink()
        if not any(dest.glob("*.wav")):
            shutil.rmtree(dest, ignore_errors=True)
    return n_ok


def link_2015() -> None:
    if OLD_SPEC is None or not OLD_SPEC.is_dir():
        return
    for stem_json in OLD_SPEC.glob("*.spec.json"):
        for suffix in (".spec.json", ".spec.f32"):
            dst = SPECDIR / (stem_json.name[: -len(".spec.json")] + suffix)
            src = OLD_SPEC / dst.name
            if src.is_file() and not dst.exists():
                os.link(src, dst)
        (STUBS / f"{stem_json.name[: -len('.spec.json')]}.wav").touch()
    if OLD_TEACH is not None and OLD_TEACH.is_dir():
        for npz in OLD_TEACH.glob("*.npz"):
            if not (TEACH / npz.name).exists():
                os.link(npz, TEACH / npz.name)


def configure(args) -> None:
    global R, STAGE, STUBS, SPECDIR, TEACH, PW, LOG, STATUS
    global TSV, SEALED, OLD_SPEC, OLD_TEACH, RAW2015, TRAIN_OUT, FINAL
    global BUNDLE, TEACHER_SCRIPT, PY, TEACHER_PY
    global ACQ_DEADLINE, TRAIN_TIMEOUT_H, WAIT_PID, DELETE_RAW
    R = args.root
    STAGE = args.stage or (R / "stage")
    STUBS = args.stubs or (R / "stubs")
    SPECDIR = args.spec_dir or (R / "spec")
    TEACH = args.teacher_dir or (R / "teachers")
    PW = R / "pipeline"
    TRAIN_OUT = R / "runs" / "train"
    FINAL = R / "runs" / "final"
    LOG = R / "logs" / "pipeline.log"
    STATUS = PW / "status.json"
    TSV = args.tsv
    SEALED = args.sealed_names
    OLD_SPEC = args.old_spec
    OLD_TEACH = args.old_teacher
    RAW2015 = args.raw_2015
    BUNDLE = args.bundle
    TEACHER_SCRIPT = args.teacher_script
    PY = args.python
    TEACHER_PY = args.teacher_python or args.python
    ACQ_DEADLINE = int(os.environ.get("WHALEMIX_ACQ_DEADLINE", "0"))
    TRAIN_TIMEOUT_H = float(os.environ.get("WHALEMIX_TRAIN_TIMEOUT_H", "6"))
    WAIT_PID = args.wait_pid
    DELETE_RAW = args.delete_raw
    for path in (R, STAGE, STUBS, SPECDIR, TEACH, PW, R / "logs", TRAIN_OUT):
        path.mkdir(parents=True, exist_ok=True)
    os.environ["TZ"] = "PST8"
    time.tzset()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--sealed-names", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--teacher-script", type=Path, required=True)
    parser.add_argument("--stage", type=Path, default=None)
    parser.add_argument("--stubs", type=Path, default=None)
    parser.add_argument("--spec-dir", type=Path, default=None)
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--old-spec", type=Path, default=None)
    parser.add_argument("--old-teacher", type=Path, default=None)
    parser.add_argument("--raw-2015", type=Path, default=None)
    parser.add_argument("--delete-raw", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--teacher-python", default=None)
    parser.add_argument("--wait-pid", type=int, default=int(os.environ.get("WHALEMIX_WAIT_PID", "0")))
    configure(parser.parse_args())

    log("Whale-Mix pipeline start; selecting files")
    order = select()
    years = {}
    for key, _ in order:
        years[key.split("/")[0]] = years.get(key.split("/")[0], 0) + 1
    log(f"selected {len(order)} files (<= {PER_YEAR}/year) per-year {years}; est raw {sum(size for _, size in order) / 1e9:.0f} GB")
    batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    work_q = queue.Queue(maxsize=1)
    stop = threading.Event()
    threading.Thread(target=downloader, args=(batches, work_q, stop), daemon=True).start()
    write_status(phase="wait-prior-run")
    if WAIT_PID:
        log(f"waiting for pid {WAIT_PID}")
        while True:
            try:
                os.kill(WAIT_PID, 0)
            except OSError:
                break
            time.sleep(20)
        time.sleep(30)
    link_2015()
    if DELETE_RAW and RAW2015 is not None and OLD_SPEC is not None and OLD_TEACH is not None:
        n_spec = len(list(OLD_SPEC.glob("*.spec.json")))
        n_teacher = len(list(OLD_TEACH.glob("*.npz")))
        if n_spec == 154 and n_teacher == 154 and RAW2015.is_dir():
            log(f"2015 caches verified (154/154): deleting raw 2015 WAVs ({free_gb():.0f}G free before)")
            shutil.rmtree(RAW2015, ignore_errors=True)
    log(f"free {free_gb():.0f}G")
    done_files = 0
    started = time.time()
    res = [0]
    spec_thread = [None]
    write_status(phase="acquire", new_files_done=0, note="scoring started")
    while True:
        item = work_q.get()
        if item is None:
            break
        bi, stems = item
        if not stems:
            continue
        if ACQ_DEADLINE and time.time() > ACQ_DEADLINE:
            log("acquisition deadline reached; stopping new batches")
            stop.set()
            break
        if free_gb() < MIN_FREE_GB:
            log(f"free {free_gb():.0f}G < {MIN_FREE_GB}G; stopping acquisition")
            stop.set()
            break
        try:
            process_batch(bi, stems)
        except Exception as exc:
            log(f"batch {bi} teacher error: {exc}")
        if spec_thread[0] is not None:
            spec_thread[0].join()

        def _finish(bi=bi, stems=stems):
            try:
                res[0] += spec_and_finish(bi, stems)
            except Exception as exc:
                log(f"batch {bi} spec error: {exc}")

        spec_thread[0] = threading.Thread(target=_finish)
        spec_thread[0].start()
        done_files = res[0]
        rate = (time.time() - started) / max(done_files, 1)
        total_ok = len(list(STUBS.glob("*.wav")))
        write_status(
            phase="acquire", batch=bi, batches_total=len(batches), new_files_done=done_files,
            files_total=total_ok, sec_per_file=round(rate, 1),
            eta_acquire_min=round(rate * (len(order) - done_files) / 60, 0),
        )
        log(f"batch {bi} teacher done; files fully cached so far {done_files}, {rate:.1f}s/file, free {free_gb():.0f}G")
    if spec_thread[0] is not None:
        spec_thread[0].join()
    done_files = res[0]
    stop.set()
    shutil.rmtree(STAGE, ignore_errors=True)
    STAGE.mkdir(exist_ok=True)
    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    link = TRAIN_OUT / "spec-cache"
    if not link.exists():
        link.symlink_to(SPECDIR)
    n_stub = len(list(STUBS.glob("*.wav")))
    log(f"acquisition finished: {n_stub} files ({done_files} new). starting training; free {free_gb():.0f}G")
    write_status(phase="train", files_total=n_stub)
    train_log = R / f"logs/train-{time.strftime('%Y%m%d-%H%M%S')}.log"
    (R / "logs" / "train.current").write_text(train_log.name + "\n")
    cmd = [
        PY, "-u", str(THIS / "train_v4.py"),
        "--wav-dir", str(STUBS), "--teacher-dir", str(TEACH), "--bundle", str(BUNDLE),
        "--sealed-names", str(SEALED), "--out-dir", str(TRAIN_OUT),
        "--workers", "12", "--max-updates", "90000", "--val-every", "2500", "--ckpt-every", "2500",
        "--val-sub", "120000", "--early-stop-vals", "8", "--amp", "bf16", "--channels-last", "--fresh",
    ]
    if TRAIN_TIMEOUT_H > 0:
        cmd = ["timeout", "--signal=TERM", f"{int(TRAIN_TIMEOUT_H * 60)}m", *cmd]
    (PW / "train-cmd.txt").write_text(" ".join(cmd) + "\n")
    training_src = os.environ.get("WHALEMIX_TRAINING_SRC", str(THIS.parent))
    rc = run(cmd, train_log, {"WHALEMIX_TRAINING_SRC": training_src, "WHALEMIX_SCRIPTS": str(THIS)})
    log(f"training exit rc={rc}")
    rc_final = subprocess.call([
        PY, str(THIS / "finalize12y.py"),
        "--run-dir", str(TRAIN_OUT), "--out-dir", str(FINAL), "--stubs", str(STUBS),
        "--train-log", str(train_log),
    ])
    log(f"finalize rc={rc_final}")
    write_status(phase="done" if rc_final == 0 else "finished_no_final", train_rc=rc, finalize_rc=rc_final)


if __name__ == "__main__":
    main()
