"""Non-blocking background thread sync for saving checkpoints and COCO JSONs to Google Drive."""

from __future__ import annotations

import logging
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


class AsyncDriveSync:
    """Copies checkpoints and evaluation JSONs to Google Drive on a single worker thread."""

    def __init__(self, drive_dir: Optional[str | Path], enabled: bool = True) -> None:
        self.drive_dir = Path(drive_dir) if drive_dir else None
        self.enabled = bool(enabled and self.drive_dir is not None)
        self._queue: queue.Queue[Optional[Tuple[Path, str]]] = queue.Queue()
        self._lock = threading.Lock()
        self._pending_latest: Dict[str, int] = {}
        self._seq = 0
        self._errors: int = 0
        self._synced_count: int = 0
        self._closed = False
        self._thread: Optional[threading.Thread] = None

        if self.enabled:
            try:
                self.drive_dir.mkdir(parents=True, exist_ok=True)
                self._thread = threading.Thread(target=self._worker, name="drive-sync-worker", daemon=True)
                self._thread.start()
            except Exception as exc:
                logger.warning("Failed to initialize AsyncDriveSync at %s: %s", self.drive_dir, exc)
                self.enabled = False

    def sync_file(self, src_path: str | Path, rel_dest: Optional[str] = None) -> None:
        """Enqueue a file to be copied asynchronously to `<drive_dir>/<rel_dest>`."""
        if not self.enabled or self._closed:
            return
        src = Path(src_path)
        if not src.exists():
            return
        dest_key = rel_dest if rel_dest else src.name
        with self._lock:
            self._seq += 1
            self._pending_latest[dest_key] = self._seq
            token = self._seq
        self._queue.put((src, dest_key, token))  # type: ignore[arg-type]

    def enqueue(self, base_dir: str | Path, rel_paths: Sequence[str]) -> None:
        """Enqueue existing files relative to `base_dir` using matching relative paths on Drive."""
        if not self.enabled or self._closed:
            return
        root = Path(base_dir)
        for rel in rel_paths:
            src = root / rel
            if src.exists():
                self.sync_file(src, rel_dest=rel)

    def _copy_atomic(self, src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        try:
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
        except OSError:
            # Google Drive FUSE sometimes rejects cross-device/atomic replace; fallback to direct copy2
            if tmp_dst.exists():
                try:
                    tmp_dst.unlink()
                except OSError:
                    pass
            shutil.copy2(src, dst)

    def _worker(self) -> None:
        assert self.drive_dir is not None
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            src, dest_key, token = item  # type: ignore[misc]
            try:
                with self._lock:
                    latest_token = self._pending_latest.get(dest_key, token)
                # Skip superseded queued writes (e.g. older last.pt)
                if token < latest_token:
                    continue
                if src.exists():
                    dst_path = self.drive_dir / dest_key
                    self._copy_atomic(src, dst_path)
                    with self._lock:
                        self._synced_count += 1
                    if dest_key.endswith(".pt") or dest_key.endswith("_summary.json"):
                        size_mb = dst_path.stat().st_size / (1024.0 * 1024.0)
                        print(f"[DriveSync] Saved {dst_path} ({size_mb:.1f} MB)", flush=True)
            except Exception as exc:
                with self._lock:
                    self._errors += 1
                logger.warning("Background Drive sync failed for %s -> %s: %s", src, dest_key, exc)
                time.sleep(0.1)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 180.0) -> bool:
        """Wait until queued copies finish (up to timeout seconds)."""
        if not self.enabled or self._thread is None:
            return True
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        return self._queue.unfinished_tasks == 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "synced_count": self._synced_count,
                "errors": self._errors,
                "pending_approx": int(self._queue.unfinished_tasks),
            }

    def close(self, timeout: float = 180.0) -> None:
        if not self.enabled or self._closed:
            return
        self._closed = True
        self.flush(timeout=timeout)
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=10.0)
