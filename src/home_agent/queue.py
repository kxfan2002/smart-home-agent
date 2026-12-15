from __future__ import annotations

import copy
from collections import deque
from threading import Lock

from home_agent.scene import Scene


class TaskQueue:
    """FIFO queue; event IDs remain deduplicated for this queue instance's lifetime."""

    def __init__(self):
        self._tasks: deque[Scene] = deque()
        self._event_ids: set[str] = set()
        self._lock = Lock()

    def submit(self, scene: Scene) -> bool:
        with self._lock:
            event = scene.event
            if event:
                event_id = event["event_id"]
                if event_id in self._event_ids:
                    return False
                self._event_ids.add(event_id)
            self._tasks.append(copy.deepcopy(scene))
            return True

    def pop(self) -> Scene | None:
        with self._lock:
            return self._tasks.popleft() if self._tasks else None
