"""Per-session background requests. Workers never call Streamlit UI functions."""
from __future__ import annotations

from queue import Queue
from threading import Event, Thread

from ui.agent import ask_agent


class RequestJob:
    def __init__(self, question, filters, mode):
        self.events = Queue()
        self.cancel = Event()

        def run():
            try:
                result = ask_agent(
                    question, filters, mode,
                    progress=lambda step: self.events.put(("step", step)),
                    cancel=self.cancel,
                )
                if not self.cancel.is_set():
                    self.events.put(("done", result))
            except Exception as exc:
                if not self.cancel.is_set():
                    message = str(exc) if isinstance(exc, RuntimeError) else "The request failed. Please try again."
                    self.events.put(("error", message))

        self.thread = Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        self.cancel.set()
