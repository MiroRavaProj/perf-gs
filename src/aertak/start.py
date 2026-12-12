"""The start window: open Studio, or run in the background for the web pages."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox

from aertak import APP_NAME, config, single
from aertak.client import Client
from aertak.tray import icon

ROOT = Path(__file__).resolve().parents[2]
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
GROUND, PANEL, RAISED, TEXT, DIM = "#17191d", "#202329", "#2a2e36", "#e6e8ec", "#9aa2ae"
BLUE, GREEN, RED = "#4c8dff", "#1f8f5a", "#b83a47"
LEAST = 10


class Window:
    def __init__(self) -> None:
        self.root = root = tk.Tk()
        root.title(APP_NAME)
        root.iconbitmap(default=str(icon()))
        root.configure(bg=GROUND, padx=28, pady=24)
        root.resizable(False, False)
        self.client = Client()
        self.settings: dict = {}
        self.done: queue.Queue = queue.Queue()
        self.seen: queue.Queue = queue.Queue()
        self.busy = False

        tk.Label(root, text=APP_NAME, font=("Segoe UI Semibold", 17), bg=GROUND, fg=TEXT).pack(anchor="w")
        tk.Label(root, text="How do you want to start?", font=("Segoe UI", 10), bg=GROUND, fg=DIM).pack(
            anchor="w", pady=(0, 16))
        self.studio = self._choice("Open Studio", "The full program, in a window on this PC.", BLUE, self.open_studio)
        self.hidden = self._choice("Run in the background",
                                   "No window. Use it from a web browser, on this PC or another one on your network.",
                                   GREEN, self.run_hidden)

        self.form = tk.Frame(root, bg=PANEL, padx=16, pady=14)
        self._words(self.form, "Choose a password for the user \"admin\", to log in from the browser "
                               f"({LEAST} characters or more).").pack(anchor="w")
        self.first, self.again = self._field("Password"), self._field("Again")
        self.again.bind("<Return>", lambda _e: self.save_password())
        self._button(self.form, "Save and start", GREEN, self.save_password).pack(anchor="w", pady=(10, 0))

        self.panel = tk.Frame(root, bg=PANEL, padx=16, pady=14)
        self.state = self._words(self.panel, "")
        self.state.pack(anchor="w")
        row = tk.Frame(self.panel, bg=PANEL)
        row.pack(anchor="w", pady=(10, 0))
        self._button(row, "Open the web page", BLUE, self.open_web).pack(side="left")
        self._button(row, "Copy address", RAISED, self.copy).pack(side="left", padx=8)
        self._button(row, "Stop", RED, self.stop).pack(side="left")

        self.line = tk.Label(root, text="", font=("Segoe UI", 9), bg=GROUND, fg=DIM, wraplength=430, justify="left")
        self.line.pack(side="bottom", anchor="w", pady=(14, 0))
        root.after(100, self._listen)
        self.look()

    def _words(self, parent, text):
        return tk.Label(parent, text=text, font=("Segoe UI", 10), bg=parent["bg"], fg=TEXT, wraplength=400,
                        justify="left")

    def _button(self, parent, text, colour, act):
        return tk.Button(parent, text=text, command=act, font=("Segoe UI Semibold", 10), bg=colour, fg="#ffffff",
                         activebackground=colour, activeforeground="#ffffff", disabledforeground="#c0c4cc",
                         relief="flat", bd=0, padx=14, pady=7, cursor="hand2")

    def _choice(self, title, about, colour, act):
        box = tk.Frame(self.root, bg=PANEL, padx=16, pady=14)
        box.pack(fill="x", pady=(0, 10))
        button = self._button(box, title, colour, act)
        button.configure(width=24)
        button.pack(anchor="w")
        tk.Label(box, text=about, font=("Segoe UI", 9), bg=PANEL, fg=DIM, wraplength=400, justify="left").pack(
            anchor="w", pady=(8, 0))
        return button

    def _field(self, title):
        tk.Label(self.form, text=title, font=("Segoe UI", 9), bg=PANEL, fg=DIM).pack(anchor="w", pady=(8, 2))
        field = tk.Entry(self.form, show="•", width=36, font=("Segoe UI", 11), bg=RAISED, fg=TEXT,
                         insertbackground=TEXT, relief="flat", highlightthickness=1, highlightbackground="#343944",
                         highlightcolor=BLUE)
        field.pack(anchor="w", ipady=4)
        return field

    def ask(self, what, then) -> None:
        """Run ``what`` beside the window, then ``then`` with its result in it."""
        if self.busy:
            return
        self.busy = True
        self._enable()

        def work():
            try:
                self.done.put((then, what(), None))
            except Exception as error:
                self.done.put((then, None, error))
        threading.Thread(target=work, daemon=True).start()

    def _listen(self) -> None:
        try:
            then, result, error = self.done.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            self._enable()
            if error is not None:
                self.say(str(error))
            else:
                then(result)
        while not self.seen.empty():
            self.show(self.seen.get_nowait())
        self.root.after(100, self._listen)

    def _enable(self) -> None:
        on = bool(self.settings.get("web_on"))
        for button, off in ((self.studio, self.busy), (self.hidden, self.busy or on)):
            button.configure(state="disabled" if off else "normal")

    def say(self, text: str) -> None:
        self.line.configure(text=text)

    def look(self) -> None:
        """See whether it already runs, every few seconds."""
        def what():
            return self.client.get("/settings") if self.client.running() else {}

        if not self.busy:
            threading.Thread(target=self._look, args=(what,), daemon=True).start()
        self.root.after(4000, self.look)

    def _look(self, what) -> None:
        try:
            found = what()
        except Exception:
            found = {}
        self.seen.put(found)

    def show(self, settings: dict) -> None:
        if self.busy:
            return
        self.settings = settings
        self._enable()
        if settings.get("web_on"):
            self.form.pack_forget()
            self.state.configure(text=f"Running in the background\n{settings['address']}")
            self.panel.pack(fill="x", pady=(0, 10))
            self.say("You can close this window: it keeps running. Start this window again to stop it.")
        else:
            self.panel.pack_forget()

    def open_studio(self) -> None:
        self.say("Opening Studio")
        config.HOME.mkdir(parents=True, exist_ok=True)
        with open(config.HOME / "studio.log", "wb") as log:
            proc = subprocess.Popen([sys.executable, "-u", "-m", "aertak.studio"], cwd=str(ROOT),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=NO_WINDOW)
        self.busy = True
        self._enable()
        self.root.after(1500, self.root.withdraw)
        self._wait(proc)

    def _wait(self, proc) -> None:
        if proc.poll() is None:
            self.root.after(500, self._wait, proc)
        elif proc.returncode == 0:
            self.root.destroy()
        else:
            self.busy = False
            self._enable()
            self.root.deiconify()
            self.say(f"Studio stopped with an error. Details: {config.HOME / 'studio.log'}")

    def run_hidden(self) -> None:
        self.say("Starting")
        self.ask(lambda: self.client.ensure().get("/settings"), self._started)

    def _started(self, settings: dict) -> None:
        if not settings["users"]:
            self.say("")
            self.form.pack(fill="x", pady=(0, 10))
            self.first.focus_set()
            return
        self.ask(lambda: self.client.ensure().patch("/settings", web=True), self._running)

    def save_password(self) -> None:
        first, again = self.first.get(), self.again.get()
        if len(first) < LEAST:
            self.say(f"The password needs at least {LEAST} characters.")
        elif first != again:
            self.say("The two passwords differ.")
        elif not self.busy:
            self.first.delete(0, "end")
            self.again.delete(0, "end")

            def what():
                client = self.client.ensure()
                client.post("/users", name="admin", password=first)
                return client.patch("/settings", web=True)
            self.ask(what, self._running)

    def _running(self, settings: dict) -> None:
        self.show(settings)
        if not settings["web_on"]:
            self.say(f"The web pages could not start. {settings['web_error']}")

    def open_web(self) -> None:
        webbrowser.open(f"http://127.0.0.1:{self.settings['address'].rsplit(':', 1)[-1]}")

    def copy(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.settings["address"])
        self.say("Address copied.")

    def stop(self) -> None:
        def what():
            ping = self.client.running()
            return bool(ping and ping["busy"])

        def then(working):
            if working and not messagebox.askyesno(
                    APP_NAME, "A project is being processed. Stop it too?\n\n"
                              "It continues the next time Aertak starts."):
                return
            self.say("Stopping")
            self.ask(halt, lambda _x: (self.show({}), self.say("Stopped.")))

        def halt():
            self.client.patch("/settings", web=False)
            self.client.post("/shutdown")

        self.ask(what, then)


def main() -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        with_console = Path(sys.executable).with_name("python.exe")
        if with_console.is_file():
            sys.executable = str(with_console)
    if single.running("studio") and "--choose" not in sys.argv:
        single.show("studio", 20.0)
    elif single.first("start"):
        Window().root.mainloop()
    else:
        single.show("start", 3.0) or single.show("studio", 20.0)


if __name__ == "__main__":
    main()
