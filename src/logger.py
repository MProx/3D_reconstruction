import logging
import sys
from pathlib import Path

from src.config import Config


class Logger:
    """Thin wrapper around the logging module, console-only unless given a file."""

    FORMAT = "%(asctime)s | %(levelname)s | %(message)s"
    DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    def __init__(self, name="3d_reconstruction", filename=None):
        self.cfg = Config

        self.logger_ = logging.getLogger(name)
        self.logger_.setLevel(self.cfg.LOG_LEVEL)

        # Loggers are global by name, so building a second Logger with the same
        # name would stack handlers and print every message twice
        self.logger_.handlers.clear()

        # Records go to this logger's own handlers, not the root logger's as well
        self.logger_.propagate = False

        formatter = logging.Formatter(self.FORMAT, datefmt=self.DATE_FORMAT)

        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        self.logger_.addHandler(console)

        # Nothing touches the disk unless a filename was asked for
        if filename is not None:
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path)
            file_handler.setFormatter(formatter)
            self.logger_.addHandler(file_handler)

    def log(self, message, level=logging.INFO):
        self.logger_.log(level, message)
