"""Tests for src/logger.py.

Logger is a thin wrapper over the stdlib logging module, so these tests do not
re-test logging itself. They check the four things the wrapper actually adds:
that it configures a console handler at the configured level, that it keeps
records off the root logger, that rebuilding it does not stack up handlers and
print everything twice, and that it only touches the disk when given a filename.

Loggers are global by name, so each test works on a name of its own and clears
the handlers afterwards. Without that, a handler left behind by one test would
still be attached during the next one.
"""

import logging

import pytest

from src.config import Config
from src.logger import Logger


@pytest.fixture
def logger_name(request):
    """A logger name unique to the calling test, cleaned up afterwards."""
    name = f"test_logger_{request.node.name}"
    yield name

    # File handlers hold the log file open, so close them rather than just
    # dropping the references
    stdlib_logger = logging.getLogger(name)
    for handler in stdlib_logger.handlers:
        handler.close()
    stdlib_logger.handlers.clear()


def test_logger_basic_console_setup(logger_name, capsys):

    # Init
    logger = Logger(name=logger_name)
    stdlib_logger = logging.getLogger(logger_name)

    assert stdlib_logger.level == logging.getLevelName(Config.LOG_LEVEL)

    # Console only, until a filename is asked for
    assert len(stdlib_logger.handlers) == 1
    console = stdlib_logger.handlers[0]
    assert isinstance(console, logging.StreamHandler)
    assert isinstance(console.formatter, logging.Formatter)
    assert console.formatter._fmt == Logger.FORMAT

    # Log a message
    assert capsys.readouterr().out == ""  # Nothing emitted yet
    logger.log("hello from the console")
    assert "| INFO | hello from the console" in capsys.readouterr().out


def test_log_level_argument_is_passed_through(logger_name, capsys):
    logger = Logger(name=logger_name)

    logger.log("something went wrong", level=logging.ERROR)
    assert "| ERROR | something went wrong" in capsys.readouterr().out


def test_messages_below_the_configured_level_are_dropped(logger_name, capsys):
    logger = Logger(name=logger_name)

    # Config.LOG_LEVEL is INFO, so DEBUG should not reach the handler
    logger.log("too quiet to print", level=logging.DEBUG)
    assert capsys.readouterr().out == ""


def test_records_do_not_reach_the_root_logger(logger_name):
    Logger(name=logger_name)

    # propagate=False is what stops a message being printed once by this
    # logger's handler and again by whatever is attached to root
    assert logging.getLogger(logger_name).propagate is False


def test_rebuilding_the_logger_does_not_duplicate_output(logger_name, capsys):
    """The reason Logger.__init__ clears handlers before adding its own."""
    first = Logger(name=logger_name)
    second = Logger(name=logger_name)

    assert len(logging.getLogger(logger_name).handlers) == 1

    # Both instances wrap the same underlying logger, so a message sent through
    # either one must still appear exactly once
    first.log("only once")
    second.log("only once")
    assert capsys.readouterr().out.count("only once") == 2


def test_file_handler_writes_and_creates_parent_directories(logger_name, tmp_path):

    # A path two levels deep, neither of which exists yet
    log_file = tmp_path / "logs" / "run" / "reconstruction.log"
    assert not log_file.parent.exists()

    logger = Logger(name=logger_name, filename=log_file)
    assert log_file.parent.exists()

    stdlib_logger = logging.getLogger(logger_name)
    assert len(stdlib_logger.handlers) == 2  # Console and file

    logger.log("written to disk")
    for handler in stdlib_logger.handlers:
        handler.flush()

    assert "| INFO | written to disk" in log_file.read_text()


def test_nothing_is_written_when_no_filename_is_given(logger_name, tmp_path):
    logger = Logger(name=logger_name)
    logger.log("console only")

    assert list(tmp_path.iterdir()) == []
    assert not any(
        isinstance(handler, logging.FileHandler)
        for handler in logging.getLogger(logger_name).handlers
    )
