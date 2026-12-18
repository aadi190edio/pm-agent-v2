"""Terminal chat with the plant.  Type /help for the commands.

    /start_factory     telemetry starts flowing, the monitor starts watching, alerts appear here
    /on_supervisor     the supervisor agent writes a report every few minutes
    anything else      ask the agent
"""
import sys

from pm_agent import console
from pm_agent.agent import build_agent
from pm_agent.commands import Shell
from pm_agent.runtime import get_runtime

BANNER = "Predictive maintenance agent ready. /help lists the commands; /start_factory begins the live telemetry.\n"


def _read_loop_plain(shell: Shell):
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not shell.handle(line):
            break


def _read_loop_fancy(shell: Shell):
    """prompt_toolkit keeps background alerts ABOVE the line you are typing instead of scrambling it."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.patch_stdout import patch_stdout

    session = PromptSession()
    with patch_stdout(raw=True):
        while True:
            try:
                line = session.prompt("you> ")
            except (EOFError, KeyboardInterrupt):
                break
            if not shell.handle(line):
                break


def main():
    console.setup()
    shell = Shell(agent=build_agent())
    print(BANNER)
    try:
        if sys.stdin.isatty():
            try:
                _read_loop_fancy(shell)
            except ImportError:
                print("(prompt_toolkit is not installed: alerts may overwrite what you type. pip install prompt_toolkit)")
                _read_loop_plain(shell)
        else:
            _read_loop_plain(shell)
    finally:
        get_runtime().shutdown()
        print("bye")


if __name__ == "__main__":
    main()
