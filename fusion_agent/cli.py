"""Command line entry point: `fusion-agent [options] [command]`."""
import argparse
import os
import sys

from fusion_agent import __version__
from fusion_agent import config
from fusion_agent.doctor import run_doctor

DESCRIPTION = ("A local model (Ollama or llama-server) designs and edits parts in Autodesk Fusion through Fusion's MCP server. "
               "Run without a command to start the interactive session.")

COMMANDS_HELP = """commands:
  (none)        start the interactive session
  doctor        run the startup checks and print a hint for each problem
"""


def build_parser():
    parser = argparse.ArgumentParser(
        prog="fusion-agent",
        description=DESCRIPTION,
        epilog=COMMANDS_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", nargs="?", choices=["doctor"], metavar="command",
                        help="doctor (see below)")
    parser.add_argument("--model", help="Ollama model that can call tools (default: the last one chosen; "
                        "recommended: Gemma 4 12B, the prompt was tuned on it)")
    parser.add_argument("--llama-server", metavar="ADDRESS",
                        help="use the model a running llama-server (llama.cpp) serves instead of Ollama, "
                        "e.g. 127.0.0.1:8080; the LLAMA_SERVER variable does the same")
    parser.add_argument("--think", action="store_true",
                        help="slow, more accurate mode: the model thinks before answering")
    parser.add_argument("--verbose", action="store_true", help="show the scripts the model runs in Fusion")
    parser.add_argument("--no-screenshots", action="store_true",
                        help="do not take a screenshot after each change of the design")
    parser.add_argument("--new", action="store_true", help="start in a new empty design")
    parser.add_argument("--selftest", action="store_true",
                        help="run four quick tasks (build, edit, question, shaft) in new designs and report pass/fail")
    parser.add_argument("--version", action="version", version="fusion-agent " + __version__)
    return parser


def make_output_safe():
    """Never crash on a character the output encoding cannot show (pipes on Windows use the ANSI code page)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    make_output_safe()
    args = build_parser().parse_args(argv)
    if args.llama_server:
        os.environ["LLAMA_SERVER"] = args.llama_server  # models.connect() reads it
    model = args.model or config.load_settings()["model"]
    if args.command == "doctor":
        return run_doctor(model)
    if args.selftest:
        from fusion_agent.selftest import run_selftest
        return run_selftest(model)
    from fusion_agent.repl import App
    return App(args).run()
