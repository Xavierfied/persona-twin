"""
PersonaTwin command-line interface.

Examples:
    python main.py                       # interactive chat, FAISS + graph
    python main.py --mode graph          # knowledge-graph retrieval only
    python main.py --mode faiss          # FAISS retrieval only
    python main.py --rebuild-graph       # wipe + rebuild Neo4j, then chat
    python main.py --clear               # clear FAISS vector memory, then chat
    python main.py --ask "what projects have I built?"   # single-shot, then exit
"""
import argparse

from personatwin import config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="personatwin",
        description="Chat with your digital twin (FAISS + Neo4j memory).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=config.VALID_MODES,
        default=config.DEFAULT_MODE,
        help="Retrieval backend: 'all' (FAISS + graph), 'faiss', or 'graph'. Default: all.",
    )
    p.add_argument(
        "--rebuild-graph",
        action="store_true",
        help="Wipe and rebuild the Neo4j knowledge graph before starting.",
    )
    p.add_argument(
        "--clear",
        action="store_true",
        help="Clear FAISS vector memory before starting.",
    )
    p.add_argument(
        "--ask",
        metavar="TEXT",
        help="Ask a single question, print the answer, and exit (no interactive loop).",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    # Heavy imports are deferred until AFTER arg parsing so `--help` is instant
    # and doesn't pay the cost of loading torch / sentence-transformers / Neo4j.
    from personatwin.memory.vector import clear_vector_memory

    if args.clear:
        clear_vector_memory()

    if args.rebuild_graph:
        from personatwin.memory.graph import rebuild_graph
        rebuild_graph()

    from personatwin.agent import chat, repl

    if args.ask:
        print(chat(args.ask, mode=args.mode))
        return

    repl(mode=args.mode)


if __name__ == "__main__":
    main()
