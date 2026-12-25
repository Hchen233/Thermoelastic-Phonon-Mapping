"""Run the mismatched-supervision control experiment."""

from evaluate import main


if __name__ == "__main__":
    import sys
    sys.argv.extend(["--mismatch-control"])
    main()
