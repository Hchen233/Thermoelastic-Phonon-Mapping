"""Paper-facing alias for the complete saved-model evaluation."""

from evaluate import main


if __name__ == "__main__":
    import sys
    sys.argv.extend(["--check-phonon"])
    main()
