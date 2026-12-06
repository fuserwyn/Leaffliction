"""Entry point wrapper of the programs."""
import sys


def run(main):
    """Run a program entry point without ever crashing with a traceback."""
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted")
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"Error: {e}")
