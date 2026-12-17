"""Start the Workbench with its registered routes from the first request."""

from pathlib import Path
import sys


def use_registered_routes() -> None:
    from streamlit.runtime.pages_manager import PagesManager

    if not hasattr(PagesManager, "uses_pages_directory"):
        raise RuntimeError(
            "This Streamlit build changed its page startup interface. "
            "Use scripts/launch_app.sh for the original app."
        )

    # Streamlit 1.68 can select a nearby legacy page before the shell runs.
    # This startup setting applies only to the Workbench process.
    PagesManager.uses_pages_directory = False


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]
    use_registered_routes()

    from streamlit.web.cli import main as streamlit_cli

    streamlit_cli(prog_name="streamlit")


if __name__ == "__main__":
    main()
