"""Guide a viva through the live app and its saved benchmark evidence."""

import re
from dataclasses import dataclass
from pathlib import Path

import streamlit as st


APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
BENCHMARK_DIR = (
    ROOT / "results" / "runs" / "phase5_faithfulness" / "20261217T065555636374Z"
)
CURRENT_STOP = "ai375_guided_current_stop"
STOP_WIDGET = "_ai375_guided_stop_widget"

PAGE_NAMES = {
    "explain": ("explain",),
    "compare": ("compare",),
    "experiment": ("experiment_lab",),
    "benchmark": ("benchmark_dashboard",),
    "failures": (
        "failures_and_sanity_checks",
        "failures_and_checks",
        "failures",
        "failures_gallery",
    ),
    "presenter": ("presenter", "presenter_mode"),
}


@dataclass(frozen=True)
class Stop:
    name: str
    page: str
    actions: tuple[str, ...]
    speaker_cue: str


STOPS = (
    Stop(
        "Explain a prediction",
        "explain",
        (
            "Open Explain and choose the golf-ball pilot image with ResNet-50.",
            "Check the top prediction and the selected target. Choose Grad-CAM.",
            "Select a patch on the crop. Rotate the 3D view and find the same patch.",
        ),
        "The crop shows the model input. The surface height shows relative "
        "saliency within this map, and the target probability is shown separately.",
    ),
    Stop(
        "Compare explanations",
        "compare",
        (
            "Keep the same image and target, then compare Grad-CAM and Grad-CAM++.",
            "Inspect the difference grid and the top-patch overlap.",
            "Switch to DeiT-Small and use Targets mode to compare two target classes "
            "with the same attention method.",
        ),
        "Agreement tells us how similarly the methods rank patches. For a fixed "
        "image and DeiT network, raw attention and attention rollout are "
        "class-independent. Changing the target can change the displayed probability.",
    ),
    Stop(
        "Mask two regions",
        "experiment",
        (
            "Open Experiment Lab and choose the golf-ball sample with golf ball as the target.",
            "Compare equal-area regions over the visible ball and a nearby region. "
            "Show both masked inputs and the score changes.",
            "Open the ranked masking player. Scrub to a measured step and compare "
            "the curve with the random-order control.",
        ),
        "The masking test measures how the same class score responds when we "
        "cover selected patches. The region and replacement fill are part of the experiment.",
    ),
    Stop(
        "Read the benchmark",
        "benchmark",
        (
            "Show the saved paired-difference figure below.",
            "In Benchmark Dashboard, choose the DeiT-Small deletion comparison. "
            "Read the named comparison, interval and image count together.",
            "Switch to insertion and check how the interpretation changes.",
        ),
        "Each difference pairs two methods on the same image within one model. "
        "For deletion, lower AUC is better. For insertion, higher AUC is better. "
        "Read the sign using the comparison named on the chart.",
    ),
    Stop(
        "Show a failure case",
        "failures",
        (
            "Open Failures and Sanity Checks. Select ResNet-50 and Deletion.",
            "Choose the below-random or below-center-first filter and open the "
            "garbage-truck case.",
            "Show the saved AUC table, then regenerate the overlays for the saved target.",
        ),
        "ResNet-50 classified this truck correctly. On this image, both CAM "
        "deletion curves had higher AUC than the controls shown in the table.",
    ),
)


def open_page(page: str, label: str) -> None:
    for path in sorted((APP / "pages").glob("*.py")):
        name = re.sub(r"^\d+[\s_-]*", "", path.stem)
        name = re.sub(r"[\s-]+", "_", name).casefold()
        if name in PAGE_NAMES[page]:
            st.page_link(path.relative_to(APP).as_posix(), label=label)
            return
    st.caption(f"Open {label.removeprefix('Open ')} from the sidebar.")


@st.cache_data(show_spinner=False)
def read_artifact(path: str, modified_ns: int, size: int) -> bytes:
    """Key cached bytes on the file path and metadata."""
    return Path(path).read_bytes()


def saved_artifact(filename: str) -> bytes | None:
    path = BENCHMARK_DIR / filename
    try:
        stat = path.stat()
        return read_artifact(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def show_benchmark_evidence() -> None:
    st.subheader("Saved paired comparison")
    figure = saved_artifact("paired_differences.png")
    if figure:
        st.image(figure, caption="Paired differences from the recorded Phase 5 run")
    else:
        st.warning("The paired-difference figure is unavailable in the recorded run folder.")

    table = saved_artifact("paired_summary.csv")
    if table:
        st.download_button(
            "Download paired summary CSV",
            data=table,
            file_name=f"{BENCHMARK_DIR.name}_paired_summary.csv",
            mime="text/csv",
        )

    st.caption(BENCHMARK_DIR.relative_to(ROOT).as_posix())


def remember_stop() -> None:
    st.session_state[CURRENT_STOP] = st.session_state[STOP_WIDGET]


def set_stop(index: int) -> None:
    st.session_state[CURRENT_STOP] = index


def main() -> None:
    st.set_page_config(page_title='Guided Demo | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    st.title("Guided Demo")
    st.caption('Image Classifier Explanation Benchmark (ICEB) · AI375 Computer Vision')

    st.session_state[STOP_WIDGET] = st.session_state.get(CURRENT_STOP, 0)
    index = st.selectbox(
        "Demo stop",
        range(len(STOPS)),
        format_func=lambda position: STOPS[position].name,
        key=STOP_WIDGET,
        on_change=remember_stop,
    )
    stop = STOPS[index]
    st.progress((index + 1) / len(STOPS), text=f"Stop {index + 1} of {len(STOPS)}")

    actions, controls = st.columns([3, 2])
    with actions:
        st.subheader(stop.name)
        for action in stop.actions:
            st.write(f"• {action}")
    with controls:
        st.subheader("Open evidence")
        labels = {
            "explain": "Explain",
            "compare": "Compare",
            "experiment": "Experiment Lab",
            "benchmark": "Benchmark Dashboard",
            "failures": "Failures and Sanity Checks",
        }
        open_page(stop.page, f"Open {labels[stop.page]}")
        if stop.page == "experiment":
            open_page("presenter", "Open Presenter for the saved region example")

    with st.expander("Speaker cue"):
        st.write(stop.speaker_cue)

    previous, following = st.columns(2)
    previous.button(
        "Previous stop",
        disabled=index == 0,
        on_click=set_stop,
        args=(index - 1,),
    )
    following.button(
        "Next stop",
        disabled=index == len(STOPS) - 1,
        on_click=set_stop,
        args=(index + 1,),
    )

    if stop.page == "benchmark":
        show_benchmark_evidence()


main()
