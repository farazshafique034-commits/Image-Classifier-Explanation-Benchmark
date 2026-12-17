"""Evidence-led landing page for Visual Explanation Lab."""

from html import escape
from pathlib import Path
import re

import plotly.graph_objects as go
import streamlit as st

from app import workbench
from app.services import design_system as design
from app.services import home_evidence as evidence


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
QUESTION = (
    "Which visual explanation methods highlight regions that matter most "
    "to an image classifier when those regions are masked?"
)

GUIDED_STEPS = (
    ("Explain", "Inspect an explanation"),
    ("Compare", "Compare methods"),
    ("Experiment Lab", "Test a region"),
    ("Benchmark Dashboard", "Review the benchmark"),
    ("Failures and Sanity Checks", "Inspect a failure"),
    ("Presenter", "Present the findings"),
)


def page_catalog() -> dict[str, Path]:
    catalog = {}
    for path in workbench.page_files(APP_DIR):
        stem = re.sub(r"^\d+[\s_.-]*", "", path.stem)
        label = " ".join(stem.replace("_", " ").split())
        catalog[label.casefold()] = path
    return catalog


def page_link(catalog: dict[str, Path], page: str, label: str) -> None:
    path = catalog.get(page.casefold())
    if path is None and page == "Failures and Sanity Checks":
        path = next((item for name, item in catalog.items() if name.startswith("failures")), None)
    if path is not None:
        st.page_link(path, label=label, width="stretch")


def hero(catalog: dict[str, Path]) -> None:
    with st.container(key="home_hero"):
        text, visual = st.columns([1.1, 1], gap="large", vertical_alignment="center")
        with text:
            if design.is_safe_mode():
                st.title('Image Classifier Explanation Benchmark (ICEB)')
            else:
                title = escape("Visual Explanation Lab")
                st.html(f'<h1 class="vel-home-title">{title}</h1>')
            st.write(QUESTION)

            primary, secondary = st.columns(2, gap="small")
            with primary, st.container(key="home_primary", border=True):
                page_link(catalog, "Explain", "Start guided demo")
            with secondary, st.container(border=True):
                page_link(catalog, "Presenter", "Open Presenter")

        with visual, st.container(key="home_visual"):
            gallery = ROOT / evidence.PILOT_GALLERY
            if gallery.is_file():
                st.image(
                    str(gallery),
                    caption="Saved ResNet-50 pilot. Original crops and CAM overlays.",
                    width="stretch",
                    alt="Pilot image crops beside Grad-CAM and Grad-CAM++ overlays.",
                )
            else:
                st.info("The saved pilot gallery is unavailable. Open Explain to generate an example.")


def metrics(accuracy: dict, contrasts: list[evidence.Contrast], fill_count: int | None) -> None:
    sizes = {contrast.images for contrast in contrasts} or {row.images for row in accuracy.values()}
    images = next(iter(sizes)) if len(sizes) == 1 else None
    tiles = [
        ("Held-out benchmark", str(images) if images else "Unavailable", "Imagenette images")
    ]
    for model, label in evidence.MODEL_LABELS.items():
        row = accuracy.get(model)
        tiles.append((
            f"{label} Top-1",
            f"{row.top1:.1%}" if row else "Unavailable",
            f"{row.images} held-out images" if row else "Saved baseline summary",
        ))
    tiles.append((
        "Fill-swap subset",
        str(fill_count) if fill_count else "Unavailable",
        "Images with alternate-fill evidence",
    ))
    for column, (label, value, detail) in zip(st.columns(len(tiles)), tiles):
        with column:
            design.metric_tile(label, value, detail)


def paired_figure(contrasts: list[evidence.Contrast]) -> go.Figure:
    figure = go.Figure(layout={"template": design.plotly_template()})
    labels = []
    for row in sorted(contrasts, key=lambda item: (item.model, item.curve)):
        label = f"{evidence.MODEL_LABELS[row.model]} · {row.curve.title()}"
        labels.append(label)
        style = design.method_trace_style(row.candidate)
        reference = design.METHOD_STYLES[row.reference].label
        hover = (
            f"{style['name']} vs {reference}<br>"
            f"Mean advantage: {row.mean:+.4f}<br>"
            f"Paired interval: [{row.lower:+.4f}, {row.upper:+.4f}]<br>"
            f"Paired images: {row.images}<extra></extra>"
        )
        figure.add_trace(go.Scatter(
            x=[row.lower, row.upper], y=[label, label],
            mode="lines", line=style["line"], hoverinfo="skip", showlegend=False,
        ))
        figure.add_trace(go.Scatter(
            x=[row.mean], y=[label],
            mode="markers", marker={**style["marker"], "size": 10},
            hovertemplate=hover, showlegend=False,
        ))

    figure.add_vline(x=0, line_dash="dot", line_color=design.PROFILES[design.display_mode()].muted)
    figure.update_xaxes(title_text="Candidate advantage in AUC", zeroline=False)
    figure.update_yaxes(categoryorder="array", categoryarray=labels[::-1], automargin=True)
    figure.update_layout(height=320, margin={"l": 10, "r": 24, "t": 18, "b": 50})
    return figure


def finding(contrasts: list[evidence.Contrast], source: Path) -> None:
    st.header("Which explanation held up?")
    primary = next(
        (row for row in contrasts if row.model == "deit_small" and row.curve == "deletion"),
        None,
    )
    if primary is not None:
        if primary.upper < 0:
            title = "Raw attention had lower deletion AUC on DeiT-Small"
        elif primary.lower > 0:
            title = "Attention rollout had lower deletion AUC on DeiT-Small"
        else:
            title = "The DeiT-Small deletion interval includes zero"
        design.card(
            title,
            f"Rollout vs raw attention advantage {primary.mean:+.4f}. "
            f"Paired interval [{primary.lower:+.4f}, {primary.upper:+.4f}] "
            f"across {primary.images} held-out Imagenette images.",
        )
    else:
        st.info("The saved DeiT-Small deletion contrast could not be read.")

    if contrasts and not design.is_safe_mode():
        st.plotly_chart(
            paired_figure(contrasts),
            theme=None,
            width="stretch",
            key="home_paired_contrasts",
            alt="Within-model paired AUC advantages with intervals and a zero reference line.",
            config={"displaylogo": False, "displayModeBar": not design.is_projector()},
        )
        st.caption(
            "Positive values favor the candidate under the saved scoring rule. "
            f"Source: {source.name}."
        )
    elif (ROOT / evidence.PAIRED_FIGURE).is_file():
        st.image(
            str(ROOT / evidence.PAIRED_FIGURE),
            caption="Saved Phase 5 paired-difference figure.",
            width="stretch",
        )


def main() -> None:
    st.set_page_config(page_title='Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    if not design.is_safe_mode() and not st.session_state.get("_home_styles_loaded", False):
        # The shell ordinarily injects the same stylesheet for all pages.
        design.inject_css()
    catalog = page_catalog()
    accuracy = evidence.saved_accuracy(ROOT)
    contrasts, source = evidence.saved_contrasts(ROOT)

    hero(catalog)
    metrics(accuracy, contrasts, evidence.saved_fill_count(ROOT))
    finding(contrasts, source)

    costs = evidence.read_csv(ROOT / evidence.COST_SUMMARY)
    if costs:
        with st.expander("Measured explanation costs"):
            st.dataframe(costs, hide_index=True, width="stretch")
            st.caption("Saved explanation-cost timing summary. The table retains its recorded device and sample fields.")

    st.header("Follow the evidence")
    for start in (0, 3):
        for column, (page, label) in zip(st.columns(3), GUIDED_STEPS[start:start + 3]):
            with column, st.container(border=True):
                page_link(catalog, page, label)


if __name__ == "__main__":
    main()
