"""Shared ICEB branding and navigation for the existing Streamlit pages."""

import ast
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from importlib.metadata import version
from inspect import signature
import json
import logging
import os
from pathlib import Path
import re
import sys

import streamlit as st


APP = Path(__file__).resolve().parent
ROOT = APP.parent
CSS = APP / "assets" / "iceb_shell.css"
TITLE = "Image Classifier Explanation Benchmark (ICEB)"
SAFE_KEY = "iceb_safe_mode"
RECOVERY_KEY = "iceb_shell_recovery"
LOGGER = logging.getLogger(__name__)

GROUPS = (
    ("Explore", (
        ("home", "Home", ()),
        ("explain", "Explain", ("explain",)),
        ("compare", "Compare", ("compare",)),
    )),
    ("Evaluate", (
        ("experiment", "Experiment Lab", ("experimentlab",)),
        ("benchmark", "Benchmark Dashboard", ("benchmarkdashboard", "benchmark")),
        ("failures", "Failures and Sanity Checks", (
            "failuresandsanitychecks", "failuresandchecks", "failuresgallery", "failures",
        )),
    )),
    ("Present", (
        ("presenter", "Presenter", ("presenter", "presentermode")),
        ("guided", "Guided Demo", ("guideddemo",)),
        ("about", "About", ("about",)),
    )),
)

HERO = f"""
<header class="iceb-hero" aria-label="{escape(TITLE)}">
    <div>
        <span class="iceb-mark" aria-hidden="true">ICEB</span>
        <h1>{escape(TITLE)}</h1>
        <p>Evaluate CNN and transformer explanations with controlled masking.</p>
    </div>
    <svg class="iceb-art" viewBox="0 0 300 202" aria-hidden="true">
        <defs>
            <linearGradient id="iceb-terrain" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#68e5cc"/>
                <stop offset="54%" stop-color="#377b9b"/>
                <stop offset="100%" stop-color="#f2b879"/>
            </linearGradient>
        </defs>
        <path d="M25 139 145 83l128 43-120 57z" fill="#0b1729" stroke="#5a7897"/>
        <path d="m25 139 128 44 120-57v9l-120 57-128-44z" fill="#081320" stroke="#3d5874"/>
        <path d="M25 111 145 55l128 43-120 57z" fill="#26445e" stroke="#7da6bc"/>
        <path d="m55 97 128 44m-97-59 128 44m-97-58 128 43M57 122l120-56m-88 67 120-56m-88 67 120-56"
              fill="none" stroke="#a5c4d6" stroke-opacity=".54"/>
        <g class="iceb-motion">
            <path d="M25 82 145 26l128 43-120 57z" fill="url(#iceb-terrain)" stroke="#adf4e6"/>
            <path d="M56 83c28 9 49-15 72-16 30-1 37 23 70 15 15-4 27-5 43-2M82 93c25 4 40-13 64-13 24 0 29 16 53 12"
                  fill="none" stroke="#e7fff6" stroke-opacity=".75" stroke-width="1.6"/>
            <circle cx="163" cy="65" r="4" fill="#ffe1aa"/>
        </g>
    </svg>
</header>
"""

MOTION_SCRIPT = """
<script>
(() => {
    const sync = window.__icebMotionSync ||= () => {
        document.documentElement.dataset.icebMotion =
            document.hidden ? "paused" : "running";
    };
    document.addEventListener("visibilitychange", sync);
    sync();
})();
</script>
"""


@dataclass(frozen=True)
class Route:
    group: str
    key: str
    label: str
    path: Path
    url: str


def filename_route(path):
    stem = re.sub(r"^\d+[_ -]*", "", path.stem)
    return re.sub(r"[_ ]+", "_", stem).strip("_")


def make_routes(app_dir):
    existing = sorted(path for path in (app_dir / "pages").glob("*.py")
                      if not path.name.startswith("."))
    routes = []
    for group, entries in GROUPS:
        for key, label, aliases in entries:
            if key == "home":
                path = app_dir / "Home.py"
                if not path.is_file():
                    raise ValueError("Home.py is missing.")
                route = Route(group, key, label, path, "")
            else:
                matches = [
                    path for path in existing
                    if re.sub(r"[^a-z0-9]", "", filename_route(path).casefold()) in aliases
                ]
                if len(matches) != 1:
                    raise ValueError(f"Expected one page file for {label}; found {len(matches)}.")
                path = matches[0]
                route = Route(group, key, label, path, filename_route(path))
            routes.append(route)

    known = {route.path for route in routes}
    for index, path in enumerate(path for path in existing if path not in known):
        url = filename_route(path)
        routes.append(Route("More", f"extra_{index}", url.replace("_", " "), path, url))

    urls = [route.url for route in routes]
    if len(urls) != len(set(urls)) or any(not route.url for route in routes[1:]):
        raise ValueError("Page URL paths must be distinct.")
    return routes


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def show_saved_status():
    preflight = read_json(ROOT / "results" / "runs" / "phase7_demo_preflight.json")
    st.caption(f"Saved preflight · {'record available' if preflight is not None else 'not available'}")
    if preflight is None:
        return
    for key in ("configuration_sha256", "config_sha256", "config_hash"):
        digest = preflight.get(key)
        if isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{8,64}", digest):
            st.caption(f"Saved config · `{digest[:12]}`")
            break


def environment_safe():
    return os.getenv("ICEB_SAFE_MODE", "").strip().casefold() in {"1", "true", "yes", "on"}


def show_safe_switch(forced, recovered):
    if forced or recovered:
        st.caption("Safe mode is active.")
    else:
        st.toggle("Safe mode", key=SAFE_KEY, help="Use the plain title and default navigation.")


def render_shell(routes, pages, active_url):
    with st.sidebar:
        with st.container(key="iceb_sidebar"):
            st.html(
                '<div class="iceb-brand"><span class="iceb-mark">ICEB</span>'
                "<div>Image Classifier<br>Explanation Benchmark</div></div>"
            )
            current_group = None
            for route, linked_page in zip(routes, pages, strict=True):
                if route.group != current_group:
                    current_group = route.group
                    st.html(f'<p class="iceb-group">{escape(current_group)}</p>')
                selected = "_selected" if route.url == active_url else ""
                with st.container(key=f"iceb_nav_{route.key}{selected}"):
                    st.page_link(linked_page, label=route.label, width="stretch")
            st.html('<hr class="iceb-divider">')
            show_saved_status()
            show_safe_switch(False, False)

    st.html(CSS)
    if active_url == "":
        if "unsafe_allow_javascript" in signature(st.html).parameters:
            st.html(HERO + MOTION_SCRIPT, unsafe_allow_javascript=True)
        else:
            st.html(HERO)


def check_installation(app_dir):
    print(f"Python {sys.version.split()[0]} | Streamlit {st.__version__} | Plotly {version('plotly')}")
    for api in ("logo", "html", "page_link", "fragment", "navigation", "Page"):
        function = getattr(st, api, None)
        print(f"st.{api}{signature(function)}" if callable(function) else f"st.{api}: unavailable")

    required = {
        "navigation": "position",
        "Page": "url_path",
        "container": "key",
        "page_link": "width",
    }
    for api, parameter in required.items():
        function = getattr(st, api, None)
        if not callable(function) or parameter not in signature(function).parameters:
            raise ValueError(f"The installed Streamlit needs st.{api}({parameter}=...).")
    for api in ("html", "toggle"):
        if not callable(getattr(st, api, None)):
            raise ValueError(f"The installed Streamlit needs st.{api}.")
    print(f"client.toolbarMode = {st.get_option('client.toolbarMode')!r}")
    print(f"client.showSidebarNavigation = {st.get_option('client.showSidebarNavigation')!r}")

    routes = make_routes(app_dir)
    for route in routes:
        tree = ast.parse(route.path.read_bytes(), filename=str(route.path))
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in {"st", "streamlit"}
            and node.func.attr == "navigation"
            for node in ast.walk(tree)
        ):
            raise ValueError(f"{route.path.name} already declares a router.")
        print(f"/{route.url:<29} {route.label:<28} {route.path.relative_to(app_dir)}")

    css = CSS.read_text(encoding="utf-8")
    if not css.strip() or re.search(r"""url\(\s*['"]?\s*(?:https?:)?//""", css, re.I):
        raise ValueError("The ICEB stylesheet must be present and use local assets.")
    print(f"ICEB preflight passed for {len(routes)} registered pages.")


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    routes = make_routes(APP)
    pages = [
        st.Page(
            route.path,
            title=route.label,
            url_path=route.url or None,
            default=route.key == "home",
        )
        for route in routes
    ]
    forced = environment_safe()
    recovered = bool(st.session_state.get(RECOVERY_KEY, False))
    safe = forced or recovered or bool(st.session_state.get(SAFE_KEY, False))
    selected_page = st.navigation(pages, position="sidebar" if safe else "hidden")

    if safe:
        with st.sidebar:
            if recovered:
                st.warning("The custom sidebar could not load. Standard navigation is active.")
            show_safe_switch(forced, recovered)
        if selected_page.url_path:
            st.caption(TITLE)
        selected_page.run()
        return

    try:
        render_shell(routes, pages, selected_page.url_path)
    except Exception:
        LOGGER.exception("ICEB shell could not render")
        st.session_state[RECOVERY_KEY] = True
        st.rerun()

    if selected_page.url_path == "":
        with st.container(key="iceb_home_content"):
            selected_page.run()
    else:
        selected_page.run()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        app_dir = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else APP
        try:
            check_installation(app_dir)
        except (OSError, RuntimeError, SyntaxError, ValueError, KeyError) as error:
            raise SystemExit(f"ICEB preflight: {error}") from None
    else:
        main()
