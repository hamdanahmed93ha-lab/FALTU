import os
import sys
import webbrowser
from threading import Timer
from streamlit.web import cli as stcli


def resolve_path(rel_path: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel_path)


def open_browser():
    webbrowser.open("http://localhost:8501")


if __name__ == "__main__":
    app_path = resolve_path("app.py")
    Timer(2.0, open_browser).start()
    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--global.developmentMode=false",
        "--server.headless=true",
    ]
    sys.exit(stcli.main())