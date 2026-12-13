import os
import sys


def get_app_base_dir() -> str:
    """
    Returns the folder containing FALTU_ERP.exe when packaged with PyInstaller,
    or the project directory when running via `streamlit run app.py`.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_bundled_resource_dir() -> str:
    """
    Returns PyInstaller's unpacked bundle folder (_MEIPASS) if frozen,
    otherwise the project directory.
    """
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))