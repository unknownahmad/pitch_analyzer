import atexit

_shared_app = None


def get_shared_app():
    """Return a single withdrawn PitchApp root shared across GUI tests in this process."""
    global _shared_app
    if _shared_app is None or not _shared_app.winfo_exists():
        import gui

        _shared_app = gui.PitchApp()
        _shared_app.withdraw()
    return _shared_app


def _cleanup_shared_app():
    global _shared_app
    if _shared_app is not None:
        try:
            if _shared_app.winfo_exists():
                _shared_app.on_close()
        except Exception:
            pass
        _shared_app = None


atexit.register(_cleanup_shared_app)
