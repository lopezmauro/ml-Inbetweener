"""ML Motion Inbetweener — Maya Plug-and-Play Module.

Launch from Maya Script Editor or Shelf:
    import ml_inbetweener
    ml_inbetweener.show()
"""

__version__ = "1.0.0"


def show():
    """Opens (or focuses) the ML Motion Inbetweener window inside Maya."""
    from ml_inbetweener.ui import show_window

    return show_window()
