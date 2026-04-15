"""Named color and spacing constants for JDEngine themes.

Modern dark/light palette with clean neutral grays and blue accent.
Used by QSS templates and custom-painted widgets.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Palette:
    """Semantic color palette for a theme variant."""

    # Backgrounds
    base: str           # main window background
    surface: str        # card / panel background
    surface_alt: str    # alternating row / hover
    overlay: str        # popups, tooltips

    # Text
    text: str           # primary text
    text_secondary: str # dimmed / muted
    text_disabled: str  # disabled controls

    # Borders
    border: str         # normal borders
    border_focus: str   # focused control border

    # Accent
    accent: str         # primary action / selection
    accent_hover: str   # hovered primary

    # Semantic
    success: str
    warning: str
    error: str
    info: str

    # Glossary highlighting
    highlight_source: str   # source term in chapter view
    highlight_target: str   # target term in chapter view
    highlight_conflict: str # conflict row in glossary editor

    # Status dots
    status_idle: str
    status_running: str
    status_paused: str
    status_complete: str
    status_error: str


DARK = Palette(
    base="#121212",
    surface="#1e1e1e",
    surface_alt="#2a2a2a",
    overlay="#333333",

    text="#e0e0e0",
    text_secondary="#999999",
    text_disabled="#555555",

    border="#333333",
    border_focus="#4a9eff",

    accent="#4a9eff",
    accent_hover="#6ab0ff",

    success="#4caf50",
    warning="#ff9800",
    error="#f44336",
    info="#29b6f6",

    highlight_source="#ff980040",
    highlight_target="#4caf5040",
    highlight_conflict="#f4433630",

    status_idle="#555555",
    status_running="#4a9eff",
    status_paused="#ff9800",
    status_complete="#4caf50",
    status_error="#f44336",
)

LIGHT = Palette(
    base="#ffffff",
    surface="#f5f5f5",
    surface_alt="#eeeeee",
    overlay="#e0e0e0",

    text="#212121",
    text_secondary="#666666",
    text_disabled="#bdbdbd",

    border="#d0d0d0",
    border_focus="#1976d2",

    accent="#1976d2",
    accent_hover="#1e88e5",

    success="#2e7d32",
    warning="#f57c00",
    error="#c62828",
    info="#0288d1",

    highlight_source="#f57c0030",
    highlight_target="#2e7d3230",
    highlight_conflict="#c6282820",

    status_idle="#bdbdbd",
    status_running="#1976d2",
    status_paused="#f57c00",
    status_complete="#2e7d32",
    status_error="#c62828",
)


# Typography
FONT_FAMILY = '"Segoe UI", "Helvetica Neue", "Ubuntu", Arial, sans-serif'
FONT_FAMILY_MONO = '"Cascadia Code", "Fira Code", "Consolas", monospace'
FONT_SIZE_SM = 12
FONT_SIZE_MD = 13
FONT_SIZE_LG = 15
FONT_SIZE_XL = 20
FONT_SIZE_TITLE = 24

# Spacing
SPACING_XS = 4
SPACING_SM = 8
SPACING_MD = 12
SPACING_LG = 16
SPACING_XL = 24

# Border radius
RADIUS_SM = 4
RADIUS_MD = 6
RADIUS_LG = 8
RADIUS_XL = 12
