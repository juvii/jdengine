"""GUI bootstrap using qasync (Qt + asyncio on one thread)."""

from __future__ import annotations

import asyncio
import logging
import sys

from PySide6.QtWidgets import QApplication
from qasync import QEventLoop

from src.core.config import load_config, set_config
from src.core.database import close_db, init_db
from src.ui.bridge import AsyncBridge
from src.ui.main_window import JDEngineMainWindow
from src.ui.theme import ThemeManager

logger = logging.getLogger(__name__)


def run_gui(config_path: str | None = None, db_path: str | None = None) -> None:
    """Run the desktop UI with a qasync event loop."""
    app = QApplication.instance() or QApplication(sys.argv)
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    state: dict[str, object] = {}

    async def _start() -> None:
        config = load_config(config_path)
        set_config(config)

        session_factory = await init_db(db_path or config.database.path)

        bridge = AsyncBridge()
        bridge.connect_bus()

        theme = ThemeManager()
        theme.apply(app)

        window = JDEngineMainWindow(
            config=config,
            session_factory=session_factory,
            bridge=bridge,
            theme=theme,
        )
        window.show()

        state["bridge"] = bridge
        state["window"] = window

    app.aboutToQuit.connect(loop.stop)

    with loop:
        try:
            loop.run_until_complete(_start())
            loop.run_forever()
        finally:
            bridge = state.get("bridge")
            if isinstance(bridge, AsyncBridge):
                bridge.disconnect_bus()
            loop.run_until_complete(close_db())
