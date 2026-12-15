"""Live preview of the POV frames delivered by CraftGround."""

from __future__ import annotations

from typing import Any

import numpy as np


def scale_preview_frame(frame: np.ndarray) -> np.ndarray:
    """Upscale small POV captures for display only; never changes policy input."""
    height, width = frame.shape[:2]
    scale = min(640 / width, 360 / height)
    if scale <= 1:
        return frame

    from PIL import Image

    target_size = (round(width * scale), round(height * scale))
    resampling = getattr(Image, "Resampling", Image).NEAREST
    return np.asarray(Image.fromarray(frame).resize(target_size, resampling))


class CraftGroundPreview:
    """Small Tk window that displays the latest CraftGround POV frame.

    Tk and Pillow are imported lazily in :meth:`open`, so importing this module
    never requires a display. The same class is used by the SB3 callbacks and by
    the project's own DQN runner.
    """

    def __init__(self, environment: Any, title: str) -> None:
        self.environment = environment
        self.title = title
        self.root = None
        self.label = None
        self._tk = None
        self._image_tk = None
        self._Image = None
        self._photo = None

    def open(self) -> None:
        import tkinter as tk
        from PIL import Image, ImageTk

        self._tk = tk
        self._image_tk = ImageTk
        self._Image = Image
        self.root = tk.Tk()
        self.root.title(self.title)
        self.root.configure(background="black")
        self.label = tk.Label(
            self.root,
            text="Esperando el primer frame de Minecraft...",
            background="black",
            foreground="white",
        )
        self.label.pack(fill="both", expand=True)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.lift()
        self.root.focus_force()
        self.refresh()

    def refresh(self) -> None:
        if self.root is None or self.label is None:
            return
        raw = getattr(self.environment, "_last_raw_observation", None)
        if raw is None or raw.get("pov") is None:
            return
        frame = np.asarray(raw["pov"])
        if frame.ndim != 3:
            return
        if frame.shape[0] in (3, 4) and frame.shape[-1] not in (3, 4):
            frame = np.moveaxis(frame, 0, -1)
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        frame = np.clip(frame, 0, 255).astype(np.uint8, copy=False)
        frame = scale_preview_frame(frame)
        self._photo = self._image_tk.PhotoImage(self._Image.fromarray(frame))
        try:
            self.label.configure(image=self._photo, text="")
            self.label.image = self._photo
            self.root.update_idletasks()
            self.root.update()
        except self._tk.TclError:
            self.close()

    def close(self) -> None:
        if self.root is None:
            return
        root, self.root = self.root, None
        try:
            root.destroy()
        except self._tk.TclError:
            pass


def make_craftground_preview_callback(environment: Any, title: str):
    """Create an optional SB3 callback wrapping :class:`CraftGroundPreview`."""
    from stable_baselines3.common.callbacks import BaseCallback

    class CraftGroundPreviewCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self.preview = CraftGroundPreview(environment, title)

        def _on_training_start(self) -> None:
            self.preview.open()

        def _on_step(self) -> bool:
            self.preview.refresh()
            return True

        def _on_training_end(self) -> None:
            self.preview.close()

    return CraftGroundPreviewCallback()
