"""Record docs/images/demo.gif from the running app.

Needs `govtype serve` on port 8000, `pip install playwright pillow` and Chrome.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
frames: list[Image.Image] = []
holds: list[int] = []


def shot(page: Page, hold: int) -> None:
    page.wait_for_timeout(330)
    frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
    holds.append(hold)


def slide(page: Page, name: str, start: float, stop: float, steps: int = 8) -> None:
    for i in range(1, steps + 1):
        page.fill(f"#{name}", f"{start + (stop - start) * i / steps:.2f}")
        shot(page, 160)


def main(url: str = "http://127.0.0.1:8000") -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1180, "height": 760})
        page.goto(url)
        for preset, hold in (("Democracy", 1500), ("Theocracy", 2600), ("Monarchy", 1500)):
            page.click(f"[data-preset={preset}]")
            page.mouse.move(5, 5)
            shot(page, hold)
        slide(page, "electoral_process_score", 3.0, 9.0)
        slide(page, "democracy_score", 3.5, 8.5)
        holds[-1] = 2600
        page.click("[data-preset=Military]")
        page.mouse.move(5, 5)
        page.wait_for_timeout(400)
        page.screenshot(path=OUT / "app.png")
        browser.close()
    small = [f.resize((960, 618), Image.Resampling.LANCZOS) for f in frames]
    strip = Image.new("RGB", (960, 618 * 2))
    strip.paste(small[1], (0, 0))
    strip.paste(small[-1], (0, 618))
    palette = strip.quantize(200)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in small]
    gif[0].save(OUT / "demo.gif", save_all=True, append_images=gif[1:], duration=holds, loop=0)


if __name__ == "__main__":
    main(*sys.argv[1:])
