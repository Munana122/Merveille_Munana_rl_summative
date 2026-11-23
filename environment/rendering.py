"""Visualisation for the TaxMate environment.

Two views of the same state:
  * ``PygameRenderer``  – live 2D dashboard (OpenGL/SDL window) used when the
    agent plays (``uv run main.py``). This is what you screen-record.
  * ``export_threejs_replay`` – writes a self-contained three.js 3D replay
    (HTML + embedded JSON trajectory) that opens in any browser. The JSON
    format doubles as the serialisation path a TaxMate web/mobile front-end
    could consume.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

STATUS_COLORS = {
    "upcoming": (150, 156, 168),
    "open": (66, 133, 244),
    "late": (219, 68, 55),
    "filed_on_time": (52, 168, 83),
    "filed_late": (244, 160, 0),
}
ACTION_COLORS = {
    "WAIT": (120, 120, 130),
    "DEADLINE_REMINDER": (66, 133, 244),
    "EXPLAIN_KINYARWANDA": (0, 161, 222),   # Rwanda flag blue
    "EXPLAIN_ENGLISH": (125, 90, 200),
    "RECORDS_NUDGE": (250, 210, 1),         # Rwanda flag yellow
    "TAX_CALCULATOR": (32, 96, 61),         # Rwanda flag green
    "FILING_WALKTHROUGH": (52, 168, 83),
    "ESCALATE_ACCOUNTANT": (219, 68, 55),
}
BG = (247, 248, 250)
INK = (32, 36, 44)
MUTED = (110, 116, 128)
PANEL = (255, 255, 255)
BORDER = (222, 225, 230)


class PygameRenderer:
    W, H = 1180, 720

    def __init__(self, fps: int = 4, offscreen: bool = False):
        if offscreen:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame  # imported lazily so training never needs a display

        self.pg = pygame
        pygame.init()
        pygame.font.init()
        self.offscreen = offscreen
        if offscreen:
            self.screen = pygame.Surface((self.W, self.H))
        else:
            self.screen = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("TaxMate RL - compliance coaching agent")
        self.clock = pygame.time.Clock()
        self.fps = fps
        self.f_title = pygame.font.Font(None, 34)
        self.f_big = pygame.font.Font(None, 28)
        self.f = pygame.font.Font(None, 22)
        self.f_small = pygame.font.Font(None, 18)
        self.event_log: list[tuple[int, str]] = []
        self.paused = False

    # ------------------------------------------------------------------ primitives
    def _text(self, txt, pos, font=None, color=INK, center=False):
        surf = (font or self.f).render(str(txt), True, color)
        rect = surf.get_rect(center=pos) if center else surf.get_rect(topleft=pos)
        self.screen.blit(surf, rect)
        return rect

    def _panel(self, rect, title=None):
        pg = self.pg
        pg.draw.rect(self.screen, PANEL, rect, border_radius=10)
        pg.draw.rect(self.screen, BORDER, rect, 1, border_radius=10)
        if title:
            self._text(title, (rect[0] + 14, rect[1] + 10), self.f_big)

    def _bar(self, x, y, w, label, value, color):
        pg = self.pg
        self._text(label, (x, y), self.f)
        self._text(f"{value:.2f}", (x + w - 40, y), self.f, MUTED)
        pg.draw.rect(self.screen, (235, 237, 240), (x, y + 20, w, 12), border_radius=6)
        pg.draw.rect(self.screen, color, (x, y + 20, int(w * max(0.0, min(1.0, value))), 12), border_radius=6)

    def _wrap(self, text, width, font):
        words, lines, cur = text.split(), [], ""
        for w in words:
            test = (cur + " " + w).strip()
            if font.size(test)[0] > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = test
        if cur:
            lines.append(cur)
        return lines

    # ------------------------------------------------------------------ main draw
    def draw(self, snap: dict, history: list[dict], rgb_array: bool = False):
        pg = self.pg
        if not self.offscreen:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    self.close()
                    raise SystemExit
                if event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
                    self.paused = not self.paused
        for e in snap["events"]:
            self.event_log.append((snap["week"], e))
        self.event_log = self.event_log[-9:]

        s = self.screen
        s.fill(BG)
        week = snap["week"]
        action = snap["action"] or "START"
        acolor = ACTION_COLORS.get(action, MUTED)

        # ---- header
        self._text("TaxMate RL", (24, 18), self.f_title)
        self._text("AI tax-compliance coach for a Rwandan small business", (190, 26), self.f, MUTED)
        self._text(f"Week {week}/52  -  {snap['date']} {2025}", (self.W - 300, 22), self.f_big)

        # ---- calendar timeline
        tl = pg.Rect(24, 64, self.W - 48, 150)
        self._panel(tl, "RRA deadline calendar")
        x0, x1, ybase = tl.x + 20, tl.right - 20, tl.bottom - 34
        pg.draw.line(s, BORDER, (x0, ybase), (x1, ybase), 2)
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        for m, name in enumerate(months):
            x = x0 + (x1 - x0) * (m * 30.4) / 365
            self._text(name, (int(x), ybase + 8), self.f_small, MUTED)
        lanes = {"CIT": 0, "VAT": 1, "PAYE": 2}
        for ob in snap["obligations"]:
            x = x0 + (x1 - x0) * ob["due"] / 365
            y = tl.y + 48 + lanes[ob["kind"]] * 22
            col = STATUS_COLORS[ob["status"]]
            pg.draw.line(s, col, (int(x), y + 7), (int(x), ybase), 1)
            pg.draw.circle(s, col, (int(x), y + 7), 7)
        for kind, lane in lanes.items():
            self._text(kind, (tl.x + 20, tl.y + 42 + lane * 22), self.f_small, MUTED)
        cx = x0 + (x1 - x0) * (7 * week) / 365
        pg.draw.rect(s, (*acolor,), (int(cx) - 2, tl.y + 40, 4, ybase - tl.y - 40), border_radius=2)
        lx = tl.right - 520
        for i, (st, col) in enumerate(STATUS_COLORS.items()):
            pg.draw.circle(s, col, (lx + i * 104, tl.y + 20), 6)
            self._text(st.replace("_", " "), (lx + 10 + i * 104, tl.y + 13), self.f_small, MUTED)

        # ---- shop + chat (centre)
        mid = pg.Rect(24, 228, 640, 300)
        self._panel(mid, "Agent action this week")
        self._draw_shop(mid.x + 30, mid.y + 40, snap)
        bubble = pg.Rect(mid.x + 270, mid.y + 50, 350, 200)
        pg.draw.rect(s, (240, 244, 252), bubble, border_radius=14)
        pg.draw.rect(s, acolor, (bubble.x, bubble.y, 8, bubble.h), border_top_left_radius=14,
                     border_bottom_left_radius=14)
        self._text(action.replace("_", " "), (bubble.x + 20, bubble.y + 12), self.f_big, acolor)
        y = bubble.y + 46
        if snap["message_en"]:
            for line in self._wrap("EN: " + snap["message_en"], bubble.w - 40, self.f)[:3]:
                self._text(line, (bubble.x + 20, y), self.f)
                y += 22
            y += 6
            for line in self._wrap("RW: " + snap["message_rw"], bubble.w - 40, self.f)[:3]:
                self._text(line, (bubble.x + 20, y), self.f, (0, 110, 160))
                y += 22
            status = "Read" if snap["read"] else "Delivered, not read"
            self._text(status, (bubble.right - 150, bubble.bottom - 26), self.f_small,
                       (52, 168, 83) if snap["read"] else MUTED)
        else:
            self._text("No message - giving the owner a break.", (bubble.x + 20, y), self.f, MUTED)
        rcol = (52, 168, 83) if snap["reward"] >= 0 else (219, 68, 55)
        self._text(f"Step reward: {snap['reward']:+.2f}", (mid.x + 270, mid.bottom - 36), self.f_big, rcol)

        # ---- owner state (right)
        right = pg.Rect(680, 228, self.W - 704, 300)
        self._panel(right, "Business owner (simulated)")
        o = snap["owner"]
        profile = (f"Turnover {o['turnover'] / 1e6:,.0f}M RWF  |  {o['employees']} staff  |  "
                   f"{'VAT registered' if o['vat'] else 'not VAT registered'}  |  "
                   f"prefers {'Kinyarwanda' if o['lang_rw'] else 'English'}")
        self._text(profile, (right.x + 14, right.y + 40), self.f_small, MUTED)
        bars = [("Tax literacy", o["literacy"], (0, 161, 222)), ("Records complete", o["records"], (250, 190, 1)),
                ("Engagement", o["engagement"], (52, 168, 83)), ("Notification fatigue", o["fatigue"], (219, 68, 55)),
                ("Money set aside", o["cash"], (32, 96, 61))]
        for i, (lab, val, col) in enumerate(bars):
            self._bar(right.x + 14, right.y + 66 + i * 44, right.w - 28, lab, val, col)

        # ---- bottom: stats + event log + reward curve
        bot = pg.Rect(24, 542, self.W - 48, 160)
        self._panel(bot)
        n = len(snap["obligations"])
        self._text(f"On time: {snap['on_time']}/{n}", (bot.x + 16, bot.y + 14), self.f_big, (52, 168, 83))
        self._text(f"Filed late: {snap['late']}", (bot.x + 16, bot.y + 44), self.f_big, (244, 160, 0))
        self._text(f"Fines: {snap['fines_total']:,.0f} RWF", (bot.x + 16, bot.y + 74), self.f_big, (219, 68, 55))
        ret = sum(h["reward"] for h in history)
        self._text(f"Return so far: {ret:+.1f}", (bot.x + 16, bot.y + 104), self.f_big)
        self._text("Events", (bot.x + 260, bot.y + 10), self.f, MUTED)
        for i, (w, e) in enumerate(reversed(self.event_log)):
            col = (219, 68, 55) if ("MISSED" in e or "fine" in e or "churn" in e) else INK
            self._text(f"w{w:02d}  {e}", (bot.x + 260, bot.y + 30 + i * 14), self.f_small, col)
            if i >= 8:
                break
        # cumulative return sparkline
        gx, gy, gw, gh = bot.right - 330, bot.y + 20, 310, 120
        pg.draw.rect(s, (245, 246, 248), (gx, gy, gw, gh), border_radius=6)
        cum = np.cumsum([h["reward"] for h in history])
        if len(cum) > 1:
            lo, hi = min(cum.min(), -1), max(cum.max(), 1)
            pts = [(gx + gw * i / 52, gy + gh - gh * (c - lo) / (hi - lo)) for i, c in enumerate(cum)]
            zero_y = gy + gh - gh * (0 - lo) / (hi - lo)
            pg.draw.line(s, BORDER, (gx, zero_y), (gx + gw, zero_y), 1)
            pg.draw.lines(s, (66, 133, 244), False, pts, 2)
        self._text("cumulative reward", (gx + gw - 120, gy + 4), self.f_small, MUTED)
        if self.paused:
            self._text("PAUSED (space)", (self.W - 160, self.H - 16), self.f_small, (219, 68, 55))

        if not self.offscreen:
            pg.display.flip()
            self.clock.tick(self.fps)
            while self.paused:
                for event in pg.event.get():
                    if event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
                        self.paused = False
                    if event.type == pg.QUIT:
                        self.close()
                        raise SystemExit
                self.clock.tick(15)
        if rgb_array or self.offscreen:
            return np.transpose(pg.surfarray.array3d(s), (1, 0, 2)).copy()
        return None

    def _draw_shop(self, x, y, snap):
        pg, s = self.pg, self.screen
        o = snap["owner"]
        # shop building
        pg.draw.rect(s, (236, 222, 200), (x, y + 50, 200, 140), border_radius=4)
        awning = [(x - 10, y + 50), (x + 210, y + 50), (x + 190, y + 15), (x + 10, y + 15)]
        pg.draw.polygon(s, (0, 161, 222), awning)
        for i in range(0, 200, 40):
            pg.draw.polygon(s, (250, 210, 1), [(x + i, y + 50), (x + i + 20, y + 50), (x + i + 22, y + 15), (x + i + 14, y + 15)])
        pg.draw.rect(s, (120, 90, 60), (x + 80, y + 110, 40, 80))
        pg.draw.rect(s, (200, 228, 245), (x + 18, y + 80, 50, 40))
        pg.draw.rect(s, (200, 228, 245), (x + 132, y + 80, 50, 40))
        self._text("BOUTIQUE", (x + 100, y + 32), self.f_small, INK, center=True)
        # owner avatar: colour reflects engagement
        eng = o["engagement"]
        face = (int(120 + 100 * (1 - eng)), int(80 + 120 * eng), 90)
        pg.draw.circle(s, face, (x + 100, y + 214), 16)
        mood = "engaged" if eng > 0.6 else ("losing interest" if eng > 0.3 else "about to quit")
        self._text(f"Owner: {mood}", (x + 100, y + 242), self.f_small, MUTED, center=True)
        # phone
        pg.draw.rect(s, INK, (x + 190, y + 150, 26, 46), border_radius=5)
        lit = (250, 210, 1) if snap["action"] not in (None, "WAIT") else (70, 70, 80)
        pg.draw.rect(s, lit, (x + 193, y + 155, 20, 34), border_radius=3)

    def hold(self, message: str = "Episode finished - press any key or close the window to exit"):
        """Keep the final frame on screen until the user closes it (for recording the demo)."""
        if self.offscreen:
            return
        pg = self.pg
        bar = pg.Rect(0, self.H - 26, self.W, 26)
        pg.draw.rect(self.screen, (32, 36, 44), bar)
        self._text(message, (self.W // 2, self.H - 13), self.f, (255, 255, 255), center=True)
        pg.display.flip()
        while True:
            for event in pg.event.get():
                if event.type in (pg.QUIT, pg.KEYDOWN, pg.MOUSEBUTTONDOWN):
                    return
            self.clock.tick(15)

    def close(self):
        try:
            self.pg.display.quit()
            self.pg.quit()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# three.js replay
# --------------------------------------------------------------------------- #
def export_threejs_replay(history: list[dict], path: str | os.PathLike, title: str = "TaxMate agent replay") -> Path:
    """Write a standalone three.js 3D replay of one episode."""
    template = (Path(__file__).parent / "threejs_template.html").read_text(encoding="utf-8")
    payload = json.dumps(history, default=float)
    html = template.replace("__TITLE__", title).replace("__DATA__", payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
