from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
import os

from flask import Flask, Response, jsonify, request
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests

app = Flask(__name__)


@dataclass(frozen=True)
class Config:
    info_api_url: str = os.getenv(
        "INFO_API_URL",
        "https://minister-all-rounder.vercel.app/info",
    ).strip()
    info_api_key: str = os.getenv("INFO_API_KEY", "MNSTR").strip()
    icon_api_url: str = os.getenv(
        "ICON_API_URL",
        "https://star-icon-png.lovable.app/png?icon_id={}",
    ).strip()
    background_filename: str = os.getenv("BACKGROUND_FILENAME", "shappno.png").strip()
    request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "12"))
    max_workers: int = int(os.getenv("ICON_WORKERS", "6"))
    tile_size: int = 154


CFG = Config()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

HEX_RATIOS: tuple[tuple[float, float], ...] = (
    (0.50, 0.015),
    (0.98, 0.25),
    (0.98, 0.75),
    (0.50, 0.98),
    (0.02, 0.75),
    (0.02, 0.25),
)


def _hex_points(size: int) -> list[tuple[float, float]]:
    return [(size * rx, size * ry) for rx, ry in HEX_RATIOS]


def fetch_player_info(uid: str) -> dict | None:
    try:
        resp = requests.get(
            CFG.info_api_url,
            params={"uid": uid, "api_key": CFG.info_api_key},
            timeout=CFG.request_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("basicInfo"), dict):
            return data
    except (requests.RequestException, ValueError):
        pass
    return None


def fetch_icon(item_id: object) -> Image.Image | None:
    if not item_id:
        return None
    try:
        resp = requests.get(
            CFG.icon_api_url.format(item_id),
            timeout=CFG.request_timeout,
        )
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGBA")
    except (requests.RequestException, OSError, ValueError):
        return None


def load_font(size: int, bold: bool = False):
    font_files = (
        [
            os.path.join(BASE_DIR, "font-bold.ttf"),
            os.path.join(BASE_DIR, "font.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            os.path.join(BASE_DIR, "font.ttf"),
            os.path.join(BASE_DIR, "font-bold.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
    )

    for path in font_files:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def fit_icon(img: Image.Image, target_size: int) -> Image.Image:
    fitted = img.copy()
    fitted.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)

    out = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    out.alpha_composite(
        fitted,
        ((target_size - fitted.width) // 2, (target_size - fitted.height) // 2),
    )
    return out


def make_empty_slot(size: int) -> Image.Image:
    slot = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pts = _hex_points(size)

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)

    panel = Image.new("RGBA", (size, size), (14, 9, 36, 115))
    panel.putalpha(mask)
    slot.alpha_composite(panel)

    ImageDraw.Draw(slot).line(
        pts + [pts[0]],
        fill=(145, 75, 225, 95),
        width=2,
        joint="curve",
    )
    return slot


def make_hex_tile(img: Image.Image, size: int) -> Image.Image:
    pad = 16
    icon = fit_icon(img, size - pad * 2)
    pts = _hex_points(size)

    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).polygon(pts, fill=(0, 0, 0, 150))
    tile.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(8)), (0, 4))

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    panel = Image.new("RGBA", (size, size), (15, 9, 38, 235))
    panel.putalpha(mask)
    tile.alpha_composite(panel)

    tile.alpha_composite(
        icon,
        ((size - icon.width) // 2, (size - icon.height) // 2),
    )

    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(glow).line(
        pts + [pts[0]],
        fill=(182, 92, 255, 255),
        width=5,
        joint="curve",
    )
    tile.alpha_composite(glow.filter(ImageFilter.GaussianBlur(7)))
    tile.alpha_composite(glow)

    return tile


def add_ambient_lighting(canvas: Image.Image) -> None:
    width, height = canvas.size
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse(
        (width * 0.25, height * 0.08, width * 0.75, height * 0.84),
        fill=(104, 34, 205, 42),
    )
    canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(115)))


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    y: int,
    font,
    fill: tuple[int, int, int, int],
    canvas_width: int,
    stroke_width: int = 1,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (canvas_width - text_w) // 2

    draw.text(
        (x, y),
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=(6, 4, 18, 230),
    )
    return text_h


def build_outfit_canvas(bg_path: str, uid: str, data: dict) -> Image.Image:
    basic = data.get("basicInfo") or {}
    profile = data.get("profileInfo") or {}
    pet = data.get("petInfo") or {}

    equipped_profile = profile.get("equipped_items") or {}
    equipped_basic = basic.get("equipped_items") or {}

    clothes = profile.get("clothes") or equipped_profile.get("clothes", [])
    weapon_skins = basic.get("weaponSkinShows") or equipped_basic.get("weapon_skins", [])
    pet_skin_id = pet.get("skinId")

    with Image.open(bg_path) as bg_raw:
        canvas = bg_raw.convert("RGBA")

    width, height = canvas.size
    add_ambient_lighting(canvas)

    item_ids = (
        list(clothes[:6])
        + list(weapon_skins[:3])
        + ([pet_skin_id] if pet_skin_id else [])
    )
    item_ids = (item_ids + [None] * 10)[:10]

    if item_ids[0] and item_ids[4]:
        item_ids[0], item_ids[4] = item_ids[4], item_ids[0]

    tile_size = CFG.tile_size
    y_positions = [70, 260, 450, 640, 830]
    left_x = 54
    right_x = width - left_x - tile_size
    positions = [(left_x, y) for y in y_positions] + [(right_x, y) for y in y_positions]

    with ThreadPoolExecutor(max_workers=CFG.max_workers) as executor:
        icons = list(executor.map(fetch_icon, item_ids))

    for icon_img, (x, y) in zip(icons, positions):
        tile = make_hex_tile(icon_img, tile_size) if icon_img else make_empty_slot(tile_size)
        canvas.alpha_composite(tile, (x, y))

    draw = ImageDraw.Draw(canvas)

    nickname = str(basic.get("nickname") or uid).strip()
    font_size = 32
    name_font = load_font(font_size, bold=True)
    while (
        draw.textbbox((0, 0), nickname, font=name_font, stroke_width=1)[2] > width - 100
        and font_size > 16
    ):
        font_size -= 2
        name_font = load_font(font_size, bold=True)

    name_y = min(height - 116, 1020)
    used_h = draw_centered_text(
        draw,
        nickname,
        name_y,
        name_font,
        (255, 226, 148, 255),
        width,
        stroke_width=1,
    )

    level = basic.get("level")
    meta_parts = [f"UID: {uid}"]
    if level is not None:
        meta_parts.append(f"LVL: {level}")
    meta_text = "  •  ".join(meta_parts)

    meta_font = load_font(18, bold=False)
    meta_h = draw_centered_text(
        draw,
        meta_text,
        name_y + used_h + 8,
        meta_font,
        (215, 200, 255, 225),
        width,
        stroke_width=1,
    )

    brand_font = load_font(15, bold=True)
    draw_centered_text(
        draw,
        "SHOFICODEX",
        name_y + used_h + meta_h + 16,
        brand_font,
        (195, 130, 255, 210),
        width,
        stroke_width=1,
    )

    return canvas


@app.get("/")
def home():
    return jsonify({
        "status": "alive",
        "service": "shofi-codex Outfit Image API",
        "endpoints": [
            "/shofi-codex-outfit?uid=<PLAYER_UID>",
            "/shappno-outfit?uid=<PLAYER_UID>",
        ],
    })


@app.get("/shofi-codex-outfit")
@app.get("/shappno-outfit")
def outfit_image():
    uid = (request.args.get("uid") or "").strip()
    if not uid:
        return jsonify({"error": "Missing uid"}), 400

    data = fetch_player_info(uid)
    if not data:
        return jsonify({"error": "Player info unavailable from Info API"}), 502

    bg_path = os.path.join(BASE_DIR, CFG.background_filename)
    if not os.path.exists(bg_path):
        return jsonify({"error": f"Background image '{CFG.background_filename}' not found"}), 500

    try:
        canvas = build_outfit_canvas(bg_path, uid, data)
        buf = BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=60"},
        )
    except Exception:
        app.logger.exception("Outfit image generation failed")
        return jsonify({"error": "Image generation failed"}), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5089)),
        debug=False,
           )
