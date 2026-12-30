"""Generate a minimalist, watermark-free 1600x480 title banner matching the EdgeIngredientAI style.

Pure deep obsidian canvas (#060910) with rounded corners, a glowing faceted
emerald geometric crystal/prism emblem on the left (evoking precision JSON trimming),
and a crisp bold white wordmark on the right. Rendered at 2x supersampling for
razor-sharp edges and typography.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Final dimensions & 2x supersampling
FW, FH = 1600, 480
S = 2
W, H = FW * S, FH * S
FONT_DIR = Path(r"C:\Windows\Fonts")


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in candidates:
        p = FONT_DIR / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def draw_emerald_prism_emblem(canvas: Image.Image, cx: float, cy: float, half_h: float, half_w: float) -> None:
    """Draw a glowing, precision-cut faceted emerald geometric diamond prism (zero stem)."""
    top = (cx, cy - half_h)
    bot = (cx, cy + half_h)
    mid_top_y = cy - half_h * 0.28
    mid_bot_y = cy + half_h * 0.28

    ul = (cx - half_w * 0.88, mid_top_y)
    ur = (cx + half_w * 0.88, mid_top_y)
    ll = (cx - half_w * 0.88, mid_bot_y)
    lr = (cx + half_w * 0.88, mid_bot_y)
    c_mid = (cx, cy)

    # Clean symmetrical hexagonal-crystal silhouette (crisp precision prism)
    silhouette = [top, ur, lr, bot, ll, ul]

    # 1. Wide ambient emerald halo
    glow_wide = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gw = ImageDraw.Draw(glow_wide)
    gw.polygon(silhouette, fill=(16, 185, 129, 120))
    glow_wide = glow_wide.filter(ImageFilter.GaussianBlur(radius=62 * S))
    canvas.alpha_composite(glow_wide)

    # 2. Tight luminous rim glow
    glow_tight = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gt = ImageDraw.Draw(glow_tight)
    gt.polygon(silhouette, fill=(52, 211, 153, 155))
    glow_tight = glow_tight.filter(ImageFilter.GaussianBlur(radius=20 * S))
    canvas.alpha_composite(glow_tight)

    # 3. Crisp shaded polygonal facets (light from upper-left!)
    facets_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(facets_layer)

    # Upper crown facets
    d.polygon([top, ul, c_mid], fill=(110, 231, 183, 255))  # bright mint-emerald highlight
    d.polygon([top, c_mid, ur], fill=(16, 185, 129, 255))   # vivid emerald
    # Side bevel facets
    d.polygon([ul, ll, c_mid], fill=(52, 211, 153, 255))    # glowing emerald left flank
    d.polygon([ur, c_mid, lr], fill=(5, 150, 105, 255))     # rich deep emerald right flank
    # Lower pavilion facets
    d.polygon([ll, bot, c_mid], fill=(16, 185, 129, 255))   # balanced mid emerald
    d.polygon([lr, c_mid, bot], fill=(6, 95, 70, 255))      # deep shadow facet

    # Subtle crisp specular ridge lines
    edge_hi = (236, 253, 245, 225)
    edge_soft = (167, 243, 208, 130)
    edge_dim = (52, 211, 153, 90)

    # Central vertical spine
    d.line([top, c_mid, bot], fill=edge_hi, width=2 * S + 1)
    # Star-cut diagonal facet lines converging at c_mid
    d.line([ul, c_mid], fill=edge_soft, width=S + 1)
    d.line([ur, c_mid], fill=edge_soft, width=S + 1)
    d.line([ll, c_mid], fill=edge_dim, width=S + 1)
    d.line([lr, c_mid], fill=(6, 78, 59, 130), width=S + 1)

    # Subtle precision horizontal cut line (echoes "trim" slice)
    d.line([(cx - half_w * 0.88, cy), (cx + half_w * 0.88, cy)], fill=(236, 253, 245, 65), width=S)

    # Clean outer luminous perimeter
    d.polygon(silhouette, outline=(167, 243, 208, 130), width=S + 1)

    canvas.alpha_composite(facets_layer)


def main() -> None:
    # Pure deep obsidian canvas matching reference
    bg_color = (6, 9, 16, 255)
    canvas = Image.new("RGBA", (W, H), bg_color)

    # Typography setup (bold clean geometric sans matching reference weight)
    f_wordmark = load_font(["segoeuib.ttf", "calibrib.ttf", "arialbd.ttf"], 114 * S)
    wordmark = "JQTrim-0.6B"

    probe = ImageDraw.Draw(canvas)
    tb = probe.textbbox((0, 0), wordmark, font=f_wordmark)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]

    # Compute optically balanced lockup geometry (icon + gap + wordmark centered!)
    emblem_half_w = 88 * S
    emblem_half_h = 136 * S
    emblem_w = emblem_half_w * 2
    gap = 68 * S
    total_w = emblem_w + gap + tw
    start_x = (W - total_w) / 2.0

    emblem_cx = start_x + emblem_half_w
    emblem_cy = H / 2.0

    draw_emerald_prism_emblem(canvas, emblem_cx, emblem_cy, emblem_half_h, emblem_half_w)

    # Draw crisp white wordmark optically centered vertically
    text_x = start_x + emblem_w + gap - tb[0]
    text_y = H / 2.0 - th / 2.0 - tb[1] - 4 * S
    draw = ImageDraw.Draw(canvas)
    draw.text((text_x, text_y), wordmark, font=f_wordmark, fill=(248, 250, 252, 255))

    # Apply subtle rounded corners matching the reference card silhouette
    final_img = canvas.resize((FW, FH), Image.Resampling.LANCZOS)
    mask = Image.new("L", (FW, FH), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, FW - 1, FH - 1], radius=28, fill=255)
    out = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    out.paste(final_img, (0, 0), mask)

    out_path = Path(__file__).resolve().parent.parent / "assets" / "title_banner.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, "PNG", optimize=True)
    print(f"BANNER_OK {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
