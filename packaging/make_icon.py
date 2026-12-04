"""Draw the application icon (a stylised heart with crosshair) into packaging/resources/app.ico."""

from pathlib import Path

from PIL import Image, ImageDraw


def draw(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size / 256
    d.rounded_rectangle([8 * s, 8 * s, 248 * s, 248 * s], radius=48 * s, fill=(24, 30, 40, 255))
    d.ellipse([52 * s, 62 * s, 132 * s, 142 * s], fill=(214, 64, 64, 255))
    d.ellipse([124 * s, 62 * s, 204 * s, 142 * s], fill=(214, 64, 64, 255))
    d.polygon([(56 * s, 118 * s), (200 * s, 118 * s), (128 * s, 212 * s)], fill=(214, 64, 64, 255))
    w = max(1, int(6 * s))
    d.line([(128 * s, 28 * s), (128 * s, 228 * s)], fill=(255, 215, 0, 255), width=w)
    d.line([(28 * s, 128 * s), (228 * s, 128 * s)], fill=(80, 200, 120, 255), width=w)
    d.ellipse([118 * s, 118 * s, 138 * s, 138 * s], fill=(255, 255, 255, 255))
    return img


if __name__ == "__main__":
    out = Path(__file__).parent / "resources" / "app.ico"
    out.parent.mkdir(exist_ok=True)
    draw(256).save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(out)
