"""Generate small, clearly synthetic YOLO datasets for pipeline demos only."""
import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for path in ("C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def background(rng, size):
    color = tuple(rng.randint(150, 235) for _ in range(3))
    im = Image.new("RGB", (size, size), color)
    d = ImageDraw.Draw(im)
    for _ in range(70):
        x, y = rng.randrange(size), rng.randrange(size)
        c = tuple(max(0, min(255, v + rng.randint(-30, 30))) for v in color)
        d.ellipse((x, y, x + 2, y + 2), fill=c)
    return im


def hand_icon(draw, box, kind, fill):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if kind == "rock":
        draw.rounded_rectangle((x1 + .19*w, y1 + .28*h, x2 - .16*w, y2 - .08*h), radius=int(w*.17), fill=fill)
        for i in range(4):
            x = x1 + (.22 + i*.15)*w
            draw.rounded_rectangle((x, y1 + .15*h, x + .13*w, y1 + .52*h), radius=int(w*.06), fill=fill)
        draw.ellipse((x1 + .04*w, y1 + .48*h, x1 + .34*w, y1 + .68*h), fill=fill)
    elif kind == "paper":
        draw.rounded_rectangle((x1 + .2*w, y1 + .34*h, x2 - .15*w, y2 - .08*h), radius=int(w*.1), fill=fill)
        for i in range(4):
            x = x1 + (.19 + i*.16)*w
            draw.rounded_rectangle((x, y1 + .06*h, x + .14*w, y1 + .5*h), radius=int(w*.05), fill=fill)
        draw.polygon([(x1+.2*w,y1+.48*h),(x1+.02*w,y1+.37*h),(x1+.15*w,y1+.56*h)], fill=fill)
    else:
        draw.rounded_rectangle((x1 + .23*w, y1 + .42*h, x2 - .14*w, y2 - .08*h), radius=int(w*.1), fill=fill)
        for x in (x1+.24*w, x1+.55*w):
            draw.rounded_rectangle((x, y1 + .04*h, x + .16*w, y1 + .52*h), radius=int(w*.06), fill=fill)
        draw.polygon([(x1+.25*w,y1+.5*h),(x1+.05*w,y1+.38*h),(x1+.16*w,y1+.58*h)], fill=fill)


def make_rps(rng, size, label):
    im = background(rng, size)
    d = ImageDraw.Draw(im)
    w, h = rng.randint(size//3, size//2), rng.randint(size//2, int(size*.72))
    x1, y1 = rng.randint(10, size-w-10), rng.randint(8, size-h-8)
    hand_icon(d, (x1, y1, x1+w, y1+h), label, rng.choice([(30, 45, 75), (65, 85, 125), (110, 70, 50), (50, 105, 80)]))
    return im, (x1, y1, x1+w, y1+h)


def make_card(rng, size, label):
    im = background(rng, size)
    d = ImageDraw.Draw(im)
    w, h = rng.randint(size//3, size//2), rng.randint(size//2, int(size*.72))
    x1, y1 = rng.randint(10, size-w-10), rng.randint(8, size-h-8)
    card = Image.new("RGB", (w, h), "white")
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle((0, 0, w-1, h-1), radius=max(5, w//12), outline=(35, 35, 35), width=2)
    suit = label[-1]
    symbol = {"H":"♥", "D":"♦", "C":"♣", "S":"♠"}[suit]
    color = (190, 25, 35) if suit in "HD" else (25, 30, 35)
    cd.text((w*.08, h*.04), label[:-1] + symbol, fill=color, font=font(max(14, w//4)))
    cd.text((w*.24, h*.30), symbol, fill=color, font=font(max(28, w//2)))
    card = card.rotate(rng.randint(-22, 22), expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(230,230,230))
    im.paste(card, (x1, y1))
    return im, (x1, y1, min(size, x1+card.width), min(size, y1+card.height))


def write_dataset(root, name, classes, count, maker, seed):
    rng = random.Random(seed)
    for split, n in (("train", count), ("valid", max(1, count//4))):
        for part in ("images", "labels"):
            (root/name/split/part).mkdir(parents=True, exist_ok=True)
        for ci, cls in enumerate(classes):
            for j in range(n):
                im, (x1,y1,x2,y2) = maker(rng, 512, cls)
                stem = f"{ci:02d}_{j:04d}"
                im.save(root/name/split/"images"/f"{stem}.jpg", quality=92)
                cx, cy = (x1+x2)/1024, (y1+y2)/1024
                bw, bh = (x2-x1)/512, (y2-y1)/512
                (root/name/split/"labels"/f"{stem}.txt").write_text(f"{ci} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
    # Ultralytics resolves relative dataset paths against its global datasets_dir,
    # so use an absolute root to make this work regardless of the current directory.
    yaml = "\n".join((f"path: {(root/name).resolve().as_posix()}", "train: train/images", "val: valid/images", "names:", *[f"  {i}: {c}" for i,c in enumerate(classes)])) + "\n"
    (root/name/"data.yaml").write_text(yaml, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="demo_dataset")
    p.add_argument("--per-class", type=int, default=60, help="Training images per class; valid gets one quarter")
    args = p.parse_args()
    root = Path(args.out).resolve()
    rps = ["rock", "paper", "scissors"]
    ranks = ["A", *map(str, range(2, 11)), "J", "Q", "K"]
    cards = [r+s for s in "HDSC" for r in ranks]
    write_dataset(root, "rock-paper-scissors", rps, args.per_class, make_rps, 11)
    write_dataset(root, "playing-cards", cards, args.per_class, make_card, 29)
    print(f"Demo sintetis dibuat: {root}")
    print("Peringatan: hanya untuk demo pipeline, bukan dataset evaluasi tugas atau data foto realistis.")


if __name__ == "__main__":
    main()
