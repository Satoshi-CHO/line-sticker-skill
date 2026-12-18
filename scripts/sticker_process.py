#!/usr/bin/env python3
"""LINEスタンプ規格加工スクリプト

白背景の元画像（連番画像。PNG/WebP/JPEG）から、LINE Creators Market提出用の
規格サイズ透過PNGを作ります。加工方法は2つあります。

- sticker    : ステッカー加工。前景マスクを穴埋めして輪郭に沿って
               膨張させ、白い縁を作る。縁の内側は元画像のまま
               （白背景含む）、外側だけ透明にする。
               透過抜きで文字の中・髪の間に白が残ったり穴が
               開いたりする場合の対応策。
- transparent: 透過抜き。外周から辿れる白だけを透過にする
               （輪郭で止まる背景除去）。

規格:
- スタンプ: 最大370x320px、偶数寸法、余白約10px、1MB以下
- メイン  : 240x240px
- タブ    : 96x74px

使い方:
    pip install Pillow numpy scipy
    python sticker_process.py --input-dir ./src --output-dir ./out --mode sticker
    python sticker_process.py --input-dir ./src --output-dir ./out --mode transparent

入力フォルダには 01.png〜16.png のような連番画像（白背景推奨）を
置いてください。Muse標準出力のWebP（01.webp 等）やJPEGも受け付け、
出力はPNGに揃えます。main / tab があれば一緒に整形します。
出力フォルダに整形済みPNG一式と提出用ZIP（stamps.zip）を作成します。
"""

import argparse
import io
import os
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage

# LINE規格
STAMP_BOX = (370, 320)
MAIN_BOX = (240, 240)
TAB_BOX = (96, 74)
MARGIN = 10          # 絵の周囲の余白(px、最終サイズ基準)
MAX_BYTES = 1_000_000  # 1枚あたり1MB以下


def foreground_mask(rgb: np.ndarray, threshold: float = 30.0) -> np.ndarray:
    """白からの距離で前景マスクを作る。

    rgb: (H, W, 3) uint8。白(255,255,255)からのユークリッド距離が
    threshold を超える画素を前景とする。
    """
    dist = np.sqrt(((255.0 - rgb.astype(np.float64)) ** 2).sum(axis=2))
    mask = dist > threshold
    # 小さなノイズ（孤立した前景の粒）を除去
    labeled, n = ndimage.label(mask)
    if n > 0:
        sizes = ndimage.sum(mask, labeled, range(1, n + 1))
        small = np.where(sizes < 50)[0] + 1
        if len(small):
            mask[np.isin(labeled, small)] = False
    return mask


def sticker_image(src: Image.Image, border_ratio: float = 30 / 1254) -> Image.Image:
    """ステッカー加工: 穴埋め＋膨張で白縁を作り、外側だけ透明にする。

    border_ratio: 元画像の幅に対する白縁の半径の割合。
                  1254pxの元画像で半径30px（最終370px換算で約9px）が既定。
    """
    rgba = src.convert("RGBA")
    # 既に透過がある場合は白背景に合成してから扱う
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"))

    mask = foreground_mask(rgb)
    # 文字の中・髪の間などの囲まれた白を内側として保持する
    mask = ndimage.binary_fill_holes(mask)

    radius = max(1, round(src.width * border_ratio))
    structure = np.ones((2 * radius + 1, 2 * radius + 1), bool)
    # 円形に近い構造要素にする
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    structure = (xx ** 2 + yy ** 2) <= radius ** 2
    dilated = ndimage.binary_dilation(mask, structure=structure)
    # 膨張で生じた小さな窪みを埋めて縁を滑らかにする
    dilated = ndimage.binary_fill_holes(dilated)

    out = np.ones((src.height, src.width, 4), dtype=np.uint8) * 255
    out[..., :3] = rgb
    out[..., 3] = np.where(dilated, 255, 0).astype(np.uint8)
    # 縁の内側は元画像のまま。膨張部分は白縁になる（rgbが白背景のため）
    return Image.fromarray(out, "RGBA")


def transparent_image(src: Image.Image) -> Image.Image:
    """透過抜き: 外周から辿れる白だけを透過にする。

    輪郭で止まるため、白い衣装など囲まれた白は残る。
    囲まれた白（文字の内側・髪の間）が残って困る場合は
    ステッカー加工（--mode sticker）を検討してください。
    """
    rgba = src.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"))

    mask = foreground_mask(rgb)
    # 背景 = 前景でない領域のうち、外周とつながっているもの
    background = ~mask
    labeled, _ = ndimage.label(background)
    border_labels = set(np.unique(np.concatenate([
        labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]
    ]))) - {0}
    outer = np.isin(labeled, list(border_labels))

    out = np.dstack([rgb, np.where(outer, 0, 255).astype(np.uint8)])
    return Image.fromarray(out, "RGBA")


def fit_to_box(img: Image.Image, box: tuple, margin: int = MARGIN) -> Image.Image:
    """余白を確保しながら box に収め、偶数寸法のキャンバスに中央配置する。"""
    # 透明部分を切り落として絵の範囲を求める
    bbox = img.getchannel("A").getbbox()
    if bbox:
        img = img.crop(bbox)

    avail_w = box[0] - margin * 2
    avail_h = box[1] - margin * 2
    scale = min(avail_w / img.width, avail_h / img.height)
    new_w = max(2, int(round(img.width * scale)))
    new_h = max(2, int(round(img.height * scale)))
    resized = img.resize((new_w, new_h), Image.LANCZOS)

    canvas_w = box[0] if box[0] % 2 == 0 else box[0] - 1
    canvas_h = box[1] if box[1] % 2 == 0 else box[1] - 1
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    canvas.alpha_composite(
        resized, ((canvas_w - new_w) // 2, (canvas_h - new_h) // 2)
    )
    return canvas


def save_checked(img: Image.Image, path: str) -> int:
    """PNG保存し、容量を返す。1MBを超える場合は警告する。"""
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    data = buf.getvalue()
    with open(path, "wb") as f:
        f.write(data)
    if len(data) > MAX_BYTES:
        print(f"  警告: {os.path.basename(path)} が1MBを超えています "
              f"({len(data) / 1024:.0f}KB)。減色等を検討してください。",
              file=sys.stderr)
    return len(data)


def main() -> int:
    parser = argparse.ArgumentParser(description="LINEスタンプ規格加工")
    parser.add_argument("--input-dir", required=True, help="元画像フォルダ")
    parser.add_argument("--output-dir", required=True, help="出力フォルダ")
    parser.add_argument("--mode", choices=["sticker", "transparent"],
                        default="sticker", help="加工方法（既定: sticker）")
    parser.add_argument("--border-ratio", type=float, default=30 / 1254,
                        help="ステッカー白縁の半径（元画像幅に対する割合）")
    parser.add_argument("--no-zip", action="store_true",
                        help="提出用ZIPを作成しない")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    process = (lambda im: sticker_image(im, args.border_ratio)
               if args.mode == "sticker" else transparent_image)

    exts = (".png", ".webp", ".jpg", ".jpeg")
    names = sorted(f for f in os.listdir(args.input_dir)
                   if f.lower().endswith(exts))
    if not names:
        print(f"入力フォルダに画像（PNG/WebP/JPEG）がありません: {args.input_dir}",
              file=sys.stderr)
        return 1

    outputs = []
    for name in names:
        stem = os.path.splitext(name)[0].lower()
        if stem == "main":
            box = MAIN_BOX
        elif stem == "tab":
            box = TAB_BOX
        elif stem.isdigit():
            box = STAMP_BOX
        else:
            print(f"  スキップ（連番/main/tab以外）: {name}")
            continue
        src = Image.open(os.path.join(args.input_dir, name))
        result = fit_to_box(process(src), box)
        out_name = stem + ".png"
        out_path = os.path.join(args.output_dir, out_name)
        size = save_checked(result, out_path)
        outputs.append(out_name)
        print(f"  {name} -> {out_name}: {result.width}x{result.height} "
              f"{size / 1024:.0f}KB")

    if not outputs:
        print("処理対象の画像がありませんでした。", file=sys.stderr)
        return 1

    if not args.no_zip:
        zip_path = os.path.join(args.output_dir, "stamps.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in outputs:
                zf.write(os.path.join(args.output_dir, name), name)
        total = os.path.getsize(zip_path)
        print(f"ZIP: {zip_path}（{len(outputs)}ファイル、"
              f"{total / 1024 / 1024:.1f}MB）")
        if total > 60 * 1024 * 1024:
            print("  警告: ZIPが60MBを超えています。", file=sys.stderr)

    print("完了。暗背景・明背景の一覧で全枚を目視確認してください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
