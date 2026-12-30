"""离线审计 pic/ 下的图片，复用 API 解码和判定逻辑。"""

from pathlib import Path

from app.images import decode_image
from app.models import ModelBundle

PIC_DIR = Path(__file__).parent / "pic"


def main():
    images = sorted(
        p for p in PIC_DIR.glob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not images:
        print(f"没有在 {PIC_DIR} 找到图片")
        return

    bundle = ModelBundle.load()
    for path in images:
        result = bundle.audit(decode_image(path.read_bytes()))
        print(
            f"{path.name} | Falconsai={result.falconsai_nsfw:.3f} "
            f"Marqo={result.marqo_nsfw:.3f} NudeNet={result.nudenet_top_score:.3f} "
            f"Luke(porn+hentai)={result.luke_nsfw_score:.3f} "
            f"| {result.verdict} | {result.reason}"
        )


if __name__ == "__main__":
    main()
