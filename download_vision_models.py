"""Download optional local content-recognition weights into assets/vision."""
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "assets" / "vision"
RELEASE = (
    "https://github.com/348927842/Digital-Fragment-Reconstruction/"
    "releases/download/vision-models-v1"
)
FILES = {
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
}


def digest(path):
    checksum = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def download(name, expected):
    path = DEST / name
    if path.is_file() and digest(path) == expected:
        print(f"[skip] {name} (already present)")
        return
    url = f"{RELEASE}/{name}"
    temporary = path.with_name(path.name + ".part")
    print(f"[download] {name}")
    request = Request(url, headers={"User-Agent": "Digital-Fragment-Reconstruction"})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB", end="")
            if total:
                print()
    except (HTTPError, URLError, TimeoutError) as error:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"无法下载 {name}：{error}") from error
    actual = digest(temporary)
    if actual != expected:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"{name} 校验失败：期望 {expected}，实际 {actual}")
    temporary.replace(path)
    print(f"[ok] {name}")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        download(name, expected)
    print("内容识别模型已就绪：assets/vision/")


if __name__ == "__main__":
    main()
