"""音声の保管とページ作り。

  python english/publish.py collect out     新しい音声を保管庫（Release「english-audio」）に足し、古い分を消す
  python english/publish.py site site       保管庫の音声から、Alexa用フィードと連続再生ページを作る
"""
from __future__ import annotations

import datetime as dt, json, shutil, subprocess, sys
from pathlib import Path

TAG = "english-audio"
KEEP = 60                    # 保管する本数（1本 約9分・約4.5MB）
PER_HOUR = 7                 # 1時間に流す本数（約60分）
PER_FEED = 5                 # フラッシュニュースは1フィード5本まで。残りは feed2.json に入れる
BASE = "https://tanaka92.github.io/semi-dashboard/english/"


def gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=check, text=True, capture_output=True)


def collect(src: Path) -> None:
    if gh("release", "view", TAG, check=False).returncode:
        gh("release", "create", TAG, "--title", "ビジネス英語の音声", "--latest=false",
           "--notes", "自動で作った音声の保管場所です。毎日入れ替わります。")
    names = {a["name"] for a in json.loads(gh("release", "view", TAG, "--json", "assets").stdout)["assets"]}
    items = []
    if "library.json" in names:
        gh("release", "download", TAG, "-p", "library.json", "--clobber")
        items = json.loads(Path("library.json").read_text(encoding="utf-8"))
    new = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(src.glob("*.json"))
           if p.with_suffix(".mp3").exists()]
    if not new:
        sys.exit("新しい音声がありません")
    ids = {x["id"] for x in new}
    items = [x for x in items if x["kind"] == "conversation" or x.get("v", 1) >= 2]   # 初版の一人二役の音声は捨てる
    items = ([x for x in items if x["id"] not in ids] + new)[-KEEP:]
    gh("release", "upload", TAG, "--clobber", *[str(src / f"{x['id']}.mp3") for x in new])
    Path("library.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    gh("release", "upload", TAG, "library.json", "--clobber")
    keep = {f"{x['id']}.mp3" for x in items} | {"library.json"}
    for old in names - keep:
        gh("release", "delete-asset", TAG, old, "-y")
    print(f"追加 {len(new)}本、保管 {len(items)}本、合計 {sum(x['sec'] for x in items)/3600:.1f}時間")


def feed(items: list[dict], now: dt.datetime) -> list[dict]:
    """1時間ごとに次の7本へ進む。"""
    hour = int(now.timestamp() // 3600)
    n = min(PER_HOUR, len(items))
    top = now.replace(minute=0, second=0, microsecond=0)
    out = []
    for k in range(n):
        x = items[(hour * n + k) % len(items)]
        out.append({
            "uid": f"english-{hour}-{x['id']}",
            "updateDate": (top - dt.timedelta(seconds=k)).strftime("%Y-%m-%dT%H:%M:%S.0Z"),
            "titleText": f"{x['label']}: {x['segments'][0]['title']}",
            "mainText": "",
            "streamUrl": f"{BASE}alexa/{x['id']}.mp3",
            "redirectionUrl": BASE,
        })
    return out


def ffmpeg_path() -> str:
    if found := shutil.which("ffmpeg"):
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_for_alexa(items: list[dict], out: Path, now: dt.datetime) -> None:
    """Alexaは256kbpsのMP3が必要。容量を抑えるため、フィードに載る分（今と1時間前）だけ変換する。"""
    (out / "alexa").mkdir(exist_ok=True)
    urls = {e["streamUrl"] for h in (0, 1) for e in feed(items, now - dt.timedelta(hours=h))}
    for url in sorted(urls):
        name = url.rsplit("/", 1)[1]
        subprocess.run([ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(out / name),
                        "-ar", "44100", "-ac", "1", "-b:a", "256k", str(out / "alexa" / name)], check=True)


def site(root: Path) -> None:
    out = root / "english"
    out.mkdir(parents=True, exist_ok=True)
    gh("release", "download", TAG, "-D", str(out), "--clobber")
    items = [x for x in json.loads((out / "library.json").read_text(encoding="utf-8"))
             if (out / f"{x['id']}.mp3").exists()]
    if not items:
        sys.exit("音声がありません")
    now = dt.datetime.now(dt.timezone.utc)
    (out / "library.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    encode_for_alexa(items, out, now)
    entries = feed(items, now)
    (out / "feed.json").write_text(json.dumps(entries[:PER_FEED], ensure_ascii=False), encoding="utf-8")
    (out / "feed2.json").write_text(json.dumps(entries[PER_FEED:] or entries[:1], ensure_ascii=False), encoding="utf-8")
    (out / "index.html").write_bytes((Path(__file__).parent / "player.html").read_bytes())
    print(f"英語ページ: {len(items)}本")


if __name__ == "__main__":
    {"collect": collect, "site": site}[sys.argv[1]](Path(sys.argv[2]))
