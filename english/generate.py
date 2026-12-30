"""ビジネス英語の英文を作り、音声（MP3）にする。

  python english/generate.py --batch 12 --job 0 --count 2 --out out

英文は GitHub Actions の中で動かす無料のAI（Ollama）、音声は Kokoro が作る。
1本は約9分。会話・アナウンス・講義などの短い英文を、時間いっぱいまでつなげる。
"""
from __future__ import annotations

import argparse, json, os, random, re, subprocess, urllib.error, urllib.request
from pathlib import Path

import numpy as np

MODEL = os.environ.get("ENGLISH_MODEL", "gemma3:4b")
SPEED = 0.95                 # 読み上げの速さ（1.0 が標準。遅くするなら 0.85 など）
TARGET_SEC = 8.3 * 60        # ここまで来たら1本を終える
MAX_SEC = 9.8 * 60           # フラッシュニュースの上限は10分
SR = 24000

WOMEN = ["af_heart", "af_bella", "bf_emma"]     # a=アメリカ英語, b=イギリス英語
MEN = ["am_michael", "am_fenrir", "bm_george"]

INDUSTRIES = [
    "a hotel chain", "an electronics manufacturer", "a logistics company", "a law office",
    "an architecture firm", "a regional bank", "a grocery chain", "a publishing company",
    "a medical equipment supplier", "a software company", "a furniture maker", "an airline",
    "a catering business", "a real estate agency", "a car rental company", "a museum",
    "an advertising agency", "a clothing retailer", "a construction company", "a training provider",
    "an insurance company", "a food packaging plant", "a conference center", "a travel agency",
    "an accounting firm", "a solar panel installer", "a city transportation office", "a printing company",
]
TALK_TOPICS = [
    "a delayed shipment", "a change to the meeting schedule", "an office relocation", "a job interview",
    "a budget that has to be cut", "a product launch", "a billing error on an invoice", "a broken copier",
    "negotiating a supplier contract", "planning a trade show booth", "a new expense report system",
    "training for new employees", "a customer complaint", "a business trip itinerary", "a retirement party",
    "a building inspection", "quarterly sales results", "hiring temporary staff", "a website redesign",
    "a warranty and refund request", "ordering office supplies", "a safety procedure update",
    "survey results from customers", "a promotion and transfer to another branch", "a venue reservation",
    "renewing a lease", "a software upgrade over the weekend", "a proposal that is due soon",
]
MONOLOGUES = [
    "a voicemail message", "an announcement to staff at a meeting", "a public announcement on site",
    "a radio advertisement", "a local business news report", "a recorded telephone message",
    "an introduction of a guest speaker", "the opening of a workshop", "instructions given on a facility tour",
]
LECTURES = [
    "supply and demand", "economies of scale", "opportunity cost", "how inflation affects households",
    "why companies hold inventory", "just-in-time production", "brand loyalty", "price discrimination",
    "fixed and variable costs", "how central banks use interest rates", "comparative advantage in trade",
    "sunk costs and decision making", "how teams make decisions", "customer segmentation",
    "the product life cycle", "franchising as a business model", "externalities", "employee motivation",
    "barriers to entry", "how exchange rates affect exporters", "outsourcing", "network effects",
    "quality control in manufacturing", "the role of trade unions in wage bargaining", "public goods",
    "cash flow versus profit", "risk and diversification", "bottlenecks in a production process",
]
# 1本の種類（順番に使う）
KINDS = ["conversation", "talk", "conversation", "lecture"]
LABEL = {"conversation": "Business Conversations", "talk": "Business Talks and Announcements",
         "lecture": "Business and Economics Lectures"}

RULES = (
    "Write natural, grammatically correct business English at the level of the TOEIC Listening test "
    "(CEFR B1 to B2). Use complete, fairly short sentences of about twelve to eighteen words and common business "
    "vocabulary, not showy words. Do not mention a year. Spell out numbers, times, "
    "dates and prices in words. Use invented people and invented company names only. Text will be read aloud, "
    "so use no symbols, lists, stage directions, emojis or headings, and never leave a blank or a placeholder. "
)
FORMAT = (
    " Use exactly this format and output nothing else. First line: 'Title: ' and the title. "
    "Then one line per turn, starting with 'W: ' when the woman speaks or 'M: ' when the man speaks."
)


FORMAT_SOLO = (
    " It is one continuous speech by one person: nobody else speaks, replies or asks a question. "
    "Use exactly this format and output nothing else. First line: 'Title: ' and the title. "
    "Then only the words of the speech, with each part on its own line and no speaker labels."
)
WOMEN_NAMES = ["Maria", "Keiko", "Priya", "Helen", "Fatima", "Olivia", "Mei", "Carla", "Ingrid", "Naomi", "Grace", "Lucia"]
MEN_NAMES = ["Kenji", "Omar", "Peter", "Rajesh", "Lucas", "Henry", "Wei", "Marco", "Samuel", "Anton", "Victor", "Paul"]
SURNAMES = ["Tanaka", "Lopez", "Novak", "Mehta", "Fischer", "Okafor", "Chen", "Rossi", "Murphy", "Larsen", "Grant",
            "Silva", "Park", "Dubois", "Hughes", "Santos", "Ito", "Walsh", "Keller", "Brennan"]


def make_prompt_body(kind: str, rng: random.Random) -> str:
    ind, topic = rng.choice(INDUSTRIES), rng.choice(TALK_TOPICS)
    if kind == "conversation":
        return RULES + (
            f"Write a workplace conversation of ten to twelve lines between a woman and a man at {ind} about {topic}. "
            "Each line is one to three sentences. Include one small problem, a specific detail such as a time or an "
            "amount, and a clear next step. The speakers alternate. Give a short title.")
    if kind == "talk":
        return RULES + (
            f"Write {rng.choice(MONOLOGUES)} connected with {ind} and {topic}. "
            "Write about one hundred and seventy words, split into five to seven lines. Give a short title.")
    return RULES + (
        f"Write part of an introductory university lecture on {rng.choice(LECTURES)}. The professor is speaking to the class. "
        "Explain the idea clearly, give one everyday example from an invented business, and end with a one-sentence "
        "summary. State only well-established textbook ideas; give no statistics, studies or real names. "
        "Write about three hundred words, split into eight to ten lines. Give a short title.")


def make_prompt(kind: str, rng: random.Random) -> str:
    w, m = rng.choice(WOMEN_NAMES), rng.choice(MEN_NAMES)
    f, g = rng.sample(SURNAMES, 2)
    firm = f"{rng.choice(SURNAMES)} {rng.choice(['and Partners', 'Group', 'Services', 'Supply', 'Associates', 'Works'])}"
    if kind == "conversation":
        return make_prompt_body(kind, rng) + f" The woman is {w} {f}, the man is {m} {g}, and the company is {firm}." + FORMAT
    return make_prompt_body(kind, rng) + (
        f" If a company name is needed, use {firm}. If a person is named, use {rng.choice([w, m])} {f}." + FORMAT_SOLO)


def ask(prompt: str, seed: int) -> dict:
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                       "options": {"seed": seed, "temperature": 0.8, "num_predict": 1000}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            res = json.load(r)
    except urllib.error.HTTPError as e:
        raise ValueError(f"{e.code} {e.read()[:300]!r}") from e
    if res.get("done_reason") == "length":
        raise ValueError("長すぎて途中で切れた")
    return parse(res["response"])


def parse(text: str) -> dict:
    title, lines = "", []
    for raw in text.replace("*", "").splitlines():
        t = raw.strip()
        if not t or t.startswith("```"):
            continue
        if m := re.match(r"title\s*:\s*(.+)", t, re.I):
            title = m[1].strip(" \"'")
        elif m := re.match(r"(w|m|woman|man)\s*:\s*(.+)", t, re.I):
            lines.append({"speaker": "woman" if m[1].lower().startswith("w") else "man", "text": m[2]})
        elif title:
            lines.append({"speaker": lines[-1]["speaker"] if lines else "", "text": t})
    if not title or not lines:
        raise ValueError("形式が違う: " + repr(text[:120]))
    return {"title": title, "lines": lines}


def clean(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"^\s*(woman|man|professor|speaker)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"\([^)]*\)|\*+", "", t)
    t = re.sub(r"(?<=[a-z]) th\b", "th", t)          # 「fifteen th」のような切れ方を直す
    return re.sub(r"\s+", " ", t).strip().strip('"').strip()


def valid(seg: dict, kind: str) -> bool:
    text = " ".join(x["text"] for x in seg["lines"])
    n = len(text.split())
    if not 90 <= n <= 520 or re.search(r"[\[\]{}<>#_]|[^\x00-\x7f–—…éèñ£€]", text):
        return False
    if kind == "conversation" and len({x["speaker"] for x in seg["lines"]}) < 2:
        return False
    lines = [x["text"].lower() for x in seg["lines"]]
    return len(set(lines)) == len(lines)      # 同じ文の繰り返しは捨てる


def segment(kind: str, rng: random.Random) -> dict:
    for _ in range(8):
        try:
            seg = ask(make_prompt(kind, rng), rng.randrange(2**31))
            seg = {"title": clean(seg["title"]),
                   "lines": [{"speaker": x["speaker"], "text": clean(x["text"])} for x in seg["lines"] if clean(x["text"])]}
            if kind != "conversation":
                if {x["speaker"] for x in seg["lines"]} != {""}:
                    raise ValueError("一人の話に相手役が入った")
                who = rng.choice(["woman", "man"])
                for x in seg["lines"]:
                    x["speaker"] = who
            elif "" in {x["speaker"] for x in seg["lines"]}:
                raise ValueError("話者のない行がある")
            if valid(seg, kind):
                return seg
            print("作り直し: 条件に合わない英文:", json.dumps(seg, ensure_ascii=False)[:1500], flush=True)
        except (ValueError, KeyError, OSError) as e:
            print("作り直し:", type(e).__name__, e, flush=True)
    raise RuntimeError("英文を作れませんでした")


def speak(tts, seg: dict, rng: random.Random) -> np.ndarray:
    voice = {"woman": rng.choice(WOMEN), "man": rng.choice(MEN)}
    gap = np.zeros(int(SR * 0.45), dtype=np.float32)
    out = []
    for x in seg["lines"]:
        v = voice[x["speaker"]]
        wav, sr = tts.create(x["text"], voice=v, speed=SPEED, lang="en-gb" if v[0] == "b" else "en-us")
        assert sr == SR
        out += [wav.astype(np.float32), gap]
    return np.concatenate(out + [np.zeros(int(SR * 1.6), dtype=np.float32)])


def save_mp3(wav: np.ndarray, path: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-af", "loudnorm=I=-14:TP=-2:LRA=11", "-ar", "44100", "-ac", "1", "-b:a", "64k", str(path)],
                   input=wav.astype("<f4").tobytes(), check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--job", type=int, default=0)
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    from kokoro_onnx import Kokoro
    d = Path(os.environ.get("KOKORO_DIR", "."))
    tts = Kokoro(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.count):
        no = a.job * a.count + i
        rng = random.Random(f"{a.batch}-{no}")
        kind = KINDS[no % len(KINDS)]
        segs, wavs, total = [], [], 0.0
        while total < TARGET_SEC:
            seg = segment(kind, rng)
            wav = speak(tts, seg, rng)
            sec = len(wav) / SR
            if total + sec > MAX_SEC:
                break
            segs.append(seg); wavs.append(wav); total += sec
            print(f"{no}: {total/60:.1f}分 {seg['title']}", flush=True)
        name = f"{a.batch:05d}-{no:02d}"
        save_mp3(np.concatenate(wavs), out / f"{name}.mp3")
        (out / f"{name}.json").write_text(json.dumps(
            {"id": name, "v": 2, "kind": kind, "label": LABEL[kind], "sec": round(total), "segments": segs},
            ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
