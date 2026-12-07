"""Pure exam rules (no database, no ML): adaptive level, follow-ups, scores and report. Scores are 0-100."""
import math
from collections import Counter, defaultdict
from typing import List, Optional

LEVELS = ("easy", "medium", "hard")
LEVEL_AR = {"easy": "السهلة", "medium": "المتوسطة", "hard": "الصعبة"}
COMMITTEE = {"easy": "الممتحن الداخلي", "medium": "المشرف", "hard": "الممتحن الخارجي"}
LEVEL_IMPORTANCE = {"easy": 1.0, "medium": 1.5, "hard": 2.0}
LEVEL_WEIGHTS = {  # accuracy, relevance, completeness
    "easy": (0.60, 0.20, 0.20), "medium": (0.40, 0.25, 0.35), "hard": (0.30, 0.30, 0.40),
}
DIM_AR = {"accuracy": "الدقة", "relevance": "الارتباط بالسؤال", "completeness": "الاكتمال"}
STRONG, WEAK = 75.0, 50.0


def combine(level: str, accuracy: float, relevance: float, completeness: float) -> float:
    a, r, c = LEVEL_WEIGHTS.get(level, LEVEL_WEIGHTS["medium"])
    score = a * accuracy + r * relevance + c * completeness
    if accuracy < 30:                 # a wrong answer cannot score high on relevance/length alone
        score = min(score, 40.0)
    return round(score, 1)


def pool_per_level(n: int) -> int:
    return math.ceil(n / 2) + 1


def next_level(level: str, score: float) -> str:
    i = LEVELS.index(level)
    if score >= 75:
        i = min(i + 1, 2)
    elif score <= 40:
        i = max(i - 1, 0)
    return LEVELS[i]


def pick_question(pool: list, level: str):
    """pool: objects with .difficulty. Returns the closest level to the wanted one."""
    if not pool:
        return None
    want = LEVELS.index(level)
    return min(pool, key=lambda q: (abs(LEVELS.index(q.difficulty) - want), LEVELS.index(q.difficulty)))


def needs_followup(accuracy: float, completeness: float, missing_terms: list) -> bool:
    return completeness < WEAK and accuracy >= 45 and bool(missing_terms)


def followup_text(missing_terms: List[str], arabic: bool = False) -> str:
    if arabic:
        return "غطّيت جزءًا من الإجابة. هل يمكنك التوسع أكثر في: " + "، ".join(missing_terms[:3]) + "؟"
    return "You covered part of it. Can you elaborate more on: " + ", ".join(missing_terms[:3]) + "?"


def overall_score(main_items: List[dict], planned: int) -> float:
    """Weighted by level. Questions not answered count as zero, so quitting early cannot give a high score."""
    total = sum(LEVEL_IMPORTANCE[i["difficulty"]] * i["overall"] for i in main_items)
    weight = sum(LEVEL_IMPORTANCE[i["difficulty"]] for i in main_items)
    weight += max(0, planned - len(main_items)) * LEVEL_IMPORTANCE["medium"]
    return round(total / weight, 1) if weight else 0.0


def _mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 1) if values else 0.0


def build_report(items: List[dict]) -> dict:
    """items: answered MAIN questions."""
    dims = {d: _mean(i[d] for i in items) for d in DIM_AR}
    by_level = {l: _mean(i["overall"] for i in items if i["difficulty"] == l)
                for l in LEVELS if any(i["difficulty"] == l for i in items)}
    sections = defaultdict(list)
    for i in items:
        if i.get("section"):
            sections[i["section"]].append(i["overall"])
    by_section = {k: _mean(v) for k, v in sections.items()}

    labelled = ([(DIM_AR[k], v) for k, v in dims.items()]
                + [(f"الأسئلة {LEVEL_AR[k]}", v) for k, v in by_level.items()]
                + [(f"قسم «{k}»", v) for k, v in by_section.items()])
    strengths = [f"{name} ({v:.0f}%)" for name, v in labelled if v >= STRONG]
    weaknesses = [f"{name} ({v:.0f}%)" for name, v in labelled if v < WEAK]

    tips = []
    if dims["completeness"] < WEAK:
        tips.append("إجاباتك ناقصة: جرّب قالب (تعريف ← السبب ← مثال أو نتيجة).")
    if dims["relevance"] < WEAK:
        tips.append("ابدأ بالرد المباشر على السؤال في أول جملة، وبعدين اشرح.")
    if dims["accuracy"] < WEAK:
        tips.append("راجع محتوى مشروعك، في معلومات في إجاباتك مش متطابقة مع الملف.")
    if by_level.get("hard", 100) < WEAK:
        tips.append("اتدرّب على أسئلة التبرير والمقارنة (ليه اخترت كده؟ إيه البدائل؟).")
    terms = Counter(t for i in items for t in i.get("missing_terms", []))
    if terms:
        tips.append("مصطلحات تستاهل مراجعة: " + "، ".join(t for t, _ in terms.most_common(8)) + ".")

    speech = None
    rows = [i["speech"] for i in items if i.get("speech")]
    if rows:
        wpm = [s["wpm"] for s in rows if s.get("wpm")]
        speech = {"avg_wpm": _mean(wpm) if wpm else None,
                  "avg_filler_ratio": round(sum(s["filler_ratio"] for s in rows) / len(rows), 3),
                  "avg_words": _mean(s["words"] for s in rows)}
        if speech["avg_wpm"] and speech["avg_wpm"] < 90:
            tips.append("سرعة كلامك بطيئة نسبيًا، اتدرّب على الإجابة بتدفّق أكبر.")
        elif speech["avg_wpm"] and speech["avg_wpm"] > 180:
            tips.append("كلامك سريع، هدّي شوية عشان اللجنة تلحق تفهم.")
        if speech["avg_filler_ratio"] > 0.05:
            tips.append("بتستخدم كلمات حشو كتير، خد نفس قبل الإجابة.")
    if not tips:
        tips.append("أداء ممتاز، جرّب أسئلة أصعب.")
    return {"summary": f"أجبت على {len(items)} أسئلة أساسية، ومتوسط الدقة {dims['accuracy']:.0f}%.",
            "strengths": strengths, "weaknesses": weaknesses, "recommendations": tips,
            "stats": {"dimensions": dims, "by_level": by_level, "by_section": by_section, "speech": speech}}