"""공급계약 공시 → 표 형태 데이터. 노트북 02에서 불러 씁니다."""
import json, re, zipfile
from difflib import SequenceMatcher
import numpy as np, pandas as pd

DATE = r"20\d\d-\d\d-\d\d"

def load(path):
    z = zipfile.ZipFile(path)
    lst = pd.DataFrame(json.loads(z.read("list.json"))).drop_duplicates("rcept_no")
    docs = {}
    for line in z.read("docs.jsonl").decode("utf-8").split("\n"):
        if line.strip():
            d = json.loads(line); docs[d["rcept_no"]] = d
    lst["date"] = pd.to_datetime(lst["date"], format="%Y.%m.%d")
    return lst, docs

def pick(rows, *labels):
    """표에서 이름이 labels 중 하나로 시작하는 칸의 오른쪽 값을 찾는다."""
    for lab in labels:
        for r in rows:
            for i, c in enumerate(r[:-1]):
                key = re.sub(r"^[\s\-ㆍ·]*(\d+\s*\.)?[\s\-]*", "", c).replace(" ", "")
                if key.startswith(lab.replace(" ", "")):
                    return r[-1].strip()
    return ""

def after(rows, label):
    """'기타 투자판단과 관련한 중요사항'처럼 다음 줄에 본문이 오는 항목."""
    for i, r in enumerate(rows):
        if label.replace(" ", "") in r[0].replace(" ", ""):
            if len(r) > 1 and len(r[-1]) > 1: return r[-1].strip()
            if i + 1 < len(rows) and not rows[i + 1][0].startswith(("※", "관련공시")): return rows[i + 1][-1].strip()
    return ""

def num(s):
    s = re.sub(r"[^\d.\-]", "", s or "")
    try: return float(s)
    except ValueError: return np.nan

def day(s):
    m = re.search(DATE, s or ""); return pd.to_datetime(m.group(0), errors="coerce") if m else pd.NaT

def flag(s):
    s = (s or "").strip()
    return 1.0 if s in ("해당", "이행") else 0.0 if s in ("미해당", "미이행") else np.nan

def parse_contract(rows):
    """유가증권시장과 코스닥은 서식이 달라 항목 이름을 둘 다 받는다."""
    return dict(
        # 시장 구분은 지금 기준이 아니라 공시 당시의 서식으로 판단한다 (나중에 상장폐지된 사실이 섞이지 않도록)
        kosdaq=any(r[0].replace(" ", "").startswith("3.계약상대방") for r in rows),
        kind=pick(rows, "판매ㆍ공급계약 구분"),
        cname=pick(rows, "체결계약명", "세부내용", "판매ㆍ공급계약 내용"),
        amount=num(pick(rows, "계약금액 총액", "계약금액")),
        cond_amount=num(pick(rows, "조건부 계약금액")), cond=flag(pick(rows, "조건부 계약여부")),
        sales=num(pick(rows, "최근매출액")), ratio=num(pick(rows, "매출액대비")),
        partner=pick(rows, "계약상대방", "계약상대"), relation=pick(rows, "회사와의 관계"),
        track=flag(pick(rows, "회사와 최근 3년간 동종계약 이행여부")),
        region=pick(rows, "판매ㆍ공급지역"), start=day(pick(rows, "시작일")), end=day(pick(rows, "종료일")),
        terms=pick(rows, "주요 계약조건", "대금지급 조건 등"), defer=pick(rows, "유보기한"), signed=day(pick(rows, "계약(수주)일")),
        note=after(rows, "기타 투자판단"))

def parse_cancel(rows):
    txt = "\n".join(" ".join(r) for r in rows)
    rel = next((r[-1] for r in rows if "관련공시" in r[0].replace(" ", "")), "")
    note = after(rows, "기타 투자판단")
    said = [f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in re.findall(r"(20\d\d)\s*[년.\-]\s*(\d{1,2})\s*[월.\-]\s*(\d{1,2})", note)]
    return dict(cname=pick(rows, "해지계약명", "세부물건", "판매ㆍ공급계약 해지내용"), c_amount=num(pick(rows, "해지금액")),
                partner=pick(rows, "계약상대방", "계약상대"), start=day(pick(rows, "시작일")), end=day(pick(rows, "종료일")),
                reason=pick(rows, "해지 주요사유", "주요 해지사유"), c_date=day(pick(rows, "해지일자")),
                rel=sorted(set(re.findall(DATE, rel))), said=sorted(set(said)), c_note=note)

def sim(a, b):
    f = lambda s: re.sub(r"[\W_]", "", s or "")
    return SequenceMatcher(None, f(a), f(b)).ratio()

def match(c, cand):
    """해지 공시 c와 같은 회사의 과거 계약들을 비교해 점수를 매긴다."""
    best, top = None, 0.0
    for r in cand.itertuples():
        d = str(r.date.date())
        nm = sim(r.cname, c.cname)
        s = 2.0 * (d in c.rel) + 1.0 * (d in c.said or str(r.signed)[:10] in c.said) + 1.5 * nm + 0.7 * sim(r.partner, c.partner)
        s += 0.8 * (pd.notna(c.start) and c.start == r.start) + 0.4 * (pd.notna(c.end) and c.end == r.end)
        if s > top: best, top = r.Index, s
    return best, top

def build(lst, docs, cut=2.8):
    ok = lst[lst.rcept_no.map(lambda n: bool(docs.get(n, {}).get("rows")))]
    ok = ok[~ok.title.str.contains("자회사") & ~ok.title.str.startswith("[")]
    con = ok[ok.title.str.contains("체결")].sort_values(["date", "rcept_no"]).reset_index(drop=True)
    con = pd.concat([con, pd.DataFrame([parse_contract(docs[n]["rows"]) for n in con.rcept_no])], axis=1)
    can = ok[ok.title.str.contains("해지")].sort_values(["date", "rcept_no"]).reset_index(drop=True)
    can = pd.concat([can, pd.DataFrame([parse_cancel(docs[n]["rows"]) for n in can.rcept_no])], axis=1)
    grp = dict(tuple(con.groupby("corp_code")))
    link, score = [], []
    for c in can.itertuples():
        g = grp.get(c.corp_code)
        b, t = match(c, g[g.date <= c.date]) if g is not None else (None, 0)
        link.append(b if t >= cut else None); score.append(t)
    can["link"], can["score"] = link, score
    first = can.dropna(subset=["link"]).drop_duplicates("link").set_index("link")
    con["cancel_date"] = first["date"].reindex(con.index)
    con["cancel_reason"] = first["reason"].reindex(con.index)
    con["cancel_amount"] = first["c_amount"].reindex(con.index)
    con["days"] = (con.cancel_date - con.date).dt.days
    return con, can
