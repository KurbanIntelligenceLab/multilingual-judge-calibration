"""Draw the paper's figures using only saved scores, votes and replay reports."""

from pathlib import Path
import json
import numpy as np
from conservative import Fit, GATE
from prospective.reproduce import archive_policies

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "paper" / "figures"


def read(name):
    return json.loads((ROOT / name).read_bytes())


def data():
    """Use named axes. Cross-check the plot values against independent reports."""
    cal = read("prospective/counts.json")
    fit = Fit(np.asarray(cal["archive25"]))
    cols = cal["archive_columns"]
    ex = read("controlled/transfer_checks.json")["study_c"]["example"]
    case = read("controlled/inputs.json")["cases"][ex["case"] - 1]
    assert "parking" in case["query"]
    j = cal["judges"].index(ex["judge"])
    assert cal["archive_judges"][cols[j]] == "GPT-4o"
    assert all(v is not None for lang in case["votes"] for judge in lang for v in judge)
    votes = np.array(case["votes"])
    assert np.all(votes[:, j] == votes[0, j]) and votes.shape == (8, 4, 6)
    x = 100 * votes.mean(axis=2)
    decisions = archive_policies(fit, x[None], cols)
    failed = [
        l for l, ok in zip(cal["languages"], decisions["two_se"][0, :, j]) if not ok
    ]
    assert (
        failed == ex["failing_languages"] == ["English"]
        and decisions["raw"][0, :, j].all()
    )
    rows = []
    for lang in ("English", "Chinese"):
        i = cal["languages"].index(lang)
        offset, se = fit.beta[i, cols[j]], fit.se[i, cols[j]]
        adj, cut = x[i, j] - offset, GATE - 2 * se
        keep = bool(decisions["two_se"][0, i, j])
        assert adj < GATE < x[i, j] and (adj > cut) == keep
        if lang == "English":
            np.testing.assert_allclose(
                [x[i, j], offset, adj, se],
                [
                    ex[k]
                    for k in (
                        "raw_score",
                        "english_offset",
                        "english_adjusted",
                        "english_se",
                    )
                ],
            )
        rows.append((lang, offset, adj, cut, keep))
    panel = read("decisions.json")["all"]
    m = np.array(panel["means"])
    names = panel["judges"]
    diff = m[:, names.index("GPT-4o")] - m[:, names.index("GPT-5.4")]
    gaps = sorted(zip(panel["languages"], diff), key=lambda x: -x[1])
    full = read("conservative.json")["archive_leave_one_out"]
    document = {(r["judge"], r["method"]): r for r in full["by_judge"]}
    labels = {
        "DeepSeek": "DeepSeek-V3.2",
        "GPT-4o": "GPT-4o",
        "GPT-5.4": "GPT-5.4",
        "Gemini": "Gemini 3 Flash Preview",
        "Qwen": "Qwen3.5-9B",
        "Sonnet": "Claude Sonnet 4.6",
    }
    net = []
    for k, short in enumerate(names):
        outcomes = []
        for method in ("cbc", "two_se"):
            r = document[short, method]
            delta = r["resolved"] - r["introduced"]
            assert delta == r["raw_disagreements"] - r["disagreements"]
            if method == "cbc":
                gate = panel["gates"]["25"]
                assert (gate["per_judge_before"][k], gate["per_judge_after"][k]) == (
                    r["raw_disagreements"],
                    r["disagreements"],
                )
            outcomes.append(delta)
        net.append((labels[short], *outcomes))
    net.sort(key=lambda row: (-row[1], -row[2]))
    for k, method in enumerate(("cbc", "two_se"), 1):
        r = full["methods"][method]
        assert sum(row[k] for row in net) == r["raw_disagreements"] - r["disagreements"]
    test = read("transfer/interaction_transfer.json")["results"]["metagpt45"]["test"]
    intervals = []
    for name, key in zip(
        ["Original", "Repeat 1", "Repeat 2", "Repeat 3", "Pooled"],
        ["original_metagpt", "repeat_1", "repeat_2", "repeat_3", "mean_repeats"],
    ):
        v = test[key]
        lo, hi = v["coefficient_ci95"]
        a = v["projection_coefficient"]
        assert 0 <= lo <= a <= hi <= 1.10
        intervals.append((name, a, lo, hi))
    return votes[0, j], rows, gaps, net, intervals


class Canvas:
    """Assemble small TikZ figures that inherit the manuscript text font."""

    def __init__(self, width, height):
        self.parts = [r"\begingroup", r"\normalfont\rmfamily"]
        for key, value in zip(
            ("ink", "blue", "orange", "teal"), ("25313C", "2F6690", "A85111", "146F63")
        ):
            self.add(rf"\definecolor{{p{key}}}{{HTML}}{{{value}}}")
        self.add(r"\definecolor{pgray}{HTML}{405264}")
        self.add(r"\definecolor{pline}{HTML}{CAD4DC}")
        self.add(
            r"\begin{tikzpicture}[x=1bp,y=-1bp,inner sep=0pt,outer sep=0pt,line cap=round,line join=round]"
        )
        self.add(rf"\path[use as bounding box] (0,0) rectangle ({width},{height});")

    def add(self, code):
        self.parts.append(code)

    def text(self, x, y, s, size=8.8, color="ink", bold=False, align="west"):
        weight = r"\bfseries" if bold else ""
        self.add(
            rf"\node[anchor={align},text=p{color},font=\rmfamily\fontsize{{{size}}}{{{size + 1:.1f}}}\selectfont{weight}] at ({x:.3f},{y:.3f}) {{{s}}};"
        )

    def line(self, x, y, X, Y, color="line", width=0.6, extra=""):
        self.add(
            rf"\draw[p{color},line width={width}bp{extra}] ({x:.3f},{y:.3f})--({X:.3f},{Y:.3f});"
        )

    def rect(self, x, y, w, h, fill, edge="", lw=0.55, extra=""):
        opts = f"draw=p{edge},line width={lw}bp" if edge else "draw=none"
        self.add(
            rf"\path[fill={fill},{opts}{extra}] ({x:.3f},{y:.3f}) rectangle ({x + w:.3f},{y + h:.3f});"
        )

    def dot(self, x, y, r, color, shape="circle"):
        if shape == "diamond":
            self.add(
                rf"\filldraw[fill=p{color},draw=white,line width=.55bp] ({x:.3f},{y - r:.3f})--({x + r:.3f},{y:.3f})--({x:.3f},{y + r:.3f})--({x - r:.3f},{y:.3f})--cycle;"
            )
        elif shape == "square":
            self.rect(x - r, y - r, 2 * r, 2 * r, "p" + color)
        else:
            fill = "p" + color
            edge = "white"
            self.add(
                rf"\filldraw[fill={fill},draw={edge},line width=.7bp] ({x:.3f},{y:.3f}) circle[radius={r}bp];"
            )

    def code(self):
        return "\n".join(self.parts + [r"\end{tikzpicture}", r"\endgroup%", ""])


def signed(x, digits=0):
    return (r"\textminus{}" if x < 0 else "+" if x > 0 else "") + f"{abs(x):.{digits}f}"


def overview(votes, rows):
    """Branch from identical raw votes to the two different cutoffs."""
    c = Canvas(453, 96)
    t, l, b = c.text, c.line, c.rect
    assert list(votes) == [False, True, True, False, False, False]
    raw = 100 * votes.mean()
    t(3, 9, "GPT-4o in eight languages", 9.5, "ink", True)
    t(3, 28, "Credited by judge", 8.6, "gray")
    for i, v in enumerate(votes):
        x = 3 + 14 * i
        b(x, 37, 11.5, 11.5, "pblue!14" if v else "white", "blue" if v else "line", 0.7)
        if v:
            l(x + 2, 42, x + 5, 45, "blue", 1.2)
            l(x + 5, 45, x + 10, 39, "blue", 1.2)
    t(43, 60, "2 of 6", 9.1, "ink", True, "center")
    l(88, 43, 100, 43, "gray", 0.7, ",->,>=stealth")
    b(102, 26, 49, 35, "pblue!6", "blue", 0.5, ",rounded corners=2bp")
    t(126.5, 37, f"{raw:.2f}", 10, "blue", True, "center")
    t(126.5, 50, "Pass", 9.2, "blue", True, "center")
    l(151, 43, 161, 43, "gray")
    l(161, 30, 161, 62, "gray")
    for x, s in [
        (193, "Language"),
        (252, "Change"),
        (310, "Adjusted"),
        (365, "Cutoff"),
        (423, "Decision"),
    ]:
        t(x, 9, s, 9.2, "ink", True, "center")
    l(174, 18, 452, 18, "gray", 0.5)
    for i, (lang, offset, adj, cut, keep) in enumerate(rows):
        y = 30 + 32 * i
        col = "teal" if keep else "orange"
        l(161, y, 172, y, "gray", 0.7, ",->,>=stealth")
        t(193, y, lang, 9.5, "ink", True, "center")
        t(252, y, signed(-offset, 2), 9.5, "gray", False, "center")
        t(310, y, f"{adj:.2f}", 9.8, col, True, "center")
        t(337.5, y, r"$>$" if keep else r"$<$", 9.8, col, False, "center")
        t(365, y, f"{cut:.2f}", 9.8, "ink", False, "center")
        t(430, y, "Pass" if keep else "Fail", 10, col, True, "center")
        if keep:
            l(401, y, 404, y + 3, col, 1.3)
            l(404, y + 3, 409, y - 4, col, 1.3)
        else:
            l(402, y - 3, 408, y + 3, col, 1.3)
            l(402, y + 3, 408, y - 3, col, 1.3)
    l(174, 46, 452, 46)
    l(1, 76, 452, 76)
    t(3, 87, "A raw score above 25 passes.", 9, "gray")
    t(450, 87, "Only English switches from pass to fail.", 9, "ink", True, "east")
    return c.code()


def archive(gaps, net):
    """Both panels use signed bars with separate zero baselines."""
    c = Canvas(453, 151)
    t, l, b = c.text, c.line, c.rect
    a, right = 192, 202

    def gap(v):
        return 48 + (v + 13) * (a - 48 - 28) / 51

    def count(v):
        return right + 99 + (v + 10) * 96 / 130

    t(1, 6, r"\textbf{(A)}\enspace GPT-4o minus GPT-5.4", 10, "ink", True)
    t(right, 6, r"\textbf{(B)}\enspace Net disagreements removed", 10, "ink", True)
    l(a + 1, 1, a + 1, 150, "line", 0.65)
    t(1, 20, "Mean score gap (points)", 8.7, "gray")
    l(1, 28, a - 7, 28)
    l(right, 28, 452, 28)
    l(gap(0), 29, gap(0), 148, "gray", 0.55)
    for i, (name, v) in enumerate(gaps):
        y = 36.6 + i * 15
        col = "orange" if v < 0 else "blue"
        t(1, y, name, 9.1, "orange" if v < 0 else "ink", v < 0)
        x1, x2 = sorted((gap(0), gap(v)))
        if v < 0:
            b(x1, y - 3.7, x2 - x1, 7.4, "porange!10", "orange", 0.6)
            for j in range(2, int(x2 - x1 - 2), 4):
                l(x1 + j - 1.5, y + 3.5, x1 + j + 1.5, y - 3.5, "orange", 0.55)
        else:
            b(x1, y - 3.7, x2 - x1, 7.4, "p" + col)
        t(a - 8, y, signed(v, 1), 8.8, col, True, "east")
    colors = ["blue", "teal"]
    for j, (s, col) in enumerate(zip(["CBC", "Conservative CBC"], colors)):
        x = right + 2 + j * 56
        b(x, 17.6, 12, 4.8, "p" + col + ("!22" if j else ""), col, 0.7)
        t(x + 17, 20, s, 8.7, "ink")
    t(418.5, 20, "CBC", 8.1, "blue", True, "center")
    t(441, 20, "Cons.", 8.1, "teal", True, "center")
    l(count(0), 29, count(0), 149, "gray", 0.6)
    for i, (name, v1, v2) in enumerate(net):
        y = 39 + i * 19.8
        t(right, y, name, 8.95, "ink", i == 0)
        for j, (value, col) in enumerate(zip((v1, v2), colors)):
            yj = y + (-4.2 if j == 0 else 4.2)
            one, two = sorted((count(0), count(value)))
            if value == 0:
                l(count(0), yj - 2.4, count(0), yj + 2.4, col, 1.1)
            elif j:
                b(one, yj - 2.45, two - one, 4.9, "p" + col + "!22", col, 0.7)
            else:
                b(one, yj - 2.7, two - one, 5.4, "p" + col)
            t(418.5 + 22.5 * j, y, signed(value), 8.5, col, True, "center")
    return c.code()


def transfer(intervals):
    """Print all endpoints, including the third repeat's upper limit."""
    c = Canvas(217, 119)
    t, l = c.text, c.line
    x0, end = 39, 134

    def pos(v):
        return x0 + v * (end - x0) / 1.1

    t(0.5, 6, "Evaluation", 9.1, "ink", True)
    t(216, 6, r"Estimate [95\% interval]", 8.6, "gray", False, "east")
    l(0.5, 14, 216, 14)
    ys = [24, 40, 56, 72, 91]
    l(0.5, 81.5, 216, 81.5)
    l(pos(0.5), 15, pos(0.5), 103, "gray", 0.7, ",dash pattern=on 2bp off 2bp")
    for i, ((name, est, lo, hi), y) in enumerate(zip(intervals, ys, strict=True)):
        pool = name == "Pooled"
        col = "teal" if pool else "orange" if i == 0 else "blue"
        t(0.5, y, name, 8.9, "ink", pool)
        l(pos(lo), y, pos(hi), y, col, 1.23)
        shape = "diamond" if pool else "square" if i == 0 else "circle"
        c.dot(pos(est), y, 3.7 if pool else 2.65, col, shape)
        t(216.5, y, rf"{est:.3f} [{lo:.3f}, {hi:.3f}]", 8.4, "ink", pool, "east")
    l(x0, 102, end, 102, "gray", 0.6)
    for tick in [0, 0.5, 1]:
        x = pos(tick)
        l(x, 102, x, 105, "gray", 0.6)
        t(x, 112, f"{tick:g}", 8.4, "gray", tick == 0.5, "center")
    return c.code()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    votes, rows, gaps, net, intervals = data()
    for name, code in [
        ("overview", overview(votes, rows)),
        ("archive", archive(gaps, net)),
        ("transfer", transfer(intervals)),
    ]:
        (OUT / (name + ".tex")).write_bytes(code.encode("ascii"))
