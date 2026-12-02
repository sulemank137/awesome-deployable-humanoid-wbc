#!/usr/bin/env python3
"""Build a deploy-focused table of humanoid WBC papers that ship code.

Source: the "Loco-Manipulation and Whole-Body-Control" section of
YanjieZe/awesome-humanoid-robot-learning (README.md, fetched fresh).
Discovery and licence/stars/file checks are automatic; real robot, training
time, motion data and notes come from the hand checks in checked.json.

  python3 build.py            # fetch (cached in cache/), write data.json + README.md
"""
import base64
import concurrent.futures as cf
import hashlib
import html
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
SRC = "https://raw.githubusercontent.com/YanjieZe/awesome-humanoid-robot-learning/main/README.md"
SECTION = "## Loco-Manipulation and Whole-Body-Control"
UA = {"User-Agent": "wbc-deploy-table/0.1 (research list builder)"}

GH = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
# repos that are page templates / site sources / not paper code
SKIP_OWNERS = {"nerfies", "eliahuhorwitz", "keunhong", "sponsors", "topics", "orgs", "features",
               "login", "about", "collections", "marketplace", "settings", "apps", "site", "user-attachments",
               "newrelic"}
SKIP_REPOS = {"academic-project-page-template", "nerfies.github.io", "nerfies", "website_template", "repo_name",
              # dependencies a project page links to, not the paper's own code
              "hybrik", "mjlab"}

DEPLOY_FILES = {  # label -> regex on repo file paths (names only, not contents)
    "ONNX": r"onnx",
    "MuJoCo sim2sim": r"sim2sim|sim_to_sim|deploy_mujoco|mujoco.*(?:deploy|play|eval)|(?:deploy|play).*mujoco",
    "real-robot deploy": r"sim2real|sim_to_real|deploy_real|real_deploy|real_robot|unitree_sdk|hw_wrappers|onboard|/real/|deploy.*(?:g1|h1|t1|robot)",
}


# Hand-checked 2026-12-02 (papers / READMEs). Auto discovery missed these or they are not in the source section.
LINK = {"XMimic and XSoma": "nico-bohlinger/xmimic"}  # title prefix -> repo
EXTRA = [  # fast motion trackers not in the source list's WBC section
    {"title": "XSoma (XMimic and XSoma paper, locomotion)", "paper": "https://arxiv.org/abs/2611.20452", "repo": "nico-bohlinger/xsoma"},
    {"title": "SuperMimic", "paper": None, "repo": "HybridRobotics/supermimic"},
    {"title": "Uni-SuperMimic (SuperMimic reproduction)", "paper": None, "repo": "Motphys/Uni-SuperMimic"},
    {"title": "InstantTrack", "paper": None, "repo": "Huy-Quang-Dao/instantTrack"},
    {"title": "Muscle SuperMimic (muscle-driven humanoids)", "paper": None, "repo": "kaibohex/muscle-supermimic"},
]


def fetch(url, accept=None, timeout=20):
    """GET with on-disk cache; returns text or '' on failure."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest())
    if os.path.exists(path):
        return open(path, encoding="utf-8", errors="replace").read()
    headers = dict(UA)
    if accept:
        headers["Accept"] = accept
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            text = r.read(3_000_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        if err.code != 404:
            return ""  # transient (429/5xx): don't cache
        text = ""
    except Exception:
        return ""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def gh_api(path):
    """GitHub REST via the logged-in gh CLI (cached). Returns parsed JSON or text, None on error."""
    os.makedirs(CACHE, exist_ok=True)
    cpath = os.path.join(CACHE, "gh_" + hashlib.sha1(path.encode()).hexdigest())
    if os.path.exists(cpath):
        raw = open(cpath, encoding="utf-8").read()
    else:
        accept = ["-H", "Accept: application/vnd.github.raw"] if path.endswith("/readme") else []
        p = subprocess.run(["gh", "api", *accept, path], capture_output=True, text=True)
        raw = p.stdout if p.returncode == 0 else ""
        if p.returncode and "HTTP 404" not in p.stderr:
            return None  # rate limit / network: don't cache
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(raw)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def code_bytes(repo):
    """Bytes of non-web code GitHub counts in the repo (0 = README-only / 'coming soon' stub)."""
    langs = gh_api(f"repos/{repo}/languages")
    langs = langs if isinstance(langs, dict) else {}
    return sum(v for k, v in langs.items() if k not in ("HTML", "CSS", "JavaScript", "TeX", "SCSS"))


def custom_licence(repo):
    """Label a LICENSE file GitHub could not classify."""
    info = gh_api(f"repos/{repo}/license")
    try:
        text = base64.b64decode(info["content"]).decode("utf-8", "replace")
    except (TypeError, KeyError, ValueError):
        return "custom (unreadable)"
    rules = [  # first hit wins; * = read from the file, GitHub did not classify it
        (r"non-?commercial|BY-NC|research (?:and|or) evaluation|research purposes only", "non-commercial"),
        (r"dual licen[cs]e", "dual licence (read it)"),
        (r"Commons Clause", "Apache-2.0 + Commons Clause (no resale)*"),
        (r"Licensed under the Apache License", "Apache-2.0*"),
        (r"MIT License|Permission is hereby granted, free of charge", "MIT*"),
        (r"Redistribution and use in source and binary forms", "BSD*"),
    ]
    return next((label for rx, label in rules if re.search(rx, text, re.I)), "custom (read it)")


def parse_entries(readme):
    body = readme.split(SECTION, 1)[1].split("\n## ", 1)[0]
    out = []
    for line in body.splitlines():
        if not line.startswith("- "):
            continue
        links = re.findall(r"\[([^\]]*)\]\((https?://[^)\s]+)\)", line)
        head = re.sub(r"^- (?:🌟)?", "", line)
        if head.startswith("["):  # "[venue](paper), title, ..."
            venue, paper = links[0]
            rest, extra_links = head.split(")", 1)[1].lstrip(", "), links[1:]
        else:  # unlinked "venue, title, ..."
            venue, rest = head.split(", ", 1)
            paper, extra_links = None, links
        title = re.split(r",\s*\[", rest, 1)[0].replace("**", "").strip()
        extra = {lab.lower(): url for lab, url in extra_links}
        arxiv = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", paper or "")
        out.append({
            "starred": "🌟" in line[:4], "venue": venue, "paper": paper, "title": title,
            "arxiv": arxiv.group(1) if arxiv else None,
            "website": extra.get("website") or extra.get("websie") or (None if arxiv else paper),
            "listed_code": next((u for lab, u in extra.items() if lab in ("code", "github", "repository")), None),
        })
    return out


def repos_in(text):
    seen = []
    for owner, repo in GH.findall(text or ""):
        repo = re.sub(r"\.git$", "", repo).rstrip(".")
        if (owner.lower() in SKIP_OWNERS or repo.lower() in SKIP_REPOS or repo.endswith(".github.io")
                or repo.lower().startswith("awesome-")):
            continue
        key = f"{owner}/{repo}"
        if key not in seen:
            seen.append(key)
    return seen


def arxiv_meta(ids):
    """id -> {'abstract','comment'} from arxiv.org/abs pages (export API answers 403 here).
    Sequential, 1 s between uncached requests."""
    meta = {}
    for aid in ids:
        cached = os.path.exists(os.path.join(CACHE, hashlib.sha1(f"https://arxiv.org/abs/{aid}".encode()).hexdigest()))
        page = fetch(f"https://arxiv.org/abs/{aid}")
        if not cached:
            time.sleep(1)
        ab = re.search(r'<blockquote class="abstract[^"]*">(.*?)</blockquote>', page, re.S)
        cm = re.search(r'<td class="tablecell comments[^"]*">(.*?)</td>', page, re.S)
        strip = lambda m: " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).split()) if m else ""
        meta[aid] = {"abstract": strip(ab).removeprefix("Abstract: ").removeprefix("Abstract:"), "comment": strip(cm),
                     "links": " ".join(re.findall(r'href="(https?://github\.com/[^"]+)"', page))}
    return meta


def deploy_files(repo, branch):
    """Which deploy assets the repo's file names show (ONNX, MuJoCo sim2sim, real-robot deploy)."""
    tree = gh_api(f"repos/{repo}/git/trees/{branch}?recursive=1")
    paths = [x["path"] for x in tree.get("tree", [])] if isinstance(tree, dict) else []
    return [k for k, rx in DEPLOY_FILES.items() if any(re.search(rx, p, re.I) for p in paths)]


def pick(cands, title):
    """Prefer a repo whose name contains the paper's short name (text before ':')."""
    short = re.sub(r"[^a-z0-9]", "", title.split(":")[0].lower())
    for c in cands:
        name = re.sub(r"[^a-z0-9]", "", c.split("/")[1].lower())
        if short and len(short) >= 3 and (short in name or name in short):
            return c
    return cands[0] if cands else None


def main():
    entries = parse_entries(fetch(SRC))
    entries += [{"starred": False, "venue": "not in source section", "arxiv": None, "website": None,
                 "listed_code": "https://github.com/" + x["repo"], **x} for x in EXTRA]
    meta = arxiv_meta([e["arxiv"] for e in entries if e["arxiv"]])

    def discover(e):
        m = meta.get(e["arxiv"], {})
        hf = fetch(f"https://huggingface.co/api/papers/{e['arxiv']}") if e["arxiv"] else ""
        try:
            hf_repo = json.loads(hf).get("githubRepo") if hf.startswith("{") else None
        except ValueError:
            hf_repo = None
        site = fetch(e["website"]) if e["website"] else ""
        sources = [("listed", e["listed_code"]), ("arxiv", " ".join([m.get("comment", ""), m.get("abstract", ""), m.get("links", "")])),
                   ("hf", hf_repo), ("website", html.unescape(site))]
        cands, found_in = [], {}
        for src, text in sources:
            for r in repos_in(text):
                if r not in cands:
                    cands.append(r)
                    found_in[r] = src
        e["abstract"] = m.get("abstract", "")
        e["candidates"] = cands
        manual = next((r for k, r in LINK.items() if e["title"].startswith(k)), None)
        if manual and manual not in cands:
            cands.insert(0, manual)
            found_in[manual] = "manual"
        e["repo"] = manual or pick(cands, e["title"])
        e["repo_found_in"] = found_in.get(e["repo"])
        return e

    with cf.ThreadPoolExecutor(8) as ex:
        entries = list(ex.map(discover, entries))

    def enrich(e):
        if not e["repo"]:
            return e
        info = gh_api(f"repos/{e['repo']}")
        if not isinstance(info, dict):
            e["repo_status"] = "missing (404 or private)"
            return e
        e["repo"] = info["full_name"]  # follow renames
        readme = gh_api(f"repos/{e['repo']}/readme") or ""
        readme = readme if isinstance(readme, str) else ""
        lic = (info.get("license") or {}).get("spdx_id")
        if lic == "NOASSERTION":
            lic = custom_licence(e["repo"])
        e.update({
            "repo_status": "archived" if info.get("archived") else "ok",
            "licence": lic or "none",
            "stars": info.get("stargazers_count", 0),
            "pushed": (info.get("pushed_at") or "")[:10],
            "readme_len": len(readme),
            "code_released": code_bytes(e["repo"]) > 5000,
            "deploy": deploy_files(e["repo"], info.get("default_branch", "main")),
        })
        return e

    with cf.ThreadPoolExecutor(6) as ex:
        entries = list(ex.map(enrich, entries))

    slim = [{k: v for k, v in e.items() if k != "abstract"} for e in entries]
    json.dump(slim, open(os.path.join(HERE, "data.json"), "w"), indent=1, ensure_ascii=False)
    write_readme(entries)


PERMISSIVE = ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "BSD")


def cell(x):
    return str(x).replace("|", "/")


def write_readme(entries):
    """README.md = HEADER.md (hand-written) + generated highlights and table. Never edit README.md by hand."""
    checked = {k.lower(): v for k, v in json.load(open(os.path.join(HERE, "checked.json"))).items() if k != "_about"}
    by_repo = {}
    for e in entries:
        if e.get("repo_status") in ("ok", "archived"):
            by_repo.setdefault(e["repo"], []).append(e)
    rows = sorted(by_repo.values(), key=lambda g: -g[0]["stars"])
    for g in rows:
        c = checked.get(g[0]["repo"].lower(), {})
        g[0]["chk"] = c
        lic = c.get("licence", g[0]["licence"])
        g[0]["lic_final"] = "none found" if lic == "none" else lic
        g[0]["code_released"] = c.get("released", g[0]["code_released"])
    excluded = [g for g in rows if g[0]["chk"].get("not_paper_code")]
    rows = [g for g in rows if not g[0]["chk"].get("not_paper_code")]
    n_src = sum(1 for e in entries if e["venue"] != "not in source section")
    n_code = sum(1 for e in entries if e.get("repo") and e["venue"] != "not in source section")

    def link(e):
        return f"[{e['repo']}](https://github.com/{e['repo']})"

    fast = [g[0] for g in rows if g[0]["chk"].get("fast")]
    hw_ok = [g[0] for g in rows if g[0]["chk"].get("real", "").startswith("yes") and g[0]["code_released"]
             and g[0]["chk"].get("deploy_code") and g[0]["lic_final"].rstrip("*") in PERMISSIVE]
    no_lic = [g[0] for g in rows if g[0]["lic_final"] == "none found" and g[0]["code_released"]]
    sonic = [g[0] for g in rows if re.search(r"SONIC|GR00T-WholeBodyControl", g[0]["chk"].get("real", "") + " " + g[0]["chk"].get("note", ""))]
    nc = [g[0] for g in rows if "non-commercial" in g[0]["lic_final"].lower() or "BY-NC" in g[0]["lic_final"]]

    L = [open(os.path.join(HERE, "HEADER.md")).read().rstrip(), "",
         f"**Coverage:** {n_src} papers in the WBC section of the source list -> code repo found for {n_code}; "
         f"{len(rows)} repos in the table (including {sum(1 for e in entries if e['venue'] == 'not in source section')} "
         f"fast trackers added by hand). {sum(1 for g in rows if g[0]['chk'].get('real'))} rows hand-checked (✓).", "",
         "## Trains in minutes (checked)", "", "| Repo | Training time (as stated) | Real robot | Licence |", "|---|---|---|---|"]
    L += [f"| {link(e)} | {cell(e['chk']['time'])} | {cell(e['chk'].get('real', ''))} | {e['lic_final']} |" for e in fast]
    L += ["", "## Real humanoid + permissive licence + real-robot deploy code (checked)", "",
          "The paper shows it on hardware, the code licence allows reuse, and the repo (or a companion repo it links) ships "
          "real-robot deploy code. Check the motion-data licence separately (see Watch out).", ""]
    L += [f"- {link(e)} — {cell(e['chk']['real'])}, {e['lic_final']}" + (f" — {cell(e['chk']['note'])}" if e['chk'].get('note') else "") for e in hw_ok]
    L += ["", "## Watch out", "",
          f"- **No licence found** ({len(no_lic)} released repos: no LICENSE file and none stated in the README): default "
          "copyright applies, so reuse needs the authors' permission, however popular the repo. "
          "Top ones: " + ", ".join(link(e) + f" ({e['stars']}★)" for e in no_lic[:6]) + ".",
          f"- **Non-commercial code** ({len(nc)}): " + ", ".join(link(e) for e in nc) + ".",
          "- **Motion data:** LAFAN1 is CC BY-NC-ND 4.0 (ubisoft-laforge-animation-dataset README). AMASS is for "
          "non-commercial scientific research only, and its licence explicitly bans training networks for commercial "
          "use (amass.is.tue.mpg.de/license.html). A policy trained on either is not product-safe, whatever the code licence.",
          f"- **SONIC dependency** ({len(sonic)} rows): these run on NVIDIA's SONIC "
          "([GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)) as the low-level controller. Its code "
          "is Apache-2.0, but the model weights are under the NVIDIA Open Model License; read those terms before product use.",
          "- **Training times are not comparable** across rows: different GPUs, motion sets and stopping targets.", "",
          "## Full table", "",
          "✓ = hand-checked against the paper and repo (real robot, training time, motion data, notes). "
          "Released = GitHub counts > 5 KB of non-web code. Licence: SPDX id from GitHub; `*` = read from a LICENSE file "
          "GitHub did not classify; `(README)` = stated only in the README; `none found` = no LICENSE file and nothing in the "
          "README. Deploy files = file names in the repo matching ONNX / MuJoCo sim2sim / real-robot deploy patterns "
          "(names only; open the repo to confirm). 🌟 = highlighted by the source list's curator.", "",
          "| Paper | Code | Licence | ★ | Released | Real robot | Train time | Motion data | Deploy files | Notes |",
          "|---|---|---|---:|---|---|---|---|---|---|"]
    for g in rows:
        e, c = g[0], g[0]["chk"]
        papers = "<br>".join(f"{'🌟 ' if p.get('starred') else ''}[{cell(p['title'])}]"
                             f"({p['paper'] or p['website'] or 'https://github.com/' + p['repo']}) ({p['venue']})" for p in g)
        arch = " (archived)" if e["repo_status"] == "archived" else ""
        real = ("✓ " + cell(c["real"])) if c.get("real") else "not checked"
        L.append(f"| {papers} | {link(e)}{arch} | {e['lic_final']} | {e['stars']} | {'yes' if e['code_released'] else 'no code yet'} "
                 f"| {real} | {cell(c.get('time', ''))} | {cell(c.get('data', ''))} "
                 f"| {', '.join(e['deploy'])} | {cell(c.get('note', ''))} |")
    if excluded:
        L += ["", "Left out: repos a paper's site links that are not that paper's code: " + ", ".join(
            f"{link(g[0])} (linked by {cell(g[0]['title'])})" for g in excluded) + "."]
    L += ["", "---", "", "Generated by `build.py` from the source list + GitHub API + arXiv pages; hand checks live in "
          "`checked.json`. Stars and licences as of the build date. Corrections welcome as PRs to `checked.json`.", ""]
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(L))
    print(f"entries={len(entries)} with_repo={n_code} rows={len(rows)} checked={sum(1 for g in rows if g[0]['chk'].get('real'))} excluded={len(excluded)} -> README.md")


if __name__ == "__main__":
    main()
