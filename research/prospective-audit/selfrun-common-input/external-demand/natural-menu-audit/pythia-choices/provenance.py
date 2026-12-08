"""Record model checkpoints and the original evaluator independently of filenames."""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

from fetch import ROOT, get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy")
    proxy = ap.parse_args().proxy
    rows = json.loads((ROOT / "inventory.json").read_text(encoding="utf-8"))
    def source(row):
        top, stamp, _ = row["url"].rsplit("/", 2)
        url = f"{top}/results_{stamp}.json"
        data = get(url, proxy).content
        config = json.loads(data)["config"]
        assert config["model_name"].lower() == f"eleutherai/pythia-{row['model']}-deduped"
        repo, revision = top.removeprefix("https://huggingface.co/datasets/").split("/resolve/")
        meta_url = f"https://huggingface.co/api/datasets/{repo}/revision/{revision}"
        meta = get(meta_url, proxy).json()
        readme = get(top + "/README.md", proxy).content
        content = readme.decode("utf-8")
        mention = [s.strip() for s in content.splitlines() if re.search(r"\blicen[cs](?:e|ing)\b|\bcopyright\b", s, re.I)]
        section = re.search(r"^### Licensing Information\s*\n(.*?)(?=^#|\Z)", content, re.M | re.S)
        card = {"model_size":row["model"], "repository_revision_api":meta_url, "readme_url":top + "/README.md",
                "readme_sha256":hashlib.sha256(readme).hexdigest(), "readme_license_mentions":mention,
                "readme_licensing_section":section[1].strip() if section else None,
                "license_field":meta.get("cardData",{}).get("license"), "license_tags":[t for t in meta.get("tags",[]) if "license" in t],
                "license_files":[f["rfilename"] for f in meta["siblings"] if re.search("license|licence|copying", f["rfilename"], re.I)]}
        return row["model"], {"config": config, "url": url, "sha256": hashlib.sha256(data).hexdigest()}, card
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(source, [row for row in rows if row["subject"] == "abstract_algebra"]))
    results = {size:record for size,record,_ in outputs}
    (ROOT / "model-runs.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (ROOT / "archive-metadata.json").write_text(json.dumps([card for _,_,card in outputs],indent=2) + "\n",encoding="utf-8")


if __name__ == "__main__":
    main()
