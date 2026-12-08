"""Reconstruct the natural-text outcomes from the released per-position measurements."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE/"records"
NAMES = ("early","late","middle")
PAIRS = tuple(combinations(NAMES,2))
METHODS = ("midpoint","matched_qeval","paired","separate","anchored_midpoint","source_winner")
CERTS = METHODS[2:5]
FIXED = {"smol135":"late","qwen05":"middle"}
BOOKS = [11,1342,84,2701,1661,98,76,120,35,174,219,1260]
GAMMA = .0001
COMMIT = "59adf75a8a617c48cf317851d296c8a42c10e9ee"
POSITION_SHA = "5f4f73df626074f28f8e712f9cd87c49af4f39483c40ab2272416967cd866c5f"
SOURCE_SHA = "f71fcf0d0049574e1c52838aa7b05b0a1bebcbfbdd8990e1cceb8b535251676d"
LOCKS = {
    "panel1/smol135":"20c3cfe29cebd9eb6246227f07cc2e256fd9156fcbdc02496be7ccb6d02ad09a",
    "panel1/qwen05":"c4b3ddcfb2f4b0d9490d3917be8b6c9dd6662c686af45e986d1b1e14bd9e9c0f",
    "panel2/smol135":"9c043ab9c5c4b04f949cba8302e56b116c08851bdfab137a4a4aa7ca520971ae",
    "panel2/qwen05":"0d48419140c64a6e93b0459321ba49bd5c8151aa132c85e4965c59455e8f7b3e",
}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path,sha=None):
    raw = path.read_bytes()
    if sha:
        require(hashlib.sha256(raw).hexdigest()==sha, f"SHA-256 mismatch for {path.name}")
    return json.loads(raw)


def same(got,want):
    if isinstance(want,float):
        return math.isclose(got,want,rel_tol=0,abs_tol=2e-13)
    if isinstance(want,list):
        return len(got)==len(want) and all(same(x,y) for x,y in zip(got,want))
    return got==want


def validate_books(source_dir):
    sources = read(HERE/"sources.json",SOURCE_SHA)
    require([b["book_id"] for b in sources["books"]]==BOOKS,"Book roster")
    texts = {p:read(HERE/p/"documents.json",sha) for p,sha in sources["panel_documents_sha256"].items()}
    for i,book in enumerate(sources["books"]):
        selected = sorted(book["selected"],key=lambda x:x["panel"])
        require([x["panel"] for x in selected]==[1,2] and len({x["text_sha256"] for x in selected})==2,"Book selection")
        for rec in selected:
            doc = texts["panel"+str(rec["panel"])][i]
            require(rec["id"]==doc["id"]==f"doc{i+1:02d}" and rec["text_sha256"]==hashlib.sha256(doc["text"].encode()).hexdigest(),
                    "Paragraph identity")
        if source_dir is not None:
            import extract
            raw = (source_dir/book["source_file"]).read_bytes()
            require(hashlib.sha256(raw).hexdigest()==book["source_sha256"],"Full text SHA differs")
            title,author,body = extract.unpack(raw)
            n,eligible,chosen = extract.selected(book["book_id"],body)
            require([title,author,n,eligible]==[book["title"],book["author"],book["nonempty_body_paragraphs"],book["eligible_paragraphs"]],
                    "Full text metadata differs")
            for orig,stored in zip(chosen,selected):
                require(all(orig[k]==stored[k] for k in ("ordinal1","words","text_sha256","selection_sha256")),
                        "Re-extracted paragraph differs")
    return texts


def evaluate(pick,names,kl,nll,iv):
    if pick is None:
        return {"pick":None,"status":"abstain"}
    require(pick in names,"Choice outside menu")
    best = min(names,key=kl.get)
    nbest = min(names,key=nll.get)
    upper,lower = 0.,0.
    for other in names:
        if other==pick:
            continue
        a,b = sorted((pick,other))
        lo,hi = iv[a+"/"+b]
        if a!=pick:
            lo,hi = -hi,-lo
        lower,upper = max(lower,lo),max(upper,hi)
    regret = kl[pick]-kl[best]
    require(lower-2e-13<=regret<=upper+2e-13,"Dense regret outside enclosure")
    status = "indeterminate" if abs(regret-GAMMA)<=1e-8 or lower<=GAMMA<upper else (
        "error" if regret>GAMMA else "adequate")
    return dict(pick=pick,status=status,kl=kl[pick],nll=nll[pick],regret=regret,
                dense_regret_enclosure=[lower,upper],exact_kl_winner=(best==pick),
                nll_minimizer=(nbest==pick),nll_excess=nll[pick]-nll[nbest])


def compute_unit(key,table,texts,draws):
    panel,family = key.split("/")
    bank = DATA/panel
    pred = read(bank/(family+"-forecast.json"),LOCKS[key])
    packet = read(bank/(family+"-packets.json"),pred["packets_sha256"])
    rowmeta = read(bank/(family+"-rows.json"),pred["rows_sha256"])
    require(pred["gamma"]==GAMMA and len(table)==len(rowmeta["rows"])==24,"Panel rows or tolerance")
    require(packet["rows_sha256"]==pred["rows_sha256"] and packet["family"]==pred["family"]==rowmeta["family"]==family,"Family or rows mismatch")
    docs = [d["id"] for d in texts[panel]]
    for i,doc in enumerate(rowmeta["documents"]):
        ids = doc["token_ids"]
        require(doc["id"]==docs[i] and doc["text_sha256"]==hashlib.sha256(texts[panel][i]["text"].encode()).hexdigest() and
                doc["positions0"]==[len(ids)-4,len(ids)-2],"Token or passage identity")
        for j,k in enumerate(doc["positions0"]):
            require(rowmeta["rows"][2*i+j]==dict(row=2*i+j,doc=docs[i],position0=k,target_id=ids[k+1]),"Token position")
    require(len(docs)==len(rowmeta["documents"])==12 and set(pred["scopes"])=={"all",*docs},"Scopes differ")
    require(all(len(row)==12 and all(map(math.isfinite,row)) for row in table),"Invalid measurement table")
    for row in table:
        for j,(a,b) in enumerate(PAIRS):
            lo,hi = row[6+2*j:8+2*j]
            require(lo<=row[NAMES.index(a)]-row[NAMES.index(b)]<=hi,"Row KL difference outside dense enclosure")
    certs = Counter()
    result = {}
    for scope,stages in pred["scopes"].items():
        ix = stages["rows"]
        expected = list(range(24)) if scope=="all" else [i for i,row in enumerate(rowmeta["rows"]) if row["doc"]==scope]
        require(ix==expected,"Scope row identity")
        def avg(col):
            return math.fsum(table[i][col] for i in ix)/len(ix)
        kl = {n:avg(j) for j,n in enumerate(NAMES)}
        nll = {n:avg(3+j) for j,n in enumerate(NAMES)}
        winner = min(NAMES,key=kl.get)
        iv = {a+"/"+b:[math.nextafter(avg(6+2*j),-math.inf),math.nextafter(avg(7+2*j),math.inf)] for j,(a,b) in enumerate(PAIRS)}
        tiers = {}
        for bit,tier in stages["tiers"].items():
            pages = docs if scope=="all" else [scope]
            costs = {m:sum(packet["docs"][page][wire][bit]["bytes"] for page in pages)
                     for m,wire in (("native_bytes","native"),("topk_bytes","topk"))}
            require(all(tier[k]==v for k,v in costs.items()),"Teacher payments differ")
            for method in ("paired","separate"):
                for pair,(lo,hi) in tier[method].items():
                    require(lo<=iv[pair][0]<=iv[pair][1]<=hi,"Paid interval fails dense validation")
            for menu,locked in tier["menus"].items():
                choices = dict(locked["picks"])
                if menu=="all":
                    choices["source_winner"] = FIXED[family]
                selected = {}
                for method,pick in choices.items():
                    action = evaluate(pick,locked["names"],kl,nll,iv)
                    if method in CERTS:
                        certs[action["status"]]+=1
                    action["teacher_bytes"] = (0 if method=="source_winner" else costs["topk_bytes"] if method in ("matched_qeval","uniform_tail") else costs["native_bytes"])
                    if draws is not None and menu==scope=="all" and pick is not None:
                        import numpy as np
                        a,b = NAMES.index(pick),NAMES.index(winner)
                        delta = np.array([table[i][a]-table[i][b] for i in ix]).reshape(12,2).mean(1)
                        action["fixed_choices_gap_boot95"] = np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
                    selected[method] = action
                if menu=="all":
                    tiers[bit] = {m:selected[m] for m in METHODS}
        result[scope] = dict(winner=winner,nll_winner=min(NAMES,key=nll.get),kl=kl,nll=nll,tiers=tiers)
    return result,certs


def counts(cells):
    table = {}
    for b in ("4","8"):
        table[b] = {}
        for m in METHODS:
            rows = [x["tiers"][b][m] for x in cells]
            totals = Counter(x["status"] for x in rows)
            answered = len(rows)-totals["abstain"]
            table[b][m] = dict({s:totals[s] for s in ("adequate","error","indeterminate","abstain")},
                               assigned=len(rows),answered=answered,coverage=answered/len(rows),
                               bytes_across_decisions=sum(x["teacher_bytes"] for x in rows),
                               exact_winners=sum(x.get("exact_kl_winner",False) for x in rows),
                               nll_minimizers=sum(x.get("nll_minimizer",False) for x in rows))
    return table


def run(bootstrap,source_dir,output):
    positions = read(DATA/"position-risks.json",POSITION_SHA)
    cols = [k+"_"+n for k in ("kl","nll") for n in NAMES]+[a+"-"+b+"_"+s for a,b in PAIRS for s in ("lower","upper")]
    require(positions["columns"]==cols and set(positions["units"])==set(LOCKS) and positions["prediction_commit"]==COMMIT,"Measurement schema")
    texts = validate_books(source_dir)
    draws = None
    if bootstrap:
        import numpy as np
        draws = np.random.default_rng(492711).integers(0,12,size=(10000,12))
    summary = read(DATA/"summary.json")
    require(summary["prediction_commit"]==COMMIT and summary["book_ids"]==BOOKS,"Summary scope")
    if draws is not None:
        require(hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()==summary["bootstrap_draws_i64le_sha256"],"Bootstrap indices differ")
    primary,documents,allcerts = [],[],Counter()
    tables = {}
    for key,table in positions["units"].items():
        panel,fam = key.split("/")
        unit,certs = compute_unit(key,table,texts,draws)
        allcerts.update(certs)
        main = unit.pop("all")
        tables[key] = {"all":main,"documents":unit}
        primary.append(main)
        documents.extend(unit.values())
        reported = summary["panels"][panel][fam]
        first = {m:next((b for b in ("4","8") if main["tiers"][b][m]["pick"] is not None),None) for m in CERTS}
        require(first==reported["first_certified_width"],"First certified width differs")
        tables[key]["first_certified_width"] = first
        require(counts(list(unit.values()))==reported["document_counts"],"Document outcomes differ")
        for metric in ("kl","nll"):
            require(all(same(main[metric][n],reported["primary"][metric][n]) for n in NAMES),"Panel means differ")
        for flag in ("winner","nll_winner"):
            require(main[flag]==reported["primary"][flag],"Winner differs")
        for bit,t in main["tiers"].items():
            for method,action in t.items():
                ref = reported["primary"]["tiers"][bit][method]
                expected_fields = set(ref)-({"fixed_choices_gap_boot95"} if draws is None else set())
                require(set(action)==expected_fields and all(same(action[k],ref[k]) for k in action),"Primary action or CI differs")
        print(key,"dense winner",main["winner"],"8-bit midpoint/qeval/paired/old",
              [main["tiers"]["8"][m]["pick"] for m in ("midpoint","matched_qeval","paired","source_winner")])
    pri,doc = counts(primary),counts(documents)
    require(len(primary)==4 and len(documents)==48 and pri==summary["primary"] and doc==summary["documents"],"Headline totals differ")
    require(dict(allcerts)==summary["certifications_all_scopes_menus_tiers_methods"] and not summary["numerical_flags"],"Certification counts or flags differ")
    m = pri["8"]
    def corrections(name):
        return sum(x["tiers"]["8"]["source_winner"]["status"]=="error" and x["tiers"]["8"][name]["status"]=="adequate" for x in primary)
    tests = dict(midpoint_adequate_all_four=m["midpoint"]["adequate"]==4,
                 paired_release_at_least_two=m["paired"]["answered"]>=2,
                 zero_materially_wrong_all_issued=allcerts["error"]==allcerts["indeterminate"]==0,
                 fixed_source_adequate_at_least_three=m["source_winner"]["adequate"]>=3,
                 midpoint_corrects_source_8=corrections("midpoint"),qeval_corrects_source_8=corrections("matched_qeval"))
    require(tests==summary["tests"],"Registered predictions differ")
    print(json.dumps(tests,sort_keys=True))
    print("All four panels, 48 document decisions, 1,248 certificate actions and the reported risk and NLL tables agree.")
    if bootstrap:
        print("All four panels' fixed-choice book-bootstrap intervals agree.")
    if output is not None:
        with output.open("x",encoding="utf-8") as f:
            json.dump(dict(prediction_commit=COMMIT,tests=tests,primary=pri,documents=doc,
                           certificate_counts=dict(allcerts),units=tables),f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write("\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-bootstrap",action="store_true",help="skip only the NumPy bootstrap")
    parser.add_argument("--source-dir",type=Path,help="verify and re-extract the twelve cached Gutenberg full texts")
    parser.add_argument("--output",type=Path,help="write all reconstructed whole-panel and document tables to a new JSON file")
    args = parser.parse_args()
    run(not args.no_bootstrap,args.source_dir,args.output)

