import json, re, sys
for fn in sys.argv[1:]:
    print("==", fn)
    try:
        lines = open(fn).read().splitlines()
    except FileNotFoundError:
        print("missing"); continue
    js = [l for l in lines if l.startswith("{") or l.startswith("FINAL ")]
    if js:
        d = json.loads(js[-1].replace("FINAL ", "", 1))
        for k in ("warpers", "critique_examples"):
            d.pop(k, None)
        print(json.dumps(d))
    for l in lines:
        if l.startswith("step="):
            d = json.loads(l.split(" ", 1)[1])
            print(l.split(" ")[0], {k: d[k] for k in d if k.startswith("time/") or k in ("train/images", "train/images_cached", "train/ce_sup", "train/am_0", "train/am_1", "train/label_critique_0")})
    errs = [l for l in lines if re.search(r"Error|Traceback|error:", l)]
    if errs:
        print("ERRORS:", errs[-3:])
    print("last:", lines[-1][:300] if lines else "")
