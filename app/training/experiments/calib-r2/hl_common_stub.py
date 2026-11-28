"""scope_for: reviewed base spans per file (CCES/OOI whole file; DCLDE only +-10 min around any annotated call, clipped)."""
def scope_for(f):
    dur = f["dur_s"]
    if f["group"].startswith("03_DCLDE"):
        sp = sorted((max(0, s - 600), min(dur, e + 600)) for s, e in [(a, b) for a, b in f["blue_a"]] + [(c[0], c[1]) for c in f["other_calls"]])
        m = []
        for s, e in sp:
            if m and s <= m[-1][1]: m[-1][1] = max(m[-1][1], e)
            else: m.append([s, e])
        return [tuple(x) for x in m]
    return [(0.0, dur)]

def scope_Aonly(f):
    if not f["group"].startswith("03_DCLDE"): return [(0.0, f["dur_s"])]
    sp = sorted((max(0, s - 600), min(f["dur_s"], e + 600)) for s, e in f["blue_a"])
    m = []
    for s, e in sp:
        if m and s <= m[-1][1]: m[-1][1] = max(m[-1][1], e)
        else: m.append([s, e])
    return [tuple(x) for x in m]
