# Novelty-Depth-Governor--beta-
Run this Script with Context builder to prevent runaway db. growth

# --- Novelty / depth governor -----------------------------------------------
import math, hashlib
from collections import deque

# tune these
B_MAX = 3         # branching factor (children per node)
D_MAX = 4         # max depth
SIM_THRESH = 0.85 # cosine similarity -> reject if >= 0.85 (too similar)
HAMM_THRESH = 3   # simhash hamming distance -> reject if <= 3 (near-dup)

# Keep minimal memory: prior vectors + hashes
_prior_vecs = []       # list[tuple(id, vec)]
_prior_simhash = set() # set[int]

def _unit(v):
    n = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/n for x in v]

def cosine(a, b):
    return sum(x*y for x,y in zip(a,b)) / ((math.sqrt(sum(x*x for x in a)) or 1.0)*(math.sqrt(sum(y*y for y in b)) or 1.0))

def simhash(text):
    # 64-bit SimHash
    h = [0]*64
    for token in text.split():
        hv = int(hashlib.sha1(token.encode('utf-8')).hexdigest(),16)
        for i in range(64):
            h[i] += 1 if (hv>>i)&1 else -1
    bits = 0
    for i in range(64):
        if h[i] > 0: bits |= (1<<i)
    return bits

def hamming(a,b): return bin(a ^ b).count("1")

def is_novel(text:str, vec:list|None) -> bool:
    # fast path: simhash dedupe
    s = simhash(text)
    for seen in _prior_simhash:
        if hamming(seen, s) <= HAMM_THRESH:
            return False
    # vector path if available
    if vec:
        for _, pv in _prior_vecs:
            if len(pv)==len(vec) and cosine(pv, vec) >= SIM_THRESH:
                return False
    return True

def register_thought(thought_id:str, text:str, vec:list|None):
    _prior_simhash.add(simhash(text))
    if vec:
        _prior_vecs.append((thought_id, _unit(vec)))

# Example “think” driver with depth/breadth + novelty guards
def explore(root_text, embed_fn, expand_fn):
    """
    embed_fn(text) -> vector or None
    expand_fn(text) -> list[str]  (candidate child thoughts)
    """
    root_vec = embed_fn(root_text) if embed_fn else None
    register_thought("root", root_text, root_vec)

    q = deque()
    q.append(("root", root_text, root_vec, 0))
    kept = [{"id":"root","text":root_text,"depth":0}]

    while q:
        pid, ptext, pvec, d = q.popleft()
        if d >= D_MAX: 
            continue
        children = expand_fn(ptext)[:B_MAX]  # breadth cap
        for i, child in enumerate(children):
            cvec = embed_fn(child) if embed_fn else None
            if not is_novel(child, cvec):
                continue
            cid = f"{pid}.{i}"
            register_thought(cid, child, cvec)
            kept.append({"id":cid,"text":child,"depth":d+1})
            q.append((cid, child, cvec, d+1))
    return kept
