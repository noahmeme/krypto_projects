import hashlib
import heapq
import json
import numpy as np
from itertools import product
from pathlib import Path
from scipy.spatial import distance


ENC_FILE = Path(__file__).resolve().with_name("task14.txt")
CACHE_FILE = Path(__file__).resolve().with_name("attack_cache.json")
TOP_K = 10

LFSRS = {
    1: (13, np.array([1, 2, 4, 6, 7, 10, 11, 13])),
    2: (15, np.array([2, 4, 6, 7, 10, 11, 13, 15])),
    3: (17, np.array([2, 4, 5, 8, 10, 13, 16, 17])),
}


def init_u(length):
    """Yield every possible initial state of `length` bits, as strings,
    from "00...0" to "11...1" (2**length states in total)."""
    for bits in product("01", repeat=length):
        yield "".join(bits)


def lfsr_sequence(init_state, taps, N):
    """init_state: string/list of L bits (u_0..u_{L-1}).
    u_i = sum_{j in taps} u_{i-j}  (mod 2)"""
    s = [int(b) for b in init_state]
    while len(s) < N:
        s.append(sum(s[-j] for j in taps) % 2)
    return s[:N]

def majority_logic(initial_states, N):
    """Given the initial states of LFSR 1, 2, 3 (as strings, in that order),
    return the majority vote of their first N output bits."""
    sequences = [lfsr_sequence(state, taps, N)
                 for state, (L, taps) in zip(initial_states, LFSRS.values())]
    # Transpose to get bits at each position
    transposed = np.array(sequences).T
    majority_sequence = []
    for bits in transposed:
        majority_bit = int(np.sum(bits) > len(bits) / 2)
        majority_sequence.append(majority_bit)
    return majority_sequence


def pstar(u, z):
    u = np.array(u, dtype=int)
    z = np.array(z, dtype=int)
    return 1 - distance.hamming(u, z)   # hamming() is already normalised by N


def read_tokens():
    lines = ENC_FILE.read_text(encoding="ascii").split()
    tokens = list("".join(lines))
    return tokens


def cache_key(z, L, taps):
    """Hash of everything the attack result depends on: the keystream,
    the LFSR length and its taps. Change any of them and the key changes."""
    data = "".join(map(str, z)) + f"|{L}|" + ",".join(map(str, taps))
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return {}


def save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache, indent=2))


def attack_lfsr(z, L, taps, k=TOP_K):
    """Try all 2**L initial states and return the k best guesses,
    as [initial_state, p*] pairs, best first (largest |p* - 0.5|)."""
    guesses = ((pstar(lfsr_sequence(init, taps, len(z)), z), init)
               for init in init_u(L))
    top = heapq.nlargest(k, guesses, key=lambda g: abs(g[0] - 0.5))
    return [[init, float(p)] for p, init in top]


def best_guesses(z, L, taps, cache):
    """Return the top guesses for this LFSR, from the cache if present,
    otherwise by brute force (and then store them in the cache)."""
    key = cache_key(z, L, taps)
    if key in cache:
        return cache[key]["top"], True
    top = attack_lfsr(z, L, taps)
    cache[key] = {"L": L, "taps": [int(t) for t in taps], "top": top}
    save_cache(cache)
    return top, False


if __name__ == "__main__":
    z = [int(b) for b in "".join(read_tokens())]   # keystream as ints

    cache = load_cache()
    keys = []

    for i, (L, taps) in LFSRS.items():
        top, cached = best_guesses(z, L, taps, cache)
        best_init, best_p = top[0]
        keys.append(best_init)
        print(f"LFSR {i}: L = {L}, taps: {taps}", "(cached)" if cached else "(computed)")
        print("  Best initial state:", best_init)
        print("  Best correlation value:", best_p)
        print(f"  Top {len(top)} guesses:")
        for init, p in top:
            print(f"    {init}  p* = {p:.4f}")

    print(keys)
    maj = majority_logic(keys, len(z))
    print("Majority logic result:", "".join(map(str, maj)))
    print("Matches keystream:", maj == z)