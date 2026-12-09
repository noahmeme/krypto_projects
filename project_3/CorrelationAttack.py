import numpy as np
from itertools import product
from pathlib import Path
from scipy.spatial import distance


ENC_FILE = PRIMES_FILE = Path(__file__).resolve().with_name("task14.txt")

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


def pstar(u, z):
    u = np.array(u, dtype=int)
    z = np.array(z, dtype=int)
    return 1 - distance.hamming(u, z)   # hamming() is already normalised by N

    p_star_value = 1 -  dist / N

    return p_star_value

def read_tokens():
    lines = ENC_FILE.read_text(encoding="ascii").split()
    tokens = list("".join(lines))
    return tokens


if __name__ == "__main__":
    z = [int(b) for b in "".join(read_tokens())]   # keystream as ints

    L, taps = LFSRS[2]
    best_init, best_p = None, None
    for init in init_u(L):            # all 2**L initial states
        u = lfsr_sequence(init, taps, len(z))
        p = pstar(u, z)
        if best_p is None or abs(p - 0.5) > abs(best_p - 0.5):
            best_init, best_p = init, p
    print("LSFR: ", L, "taps:", taps)
    print("Best initial state:", best_init)
    print("Best correlation value:", best_p)

