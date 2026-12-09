import numpy as np
from itertools import product
from pathlib import Path
from scipy.spatial import distance


ENC_FILE = Path(__file__).resolve().with_name("task14.txt")

LFSRS = {
    1: (13, np.array([1, 2, 4, 6, 7, 10, 11, 13])),
    2: (15, np.array([2, 4, 6, 7, 10, 11, 13, 15])),
    3: (17, np.array([2, 4, 5, 8, 10, 13, 16, 17])),
}


def read_tokens():
    lines = ENC_FILE.read_text(encoding="ascii").split()
    tokens = list("".join(lines))
    return tokens


def init_u(length):
    # Generates all possible initial states of a given length as a bitstring 
    for bits in product("01", repeat=length):
        yield "".join(bits)


def lfsr_sequence(init_state, taps, N):
    # Generates the output sequence of an LFSR given an initial state, tap positions, and desired length N
    s = [int(b) for b in init_state]
    while len(s) < N:
        s.append(sum(s[-j] for j in taps) % 2)
    return s[:N]


def pstar(u, z):
    # Computes the correlation between two binary sequences u and z using Hamming distance
    u = np.array(u, dtype=int)
    z = np.array(z, dtype=int)

    return 1 - distance.hamming(u, z) 


def verify_key(initial_states, N):
    # Generates the majority logic sequence from the given initial states of LFSRs
    sequences = [lfsr_sequence(state, taps, N)
                 for state, (L, taps) in zip(initial_states, LFSRS.values())]
    # Transpose to get bits at each position
    transposed = np.array(sequences).T
    majority_sequence = []
    for bits in transposed:
        majority_bit = int(np.sum(bits) > len(bits) / 2)
        majority_sequence.append(majority_bit)
    return majority_sequence
  

if __name__ == "__main__":
    z = [int(b) for b in "".join(read_tokens())]   # keystream as ints

    N = len(z)
    keys = []

    print(f"Correlation attack on {N} keystream bits\n")
    print(f"{'LFSR':<6}{'L':<5}{'Initial state':<20}{'p*':<10}")
    print("-" * 41)

    for i, (L, taps) in LFSRS.items():
        best_init, best_p = None, None
        for init in init_u(L):            # all 2**L initial states
            u = lfsr_sequence(init, taps, len(z))
            est_p = pstar(u, z)
            if best_p is None or abs(est_p - 0.5) > abs(best_p - 0.5):
                best_init, best_p = init, est_p
        keys.append(best_init)
        print(f"{i:<6}{L:<5}{best_init:<20}{best_p:.4f}")

    print(f"\nRecovered key K = (K1, K2, K3):")
    for i, k in enumerate(keys, start=1):
        print(f"  K{i} = {k}")

    maj = verify_key(keys, N)
    matches = sum(a == b for a, b in zip(maj, z))
    print("\nVerification (majority regenerated sequences vs keystream):")
    print(f"  Matching bits: {matches}/{N}")
    print("  Key is correct" if matches == N else "  Key is NOT correct")
