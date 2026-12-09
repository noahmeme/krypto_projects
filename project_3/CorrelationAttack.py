import numpy
from pathlib import Path
from scipy.spatial import distance


ENC_FILE = PRIMES_FILE = Path(__file__).resolve().with_name("task14.txt")

def pstar(u, z):
    u = np.array(u)
    z = np.array(z)
    N = len(u)

    dist = distance.hamming(u, z)

    p_star_value = 1 -  dist / N

    return p_star_value

def read_tokens():
    return ENC_FILE.read_text(encoding="ascii").split()

if __name__ == "__main__":
    print(list("".join(read_tokens())))
    print("Done!")
