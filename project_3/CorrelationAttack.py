from pathlib import Path

ENC_FILE = PRIMES_FILE = Path(__file__).resolve().with_name("task14.txt")

def read_tokens():
    return ENC_FILE.read_text(encoding="ascii").split()

if __name__ == "__main__":
    print(list("".join(read_tokens())))
    print("Done!")
