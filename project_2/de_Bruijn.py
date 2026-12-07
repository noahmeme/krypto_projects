"""
Laboratory exercise 5: de Bruijn sequence over Z10 of order 4.

Method (as in the lab instructions):
  1. Take a primitive feedback polynomial over Z2 and one over Z5 (degree 4).
     Each linear FSR then has one big cycle of length q^4 - 1 and the zero cycle.
  2. Add a nonlinear term to the feedback that splices the all-zero state into
     the big cycle:  ... -> (c,0,0,0) -> (0,0,0,0) -> (0,0,0,1) -> ...
     This gives de Bruijn sequences of period 2^4 = 16 and 5^4 = 625.
  3. Clock both registers together and combine the output symbols with the
     bijection f(a, b) = 5a + b, which maps Z2 x Z5 onto Z10.
     Because gcd(16, 625) = 1, the combined sequence has period 10000 and,
     by the Chinese remainder theorem, every 4-tuple over Z10 occurs once.

No recursion is used: each register is simply clocked 10000 times.
"""

N = 4  # register length (pin code length)


class DeBruijnFSR:
    """Nonlinear feedback shift register over Zq that outputs a de Bruijn sequence.

    coeffs = (c0, c1, c2, c3) gives the linear recurrence
        s[t+4] = c0*s[t] + c1*s[t+1] + c2*s[t+2] + c3*s[t+3]  (mod q)
    and must come from a primitive polynomial of degree 4 over Zq.
    """

    def __init__(self, q, coeffs, state=None):
        self.q = q
        self.coeffs = coeffs
        # Start in the all-zero state (any state works, it is all one cycle now)
        self.state = list(state) if state else [0] * N

    def feedback(self):
        s, q = self.state, self.q
        linear = sum(c * x for c, x in zip(self.coeffs, s)) % q
        # Nonlinear part: only active when the three newest cells are zero
        # This is how the state (0,0,0,0) is added to the loop.
        if all(x == 0 for x in s[1:]):
            if s[0] == 0:
                return 1          # (0,0,0,0) -> (0,0,0,1)
            if linear == 1:
                return 0          # (c,0,0,0) -> (0,0,0,0) instead of (0,0,0,1)
        return linear

    def clock(self):
        """Output the oldest cell, then shift in the feedback value."""
        out = self.state[0]
        new = self.feedback()
        self.state = self.state[1:] + [new]
        return out


def de_bruijn_z10():
    # Z2: x^4 + x + 1          ->  s[t+4] = s[t] + s[t+1]
    fsr2 = DeBruijnFSR(2, (1, 1, 0, 0))
    # Z5: x^4 + 4x^3 + 3x^2 + 3  ->  s[t+4] = 2s[t] + 2s[t+2] + s[t+3]
    fsr5 = DeBruijnFSR(5, (2, 0, 2, 1))

    period = 2**N * 5**N  # 10000
    digits = [5 * fsr2.clock() + fsr5.clock() for _ in range(period)]

    # Append the first N-1 digits so the cyclic sequence becomes a linear
    # string of 10003 digits in which every 4-digit code appears.
    return digits + digits[:N - 1]


if __name__ == "__main__":
    seq = de_bruijn_z10()
    s = "".join(map(str, seq))

    with open("de_bruijn_z10.txt", "w") as f:
        f.write(s)

    print(f"First 40 digits: {s[:40]}")
    print("Done!")