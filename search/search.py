"""Find a safe's 6-digit code from noisy tick counts.

The idea (Bayes' rule): keep a probability for every one of the million codes. A code
predicts how many ticks a guess should make: the number of leading digits the two share.
After each clip, codes that predicted what we heard go up and the others go down.
Codes sharing a prefix sit next to each other in the array, so updates are quick.

    s = Search(prior, channel)
    guess = s.next_guess()                 "048213", always text, or leading zeros vanish
    s.update(guess, model_probabilities)   only if the safe stayed closed
"""
import numpy as np

DIGITS, MAX_GUESSES, FULL_MARKS_UNTIL = 6, 80, 28
SIZES = [10 ** d for d in range(DIGITS + 1)]


def shared_digits(a, b):
    """Ticks heard: correct leading digits, stopping at the first mistake."""
    n = 0
    while n < DIGITS and a[n] == b[n]:
        n += 1
    return n


def marks(opened, guesses, last_guess_ticks):
    return 100 - max(0, guesses - FULL_MARKS_UNTIL) if opened else 5 * last_guess_ticks


def to_likelihood(p, prior, floor):
    """Turn the model's answer into evidence.

    The model says P(count | sound). That already contains how common each count was in
    training, so divide that out; otherwise we would count it again at every guess.
    The floor keeps every count possible, so one badly heard clip can't kill the true code.
    """
    like = np.asarray(p, float) / prior
    like[DIGITS] = 0  # six ticks would have opened the safe, and it is still closed
    like[:DIGITS] = (1 - floor) * like[:DIGITS] / like[:DIGITS].sum() + floor / DIGITS
    return like


class Search:
    def __init__(self, prior, channel=None, floor=.02, style="informative", open_bonus=1.0):
        self.prior, self.floor, self.style, self.open_bonus = np.asarray(prior), floor, style, open_bonus
        self.codes = np.full(SIZES[DIGITS], 1 / SIZES[DIGITS])
        self.used = 0
        # channel[t, h]: how often the model hears h when the truth is t. Used only to plan guesses.
        c = np.eye(7) if channel is None else np.array(channel, float)
        c = c[:DIGITS, :DIGITS] / c[:DIGITS, :DIGITS].sum(1, keepdims=True)
        self.channel = np.zeros((7, 7))
        self.channel[:DIGITS, :DIGITS], self.channel[DIGITS, DIGITS] = c, 1  # opening is never misheard

    def update(self, guess, p):
        """The safe stayed closed after `guess`, and the model gave probabilities p."""
        like, g = to_likelihood(p, self.prior, self.floor), int(guess)
        self.used += 1
        # Codes sharing exactly t digits lie in the prefix-t block but outside the prefix-(t+1) block.
        for t in range(DIGITS):
            size, inner = SIZES[DIGITS - t], SIZES[DIGITS - t - 1]
            a, b = g - g % size, g - g % inner
            self.codes[a:b] *= like[t]
            self.codes[b + inner:a + size] *= like[t]
        self.codes[g] = 0  # certain: this exact code did not open it
        self.codes /= self.codes.sum()

    def _prefix_mass(self):
        """mass[d][prefix] = probability that the code starts with that d-digit prefix."""
        mass = [self.codes]
        for _ in range(DIGITS):
            mass.append(mass[-1].reshape(-1, 10).sum(1))
        return mass[::-1]

    def _candidates(self, mass, width=8):
        """Likely prefixes of every length, each finished with its likeliest next digits."""
        beam, found = np.array([0]), []
        for d in range(1, DIGITS + 1):
            kids = (beam[:, None] * 10 + np.arange(10)).ravel()
            beam = kids[np.argsort(-mass[d][kids], kind="stable")[:width]]
            full = beam
            for e in range(d + 1, DIGITS + 1):
                kids2 = full[:, None] * 10 + np.arange(10)
                full = kids2[np.arange(len(full)), mass[e][kids2].argmax(1)]
            found.append(full)
        found = np.unique(np.concatenate(found))
        return found[self.codes[found] > 0]

    def next_guess(self):
        mass = self._prefix_mass()
        if self.used == MAX_GUESSES - 1:
            return f"{self._last_guess(mass):06d}"
        c = self._candidates(mass)
        if self.style == "likeliest":
            return f"{c[self.codes[c].argmax()]:06d}"
        # P(at least d ticks) is the mass of the guess's d-digit prefix.
        least = np.stack([mass[d][c // SIZES[DIGITS - d]] for d in range(7)] + [np.zeros(len(c))], 1)
        ticks = np.clip(least[:, :-1] - least[:, 1:], 0, 1)
        heard = ticks @ self.channel
        # Information gain = uncertainty about what we'd hear, minus the part that is just mishearing.
        gain = -(heard * np.log(heard + 1e-300)).sum(1) + ticks @ (self.channel * np.log(self.channel + 1e-300)).sum(1)
        return f"{c[(gain + self.open_bonus * self.codes[c]).argmax()]:06d}"

    def _last_guess(self, mass):
        """No more learning, so take the most marks on average: 5 per leading digit, 48 for opening."""
        value = np.zeros(1)
        for d in range(1, DIGITS + 1):
            value = np.repeat(value, 10) + 5 * mass[d]
        value += (marks(True, MAX_GUESSES, 6) - 5 * DIGITS) * self.codes
        value[self.codes == 0] = -1
        return int(value.argmax())


class Elimination:
    """Simple rival: believe the top prediction completely; start again if nothing fits."""

    def __init__(self, rng):
        self.rng, self.used, self.closed, self.restarts = rng, 0, [], 0
        self.codes = np.ones(SIZES[DIGITS], bool)

    def next_guess(self):
        return f"{self.rng.choice(np.flatnonzero(self.codes)):06d}"

    def update(self, guess, p):
        t, g = int(np.argmax(p[:DIGITS])), int(guess)
        self.used += 1
        self.closed.append(g)
        size, inner = SIZES[DIGITS - t], SIZES[DIGITS - t - 1]
        a, b = g - g % size, g - g % inner
        self.codes[:a] = self.codes[a + size:] = False
        self.codes[b:b + inner] = False
        self.codes[g] = False
        if not self.codes.any():
            self.restarts += 1
            self.codes[:] = True
            self.codes[self.closed] = False  # these are known for certain, so keep them out
