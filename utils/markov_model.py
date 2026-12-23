import re
import random


def build_progression_matrix(states):
    """Transition matrix for an ordered list of states.

    The weights are a fixed prior, not learned from data: the next state is the most likely
    move, longer jumps halve in weight with each step, and moving back is less likely than
    moving forward. The final state mostly stays where it is.
    """
    n = len(states)
    matrix = []
    for i in range(n):
        weights = []
        for j in range(n):
            if j > i:
                weights.append(0.5 ** (j - i))
            elif j == i:
                weights.append(1.0 if i == n - 1 else 0.0)
            else:
                weights.append(0.5 ** (i - j + 1))
        total = sum(weights)
        matrix.append([w / total for w in weights])
    return matrix


# A stated plan to go back to study, e.g. "I want to pursue a PhD". A stated plan is required
# because words such as "research" alone appear in most resumes.
_STUDY_PIVOT = re.compile(
    r"\b(want|plan|planning|hope|hoping|intend|aim|decided|like|going)\s+to\b[^.!?\n]{0,80}"
    r"\b(study|studies|research|academic|academia|phd|ph\.d|sabbatical|university)\b"
)


def _detect_intent(text):
    """Return "study" for a stated plan to return to study or research, else "forward"."""
    return "study" if _STUDY_PIVOT.search(text.lower()) else "forward"


def predict_next_state(states, matrix, current_state, text=None, deterministic=True, domain=None):
    """Predict the state that follows current_state.

    A stated plan to return to study steps back one state, but only for career inputs.
    """
    result = {}
    try:
        if not states or current_state not in states:
            raise ValueError("Invalid or missing states.")

        idx = states.index(current_state)
        probs = matrix[idx][:]

        is_career = (domain or "").strip().lower() == "career"
        if text and is_career and idx > 0 and _detect_intent(text) == "study":
            # Keep only the moves back; the closest one is the most likely.
            probs = [p if j < idx else 0.0 for j, p in enumerate(probs)]
            total = sum(probs)
            probs = [p / total for p in probs]

        next_state = states[probs.index(max(probs))] if deterministic else random.choices(states, weights=probs, k=1)[0]

        result = {
            "current_state": current_state,
            "next_state": next_state,
            "probs": probs,
            "states": states,
        }

    except Exception as e:
        result["error"] = f"Markov prediction error: {e}"

    return result
