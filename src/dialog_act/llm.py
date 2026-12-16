"""A large language model as a reference point: it labels whole dialogues without any training.

The model gets a description of every label and one dialogue per request, and returns one
label per utterance. Nothing is trained, so the row it gives is a reference point beside the
trained models and not a like-for-like comparison::

    python -m dialog_act.llm --dry-run --splits val test          # requests, tokens and cost; sends nothing
    python -m dialog_act.llm --splits val --limit 2 --output results/llm_opus.json
    python -m dialog_act.llm --splits val test --output results/llm_opus.json

The requests go to OpenRouter and cost money. The key is read from the environment variable
``OPENROUTER_API_KEY`` or from a ``.env`` file in the working directory. A run stops before
the request that could take its spending above ``--max-cost``. The labels of every finished
dialogue are stored in ``--output``, and a later run with the same model and prompt asks for
the missing dialogues only.

**This sends corpus text to a third party.** Check the terms of the corpus first. The
default split is the validation split: wording of the prompt is to be settled there, and the
test split labelled once at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from dialog_act.data import LabelSet, read_split
from dialog_act.metrics import evaluate

logger = logging.getLogger("dialog_act.llm")

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
KEY_NAME = "OPENROUTER_API_KEY"
DEFAULT_MODEL = "anthropic/claude-opus-5.5"
# Reasoning effort and the output tokens set aside for it. Reasoning counts against the limit
# of a request, and some models, Claude Opus 5.5 among them, do not accept "none".
EFFORTS = {"none": 0, "minimal": 2000, "low": 4000, "medium": 8000, "high": 16000}
RETRY_STATUS = (408, 429, 500, 502, 503, 524, 529)

# Name, description and an example of every label, after the SWBD-DAMSL coders' manual
# (Jurafsky et al., 1997) and the table of Stolcke et al. (2000), most frequent first.
LABEL_GUIDE = {
    "sd": (
        "Statement-non-opinion",
        "a statement of fact or a description, also of the speaker's own life",
        "Me, I'm in the legal department.",
    ),
    "b": ("Acknowledge (Backchannel)", "a short sign that the listener follows, without taking the turn", "Uh-huh."),
    "sv": ("Statement-opinion", "a statement of the speaker's opinion or belief", "I think it's great."),
    "aa": ("Agree/Accept", "agreement with an opinion or acceptance of a proposal", "That's exactly it."),
    "%": (
        "Abandoned or Turn-Exit, Uninterpretable",
        "an utterance that is broken off or cannot be understood",
        "So, --",
    ),
    "ba": ("Appreciation", "an evaluating or sympathetic reaction to what the other said", "I can imagine."),
    "qy": (
        "Yes-No-Question",
        "a question in question form that asks for yes or no",
        "Do you have to have any special training?",
    ),
    "ny": ("Yes answers", "a plain yes as the answer to a question", "Yes."),
    "fc": ("Conventional-closing", "a formula that ends the conversation", "Well, it's been nice talking to you."),
    "qw": ("Wh-Question", "a question with a question word", "Well, how old are you?"),
    "nn": ("No answers", "a plain no as the answer to a question", "No."),
    "bk": ("Response Acknowledgement", "acknowledges an answer or new information", "Oh, okay."),
    "h": ("Hedge", "the speaker says they are unsure or cannot say", "I don't know if I'm making any sense or not."),
    "qy^d": (
        "Declarative Yes-No-Question",
        "a yes-no question with the word order of a statement",
        "So you can afford to get a house?",
    ),
    'fo_o_fw_"_by_bc': (
        "Other",
        "other forward-looking or conventional utterances that fit no other label",
        "Well give me a break, you know.",
    ),
    "bh": ("Backchannel in question form", "a short question that only shows interest", "Is that right?"),
    "^q": ("Quotation", "the speaker quotes what someone said", "You can't be pregnant and have cats."),
    "bf": (
        "Summarize/reformulate",
        "restates what the other speaker said in other words",
        "Oh, you mean you switched schools for the kids.",
    ),
    "na": ("Affirmative non-yes answers", "an affirmative answer without the word yes", "It is."),
    "ad": ("Action-directive", "a request, command or suggestion to do something", "Why don't you go first."),
    "^2": ("Collaborative Completion", "completes the other speaker's utterance", "Who aren't contributing."),
    "b^m": ("Repeat-phrase", "repeats part of what the other speaker just said", "Oh, fajitas."),
    "qo": ("Open-Question", "an open question that asks for the other's view or experience", "How about you?"),
    "qh": ("Rhetorical-Questions", "a question that expects no answer", "Who would steal a newspaper?"),
    "^h": ("Hold before answer/agreement", "holds the turn before the actual answer", "I'm drawing a blank."),
    "ar": ("Reject", "disagreement with an opinion or rejection of a proposal", "Well, no."),
    "ng": ("Negative non-no answers", "a negative answer without the word no", "Uh, not a whole lot."),
    "br": ("Signal-non-understanding", "shows that the speaker did not hear or understand", "Excuse me?"),
    "no": ("Other answers", "an answer that is neither affirmative nor negative", "I don't know."),
    "fp": ("Conventional-opening", "a greeting or formula that opens the conversation", "How are you?"),
    "qrr": ("Or-Clause", "an or-question, or an alternative added to a question", "or is it more of a company?"),
    "arp_nd": (
        "Dispreferred answers",
        "a hedged, indirect negative answer or partial rejection",
        "Well, not so much that.",
    ),
    "t3": ("3rd-party-talk", "talk to someone who is not part of the call", "My goodness, Diane, get down from there."),
    "oo_co_cc": (
        "Offers, Options, Commits",
        "the speaker offers or commits to do something",
        "I'll have to check that out.",
    ),
    "t1": ("Self-talk", "the speaker talks to themselves", "What's the word I'm looking for."),
    "bd": ("Downplayer", "plays down an apology, thanks or compliment", "That's all right."),
    "aap_am": ("Maybe/Accept-part", "partial or uncertain agreement", "Something like that."),
    "^g": ("Tag-Question", "a short question tag added after a statement", "Right?"),
    "qw^d": (
        "Declarative Wh-Question",
        "a wh-question with the word order of a statement",
        "You are what kind of buff?",
    ),
    "fa": ("Apology", "an apology", "I'm sorry."),
    "ft": ("Thanking", "thanks", "Hey, thanks a lot."),
}

INSTRUCTIONS = """\
You annotate telephone conversations between two strangers, from the Switchboard corpus, \
with dialogue acts of the SWBD-DAMSL tag set.

The conversation has one utterance per line: the number of the utterance, the speaker (A or \
B) and what was said. Give every utterance exactly one of the {n} labels below. The label \
depends on the conversation as well as on the words: the same "Uh-huh." is a yes answer \
after a yes-no question and a backchannel while the other person is talking. A turn of one \
speaker can be divided into several utterances, and each of them gets its own label.

Labels, as `label`: name, description, example:

{guide}

Answer with one line per utterance and nothing else: the number of the utterance, a space \
and the label. For example:

1 fp
2 qy
3 ny"""

_LINE = re.compile(r"^\s*(\d+)[\s.:|)\-]+`?(\S+?)`?\s*$")


def system_prompt(labels):
    """The instructions with the description of every label of ``labels``."""
    missing = sorted(set(labels) - set(LABEL_GUIDE))
    if missing:
        raise ValueError(f"no description for the labels {missing}")
    wanted = set(labels)
    lines = [
        "`{}`: {}, {}. Example: {}".format(label, *entry) for label, entry in LABEL_GUIDE.items() if label in wanted
    ]
    return INSTRUCTIONS.format(n=len(wanted), guide="\n".join(lines))


def format_dialogue(dialogue):
    """The utterances of a dialogue as numbered lines, ``1 A: Hello.``"""
    return "\n".join(
        f"{number} {speaker}: {text}"
        for number, (speaker, text) in enumerate(zip(dialogue.speakers, dialogue.utterances), start=1)
    )


def parse_labels(text, n_utterances, labels):
    """Read ``<number> <label>`` lines of an answer into a list of ``n_utterances`` labels.

    An utterance without a line, or with a label outside ``labels``, gets None. Of two lines
    with the same number the first counts.
    """
    known = set(labels)
    result = [None] * n_utterances
    seen = set()
    for line in (text or "").splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        number, label = int(match.group(1)), match.group(2)
        if 1 <= number <= n_utterances and number not in seen:
            seen.add(number)
            result[number - 1] = label if label in known else None
    return result


def score(dialogues, predictions, label_set):
    """Scores in the form of `dialog_act.trainer.Trainer.evaluate` with ``detail=True``.

    ``predictions`` maps the id of a dialogue to its labels. An utterance without a valid
    label counts as an error and is added up under ``n_invalid``.
    """
    n_labels = len(label_set)
    invalid = n_labels  # an extra label that no utterance has, so that it is never correct
    gold = [label_set.encode(dialogue.labels) for dialogue in dialogues]
    predicted = [[label_set.index.get(label, invalid) for label in predictions[dialogue.id]] for dialogue in dialogues]
    scores = evaluate(gold, predicted, n_labels + 1)
    per_label = {name: values[:n_labels].tolist() for name, values in scores.pop("per_label").items()}
    return {
        **scores,
        "n_invalid": sum(row.count(invalid) for row in predicted),
        "per_label": per_label,
        "dialogues": [
            {"id": dialogue.id, "n": len(g), "correct": sum(a == b for a, b in zip(g, p))}
            for dialogue, g, p in zip(dialogues, gold, predicted)
        ],
    }


def estimate_tokens(text):
    """A cautious token count for cost estimates: three characters per token."""
    return -(-len(text) // 3)


def output_limit(n_utterances, effort):
    """Output tokens allowed for a dialogue: its label lines and the room for reasoning."""
    return 16 * n_utterances + 300 + EFFORTS[effort]


def load_api_key(env_file=".env"):
    """The key from the environment, or from a ``NAME=value`` line of ``env_file``."""
    key = os.environ.get(KEY_NAME)
    path = Path(env_file)
    if not key and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == KEY_NAME:
                key = value.strip().strip("'\"")
    if not key:
        raise SystemExit(f"{KEY_NAME} is not set and not in {env_file}")
    return key


def fetch_prices(model):
    """Prices of ``model`` in USD per token, ``(input, output)``, from the public model list."""
    request = urllib.request.Request(MODELS_URL, headers={"User-Agent": "dialog-act"})
    with urllib.request.urlopen(request, timeout=60) as response:
        models = json.load(response)["data"]
    for entry in models:
        if entry["id"] == model:
            return float(entry["pricing"]["prompt"]), float(entry["pricing"]["completion"])
    raise SystemExit(f"OpenRouter lists no model {model!r}")


def request_completion(key, model, system, user, max_tokens, effort, attempts=4):
    """One chat completion. Returns the text of the answer, the usage and the reason it ended."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "reasoning": {"effort": effort},
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "dialog-act"}
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(API_URL, data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            if error.code not in RETRY_STATUS or attempt == attempts:
                raise SystemExit(f"OpenRouter answered {error.code}: {detail}") from None
            logger.warning("OpenRouter answered %d, attempt %d of %d", error.code, attempt, attempts)
            time.sleep(10 * attempt)
            continue
        if "choices" not in data:  # an error of the provider can arrive with status 200
            raise SystemExit(f"OpenRouter returned no answer: {json.dumps(data)[:500]}")
        choice = data["choices"][0]
        return choice["message"].get("content") or "", data.get("usage") or {}, choice.get("finish_reason")
    raise AssertionError("unreachable")


def call_cost(usage, prices):
    """Cost of a request in USD: as reported, or from the token counts and list prices."""
    if usage.get("cost") is not None:
        return float(usage["cost"])
    return usage.get("prompt_tokens", 0) * prices[0] + usage.get("completion_tokens", 0) * prices[1]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model id of OpenRouter")
    parser.add_argument("--splits", nargs="+", choices=("val", "test"), default=["val"])
    parser.add_argument("--limit", type=int, help="label only the first N dialogues of every split")
    parser.add_argument("--reasoning-effort", choices=tuple(EFFORTS), default="minimal", help="none turns it off")
    parser.add_argument("--max-cost", type=float, default=5.0, help="stop before a request could pass this, in USD")
    parser.add_argument("--dry-run", action="store_true", help="print requests, tokens and cost; send nothing")
    parser.add_argument("--env-file", default=".env", help=f"file with a {KEY_NAME}=... line")
    parser.add_argument("--output", help="JSON file for labels and scores; finished dialogues in it are kept")
    return parser


def load_state(path, model, system, effort):
    """Labels and usage stored by an earlier run with the same model, prompt and reasoning effort."""
    counts = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost": 0.0}
    empty = {"predictions": {}, "usage": counts}
    if not path or not Path(path).exists():
        return empty
    stored = json.loads(Path(path).read_text(encoding="utf-8"))
    same = (stored["args"]["model"], stored["prompt"], stored["args"]["reasoning_effort"]) == (model, system, effort)
    if not same:
        logger.warning("%s was written with another model or prompt; its labels are not reused", path)
        return empty
    return {"predictions": stored["predictions"], "usage": stored["usage"]}


def write_results(path, args, system, label_set, dialogues, state):
    """Write labels, usage and, for every split that is labelled completely, its scores."""
    run = {"seed": 0}
    for split, items in dialogues.items():
        if all(dialogue.id in state["predictions"].get(split, {}) for dialogue in items):
            run[split] = {"best": score(items, state["predictions"][split], label_set)}
    payload = {
        "args": {**vars(args), "encoder": "llm"},
        "data": {f"n_{split}": len(items) for split, items in dialogues.items()},
        "labels": label_set.labels,
        "prompt": system,
        "usage": state["usage"],
        "runs": [run],
        "predictions": state["predictions"],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return run


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run and not args.output:
        parser.error("--output is needed unless --dry-run is given")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    label_set = LabelSet.build(read_split(args.data_dir, "train"))
    system = system_prompt(label_set.labels)
    # Both splits are read, so that the scores of a split labelled by an earlier run stay in the file.
    dialogues = {split: read_split(args.data_dir, split)[: args.limit] for split in ("val", "test")}
    state = load_state(args.output, args.model, system, args.reasoning_effort)
    todo = [
        (split, dialogue)
        for split in args.splits
        for dialogue in dialogues[split]
        if dialogue.id not in state["predictions"].get(split, {})
    ]

    prices = fetch_prices(args.model)
    system_tokens = estimate_tokens(system)
    worst = [
        (system_tokens + estimate_tokens(format_dialogue(dialogue))) * prices[0]
        + output_limit(len(dialogue), args.reasoning_effort) * prices[1]
        for _, dialogue in todo
    ]
    n_input = sum(system_tokens + estimate_tokens(format_dialogue(dialogue)) for _, dialogue in todo)
    n_lines = sum(len(dialogue) for _, dialogue in todo)
    logger.info(
        "%s, reasoning %s: %d requests, %d utterances, prompt of about %d tokens",
        args.model,
        args.reasoning_effort,
        len(todo),
        n_lines,
        system_tokens,
    )
    logger.info(
        "about %d input tokens and %d output tokens of labels: about $%.2f, and at most $%.2f if every answer "
        "runs to its limit (spent so far: $%.2f, limit: $%.2f)",
        n_input,
        6 * n_lines,
        n_input * prices[0] + 6 * n_lines * prices[1],
        sum(worst),
        state["usage"]["cost"],
        args.max_cost,
    )
    if args.dry_run:
        return None

    key = load_api_key(args.env_file)
    usage = state["usage"]
    for (split, dialogue), worst_cost in zip(todo, worst):
        if usage["cost"] + worst_cost > args.max_cost:
            logger.warning("stopped: the next request could take the cost above $%.2f", args.max_cost)
            break
        limit = output_limit(len(dialogue), args.reasoning_effort)
        text, used, finish = request_completion(
            key, args.model, system, format_dialogue(dialogue), limit, args.reasoning_effort
        )
        labels = parse_labels(text, len(dialogue), label_set.labels)
        usage["requests"] += 1
        usage["prompt_tokens"] += used.get("prompt_tokens", 0)
        usage["completion_tokens"] += used.get("completion_tokens", 0)
        usage["reasoning_tokens"] += (used.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        usage["cost"] += call_cost(used, prices)
        correct = sum(a == b for a, b in zip(labels, dialogue.labels))
        logger.info(
            "%s %s: %d of %d correct, %d without a valid label, %s, $%.2f in all",
            split,
            dialogue.id,
            correct,
            len(dialogue),
            labels.count(None),
            finish,
            usage["cost"],
        )
        state["predictions"].setdefault(split, {})[dialogue.id] = labels
        write_results(args.output, args, system, label_set, dialogues, state)  # after every dialogue

    run = write_results(args.output, args, system, label_set, dialogues, state)
    for split in dialogues:
        if split in run:
            scores = run[split]["best"]
            logger.info("%s accuracy %.4f, macro F1 %.4f", split, scores["accuracy"], scores["macro_f1"])
    return run


if __name__ == "__main__":
    main()
