import json

import pytest

from dialog_act import llm
from dialog_act.data import LabelSet, read_split

GUIDE = {
    "q": ("Question", "a question", "Is it far?"),
    "s": ("Statement", "a statement", "It's not far."),
    "b": ("Backchannel", "a sign of listening", "Uh-huh."),
    "fc": ("Closing", "ends the conversation", "Bye-bye."),
}
PRICES = (2e-6, 10e-6)


@pytest.fixture
def fake_api(monkeypatch):
    """Replace the label guide, the price list and the requests. Returns the list of requests made."""
    requests = []

    def answer(key, model, system, user, max_tokens, effort):
        requests.append({"key": key, "system": system, "user": user, "max_tokens": max_tokens, "effort": effort})
        lines = []
        for line in user.splitlines():  # a question mark makes a question, everything else a statement
            number, _, text = line.partition(" ")
            lines.append(f"{number} {'q' if text.endswith('?') else 's'}")
        return (
            "\n".join(lines),
            {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "completion_tokens_details": {"reasoning_tokens": 5},
                "cost": 0.01,
            },
            "stop",
        )

    monkeypatch.setattr(llm, "LABEL_GUIDE", GUIDE)
    monkeypatch.setattr(llm, "fetch_prices", lambda model: PRICES)
    monkeypatch.setattr(llm, "request_completion", answer)
    monkeypatch.setenv(llm.KEY_NAME, "test-key")
    return requests


def test_the_guide_describes_the_41_labels_of_the_corpus():
    assert len(llm.LABEL_GUIDE) == 41
    prompt = llm.system_prompt(list(llm.LABEL_GUIDE))
    assert "one of the 41 labels" in prompt
    for label, (name, _, example) in llm.LABEL_GUIDE.items():
        assert f"`{label}`: {name}, " in prompt and example in prompt
    assert "`sd`" not in llm.system_prompt(["b", "aa"])
    with pytest.raises(ValueError, match="no description"):
        llm.system_prompt(["sd", "not-a-label"])


def test_format_dialogue_numbers_the_utterances(data_dir):
    dialogue = read_split(data_dir, "val")[0]
    lines = llm.format_dialogue(dialogue).splitlines()
    assert len(lines) == len(dialogue)
    assert lines[0] == f"1 {dialogue.speakers[0]}: {dialogue.utterances[0]}"
    assert lines[-1].startswith(f"{len(dialogue)} ")


def test_parse_labels():
    labels = ["sd", "b", "%", "^2", 'fo_o_fw_"_by_bc']
    text = 'Here are the labels:\n1 sd\n2: `b`\n3. %\n4 - ^2\n5 fo_o_fw_"_by_bc\n'
    assert llm.parse_labels(text, 5, labels) == labels
    # an unknown label, a missing line, a number outside the dialogue and a repeated number
    assert llm.parse_labels("1 xx\n3 b\n9 sd\n3 sd", 3, labels) == [None, None, "b"]
    assert llm.parse_labels("", 2, labels) == [None, None]
    assert llm.parse_labels(None, 1, labels) == [None]


def test_score_counts_an_invalid_label_as_an_error(data_dir):
    dialogues = read_split(data_dir, "test")
    label_set = LabelSet.build(read_split(data_dir, "train"))
    predictions = {dialogue.id: list(dialogue.labels) for dialogue in dialogues}
    perfect = llm.score(dialogues, predictions, label_set)
    assert perfect["accuracy"] == 1.0 and perfect["macro_f1"] == 1.0 and perfect["n_invalid"] == 0

    predictions[dialogues[0].id][0] = None
    scores = llm.score(dialogues, predictions, label_set)
    n = sum(len(dialogue) for dialogue in dialogues)
    assert scores["n_invalid"] == 1 and scores["n_utterances"] == n
    assert scores["accuracy"] == pytest.approx((n - 1) / n)
    assert scores["dialogues"][0] == {"id": dialogues[0].id, "n": len(dialogues[0]), "correct": len(dialogues[0]) - 1}
    assert len(scores["per_label"]["f1"]) == len(label_set)
    assert scores["n_labels_scored"] == perfect["n_labels_scored"]


def test_dry_run_sends_nothing(data_dir, fake_api, tmp_path):
    assert llm.main(["--data-dir", str(data_dir), "--dry-run", "--splits", "val", "test"]) is None
    assert fake_api == [] and not list(tmp_path.glob("*.json"))
    with pytest.raises(SystemExit):
        llm.main(["--data-dir", str(data_dir)])  # neither --dry-run nor --output


def test_command_line_labels_scores_and_keeps_finished_dialogues(data_dir, fake_api, tmp_path):
    output = tmp_path / "llm.json"
    options = ["--data-dir", str(data_dir), "--output", str(output)]
    run = llm.main([*options, "--limit", "2"])
    assert len(fake_api) == 2 and set(run) == {"seed", "val"}
    assert fake_api[0]["key"] == "test-key" and fake_api[0]["effort"] == "minimal"
    assert fake_api[0]["system"] == llm.system_prompt(["b", "fc", "q", "s"])

    run = llm.main([*options, "--splits", "val", "test"])  # the two finished dialogues are not asked for again
    val, test = read_split(data_dir, "val"), read_split(data_dir, "test")
    assert len(fake_api) == len(val) + len(test)
    assert sorted(request["user"] for request in fake_api) == sorted(llm.format_dialogue(d) for d in val + test)

    result = json.loads(output.read_text())
    assert result["args"]["encoder"] == "llm" and result["args"]["model"] == llm.DEFAULT_MODEL
    assert result["usage"] == {
        "requests": 8,
        "prompt_tokens": 800,
        "completion_tokens": 160,
        "reasoning_tokens": 40,
        "cost": pytest.approx(0.08),
    }
    assert "test-key" not in output.read_text()
    assert set(result["predictions"]["test"]) == {d.id for d in test}
    scores = result["runs"][0]["test"]["best"]
    expected = sum(label in "qs" for d in test for label in d.labels) / sum(len(d) for d in test)
    assert scores["accuracy"] == run["test"]["best"]["accuracy"] == pytest.approx(expected)
    assert [d["id"] for d in scores["dialogues"]] == [d.id for d in test]

    llm.main([*options, "--splits", "val", "test"])
    assert len(fake_api) == 8  # nothing left to ask
    llm.main([*options, "--reasoning-effort", "low"])  # other settings: the stored labels are not reused
    assert len(fake_api) == 8 + len(val) and fake_api[-1]["effort"] == "low"
    assert fake_api[-1]["max_tokens"] > fake_api[0]["max_tokens"]


def test_the_cost_limit_stops_before_the_next_request(data_dir, fake_api, tmp_path):
    output = tmp_path / "llm.json"
    # Every request is reported at $0.01 and could cost about $0.005 by its token limits, so a
    # limit of $0.012 allows the first request and not the second.
    options = ["--data-dir", str(data_dir), "--output", str(output), "--reasoning-effort", "none"]
    run = llm.main([*options, "--max-cost", "0.012"])
    assert len(fake_api) == 1 and "val" not in run
    result = json.loads(output.read_text())
    assert result["usage"]["requests"] == 1 and len(result["predictions"]["val"]) == 1
    llm.main([*options, "--max-cost", "0.001"])
    assert len(fake_api) == 1


def test_the_key_comes_from_the_environment_or_a_file(tmp_path, monkeypatch):
    monkeypatch.delenv(llm.KEY_NAME, raising=False)
    env_file = tmp_path / ".env"
    with pytest.raises(SystemExit):
        llm.load_api_key(env_file)
    env_file.write_text(f'OTHER=1\nexport {llm.KEY_NAME}="from-file"\n')
    assert llm.load_api_key(env_file) == "from-file"
    monkeypatch.setenv(llm.KEY_NAME, "from-environment")
    assert llm.load_api_key(env_file) == "from-environment"


def test_call_cost_falls_back_to_the_list_prices():
    assert llm.call_cost({"cost": 0.5, "prompt_tokens": 10}, PRICES) == 0.5
    assert llm.call_cost({"prompt_tokens": 1000, "completion_tokens": 100}, PRICES) == pytest.approx(0.003)
