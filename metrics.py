"""Discrete communication metrics and held-out message decoding."""

import numpy as np

from config import MESSAGE_COUNT, MOVE_COUNT


EVENTS = ("predator_visible", "food_visible")


def rate(numerator, denominator) -> float | None:
    return float(numerator / denominator) if denominator else None


def joint_counts(x, y, x_size: int, y_size: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64).ravel()
    y = np.asarray(y, dtype=np.int64).ravel()
    return np.bincount(x * y_size + y, minlength=x_size * y_size).reshape(x_size, y_size)


def mutual_information(x, y, x_size: int, y_size: int) -> float | None:
    counts = joint_counts(x, y, x_size, y_size)
    total = counts.sum()
    if not total:
        return None
    joint = counts / total
    independent = joint.sum(axis=0, keepdims=True) * joint.sum(axis=1, keepdims=True)
    supported = counts > 0
    return max(0.0, float(np.sum(joint[supported] * np.log2(joint[supported] / independent[supported]))))


def probe_split(episodes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if episodes < 2:
        raise ValueError("Linear probing needs at least two complete episodes")
    indices = np.random.default_rng(seed).permutation(episodes)
    test_size = max(1, round(episodes * 0.25))
    return indices[test_size:], indices[:test_size]


def linear_probe(symbols, event, train, test) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    counts = joint_counts(symbols[train], event[train], MESSAGE_COUNT, 2)
    class_counts = counts.sum(axis=0)
    vocabulary = np.eye(MESSAGE_COUNT)
    if (class_counts > 0).all():
        X, y = np.nonzero(counts)
        # A weighted row represents every occurrence of an identical (symbol, label).
        weights = counts[X, y] * (class_counts.sum() / (2 * class_counts[y]))
        model = LogisticRegression(max_iter=300)
        model.fit(vocabulary[X], y, sample_weight=weights)
        prediction = model.predict(vocabulary)[symbols[test]]
        status = "logistic_regression"
    else:
        prediction = np.full_like(event[test], class_counts.argmax(), dtype=np.int64)
        status = "one_class_in_training"
    truth = event[test]
    false_positive = int(((prediction == 1) & ~truth).sum())
    negatives = int((~truth).sum())
    return {
        "status": status,
        "f1_macro": float(f1_score(truth.ravel(), prediction.ravel(), labels=[0, 1],
                                   average="macro", zero_division=0)),
        "false_positive_rate": rate(false_positive, negatives),
        "false_positives": false_positive,
        "negative_examples": negatives,
        "test_examples": int(truth.size),
    }


def identify_symbol(symbols, event, minimum_support: int) -> dict:
    counts = joint_counts(symbols, event, MESSAGE_COUNT, 2)
    support = counts.sum(axis=1)
    candidates = np.flatnonzero(support[1:] >= minimum_support) + 1
    if not candidates.size:
        return {"symbol": None, "sender_examples": 0, "conditional_probability": None}
    probabilities = counts[candidates, 1] / support[candidates]
    order = np.lexsort((candidates, -support[candidates], -probabilities))
    symbol = int(candidates[order[0]])
    return {
        "symbol": symbol,
        "sender_examples": int(support[symbol]),
        "conditional_probability": float(counts[symbol, 1] / support[symbol]),
    }


def context_probe(symbols,food,predator,train,test):
    """Decode four mutually exclusive contexts on held-out episodes."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    context=food.astype(np.int64)+2*predator.astype(np.int64)
    counts=joint_counts(symbols[train],context[train],MESSAGE_COUNT,4)
    codes,classes=np.nonzero(counts)
    vocabulary=np.eye(MESSAGE_COUNT)
    if len(np.unique(classes))>1:
        frequencies=counts.sum(0)
        weights=counts[codes,classes]/frequencies[classes]
        # Scale weights to the number of represented observations.
        weights*=counts.sum()/weights.sum()
        model=LogisticRegression(max_iter=300)
        model.fit(vocabulary[codes],classes,sample_weight=weights)
        prediction=model.predict(vocabulary)[symbols[test]]
    else:
        prediction=np.full_like(context[test],counts.sum(0).argmax())
    truth=context[test]
    test_counts=joint_counts(symbols[test],truth,MESSAGE_COUNT,4)
    return dict(contexts=['neither','food_only','predator_only','both'],
                macro_f1=float(f1_score(truth.ravel(),prediction.ravel(),labels=[0,1,2,3],
                                       average='macro',zero_division=0)),
                mi_bits=mutual_information(symbols[test],truth,MESSAGE_COUNT,4),
                held_out_counts=test_counts.tolist())


def task_metrics(data: dict[str, np.ndarray]) -> dict:
    caught = data["caught"]
    ticks = np.arange(1, caught.shape[1] + 1)[None, :, None]
    extra = {}
    died = caught
    if "starved" in data:
        n = caught.shape[-1]
        died = caught | data["starved"][...,:n]
        extra = dict(hare_starvation=data["starved"][...,:n].sum((1,2)).mean().item(),
                     wolf_starvation=data["starved"][...,n:].sum((1,2)).mean().item(),
                     steps_per_death=(float((died.size/died.sum())) if died.any() else None),
                     matched_invites=data["helped"].sum((1,2)).mean().item())
    latest = np.maximum.accumulate(np.where(died, ticks, 0), axis=1)
    before = np.concatenate((np.zeros_like(latest[:, :1]), latest[:, :-1]), axis=1)
    ages = ticks - before
    life_lengths = ages[caught]
    completed = ages[died]
    return {
        "prey_lifetime_until_capture_steps": float(life_lengths.mean()) if life_lengths.size else None,
        "completed_lifetime_steps": float(completed.mean()) if completed.size else None,
        **extra,
        "completed_lives": int(died.sum()),
        "censored_lives": int((latest[:, -1] < caught.shape[1]).sum()),
        "catches_per_episode": float(caught.sum(axis=(1, 2)).mean()),
        "food_eaten_per_episode": float(data["food_eaten"].sum(axis=(1, 2)).mean()),
        "prey_active_message_rate": float((data["prey_msg"] != 0).mean()),
        "predator_active_message_rate": (float((data["predator_msg"] != 0).mean())
                                          if data["predator_msg"].size else None),
    }


def cic_metrics(data: dict[str, np.ndarray], n_prey: int) -> dict:
    sources = data["senders"]
    symbols = data["heard_symbols"]
    moves = np.broadcast_to(data["move"][..., None], symbols.shape)
    active = symbols != 0
    receiver_prey = np.arange(symbols.shape[2])[None, None, :, None] < n_prey
    sender_prey = sources < n_prey
    masks = {
        "all": active,
        "prey_to_prey": active & sender_prey & receiver_prey,
        "prey_to_predator": active & sender_prey & ~receiver_prey,
        "predator_to_prey": active & ~sender_prey & receiver_prey,
        "predator_to_predator": active & ~sender_prey & ~receiver_prey,
    }
    return {
        name: {
            "mi_bits": mutual_information(symbols[mask], moves[mask], MESSAGE_COUNT, MOVE_COUNT),
            "packet_action_pairs": int(mask.sum()),
        }
        for name, mask in masks.items()
    }


def mimicry_metrics(data: dict[str, np.ndarray], n_prey: int, symbol: int | None, mode: str) -> dict:
    near = data["predator_near_prey"]
    mimic = (data["predator_msg"] == symbol) if symbol is not None else np.zeros_like(near)
    mimic_near = mimic & near
    false_food = mimic_near & ~data["predator_food_visible"]
    sources = data["senders"][:, :, :n_prey]
    # Muted uses the underlying packets as matching opportunities. The policy
    # received no packets, but the observer still knows what it would have heard.
    symbol_field = "raw_symbols" if mode == "muted" else "heard_symbols"
    predator_packets = sources >= n_prey
    packet = (predator_packets & (data[symbol_field][:, :, :n_prey] == symbol)
              if symbol is not None else np.zeros_like(predator_packets))
    approached = packet & data["moved_toward_sender"]
    return {
        "food_symbol": symbol,
        "predator_near_prey_opportunities": int(near.sum()),
        "predator_food_symbol_sends_near_prey": int(mimic_near.sum()),
        "predator_food_symbol_rate_near_prey": rate(mimic_near.sum(), near.sum()) if symbol else None,
        "predator_food_symbol_rate_far_from_prey": rate((mimic & ~near).sum(), (~near).sum()) if symbol else None,
        "no_food_visible_to_predator_given_mimic": rate(false_food.sum(), mimic_near.sum()),
        "bait_packet_opportunities": int(packet.sum()),
        "approaches_after_bait_opportunity": int(approached.sum()),
        "approach_probability": rate(approached.sum(), packet.sum()),
    }


def communication_report(
    runs: dict[str, dict[str, np.ndarray]], seed: int, n_prey: int, minimum_support: int
) -> dict:
    normal = runs["normal"]
    train, test = probe_split(normal["caught"].shape[0], seed)
    markers = {
        name: identify_symbol(normal["prey_msg"][train], normal[f"prey_{name}"][train], minimum_support)
        for name in EVENTS
    }
    for name, marker in markers.items():
        event = normal[f"prey_{name}"][test]
        symbols = normal["prey_msg"][test]
        marker["held_out_by_symbol"] = {
            str(int(x)):dict(count=int((symbols==x).sum()), probability=float(event[symbols==x].mean()))
            for x in np.unique(symbols)}
        marker["base_rate"] = float(event.mean())
        candidate = marker["symbol"]
        selected = symbols==candidate if candidate is not None else np.zeros_like(event)
        marker["candidate"] = candidate
        other_active = (symbols!=0)&(symbols!=candidate)
        marker['active_symbol_gap'] = (float(event[selected].mean()-event[other_active].mean())
                                      if selected.any() and other_active.any() else None)
        if selected.sum()<minimum_support or event[selected].mean()<event.mean()+.05:
            marker["symbol"] = None
        elif (other_active.sum()<minimum_support or marker['active_symbol_gap'] is None
              or marker['active_symbol_gap']<.05):
            marker['symbol']=None
        marker['status']='supported' if marker['symbol'] is not None else 'undetermined'
    reports = {}
    for mode, data in runs.items():
        symbols = data["prey_msg"]
        signals = {}
        for event_name in EVENTS:
            event = data[f"prey_{event_name}"]
            marker = markers[event_name]["symbol"]
            marked = symbols[test] == marker if marker is not None else np.zeros_like(event[test])
            signals[event_name] = {
                "mi_bits": mutual_information(symbols, event, MESSAGE_COUNT, 2),
                "probe": linear_probe(symbols, event, train, test),
                "marker_false_alarm_rate": rate((marked & ~event[test]).sum(), marked.sum()),
            }
        reports[mode] = {
            "task": task_metrics(data),
            "context_probe":context_probe(symbols,data['prey_food_visible'],
                                          data['prey_predator_visible'],train,test),
            "emitted_prey_signals": signals,
            "cic": cic_metrics(data, n_prey),
            "mimicry": mimicry_metrics(
                {name: values[test] for name, values in data.items()},
                n_prey, markers["food_visible"]["symbol"], mode,
            ),
        }

    def difference(a, b):
        return a - b if a is not None and b is not None else None

    return {
        "probe_discovery_episode_indices": train.tolist(),
        "probe_test_episode_indices": test.tolist(),
        "active_symbol_minimum_support": minimum_support,
        "normal_channel_markers": markers,
        "modes": reports,
        "comparisons": {
            "bait_approach_normal_minus_muted": difference(
                reports["normal"]["mimicry"]["approach_probability"],
                reports["muted"]["mimicry"]["approach_probability"],
            ),
            "cic_normal_minus_shuffled_bits": difference(
                reports["normal"]["cic"]["all"]["mi_bits"],
                reports["shuffled"]["cic"]["all"]["mi_bits"],
            ),
        },
    }
