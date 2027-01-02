"""Replayable launch decisions and single-writer, immutable round snapshots."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid, digest_file, digest_int
from .adaptive import AdaptiveFrameSelection, select_adaptive_frames
from .frontier import FrontierSelection, select_frontier_frames
from .starts import StartingFrameSelection, select_starting_frames


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _decision(draw):
    if not isinstance(
        draw, (AdaptiveFrameSelection, StartingFrameSelection, FrontierSelection)
    ):
        _invalid("frame_selection", "a public starting or adaptive frame selection")
    data = asdict(draw)
    data["metadata"] = {k: v for k, v in draw.metadata.items() if k != "attribution"}
    return json.dumps(
        data, default=lambda x: x.tolist(), sort_keys=True, allow_nan=False
    )


def _replay(decision):
    data = json.loads(decision)
    kw = dict(
        source_indices=data["candidate_sources"],
        n_starts=len(data["indices"]),
        seed=data["seed"],
    )
    if "features" in data:
        draw = select_frontier_frames(
            **kw,
            frontier=data["policy"],
            **{
                k: data[k]
                for k in (
                    "features",
                    "feature_cells",
                    "previous_weights",
                    "max_change",
                    "n_neighbors",
                    "n_candidates",
                )
            },
        )
    elif "policy" in data:
        b = data["bandit"] or {}
        draw = select_adaptive_frames(
            **kw,
            cells=data["cells"],
            policy=data["policy"],
            goal_scores=data["goal_scores"],
            scaled_distances=data["scaled_distances"],
            state_probabilities=b.get("state_probabilities"),
            exploration=b.get("exploration"),
        )
    else:
        draw = select_starting_frames(**kw, strata=data["strata"])
    if _decision(draw) != decision:
        _invalid(
            "frame_selection",
            "a reproducible selection in the recorded NumPy environment",
        )
    return draw


@dataclass(frozen=True)
class RoundAttempt:
    """One completed or interrupted invocation. A failed attempt has no output."""

    child: int
    completed_steps: int
    output_file: str | None
    sha256: str | None


@dataclass(frozen=True)
class AdaptiveRound:
    """One fixed launch batch. Each child index refers to a single proposal.

    Persist a plan before launching. Use one coordinating writer. After each
    outcome save the returned round under a fresh name. Retry pending slots
    with the saved seeds and their original parent frames. The application
    handles engine checkpoints and reconciles in-flight jobs before retry.
    """

    campaign_id: str
    round_id: int
    protocol: str
    steps_per_child: int
    seed: int
    child_seeds: tuple[int, ...]
    decision: str
    attempts: tuple[RoundAttempt, ...] = ()

    @property
    def pending(self):
        done = {a.child for a in self.attempts if a.output_file is not None}
        return tuple(i for i in range(len(self.child_seeds)) if i not in done)

    @property
    def attempted_steps(self):
        return sum(a.completed_steps for a in self.attempts)

    @property
    def accepted_steps(self):
        return (len(self.child_seeds) - len(self.pending)) * self.steps_per_child

    def replay(self):
        """Recompute every draw and compare its inputs, scores and probabilities."""
        return _replay(self.decision)

    def with_attempt(self, child, *, completed_steps, output_file=None):
        """Record a failure or bind a complete, unique local output by checksum.

        Use the actual integrated cost of this invocation, including partial
        work lost on failure. Retries start again at the selected frame.
        """
        i = digest_int(child, "child")
        steps = digest_int(completed_steps, "completed_steps")
        if i not in self.pending or steps > self.steps_per_child:
            _invalid("child", "a pending slot with work inside its step budget")
        path = checksum = None
        if output_file is not None:
            file = digest_file(output_file, "output_file").resolve()
            if (
                steps != self.steps_per_child
                or not file.is_file()
                or not file.stat().st_size
            ):
                _invalid("output_file", "a complete nonempty child output")
            if any(
                a.output_file and file.samefile(a.output_file) for a in self.attempts
            ):
                _invalid("output_file", "one distinct output per completed child")
            path, checksum = str(file), _fingerprint(file)
        return replace(
            self, attempts=(*self.attempts, RoundAttempt(i, steps, path, checksum))
        )

    def save(self, archive_file):
        """Publish a complete JSON snapshot atomically without replacing any file."""
        path = digest_file(archive_file, "archive_file")
        data = {"version": 1, "round": asdict(self)}
        data["sha256"] = hashlib.sha256(_json(data).encode()).hexdigest()
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
        try:
            with name.open("wb") as stream:
                stream.write(_json(data).encode())
                stream.flush()
                os.fsync(stream.fileno())
            os.link(name, path)
        finally:
            name.unlink()


@signal(tags=["sampling"])
@arg_digest()
def plan_adaptive_round(
    frame_selection,
    *,
    campaign_id: str,
    round_id: int,
    protocol: str,
    steps_per_child: int,
    seed: int,
    skip_digestion: bool = False,
) -> AdaptiveRound:
    """Freeze a decision and derive positive 31-bit dynamics seeds by round.

    Describe the source archive identity, velocity rule, model, definitions,
    engine and settings in protocol. Supply an independent seed per campaign.
    Keep the ordered eligible table and the model frozen until all outcomes
    are reconciled. Conditional selection probabilities describe proposals.
    """
    if not all(isinstance(x, str) and x.strip() for x in (campaign_id, protocol)):
        _invalid("protocol", "a nonempty campaign identity and protocol")
    decision = _decision(frame_selection)
    count = len(_replay(decision).indices)
    generator = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(round_id,))
    )
    seeds = tuple(
        int(x) + 1 for x in generator.choice(2**31 - 1, size=count, replace=False)
    )
    record("landscapemt.sampling.plan_adaptive_round", ())
    return AdaptiveRound(
        campaign_id, round_id, protocol, steps_per_child, seed, seeds, decision
    )


@signal(tags=["sampling"])
@arg_digest()
def load_adaptive_round(
    archive_file, *, resolve_links: bool = False, skip_digestion: bool = False
) -> AdaptiveRound:
    """Verify a trusted local snapshot by replay, then verify all child files.

    For a trusted directory moved behind a symbolic link, set resolve_links
    to compare the resolved output paths. The original absolute paths must
    still lead to the recorded files. The snapshot and child checksums are
    verified in both modes. The returned plan uses the current physical paths.
    """
    data = json.loads(archive_file.read_text())
    if (
        not isinstance(data, dict)
        or data.pop("sha256", None) != hashlib.sha256(_json(data).encode()).hexdigest()
        or data.get("version") != 1
    ):
        _invalid("archive_file", "an intact version 1 round")
    saved = data["round"]
    plan = plan_adaptive_round(
        _replay(saved["decision"]),
        **{
            k: saved[k]
            for k in ("campaign_id", "round_id", "protocol", "steps_per_child", "seed")
        },
    )
    for a in saved["attempts"]:
        path = a["output_file"]
        if resolve_links and path is not None:
            if not isinstance(path, str) or not Path(path).is_absolute():
                _invalid("archive_file", "absolute output paths")
            # The original snapshot digest was checked before resolving aliases.
            a["output_file"] = str(Path(path).resolve())
        plan = plan.with_attempt(
            a["child"],
            completed_steps=a["completed_steps"],
            output_file=a["output_file"],
        )
    if _json(asdict(plan)) != _json(saved):
        _invalid("archive_file", "the original launch plan and unchanged child files")
    return plan
