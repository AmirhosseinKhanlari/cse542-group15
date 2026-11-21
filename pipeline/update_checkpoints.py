"""Checkpoint comparison: did continuing to update help after a shift's labels arrived?

`StopUpdatingAfter` wraps an update policy so that no update happens at or after a given
opportunity. Replaying a strategy with it scores every later batch with the model exactly
as it was just before that opportunity, i.e. a saved checkpoint, while everything before
it (plan, labels, earlier updates) is identical to the continuing run. Comparing the two
runs on the same later batches shows what the updates from that point on added.
"""


class StopUpdatingAfter:
    """Delegate to `policy`, but refuse every opportunity at batch `stop_at` or later."""

    def __init__(self, policy, stop_at):
        self.policy = policy
        self.stop_at = stop_at
        self.name = f'{policy.name}, stopped from batch {stop_at}'

    def opportunity(self, t, signals):
        return t < self.stop_at and self.policy.opportunity(t, signals)

    def done(self, t, performed):
        self.policy.done(t, performed)


def first_update_using(log, phase_start):
    """Batch after which the first update that could use labels from a phase (starting at `phase_start`)
    happened, from a strategy's or keep's update log; None if there was none."""
    return next((u['after_batch'] for u in log
                 if u['newest_labelled_batch'] >= phase_start and u['action'] != 'skipped: no new labels'), None)
