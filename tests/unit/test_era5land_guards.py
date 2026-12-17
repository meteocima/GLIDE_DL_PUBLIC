"""Training guards of an ensemble member: stop a diverged run (ens_fc_v1 member 3)."""

from src.era5land.guards import diverged

# val/mae of ens_fc_v1, epochs 0-11 (emulator_runs/ens_fc_v1/member_{s}/validation/)
MEMBER_3 = [0.559, 0.317, 0.29, 0.298, 0.662, 0.573, 0.575, 0.593, 0.554, 0.544, 0.521, 5.898]
HEALTHY = {
    0: [0.425, 0.36, 0.295, 0.273, 0.285, 0.235, 0.229, 0.198, 0.213, 0.23, 0.23, 0.194],
    1: [0.437, 0.446, 0.284, 0.284, 0.243, 0.243, 0.254, 0.234, 0.202, 0.191, 0.187, 0.214],
    2: [0.422, 0.311, 0.316, 0.26, 0.255, 0.238, 0.219, 0.203, 0.252, 0.23, 0.195, 0.19],
}


def first_stop(history):
    return next((i for i in range(len(history)) if diverged(history[: i + 1])), None)


def test_member_3_is_stopped_at_epoch_5():
    # 0.662 and 0.573 are both above 1.5 x 0.29, its best so far
    assert first_stop(MEMBER_3) == 5


def test_healthy_members_are_never_stopped():
    for history in HEALTHY.values():
        assert first_stop(history) is None


def test_one_bad_epoch_is_not_enough():
    assert not diverged([0.3, 0.2, 0.5])
    assert diverged([0.3, 0.2, 0.5, 0.31])
