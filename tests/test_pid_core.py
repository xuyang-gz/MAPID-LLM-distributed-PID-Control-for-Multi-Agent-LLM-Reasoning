from mapid_llm.controls import affine_level, render_directives
from mapid_llm.pid import ControlBox, DistributedPID, PIDGains, fused_control_error


def test_affine_level():
    assert affine_level(0.65, c_min=0.1, c_max=1.0, level_min=1, level_max=10) == 7


def test_fused_control_error_dims():
    err = fused_control_error(
        control=[0.5, 0.5, 0.5, 0.5],
        reference_control=[0.8, 0.7, 0.6, 0.9],
        neighbor_controls=[[0.6, 0.4, 0.5, 0.5]],
        alpha=0.6,
    )
    assert len(err) == 4


def test_pid_step_bounded():
    ctrl = DistributedPID(PIDGains.paper_default(), ControlBox.from_scalars(4), alpha=0.6)
    state = ctrl.initialize_state([0.5, 0.5, 0.5, 0.5])
    next_state, trace = ctrl.step(state, reference_control=[1.0, 1.0, 1.0, 1.0])
    assert all(0.1 <= x <= 1.0 for x in next_state.c)
    assert all(-0.1 <= x <= 0.1 for x in trace["u_sat"])
    assert "Reasoning depth" in render_directives(next_state.c)
