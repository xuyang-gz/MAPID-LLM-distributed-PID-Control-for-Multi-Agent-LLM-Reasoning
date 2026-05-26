from marble.control.pid_controller import (
    DistributedPIDController,
    PIDState,
    compute_fused_error,
)


def build_state() -> PIDState:
    controller = DistributedPIDController(
        {
            "control_dims": [
                "reasoning_depth",
                "critique_strength",
                "tool_budget",
                "response_strictness",
            ],
            "c_init": [0.5, 0.5, 0.5, 0.5],
            "kp": [0.5, 0.5, 0.5, 0.5],
            "ki": [0.1, 0.1, 0.1, 0.1],
            "kd": [0.05, 0.05, 0.05, 0.05],
            "c_min": [0.1, 0.1, 0.0, 0.1],
            "c_max": [1.0, 1.0, 1.0, 1.0],
            "u_min": [-0.1, -0.1, -0.1, -0.1],
            "u_max": [0.1, 0.1, 0.1, 0.1],
            "anti_windup": True,
            "derivative_ema": 0.0,
        }
    )
    return controller.initialize_state()


def test_pid_step_updates_vector_state() -> None:
    controller = DistributedPIDController({"control_dims": ["a", "b", "c", "d"]})
    state = build_state()

    next_state, control_update = controller.step(state, [0.2, 0.2, 0.2, 0.2])

    assert control_update == [0.1, 0.1, 0.1, 0.1]
    assert next_state.c == [0.6, 0.6, 0.6, 0.6]
    assert next_state.e_prev == [0.2, 0.2, 0.2, 0.2]
    assert next_state.e_int == [0.0, 0.0, 0.0, 0.0]


def test_pid_anti_windup_and_clipping() -> None:
    controller = DistributedPIDController({"control_dims": ["a", "b", "c", "d"]})
    state = build_state()
    state.c = [0.98, 0.98, 0.98, 0.98]

    next_state, control_update = controller.step(state, [1.0, 1.0, 1.0, 1.0])

    assert control_update == [0.1, 0.1, 0.1, 0.1]
    assert next_state.c == [1.0, 1.0, 1.0, 1.0]
    assert next_state.e_int == [0.0, 0.0, 0.0, 0.0]


def test_compute_fused_error_supports_vector_mode() -> None:
    fused_error = compute_fused_error(
        local_score=0.4,
        target_score=0.9,
        neighbor_scores=[0.6, 0.8],
        alpha=0.6,
        dims=4,
        control_vector=[0.5, 0.5, 0.5, 0.5],
        target_control_vector=[0.7, 0.7, 0.7, 0.7],
        neighbor_control_vectors=[[0.6, 0.6, 0.6, 0.6]],
        score_correction_scale=0.1,
    )

    assert len(fused_error) == 4
    assert all(value > 0 for value in fused_error)


def test_compute_fused_error_prefers_control_space_equation() -> None:
    fused_error = compute_fused_error(
        local_score=0.2,
        target_score=0.9,
        neighbor_scores=[0.9],
        alpha=0.6,
        dims=4,
        control_vector=[0.5, 0.5, 0.5, 0.5],
        target_control_vector=[0.7, 0.7, 0.7, 0.7],
        neighbor_control_vectors=[[0.6, 0.6, 0.6, 0.6]],
        score_correction_scale=0.0,
    )

    assert all(abs(value - 0.16) < 1e-9 for value in fused_error)
