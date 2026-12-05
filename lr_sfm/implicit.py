"""Time-conditioned neural trajectory functions for output-space flow matching."""

import torch
import torch.nn as nn


FUNCTION_SPACES = ("kinematic_function", "implicit_function", "sfm_function", "dpsf_function")


def checkpoint_function_space(state):
    if "dpsf_decoder.geometry" in state:
        return "dpsf_function"
    if "sfm_decoder.geometry" in state:
        return "sfm_function"
    if "implicit_decoder.geometry" in state:
        return "implicit_function"
    if "function.configuration" in state:
        return "kinematic_function"
    return None


def implicit_geometry_from_state(state):
    frames, hidden, dt = state["implicit_decoder.geometry"].detach().cpu().tolist()
    return int(frames), int(hidden), float(dt)


class ImplicitTrajectoryDecoder(nn.Module):
    """Shared smooth MLP conditioned on a candidate's reference-grid values.

    Conditioning determines the entire function, and time is a continuous
    input measured from the last observation. Outputs are local displacements.
    """

    def __init__(self, frames, hidden, dt):
        super().__init__()
        if frames < 1 or hidden < 1 or dt <= 0:
            raise ValueError("Implicit function requires positive frames, width, and dt")
        self.frames = frames
        self.horizon = frames * float(dt)
        self.register_buffer(
            "geometry", torch.tensor([frames, hidden, dt], dtype=torch.float64),
        )
        self.context_projection = nn.Linear(2 * frames, hidden)
        self.time_projection = nn.Linear(1, hidden, bias=False)
        self.readout = nn.Sequential(
            nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2),
        )

    def forward(self, reference_values, times=None):
        if reference_values.shape[-1] != 2 * self.frames:
            raise ValueError("Reference values must contain one 2-D position per future frame")
        if times is None:
            time = torch.arange(
                1, self.frames + 1, device=reference_values.device,
                dtype=reference_values.dtype,
            ) / self.frames
        else:
            time = torch.as_tensor(
                times, device=reference_values.device, dtype=reference_values.dtype,
            ) / self.horizon
            if time.ndim > 1:
                raise ValueError("Supply one time or a vector of times")
        time = time.unsqueeze(-1)
        trajectory_context = self.context_projection(reference_values).unsqueeze(-2)
        features = trajectory_context + self.time_projection(time)
        return time * self.readout(features)  # P(0) = 0 in the local frame.
