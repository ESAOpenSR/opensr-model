from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from opensr_model.diffusion.latentdiffusion import LatentDiffusion
from opensr_model.diffusion.utils import (
    DDIMSampler,
    extract_into_tensor,
    make_beta_schedule,
    make_ddim_sampling_parameters,
    make_ddim_timesteps,
    noise_like,
)


@pytest.mark.parametrize("schedule", ["linear", "cosine", "sqrt_linear", "sqrt"])
def test_beta_schedules_are_finite_bounded_and_have_requested_length(schedule) -> None:
    betas = make_beta_schedule(schedule, 20, linear_start=1e-4, linear_end=2e-2)

    assert betas.shape == (20,)
    assert np.isfinite(betas).all()
    assert ((betas > 0) & (betas < 1)).all()


def test_uniform_ddim_schedule_and_eta_zero_are_deterministic() -> None:
    timesteps = make_ddim_timesteps("uniform", 4, 20, verbose=False)
    alphas = np.linspace(0.99, 0.7, 20)
    sigmas, selected, previous = make_ddim_sampling_parameters(
        alphas, timesteps, eta=0.0, verbose=False
    )

    assert np.array_equal(timesteps, np.array([1, 6, 11, 16]))
    assert np.array_equal(selected, alphas[timesteps])
    assert previous[0] == alphas[0]
    assert np.count_nonzero(sigmas) == 0


@pytest.mark.parametrize("steps", [37, 100, 111, 250, 333, 500, 501, 999, 1000])
def test_uniform_ddim_schedule_returns_requested_valid_timesteps(steps) -> None:
    timesteps = make_ddim_timesteps("uniform", steps, 1000, verbose=False)
    alphas = np.linspace(0.9999, 0.01, 1000)
    sigmas, selected, previous = make_ddim_sampling_parameters(
        alphas, timesteps, eta=1.0, verbose=False
    )

    assert timesteps.shape == (steps,)
    assert timesteps[0] >= 0
    assert timesteps[-1] < 1000
    assert np.all(np.diff(timesteps) > 0)
    assert selected.shape == (steps,)
    assert previous.shape == (steps,)
    assert sigmas.shape == (steps,)
    assert np.isfinite(sigmas).all()
    if steps == 1000:
        assert np.array_equal(timesteps, np.arange(1000))
    elif 1000 % steps == 0:
        expected = np.arange(steps) * (1000 // steps) + 1
        assert np.array_equal(timesteps, expected)


@pytest.mark.parametrize("method", ["uniform", "quad"])
@pytest.mark.parametrize("steps", [37, 1000])
@pytest.mark.parametrize(
    "steps_type,total_type",
    [(np.uint64, int), (int, np.uint64), (np.uint64, np.uint64)],
)
def test_ddim_schedule_accepts_uint64_counts(
    method, steps, steps_type, total_type
) -> None:
    expected = make_ddim_timesteps(method, steps, 1000, verbose=False)
    timesteps = make_ddim_timesteps(
        method, steps_type(steps), total_type(1000), verbose=False
    )

    assert np.issubdtype(timesteps.dtype, np.integer)
    np.testing.assert_array_equal(timesteps, expected)
    alphas = np.linspace(0.9999, 0.01, 1000)
    _, selected, _ = make_ddim_sampling_parameters(
        alphas, timesteps, eta=0.0, verbose=False
    )
    np.testing.assert_array_equal(selected, alphas[expected])


def test_full_ddim_schedule_uses_clean_data_as_previous_alpha() -> None:
    alphas = np.linspace(0.9999, 0.01, 1000)
    timesteps = make_ddim_timesteps("uniform", 1000, 1000, verbose=False)
    sigmas, selected, previous = make_ddim_sampling_parameters(
        alphas, timesteps, eta=1.0, verbose=False
    )

    assert np.array_equal(selected, alphas)
    assert previous[0] == 1.0
    assert np.array_equal(previous[1:], alphas[:-1])
    assert sigmas[0] == 0.0


@pytest.mark.parametrize("steps,total", [(0, 1000), (-1, 1000), (1001, 1000)])
def test_ddim_schedule_rejects_invalid_timestep_counts(steps, total) -> None:
    with pytest.raises(ValueError):
        make_ddim_timesteps("uniform", steps, total, verbose=False)


def test_original_step_ddim_sampling_uses_sampler_sigma_schedule() -> None:
    class TinyModel:
        num_timesteps = 4
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.betas = torch.linspace(1e-4, 2e-2, self.num_timesteps)
            self.alphas_cumprod = torch.cumprod(1 - self.betas, dim=0)
            self.alphas_cumprod_prev = torch.cat(
                (torch.ones(1), self.alphas_cumprod[:-1])
            )
            self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)

        @staticmethod
        def apply_model(x, timestep, conditioning):
            return torch.zeros_like(x)

    model = TinyModel()
    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=4, ddim_eta=1.0, verbose=False)

    assert np.array_equal(sampler.ddim_timesteps, np.arange(4))
    assert hasattr(sampler, "ddim_sigmas_for_original_num_steps")
    assert not hasattr(model, "ddim_sigmas_for_original_num_steps")

    latent = torch.ones(1, 1, 2, 2)
    samples, predicted_clean = sampler.p_sample_ddim(
        x=latent,
        c=torch.zeros_like(latent),
        t=3,
        index=3,
        use_original_steps=True,
        temperature=0.0,
    )

    assert samples.shape == latent.shape
    assert predicted_clean.shape == latent.shape
    assert torch.isfinite(samples).all()


def test_q_sample_uses_the_requested_timestep_coefficients() -> None:
    diffusion = SimpleNamespace(
        sqrt_alphas_cumprod=torch.tensor([1.0, 0.5]),
        sqrt_one_minus_alphas_cumprod=torch.tensor([0.0, 0.25]),
    )
    clean = torch.full((2, 1, 2, 2), 4.0)
    noise = torch.full_like(clean, 8.0)
    timesteps = torch.tensor([0, 1])

    result = LatentDiffusion.q_sample(diffusion, clean, timesteps, noise)

    assert torch.equal(result[0], clean[0])
    assert torch.equal(result[1], torch.full((1, 2, 2), 4.0))
    assert extract_into_tensor(
        torch.tensor([2.0, 3.0]), timesteps, clean.shape
    ).shape == (
        2,
        1,
        1,
        1,
    )


def test_ddim_reverse_step_with_zero_noise_matches_closed_form() -> None:
    class ZeroNoiseModel:
        num_timesteps = 4
        device = torch.device("cpu")
        alphas_cumprod = torch.tensor([0.9, 0.8, 0.7, 0.6])
        alphas_cumprod_prev = torch.tensor([0.9, 0.9, 0.8, 0.7])
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)
        betas = torch.ones(4) * 0.1

        @staticmethod
        def apply_model(x, timestep, conditioning):
            return torch.zeros_like(x)

    sampler = DDIMSampler(ZeroNoiseModel())
    sampler.make_schedule(ddim_num_steps=2, ddim_eta=0.0, verbose=False)
    latent = torch.ones(2, 1, 2, 2)

    previous, predicted_clean = sampler.p_sample_ddim(
        latent, torch.zeros_like(latent), t=3, index=1, temperature=100.0
    )

    expected_clean = latent / torch.as_tensor(sampler.ddim_alphas[1]).sqrt()
    expected_previous = (
        torch.as_tensor(sampler.ddim_alphas_prev[1]).sqrt() * expected_clean
    )
    assert torch.allclose(predicted_clean, expected_clean)
    assert torch.allclose(previous, expected_previous)


def test_repeated_noise_reuses_one_draw_for_every_batch_item() -> None:
    repeated = noise_like((4, 2, 3, 3), "cpu", repeat=True)
    independent = noise_like((4, 2, 3, 3), "cpu", repeat=False)

    assert torch.equal(repeated[0], repeated[1])
    assert not torch.equal(independent[0], independent[1])
