from experiments.latent_space_benchmark.run_benchmark import default_latent_dims_for_dimension


def test_default_latent_dims_for_d50():
    assert default_latent_dims_for_dimension(50) == [8, 16, 32]


def test_default_latent_dims_for_d100():
    assert default_latent_dims_for_dimension(100) == [16, 32, 64]
