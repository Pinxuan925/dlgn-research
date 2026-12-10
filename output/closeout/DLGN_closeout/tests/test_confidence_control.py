import numpy as np

from dlgn_trainability.confidence_control import boost_selected_pair


def test_boost_keeps_all_corners_and_hard_selection():
    rng = np.random.default_rng(717)
    p = rng.dirichlet(np.ones(16), size=(4, 7))
    q = boost_selected_pair(p)
    truth = (np.arange(16)[:, None] >> np.arange(4)) & 1
    np.testing.assert_allclose(np.einsum("...g,gk->...k", p, truth),
                               np.einsum("...g,gk->...k", q, truth), rtol=0, atol=1e-14)
    np.testing.assert_allclose(q.sum(-1), 1, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(p.argmax(-1), q.argmax(-1))
    assert (q > 0).all() and (q.max(-1) > p.max(-1)).all()


def test_tied_uniform_gate_retains_argmax():
    p = np.full((2, 16), 1/16)
    q = boost_selected_pair(p)
    assert (q.argmax(-1) == 0).all()
