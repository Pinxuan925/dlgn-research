import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_adam_geometry import combine_delta


def test_crossed_displacements_have_requested_lengths_and_directions():
    generator=torch.Generator().manual_seed(2333)
    keep=torch.randn((3,7,16),generator=generator,dtype=torch.float64)
    reset=torch.randn((3,7,16),generator=generator,dtype=torch.float64)*15
    length=combine_delta(keep,reset,"length_only")
    direction=combine_delta(keep,reset,"direction_only")
    norm=lambda x:x.flatten(1).norm(dim=-1)
    torch.testing.assert_close(norm(length),norm(reset))
    torch.testing.assert_close(norm(direction),norm(keep))
    torch.testing.assert_close(length/norm(length)[:,None,None],keep/norm(keep)[:,None,None])
    torch.testing.assert_close(direction/norm(direction)[:,None,None],reset/norm(reset)[:,None,None])
    assert torch.equal(combine_delta(keep,reset,"keep"),keep)
    assert torch.equal(combine_delta(keep,reset,"reset_v"),reset)


def test_crossed_displacements_are_finite_at_zero():
    zeros=torch.zeros((2,7,16),dtype=torch.float64)
    ones=torch.ones_like(zeros)
    for arm in ("length_only","direction_only"):
        for a,b in ((zeros,ones),(ones,zeros),(zeros,zeros)):
            result=combine_delta(a,b,arm)
            assert bool(torch.isfinite(result).all())
            assert bool((result==0).all())
