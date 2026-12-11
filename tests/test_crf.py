import itertools
import math
import random

import pytest
import torch
import torch.nn as nn
from packaging.version import Version

from torchcrf import CRF, CRFState, CRFDecodeState

RANDOM_SEED = 1478754

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def compute_score(crf, emission, tag):
    # emission: (seq_length, num_tags)
    assert emission.dim() == 2
    assert emission.size(0) == len(tag)
    assert emission.size(1) == crf.num_tags
    assert all(0 <= t < crf.num_tags for t in tag)

    # Add transitions score
    score = crf.start_transitions[tag[0]] + crf.end_transitions[tag[-1]]
    for cur_tag, next_tag in zip(tag, tag[1:]):
        score += crf.transitions[cur_tag, next_tag]

    # Add emission score
    for emit, t in zip(emission, tag):
        score += emit[t]

    return score


def make_crf(num_tags=5, batch_first=False):
    return CRF(num_tags, batch_first=batch_first)


def make_emissions(crf, seq_length=3, batch_size=2):
    em = torch.randn(seq_length, batch_size, crf.num_tags)
    if crf.batch_first:
        em = em.transpose(0, 1)
    return em


def make_tags(crf, seq_length=3, batch_size=2):
    # shape: (seq_length, batch_size)
    ts = torch.tensor([[random.randrange(crf.num_tags)
                        for b in range(batch_size)]
                       for _ in range(seq_length)],
                      dtype=torch.long)
    if crf.batch_first:
        ts = ts.transpose(0, 1)
    return ts


class TestInit:
    def test_minimal(self):
        num_tags = 10
        crf = CRF(num_tags)

        assert crf.num_tags == num_tags
        assert not crf.batch_first
        assert isinstance(crf.start_transitions, nn.Parameter)
        assert crf.start_transitions.shape == (num_tags, )
        assert isinstance(crf.end_transitions, nn.Parameter)
        assert crf.end_transitions.shape == (num_tags, )
        assert isinstance(crf.transitions, nn.Parameter)
        assert crf.transitions.shape == (num_tags, num_tags)
        assert repr(crf) == f'CRF(num_tags={num_tags})'

    def test_full(self):
        crf = CRF(10, batch_first=True)
        assert crf.batch_first

    def test_nonpositive_num_tags(self):
        with pytest.raises(ValueError) as excinfo:
            CRF(0)
        assert 'invalid number of tags: 0' in str(excinfo.value)


class TestForward:
    def test_works_with_mask(self):
        crf = make_crf()
        seq_length, batch_size = 3, 2

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf, seq_length, batch_size)
        # mask should have size of (seq_length, batch_size)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)

        # shape: ()
        llh = crf(emissions, tags, mask=mask)

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        tags = tags.transpose(0, 1)
        # shape: (batch_size, seq_length)
        mask = mask.transpose(0, 1)

        # Compute log likelihood manually
        manual_llh = 0.
        for emission, tag, mask_ in zip(emissions, tags, mask):
            seq_len = mask_.sum()
            emission, tag = emission[:seq_len], tag[:seq_len]
            numerator = compute_score(crf, emission, tag)
            all_scores = [
                compute_score(crf, emission, t)
                for t in itertools.product(range(crf.num_tags), repeat=seq_len)
            ]
            denominator = math.log(sum(math.exp(s) for s in all_scores))
            manual_llh += numerator - denominator

        assert_close(llh, manual_llh)
        llh.backward()  # ensure gradients can be computed

    def test_works_without_mask(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)

        llh_no_mask = crf(emissions, tags)
        # No mask means the mask is all ones
        llh_mask = crf(emissions, tags, mask=torch.ones_like(tags).byte())

        assert_close(llh_no_mask, llh_mask)

    def test_batched_loss(self):
        crf = make_crf()
        batch_size = 10

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, batch_size=batch_size)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf, batch_size=batch_size)

        llh = crf(emissions, tags)
        assert torch.is_tensor(llh)
        assert llh.shape == ()

        total_llh = 0.
        for i in range(batch_size):
            # shape: (seq_length, 1, num_tags)
            emissions_ = emissions[:, i, :].unsqueeze(1)
            # shape: (seq_length, 1)
            tags_ = tags[:, i].unsqueeze(1)
            # shape: ()
            total_llh += crf(emissions_, tags_)

        assert_close(llh, total_llh)

    def test_reduction_none(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)

        seq_length, batch_size = tags.shape

        llh = crf(emissions, tags, reduction='none')

        assert torch.is_tensor(llh)
        assert llh.shape == (batch_size, )

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        tags = tags.transpose(0, 1)

        # Compute log likelihood manually
        manual_llh = []
        for emission, tag in zip(emissions, tags):
            numerator = compute_score(crf, emission, tag)
            all_scores = [
                compute_score(crf, emission, t)
                for t in itertools.product(range(crf.num_tags), repeat=seq_length)
            ]
            denominator = math.log(sum(math.exp(s) for s in all_scores))
            manual_llh.append(numerator - denominator)

        assert_close(llh, torch.tensor(manual_llh))

    def test_reduction_mean(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)

        seq_length, batch_size = tags.shape

        llh = crf(emissions, tags, reduction='mean')

        assert torch.is_tensor(llh)
        assert llh.shape == ()

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        tags = tags.transpose(0, 1)

        # Compute log likelihood manually
        manual_llh = 0
        for emission, tag in zip(emissions, tags):
            numerator = compute_score(crf, emission, tag)
            all_scores = [
                compute_score(crf, emission, t)
                for t in itertools.product(range(crf.num_tags), repeat=seq_length)
            ]
            denominator = math.log(sum(math.exp(s) for s in all_scores))
            manual_llh += numerator - denominator

        assert_close(llh, manual_llh / batch_size)

    def test_reduction_token_mean(self):
        crf = make_crf()
        seq_length, batch_size = 3, 2

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf, seq_length, batch_size)
        # mask should have size of (seq_length, batch_size)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)

        llh = crf(emissions, tags, mask=mask, reduction='token_mean')

        assert torch.is_tensor(llh)
        assert llh.shape == ()

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        tags = tags.transpose(0, 1)
        # shape: (batch_size, seq_length)
        mask = mask.transpose(0, 1)

        # Compute log likelihood manually
        manual_llh, n_tokens = 0, 0
        for emission, tag, mask_ in zip(emissions, tags, mask):
            seq_len = mask_.sum()
            emission, tag = emission[:seq_len], tag[:seq_len]
            numerator = compute_score(crf, emission, tag)
            all_scores = [
                compute_score(crf, emission, t)
                for t in itertools.product(range(crf.num_tags), repeat=seq_len)
            ]
            denominator = math.log(sum(math.exp(s) for s in all_scores))
            manual_llh += numerator - denominator
            n_tokens += seq_len

        assert_close(llh, manual_llh / n_tokens)

    def test_batch_first(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)
        llh = crf(emissions, tags)

        crf_bf = make_crf(batch_first=True)
        # Copy parameter values from non-batch-first CRF; requires_grad must be False
        # to avoid runtime error of in-place operation on a leaf variable
        crf_bf.start_transitions.requires_grad_(False).copy_(crf.start_transitions)
        crf_bf.end_transitions.requires_grad_(False).copy_(crf.end_transitions)
        crf_bf.transitions.requires_grad_(False).copy_(crf.transitions)

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        tags = tags.transpose(0, 1)
        llh_bf = crf_bf(emissions, tags)

        assert_close(llh, llh_bf)

    def test_emissions_has_bad_number_of_dimension(self):
        emissions = torch.randn(1, 2)
        tags = torch.empty(2, 2, dtype=torch.long)
        crf = make_crf()

        with pytest.raises(ValueError) as excinfo:
            crf(emissions, tags)
        assert 'emissions must have dimension of 3, got 2' in str(excinfo.value)

    def test_emissions_and_tags_size_mismatch(self):
        emissions = torch.randn(1, 2, 3)
        tags = torch.empty(2, 2, dtype=torch.long)
        crf = make_crf(3)

        with pytest.raises(ValueError) as excinfo:
            crf(emissions, tags)
        assert (
            'the first two dimensions of emissions and tags must match, '
            'got (1, 2) and (2, 2)') in str(excinfo.value)

    def test_emissions_last_dimension_not_equal_to_number_of_tags(self):
        emissions = torch.randn(1, 2, 3)
        tags = torch.empty(1, 2, dtype=torch.long)
        crf = make_crf(10)

        with pytest.raises(ValueError) as excinfo:
            crf(emissions, tags)
        assert 'expected last dimension of emissions is 10, got 3' in str(excinfo.value)

    def test_first_timestep_mask_is_not_all_on(self):
        emissions = torch.randn(3, 2, 4)
        tags = torch.empty(3, 2, dtype=torch.long)
        mask = torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.uint8).transpose(0, 1)
        crf = make_crf(4)

        with pytest.raises(ValueError) as excinfo:
            crf(emissions, tags, mask=mask)
        assert 'mask of the first timestep must all be on' in str(excinfo.value)

        emissions = emissions.transpose(0, 1)
        tags = tags.transpose(0, 1)
        mask = mask.transpose(0, 1)
        crf = make_crf(4, batch_first=True)

        with pytest.raises(ValueError) as excinfo:
            crf(emissions, tags, mask=mask)
        assert 'mask of the first timestep must all be on' in str(excinfo.value)

    def test_invalid_reduction(self):
        crf = make_crf()
        emissions = make_emissions(crf)
        tags = make_tags(crf)

        with pytest.raises(ValueError) as excinfo:
            crf(emissions, tags, reduction='foo')
        assert 'invalid reduction: foo' in str(excinfo.value)


class TestDecode:
    def test_works_with_mask(self):
        crf = make_crf()
        seq_length, batch_size = 3, 2

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # mask should be (seq_length, batch_size)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)

        best_tags = crf.decode(emissions, mask=mask)

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        mask = mask.transpose(0, 1)

        # Compute best tag manually
        for emission, best_tag, mask_ in zip(emissions, best_tags, mask):
            seq_len = mask_.sum()
            assert len(best_tag) == seq_len
            assert all(isinstance(t, int) for t in best_tag)
            emission = emission[:seq_len]
            manual_best_tag = max(
                itertools.product(range(crf.num_tags), repeat=seq_len),
                key=lambda t: compute_score(crf, emission, t))
            assert tuple(best_tag) == manual_best_tag

    def test_works_without_mask(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)

        best_tags_no_mask = crf.decode(emissions)
        # No mask means mask is all ones
        best_tags_mask = crf.decode(
            emissions, mask=emissions.new_ones(emissions.shape[:2]).byte())

        assert best_tags_no_mask == best_tags_mask

    def test_batched_decode(self):
        crf = make_crf()
        batch_size, seq_length = 2, 3

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # shape: (seq_length, batch_size)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)

        batched = crf.decode(emissions, mask=mask)

        non_batched = []
        for i in range(batch_size):
            # shape: (seq_length, 1, num_tags)
            emissions_ = emissions[:, i, :].unsqueeze(1)
            # shape: (seq_length, 1)
            mask_ = mask[:, i].unsqueeze(1)

            result = crf.decode(emissions_, mask=mask_)
            assert len(result) == 1
            non_batched.append(result[0])

        assert non_batched == batched

    def test_batch_first(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        best_tags = crf.decode(emissions)

        crf_bf = make_crf(batch_first=True)
        # Copy parameter values from non-batch-first CRF; requires_grad must be False
        # to avoid runtime error of in-place operation on a leaf variable
        crf_bf.start_transitions.requires_grad_(False).copy_(crf.start_transitions)
        crf_bf.end_transitions.requires_grad_(False).copy_(crf.end_transitions)
        crf_bf.transitions.requires_grad_(False).copy_(crf.transitions)

        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        best_tags_bf = crf_bf.decode(emissions)

        assert best_tags == best_tags_bf

    def test_emissions_has_bad_number_of_dimension(self):
        emissions = torch.randn(1, 2)
        crf = make_crf()

        with pytest.raises(ValueError) as excinfo:
            crf.decode(emissions)
        assert 'emissions must have dimension of 3, got 2' in str(excinfo.value)

    def test_emissions_last_dimension_not_equal_to_number_of_tags(self):
        emissions = torch.randn(1, 2, 3)
        crf = make_crf(10)

        with pytest.raises(ValueError) as excinfo:
            crf.decode(emissions)
        assert 'expected last dimension of emissions is 10, got 3' in str(excinfo.value)

    def test_emissions_and_mask_size_mismatch(self):
        emissions = torch.randn(1, 2, 3)
        mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.uint8)
        crf = make_crf(3)

        with pytest.raises(ValueError) as excinfo:
            crf.decode(emissions, mask=mask)
        assert (
            'the first two dimensions of emissions and mask must match, '
            'got (1, 2) and (2, 2)') in str(excinfo.value)

    def test_first_timestep_mask_is_not_all_on(self):
        emissions = torch.randn(3, 2, 4)
        mask = torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.uint8).transpose(0, 1)
        crf = make_crf(4)

        with pytest.raises(ValueError) as excinfo:
            crf.decode(emissions, mask=mask)
        assert 'mask of the first timestep must all be on' in str(excinfo.value)

        emissions = emissions.transpose(0, 1)
        mask = mask.transpose(0, 1)
        crf = make_crf(4, batch_first=True)

        with pytest.raises(ValueError) as excinfo:
            crf.decode(emissions, mask=mask)
        assert 'mask of the first timestep must all be on' in str(excinfo.value)


if Version(torch.__version__) >= Version("1.9.0"):

    def assert_close(actual, expected):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-6)
else:

    def assert_close(actual, expected):
        torch.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-6)


DOUBLE_TOLERANCE = 1e-9


def make_mask(lengths, seq_length):
    # shape: (seq_length, batch_size)
    positions = torch.arange(seq_length).unsqueeze(1)
    lengths = torch.tensor(lengths).unsqueeze(0)
    return (positions < lengths).to(torch.uint8)


def make_param_grads(crf, loss):
    return torch.autograd.grad(
        loss, [crf.start_transitions, crf.end_transitions, crf.transitions],
        retain_graph=True)


class TestForwardStream:
    def test_single_call_matches_forward(self):
        crf = make_crf()
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf).double()
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)
        ids = torch.tensor([0, 1])

        expected = crf(emissions, tags, reduction='none')
        actual, state = crf.forward_stream(emissions, tags, ids, reduction='none')

        assert_close(actual, expected)
        assert isinstance(state, CRFState)
        assert_close(state.log_likelihood, expected)

    def test_reductions_match_forward(self):
        crf = make_crf()
        emissions = make_emissions(crf).double()
        tags = make_tags(crf)
        ids = torch.tensor([0, 1])

        for reduction in ('none', 'sum', 'mean', 'token_mean'):
            expected = crf(emissions, tags, reduction=reduction)
            actual, _ = crf.forward_stream(emissions, tags, ids, reduction=reduction)
            assert_close(actual, expected)

    def test_invalid_reduction(self):
        crf = make_crf()
        emissions = make_emissions(crf)
        tags = make_tags(crf)
        with pytest.raises(ValueError) as excinfo:
            crf.forward_stream(emissions, tags, torch.tensor([0, 1]), reduction='foo')
        assert 'invalid reduction: foo' in str(excinfo.value)

    def test_split_across_calls_matches_forward(self):
        crf = make_crf().double()
        seq_length, batch_size = 7, 3
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size).double()
        tags = make_tags(crf, seq_length, batch_size)
        ids = torch.tensor([10, 20, 30])
        # shape: ()
        expected = crf(emissions, tags, reduction='none')
        expected_grads = make_param_grads(crf, expected.sum())

        state = None
        last = {}
        for start, end, order in [(0, 2, [2, 0, 1]), (2, 5, [2, 1, 0]), (5, 7, [1, 2, 0])]:
            order = torch.tensor(order)
            llh, state = crf.forward_stream(
                emissions[start:end, order], tags[start:end, order], ids[order],
                state=state, reduction='none')
            last.update({int(ids[o]): llh[k] for k, o in enumerate(order)})

        actual = torch.stack([last[i] for i in ids.tolist()])
        assert (actual - expected).abs().max().item() < DOUBLE_TOLERANCE

        actual_grads = make_param_grads(crf, actual.sum())
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            assert (actual_grad - expected_grad).abs().max().item() < DOUBLE_TOLERANCE

    def test_sequence_identity_survives_reordering_and_subsetting(self):
        crf = make_crf().double()
        seq_length, batch_size = 6, 4
        emissions = make_emissions(crf, seq_length, batch_size).double()
        tags = make_tags(crf, seq_length, batch_size)
        ids = torch.tensor([100, 101, 102, 103])
        expected = crf(emissions, tags, reduction='none')

        # First call continues every sequence; the second call silently leaves
        # out ids 101 and 103, which must not disturb them.
        state = None
        order = torch.tensor([3, 0, 2, 1])
        llh, state = crf.forward_stream(
            emissions[:3, order], tags[:3, order], ids[order], state=state,
            reduction='none')
        first = {int(ids[o]): llh[k] for k, o in enumerate(order)}

        order = torch.tensor([0, 2])
        llh, state = crf.forward_stream(
            emissions[3:, order], tags[3:, order], ids[order], state=state,
            final=torch.ones(2, dtype=torch.bool), reduction='none')
        second = {int(ids[o]): llh[k] for k, o in enumerate(order)}

        # Sequences 101 and 103 consume their last frames now.
        order = torch.tensor([3, 1])
        llh, state = crf.forward_stream(
            emissions[3:, order], tags[3:, order], ids[order], state=state,
            final=torch.ones(2, dtype=torch.bool), reduction='none')
        third = {int(ids[o]): llh[k] for k, o in enumerate(order)}

        # The reported log likelihood is cumulative, so the last call a sequence
        # took part in carries its complete value.
        final = {**first, **second, **third}
        for position, i in enumerate(ids.tolist()):
            assert abs(final[i].item() - expected[position].item()) < DOUBLE_TOLERANCE
        assert state.num_sequences == 0

    def test_masked_frames_are_not_consumed(self):
        crf = make_crf().double()
        seq_length, batch_size = 6, 3
        emissions = make_emissions(crf, seq_length, batch_size).double()
        tags = make_tags(crf, seq_length, batch_size)
        ids = torch.tensor([0, 1, 2])
        mask = make_mask([6, 4, 2], seq_length)
        expected = crf(emissions, tags, mask=mask, reduction='none')

        state = None
        last = {}
        for start, end in [(0, 3), (3, 6)]:
            llh, state = crf.forward_stream(
                emissions[start:end], tags[start:end], ids, mask=mask[start:end],
                state=state, reduction='none')
            last = {i: llh[i] for i in range(batch_size)}

        for i in range(batch_size):
            assert abs(last[i].item() - expected[i].item()) < DOUBLE_TOLERANCE

    def test_final_sequences_leave_the_state(self):
        crf = make_crf()
        emissions = make_emissions(crf)
        tags = make_tags(crf)
        ids = torch.tensor([5, 6])
        llh, state = crf.forward_stream(
            emissions, tags, ids, final=torch.tensor([True, False]), reduction='none')

        assert llh.shape == (2, )
        assert state.ids.tolist() == [6]
        assert state.length.tolist() == [tags.shape[0]]

    def test_state_size_does_not_grow_with_consumed_frames(self):
        crf = make_crf()
        seq_length, batch_size = 20, 2
        emissions = make_emissions(crf, seq_length, batch_size)
        tags = make_tags(crf, seq_length, batch_size)
        ids = torch.tensor([0, 1])

        state = None
        for _ in range(seq_length // 2):
            segment = torch.zeros(2, batch_size, crf.num_tags)
            segment_tags = torch.zeros(2, batch_size, dtype=torch.long)
            _, state = crf.forward_stream(segment, segment_tags, ids, state=state)

        assert state.alpha.shape == (batch_size, crf.num_tags)
        assert state.score.shape == (batch_size, )
        assert state.prev_tag.shape == (batch_size, )
        assert state.length.shape == (batch_size, )

    def test_discard_and_detach(self):
        crf = make_crf()
        emissions = make_emissions(crf, seq_length=4, batch_size=3)
        tags = make_tags(crf, seq_length=4, batch_size=3)
        ids = torch.tensor([0, 1, 2])
        _, state = crf.forward_stream(emissions, tags, ids)

        discarded = state.discard(torch.tensor([1]))
        assert discarded.ids.tolist() == [0, 2]

        detached = state.detach()
        assert detached.alpha.grad_fn is None
        assert_close(detached.alpha, state.alpha.detach())

    def test_rejects_duplicate_ids(self):
        crf = make_crf()
        emissions = make_emissions(crf)
        tags = make_tags(crf)
        with pytest.raises(ValueError) as excinfo:
            crf.forward_stream(emissions, tags, torch.tensor([1, 1]))
        assert 'sequence ids must be unique' in str(excinfo.value)

    def test_batch_first(self):
        crf = make_crf().double()
        seq_length, batch_size = 5, 2
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size).double()
        tags = make_tags(crf, seq_length, batch_size)
        ids = torch.tensor([0, 1])

        crf_bf = make_crf(batch_first=True).double()
        crf_bf.start_transitions.requires_grad_(False).copy_(crf.start_transitions)
        crf_bf.end_transitions.requires_grad_(False).copy_(crf.end_transitions)
        crf_bf.transitions.requires_grad_(False).copy_(crf.transitions)

        expected, state = crf.forward_stream(
            emissions[:2], tags[:2], ids, reduction='none')
        actual, state_bf = crf_bf.forward_stream(
            emissions[:2].transpose(0, 1), tags[:2].transpose(0, 1), ids, reduction='none')
        assert_close(actual, expected)

        expected, _ = crf.forward_stream(
            emissions[2:], tags[2:], ids, state=state, reduction='none')
        actual, _ = crf_bf.forward_stream(
            emissions[2:].transpose(0, 1), tags[2:].transpose(0, 1), ids,
            state=state_bf, reduction='none')
        assert_close(actual, expected)


class TestDecodeStream:
    def test_single_call_matches_decode(self):
        crf = make_crf()
        emissions = make_emissions(crf)
        ids = torch.tensor([0, 1])

        expected = crf.decode(emissions)
        actual, state = crf.decode_stream(emissions, ids)

        assert actual == expected
        assert isinstance(state, CRFDecodeState)

    def test_split_calls_match_decode_on_unique_path(self):
        # Streaming decoding cannot revisit earlier frames, so in general a split
        # decode is the online best path rather than the offline one. With a unique
        # optimal path the two coincide, which pins that the carried score is the
        # true Viterbi score.
        num_tags = 3
        crf = CRF(num_tags)
        with torch.no_grad():
            # Only 0 -> 1 -> 2 -> 0 ... is allowed; a fresh sequence starts at 0.
            crf.transitions.fill_(-100.)
            for from_tag in range(num_tags):
                crf.transitions[from_tag, (from_tag + 1) % num_tags] = 0.
            crf.start_transitions.fill_(-100.)
            crf.start_transitions[0] = 0.
            crf.end_transitions.fill_(0.)

        seq_length, batch_size = 8, 3
        # Every sequence must start at tag 0.
        paths = [[t % num_tags for t in range(seq_length)] for _ in range(batch_size)]
        emissions = torch.zeros(seq_length, batch_size, num_tags)
        for b in range(batch_size):
            for t in range(seq_length):
                emissions[t, b, paths[b][t]] = 5.

        ids = torch.tensor([0, 1, 2])
        expected = crf.decode(emissions)
        assert expected == paths

        state = None
        parts = {i: [] for i in range(batch_size)}
        for start, end, order in [(0, 2, [2, 0, 1]), (2, 5, [0, 2, 1]), (5, 8, [1, 0, 2])]:
            order = torch.tensor(order)
            decoded, state = crf.decode_stream(
                emissions[start:end, order], ids[order], state=state)
            for k, o in enumerate(order):
                parts[int(o)].extend(decoded[k])

        assert [parts[i] for i in range(batch_size)] == expected

    def test_state_size_does_not_grow_with_consumed_frames(self):
        crf = make_crf()
        emissions = make_emissions(crf, seq_length=10, batch_size=2)
        ids = torch.tensor([0, 1])

        state = None
        for _ in range(5):
            _, state = crf.decode_stream(
                torch.zeros(2, 2, crf.num_tags), ids, state=state)

        assert state.score.shape == (2, crf.num_tags)
        assert state.length.shape == (2, )

    def test_rejects_duplicate_ids(self):
        crf = make_crf()
        emissions = make_emissions(crf)
        with pytest.raises(ValueError) as excinfo:
            crf.decode_stream(emissions, torch.tensor([0, 0]))
        assert 'sequence ids must be unique' in str(excinfo.value)

    def test_final_sequences_leave_the_state(self):
        crf = make_crf()
        emissions = make_emissions(crf, seq_length=4, batch_size=3)
        ids = torch.tensor([0, 1, 2])
        _, state = crf.decode_stream(
            emissions, ids, final=torch.tensor([True, False, True]))

        assert state.ids.tolist() == [1]

        discarded = state.discard(torch.tensor([1]))
        assert discarded.num_sequences == 0


# TODO: reduce duplicated code below, maybe with pytest.mark.parametrize
@pytest.mark.skipif(
    Version(torch.__version__) < Version("1.10.0"),
    reason="torch version does not support torch script")
class TestTorchScriptForward:
    def test_torch_scriptable(self):
        crf = make_crf()
        scripted_module = torch.jit.script(crf)
        assert hasattr(scripted_module, 'decode')

    def test_default_forward(self):
        # Test default case
        crf = make_crf()
        crf_script = torch.jit.script(crf)
        seq_length, batch_size = 3, 2
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf, seq_length, batch_size)
        # mask should have size of (seq_length, batch_size)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)
        llh = crf(emissions, tags, mask=mask)
        llh_scripted = crf_script(emissions, tags, mask=mask)
        assert_close(llh_scripted, llh)

    def test_without_mask(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)
        seq_length, batch_size = 3, 2
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf, seq_length, batch_size)
        # Test scripted forward works without mask
        llh_no_mask = crf(emissions, tags)
        llh_no_mask_script = crf_script(emissions, tags)
        assert_close(llh_no_mask_script, llh_no_mask)

    def test_all_ones_mask(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)
        seq_length, batch_size = 3, 2
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf, seq_length, batch_size)

        # No mask means the mask is all ones
        llh_mask = crf(emissions, tags, mask=torch.ones_like(tags).byte())
        llh_mask_script = crf_script(emissions, tags, mask=torch.ones_like(tags).byte())
        assert_close(llh_mask_script, llh_mask)

    def test_batched_forward(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)

        # Test scripted forward in batched setting
        batch_size = 10
        # shape: (seq_length, batch_size, num_tags)
        emissions_batch = make_emissions(crf, batch_size=batch_size)
        # shape: (seq_length, batch_size)
        tags_batch = make_tags(crf, batch_size=batch_size)
        llh = crf(emissions_batch, tags_batch)
        llh_script = crf_script(emissions_batch, tags_batch)
        assert_close(llh_script, llh)

    def test_reduction_none(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)
        llh = crf(emissions, tags, reduction='none')
        llh_script = crf_script(emissions, tags, reduction='none')
        assert_close(llh_script, llh)

    def test_reduction_mean(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)

        llh = crf(emissions, tags, reduction='mean')
        llh_script = crf_script(emissions, tags, reduction='mean')
        assert_close(llh_script, llh)

    def test_reduction_token_mean(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)

        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)
        llh = crf(emissions, tags, mask=mask, reduction='token_mean')
        llh_script = crf_script(emissions, tags, mask=mask, reduction='token_mean')
        assert_close(llh_script, llh)

    def test_batch_first(self):
        crf = make_crf()

        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf)
        # shape: (seq_length, batch_size)
        tags = make_tags(crf)

        # Test scripted forward when running batch first mode
        crf_bf = make_crf(batch_first=True)
        # Copy parameter values from non-batch-first CRF; requires_grad must be False
        # to avoid runtime error of in-place operation on a leaf variable
        crf_bf.start_transitions.requires_grad_(False).copy_(crf.start_transitions)
        crf_bf.end_transitions.requires_grad_(False).copy_(crf.end_transitions)
        crf_bf.transitions.requires_grad_(False).copy_(crf.transitions)
        crf_bf_script = torch.jit.script(crf_bf)
        emissions = emissions.transpose(0, 1)
        # shape: (batch_size, seq_length)
        tags = tags.transpose(0, 1)
        llh_bf = crf_bf(emissions, tags)
        llh_bf_script = crf_bf_script(emissions, tags)
        assert_close(llh_bf_script, llh_bf)


@pytest.mark.skipif(
    Version(torch.__version__) < Version("1.10.0"),
    reason="torch version does not support torch script")
class TestTorchScriptDecode:
    def test_with_mask(self):
        # Test decoding with a mask
        crf = make_crf()
        crf_script = torch.jit.script(crf)

        seq_length, batch_size = 3, 2
        # shape: (seq_length, batch_size, num_tags)
        emissions = make_emissions(crf, seq_length, batch_size)
        # mask should be (seq_length, batch_size)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.uint8).transpose(0, 1)
        best_tags = crf.decode(emissions, mask=mask)
        best_tags_scripted = crf_script.decode(emissions, mask=mask)
        assert best_tags == best_tags_scripted

    def test_without_mask(self):
        crf = make_crf()
        crf_script = torch.jit.script(crf)

        seq_length, batch_size = 3, 2
        # shape: (seq_length, batch_size, num_tags)

        emissions = make_emissions(crf, seq_length, batch_size)
        best_tags_no_mask = crf.decode(emissions)
        best_tags_no_mask_scripted = crf_script.decode(emissions)
        assert best_tags_no_mask == best_tags_no_mask_scripted

    def test_batch_first(self):
        crf = make_crf()

        seq_length, batch_size = 3, 2
        # shape: (seq_length, batch_size, num_tags)

        emissions = make_emissions(crf, seq_length, batch_size)

        crf_bf = make_crf(batch_first=True)
        # Copy parameter values from non-batch-first CRF; requires_grad must be False
        # to avoid runtime error of in-place operation on a leaf variable
        crf_bf.start_transitions.requires_grad_(False).copy_(crf.start_transitions)
        crf_bf.end_transitions.requires_grad_(False).copy_(crf.end_transitions)
        crf_bf.transitions.requires_grad_(False).copy_(crf.transitions)
        crf_bf_script = torch.jit.script(crf_bf)
        # shape: (batch_size, seq_length, num_tags)
        emissions = emissions.transpose(0, 1)
        best_tags_bf = crf_bf.decode(emissions)
        best_tags_bf_script = crf_bf_script.decode(emissions)
        assert best_tags_bf == best_tags_bf_script
