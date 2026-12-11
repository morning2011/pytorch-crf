__version__ = '0.7.3'

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class CRFState:
    """Resumable state of a batch of sequences processed in segments.

    A state is produced by `CRF.forward_stream` and can be fed back into a later
    call so that the sequences it contains are continued, rather than restarted,
    on the next segment. Sequences are referred to by identity: ``ids`` holds one
    integer id per sequence and lets a sequence be continued no matter where it
    appears in the next batch.

    Every per-sequence entry is either a scalar or a vector of size ``num_tags``;
    in particular ``alpha`` has shape ``(num_sequences, num_tags)``. The amount of
    state kept for a sequence therefore does not depend on the number of frames
    already consumed. The tensors are kept in the autograd graph, so the final log
    likelihood of a continued sequence can be backpropagated through every segment
    that contributed to it.

    Attributes:
        ids (`~torch.Tensor`): Long tensor of shape ``(num_sequences,)`` holding the
            identity of each sequence.
        alpha (`~torch.Tensor`): Log-space forward scores of shape
            ``(num_sequences, num_tags)`` accumulated up to the last consumed frame.
        score (`~torch.Tensor`): Gold-path score (without the end transition) of shape
            ``(num_sequences,)``.
        prev_tag (`~torch.Tensor`): Last consumed tag of each sequence, shape
            ``(num_sequences,)``; ``-1`` for sequences that have not started.
        length (`~torch.Tensor`): Number of valid frames consumed per sequence, shape
            ``(num_sequences,)``.
        log_likelihood (`~torch.Tensor`): Log likelihood of the prefix consumed so far
            for each sequence, shape ``(num_sequences,)``.
    """

    def __init__(
            self,
            ids: torch.Tensor,
            alpha: torch.Tensor,
            score: torch.Tensor,
            prev_tag: torch.Tensor,
            length: torch.Tensor,
            log_likelihood: torch.Tensor,
    ) -> None:
        self.ids = ids
        self.alpha = alpha
        self.score = score
        self.prev_tag = prev_tag
        self.length = length
        self.log_likelihood = log_likelihood

    @property
    def num_sequences(self) -> int:
        """Number of sequences tracked by this state."""
        return self.ids.numel()

    def __len__(self) -> int:
        return self.num_sequences

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(num_sequences={self.num_sequences})'

    def to(self, device: torch.device) -> 'CRFState':
        """Return a copy of this state with all tensors moved to ``device``."""
        return CRFState(
            self.ids.to(device), self.alpha.to(device), self.score.to(device),
            self.prev_tag.to(device), self.length.to(device),
            self.log_likelihood.to(device))

    def detach(self) -> 'CRFState':
        """Return a copy of this state detached from the autograd graph.

        Call this between batches to bound the memory used by backpropagation
        (truncated backpropagation through time). The returned state carries the
        same numbers but does not propagate gradients into earlier segments.
        """
        return CRFState(
            self.ids, self.alpha.detach(), self.score.detach(), self.prev_tag,
            self.length, self.log_likelihood.detach())

    def discard(self, sequence_ids: torch.Tensor) -> 'CRFState':
        """Return a state without the sequences whose ids are given.

        Use this to release the state of sequences that have finished. The ids may
        be a tensor or any sequence of integers.
        """
        sequence_ids = torch.as_tensor(sequence_ids, dtype=torch.long,
                                       device=self.ids.device)
        if self.num_sequences == 0 or sequence_ids.numel() == 0:
            return self
        remove = (self.ids.unsqueeze(1) == sequence_ids.unsqueeze(0)).any(dim=1)
        return self._subset(~remove)

    def _subset(self, mask: torch.Tensor) -> 'CRFState':
        return CRFState(
            self.ids[mask], self.alpha[mask], self.score[mask], self.prev_tag[mask],
            self.length[mask], self.log_likelihood[mask])


class CRFDecodeState:
    """Resumable state of streaming Viterbi decoding.

    This is the decoding counterpart of `CRFState`. It stores one Viterbi score
    vector of size ``num_tags`` per sequence and a frame counter, so its size is
    independent of the number of frames already decoded. Backpointers are only
    kept for the duration of a single `CRF.decode_stream` call; the tags of earlier
    calls are never revisited and are returned as they are decoded.

    Attributes:
        ids (`~torch.Tensor`): Long tensor of shape ``(num_sequences,)`` holding the
            identity of each sequence.
        score (`~torch.Tensor`): Viterbi scores of shape
            ``(num_sequences, num_tags)`` accumulated up to the last consumed frame.
        length (`~torch.Tensor`): Number of valid frames consumed per sequence, shape
            ``(num_sequences,)``.
    """

    def __init__(self, ids: torch.Tensor, score: torch.Tensor,
                 length: torch.Tensor) -> None:
        self.ids = ids
        self.score = score
        self.length = length

    @property
    def num_sequences(self) -> int:
        """Number of sequences tracked by this state."""
        return self.ids.numel()

    def __len__(self) -> int:
        return self.num_sequences

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(num_sequences={self.num_sequences})'

    def to(self, device: torch.device) -> 'CRFDecodeState':
        """Return a copy of this state with all tensors moved to ``device``."""
        return CRFDecodeState(self.ids.to(device), self.score.to(device),
                              self.length.to(device))

    def detach(self) -> 'CRFDecodeState':
        """Return a copy of this state detached from the autograd graph."""
        return CRFDecodeState(self.ids, self.score.detach(), self.length)

    def discard(self, sequence_ids: torch.Tensor) -> 'CRFDecodeState':
        """Return a state without the sequences whose ids are given."""
        sequence_ids = torch.as_tensor(sequence_ids, dtype=torch.long,
                                       device=self.ids.device)
        if self.num_sequences == 0 or sequence_ids.numel() == 0:
            return self
        remove = (self.ids.unsqueeze(1) == sequence_ids.unsqueeze(0)).any(dim=1)
        return CRFDecodeState(self.ids[~remove], self.score[~remove],
                              self.length[~remove])


class CRF(nn.Module):
    """Conditional random field.

    This module implements a conditional random field [LMP01]_. The forward computation
    of this class computes the log likelihood of the given sequence of tags and
    emission score tensor. This class also has `~CRF.decode` method which finds
    the best tag sequence given an emission score tensor using `Viterbi algorithm`_.

    Args:
        num_tags: Number of tags.
        batch_first: Whether the first dimension corresponds to the size of a minibatch.

    Attributes:
        start_transitions (`~torch.nn.Parameter`): Start transition score tensor of size
            ``(num_tags,)``.
        end_transitions (`~torch.nn.Parameter`): End transition score tensor of size
            ``(num_tags,)``.
        transitions (`~torch.nn.Parameter`): Transition score tensor of size
            ``(num_tags, num_tags)``.


    .. [LMP01] Lafferty, J., McCallum, A., Pereira, F. (2001).
       "Conditional random fields: Probabilistic models for segmenting and
       labeling sequence data". *Proc. 18th International Conf. on Machine
       Learning*. Morgan Kaufmann. pp. 282–289.

    .. _Viterbi algorithm: https://en.wikipedia.org/wiki/Viterbi_algorithm
    """

    def __init__(self, num_tags: int, batch_first: bool = False) -> None:
        if num_tags <= 0:
            raise ValueError(f'invalid number of tags: {num_tags}')
        super().__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the transition parameters.

        The parameters will be initialized randomly from a uniform distribution
        between -0.1 and 0.1.
        """
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(num_tags={self.num_tags})'

    def forward(
            self,
            emissions: torch.Tensor,
            tags: torch.LongTensor,
            mask: Optional[torch.ByteTensor] = None,
            reduction: str = 'sum',
    ) -> torch.Tensor:
        """Compute the conditional log likelihood of a sequence of tags given emission scores.

        Args:
            emissions (`~torch.Tensor`): Emission score tensor of size
                ``(seq_length, batch_size, num_tags)`` if ``batch_first`` is ``False``,
                ``(batch_size, seq_length, num_tags)`` otherwise.
            tags (`~torch.LongTensor`): Sequence of tags tensor of size
                ``(seq_length, batch_size)`` if ``batch_first`` is ``False``,
                ``(batch_size, seq_length)`` otherwise.
            mask (`~torch.ByteTensor`): Mask tensor of size ``(seq_length, batch_size)``
                if ``batch_first`` is ``False``, ``(batch_size, seq_length)`` otherwise.
            reduction: Specifies  the reduction to apply to the output:
                ``none|sum|mean|token_mean``. ``none``: no reduction will be applied.
                ``sum``: the output will be summed over batches. ``mean``: the output will be
                averaged over batches. ``token_mean``: the output will be averaged over tokens.

        Returns:
            `~torch.Tensor`: The log likelihood. This will have size ``(batch_size,)`` if
            reduction is ``none``, ``()`` otherwise.
        """
        self._validate(emissions, tags=tags, mask=mask)
        if reduction not in ('none', 'sum', 'mean', 'token_mean'):
            raise ValueError(f'invalid reduction: {reduction}')
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.uint8)

        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)

        # shape: (batch_size,)
        numerator = self._compute_score(emissions, tags, mask)
        # shape: (batch_size,)
        denominator = self._compute_normalizer(emissions, mask)
        # shape: (batch_size,)
        llh = numerator - denominator

        if reduction == 'none':
            return llh
        if reduction == 'sum':
            return llh.sum()
        if reduction == 'mean':
            return llh.mean()
        assert reduction == 'token_mean'
        return llh.sum() / mask.type_as(emissions).sum()

    @torch.jit.export
    def decode(self, emissions: torch.Tensor,
               mask: Optional[torch.ByteTensor] = None) -> List[List[int]]:
        """Find the most likely tag sequence using Viterbi algorithm.

        Args:
            emissions (`~torch.Tensor`): Emission score tensor of size
                ``(seq_length, batch_size, num_tags)`` if ``batch_first`` is ``False``,
                ``(batch_size, seq_length, num_tags)`` otherwise.
            mask (`~torch.ByteTensor`): Mask tensor of size ``(seq_length, batch_size)``
                if ``batch_first`` is ``False``, ``(batch_size, seq_length)`` otherwise.

        Returns:
            List of list containing the best tag sequence for each batch.
        """
        self._validate(emissions, mask=mask)
        if mask is None:
            mask = emissions.new_ones(emissions.shape[:2], dtype=torch.uint8)

        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)

        return self._viterbi_decode(emissions, mask)

    def forward_stream(
            self,
            emissions: torch.Tensor,
            tags: torch.LongTensor,
            ids: Optional[torch.LongTensor] = None,
            mask: Optional[torch.ByteTensor] = None,
            state: Optional[CRFState] = None,
            final: Optional[torch.Tensor] = None,
            reduction: str = 'sum',
            sequence_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, CRFState]:
        """Compute the log likelihood of a segment of resumable sequences.

        This is the streaming counterpart of `CRF.forward`. Instead of requiring
        a whole sequence at once, it consumes one segment per call and returns a
        `CRFState` that can be passed as ``state`` to the next call. The forward
        recursion and the gold-path score are carried in the state, so a sequence
        spread over several calls ends with exactly the same log likelihood as if
        it had been passed to `CRF.forward` in one piece.

        Sequences are identified by ``ids``, which makes a sequence's position in
        the batch and the set of other active sequences irrelevant:

        * a sequence found in ``state`` is continued from the frame it ended at;
        * an id not found in ``state`` starts a new sequence;
        * a sequence in ``state`` but absent from the current call is kept
          untouched, so it can be continued later.

        A segment may be shorter than the longest one in the batch. Frames with a
        zero in ``mask`` are not consumed; they neither contribute to the score
        nor advance the sequence. A sequence that has not started yet is started
        by its first unmasked frame.

        The returned log likelihood of a sequence is taken as if the sequence
        ended at the last frame consumed so far. It is therefore already the
        complete log likelihood once the last frame of the sequence has been
        consumed, independently of whether the sequence is marked final. The same
        values are also available as ``state.log_likelihood``.

        By default a sequence is continued in the next call, so passing the
        returned state is enough to keep training a long sequence across batches.
        A sequence marked through ``final`` is ended: its end transition is
        accounted for at the frame consumed so far and it is dropped from the
        returned state. To bound memory when sequences are long, call
        `CRFState.detach` between calls to truncate backpropagation.

        Args:
            emissions (`~torch.Tensor`): Emission score tensor of the segment, of
                size ``(seg_length, batch_size, num_tags)`` if ``batch_first`` is
                ``False``, ``(batch_size, seg_length, num_tags)`` otherwise.
            tags (`~torch.LongTensor`): Gold tags of the segment, of size
                ``(seg_length, batch_size)`` if ``batch_first`` is ``False``,
                ``(batch_size, seg_length)`` otherwise. Tags of masked-out frames
                are ignored and may be arbitrary.
            ids (`~torch.LongTensor`): Sequence identity of every position of the
                batch, of size ``(batch_size,)``. Ids must be unique in a call.
                ``sequence_ids`` is accepted as an alias.
            mask (`~torch.ByteTensor`): Valid-frame mask of the segment, of size
                ``(seg_length, batch_size)`` if ``batch_first`` is ``False``,
                ``(batch_size, seg_length)`` otherwise. Defaults to all ones.
            state (`CRFState`): State returned by a previous call, or ``None`` to
                start all sequences of this call from scratch.
            final (`~torch.BoolTensor`): Optional flags of size ``(batch_size,)``
                telling which sequences end with this call. Defaults to no
                sequence ending here, so every sequence is continued and stays in
                the returned state. Finished sequences can also be released with
                `CRFState.discard`.
            reduction: Same values as in `CRF.forward`: ``none|sum|mean|token_mean``.
                The reduction is applied over the sequences present in this call.
                For ``token_mean`` the number of tokens is the number of valid
                frames consumed by those sequences over all calls so far.
            sequence_ids (`~torch.LongTensor`): Alias for ``ids``.

        Returns:
            Tuple of the log likelihood (of size ``(batch_size,)`` if reduction is
            ``none``, ``()`` otherwise) and the `CRFState` to pass to the next call.
        """
        if ids is None:
            ids = sequence_ids
        if ids is None:
            raise ValueError('sequence ids are required')
        ids = torch.as_tensor(ids, dtype=torch.long, device=emissions.device)
        self._validate_stream(emissions, tags, ids, mask)
        if reduction not in ('none', 'sum', 'mean', 'token_mean'):
            raise ValueError(f'invalid reduction: {reduction}')
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.uint8)

        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)

        ids = ids.to(device=emissions.device, dtype=torch.long)
        batch_size = tags.size(1)
        final_mask = self._resolve_final(final, batch_size, emissions.device)
        if state is not None:
            state = state.to(emissions.device)

        # shape: (batch_size, num_tags) and (batch_size,)
        alpha, score, prev_tag, length = self._initial_stream_state(state, ids, emissions)
        mask_bool = mask.bool()

        for i in range(emissions.size(0)):
            valid = mask_bool[i]
            if not bool(valid.any()):
                continue

            started = length > 0
            first = valid & ~started
            cont = valid & started
            emission = emissions[i]
            tag = tags[i]

            if bool(first.any()):
                # Start transition score and first emission of a new sequence.
                # shape: (n, num_tags) and (n,)
                idx = torch.nonzero(first, as_tuple=False).squeeze(1)
                new_alpha = self.start_transitions.unsqueeze(0) + emission[idx]
                new_score = self.start_transitions[tag[idx]]
                new_score = new_score + emission[idx, tag[idx]]
                alpha = alpha.index_copy(0, idx, new_alpha)
                score = score.index_copy(0, idx, new_score)

            if bool(cont.any()):
                # Normalizer recursion, continuing from the carried alpha.
                # shape: (n, num_tags)
                idx = torch.nonzero(cont, as_tuple=False).squeeze(1)
                broadcast_score = alpha[idx].unsqueeze(2)
                broadcast_emissions = emission[idx].unsqueeze(1)
                next_score = broadcast_score + self.transitions + broadcast_emissions
                next_score = torch.logsumexp(next_score, dim=1)
                alpha = alpha.index_copy(0, idx, next_score)

                # Gold-path score, continuing from the carried tag.
                # shape: (n,)
                step_score = score[idx] + self.transitions[prev_tag[idx], tag[idx]]
                step_score = step_score + emission[idx, tag[idx]]
                score = score.index_copy(0, idx, step_score)

            # Masked frames do not advance the sequence.
            prev_tag = torch.where(valid, tag, prev_tag)
            length = length + valid.long()

        llh = self._stream_log_likelihood(alpha, score, prev_tag, length)
        new_state = self._build_stream_state(state, ids, alpha, score, prev_tag, length,
                                             llh, final_mask)

        if reduction == 'none':
            return llh, new_state
        if reduction == 'sum':
            return llh.sum(), new_state
        if reduction == 'mean':
            return llh.mean(), new_state
        assert reduction == 'token_mean'
        return llh.sum() / length.type_as(emissions).sum(), new_state

    def decode_stream(
            self,
            emissions: torch.Tensor,
            ids: Optional[torch.LongTensor] = None,
            mask: Optional[torch.ByteTensor] = None,
            state: Optional[CRFDecodeState] = None,
            final: Optional[torch.Tensor] = None,
            sequence_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[List[List[int]], CRFDecodeState]:
        """Decode a segment of resumable sequences with the Viterbi algorithm.

        This is the streaming counterpart of `CRF.decode`. The Viterbi score
        vector of every sequence is carried in the returned `CRFDecodeState`, so
        the bytes kept per active sequence depend only on ``num_tags`` and not on
        the number of frames already decoded. Backpointers are only needed inside
        a call and are discarded before returning.

        The tags returned for a sequence are those of the frames consumed by this
        call; tags emitted by previous calls are not revisited. A single call
        covering a whole sequence therefore returns the same tags as `CRF.decode`,
        while splitting a sequence in several calls yields an online decoding
        whose state is bounded.

        Sequences are identified by ``ids`` and continued as in
        `CRF.forward_stream`. As with training, sequences are continued by default;
        marking a sequence with ``final`` removes it from the returned state.

        Args:
            emissions (`~torch.Tensor`): Emission score tensor of the segment, of
                size ``(seg_length, batch_size, num_tags)`` if ``batch_first`` is
                ``False``, ``(batch_size, seg_length, num_tags)`` otherwise.
            ids (`~torch.LongTensor`): Sequence identity of every position of the
                batch, of size ``(batch_size,)``. ``sequence_ids`` is accepted as an
                alias.
            mask (`~torch.ByteTensor`): Valid-frame mask of the segment, of size
                ``(seg_length, batch_size)`` if ``batch_first`` is ``False``,
                ``(batch_size, seg_length)`` otherwise. Defaults to all ones.
            state (`CRFDecodeState`): State returned by a previous call, or
                ``None`` to start all sequences of this call from scratch.
            final (`~torch.BoolTensor`): Optional flags of size ``(batch_size,)``
                telling which sequences end with this call. Defaults to no
                sequence ending here.
            sequence_ids (`~torch.LongTensor`): Alias for ``ids``.

        Returns:
            Tuple of a list with the decoded tags of every position of the batch
            and the `CRFDecodeState` to pass to the next call.
        """
        if ids is None:
            ids = sequence_ids
        if ids is None:
            raise ValueError('sequence ids are required')
        ids = torch.as_tensor(ids, dtype=torch.long, device=emissions.device)
        self._validate_decode_stream(emissions, ids, mask)
        if mask is None:
            mask = emissions.new_ones(emissions.shape[:2], dtype=torch.uint8)

        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)

        ids = ids.to(device=emissions.device, dtype=torch.long)
        seg_length, batch_size = mask.shape
        final_mask = self._resolve_final(final, batch_size, emissions.device)
        if state is not None:
            state = state.to(emissions.device)

        # shape: (batch_size, num_tags) and (batch_size,)
        score, length = self._initial_decode_state(state, ids, emissions)
        mask_bool = mask.bool()

        # Backpointers are local to this call; ``seen`` marks sequences that
        # already consumed a frame in this call, which is where their traceback
        # must stop (earlier frames were returned by a previous call).
        history: List[torch.Tensor] = []
        seen_steps: List[torch.Tensor] = []
        boundary_steps: List[torch.Tensor] = []
        seen = torch.zeros(batch_size, dtype=torch.bool, device=emissions.device)
        any_valid = torch.zeros(batch_size, dtype=torch.bool, device=emissions.device)

        for i in range(seg_length):
            valid = mask_bool[i]
            started = length > 0
            first = valid & ~started
            cont = valid & started
            emission = emissions[i]

            # shape: (batch_size, num_tags)
            indices = torch.zeros(batch_size,
                                  self.num_tags,
                                  dtype=torch.long,
                                  device=emissions.device)
            boundary = valid & ~seen

            if bool(first.any()):
                # Start transition and first emission of a new sequence.
                # shape: (n, num_tags)
                idx = torch.nonzero(first, as_tuple=False).squeeze(1)
                new_score = self.start_transitions.unsqueeze(0) + emission[idx]
                score = score.index_copy(0, idx, new_score)

            if bool(cont.any()):
                # Viterbi recursion, continuing from the carried score.
                # shape: (n, num_tags, num_tags)
                idx = torch.nonzero(cont, as_tuple=False).squeeze(1)
                broadcast_score = score[idx].unsqueeze(2)
                broadcast_emission = emission[idx].unsqueeze(1)
                next_score = broadcast_score + self.transitions + broadcast_emission
                # shape: (n, num_tags)
                next_score, next_indices = next_score.max(dim=1)
                score = score.index_copy(0, idx, next_score)
                indices = indices.index_copy(0, idx, next_indices)

            length = length + valid.long()
            seen = seen | valid
            any_valid = any_valid | valid
            history.append(indices)
            seen_steps.append(valid.clone())
            boundary_steps.append(boundary)

        # The tags emitted for this call are the online Viterbi path of this call's
        # frames given the carried score. As in `CRF.decode`, the last tag is chosen
        # with the end transition, so a call covering a whole sequence returns the
        # same tags as `CRF.decode`. The carried score never includes the end
        # transition, so a later call can still continue the sequence.
        # shape: (batch_size, num_tags)
        best_last_tags = (score + self.end_transitions.unsqueeze(0)).max(dim=1).indices

        best_tags_list: List[List[int]] = []
        for idx in range(batch_size):
            if not bool(any_valid[idx]):
                best_tags_list.append([])
                continue

            best_tag = int(best_last_tags[idx].item())
            best_tags: List[int] = [best_tag]
            for step in range(len(history) - 1, -1, -1):
                if not bool(seen_steps[step][idx]):
                    continue
                if bool(boundary_steps[step][idx]):
                    break
                best_tag = int(history[step][idx, best_tag].item())
                best_tags.append(best_tag)
            best_tags.reverse()
            best_tags_list.append(best_tags)

        new_state = self._build_decode_state(state, ids, score, length, final_mask)
        return best_tags_list, new_state

    def _validate_stream(
            self,
            emissions: torch.Tensor,
            tags: torch.LongTensor,
            ids: torch.LongTensor,
            mask: Optional[torch.ByteTensor] = None) -> None:
        if emissions.dim() != 3:
            raise ValueError(f'emissions must have dimension of 3, got {emissions.dim()}')
        if emissions.size(2) != self.num_tags:
            raise ValueError(
                f'expected last dimension of emissions is {self.num_tags}, '
                f'got {emissions.size(2)}')
        if emissions.shape[:2] != tags.shape:
            raise ValueError(
                'the first two dimensions of emissions and tags must match, '
                f'got {(emissions.shape[0], emissions.shape[1])} and '
                f'{(tags.shape[0], tags.shape[1])}')
        if mask is not None and emissions.shape[:2] != mask.shape:
            raise ValueError(
                'the first two dimensions of emissions and mask must match, '
                f'got {(emissions.shape[0], emissions.shape[1])} and '
                f'{(mask.shape[0], mask.shape[1])}')
        batch_size = emissions.size(1) if not self.batch_first else emissions.size(0)
        if ids.numel() != batch_size:
            raise ValueError(f'expected {batch_size} sequence ids, got {ids.numel()}')
        if torch.unique(ids).numel() != batch_size:
            raise ValueError('sequence ids must be unique within a batch')

    def _validate_decode_stream(
            self,
            emissions: torch.Tensor,
            ids: torch.LongTensor,
            mask: Optional[torch.ByteTensor] = None) -> None:
        if emissions.dim() != 3:
            raise ValueError(f'emissions must have dimension of 3, got {emissions.dim()}')
        if emissions.size(2) != self.num_tags:
            raise ValueError(
                f'expected last dimension of emissions is {self.num_tags}, '
                f'got {emissions.size(2)}')
        if mask is not None and emissions.shape[:2] != mask.shape:
            raise ValueError(
                'the first two dimensions of emissions and mask must match, '
                f'got {(emissions.shape[0], emissions.shape[1])} and '
                f'{(mask.shape[0], mask.shape[1])}')
        batch_size = emissions.size(1) if not self.batch_first else emissions.size(0)
        if ids.numel() != batch_size:
            raise ValueError(f'expected {batch_size} sequence ids, got {ids.numel()}')
        if torch.unique(ids).numel() != batch_size:
            raise ValueError('sequence ids must be unique within a batch')

    def _resolve_final(self, final: Optional[torch.Tensor], batch_size: int,
                       device: torch.device) -> torch.Tensor:
        if final is None:
            # By default sequences are continued in the next call.
            return torch.zeros(batch_size, dtype=torch.bool, device=device)
        if isinstance(final, bool):
            return torch.full((batch_size, ), final, dtype=torch.bool, device=device)
        final = torch.as_tensor(final, dtype=torch.bool, device=device)
        if final.dim() == 0:
            return final.expand(batch_size).clone()
        if final.shape != (batch_size, ):
            raise ValueError(
                f'expected final flags of size ({batch_size},), got {tuple(final.shape)}')
        return final

    def _stream_dtype(self, emissions: torch.Tensor) -> torch.dtype:
        # Scores may be promoted by the transition parameters, so the carried
        # tensors use the same promoted dtype as the arithmetic below.
        return torch.promote_types(emissions.dtype, self.transitions.dtype)

    def _initial_stream_state(self, state: Optional[CRFState], ids: torch.LongTensor,
                              emissions: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        batch_size = ids.numel()
        device = emissions.device
        dtype = self._stream_dtype(emissions)

        if state is None or state.num_sequences == 0:
            # Not-started sequences: alpha and score are placeholders until the
            # first valid frame; ``length == 0`` and ``prev_tag == -1`` mark them.
            alpha = torch.zeros(batch_size, self.num_tags, dtype=dtype, device=device)
            score = torch.zeros(batch_size, dtype=dtype, device=device)
            prev_tag = torch.full((batch_size, ), -1, dtype=torch.long, device=device)
            length = torch.zeros(batch_size, dtype=torch.long, device=device)
            return alpha, score, prev_tag, length

        state = state.to(device)
        matches = ids.unsqueeze(1) == state.ids.unsqueeze(0)
        found = matches.any(dim=1)
        # Ids are unique, so the first match is the only match.
        pos = matches.long().argmax(dim=1)

        alpha = state.alpha.to(dtype=dtype)[pos]
        score = state.score.to(dtype=dtype)[pos]
        prev_tag = state.prev_tag[pos]
        length = state.length[pos]

        not_found = ~found
        if bool(not_found.any()):
            zeros = torch.zeros(batch_size, self.num_tags, dtype=dtype, device=device)
            alpha = torch.where(not_found.unsqueeze(1), zeros, alpha)
            score = torch.where(not_found,
                                torch.zeros(batch_size, dtype=dtype, device=device), score)
            prev_tag = torch.where(not_found,
                                   torch.full_like(prev_tag, -1), prev_tag)
            length = torch.where(not_found, torch.zeros_like(length), length)
        return alpha, score, prev_tag, length

    def _stream_log_likelihood(self, alpha: torch.Tensor, score: torch.Tensor,
                               prev_tag: torch.Tensor,
                               length: torch.Tensor) -> torch.Tensor:
        # Add the end transition from the last consumed tag, then normalize.
        # shape: (batch_size,)
        safe_prev_tag = torch.where(prev_tag >= 0, prev_tag, torch.zeros_like(prev_tag))
        end_score = self.end_transitions[safe_prev_tag]
        # shape: (batch_size,)
        log_z = torch.logsumexp(alpha + self.end_transitions, dim=1)
        llh = score + end_score - log_z
        # A sequence that has not consumed any frame has an empty gold path and
        # only the start and end transitions in its normalizer.
        empty = length == 0
        if bool(empty.any()):
            empty_llh = -torch.logsumexp(self.start_transitions + self.end_transitions, dim=0)
            empty_llh = empty_llh + torch.zeros_like(score)
            llh = torch.where(empty, empty_llh, llh)
        return llh

    def _build_stream_state(self, state: Optional[CRFState], ids: torch.LongTensor,
                            alpha: torch.Tensor, score: torch.Tensor, prev_tag: torch.Tensor,
                            length: torch.Tensor, llh: torch.Tensor,
                            final_mask: torch.Tensor) -> CRFState:
        # Finished sequences leave the state, so only active ones are retained.
        keep = ~final_mask
        ids_parts = [ids[keep]]
        alpha_parts = [alpha[keep]]
        score_parts = [score[keep]]
        prev_tag_parts = [prev_tag[keep]]
        length_parts = [length[keep]]
        llh_parts = [llh[keep]]

        if state is not None and state.num_sequences > 0:
            # Sequences that are not part of this call keep their state untouched.
            present = (state.ids.unsqueeze(1) == ids.unsqueeze(0)).any(dim=1)
            leftover = ~present
            if bool(leftover.any()):
                ids_parts.append(state.ids[leftover])
                alpha_parts.append(state.alpha[leftover].to(dtype=alpha.dtype))
                score_parts.append(state.score[leftover].to(dtype=score.dtype))
                prev_tag_parts.append(state.prev_tag[leftover])
                length_parts.append(state.length[leftover])
                llh_parts.append(state.log_likelihood[leftover].to(dtype=llh.dtype))

        return CRFState(
            torch.cat(ids_parts), torch.cat(alpha_parts), torch.cat(score_parts),
            torch.cat(prev_tag_parts), torch.cat(length_parts), torch.cat(llh_parts))

    def _initial_decode_state(self, state: Optional[CRFDecodeState], ids: torch.LongTensor,
                              emissions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = ids.numel()
        device = emissions.device
        dtype = self._stream_dtype(emissions)

        if state is None or state.num_sequences == 0:
            score = torch.zeros(batch_size, self.num_tags, dtype=dtype, device=device)
            length = torch.zeros(batch_size, dtype=torch.long, device=device)
            return score, length

        state = state.to(device)
        matches = ids.unsqueeze(1) == state.ids.unsqueeze(0)
        found = matches.any(dim=1)
        pos = matches.long().argmax(dim=1)

        score = state.score.to(dtype=dtype)[pos]
        length = state.length[pos]

        not_found = ~found
        if bool(not_found.any()):
            zeros = torch.zeros(batch_size, self.num_tags, dtype=dtype, device=device)
            score = torch.where(not_found.unsqueeze(1), zeros, score)
            length = torch.where(not_found, torch.zeros_like(length), length)
        return score, length

    def _build_decode_state(self, state: Optional[CRFDecodeState], ids: torch.LongTensor,
                            score: torch.Tensor, length: torch.Tensor,
                            final_mask: torch.Tensor) -> CRFDecodeState:
        keep = ~final_mask
        ids_parts = [ids[keep]]
        score_parts = [score[keep]]
        length_parts = [length[keep]]

        if state is not None and state.num_sequences > 0:
            present = (state.ids.unsqueeze(1) == ids.unsqueeze(0)).any(dim=1)
            leftover = ~present
            if bool(leftover.any()):
                ids_parts.append(state.ids[leftover])
                score_parts.append(state.score[leftover].to(dtype=score.dtype))
                length_parts.append(state.length[leftover])

        return CRFDecodeState(
            torch.cat(ids_parts), torch.cat(score_parts), torch.cat(length_parts))

    def _validate(
            self,
            emissions: torch.Tensor,
            tags: Optional[torch.LongTensor] = None,
            mask: Optional[torch.ByteTensor] = None) -> None:
        if emissions.dim() != 3:
            raise ValueError(f'emissions must have dimension of 3, got {emissions.dim()}')
        if emissions.size(2) != self.num_tags:
            raise ValueError(
                f'expected last dimension of emissions is {self.num_tags}, '
                f'got {emissions.size(2)}')

        if tags is not None:
            if emissions.shape[:2] != tags.shape:
                raise ValueError(
                    'the first two dimensions of emissions and tags must match, '
                    f'got {(emissions.shape[0], emissions.shape[1])} and {(tags.shape[0], tags.shape[1])}'
                )

        if mask is not None:
            if emissions.shape[:2] != mask.shape:
                raise ValueError(
                    'the first two dimensions of emissions and mask must match, '
                    f'got {(emissions.shape[0], emissions.shape[1])} and {(mask.shape[0], mask.shape[1])}'
                )
            no_empty_seq = not self.batch_first and mask[0].all()
            no_empty_seq_bf = self.batch_first and mask[:, 0].all()
            if not no_empty_seq and not no_empty_seq_bf:
                raise ValueError('mask of the first timestep must all be on')

    def _compute_score(
            self, emissions: torch.Tensor, tags: torch.LongTensor,
            mask: torch.ByteTensor) -> torch.Tensor:
        # emissions: (seq_length, batch_size, num_tags)
        # tags: (seq_length, batch_size)
        # mask: (seq_length, batch_size)
        assert emissions.dim() == 3 and tags.dim() == 2
        assert emissions.shape[:2] == tags.shape
        assert emissions.size(2) == self.num_tags
        assert mask.shape == tags.shape
        assert mask[0].all()

        seq_length, batch_size = tags.shape
        mask = mask.type_as(emissions)

        # Start transition score and first emission
        # shape: (batch_size,)
        score = self.start_transitions[tags[0]]
        score += emissions[0, torch.arange(batch_size), tags[0]]

        for i in range(1, seq_length):
            # Transition score to next tag, only added if next timestep is valid (mask == 1)
            # shape: (batch_size,)
            score += self.transitions[tags[i - 1], tags[i]] * mask[i]

            # Emission score for next tag, only added if next timestep is valid (mask == 1)
            # shape: (batch_size,)
            score += emissions[i, torch.arange(batch_size), tags[i]] * mask[i]

        # End transition score
        # shape: (batch_size,)
        seq_ends = mask.long().sum(dim=0) - 1
        # shape: (batch_size,)
        last_tags = tags[seq_ends, torch.arange(batch_size)]
        # shape: (batch_size,)
        score += self.end_transitions[last_tags]

        return score

    def _compute_normalizer(
            self, emissions: torch.Tensor, mask: torch.ByteTensor) -> torch.Tensor:
        # emissions: (seq_length, batch_size, num_tags)
        # mask: (seq_length, batch_size)
        assert emissions.dim() == 3 and mask.dim() == 2
        assert emissions.shape[:2] == mask.shape
        assert emissions.size(2) == self.num_tags
        assert mask[0].all()

        seq_length = emissions.size(0)

        # Start transition score and first emission; score has size of
        # (batch_size, num_tags) where for each batch, the j-th column stores
        # the score that the first timestep has tag j
        # shape: (batch_size, num_tags)
        score = self.start_transitions + emissions[0]

        for i in range(1, seq_length):
            # Broadcast score for every possible next tag
            # shape: (batch_size, num_tags, 1)
            broadcast_score = score.unsqueeze(2)

            # Broadcast emission score for every possible current tag
            # shape: (batch_size, 1, num_tags)
            broadcast_emissions = emissions[i].unsqueeze(1)

            # Compute the score tensor of size (batch_size, num_tags, num_tags) where
            # for each sample, entry at row i and column j stores the sum of scores of all
            # possible tag sequences so far that end with transitioning from tag i to tag j
            # and emitting
            # shape: (batch_size, num_tags, num_tags)
            next_score = broadcast_score + self.transitions + broadcast_emissions

            # Sum over all possible current tags, but we're in score space, so a sum
            # becomes a log-sum-exp: for each sample, entry i stores the sum of scores of
            # all possible tag sequences so far, that end in tag i
            # shape: (batch_size, num_tags)
            next_score = torch.logsumexp(next_score, dim=1)

            # Set score to the next score if this timestep is valid (mask == 1)
            # shape: (batch_size, num_tags)
            score = torch.where(mask[i].unsqueeze(1), next_score, score)

        # End transition score
        # shape: (batch_size, num_tags)
        score += self.end_transitions

        # Sum (log-sum-exp) over all possible tags
        # shape: (batch_size,)
        return torch.logsumexp(score, dim=1)

    def _viterbi_decode(self, emissions: torch.FloatTensor,
                        mask: torch.ByteTensor) -> List[List[int]]:
        # emissions: (seq_length, batch_size, num_tags)
        # mask: (seq_length, batch_size)
        assert emissions.dim() == 3 and mask.dim() == 2
        assert emissions.shape[:2] == mask.shape
        assert emissions.size(2) == self.num_tags
        assert mask[0].all()

        seq_length, batch_size = mask.shape

        # Start transition and first emission
        # shape: (batch_size, num_tags)
        score = self.start_transitions + emissions[0]
        history: List[torch.Tensor] = []

        # score is a tensor of size (batch_size, num_tags) where for every batch,
        # value at column j stores the score of the best tag sequence so far that ends
        # with tag j
        # history saves where the best tags candidate transitioned from; this is used
        # when we trace back the best tag sequence

        # Viterbi algorithm recursive case: we compute the score of the best tag sequence
        # for every possible next tag
        for i in range(1, seq_length):
            # Broadcast viterbi score for every possible next tag
            # shape: (batch_size, num_tags, 1)
            broadcast_score = score.unsqueeze(2)

            # Broadcast emission score for every possible current tag
            # shape: (batch_size, 1, num_tags)
            broadcast_emission = emissions[i].unsqueeze(1)

            # Compute the score tensor of size (batch_size, num_tags, num_tags) where
            # for each sample, entry at row i and column j stores the score of the best
            # tag sequence so far that ends with transitioning from tag i to tag j and emitting
            # shape: (batch_size, num_tags, num_tags)
            next_score = broadcast_score + self.transitions + broadcast_emission

            # Find the maximum score over all possible current tag
            # shape: (batch_size, num_tags)
            next_score, indices = next_score.max(dim=1)

            # Set score to the next score if this timestep is valid (mask == 1)
            # and save the index that produces the next score
            # shape: (batch_size, num_tags)
            score = torch.where(mask[i].unsqueeze(1), next_score, score)
            history.append(indices)

        # End transition score
        # shape: (batch_size, num_tags)
        score += self.end_transitions

        # Now, compute the best path for each sample

        # shape: (batch_size,)
        seq_ends = mask.long().sum(dim=0) - 1
        best_tags_list: List[List[int]] = []

        for idx in range(batch_size):
            # Find the tag which maximizes the score at the last timestep; this is our best tag
            # for the last timestep
            _, best_last_tag = score[idx].max(dim=0)
            best_tags: List[int] = []
            best_tags.append(best_last_tag.item())

            # We trace back where the best last tag comes from, append that to our best tag
            # sequence, and trace it back again, and so on
            # NOTE: reversed() cannot be used here because it is not supported by TorchScript,
            # see https://github.com/pytorch/pytorch/issues/31772.
            for hist in history[:seq_ends[idx]][::-1]:
                best_last_tag = hist[idx][best_tags[-1]]
                best_tags.append(best_last_tag.item())

            # Reverse the order because we start from the last timestep
            best_tags.reverse()
            best_tags_list.append(best_tags)

        return best_tags_list
